#include "metalgb/engine.hpp"
#include <algorithm>

namespace metalgb {
Buffer Learner::sampling_buffer(std::string key, std::size_t bytes) {
  auto& buffer = sampling_workspace_[std::move(key)];
  if (!buffer || buffer.size() < bytes) buffer = Buffer(bytes);
  return buffer.prefix(bytes);
}

Learner::SampledGradients Learner::sample_gradients(Buffer const& gradient, u32 rows, u32 group,
                                                   u32 sample_rows, bool prepare, u32 targets, u32 source_groups,
                                                   Command* prologue) {
  SamplingParams p{rows, source_groups ? source_groups : groups, group, sample_rows, static_cast<u32>(rng_()),
                    str("sampling_method", "uniform") == "gradient_based" ? 1u : 0u,
                    0, targets, number("subsample", 1), 0, 0, 0};
  return sample_gradients(gradient, p, prepare, false, prologue);
}

Learner::SampledGradients Learner::sample_gradients(Buffer const& gradient, SamplingParams p, bool prepare, bool replay,
                                                   Command* prologue) {
  auto rows = p.rows, targets = std::max(p.padding, 1u);
  auto buffer = [&](std::string name, std::size_t bytes) {
    return sampling_buffer(replay ? "replay_" + name : name, bytes);
  };
  auto size = checked_product(rows, targets);
  auto values = buffer("values", checked_product(size, sizeof(Pair)));
  bool pair_plane = !replay && targets == 1 && rows >= 32768 && rows <= (1u << 24) &&
                    integer("metal_gpu_tree", 1) && integer("metal_histogram_packed_bins", 16) &&
                    integer("metal_histogram_gradient_pair_plane", 1);
  auto width = 2 * sizeof(std::int64_t) + (pair_plane ? sizeof(Pair) : 0);
  auto quantized = buffer("quantized", checked_product(size, width));
  auto scales = buffer("scales", checked_product(targets, sizeof(Pair) + sizeof(GradCert)));
  auto magnitude = sampling_buffer("magnitude", p.method && p.sample_rows ? checked_product(rows, sizeof(float)) : 0);
  auto threshold = sampling_buffer("threshold", sizeof(float));
  std::optional<Command> owned;
  if (!prologue) owned.emplace("row sampling", integer("metal_coalesce_encoders", 0), integer("metal_compute_fill", 0));
  auto& command = prologue ? *prologue : *owned;
  if (p.method && p.sample_rows && prepare) {
    auto stride = div_up(rows, 256) * 256;
    require(stride <= (std::size_t{1} << 31), "Sampling sort exceeds the dispatch index range.");
    p.stride = stride;
    auto first = sampling_buffer("sort_a", checked_product(stride, sizeof(Pair)));
    auto second = sampling_buffer("sort_b", first.size());
    auto prefix = sampling_buffer("prefix", checked_product(rows, sizeof(float)));
    if (rows > 256) {
      auto radix_tiles = static_cast<u32>(div_up(rows, kRadixTileRows));
      auto spine = buffer("radix_spine", checked_product(256u, radix_tiles) * sizeof(u32));
      auto digit_totals = buffer("radix_digits", 256u * sizeof(u32));
      for (u32 pass = 0; pass < 4; ++pass) {
        RadixParams rp{rows, 1u, radix_tiles, pass * 8u};
        if (pass == 0) {
          command.dispatch("sampling_radix_init", {gradient, magnitude, first, spine}, p, {radix_tiles, 1, 1});
        } else {
          command.dispatch("radix_histogram", {first, spine}, rp, {radix_tiles, 1, 1});
        }
        command.dispatch("radix_scan_spine", {spine, digit_totals}, rp, {256, 1, 1});
        command.dispatch("radix_scatter", {first, second, spine, digit_totals}, rp, {radix_tiles, 1, 1});
        std::swap(first, second);
      }
      RadixParams rp{rows, 1u, radix_tiles, 0u};
      command.dispatch("sampling_radix_unpack", {first, second}, rp, {div_up(rows, 256), 1, 1});
      std::swap(first, second);
    } else {
      command.dispatch("sampling_magnitudes", {gradient, magnitude, first}, p, {stride / 256, 1, 1});
    }
    // CPU uses a sequential float32 partial_sum. Keep that accumulation order
    // on the GPU; CUDA's fixed-point scan can select a different threshold.
    command.dispatch("sampling_prefix", {first, prefix}, p, {1, 1, 1}, {32, 1, 1});
    command.dispatch("sampling_threshold", {first, prefix, threshold}, p, {1, 1, 1}, {1, 1, 1});
  }
  command.dispatch("sampling_apply", {gradient, magnitude, threshold, values}, p, {div_up(rows, 256), 1, 1});
  GradientParams quantize{rows, targets, 1, 0, 0, 0, 0, pair_plane ? u32(kGradientRoundedPairPlane) : 0u, 1, 1, 0, 0};
  auto partial = buffer("partial", checked_product(checked_product(div_up(rows, kGradientRowsPerTile), targets),
                                                  kGradientPartialWords * sizeof(u32)));
  command.dispatch("gradient_partial_sums", {values, partial}, quantize, {div_up(rows, kGradientRowsPerTile), targets, 1});
  command.dispatch("gradient_scales", {partial, scales}, quantize, {2, targets, 1});
  command.dispatch("quantize_gradients", {values, scales, quantized}, quantize, {div_up(rows, 256), targets, 1});
  if (owned) record("sampling", command.wait());
  return {values, quantized, scales, p};
}
}  // namespace metalgb
