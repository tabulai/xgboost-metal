#include "metalgb/engine.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>

namespace metalgb {
namespace {
struct SketchChunkInputParams {
  u32 rows, cols, col_begin, chunk_cols;
  u32 stride, unit_weights, padding0, padding1;
};
static_assert(sizeof(SketchChunkInputParams) == 32);

struct SketchFastBatch {
  u64 input;        // element offset within vals or compact_buf column slice
  u64 sort_offset;  // byte offset of column slice inside compact_buf (when flags & 4 or !(flags & 1))
  u64 sum_offset;   // float4 offset within summaries / partial / carry_scratch
  u32 size;
  u32 limit;
  u32 flags;        // bit 0: 4B float unit input, bit 1: exact integer weights, bit 2: read compact_buf
  u32 padding;
};
static_assert(sizeof(SketchFastBatch) == 40);

// Only allocation/work metadata is computed here. Values, weights, ranks,
// pruning and cuts are calculated on Metal.
u32 sketch_budget(u32 bins, u32 count) {
  if (!count) return 1;
  double epsilon = 1.0 / std::min(bins, count);
  for (u32 level = 1; level < 32; ++level) {
    auto limit = std::min<std::uint64_t>(count, static_cast<std::uint64_t>(std::ceil(level / (epsilon / 2.0))) + 1);
    if ((std::uint64_t{1} << level) * limit >= count) return static_cast<u32>(limit);
  }
  return count;
}

std::size_t align_up(std::size_t value, std::size_t alignment) {
  return (value + alignment - 1) & ~(alignment - 1);
}

// Fast host-side prefix rejection before allocating the dense `slots` dictionary
// buffer and launching GPU `collect_cut_slots`. A column can only succeed on the
// direct dictionary path if it has at most `bins` distinct non-NaN non-zero-weight
// values and contains no -0.0f. Checking a small prefix on shared CPU memory
// catches continuous matrices in ~2 microseconds (zero false positives/negatives).
bool dense_direct_cuts_plausible(float const* data, float const* weights,
                                 u32 rows, u32 cols, u32 bins, bool unit_weights) {
  if (!data || !rows || !cols) return true;
  constexpr u32 kTableMask = 1023u;
  std::array<u32, 1024> table{};
  std::array<u32, 1024> stamp{};
  u32 gen = 0;

  auto check_col = [&](u32 col) -> bool {
    ++gen;
    u32 distinct = 0;
    u32 non_nan = 0;
    u32 max_scan = std::min<u32>(rows, 4u * bins + 64u);
    u32 target_valid = bins + 32u;
    for (u32 r = 0; r < max_scan && non_nan < target_valid; ++r) {
      if (!unit_weights && (std::bit_cast<u32>(weights[r]) & 0x7fffffffu) == 0u) continue;
      u32 bits = std::bit_cast<u32>(data[static_cast<std::size_t>(r) * cols + col]);
      if ((bits & 0x7fffffffu) > 0x7f800000u) continue;  // NaN
      if (bits == 0x80000000u) return false;             // -0.0f rejects shortcut
      ++non_nan;
      u32 h = (bits ^ (bits >> 16)) * 2654435769u;
      h = (h ^ (h >> 13)) * 0x85ebca6bu;
      u32 slot = h & kTableMask;
      while (true) {
        if (stamp[slot] != gen) {
          stamp[slot] = gen;
          table[slot] = bits;
          if (++distinct > bins) return false;
          break;
        }
        if (table[slot] == bits) break;
        slot = (slot + 1u) & kTableMask;
      }
    }
    return true;
  };

  if (!check_col(0)) return false;
  if (cols > 1 && !check_col(cols - 1)) return false;
  if (cols > 2 && !check_col(cols / 2)) return false;
  if (cols <= 64) {
    for (u32 c = 1; c + 1 < cols; ++c) {
      if (c == cols / 2) continue;
      if (!check_col(c)) return false;
    }
  } else {
    u32 step = std::max<u32>(1, cols / 64);
    for (u32 c = step; c + 1 < cols; c += step) {
      if (c == cols / 2) continue;
      if (!check_col(c)) return false;
    }
  }
  return true;
}

struct DenseChunkPlan {
  u32 chunk_cols;
  u32 batch_group;  // power-of-two batch group size for streaming fast path
};

// Choose column chunk width and streaming batch-group size so:
// 1. All temporary scratch fits in a single warm MTLHeap buffer (<= 64..104 MiB),
//    avoiding macOS >256 MiB unpooled page faults even when `data` and previous
//    tree workspaces are live.
// 2. Column chunks stay wide (>= 8..64 cols) so coalesced 8-col input tiles,
//    `sketch_chunk_input_offsets`, and `sketch_reduce_integer_fast` saturate GPU cores.
// 3. Weighted inputs (whose serial form/reduce kernels are latency-bound per column)
//    avoid fine column chunking unless memory demands it.
DenseChunkPlan choose_dense_chunk_plan(u32 rows, u32 cols, bool unit_weights, u32 numeric_bins,
                                       bool allow_fast_unit) {
  if (cols <= 1 || !rows) return {std::max(1u, cols), 64u};
  std::size_t total_elems = static_cast<std::size_t>(rows) * cols;
  if (!allow_fast_unit) {
    // Weighted / serial / huge-bin path: avoid multiplying serial per-column latency.
    // Only chunk when estimated scratch would exceed ~200 MiB (total_elems > ~5M for 40B/elem,
    // except keep <= 9M in 1 chunk for weighted_262k where MTLHeap handles individual sub-allocs).
    if (!unit_weights && total_elems <= (9u << 20)) return {cols, 64u};
    if (total_elems <= (3u << 20)) return {cols, 64u};
    std::size_t target = 160u << 20;
    u32 chunk = static_cast<u32>(target / (static_cast<std::size_t>(rows) * 42u));
    if (chunk >= cols) return {cols, 64u};
    if (chunk >= 8) chunk = (chunk / 8u) * 8u;
    else if (chunk >= 4) chunk = (chunk / 4u) * 4u;
    return {std::max(1u, std::min(cols, chunk)), 64u};
  }

  // Fast unit-weight path with streaming power-of-2 batch groups!
  // Input region = chunk_cols * stride * 5.25B; levels+work = chunk_cols * limit * (levels+4) * 16B;
  // Streaming summaries+partial+carry_scratch = 3 * chunk_cols * min(G, batches) * limit * 16B.
  u32 limit = sketch_budget(numeric_bins, rows);
  u32 batches_per_col = static_cast<u32>(div_up(rows, std::uint64_t{2} * limit));
  u32 levels = std::bit_width(std::max(1u, batches_per_col)) + 1;
  std::size_t data_bytes = total_elems * sizeof(float);
  // Keep single scratch comfortably under MTLHeap free headroom (320 MiB - live buffers)
  // so data + scratch + bins + packed fit inside the warm 320 MiB MTLHeap with zero OS faults!
  std::size_t max_scratch = (data_bytes >= (96u << 20)) ? (108u << 20)
                          : (cols >= 128) ? (76u << 20)
                          : (88u << 20);
  // Input + levels/work should stay under ~55% of max_scratch.
  std::size_t per_col_fixed = static_cast<std::size_t>(rows) * 5u + (static_cast<std::size_t>(rows) / 4u) +
                              static_cast<std::size_t>(limit) * (levels + 4u) * 16u;
  u32 chunk = static_cast<u32>((max_scratch * 55u / 100u) / std::max<std::size_t>(per_col_fixed, 1));
  if (chunk >= cols) {
    chunk = cols;
  } else {
    if (chunk >= 8) chunk = (chunk / 8u) * 8u;
    else if (chunk >= 4) chunk = (chunk / 4u) * 4u;
    chunk = std::max(1u, std::min(cols, chunk));
    u32 n_chunks = static_cast<u32>(div_up(cols, chunk));
    u32 balanced = static_cast<u32>(div_up(cols, n_chunks));
    if (balanced >= 8) balanced = static_cast<u32>(div_up(balanced, 8u) * 8u);
    chunk = std::min(chunk, balanced);
  }
  // Pick the largest power-of-2 batch group G (min 8) whose 3*sum_bytes fits in remaining budget.
  std::size_t fixed_total = static_cast<std::size_t>(chunk) * per_col_fixed;
  std::size_t rem = max_scratch > fixed_total ? (max_scratch - fixed_total) : (16u << 20);
  std::size_t bytes_per_batch_round = static_cast<std::size_t>(chunk) * limit * 16u * 3u;
  u32 max_g = static_cast<u32>(rem / std::max<std::size_t>(bytes_per_batch_round, 1));
  u32 g = 8u;
  while (g * 2u <= max_g && g < batches_per_col) g *= 2u;
  if (batches_per_col <= max_g) g = std::bit_ceil(std::max(1u, batches_per_col));
  return {chunk, g};
}
}  // namespace

Buffer Matrix::make_quantile_cuts(MatrixParams const& p) {
  direct_cuts = false;
  bool unit_weights = get_info("weight").empty();
  summary_group_size = summary_batch_count = 0;
  weighted_summary_stages = weighted_summary_batch_count = 0;
  cut_tile_size = cut_tile_count = 0;
  bool sparse_csc = is_sparse();

  // With at most max_bin distinct values no rank summary can need
  // pruning. Try a bounded dictionary before allocating the sort
  // buffers. Explicit sketch controls still exercise their own stages.
  if (!cuts_categorical_ && rows >= 8192 && rows <= (1u << 24) && cols && cols <= 8192 &&
      (!sparse_csc || sparse_->nnz >= 8 * cols) && p.numeric_bins <= kDirectCutSlots / 2 &&
      !std::getenv("METALGB_SERIAL_SKETCH") && !std::getenv("METALGB_SERIAL_CUTS") &&
      !std::getenv("METALGB_FORCE_PARALLEL_SUMMARY") && !std::getenv("METALGB_SERIAL_SUMMARY")) {
    bool plausible = sparse_csc ||
                     dense_direct_cuts_plausible(data.as<float>(),
                                                 unit_weights ? nullptr : sketch_weights.as<float>(),
                                                 rows, cols, p.numeric_bins, unit_weights);
    if (plausible) {
      Buffer table((1 + cols * kDirectCutSlots) * sizeof(u32));
      Buffer output(cols * histogram_bins * sizeof(float)), minima(cols * sizeof(float));
      table.zero();
      output.zero();
      DistinctCutParams params{rows, cols, p.numeric_bins, !unit_weights};
      Buffer slots;
      Command direct("distinct quantile cuts", true);
      if (!sparse_csc && cols < 16) {
        auto prefix = params;
        prefix.rows = 2 * p.numeric_bins;
        direct.dispatch("collect_cut_keys", {data, table, cut_counts, sketch_weights}, prefix,
                        {1, div_up(prefix.rows * cols, 256), 1});
      }
      if (sparse_csc) {
        auto blocks = unit_weights ? div_up(sparse_->nnz, 256) : div_up(rows, 8);
        direct.dispatch("collect_cut_keys_csr", {sparse_->csr_row_ptr, sparse_->csr_col_idx, sparse_->csr_val,
                                                 sketch_weights, table, cut_counts}, params,
                        {std::min<std::size_t>(2048, blocks), 1, 1});
      } else if (unit_weights && cols >= 8) {
        slots = Buffer::for_overwrite(checked_product(checked_product(rows, cols), sizeof(std::uint16_t)));
        direct.dispatch("collect_cut_slots", {data, table, cut_counts, slots}, params, {div_up(rows, 256), cols, 1});
      } else {
        auto groups = div_up(cols, 32);
        direct.dispatch("collect_cut_keys", {data, table, cut_counts, sketch_weights}, params,
                        {groups, std::clamp<std::size_t>(2048 / groups, 8, 256), 1});
      }
      direct.dispatch("sort_cut_keys", {table, output, cut_counts, minima}, p,
                      {cols, 1, 1}, {kDirectCutSlots, 1, 1});
      quantize_seconds += direct.wait(); ++quantize_commands;
      if (!table.as<u32>()[0]) {
        cuts = std::move(output);
        cut_minima = std::move(minima);
        cut_tile_size = cut_tile_count = 0;
        direct_cuts = true;
        if (slots) {
          bins = std::move(slots);
          return table;
        }
        return {};
      }
      cut_counts.zero();
    }
  }

  auto summary_control = std::getenv("METALGB_SERIAL_SUMMARY");
  bool serial_summary = summary_control && std::string_view(summary_control) == "1";
  auto force_control = std::getenv("METALGB_FORCE_PARALLEL_SUMMARY");
  bool force_summary = force_control && std::string_view(force_control) == "1";
  auto sketch_control = std::getenv("METALGB_SERIAL_SKETCH");
  bool serial_sketch = sketch_control && std::string_view(sketch_control) == "1";
  auto cut_control = std::getenv("METALGB_SERIAL_CUTS");
  bool serial_cuts = cut_control && std::string_view(cut_control) == "1";

  cuts = Buffer(checked_product(checked_product(cols, histogram_bins), sizeof(float)));
  cut_minima = Buffer(checked_product(cols, sizeof(float)));
  cuts.zero();

  if (sparse_csc) {
    ensure_csc();
    auto queue = Buffer::for_overwrite(checked_product(static_cast<std::size_t>(sparse_->nnz), sizeof(Pair)));
    Buffer statistics(checked_product(cols, sizeof(SketchStats)));
    statistics.zero();
    if (cols > 0 && sparse_->nnz > 0) {
      Buffer tile_counts(checked_product(cols, sizeof(u32)));
      Buffer col_tile_offsets(checked_product(static_cast<std::size_t>(cols) + 1, sizeof(u32)));
      std::vector<Buffer> keepalive;
      {
        Command tcmd("CSC quantile tile offsets", true);
        tcmd.dispatch("sketch_csc_tile_counts", {sparse_->csc_col_ptr, categorical, tile_counts}, cols,
                      {div_up(cols, 256), 1, 1});
        prefix_sum_u32(tcmd, tile_counts, col_tile_offsets, cols, keepalive);
        quantize_seconds += tcmd.wait(); ++quantize_commands;
      }
      u32 total_tiles = col_tile_offsets.as<u32>()[cols];
      if (total_tiles > 0) {
        Buffer tile_map(checked_product(total_tiles, 2 * sizeof(u32)));
        auto temp_values = Buffer::for_overwrite(checked_product(checked_product(total_tiles, 128), sizeof(Pair)));
        Buffer compact = unit_weights ? queue : Buffer::for_overwrite(queue.size());
        auto starts = Buffer::for_overwrite(unit_weights ? 0 : checked_product(sparse_->nnz, sizeof(u32)));
        auto blocks = Buffer::for_overwrite(checked_product(total_tiles, sizeof(SketchInputBlock)));
        SketchCscParams input{rows, cols, sparse_->nnz, total_tiles, static_cast<u32>(unit_weights), 0, 0, 0};
        Command prepare("CSC quantile input queues", true);
        prepare.dispatch("sketch_csc_populate_tiles", {col_tile_offsets, tile_map}, cols,
                         {div_up(cols, 256), 1, 1});
        prepare.dispatch("sketch_csc_blocks",
                         {sparse_->csc_col_ptr, sparse_->csc_row_idx, sparse_->csc_val,
                          sketch_weights, tile_map, temp_values, blocks},
                         input, {div_up(total_tiles, 8), 1, 1});
        prepare.dispatch("sketch_csc_offsets", {col_tile_offsets, blocks, statistics}, input,
                         {cols, 1, 1}, {32, 1, 1});
        prepare.dispatch("sketch_csc_compact",
                         {sparse_->csc_col_ptr, tile_map, temp_values, blocks, compact, starts},
                         input, {div_up(total_tiles, 8), 1, 1});
        if (!unit_weights)
          prepare.dispatch("sketch_csc_runs", {sparse_->csc_col_ptr, tile_map, compact, starts, statistics, queue},
                           input, {div_up(static_cast<std::size_t>(total_tiles) * 128, 256), 1, 1});
        quantize_seconds += prepare.wait(); ++quantize_commands;
      }
    }

    std::vector<SketchBatch> batches;
    std::vector<SketchFeature> features;
    std::size_t slots = 0, level_slots = 0, work_slots = 0;
    u32 max_stride = 0, max_batch_size = 0, max_batches = 0, cut_capacity = 0;
    u32 max_integer_batch_size = 0, max_integer_prune_batch_size = 0;
    bool integer_ranks = unit_weights;
    auto const* csc_offsets = sparse_->csc_col_ptr.as<u32>();
    for (u32 feature = 0; feature < cols; ++feature) {
      auto const& stat = statistics.as<SketchStats>()[feature];
      integer_ranks &= stat.elements <= (1u << 24);
      cut_capacity = std::max(cut_capacity, std::min(p.numeric_bins, stat.runs));
      u32 limit = sketch_budget(p.numeric_bins, stat.nonmissing);
      u32 budget = sketch_budget(p.numeric_bins, stat.elements);
      u32 first = static_cast<u32>(batches.size());
      std::uint64_t capacity = std::uint64_t{2} * limit;
      std::uint64_t col_base = static_cast<std::uint64_t>(csc_offsets[feature]);
      for (std::uint64_t begin = 0; begin < stat.runs; begin += capacity) {
        auto size = static_cast<u32>(std::min<std::uint64_t>(capacity, stat.runs - begin));
        auto stride = static_cast<u32>(div_up(size, 256) * 256);
        u32 exact_integer_weights = unit_weights && stat.elements <= (1u << 24);
        batches.push_back({col_base + begin, slots, size, stride, limit, exact_integer_weights});
        slots += stride;
        max_stride = std::max(max_stride, stride);
        max_batch_size = std::max(max_batch_size, size);
        if (exact_integer_weights) {
          max_integer_batch_size = std::max(max_integer_batch_size, size);
          if (size > limit) max_integer_prune_batch_size = std::max(max_integer_prune_batch_size, size);
        }
      }
      u32 count = static_cast<u32>(batches.size()) - first;
      max_batches = std::max(max_batches, count);
      u32 levels = std::bit_width(std::max(1u, count)) + 1;
      features.push_back({level_slots, work_slots, limit, budget, first, count, levels, 0});
      level_slots += checked_product(limit, levels);
      work_slots += checked_product(limit, 4);
    }
    Buffer plans(batches.data(), checked_product(batches.size(), sizeof(SketchBatch)));
    Buffer columns(features.data(), checked_product(features.size(), sizeof(SketchFeature)));
    auto a = Buffer::for_overwrite(checked_product(slots, sizeof(Pair)));
    auto b = Buffer::for_overwrite(a.size());
    auto summaries = Buffer::for_overwrite(checked_product(slots, 4 * sizeof(float)));
    auto sizes = Buffer::for_overwrite(checked_product(batches.size(), sizeof(u32)));
    std::size_t used = 0;
    auto reduction_storage = [&](std::size_t count) {
      auto bytes = checked_product(count, 4 * sizeof(float));
      if (bytes > queue.size() - used) return Buffer::for_overwrite(bytes);
      auto result = queue.subrange(used, bytes);
      used += bytes;
      return result;
    };
    auto levels = reduction_storage(level_slots);
    auto workspace = reduction_storage(work_slots);
    SketchParams s{static_cast<u32>(batches.size()), 0, cols, 0};
    Command command("weighted quantile summaries", true);
    if (!batches.empty()) {
      if (batches.size() >= 8 && max_batch_size <= 16384) {
        command.dispatch("sketch_radix_sort_f2", {queue, plans, a, b}, s, {batches.size(), 1, 1});
      } else {
        command.dispatch("sketch_sort_blocks", {queue, plans, a}, s,
                         {div_up(max_stride, 256), batches.size(), 1});
        for (u32 width = 256; width < max_stride; width *= 2) {
          s.width = width;
          command.dispatch("sketch_merge_sorted", {a, plans, b}, s,
                           {div_up(max_stride, 256 * kSketchMergeItems), batches.size(), 1});
          std::swap(a, b);
        }
      }
      bool many_batches = p.numeric_bins <= 1024 && batches.size() >= 16 &&
                          max_integer_batch_size >= 1024;
      u32 minimum_summary_batch = force_summary ? 32u : 32768u;
      u32 summary_work = force_summary ? max_integer_batch_size : max_integer_prune_batch_size;
      if (!serial_summary && !unit_weights && max_batch_size >= 256) {
        weighted_summary_stages = 3;
        weighted_summary_batch_count = static_cast<u32>(batches.size());
        command.dispatch("sketch_weighted_detect", {a, plans, sizes}, s,
                         {batches.size(), 1, 1}, {256, 1, 1});
        command.dispatch("sketch_weighted_repair", {a, plans, sizes, queue}, s,
                         {batches.size(), 1, 1}, {1, 1, 1});
        command.dispatch("sketch_weighted_form", {a, plans, summaries, sizes}, s,
                         {div_up(batches.size(), 64), 1, 1}, {64, 1, 1});
      } else if (!serial_summary && (many_batches || summary_work >= minimum_summary_batch)) {
        summary_group_size = 256;
        summary_batch_count = static_cast<u32>(batches.size());
        auto summary_params = s;
        summary_params.reserved = force_summary ? 0u : many_batches ? 2u : 1u;
        command.dispatch("sketch_summarize_parallel", {a, plans, summaries, sizes, queue, b}, summary_params,
                         {batches.size(), 1, 1});
        if (!force_summary) {
          command.dispatch("sketch_summarize_pending", {a, plans, summaries, sizes, queue}, s,
                           {div_up(batches.size(), 64), 1, 1}, {64, 1, 1});
        }
      } else {
        command.dispatch("sketch_summarize", {a, plans, summaries, sizes, queue}, s,
                         {div_up(batches.size(), 64), 1, 1}, {64, 1, 1});
      }
    }
    if (serial_sketch) {
      command.dispatch("sketch_reduce_serial", {summaries, sizes, plans, columns, levels, workspace, statistics},
                       s, {div_up(cols, 64), 1, 1}, {64, 1, 1});
    } else {
      Buffer status = b;
      if (integer_ranks && max_batches >= 4 &&
          std::uint64_t{max_batches} * cols <= 4 * batches.size()) {
        status = Buffer(checked_product(batches.size(), 2 * sizeof(u32)));
        s.reserved = 1;
        for (s.width = 1; s.width <= 64 && 2 * s.width < max_batches; s.width *= 2) {
          command.dispatch("sketch_merge_carries", {summaries, sizes, plans, columns, a, b, status}, s,
                           {(max_batches - 1) / (2 * s.width), cols, 1});
        }
      }
      command.dispatch(integer_ranks ? "sketch_reduce_integer" : "sketch_reduce_parallel",
                       {summaries, sizes, plans, columns, levels, workspace, statistics, a, status},
                       s, {cols, 1, 1});
    }
    if (!serial_cuts && cut_capacity >= 32) {
      cut_tile_size = 256;
      cut_tile_count = static_cast<u32>(div_up(cut_capacity - 1, cut_tile_size));
      SketchCutParams selection{p, cut_tile_count, cut_capacity, 0};
      auto carries = Buffer::for_overwrite(checked_product(checked_product(cols, cut_tile_count), sizeof(u32)));
      command.dispatch("sketch_cut_queries", {workspace, columns, statistics, categorical, carries}, selection,
                       {cut_tile_count, cols, 1});
      command.dispatch("sketch_cut_carries", {workspace, columns, statistics, cuts, cut_counts, cut_minima, categorical, carries},
                       selection, {cols, 1, 1});
      command.dispatch("sketch_cut_gather", {workspace, columns, statistics, cuts, cut_counts, categorical, carries}, selection,
                       {cut_tile_count, cols, 1});
    } else {
      command.dispatch("sketch_cuts", {workspace, columns, statistics, cuts, cut_counts, cut_minima, categorical}, p,
                       {div_up(cols, 64), 1, 1}, {64, 1, 1});
    }
    quantize_seconds += command.wait(); ++quantize_commands;
    return {};
  }

  // Dense column-chunked sketching with warm MTLHeap scratch reuse.
  if (!cols) return {};
  u32 max_limit_est = sketch_budget(p.numeric_bins, rows);
  bool allow_fast_unit = unit_weights && !serial_summary && !serial_sketch &&
                         rows <= (1u << 24) && max_limit_est <= 4098 &&
                         (std::uint64_t{2} * max_limit_est <= 16384);

  auto plan = choose_dense_chunk_plan(rows, cols, unit_weights, p.numeric_bins, allow_fast_unit);
  u32 chunk_width = plan.chunk_cols;
  u32 batch_group = plan.batch_group;
  auto tiles = div_up(rows, 128);

  std::size_t max_chunk_elems = checked_product(p.stride, chunk_width);
  std::size_t max_blocks_bytes = std::max<std::size_t>(
      align_up(checked_product(checked_product(tiles, chunk_width), sizeof(SketchInputBlock)), 64), 64);
  std::size_t max_stats_bytes = std::max<std::size_t>(
      align_up(checked_product(chunk_width, sizeof(SketchStats)), 64), 64);
  u32 max_batches_per_col = rows ? static_cast<u32>(div_up(rows, std::uint64_t{2} * max_limit_est)) : 0u;
  u32 est_group_batches = std::min(batch_group, std::max(1u, max_batches_per_col));
  std::size_t max_group_sum_slots = checked_product(
      static_cast<std::size_t>(chunk_width),
      static_cast<std::size_t>(est_group_batches) * max_limit_est);

  Buffer shared_scratch;
  Buffer stats_buf = Buffer::for_overwrite(max_stats_bytes);

  auto ensure_scratch = [&](std::size_t needed) -> Buffer& {
    needed = std::max<std::size_t>(needed, 256);
    if (!shared_scratch || shared_scratch.size() < needed) {
      shared_scratch = Buffer::for_overwrite(needed);
    }
    return shared_scratch;
  };

  // Pre-size single contiguous scratch once for the fast unit-weight path
  // so chunk 0 allocates once from MTLHeap and every chunk reuses the warm pages.
  bool all_nonmissing = !cuts_categorical_ && rows > 0;
  if (allow_fast_unit && rows > 0) {
    std::size_t vals_bytes = std::max<std::size_t>(align_up(checked_product(max_chunk_elems, sizeof(float)), 64), 64);
    std::size_t pos_bytes = std::max<std::size_t>(align_up(max_chunk_elems, 64), 64);
    std::size_t sum_bytes = std::max<std::size_t>(
        align_up(checked_product(std::max<std::size_t>(max_group_sum_slots, 1), 4 * sizeof(float)), 64), 64);
    u32 max_levels = std::bit_width(std::max(1u, max_batches_per_col)) + 1;
    std::size_t red_bytes = align_up(
        checked_product(checked_product(static_cast<std::size_t>(chunk_width) * max_limit_est, max_levels + 4),
                        4 * sizeof(float)), 64);
    std::size_t meta_bytes = align_up(
        checked_product(std::max<std::size_t>(static_cast<std::size_t>(chunk_width) * est_group_batches, 1),
                        3 * sizeof(u32)), 64) +
        align_up(checked_product(chunk_width, 64 * sizeof(u32)), 64) + 512;
    ensure_scratch(vals_bytes + pos_bytes + max_blocks_bytes + 3 * sum_bytes + red_bytes + meta_bytes);
  }

  for (u32 col_begin = 0; col_begin < cols; col_begin += chunk_width) {
    u32 chunk_cols = std::min(chunk_width, cols - col_begin);
    std::size_t chunk_elems = checked_product(p.stride, chunk_cols);
    std::size_t blocks_bytes = std::max<std::size_t>(
        align_up(checked_product(checked_product(tiles, chunk_cols), sizeof(SketchInputBlock)), 64), 64);

    SketchChunkInputParams input{rows, cols, col_begin, chunk_cols, p.stride, static_cast<u32>(unit_weights), 0, 0};

    Buffer vals_buf, pos_buf, blocks_buf, weighted_queue_buf;
    if (unit_weights) {
      std::size_t vals_bytes = std::max<std::size_t>(align_up(checked_product(chunk_elems, sizeof(float)), 64), 64);
      std::size_t pos_bytes = std::max<std::size_t>(align_up(chunk_elems, 64), 64);
      std::size_t prep_need = vals_bytes + pos_bytes + blocks_bytes;
      auto& sc = ensure_scratch(prep_need);
      vals_buf = sc.subrange(0, vals_bytes);
      pos_buf = sc.subrange(vals_bytes, pos_bytes);
      blocks_buf = sc.subrange(vals_bytes + pos_bytes, blocks_bytes);
      Command prepare("quantile input queues", true);
      if (tiles > 0)
        prepare.dispatch("sketch_chunk_input_blocks_unit", {data, categorical, vals_buf, pos_buf, blocks_buf}, input,
                         {tiles, div_up(chunk_cols, 8), 1});
      prepare.dispatch("sketch_chunk_input_offsets", {blocks_buf, stats_buf}, input,
                       {chunk_cols, 1, 1}, {256, 1, 1});
      quantize_seconds += prepare.wait(); ++quantize_commands;
    } else {
      std::size_t pair_bytes = std::max<std::size_t>(align_up(checked_product(chunk_elems, sizeof(Pair)), 64), 64);
      std::size_t starts_bytes = std::max<std::size_t>(align_up(checked_product(chunk_elems, sizeof(u32)), 64), 64);
      weighted_queue_buf = Buffer::for_overwrite(pair_bytes);
      Buffer compact_buf = Buffer::for_overwrite(pair_bytes);
      Buffer starts_buf = Buffer::for_overwrite(starts_bytes);
      blocks_buf = Buffer::for_overwrite(blocks_bytes);
      SketchInputParams chunk_in{rows, chunk_cols, p.stride, 0};
      Command prepare("quantile input queues", true);
      if (tiles > 0)
        prepare.dispatch("sketch_chunk_input_blocks_weighted",
                         {data, sketch_weights, categorical, weighted_queue_buf, blocks_buf}, input,
                         {tiles, div_up(chunk_cols, 8), 1});
      prepare.dispatch("sketch_chunk_input_offsets", {blocks_buf, stats_buf}, input,
                       {chunk_cols, 1, 1}, {256, 1, 1});
      if (tiles > 0) {
        prepare.dispatch("sketch_input_compact", {weighted_queue_buf, blocks_buf, compact_buf, starts_buf}, chunk_in,
                         {tiles, div_up(chunk_cols, 8), 1});
        prepare.dispatch("sketch_input_runs", {compact_buf, starts_buf, stats_buf, weighted_queue_buf}, chunk_in,
                         {div_up(rows, 256), chunk_cols, 1});
      }
      quantize_seconds += prepare.wait(); ++quantize_commands;
    }

    auto const* stats = stats_buf.as<SketchStats>();
    bool integer_ranks = unit_weights;
    u32 max_stride = 0, max_batch_size = 0, max_batches = 0, cut_capacity = 0;
    u32 max_integer_batch_size = 0, max_integer_prune_batch_size = 0;
    u32 max_limit = 0, max_budget = 0;
    std::size_t total_chunk_batches = 0;
    std::vector<u32> col_limits(chunk_cols), col_budgets(chunk_cols), col_batch_counts(chunk_cols);
    for (u32 c = 0; c < chunk_cols; ++c) {
      auto const& st = stats[c];
      all_nonmissing &= (st.nonmissing == rows);
      integer_ranks &= st.elements <= (1u << 24);
      cut_capacity = std::max(cut_capacity, std::min(p.numeric_bins, st.runs));
      u32 limit = sketch_budget(p.numeric_bins, st.nonmissing);
      u32 budget = sketch_budget(p.numeric_bins, st.elements);
      col_limits[c] = limit;
      col_budgets[c] = budget;
      max_limit = std::max(max_limit, limit);
      max_budget = std::max(max_budget, budget);
      std::uint64_t cap = std::uint64_t{2} * limit;
      u32 count = 0;
      for (std::uint64_t begin = 0; begin < st.runs; begin += cap) {
        auto sz = static_cast<u32>(std::min<std::uint64_t>(cap, st.runs - begin));
        auto st_stride = static_cast<u32>(div_up(sz, 256) * 256);
        max_stride = std::max(max_stride, st_stride);
        max_batch_size = std::max(max_batch_size, sz);
        if (unit_weights && st.elements <= (1u << 24)) {
          max_integer_batch_size = std::max(max_integer_batch_size, sz);
          if (sz > limit) max_integer_prune_batch_size = std::max(max_integer_prune_batch_size, sz);
        }
        ++count;
      }
      col_batch_counts[c] = count;
      max_batches = std::max(max_batches, count);
      total_chunk_batches += count;
    }

    bool many_batches = p.numeric_bins <= 1024 && total_chunk_batches >= 16 && max_integer_batch_size >= 1024;
    u32 minimum_summary_batch = force_summary ? 32u : 32768u;
    u32 summary_work = force_summary ? max_integer_batch_size : max_integer_prune_batch_size;
    bool use_parallel_summary = !serial_summary && (many_batches || summary_work >= minimum_summary_batch);

    // Fast path handles BOTH 4B (runs == elements) and 8B float2 (runs < elements)
    // unit-weight columns inside the same chunk via compact streaming batch-groups!
    bool use_fast_path = allow_fast_unit && integer_ranks && use_parallel_summary &&
                         total_chunk_batches >= 8 && max_batch_size <= 16384 &&
                         max_limit <= 4098 && max_budget <= 4098;

    MatrixParams chunk_p = p;
    chunk_p.cols = chunk_cols;
    Buffer chunk_cuts = cuts.subrange(checked_product(checked_product(col_begin, histogram_bins), sizeof(float)),
                                      checked_product(checked_product(chunk_cols, histogram_bins), sizeof(float)));
    Buffer chunk_cut_counts = cut_counts.subrange(checked_product(col_begin, sizeof(u32)),
                                                  checked_product(chunk_cols, sizeof(u32)));
    Buffer chunk_cut_minima = cut_minima.subrange(checked_product(col_begin, sizeof(float)),
                                                  checked_product(chunk_cols, sizeof(float)));
    Buffer chunk_categorical = categorical.subrange(col_begin, chunk_cols);

    if (use_fast_path) {
      // Compute compact_buf byte offsets only for columns that actually need compaction (runs < rows).
      std::vector<u64> col_compact_off(chunk_cols, 0);
      std::size_t compact_total_bytes = 0;
      for (u32 c = 0; c < chunk_cols; ++c) {
        auto const& st = stats[c];
        if (st.runs > 0 && st.runs < rows) {
          col_compact_off[c] = compact_total_bytes;
          std::size_t elem_sz = (st.runs == st.elements) ? sizeof(float) : sizeof(Pair);
          compact_total_bytes += align_up(checked_product(st.runs, elem_sz), 64);
        }
      }
      bool any_needs_compact = compact_total_bytes > 0;

      // Compute persistent level/workspace layouts across all columns of this chunk.
      std::size_t level_slots = 0, work_slots = 0;
      std::vector<u64> col_level_off(chunk_cols), col_work_off(chunk_cols);
      std::vector<u32> col_levels(chunk_cols);
      for (u32 c = 0; c < chunk_cols; ++c) {
        u32 limit = col_limits[c];
        u32 levels_n = std::bit_width(std::max(1u, col_batch_counts[c])) + 1;
        col_level_off[c] = level_slots;
        col_work_off[c] = work_slots;
        col_levels[c] = levels_n;
        level_slots += checked_product(limit, levels_n);
        work_slots += checked_product(limit, 4);
      }

      // Compute peak per-group summary/batch counts across streaming groups.
      u32 num_groups = std::max(1u, static_cast<u32>(div_up(max_batches, batch_group)));
      std::size_t max_g_sum_slots = 0, max_g_batches = 0;
      for (u32 g = 0; g < num_groups; ++g) {
        u32 gb = g * batch_group;
        std::size_t gs = 0, gcnt = 0;
        for (u32 c = 0; c < chunk_cols; ++c) {
          if (gb >= col_batch_counts[c]) continue;
          u32 ge = std::min(col_batch_counts[c], gb + batch_group);
          u32 limit = col_limits[c];
          std::uint64_t cap = std::uint64_t{2} * limit;
          for (u32 bi = gb; bi < ge; ++bi) {
            auto sz = static_cast<u32>(std::min<std::uint64_t>(cap, stats[c].runs - std::uint64_t{bi} * cap));
            gs += std::min(sz, limit);
            ++gcnt;
          }
        }
        max_g_sum_slots = std::max(max_g_sum_slots, gs);
        max_g_batches = std::max(max_g_batches, gcnt);
      }

      std::size_t vals_bytes = std::max<std::size_t>(align_up(checked_product(chunk_elems, sizeof(float)), 64), 64);
      std::size_t pos_bytes = std::max<std::size_t>(align_up(chunk_elems, 64), 64);
      std::size_t live_input_end = vals_bytes + pos_bytes + blocks_bytes;
      std::size_t sum_bytes = std::max<std::size_t>(
          align_up(checked_product(std::max<std::size_t>(max_g_sum_slots, 1), 4 * sizeof(float)), 64), 64);
      std::size_t level_bytes = std::max<std::size_t>(
          align_up(checked_product(std::max<std::size_t>(level_slots, 1), 4 * sizeof(float)), 64), 64);
      std::size_t work_bytes = std::max<std::size_t>(
          align_up(checked_product(std::max<std::size_t>(work_slots, 1), 4 * sizeof(float)), 64), 64);
      std::size_t sizes_bytes = std::max<std::size_t>(
          align_up(checked_product(std::max<std::size_t>(max_g_batches, 1), sizeof(u32)), 64), 64);
      std::size_t status_bytes = std::max<std::size_t>(
          align_up(checked_product(std::max<std::size_t>(max_g_batches, 1), 2 * sizeof(u32)), 64), 64);
      std::size_t saved_bytes = std::max<std::size_t>(
          align_up(checked_product(chunk_cols, 64 * sizeof(u32)), 64), 64);
      std::size_t compact_alloc = any_needs_compact ? std::max<std::size_t>(compact_total_bytes, 64) : 0;

      std::size_t rest_need = compact_alloc + 3 * sum_bytes + level_bytes + work_bytes +
                              sizes_bytes + status_bytes + saved_bytes;
      Buffer extra_buf;
      bool in_shared = shared_scratch && shared_scratch.size() >= live_input_end + rest_need;
      Buffer& pool = in_shared ? shared_scratch : extra_buf;
      if (!pool) pool = Buffer::for_overwrite(rest_need);

      std::size_t off = in_shared ? live_input_end : 0;
      Buffer compact_buf = any_needs_compact ? pool.subrange(off, compact_alloc) : vals_buf;
      if (any_needs_compact) off += compact_alloc;
      Buffer summaries = pool.subrange(off, sum_bytes); off += sum_bytes;
      Buffer partial = pool.subrange(off, sum_bytes); off += sum_bytes;
      Buffer carry_scratch = pool.subrange(off, sum_bytes); off += sum_bytes;
      Buffer levels = pool.subrange(off, level_bytes); off += level_bytes;
      Buffer workspace = pool.subrange(off, work_bytes); off += work_bytes;
      Buffer sizes = pool.subrange(off, sizes_bytes); off += sizes_bytes;
      Buffer status = pool.subrange(off, status_bytes); off += status_bytes;
      Buffer saved_counts = pool.subrange(off, saved_bytes);

      summary_group_size = 256;
      summary_batch_count += static_cast<u32>(total_chunk_batches);

      Command command("weighted quantile summaries", true);
      std::vector<Buffer> keepalive;
      if (any_needs_compact) {
        Buffer col_off_buf(col_compact_off.data(), checked_product(chunk_cols, sizeof(u64)));
        command.dispatch("sketch_chunk_input_unit_compact",
                         {vals_buf, pos_buf, blocks_buf, stats_buf, col_off_buf, compact_buf}, input,
                         {tiles, div_up(chunk_cols, 8), 1});
        keepalive.push_back(std::move(col_off_buf));
      }

      Buffer final_columns;
      for (u32 g = 0; g < num_groups; ++g) {
        u32 gb = g * batch_group;
        bool is_first = (g == 0);
        bool is_final = (g + 1 == num_groups);

        std::vector<SketchFastBatch> fbatches;
        fbatches.reserve(max_g_batches);
        std::vector<SketchFeature> gfeatures;
        gfeatures.reserve(chunk_cols);
        std::size_t sum_off = 0;
        u32 max_g_col_batches = 0;
        bool any_full_carry = false;
        for (u32 c = 0; c < chunk_cols; ++c) {
          auto const& st = stats[c];
          u32 limit = col_limits[c];
          u32 first = static_cast<u32>(fbatches.size());
          u32 ge = std::min(col_batch_counts[c], gb + batch_group);
          bool col_ends_here = (ge == col_batch_counts[c]);
          if (gb < ge) {
            std::uint64_t cap = std::uint64_t{2} * limit;
            bool in_vals = (st.runs == rows);
            bool four_byte = (st.runs == st.elements);
            u32 col_flags = (four_byte ? 1u : 0u) | 2u | (!in_vals ? 4u : 0u);
            u64 base_elem = in_vals ? (static_cast<u64>(c) * p.stride) : 0ull;
            u64 compact_byte_off = in_vals ? 0ull : col_compact_off[c];
            for (u32 bi = gb; bi < ge; ++bi) {
              std::uint64_t begin = std::uint64_t{bi} * cap;
              auto sz = static_cast<u32>(std::min<std::uint64_t>(cap, st.runs - begin));
              u32 sum_cap = std::min(sz, limit);
              fbatches.push_back({base_elem + begin, compact_byte_off, sum_off, sz, limit, col_flags, 0u});
              sum_off += sum_cap;
            }
          }
          u32 count = static_cast<u32>(fbatches.size()) - first;
          max_g_col_batches = std::max(max_g_col_batches, count);
          if ((!col_ends_here && count >= 2) || (col_ends_here && count >= 3)) any_full_carry = true;
          u32 feat_flags = (col_ends_here ? 1u : 0u) | (is_first ? 2u : 0u) | (is_final ? 4u : 0u);
          gfeatures.push_back({col_level_off[c], col_work_off[c], limit, col_budgets[c],
                               first, count, col_levels[c], feat_flags});
        }

        Buffer plans(fbatches.data(), checked_product(std::max<std::size_t>(fbatches.size(), 1), sizeof(SketchFastBatch)));
        Buffer columns(gfeatures.data(), checked_product(chunk_cols, sizeof(SketchFeature)));

        SketchParams s{static_cast<u32>(fbatches.size()), 0, chunk_cols, 0};
        if (!fbatches.empty()) {
          command.dispatch("sketch_radix_sort_u32_summarize",
                           {vals_buf, compact_buf, plans, summaries, partial, carry_scratch, sizes}, s,
                           {fbatches.size(), 1, 1});
          command.dispatch("sketch_summarize_pending_fast",
                           {vals_buf, compact_buf, plans, partial, carry_scratch, summaries, sizes}, s,
                           {div_up(fbatches.size(), 64), 1, 1}, {64, 1, 1});
          if (any_full_carry && max_g_col_batches >= 2 &&
              std::uint64_t{max_g_col_batches} * chunk_cols <= 4 * fbatches.size()) {
            command.zero(status);
            s.reserved = 1;
            for (s.width = 1; s.width <= 64 && 2 * s.width <= max_g_col_batches; s.width *= 2) {
              u32 pairs = max_g_col_batches / (2 * s.width);
              if (!pairs) break;
              command.dispatch("sketch_merge_carries_fast_512",
                               {summaries, sizes, plans, columns, partial, carry_scratch, status}, s,
                               {pairs, chunk_cols, 1}, {512u, 1, 1});
            }
          }
        }
        command.dispatch("sketch_reduce_integer_fast",
                         {summaries, sizes, plans, columns, levels, workspace, stats_buf,
                          partial, carry_scratch, status, saved_counts},
                         s, {chunk_cols, 1, 1}, {512, 1, 1});
        if (is_final) final_columns = columns;
        keepalive.push_back(std::move(plans));
        keepalive.push_back(std::move(columns));
      }

      if (!serial_cuts && cut_capacity >= 32) {
        u32 tile_cnt = static_cast<u32>(div_up(cut_capacity - 1, 256));
        cut_tile_size = 256;
        cut_tile_count = std::max(cut_tile_count, tile_cnt);
        SketchCutParams selection{chunk_p, tile_cnt, cut_capacity, 0};
        auto carries = Buffer::for_overwrite(checked_product(checked_product(chunk_cols, tile_cnt), sizeof(u32)));
        command.dispatch("sketch_cut_queries", {workspace, final_columns, stats_buf, chunk_categorical, carries}, selection,
                         {tile_cnt, chunk_cols, 1});
        command.dispatch("sketch_cut_carries",
                         {workspace, final_columns, stats_buf, chunk_cuts, chunk_cut_counts, chunk_cut_minima, chunk_categorical, carries},
                         selection, {chunk_cols, 1, 1});
        command.dispatch("sketch_cut_gather",
                         {workspace, final_columns, stats_buf, chunk_cuts, chunk_cut_counts, chunk_categorical, carries},
                         selection, {tile_cnt, chunk_cols, 1});
      } else {
        command.dispatch("sketch_cuts",
                         {workspace, final_columns, stats_buf, chunk_cuts, chunk_cut_counts, chunk_cut_minima, chunk_categorical},
                         chunk_p, {div_up(chunk_cols, 64), 1, 1}, {64, 1, 1});
      }
      quantize_seconds += command.wait(); ++quantize_commands;
      continue;
    }

    // General dense chunk path (weighted, serial controls, or huge max_bin).
    std::vector<SketchBatch> batches;
    batches.reserve(total_chunk_batches);
    std::vector<SketchFeature> features;
    features.reserve(chunk_cols);
    std::size_t slots = 0, level_slots = 0, work_slots = 0;
    for (u32 c = 0; c < chunk_cols; ++c) {
      auto const& st = stats[c];
      u32 limit = col_limits[c];
      u32 budget = col_budgets[c];
      u32 first = static_cast<u32>(batches.size());
      std::uint64_t cap = std::uint64_t{2} * limit;
      std::uint64_t col_base = static_cast<std::uint64_t>(c) * p.stride;
      for (std::uint64_t begin = 0; begin < st.runs; begin += cap) {
        auto sz = static_cast<u32>(std::min<std::uint64_t>(cap, st.runs - begin));
        auto st_stride = static_cast<u32>(div_up(sz, 256) * 256);
        u32 exact_integer_weights = unit_weights && st.elements <= (1u << 24);
        batches.push_back({col_base + begin, slots, sz, st_stride, limit, exact_integer_weights});
        slots += st_stride;
      }
      u32 count = static_cast<u32>(batches.size()) - first;
      u32 levels_n = std::bit_width(std::max(1u, count)) + 1;
      features.push_back({level_slots, work_slots, limit, budget, first, count, levels_n, 0});
      level_slots += checked_product(limit, levels_n);
      work_slots += checked_product(limit, 4);
    }

    Buffer plans(batches.data(), checked_product(batches.size(), sizeof(SketchBatch)));
    Buffer columns(features.data(), checked_product(features.size(), sizeof(SketchFeature)));

    std::size_t pair_bytes = std::max<std::size_t>(align_up(checked_product(std::max<std::size_t>(chunk_elems, 1), sizeof(Pair)), 64), 64);
    std::size_t slot_pair_bytes = std::max<std::size_t>(align_up(checked_product(std::max<std::size_t>(slots, 1), sizeof(Pair)), 64), 64);
    std::size_t sum_bytes = std::max<std::size_t>(align_up(checked_product(std::max<std::size_t>(slots, 1), 4 * sizeof(float)), 64), 64);
    std::size_t level_bytes = std::max<std::size_t>(align_up(checked_product(std::max<std::size_t>(level_slots, 1), 4 * sizeof(float)), 64), 64);
    std::size_t work_bytes = std::max<std::size_t>(align_up(checked_product(std::max<std::size_t>(work_slots, 1), 4 * sizeof(float)), 64), 64);
    std::size_t sizes_bytes = std::max<std::size_t>(align_up(checked_product(std::max<std::size_t>(batches.size(), 1), sizeof(u32)), 64), 64);

    Buffer queue_buf, a, b, summaries, sizes;
    Command command("weighted quantile summaries", true);
    if (unit_weights) {
      queue_buf = Buffer::for_overwrite(pair_bytes);
      a = Buffer::for_overwrite(slot_pair_bytes);
      b = Buffer::for_overwrite(slot_pair_bytes);
      summaries = Buffer::for_overwrite(sum_bytes);
      sizes = Buffer::for_overwrite(sizes_bytes);
      if (tiles > 0)
        command.dispatch("sketch_chunk_materialize_unit_f2",
                         {vals_buf, pos_buf, blocks_buf, stats_buf, queue_buf}, input,
                         {tiles, div_up(chunk_cols, 8), 1});
    } else {
      queue_buf = weighted_queue_buf;
      a = Buffer::for_overwrite(slot_pair_bytes);
      b = Buffer::for_overwrite(slot_pair_bytes);
      summaries = Buffer::for_overwrite(sum_bytes);
      sizes = Buffer::for_overwrite(sizes_bytes);
    }

    std::size_t used = 0;
    auto reduction_storage = [&](std::size_t bytes) {
      if (bytes <= queue_buf.size() - used) {
        auto res = queue_buf.subrange(used, bytes);
        used += bytes;
        return res;
      }
      return Buffer::for_overwrite(bytes);
    };
    auto levels = reduction_storage(level_bytes);
    auto workspace = reduction_storage(work_bytes);

    SketchParams s{static_cast<u32>(batches.size()), 0, chunk_cols, 0};
    if (!batches.empty()) {
      if (batches.size() >= 8 && max_batch_size <= 16384) {
        command.dispatch("sketch_radix_sort_f2", {queue_buf, plans, a, b}, s, {batches.size(), 1, 1});
      } else {
        command.dispatch("sketch_sort_blocks", {queue_buf, plans, a}, s,
                         {div_up(max_stride, 256), batches.size(), 1});
        for (u32 width = 256; width < max_stride; width *= 2) {
          s.width = width;
          command.dispatch("sketch_merge_sorted", {a, plans, b}, s,
                           {div_up(max_stride, 256 * kSketchMergeItems), batches.size(), 1});
          std::swap(a, b);
        }
      }
      if (!serial_summary && !unit_weights && max_batch_size >= 256) {
        weighted_summary_stages = 3;
        weighted_summary_batch_count += static_cast<u32>(batches.size());
        command.dispatch("sketch_weighted_detect", {a, plans, sizes}, s,
                         {batches.size(), 1, 1}, {256, 1, 1});
        command.dispatch("sketch_weighted_repair", {a, plans, sizes, queue_buf}, s,
                         {batches.size(), 1, 1}, {1, 1, 1});
        command.dispatch("sketch_weighted_form", {a, plans, summaries, sizes}, s,
                         {div_up(batches.size(), 64), 1, 1}, {64, 1, 1});
      } else if (use_parallel_summary) {
        summary_group_size = 256;
        summary_batch_count += static_cast<u32>(batches.size());
        auto summary_params = s;
        summary_params.reserved = force_summary ? 0u : many_batches ? 2u : 1u;
        command.dispatch("sketch_summarize_parallel", {a, plans, summaries, sizes, queue_buf, b}, summary_params,
                         {batches.size(), 1, 1});
        if (!force_summary) {
          command.dispatch("sketch_summarize_pending", {a, plans, summaries, sizes, queue_buf}, s,
                           {div_up(batches.size(), 64), 1, 1}, {64, 1, 1});
        }
      } else {
        command.dispatch("sketch_summarize", {a, plans, summaries, sizes, queue_buf}, s,
                         {div_up(batches.size(), 64), 1, 1}, {64, 1, 1});
      }
    }
    if (serial_sketch) {
      command.dispatch("sketch_reduce_serial", {summaries, sizes, plans, columns, levels, workspace, stats_buf},
                       s, {div_up(chunk_cols, 64), 1, 1}, {64, 1, 1});
    } else {
      Buffer status = b;
      if (integer_ranks && max_batches >= 4 &&
          std::uint64_t{max_batches} * chunk_cols <= 4 * batches.size()) {
        status = Buffer(checked_product(batches.size(), 2 * sizeof(u32)));
        s.reserved = 1;
        for (s.width = 1; s.width <= 64 && 2 * s.width < max_batches; s.width *= 2) {
          command.dispatch("sketch_merge_carries", {summaries, sizes, plans, columns, a, b, status}, s,
                           {(max_batches - 1) / (2 * s.width), chunk_cols, 1});
        }
      }
      command.dispatch(integer_ranks ? "sketch_reduce_integer" : "sketch_reduce_parallel",
                       {summaries, sizes, plans, columns, levels, workspace, stats_buf, a, status},
                       s, {chunk_cols, 1, 1});
    }
    if (!serial_cuts && cut_capacity >= 32) {
      u32 tile_cnt = static_cast<u32>(div_up(cut_capacity - 1, 256));
      cut_tile_size = 256;
      cut_tile_count = std::max(cut_tile_count, tile_cnt);
      SketchCutParams selection{chunk_p, tile_cnt, cut_capacity, 0};
      auto carries = Buffer::for_overwrite(checked_product(checked_product(chunk_cols, tile_cnt), sizeof(u32)));
      command.dispatch("sketch_cut_queries", {workspace, columns, stats_buf, chunk_categorical, carries}, selection,
                       {tile_cnt, chunk_cols, 1});
      command.dispatch("sketch_cut_carries",
                       {workspace, columns, stats_buf, chunk_cuts, chunk_cut_counts, chunk_cut_minima, chunk_categorical, carries},
                       selection, {chunk_cols, 1, 1});
      command.dispatch("sketch_cut_gather",
                       {workspace, columns, stats_buf, chunk_cuts, chunk_cut_counts, chunk_categorical, carries},
                       selection, {tile_cnt, chunk_cols, 1});
    } else {
      command.dispatch("sketch_cuts",
                       {workspace, columns, stats_buf, chunk_cuts, chunk_cut_counts, chunk_cut_minima, chunk_categorical},
                       chunk_p, {div_up(chunk_cols, 64), 1, 1}, {64, 1, 1});
    }
    quantize_seconds += command.wait(); ++quantize_commands;
  }
  quantized_dense = all_nonmissing;
  return {};
}
}  // namespace metalgb
