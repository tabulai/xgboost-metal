// One SIMD group per categorical feature. Ordered partitions scan both
// ends of the weight-sorted bins. One-hot candidates use adjacent lanes
// for the two missing directions. Preserve the scalar evaluator's order
// across chunks and directions and emit category IDs in bin order.
inline void evaluate_category_simd(
    device const uint* histogram, device const float2* scales, device const float* cuts,
    device const uint* counts, device const int* monotone, device const float2* bounds,
    device const uchar* allowed, device Split* output, device const float2* sorted,
    device const uint* ranks, device uint* categories, device const long2* node_sums,
    constant SplitParams& p, uint2 id, uint lane) {
  uint feature = id.x, node = id.y, count = counts[feature];
  ulong index = ulong(node) * p.cols + feature;
  ulong offset = index * (p.bins + 1u) * 4u;
  float2 scale = scales[p.group];
  long2 local(0);
  for (uint b = lane; b < count; b += 32) local += load_hist_int(histogram, offset + b * 4u);
  long2 present = histogram_broadcast(histogram_prefix(local, lane), 31);
  long2 total_int = p.use_parent_sums ? node_sums[node] :
      present + load_hist_int(histogram, offset + p.bins * 4u);
  long2 missing = total_int - present;
  auto total = scalar_histogram_sum_fast(total_int, scale);
  float w = scalar_weight(total, p, bounds[node]);
  Split best = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, cox_float_result(total.x), cox_float_result(total.y)};
  best.parent_weight = w;
  if (!allowed[index]) {
    if (!lane) output[index] = best;
    return;
  }
  ulong parent_gain = hist_parent_gain(total, w, bounds[node], p);
  bool one_hot = count < p.max_cat_to_onehot;
  uint steps = one_hot ? 2u * count : max(1u, min(count, p.max_cat_threshold)) - 1u;
  uint order = 0xffffffffu, chosen = 0;
  for (uint pass = 0; pass < (one_hot ? 1u : 2u); ++pass) {
    long2 carry(0);
    for (uint base = 0; base < steps; base += 32) {
      uint step = base + lane;
      bool reverse = one_hot ? bool(step & 1u) : bool(pass);
      long2 part(0);
      if (step < steps) {
        uint rank = reverse ? count - 1u - step : step;
        uint bin = one_hot ? step / 2u : uint(sorted[index * p.sort_stride + rank].y);
        part = load_hist_int(histogram, offset + bin * 4u);
      }
      long2 right = part;
      if (one_hot) {
        if (reverse) right += missing;
      } else {
        long2 sum = carry + histogram_prefix(part, lane);
        carry = histogram_broadcast(sum, 31);
        right = reverse ? total_int - sum : sum;
      }
      if (step < steps) {
        float previous = best.gain;
        consider_split_stats_fast<false, true>(best, total_int - right, right, scale, 0, uint(!reverse),
                                               feature, monotone[feature], bounds[node], parent_gain, p);
        if (best.gain > previous) {
          order = pass * steps + step;
          chosen = one_hot ? step / 2u : (reverse ? count - 1u - step : step + 1u);
        }
      }
    }
  }
  float maximum = simd_max(best.gain);
  uint first = simd_min(best.gain == maximum ? order : 0xffffffffu);
  uint winner = simd_min(best.gain == maximum && order == first ? lane : 0xffffffffu);
  if (lane != winner) return;
  ulong dest = index * p.bins;
  if (one_hot && best.feature >= 0) {
    categories[dest] = uint(cuts[ulong(feature) * p.bins + chosen]);
    best.category_count = 1;
  } else if (!one_hot && chosen) {
    uint written = 0;
    for (uint b = 0; b < count; ++b) if (ranks[dest + b] < chosen) {
      uint code = uint(cuts[ulong(feature) * p.bins + b]);
      if (!written || categories[dest + written - 1] != code) categories[dest + written++] = code;
    }
    best.category_count = written;
  }
  best.split_type = 1;
  best.category_begin = uint(dest);
  output[index] = best;
}

constant ScreenParams kMixedScreen = {0, 0, 0, 0};

// Empty numeric bins repeat the preceding cut's sums, so they can only
// lose a tie. Keep the first cut in each direction even in sparse mode.
template <bool SkipEmpty, bool Screened = false>
kernel void evaluate_feature_simd(device uint* histogram [[buffer(0)]], device const float2* scales [[buffer(1)]],
                                 device const float* cuts [[buffer(2)]], device const uint* counts [[buffer(3)]],
                                 device const float* minima [[buffer(4)]], device const int* monotone [[buffer(5)]],
                                 device const float2* bounds [[buffer(6)]], device const uchar* allowed [[buffer(7)]],
                                 device Split* output [[buffer(8)]], device const uchar* categorical [[buffer(9)]],
                                 device const float2* sorted [[buffer(10)]], device const uint* ranks [[buffer(11)]],
                                 device uint* categories [[buffer(12)]], device const long2* node_sums [[buffer(13)]],
                                 constant SplitParams& p [[buffer(14)]],
                                 uint2 id [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  if (id.x >= p.cols || id.y >= p.nodes) return;
  if (p.has_categorical && categorical[id.x]) {
    evaluate_category_simd(histogram, scales, cuts, counts, monotone, bounds, allowed, output,
                           sorted, ranks, categories, node_sums, p, id, lane);
    return;
  }
  if (Screened) {
    // Numeric features on a mixed matrix have already had their full
    // histograms materialized. Reuse root screening without node cutoffs.
    evaluate_screened_feature_simd<1, kScreenRoot, false, true>(
        histogram, scales, cuts, counts, minima, monotone, bounds, allowed, output, node_sums, p,
        nullptr, nullptr, nullptr, nullptr, nullptr, kMixedScreen, id, lane);
    return;
  }
  uint feature = id.x, node = id.y, count = counts[feature];
  ulong offset = (ulong(node) * p.cols + feature) * (p.bins + 1) * 4;
  float2 scale = scales[p.group];
  long2 missing = load_hist_int(histogram, offset + p.bins * 4), local = 0;
  for (uint b = lane; b < count; b += 32) local += load_hist_int(histogram, offset + b * 4);
  long2 present = histogram_broadcast(histogram_prefix(local, lane), 31);
  long2 total_int = p.use_parent_sums ? node_sums[node] : present + missing;
  missing = total_int - present;
  auto total = scalar_histogram_sum_fast(total_int, scale);
  float w = scalar_weight(total, p, bounds[node]);
  Split best = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, cox_float_result(total.x), cox_float_result(total.y)};
  best.parent_weight = w;
  uint order = 0xffffffffu;
  if (allowed[ulong(node) * p.cols + feature]) {
    ulong parent_gain = hist_parent_gain(total, w, bounds[node], p);
    long2 preceding = 0;
    for (uint begin = 0; begin < count; begin += 32) {
      uint bin = begin + lane;
      long2 value = bin < count ? load_hist_int(histogram, offset + bin * 4) : long2(0);
      auto prefix = histogram_prefix(value, lane);
      auto left = preceding + prefix;
      preceding += histogram_broadcast(prefix, 31);
      if (bin < count && (!SkipEmpty || bin == 0 || value.x != 0 || value.y != 0)) {
        float previous = best.gain;
        consider_split_stats_fast<false, true>(best, left, total_int - left, scale,
                                               cuts[ulong(feature) * p.bins + bin], 0, feature,
                                               monotone[feature], bounds[node], parent_gain, p);
        if (best.gain > previous) order = bin;
      }
    }
    preceding = 0;
    for (uint begin = 0; begin < ((missing.x != 0 || missing.y != 0) ? count : 0); begin += 32) {
      uint step = begin + lane;
      uint bin = count - min(step + 1, count);
      long2 value = step < count ? load_hist_int(histogram, offset + bin * 4) : long2(0);
      auto prefix = histogram_prefix(value, lane);
      auto right = preceding + prefix;
      preceding += histogram_broadcast(prefix, 31);
      if (step < count && (!SkipEmpty || step == 0 || value.x != 0 || value.y != 0)) {
        float previous = best.gain;
        float threshold = bin == 0 ? minima[feature] : cuts[ulong(feature) * p.bins + bin - 1];
        consider_split_stats_fast<false, true>(best, total_int - right, right, scale, threshold, 1,
                                               feature, monotone[feature], bounds[node], parent_gain, p);
        if (best.gain > previous) order = count + step;
      }
    }
  }
  float maximum = simd_max(best.gain);
  uint first = simd_min(best.gain == maximum ? order : 0xffffffffu);
  uint winner = simd_min(best.gain == maximum && order == first ? lane : 0xffffffffu);
  if (lane == winner) output[ulong(node) * p.cols + feature] = best;
}

template [[host_name("evaluate_splits_simd")]] kernel void evaluate_feature_simd<false>(
    device uint*, device const float2*, device const float*, device const uint*,
    device const float*, device const int*, device const float2*, device const uchar*,
    device Split*, device const uchar*, device const float2*, device const uint*,
    device uint*, device const long2*, constant SplitParams&, uint2, uint);
template [[host_name("evaluate_splits_simd_sparse")]] kernel void evaluate_feature_simd<true>(
    device uint*, device const float2*, device const float*, device const uint*,
    device const float*, device const int*, device const float2*, device const uchar*,
    device Split*, device const uchar*, device const float2*, device const uint*,
    device uint*, device const long2*, constant SplitParams&, uint2, uint);
template [[host_name("evaluate_splits_mixed")]] kernel void evaluate_feature_simd<true, true>(
    device uint*, device const float2*, device const float*, device const uint*,
    device const float*, device const int*, device const float2*, device const uchar*,
    device Split*, device const uchar*, device const float2*, device const uint*,
    device uint*, device const long2*, constant SplitParams&, uint2, uint);
