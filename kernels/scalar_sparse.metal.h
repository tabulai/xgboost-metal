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
        histogram, scales, cuts, counts, minima, monotone, bounds, allowed, output, nullptr, node_sums, p,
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

// Adaptive bitonic sort using pure warp-shuffle for j < 32 (zero TG barriers
// for count <= 32, 2 barriers for <= 64, 6 for <= 128, 12 for <= 256).
inline float2 cat_bitonic_sort(float2 val, threadgroup float2* sort_buf, uint tid, uint n) {
  for (uint k = 2u; k <= n; k <<= 1) {
    for (uint j = k >> 1; j; j >>= 1) {
      float2 peer = val;
      if (j < 32u) {
        if (tid < n) peer = simd_shuffle_xor(val, ushort(j));
      } else {
        if (tid < n) sort_buf[tid] = val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < n) peer = sort_buf[tid ^ j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (tid < n) {
        bool take_min = ((tid & k) == 0u) == ((tid & j) == 0u);
        bool ordered = val.x < peer.x || (val.x == peer.x && val.y <= peer.y);
        if (take_min != ordered) val = peer;
      }
    }
  }
  return val;
}

// Fast exact parent stats for screened categorical kernels (zero L1, zero
// max_delta_step, unconstrained bounds): uses 2-step scalar_divide_float
// instead of 53-step cox_divide_bits, with exact fallback on zero/nonfinite.
inline float3 cat_parent_stats(long2 total_int, float2 scale, constant SplitParams& p) {
  auto total = scalar_histogram_sum_fast(total_int, scale);
  float w = 0.0f;
  if (scalar_valid_hessian(total.y, 0.0f)) {
    ulong d = cox_add_bits(total.y, cox_float_bits(p.reg_lambda));
    w = -0.0f;
    if (!scalar_divide_float(total.x ^ kCoxSign, d, w))
      w = cox_float_result(cox_divide_bits(total.x ^ kCoxSign, d));
  }
  return float3(w, cox_float_result(total.x), cox_float_result(total.y));
}

// Ultra-lean 32-thread (1 SIMD group) one-hot categorical split evaluator.
// Zero threadgroup barriers, <1.5 KiB threadgroup scratch (100% occupancy),
// skips software FP64 completely on pruned features, and scores surviving
// candidates (<= 15) in parallel via a single 5-step base-2048 screen_score pass.
template <uint Mode, bool Dense>
kernel void evaluate_splits_cat_onehot(
    device uint* histogram [[buffer(0)]],
    device const float2* scales [[buffer(1)]],
    device const float* cuts [[buffer(2)]],
    device const uint* counts [[buffer(3)]],
    device const int* monotone [[buffer(4)]],
    device const float2* bounds [[buffer(5)]],
    device const uchar* allowed [[buffer(6)]],
    device Split* output [[buffer(7)]],
    device uint* cand_categories [[buffer(8)]],
    device const long2* node_sums [[buffer(9)]],
    device const uint* cat_features [[buffer(10)]],
    constant SplitParams& p [[buffer(11)]],
    device const uint* parent_histogram [[buffer(12)]],
    device const HistSubtract* subtraction [[buffer(13)]],
    device atomic_uint* node_cut [[buffer(14)]],
    device const Split* inherited [[buffer(15)]],
    constant ScreenParams& sp [[buffer(16)]],
    uint2 block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint cat_idx = block.x, node = block.y;
  uint num_cat = p.padding1;
  if (cat_idx >= num_cat || node >= p.nodes) return;
  uint feature = cat_features[cat_idx];
  uint count = counts[feature];
  if (count >= p.max_cat_to_onehot) return;
  ulong index = ulong(node) * p.cols + feature;
  bool cat_conc = (sp.inherit & kScreenCatConcurrent) != 0u;
  ulong out_idx = cat_conc ? (ulong(node) * num_cat + cat_idx) : index;
  ulong bins_stride = ulong(p.bins + 1u) * 4u;
  bool derived = false;
  ulong built_off = index * bins_stride;
  ulong parent_off = 0ul;
  ulong out_off = index * bins_stride;
  if (Mode != kScreenRoot) {
    HistSubtract sub = subtraction[node >> 1];
    derived = (node == sub.other);
    uint built_slot = (sp.inherit & kScreenPairSlots) ? (sub.built >> 1) : sub.built;
    built_off = (ulong(built_slot) * p.cols + feature) * bins_stride;
    parent_off = (ulong(sub.parent) * p.cols + feature) * bins_stride;
  }
  bool have_root_cert = (Mode == kScreenRoot) && Dense && (p.padding0 != 0u);
  bool need_present = !Dense || (Mode == kScreenRoot && !p.use_parent_sums && !have_root_cert);
  bool materialize = !cat_conc && (Mode == kScreenSubtracted) && derived;
  bool reg_cache = count <= 64u;
  long2 rv0(0), rv1(0);
  long2 local_present(0);
  if (reg_cache) {
    if (lane < count) {
      ulong w0 = ulong(lane) * 4u;
      rv0 = (Mode == kScreenRoot) ? load_hist_int(histogram, out_off + w0) :
            derived ? (load_hist_int(parent_histogram, parent_off + w0) - load_hist_int(histogram, built_off + w0)) :
                      load_hist_int(histogram, built_off + w0);
      if (materialize) *reinterpret_cast<device uint4*>(histogram + out_off + w0) = as_type<uint4>(rv0);
      if (need_present) local_present += rv0;
    }
    if (lane + 32u < count) {
      ulong w1 = ulong(lane + 32u) * 4u;
      rv1 = (Mode == kScreenRoot) ? load_hist_int(histogram, out_off + w1) :
            derived ? (load_hist_int(parent_histogram, parent_off + w1) - load_hist_int(histogram, built_off + w1)) :
                      load_hist_int(histogram, built_off + w1);
      if (materialize) *reinterpret_cast<device uint4*>(histogram + out_off + w1) = as_type<uint4>(rv1);
      if (need_present) local_present += rv1;
    }
    if (!Dense && materialize && lane == 0u) {
      ulong mw = ulong(p.bins) * 4u;
      long2 miss = load_hist_int(parent_histogram, parent_off + mw) - load_hist_int(histogram, built_off + mw);
      *reinterpret_cast<device uint4*>(histogram + out_off + mw) = as_type<uint4>(miss);
    }
  } else if (materialize || need_present) {
    for (uint b = lane; b < count; b += 32u) {
      ulong w = ulong(b) * 4u;
      long2 v = (Mode == kScreenRoot) ? load_hist_int(histogram, out_off + w) :
                derived ? (load_hist_int(parent_histogram, parent_off + w) - load_hist_int(histogram, built_off + w)) :
                          load_hist_int(histogram, built_off + w);
      if (materialize) *reinterpret_cast<device uint4*>(histogram + out_off + w) = as_type<uint4>(v);
      if (need_present) local_present += v;
    }
    if (!Dense && materialize && lane == 0u) {
      ulong mw = ulong(p.bins) * 4u;
      long2 miss = load_hist_int(parent_histogram, parent_off + mw) - load_hist_int(histogram, built_off + mw);
      *reinterpret_cast<device uint4*>(histogram + out_off + mw) = as_type<uint4>(miss);
    }
  }
  long2 total_int;
  long2 missing(0);
  if (Dense && (Mode != kScreenRoot || p.use_parent_sums)) {
    total_int = node_sums[node];
  } else if (have_root_cert) {
    total_int = screen_root_total(scales, p);
  } else {
    long2 present = as_type<long2>(histogram_simd_total<false>(as_type<ulong2>(local_present)));
    if (Mode != kScreenRoot || p.use_parent_sums) total_int = node_sums[node];
    else if (Dense) total_int = present;
    else total_int = present + load_hist_int(histogram, out_off + ulong(p.bins) * 4u);
    if (!Dense) missing = total_int - present;
  }
  float2 scale = scales[p.group];
  ulong dest = (ulong(node) * num_cat + cat_idx) * p.bins;
  if (!allowed[index]) {
    if (lane == 0u) {
      float3 stats = (Mode != kScreenRoot && (sp.inherit & 1u)) ?
          screen_inherited_parent<1>(total_int, scale, inherited + (node >> 1), bool(node & 1u)) :
          cat_parent_stats(total_int, scale, p);
      Split best = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, stats.x, stats.x, stats.y, stats.z};
      best.parent_weight = stats.x;
      output[out_idx] = best;
    }
    return;
  }
  float parent_lo = 0.0f, parent_hi = 0.0f;
  bool screen = screen_parent_gain<true>(total_int, scale, p, parent_lo, parent_hi);
  ScreenFastScale fs = make_screen_fast_scale(scale, p);
  bool node_cut_enabled = Mode != kScreenRoot && sp.node_cut;
  device atomic_uint* cell = node_cut_enabled ? node_cut + sp.cut_offset + node : node_cut;
  bool need_rev = !Dense && (missing.x != 0 || missing.y != 0);
  // Private per-lane TG scratch (only used when count > 64) + 320 B survivor buffer.
  threadgroup float tg_hi[Dense ? 256 : 512];
  threadgroup uint s_entry[16];
  threadgroup long2 s_right[16];
  float rhi0[2] = {-INFINITY, -INFINITY};
  float rhi1[2] = {-INFINITY, -INFINITY};
  uint cls0_bits = 0u, cls1_bits = 0u;
  float lower = -INFINITY;
  uint it = 0u;
  if (reg_cache) {
    for (uint i = 0u; i < 2u; ++i) {
      uint b = lane + i * 32u;
      if (b >= count) break;
      long2 v = (i == 0u) ? rv0 : rv1;
      float lo = 0.0f, hi = 0.0f;
      uint c0 = screen ? screen_candidate_fast<true>(total_int - v, v, scale, fs,
                                                     parent_lo, parent_hi, p, lo, hi)
                       : kScreenUncertain;
      cls0_bits |= (c0 << (i * 2u));
      if (c0 == kScreenValid) { rhi0[i] = hi; lower = max(lower, lo); }
      if (!Dense && need_rev) {
        long2 r1 = v + missing;
        uint c1 = screen ? screen_candidate_fast<true>(total_int - r1, r1, scale, fs,
                                                       parent_lo, parent_hi, p, lo, hi)
                         : kScreenUncertain;
        cls1_bits |= (c1 << (i * 2u));
        if (c1 == kScreenValid) { rhi1[i] = hi; lower = max(lower, lo); }
      }
      ++it;
    }
  } else {
    for (uint b = lane; b < count; b += 32u, ++it) {
      ulong woff = ulong(b) * 4u;
      long2 v = (Mode == kScreenRoot || materialize) ? load_hist_int(histogram, out_off + woff) :
                derived ? (load_hist_int(parent_histogram, parent_off + woff) - load_hist_int(histogram, built_off + woff)) :
                          load_hist_int(histogram, built_off + woff);
      float lo = 0.0f, hi = 0.0f;
      uint c0 = screen ? screen_candidate_fast<true>(total_int - v, v, scale, fs,
                                                     parent_lo, parent_hi, p, lo, hi)
                       : kScreenUncertain;
      cls0_bits |= (c0 << (it * 2u));
      if (c0 == kScreenValid) { tg_hi[it * 32u + lane] = hi; lower = max(lower, lo); }
      if (!Dense && need_rev) {
        long2 r1 = v + missing;
        uint c1 = screen ? screen_candidate_fast<true>(total_int - r1, r1, scale, fs,
                                                       parent_lo, parent_hi, p, lo, hi)
                         : kScreenUncertain;
        cls1_bits |= (c1 << (it * 2u));
        if (c1 == kScreenValid) { tg_hi[256u + it * 32u + lane] = hi; lower = max(lower, lo); }
      }
    }
  }
  float local_cutoff = simd_max(lower);
  float cutoff = local_cutoff;
  if (node_cut_enabled) {
    uint key = 0u;
    if (lane == 0u) {
      key = atomic_load_explicit(cell, memory_order_relaxed);
      uint lkey = local_cutoff > -INFINITY ? fp32_order_key(screen_safe_cutoff(local_cutoff)) : 0u;
      if (lkey > key) key = max(lkey, atomic_fetch_max_explicit(cell, lkey, memory_order_relaxed));
    }
    cutoff = max(cutoff, screen_decode_key(simd_broadcast_first(key)));
  }
  cutoff = cutoff > -INFINITY ? screen_safe_cutoff(cutoff) : cutoff;
  uint surv0 = 0u, surv1 = 0u;
  uint n_it = it;
  for (uint i = 0u; i < n_it; ++i) {
    uint c0 = (cls0_bits >> (i * 2u)) & 3u;
    float h0 = reg_cache ? rhi0[i] : tg_hi[i * 32u + lane];
    if (c0 == kScreenUncertain || (c0 == kScreenValid && h0 >= cutoff))
      surv0 |= (1u << i);
    if (!Dense && need_rev) {
      uint c1 = (cls1_bits >> (i * 2u)) & 3u;
      float h1 = reg_cache ? rhi1[i] : tg_hi[256u + i * 32u + lane];
      if (c1 == kScreenUncertain || (c1 == kScreenValid && h1 >= cutoff))
        surv1 |= (1u << i);
    }
  }
  uint my_surv = popcount(surv0) + (Dense ? 0u : popcount(surv1));
  uint total_surv = simd_sum(my_surv);
  if (!total_surv) {
    if (lane == 0u) {
      if (cutoff > -INFINITY) {
        Split losing = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0};
        output[out_idx] = losing;
      } else {
        float3 stats = (Mode != kScreenRoot && (sp.inherit & 1u)) ?
            screen_inherited_parent<1>(total_int, scale, inherited + (node >> 1), bool(node & 1u)) :
            cat_parent_stats(total_int, scale, p);
        Split best = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, stats.x, stats.x, stats.y, stats.z};
        best.parent_weight = stats.x;
        best.split_type = 1u;
        best.category_begin = uint(dest);
        output[out_idx] = best;
      }
    }
    return;
  }
  float3 node_stats(0);
  if (lane == 0u) {
    node_stats = (Mode != kScreenRoot && (sp.inherit & 1u)) ?
        screen_inherited_parent<1>(total_int, scale, inherited + (node >> 1), bool(node & 1u)) :
        cat_parent_stats(total_int, scale, p);
  }
  node_stats = simd_broadcast_first(node_stats);
  if (total_surv <= 15u) {
    uint base_slot = simd_prefix_exclusive_sum(my_surv);
    uint slot = base_slot;
    for (uint i = 0u; i < n_it; ++i) {
      bool s0 = bool((surv0 >> i) & 1u);
      bool s1 = !Dense && bool((surv1 >> i) & 1u);
      if (!s0 && !s1) continue;
      uint b = lane + i * 32u;
      long2 v;
      if (reg_cache) {
        v = (i == 0u) ? rv0 : rv1;
      } else {
        ulong woff = ulong(b) * 4u;
        v = (Mode == kScreenRoot || materialize) ? load_hist_int(histogram, out_off + woff) :
            derived ? (load_hist_int(parent_histogram, parent_off + woff) - load_hist_int(histogram, built_off + woff)) :
                      load_hist_int(histogram, built_off + woff);
      }
      if (s0) { s_entry[slot] = b << 1; s_right[slot] = v; ++slot; }
      if (s1) { s_entry[slot] = (b << 1) | 1u; s_right[slot] = v + missing; ++slot; }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    bool active = lane < 2u * total_surv;
    bool is_parent = lane == 31u;
    uint idx = min(lane >> 1, total_surv - 1u);
    uint entry = active ? s_entry[idx] : 0u;
    long2 right = active ? s_right[idx] : long2(0);
    long2 left = total_int - right;
    auto sums = scalar_histogram_sum_fast(is_parent ? total_int : ((lane & 1u) ? right : left), scale);
    bool valid = (active || is_parent) && scalar_valid_hessian(sums.y, is_parent ? 0.0f : p.min_child_weight);
    ulong score = 0;
    float weight = -0.0f;
    if (valid) {
      ulong d = cox_add_bits(sums.y, cox_float_bits(p.reg_lambda));
      score = screen_score(sums.x, d);
      scalar_divide_float(sums.x ^ kCoxSign, d, weight);
    }
    ulong before = as_type<ulong>(simd_broadcast(as_type<uint2>(score), 31));
    ulong peer = as_type<ulong>(simd_shuffle_xor(as_type<uint2>(score), 1));
    bool sibling_valid = simd_shuffle_xor(uint(valid), 1) != 0;
    float2 own(weight, cox_float_result(sums.y));
    float2 sibling = simd_shuffle_xor(own, 1);
    float gain = -INFINITY;
    if (!(lane & 1u) && active && valid && sibling_valid)
      gain = hist_rounded_loss_change(before, cox_add_bits(score, peer));
    float maximum = simd_max(gain);
    uint first = simd_min(gain == maximum ? entry : 0xffffffffu);
    if (maximum == -INFINITY ? lane == 0u : (gain == maximum && entry == first)) {
      Split best = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, node_stats.x, node_stats.x, node_stats.y, node_stats.z};
      best.parent_weight = node_stats.x;
      if (gain > -INFINITY) {
        uint chosen = entry >> 1;
        bool rev = bool(entry & 1u);
        best.gain = gain;
        best.threshold = 0.0f;
        best.feature = feature;
        best.default_left = uint(!rev);
        best.left_h = own.y;
        best.right_h = sibling.y;
        best.left_weight = own.x;
        best.right_weight = sibling.x;
        best.left_sum = IntPair{left.x, left.y};
        best.right_sum = IntPair{right.x, right.y};
        cand_categories[dest] = uint(cuts[ulong(feature) * p.bins + chosen]);
        best.category_count = 1u;
      }
      best.split_type = 1u;
      best.category_begin = uint(dest);
      output[out_idx] = best;
    }
    return;
  }
  Split best = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, node_stats.x, node_stats.x, node_stats.y, node_stats.z};
  best.parent_weight = node_stats.x;
  uint order = 0xffffffffu, chosen = 0u;
  if (my_surv) {
    for (uint i = 0u; i < n_it; ++i) {
      bool s0 = bool((surv0 >> i) & 1u);
      bool s1 = !Dense && bool((surv1 >> i) & 1u);
      if (!s0 && !s1) continue;
      uint b = lane + i * 32u;
      long2 v;
      if (reg_cache) {
        v = (i == 0u) ? rv0 : rv1;
      } else {
        ulong woff = ulong(b) * 4u;
        v = (Mode == kScreenRoot || materialize) ? load_hist_int(histogram, out_off + woff) :
            derived ? (load_hist_int(parent_histogram, parent_off + woff) - load_hist_int(histogram, built_off + woff)) :
                      load_hist_int(histogram, built_off + woff);
      }
      for (uint rev = 0u; rev < (Dense ? 1u : 2u); ++rev) {
        if (!(rev ? s1 : s0)) continue;
        long2 r = rev ? (v + missing) : v;
        float previous = best.gain;
        screen_exact<1>(best, total_int - r, r, scale, 0.0f, uint(!rev), feature, p);
        if (best.gain > previous) {
          order = (b << 1) | rev;
          chosen = b;
        }
      }
    }
  }
  float wmax = simd_max(best.gain);
  uint worder = simd_min(best.gain == wmax ? order : 0xffffffffu);
  uint wlane = simd_min(best.gain == wmax && order == worder ? lane : 0xffffffffu);
  if (lane != wlane) return;
  if (best.feature >= 0) {
    cand_categories[dest] = uint(cuts[ulong(feature) * p.bins + chosen]);
    best.category_count = 1u;
  }
  best.split_type = 1u;
  best.category_begin = uint(dest);
  output[out_idx] = best;
}

// 256-thread partition-based categorical split evaluator (count >= max_cat_to_onehot).
// Performs fused sibling subtraction, fast exact scalar_divide_float sort keys,
// adaptive warp-shuffle bitonic sort, certified FP32 screening with shared
// node_cut, fast screen_exact<1> scoring, and compact cand_categories output.
template <uint Mode, bool Dense>
kernel void evaluate_splits_cat_partition(
    device uint* histogram [[buffer(0)]],
    device const float2* scales [[buffer(1)]],
    device const float* cuts [[buffer(2)]],
    device const uint* counts [[buffer(3)]],
    device const int* monotone [[buffer(4)]],
    device const float2* bounds [[buffer(5)]],
    device const uchar* allowed [[buffer(6)]],
    device Split* output [[buffer(7)]],
    device uint* cand_categories [[buffer(8)]],
    device const long2* node_sums [[buffer(9)]],
    device const uint* cat_features [[buffer(10)]],
    constant SplitParams& p [[buffer(11)]],
    device const uint* parent_histogram [[buffer(12)]],
    device const HistSubtract* subtraction [[buffer(13)]],
    device atomic_uint* node_cut [[buffer(14)]],
    device const Split* inherited [[buffer(15)]],
    constant ScreenParams& sp [[buffer(16)]],
    uint2 block [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]]) {
  uint cat_idx = block.x, node = block.y;
  uint num_cat = p.padding1;
  if (cat_idx >= num_cat || node >= p.nodes) return;
  uint feature = cat_features[cat_idx];
  uint count = counts[feature];
  if (count < p.max_cat_to_onehot) return;
  ulong index = ulong(node) * p.cols + feature;
  bool cat_conc = (sp.inherit & kScreenCatConcurrent) != 0u;
  ulong out_idx = cat_conc ? (ulong(node) * num_cat + cat_idx) : index;
  ulong bins_stride = ulong(p.bins + 1u) * 4u;
  long2 bin_val(0);
  if (Mode == kScreenRoot) {
    ulong offset = index * bins_stride;
    if (tid < count) bin_val = load_hist_int(histogram, offset + ulong(tid) * 4u);
  } else {
    HistSubtract sub = subtraction[node >> 1];
    bool derived = (node == sub.other);
    uint built_slot = (sp.inherit & kScreenPairSlots) ? (sub.built >> 1) : sub.built;
    ulong built_off = (ulong(built_slot) * p.cols + feature) * bins_stride;
    if (derived) {
      ulong parent_off = (ulong(sub.parent) * p.cols + feature) * bins_stride;
      ulong out_off = index * bins_stride;
      if (tid < count) {
        ulong w = ulong(tid) * 4u;
        bin_val = load_hist_int(parent_histogram, parent_off + w) - load_hist_int(histogram, built_off + w);
        if (!cat_conc && Mode == kScreenSubtracted)
          *reinterpret_cast<device uint4*>(histogram + out_off + w) = as_type<uint4>(bin_val);
      }
      if (!cat_conc && !Dense && Mode == kScreenSubtracted && tid == 0) {
        ulong mw = ulong(p.bins) * 4u;
        long2 miss = load_hist_int(parent_histogram, parent_off + mw) - load_hist_int(histogram, built_off + mw);
        *reinterpret_cast<device uint4*>(histogram + out_off + mw) = as_type<uint4>(miss);
      }
    } else if (tid < count) {
      bin_val = load_hist_int(histogram, built_off + ulong(tid) * 4u);
    }
  }
  threadgroup long2 tg_bins[256];
  threadgroup long2 group_sums[8];
  threadgroup float2 sort_buf[256];
  threadgroup ushort tg_sorted_bin[256];
  threadgroup ushort tg_rank[256];
  threadgroup float warp_gain[8];
  threadgroup uint warp_order[8];
  threadgroup uint warp_tid[8];
  threadgroup uint tg_cut_key[4];

  tg_bins[tid] = bin_val;
  long2 total_int;
  if (Mode != kScreenRoot || p.use_parent_sums) {
    total_int = node_sums[node];
  } else if (Dense && p.padding0) {
    total_int = screen_root_total(scales, p);
  } else {
    long2 pref = histogram_prefix(bin_val, lane);
    if (lane == 31u) group_sums[warp] = pref;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    long2 present;
    (void)histogram_group_scan(group_sums, warp, lane, present);
    total_int = Dense ? present : (present + load_hist_int(histogram, index * bins_stride + ulong(p.bins) * 4u));
  }
  float2 scale = scales[p.group];
  ulong dest = (ulong(node) * num_cat + cat_idx) * p.bins;
  if (!allowed[index]) {
    if (tid == 0) {
      float3 stats = (Mode != kScreenRoot && (sp.inherit & 1u)) ?
          screen_inherited_parent<1>(total_int, scale, inherited + (node >> 1), bool(node & 1u)) :
          cat_parent_stats(total_int, scale, p);
      Split best = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, stats.x, stats.x, stats.y, stats.z};
      best.parent_weight = stats.x;
      output[out_idx] = best;
    }
    return;
  }
  float parent_lo = 0.0f, parent_hi = 0.0f;
  bool screen = screen_parent_gain<true>(total_int, scale, p, parent_lo, parent_hi);
  ScreenFastScale fs = make_screen_fast_scale(scale, p);
  bool node_cut_enabled = Mode != kScreenRoot && sp.node_cut;
  device atomic_uint* cell = node_cut_enabled ? node_cut + sp.cut_offset + node : node_cut;
  uint sort_n = count <= 32u ? 32u : count <= 64u ? 64u : count <= 128u ? 128u : 256u;
  float weight = INFINITY;
  if (tid < count) {
    auto sum = scalar_histogram_sum_fast(bin_val, scale);
    if (scalar_valid_hessian(sum.y, 0)) {
      if (!scalar_divide_float(sum.x ^ kCoxSign, sum.y, weight))
        weight = cox_float_result(cox_divide_bits(sum.x ^ kCoxSign, sum.y));
    } else {
      weight = 0.0f;
    }
  }
  float2 val = cat_bitonic_sort(float2(weight, float(tid)), sort_buf, tid, sort_n);
  if (tid < sort_n) {
    uint sbin = uint(val.y);
    tg_sorted_bin[tid] = ushort(sbin);
    if (tid < count) tg_rank[sbin] = ushort(tid);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint steps = max(1u, min(count, p.max_cat_threshold)) - 1u;
  long2 part0 = tid < steps ? tg_bins[tg_sorted_bin[tid]] : long2(0);
  long2 p0 = histogram_prefix(part0, lane);
  if (lane == 31u) group_sums[warp] = p0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  long2 dummy0;
  long2 right0 = histogram_group_scan(group_sums, warp, lane, dummy0) + p0;
  long2 part1 = tid < steps ? tg_bins[tg_sorted_bin[count - 1u - tid]] : long2(0);
  long2 p1 = histogram_prefix(part1, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 31u) group_sums[warp] = p1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  long2 dummy1;
  long2 left1 = histogram_group_scan(group_sums, warp, lane, dummy1) + p1;
  uint cls0 = kScreenInvalid, cls1 = kScreenInvalid;
  float hi0 = -INFINITY, hi1 = -INFINITY, lower = -INFINITY;
  if (tid < steps) {
    float lo = 0.0f, hi = 0.0f;
    cls0 = screen ? screen_candidate_fast<true>(total_int - right0, right0, scale, fs,
                                                parent_lo, parent_hi, p, lo, hi)
                  : kScreenUncertain;
    if (cls0 == kScreenValid) { hi0 = hi; lower = lo; }
    cls1 = screen ? screen_candidate_fast<true>(left1, total_int - left1, scale, fs,
                                                parent_lo, parent_hi, p, lo, hi)
                  : kScreenUncertain;
    if (cls1 == kScreenValid) { hi1 = hi; lower = max(lower, lo); }
  }
  float wlo = simd_max(lower);
  if (lane == 0u) warp_gain[warp] = wlo;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float local_cutoff = simd_max(lane < 8u ? warp_gain[lane] : -INFINITY);
  if (node_cut_enabled && tid == 0u) {
    uint key = atomic_load_explicit(cell, memory_order_relaxed);
    uint lkey = local_cutoff > -INFINITY ? fp32_order_key(screen_safe_cutoff(local_cutoff)) : 0u;
    if (lkey > key) key = max(lkey, atomic_fetch_max_explicit(cell, lkey, memory_order_relaxed));
    tg_cut_key[0] = key;
  }
  if (node_cut_enabled) threadgroup_barrier(mem_flags::mem_threadgroup);
  float cutoff = local_cutoff;
  if (node_cut_enabled) cutoff = max(cutoff, screen_decode_key(tg_cut_key[0]));
  cutoff = cutoff > -INFINITY ? screen_safe_cutoff(cutoff) : cutoff;
  bool surv0 = cls0 == kScreenUncertain || (cls0 == kScreenValid && hi0 >= cutoff);
  bool surv1 = cls1 == kScreenUncertain || (cls1 == kScreenValid && hi1 >= cutoff);
  uint wsurv = simd_sum(uint(surv0) + uint(surv1));
  if (lane == 0u) warp_order[warp] = wsurv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint total_surv = simd_sum(lane < 8u ? warp_order[lane] : 0u);
  if (!total_surv) {
    if (tid == 0u) {
      if (cutoff > -INFINITY) {
        Split losing = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0};
        output[out_idx] = losing;
      } else {
        float3 stats = (Mode != kScreenRoot && (sp.inherit & 1u)) ?
            screen_inherited_parent<1>(total_int, scale, inherited + (node >> 1), bool(node & 1u)) :
            cat_parent_stats(total_int, scale, p);
        Split best = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, stats.x, stats.x, stats.y, stats.z};
        best.parent_weight = stats.x;
        best.split_type = 1u;
        best.category_begin = uint(dest);
        output[out_idx] = best;
      }
    }
    return;
  }
  if (tid == 0u) {
    float3 stats = (Mode != kScreenRoot && (sp.inherit & 1u)) ?
        screen_inherited_parent<1>(total_int, scale, inherited + (node >> 1), bool(node & 1u)) :
        cat_parent_stats(total_int, scale, p);
    tg_cut_key[1] = as_type<uint>(stats.x);
    tg_cut_key[2] = as_type<uint>(stats.y);
    tg_cut_key[3] = as_type<uint>(stats.z);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float3 node_stats(as_type<float>(tg_cut_key[1]), as_type<float>(tg_cut_key[2]), as_type<float>(tg_cut_key[3]));
  Split best = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, node_stats.x, node_stats.x, node_stats.y, node_stats.z};
  best.parent_weight = node_stats.x;
  uint order = 0xffffffffu, chosen = 0u;
  if (surv0 || surv1) {
    for (uint pass = 0u; pass < 2u; ++pass) {
      if (!(pass ? surv1 : surv0)) continue;
      long2 l = pass ? left1 : (total_int - right0);
      long2 r = pass ? (total_int - left1) : right0;
      float previous = best.gain;
      screen_exact<1>(best, l, r, scale, 0.0f, uint(!pass), feature, p);
      if (best.gain > previous) {
        order = pass ? (steps + tid) : tid;
        chosen = pass ? (count - 1u - tid) : (tid + 1u);
      }
    }
  }
  float wmax = simd_max(best.gain);
  uint worder = simd_min(best.gain == wmax ? order : 0xffffffffu);
  uint wlane = simd_min(best.gain == wmax && order == worder ? lane : 0xffffffffu);
  if (lane == wlane) {
    warp_gain[warp] = wmax;
    warp_order[warp] = worder;
    warp_tid[warp] = tid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0) {
    float g = lane < 8u ? warp_gain[lane] : -INFINITY;
    uint o = lane < 8u ? warp_order[lane] : 0xffffffffu;
    uint t = lane < 8u ? warp_tid[lane] : 0xffffffffu;
    float gmax = simd_max(g);
    uint gmin_o = simd_min(g == gmax ? o : 0xffffffffu);
    uint gwin = simd_min(g == gmax && o == gmin_o ? t : 0xffffffffu);
    if (lane == 0) warp_tid[0] = gwin == 0xffffffffu ? 0u : gwin;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != warp_tid[0]) return;
  if (chosen) {
    uint written = 0u;
    for (uint b = 0; b < count; ++b) if (tg_rank[b] < chosen) {
      uint code = uint(cuts[ulong(feature) * p.bins + b]);
      if (!written || cand_categories[dest + written - 1u] != code)
        cand_categories[dest + written++] = code;
    }
    best.category_count = written;
  }
  best.split_type = 1u;
  best.category_begin = uint(dest);
  output[out_idx] = best;
}

#define CAT_ONEHOT_INST(name, mode, dense) \
  template [[host_name(name)]] kernel void evaluate_splits_cat_onehot<mode, dense>( \
      device uint*, device const float2*, device const float*, device const uint*, \
      device const int*, device const float2*, device const uchar*, device Split*, \
      device uint*, device const long2*, device const uint*, constant SplitParams&, \
      device const uint*, device const HistSubtract*, device atomic_uint*, device const Split*, \
      constant ScreenParams&, uint2, uint);
CAT_ONEHOT_INST("evaluate_splits_cat_onehot_root_dense", kScreenRoot, true)
CAT_ONEHOT_INST("evaluate_splits_cat_onehot_root_missing", kScreenRoot, false)
CAT_ONEHOT_INST("evaluate_splits_cat_onehot_subtracted_dense", kScreenSubtracted, true)
CAT_ONEHOT_INST("evaluate_splits_cat_onehot_subtracted_missing", kScreenSubtracted, false)
CAT_ONEHOT_INST("evaluate_splits_cat_onehot_terminal_dense", kScreenTerminal, true)
CAT_ONEHOT_INST("evaluate_splits_cat_onehot_terminal_missing", kScreenTerminal, false)
#undef CAT_ONEHOT_INST

#define CAT_PART_INST(name, mode, dense) \
  template [[host_name(name)]] kernel void evaluate_splits_cat_partition<mode, dense>( \
      device uint*, device const float2*, device const float*, device const uint*, \
      device const int*, device const float2*, device const uchar*, device Split*, \
      device uint*, device const long2*, device const uint*, constant SplitParams&, \
      device const uint*, device const HistSubtract*, device atomic_uint*, device const Split*, \
      constant ScreenParams&, uint2, uint, uint, uint);
CAT_PART_INST("evaluate_splits_cat_part_root_dense", kScreenRoot, true)
CAT_PART_INST("evaluate_splits_cat_part_root_missing", kScreenRoot, false)
CAT_PART_INST("evaluate_splits_cat_part_subtracted_dense", kScreenSubtracted, true)
CAT_PART_INST("evaluate_splits_cat_part_subtracted_missing", kScreenSubtracted, false)
CAT_PART_INST("evaluate_splits_cat_part_terminal_dense", kScreenTerminal, true)
CAT_PART_INST("evaluate_splits_cat_part_terminal_missing", kScreenTerminal, false)
#undef CAT_PART_INST
