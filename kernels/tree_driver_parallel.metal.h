// Parallel form of the fused controller. Expansion runs in one threadgroup
// over a frontier of at most kTreeDriverSlots slots; the next level's
// parameters and indirect arguments are still prepared by thread zero.
//
// Count created sibling pairs in the low 16 bits and pairs needing further
// evaluation in the high 16. Both counts fit the bounded frontier. One prefix
// scan gives stable node IDs and a compact frontier, so terminal pairs never
// consume column samples in the next level.
//
// Errors: the first node or capacity error in slot order stops exactly the
// writes that the serial loop stops (a slot failing the capacity check still
// records its evaluated history first). The state, including the unchanged
// node count after an error, equals the serial state.
//
// Flags: initialization no longer clears every node. Apply zeroes both
// children's flags when it creates them, and every evaluated node overwrites
// its own flag. The host reads flags only for created nodes, so it observes
// the same values without a serial clear of up to 2047 entries.

kernel void tree_driver_init_prepare_parallel(device TreeDriverState* state [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device IntPair* sums [[buffer(2)]],
    device uint* counts [[buffer(3)]],
    device uint* offsets [[buffer(4)]],
    device uint* flags [[buffer(5)]],
    device SplitParams* split [[buffer(6)]],
    device HistogramPlanParams* histogram [[buffer(7)]],
    device PartitionParams* partition [[buffer(8)]],
    device uint* parent_count [[buffer(9)]],
    device TreeDriverDispatch* plan_histogram_args [[buffer(10)]],
    device TreeDriverDispatch* histogram_args [[buffer(11)]],
    device TreeDriverDispatch* plan_partition_args [[buffer(12)]],
    device TreeDriverDispatch* partition_args [[buffer(13)]],
    device TreeDriverDispatch* partition_scan_args [[buffer(14)]],
    device TreeDriverDispatch* evaluate_args [[buffer(15)]],
    device TreeDriverDispatch* select_args [[buffer(16)]],
    device TreeDriverDispatch* subtract_args [[buffer(17)]],
    device ulong* zero_bytes [[buffer(18)]],
    device TreeDriverDispatch* zero_args [[buffer(19)]],
    device const uint* sampled_count [[buffer(20)]],
    constant TreeDriverParams& p [[buffer(21)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid) return;
  TreeDriverState local_state{1, 1, 0, 0};
  ids[0] = 0;
  sums[0] = IntPair{0, 0};
  counts[0] = (p.control_flags & kTreeDriverSampledRows) ? sampled_count[0] : p.partition.rows;
  offsets[0] = 0;
  flags[0] = 0;
  tree_driver_fused_prepare(local_state, split, histogram, partition, parent_count, plan_histogram_args, histogram_args, plan_partition_args, partition_args, partition_scan_args, evaluate_args, select_args, subtract_args, zero_bytes, zero_args, p);
  state[0] = local_state;
}

kernel void tree_driver_apply_prepare_parallel(device TreeDriverState* state [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const Split* best [[buffer(2)]],
    device const uint* counts [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],
    device Split* history [[buffer(5)]],
    device uint* flags [[buffer(6)]],
    device uint* next_ids [[buffer(7)]],
    device IntPair* next_sums [[buffer(8)]],
    device Split* selected_splits [[buffer(9)]],
    device uint* selected_counts [[buffer(10)]],
    device uint* selected_offsets [[buffer(11)]],
    device int2* selected_children [[buffer(12)]],
    device uint* parent_histograms [[buffer(13)]],
    device SplitParams* split [[buffer(14)]],
    device HistogramPlanParams* histogram [[buffer(15)]],
    device PartitionParams* partition [[buffer(16)]],
    device uint* parent_count [[buffer(17)]],
    device TreeDriverDispatch* plan_histogram_args [[buffer(18)]],
    device TreeDriverDispatch* histogram_args [[buffer(19)]],
    device TreeDriverDispatch* plan_partition_args [[buffer(20)]],
    device TreeDriverDispatch* partition_args [[buffer(21)]],
    device TreeDriverDispatch* partition_scan_args [[buffer(22)]],
    device TreeDriverDispatch* evaluate_args [[buffer(23)]],
    device TreeDriverDispatch* select_args [[buffer(24)]],
    device TreeDriverDispatch* subtract_args [[buffer(25)]],
    device ulong* zero_bytes [[buffer(26)]],
    device TreeDriverDispatch* zero_args [[buffer(27)]],
    constant TreeDriverParams& p [[buffer(28)]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  // Bit 31 marks an accepted slot; the low bits hold its exclusive rank.
  threadgroup uint ranks[kTreeDriverSlots];
  threadgroup uint totals[32];
  // Smallest 2 * slot + (capacity error), or all ones without an error.
  threadgroup atomic_uint first_error;
  TreeDriverState local_state = state[0];
  uint frontier = local_state.frontier_count, depth = local_state.depth, created = local_state.node_count;
  // The host bounds every frontier by the slot capacity; never index past it.
  bool overflow = !local_state.error && frontier > kTreeDriverSlots;
  bool active = !local_state.error && !overflow;
  if (!tid) atomic_store_explicit(&first_error, 0xffffffffu, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint accepted = 0;
  for (uint base = 0; active && base < frontier; base += threads) {
    uint slot = base + tid;
    bool expand = false, evaluate = false;
    if (slot < frontier) {
      // Match Driver::Pop, including gain equality at min_split_loss.
      device const Split* best_slot = best + slot;
      float gain = best_slot->gain;
      expand = best_slot->feature >= 0 && gain > 0.0f &&
               fp32_greater_equal(gain, p.min_gain) && depth < p.max_depth;
      evaluate = expand && depth + 1 < p.max_depth &&
                 max(best_slot->left_h, best_slot->right_h) >= 2.0f * p.split.min_child_weight;
    }
    uint increment = uint(expand) + (uint(evaluate) << 16);
    uint rank = simd_prefix_exclusive_sum(increment);
    uint sum = simd_sum(increment);
    if (!lane) totals[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint chunk = 0;
    rank += accepted;
    for (uint i = 0; i < groups; ++i) {
      uint total = totals[i];
      if (i < group) rank += total;
      chunk += total;
    }
    if (slot < frontier) {
      ranks[slot] = rank | (uint(expand) << 31) | (uint(evaluate) << 30);
      // The serial loop's `created` value when it reaches this slot.
      uint id = ids[slot], position = created + 2 * (rank & 0xffffu), error = 0xffffffffu;
      if (id >= position || id >= p.node_capacity) error = 2 * slot;
      else if (expand && (position > p.node_capacity || p.node_capacity - position < 2)) error = 2 * slot + 1;
      if (error != 0xffffffffu) atomic_fetch_min_explicit(&first_error, error, memory_order_relaxed);
    }
    accepted += chunk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint error = atomic_load_explicit(&first_error, memory_order_relaxed);
  for (uint slot = tid; active && slot < frontier && slot <= error / 2; slot += threads) {
    uint id = ids[slot];
    if (slot == error / 2) {
      if (error & 1) {
        history[id] = best[slot];
        flags[id] = kTreeDriverEvaluated;
      }
      break;
    }
    uint packed = ranks[slot], rank = packed & 0xffffu;
    bool expand = packed >> 31;
    Split split = best[slot];
    history[id] = split;
    flags[id] = expand ? kTreeDriverEvaluated | kTreeDriverExpanded : kTreeDriverEvaluated;
    if (!expand) continue;
    uint left = created + 2 * rank;
    flags[left] = 0;
    flags[left + 1] = 0;
    // Terminal children are created but never evaluated. Their inherited
    // covers, leaves and base weights must survive the host replay untouched.
    if (!(packed & (1u << 30))) continue;
    rank = (packed >> 16) & 0x3fffu;
    uint child = 2 * rank;
    next_ids[child] = left;
    next_ids[child + 1] = left + 1;
    next_sums[child] = split.left_sum;
    next_sums[child + 1] = split.right_sum;
    selected_splits[rank] = split;
    selected_counts[rank] = counts[slot];
    selected_offsets[rank] = offsets[slot];
    selected_children[rank] = int2(int(child), int(child + 1));
    // Retain the source slot before compacting selected parents. Subtraction
    // reads the previous level's original histogram layout.
    parent_histograms[rank] = slot;
  }
  // Every thread has read the incoming state before thread zero replaces it.
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (tid) return;
  // Always retire the current frontier, even if the tree has already stopped.
  local_state.frontier_count = 0;
  local_state.depth = depth + 1;
  if (overflow) local_state.error = kTreeDriverCapacityError;
  else if (active && error != 0xffffffffu)
    local_state.error = error & 1 ? kTreeDriverCapacityError : kTreeDriverNodeError;
  else if (active) {
    local_state.node_count = created + 2 * (accepted & 0xffffu);
    local_state.frontier_count = 2 * (accepted >> 16);
  }
  tree_driver_fused_prepare(local_state, split, histogram, partition, parent_count, plan_histogram_args, histogram_args, plan_partition_args, partition_args, partition_scan_args, evaluate_args, select_args, subtract_args, zero_bytes, zero_args, p);
  state[0] = local_state;
}

// Fused deferred split selection + parallel apply/prepare in one threadgroup
// for small-to-medium frontiers (eliminates the inter-kernel barrier and the
// global memory round-trip through best[]). Buffer 2 binds candidates directly.
kernel void tree_driver_select_apply_prepare_parallel(device TreeDriverState* state [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const Split* candidates [[buffer(2)]],
    device const uint* counts [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],
    device Split* history [[buffer(5)]],
    device uint* flags [[buffer(6)]],
    device uint* next_ids [[buffer(7)]],
    device IntPair* next_sums [[buffer(8)]],
    device Split* selected_splits [[buffer(9)]],
    device uint* selected_counts [[buffer(10)]],
    device uint* selected_offsets [[buffer(11)]],
    device int2* selected_children [[buffer(12)]],
    device uint* parent_histograms [[buffer(13)]],
    device SplitParams* split [[buffer(14)]],
    device HistogramPlanParams* histogram [[buffer(15)]],
    device PartitionParams* partition [[buffer(16)]],
    device uint* parent_count [[buffer(17)]],
    device TreeDriverDispatch* plan_histogram_args [[buffer(18)]],
    device TreeDriverDispatch* histogram_args [[buffer(19)]],
    device TreeDriverDispatch* plan_partition_args [[buffer(20)]],
    device TreeDriverDispatch* partition_args [[buffer(21)]],
    device TreeDriverDispatch* partition_scan_args [[buffer(22)]],
    device TreeDriverDispatch* evaluate_args [[buffer(23)]],
    device TreeDriverDispatch* select_args [[buffer(24)]],
    device TreeDriverDispatch* subtract_args [[buffer(25)]],
    device ulong* zero_bytes [[buffer(26)]],
    device TreeDriverDispatch* zero_args [[buffer(27)]],
    device const float* cuts [[buffer(28)]],
    device const uint* cut_counts [[buffer(29)]],
    constant TreeDriverParams& p [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  // The fused selector is used only through level five (32 slots).
  threadgroup uint chosen_feat[kTreeSelectSlots], chosen_bin[kTreeSelectSlots];
  static_assert(kTreeSelectSlots <= 32, "The selected frontier must fit in one SIMD group.");
  TreeDriverState local_state = state[0];
  uint frontier = local_state.frontier_count, depth = local_state.depth, created = local_state.node_count;
  bool overflow = !local_state.error && frontier > kTreeSelectSlots;
  bool active = !local_state.error && !overflow;
  bool plan = p.control_flags & kTreeDriverPlanPartitions;
  bool preselected = p.control_flags & kTreeDriverPreselected;
  uint stride = preselected ? 1u : p.split.cols;
  if (active) {
    for (uint slot = group; slot < frontier; slot += groups) {
      device const Split* row = candidates + ulong(slot) * stride;
      uint chosen = 0;
      if (!preselected) {
        float gain = -INFINITY;
        uint feature = 0xffffffffu;
        for (uint f = lane; f < stride; f += 32) {
          float other = row[f].gain;
          if (other > gain || (other == gain && f < feature)) { gain = other; feature = f; }
        }
        float maximum = simd_max(gain);
        chosen = simd_min(gain == maximum ? feature : 0xffffffffu);
        if (chosen == 0xffffffffu || isnan(row[0].gain)) chosen = 0;
      }
      if (!lane) chosen_feat[slot] = chosen;
      if (plan) {
        // The matrix certified sorted cuts. Use the first cut matching
        // the float predicate, just as plan_partitions_parallel_bins does.
        int feature = row[chosen].feature;
        uint match = 0xffffffffu;
        if (feature >= 0 && !row[chosen].split_type) {
          uint n = cut_counts[feature];
          auto column = cuts + ulong(feature) * p.split.bins;
          float threshold = row[chosen].threshold;
          for (uint k = lane; k + 1 < n; k += 32)
            if (fp32_equal(column[k], threshold)) match = min(match, k);
        }
        match = simd_min(match);
        if (!lane) chosen_bin[slot] = match;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Feature selection needs one SIMD group per node, but all selected
  // nodes fit in a single group. It can assign sibling IDs, compact the
  // frontier and resolve the first error entirely with SIMD collectives.
  if (group) return;
  uint slot = lane;
  bool valid = active && slot < frontier;
  uint id = 0;
  Split best_val;
  bool expand = false, evaluate = false;
  if (valid) {
    id = ids[slot];
    best_val = candidates[ulong(slot) * stride + chosen_feat[slot]];
    expand = best_val.feature >= 0 && best_val.gain > 0.0f &&
             fp32_greater_equal(best_val.gain, p.min_gain) && depth < p.max_depth;
    evaluate = expand && depth + 1 < p.max_depth &&
               max(best_val.left_h, best_val.right_h) >= 2.0f * p.split.min_child_weight;
  }
  uint increment = uint(expand) + (uint(evaluate) << 16);
  uint rank = simd_prefix_exclusive_sum(increment);
  uint accepted = simd_sum(increment);
  uint left = created + 2 * (rank & 0xffffu);
  uint error = 0xffffffffu;
  if (valid) {
    if (id >= left || id >= p.node_capacity) error = 2 * slot;
    else if (expand && (left > p.node_capacity || p.node_capacity - left < 2)) error = 2 * slot + 1;
  }
  error = simd_min(error);
  uint first = 0, tiles = 0, total_tiles = 0;
  if (plan) {
    uint ptile = (p.partition.padding & kPartitionTile512) ? 512u : 256u;
    uint count = evaluate ? counts[slot] : 0;
    tiles = count / ptile + uint(count % ptile != 0);
    first = simd_prefix_exclusive_sum(tiles);
    total_tiles = simd_sum(tiles);
  }
  if (valid && 2 * slot < error) {
    // A capacity error still records evaluation, without creating children.
    expand = expand && 2 * slot + 1 < error;
    history[id] = best_val;
    flags[id] = expand ? kTreeDriverEvaluated | kTreeDriverExpanded : kTreeDriverEvaluated;
    if (expand) {
      flags[left] = 0;
      flags[left + 1] = 0;
      if (evaluate) {
        uint selected = rank >> 16, child = 2 * selected;
        next_ids[child] = left;
        next_ids[child + 1] = left + 1;
        next_sums[child] = best_val.left_sum;
        next_sums[child + 1] = best_val.right_sum;
        selected_splits[selected] = best_val;
        if (plan) {
          // Reuse the three unused planner input bindings for its outputs:
          // the next bank's cursors, cut indices and partition segments.
          selected_counts[child] = selected_counts[child + 1] = 0;
          selected_offsets[selected] = chosen_bin[slot];
          uint begin = offsets[slot];
          reinterpret_cast<device PartitionSegment*>(selected_children)[selected] =
              PartitionSegment{begin, begin + counts[slot], first, first + tiles, child, child + 1};
        } else {
          selected_counts[selected] = counts[slot];
          selected_offsets[selected] = offsets[slot];
          selected_children[selected] = int2(int(child), int(child + 1));
        }
        parent_histograms[selected] = slot;
      }
    }
  }
  if (tid) return;
  local_state.frontier_count = 0;
  local_state.depth = depth + 1;
  if (overflow) local_state.error = kTreeDriverCapacityError;
  else if (active && error != 0xffffffffu)
    local_state.error = error & 1 ? kTreeDriverCapacityError : kTreeDriverNodeError;
  else if (active) {
    local_state.node_count = created + 2 * (accepted & 0xffffu);
    local_state.frontier_count = 2 * (accepted >> 16);
  }
  tree_driver_fused_prepare(local_state, split, histogram, partition, parent_count, plan_histogram_args, histogram_args, plan_partition_args, partition_args, partition_scan_args, evaluate_args, select_args, subtract_args, zero_bytes, zero_args, p);
  if (plan && !local_state.error) {
    partition[0].padding |= kPartitionImplicitTiles;
    partition_args[0].x = total_tiles;
  }
  state[0] = local_state;
}

// Only expanded nodes need the cover recomputed from the two child
// Hessians. Their original parent weights are retained by the model.
kernel void tree_driver_applied_statistics(device const TreeDriverState* state [[buffer(0)]],
                                           device Split* history [[buffer(1)]],
                                           device const uint* flags [[buffer(2)]],
                                           device const float2* scales [[buffer(3)]],
                                           constant TreeDriverParams& p [[buffer(4)]],
                                           uint id [[thread_position_in_grid]]) {
  TreeDriverState result = state[0];
  if (result.error || id >= result.node_count || id >= p.node_capacity) return;
  if (!id && (p.control_flags & kTreeDriverDenseRoot)) return;
  if (!(flags[id] & kTreeDriverExpanded)) return;
  history[id].applied_parent_hessian = split_parent_cover(history[id], scales[p.split.group].y);
}

// Fast 2-level warp-parallel lookup of the first sorted cut matching threshold
// from pre-loaded Split words (O(1) with zero device reads when Split::reserved
// carries a tagged bin_cut).
inline uint tree_driver_find_bin_cut_from_words(int feature, uint split_type, uint res,
                                                float threshold, device const float* cuts,
                                                device const uint* cut_counts,
                                                uint bins_stride, uint lane) {
  if (feature < 0 || split_type) return 0xffffffffu;
  if ((res & kSplitBinCutMask) == kSplitBinCutTag) return res & 0xffffu;
  if (res == kSplitBinCutNone) return 0xffffffffu;
  uint n = cut_counts[uint(feature)];
  if (n <= 1u) return 0xffffffffu;
  device const float* column = cuts + ulong(uint(feature)) * bins_stride;
  if (n <= 32u) {
    uint match = (lane + 1u < n && fp32_equal(column[lane], threshold)) ? lane : 0xffffffffu;
    return simd_min(match);
  }
  if (n <= 1024u) {
    uint blocks = (n + 31u) >> 5;
    bool lt = false;
    if (lane < blocks) {
      float hi = column[min((lane + 1u) * 32u - 1u, n - 1u)];
      lt = fp32_less(hi, threshold);
    }
    uint block = popcount(uint(simd_vote::vote_t(simd_ballot(lt))));
    if (block >= blocks) return 0xffffffffu;
    uint k = block * 32u + lane;
    uint match = (k + 1u < n && fp32_equal(column[k], threshold)) ? k : 0xffffffffu;
    return simd_min(match);
  }
  uint match = 0xffffffffu;
  for (uint k = lane; k + 1u < n; k += 32u)
    if (fp32_equal(column[k], threshold)) match = min(match, k);
  return simd_min(match);
}

inline uint tree_driver_find_bin_cut_warp(device const Split* s, device const float* cuts,
                                          device const uint* cut_counts,
                                          uint bins_stride, uint lane) {
  int feature = s->feature;
  uint split_type = s->split_type;
  if (feature < 0 || split_type) return 0xffffffffu;
  uint res = as_type<uint>(s->reserved);
  if ((res & kSplitBinCutMask) == kSplitBinCutTag) return res & 0xffffu;
  if (res == kSplitBinCutNone) return 0xffffffffu;
  return tree_driver_find_bin_cut_from_words(feature, split_type, res, s->threshold,
                                             cuts, cut_counts, bins_stride, lane);
}

// Scalar O(1) fast path + binary-search fallback for 1-thread-per-slot loops.
inline uint tree_driver_find_bin_cut_scalar(int feature, uint split_type, uint res,
                                            float threshold, device const float* cuts,
                                            device const uint* cut_counts,
                                            uint bins_stride) {
  if (feature < 0 || split_type) return 0xffffffffu;
  if ((res & kSplitBinCutMask) == kSplitBinCutTag) return res & 0xffffu;
  if (res == kSplitBinCutNone) return 0xffffffffu;
  uint n = cut_counts[uint(feature)];
  if (n <= 1u) return 0xffffffffu;
  device const float* column = cuts + ulong(uint(feature)) * bins_stride;
  uint lo = 0u, hi = n;
  while (lo < hi) {
    uint mid = (lo + hi) >> 1;
    if (fp32_less(column[mid], threshold)) lo = mid + 1u;
    else hi = mid;
  }
  return (lo + 1u < n && fp32_equal(column[lo], threshold)) ? lo : 0xffffffffu;
}

// Vectorized 6 x 16B (96B) Split load/store helpers for Apple Silicon.
struct SplitU4 { uint4 w0, w1, w2, w3, w4, w5; };

inline SplitU4 tree_driver_load_split_u4(device const Split* src) {
  device const uint4* p = reinterpret_cast<device const uint4*>(src);
  return SplitU4{p[0], p[1], p[2], p[3], p[4], p[5]};
}

inline void tree_driver_store_split_u4(device Split* dst, SplitU4 v) {
  device uint4* p = reinterpret_cast<device uint4*>(dst);
  p[0] = v.w0; p[1] = v.w1; p[2] = v.w2;
  p[3] = v.w3; p[4] = v.w4; p[5] = v.w5;
}

inline uint tree_driver_child_max_count_lh(long lh, long rh, uint parent_count,
                                           device const float2* scales,
                                           constant TreeDriverParams& p) {
  if (scales && p.split.padding0) {
    GradCert cert = reinterpret_cast<device const GradCert*>(scales + p.split.padding0)[p.split.group];
    uint uhi = cert.or_h_hi;
    if (cert.unit_mismatch == 0u && cert.or_h_lo == 0u && uhi != 0u && (uhi & (uhi - 1u)) == 0u) {
      uint ushift = 32u + (31u - clz(uhi));
      uint lc = lh > 0 ? uint(ulong(lh) >> ushift) : 0u;
      uint rc = rh > 0 ? uint(ulong(rh) >> ushift) : 0u;
      return min(parent_count, max(lc, rc));
    }
  }
  return parent_count;
}

// Contiguous-control-block init kernel: fuses node_cut & fused_state clears
// and parallel TreeDriverControlBlock preparation into one launch.
kernel void tree_driver_init_prepare_block(device TreeDriverState* state [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device IntPair* sums [[buffer(2)]],
    device uint* counts [[buffer(3)]],
    device uint* offsets [[buffer(4)]],
    device uint* flags [[buffer(5)]],
    device TreeDriverControlBlock* ctrl [[buffer(6)]],
    device const uint* sampled_count [[buffer(7)]],
    device uint* node_cut [[buffer(8)]],
    device uint* fused_state [[buffer(9)]],
    constant TreeDriverParams& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  if (p.control_flags & kTreeDriverClearNodeCut) {
    uint cut_len = 1u << p.max_depth;
    for (uint i = tid; i < cut_len; i += threads) node_cut[i] = 0u;
  }
  if (p.control_flags & kTreeDriverClearFusedState) {
    uint sync_len = 8u + (1u << p.max_depth);
    for (uint i = tid; i < sync_len; i += threads)
      fused_state[i] = (i == 3u || i == 4u || i == 6u || i == 7u) ? 1u : 0u;
  }
  if (tid < 23u) {
    TreeDriverState local_state{1, 1, 0, 0};
    if (tid == 0) {
      ids[0] = 0;
      sums[0] = IntPair{0, 0};
      counts[0] = (p.control_flags & kTreeDriverSampledRows) ? sampled_count[0] : p.partition.rows;
      offsets[0] = 0;
      flags[0] = 0;
      state[0] = local_state;
    }
    tree_driver_prepare_block<true>(local_state, ctrl, p, tid);
  }
}

// Fused quantize_gradients (single group) + tree_driver_init_prepare_block
// (+ optional tree_rows_init when kTreeDriverInitRows is set).
// Block 0 performs the tree control/node_cut/fused_state init with zero
// cross-TG synchronization needed (consumed only by subsequent dispatches).
kernel void quantize_gradients_and_tree_init(
    device const Pair* gradient [[buffer(0)]],
    device const float2* scales [[buffer(1)]],
    device long2* output [[buffer(2)]],
    device TreeDriverState* state [[buffer(3)]],
    device uint* ids [[buffer(4)]],
    device IntPair* sums [[buffer(5)]],
    device uint* counts [[buffer(6)]],
    device uint* offsets [[buffer(7)]],
    device uint* flags [[buffer(8)]],
    device TreeDriverControlBlock* ctrl [[buffer(9)]],
    device uint* node_cut [[buffer(10)]],
    device uint* fused_state [[buffer(11)]],
    device uint* rows [[buffer(12)]],
    constant QuantizeTreeInitParams& qip [[buffer(13)]],
    uint block [[threadgroup_position_in_grid]],
    uint grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constant GradientParams& gp = qip.grad;
  constant TreeDriverParams& tp = qip.tree;
  threadgroup uint4 warp_stats[8 * 2];
  threadgroup uint warp_flags[8];
  threadgroup ulong2 warp_sums[8];
  uint rpt = ((gp.rows + grid - 1u) / grid + 255u) & ~255u;
  uint begin = block * rpt;
  uint end = min(begin + rpt, gp.rows);
  float2 scale = scales[0];
  long qh0 = gp.rows ? long(rint(gradient[0].h * scale.y)) : 0;
  ulong mag_g = 0, or_g = 0, mag_h = 0, or_h = 0;
  ulong2 row_sum(0);
  bool abs_diff = false, unit_diff = false, non_floor = false;
  bool init_rows = (tp.control_flags & kTreeDriverInitRows) != 0u;
  bool skip_l2 = (gp.flags & kGradientSkipLong2) != 0u;
  bool pair_plane = (gp.flags & kGradientRoundedPairPlane) != 0u;
  bool scalar_plane = (gp.flags & kGradientRoundedPlane) != 0u;
  auto rounded_f2 = reinterpret_cast<device float2*>(output + ulong(gp.rows));
  auto rounded_f1 = reinterpret_cast<device float*>(output + ulong(gp.rows));
  for (uint row = begin + tid; row < end; row += 256u) {
    if (init_rows) rows[row] = row;
    Pair value = gradient[row];
    float rounded = rint(value.g * scale.x);
    long qg = long(rounded);
    float rounded_h = rint(value.h * scale.y);
    long qh = long(rounded_h);
    if (pair_plane) rounded_f2[row] = float2(rounded, rounded_h);
    else if (scalar_plane) rounded_f1[row] = rounded;
    if (!skip_l2 || row == 0u) output[row] = long2(qg, qh);
    ulong ug = as_type<ulong>(qg), uh = as_type<ulong>(qh);
    row_sum += ulong2(ug, uh);
    ulong mg = qg < 0 ? (0ul - ug) : ug;
    ulong mh = qh < 0 ? (0ul - uh) : uh;
    mag_g = max(mag_g, mg);
    mag_h = max(mag_h, mh);
    or_g |= ug;
    or_h |= uh;
    bool ad = (qh < 0) || (uh != mg);
    abs_diff = abs_diff || ad;
    non_floor = non_floor || (ad && (uh < mg || uh > 511u));
    unit_diff = unit_diff || (qh != qh0);
  }
  uint4 max_lh = simd_max(uint4(uint(mag_g), uint(mag_g >> 32), uint(mag_h), uint(mag_h >> 32)));
  uint4 or_lh = simd_or(uint4(uint(or_g), uint(or_g >> 32), uint(or_h), uint(or_h >> 32)));
  uint wf = (simd_any(abs_diff) ? 1u : 0u) | (simd_any(unit_diff) ? 2u : 0u) |
            (simd_any(non_floor) ? 4u : 0u);
  uint lane = tid & 31u;
  ulong2 wsum = histogram_simd_total<false>(row_sum);
  if (lane == 0u) {
    uint w = (tid >> 5) * 2u;
    warp_stats[w + 0u] = max_lh;
    warp_stats[w + 1u] = or_lh;
    warp_flags[tid >> 5] = wf;
    warp_sums[tid >> 5] = wsum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    uint4 tg_max = simd_max(tid < 8u ? warp_stats[tid * 2u] : uint4(0));
    uint4 tg_or = simd_or(tid < 8u ? warp_stats[tid * 2u + 1u] : uint4(0));
    uint tg_flags = simd_or(tid < 8u ? warp_flags[tid] : 0u);
    ulong2 tg_sum = histogram_simd_total<false>(tid < 8u ? warp_sums[tid] : ulong2(0));
    if (tid == 0u) {
      auto cert = reinterpret_cast<device atomic_uint*>(const_cast<device float2*>(scales) + 1u);
      if (tg_max.x || tg_max.y) {
        atomic_fetch_max_explicit(cert + 0, tg_max.x, memory_order_relaxed);
        atomic_fetch_max_explicit(cert + 1, tg_max.y, memory_order_relaxed);
        atomic_fetch_or_explicit(cert + 2, tg_or.x, memory_order_relaxed);
        atomic_fetch_or_explicit(cert + 3, tg_or.y, memory_order_relaxed);
      }
      if (tg_max.z || tg_max.w) {
        atomic_fetch_max_explicit(cert + 4, tg_max.z, memory_order_relaxed);
        atomic_fetch_max_explicit(cert + 5, tg_max.w, memory_order_relaxed);
        atomic_fetch_or_explicit(cert + 6, tg_or.z, memory_order_relaxed);
        atomic_fetch_or_explicit(cert + 7, tg_or.w, memory_order_relaxed);
      }
      if (tg_flags & 1u) atomic_fetch_or_explicit(cert + 8, (tg_flags & 4u) ? 3u : 1u, memory_order_relaxed);
      if (tg_flags & 2u) atomic_store_explicit(cert + 9, 1u, memory_order_relaxed);
      if (tg_sum.x) add64(cert + 12, as_type<long>(tg_sum.x));
      if (tg_sum.y) add64(cert + 14, as_type<long>(tg_sum.y));
    }
  }
  if (block == 0u) {
    if (tp.control_flags & kTreeDriverClearNodeCut) {
      uint cut_len = 1u << tp.max_depth;
      for (uint i = tid; i < cut_len; i += 256u) node_cut[i] = 0u;
    }
    if (tp.control_flags & kTreeDriverClearFusedState) {
      uint sync_len = 8u + (1u << tp.max_depth);
      for (uint i = tid; i < sync_len; i += 256u)
        fused_state[i] = (i == 3u || i == 4u || i == 6u || i == 7u) ? 1u : 0u;
    }
    if (tid < 23u) {
      TreeDriverState local_state{1, 1, 0, 0};
      if (tid == 0u) {
        ids[0] = 0;
        sums[0] = IntPair{0, 0};
        counts[0] = tp.partition.rows;
        offsets[0] = 0;
        flags[0] = 0;
        state[0] = local_state;
      }
      tree_driver_prepare_block<true>(local_state, ctrl, tp, tid);
    }
  }
}

// Contiguous-control-block parallel apply + prepare (supports >32 frontier
// slots, optional inline partition planning, and warp-coalesced 96B Split copies).
template <bool DynU64>
inline void tree_driver_apply_prepare_block_impl(device TreeDriverState* state,
    device const uint* ids,
    device const Split* best,
    device const uint* counts,
    device const uint* offsets,
    device Split* history,
    device uint* flags,
    device uint* next_ids,
    device IntPair* next_sums,
    device Split* selected_splits,
    device uint* selected_counts,
    device uint* selected_offsets,
    device int2* selected_children,
    device uint* parent_histograms,
    device TreeDriverControlBlock* ctrl,
    device const uint* cand_categories,
    device uint* history_categories,
    device const float2* scales,
    device const float* cuts,
    device const uint* cut_counts,
    constant TreeDriverParams& p,
    uint tid, uint threads, uint lane, uint group, uint groups,
    threadgroup uint* ranks, threadgroup uint* totals, threadgroup uint* tile_totals,
    threadgroup atomic_uint* first_error, threadgroup atomic_uint* max_child_atomic) {
  TreeDriverState local_state = state[0];
  uint frontier = local_state.frontier_count, depth = local_state.depth, created = local_state.node_count;
  uint prev_u64 = (DynU64 && depth) ? ctrl->level_u64 : 0u;
  bool overflow = !local_state.error && frontier > kTreeDriverSlots;
  bool active = !local_state.error && !overflow;
  bool plan = (p.control_flags & kTreeDriverPlanPartitions) != 0;
  bool plan_tasks = (p.control_flags & kTreeDriverPlanPartitionTasks) != 0;
  uint pshift = (!plan_tasks && (p.partition.padding & kPartitionTile512)) ? 9u : 8u;
  uint pmask = (1u << pshift) - 1u;
  uint max_parents = max(1u, (p.node_capacity + 1u) >> 3);
  if (!tid) {
    atomic_store_explicit(first_error, 0xffffffffu, memory_order_relaxed);
    if (DynU64) atomic_store_explicit(max_child_atomic, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint accepted = 0u, total_tiles = 0u;
  for (uint base = 0u; active && base < frontier; base += threads) {
    uint slot = base + tid;
    bool expand = false, evaluate = false;
    uint tiles = 0u, pcnt = 0u;
    if (slot < frontier) {
      device const Split* best_slot = best + slot;
      float gain = best_slot->gain;
      expand = best_slot->feature >= 0 && gain > 0.0f &&
               fp32_greater_equal(gain, p.min_gain) && depth < p.max_depth;
      evaluate = expand && depth + 1u < p.max_depth &&
                 max(best_slot->left_h, best_slot->right_h) >= 2.0f * p.split.min_child_weight;
      if (plan && evaluate) {
        pcnt = counts[slot];
        tiles = (pcnt + pmask) >> pshift;
      }
    }
    uint increment = uint(expand) + (uint(evaluate) << 16);
    uint rank = simd_prefix_exclusive_sum(increment);
    uint sum = simd_sum(increment);
    uint trank = plan ? simd_prefix_exclusive_sum(tiles) : 0u;
    uint tsum = plan ? simd_sum(tiles) : 0u;
    if (!lane) {
      totals[group] = sum;
      if (plan) tile_totals[group] = tsum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint chunk = 0u, tchunk = 0u;
    rank += accepted;
    trank += total_tiles;
    for (uint i = 0u; i < groups; ++i) {
      uint total = totals[i];
      if (i < group) rank += total;
      chunk += total;
      if (plan) {
        uint tt = tile_totals[i];
        if (i < group) trank += tt;
        tchunk += tt;
      }
    }
    if (slot < frontier) {
      ranks[slot] = rank | (uint(expand) << 31) | (uint(evaluate) << 30);
      if (plan && evaluate) {
        uint sel = rank >> 16;
        if (sel < max_parents) {
          uint poff = offsets[slot], child = 2u * sel;
          reinterpret_cast<device PartitionSegment*>(selected_children)[sel] =
              PartitionSegment{poff, poff + pcnt, trank, trank + tiles, child, child + 1u};
        }
      }
      uint id = ids[slot], position = created + 2u * (rank & 0xffffu), error = 0xffffffffu;
      if (id >= position || id >= p.node_capacity) error = 2u * slot;
      else if (expand && (position > p.node_capacity || p.node_capacity - position < 2u)) error = 2u * slot + 1u;
      if (error != 0xffffffffu) atomic_fetch_min_explicit(first_error, error, memory_order_relaxed);
    }
    accepted += chunk;
    total_tiles += tchunk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint error = atomic_load_explicit(first_error, memory_order_relaxed);
  bool has_cat = (p.control_flags & kTreeDriverCategorical) != 0;
  uint local_max_child = 0u;
  // 1-thread-per-slot vectorized 6 x uint4 Split copy + O(1) tagged bin-cut fast path.
  for (uint slot = tid; active && slot < frontier && slot <= error / 2u; slot += threads) {
    uint id = ids[slot];
    SplitU4 v = tree_driver_load_split_u4(best + slot);
    if (has_cat && v.w3.x) {
      uint ccnt = v.w3.z;
      if (ccnt) {
        ulong dst = ulong(id) * p.split.bins;
        for (uint c = 0u; c < ccnt; ++c)
          history_categories[dst + c] = cand_categories[v.w3.y + c];
        v.w3.y = uint(dst);
      }
    }
    if (slot == error / 2u) {
      if (error & 1u) {
        tree_driver_store_split_u4(history + id, v);
        flags[id] = kTreeDriverEvaluated;
      }
      break;
    }
    uint packed = ranks[slot], rank = packed & 0xffffu;
    bool expand = (packed >> 31) != 0u;
    bool evaluate = (packed & (1u << 30)) != 0u;
    uint bcut = 0xffffffffu;
    if (plan && !plan_tasks) {
      int feat = int(v.w1.z);
      if (feat >= 0 && !v.w3.x) {
        bcut = tree_driver_find_bin_cut_scalar(feat, v.w3.x, v.w0.z, as_type<float>(v.w0.y),
                                               cuts, cut_counts, p.split.bins);
        v.w0.z = (bcut != 0xffffffffu) ? (kSplitBinCutTag | bcut) : kSplitBinCutNone;
      }
    }
    tree_driver_store_split_u4(history + id, v);
    flags[id] = expand ? (kTreeDriverEvaluated | kTreeDriverExpanded) : kTreeDriverEvaluated;
    if (!expand) continue;
    uint left = created + 2u * rank;
    flags[left] = 0u;
    flags[left + 1u] = 0u;
    if (!evaluate) continue;
    uint sel = (packed >> 16) & 0x3fffu;
    uint child = 2u * sel;
    next_ids[child] = left;
    next_ids[child + 1u] = left + 1u;
    device uint4* ns = reinterpret_cast<device uint4*>(next_sums + child);
    ns[0] = v.w4;
    ns[1] = v.w5;
    tree_driver_store_split_u4(selected_splits + sel, v);
    parent_histograms[sel] = slot;
    if (plan) {
      selected_counts[child] = 0u;
      selected_counts[child + 1u] = 0u;
      if (!plan_tasks) selected_offsets[sel] = bcut;
    } else {
      selected_counts[sel] = counts[slot];
      selected_offsets[sel] = offsets[slot];
      selected_children[sel] = int2(int(child), int(child + 1u));
    }
    if (DynU64) {
      uint pcnt = counts[slot];
      long lh = as_type<long>((ulong(v.w4.w) << 32) | ulong(v.w4.z));
      long rh = as_type<long>((ulong(v.w5.w) << 32) | ulong(v.w5.z));
      local_max_child = max(local_max_child, tree_driver_child_max_count_lh(lh, rh, pcnt, scales, p));
    }
  }
  if (DynU64) {
    uint wmax = simd_max(local_max_child);
    if (!lane && wmax)
      atomic_fetch_max_explicit(max_child_atomic, wmax, memory_order_relaxed);
  }
  if (plan_tasks) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (active && error == 0xffffffffu && total_tiles > 0u) {
      uint num_parents = accepted >> 16;
      device uint4* tasks4 = reinterpret_cast<device uint4*>(selected_offsets);
      device const PartitionSegment* segs = reinterpret_cast<device const PartitionSegment*>(selected_children);
      if (num_parents == 1u) {
        PartitionSegment seg = segs[0];
        for (uint t = tid; t < total_tiles; t += threads) {
          uint row_off = t * 256u;
          tasks4[t] = uint4(seg.begin + row_off, min(seg.begin + row_off + 256u, seg.end), 0u, 0u);
        }
      } else {
        for (uint t = tid; t < total_tiles; t += threads) {
          uint lo = 0u, hi = num_parents;
          while (lo < hi) {
            uint mid = (lo + hi) >> 1;
            if (segs[mid].task_end <= t) lo = mid + 1u; else hi = mid;
          }
          PartitionSegment seg = segs[lo];
          uint row_off = (t - seg.task_begin) * 256u;
          tasks4[t] = uint4(seg.begin + row_off, min(seg.begin + row_off + 256u, seg.end), lo, lo);
        }
      }
    }
  } else if (DynU64) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid >= (DynU64 ? 23u : 15u)) return;
  local_state.frontier_count = 0u;
  local_state.depth = depth + 1u;
  if (overflow) local_state.error = kTreeDriverCapacityError;
  else if (active && error != 0xffffffffu)
    local_state.error = (error & 1u) ? kTreeDriverCapacityError : kTreeDriverNodeError;
  else if (active) {
    local_state.node_count = created + 2u * (accepted & 0xffffu);
    local_state.frontier_count = 2u * (accepted >> 16);
  }
  if (DynU64) {
    uint max_child = atomic_load_explicit(max_child_atomic, memory_order_relaxed);
    TreeDriverU64State u64s = tree_driver_eval_u64(true, local_state.depth,
                                                   local_state.error ? 0u : local_state.frontier_count,
                                                   prev_u64, max_child, scales, p);
    tree_driver_prepare_block<true>(local_state, ctrl, p, tid, plan, total_tiles, u64s);
  } else {
    tree_driver_prepare_block<false>(local_state, ctrl, p, tid, plan, total_tiles);
  }
  if (tid == 0u) state[0] = local_state;
}

kernel void tree_driver_apply_prepare_block(device TreeDriverState* state [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const Split* best [[buffer(2)]],
    device const uint* counts [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],
    device Split* history [[buffer(5)]],
    device uint* flags [[buffer(6)]],
    device uint* next_ids [[buffer(7)]],
    device IntPair* next_sums [[buffer(8)]],
    device Split* selected_splits [[buffer(9)]],
    device uint* selected_counts [[buffer(10)]],
    device uint* selected_offsets [[buffer(11)]],
    device int2* selected_children [[buffer(12)]],
    device uint* parent_histograms [[buffer(13)]],
    device TreeDriverControlBlock* ctrl [[buffer(14)]],
    device const uint* cand_categories [[buffer(15)]],
    device uint* history_categories [[buffer(16)]],
    device const float* cuts [[buffer(17)]],
    device const uint* cut_counts [[buffer(18)]],
    constant TreeDriverParams& p [[buffer(19)]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  threadgroup uint ranks[kTreeDriverSlots];
  threadgroup uint totals[32];
  threadgroup uint tile_totals[32];
  threadgroup atomic_uint first_error;
  tree_driver_apply_prepare_block_impl<false>(state, ids, best, counts, offsets, history, flags,
      next_ids, next_sums, selected_splits, selected_counts, selected_offsets, selected_children,
      parent_histograms, ctrl, cand_categories, history_categories, nullptr, cuts, cut_counts, p,
      tid, threads, lane, group, groups, ranks, totals, tile_totals, &first_error, nullptr);
}

kernel void tree_driver_apply_prepare_block_u64(device TreeDriverState* state [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const Split* best [[buffer(2)]],
    device const uint* counts [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],
    device Split* history [[buffer(5)]],
    device uint* flags [[buffer(6)]],
    device uint* next_ids [[buffer(7)]],
    device IntPair* next_sums [[buffer(8)]],
    device Split* selected_splits [[buffer(9)]],
    device uint* selected_counts [[buffer(10)]],
    device uint* selected_offsets [[buffer(11)]],
    device int2* selected_children [[buffer(12)]],
    device uint* parent_histograms [[buffer(13)]],
    device TreeDriverControlBlock* ctrl [[buffer(14)]],
    device const uint* cand_categories [[buffer(15)]],
    device uint* history_categories [[buffer(16)]],
    device const float2* scales [[buffer(17)]],
    device const float* cuts [[buffer(18)]],
    device const uint* cut_counts [[buffer(19)]],
    constant TreeDriverParams& p [[buffer(20)]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  threadgroup uint ranks[kTreeDriverSlots];
  threadgroup uint totals[32];
  threadgroup uint tile_totals[32];
  threadgroup atomic_uint first_error;
  threadgroup atomic_uint max_child_atomic;
  tree_driver_apply_prepare_block_impl<true>(state, ids, best, counts, offsets, history, flags,
      next_ids, next_sums, selected_splits, selected_counts, selected_offsets, selected_children,
      parent_histograms, ctrl, cand_categories, history_categories, scales, cuts, cut_counts, p,
      tid, threads, lane, group, groups, ranks, totals, tile_totals, &first_error, &max_child_atomic);
}

// Lean contiguous-control-block fused select + apply + prepare (<=32 slots, cols < 128).
// 128 B TG SRAM, 1 barrier, zero Phase-1 candidates reads, O(1) tagged bin-cut
// from in-register SplitU4, and 6 x uint4 vectorized Split loads/stores.
kernel void tree_driver_select_apply_prepare_block(device TreeDriverState* state [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const Split* candidates [[buffer(2)]],
    device const uint* counts [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],
    device Split* history [[buffer(5)]],
    device uint* flags [[buffer(6)]],
    device uint* next_ids [[buffer(7)]],
    device IntPair* next_sums [[buffer(8)]],
    device Split* selected_splits [[buffer(9)]],
    device uint* selected_counts [[buffer(10)]],
    device uint* selected_offsets [[buffer(11)]],
    device int2* selected_children [[buffer(12)]],
    device uint* parent_histograms [[buffer(13)]],
    device TreeDriverControlBlock* ctrl [[buffer(14)]],
    device const float* cuts [[buffer(15)]],
    device const uint* cut_counts [[buffer(16)]],
    device const float* cand_gains [[buffer(17)]],
    device const uint* cand_categories [[buffer(18)]],
    device uint* history_categories [[buffer(19)]],
    constant TreeDriverParams& p [[buffer(20)]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  threadgroup uint chosen_feat[kTreeSelectSlots];
  static_assert(kTreeSelectSlots <= 32, "The selected frontier must fit in one SIMD group.");
  TreeDriverState local_state = state[0];
  uint frontier = local_state.frontier_count, depth = local_state.depth, created = local_state.node_count;
  bool overflow = !local_state.error && frontier > kTreeSelectSlots;
  bool active = !local_state.error && !overflow;
  bool plan = (p.control_flags & kTreeDriverPlanPartitions) != 0;
  bool preselected = (p.control_flags & kTreeDriverPreselected) != 0;
  bool compact_gains = (p.control_flags & kTreeDriverCompactGains) != 0;
  bool has_cat = (p.control_flags & kTreeDriverCategorical) != 0;
  uint stride = preselected ? 1u : p.split.cols;
  if (active) {
    for (uint slot = group; slot < frontier; slot += groups) {
      device const Split* row = candidates + ulong(slot) * stride;
      uint chosen = 0u;
      if (!preselected) {
        float gain = -INFINITY;
        uint feature = 0xffffffffu;
        if (compact_gains) {
          device const float* grow = cand_gains + ulong(slot) * stride;
          for (uint f = lane; f < stride; f += 32u) {
            float other = grow[f];
            if (other > gain || (other == gain && f < feature)) { gain = other; feature = f; }
          }
        } else {
          for (uint f = lane; f < stride; f += 32u) {
            float other = row[f].gain;
            if (other > gain || (other == gain && f < feature)) { gain = other; feature = f; }
          }
        }
        float maximum = simd_max(gain);
        chosen = simd_min(gain == maximum ? feature : 0xffffffffu);
        if (!lane && (chosen == 0xffffffffu || isnan(compact_gains ? cand_gains[ulong(slot) * stride] : row[0].gain)))
          chosen = 0u;
      }
      if (!lane) chosen_feat[slot] = chosen;
      if (has_cat) {
        uint cfeat = simd_broadcast_first(chosen);
        if (row[cfeat].split_type) {
          uint id = ids[slot];
          if (id < p.node_capacity) {
            uint ccnt = min(row[cfeat].category_count, p.split.bins);
            uint cbegin = row[cfeat].category_begin;
            ulong dst = ulong(id) * p.split.bins;
            for (uint c = lane; c < ccnt; c += 32u)
              history_categories[dst + c] = cand_categories[cbegin + c];
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group) return;
  uint slot = lane;
  bool valid = active && slot < frontier;
  uint id = 0u;
  uint bcut = 0xffffffffu;
  SplitU4 v{};
  bool expand = false, evaluate = false;
  if (valid) {
    id = ids[slot];
    v = tree_driver_load_split_u4(candidates + ulong(slot) * stride + chosen_feat[slot]);
    if (has_cat && v.w3.x && id < p.node_capacity)
      v.w3.y = uint(ulong(id) * p.split.bins);
    int feat = int(v.w1.z);
    if (plan && feat >= 0 && !v.w3.x) {
      bcut = tree_driver_find_bin_cut_scalar(feat, v.w3.x, v.w0.z, as_type<float>(v.w0.y),
                                             cuts, cut_counts, p.split.bins);
      v.w0.z = (bcut != 0xffffffffu) ? (kSplitBinCutTag | bcut) : kSplitBinCutNone;
    }
    float gain = as_type<float>(v.w0.x);
    float lh = as_type<float>(v.w0.w);
    float rh = as_type<float>(v.w1.y);
    expand = feat >= 0 && gain > 0.0f &&
             fp32_greater_equal(gain, p.min_gain) && depth < p.max_depth;
    evaluate = expand && depth + 1u < p.max_depth &&
               max(lh, rh) >= 2.0f * p.split.min_child_weight;
  }
  uint increment = uint(expand) + (uint(evaluate) << 16);
  uint rank = simd_prefix_exclusive_sum(increment);
  uint accepted = simd_sum(increment);
  uint left = created + 2u * (rank & 0xffffu);
  uint error = 0xffffffffu;
  if (valid) {
    if (id >= left || id >= p.node_capacity) error = 2u * slot;
    else if (expand && (left > p.node_capacity || p.node_capacity - left < 2u)) error = 2u * slot + 1u;
  }
  error = simd_min(error);
  uint first = 0u, tiles = 0u, total_tiles = 0u;
  if (plan) {
    uint pshift = (p.partition.padding & kPartitionTile512) ? 9u : 8u;
    uint count = evaluate ? counts[slot] : 0u;
    tiles = (count + ((1u << pshift) - 1u)) >> pshift;
    first = simd_prefix_exclusive_sum(tiles);
    total_tiles = simd_sum(tiles);
  }
  if (valid && 2u * slot < error) {
    expand = expand && 2u * slot + 1u < error;
    tree_driver_store_split_u4(history + id, v);
    flags[id] = expand ? (kTreeDriverEvaluated | kTreeDriverExpanded) : kTreeDriverEvaluated;
    if (expand) {
      flags[left] = 0u;
      flags[left + 1u] = 0u;
      if (evaluate) {
        uint selected = rank >> 16, child = 2u * selected;
        next_ids[child] = left;
        next_ids[child + 1u] = left + 1u;
        device uint4* ns = reinterpret_cast<device uint4*>(next_sums + child);
        ns[0] = v.w4;
        ns[1] = v.w5;
        tree_driver_store_split_u4(selected_splits + selected, v);
        uint pcnt = counts[slot], poff = offsets[slot];
        if (plan) {
          selected_counts[child] = selected_counts[child + 1u] = 0u;
          selected_offsets[selected] = bcut;
          reinterpret_cast<device PartitionSegment*>(selected_children)[selected] =
              PartitionSegment{poff, poff + pcnt, first, first + tiles, child, child + 1u};
        } else {
          selected_counts[selected] = pcnt;
          selected_offsets[selected] = poff;
          selected_children[selected] = int2(int(child), int(child + 1u));
        }
        parent_histograms[selected] = slot;
      }
    }
  }
  if (lane < 15u) {
    local_state.frontier_count = 0u;
    local_state.depth = depth + 1u;
    if (overflow) local_state.error = kTreeDriverCapacityError;
    else if (active && error != 0xffffffffu)
      local_state.error = (error & 1u) ? kTreeDriverCapacityError : kTreeDriverNodeError;
    else if (active) {
      local_state.node_count = created + 2u * (accepted & 0xffffu);
      local_state.frontier_count = 2u * (accepted >> 16);
    }
    tree_driver_prepare_block<false>(local_state, ctrl, p, lane, plan, total_tiles);
    if (lane == 0u) state[0] = local_state;
  }
}

// Extended compile-time-specialized fused select + apply + prepare for wide
// multi-warp reduction (cols >= 128), concurrent categorical merge, GPU-dynamic
// 8B u64 control transitions, and/or inline CSR partition task planning.
template <bool Wide, bool CatSep, bool DynU64, bool PlanTasks = false>
inline void tree_driver_select_apply_prepare_ext(device TreeDriverState* state,
    device const uint* ids,
    device const Split* candidates,
    device const uint* counts,
    device const uint* offsets,
    device Split* history,
    device uint* flags,
    device uint* next_ids,
    device IntPair* next_sums,
    device Split* selected_splits,
    device uint* selected_counts,
    device uint* selected_offsets,
    device int2* selected_children,
    device uint* parent_histograms,
    device TreeDriverControlBlock* ctrl,
    device const float* cuts,
    device const uint* cut_counts,
    device const float* cand_gains,
    device const uint* cand_categories,
    device uint* history_categories,
    device const float2* scales,
    device const Split* cat_candidates,
    device const uint* cat_features,
    constant TreeDriverParams& p,
    uint lane, uint group, uint groups,
    threadgroup uint* chosen_feat,
    threadgroup uint* tg_seg_begin, threadgroup uint* tg_seg_count, threadgroup uint* tg_seg_end,
    threadgroup uint* tg_hdr,
    threadgroup float* warp_gain, threadgroup uint* warp_key, threadgroup uint* warp_src) {
  TreeDriverState local_state = state[0];
  uint frontier = local_state.frontier_count, depth = local_state.depth, created = local_state.node_count;
  bool overflow = !local_state.error && frontier > kTreeSelectSlots;
  bool active = !local_state.error && !overflow;
  bool plan = (p.control_flags & kTreeDriverPlanPartitions) != 0;
  bool preselected = (p.control_flags & kTreeDriverPreselected) != 0;
  bool compact_gains = (p.control_flags & kTreeDriverCompactGains) != 0;
  bool has_cat = (p.control_flags & kTreeDriverCategorical) != 0;
  uint num_cat = p.split.padding1;
  uint stride = preselected ? 1u : p.split.cols;
  if (active) {
    if (Wide && !preselected && frontier > 0u && groups >= 2u * frontier && stride >= 128u) {
      uint wpn = groups / frontier;
      uint slot = group / wpn;
      uint sub = group - slot * wpn;
      uint step = wpn * 32u;
      if (slot < frontier) {
        device const Split* row = candidates + ulong(slot) * stride;
        float gain = -INFINITY;
        uint bkey = 0xffffffffu, bsrc = 0u;
        if (compact_gains) {
          device const float* grow = cand_gains + ulong(slot) * stride;
          if ((stride & 3u) == 0u) {
            device const float4* grow4 = reinterpret_cast<device const float4*>(grow);
            uint cols4 = stride >> 2;
            for (uint f4 = sub * 32u + lane; f4 < cols4; f4 += step) {
              float4 v = grow4[f4];
              uint bf = f4 << 2;
              uint k0 = CatSep ? ((bf << 1) | 1u) : bf;
              if (v.x > gain || (v.x == gain && k0 < bkey)) { gain = v.x; bkey = k0; bsrc = bf; }
              uint k1 = CatSep ? (((bf + 1u) << 1) | 1u) : (bf + 1u);
              if (v.y > gain || (v.y == gain && k1 < bkey)) { gain = v.y; bkey = k1; bsrc = bf + 1u; }
              uint k2 = CatSep ? (((bf + 2u) << 1) | 1u) : (bf + 2u);
              if (v.z > gain || (v.z == gain && k2 < bkey)) { gain = v.z; bkey = k2; bsrc = bf + 2u; }
              uint k3 = CatSep ? (((bf + 3u) << 1) | 1u) : (bf + 3u);
              if (v.w > gain || (v.w == gain && k3 < bkey)) { gain = v.w; bkey = k3; bsrc = bf + 3u; }
            }
          } else {
            for (uint f = sub * 32u + lane; f < stride; f += step) {
              float other = grow[f];
              uint k = CatSep ? ((f << 1) | 1u) : f;
              if (other > gain || (other == gain && k < bkey)) { gain = other; bkey = k; bsrc = f; }
            }
          }
        } else {
          for (uint f = sub * 32u + lane; f < stride; f += step) {
            float other = row[f].gain;
            uint k = CatSep ? ((f << 1) | 1u) : f;
            if (other > gain || (other == gain && k < bkey)) { gain = other; bkey = k; bsrc = f; }
          }
        }
        if (CatSep) {
          device const Split* crow = cat_candidates + ulong(slot) * num_cat;
          for (uint c = sub * 32u + lane; c < num_cat; c += step) {
            float other = crow[c].gain;
            uint k = cat_features[c] << 1;
            if (other > gain || (other == gain && k < bkey)) { gain = other; bkey = k; bsrc = 0x80000000u | c; }
          }
        }
        float wmax = simd_max(gain);
        uint wkey = simd_min(gain == wmax ? bkey : 0xffffffffu);
        uint wsrc = CatSep ? simd_min((gain == wmax && bkey == wkey) ? bsrc : 0xffffffffu) : wkey;
        if (!lane) {
          warp_gain[group] = wmax;
          warp_key[group] = wkey;
          if (CatSep) warp_src[group] = wsrc;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (slot < frontier && sub == 0u) {
        device const Split* row = candidates + ulong(slot) * stride;
        float g = lane < wpn ? warp_gain[slot * wpn + lane] : -INFINITY;
        uint k = lane < wpn ? warp_key[slot * wpn + lane] : 0xffffffffu;
        uint s = (CatSep && lane < wpn) ? warp_src[slot * wpn + lane] : k;
        float maximum = simd_max(g);
        uint mink = simd_min(g == maximum ? k : 0xffffffffu);
        uint chosen = CatSep ? simd_min((g == maximum && k == mink) ? s : 0xffffffffu) : mink;
        if (!lane) {
          bool f0_cat = CatSep && num_cat > 0u && cat_features[0] == 0u;
          bool f0_nan = isnan(f0_cat ? cat_candidates[ulong(slot) * num_cat].gain
                                     : (compact_gains ? cand_gains[ulong(slot) * stride] : row[0].gain));
          if (chosen == 0xffffffffu || f0_nan) chosen = f0_cat ? 0x80000000u : 0u;
          chosen_feat[slot] = chosen;
        }
        if (has_cat) {
          uint cfeat = simd_broadcast_first(chosen);
          device const Split* win_ptr = (CatSep && (cfeat & 0x80000000u))
              ? (cat_candidates + ulong(slot) * num_cat + (cfeat & 0x7fffffffu))
              : (row + cfeat);
          if (win_ptr->split_type) {
            uint id = ids[slot];
            if (id < p.node_capacity) {
              uint ccnt = min(win_ptr->category_count, p.split.bins);
              uint cbegin = win_ptr->category_begin;
              ulong dst = ulong(id) * p.split.bins;
              for (uint c = lane; c < ccnt; c += 32u)
                history_categories[dst + c] = cand_categories[cbegin + c];
            }
          }
        }
      }
    } else {
      for (uint slot = group; slot < frontier; slot += groups) {
        device const Split* row = candidates + ulong(slot) * stride;
        uint chosen = 0u;
        if (!preselected) {
          float gain = -INFINITY;
          uint bkey = 0xffffffffu, bsrc = 0u;
          if (compact_gains) {
            device const float* grow = cand_gains + ulong(slot) * stride;
            if (Wide && stride >= 128u && (stride & 3u) == 0u) {
              device const float4* grow4 = reinterpret_cast<device const float4*>(grow);
              uint cols4 = stride >> 2;
              for (uint f4 = lane; f4 < cols4; f4 += 32u) {
                float4 v = grow4[f4];
                uint bf = f4 << 2;
                uint k0 = CatSep ? ((bf << 1) | 1u) : bf;
                if (v.x > gain || (v.x == gain && k0 < bkey)) { gain = v.x; bkey = k0; bsrc = bf; }
                uint k1 = CatSep ? (((bf + 1u) << 1) | 1u) : (bf + 1u);
                if (v.y > gain || (v.y == gain && k1 < bkey)) { gain = v.y; bkey = k1; bsrc = bf + 1u; }
                uint k2 = CatSep ? (((bf + 2u) << 1) | 1u) : (bf + 2u);
                if (v.z > gain || (v.z == gain && k2 < bkey)) { gain = v.z; bkey = k2; bsrc = bf + 2u; }
                uint k3 = CatSep ? (((bf + 3u) << 1) | 1u) : (bf + 3u);
                if (v.w > gain || (v.w == gain && k3 < bkey)) { gain = v.w; bkey = k3; bsrc = bf + 3u; }
              }
            } else {
              for (uint f = lane; f < stride; f += 32u) {
                float other = grow[f];
                uint k = CatSep ? ((f << 1) | 1u) : f;
                if (other > gain || (other == gain && k < bkey)) { gain = other; bkey = k; bsrc = f; }
              }
            }
          } else {
            for (uint f = lane; f < stride; f += 32u) {
              float other = row[f].gain;
              uint k = CatSep ? ((f << 1) | 1u) : f;
              if (other > gain || (other == gain && k < bkey)) { gain = other; bkey = k; bsrc = f; }
            }
          }
          if (CatSep) {
            device const Split* crow = cat_candidates + ulong(slot) * num_cat;
            for (uint c = lane; c < num_cat; c += 32u) {
              float other = crow[c].gain;
              uint k = cat_features[c] << 1;
              if (other > gain || (other == gain && k < bkey)) { gain = other; bkey = k; bsrc = 0x80000000u | c; }
            }
          }
          float maximum = simd_max(gain);
          uint mink = simd_min(gain == maximum ? bkey : 0xffffffffu);
          chosen = CatSep ? simd_min((gain == maximum && bkey == mink) ? bsrc : 0xffffffffu) : mink;
          if (!lane) {
            bool f0_cat = CatSep && num_cat > 0u && cat_features[0] == 0u;
            bool f0_nan = isnan(f0_cat ? cat_candidates[ulong(slot) * num_cat].gain
                                       : (compact_gains ? cand_gains[ulong(slot) * stride] : row[0].gain));
            if (chosen == 0xffffffffu || f0_nan) chosen = f0_cat ? 0x80000000u : 0u;
          }
        }
        if (!lane) chosen_feat[slot] = chosen;
        if (has_cat) {
          uint cfeat = simd_broadcast_first(chosen);
          device const Split* win_ptr = (CatSep && (cfeat & 0x80000000u))
              ? (cat_candidates + ulong(slot) * num_cat + (cfeat & 0x7fffffffu))
              : (row + cfeat);
          if (win_ptr->split_type) {
            uint id = ids[slot];
            if (id < p.node_capacity) {
              uint ccnt = min(win_ptr->category_count, p.split.bins);
              uint cbegin = win_ptr->category_begin;
              ulong dst = ulong(id) * p.split.bins;
              for (uint c = lane; c < ccnt; c += 32u)
                history_categories[dst + c] = cand_categories[cbegin + c];
            }
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!PlanTasks && group) return;
  if (group == 0u) {
    uint slot = lane;
    bool valid = active && slot < frontier;
    uint id = 0u;
    uint bcut = 0xffffffffu;
    SplitU4 v{};
    bool expand = false, evaluate = false;
    if (valid) {
      id = ids[slot];
      uint cf = chosen_feat[slot];
      device const Split* win_ptr = (CatSep && (cf & 0x80000000u))
          ? (cat_candidates + ulong(slot) * num_cat + (cf & 0x7fffffffu))
          : (candidates + ulong(slot) * stride + cf);
      v = tree_driver_load_split_u4(win_ptr);
      if (has_cat && v.w3.x && id < p.node_capacity)
        v.w3.y = uint(ulong(id) * p.split.bins);
      int feat = int(v.w1.z);
      if (!PlanTasks && plan && feat >= 0 && !v.w3.x) {
        bcut = tree_driver_find_bin_cut_scalar(feat, v.w3.x, v.w0.z, as_type<float>(v.w0.y),
                                               cuts, cut_counts, p.split.bins);
        v.w0.z = (bcut != 0xffffffffu) ? (kSplitBinCutTag | bcut) : kSplitBinCutNone;
      }
      float gain = as_type<float>(v.w0.x);
      float lh = as_type<float>(v.w0.w);
      float rh = as_type<float>(v.w1.y);
      expand = feat >= 0 && gain > 0.0f &&
               fp32_greater_equal(gain, p.min_gain) && depth < p.max_depth;
      evaluate = expand && depth + 1u < p.max_depth &&
                 max(lh, rh) >= 2.0f * p.split.min_child_weight;
    }
    uint increment = uint(expand) + (uint(evaluate) << 16);
    uint rank = simd_prefix_exclusive_sum(increment);
    uint accepted = simd_sum(increment);
    uint left = created + 2u * (rank & 0xffffu);
    uint error = 0xffffffffu;
    if (valid) {
      if (id >= left || id >= p.node_capacity) error = 2u * slot;
      else if (expand && (left > p.node_capacity || p.node_capacity - left < 2u)) error = 2u * slot + 1u;
    }
    error = simd_min(error);
    uint first = 0u, tiles = 0u, total_tiles = 0u;
    if (plan) {
      uint pshift = (!PlanTasks && (p.partition.padding & kPartitionTile512)) ? 9u : 8u;
      uint count = evaluate ? counts[slot] : 0u;
      tiles = (count + ((1u << pshift) - 1u)) >> pshift;
      first = simd_prefix_exclusive_sum(tiles);
      total_tiles = simd_sum(tiles);
    }
    uint child_max = 0u;
    if (valid && 2u * slot < error) {
      expand = expand && 2u * slot + 1u < error;
      tree_driver_store_split_u4(history + id, v);
      flags[id] = expand ? (kTreeDriverEvaluated | kTreeDriverExpanded) : kTreeDriverEvaluated;
      if (expand) {
        flags[left] = 0u;
        flags[left + 1u] = 0u;
        if (evaluate) {
          uint selected = rank >> 16, child = 2u * selected;
          next_ids[child] = left;
          next_ids[child + 1u] = left + 1u;
          device uint4* ns = reinterpret_cast<device uint4*>(next_sums + child);
          ns[0] = v.w4;
          ns[1] = v.w5;
          tree_driver_store_split_u4(selected_splits + selected, v);
          uint pcnt = counts[slot], poff = offsets[slot];
          if (DynU64) {
            long lh = as_type<long>((ulong(v.w4.w) << 32) | ulong(v.w4.z));
            long rh = as_type<long>((ulong(v.w5.w) << 32) | ulong(v.w5.z));
            child_max = tree_driver_child_max_count_lh(lh, rh, pcnt, scales, p);
          }
          if (plan) {
            selected_counts[child] = selected_counts[child + 1u] = 0u;
            if (PlanTasks) {
              tg_seg_begin[selected] = poff;
              tg_seg_count[selected] = pcnt;
              tg_seg_end[selected] = first + tiles;
            } else {
              selected_offsets[selected] = bcut;
            }
            reinterpret_cast<device PartitionSegment*>(selected_children)[selected] =
                PartitionSegment{poff, poff + pcnt, first, first + tiles, child, child + 1u};
          } else {
            selected_counts[selected] = pcnt;
            selected_offsets[selected] = poff;
            selected_children[selected] = int2(int(child), int(child + 1u));
          }
          parent_histograms[selected] = slot;
        }
      }
    }
    uint max_child = DynU64 ? simd_max(child_max) : 0u;
    uint prev_u64 = DynU64 ? simd_broadcast_first((lane == 0u && depth) ? ctrl->level_u64 : 0u) : 0u;
    if (lane < (DynU64 ? 23u : 15u)) {
      local_state.frontier_count = 0u;
      local_state.depth = depth + 1u;
      if (overflow) local_state.error = kTreeDriverCapacityError;
      else if (active && error != 0xffffffffu)
        local_state.error = (error & 1u) ? kTreeDriverCapacityError : kTreeDriverNodeError;
      else if (active) {
        local_state.node_count = created + 2u * (accepted & 0xffffu);
        local_state.frontier_count = 2u * (accepted >> 16);
      }
      if (DynU64) {
        TreeDriverU64State u64s = tree_driver_eval_u64(true, local_state.depth,
                                                       local_state.error ? 0u : local_state.frontier_count,
                                                       prev_u64, max_child, scales, p);
        tree_driver_prepare_block<true>(local_state, ctrl, p, lane, plan, total_tiles, u64s);
      } else {
        tree_driver_prepare_block<false>(local_state, ctrl, p, lane, plan, total_tiles);
      }
      if (lane == 0u) {
        state[0] = local_state;
        if (PlanTasks) {
          tg_hdr[0] = (!local_state.error && active) ? (accepted >> 16) : 0u;
          tg_hdr[1] = (!local_state.error && active) ? total_tiles : 0u;
        }
      }
    }
  }
  if (!PlanTasks) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint num_parents = tg_hdr[0], tot_tiles = tg_hdr[1];
  if (!tot_tiles) return;
  uint tid = group * 32u + lane, threads = groups * 32u;
  device uint4* tasks4 = reinterpret_cast<device uint4*>(selected_offsets);
  if (num_parents == 1u) {
    uint b = tg_seg_begin[0], cnt = tg_seg_count[0];
    for (uint t = tid; t < tot_tiles; t += threads) {
      uint row_off = t * 256u;
      tasks4[t] = uint4(b + row_off, b + min(row_off + 256u, cnt), 0u, 0u);
    }
  } else {
    for (uint t = tid; t < tot_tiles; t += threads) {
      uint lo = 0u, hi = num_parents;
      while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (tg_seg_end[mid] <= t) lo = mid + 1u; else hi = mid;
      }
      uint start = lo ? tg_seg_end[lo - 1u] : 0u;
      uint row_off = (t - start) * 256u;
      uint b = tg_seg_begin[lo], cnt = tg_seg_count[lo];
      tasks4[t] = uint4(b + row_off, b + min(row_off + 256u, cnt), lo, lo);
    }
  }
}

#define SELECT_APPLY_PREPARE_EXT_ARGS \
    device TreeDriverState* state [[buffer(0)]], \
    device const uint* ids [[buffer(1)]], \
    device const Split* candidates [[buffer(2)]], \
    device const uint* counts [[buffer(3)]], \
    device const uint* offsets [[buffer(4)]], \
    device Split* history [[buffer(5)]], \
    device uint* flags [[buffer(6)]], \
    device uint* next_ids [[buffer(7)]], \
    device IntPair* next_sums [[buffer(8)]], \
    device Split* selected_splits [[buffer(9)]], \
    device uint* selected_counts [[buffer(10)]], \
    device uint* selected_offsets [[buffer(11)]], \
    device int2* selected_children [[buffer(12)]], \
    device uint* parent_histograms [[buffer(13)]], \
    device TreeDriverControlBlock* ctrl [[buffer(14)]], \
    device const float* cuts [[buffer(15)]], \
    device const uint* cut_counts [[buffer(16)]], \
    device const float* cand_gains [[buffer(17)]], \
    device const uint* cand_categories [[buffer(18)]], \
    device uint* history_categories [[buffer(19)]], \
    device const float2* scales [[buffer(20)]], \
    device const Split* cat_candidates [[buffer(21)]], \
    device const uint* cat_features [[buffer(22)]], \
    constant TreeDriverParams& p [[buffer(23)]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint group [[simdgroup_index_in_threadgroup]], \
    uint groups [[simdgroups_per_threadgroup]]

kernel void tree_driver_select_apply_prepare_block_wide(SELECT_APPLY_PREPARE_EXT_ARGS) {
  threadgroup uint chosen_feat[kTreeSelectSlots];
  threadgroup float warp_gain[32];
  threadgroup uint warp_key[32];
  tree_driver_select_apply_prepare_ext<true, false, false, false>(
      state, ids, candidates, counts, offsets, history, flags, next_ids, next_sums,
      selected_splits, selected_counts, selected_offsets, selected_children, parent_histograms,
      ctrl, cuts, cut_counts, cand_gains, cand_categories, history_categories,
      scales, cat_candidates, cat_features, p, lane, group, groups,
      chosen_feat, nullptr, nullptr, nullptr, nullptr,
      warp_gain, warp_key, nullptr);
}

kernel void tree_driver_select_apply_prepare_block_csr(SELECT_APPLY_PREPARE_EXT_ARGS) {
  threadgroup uint chosen_feat[kTreeSelectSlots];
  threadgroup uint tg_seg_begin[kTreeSelectSlots];
  threadgroup uint tg_seg_count[kTreeSelectSlots];
  threadgroup uint tg_seg_end[kTreeSelectSlots];
  threadgroup uint tg_hdr[2];
  tree_driver_select_apply_prepare_ext<false, false, false, true>(
      state, ids, candidates, counts, offsets, history, flags, next_ids, next_sums,
      selected_splits, selected_counts, selected_offsets, selected_children, parent_histograms,
      ctrl, cuts, cut_counts, cand_gains, cand_categories, history_categories,
      scales, cat_candidates, cat_features, p, lane, group, groups,
      chosen_feat, tg_seg_begin, tg_seg_count, tg_seg_end, tg_hdr,
      nullptr, nullptr, nullptr);
}

kernel void tree_driver_select_apply_prepare_block_wide_csr(SELECT_APPLY_PREPARE_EXT_ARGS) {
  threadgroup uint chosen_feat[kTreeSelectSlots];
  threadgroup uint tg_seg_begin[kTreeSelectSlots];
  threadgroup uint tg_seg_count[kTreeSelectSlots];
  threadgroup uint tg_seg_end[kTreeSelectSlots];
  threadgroup uint tg_hdr[2];
  threadgroup float warp_gain[32];
  threadgroup uint warp_key[32];
  tree_driver_select_apply_prepare_ext<true, false, false, true>(
      state, ids, candidates, counts, offsets, history, flags, next_ids, next_sums,
      selected_splits, selected_counts, selected_offsets, selected_children, parent_histograms,
      ctrl, cuts, cut_counts, cand_gains, cand_categories, history_categories,
      scales, cat_candidates, cat_features, p, lane, group, groups,
      chosen_feat, tg_seg_begin, tg_seg_count, tg_seg_end, tg_hdr,
      warp_gain, warp_key, nullptr);
}

kernel void tree_driver_select_apply_prepare_block_cat(SELECT_APPLY_PREPARE_EXT_ARGS) {
  threadgroup uint chosen_feat[kTreeSelectSlots];
  tree_driver_select_apply_prepare_ext<false, true, false, false>(
      state, ids, candidates, counts, offsets, history, flags, next_ids, next_sums,
      selected_splits, selected_counts, selected_offsets, selected_children, parent_histograms,
      ctrl, cuts, cut_counts, cand_gains, cand_categories, history_categories,
      scales, cat_candidates, cat_features, p, lane, group, groups,
      chosen_feat, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr);
}

kernel void tree_driver_select_apply_prepare_block_wide_cat(SELECT_APPLY_PREPARE_EXT_ARGS) {
  threadgroup uint chosen_feat[kTreeSelectSlots];
  threadgroup float warp_gain[32];
  threadgroup uint warp_key[32];
  threadgroup uint warp_src[32];
  tree_driver_select_apply_prepare_ext<true, true, false, false>(
      state, ids, candidates, counts, offsets, history, flags, next_ids, next_sums,
      selected_splits, selected_counts, selected_offsets, selected_children, parent_histograms,
      ctrl, cuts, cut_counts, cand_gains, cand_categories, history_categories,
      scales, cat_candidates, cat_features, p, lane, group, groups,
      chosen_feat, nullptr, nullptr, nullptr, nullptr,
      warp_gain, warp_key, warp_src);
}

kernel void tree_driver_select_apply_prepare_block_u64(SELECT_APPLY_PREPARE_EXT_ARGS) {
  threadgroup uint chosen_feat[kTreeSelectSlots];
  tree_driver_select_apply_prepare_ext<false, false, true, false>(
      state, ids, candidates, counts, offsets, history, flags, next_ids, next_sums,
      selected_splits, selected_counts, selected_offsets, selected_children, parent_histograms,
      ctrl, cuts, cut_counts, cand_gains, cand_categories, history_categories,
      scales, cat_candidates, cat_features, p, lane, group, groups,
      chosen_feat, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr);
}

kernel void tree_driver_select_apply_prepare_block_wide_u64(SELECT_APPLY_PREPARE_EXT_ARGS) {
  threadgroup uint chosen_feat[kTreeSelectSlots];
  threadgroup float warp_gain[32];
  threadgroup uint warp_key[32];
  tree_driver_select_apply_prepare_ext<true, false, true, false>(
      state, ids, candidates, counts, offsets, history, flags, next_ids, next_sums,
      selected_splits, selected_counts, selected_offsets, selected_children, parent_histograms,
      ctrl, cuts, cut_counts, cand_gains, cand_categories, history_categories,
      scales, cat_candidates, cat_features, p, lane, group, groups,
      chosen_feat, nullptr, nullptr, nullptr, nullptr,
      warp_gain, warp_key, nullptr);
}
#undef SELECT_APPLY_PREPARE_EXT_ARGS

// Fast exact applied cover helper for an in-register Split (mirrors tree_emit_applied_cover_bits).
inline float tree_driver_fast_applied_cover(Split s, float scale_h) {
  long lh = s.left_sum.h, rh = s.right_sum.h;
  if (lh >= 0 && rh >= 0) {
    ulong ul = ulong(lh), ur = ulong(rh);
    if (((ul | ur) & 1023ul) == 0ul && (ul + ur) < 0x8000000000000000ul)
      return s.total_h;
  }
  return split_parent_cover(s, scale_h);
}

// Ultra-lean 32-thread (1 SIMD group, 0 B TG SRAM, 0 barriers) depth-0
// select_dense_root_split + apply + inline partition plan + prepare_block.
kernel void tree_driver_select_dense_root_apply_prepare_block(
    device TreeDriverState* state [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const Split* candidates [[buffer(2)]],
    device const uint* counts [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],
    device Split* history [[buffer(5)]],
    device uint* flags [[buffer(6)]],
    device uint* next_ids [[buffer(7)]],
    device IntPair* next_sums [[buffer(8)]],
    device Split* selected_splits [[buffer(9)]],
    device uint* selected_counts [[buffer(10)]],
    device uint* selected_offsets [[buffer(11)]],
    device int2* selected_children [[buffer(12)]],
    device uint* parent_histograms [[buffer(13)]],
    device TreeDriverControlBlock* ctrl [[buffer(14)]],
    device const float* cuts [[buffer(15)]],
    device const uint* cut_counts [[buffer(16)]],
    device const float* cand_gains [[buffer(17)]],
    device const uint* cand_categories [[buffer(18)]],
    device uint* history_categories [[buffer(19)]],
    device const float2* scales [[buffer(20)]],
    device const float2* bounds [[buffer(21)]],
    device const uint* histogram [[buffer(22)]],
    device const float* minima [[buffer(23)]],
    device const Split* cat_candidates [[buffer(24)]],
    device const uint* cat_features [[buffer(25)]],
    constant TreeDriverParams& p [[buffer(26)]],
    uint lane [[thread_index_in_simdgroup]]) {
  TreeDriverState local_state = state[0];
  uint frontier = local_state.frontier_count, depth = local_state.depth, created = local_state.node_count;
  if (local_state.error || frontier != 1u) {
    if (lane < 23u) {
      local_state.frontier_count = 0u;
      local_state.depth = depth + 1u;
      if (!local_state.error && frontier > 1u) local_state.error = kTreeDriverCapacityError;
      tree_driver_prepare_block<true>(local_state, ctrl, p, lane, false, 0u);
      if (lane == 0u) state[0] = local_state;
    }
    return;
  }
  bool compact_gains = (p.control_flags & kTreeDriverCompactGains) != 0;
  bool has_cat = (p.control_flags & kTreeDriverCategorical) != 0;
  bool cat_sep = (p.control_flags & kTreeDriverCatSeparate) != 0;
  uint num_cat = p.split.padding1;
  bool plan = (p.control_flags & kTreeDriverPlanPartitions) != 0;
  float gain = -INFINITY;
  uint bkey = 0xffffffffu, bsrc = 0u;
  if (compact_gains) {
    for (uint f = lane; f < p.split.cols; f += 32u) {
      float other = cand_gains[f];
      uint k = (f << 1) | 1u;
      if (other > gain || (other == gain && k < bkey)) { gain = other; bkey = k; bsrc = f; }
    }
  } else {
    for (uint f = lane; f < p.split.cols; f += 32u) {
      float other = candidates[f].gain;
      uint k = (f << 1) | 1u;
      if (other > gain || (other == gain && k < bkey)) { gain = other; bkey = k; bsrc = f; }
    }
  }
  if (cat_sep) {
    for (uint c = lane; c < num_cat; c += 32u) {
      float other = cat_candidates[c].gain;
      uint k = cat_features[c] << 1;
      if (other > gain || (other == gain && k < bkey)) { gain = other; bkey = k; bsrc = 0x80000000u | c; }
    }
  }
  float maximum = simd_max(gain);
  uint mink = simd_min(gain == maximum ? bkey : 0xffffffffu);
  uint chosen = simd_min((gain == maximum && bkey == mink) ? bsrc : 0xffffffffu);
  if (lane == 0u) {
    bool f0_cat = cat_sep && num_cat > 0u && cat_features[0] == 0u;
    float g0 = f0_cat ? cat_candidates[0].gain : (compact_gains ? cand_gains[0] : candidates[0].gain);
    if (chosen == 0xffffffffu || isnan(g0)) chosen = f0_cat ? 0x80000000u : 0u;
  }
  chosen = simd_broadcast_first(chosen);
  device const Split* cand_ptr = (chosen & 0x80000000u)
      ? (cat_candidates + (chosen & 0x7fffffffu))
      : (candidates + chosen);
  int cand_feat = cand_ptr->feature;
  uint cand_split_type = cand_ptr->split_type;
  bool numeric = cand_feat >= 0 && !cand_split_type;
  uint done_cert = 0u;
  Split best_val;
  if (lane == 0u) {
    best_val = *cand_ptr;
    if (p.split.padding0) {
      auto cert = reinterpret_cast<device const GradCert*>(scales + p.split.padding0)[p.split.group];
      if (cand_feat >= 0 && !((cert.or_g_lo | cert.or_h_lo) & 1023u)) {
        best_val.applied_parent_hessian = numeric ? best_val.total_h
            : tree_driver_fast_applied_cover(best_val, scales[p.split.group].y);
        done_cert = 1u;
      } else if (numeric || cand_feat < 0) {
        float2 scale = scales[p.split.group];
        uint c0 = cut_counts[0];
        if (c0 <= 1024u && isfinite(scale.x) && isfinite(scale.y) &&
            scale.x >= 0x1p-126f && scale.y >= 0x1p-126f &&
            isfinite(p.split.reg_alpha) && isfinite(p.split.reg_lambda) && p.split.reg_lambda >= 0.0f &&
            isfinite(p.split.max_delta_step)) {
          long root_g = as_type<long>((ulong(cert.root_g_hi) << 32) | ulong(cert.root_g_lo));
          long root_h = as_type<long>((ulong(cert.root_h_hi) << 32) | ulong(cert.root_h_lo));
          bool zero_g = !(cert.or_g_lo | cert.or_g_hi);
          ulong err_g = zero_g ? 0ul : (ulong(max(c0, 1u)) << 12);
          ulong err_h = (ulong(max(c0, 1u)) << 12) + (numeric ? 4096ul : 0ul);
          bool h_ok = root_h > long(err_h) && (ulong(root_h) + err_h) < kCoxSign;
          ulong abs_g = root_g < 0 ? (0ul - as_type<ulong>(root_g)) : as_type<ulong>(root_g);
          bool g_ok = zero_g || (abs_g > err_g && (abs_g + err_g) < kCoxSign);
          if (h_ok && g_ok) {
            int2 sexp(split_stat_scale_exponent(scale.x), split_stat_scale_exponent(scale.y));
            ulong ug_lo = split_stat_value_bits_exp(root_g - long(err_g), sexp.x);
            ulong ug_hi = split_stat_value_bits_exp(root_g + long(err_g), sexp.x);
            ulong uh_lo = split_stat_value_bits_exp(root_h - long(err_h), sexp.y);
            ulong uh_hi = split_stat_value_bits_exp(root_h + long(err_h), sexp.y);
            float fg_lo = cox_float_result(ug_lo), fg_hi = cox_float_result(ug_hi);
            float fh_lo = cox_float_result(uh_lo), fh_hi = cox_float_result(uh_hi);
            if (as_type<uint>(fg_lo) == as_type<uint>(fg_hi) &&
                as_type<uint>(fh_lo) == as_type<uint>(fh_hi)) {
              ulong2 c_a = root_g < 0 ? ulong2(ug_lo, uh_lo) : ulong2(ug_hi, uh_lo);
              ulong2 c_b = root_g < 0 ? ulong2(ug_hi, uh_hi) : ulong2(ug_lo, uh_hi);
              float w_a = split_parent_weight(c_a, p.split.reg_alpha, p.split.reg_lambda,
                                              p.split.max_delta_step, bounds[0]);
              float w_b = split_parent_weight(c_b, p.split.reg_alpha, p.split.reg_lambda,
                                              p.split.max_delta_step, bounds[0]);
              if (as_type<uint>(w_a) == as_type<uint>(w_b)) {
                best_val.parent_weight = w_a;
                best_val.total_g = fg_lo;
                best_val.total_h = fh_lo;
                if (numeric) best_val.applied_parent_hessian = fh_lo;
                done_cert = 1u;
              }
            }
          }
        }
      }
    }
  }
  done_cert = simd_broadcast_first(done_cert);
  if (!done_cert) {
    ScalarRootRange root{0, cut_counts[0], 0}, selected{0, 0, 0};
    uint capture = 0u;
    bool separate = false;
    if (numeric) {
      uint count = cut_counts[chosen], lo = 0u, hi = count;
      float thresh = cand_ptr->threshold;
      uint def_left = cand_ptr->default_left;
      auto column = cuts + ulong(chosen) * p.split.bins;
      while (lo < hi) {
        uint middle = lo + (hi - lo) / 2u;
        if (fp32_less(column[middle], thresh)) lo = middle + 1u; else hi = middle;
      }
      uint steps = lo + 1u;
      if (def_left) {
        uint bin = fp32_equal(thresh, minima[chosen]) ? 0u : lo + 1u;
        steps = count - bin;
      }
      if (chosen == 0u && !def_left) capture = steps;
      else {
        separate = true;
        selected = ScalarRootRange{(ulong(chosen) * (p.split.bins + 1u) +
                                    (def_left ? count - steps : 0u)) * 4u, steps, def_left};
      }
    }
    auto root_proof = scalar_root_reduce(scalar_root_certificate(histogram, root, capture, lane, 32u), lane);
    auto scale = scales[p.split.group];
    auto values = scalar_root_ordered(histogram, root, scale, capture, root_proof, lane);
    if (lane == 0u) {
      best_val.parent_weight = split_parent_weight(values.sum, p.split.reg_alpha, p.split.reg_lambda,
                                                   p.split.max_delta_step, bounds[0]);
      best_val.total_g = cox_float_result(values.sum.x);
      best_val.total_h = cox_float_result(values.sum.y);
    }
    if (numeric) {
      auto child = values.prefix;
      if (separate) {
        auto proof = scalar_root_reduce(scalar_root_certificate(histogram, selected, 0u, lane, 32u), lane);
        child = scalar_root_ordered<false>(histogram, selected, scale, 0u, proof, lane).sum;
      }
      if (lane == 0u) {
        ulong other = cox_add_bits(values.sum.y, child.y ^ kCoxSign);
        best_val.applied_parent_hessian = cox_float_result(cox_add_bits(child.y, other));
      }
    } else if (lane == 0u && cand_feat >= 0) {
      best_val.applied_parent_hessian = split_parent_cover(best_val, scale.y);
    }
  }
  uint id = ids[0];
  if (has_cat && cand_split_type && id < p.node_capacity) {
    uint ccnt = min(cand_ptr->category_count, p.split.bins);
    uint cbegin = cand_ptr->category_begin;
    ulong dst = ulong(id) * p.split.bins;
    for (uint c = lane; c < ccnt; c += 32u)
      history_categories[dst + c] = cand_categories[cbegin + c];
    if (lane == 0u) best_val.category_begin = uint(dst);
  }
  uint bin_cut = 0xffffffffu;
  if (plan) {
    bin_cut = tree_driver_find_bin_cut_warp(cand_ptr, cuts, cut_counts, p.split.bins, lane);
    if (lane == 0u && cand_feat >= 0 && !cand_split_type) {
      best_val.reserved = as_type<float>(bin_cut != 0xffffffffu ? (kSplitBinCutTag | bin_cut) : kSplitBinCutNone);
    }
  }
  bool dyn_u64 = (p.control_flags & kTreeDriverDynamicU64) != 0;
  uint expand_u = 0u, evaluate_u = 0u, error = 0xffffffffu, total_tiles = 0u, max_child = 0u;
  if (lane == 0u) {
    bool expand = best_val.feature >= 0 && best_val.gain > 0.0f &&
                  fp32_greater_equal(best_val.gain, p.min_gain) && depth < p.max_depth;
    bool evaluate = expand && depth + 1u < p.max_depth &&
                    max(best_val.left_h, best_val.right_h) >= 2.0f * p.split.min_child_weight;
    uint left = created;
    if (id >= left || id >= p.node_capacity) error = 0u;
    else if (expand && (left > p.node_capacity || p.node_capacity - left < 2u)) error = 1u;
    if (plan && evaluate) {
      uint ptile = (p.partition.padding & kPartitionTile512) ? 512u : 256u;
      uint count = counts[0];
      total_tiles = count / ptile + uint(count % ptile != 0u);
    }
    if (error != 0u) {
      bool do_expand = expand && error != 1u;
      history[id] = best_val;
      flags[id] = do_expand ? (kTreeDriverEvaluated | kTreeDriverExpanded) : kTreeDriverEvaluated;
      if (do_expand) {
        flags[left] = 0u;
        flags[left + 1u] = 0u;
        if (evaluate) {
          next_ids[0] = left;
          next_ids[1] = left + 1u;
          next_sums[0] = best_val.left_sum;
          next_sums[1] = best_val.right_sum;
          selected_splits[0] = best_val;
          uint pcnt = counts[0];
          if (dyn_u64) max_child = tree_driver_child_max_count(best_val, pcnt, scales, p);
          if (plan) {
            selected_counts[0] = selected_counts[1] = 0u;
            selected_offsets[0] = bin_cut;
            uint begin = offsets[0];
            reinterpret_cast<device PartitionSegment*>(selected_children)[0] =
                PartitionSegment{begin, begin + pcnt, 0u, total_tiles, 0u, 1u};
          } else {
            selected_counts[0] = pcnt;
            selected_offsets[0] = offsets[0];
            selected_children[0] = int2(0, 1);
          }
          parent_histograms[0] = 0u;
        }
      }
    }
    expand_u = uint(expand);
    evaluate_u = uint(evaluate);
  }
  expand_u = simd_broadcast_first(expand_u);
  evaluate_u = simd_broadcast_first(evaluate_u);
  error = simd_broadcast_first(error);
  total_tiles = simd_broadcast_first(total_tiles);
  max_child = simd_broadcast_first(max_child);
  if (lane >= 23u) return;
  local_state.frontier_count = 0u;
  local_state.depth = depth + 1u;
  if (error != 0xffffffffu)
    local_state.error = (error & 1u) ? kTreeDriverCapacityError : kTreeDriverNodeError;
  else {
    local_state.node_count = created + 2u * expand_u;
    local_state.frontier_count = 2u * evaluate_u;
  }
  TreeDriverU64State u64s = tree_driver_eval_u64(dyn_u64, local_state.depth,
                                                 local_state.error ? 0u : local_state.frontier_count,
                                                 0u, max_child, scales, p);
  tree_driver_prepare_block<true>(local_state, ctrl, p, lane, plan, total_tiles, u64s);
  if (lane == 0u) state[0] = local_state;
}

// Terminal fused apply + emit (replaces tree_driver_apply_prepare_block + tree_emit_nodes_applied).
// Reuses the 12 KiB TG scratch across apply and emit phases.
kernel void tree_driver_apply_emit_block(
    device TreeDriverState* state [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const Split* best [[buffer(2)]],
    device Split* history [[buffer(3)]],
    device uint* flags [[buffer(4)]],
    device uint* nodes [[buffer(5)]],
    device TreeMeta* meta [[buffer(6)]],
    device const float2* scales [[buffer(7)]],
    device const float* cuts [[buffer(8)]],
    device const uint* cut_counts [[buffer(9)]],
    device PredictBinNode* bin_nodes [[buffer(10)]],
    device const uint* cand_categories [[buffer(11)]],
    device uint* history_categories [[buffer(12)]],
    device uint* emitted_categories [[buffer(13)]],
    constant TreeDriverEmitParams& dep [[buffer(14)]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  threadgroup uint scratch[kTreeEmitNodes / 4u + 1024u];
  threadgroup uint totals[32];
  threadgroup uint cat_totals[8];
  threadgroup atomic_uint first_error;
  constant TreeDriverParams& p = dep.driver;
  TreeDriverState local_state = state[0];
  uint frontier = local_state.frontier_count, depth = local_state.depth, created = local_state.node_count;
  bool overflow = !local_state.error && frontier > kTreeDriverSlots;
  bool active = !local_state.error && !overflow;
  if (!tid) atomic_store_explicit(&first_error, 0xffffffffu, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint accepted = 0u;
  for (uint base = 0u; active && base < frontier; base += threads) {
    uint slot = base + tid;
    bool expand = false;
    if (slot < frontier) {
      device const Split* best_slot = best + slot;
      float gain = best_slot->gain;
      expand = best_slot->feature >= 0 && gain > 0.0f &&
               fp32_greater_equal(gain, p.min_gain) && depth < p.max_depth;
    }
    uint inc = uint(expand);
    uint rank = simd_prefix_exclusive_sum(inc);
    uint sum = simd_sum(inc);
    if (!lane) totals[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint chunk = 0u;
    rank += accepted;
    for (uint i = 0u; i < groups; ++i) {
      uint total = totals[i];
      if (i < group) rank += total;
      chunk += total;
    }
    if (slot < frontier) {
      scratch[slot] = rank | (uint(expand) << 31);
      uint id = ids[slot], position = created + 2u * rank, error = 0xffffffffu;
      if (id >= position || id >= p.node_capacity) error = 2u * slot;
      else if (expand && (position > p.node_capacity || p.node_capacity - position < 2u)) error = 2u * slot + 1u;
      if (error != 0xffffffffu) atomic_fetch_min_explicit(&first_error, error, memory_order_relaxed);
    }
    accepted += chunk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint error = atomic_load_explicit(&first_error, memory_order_relaxed);
  bool has_cat = (p.control_flags & kTreeDriverCategorical) != 0;
  // 1-thread-per-slot vectorized 6 x uint4 Split copy.
  for (uint slot = tid; active && slot < frontier && slot <= error / 2u; slot += threads) {
    uint id = ids[slot];
    SplitU4 v = tree_driver_load_split_u4(best + slot);
    if (has_cat && v.w3.x) {
      uint ccnt = v.w3.z;
      if (ccnt) {
        ulong dst = ulong(id) * p.split.bins;
        for (uint c = 0u; c < ccnt; ++c)
          history_categories[dst + c] = cand_categories[v.w3.y + c];
        v.w3.y = uint(dst);
      }
    }
    if (slot == error / 2u) {
      if (error & 1u) {
        tree_driver_store_split_u4(history + id, v);
        flags[id] = kTreeDriverEvaluated;
      }
      break;
    }
    uint packed = scratch[slot], rank = packed & 0xffffu;
    bool expand = (packed >> 31) != 0u;
    tree_driver_store_split_u4(history + id, v);
    flags[id] = expand ? (kTreeDriverEvaluated | kTreeDriverExpanded) : kTreeDriverEvaluated;
    if (expand) {
      uint left = created + 2u * rank;
      flags[left] = 0u;
      flags[left + 1u] = 0u;
    }
  }
  if (tid == 0u) {
    local_state.frontier_count = 0u;
    local_state.depth = depth + 1u;
    if (overflow) local_state.error = kTreeDriverCapacityError;
    else if (active && error != 0xffffffffu)
      local_state.error = (error & 1u) ? kTreeDriverCapacityError : kTreeDriverNodeError;
    else if (active) local_state.node_count = created + 2u * accepted;
    state[0] = local_state;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  auto parent_of = reinterpret_cast<threadgroup ushort*>(scratch);
  auto left_of = parent_of + kTreeEmitNodes / 2u;
  if (dep.emit.flags & kTreeEmitBatchOffset)
    tree_emit_nodes_applied_body<true>(state, flags, reinterpret_cast<device uint*>(history), nodes, meta,
                                       scales, cuts, cut_counts, bin_nodes, history_categories, emitted_categories,
                                       dep.emit, tid, threads, group, groups, lane,
                                       parent_of, left_of, totals, cat_totals);
  else
    tree_emit_nodes_applied_body<false>(state, flags, reinterpret_cast<device uint*>(history), nodes, meta,
                                        scales, cuts, cut_counts, bin_nodes, history_categories, emitted_categories,
                                        dep.emit, tid, threads, group, groups, lane,
                                        parent_of, left_of, totals, cat_totals);
}

// Lean terminal fused select + apply + emit (frontier <= 32, cols < 128).
// 1-barrier select+apply with zero-reload f0_val and 6 x uint4 Split copies.
kernel void tree_driver_select_apply_emit_block(
    device TreeDriverState* state [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const Split* candidates [[buffer(2)]],
    device Split* history [[buffer(3)]],
    device uint* flags [[buffer(4)]],
    device uint* nodes [[buffer(5)]],
    device TreeMeta* meta [[buffer(6)]],
    device const float2* scales [[buffer(7)]],
    device const float* cuts [[buffer(8)]],
    device const uint* cut_counts [[buffer(9)]],
    device PredictBinNode* bin_nodes [[buffer(10)]],
    device const float* cand_gains [[buffer(11)]],
    device const uint* cand_categories [[buffer(12)]],
    device uint* history_categories [[buffer(13)]],
    device uint* emitted_categories [[buffer(14)]],
    constant TreeDriverEmitParams& dep [[buffer(15)]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  threadgroup uint scratch_emit[kTreeEmitNodes / 4u];
  threadgroup ushort left_of[2048];
  threadgroup uint totals[kTreeEmitThreads / 32u];
  threadgroup uint cat_totals[kTreeEmitThreads / 32u];
  threadgroup uint chosen_feat[kTreeSelectSlots];
  constant TreeDriverParams& p = dep.driver;
  TreeDriverState local_state = state[0];
  uint frontier = local_state.frontier_count, depth = local_state.depth, created = local_state.node_count;
  bool overflow = !local_state.error && frontier > kTreeSelectSlots;
  bool active = !local_state.error && !overflow;
  bool preselected = (p.control_flags & kTreeDriverPreselected) != 0;
  bool compact_gains = (p.control_flags & kTreeDriverCompactGains) != 0;
  bool has_cat = (p.control_flags & kTreeDriverCategorical) != 0;
  uint stride = preselected ? 1u : p.split.cols;
  if (active) {
    for (uint slot = group; slot < frontier; slot += groups) {
      device const Split* row = candidates + ulong(slot) * stride;
      uint chosen = 0u;
      if (!preselected) {
        float gain = -INFINITY;
        uint feature = 0xffffffffu;
        if (compact_gains) {
          device const float* grow = cand_gains + ulong(slot) * stride;
          for (uint f = lane; f < stride; f += 32u) {
            float other = grow[f];
            if (other > gain || (other == gain && f < feature)) { gain = other; feature = f; }
          }
        } else {
          for (uint f = lane; f < stride; f += 32u) {
            float other = row[f].gain;
            if (other > gain || (other == gain && f < feature)) { gain = other; feature = f; }
          }
        }
        float maximum = simd_max(gain);
        chosen = simd_min(gain == maximum ? feature : 0xffffffffu);
        if (!lane && (chosen == 0xffffffffu || isnan(compact_gains ? cand_gains[ulong(slot) * stride] : row[0].gain)))
          chosen = 0u;
      }
      if (!lane) chosen_feat[slot] = chosen;
      if (has_cat) {
        uint cfeat = simd_broadcast_first(chosen);
        if (row[cfeat].split_type) {
          uint id = ids[slot];
          if (id < p.node_capacity) {
            uint ccnt = min(row[cfeat].category_count, p.split.bins);
            uint cbegin = row[cfeat].category_begin;
            ulong dst = ulong(id) * p.split.bins;
            for (uint c = lane; c < ccnt; c += 32u)
              history_categories[dst + c] = cand_categories[cbegin + c];
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group == 0u) {
    uint slot = lane;
    bool valid = active && slot < frontier;
    uint id = 0u;
    SplitU4 v{};
    bool expand = false;
    if (valid) {
      id = ids[slot];
      v = tree_driver_load_split_u4(candidates + ulong(slot) * stride + chosen_feat[slot]);
      if (has_cat && v.w3.x && id < p.node_capacity)
        v.w3.y = uint(ulong(id) * p.split.bins);
      float gain = as_type<float>(v.w0.x);
      expand = int(v.w1.z) >= 0 && gain > 0.0f &&
               fp32_greater_equal(gain, p.min_gain) && depth < p.max_depth;
    }
    uint inc = uint(expand);
    uint rank = simd_prefix_exclusive_sum(inc);
    uint accepted = simd_sum(inc);
    uint left = created + 2u * rank;
    uint error = 0xffffffffu;
    if (valid) {
      if (id >= left || id >= p.node_capacity) error = 2u * slot;
      else if (expand && (left > p.node_capacity || p.node_capacity - left < 2u)) error = 2u * slot + 1u;
    }
    error = simd_min(error);
    if (valid && 2u * slot < error) {
      expand = expand && 2u * slot + 1u < error;
      tree_driver_store_split_u4(history + id, v);
      flags[id] = expand ? (kTreeDriverEvaluated | kTreeDriverExpanded) : kTreeDriverEvaluated;
      if (expand) {
        flags[left] = 0u;
        flags[left + 1u] = 0u;
      }
    }
    if (lane == 0u) {
      local_state.frontier_count = 0u;
      local_state.depth = depth + 1u;
      if (overflow) local_state.error = kTreeDriverCapacityError;
      else if (active && error != 0xffffffffu)
        local_state.error = (error & 1u) ? kTreeDriverCapacityError : kTreeDriverNodeError;
      else if (active) local_state.node_count = created + 2u * accepted;
      state[0] = local_state;
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  auto parent_of = reinterpret_cast<threadgroup ushort*>(scratch_emit);
  if (dep.emit.flags & kTreeEmitBatchOffset)
    tree_emit_nodes_applied_body<true>(state, flags, reinterpret_cast<device uint*>(history), nodes, meta,
                                       scales, cuts, cut_counts, bin_nodes, history_categories, emitted_categories,
                                       dep.emit, tid, threads, group, groups, lane,
                                       parent_of, left_of, totals, cat_totals);
  else
    tree_emit_nodes_applied_body<false>(state, flags, reinterpret_cast<device uint*>(history), nodes, meta,
                                        scales, cuts, cut_counts, bin_nodes, history_categories, emitted_categories,
                                        dep.emit, tid, threads, group, groups, lane,
                                        parent_of, left_of, totals, cat_totals);
}

// Extended compile-time-specialized terminal select + apply + emit (up to 1024
// threads for wide multi-warp reduction and/or concurrent categorical merge).
template <bool Wide, bool CatSep>
inline void tree_driver_select_apply_emit_ext(
    device TreeDriverState* state,
    device const uint* ids,
    device const Split* candidates,
    device Split* history,
    device uint* flags,
    device uint* nodes,
    device TreeMeta* meta,
    device const float2* scales,
    device const float* cuts,
    device const uint* cut_counts,
    device PredictBinNode* bin_nodes,
    device const float* cand_gains,
    device const uint* cand_categories,
    device uint* history_categories,
    device uint* emitted_categories,
    device const Split* cat_candidates,
    device const uint* cat_features,
    constant TreeDriverEmitParams& dep,
    uint tid, uint threads, uint lane, uint group, uint groups,
    threadgroup uint* scratch_emit, threadgroup ushort* left_of,
    threadgroup uint* totals, threadgroup uint* cat_totals,
    threadgroup float* warp_gain, threadgroup uint* warp_key, threadgroup uint* warp_src) {
  threadgroup uint* chosen_feat = scratch_emit;
  constant TreeDriverParams& p = dep.driver;
  TreeDriverState local_state = state[0];
  uint frontier = local_state.frontier_count, depth = local_state.depth, created = local_state.node_count;
  bool overflow = !local_state.error && frontier > kTreeSelectSlots;
  bool active = !local_state.error && !overflow;
  bool preselected = (p.control_flags & kTreeDriverPreselected) != 0;
  bool compact_gains = (p.control_flags & kTreeDriverCompactGains) != 0;
  bool has_cat = (p.control_flags & kTreeDriverCategorical) != 0;
  uint num_cat = p.split.padding1;
  uint stride = preselected ? 1u : p.split.cols;
  if (active) {
    if (Wide && !preselected && frontier > 0u && groups >= 2u * frontier && stride >= 128u) {
      uint wpn = groups / frontier;
      uint slot = group / wpn;
      uint sub = group - slot * wpn;
      uint step = wpn * 32u;
      if (slot < frontier) {
        device const Split* row = candidates + ulong(slot) * stride;
        float gain = -INFINITY;
        uint bkey = 0xffffffffu, bsrc = 0u;
        if (compact_gains) {
          device const float* grow = cand_gains + ulong(slot) * stride;
          if ((stride & 3u) == 0u) {
            device const float4* grow4 = reinterpret_cast<device const float4*>(grow);
            uint cols4 = stride >> 2;
            for (uint f4 = sub * 32u + lane; f4 < cols4; f4 += step) {
              float4 v = grow4[f4];
              uint bf = f4 << 2;
              uint k0 = CatSep ? ((bf << 1) | 1u) : bf;
              if (v.x > gain || (v.x == gain && k0 < bkey)) { gain = v.x; bkey = k0; bsrc = bf; }
              uint k1 = CatSep ? (((bf + 1u) << 1) | 1u) : (bf + 1u);
              if (v.y > gain || (v.y == gain && k1 < bkey)) { gain = v.y; bkey = k1; bsrc = bf + 1u; }
              uint k2 = CatSep ? (((bf + 2u) << 1) | 1u) : (bf + 2u);
              if (v.z > gain || (v.z == gain && k2 < bkey)) { gain = v.z; bkey = k2; bsrc = bf + 2u; }
              uint k3 = CatSep ? (((bf + 3u) << 1) | 1u) : (bf + 3u);
              if (v.w > gain || (v.w == gain && k3 < bkey)) { gain = v.w; bkey = k3; bsrc = bf + 3u; }
            }
          } else {
            for (uint f = sub * 32u + lane; f < stride; f += step) {
              float other = grow[f];
              uint k = CatSep ? ((f << 1) | 1u) : f;
              if (other > gain || (other == gain && k < bkey)) { gain = other; bkey = k; bsrc = f; }
            }
          }
        } else {
          for (uint f = sub * 32u + lane; f < stride; f += step) {
            float other = row[f].gain;
            uint k = CatSep ? ((f << 1) | 1u) : f;
            if (other > gain || (other == gain && k < bkey)) { gain = other; bkey = k; bsrc = f; }
          }
        }
        if (CatSep) {
          device const Split* crow = cat_candidates + ulong(slot) * num_cat;
          for (uint c = sub * 32u + lane; c < num_cat; c += step) {
            float other = crow[c].gain;
            uint k = cat_features[c] << 1;
            if (other > gain || (other == gain && k < bkey)) { gain = other; bkey = k; bsrc = 0x80000000u | c; }
          }
        }
        float wmax = simd_max(gain);
        uint wkey = simd_min(gain == wmax ? bkey : 0xffffffffu);
        uint wsrc = CatSep ? simd_min((gain == wmax && bkey == wkey) ? bsrc : 0xffffffffu) : wkey;
        if (!lane) {
          warp_gain[group] = wmax;
          warp_key[group] = wkey;
          if (CatSep) warp_src[group] = wsrc;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (slot < frontier && sub == 0u) {
        device const Split* row = candidates + ulong(slot) * stride;
        float g = lane < wpn ? warp_gain[slot * wpn + lane] : -INFINITY;
        uint k = lane < wpn ? warp_key[slot * wpn + lane] : 0xffffffffu;
        uint s = (CatSep && lane < wpn) ? warp_src[slot * wpn + lane] : k;
        float maximum = simd_max(g);
        uint mink = simd_min(g == maximum ? k : 0xffffffffu);
        uint chosen = CatSep ? simd_min((g == maximum && k == mink) ? s : 0xffffffffu) : mink;
        if (!lane) {
          bool f0_cat = CatSep && num_cat > 0u && cat_features[0] == 0u;
          bool f0_nan = isnan(f0_cat ? cat_candidates[ulong(slot) * num_cat].gain
                                     : (compact_gains ? cand_gains[ulong(slot) * stride] : row[0].gain));
          if (chosen == 0xffffffffu || f0_nan) chosen = f0_cat ? 0x80000000u : 0u;
          chosen_feat[slot] = chosen;
        }
        if (has_cat) {
          uint cfeat = simd_broadcast_first(chosen);
          device const Split* win_ptr = (CatSep && (cfeat & 0x80000000u))
              ? (cat_candidates + ulong(slot) * num_cat + (cfeat & 0x7fffffffu))
              : (row + cfeat);
          if (win_ptr->split_type) {
            uint id = ids[slot];
            if (id < p.node_capacity) {
              uint ccnt = min(win_ptr->category_count, p.split.bins);
              uint cbegin = win_ptr->category_begin;
              ulong dst = ulong(id) * p.split.bins;
              for (uint c = lane; c < ccnt; c += 32u)
                history_categories[dst + c] = cand_categories[cbegin + c];
            }
          }
        }
      }
    } else {
      for (uint slot = group; slot < frontier; slot += groups) {
        device const Split* row = candidates + ulong(slot) * stride;
        uint chosen = 0u;
        if (!preselected) {
          float gain = -INFINITY;
          uint bkey = 0xffffffffu, bsrc = 0u;
          if (compact_gains) {
            device const float* grow = cand_gains + ulong(slot) * stride;
            if (Wide && stride >= 128u && (stride & 3u) == 0u) {
              device const float4* grow4 = reinterpret_cast<device const float4*>(grow);
              uint cols4 = stride >> 2;
              for (uint f4 = lane; f4 < cols4; f4 += 32u) {
                float4 v = grow4[f4];
                uint bf = f4 << 2;
                uint k0 = CatSep ? ((bf << 1) | 1u) : bf;
                if (v.x > gain || (v.x == gain && k0 < bkey)) { gain = v.x; bkey = k0; bsrc = bf; }
                uint k1 = CatSep ? (((bf + 1u) << 1) | 1u) : (bf + 1u);
                if (v.y > gain || (v.y == gain && k1 < bkey)) { gain = v.y; bkey = k1; bsrc = bf + 1u; }
                uint k2 = CatSep ? (((bf + 2u) << 1) | 1u) : (bf + 2u);
                if (v.z > gain || (v.z == gain && k2 < bkey)) { gain = v.z; bkey = k2; bsrc = bf + 2u; }
                uint k3 = CatSep ? (((bf + 3u) << 1) | 1u) : (bf + 3u);
                if (v.w > gain || (v.w == gain && k3 < bkey)) { gain = v.w; bkey = k3; bsrc = bf + 3u; }
              }
            } else {
              for (uint f = lane; f < stride; f += 32u) {
                float other = grow[f];
                uint k = CatSep ? ((f << 1) | 1u) : f;
                if (other > gain || (other == gain && k < bkey)) { gain = other; bkey = k; bsrc = f; }
              }
            }
          } else {
            for (uint f = lane; f < stride; f += 32u) {
              float other = row[f].gain;
              uint k = CatSep ? ((f << 1) | 1u) : f;
              if (other > gain || (other == gain && k < bkey)) { gain = other; bkey = k; bsrc = f; }
            }
          }
          if (CatSep) {
            device const Split* crow = cat_candidates + ulong(slot) * num_cat;
            for (uint c = lane; c < num_cat; c += 32u) {
              float other = crow[c].gain;
              uint k = cat_features[c] << 1;
              if (other > gain || (other == gain && k < bkey)) { gain = other; bkey = k; bsrc = 0x80000000u | c; }
            }
          }
          float maximum = simd_max(gain);
          uint mink = simd_min(gain == maximum ? bkey : 0xffffffffu);
          chosen = CatSep ? simd_min((gain == maximum && bkey == mink) ? bsrc : 0xffffffffu) : mink;
          if (!lane) {
            bool f0_cat = CatSep && num_cat > 0u && cat_features[0] == 0u;
            bool f0_nan = isnan(f0_cat ? cat_candidates[ulong(slot) * num_cat].gain
                                       : (compact_gains ? cand_gains[ulong(slot) * stride] : row[0].gain));
            if (chosen == 0xffffffffu || f0_nan) chosen = f0_cat ? 0x80000000u : 0u;
          }
        }
        if (!lane) chosen_feat[slot] = chosen;
        if (has_cat) {
          uint cfeat = simd_broadcast_first(chosen);
          device const Split* win_ptr = (CatSep && (cfeat & 0x80000000u))
              ? (cat_candidates + ulong(slot) * num_cat + (cfeat & 0x7fffffffu))
              : (row + cfeat);
          if (win_ptr->split_type) {
            uint id = ids[slot];
            if (id < p.node_capacity) {
              uint ccnt = min(win_ptr->category_count, p.split.bins);
              uint cbegin = win_ptr->category_begin;
              ulong dst = ulong(id) * p.split.bins;
              for (uint c = lane; c < ccnt; c += 32u)
                history_categories[dst + c] = cand_categories[cbegin + c];
            }
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group == 0u) {
    uint slot = lane;
    bool valid = active && slot < frontier;
    uint id = 0u;
    SplitU4 v{};
    bool expand = false;
    if (valid) {
      id = ids[slot];
      uint cf = chosen_feat[slot];
      device const Split* win_ptr = (CatSep && (cf & 0x80000000u))
          ? (cat_candidates + ulong(slot) * num_cat + (cf & 0x7fffffffu))
          : (candidates + ulong(slot) * stride + cf);
      v = tree_driver_load_split_u4(win_ptr);
      if (has_cat && v.w3.x && id < p.node_capacity)
        v.w3.y = uint(ulong(id) * p.split.bins);
      float gain = as_type<float>(v.w0.x);
      expand = int(v.w1.z) >= 0 && gain > 0.0f &&
               fp32_greater_equal(gain, p.min_gain) && depth < p.max_depth;
    }
    uint inc = uint(expand);
    uint rank = simd_prefix_exclusive_sum(inc);
    uint accepted = simd_sum(inc);
    uint left = created + 2u * rank;
    uint error = 0xffffffffu;
    if (valid) {
      if (id >= left || id >= p.node_capacity) error = 2u * slot;
      else if (expand && (left > p.node_capacity || p.node_capacity - left < 2u)) error = 2u * slot + 1u;
    }
    error = simd_min(error);
    if (valid && 2u * slot < error) {
      expand = expand && 2u * slot + 1u < error;
      tree_driver_store_split_u4(history + id, v);
      flags[id] = expand ? (kTreeDriverEvaluated | kTreeDriverExpanded) : kTreeDriverEvaluated;
      if (expand) {
        flags[left] = 0u;
        flags[left + 1u] = 0u;
      }
    }
    if (lane == 0u) {
      local_state.frontier_count = 0u;
      local_state.depth = depth + 1u;
      if (overflow) local_state.error = kTreeDriverCapacityError;
      else if (active && error != 0xffffffffu)
        local_state.error = (error & 1u) ? kTreeDriverCapacityError : kTreeDriverNodeError;
      else if (active) local_state.node_count = created + 2u * accepted;
      state[0] = local_state;
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  auto parent_of = reinterpret_cast<threadgroup ushort*>(scratch_emit);
  if (dep.emit.flags & kTreeEmitBatchOffset)
    tree_emit_nodes_applied_body<true>(state, flags, reinterpret_cast<device uint*>(history), nodes, meta,
                                       scales, cuts, cut_counts, bin_nodes, history_categories, emitted_categories,
                                       dep.emit, tid, threads, group, groups, lane,
                                       parent_of, left_of, totals, cat_totals);
  else
    tree_emit_nodes_applied_body<false>(state, flags, reinterpret_cast<device uint*>(history), nodes, meta,
                                        scales, cuts, cut_counts, bin_nodes, history_categories, emitted_categories,
                                        dep.emit, tid, threads, group, groups, lane,
                                        parent_of, left_of, totals, cat_totals);
}

#define SELECT_APPLY_EMIT_EXT_ARGS \
    device TreeDriverState* state [[buffer(0)]], \
    device const uint* ids [[buffer(1)]], \
    device const Split* candidates [[buffer(2)]], \
    device Split* history [[buffer(3)]], \
    device uint* flags [[buffer(4)]], \
    device uint* nodes [[buffer(5)]], \
    device TreeMeta* meta [[buffer(6)]], \
    device const float2* scales [[buffer(7)]], \
    device const float* cuts [[buffer(8)]], \
    device const uint* cut_counts [[buffer(9)]], \
    device PredictBinNode* bin_nodes [[buffer(10)]], \
    device const float* cand_gains [[buffer(11)]], \
    device const uint* cand_categories [[buffer(12)]], \
    device uint* history_categories [[buffer(13)]], \
    device uint* emitted_categories [[buffer(14)]], \
    device const Split* cat_candidates [[buffer(15)]], \
    device const uint* cat_features [[buffer(16)]], \
    constant TreeDriverEmitParams& dep [[buffer(17)]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint threads [[threads_per_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint group [[simdgroup_index_in_threadgroup]], \
    uint groups [[simdgroups_per_threadgroup]]

kernel void tree_driver_select_apply_emit_block_wide(SELECT_APPLY_EMIT_EXT_ARGS) {
  threadgroup uint scratch_emit[kTreeEmitNodes / 4u];
  threadgroup ushort left_of[2048];
  threadgroup uint totals[32];
  threadgroup uint cat_totals[32];
  threadgroup float warp_gain[32];
  threadgroup uint warp_key[32];
  tree_driver_select_apply_emit_ext<true, false>(
      state, ids, candidates, history, flags, nodes, meta, scales, cuts, cut_counts, bin_nodes,
      cand_gains, cand_categories, history_categories, emitted_categories, cat_candidates, cat_features,
      dep, tid, threads, lane, group, groups, scratch_emit, left_of, totals, cat_totals,
      warp_gain, warp_key, nullptr);
}

kernel void tree_driver_select_apply_emit_block_cat(SELECT_APPLY_EMIT_EXT_ARGS) {
  threadgroup uint scratch_emit[kTreeEmitNodes / 4u];
  threadgroup ushort left_of[2048];
  threadgroup uint totals[kTreeEmitThreads / 32u];
  threadgroup uint cat_totals[kTreeEmitThreads / 32u];
  tree_driver_select_apply_emit_ext<false, true>(
      state, ids, candidates, history, flags, nodes, meta, scales, cuts, cut_counts, bin_nodes,
      cand_gains, cand_categories, history_categories, emitted_categories, cat_candidates, cat_features,
      dep, tid, threads, lane, group, groups, scratch_emit, left_of, totals, cat_totals,
      nullptr, nullptr, nullptr);
}

kernel void tree_driver_select_apply_emit_block_wide_cat(SELECT_APPLY_EMIT_EXT_ARGS) {
  threadgroup uint scratch_emit[kTreeEmitNodes / 4u];
  threadgroup ushort left_of[2048];
  threadgroup uint totals[32];
  threadgroup uint cat_totals[32];
  threadgroup float warp_gain[32];
  threadgroup uint warp_key[32];
  threadgroup uint warp_src[32];
  tree_driver_select_apply_emit_ext<true, true>(
      state, ids, candidates, history, flags, nodes, meta, scales, cuts, cut_counts, bin_nodes,
      cand_gains, cand_categories, history_categories, emitted_categories, cat_candidates, cat_features,
      dep, tid, threads, lane, group, groups, scratch_emit, left_of, totals, cat_totals,
      warp_gain, warp_key, warp_src);
}
#undef SELECT_APPLY_EMIT_EXT_ARGS

// Helper for 16B uint4 vs 8B packed ulong (G | count) histogram loads in
// unified score_select_apply_prepare_block (ready for Wave-4 8B histograms).
inline long2 score_select_load_bin(device const uint* histogram, ulong bin_idx,
                                   bool is_8b, uint count_mask, uint count_shift, uint unit_hi) {
  if (!is_8b) return screen_load_bin(histogram, bin_idx * 4ul);
  ulong u = reinterpret_cast<device const ulong*>(histogram)[bin_idx];
  uint cnt = uint(u) & count_mask;
  long g = as_type<long>(u - ulong(cnt)) >> count_shift;
  return long2(g, as_type<long>(ulong(cnt * unit_hi) << 32));
}

// Unified single-TG post-screening kernel:
//   Phase 1 (optional): exact binary64 scoring over compact ScreenSurvivor list
//   Phase 2: exact binary64 evaluation over rare ScreenExactPair list (16B uint4 or 8B ulong)
//   Phase 3: per-node winning split selection (fused node_sync list or fallback candidates)
//   Phase 4: parallel apply (history, flags, next_ids/sums, selected_splits, inline partition plan)
//   Phase 5: TreeDriverControlBlock prepare OR direct terminal Node + PredictBinNode emission!
// Eliminates evaluate_exact_pairs + select_splits_fused + tree_driver_apply_prepare_block
// (+ tree_emit_nodes_applied at terminal depth, + score_screened_survivors in direct mode).
template <bool PreScored, bool Emit, bool AlwaysDeferred = false>
inline void score_select_apply_body(
    device TreeDriverState* state,
    device const uint* ids,
    device const uint* counts,
    device const uint* offsets,
    device Split* history,
    device uint* flags,
    device uint* next_ids,
    device IntPair* next_sums,
    device Split* selected_splits,
    device uint* selected_counts,
    device uint* selected_offsets,
    device int2* selected_children,
    device uint* parent_histograms,
    device TreeDriverControlBlock* ctrl,
    device const ScreenSurvivor* survivors,
    device const ScreenExactPair* exact_pairs,
    device atomic_uint* fused_sync,      // [0..7]=fused_state, [8..]=node_sync (uint2/node)
    device Split* scored_buf,            // [0..scored_cap-1]=scored_splits, followed by uint2 scored_meta[]
    device const uchar* node_fused,
    device const Split* candidates,
    device const float2* scales,
    device const float* cuts,
    device const uint* cut_counts,
    device const float* minima,
    device const long2* node_sums,
    device atomic_uint* node_cut,
    device const uint* histogram,
    device const uint* parent_histogram,
    device const HistSubtract* subtraction,
    device uint* out_nodes,
    device TreeMeta* out_meta,
    device PredictBinNode* out_bin_nodes,
    device const uint* history_categories,
    device uint* emitted_categories,
    constant ScoreSelectApplyParams& sap,
    uint tid, uint threads, uint lane, uint group, uint groups,
    threadgroup uint* scratch,
    threadgroup uint* totals,
    threadgroup uint* cat_totals,
    threadgroup atomic_uint* first_error_ptr) {
  constant TreeDriverParams& p = sap.driver;
  constant FusedHistEvalParams& fp = sap.fused;
  constant SplitParams& sp = p.split;
  constant ScreenParams& scr = fp.scr;
  uint sflags = sap.score_flags;
  bool is_8b = (sflags & kScoreSelectHist8B) != 0u;
  bool use_scorer2 = (sflags & kScoreSelectFusedScore) != 0u;
  bool deferred = AlwaysDeferred || ((sflags & kScoreSelectDeferred) != 0u);
  bool no_fallback = (sflags & kScoreSelectNoFallback) != 0u;
  bool dense_root = (sflags & kScoreSelectDenseRoot) != 0u;
  bool plan = !Emit && ((p.control_flags & kTreeDriverPlanPartitions) != 0u);

  device atomic_uint* fused_state = fused_sync;
  device atomic_uint* node_sync = fused_sync + 8u;
  device Split* scored_splits = scored_buf;
  device uint2* scored_meta = reinterpret_cast<device uint2*>(scored_buf + fp.scored_cap);

  TreeDriverState local_state = state[0];
  uint frontier = local_state.frontier_count, depth = local_state.depth, created = local_state.node_count;
  bool overflow = !local_state.error && frontier > kTreeDriverSlots;
  bool active = !local_state.error && !overflow && frontier > 0u;
  float2 scale = scales[sp.group];
  float2 unb(-INFINITY, INFINITY);

  // Phase 1: Exact binary64 scoring over compact ScreenSurvivor list (compile-time pruned when PreScored).
  if (!PreScored && active) {
    uint total_surv = min(atomic_load_explicit(fused_state + 0u, memory_order_relaxed), fp.surv_cap);
    for (uint gid = tid; gid < total_surv; gid += threads) {
      ScreenSurvivor s = survivors[gid];
      float cur_cut = -INFINITY;
      if (scr.node_cut) {
        uint key = atomic_load_explicit(node_cut + scr.cut_offset + s.node, memory_order_relaxed);
        float gcut = screen_decode_key(key);
        if (gcut > -INFINITY) cur_cut = max(cur_cut, screen_safe_cutoff(gcut));
      }
      uint cur_best = atomic_load_explicit(node_sync + s.node * 2u + 1u, memory_order_relaxed);
      if (cur_best) {
        float bcut = screen_decode_key(cur_best);
        if (bcut > -INFINITY) cur_cut = max(cur_cut, screen_safe_cutoff(bcut));
      }
      if (cur_cut > -INFINITY && s.hi < cur_cut) continue;
      long2 total_int = dense_root ? screen_root_total(scales, sp) : node_sums[s.node];
      long2 left(s.left.g, s.left.h);
      long2 right = total_int - left;
      if (cur_cut > -INFINITY && !(as_type<uint>(sp.reg_alpha) & 0x7fffffffu) &&
          !(as_type<uint>(sp.max_delta_step) & 0x7fffffffu) && isfinite(sp.reg_lambda)) {
        float p_lo = 0.0f, p_hi = 0.0f;
        if (screen_parent_gain_tight(total_int, scale, sp, p_lo, p_hi)) {
          float t_lo = 0.0f, t_hi = 0.0f;
          uint cls = screen_candidate_tight(left, right, scale, p_lo, p_hi, sp, t_lo, t_hi);
          if (cls == kScreenInvalid || (cls == kScreenValid && t_hi < cur_cut)) continue;
        }
      }
      Split cand = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0};
      uint bin = s.bin & 0xffu;
      bool reverse = (s.bin >> 8) != 0u;
      float threshold = reverse ? (bin == 0u ? minima[s.feature] : cuts[ulong(s.feature) * sp.bins + bin - 1u])
                                : cuts[ulong(s.feature) * sp.bins + bin];
      if (use_scorer2)
        screen_exact<2>(cand, left, right, scale, threshold, uint(reverse), s.feature, sp);
      else
        screen_exact<1>(cand, left, right, scale, threshold, uint(reverse), s.feature, sp);
      if (cand.feature < 0 || !(cand.gain > -INFINITY)) continue;
      if (scr.inherit & kScreenBinCut)
        cand.reserved = screen_encode_bin_cut(bin, reverse, cut_counts[s.feature], s.feature, threshold, cuts, sp);
      uint gkey = fp32_order_key(cand.gain);
      if (gkey < atomic_load_explicit(node_sync + s.node * 2u + 1u, memory_order_relaxed)) continue;
      uint ord = reverse ? (256u + (255u - bin)) : bin;
      uint tie = (s.feature << 10) | ord;
      float3 node_stats = (!dense_root && (scr.inherit & 1u)) ?
          (use_scorer2 ? screen_inherited_parent<2>(total_int, scale, selected_splits + (s.node >> 1), s.node & 1u)
                       : screen_inherited_parent<1>(total_int, scale, selected_splits + (s.node >> 1), s.node & 1u)) :
          (use_scorer2 ? screen_parent_stats<2>(total_int, scale, sp, unb)
                       : screen_parent_stats<1>(total_int, scale, sp, unb));
      cand.parent_weight = node_stats.x;
      cand.total_g = node_stats.y;
      cand.total_h = node_stats.z;
      fused_publish_scored_split(s.node, gkey, tie, cand, fused_state, node_cut,
                                 scored_splits, scored_meta, node_sync, fp);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }

  // Phase 2: Rare exact-pair fallback (compile-time pruned when PreScored, keeping VGPRs minimal).
  if (!PreScored && active) {
    uint total_exact = atomic_load_explicit(fused_state + 2u, memory_order_relaxed);
    if (total_exact > 0u) {
      for (uint blk = group; blk < total_exact; blk += groups) {
        ScreenExactPair pair = exact_pairs[blk];
        uint node = pair.node, feature = pair.feature, count = cut_counts[feature];
        long2 total_int = dense_root ? screen_root_total(scales, sp) : node_sums[node];
        float global_cut = -INFINITY;
        if (scr.node_cut) {
          uint key = 0u;
          if (lane == 0u) key = atomic_load_explicit(node_cut + scr.cut_offset + node, memory_order_relaxed);
          float v = screen_decode_key(simd_broadcast(key, 0));
          if (v > -INFINITY) global_cut = screen_safe_cutoff(v);
        }
        float parent_lo = 0.0f, parent_hi = 0.0f;
        bool can_screen = global_cut > -INFINITY &&
                          !(as_type<uint>(sp.reg_alpha) & 0x7fffffffu) &&
                          !(as_type<uint>(sp.max_delta_step) & 0x7fffffffu) &&
                          isfinite(sp.reg_lambda) &&
                          screen_parent_gain_tight(total_int, scale, sp, parent_lo, parent_hi);
        float3 node_stats = (!dense_root && (scr.inherit & 1u)) ?
            (use_scorer2 ? screen_inherited_parent<2>(total_int, scale, selected_splits + (node >> 1), node & 1u)
                         : screen_inherited_parent<1>(total_int, scale, selected_splits + (node >> 1), node & 1u)) :
            (use_scorer2 ? screen_parent_stats<2>(total_int, scale, sp, unb)
                         : screen_parent_stats<1>(total_int, scale, sp, unb));
        float w = node_stats.x;
        Split initial = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, node_stats.y, node_stats.z};
        initial.parent_weight = w;
        Split best = initial;
        uint order = 0xffffffffu;
        uint slot_h = node;
        device const uint* hsrc = histogram;
        bool term_sub = !dense_root && ((scr.inherit & kScreenTerminalSub) != 0u);
        bool sub_derived = false;
        ulong parent_bin_base = 0ul;
        ulong built_bin_base = 0ul;
        if (!dense_root && (term_sub || (fp.hp.tasks & kHistogramPairSlots))) {
          HistSubtract task = subtraction[node >> 1];
          bool derived = (node == task.other);
          bool pair_slots = (fp.hp.tasks & kHistogramPairSlots) != 0u;
          if (term_sub && derived) {
            sub_derived = true;
            parent_bin_base = (ulong(task.parent) * sp.cols + feature) * (sp.bins + 1u);
            uint bslot = pair_slots ? (node >> 1) : task.built;
            built_bin_base = (ulong(bslot) * sp.cols + feature) * (sp.bins + 1u);
          } else if (derived) {
            hsrc = parent_histogram;
            slot_h = task.parent;
          } else {
            slot_h = pair_slots ? (node >> 1) : node;
          }
        }
        ulong bin_base = (ulong(slot_h) * sp.cols + feature) * (sp.bins + 1u);
        long2 miss(0);
        if (scr.inherit & kScreenCsrMissing) {
          ulong2 part(0);
          for (uint bin = lane; bin < count; bin += 32u) {
            long2 bv = sub_derived
                ? (score_select_load_bin(parent_histogram, parent_bin_base + bin, is_8b,
                                         sap.hist8_count_mask, sap.hist8_count_shift, sap.hist8_unit_hi) -
                   score_select_load_bin(histogram, built_bin_base + bin, is_8b,
                                         sap.hist8_count_mask, sap.hist8_count_shift, sap.hist8_unit_hi))
                : score_select_load_bin(hsrc, bin_base + bin, is_8b,
                                        sap.hist8_count_mask, sap.hist8_count_shift, sap.hist8_unit_hi);
            part += as_type<ulong2>(bv);
          }
          miss = total_int - as_type<long2>(histogram_simd_total<false>(part));
        } else {
          miss = sub_derived
              ? (score_select_load_bin(parent_histogram, parent_bin_base + sp.bins, is_8b,
                                       sap.hist8_count_mask, sap.hist8_count_shift, sap.hist8_unit_hi) -
                 score_select_load_bin(histogram, built_bin_base + sp.bins, is_8b,
                                       sap.hist8_count_mask, sap.hist8_count_shift, sap.hist8_unit_hi))
              : score_select_load_bin(hsrc, bin_base + sp.bins, is_8b,
                                      sap.hist8_count_mask, sap.hist8_count_shift, sap.hist8_unit_hi);
        }
        bool has_missing = (miss.x != 0 || miss.y != 0);
        long2 present = total_int - miss;
        long2 carry(0);
        for (uint base = 0u; base < count; base += 32u) {
          uint bin = base + lane;
          bool in_range = bin < count;
          long2 v(0);
          if (in_range) {
            v = sub_derived
                ? (score_select_load_bin(parent_histogram, parent_bin_base + bin, is_8b,
                                         sap.hist8_count_mask, sap.hist8_count_shift, sap.hist8_unit_hi) -
                   score_select_load_bin(histogram, built_bin_base + bin, is_8b,
                                         sap.hist8_count_mask, sap.hist8_count_shift, sap.hist8_unit_hi))
                : score_select_load_bin(hsrc, bin_base + bin, is_8b,
                                        sap.hist8_count_mask, sap.hist8_count_shift, sap.hist8_unit_hi);
          }
          long2 pfx = histogram_prefix(v, lane);
          long2 left = carry + pfx;
          carry = histogram_broadcast(left, 31);
          bool nonzero = (v.x != 0 || v.y != 0);
          if (in_range && (nonzero || bin == 0u)) {
            bool run_exact = true;
            if (can_screen) {
              float lo = 0.0f, hi = 0.0f;
              uint cls = screen_candidate_tight(left, total_int - left, scale, parent_lo, parent_hi, sp, lo, hi);
              run_exact = (cls == kScreenUncertain) || (cls == kScreenValid && hi >= global_cut);
            }
            if (run_exact) {
              ScreenHeld held = {bin, kScreenValid, 0, left, total_int - left};
              if (use_scorer2)
                screen_simd_score<2, false>(best, order, held, initial, count, feature, scale, cuts, minima, sp, scr.inherit);
              else
                screen_simd_score<1, false>(best, order, held, initial, count, feature, scale, cuts, minima, sp, scr.inherit);
            }
          }
          if (has_missing && in_range && (nonzero || bin + 1u == count)) {
            long2 b_right = present - (left - v);
            long2 b_left = total_int - b_right;
            bool run_exact = true;
            if (can_screen) {
              float lo = 0.0f, hi = 0.0f;
              uint cls = screen_candidate_tight(b_left, b_right, scale, parent_lo, parent_hi, sp, lo, hi);
              run_exact = (cls == kScreenUncertain) || (cls == kScreenValid && hi >= global_cut);
            }
            if (run_exact) {
              ScreenHeld held = {bin | 0x100u, kScreenValid, 0, b_left, b_right};
              if (use_scorer2)
                screen_simd_score<2, false>(best, order, held, initial, count, feature, scale, cuts, minima, sp, scr.inherit);
              else
                screen_simd_score<1, false>(best, order, held, initial, count, feature, scale, cuts, minima, sp, scr.inherit);
            }
          }
        }
        float maximum = simd_max(best.gain);
        uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
        uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
        if (lane == winner && best.feature >= 0 && best.gain > -INFINITY) {
          uint gkey = fp32_order_key(best.gain);
          uint tie = (feature << 10) | order;
          fused_publish_scored_split(node, gkey, tie, best, fused_state, node_cut,
                                     scored_splits, scored_meta, node_sync, fp);
        }
      }
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
  }

  // Phase 3: Select winning Split per node -> win_src[slot]
  //   0xffffffffu        : empty fused node (synthesize leaf)
  //   0x00000000..7ffffff: index into scored_splits[]
  //   0x80000000 | feat  : index into candidates[slot * cols + feat] (fallback)
  if (!tid) atomic_store_explicit(first_error_ptr, 0xffffffffu, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint accepted = 0u, total_tiles = 0u;
  uint pshift = (p.partition.padding & kPartitionTile512) ? 9u : 8u;
  uint pmask = (1u << pshift) - 1u;
  uint max_parents = max(1u, (p.node_capacity + 1u) >> 3);
  for (uint base = 0u; active && base < frontier; base += threads) {
    uint slot = base + tid;
    bool expand = false, evaluate = false;
    uint wsrc = 0xffffffffu;
    uint tiles = 0u, pcnt = 0u;
    if (slot < frontier) {
      bool is_fused = no_fallback || (node_fused[slot] != 0u);
      if (is_fused) {
        uint cur = atomic_load_explicit(node_sync + slot * 2u, memory_order_relaxed);
        if (cur != 0u) {
          uint best_idx = cur - 1u;
          uint2 meta = scored_meta[best_idx];
          uint next = meta.y;
          if (next != 0u) {
            uint best_tie = meta.x;
            float best_gain = scored_splits[best_idx].gain;
            while (next != 0u) {
              uint idx = next - 1u;
              uint2 m = scored_meta[idx];
              float g = scored_splits[idx].gain;
              if (g > best_gain || (g == best_gain && m.x < best_tie)) {
                best_gain = g; best_tie = m.x; best_idx = idx;
              }
              next = m.y;
            }
          }
          wsrc = best_idx;
          device const Split* sp_ptr = scored_splits + best_idx;
          float g = sp_ptr->gain;
          expand = sp_ptr->feature >= 0 && g > 0.0f &&
                   fp32_greater_equal(g, p.min_gain) && depth < p.max_depth;
          evaluate = !Emit && expand && depth + 1u < p.max_depth &&
                     max(sp_ptr->left_h, sp_ptr->right_h) >= 2.0f * sp.min_child_weight;
        }
      } else {
        device const Split* row = candidates + ulong(slot) * sp.cols;
        float bg = -INFINITY;
        uint bf = 0u;
        for (uint f = 0u; f < sp.cols; ++f) {
          float g = row[f].gain;
          if (g > bg) { bg = g; bf = f; }
        }
        wsrc = 0x80000000u | bf;
        device const Split* sp_ptr = row + bf;
        float g = sp_ptr->gain;
        expand = sp_ptr->feature >= 0 && g > 0.0f &&
                 fp32_greater_equal(g, p.min_gain) && depth < p.max_depth;
        evaluate = !Emit && expand && depth + 1u < p.max_depth &&
                   max(sp_ptr->left_h, sp_ptr->right_h) >= 2.0f * sp.min_child_weight;
      }
      if (plan && evaluate) {
        pcnt = counts[slot];
        tiles = (pcnt + pmask) >> pshift;
      }
    }
    uint inc = uint(expand) + (uint(evaluate) << 16);
    uint rank = simd_prefix_exclusive_sum(inc);
    uint sum = simd_sum(inc);
    uint trank = plan ? simd_prefix_exclusive_sum(tiles) : 0u;
    uint tsum = plan ? simd_sum(tiles) : 0u;
    if (!lane) {
      totals[group] = sum;
      if (plan) cat_totals[group] = tsum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint chunk = 0u, tchunk = 0u;
    rank += accepted;
    trank += total_tiles;
    for (uint i = 0u; i < groups; ++i) {
      uint total = totals[i];
      if (i < group) rank += total;
      chunk += total;
      if (plan) {
        uint tt = cat_totals[i];
        if (i < group) trank += tt;
        tchunk += tt;
      }
    }
    if (slot < frontier) {
      atomic_store_explicit(node_sync + slot * 2u, wsrc, memory_order_relaxed);
      scratch[slot] = rank | (uint(expand) << 31) | (uint(evaluate) << 30);
      if (plan && evaluate) {
        uint sel = rank >> 16;
        if (sel < max_parents) {
          uint poff = offsets[slot], child = 2u * sel;
          reinterpret_cast<device PartitionSegment*>(selected_children)[sel] =
              PartitionSegment{poff, poff + pcnt, trank, trank + tiles, child, child + 1u};
        }
      }
      uint id = ids[slot], position = created + 2u * (rank & 0xffffu), error = 0xffffffffu;
      if (id >= position || id >= p.node_capacity) error = 2u * slot;
      else if (expand && (position > p.node_capacity || p.node_capacity - position < 2u)) error = 2u * slot + 1u;
      if (error != 0xffffffffu) atomic_fetch_min_explicit(first_error_ptr, error, memory_order_relaxed);
    }
    accepted += chunk;
    total_tiles += tchunk;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }

  // Phase 4a: 1-thread-per-slot vectorized 6 x uint4 materialization into history[] & flags[]
  // BEFORE overwriting selected_splits[] (which still holds inherited parent splits).
  uint error = atomic_load_explicit(first_error_ptr, memory_order_relaxed);
  for (uint slot = tid; active && slot < frontier && slot <= error / 2u; slot += threads) {
    uint id = ids[slot];
    uint wsrc = atomic_load_explicit(node_sync + slot * 2u, memory_order_relaxed);
    if (wsrc == 0xffffffffu) {
      long2 total_int = dense_root ? screen_root_total(scales, sp) : node_sums[slot];
      float3 stats = (!dense_root && (scr.inherit & 1u)) ?
          screen_inherited_parent<1>(total_int, scale, selected_splits + (slot >> 1), slot & 1u) :
          (PreScored ? screen_parent_stats<1>(total_int, scale, sp, unb) :
           use_scorer2 ? screen_parent_stats<2>(total_int, scale, sp, unb)
                       : screen_parent_stats<1>(total_int, scale, sp, unb));
      Split win = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, stats.x, stats.x, stats.y, stats.z};
      win.parent_weight = stats.x;
      if (slot == error / 2u) {
        if (error & 1u) {
          history[id] = win;
          flags[id] = kTreeDriverEvaluated;
        }
        break;
      }
      uint packed = scratch[slot], rank = packed & 0xffffu;
      bool expand = (packed >> 31) != 0u;
      history[id] = win;
      flags[id] = expand ? (kTreeDriverEvaluated | kTreeDriverExpanded) : kTreeDriverEvaluated;
      if (expand) {
        uint left = created + 2u * rank;
        flags[left] = 0u;
        flags[left + 1u] = 0u;
      }
      continue;
    }
    device const Split* src_ptr = (wsrc & 0x80000000u)
        ? (candidates + ulong(slot) * sp.cols + (wsrc & 0x7fffffffu))
        : (scored_splits + wsrc);
    SplitU4 v = tree_driver_load_split_u4(src_ptr);
    int feat = int(v.w1.z);
    if (!AlwaysDeferred && !deferred && feat >= 0) {
      Split tmp = *src_ptr;
      v.w1.x = as_type<uint>(split_parent_cover(tmp, scale.y));
    }
    if (plan && feat >= 0 && !v.w3.x) {
      uint bcut = tree_driver_find_bin_cut_scalar(feat, v.w3.x, v.w0.z, as_type<float>(v.w0.y),
                                                  cuts, cut_counts, sp.bins);
      v.w0.z = (bcut != 0xffffffffu) ? (kSplitBinCutTag | bcut) : kSplitBinCutNone;
    }
    if (slot == error / 2u) {
      if (error & 1u) {
        tree_driver_store_split_u4(history + id, v);
        flags[id] = kTreeDriverEvaluated;
      }
      break;
    }
    uint packed = scratch[slot], rank = packed & 0xffffu;
    bool expand = (packed >> 31) != 0u;
    tree_driver_store_split_u4(history + id, v);
    flags[id] = expand ? (kTreeDriverEvaluated | kTreeDriverExpanded) : kTreeDriverEvaluated;
    if (expand) {
      uint left = created + 2u * rank;
      flags[left] = 0u;
      flags[left + 1u] = 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  // Phase 4b: 1-thread-per-slot non-terminal next-frontier compaction + inline partition planning.
  bool dyn_u64 = !Emit && ((p.control_flags & kTreeDriverDynamicU64) != 0u);
  uint prev_u64 = (!Emit && depth) ? ctrl->level_u64 : 0u;
  uint max_child = 0u;
  if (!Emit && active) {
    if (dyn_u64 && tid == 0u) totals[1] = 0u;
    if (dyn_u64) threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lmax = 0u;
    for (uint slot = tid; slot < frontier && 2u * slot + 1u < error; slot += threads) {
      uint packed = scratch[slot];
      if (!(packed & (1u << 30))) continue;
      uint id = ids[slot];
      uint left = created + 2u * (packed & 0xffffu);
      uint sel = (packed >> 16) & 0x3fffu;
      uint child = 2u * sel;
      SplitU4 v = tree_driver_load_split_u4(history + id);
      next_ids[child] = left;
      next_ids[child + 1u] = left + 1u;
      device uint4* ns = reinterpret_cast<device uint4*>(next_sums + child);
      ns[0] = v.w4;
      ns[1] = v.w5;
      tree_driver_store_split_u4(selected_splits + sel, v);
      parent_histograms[sel] = slot;
      if (plan) {
        selected_counts[child] = selected_counts[child + 1u] = 0u;
        uint res = v.w0.z;
        selected_offsets[sel] = ((res & kSplitBinCutMask) == kSplitBinCutTag) ? (res & 0xffffu) : 0xffffffffu;
      } else {
        selected_counts[sel] = counts[slot];
        selected_offsets[sel] = offsets[slot];
        selected_children[sel] = int2(int(child), int(child + 1u));
      }
      if (dyn_u64) {
        uint pcnt = counts[slot];
        long lh = as_type<long>((ulong(v.w4.w) << 32) | ulong(v.w4.z));
        long rh = as_type<long>((ulong(v.w5.w) << 32) | ulong(v.w5.z));
        lmax = max(lmax, tree_driver_child_max_count_lh(lh, rh, pcnt, scales, p));
      }
    }
    if (dyn_u64) {
      uint wmax = simd_max(lmax);
      if (!lane && wmax)
        atomic_fetch_max_explicit(reinterpret_cast<threadgroup atomic_uint*>(totals + 1u), wmax, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      max_child = totals[1];
    }
  }

  // Phase 5: Update state, reset fused_state + next-level node_sync, prepare ctrl OR emit Nodes!
  if (tid < 8u) {
    uint init_val = (tid == 3u || tid == 4u || tid == 6u || tid == 7u) ? 1u : 0u;
    atomic_store_explicit(fused_state + tid, init_val, memory_order_relaxed);
  }
  local_state.frontier_count = 0u;
  local_state.depth = depth + 1u;
  if (overflow) local_state.error = kTreeDriverCapacityError;
  else if (active && error != 0xffffffffu)
    local_state.error = (error & 1u) ? kTreeDriverCapacityError : kTreeDriverNodeError;
  else if (active) {
    local_state.node_count = created + 2u * (accepted & 0xffffu);
    local_state.frontier_count = Emit ? 0u : (2u * (accepted >> 16));
  }
  if (!Emit) {
    uint clear_sync = 2u * local_state.frontier_count;
    for (uint i = tid; i < clear_sync; i += threads)
      atomic_store_explicit(node_sync + i, 0u, memory_order_relaxed);
    if (tid < 23u) {
      if (dyn_u64) {
        TreeDriverU64State u64s = tree_driver_eval_u64(true, local_state.depth,
                                                       local_state.error ? 0u : local_state.frontier_count,
                                                       prev_u64, max_child, scales, p);
        tree_driver_prepare_block<true>(local_state, ctrl, p, tid, plan, total_tiles, u64s);
      } else if (tid < 15u) {
        tree_driver_prepare_block<false>(local_state, ctrl, p, tid, plan, total_tiles);
      }
    }
    if (tid == 0u) state[0] = local_state;
    return;
  }
  if (tid == 0u) state[0] = local_state;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  auto parent_of = reinterpret_cast<threadgroup ushort*>(scratch);
  auto left_of = parent_of + kTreeEmitNodes / 2u;
  if (sap.emit.flags & kTreeEmitBatchOffset)
    tree_emit_nodes_applied_body<true>(state, flags, reinterpret_cast<device uint*>(history),
                                       out_nodes, out_meta, scales, cuts, cut_counts, out_bin_nodes,
                                       history_categories, emitted_categories, sap.emit,
                                       tid, threads, group, groups, lane,
                                       parent_of, left_of, totals, cat_totals);
  else
    tree_emit_nodes_applied_body<false>(state, flags, reinterpret_cast<device uint*>(history),
                                        out_nodes, out_meta, scales, cuts, cut_counts, out_bin_nodes,
                                        history_categories, emitted_categories, sap.emit,
                                        tid, threads, group, groups, lane,
                                        parent_of, left_of, totals, cat_totals);
}

kernel void score_select_apply_prepare_block(
    device TreeDriverState* state [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const uint* counts [[buffer(2)]],
    device const uint* offsets [[buffer(3)]],
    device Split* history [[buffer(4)]],
    device uint* flags [[buffer(5)]],
    device uint* next_ids [[buffer(6)]],
    device IntPair* next_sums [[buffer(7)]],
    device Split* selected_splits [[buffer(8)]],
    device uint* selected_counts [[buffer(9)]],
    device uint* selected_offsets [[buffer(10)]],
    device int2* selected_children [[buffer(11)]],
    device uint* parent_histograms [[buffer(12)]],
    device TreeDriverControlBlock* ctrl [[buffer(13)]],
    device const ScreenSurvivor* survivors [[buffer(14)]],
    device const ScreenExactPair* exact_pairs [[buffer(15)]],
    device atomic_uint* fused_sync [[buffer(16)]],
    device Split* scored_buf [[buffer(17)]],
    device const uchar* node_fused [[buffer(18)]],
    device const Split* candidates [[buffer(19)]],
    device const float2* scales [[buffer(20)]],
    device const float* cuts [[buffer(21)]],
    device const uint* cut_counts [[buffer(22)]],
    device const float* minima [[buffer(23)]],
    device const long2* node_sums [[buffer(24)]],
    device atomic_uint* node_cut [[buffer(25)]],
    device const uint* histogram [[buffer(26)]],
    device const uint* parent_histogram [[buffer(27)]],
    device const HistSubtract* subtraction [[buffer(28)]],
    constant ScoreSelectApplyParams& sap [[buffer(29)]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  threadgroup uint scratch[kTreeDriverSlots];
  threadgroup uint totals[32];
  threadgroup uint cat_totals[32];
  threadgroup atomic_uint first_error;
  score_select_apply_body<false, false>(
      state, ids, counts, offsets, history, flags, next_ids, next_sums, selected_splits,
      selected_counts, selected_offsets, selected_children, parent_histograms, ctrl,
      survivors, exact_pairs, fused_sync, scored_buf, node_fused, candidates, scales,
      cuts, cut_counts, minima, node_sums, node_cut, histogram, parent_histogram, subtraction,
      nullptr, nullptr, nullptr, nullptr, nullptr, sap,
      tid, threads, lane, group, groups,
      scratch, totals, cat_totals, &first_error);
}

// VGPR-clean PreScored specialization (zero binary64 scoring / exact_pairs codegen):
// replaces select_splits_fused_* + tree_driver_apply_prepare_block!
kernel void select_apply_prepare_fused_block(
    device TreeDriverState* state [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device const uint* counts [[buffer(2)]],
    device const uint* offsets [[buffer(3)]],
    device Split* history [[buffer(4)]],
    device uint* flags [[buffer(5)]],
    device uint* next_ids [[buffer(6)]],
    device IntPair* next_sums [[buffer(7)]],
    device Split* selected_splits [[buffer(8)]],
    device uint* selected_counts [[buffer(9)]],
    device uint* selected_offsets [[buffer(10)]],
    device int2* selected_children [[buffer(11)]],
    device uint* parent_histograms [[buffer(12)]],
    device TreeDriverControlBlock* ctrl [[buffer(13)]],
    device atomic_uint* fused_sync [[buffer(14)]],
    device Split* scored_buf [[buffer(15)]],
    device const uchar* node_fused [[buffer(16)]],
    device const Split* candidates [[buffer(17)]],
    device const float2* scales [[buffer(18)]],
    device const float* cuts [[buffer(19)]],
    device const uint* cut_counts [[buffer(20)]],
    device const long2* node_sums [[buffer(21)]],
    constant ScoreSelectApplyParams& sap [[buffer(22)]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  threadgroup uint scratch[kTreeDriverSlots];
  threadgroup uint totals[32];
  threadgroup uint cat_totals[32];
  threadgroup atomic_uint first_error;
  score_select_apply_body<true, false, false>(
      state, ids, counts, offsets, history, flags, next_ids, next_sums, selected_splits,
      selected_counts, selected_offsets, selected_children, parent_histograms, ctrl,
      nullptr, nullptr, fused_sync, scored_buf, node_fused, candidates, scales,
      cuts, cut_counts, nullptr, node_sums, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr, sap,
      tid, threads, lane, group, groups,
      scratch, totals, cat_totals, &first_error);
}

kernel void select_apply_emit_fused_block(
    device TreeDriverState* state [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device Split* history [[buffer(2)]],
    device uint* flags [[buffer(3)]],
    device Split* selected_splits [[buffer(4)]],
    device atomic_uint* fused_sync [[buffer(5)]],
    device Split* scored_buf [[buffer(6)]],
    device const uchar* node_fused [[buffer(7)]],
    device const Split* candidates [[buffer(8)]],
    device const float2* scales [[buffer(9)]],
    device const float* cuts [[buffer(10)]],
    device const uint* cut_counts [[buffer(11)]],
    device const long2* node_sums [[buffer(12)]],
    device uint* out_nodes [[buffer(13)]],
    device TreeMeta* out_meta [[buffer(14)]],
    device PredictBinNode* out_bin_nodes [[buffer(15)]],
    device const uint* history_categories [[buffer(16)]],
    device uint* emitted_categories [[buffer(17)]],
    constant ScoreSelectApplyParams& sap [[buffer(18)]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  threadgroup uint scratch[kTreeEmitNodes / 4u + 1024u];
  threadgroup uint totals[32];
  threadgroup uint cat_totals[32];
  threadgroup atomic_uint first_error;
  score_select_apply_body<true, true, false>(
      state, ids, nullptr, nullptr, history, flags, nullptr, nullptr, selected_splits,
      nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, nullptr, fused_sync, scored_buf, node_fused, candidates, scales,
      cuts, cut_counts, nullptr, node_sums, nullptr, nullptr, nullptr, nullptr,
      out_nodes, out_meta, out_bin_nodes, history_categories, emitted_categories, sap,
      tid, threads, lane, group, groups,
      scratch, totals, cat_totals, &first_error);
}

kernel void score_select_apply_emit_block(
    device TreeDriverState* state [[buffer(0)]],
    device const uint* ids [[buffer(1)]],
    device Split* history [[buffer(2)]],
    device uint* flags [[buffer(3)]],
    device Split* selected_splits [[buffer(4)]],
    device const ScreenSurvivor* survivors [[buffer(5)]],
    device const ScreenExactPair* exact_pairs [[buffer(6)]],
    device atomic_uint* fused_sync [[buffer(7)]],
    device Split* scored_buf [[buffer(8)]],
    device const uchar* node_fused [[buffer(9)]],
    device const Split* candidates [[buffer(10)]],
    device const float2* scales [[buffer(11)]],
    device const float* cuts [[buffer(12)]],
    device const uint* cut_counts [[buffer(13)]],
    device const float* minima [[buffer(14)]],
    device const long2* node_sums [[buffer(15)]],
    device atomic_uint* node_cut [[buffer(16)]],
    device const uint* histogram [[buffer(17)]],
    device const uint* parent_histogram [[buffer(18)]],
    device const HistSubtract* subtraction [[buffer(19)]],
    device uint* out_nodes [[buffer(20)]],
    device TreeMeta* out_meta [[buffer(21)]],
    device PredictBinNode* out_bin_nodes [[buffer(22)]],
    device const uint* history_categories [[buffer(23)]],
    device uint* emitted_categories [[buffer(24)]],
    constant ScoreSelectApplyParams& sap [[buffer(25)]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  threadgroup uint scratch[kTreeEmitNodes / 4u + 1024u];
  threadgroup uint totals[32];
  threadgroup uint cat_totals[32];
  threadgroup atomic_uint first_error;
  score_select_apply_body<false, true>(
      state, ids, nullptr, nullptr, history, flags, nullptr, nullptr, selected_splits,
      nullptr, nullptr, nullptr, nullptr, nullptr,
      survivors, exact_pairs, fused_sync, scored_buf, node_fused, candidates, scales,
      cuts, cut_counts, minima, node_sums, node_cut, histogram, parent_histogram, subtraction,
      out_nodes, out_meta, out_bin_nodes, history_categories, emitted_categories, sap,
      tid, threads, lane, group, groups,
      scratch, totals, cat_totals, &first_error);
}
