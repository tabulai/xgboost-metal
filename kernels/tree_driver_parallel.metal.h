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
    uint count = evaluate ? counts[slot] : 0;
    tiles = count / 256 + uint(count % 256 != 0);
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
// (at most 2 memory round-trips for n <= 1024; O(1) when Split::reserved
// carries a tagged bin_cut). Reads only the 4 scalar fields needed instead of
// copying the full 96-byte Split on all 32 lanes.
inline uint tree_driver_find_bin_cut_warp(device const Split* s, device const float* cuts,
                                          device const uint* cut_counts,
                                          uint bins_stride, uint lane) {
  int feature = s->feature;
  if (feature < 0 || s->split_type) return 0xffffffffu;
  uint res = as_type<uint>(s->reserved);
  if ((res & kSplitBinCutMask) == kSplitBinCutTag) return res & 0xffffu;
  if (res == kSplitBinCutNone) return 0xffffffffu;
  uint n = cut_counts[uint(feature)];
  if (n <= 1u) return 0xffffffffu;
  device const float* column = cuts + ulong(uint(feature)) * bins_stride;
  float threshold = s->threshold;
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
  if ((p.control_flags & kTreeDriverClearFusedState) && tid < 8u) fused_state[tid] = 0u;
  if (tid < 15u) {
    TreeDriverState local_state{1, 1, 0, 0};
    if (tid == 0) {
      ids[0] = 0;
      sums[0] = IntPair{0, 0};
      counts[0] = (p.control_flags & kTreeDriverSampledRows) ? sampled_count[0] : p.partition.rows;
      offsets[0] = 0;
      flags[0] = 0;
      state[0] = local_state;
    }
    tree_driver_prepare_block(local_state, ctrl, p, tid);
  }
}

// Contiguous-control-block parallel apply + prepare (supports >32 frontier
// slots and optional categorical split category copying).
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
    constant TreeDriverParams& p [[buffer(17)]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  threadgroup uint ranks[kTreeDriverSlots];
  threadgroup uint totals[32];
  threadgroup atomic_uint first_error;
  TreeDriverState local_state = state[0];
  uint frontier = local_state.frontier_count, depth = local_state.depth, created = local_state.node_count;
  bool overflow = !local_state.error && frontier > kTreeDriverSlots;
  bool active = !local_state.error && !overflow;
  if (!tid) atomic_store_explicit(&first_error, 0xffffffffu, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint accepted = 0;
  for (uint base = 0; active && base < frontier; base += threads) {
    uint slot = base + tid;
    bool expand = false, evaluate = false;
    if (slot < frontier) {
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
      uint id = ids[slot], position = created + 2 * (rank & 0xffffu), error = 0xffffffffu;
      if (id >= position || id >= p.node_capacity) error = 2 * slot;
      else if (expand && (position > p.node_capacity || p.node_capacity - position < 2)) error = 2 * slot + 1;
      if (error != 0xffffffffu) atomic_fetch_min_explicit(&first_error, error, memory_order_relaxed);
    }
    accepted += chunk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  uint error = atomic_load_explicit(&first_error, memory_order_relaxed);
  bool has_cat = (p.control_flags & kTreeDriverCategorical) != 0;
  for (uint slot = tid; active && slot < frontier && slot <= error / 2; slot += threads) {
    uint id = ids[slot];
    if (slot == error / 2) {
      if (error & 1) {
        Split sp = best[slot];
        if (has_cat && sp.split_type && sp.category_count) {
          ulong dst = ulong(id) * p.split.bins;
          for (uint c = 0; c < sp.category_count; ++c)
            history_categories[dst + c] = cand_categories[sp.category_begin + c];
          sp.category_begin = uint(dst);
        }
        history[id] = sp;
        flags[id] = kTreeDriverEvaluated;
      }
      break;
    }
    uint packed = ranks[slot], rank = packed & 0xffffu;
    bool expand = packed >> 31;
    Split sp = best[slot];
    if (has_cat && sp.split_type && sp.category_count) {
      ulong dst = ulong(id) * p.split.bins;
      for (uint c = 0; c < sp.category_count; ++c)
        history_categories[dst + c] = cand_categories[sp.category_begin + c];
      sp.category_begin = uint(dst);
    }
    history[id] = sp;
    flags[id] = expand ? kTreeDriverEvaluated | kTreeDriverExpanded : kTreeDriverEvaluated;
    if (!expand) continue;
    uint left = created + 2 * rank;
    flags[left] = 0;
    flags[left + 1] = 0;
    if (!(packed & (1u << 30))) continue;
    rank = (packed >> 16) & 0x3fffu;
    uint child = 2 * rank;
    next_ids[child] = left;
    next_ids[child + 1] = left + 1;
    next_sums[child] = sp.left_sum;
    next_sums[child + 1] = sp.right_sum;
    selected_splits[rank] = sp;
    selected_counts[rank] = counts[slot];
    selected_offsets[rank] = offsets[slot];
    selected_children[rank] = int2(int(child), int(child + 1));
    parent_histograms[rank] = slot;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (tid >= 15u) return;
  local_state.frontier_count = 0;
  local_state.depth = depth + 1;
  if (overflow) local_state.error = kTreeDriverCapacityError;
  else if (active && error != 0xffffffffu)
    local_state.error = error & 1 ? kTreeDriverCapacityError : kTreeDriverNodeError;
  else if (active) {
    local_state.node_count = created + 2 * (accepted & 0xffffu);
    local_state.frontier_count = 2 * (accepted >> 16);
  }
  tree_driver_prepare_block(local_state, ctrl, p, tid);
  if (tid == 0) state[0] = local_state;
}

// Contiguous-control-block fused select + apply + prepare (<=32 slots).
// Uses compact 4B cand_gains when kTreeDriverCompactGains is set, 2-level
// warp binary search / Split::reserved bin_cut, parallel TreeDriverControlBlock
// stores, and parallel SIMD copy for categorical split category lists.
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
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  threadgroup uint chosen_feat[kTreeSelectSlots], chosen_bin[kTreeSelectSlots];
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
      uint chosen = 0;
      if (!preselected) {
        float gain = -INFINITY;
        uint feature = 0xffffffffu;
        if (compact_gains) {
          device const float* grow = cand_gains + ulong(slot) * stride;
          for (uint f = lane; f < stride; f += 32u) {
            float other = grow[f];
            if (other > gain || (other == gain && f < feature)) { gain = other; feature = f; }
          }
          float maximum = simd_max(gain);
          chosen = simd_min(gain == maximum ? feature : 0xffffffffu);
          if (chosen == 0xffffffffu || isnan(grow[0])) chosen = 0;
        } else {
          for (uint f = lane; f < stride; f += 32u) {
            float other = row[f].gain;
            if (other > gain || (other == gain && f < feature)) { gain = other; feature = f; }
          }
          float maximum = simd_max(gain);
          chosen = simd_min(gain == maximum ? feature : 0xffffffffu);
          if (chosen == 0xffffffffu || isnan(row[0].gain)) chosen = 0;
        }
      }
      if (!lane) chosen_feat[slot] = chosen;
      if (plan) {
        uint match = tree_driver_find_bin_cut_warp(row + chosen, cuts, cut_counts, p.split.bins, lane);
        if (!lane) chosen_bin[slot] = match;
      }
      if (has_cat) {
        uint id = ids[slot];
        if (id < p.node_capacity && row[chosen].split_type) {
          uint ccnt = min(row[chosen].category_count, p.split.bins);
          uint cbegin = row[chosen].category_begin;
          ulong dst = ulong(id) * p.split.bins;
          for (uint c = lane; c < ccnt; c += 32u)
            history_categories[dst + c] = cand_categories[cbegin + c];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group) return;
  uint slot = lane;
  bool valid = active && slot < frontier;
  uint id = 0;
  Split best_val;
  bool expand = false, evaluate = false;
  if (valid) {
    id = ids[slot];
    best_val = candidates[ulong(slot) * stride + chosen_feat[slot]];
    if (has_cat && best_val.split_type) best_val.category_begin = id * p.split.bins;
    if (plan && best_val.feature >= 0 && !best_val.split_type) {
      uint bcut = chosen_bin[slot];
      best_val.reserved = as_type<float>(bcut != 0xffffffffu ? (kSplitBinCutTag | bcut) : kSplitBinCutNone);
    }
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
    uint count = evaluate ? counts[slot] : 0;
    tiles = count / 256 + uint(count % 256 != 0);
    first = simd_prefix_exclusive_sum(tiles);
    total_tiles = simd_sum(tiles);
  }
  if (valid && 2 * slot < error) {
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
  if (lane >= 15u) return;
  local_state.frontier_count = 0;
  local_state.depth = depth + 1;
  if (overflow) local_state.error = kTreeDriverCapacityError;
  else if (active && error != 0xffffffffu)
    local_state.error = error & 1 ? kTreeDriverCapacityError : kTreeDriverNodeError;
  else if (active) {
    local_state.node_count = created + 2 * (accepted & 0xffffu);
    local_state.frontier_count = 2 * (accepted >> 16);
  }
  tree_driver_prepare_block(local_state, ctrl, p, lane, plan, total_tiles);
  if (lane == 0) state[0] = local_state;
}
