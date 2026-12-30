// Host-streamlining kernels for GPU-driven trees. Row identities are written
// on the GPU instead of by a host loop, and asynchronous rounds emit the host
// replay's Node table so the next round's margin update needs no CPU model.
// The host still replays every tree from the same history and compares its
// Node bytes with this table before publishing the tree.

constant uint kTreeEmitThreads = 256;
constant uint kTreeEmitNodes = 4 * kTreeDriverSlots;
constant uint kTreeEmitSplitWords = 24;
constant uint kTreeEmitNodeWords = 12;

kernel void tree_rows_init(device uint* rows [[buffer(0)]],
                           constant uint& count [[buffer(1)]],
                           uint id [[thread_position_in_grid]]) {
  if (id < count) rows[id] = id;
}

// IEEE binary32 multiplication with round-to-nearest-even and gradual
// underflow, as AArch64 FMUL computes it with FPCR.FZ=0 and FPCR.DN=0. Metal
// arithmetic flushes subnormals, so the exact 48-bit product of the two
// 24-bit significands is rounded explicitly. NaN operands follow the AArch64
// order: first signaling NaN, else first quiet NaN, returned quieted.
inline uint tree_emit_multiply(uint a, uint b) {
  uint power_a = (a >> 23) & 255u, power_b = (b >> 23) & 255u;
  // Fast exact IEEE-754 RN hardware FMUL when both operands and the rounded
  // product are strictly in the normal range (no subnormals, zero, Inf, NaN).
  if (power_a >= 1u && power_a < 255u && power_b >= 1u && power_b < 255u) {
    int sum_exp = int(power_a) + int(power_b);
    if (sum_exp >= 129 && sum_exp <= 379)
      return as_type<uint>(as_type<float>(a) * as_type<float>(b));
  }
  uint sign = (a ^ b) & 0x80000000u;
  uint fraction_a = a & 0x7fffffu, fraction_b = b & 0x7fffffu;
  bool nan_a = power_a == 255 && fraction_a, nan_b = power_b == 255 && fraction_b;
  if (nan_a || nan_b) {
    bool signal_a = nan_a && !(a & 0x400000u), signal_b = nan_b && !(b & 0x400000u);
    return (signal_a ? a : signal_b ? b : nan_a ? a : b) | 0x400000u;
  }
  bool zero_a = !power_a && !fraction_a, zero_b = !power_b && !fraction_b;
  if (power_a == 255 || power_b == 255) return zero_a || zero_b ? 0x7fc00000u : sign | 0x7f800000u;
  if (zero_a || zero_b) return sign;
  // value = significand x 2^(exponent - 150), significand in [2^23, 2^24).
  int exponent_a = int(power_a), exponent_b = int(power_b);
  uint significand_a = fraction_a | 0x800000u, significand_b = fraction_b | 0x800000u;
  if (!power_a) { uint shift = clz(fraction_a) - 8; significand_a = fraction_a << shift; exponent_a = 1 - int(shift); }
  if (!power_b) { uint shift = clz(fraction_b) - 8; significand_b = fraction_b << shift; exponent_b = 1 - int(shift); }
  // The exact product lies in [2^46, 2^48) units of 2^(exponents - 300).
  ulong product = ulong(significand_a) * ulong(significand_b);
  int lead = product >> 47 ? 47 : 46;
  int biased = lead + exponent_a + exponent_b - 173;
  // Subnormal results keep fewer significand bits; the units stay 2^-149.
  int shift = lead - 23 + max(0, 1 - biased);
  if (shift > 48) return sign;
  ulong kept = product >> shift, rest = product & ((1ul << shift) - 1), midpoint = 1ul << (shift - 1);
  if (rest > midpoint || (rest == midpoint && (kept & 1))) ++kept;
  if (biased <= 0) return sign | uint(kept);  // 2^23 encodes the smallest normal
  if (kept >> 24) { kept >>= 1; ++biased; }
  if (biased >= 255) return sign | 0x7f800000u;
  return sign | (uint(biased) << 23) | (uint(kept) & 0x7fffffu);
}

// Validation entry point for exhaustive leaf-scaling sweeps; training does
// not use it. Each thread scales one consecutive binary32 bit pattern.
kernel void tree_emit_multiply_sweep(device uint* output [[buffer(0)]],
                                     constant TreeEmitSweepParams& p [[buffer(1)]],
                                     uint id [[thread_position_in_grid]]) {
  if (id < p.count) output[id] = tree_emit_multiply(p.begin + id, as_type<uint>(p.eta));
}

// One threadgroup of at most kTreeEmitThreads threads emits the Node table
// that the host replay builds from TreeDriverState, flags and Split history.
// Fields are copied as raw words.
// Expansions occur in increasing node-ID order, so an expanded node's left
// child is 1 + 2 x the number of expanded IDs before it. Covers and leaves
// follow the replay: creation values from the parent split, then evaluated
// totals, then applied parent statistics for expanded nodes. An invalid
// driver state emits one zero leaf, keeping the consumer's traversal in
// bounds until the host rejects that round.
template <bool BatchOffset>
inline void tree_emit_nodes_body(device const TreeDriverState* state,
                                 device const uint* flags,
                                 device const uint* history,
                                 device uint* nodes,
                                 device TreeMeta* meta,
                                 constant TreeEmitParams& p,
                                 uint tid, uint threads, uint simd, uint simds, uint lane,
                                 threadgroup ushort* parent_of,
                                 threadgroup uint* totals) {
  TreeDriverState s = state[0];
  uint capacity = min(p.node_capacity, kTreeEmitNodes);
  uint node_begin = BatchOffset ? p.group * p.node_capacity : 0u;
  if (s.error || !s.node_count || s.node_count > capacity) {
    if (tid < kTreeEmitNodeWords) nodes[tid] = tid < 4 ? 0xffffffffu : 0u;
    if (!tid) meta[0] = TreeMeta{node_begin, 1, p.group, p.round, 0, 1, 0};
    return;
  }
  uint count = s.node_count;
  uint chunk = (count + threads - 1) / threads;
  uint begin = min(tid * chunk, count), end = min(begin + chunk, count);
  uint expanded = 0;
  for (uint id = begin; id < end; ++id) expanded += (flags[id] & kTreeDriverExpanded) != 0;
  uint prefix = simd_prefix_exclusive_sum(expanded);
  uint simd_total = simd_sum(expanded);
  if (simd_is_first()) totals[simd] = simd_total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!simd) {
    uint total = lane < simds ? totals[lane] : 0;
    uint scanned = simd_prefix_exclusive_sum(total);
    if (lane < simds) totals[lane] = scanned;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Siblings share a parent. Replay the local expansion prefix in the
  // second loop instead of keeping another per-node table for left children.
  uint first = 1 + 2 * (totals[simd] + prefix);
  uint created = first;
  for (uint id = begin; id < end; ++id) {
    if (!(flags[id] & kTreeDriverExpanded)) continue;
    uint left = created;
    created += 2;
    if (left + 1 >= count) continue;
    parent_of[left >> 1] = ushort(id);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  created = first;
  uint eta = as_type<uint>(p.eta);
  for (uint id = begin; id < end; ++id) {
    uint node[kTreeEmitNodeWords] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0, 0, 0, 0, 0, 0, 0, 0};
    uint status = flags[id];
    if (id) {
      uint parent = parent_of[(id - 1u) >> 1];
      if (parent < id) {
        device const uint* split = history + ulong(parent) * kTreeEmitSplitWords;
        bool left = id & 1u;
        node[3] = parent;
        node[5] = tree_emit_multiply(split[left ? 8 : 9], eta);  // left/right weight
        node[6] = split[left ? 3 : 5];                           // left/right Hessian
      }
    } else if (status & kTreeDriverEvaluated) {
      node[5] = tree_emit_multiply(history[15], eta);            // parent weight
    }
    if (status & kTreeDriverEvaluated) {
      device const uint4* split4 = reinterpret_cast<device const uint4*>(history) + ulong(id) * 6ul;
      node[6] = split4[2].w;                                     // total Hessian
      if ((status & kTreeDriverExpanded) && created + 1u < count) {
        uint4 s0 = split4[0];
        uint4 s1 = split4[1];
        uint stype = split4[3].x;
        uint left = created;
        created += 2;
        node[0] = left;
        node[1] = left + 1;
        node[2] = s1.z;                                          // feature
        node[4] = stype ? 1u : s0.y;                             // threshold
        node[6] = s1.x;                                          // applied parent Hessian
        node[7] = s0.x;                                          // gain
        node[8] = s1.w;                                          // default left
        node[9] = stype;                                         // split type
      }
    }
    device uint4* dst4 = reinterpret_cast<device uint4*>(nodes) + ulong(id) * 3ul;
    dst4[0] = uint4(node[0], node[1], node[2], node[3]);
    dst4[1] = uint4(node[4], node[5], node[6], node[7]);
    dst4[2] = uint4(node[8], node[9], node[10], node[11]);
  }
  if (!tid) meta[0] = TreeMeta{node_begin, count, p.group, p.round, 0, 1, 0};
}

kernel void tree_emit_nodes(device const TreeDriverState* state [[buffer(0)]],
                            device const uint* flags [[buffer(1)]],
                            device const uint* history [[buffer(2)]],
                            device uint* nodes [[buffer(3)]],
                            device TreeMeta* meta [[buffer(4)]],
                            constant TreeEmitParams& p [[buffer(5)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint threads [[threads_per_threadgroup]],
                            uint simd [[simdgroup_index_in_threadgroup]],
                            uint simds [[simdgroups_per_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup ushort parent_of[kTreeEmitNodes / 2];
  threadgroup uint totals[kTreeEmitThreads / 32];
  tree_emit_nodes_body<false>(state, flags, history, nodes, meta, p, tid, threads, simd, simds, lane,
                              parent_of, totals);
}

kernel void tree_emit_nodes_batch(device const TreeDriverState* state [[buffer(0)]],
                                  device const uint* flags [[buffer(1)]],
                                  device const uint* history [[buffer(2)]],
                                  device uint* nodes [[buffer(3)]],
                                  device TreeMeta* meta [[buffer(4)]],
                                  constant TreeEmitParams& p [[buffer(5)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint threads [[threads_per_threadgroup]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint simds [[simdgroups_per_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  threadgroup ushort parent_of[kTreeEmitNodes / 2];
  threadgroup uint totals[kTreeEmitThreads / 32];
  tree_emit_nodes_body<true>(state, flags, history, nodes, meta, p, tid, threads, simd, simds, lane,
                             parent_of, totals);
}

// Fast exact applied parent cover: when both child Hessians are nonnegative
// with >= 10 trailing zero bits and sum < 2^63, RN64(L) + RN64(R) == L + R
// exactly, so split.total_h is already bit-identical to split_parent_cover.
inline uint tree_emit_applied_cover_bits(device const uint* split_words,
                                         device const Split* split_ptr,
                                         float scale_h) {
  long lh = split_ptr->left_sum.h;
  long rh = split_ptr->right_sum.h;
  if (lh >= 0 && rh >= 0) {
    ulong ul = ulong(lh), ur = ulong(rh);
    if (((ul | ur) & 1023ul) == 0ul && (ul + ur) < 0x8000000000000000ul)
      return split_words[11];
  }
  return as_type<uint>(split_parent_cover(*split_ptr, scale_h));
}

// Fused node emission: optionally computes applied_parent_hessian (replacing
// tree_driver_applied_statistics + its barrier), emits compact 8B
// PredictBinNode entries (reusing Split::reserved bin_cut when populated),
// and compacts categorical split sets.
template <bool BatchOffset>
inline void tree_emit_nodes_applied_body(device const TreeDriverState* state,
                                         device const uint* flags,
                                         device uint* history,
                                         device uint* nodes,
                                         device TreeMeta* meta,
                                         device const float2* scales,
                                         device const float* cuts,
                                         device const uint* cut_counts,
                                         device PredictBinNode* bin_nodes,
                                         device const uint* history_categories,
                                         device uint* emitted_categories,
                                         constant TreeEmitAppliedParams& ap,
                                         uint tid, uint threads, uint simd, uint simds, uint lane,
                                         threadgroup ushort* parent_of,
                                         threadgroup ushort* left_of,
                                         threadgroup uint* totals,
                                         threadgroup uint* cat_totals) {
  constant TreeEmitParams& p = ap.emit;
  TreeDriverState s = state[0];
  uint capacity = min(p.node_capacity, kTreeEmitNodes);
  uint node_begin = BatchOffset ? p.group * p.node_capacity : 0u;
  bool emit_bin = (ap.flags & kTreeEmitBinNodes) != 0;
  bool emit_cat = (ap.flags & kTreeEmitCategorical) != 0;
  bool do_applied = (ap.flags & kTreeEmitAppliedStats) != 0;
  bool dense_root = (ap.flags & kTreeEmitDenseRoot) != 0;
  if (s.error || !s.node_count || s.node_count > capacity) {
    if (tid < kTreeEmitNodeWords) nodes[tid] = tid < 4 ? 0xffffffffu : 0u;
    if (!tid) {
      meta[0] = TreeMeta{node_begin, 1, p.group, p.round, 0, 1, 0};
      if (emit_bin) bin_nodes[0] = PredictBinNode{0xc0000000u, 0u};
    }
    return;
  }
  uint count = s.node_count;
  uint chunk = (count + threads - 1) / threads;
  uint begin = min(tid * chunk, count), end = min(begin + chunk, count);
  uint expanded = 0, cat_sum = 0;
  for (uint id = begin; id < end; ++id) {
    bool exp = (flags[id] & kTreeDriverExpanded) != 0;
    expanded += uint(exp);
    if (emit_cat && exp) {
      device const uint* split = history + ulong(id) * kTreeEmitSplitWords;
      if (split[12]) cat_sum += split[14];
    }
  }
  uint prefix = simd_prefix_exclusive_sum(expanded);
  uint simd_total = simd_sum(expanded);
  if (simd_is_first()) totals[simd] = simd_total;
  uint cat_prefix = 0;
  if (emit_cat) {
    cat_prefix = simd_prefix_exclusive_sum(cat_sum);
    uint simd_cat = simd_sum(cat_sum);
    if (simd_is_first()) cat_totals[simd] = simd_cat;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!simd) {
    uint total = lane < simds ? totals[lane] : 0;
    uint scanned = simd_prefix_exclusive_sum(total);
    if (lane < simds) totals[lane] = scanned;
    if (emit_cat) {
      uint ctot = lane < simds ? cat_totals[lane] : 0;
      uint cscan = simd_prefix_exclusive_sum(ctot);
      if (lane < simds) cat_totals[lane] = cscan;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint first = 1 + 2 * (totals[simd] + prefix);
  uint created = first;
  bool strided = !emit_cat && count <= 2048u;
  for (uint id = begin; id < end; ++id) {
    if (!(flags[id] & kTreeDriverExpanded)) {
      if (strided) left_of[id] = 0xffffu;
      continue;
    }
    uint left = created;
    created += 2;
    if (left + 1 >= count) {
      if (strided) left_of[id] = 0xffffu;
      continue;
    }
    parent_of[left >> 1] = ushort(id);
    if (strided) left_of[id] = ushort(left);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint eta = as_type<uint>(p.eta);
  float scale_h = do_applied ? scales[ap.scale_group].y : 0.0f;
  if (strided) {
    // Load-balanced interleaved loop so all 256 threads share internal nodes evenly.
    for (uint id = tid; id < count; id += threads) {
      uint node[kTreeEmitNodeWords] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0, 0, 0, 0, 0, 0, 0, 0};
      uint status = flags[id];
      if (id) {
        uint parent = parent_of[(id - 1u) >> 1];
        if (parent < id) {
          device const uint* split = history + ulong(parent) * kTreeEmitSplitWords;
          bool left = id & 1u;
          node[3] = parent;
          node[5] = tree_emit_multiply(split[left ? 8 : 9], eta);
          node[6] = split[left ? 3 : 5];
        }
      } else if (status & kTreeDriverEvaluated) {
        node[5] = tree_emit_multiply(history[15], eta);
      }
      uint split_reserved = 0;
      if (status & kTreeDriverEvaluated) {
        device uint* split = history + ulong(id) * kTreeEmitSplitWords;
        device const uint4* split4 = reinterpret_cast<device const uint4*>(split);
        uint total_h_bits = split[11];
        node[6] = total_h_bits;
        if (status & kTreeDriverExpanded) {
          uint4 s0 = split4[0];
          uint4 s1 = split4[1];
          uint stype = split[12];
          uint cover_bits = s1.x;
          if (do_applied && (id != 0 || !dense_root)) {
            cover_bits = tree_emit_applied_cover_bits(split, reinterpret_cast<device const Split*>(history) + id, scale_h);
            split[4] = cover_bits;
          }
          uint left = left_of[id];
          if (left != 0xffffu) {
            split_reserved = s0.z;
            node[0] = left;
            node[1] = left + 1;
            node[2] = s1.z;
            node[4] = stype ? 1u : s0.y;
            node[6] = cover_bits;
            node[7] = s0.x;
            node[8] = s1.w;
            node[9] = stype;
          }
        }
      }
      device uint4* dst4 = reinterpret_cast<device uint4*>(nodes) + ulong(id) * 3ul;
      dst4[0] = uint4(node[0], node[1], node[2], node[3]);
      dst4[1] = uint4(node[4], node[5], node[6], node[7]);
      dst4[2] = uint4(node[8], node[9], node[10], node[11]);
      if (emit_bin) {
        PredictBinNode bn;
        if (int(node[0]) < 0) {
          bn = PredictBinNode{0xc0000000u, node[5]};
        } else if (!node[9] && int(node[2]) >= 0 && node[0] < 16384u) {
          uint k = 0xffffu;
          if ((split_reserved & kSplitBinCutMask) == kSplitBinCutTag) {
            k = split_reserved & 0xffffu;
          } else if (split_reserved != kSplitBinCutNone) {
            uint feat = node[2];
            uint nbins = cut_counts[feat];
            device const float* col = cuts + ulong(feat) * ap.hist_bins;
            float thresh = as_type<float>(node[4]);
            uint lo = 0, hi = nbins;
            while (lo < hi) {
              uint mid = lo + ((hi - lo) >> 1);
              if (fp32_less(col[mid], thresh)) lo = mid + 1;
              else hi = mid;
            }
            if (lo + 1 < nbins && fp32_equal(col[lo], thresh)) k = lo;
          }
          if (k < 0xffffu) {
            bn = PredictBinNode{(node[8] ? 0x40000000u : 0u) | (node[0] << 16) | k, node[2]};
          } else if (node[2] < 32768u) {
            bn = PredictBinNode{0x80000000u | (node[8] ? 0x20000000u : 0u) | (node[0] << 15) | node[2], node[4]};
          } else {
            bn = PredictBinNode{0xe0000000u, 0u};
          }
        } else {
          bn = PredictBinNode{0xe0000000u, 0u};
        }
        bin_nodes[id] = bn;
      }
    }
  } else {
    created = first;
    uint cat_cursor = emit_cat ? (cat_totals[simd] + cat_prefix) : 0u;
    for (uint id = begin; id < end; ++id) {
      uint node[kTreeEmitNodeWords] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0, 0, 0, 0, 0, 0, 0, 0};
      uint status = flags[id];
      if (id) {
        uint parent = parent_of[(id - 1u) >> 1];
        if (parent < id) {
          device const uint* split = history + ulong(parent) * kTreeEmitSplitWords;
          bool left = id & 1u;
          node[3] = parent;
          node[5] = tree_emit_multiply(split[left ? 8 : 9], eta);
          node[6] = split[left ? 3 : 5];
        }
      } else if (status & kTreeDriverEvaluated) {
        node[5] = tree_emit_multiply(history[15], eta);
      }
      uint split_reserved = 0;
      if (status & kTreeDriverEvaluated) {
        device uint* split = history + ulong(id) * kTreeEmitSplitWords;
        device const uint4* split4 = reinterpret_cast<device const uint4*>(split);
        node[6] = split[11];
        if (status & kTreeDriverExpanded) {
          uint4 s0 = split4[0];
          uint4 s1 = split4[1];
          uint4 s3 = split4[3];
          uint cover_bits = s1.x;
          if (do_applied && (id != 0 || !dense_root)) {
            cover_bits = tree_emit_applied_cover_bits(split, reinterpret_cast<device const Split*>(history) + id, scale_h);
            split[4] = cover_bits;
          }
          if (created + 1u < count) {
            uint left = created;
            created += 2;
            split_reserved = s0.z;
            node[0] = left;
            node[1] = left + 1;
            node[2] = s1.z;
            node[4] = s3.x ? 1u : s0.y;
            node[6] = cover_bits;
            node[7] = s0.x;
            node[8] = s1.w;
            node[9] = s3.x;
            if (emit_cat && s3.x) {
              uint cbegin = s3.y;
              uint ccnt = s3.z;
              node[10] = cat_cursor;
              node[11] = ccnt;
              for (uint c = 0; c < ccnt; ++c)
                emitted_categories[cat_cursor + c] = history_categories[cbegin + c];
              cat_cursor += ccnt;
            }
          }
        }
      }
      device uint4* dst4 = reinterpret_cast<device uint4*>(nodes) + ulong(id) * 3ul;
      dst4[0] = uint4(node[0], node[1], node[2], node[3]);
      dst4[1] = uint4(node[4], node[5], node[6], node[7]);
      dst4[2] = uint4(node[8], node[9], node[10], node[11]);
      if (emit_bin) {
        PredictBinNode bn;
        if (int(node[0]) < 0) {
          bn = PredictBinNode{0xc0000000u, node[5]};
        } else if (!node[9] && int(node[2]) >= 0 && node[0] < 16384u) {
          uint k = 0xffffu;
          if ((split_reserved & kSplitBinCutMask) == kSplitBinCutTag) {
            k = split_reserved & 0xffffu;
          } else if (split_reserved != kSplitBinCutNone) {
            uint feat = node[2];
            uint nbins = cut_counts[feat];
            device const float* col = cuts + ulong(feat) * ap.hist_bins;
            float thresh = as_type<float>(node[4]);
            uint lo = 0, hi = nbins;
            while (lo < hi) {
              uint mid = lo + ((hi - lo) >> 1);
              if (fp32_less(col[mid], thresh)) lo = mid + 1;
              else hi = mid;
            }
            if (lo + 1 < nbins && fp32_equal(col[lo], thresh)) k = lo;
          }
          if (k < 0xffffu) {
            bn = PredictBinNode{(node[8] ? 0x40000000u : 0u) | (node[0] << 16) | k, node[2]};
          } else if (node[2] < 32768u) {
            bn = PredictBinNode{0x80000000u | (node[8] ? 0x20000000u : 0u) | (node[0] << 15) | node[2], node[4]};
          } else {
            bn = PredictBinNode{0xe0000000u, 0u};
          }
        } else if (emit_cat && node[9] && int(node[2]) >= 0 && node[0] >= 1u && node[0] < 16384u &&
                   node[2] < 32768u && node[11] <= 1u) {
          uint cat_val = node[11] == 1u ? emitted_categories[node[10]] : 0xffffffffu;
          bn = PredictBinNode{0xc0000000u | (node[8] ? 0x20000000u : 0u) | (node[0] << 15) | node[2], cat_val};
        } else {
          bn = PredictBinNode{0xe0000000u, 0u};
        }
        bin_nodes[id] = bn;
      }
    }
  }
  if (!tid) meta[0] = TreeMeta{node_begin, count, p.group, p.round, 0, 1, 0};
}

kernel void tree_emit_nodes_applied(device const TreeDriverState* state [[buffer(0)]],
                                    device const uint* flags [[buffer(1)]],
                                    device uint* history [[buffer(2)]],
                                    device uint* nodes [[buffer(3)]],
                                    device TreeMeta* meta [[buffer(4)]],
                                    device const float2* scales [[buffer(5)]],
                                    device const float* cuts [[buffer(6)]],
                                    device const uint* cut_counts [[buffer(7)]],
                                    device PredictBinNode* bin_nodes [[buffer(8)]],
                                    device const uint* history_categories [[buffer(9)]],
                                    device uint* emitted_categories [[buffer(10)]],
                                    constant TreeEmitAppliedParams& ap [[buffer(11)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint threads [[threads_per_threadgroup]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint simds [[simdgroups_per_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup ushort parent_of[kTreeEmitNodes / 2];
  threadgroup ushort left_of[2048];
  threadgroup uint totals[kTreeEmitThreads / 32];
  threadgroup uint cat_totals[kTreeEmitThreads / 32];
  tree_emit_nodes_applied_body<false>(state, flags, history, nodes, meta, scales, cuts, cut_counts,
                                      bin_nodes, history_categories, emitted_categories, ap,
                                      tid, threads, simd, simds, lane, parent_of, left_of, totals, cat_totals);
}

kernel void tree_emit_nodes_batch_applied(device const TreeDriverState* state [[buffer(0)]],
                                          device const uint* flags [[buffer(1)]],
                                          device uint* history [[buffer(2)]],
                                          device uint* nodes [[buffer(3)]],
                                          device TreeMeta* meta [[buffer(4)]],
                                          device const float2* scales [[buffer(5)]],
                                          device const float* cuts [[buffer(6)]],
                                          device const uint* cut_counts [[buffer(7)]],
                                          device PredictBinNode* bin_nodes [[buffer(8)]],
                                          device const uint* history_categories [[buffer(9)]],
                                          device uint* emitted_categories [[buffer(10)]],
                                          constant TreeEmitAppliedParams& ap [[buffer(11)]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint threads [[threads_per_threadgroup]],
                                          uint simd [[simdgroup_index_in_threadgroup]],
                                          uint simds [[simdgroups_per_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
  threadgroup ushort parent_of[kTreeEmitNodes / 2];
  threadgroup ushort left_of[2048];
  threadgroup uint totals[kTreeEmitThreads / 32];
  threadgroup uint cat_totals[kTreeEmitThreads / 32];
  tree_emit_nodes_applied_body<true>(state, flags, history, nodes, meta, scales, cuts, cut_counts,
                                     bin_nodes, history_categories, emitted_categories, ap,
                                     tid, threads, simd, simds, lane, parent_of, left_of, totals, cat_totals);
}
