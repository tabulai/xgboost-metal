// Two-stage fused single-owner histogram construction + certified screening +
// compact survivor exact scoring for dense numeric GPU-driven trees.
//
// Stage 1 (histogram_and_screen_w4_*): 256 threads (8 warps), 16 KiB TG SRAM
//   (2 TGs/core = 512 threads/core), ZERO binary64 software arithmetic.
//   Phase 1 (all 256 threads): clears only active bins [0..count_f-1] and
//     accumulates the smaller ("built") child into TG SRAM.
//   Phase 2 (8 warps concurrently, zero barriers):
//     - Warps 0..3: screen built child from TG SRAM (+ flush if !Terminal).
//     - Warps 4..7: screen derived sibling from parent - TG SRAM (+ flush if !Terminal).
//   Emits only rare surviving candidates into survivors[] and updates indirect
//   surv_args for Stage 2.
// Stage 2 (score_screened_survivors_* + evaluate_exact_pairs_*): 0 KiB TG SRAM,
//   indirectly dispatched only over actual survivors, re-filtering against final
//   node_cut before exact binary64 scoring.
// Stage 3 (select_splits_fused_*): walks the tiny per-node scored linked list.

// The fused path excludes monotone constraints. All features of a node
// therefore share the same parent gain. A lower endpoint of +infinity
// denotes a dead leaf and -infinity requests exact scoring.
inline ScreenInterval fused_parent_interval(long2 total, float2 scale, constant SplitParams& sp) {
  if (insufficient_cover(total.y, scale.y, sp.min_child_weight)) return {INFINITY, INFINITY};
  float lo, hi;
  if (!(as_type<uint>(sp.reg_alpha) & 0x7fffffffu) &&
      !(as_type<uint>(sp.max_delta_step) & 0x7fffffffu) && isfinite(sp.reg_lambda) &&
      screen_parent_gain_tight(total, scale, sp, lo, hi)) return {lo, hi};
  return {-INFINITY, INFINITY};
}

// If the input rows share five trailing G zeros and the low H word
// vanishes, so do all bins, including those obtained by subtraction.
// Up to 32 of the remaining 27-bit parts fit in one unsigned SIMD scan.
inline long2 fused_unit_prefix(long2 value) {
  uint4 words = as_type<uint4>(value);
  uint3 p = simd_prefix_inclusive_sum(uint3(words.x >> 5, words.y, words.w));
  return as_type<long2>(uint4(p.x << 5, p.y + (p.x >> 27), 0u, p.z));
}

// Wait-free per-node split publication with strict best-gain filtering.
// node_sync[node].y tracks max gkey; node_sync[node].x tracks the linked-list head.
// Only threads whose gkey matches or beats best_gain_cell both before and after
// storing scored_splits[slot] link into the per-node list, keeping list lengths tiny
// with zero CAS contention.
inline void fused_publish_scored_split(
    uint node, uint gkey, uint tie, Split cand,
    device atomic_uint* fused_state, device atomic_uint* node_cut,
    device Split* scored_splits, device uint2* scored_meta,
    device atomic_uint* node_sync, constant FusedHistEvalParams& fp) {
  device atomic_uint* best_gain_cell = node_sync + node * 2u + 1u;
  uint prev_best = atomic_load_explicit(best_gain_cell, memory_order_relaxed);
  if (gkey < prev_best) return;
  if (gkey > prev_best) {
    prev_best = atomic_fetch_max_explicit(best_gain_cell, gkey, memory_order_relaxed);
    if (gkey < prev_best) return;
    if (fp.scr.node_cut && gkey > prev_best) {
      uint cut_key = fp32_order_key(screen_safe_cutoff(cand.gain));
      atomic_fetch_max_explicit(node_cut + fp.scr.cut_offset + node, cut_key, memory_order_relaxed);
    }
  }
  uint slot = atomic_fetch_add_explicit(fused_state + 1, 1u, memory_order_relaxed);
  if (slot >= fp.scored_cap) return;
  scored_splits[slot] = cand;
  if (gkey < atomic_load_explicit(best_gain_cell, memory_order_relaxed)) return;
  uint prev = atomic_exchange_explicit(node_sync + node * 2u, slot + 1u, memory_order_relaxed);
  scored_meta[slot] = uint2(tie, prev);
}

inline void fused_stage_chunk(uint f_mask, uint bin, uint f_class, float f_hi, long2 left,
                              float cutoff, uint lane, thread uint& held_bin, thread float& held_hi,
                              thread long2& held_left, thread uint& surv_n, thread bool& overflow) {
  if (!f_mask || overflow) return;
  uint add_n = popcount(f_mask);
  if (surv_n + add_n > 32) {
    uint keep_mask = uint(simd_vote::vote_t(simd_ballot((lane < surv_n) && (held_hi >= cutoff))));
    uint new_n = popcount(keep_mask);
    if (new_n + add_n > 32) {
      // The exact pass can re-screen this feature against the full node
      // cutoff. Keep its tighter bound calculation out of the hot loop.
      overflow = true;
      return;
    }
    uint ksrc = lane < new_n ? screen_select_nth_bit(keep_mask, lane) : 0u;
    held_bin = simd_shuffle(held_bin, ksrc);
    held_hi = simd_shuffle(held_hi, ksrc);
    held_left = screen_shuffle_long2(held_left, ksrc);
    surv_n = new_n;
  }
  uint idx = lane - surv_n;
  bool take = idx < add_n;
  uint src = take ? screen_select_nth_bit(f_mask, idx) : 0u;
  uint s_bin = simd_shuffle(bin, src);
  float s_hi = simd_shuffle(f_class == kScreenUncertain ? INFINITY : f_hi, src);
  long2 s_left = screen_shuffle_long2(left, src);
  if (take) { held_bin = s_bin; held_hi = s_hi; held_left = s_left; }
  surv_n += add_n;
}

inline float fused_publish_cutoff_only(float cutoff, float best_lower, bool node_cut_enabled,
                                       uint observed_key, device atomic_uint* cell, uint lane) {
  float final_cutoff = max(cutoff, best_lower > -INFINITY ? screen_safe_cutoff(best_lower) : -INFINITY);
  if (node_cut_enabled) {
    uint key = observed_key;
    if (lane == 0) {
      uint local_key = best_lower > -INFINITY ? fp32_order_key(screen_safe_cutoff(best_lower)) : 0u;
      if (local_key > key)
        key = max(local_key, atomic_fetch_max_explicit(cell, local_key, memory_order_relaxed));
      else
        key = max(key, atomic_load_explicit(cell, memory_order_relaxed));
    }
    float node_val = screen_decode_key(simd_broadcast(key, 0));
    if (node_val > -INFINITY) final_cutoff = max(final_cutoff, screen_safe_cutoff(node_val));
  }
  return final_cutoff;
}

inline bool fused_emit_survivors(uint node, uint feature, float final_cutoff,
                                 uint held_bin, float held_hi, long2 held_left, uint surv_n,
                                 bool overflow, uint surv_cap,
                                 device atomic_uint* fused_state,
                                 device ScreenSurvivor* survivors, uint lane) {
  if (overflow) return true;
  bool keep = (lane < surv_n) && (held_hi >= final_cutoff);
  uint n_keep = simd_sum(uint(keep));
  if (!n_keep) return false;
  uint base = 0;
  if (lane == 0) {
    base = atomic_fetch_add_explicit(fused_state + 0, n_keep, memory_order_relaxed);
    uint end_clamped = min(base + n_keep, surv_cap);
    uint groups = (end_clamped + 63u) >> 6;
    if (groups > atomic_load_explicit(fused_state + 5, memory_order_relaxed))
      atomic_fetch_max_explicit(fused_state + 5, groups, memory_order_relaxed);
  }
  base = simd_broadcast(base, 0);
  // A reservation can straddle the queue boundary. Initialize its visible
  // prefix too: the indirect scorer consumes every slot below surv_cap.
  uint rank = simd_prefix_exclusive_sum(uint(keep));
  if (keep && base + rank < surv_cap) {
    survivors[base + rank] = ScreenSurvivor{node, feature, held_bin, held_hi,
                                            IntPair{held_left.x, held_left.y}};
  }
  return base + n_keep > surv_cap;
}

// Unified bank-conflict-free SOA local bin load (single Phase-2 copy, minimal live registers):
// - Unit && !Terminal (local[4 * 1024] = 16 KiB, 2 TGs/core):
//   - counted: local[0..1023]=lo, local[1024..2047]=hi (zeroes only 8 KiB, 8 vs 12 atomics/row)
//   - uncounted unit: local[0..1023]=g_lo, [1024..2047]=g_hi, [2048..3071]=cnt
//   - non-unit (Missing fallback): local[0..1023]=g_lo, [1024..2047]=g_hi, [2048..3071]=h_lo, [3072..4095]=h_hi
// - Unit && Terminal (local[4 * 1024] = 16 KiB, Phase-2 dominated small leaves):
//   - SOA g_lo/g_hi/cnt (zero counted decode/register overhead in Phase 2, 4B rounded1 in Phase 1b)
// - Unit == false, SkipFirstBin == false (local[4 * 1024] = 16 KiB):
//   - SOA: local[0..1023]=a_lo, [1024..2047]=b_lo, [2048..3071]=a_hi, [3072..4095]=b_hi
// - SkipFirstBin == true (local[4 * 1024]): AOS 4 words/bin at (f*bins + b)*4.
template <bool Unit, bool SkipFirstBin, bool AllowCounted>
inline long2 fused_load_local_bin(threadgroup const uint* local, uint f, uint b, uint bins,
                                  uint abs_mode, bool counted, bool unit_active,
                                  uint count_mask, uint count_shift, uint unit_hi, long unit) {
  if (SkipFirstBin) {
    uint off = (f * bins + b) * 4u;
    ulong a = as_type<ulong>(uint2(local[off], local[off + 1u]));
    ulong c = as_type<ulong>(uint2(local[off + 2u], local[off + 3u]));
    if (abs_mode == 2u) {
      ulong h = (a + c) >> 1;
      return as_type<long2>(ulong2(a - h, h));
    }
    if (abs_mode == 1u) return as_type<long2>(ulong2(a + c, a - c));
    return as_type<long2>(ulong2(a, c));
  }
  uint idx = f * 256u + b;
  if (Unit) {
    uint lo = local[idx];
    uint hi = local[1024u + idx];
    if (AllowCounted && counted) {
      uint count = lo & count_mask;
      long g = as_type<long>(uint2(lo & ~count_mask, hi));
      if (count_shift) g >>= count_shift;
      return as_type<long2>(uint4(as_type<uint2>(g), 0u, count * unit_hi));
    }
    uint b_lo = local[2048u + idx];
    if (unit_active) return long2(as_type<long>(uint2(lo, hi)), as_type<long>(ulong(b_lo) * as_type<ulong>(unit)));
    uint b_hi = local[3072u + idx];
    return as_type<long2>(uint4(lo, hi, b_lo, b_hi));
  }
  uint a_lo = local[idx];
  uint b_lo = local[1024u + idx];
  uint a_hi = local[2048u + idx];
  uint b_hi = local[3072u + idx];
  if (!abs_mode) return as_type<long2>(uint4(a_lo, a_hi, b_lo, b_hi));
  if (abs_mode == 3u) {
    ulong g_u = (as_type<ulong>(uint2(a_lo, a_hi)) - 0x80000000ul) << count_mask;
    ulong h_u = (as_type<ulong>(uint2(b_lo, b_hi)) - ulong(unit_hi)) << count_shift;
    return as_type<long2>(ulong2(g_u, h_u));
  }
  ulong pos = as_type<ulong>(uint2(a_lo, a_hi));
  ulong neg = as_type<ulong>(uint2(b_lo, b_hi));
  if (abs_mode == 2u) {
    ulong h = (pos + neg) >> 1;
    return as_type<long2>(ulong2(pos - h, h));
  }
  return as_type<long2>(ulong2(pos + neg, pos - neg));
}

template <bool Terminal, bool Unit, bool SkipFirstBin, bool Missing>
inline void histogram_and_screen_w4_phase2(
    device const float2* scales, device const FusedHistTask& ft,
    device uint* histogram, device uint* parent_histogram,
    device const uchar* allowed, device const long2* node_sums,
    device atomic_uint* node_cut, device atomic_uint* fused_state,
    device ScreenSurvivor* survivors, device ScreenExactPair* exact_pairs,
    constant SplitParams& sp, device uchar* child_nz_mask,
    device const uint* node_counts, constant FusedHistEvalParams& fp,
    GradCert cert, uint abs_mode, bool counted, bool unit_active,
    uint count_mask, uint count_shift, uint unit_hi, long unit,
    uint feature0, uint features,
    thread const uint* counts4, uint p_mask, uint tid,
    threadgroup atomic_uint* local) {
  constexpr bool AllowCounted = Unit;
  constant HistParams& hp = fp.hp;
  constant ScreenParams& scr = fp.scr;
  auto local_u = reinterpret_cast<threadgroup const uint*>(local);
  uint parent_node = ft.parent, built_node = ft.built, derived_node = built_node ^ 1u;
  uint built_slot = Terminal ? built_node / 2u : built_node;
  ulong entries = ulong(sp.cols) * (sp.bins + 1u);
  auto hist4 = reinterpret_cast<device uint4*>(histogram);

  bool is_derived = (tid >= 128u);
  uint f = (tid >> 5) & 3u;
  uint lane = tid & 31u;
  if (f >= features) return;
  uint feature = feature0 + f;
  uint count = counts4[f];
  uint all_nz = SkipFirstBin ? local_u[0] : 0xfu;
  bool has_nz = !SkipFirstBin || ((all_nz & (1u << f)) != 0);

  uint node = is_derived ? derived_node : built_node;
  long2 total_int = node_sums[node];
  ulong feat_off = ulong(feature) * (sp.bins + 1u);
  ulong out_bin_base = ulong(node) * entries + feat_off;
  ulong parent_word_base = (ulong(parent_node) * entries + feat_off) * 4ul;
  long2 node_miss(0);
  if (Missing) {
    long2 built_miss = screen_load_bin(histogram, (ulong(built_slot) * entries + feat_off + sp.bins) * 4ul);
    node_miss = is_derived ?
        (screen_load_bin(parent_histogram, parent_word_base + ulong(sp.bins) * 4ul) - built_miss) :
        built_miss;
  }
  long2 assumed_present = Missing ? (total_int - node_miss) : total_int;
  bool has_missing = Missing && (node_miss.x != 0 || node_miss.y != 0);

  // Parent all-zero or built all-zero fast path under SkipFirstBin.
  if (SkipFirstBin && (!(p_mask & (1u << f)) || (!is_derived && !has_nz))) {
    if (!Terminal) {
      if (lane == 0) child_nz_mask[ulong(node) * hp.cols + feature] = 0u;
      if (node_counts[node] > 2u * fp.fused_max_rows) {
        if (lane == 0) {
          if (count > 0) hist4[out_bin_base] = as_type<uint4>(total_int);
          hist4[out_bin_base + sp.bins] = uint4(0);
        }
        for (uint b = 1u + lane; b < count; b += 32) hist4[out_bin_base + b] = uint4(0);
      }
    }
    return;
  }

  float2 scale = scales[sp.group];
  ulong index = ulong(node) * sp.cols + feature;
  ScreenInterval gain = ft.gain[uint(is_derived)];
  if (gain.lo == INFINITY) return;
  bool open = (allowed[index] != 0);
  if (Terminal && !open) return;

  bool node_cut_enabled = scr.node_cut != 0;
  device atomic_uint* cell = node_cut_enabled ? node_cut + scr.cut_offset + node : node_cut;
  uint observed_key = 0;
  float cutoff = -INFINITY;
  if (node_cut_enabled) {
    if (lane == 0) observed_key = atomic_load_explicit(cell, memory_order_relaxed);
    observed_key = simd_broadcast(observed_key, 0);
    if (observed_key) cutoff = screen_safe_cutoff(screen_decode_key(observed_key));
  }
  float parent_lo = gain.lo, parent_hi = gain.hi;
  bool screen = open && isfinite(parent_lo);
  float t_safe = screen ? screen_reject_threshold(parent_lo, cutoff) : 0.0f;
  ScreenFastScale fs = make_screen_fast_scale(scale, sp);
  uint held_bin = 0;
  float held_hi = -INFINITY;
  long2 held_left(0);
  uint surv_n = 0;
  bool overflow = open && !screen;
  float best_lower = -INFINITY;
  long2 node_bin0(0);

  if (SkipFirstBin) {
    uint n_nz = count > 1u ? (count - 1u) : 0u;
    uint n_chunks = (n_nz + 31u) >> 5;
    long2 suffix_carry(0);
    for (uint ci = n_chunks; ci-- > 0;) {
      uint s = (ci << 5) + lane;
      bool in_range = s < n_nz;
      uint bin = s + 1u;
      long2 v(0);
      if (in_range) {
        long2 bv = has_nz ? fused_load_local_bin<Unit, true, false>(local_u, f, bin, hp.bins, abs_mode, false,
                                                                    unit_active, 0u, 0u, 0u, unit) : long2(0);
        v = is_derived ? (screen_load_bin(parent_histogram, parent_word_base + ulong(bin) * 4ul) - bv) : bv;
        if (!Terminal) hist4[out_bin_base + bin] = as_type<uint4>(v);
      }
      bool nonzero = (v.x != 0 || v.y != 0);
      uint nz_mask = uint(simd_vote::vote_t(simd_ballot(nonzero)));
      if (!nz_mask) continue;
      long2 pfx = histogram_prefix(v, lane);
      long2 chunk_sum = histogram_broadcast(pfx, 31);
      long2 right = suffix_carry + (chunk_sum - pfx);
      suffix_carry += chunk_sum;
      if (!open || overflow) continue;
      long2 left = total_int - right;
      uint f_class = kScreenInvalid;
      float f_hi = 0, lane_lo = -INFINITY;
      if (in_range && nonzero) {
        float lo = 0, hi = 0;
        f_class = screen_candidate_fast<true>(left, right, scale, fs, parent_lo, parent_hi, sp, lo, hi, t_safe);
        if (f_class == kScreenValid) { f_hi = hi; lane_lo = lo; }
      }
      float chunk_lo = simd_max(lane_lo);
      if (chunk_lo > best_lower) {
        best_lower = chunk_lo;
        if (best_lower > -INFINITY) {
          cutoff = max(cutoff, screen_safe_cutoff(best_lower));
          t_safe = screen_reject_threshold(parent_lo, cutoff);
        }
      }
      bool f_surv = (f_class == kScreenUncertain) || (f_class == kScreenValid && f_hi >= cutoff);
      uint f_mask = uint(simd_vote::vote_t(simd_ballot(f_surv)));
      fused_stage_chunk(f_mask, bin, f_class, f_hi, left, cutoff, lane, held_bin, held_hi, held_left, surv_n, overflow);
    }
    node_bin0 = total_int - suffix_carry;
    if (!Terminal) {
      if (lane == 0) {
        bool out_nz = true;
        if (abs_mode || (unit_active && unit > 0)) {
          out_nz = suffix_carry.y != 0;
          if (fs.valid && sp.min_child_weight >= 0 && node_counts[node] <= 2u * fp.fused_max_rows &&
              ulong(suffix_carry.y) < fs.minimum_h) out_nz = false;
        }
        child_nz_mask[ulong(node) * hp.cols + feature] = out_nz ? 1u : 0u;
        if (count > 0) hist4[out_bin_base] = as_type<uint4>(node_bin0);
        hist4[out_bin_base + sp.bins] = uint4(0);
      }
    }
    if (open && !overflow && count > 0) {
      uint f0_class = kScreenInvalid;
      float f0_hi = 0, lo0 = -INFINITY;
      if (lane == 0) {
        float lo = 0, hi = 0;
        f0_class = screen_candidate_fast<true>(node_bin0, suffix_carry, scale, fs, parent_lo, parent_hi, sp, lo, hi, t_safe);
        if (f0_class == kScreenValid) { f0_hi = hi; lo0 = lo; }
      }
      lo0 = simd_broadcast(lo0, 0);
      if (lo0 > best_lower) {
        best_lower = lo0;
        if (best_lower > -INFINITY) cutoff = max(cutoff, screen_safe_cutoff(best_lower));
      }
      f0_class = simd_broadcast(f0_class, 0);
      f0_hi = simd_broadcast(f0_hi, 0);
      bool f0_surv = (f0_class == kScreenUncertain) || (f0_class == kScreenValid && f0_hi >= cutoff);
      if (f0_surv) {
        if (surv_n >= 32) {
          uint keep_mask = uint(simd_vote::vote_t(simd_ballot((lane < surv_n) && (held_hi >= cutoff))));
          uint new_n = popcount(keep_mask);
          if (new_n < 32) {
            uint ksrc = lane < new_n ? screen_select_nth_bit(keep_mask, lane) : 0u;
            held_bin = simd_shuffle(held_bin, ksrc);
            held_hi = simd_shuffle(held_hi, ksrc);
            held_left = screen_shuffle_long2(held_left, ksrc);
            surv_n = new_n;
          }
        }
        if (surv_n < 32) {
          if (lane == surv_n) {
            held_bin = 0u;
            held_hi = (f0_class == kScreenUncertain) ? INFINITY : f0_hi;
            held_left = node_bin0;
          }
          ++surv_n;
        } else {
          overflow = true;
        }
      }
    }
  } else {
    bool short_prefix = Unit && !((cert.or_g_lo & 31u) | cert.or_h_lo);
    long2 carry(0);
    for (uint base = 0; base < count; base += 32) {
      uint bin = base + lane;
      bool in_range = bin < count;
      long2 v(0);
      if (in_range) {
        long2 bv = fused_load_local_bin<Unit, false, AllowCounted>(local_u, f, bin, hp.bins, abs_mode, counted,
                                                                   unit_active, count_mask, count_shift, unit_hi, unit);
        v = is_derived ? (screen_load_bin(parent_histogram, parent_word_base + ulong(bin) * 4ul) - bv) : bv;
        if (!Terminal) hist4[out_bin_base + bin] = as_type<uint4>(v);
      }
      if (!open || overflow) continue;
      bool nonzero = (v.x != 0 || v.y != 0);
      uint nz_mask = uint(simd_vote::vote_t(simd_ballot(nonzero)));
      if (!nz_mask && base > 0 && (!Missing || !has_missing || base + 32 < count)) continue;
      long2 pfx = short_prefix ? fused_unit_prefix(v) : histogram_prefix(v, lane);
      long2 left = carry + pfx;
      carry = histogram_broadcast(left, 31);
      bool forward = in_range && (nonzero || bin == 0);
      uint f_class = kScreenInvalid;
      float f_hi = 0, lane_lo = -INFINITY;
      if (forward) {
        float lo = 0, hi = 0;
        f_class = screen_candidate_fast<true>(left, total_int - left, scale, fs, parent_lo, parent_hi, sp, lo, hi, t_safe);
        if (f_class == kScreenValid) { f_hi = hi; lane_lo = lo; }
      }
      uint b_class = kScreenInvalid;
      float b_hi = 0;
      long2 b_right(0);
      if (Missing && has_missing) {
        bool backward = in_range && (nonzero || bin + 1 == count);
        if (backward) {
          float lo = 0, hi = 0;
          b_right = assumed_present - (left - v);
          b_class = screen_candidate_fast<true>(total_int - b_right, b_right, scale, fs, parent_lo, parent_hi, sp, lo, hi, t_safe);
          if (b_class == kScreenValid) { b_hi = hi; lane_lo = max(lane_lo, lo); }
        }
      }
      float chunk_lo = simd_max(lane_lo);
      if (chunk_lo > best_lower) {
        best_lower = chunk_lo;
        if (best_lower > -INFINITY) {
          cutoff = max(cutoff, screen_safe_cutoff(best_lower));
          t_safe = screen_reject_threshold(parent_lo, cutoff);
        }
      }
      bool f_surv = (f_class == kScreenUncertain) || (f_class == kScreenValid && f_hi >= cutoff);
      uint f_mask = uint(simd_vote::vote_t(simd_ballot(f_surv)));
      fused_stage_chunk(f_mask, bin, f_class, f_hi, left, cutoff, lane, held_bin, held_hi, held_left, surv_n, overflow);
      if (Missing && has_missing) {
        bool b_surv = (b_class == kScreenUncertain) || (b_class == kScreenValid && b_hi >= cutoff);
        uint b_mask = uint(simd_vote::vote_t(simd_ballot(b_surv)));
        fused_stage_chunk(b_mask, bin | 0x100u, b_class, b_hi, total_int - b_right, cutoff, lane, held_bin, held_hi,
                          held_left, surv_n, overflow);
      }
    }
    if (!Terminal && lane == 0 && (!Missing || is_derived))
      hist4[out_bin_base + sp.bins] = Missing ? as_type<uint4>(node_miss) : uint4(0);
  }

  if (open) {
    float final_cutoff = fused_publish_cutoff_only(cutoff, best_lower, node_cut_enabled,
                                                   observed_key, cell, lane);
    bool need_exact = fused_emit_survivors(node, feature, final_cutoff, held_bin, held_hi,
                                           held_left, surv_n, overflow, fp.surv_cap,
                                           fused_state, survivors, lane);
    if (need_exact) {
      if (Terminal) {
        auto dst = is_derived ? reinterpret_cast<device uint4*>(parent_histogram) : hist4;
        ulong base = ulong(is_derived ? parent_node : built_slot) * entries + feat_off;
        simdgroup_barrier(mem_flags::mem_device);
        for (uint b = lane; b < count; b += 32) {
          long2 v;
          if (SkipFirstBin && b == 0) {
            v = node_bin0;
          } else {
            long2 bv = has_nz ? fused_load_local_bin<Unit, SkipFirstBin, AllowCounted>(local_u, f, b, hp.bins, abs_mode, counted,
                                                                                       unit_active, count_mask, count_shift, unit_hi, unit) : long2(0);
            v = is_derived ? (screen_load_bin(parent_histogram, parent_word_base + ulong(b) * 4ul) - bv) : bv;
          }
          dst[base + b] = as_type<uint4>(v);
        }
        if (lane == 0 && (!Missing || is_derived))
          dst[base + sp.bins] = Missing ? as_type<uint4>(node_miss) : uint4(0);
      }
      if (lane == 0) {
        uint slot = atomic_fetch_add_explicit(fused_state + 2, 1u, memory_order_relaxed);
        exact_pairs[slot] = ScreenExactPair{node, feature};
      }
    }
  }
}

template <bool Terminal, bool Unit, bool SkipFirstBin, bool Missing, uint LocalWords>
inline void histogram_and_screen_w4_body(
    device const uint* packed_words, device const uint* row_ids,
    device const long2* gradients, device const float2* scales,
    device const FusedHistTask* fused_tasks, device uint* histogram,
    device uint* parent_histogram, device const uint* counts, device const uchar* allowed,
    device const long2* node_sums, device atomic_uint* node_cut,
    device atomic_uint* fused_state, device ScreenSurvivor* survivors,
    device ScreenExactPair* exact_pairs, constant SplitParams& sp,
    device const uchar* parent_nz_mask, device const uchar* parent_nz_valid,
    device uchar* child_nz_mask, device const uint* node_counts, device const uint* codes,
    constant FusedHistEvalParams& fp,
    uint block, uint blocks, uint tid, threadgroup atomic_uint* local) {
  constant HistParams& hp = fp.hp;
  uint groups = (hp.cols + 3u) >> 2;
  uint pair_slot, group;
  if (SkipFirstBin) {
    uint pairs = blocks / groups;
    uint width = min(groups, 8u);
    uint start = (block / (pairs * width)) * width;
    uint offset = block - start * pairs;
    width = min(width, groups - start);
    pair_slot = offset / width;
    group = start + (offset - pair_slot * width);
  } else {
    // Node-Major (pair_slot, group): run group 0 across all pairs first to seed
    // node_cut before later feature groups run, maximizing t_safe rejection.
    uint pairs = max(blocks / groups, 1u);
    pair_slot = block % pairs;
    group = block / pairs;
  }
  device const FusedHistTask& ft = fused_tasks[pair_slot];
  uint feature0 = group * 4u;
  uint features = min(4u, hp.cols - feature0);
  uint parent_node = ft.parent, built_node = ft.built, derived_node = built_node ^ 1u;
  uint built_slot = Terminal ? built_node / 2u : built_node;

  uint counts4[4];
  #pragma unroll
  for (uint f = 0; f < 4; ++f) counts4[f] = f < features ? counts[feature0 + f] : 0u;

  uint p_mask = 0xfu;
  if (SkipFirstBin) {
    bool use_parent = (fp.pad1 == 0u) && (parent_nz_valid[parent_node] != 0u);
    p_mask = 0u;
    #pragma unroll
    for (uint f = 0; f < 4; ++f) {
      if (counts4[f] > 1u && (!use_parent || parent_nz_mask[ulong(parent_node) * hp.cols + feature0 + f] != 0u))
        p_mask |= (1u << f);
    }
    if (p_mask == 0u) {
      if (!Terminal) {
        if (tid < features) {
          child_nz_mask[ulong(built_node) * hp.cols + feature0 + tid] = 0u;
          child_nz_mask[ulong(derived_node) * hp.cols + feature0 + tid] = 0u;
        }
        bool need_derived_zero = node_counts[derived_node] > 2u * fp.fused_max_rows;
        if (need_derived_zero && tid >= 128u) {
          uint f = (tid >> 5) & 3u, lane = tid & 31u;
          if (f < features) {
            uint feature = feature0 + f, count = counts4[f];
            ulong entries = ulong(sp.cols) * (sp.bins + 1u);
            ulong out_bin_base = ulong(derived_node) * entries + ulong(feature) * (sp.bins + 1u);
            auto hist4 = reinterpret_cast<device uint4*>(histogram);
            if (lane == 0) {
              if (count > 0) hist4[out_bin_base] = as_type<uint4>(node_sums[derived_node]);
              hist4[out_bin_base + sp.bins] = uint4(0);
            }
            for (uint b = 1u + lane; b < count; b += 32) hist4[out_bin_base + b] = uint4(0);
          }
        }
      }
      return;
    }
  }

  GradCert cert = reinterpret_cast<device const GradCert*>(scales + hp.groups)[hp.group];
  bool runtime_ord = (hp.tasks & kHistogramOrderedGradBit) != 0u;
  device const float* rounded1 = nullptr;
  device const float2* rounded2 = nullptr;
  if (runtime_ord) {
    if (Unit) rounded1 = reinterpret_cast<device const float*>(gradients);
    else rounded2 = reinterpret_cast<device const float2*>(gradients);
  } else {
    rounded1 = cert.has_rounded_plane == 1u ?
        reinterpret_cast<device const float*>(gradients + ulong(hp.rows) * hp.groups) + ulong(hp.group) * hp.rows :
        nullptr;
    rounded2 = cert.has_rounded_plane == 2u ?
        reinterpret_cast<device const float2*>(gradients + ulong(hp.rows) * hp.groups) + ulong(hp.group) * hp.rows :
        nullptr;
  }

  bool unit_active = Unit && !cert.unit_mismatch;
  bool coded = SkipFirstBin && !Unit && (hp.tasks & kHistogramGradientCodes) && cert.abs_mismatch <= 1u;
  bool doubled = !Unit && (coded || cert.abs_mismatch == 1u);
  bool abs_active = doubled || (!Unit && !cert.abs_mismatch);
  long unit = (unit_active && hp.rows) ? as_type<long>((ulong(cert.or_h_hi) << 32) | ulong(cert.or_h_lo)) : 0;

  uint chunk = hp.tasks >> kHistogramPackedShift;
  ulong packed_base = ulong(group / chunk) * hp.rows * chunk + (group % chunk);
  device const long2* group_grads = runtime_ord ? gradients : (gradients + ulong(hp.group) * hp.rows);
  ulong entries = ulong(sp.cols) * (sp.bins + 1u);
  auto hist4 = reinterpret_cast<device uint4*>(histogram);
  auto hist_atomic = reinterpret_cast<device atomic_uint*>(histogram);
  auto mask_shorts = reinterpret_cast<device const ushort*>(packed_words);
  ulong mask_base = Missing ? (packed_missing_plane(hp.rows, hp.cols, chunk) + ulong(group / chunk) * hp.rows) : 0ul;
  uint mask_shift = Missing ? (4u * (group % chunk)) : 0u;

  if (SkipFirstBin) {
    if (tid == 0) atomic_store_explicit(local + 0, 0u, memory_order_relaxed);
    for (uint f = 0; f < features; ++f) {
      if (!(p_mask & (1u << f))) continue;
      uint b = tid + 1u;
      if (b < counts4[f]) {
        uint off = (f * hp.bins + b) * 4u;
        atomic_store_explicit(local + off + 0u, 0u, memory_order_relaxed);
        atomic_store_explicit(local + off + 1u, 0u, memory_order_relaxed);
        atomic_store_explicit(local + off + 2u, 0u, memory_order_relaxed);
        atomic_store_explicit(local + off + 3u, 0u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint word_mask = ((p_mask & 1u) ? 0x000000ffu : 0u) | ((p_mask & 2u) ? 0x0000ff00u : 0u) |
                     ((p_mask & 4u) ? 0x00ff0000u : 0u) | ((p_mask & 8u) ? 0xff000000u : 0u);
    uint thread_nz = 0u;
    for (uint i = ft.begin + tid; i < ft.end; i += 256u) {
      uint row = row_ids[i];
      uint word = packed_words[packed_base + ulong(row) * chunk] & word_mask;
      thread_nz |= word;
      if (!word) continue;
      if (coded) {
        uint code = codes[(hp.tasks & kHistogramOrderedCodes) ? i : hp.group * hp.rows + row];
        uint side = (code >> 31) * 2u;
        ulong main = ulong(code & 0xffffffu) << (1u + ((code >> 24) & 63u));
        if (code & 0x40000000u) {
          main = code & 1023u;
          histogram_add_side4<true>(local, word, hp.bins, side ^ 2u, (code >> 10) & 1023u);
        }
        histogram_add_side4<true>(local, word, hp.bins, side, main);
      } else if (abs_active) {
        if (doubled) {
          long2 val = histogram_load_grad2(group_grads, rounded2, row);
          ulong h = as_type<ulong>(val.y);
          ulong ag = val.x < 0 ? (0ul - as_type<ulong>(val.x)) : as_type<ulong>(val.x);
          ulong other = h - ag;
          uint side = val.x < 0 ? 2u : 0u;
          if (other) histogram_add_side4<true>(local, word, hp.bins, side ^ 2u, other);
          histogram_add_side4<true>(local, word, hp.bins, side, h + ag);
        } else {
          long gx = histogram_load_grad_x(group_grads, rounded1, rounded2, row);
          histogram_add_signed4<true>(local, word, hp.bins, gx);
        }
      } else {
        long2 val = histogram_load_grad2(group_grads, rounded2, row);
        #pragma unroll
        for (uint f = 0; f < 4; ++f, word >>= 8) {
          uint bin = word & 255u;
          if (!bin) continue;
          uint off = (f * hp.bins + bin) * 4u;
          add64(local + off, val.x);
          add64(local + off + 2u, val.y);
        }
      }
    }
    uint warp_nz = simd_or(thread_nz);
    if ((tid & 31) == 0 && warp_nz) {
      uint mask = uint((warp_nz & 255u) != 0) | (uint((warp_nz & 0xff00u) != 0) << 1) |
                  (uint((warp_nz & 0xff0000u) != 0) << 2) | (uint((warp_nz >> 24) != 0) << 3);
      atomic_fetch_or_explicit(local + 0, mask, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    histogram_and_screen_w4_phase2<Terminal, false, true, false>(
        scales, ft, histogram, parent_histogram, allowed, node_sums, node_cut, fused_state,
        survivors, exact_pairs, sp, child_nz_mask, node_counts, fp, cert,
        abs_active ? (doubled ? 2u : 1u) : 0u, false, false, 0u, 0u, 0u, 0,
        feature0, features, counts4, p_mask, tid, local);
    return;
  }

  if (Unit) {
    uint count_mask = 0u, count_shift = 0u;
    if (unit_active && (hp.tasks & kHistogramCertI32) && uint(unit) == 0u) {
      ulong or_g = (ulong(cert.or_g_hi) << 32) | ulong(cert.or_g_lo);
      ulong max_g = (ulong(cert.max_g_hi) << 32) | ulong(cert.max_g_lo);
      uint shift_g = or_g ? uint(63 - clz(or_g & (0ul - or_g))) : 0u;
      count_mask = ft.end > ft.begin ? histogram_count_mask(ft.end - ft.begin, shift_g, max_g, count_shift) : 1u;
    }
    bool counted = (count_mask != 0u);
    uint unit_hi = counted ? uint(as_type<ulong>(unit) >> 32) : 0u;
    if (Missing && tid < features)
      hist4[ulong(built_slot) * entries + ulong(feature0 + tid) * (sp.bins + 1u) + sp.bins] = uint4(0);
    for (uint f = 0; f < features; ++f) {
      if (tid < counts4[f]) {
        uint idx = f * 256u + tid;
        atomic_store_explicit(local + idx, 0u, memory_order_relaxed);
        atomic_store_explicit(local + 1024u + idx, 0u, memory_order_relaxed);
        if (!counted) {
          atomic_store_explicit(local + 2048u + idx, 0u, memory_order_relaxed);
          if (!unit_active) atomic_store_explicit(local + 3072u + idx, 0u, memory_order_relaxed);
        }
      }
    }
    if (Missing) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    else threadgroup_barrier(mem_flags::mem_threadgroup);

    if (counted) {
      ulong c_miss[4] = {};
      for (uint i = ft.begin + tid; i < ft.end; i += 256u) {
        uint row = row_ids[i];
        uint word = packed_words[packed_base + ulong(row) * chunk];
        long g = rounded1 ? long(rounded1[runtime_ord ? i : row]) : group_grads[row].x;
        ulong value = (as_type<ulong>(g) << count_shift) | 1ul;
        uint4 lo = uint4(uint(value)), hi = uint4(uint(value >> 32));
        uint4 valid(1u);
        if (Missing) {
          uint absent = uint(mask_shorts[mask_base + row]) >> mask_shift;
          valid -= (uint4(absent) >> uint4(0, 1, 2, 3)) & 1u;
          lo &= 0u - valid;
          hi &= 0u - valid;
        }
        uint4 codes = uint4(as_type<uchar4>(word));
        if (Missing) codes = select(uint4(tid & 255u), codes, valid != 0u);
        uint4 idx = codes + uint4(0u, 256u, 512u, 768u);
        uint4 old;
        #pragma unroll
        for (uint f = 0; f < 4u; ++f)
          old[f] = atomic_fetch_add_explicit(local + idx[f], lo[f], memory_order_relaxed);
        #pragma unroll
        for (uint f = 0; f < 4u; ++f) {
          uint carry = uint(old[f] + lo[f] < old[f]);
          atomic_fetch_add_explicit(local + 1024u + idx[f], hi[f] + carry, memory_order_relaxed);
          if (Missing && !valid[f]) c_miss[f] += value;
        }
      }
      if (Missing) {
        uint mlane = tid & 31u;
        for (uint f = 0; f < features; ++f) {
          ulong sum = histogram_missing_reduce(ulong2(c_miss[f], 0ul), mlane).x;
          if (!mlane) {
            ulong moff = (ulong(built_slot) * entries + ulong(feature0 + f) * (sp.bins + 1u) + sp.bins) * 4ul;
            histogram_publish_count(hist_atomic + moff, sum, count_mask, count_shift, unit_hi, false);
          }
        }
      }
    } else {
      ulong2 miss[4] = {ulong2(0), ulong2(0), ulong2(0), ulong2(0)};
      for (uint i = ft.begin + tid; i < ft.end; i += 256u) {
        uint row = row_ids[i];
        uint absent = Missing ? ((uint(mask_shorts[mask_base + row]) >> mask_shift) & 15u) : 0u;
        uint word = packed_words[packed_base + ulong(row) * chunk];
        long2 val = unit_active ? long2(rounded1 ? long(rounded1[runtime_ord ? i : row]) : group_grads[row].x, unit) : group_grads[row];
        uint4 vb = as_type<uint4>(val);
        #pragma unroll
        for (uint f = 0; f < 4u; ++f, word >>= 8) {
          if (f >= features) break;
          if (Missing && ((absent >> f) & 1u)) {
            miss[f] += unit_active ? ulong2(as_type<ulong>(val.x), 1ul) : as_type<ulong2>(val);
          } else {
            uint idx = f * 256u + (word & 255u);
            uint og = atomic_fetch_add_explicit(local + idx, vb.x, memory_order_relaxed);
            atomic_fetch_add_explicit(local + 1024u + idx, vb.y + uint(og + vb.x < og), memory_order_relaxed);
            if (unit_active) {
              atomic_fetch_add_explicit(local + 2048u + idx, 1u, memory_order_relaxed);
            } else {
              uint oh = atomic_fetch_add_explicit(local + 2048u + idx, vb.z, memory_order_relaxed);
              atomic_fetch_add_explicit(local + 3072u + idx, vb.w + uint(oh + vb.z < oh), memory_order_relaxed);
            }
          }
        }
      }
      if (Missing) {
        uint mlane = tid & 31u;
        for (uint f = 0; f < features; ++f) {
          ulong2 val = histogram_missing_reduce(miss[f], mlane);
          if (unit_active) val.y *= as_type<ulong>(unit);
          if (mlane == 0 && (val.x != 0 || val.y != 0)) {
            ulong moff = (ulong(built_slot) * entries + ulong(feature0 + f) * (sp.bins + 1u) + sp.bins) * 4ul;
            add64(hist_atomic + moff, as_type<long>(val.x));
            add64(hist_atomic + moff + 2ul, as_type<long>(val.y));
          }
        }
      }
    }
    if (Missing) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    else threadgroup_barrier(mem_flags::mem_threadgroup);

    histogram_and_screen_w4_phase2<Terminal, true, false, Missing>(
        scales, ft, histogram, parent_histogram, allowed, node_sums, node_cut, fused_state,
        survivors, exact_pairs, sp, child_nz_mask, node_counts, fp, cert, 0u,
        counted, unit_active, count_mask, count_shift, unit_hi, unit,
        feature0, features, counts4, 0xfu, tid, local);
    return;
  }

  // General non-unit dense path (!Unit, !SkipFirstBin, !Missing): unified SOA layout
  // handles both full 4-feature groups and trailing <4 feature groups in 16 KiB!
  uint abs_mode = abs_active ? (doubled ? 2u : 1u) : 0u;
  uint shift_g = 0u, shift_h = 0u, h_bias = 0u;
  bool h_signed = false;
  if (features == 4u && abs_mode == 0u && (hp.tasks & kHistogramI32Hi) != 0u) {
    ulong or_g = (ulong(cert.or_g_hi) << 32) | ulong(cert.or_g_lo);
    ulong max_g = (ulong(cert.max_g_hi) << 32) | ulong(cert.max_g_lo);
    ulong or_h = (ulong(cert.or_h_hi) << 32) | ulong(cert.or_h_lo);
    ulong max_h = (ulong(cert.max_h_hi) << 32) | ulong(cert.max_h_lo);
    shift_g = or_g ? uint(63 - clz(or_g & (0ul - or_g))) : 0u;
    shift_h = or_h ? uint(63 - clz(or_h & (0ul - or_h))) : 0u;
    h_signed = (cert.or_h_hi & 0x80000000u) != 0u;
    if ((max_g >> shift_g) <= 0x7ffffffful &&
        (max_h >> shift_h) <= (h_signed ? 0x7ffffffful : 0xfffffffful)) {
      abs_mode = 3u;
      h_bias = h_signed ? 0x80000000u : 0u;
    }
  }
  uint g_init = abs_mode == 3u ? 0x80000000u : 0u;
  uint h_init = abs_mode == 3u ? h_bias : 0u;
  for (uint f = 0; f < features; ++f) {
    if (tid < counts4[f]) {
      uint idx = f * 256u + tid;
      atomic_store_explicit(local + idx, g_init, memory_order_relaxed);
      atomic_store_explicit(local + 1024u + idx, h_init, memory_order_relaxed);
      atomic_store_explicit(local + 2048u + idx, 0u, memory_order_relaxed);
      atomic_store_explicit(local + 3072u + idx, 0u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (features == 4u) {
    if (abs_mode == 3u) {
      uint i = ft.begin + tid;
      if (i < ft.end) {
        uint row = row_ids[i];
        uint w0 = packed_words[packed_base + ulong(row) * chunk];
        long2 v0 = histogram_load_grad2_mode<false>(group_grads, rounded2, row, i, runtime_ord);
        for (;;) {
          uint next_i = i + 256u;
          uint next_w = 0u;
          long2 next_v(0);
          if (next_i < ft.end) {
            uint next_row = row_ids[next_i];
            next_w = packed_words[packed_base + ulong(next_row) * chunk];
            next_v = histogram_load_grad2_mode<false>(group_grads, rounded2, next_row, next_i, runtime_ord);
          }
          int gs = int(v0.x >> shift_g);
          long hs = v0.y >> shift_h;
          histogram_soa_add_pair4_i32hi(local, w0, gs, uint(hs), h_signed ? uint(hs >> 32) : 0u);
          if (next_i >= ft.end) break;
          i = next_i; w0 = next_w; v0 = next_v;
        }
      }
    } else if (abs_mode == 1u) {
      for (uint i = ft.begin + tid; i < ft.end; i += 256u) {
        uint row = row_ids[i];
        uint w = packed_words[packed_base + ulong(row) * chunk];
        long g = histogram_load_grad_x_mode<false>(group_grads, rounded1, rounded2, row, i, runtime_ord, true);
        histogram_soa_add_side4(local, w, g < 0 ? 1024u : 0u, as_type<ulong>(g));
      }
    } else if (abs_mode == 2u) {
      for (uint i = ft.begin + tid; i < ft.end; i += 256u) {
        uint row = row_ids[i];
        uint w = packed_words[packed_base + ulong(row) * chunk];
        long2 v = histogram_load_grad2_mode<false>(group_grads, rounded2, row, i, runtime_ord);
        histogram_soa_add_doubled4(local, w, v);
      }
    } else {
      for (uint i = ft.begin + tid; i < ft.end; i += 256u) {
        uint row = row_ids[i];
        uint w = packed_words[packed_base + ulong(row) * chunk];
        uint4 p0 = as_type<uint4>(histogram_load_grad2_mode<false>(group_grads, rounded2, row, i, runtime_ord));
        histogram_soa_add_pair4(local, w, p0);
      }
    }
  } else {
    for (uint i = ft.begin + tid; i < ft.end; i += 256u) {
      uint row = row_ids[i];
      uint word = packed_words[packed_base + ulong(row) * chunk];
      if (abs_mode == 1u) {
        long g = histogram_load_grad_x_mode<false>(group_grads, rounded1, rounded2, row, i, runtime_ord, true);
        uint side = g < 0 ? 1024u : 0u;
        uint2 bits = as_type<uint2>(as_type<ulong>(g));
        for (uint f = 0; f < features; ++f, word >>= 8) {
          uint idx = f * 256u + (word & 255u);
          uint o = atomic_fetch_add_explicit(local + side + idx, bits.x, memory_order_relaxed);
          atomic_fetch_add_explicit(local + 2048u + side + idx, bits.y + uint(o + bits.x < o), memory_order_relaxed);
        }
      } else if (abs_mode == 2u) {
        long2 v = histogram_load_grad2_mode<false>(group_grads, rounded2, row, i, runtime_ord);
        ulong h = as_type<ulong>(v.y);
        ulong ag = v.x < 0 ? (0ul - as_type<ulong>(v.x)) : as_type<ulong>(v.x);
        ulong main_v = h + ag, other_v = h - ag;
        uint side = v.x < 0 ? 1024u : 0u;
        uint2 mb = as_type<uint2>(main_v), ob = as_type<uint2>(other_v);
        for (uint f = 0; f < features; ++f, word >>= 8) {
          uint idx = f * 256u + (word & 255u);
          if (main_v) {
            uint o = atomic_fetch_add_explicit(local + side + idx, mb.x, memory_order_relaxed);
            atomic_fetch_add_explicit(local + 2048u + side + idx, mb.y + uint(o + mb.x < o), memory_order_relaxed);
          }
          if (other_v) {
            uint o = atomic_fetch_add_explicit(local + (side ^ 1024u) + idx, ob.x, memory_order_relaxed);
            atomic_fetch_add_explicit(local + 2048u + (side ^ 1024u) + idx, ob.y + uint(o + ob.x < o), memory_order_relaxed);
          }
        }
      } else {
        uint4 vb = as_type<uint4>(histogram_load_grad2_mode<false>(group_grads, rounded2, row, i, runtime_ord));
        for (uint f = 0; f < features; ++f, word >>= 8) {
          uint idx = f * 256u + (word & 255u);
          uint og = atomic_fetch_add_explicit(local + idx, vb.x, memory_order_relaxed);
          atomic_fetch_add_explicit(local + 2048u + idx, vb.y + uint(og + vb.x < og), memory_order_relaxed);
          uint oh = atomic_fetch_add_explicit(local + 1024u + idx, vb.z, memory_order_relaxed);
          atomic_fetch_add_explicit(local + 3072u + idx, vb.w + uint(oh + vb.z < oh), memory_order_relaxed);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  histogram_and_screen_w4_phase2<Terminal, false, false, false>(
      scales, ft, histogram, parent_histogram, allowed, node_sums, node_cut, fused_state,
      survivors, exact_pairs, sp, child_nz_mask, node_counts, fp, cert, abs_mode,
      false, false, shift_g, shift_h, h_bias, 0,
      feature0, features, counts4, 0xfu, tid, local);
}

// Stage 2a: Exact binary64 scoring over compact surviving candidates (0 KiB TG SRAM).
// Indirectly dispatched with surv_args ({div_up(surv_count, 64), 1, 1}, {64, 1, 1}).
template <uint Scorer>
inline void score_screened_survivors_body(
    device const ScreenSurvivor* survivors, device atomic_uint* fused_state,
    device const float2* scales, device const float* cuts, device const float* minima,
    device const int* monotone, device const float2* bounds,
    device const long2* node_sums, device atomic_uint* node_cut,
    device const Split* inherited, device Split* scored_splits,
    device uint2* scored_meta, device atomic_uint* node_sync,
    constant SplitParams& sp, constant FusedHistEvalParams& fp,
    uint gid, uint lane) {
  if (!sp.nodes) return;
  uint total = min(atomic_load_explicit(fused_state + 0, memory_order_relaxed), fp.surv_cap);
  if (gid >= total) return;
  constant ScreenParams& scr = fp.scr;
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
  if (cur_cut > -INFINITY && s.hi < cur_cut) return;
  float2 scale = scales[sp.group];
  long2 total_int = node_sums[s.node];
  long2 left(s.left.g, s.left.h);
  long2 right = total_int - left;
  float2 node_bounds = bounds[s.node];
  // Tight +-2^-22 pre-filter before running software binary64 scorer (0 KiB TG SRAM).
  if (cur_cut > -INFINITY && !(as_type<uint>(sp.reg_alpha) & 0x7fffffffu) &&
      !(as_type<uint>(sp.max_delta_step) & 0x7fffffffu) && isfinite(sp.reg_lambda) &&
      monotone[s.feature] == 0 && as_type<uint>(node_bounds.x) == 0xff800000u &&
      as_type<uint>(node_bounds.y) == 0x7f800000u) {
    float p_lo = 0, p_hi = 0;
    if (screen_parent_gain_tight(total_int, scale, sp, p_lo, p_hi)) {
      float t_lo = 0, t_hi = 0;
      uint cls = screen_candidate_tight(left, right, scale, p_lo, p_hi, sp, t_lo, t_hi);
      if (cls == kScreenInvalid || (cls == kScreenValid && t_hi < cur_cut)) return;
    }
  }
  Split cand = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0};
  uint bin = s.bin & 0xffu;
  bool reverse = (s.bin >> 8) != 0;
  float threshold = reverse ? (bin == 0 ? minima[s.feature] : cuts[ulong(s.feature) * sp.bins + bin - 1]) :
                              cuts[ulong(s.feature) * sp.bins + bin];
  screen_exact<Scorer>(cand, left, right, scale, threshold, uint(reverse), s.feature, sp);
  if (cand.feature < 0 || !(cand.gain > -INFINITY)) return;
  if ((scr.inherit & kScreenBinCut) && !reverse && sp.bins <= 65534u &&
      (bin == 0u || fp32_less(cuts[ulong(s.feature) * sp.bins + bin - 1u], threshold)))
    cand.reserved = as_type<float>(kSplitBinCutTag | bin);
  uint gkey = fp32_order_key(cand.gain);
  if (gkey < atomic_load_explicit(node_sync + s.node * 2u + 1u, memory_order_relaxed)) return;
  uint ord = reverse ? (256u + (255u - bin)) : bin;
  uint tie = (s.feature << 10) | ord;
  // Collapse all active lanes targeting the same node in this warp: at most
  // one winner per distinct node per warp executes parent stats and publish.
  while (true) {
    uint target = simd_min(s.node);
    if (s.node == target) {
      uint mg = simd_max(gkey);
      if (gkey < mg) return;
      uint mt = simd_min(tie);
      if (tie > mt) return;
      if (lane != simd_min(lane)) return;
      break;
    }
  }
  float3 node_stats = (scr.inherit & 1u) ?
      screen_inherited_parent<Scorer>(total_int, scale, inherited + s.node / 2, s.node & 1) :
      screen_parent_stats<Scorer>(total_int, scale, sp, node_bounds);
  cand.parent_weight = node_stats.x;
  cand.total_g = node_stats.y;
  cand.total_h = node_stats.z;
  fused_publish_scored_split(s.node, gkey, tie, cand, fused_state, node_cut,
                             scored_splits, scored_meta, node_sync, fp);
}

// Single-word 64-bit inclusive warp prefix scan for 8-byte packed ulong bins
// (as_type<ulong>(sum_qg) | ulong(count), shift == 0). Half the SIMD scans of long2.
inline ulong fused_u64_prefix(ulong value) {
  uint2 bits = as_type<uint2>(value);
  uint lo = simd_prefix_inclusive_sum(bits.x);
  uint hi = simd_prefix_inclusive_sum(bits.y + uint(lo < bits.x));
  return as_type<ulong>(uint2(lo, hi));
}
inline ulong fused_u64_broadcast(ulong value, uint src_lane) {
  uint2 bits = as_type<uint2>(value);
  return as_type<ulong>(uint2(simd_broadcast(bits.x, src_lane), simd_broadcast(bits.y, src_lane)));
}
inline long2 fused_unpack_u64(ulong sum, uint count_mask, uint unit_hi) {
  uint count = uint(sum) & count_mask;
  return as_type<long2>(uint4(as_type<uint2>(sum - ulong(count)), 0u, count * unit_hi));
}

// Phase-3 VGPR-clean Lean Fused Terminal Hist+Screen for w8 dense unit-Hessian
// (16 KiB TG SRAM = true 2 TGs/core, zero built DRAM write/read, Node-Major (pair_slot, group),
// 4B rounded1, clean counted_unit, t_safe division-free Stage-1 screening emitting ScreenSurvivors).
// Supports both TG {256, 1, 1} (8 warps, 1 warp/feature sequential built->derived) and
// TG {512, 1, 1} (16 warps, warps 0..7 built + warps 8..15 derived concurrently).
// - ParentU64 == false: reads 16B uint4 parent_histogram; rare overflow dumps 16B uint4.
// - ParentU64 == true:  reads 8B ulong parent_histogram (shift == 0, spill == 0),
//   runs single 64-bit warp prefix scan; rare overflow dumps 8B ulong (for evaluate_exact_pairs_*_u64).
// Grid: {pairs * div_up(hp.cols, 8), 1, 1}. Same 21-buffer FUSED_HIST_SCREEN_ARGS ABI.
// Cold noinline exact fallback for lean w8/w4_mask fused terminal kernels when
// GradCert::unit_mismatch != 0, or_h_lo != 0, or count_mask == 0 (e.g. custom
// non-unit Hessian or extreme tiny-residual dynamic range). Zero VGPR cost on
// the hot path; eliminates host-side 0-TG fallback dispatches when rows/2 <= fused_max_rows.
template <uint Features, bool Masked>
__attribute__((noinline))
static void fused_unit_term_cold_fallback(
    device const uint* packed_words, device const uint* row_ids,
    device const long2* gradients, device const FusedHistTask& ft,
    device uint* histogram, device uint* parent_histogram,
    device const uchar* allowed, device atomic_uint* fused_state,
    device ScreenExactPair* exact_pairs, constant SplitParams& sp,
    constant HistParams& hp, uint feature0, uint features, uint tid, uint threads) {
  uint built_slot = ft.built / 2u;
  ulong entries = ulong(sp.cols) * (sp.bins + 1u);
  auto hist4 = reinterpret_cast<device uint4*>(histogram);
  auto par4 = reinterpret_cast<device uint4*>(parent_histogram);
  uint total_bins = features * (sp.bins + 1u);
  for (uint idx = tid; idx < total_bins; idx += threads) {
    uint f = idx / (sp.bins + 1u);
    uint b = idx - f * (sp.bins + 1u);
    hist4[ulong(built_slot) * entries + ulong(feature0 + f) * (sp.bins + 1u) + b] = uint4(0);
  }
  threadgroup_barrier(mem_flags::mem_device);
  uint chunk = hp.tasks >> kHistogramPackedShift;
  uint wg0 = feature0 >> 2;
  auto words = packed_words + (ulong(wg0 / chunk) * hp.rows * chunk + (wg0 % chunk));
  auto mask_shorts = reinterpret_cast<device const ushort*>(packed_words);
  ulong mask_base = Masked ? (packed_missing_plane(hp.rows, hp.cols, chunk) + ulong(wg0 / chunk) * hp.rows) : 0ul;
  uint mask_shift = Masked ? (4u * (wg0 % chunk)) : 0u;
  device const long2* group_grads = gradients + ulong(hp.group) * hp.rows;
  auto hist_atomic = reinterpret_cast<device atomic_uint*>(histogram);
  for (uint i = ft.begin + tid; i < ft.end; i += threads) {
    uint row = row_ids[i];
    long2 gh = group_grads[row];
    uint absent = Masked ? (uint(mask_shorts[mask_base + row]) >> mask_shift) : 0u;
    for (uint k = 0; k < Features / 4u; ++k) {
      uint w = words[ulong(row) * chunk + k];
      for (uint j = 0; j < 4u; ++j, w >>= 8) {
        uint f = k * 4u + j;
        if (f >= features) break;
        bool miss = Masked && (((absent >> j) & 1u) != 0u);
        uint bin = miss ? sp.bins : (w & 255u);
        ulong off = (ulong(built_slot) * entries + ulong(feature0 + f) * (sp.bins + 1u) + bin) * 4ul;
        add64(hist_atomic + off, gh.x);
        add64(hist_atomic + off + 2ul, gh.y);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  for (uint idx = tid; idx < total_bins; idx += threads) {
    uint f = idx / (sp.bins + 1u);
    uint b = idx - f * (sp.bins + 1u);
    ulong feat_off = ulong(feature0 + f) * (sp.bins + 1u) + b;
    long2 bv = screen_load_bin(histogram, (ulong(built_slot) * entries + feat_off) * 4ul);
    long2 pv = screen_load_bin(parent_histogram, (ulong(ft.parent) * entries + feat_off) * 4ul);
    par4[ulong(ft.parent) * entries + feat_off] = as_type<uint4>(pv - bv);
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (tid < features) {
    uint feature = feature0 + tid;
    if (ft.gain[0].lo != INFINITY && allowed[ulong(ft.built) * sp.cols + feature]) {
      uint slot = atomic_fetch_add_explicit(fused_state + 2u, 1u, memory_order_relaxed);
      exact_pairs[slot] = ScreenExactPair{ft.built, feature};
    }
    uint derived = ft.built ^ 1u;
    if (ft.gain[1].lo != INFINITY && allowed[ulong(derived) * sp.cols + feature]) {
      uint slot = atomic_fetch_add_explicit(fused_state + 2u, 1u, memory_order_relaxed);
      exact_pairs[slot] = ScreenExactPair{derived, feature};
    }
  }
}

template <bool ParentU64>
inline void histogram_and_screen_w8_unit_term_body(
    device const uint* packed_words, device const uint* row_ids,
    device const long2* gradients, device const float2* scales,
    device const FusedHistTask* fused_tasks, device uint* histogram,
    device uint* parent_histogram, device const uint* counts, device const uchar* allowed,
    device const long2* node_sums, device atomic_uint* node_cut,
    device atomic_uint* fused_state, device ScreenSurvivor* survivors,
    device ScreenExactPair* exact_pairs, constant SplitParams& sp,
    device const uint* node_counts, constant FusedHistEvalParams& fp,
    uint block, uint blocks, uint tid, uint threads, threadgroup atomic_uint* local) {
  constant HistParams& hp = fp.hp;
  constant ScreenParams& scr = fp.scr;
  uint groups = (hp.cols + 7u) >> 3;
  uint pairs = max(blocks / groups, 1u);
  uint pair_slot = block % pairs;
  uint group = block / pairs;
  device const FusedHistTask& ft = fused_tasks[pair_slot];
  uint feature0 = group * 8u;
  uint features = min(8u, hp.cols - feature0);
  uint parent_node = ft.parent, built_node = ft.built, derived_node = built_node ^ 1u;
  uint built_slot = built_node / 2u;

  uint counts8[8];
  #pragma unroll
  for (uint f = 0; f < 8u; ++f) counts8[f] = f < features ? counts[feature0 + f] : 0u;

  GradCert cert = reinterpret_cast<device const GradCert*>(scales + hp.groups)[hp.group];
  bool runtime_ord = (hp.tasks & kHistogramOrderedGradBit) != 0u;
  device const long2* group_grads = runtime_ord ? gradients : (gradients + ulong(hp.group) * hp.rows);
  auto rounded1 = runtime_ord ?
      reinterpret_cast<device const float*>(gradients) :
      (cert.has_rounded_plane == 1u ?
          reinterpret_cast<device const float*>(gradients + ulong(hp.rows) * hp.groups) + ulong(hp.group) * hp.rows :
          nullptr);
  uint unit_hi = hp.rows ? cert.or_h_hi : 0u;

  uint count_mask = 0u, count_shift = 0u;
  if (!ParentU64) {
    ulong or_g = (ulong(cert.or_g_hi) << 32) | ulong(cert.or_g_lo);
    ulong max_g = (ulong(cert.max_g_hi) << 32) | ulong(cert.max_g_lo);
    uint shift_g = or_g ? uint(63 - clz(or_g & (0ul - or_g))) : 0u;
    uint tile_rows = ft.end - ft.begin;
    count_mask = tile_rows ? histogram_count_mask(tile_rows, shift_g, max_g, count_shift) : 1u;
    if (cert.unit_mismatch != 0u || cert.or_h_lo != 0u || count_mask == 0u) {
      fused_unit_term_cold_fallback<8, false>(
          packed_words, row_ids, gradients, ft, histogram, parent_histogram,
          allowed, fused_state, exact_pairs, sp, hp, feature0, features, tid, threads);
      return;
    }
  }

  // Clear only active bins in 16 KiB TG SRAM (local[0..2047]=lo, local[2048..4095]=hi).
  for (uint idx = tid; idx < features * 256u; idx += threads) {
    uint f = idx >> 8;
    uint b = idx & 255u;
    if (b < counts8[f]) {
      atomic_store_explicit(local + idx, 0u, memory_order_relaxed);
      atomic_store_explicit(local + 2048u + idx, 0u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 1: accumulate built child (8 features per row via uint2 8B load + 2x prefetch).
  uint chunk = hp.tasks >> kHistogramPackedShift;
  uint wg = group * 2u;
  auto words = packed_words + (ulong(wg / chunk) * hp.rows * chunk + (wg % chunk));
  uint i = ft.begin + tid;
  if (i < ft.end) {
    uint row = row_ids[i];
    uint2 pair = *reinterpret_cast<device const uint2*>(words + ulong(row) * chunk);
    long g = rounded1 ? long(rounded1[runtime_ord ? i : row]) : group_grads[row].x;
    for (;;) {
      uint next_i = i + threads;
      uint2 next_pair(0u);
      long next_g = 0;
      if (next_i < ft.end) {
        uint next_row = row_ids[next_i];
        next_pair = *reinterpret_cast<device const uint2*>(words + ulong(next_row) * chunk);
        next_g = rounded1 ? long(rounded1[runtime_ord ? next_i : next_row]) : group_grads[next_row].x;
      }
      ulong value = ParentU64 ? (as_type<ulong>(g) | 1ul) : ((as_type<ulong>(g) << count_shift) | 1ul);
      uint lo = uint(value), hi = uint(value >> 32);
      uint4 idx[2], old[2];
      #pragma unroll
      for (uint k = 0; k < 2u; ++k) {
        idx[k] = uint4(as_type<uchar4>(pair[k])) + uint4(0u, 256u, 512u, 768u) + k * 1024u;
        #pragma unroll
        for (uint f = 0; f < 4u; ++f)
          old[k][f] = atomic_fetch_add_explicit(local + idx[k][f], lo, memory_order_relaxed);
      }
      #pragma unroll
      for (uint k = 0; k < 2u; ++k) {
        #pragma unroll
        for (uint f = 0; f < 4u; ++f)
          atomic_fetch_add_explicit(local + 2048u + idx[k][f],
                                    hi + uint(old[k][f] + lo < old[k][f]), memory_order_relaxed);
      }
      if (next_i >= ft.end) break;
      i = next_i; pair = next_pair; g = next_g;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: ultra-lean Stage-1 screening emitting ScreenSurvivors (zero built DRAM traffic).
  auto local_u = reinterpret_cast<threadgroup const uint*>(local);
  uint f = (tid >> 5) & 7u;
  uint lane = tid & 31u;
  if (f >= features) return;
  uint feature = feature0 + f;
  uint count = counts8[f];
  ulong entries = ulong(sp.cols) * (sp.bins + 1u);
  ulong feat_off = ulong(feature) * (sp.bins + 1u);
  ulong parent_bin_base = ulong(parent_node) * entries + feat_off;
  float2 scale = scales[sp.group];
  ScreenFastScale fs = make_screen_fast_scale(scale, sp);
  bool node_cut_enabled = scr.node_cut != 0;
  bool short_prefix = !ParentU64 && !((cert.or_g_lo & 31u) | cert.or_h_lo);
  auto parent_u64 = reinterpret_cast<device const ulong*>(parent_histogram);
  auto hist4 = reinterpret_cast<device uint4*>(histogram);
  auto hist_u64 = reinterpret_cast<device ulong*>(histogram);

  uint side_begin = (threads >= 512u) ? (tid >> 8) : 0u;
  uint side_end = (threads >= 512u) ? (side_begin + 1u) : 2u;
  for (uint side = side_begin; side < side_end; ++side) {
    bool is_derived = (side != 0u);
    uint node = is_derived ? derived_node : built_node;
    ScreenInterval gain = ft.gain[side];
    if (gain.lo == INFINITY) continue;
    if (!allowed[ulong(node) * sp.cols + feature]) continue;

    long2 total_int = node_sums[node];
    uint u64_cb = ParentU64 ? (((scr.inherit >> 8) & 0xffu) ? ((scr.inherit >> 8) & 0xffu) : sp.padding2) : 0u;
    uint node_mask = ParentU64 ? (u64_cb ? ((1u << u64_cb) - 1u) : ((1u << (32u - clz(max(node_counts[node], 1u)))) - 1u)) : count_mask;
    device atomic_uint* cell = node_cut_enabled ? node_cut + scr.cut_offset + node : node_cut;
    uint observed_key = 0;
    float cutoff = -INFINITY;
    if (node_cut_enabled) {
      if (lane == 0) observed_key = atomic_load_explicit(cell, memory_order_relaxed);
      observed_key = simd_broadcast(observed_key, 0);
      if (observed_key) cutoff = screen_safe_cutoff(screen_decode_key(observed_key));
    }
    float parent_lo = gain.lo, parent_hi = gain.hi;
    bool screen = isfinite(parent_lo);
    float t_safe = screen ? screen_reject_threshold(parent_lo, cutoff) : 0.0f;
    uint held_bin = 0;
    float held_hi = -INFINITY;
    long2 held_left(0);
    uint surv_n = 0;
    bool overflow = !screen;
    float best_lower = -INFINITY;

    if (ParentU64) {
      ulong carry_u64 = 0ul;
      for (uint base = 0; base < count && !overflow; base += 32u) {
        uint bin = base + lane;
        bool in_range = bin < count;
        ulong v_u64 = 0ul;
        if (in_range) {
          uint lidx = f * 256u + bin;
          ulong bv = as_type<ulong>(uint2(local_u[lidx], local_u[2048u + lidx]));
          v_u64 = is_derived ? (parent_u64[parent_bin_base + bin] - bv) : bv;
        }
        bool nonzero = (v_u64 != 0ul);
        uint nz_mask = uint(simd_vote::vote_t(simd_ballot(nonzero)));
        if (!nz_mask && base > 0u) continue;
        ulong left_u64 = carry_u64 + fused_u64_prefix(v_u64);
        carry_u64 = fused_u64_broadcast(left_u64, 31u);
        long2 left = fused_unpack_u64(left_u64, node_mask, unit_hi);
        bool forward = in_range && (nonzero || bin == 0u);
        uint f_class = kScreenInvalid;
        float f_hi = 0.0f, lane_lo = -INFINITY;
        if (forward) {
          float lo = 0.0f, hi = 0.0f;
          f_class = screen_candidate_fast<true>(left, total_int - left, scale, fs, parent_lo, parent_hi, sp, lo, hi, t_safe);
          if (f_class == kScreenValid) { f_hi = hi; lane_lo = lo; }
        }
        float chunk_lo = simd_max(lane_lo);
        if (chunk_lo > best_lower) {
          best_lower = chunk_lo;
          if (best_lower > -INFINITY) {
            cutoff = max(cutoff, screen_safe_cutoff(best_lower));
            t_safe = screen_reject_threshold(parent_lo, cutoff);
          }
        }
        bool f_surv = (f_class == kScreenUncertain) || (f_class == kScreenValid && f_hi >= cutoff);
        uint f_mask = uint(simd_vote::vote_t(simd_ballot(f_surv)));
        fused_stage_chunk(f_mask, bin, f_class, f_hi, left, cutoff, lane, held_bin, held_hi, held_left, surv_n, overflow);
      }
    } else {
      long2 carry(0);
      for (uint base = 0; base < count && !overflow; base += 32u) {
        uint bin = base + lane;
        bool in_range = bin < count;
        long2 v(0);
        if (in_range) {
          uint lidx = f * 256u + bin;
          uint lo = local_u[lidx], hi = local_u[2048u + lidx];
          uint bcnt = lo & count_mask;
          long bg = as_type<long>(uint2(lo & ~count_mask, hi));
          if (count_shift) bg >>= count_shift;
          long2 bv = as_type<long2>(uint4(as_type<uint2>(bg), 0u, bcnt * unit_hi));
          v = is_derived ? (screen_load_bin(parent_histogram, (parent_bin_base + bin) * 4ul) - bv) : bv;
        }
        bool nonzero = (v.x != 0 || v.y != 0);
        uint nz_mask = uint(simd_vote::vote_t(simd_ballot(nonzero)));
        if (!nz_mask && base > 0u) continue;
        long2 pfx = short_prefix ? fused_unit_prefix(v) : histogram_prefix(v, lane);
        long2 left = carry + pfx;
        carry = histogram_broadcast(left, 31u);
        bool forward = in_range && (nonzero || bin == 0u);
        uint f_class = kScreenInvalid;
        float f_hi = 0.0f, lane_lo = -INFINITY;
        if (forward) {
          float lo = 0.0f, hi = 0.0f;
          f_class = screen_candidate_fast<true>(left, total_int - left, scale, fs, parent_lo, parent_hi, sp, lo, hi, t_safe);
          if (f_class == kScreenValid) { f_hi = hi; lane_lo = lo; }
        }
        float chunk_lo = simd_max(lane_lo);
        if (chunk_lo > best_lower) {
          best_lower = chunk_lo;
          if (best_lower > -INFINITY) {
            cutoff = max(cutoff, screen_safe_cutoff(best_lower));
            t_safe = screen_reject_threshold(parent_lo, cutoff);
          }
        }
        bool f_surv = (f_class == kScreenUncertain) || (f_class == kScreenValid && f_hi >= cutoff);
        uint f_mask = uint(simd_vote::vote_t(simd_ballot(f_surv)));
        fused_stage_chunk(f_mask, bin, f_class, f_hi, left, cutoff, lane, held_bin, held_hi, held_left, surv_n, overflow);
      }
    }

    float final_cutoff = fused_publish_cutoff_only(cutoff, best_lower, node_cut_enabled,
                                                   observed_key, cell, lane);
    bool need_exact = fused_emit_survivors(node, feature, final_cutoff, held_bin, held_hi,
                                           held_left, surv_n, overflow, fp.surv_cap,
                                           fused_state, survivors, lane);
    if (need_exact) {
      ulong dst_base = ulong(is_derived ? parent_node : built_slot) * entries + feat_off;
      simdgroup_barrier(mem_flags::mem_device);
      if (ParentU64) {
        auto dst = is_derived ? reinterpret_cast<device ulong*>(parent_histogram) : hist_u64;
        for (uint b = lane; b < count; b += 32u) {
          uint lidx = f * 256u + b;
          ulong bv = as_type<ulong>(uint2(local_u[lidx], local_u[2048u + lidx]));
          dst[dst_base + b] = is_derived ? (parent_u64[parent_bin_base + b] - bv) : bv;
        }
        if (lane == 0u) dst[dst_base + sp.bins] = 0ul;
      } else {
        auto dst = is_derived ? reinterpret_cast<device uint4*>(parent_histogram) : hist4;
        for (uint b = lane; b < count; b += 32u) {
          uint lidx = f * 256u + b;
          uint lo = local_u[lidx], hi = local_u[2048u + lidx];
          uint bcnt = lo & count_mask;
          long bg = as_type<long>(uint2(lo & ~count_mask, hi));
          if (count_shift) bg >>= count_shift;
          long2 bv = as_type<long2>(uint4(as_type<uint2>(bg), 0u, bcnt * unit_hi));
          long2 v = is_derived ? (screen_load_bin(parent_histogram, (parent_bin_base + b) * 4ul) - bv) : bv;
          dst[dst_base + b] = as_type<uint4>(v);
        }
        if (lane == 0u) dst[dst_base + sp.bins] = uint4(0);
      }
      if (lane == 0u) {
        uint slot = atomic_fetch_add_explicit(fused_state + 2, 1u, memory_order_relaxed);
        exact_pairs[slot] = ScreenExactPair{node, feature};
      }
    }
  }
}

// Phase-3 VGPR-clean 8 KiB (4 TGs/core) Fused Terminal Hist+Screen for w4_packed_mask unit-Hessian.
// Zero built DRAM write/read (built missing sums stay in TG SRAM), Node-Major (pair_slot, group),
// 4B rounded1, clean counted_unit, t_safe division-free Stage-1 screening emitting ScreenSurvivors.
// Grid: {pairs * div_up(hp.cols, 4), 1, 1}, TG: {256, 1, 1}. Same 21-buffer ABI.
template <bool ParentU64>
inline void histogram_and_screen_w4_mask_unit_term_body(
    device const uint* packed_words, device const uint* row_ids,
    device const long2* gradients, device const float2* scales,
    device const FusedHistTask* fused_tasks, device uint* histogram,
    device uint* parent_histogram, device const uint* counts, device const uchar* allowed,
    device const long2* node_sums, device atomic_uint* node_cut,
    device atomic_uint* fused_state, device ScreenSurvivor* survivors,
    device ScreenExactPair* exact_pairs, constant SplitParams& sp,
    device const uint* node_counts, constant FusedHistEvalParams& fp,
    uint block, uint blocks, uint tid,
    threadgroup atomic_uint* local, threadgroup atomic_uint* tg_miss) {
  constant HistParams& hp = fp.hp;
  constant ScreenParams& scr = fp.scr;
  uint groups = (hp.cols + 3u) >> 2;
  uint pairs = max(blocks / groups, 1u);
  uint pair_slot = block % pairs;
  uint group = block / pairs;
  device const FusedHistTask& ft = fused_tasks[pair_slot];
  uint feature0 = group * 4u;
  uint features = min(4u, hp.cols - feature0);
  uint parent_node = ft.parent, built_node = ft.built, derived_node = built_node ^ 1u;
  uint built_slot = built_node / 2u;

  uint counts4[4];
  #pragma unroll
  for (uint f = 0; f < 4u; ++f) counts4[f] = f < features ? counts[feature0 + f] : 0u;

  GradCert cert = reinterpret_cast<device const GradCert*>(scales + hp.groups)[hp.group];
  bool runtime_ord = (hp.tasks & kHistogramOrderedGradBit) != 0u;
  device const long2* group_grads = runtime_ord ? gradients : (gradients + ulong(hp.group) * hp.rows);
  auto rounded1 = runtime_ord ?
      reinterpret_cast<device const float*>(gradients) :
      (cert.has_rounded_plane == 1u ?
          reinterpret_cast<device const float*>(gradients + ulong(hp.rows) * hp.groups) + ulong(hp.group) * hp.rows :
          nullptr);
  uint unit_hi = hp.rows ? cert.or_h_hi : 0u;

  uint count_mask = 0u, count_shift = 0u;
  if (!ParentU64) {
    ulong or_g = (ulong(cert.or_g_hi) << 32) | ulong(cert.or_g_lo);
    ulong max_g = (ulong(cert.max_g_hi) << 32) | ulong(cert.max_g_lo);
    uint shift_g = or_g ? uint(63 - clz(or_g & (0ul - or_g))) : 0u;
    uint tile_rows = ft.end - ft.begin;
    count_mask = tile_rows ? histogram_count_mask(tile_rows, shift_g, max_g, count_shift) : 1u;
    if (cert.unit_mismatch != 0u || cert.or_h_lo != 0u || count_mask == 0u) {
      fused_unit_term_cold_fallback<4, true>(
          packed_words, row_ids, gradients, ft, histogram, parent_histogram,
          allowed, fused_state, exact_pairs, sp, hp, feature0, features, tid, 256u);
      return;
    }
  }

  if (tid < 8u) atomic_store_explicit(tg_miss + tid, 0u, memory_order_relaxed);
  for (uint f = 0; f < features; ++f) {
    if (tid < counts4[f]) {
      uint idx = f * 256u + tid;
      atomic_store_explicit(local + idx, 0u, memory_order_relaxed);
      atomic_store_explicit(local + 1024u + idx, 0u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint chunk = hp.tasks >> kHistogramPackedShift;
  ulong packed_base = ulong(group / chunk) * hp.rows * chunk + (group % chunk);
  auto mask_shorts = reinterpret_cast<device const ushort*>(packed_words);
  ulong mask_base = packed_missing_plane(hp.rows, hp.cols, chunk) + ulong(group / chunk) * hp.rows;
  uint mask_shift = 4u * (group % chunk);

  ulong c_miss[4] = {};
  for (uint i = ft.begin + tid; i < ft.end; i += 256u) {
    uint row = row_ids[i];
    uint word = packed_words[packed_base + ulong(row) * chunk];
    long g = rounded1 ? long(rounded1[runtime_ord ? i : row]) : group_grads[row].x;
    ulong value = ParentU64 ? (as_type<ulong>(g) | 1ul) : ((as_type<ulong>(g) << count_shift) | 1ul);
    uint4 lo = uint4(uint(value)), hi = uint4(uint(value >> 32));
    uint absent = uint(mask_shorts[mask_base + row]) >> mask_shift;
    uint4 valid = 1u - ((uint4(absent) >> uint4(0, 1, 2, 3)) & 1u);
    lo &= 0u - valid;
    hi &= 0u - valid;
    uint4 codes = select(uint4(tid & 255u), uint4(as_type<uchar4>(word)), valid != 0u);
    uint4 idx = codes + uint4(0u, 256u, 512u, 768u);
    uint4 old;
    #pragma unroll
    for (uint f = 0; f < 4u; ++f)
      old[f] = atomic_fetch_add_explicit(local + idx[f], lo[f], memory_order_relaxed);
    #pragma unroll
    for (uint f = 0; f < 4u; ++f) {
      uint carry = uint(old[f] + lo[f] < old[f]);
      atomic_fetch_add_explicit(local + 1024u + idx[f], hi[f] + carry, memory_order_relaxed);
      if (!valid[f]) c_miss[f] += value;
    }
  }
  uint mlane = tid & 31u;
  for (uint f = 0; f < features; f += 2u) {
    auto sums = histogram_missing_reduce(
        ulong2(c_miss[f], (f + 1u < features) ? c_miss[f + 1u] : 0ul), mlane);
    if (!mlane) {
      if (sums.x) add64(tg_miss + f * 2u, as_type<long>(sums.x));
      if (f + 1u < features && sums.y) add64(tg_miss + (f + 1u) * 2u, as_type<long>(sums.y));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: 8 warps concurrently (warps 0..3 = built, warps 4..7 = derived).
  bool is_derived = (tid >= 128u);
  uint f = (tid >> 5) & 3u;
  uint lane = tid & 31u;
  if (f >= features) return;
  uint feature = feature0 + f;
  uint count = counts4[f];
  uint node = is_derived ? derived_node : built_node;
  ScreenInterval gain = ft.gain[uint(is_derived)];
  if (gain.lo == INFINITY) return;
  if (!allowed[ulong(node) * sp.cols + feature]) return;

  auto local_u = reinterpret_cast<threadgroup const uint*>(local);
  auto miss_u = reinterpret_cast<threadgroup const uint*>(tg_miss);
  ulong entries = ulong(sp.cols) * (sp.bins + 1u);
  ulong feat_off = ulong(feature) * (sp.bins + 1u);
  ulong parent_bin_base = ulong(parent_node) * entries + feat_off;
  auto parent_u64 = reinterpret_cast<device const ulong*>(parent_histogram);
  long2 total_int = node_sums[node];
  uint node_mask = ParentU64 ? ((1u << (32u - clz(max(node_counts[node], 1u)))) - 1u) : count_mask;

  ulong built_miss_packed = as_type<ulong>(uint2(miss_u[f * 2u], miss_u[f * 2u + 1u]));
  ulong node_miss_u64 = 0ul;
  long2 node_miss(0);
  if (ParentU64) {
    node_miss_u64 = is_derived ? (parent_u64[parent_bin_base + sp.bins] - built_miss_packed) : built_miss_packed;
    node_miss = fused_unpack_u64(node_miss_u64, node_mask, unit_hi);
  } else {
    uint mcnt = uint(built_miss_packed) & count_mask;
    long mg = as_type<long>(built_miss_packed - ulong(mcnt)) >> count_shift;
    long2 built_miss = as_type<long2>(uint4(as_type<uint2>(mg), 0u, mcnt * unit_hi));
    node_miss = is_derived ? (screen_load_bin(parent_histogram, (parent_bin_base + sp.bins) * 4ul) - built_miss) : built_miss;
  }
  long2 assumed_present = total_int - node_miss;
  bool has_missing = (node_miss.x != 0 || node_miss.y != 0);

  float2 scale = scales[sp.group];
  ScreenFastScale fs = make_screen_fast_scale(scale, sp);
  bool node_cut_enabled = scr.node_cut != 0;
  device atomic_uint* cell = node_cut_enabled ? node_cut + scr.cut_offset + node : node_cut;
  uint observed_key = 0;
  float cutoff = -INFINITY;
  if (node_cut_enabled) {
    if (lane == 0) observed_key = atomic_load_explicit(cell, memory_order_relaxed);
    observed_key = simd_broadcast(observed_key, 0);
    if (observed_key) cutoff = screen_safe_cutoff(screen_decode_key(observed_key));
  }
  float parent_lo = gain.lo, parent_hi = gain.hi;
  bool screen = isfinite(parent_lo);
  float t_safe = screen ? screen_reject_threshold(parent_lo, cutoff) : 0.0f;
  uint held_bin = 0;
  float held_hi = -INFINITY;
  long2 held_left(0);
  uint surv_n = 0;
  bool overflow = !screen;
  float best_lower = -INFINITY;
  bool short_prefix = !ParentU64 && !((cert.or_g_lo & 31u) | cert.or_h_lo);

  if (ParentU64) {
    ulong carry_u64 = 0ul;
    for (uint base = 0; base < count && !overflow; base += 32u) {
      uint bin = base + lane;
      bool in_range = bin < count;
      ulong v_u64 = 0ul;
      if (in_range) {
        uint lidx = f * 256u + bin;
        ulong bv = as_type<ulong>(uint2(local_u[lidx], local_u[1024u + lidx]));
        v_u64 = is_derived ? (parent_u64[parent_bin_base + bin] - bv) : bv;
      }
      bool nonzero = (v_u64 != 0ul);
      uint nz_mask = uint(simd_vote::vote_t(simd_ballot(nonzero)));
      if (!nz_mask && base > 0u && (!has_missing || base + 32u < count)) continue;
      ulong left_u64 = carry_u64 + fused_u64_prefix(v_u64);
      carry_u64 = fused_u64_broadcast(left_u64, 31u);
      long2 left = fused_unpack_u64(left_u64, node_mask, unit_hi);
      bool forward = in_range && (nonzero || bin == 0u);
      uint f_class = kScreenInvalid;
      float f_hi = 0.0f, lane_lo = -INFINITY;
      if (forward) {
        float lo = 0.0f, hi = 0.0f;
        f_class = screen_candidate_fast<true>(left, total_int - left, scale, fs, parent_lo, parent_hi, sp, lo, hi, t_safe);
        if (f_class == kScreenValid) { f_hi = hi; lane_lo = lo; }
      }
      uint b_class = kScreenInvalid;
      float b_hi = 0.0f;
      long2 b_right(0);
      if (has_missing) {
        bool backward = in_range && (nonzero || bin + 1u == count);
        if (backward) {
          float lo = 0.0f, hi = 0.0f;
          long2 prev = fused_unpack_u64(left_u64 - v_u64, node_mask, unit_hi);
          b_right = assumed_present - prev;
          b_class = screen_candidate_fast<true>(total_int - b_right, b_right, scale, fs, parent_lo, parent_hi, sp, lo, hi, t_safe);
          if (b_class == kScreenValid) { b_hi = hi; lane_lo = max(lane_lo, lo); }
        }
      }
      float chunk_lo = simd_max(lane_lo);
      if (chunk_lo > best_lower) {
        best_lower = chunk_lo;
        if (best_lower > -INFINITY) {
          cutoff = max(cutoff, screen_safe_cutoff(best_lower));
          t_safe = screen_reject_threshold(parent_lo, cutoff);
        }
      }
      bool f_surv = (f_class == kScreenUncertain) || (f_class == kScreenValid && f_hi >= cutoff);
      uint f_mask = uint(simd_vote::vote_t(simd_ballot(f_surv)));
      fused_stage_chunk(f_mask, bin, f_class, f_hi, left, cutoff, lane, held_bin, held_hi, held_left, surv_n, overflow);
      if (has_missing) {
        bool b_surv = (b_class == kScreenUncertain) || (b_class == kScreenValid && b_hi >= cutoff);
        uint b_mask = uint(simd_vote::vote_t(simd_ballot(b_surv)));
        fused_stage_chunk(b_mask, bin | 0x100u, b_class, b_hi, total_int - b_right, cutoff, lane, held_bin, held_hi,
                          held_left, surv_n, overflow);
      }
    }
  } else {
    long2 carry(0);
    for (uint base = 0; base < count && !overflow; base += 32u) {
      uint bin = base + lane;
      bool in_range = bin < count;
      long2 v(0);
      if (in_range) {
        uint lidx = f * 256u + bin;
        uint lo = local_u[lidx], hi = local_u[1024u + lidx];
        uint bcnt = lo & count_mask;
        long bg = as_type<long>(uint2(lo & ~count_mask, hi));
        if (count_shift) bg >>= count_shift;
        long2 bv = as_type<long2>(uint4(as_type<uint2>(bg), 0u, bcnt * unit_hi));
        v = is_derived ? (screen_load_bin(parent_histogram, (parent_bin_base + bin) * 4ul) - bv) : bv;
      }
      bool nonzero = (v.x != 0 || v.y != 0);
      uint nz_mask = uint(simd_vote::vote_t(simd_ballot(nonzero)));
      if (!nz_mask && base > 0u && (!has_missing || base + 32u < count)) continue;
      long2 pfx = short_prefix ? fused_unit_prefix(v) : histogram_prefix(v, lane);
      long2 left = carry + pfx;
      carry = histogram_broadcast(left, 31u);
      bool forward = in_range && (nonzero || bin == 0u);
      uint f_class = kScreenInvalid;
      float f_hi = 0.0f, lane_lo = -INFINITY;
      if (forward) {
        float lo = 0.0f, hi = 0.0f;
        f_class = screen_candidate_fast<true>(left, total_int - left, scale, fs, parent_lo, parent_hi, sp, lo, hi, t_safe);
        if (f_class == kScreenValid) { f_hi = hi; lane_lo = lo; }
      }
      uint b_class = kScreenInvalid;
      float b_hi = 0.0f;
      long2 b_right(0);
      if (has_missing) {
        bool backward = in_range && (nonzero || bin + 1u == count);
        if (backward) {
          float lo = 0.0f, hi = 0.0f;
          b_right = assumed_present - (left - v);
          b_class = screen_candidate_fast<true>(total_int - b_right, b_right, scale, fs, parent_lo, parent_hi, sp, lo, hi, t_safe);
          if (b_class == kScreenValid) { b_hi = hi; lane_lo = max(lane_lo, lo); }
        }
      }
      float chunk_lo = simd_max(lane_lo);
      if (chunk_lo > best_lower) {
        best_lower = chunk_lo;
        if (best_lower > -INFINITY) {
          cutoff = max(cutoff, screen_safe_cutoff(best_lower));
          t_safe = screen_reject_threshold(parent_lo, cutoff);
        }
      }
      bool f_surv = (f_class == kScreenUncertain) || (f_class == kScreenValid && f_hi >= cutoff);
      uint f_mask = uint(simd_vote::vote_t(simd_ballot(f_surv)));
      fused_stage_chunk(f_mask, bin, f_class, f_hi, left, cutoff, lane, held_bin, held_hi, held_left, surv_n, overflow);
      if (has_missing) {
        bool b_surv = (b_class == kScreenUncertain) || (b_class == kScreenValid && b_hi >= cutoff);
        uint b_mask = uint(simd_vote::vote_t(simd_ballot(b_surv)));
        fused_stage_chunk(b_mask, bin | 0x100u, b_class, b_hi, total_int - b_right, cutoff, lane, held_bin, held_hi,
                          held_left, surv_n, overflow);
      }
    }
  }

  float final_cutoff = fused_publish_cutoff_only(cutoff, best_lower, node_cut_enabled,
                                                 observed_key, cell, lane);
  bool need_exact = fused_emit_survivors(node, feature, final_cutoff, held_bin, held_hi,
                                         held_left, surv_n, overflow, fp.surv_cap,
                                         fused_state, survivors, lane);
  if (need_exact) {
    ulong dst_base = ulong(is_derived ? parent_node : built_slot) * entries + feat_off;
    simdgroup_barrier(mem_flags::mem_device);
    if (ParentU64) {
      auto dst = is_derived ? reinterpret_cast<device ulong*>(parent_histogram)
                            : reinterpret_cast<device ulong*>(histogram);
      for (uint b = lane; b < count; b += 32u) {
        uint lidx = f * 256u + b;
        ulong bv = as_type<ulong>(uint2(local_u[lidx], local_u[1024u + lidx]));
        dst[dst_base + b] = is_derived ? (parent_u64[parent_bin_base + b] - bv) : bv;
      }
      if (lane == 0u) dst[dst_base + sp.bins] = node_miss_u64;
    } else {
      auto dst = is_derived ? reinterpret_cast<device uint4*>(parent_histogram)
                            : reinterpret_cast<device uint4*>(histogram);
      for (uint b = lane; b < count; b += 32u) {
        uint lidx = f * 256u + b;
        uint lo = local_u[lidx], hi = local_u[1024u + lidx];
        uint bcnt = lo & count_mask;
        long bg = as_type<long>(uint2(lo & ~count_mask, hi));
        if (count_shift) bg >>= count_shift;
        long2 bv = as_type<long2>(uint4(as_type<uint2>(bg), 0u, bcnt * unit_hi));
        long2 v = is_derived ? (screen_load_bin(parent_histogram, (parent_bin_base + b) * 4ul) - bv) : bv;
        dst[dst_base + b] = as_type<uint4>(v);
      }
      if (lane == 0u) dst[dst_base + sp.bins] = as_type<uint4>(node_miss);
    }
    if (lane == 0u) {
      uint slot = atomic_fetch_add_explicit(fused_state + 2, 1u, memory_order_relaxed);
      exact_pairs[slot] = ScreenExactPair{node, feature};
    }
  }
}

// Stage 2b: Rare fallback for features that overflowed >32 survivors or !screen.
// Re-screens against final node_cut before running exact binary64 math.
template <uint Scorer, bool HistU64 = false>
inline void evaluate_exact_pairs_body(
    device const uint* histogram, device const float2* scales,
    device const float* cuts, device const uint* counts, device const float* minima,
    device const int* monotone, device const float2* bounds,
    device const long2* node_sums, device atomic_uint* node_cut,
    device const Split* inherited,
    device const ScreenExactPair* exact_pairs, device atomic_uint* fused_state,
    device Split* scored_splits, device uint2* scored_meta,
    device atomic_uint* node_sync, constant SplitParams& sp,
    device const uint* parent_histogram, device const HistSubtract* subtraction,
    constant FusedHistEvalParams& fp, uint block, uint lane) {
  if (!sp.nodes) return;
  ScreenExactPair pair = exact_pairs[block];
  uint node = pair.node, feature = pair.feature, count = counts[feature];
  long2 total_int = node_sums[node];
  float2 scale = scales[sp.group];
  float2 node_bounds = bounds[node];
  constant ScreenParams& scr = fp.scr;
  float global_cut = -INFINITY;
  if (scr.node_cut) {
    uint key = 0;
    if (lane == 0) key = atomic_load_explicit(node_cut + scr.cut_offset + node, memory_order_relaxed);
    float v = screen_decode_key(simd_broadcast(key, 0));
    if (v > -INFINITY) global_cut = screen_safe_cutoff(v);
  }
  float parent_lo = 0, parent_hi = 0;
  bool can_screen = global_cut > -INFINITY &&
                    !(as_type<uint>(sp.reg_alpha) & 0x7fffffffu) &&
                    !(as_type<uint>(sp.max_delta_step) & 0x7fffffffu) &&
                    isfinite(sp.reg_lambda) && monotone[feature] == 0 &&
                    as_type<uint>(node_bounds.x) == 0xff800000u &&
                    as_type<uint>(node_bounds.y) == 0x7f800000u &&
                    screen_parent_gain_tight(total_int, scale, sp, parent_lo, parent_hi);
  float3 node_stats = (scr.inherit & 1u) ?
      screen_inherited_parent<Scorer>(total_int, scale, inherited + node / 2, node & 1) :
      screen_parent_stats<Scorer>(total_int, scale, sp, node_bounds);
  float w = node_stats.x;
  Split initial = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, node_stats.y, node_stats.z};
  initial.parent_weight = w;
  Split best = initial;
  uint order = 0xffffffffu;
  uint slot = node;
  bool term_sub = (scr.inherit & kScreenTerminalSub) != 0u;
  bool sub_derived = false;
  ulong parent_bin_base = 0ul, built_bin_base = 0ul;
  if (term_sub || (fp.hp.tasks & kHistogramPairSlots)) {
    HistSubtract task = subtraction[node / 2u];
    bool derived = node == task.other;
    bool pair_slots = (fp.hp.tasks & kHistogramPairSlots) != 0u;
    if (term_sub && derived) {
      sub_derived = true;
      parent_bin_base = (ulong(task.parent) * sp.cols + feature) * (sp.bins + 1u);
      uint bslot = pair_slots ? (node / 2u) : task.built;
      built_bin_base = (ulong(bslot) * sp.cols + feature) * (sp.bins + 1u);
    } else if (derived) {
      histogram = parent_histogram;
      slot = task.parent;
    } else {
      slot = pair_slots ? (node / 2u) : node;
    }
  }
  ulong bin_base = (ulong(slot) * sp.cols + feature) * (sp.bins + 1u);
  uint h_exp = HistU64 ? (((as_type<uint>(scale.y) >> 23) & 255u) - 127u) : 0u;
  uint unit_hi = HistU64 ? (sp.padding0 ? reinterpret_cast<device const GradCert*>(scales + sp.padding0)[sp.group].or_h_hi : (1u << (h_exp - 32u))) : 0u;
  uint u64_cb = HistU64 ? (((scr.inherit >> 8) & 0xffu) ? ((scr.inherit >> 8) & 0xffu) : sp.padding2) : 0u;
  uint node_rows = (HistU64 && !u64_cb) ? uint(as_type<ulong>(total_int.y) >> h_exp) : 0u;
  uint count_mask = HistU64 ? (u64_cb ? ((1u << u64_cb) - 1u) : ((1u << (32u - clz(max(node_rows, 1u)))) - 1u)) : 0u;
  auto hist_u64 = reinterpret_cast<device const ulong*>(histogram);
  auto parent_u64 = reinterpret_cast<device const ulong*>(parent_histogram);
  long2 miss(0);
  if (scr.inherit & kScreenCsrMissing) {
    ulong2 part(0);
    for (uint bin = lane; bin < count; bin += 32u) {
      long2 bv = sub_derived
          ? (HistU64 ? (fused_unpack_u64(parent_u64[parent_bin_base + bin], count_mask, unit_hi) -
                        fused_unpack_u64(hist_u64[built_bin_base + bin], count_mask, unit_hi))
                     : (screen_load_bin(parent_histogram, (parent_bin_base + bin) * 4ul) -
                        screen_load_bin(histogram, (built_bin_base + bin) * 4ul)))
          : (HistU64 ? fused_unpack_u64(hist_u64[bin_base + bin], count_mask, unit_hi)
                     : screen_load_bin(histogram, (bin_base + bin) * 4ul));
      part += as_type<ulong2>(bv);
    }
    miss = total_int - as_type<long2>(histogram_simd_total<false>(part));
  } else {
    miss = sub_derived
        ? (HistU64 ? (fused_unpack_u64(parent_u64[parent_bin_base + sp.bins], count_mask, unit_hi) -
                      fused_unpack_u64(hist_u64[built_bin_base + sp.bins], count_mask, unit_hi))
                   : (screen_load_bin(parent_histogram, (parent_bin_base + sp.bins) * 4ul) -
                      screen_load_bin(histogram, (built_bin_base + sp.bins) * 4ul)))
        : (HistU64 ? fused_unpack_u64(hist_u64[bin_base + sp.bins], count_mask, unit_hi)
                   : screen_load_bin(histogram, (bin_base + sp.bins) * 4ul));
  }
  bool has_missing = (miss.x != 0 || miss.y != 0);
  long2 present = total_int - miss;
  long2 carry(0);
  for (uint base = 0; base < count; base += 32) {
    uint bin = base + lane;
    bool in_range = bin < count;
    long2 v(0);
    if (in_range) {
      v = sub_derived
          ? (HistU64 ? (fused_unpack_u64(parent_u64[parent_bin_base + bin], count_mask, unit_hi) -
                        fused_unpack_u64(hist_u64[built_bin_base + bin], count_mask, unit_hi))
                     : (screen_load_bin(parent_histogram, (parent_bin_base + bin) * 4ul) -
                        screen_load_bin(histogram, (built_bin_base + bin) * 4ul)))
          : (HistU64 ? fused_unpack_u64(hist_u64[bin_base + bin], count_mask, unit_hi)
                     : screen_load_bin(histogram, (bin_base + bin) * 4ul));
    }
    long2 pfx = histogram_prefix(v, lane);
    long2 left = carry + pfx;
    carry = histogram_broadcast(left, 31);
    bool nonzero = (v.x != 0 || v.y != 0);
    if (in_range && (nonzero || bin == 0)) {
      bool run_exact = true;
      if (can_screen) {
        float lo = 0, hi = 0;
        uint cls = screen_candidate_tight(left, total_int - left, scale, parent_lo, parent_hi, sp, lo, hi);
        run_exact = (cls == kScreenUncertain) || (cls == kScreenValid && hi >= global_cut);
      }
      if (run_exact) {
        ScreenHeld held = {bin, kScreenValid, 0, left, total_int - left};
        screen_simd_score<Scorer, false>(best, order, held, initial, count, feature, scale,
                                         cuts, minima, sp, scr.inherit);
      }
    }
    if (has_missing && in_range && (nonzero || bin + 1 == count)) {
      long2 b_right = present - (left - v);
      long2 b_left = total_int - b_right;
      bool run_exact = true;
      if (can_screen) {
        float lo = 0, hi = 0;
        uint cls = screen_candidate_tight(b_left, b_right, scale, parent_lo, parent_hi, sp, lo, hi);
        run_exact = (cls == kScreenUncertain) || (cls == kScreenValid && hi >= global_cut);
      }
      if (run_exact) {
        ScreenHeld held = {bin | 0x100u, kScreenValid, 0, b_left, b_right};
        screen_simd_score<Scorer, false>(best, order, held, initial, count, feature, scale,
                                         cuts, minima, sp, scr.inherit);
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

// Stage 3: Select winning Split per node (1 SIMD group per node).
template <uint Scorer, bool Deferred>
inline void select_splits_fused_body(
    device const Split* candidates, device Split* best_out,
    device const float2* scales, device const float2* bounds,
    device const long2* node_sums, device const Split* inherited,
    device const Split* scored_splits, device const uint2* scored_meta,
    device const uint2* node_sync, device const uchar* node_fused,
    constant SplitParams& sp, constant ScreenParams& scr,
    uint node, uint lane) {
  if (node >= sp.nodes) return;
  Split result;
  if (node_fused[node]) {
    if (lane != 0) return;
    uint cur = node_sync[node].x;
    if (!cur) {
      long2 total_int = node_sums[node];
      float2 scale = scales[sp.group];
      float2 node_bounds = bounds[node];
      float3 stats;
      if (scr.inherit & 1u) {
        stats = screen_inherited_parent<Scorer>(total_int, scale, inherited + node / 2, node & 1);
      } else {
        stats = screen_parent_stats<Scorer>(total_int, scale, sp, node_bounds);
      }
      result = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, stats.x, stats.x, stats.y, stats.z};
      result.parent_weight = stats.x;
      best_out[node] = result;
      return;
    }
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
          best_gain = g;
          best_tie = m.x;
          best_idx = idx;
        }
        next = m.y;
      }
    }
    result = scored_splits[best_idx];
    if (!Deferred && result.feature >= 0) {
      result.applied_parent_hessian = split_parent_cover(result, scales[sp.group].y);
    }
    best_out[node] = result;
    return;
  }
  ulong base = ulong(node) * sp.cols;
  float gain = -INFINITY;
  uint feature = 0xffffffffu;
  for (uint f = lane; f < sp.cols; f += 32) {
    float other = candidates[base + f].gain;
    if (other > gain || (other == gain && f < feature)) { gain = other; feature = f; }
  }
  float maximum = simd_max(gain);
  feature = simd_min(gain == maximum ? feature : 0xffffffffu);
  if (lane != 0) return;
  result = candidates[base + feature];
  if (!Deferred && result.feature >= 0) {
    result.applied_parent_hessian = split_parent_cover(result, scales[sp.group].y);
  }
  best_out[node] = result;
}

#define FUSED_HIST_SCREEN_ARGS \
    device const uint* packed_words [[buffer(0)]], device const uint* row_ids [[buffer(1)]], \
    device const long2* gradients [[buffer(2)]], device const float2* scales [[buffer(3)]], \
    device const FusedHistTask* fused_tasks [[buffer(4)]], device uint* histogram [[buffer(5)]], \
    device uint* parent_histogram [[buffer(6)]], device const uint* counts [[buffer(7)]], \
    device const uchar* allowed [[buffer(8)]], device const long2* node_sums [[buffer(9)]], \
    device atomic_uint* node_cut [[buffer(10)]], device atomic_uint* fused_state [[buffer(11)]], \
    device ScreenSurvivor* survivors [[buffer(12)]], device ScreenExactPair* exact_pairs [[buffer(13)]], \
    constant SplitParams& sp [[buffer(14)]], device const uchar* parent_nz_mask [[buffer(15)]], \
    device const uchar* parent_nz_valid [[buffer(16)]], device uchar* child_nz_mask [[buffer(17)]], \
    device const uint* node_counts [[buffer(18)]], device const uint* codes [[buffer(19)]], \
    constant FusedHistEvalParams& fp [[buffer(20)]], \
    uint block [[threadgroup_position_in_grid]], uint blocks [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]

#define FUSED_HIST_SCREEN_KERNEL(name, terminal, unit, skip_first, missing, words) \
  kernel void name(FUSED_HIST_SCREEN_ARGS) { \
    threadgroup atomic_uint local[words]; \
    histogram_and_screen_w4_body<terminal, unit, skip_first, missing, words>( \
        packed_words, row_ids, gradients, scales, fused_tasks, histogram, parent_histogram, \
        counts, allowed, node_sums, node_cut, fused_state, \
        survivors, exact_pairs, sp, parent_nz_mask, parent_nz_valid, child_nz_mask, \
        node_counts, codes, fp, block, blocks, tid, local); \
  }

FUSED_HIST_SCREEN_KERNEL(histogram_and_screen_w4_packed_skip_z, false, false, true, false, 4 * 1024)
FUSED_HIST_SCREEN_KERNEL(histogram_and_screen_w4_packed_skip_z_term, true, false, true, false, 4 * 1024)
FUSED_HIST_SCREEN_KERNEL(histogram_and_screen_w4_packed_unit, false, true, false, false, 4 * 1024)
FUSED_HIST_SCREEN_KERNEL(histogram_and_screen_w4_packed_unit_term, true, true, false, false, 4 * 1024)
FUSED_HIST_SCREEN_KERNEL(histogram_and_screen_w4_packed_mask_unit, false, true, false, true, 4 * 1024)
FUSED_HIST_SCREEN_KERNEL(histogram_and_screen_w4_packed_mask_unit_term, true, true, false, true, 4 * 1024)
FUSED_HIST_SCREEN_KERNEL(histogram_and_screen_w4_packed, false, false, false, false, 4 * 1024)
FUSED_HIST_SCREEN_KERNEL(histogram_and_screen_w4_packed_term, true, false, false, false, 4 * 1024)

// Phase-3 VGPR-clean Lean Fused Terminal Hist+Screen kernels (zero built DRAM traffic).
kernel void histogram_and_screen_w8_packed_unit_term(FUSED_HIST_SCREEN_ARGS,
                                                     uint threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  histogram_and_screen_w8_unit_term_body<false>(
      packed_words, row_ids, gradients, scales, fused_tasks, histogram, parent_histogram,
      counts, allowed, node_sums, node_cut, fused_state, survivors, exact_pairs, sp,
      node_counts, fp, block, blocks, tid, threads, local);
}
kernel void histogram_and_screen_w8_packed_unit_term_u64(FUSED_HIST_SCREEN_ARGS,
                                                         uint threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  histogram_and_screen_w8_unit_term_body<true>(
      packed_words, row_ids, gradients, scales, fused_tasks, histogram, parent_histogram,
      counts, allowed, node_sums, node_cut, fused_state, survivors, exact_pairs, sp,
      node_counts, fp, block, blocks, tid, threads, local);
}
kernel void histogram_and_screen_w4_packed_mask_unit_term_clean(FUSED_HIST_SCREEN_ARGS) {
  threadgroup atomic_uint local[2 * 1024];
  threadgroup atomic_uint tg_miss[8];
  histogram_and_screen_w4_mask_unit_term_body<false>(
      packed_words, row_ids, gradients, scales, fused_tasks, histogram, parent_histogram,
      counts, allowed, node_sums, node_cut, fused_state, survivors, exact_pairs, sp,
      node_counts, fp, block, blocks, tid, local, tg_miss);
}
kernel void histogram_and_screen_w4_packed_mask_unit_term_u64(FUSED_HIST_SCREEN_ARGS) {
  threadgroup atomic_uint local[2 * 1024];
  threadgroup atomic_uint tg_miss[8];
  histogram_and_screen_w4_mask_unit_term_body<true>(
      packed_words, row_ids, gradients, scales, fused_tasks, histogram, parent_histogram,
      counts, allowed, node_sums, node_cut, fused_state, survivors, exact_pairs, sp,
      node_counts, fp, block, blocks, tid, local, tg_miss);
}

#define SCORE_SURV_ARGS \
    device const ScreenSurvivor* survivors [[buffer(0)]], device atomic_uint* fused_state [[buffer(1)]], \
    device const float2* scales [[buffer(2)]], device const float* cuts [[buffer(3)]], \
    device const float* minima [[buffer(4)]], device const int* monotone [[buffer(5)]], \
    device const float2* bounds [[buffer(6)]], device const long2* node_sums [[buffer(7)]], \
    device atomic_uint* node_cut [[buffer(8)]], device const Split* inherited [[buffer(9)]], \
    device Split* scored_splits [[buffer(10)]], device uint2* scored_meta [[buffer(11)]], \
    device atomic_uint* node_sync [[buffer(12)]], constant SplitParams& sp [[buffer(13)]], \
    constant FusedHistEvalParams& fp [[buffer(14)]], uint gid [[thread_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]]

kernel void score_screened_survivors_stats(SCORE_SURV_ARGS) {
  score_screened_survivors_body<1>(survivors, fused_state, scales, cuts, minima, monotone, bounds,
      node_sums, node_cut, inherited, scored_splits, scored_meta, node_sync, sp, fp, gid, lane);
}
kernel void score_screened_survivors_score(SCORE_SURV_ARGS) {
  score_screened_survivors_body<2>(survivors, fused_state, scales, cuts, minima, monotone, bounds,
      node_sums, node_cut, inherited, scored_splits, scored_meta, node_sync, sp, fp, gid, lane);
}

#define EXACT_PAIRS_ARGS \
    device const uint* histogram [[buffer(0)]], device const float2* scales [[buffer(1)]], \
    device const float* cuts [[buffer(2)]], device const uint* counts [[buffer(3)]], \
    device const float* minima [[buffer(4)]], device const int* monotone [[buffer(5)]], \
    device const float2* bounds [[buffer(6)]], device const long2* node_sums [[buffer(7)]], \
    device atomic_uint* node_cut [[buffer(8)]], device const Split* inherited [[buffer(9)]], \
    device const ScreenExactPair* exact_pairs [[buffer(10)]], device atomic_uint* fused_state [[buffer(11)]], \
    device Split* scored_splits [[buffer(12)]], device uint2* scored_meta [[buffer(13)]], \
    device atomic_uint* node_sync [[buffer(14)]], constant SplitParams& sp [[buffer(15)]], \
    device const uint* parent_histogram [[buffer(16)]], device const HistSubtract* subtraction [[buffer(17)]], \
    constant FusedHistEvalParams& fp [[buffer(18)]], \
    uint block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]

kernel void evaluate_exact_pairs_stats(EXACT_PAIRS_ARGS) {
  if (lane >= 32) return;
  evaluate_exact_pairs_body<1>(histogram, scales, cuts, counts, minima, monotone, bounds, node_sums,
      node_cut, inherited, exact_pairs, fused_state, scored_splits, scored_meta, node_sync, sp,
      parent_histogram, subtraction, fp, block, lane);
}
kernel void evaluate_exact_pairs_score(EXACT_PAIRS_ARGS) {
  if (lane >= 32) return;
  evaluate_exact_pairs_body<2, false>(histogram, scales, cuts, counts, minima, monotone, bounds, node_sums,
      node_cut, inherited, exact_pairs, fused_state, scored_splits, scored_meta, node_sync, sp,
      parent_histogram, subtraction, fp, block, lane);
}
kernel void evaluate_exact_pairs_stats_u64(EXACT_PAIRS_ARGS) {
  if (lane >= 32) return;
  evaluate_exact_pairs_body<1, true>(histogram, scales, cuts, counts, minima, monotone, bounds, node_sums,
      node_cut, inherited, exact_pairs, fused_state, scored_splits, scored_meta, node_sync, sp,
      parent_histogram, subtraction, fp, block, lane);
}
kernel void evaluate_exact_pairs_score_u64(EXACT_PAIRS_ARGS) {
  if (lane >= 32) return;
  evaluate_exact_pairs_body<2, true>(histogram, scales, cuts, counts, minima, monotone, bounds, node_sums,
      node_cut, inherited, exact_pairs, fused_state, scored_splits, scored_meta, node_sync, sp,
      parent_histogram, subtraction, fp, block, lane);
}

#define SELECT_FUSED_ARGS \
    device const Split* candidates [[buffer(0)]], device Split* best_out [[buffer(1)]], \
    device const float2* scales [[buffer(2)]], device const float2* bounds [[buffer(3)]], \
    device const long2* node_sums [[buffer(4)]], device const Split* inherited [[buffer(5)]], \
    device const Split* scored_splits [[buffer(6)]], device const uint2* scored_meta [[buffer(7)]], \
    device const uint2* node_sync [[buffer(8)]], device const uchar* node_fused [[buffer(9)]], \
    constant SplitParams& sp [[buffer(10)]], constant ScreenParams& scr [[buffer(11)]], \
    uint node [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]

kernel void select_splits_fused_stats(SELECT_FUSED_ARGS) {
  if (lane >= 32) return;
  select_splits_fused_body<1, false>(candidates, best_out, scales, bounds, node_sums, inherited,
      scored_splits, scored_meta, node_sync, node_fused, sp, scr, node, lane);
}
kernel void select_splits_fused_stats_deferred(SELECT_FUSED_ARGS) {
  if (lane >= 32) return;
  select_splits_fused_body<1, true>(candidates, best_out, scales, bounds, node_sums, inherited,
      scored_splits, scored_meta, node_sync, node_fused, sp, scr, node, lane);
}
kernel void select_splits_fused_score(SELECT_FUSED_ARGS) {
  if (lane >= 32) return;
  select_splits_fused_body<2, false>(candidates, best_out, scales, bounds, node_sums, inherited,
      scored_splits, scored_meta, node_sync, node_fused, sp, scr, node, lane);
}
kernel void select_splits_fused_score_deferred(SELECT_FUSED_ARGS) {
  if (lane >= 32) return;
  select_splits_fused_body<2, true>(candidates, best_out, scales, bounds, node_sums, inherited,
      scored_splits, scored_meta, node_sync, node_fused, sp, scr, node, lane);
}

#undef SELECT_FUSED_ARGS
#undef EXACT_PAIRS_ARGS
#undef SCORE_SURV_ARGS
#undef FUSED_HIST_SCREEN_KERNEL
#undef FUSED_HIST_SCREEN_ARGS

// ===========================================================================
// Phase-4 Single-Pass Direct Fused Hist + Certified FP32 Screen + Inline B64
//
// Eliminates `survivors[]` DRAM writes, `score_screened_survivors_*`, and
// `evaluate_exact_pairs_*` completely!
//
// Phase 1 (256 threads): builds the smaller ("built") child histogram in TG SRAM
//   (16 KiB w8, 8 KiB w4_mask, 16 KiB w4_packed). Supports sequential ordered_grad
//   via both dedicated zero-branch `_ord` entry points and `kHistogramOrderedGradBit`.
// Phase 2 (8 warps, zero barriers):
//   - Runs 1-cycle hardware FP32 `simd_prefix_inclusive_sum` with mathematically
//     certified IEEE-754 interval bounds (sound under both RTE and RTZ) +
//     division-free multiply-reject (`t_safe`).
//   - On `_sub` (non-terminal), writes `built` and `derived` histograms to DRAM
//     in the same pass (16B `uint4` or 8B `ulong`). On `_term`, ZERO built DRAM
//     write/read!
//   - 98.5% of (node, feature) warps exit immediately after 4B `cand_gains` write.
//   - Rare <1.5% surviving warps reconstruct exact int64/u64 prefix sums directly
//     from TG SRAM + L1-hot parent_histogram and run inline `fused_eval_paired_score`
//     (1-pass binary64) writing winning `Split` + 4B `cand_gains` directly to
//     `candidates[]` / `cand_gains[]` (consumed directly by
//     `tree_driver_select_apply_{prepare,emit}_block`).
// ===========================================================================

inline float fused_eval_native_sgn(long value, float inv_scale) {
  ulong bits = as_type<ulong>(value);
  bool neg = value < 0;
  ulong mag = neg ? (0ul - bits) : bits;
  float unscaled = fma(float(uint(mag >> 32)), 0x1p32f, float(uint(mag)));
  float res = unscaled * inv_scale;
  return neg ? -res : res;
}

// Certified FP32 division-free fast-reject predicate (`t_safe`).
// Returns true iff the candidate is CERTIFIED invalid OR strictly < cutoff.
// Returns false on any non-rejected / uncertain / NaN / out-of-range bin -> exact path.
// Zero divisions, zero `noinline` calls, zero `lo`/`hi` outputs on the 99% hot loop!
inline bool fused_eval_fp32_rejects(
    float left_g, float right_g, float left_h, float right_h,
    float err_gl, float err_gr, float err_h,
    float min_w, float lambda, float t_safe) {
  float hl_hi = left_h + err_h;
  float hr_hi = right_h + err_h;
  if (hl_hi <= 0.0f || hr_hi <= 0.0f || hl_hi < min_w || hr_hi < min_w) return true;
  float hl_lo = fmax(0.0f, left_h - err_h);
  float hr_lo = fmax(0.0f, right_h - err_h);
  float dx_lo = (hl_lo + lambda) * (1.0f - 0x1p-21f);
  float dy_lo = (hr_lo + lambda) * (1.0f - 0x1p-21f);
  float gl_hi = fabs(left_g) + err_gl;
  float gr_hi = fabs(right_g) + err_gr;
  if (!(dx_lo >= 0x1p-20f && dy_lo >= 0x1p-20f &&
        dx_lo <= 0x1p20f && dy_lo <= 0x1p20f &&
        gl_hi <= 0x1p20f && gr_hi <= 0x1p20f)) {
    return false;
  }
  float num_hi = fma(gl_hi * gl_hi, dy_lo, (gr_hi * gr_hi) * dx_lo);
  return num_hi < t_safe * (dx_lo * dy_lo);
}

__attribute__((noinline))
static void fused_eval_store_default_leaf(
    device Split* candidates, device float* cand_gains, ulong cand_idx,
    long2 total_int, float2 scale, float2 node_bounds,
    device const Split* inherited, uint node,
    constant SplitParams& sp, constant ScreenParams& scr) {
  float3 stats = (scr.inherit & 1u) ?
      screen_inherited_parent<2>(total_int, scale, inherited + node / 2u, node & 1u) :
      screen_parent_stats<2>(total_int, scale, sp, node_bounds);
  Split result = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, stats.x, stats.x, stats.y, stats.z};
  result.parent_weight = stats.x;
  screen_store_split(candidates, cand_gains, cand_idx, result, scr.inherit);
}

// Identical to screen_paired_score<Dense> plus node_cut tightening on the winning lane.
template <bool Dense>
inline void fused_eval_paired_score(
    device Split* output, device float* cand_gains, ulong index,
    uint entry, long2 left, long2 total,
    float2 scale, float3 stats, uint count, uint feature,
    device const float* cuts, device const float* minima,
    device atomic_uint* cell, bool node_cut_enabled,
    constant SplitParams& p, uint candidates, uint lane, uint inherit) {
  bool active = lane < 2u * candidates, parent = lane == 31u;
  long2 right = total - left;
  auto sums = scalar_histogram_sum_fast(parent ? total : (lane & 1u) ? right : left, scale);
  bool valid = (active || parent) && scalar_valid_hessian(sums.y, parent ? 0.0f : p.min_child_weight);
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
  uint bin = entry & 255u;
  bool reverse = !Dense && (entry >> 8);
  uint order = reverse ? count + (count - 1u - bin) : bin;
  float maximum = simd_max(gain);
  uint first = simd_min(gain == maximum ? order : 0xffffffffu);
  if (maximum == -INFINITY ? lane == 0 : gain == maximum && order == first) {
    Split best = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, stats.x, stats.x, stats.y, stats.z};
    best.parent_weight = stats.x;
    if (gain > -INFINITY) {
      best.gain = gain;
      best.threshold = reverse ? (bin ? cuts[ulong(feature) * p.bins + bin - 1] : minima[feature])
                               : cuts[ulong(feature) * p.bins + bin];
      if (inherit & kScreenBinCut)
        best.reserved = screen_encode_bin_cut(bin, reverse, count, feature, best.threshold, cuts, p);
      best.feature = feature;
      best.default_left = uint(reverse);
      best.left_h = own.y;
      best.right_h = sibling.y;
      best.left_weight = own.x;
      best.right_weight = sibling.x;
      best.left_sum = IntPair{left.x, left.y};
      best.right_sum = IntPair{right.x, right.y};
      if (node_cut_enabled) {
        uint gkey = fp32_order_key(screen_safe_cutoff(gain));
        uint cur = atomic_load_explicit(cell, memory_order_relaxed);
        if (gkey > cur) atomic_fetch_max_explicit(cell, gkey, memory_order_relaxed);
      }
    }
    screen_store_split(output, cand_gains, index, best, inherit);
  }
}

inline long2 fused_eval_unpack_u64(ulong w, uint node_mask, ulong unit_h) {
  uint c = uint(w) & node_mask;
  return long2(as_type<long>(w - ulong(c)), as_type<long>(ulong(c) * unit_h));
}

template <bool Unit, bool ParentU64>
inline long2 fused_eval_load_bin(
    threadgroup const uint* local_u, device const uint* parent_histogram,
    uint f, uint bin, uint local_stride, ulong parent_bin_base, bool is_derived,
    uint abs_mode, uint count_mask, uint count_shift, uint unit_hi, ulong unit_h,
    uint node_mask, thread ulong& out_u64) {
  uint lidx = f * 256u + bin;
  if (Unit && ParentU64) {
    ulong bv_u64 = as_type<ulong>(uint2(local_u[lidx], local_u[local_stride + lidx]));
    auto parent_u64 = reinterpret_cast<device const ulong*>(parent_histogram);
    ulong v_u64 = is_derived ? (parent_u64[parent_bin_base + bin] - bv_u64) : bv_u64;
    out_u64 = v_u64;
    return fused_eval_unpack_u64(v_u64, node_mask, unit_h);
  }
  out_u64 = 0ul;
  if (Unit) {
    uint lo = local_u[lidx], hi = local_u[local_stride + lidx];
    uint bcnt = lo & count_mask;
    long bg = as_type<long>(uint2(lo & ~count_mask, hi));
    if (count_shift) bg >>= count_shift;
    long2 bv = as_type<long2>(uint4(as_type<uint2>(bg), 0u, bcnt * unit_hi));
    return is_derived ? (screen_load_bin(parent_histogram, (parent_bin_base + bin) * 4ul) - bv) : bv;
  }
  long2 bv = fused_load_local_bin<false, false, false>(
      local_u, f, bin, 256u, abs_mode, false, false, count_mask, count_shift, unit_hi, 0);
  return is_derived ? (screen_load_bin(parent_histogram, (parent_bin_base + bin) * 4ul) - bv) : bv;
}

// Cold noinline constrained exact scorer (monotone != 0, reg_alpha != 0, max_delta_step != 0,
// or finite node_bounds). Keeps constrained binary64 logic completely off the hot path.
template <bool Unit, bool Missing, bool ParentU64>
__attribute__((noinline))
static void fused_eval_constrained_exact(
    threadgroup const uint* local_u, device const uint* parent_histogram,
    device const float* cuts, device const float* minima,
    device const Split* inherited, device Split* candidates, device float* cand_gains,
    uint f, uint feature, uint count, uint node, bool is_derived,
    uint local_stride, ulong parent_bin_base, ulong cand_idx,
    long2 total_int, long2 assumed_present, bool has_missing,
    float2 scale, float2 node_bounds, int mono,
    uint abs_mode, uint count_mask, uint count_shift, uint unit_hi, ulong unit_h,
    uint node_mask, constant SplitParams& sp, constant ScreenParams& scr, uint lane) {
  float3 node_stats = (scr.inherit & 1u) ?
      screen_inherited_parent<2>(total_int, scale, inherited + node / 2u, node & 1u) :
      screen_parent_stats<2>(total_int, scale, sp, node_bounds);
  ulong2 parent_sum = scalar_histogram_sum(total_int, scale);
  ulong parent_gain_bits = hist_parent_gain(parent_sum, node_stats.x, node_bounds, sp);
  float w = node_stats.x;
  Split initial = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, node_stats.y, node_stats.z};
  initial.parent_weight = w;
  Split best = initial;
  uint order = 0xffffffffu;
  long2 carry(0);
  for (uint base = 0; base < count; base += 32u) {
    uint bin = base + lane;
    bool in_range = bin < count;
    long2 v(0);
    if (in_range) {
      ulong dummy_u64 = 0ul;
      v = fused_eval_load_bin<Unit, ParentU64>(
          local_u, parent_histogram, f, bin, local_stride, parent_bin_base, is_derived,
          abs_mode, count_mask, count_shift, unit_hi, unit_h, node_mask, dummy_u64);
    }
    long2 left = carry + histogram_prefix(v, lane);
    carry = histogram_broadcast(left, 31u);
    bool nonzero = (v.x != 0 || v.y != 0);
    if (in_range && (nonzero || bin == 0u)) {
      float threshold = cuts[ulong(feature) * sp.bins + bin];
      Split cand = initial;
      consider_split_gain<false>(cand, left, total_int - left, scale, threshold, 0u,
                                 feature, mono, node_bounds, parent_gain_bits, sp);
      if (cand.gain > best.gain || (cand.gain == best.gain && cand.gain > -INFINITY && bin < order)) {
        if ((scr.inherit & kScreenBinCut) && cand.feature >= 0)
          cand.reserved = screen_encode_bin_cut(bin, false, count, feature, threshold, cuts, sp);
        best = cand;
        order = bin;
      }
    }
    if (Missing && has_missing && in_range && (nonzero || bin + 1u == count)) {
      long2 b_right = assumed_present - (left - v);
      long2 b_left = total_int - b_right;
      float threshold = bin == 0u ? minima[feature] : cuts[ulong(feature) * sp.bins + bin - 1u];
      uint cand_ord = count + (count - 1u - bin);
      Split cand = initial;
      consider_split_gain<false>(cand, b_left, b_right, scale, threshold, 1u,
                                 feature, mono, node_bounds, parent_gain_bits, sp);
      if (cand.gain > best.gain || (cand.gain == best.gain && cand.gain > -INFINITY && cand_ord < order)) {
        if ((scr.inherit & kScreenBinCut) && cand.feature >= 0)
          cand.reserved = screen_encode_bin_cut(bin, true, count, feature, threshold, cuts, sp);
        best = cand;
        order = cand_ord;
      }
    }
  }
  float maximum = simd_max(best.gain);
  uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
  uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
  if (lane == winner) screen_store_split(candidates, cand_gains, cand_idx, best, scr.inherit);
}

// Rare (<1.5% + initial cold-cut) exact int64/u64 prefix reconstruction + Delta filter
// + inline paired B64 scoring. Out-of-line (`noinline`) with minimal stack (1 Split struct,
// 1 `screen_simd_score` site) so the 98.5% FP32 fast path stays at peak occupancy.
template <bool Unit, bool Missing, bool ParentU64>
__attribute__((noinline))
static void fused_eval_exact_rare(
    threadgroup const uint* local_u, device const uint* parent_histogram,
    device const float* cuts, device const float* minima,
    device const Split* inherited, device Split* candidates, device float* cand_gains,
    uint f, uint feature, uint count, uint node, bool is_derived,
    uint local_stride, ulong parent_bin_base, ulong cand_idx,
    long2 total_int, long2 assumed_present, bool has_missing,
    float2 scale, ScreenFastScale fs, GradCert cert, float2 node_bounds,
    float parent_lo, float parent_hi, bool screen, float init_cutoff,
    device atomic_uint* cell, bool node_cut_enabled,
    uint abs_mode, uint count_mask, uint count_shift, uint unit_hi, ulong unit_h,
    uint node_mask, constant SplitParams& sp, constant ScreenParams& scr, uint lane) {
  auto parent_u64 = reinterpret_cast<device const ulong*>(parent_histogram);
  uint observed_key = 0u;
  float cutoff = init_cutoff;
  if (node_cut_enabled) {
    if (lane == 0u) observed_key = atomic_load_explicit(cell, memory_order_relaxed);
    observed_key = simd_broadcast(observed_key, 0);
    if (observed_key) cutoff = max(cutoff, screen_safe_cutoff(screen_decode_key(observed_key)));
  }
  uint ex_entry = 0u;
  float ex_hi = -INFINITY;
  long2 ex_left(0);
  uint ex_n = 0u;
  bool ex_overflow = false;
  float best_lower = -INFINITY;
  float max_ex_hi = -INFINITY;
  float ex_t_safe = screen ? screen_reject_threshold(parent_lo, cutoff) : 0.0f;

  bool short_prefix = Unit && !ParentU64 && !((cert.or_g_lo & 31u) | cert.or_h_lo);
  ulong carry_u64 = 0ul;
  long2 carry_i64(0);
  for (uint base = 0; base < count; base += 32u) {
    uint bin = base + lane;
    bool in_range = bin < count;
    bool nonzero = false;
    long2 v(0), left(0), left_excl(0);
    if (Unit && ParentU64) {
      ulong v_u64 = 0ul;
      if (in_range) {
        uint lidx = f * 256u + bin;
        ulong bv_u64 = as_type<ulong>(uint2(local_u[lidx], local_u[local_stride + lidx]));
        v_u64 = is_derived ? (parent_u64[parent_bin_base + bin] - bv_u64) : bv_u64;
      }
      nonzero = (v_u64 != 0ul);
      uint nz_mask = uint(simd_vote::vote_t(simd_ballot(nonzero)));
      if (!nz_mask && base > 0u && (!Missing || !has_missing || base + 32u < count)) continue;
      ulong left_u64 = carry_u64 + fused_u64_prefix(v_u64);
      carry_u64 = fused_u64_broadcast(left_u64, 31u);
      left = fused_eval_unpack_u64(left_u64, node_mask, unit_h);
      if (Missing && has_missing) left_excl = fused_eval_unpack_u64(left_u64 - v_u64, node_mask, unit_h);
    } else {
      if (in_range) {
        ulong dummy_u64 = 0ul;
        v = fused_eval_load_bin<Unit, false>(
            local_u, parent_histogram, f, bin, local_stride, parent_bin_base, is_derived,
            abs_mode, count_mask, count_shift, unit_hi, unit_h, node_mask, dummy_u64);
      }
      nonzero = (v.x != 0 || v.y != 0);
      uint nz_mask = uint(simd_vote::vote_t(simd_ballot(nonzero)));
      if (!nz_mask && base > 0u && (!Missing || !has_missing || base + 32u < count)) continue;
      long2 pfx = short_prefix ? fused_unit_prefix(v) : histogram_prefix(v, lane);
      left = carry_i64 + pfx;
      carry_i64 = histogram_broadcast(left, 31u);
      if (Missing && has_missing) left_excl = left - v;
    }

    bool forward = in_range && (nonzero || bin == 0u);
    uint f_class = kScreenInvalid;
    float f_hi = 0.0f, lane_lo = -INFINITY;
    if (forward) {
      float lo = 0.0f, hi = 0.0f;
      f_class = screen ? screen_candidate_fast<true>(left, total_int - left, scale, fs,
                                                     parent_lo, parent_hi, sp, lo, hi, ex_t_safe)
                       : kScreenUncertain;
      if (f_class == kScreenValid) { f_hi = hi; lane_lo = lo; max_ex_hi = fmax(max_ex_hi, hi); }
      else if (f_class == kScreenUncertain) max_ex_hi = INFINITY;
    }
    uint b_class = kScreenInvalid;
    float b_hi = 0.0f;
    long2 b_right(0);
    if (Missing && has_missing) {
      bool backward = in_range && (nonzero || bin + 1u == count);
      if (backward) {
        float lo = 0.0f, hi = 0.0f;
        b_right = assumed_present - left_excl;
        b_class = screen ? screen_candidate_fast<true>(total_int - b_right, b_right, scale, fs,
                                                       parent_lo, parent_hi, sp, lo, hi, ex_t_safe)
                         : kScreenUncertain;
        if (b_class == kScreenValid) { b_hi = hi; lane_lo = max(lane_lo, lo); max_ex_hi = fmax(max_ex_hi, hi); }
        else if (b_class == kScreenUncertain) max_ex_hi = INFINITY;
      }
    }
    float chunk_lo = simd_max(lane_lo);
    if (chunk_lo > best_lower) {
      best_lower = chunk_lo;
      if (best_lower > -INFINITY) {
        float sc = screen_safe_cutoff(best_lower);
        if (sc > cutoff) {
          cutoff = sc;
          if (screen) ex_t_safe = screen_reject_threshold(parent_lo, cutoff);
          if (node_cut_enabled && lane == 0u) {
            uint k = fp32_order_key(sc);
            if (k > observed_key) observed_key = max(k, atomic_fetch_max_explicit(cell, k, memory_order_relaxed));
          }
        }
      }
    }

    if (!ex_overflow) {
      bool f_surv = (f_class == kScreenUncertain) || (f_class == kScreenValid && f_hi >= cutoff);
      uint f_mask = uint(simd_vote::vote_t(simd_ballot(f_surv)));
      fused_stage_chunk(f_mask, bin, f_class, f_hi, left, cutoff, lane,
                        ex_entry, ex_hi, ex_left, ex_n, ex_overflow);
      if (!ex_overflow && Missing && has_missing) {
        bool b_surv = (b_class == kScreenUncertain) || (b_class == kScreenValid && b_hi >= cutoff);
        uint b_mask = uint(simd_vote::vote_t(simd_ballot(b_surv)));
        fused_stage_chunk(b_mask, bin | 0x100u, b_class, b_hi, total_int - b_right, cutoff, lane,
                          ex_entry, ex_hi, ex_left, ex_n, ex_overflow);
      }
    }
  }

  float final_cutoff = fused_publish_cutoff_only(cutoff, best_lower, node_cut_enabled,
                                                 observed_key, cell, lane);

  if (ex_overflow && simd_max(max_ex_hi) < final_cutoff) {
    if (lane == 0u) {
      if (final_cutoff > -INFINITY)
        screen_store_losing(candidates, cand_gains, cand_idx, scr.inherit);
      else
        fused_eval_store_default_leaf(candidates, cand_gains, cand_idx, total_int,
                                      scale, node_bounds, inherited, node, sp, scr);
    }
    return;
  }

  if (!ex_overflow) {
    bool keep = (lane < ex_n) && (ex_hi >= final_cutoff);
    uint n_keep = simd_sum(uint(keep));
    if (n_keep && screen) {
      keep = screen_delta_filter_warp(keep, ex_left, total_int, fs, parent_lo, parent_hi, sp,
                                      node_cut_enabled, cell, lane, ex_hi, final_cutoff);
      n_keep = simd_sum(uint(keep));
    }
    if (!n_keep) {
      if (lane == 0u) {
        if (final_cutoff > -INFINITY)
          screen_store_losing(candidates, cand_gains, cand_idx, scr.inherit);
        else
          fused_eval_store_default_leaf(candidates, cand_gains, cand_idx, total_int,
                                        scale, node_bounds, inherited, node, sp, scr);
      }
      return;
    }
    float3 node_stats = (scr.inherit & 1u) ?
        screen_inherited_parent<2>(total_int, scale, inherited + node / 2u, node & 1u) :
        screen_parent_stats<2>(total_int, scale, sp, node_bounds);
    if (n_keep <= 15u) {
      uint mask = uint(simd_vote::vote_t(simd_ballot(keep)));
      uint src = screen_select_nth_bit(mask, min(lane / 2u, n_keep - 1u));
      uint entry = simd_shuffle(ex_entry, ushort(src));
      long2 sum = screen_shuffle_long2(ex_left, src);
      fused_eval_paired_score<!Missing>(candidates, cand_gains, cand_idx, entry, sum, total_int,
                                        scale, node_stats, count, feature, cuts, minima,
                                        cell, node_cut_enabled, sp, n_keep, lane, scr.inherit);
      return;
    }
  }

  // Ultra-rare (>15 or >32 survivors): single Split struct + single screen_simd_score site!
  float3 node_stats = (scr.inherit & 1u) ?
      screen_inherited_parent<2>(total_int, scale, inherited + node / 2u, node & 1u) :
      screen_parent_stats<2>(total_int, scale, sp, node_bounds);
  float w = node_stats.x;
  Split initial = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, node_stats.y, node_stats.z};
  initial.parent_weight = w;
  Split best = initial;
  uint order = 0xffffffffu;
  if (!ex_overflow) {
    if (lane < ex_n && ex_hi >= final_cutoff) {
      ScreenHeld held = {ex_entry, kScreenValid, ex_hi, ex_left, total_int - ex_left};
      screen_simd_score<2, !Missing>(best, order, held, initial, count, feature, scale,
                                     cuts, minima, sp, scr.inherit);
    }
  } else {
    ex_t_safe = screen ? screen_reject_threshold(parent_lo, final_cutoff) : 0.0f;
    carry_u64 = 0ul;
    carry_i64 = long2(0);
    for (uint base = 0; base < count; base += 32u) {
      uint bin = base + lane;
      bool in_range = bin < count;
      long2 v(0), left(0), left_excl(0);
      bool nonzero = false;
      if (Unit && ParentU64) {
        ulong v_u64 = 0ul;
        if (in_range) {
          uint lidx = f * 256u + bin;
          ulong bv_u64 = as_type<ulong>(uint2(local_u[lidx], local_u[local_stride + lidx]));
          v_u64 = is_derived ? (parent_u64[parent_bin_base + bin] - bv_u64) : bv_u64;
        }
        nonzero = (v_u64 != 0ul);
        ulong left_u64 = carry_u64 + fused_u64_prefix(v_u64);
        carry_u64 = fused_u64_broadcast(left_u64, 31u);
        left = fused_eval_unpack_u64(left_u64, node_mask, unit_h);
        if (Missing && has_missing) left_excl = fused_eval_unpack_u64(left_u64 - v_u64, node_mask, unit_h);
      } else {
        if (in_range) {
          ulong dummy_u64 = 0ul;
          v = fused_eval_load_bin<Unit, false>(
              local_u, parent_histogram, f, bin, local_stride, parent_bin_base, is_derived,
              abs_mode, count_mask, count_shift, unit_hi, unit_h, node_mask, dummy_u64);
        }
        nonzero = (v.x != 0 || v.y != 0);
        left = carry_i64 + (short_prefix ? fused_unit_prefix(v) : histogram_prefix(v, lane));
        carry_i64 = histogram_broadcast(left, 31u);
        if (Missing && has_missing) left_excl = left - v;
      }
      uint dirs = (Missing && has_missing) ? 2u : 1u;
      for (uint d = 0; d < dirs; ++d) {
        bool valid_dir = d == 0u ? (in_range && (nonzero || bin == 0u))
                                 : (in_range && (nonzero || bin + 1u == count));
        if (!valid_dir) continue;
        long2 rl = d == 0u ? left : (total_int - (assumed_present - left_excl));
        long2 rr = d == 0u ? (total_int - left) : (assumed_present - left_excl);
        float lo = 0.0f, hi = 0.0f;
        uint cls = screen ? screen_candidate_fast<true>(rl, rr, scale, fs, parent_lo, parent_hi, sp, lo, hi, ex_t_safe)
                          : kScreenUncertain;
        if (cls == kScreenUncertain || (cls == kScreenValid && hi >= final_cutoff)) {
          ScreenHeld held = {d ? (bin | 0x100u) : bin, kScreenValid, 0, rl, rr};
          screen_simd_score<2, !Missing>(best, order, held, initial, count, feature, scale,
                                         cuts, minima, sp, scr.inherit);
        }
      }
    }
  }
  float maximum = simd_max(best.gain);
  uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
  uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
  if (lane == winner) {
    if (maximum == -INFINITY && final_cutoff > -INFINITY) {
      screen_store_losing(candidates, cand_gains, cand_idx, scr.inherit);
    } else {
      screen_store_split(candidates, cand_gains, cand_idx, best, scr.inherit);
      if (node_cut_enabled && best.gain > -INFINITY) {
        uint gkey = fp32_order_key(screen_safe_cutoff(best.gain));
        uint cur = atomic_load_explicit(cell, memory_order_relaxed);
        if (gkey > cur) atomic_fetch_max_explicit(cell, gkey, memory_order_relaxed);
      }
    }
  }
}

// Single-Pass Direct Phase-2 Engine for one (node, feature) warp (32 lanes).
// - Certified FP32 prefix scan + division-free multiply-reject handles 98.5% of
//   (node, feature) warps with ZERO int64 prefix scan, ZERO binary64 math, and
//   minimal VGPRs (single `max_surv_hi` register, zero survivor staging).
// - Rare <1.5% surviving warps call `noinline` `fused_eval_exact_rare`.
// - If `!Terminal`, materializes `built` and `derived` histograms in the same pass.
template <bool Terminal, bool Unit, bool Missing, bool ParentU64>
inline void fused_eval_phase2_sibling(
    threadgroup const uint* local_u,
    device uint* histogram, device const uint* parent_histogram,
    device const float* cuts, device const float* minima,
    device const int* monotone, device const float2* bounds,
    device const long2* node_sums, device atomic_uint* node_cut,
    device const Split* inherited, device Split* candidates, device float* cand_gains,
    uint f, uint feature, uint count, uint node, bool is_derived,
    uint parent_node, uint local_stride, ScreenInterval gain, bool open,
    long2 node_miss, ulong node_miss_u64,
    float2 scale, ScreenFastScale fs, GradCert cert,
    uint abs_mode, uint count_mask, uint count_shift, uint unit_hi, ulong unit_h,
    uint node_mask, constant SplitParams& sp, constant ScreenParams& scr, uint lane) {
  ulong cand_idx = ulong(node) * sp.cols + feature;
  long2 total_int = node_sums[node];
  float2 node_bounds = bounds[node];

  // Dead leaf: never expands, so skip histogram flush on `_sub` and skip all screening.
  if (gain.lo == INFINITY) {
    if (lane == 0u) {
      if (feature == 0u)
        fused_eval_store_default_leaf(candidates, cand_gains, cand_idx, total_int,
                                      scale, node_bounds, inherited, node, sp, scr);
      else
        screen_store_losing(candidates, cand_gains, cand_idx, scr.inherit);
    }
    return;
  }

  ulong entries = ulong(sp.cols) * (sp.bins + 1u);
  ulong feat_off = ulong(feature) * (sp.bins + 1u);
  ulong parent_bin_base = ulong(parent_node) * entries + feat_off;
  ulong out_bin_base = ulong(node) * entries + feat_off;
  auto hist4 = reinterpret_cast<device uint4*>(histogram);
  auto hist_u64 = reinterpret_cast<device ulong*>(histogram);
  auto parent_u64 = reinterpret_cast<device const ulong*>(parent_histogram);
  auto parent4 = reinterpret_cast<device const uint4*>(parent_histogram);

  bool node_cut_enabled = scr.node_cut != 0u;
  device atomic_uint* cell = node_cut_enabled ? node_cut + scr.cut_offset + node : node_cut;
  uint observed_key = 0u;
  float cutoff = -INFINITY;
  if (node_cut_enabled && open) {
    if (lane == 0u) observed_key = atomic_load_explicit(cell, memory_order_relaxed);
    observed_key = simd_broadcast(observed_key, 0);
    if (observed_key) cutoff = screen_safe_cutoff(screen_decode_key(observed_key));
  }

  long2 assumed_present = Missing ? (total_int - node_miss) : total_int;
  bool has_missing = Missing && (node_miss.x != 0 || node_miss.y != 0);

  int mono = monotone[feature];
  bool unconstrained = !(as_type<uint>(sp.reg_alpha) & 0x7fffffffu) &&
                       !(as_type<uint>(sp.max_delta_step) & 0x7fffffffu) &&
                       mono == 0 &&
                       as_type<uint>(node_bounds.x) == 0xff800000u &&
                       as_type<uint>(node_bounds.y) == 0x7f800000u;
  float parent_lo = gain.lo, parent_hi = gain.hi;
  bool screen = open && unconstrained && isfinite(sp.reg_lambda) && isfinite(parent_lo);

  float2 totf(fused_eval_native_sgn(total_int.x, fs.inv_g),
              screen_native_pos(total_int.y, fs.inv_h));
  float2 presf = Missing ? float2(fused_eval_native_sgn(assumed_present.x, fs.inv_g),
                                  screen_native_pos(assumed_present.y, fs.inv_h))
                         : totf;
  bool fp32_ok = screen && fs.valid && !(cert.or_h_hi & 0x80000000u) &&
                 isfinite(totf.x) && isfinite(totf.y) && totf.y <= 0x1p30f &&
                 (!Missing || (isfinite(presf.x) && isfinite(presf.y)));

  if (!open || !fp32_ok) {
    if (!Terminal) {
      for (uint bin = lane; bin < count; bin += 32u) {
        ulong v_u64 = 0ul;
        long2 v = fused_eval_load_bin<Unit, ParentU64>(
            local_u, parent_histogram, f, bin, local_stride, parent_bin_base, is_derived,
            abs_mode, count_mask, count_shift, unit_hi, unit_h, node_mask, v_u64);
        if (Unit && ParentU64) hist_u64[out_bin_base + bin] = v_u64;
        else hist4[out_bin_base + bin] = as_type<uint4>(v);
      }
      for (uint bin = count + lane; bin < sp.bins; bin += 32u) {
        if (Unit && ParentU64) hist_u64[out_bin_base + bin] = 0ul;
        else hist4[out_bin_base + bin] = uint4(0);
      }
      if (lane == 0u) {
        if (Unit && ParentU64) hist_u64[out_bin_base + sp.bins] = Missing ? node_miss_u64 : 0ul;
        else hist4[out_bin_base + sp.bins] = Missing ? as_type<uint4>(node_miss) : uint4(0);
      }
    }
    if (!open) {
      uint key = 0u;
      if (node_cut_enabled) {
        if (lane == 0u) key = atomic_load_explicit(cell, memory_order_relaxed);
        key = simd_broadcast(key, 0);
      }
      if (lane == 0u) {
        if (key != 0u)
          screen_store_losing(candidates, cand_gains, cand_idx, scr.inherit);
        else
          fused_eval_store_default_leaf(candidates, cand_gains, cand_idx, total_int,
                                        scale, node_bounds, inherited, node, sp, scr);
      }
      return;
    }
    if (!unconstrained) {
      fused_eval_constrained_exact<Unit, Missing, ParentU64>(
          local_u, parent_histogram, cuts, minima, inherited, candidates, cand_gains,
          f, feature, count, node, is_derived, local_stride, parent_bin_base, cand_idx,
          total_int, assumed_present, has_missing, scale, node_bounds, mono,
          abs_mode, count_mask, count_shift, unit_hi, unit_h, node_mask, sp, scr, lane);
      return;
    }
    fused_eval_exact_rare<Unit, Missing, ParentU64>(
        local_u, parent_histogram, cuts, minima, inherited, candidates, cand_gains,
        f, feature, count, node, is_derived, local_stride, parent_bin_base, cand_idx,
        total_int, assumed_present, has_missing, scale, fs, cert, node_bounds,
        parent_lo, parent_hi, screen, cutoff, cell, node_cut_enabled,
        abs_mode, count_mask, count_shift, unit_hi, unit_h, node_mask, sp, scr, lane);
    return;
  }

  uint ph = (as_type<uint>(scale.y) >> 23) & 255u;
  bool exact_h = Unit && (ph >= 127u && ph <= 190u) &&
                 (unit_h == (1ul << (ph - 127u))) && (totf.y <= 0x1p24f);
  float err_h = exact_h ? 0.0f : fma(totf.y, 0x1p-16f, 0x1p-100f);
  float inv_h_hi = 0x1p32f * fs.inv_h;
  float unit_h_f = exact_h ? 1.0f : screen_native_pos(as_type<long>(unit_h), fs.inv_h);
  float min_w = fabs(sp.min_child_weight);
  float abs_tot_g = fabs(totf.x);
  float abs_back_g = Missing ? (fabs(presf.x) + abs_tot_g) : 0.0f;
  float t_safe = screen_reject_threshold(parent_lo, cutoff);

  bool flagged = Terminal && !observed_key;
  float2 carry_f(0.0f);
  float sum_abs_g = 0.0f;

  if (!flagged) {
    for (uint base = 0; base < count; base += 32u) {
    uint bin = base + lane;
    bool in_range = bin < count;
    bool nonzero = false;
    float2 fv(0.0f);
    if (in_range) {
      if (Unit && ParentU64) {
        uint lidx = f * 256u + bin;
        ulong bv_u64 = as_type<ulong>(uint2(local_u[lidx], local_u[local_stride + lidx]));
        ulong v_u64 = is_derived ? (parent_u64[parent_bin_base + bin] - bv_u64) : bv_u64;
        if (!Terminal) hist_u64[out_bin_base + bin] = v_u64;
        nonzero = (v_u64 != 0ul);
        if (nonzero) {
          uint vc = uint(v_u64) & node_mask;
          long vg = as_type<long>(v_u64 - ulong(vc));
          fv = float2(fused_eval_native_sgn(vg, fs.inv_g), float(vc) * unit_h_f);
        }
      } else if (Unit) {
        uint lidx = f * 256u + bin;
        uint lo = local_u[lidx], hi = local_u[local_stride + lidx];
        uint bcnt = lo & count_mask;
        long bg = as_type<long>(uint2(lo & ~count_mask, hi));
        if (count_shift) bg >>= count_shift;
        if (is_derived) {
          uint4 p4 = parent4[parent_bin_base + bin];
          long vg = as_type<long>(p4.xy) - bg;
          uint vh_hi = p4.w - bcnt * unit_hi;
          if (!Terminal) hist4[out_bin_base + bin] = uint4(as_type<uint2>(vg), 0u, vh_hi);
          nonzero = (vg != 0 || vh_hi != 0u);
          if (nonzero) fv = float2(fused_eval_native_sgn(vg, fs.inv_g), float(vh_hi) * inv_h_hi);
        } else {
          uint bh_hi = bcnt * unit_hi;
          if (!Terminal) hist4[out_bin_base + bin] = uint4(as_type<uint2>(bg), 0u, bh_hi);
          nonzero = (bg != 0 || bcnt != 0u);
          if (nonzero) fv = float2(fused_eval_native_sgn(bg, fs.inv_g), float(bh_hi) * inv_h_hi);
        }
      } else {
        ulong dummy_u64 = 0ul;
        long2 v = fused_eval_load_bin<false, false>(
            local_u, parent_histogram, f, bin, local_stride, parent_bin_base, is_derived,
            abs_mode, count_mask, count_shift, unit_hi, unit_h, node_mask, dummy_u64);
        if (!Terminal) hist4[out_bin_base + bin] = as_type<uint4>(v);
        nonzero = (v.x != 0 || v.y != 0);
        if (nonzero) {
          fv = float2(fused_eval_native_sgn(v.x, fs.inv_g), screen_native_pos(v.y, fs.inv_h));
        }
      }
    }

    float2 left = carry_f + simd_prefix_inclusive_sum(fv);
    carry_f = simd_broadcast(left, 31u);
    sum_abs_g += simd_sum(fabs(fv.x));

    if (in_range && (nonzero || bin == 0u)) {
      float2 right = totf - left;
      if (!fused_eval_fp32_rejects(
              left.x, right.x, left.y, right.y,
              fma(sum_abs_g, 0x1p-17f, 0x1p-100f), fma(sum_abs_g + abs_tot_g, 0x1p-17f, 0x1p-100f),
              err_h, min_w, sp.reg_lambda, t_safe)) {
        flagged = true;
      }
    }
    if (Missing && has_missing && in_range && (nonzero || bin + 1u == count)) {
      float2 b_right = presf - (left - fv);
      float2 b_left = totf - b_right;
      float err_b = fma(sum_abs_g + abs_back_g, 0x1p-16f, 0x1p-100f);
      if (!fused_eval_fp32_rejects(
              b_left.x, b_right.x, b_left.y, b_right.y, err_b, err_b,
              err_h, min_w, sp.reg_lambda, t_safe)) {
        flagged = true;
      }
    }
  }
  if (!(isfinite(sum_abs_g) && (sum_abs_g * scale.x < 0x1p62f))) flagged = true;

  }
  if (!Terminal) {
    for (uint bin = count + lane; bin < sp.bins; bin += 32u) {
      if (Unit && ParentU64) hist_u64[out_bin_base + bin] = 0ul;
      else hist4[out_bin_base + bin] = uint4(0);
    }
    if (lane == 0u) {
      if (Unit && ParentU64) hist_u64[out_bin_base + sp.bins] = Missing ? node_miss_u64 : 0ul;
      else hist4[out_bin_base + sp.bins] = Missing ? as_type<uint4>(node_miss) : uint4(0);
    }
  }

  if (!simd_any(flagged)) {
    // 98.5% FAST PATH: zero int64 prefix scan, zero binary64 math, zero extra atomics!
    if (lane == 0u) {
      uint key = observed_key;
      if (!key && node_cut_enabled) key = atomic_load_explicit(cell, memory_order_relaxed);
      if (key != 0u)
        screen_store_losing(candidates, cand_gains, cand_idx, scr.inherit);
      else
        fused_eval_store_default_leaf(candidates, cand_gains, cand_idx, total_int,
                                      scale, node_bounds, inherited, node, sp, scr);
    }
    return;
  }

  fused_eval_exact_rare<Unit, Missing, ParentU64>(
      local_u, parent_histogram, cuts, minima, inherited, candidates, cand_gains,
      f, feature, count, node, is_derived, local_stride, parent_bin_base, cand_idx,
      total_int, assumed_present, has_missing, scale, fs, cert, node_bounds,
      parent_lo, parent_hi, screen, cutoff, cell, node_cut_enabled,
      abs_mode, count_mask, count_shift, unit_hi, unit_h, node_mask, sp, scr, lane);
}

// Out-of-line cold sibling fallback for `w8` (dead/half-dead/colsample/constrained/512-thr).
// Keeps `histogram_and_eval_w8_unit_body` completely free of duplicate inlined Phase-2 copies!
template <bool Terminal, bool ParentU64>
__attribute__((noinline))
static void fused_eval_w8_sibling_cold(
    threadgroup const uint* local_u,
    device uint* histogram, device const uint* parent_histogram,
    device const float* cuts, device const float* minima,
    device const int* monotone, device const float2* bounds,
    device const long2* node_sums, device atomic_uint* node_cut,
    device const Split* inherited, device Split* candidates, device float* cand_gains,
    uint f, uint feature, uint count, uint node, bool is_derived,
    uint parent_node, ScreenInterval gain, bool open,
    float2 scale, ScreenFastScale fs, GradCert cert,
    uint count_mask, uint count_shift, uint unit_hi, ulong unit_h,
    uint node_mask, constant SplitParams& sp, constant ScreenParams& scr, uint lane) {
  fused_eval_phase2_sibling<Terminal, true, false, ParentU64>(
      local_u, histogram, parent_histogram, cuts, minima, monotone, bounds,
      node_sums, node_cut, inherited, candidates, cand_gains,
      f, feature, count, node, is_derived, parent_node, 2048u, gain, open,
      long2(0), 0ul, scale, fs, cert, 0u, count_mask, count_shift, unit_hi, unit_h,
      node_mask, sp, scr, lane);
}

// Paired-Sibling Single-Pass Phase-2 Engine for `w8_packed_unit` (256 threads = 8 warps = 1 warp/feature).
// Reads `local_u[f, bin]` ONCE and `parent_histogram[parent_bin_base + bin]` ONCE in ONE 8-iteration loop,
// screening BOTH `built` AND `derived` in lockstep with minimal VGPRs and zero stack spills!
template <bool Terminal, bool ParentU64>
inline void fused_eval_w8_paired_phase2(
    threadgroup const uint* local_u,
    device uint* histogram, device const uint* parent_histogram,
    device const float* cuts, device const float* minima,
    device const int* monotone, device const float2* bounds,
    device const long2* node_sums, device atomic_uint* node_cut,
    device const Split* inherited, device Split* candidates, device float* cand_gains,
    uint f, uint feature, uint count, uint built_node, uint derived_node,
    uint parent_node, ScreenInterval gain_b, ScreenInterval gain_d,
    bool open_b, bool open_d, float2 scale, ScreenFastScale fs, GradCert cert,
    uint count_mask, uint count_shift, uint unit_hi, ulong unit_h,
    uint mask_b, uint mask_d, constant SplitParams& sp, constant ScreenParams& scr, uint lane) {
  long2 tot_b = node_sums[built_node], tot_d = node_sums[derived_node];
  float2 bnd_b = bounds[built_node], bnd_d = bounds[derived_node];
  int mono = monotone[feature];
  bool common_unc = !(as_type<uint>(sp.reg_alpha) & 0x7fffffffu) &&
                    !(as_type<uint>(sp.max_delta_step) & 0x7fffffffu) &&
                    mono == 0 && isfinite(sp.reg_lambda) && fs.valid &&
                    !(cert.or_h_hi & 0x80000000u);
  bool pair_ok = common_unc && open_b && open_d &&
                 gain_b.lo != INFINITY && gain_d.lo != INFINITY &&
                 isfinite(gain_b.lo) && isfinite(gain_d.lo) &&
                 as_type<uint>(bnd_b.x) == 0xff800000u && as_type<uint>(bnd_b.y) == 0x7f800000u &&
                 as_type<uint>(bnd_d.x) == 0xff800000u && as_type<uint>(bnd_d.y) == 0x7f800000u;
  float2 totf_b(fused_eval_native_sgn(tot_b.x, fs.inv_g), screen_native_pos(tot_b.y, fs.inv_h));
  float2 totf_d(fused_eval_native_sgn(tot_d.x, fs.inv_g), screen_native_pos(tot_d.y, fs.inv_h));
  pair_ok = pair_ok && isfinite(totf_b.x) && isfinite(totf_b.y) && totf_b.y <= 0x1p30f &&
            isfinite(totf_d.x) && isfinite(totf_d.y) && totf_d.y <= 0x1p30f;

  if (!pair_ok) {
    fused_eval_w8_sibling_cold<Terminal, ParentU64>(
        local_u, histogram, parent_histogram, cuts, minima, monotone, bounds,
        node_sums, node_cut, inherited, candidates, cand_gains,
        f, feature, count, built_node, false, parent_node, gain_b, open_b,
        scale, fs, cert, count_mask, count_shift, unit_hi, unit_h, mask_b, sp, scr, lane);
    fused_eval_w8_sibling_cold<Terminal, ParentU64>(
        local_u, histogram, parent_histogram, cuts, minima, monotone, bounds,
        node_sums, node_cut, inherited, candidates, cand_gains,
        f, feature, count, derived_node, true, parent_node, gain_d, open_d,
        scale, fs, cert, count_mask, count_shift, unit_hi, unit_h, mask_d, sp, scr, lane);
    return;
  }

  ulong entries = ulong(sp.cols) * (sp.bins + 1u);
  ulong feat_off = ulong(feature) * (sp.bins + 1u);
  ulong par_base = ulong(parent_node) * entries + feat_off;
  ulong out_b = ulong(built_node) * entries + feat_off;
  ulong out_d = ulong(derived_node) * entries + feat_off;
  auto hist4 = reinterpret_cast<device uint4*>(histogram);
  auto hist_u64 = reinterpret_cast<device ulong*>(histogram);
  auto par4 = reinterpret_cast<device const uint4*>(parent_histogram);
  auto par_u64 = reinterpret_cast<device const ulong*>(parent_histogram);

  bool node_cut_enabled = scr.node_cut != 0u;
  device atomic_uint* cell_b = node_cut_enabled ? node_cut + scr.cut_offset + built_node : node_cut;
  device atomic_uint* cell_d = node_cut_enabled ? node_cut + scr.cut_offset + derived_node : node_cut;
  uint obs_b = 0u, obs_d = 0u;
  float cut_b = -INFINITY, cut_d = -INFINITY;
  if (node_cut_enabled) {
    if (lane == 0u) {
      obs_b = atomic_load_explicit(cell_b, memory_order_relaxed);
      obs_d = atomic_load_explicit(cell_d, memory_order_relaxed);
    }
    obs_b = simd_broadcast(obs_b, 0);
    obs_d = simd_broadcast(obs_d, 0);
    if (obs_b) cut_b = screen_safe_cutoff(screen_decode_key(obs_b));
    if (obs_d) cut_d = screen_safe_cutoff(screen_decode_key(obs_d));
  }

  uint ph = (as_type<uint>(scale.y) >> 23) & 255u;
  bool exact_h = (ph >= 127u && ph <= 190u) && (unit_h == (1ul << (ph - 127u))) &&
                 (totf_b.y <= 0x1p24f) && (totf_d.y <= 0x1p24f);
  float err_hb = exact_h ? 0.0f : fma(totf_b.y, 0x1p-16f, 0x1p-100f);
  float err_hd = exact_h ? 0.0f : fma(totf_d.y, 0x1p-16f, 0x1p-100f);
  float inv_h_hi = 0x1p32f * fs.inv_h;
  float unit_h_f = exact_h ? 1.0f : screen_native_pos(as_type<long>(unit_h), fs.inv_h);
  float min_w = fabs(sp.min_child_weight);
  float abs_gb = fabs(totf_b.x), abs_gd = fabs(totf_d.x);
  float ts_b = screen_reject_threshold(gain_b.lo, cut_b);
  float ts_d = screen_reject_threshold(gain_d.lo, cut_d);

  bool flag_b = Terminal && !obs_b, flag_d = Terminal && !obs_d;
  float2 carry_b(0.0f), carry_d(0.0f);
  float abs_sum_b = 0.0f, abs_sum_d = 0.0f;

  threadgroup const uint* llo = local_u + f * 256u;
  threadgroup const uint* lhi = local_u + 2048u + f * 256u;

  if (!(flag_b && flag_d)) {
    for (uint base = 0; base < count; base += 32u) {
    uint bin = base + lane;
    bool in_range = bin < count;
    bool nz_b = false, nz_d = false;
    float2 fb(0.0f), fd(0.0f);
    if (in_range) {
      uint lo = llo[bin], hi = lhi[bin];
      if (ParentU64) {
        ulong bv = as_type<ulong>(uint2(lo, hi));
        ulong dv = par_u64[par_base + bin] - bv;
        if (!Terminal) {
          hist_u64[out_b + bin] = bv;
          hist_u64[out_d + bin] = dv;
        }
        nz_b = (bv != 0ul);
        nz_d = (dv != 0ul);
        if (nz_b) {
          uint c = uint(bv) & mask_b;
          fb = float2(fused_eval_native_sgn(as_type<long>(bv - ulong(c)), fs.inv_g), float(c) * unit_h_f);
        }
        if (nz_d) {
          uint c = uint(dv) & mask_d;
          fd = float2(fused_eval_native_sgn(as_type<long>(dv - ulong(c)), fs.inv_g), float(c) * unit_h_f);
        }
      } else {
        uint bcnt = lo & count_mask;
        long bg = as_type<long>(uint2(lo & ~count_mask, hi));
        if (count_shift) bg >>= count_shift;
        uint4 p4 = par4[par_base + bin];
        long dg = as_type<long>(p4.xy) - bg;
        uint bh_hi = bcnt * unit_hi;
        uint dh_hi = p4.w - bh_hi;
        if (!Terminal) {
          hist4[out_b + bin] = uint4(as_type<uint2>(bg), 0u, bh_hi);
          hist4[out_d + bin] = uint4(as_type<uint2>(dg), 0u, dh_hi);
        }
        nz_b = (bg != 0 || bcnt != 0u);
        nz_d = (dg != 0 || dh_hi != 0u);
        if (nz_b) fb = float2(fused_eval_native_sgn(bg, fs.inv_g), float(bh_hi) * inv_h_hi);
        if (nz_d) fd = float2(fused_eval_native_sgn(dg, fs.inv_g), float(dh_hi) * inv_h_hi);
      }
    }

    // Lockstep FP32 prefix sums + division-free fast-reject for BOTH siblings!
    float2 lb = carry_b + simd_prefix_inclusive_sum(fb);
    float2 ld = carry_d + simd_prefix_inclusive_sum(fd);
    carry_b = simd_broadcast(lb, 31u);
    carry_d = simd_broadcast(ld, 31u);
    abs_sum_b += simd_sum(fabs(fb.x));
    abs_sum_d += simd_sum(fabs(fd.x));

    if (in_range && (nz_b || bin == 0u)) {
      float2 rb = totf_b - lb;
      if (!fused_eval_fp32_rejects(
              lb.x, rb.x, lb.y, rb.y,
              fma(abs_sum_b, 0x1p-17f, 0x1p-100f), fma(abs_sum_b + abs_gb, 0x1p-17f, 0x1p-100f),
              err_hb, min_w, sp.reg_lambda, ts_b)) {
        flag_b = true;
      }
    }
    if (in_range && (nz_d || bin == 0u)) {
      float2 rd = totf_d - ld;
      if (!fused_eval_fp32_rejects(
              ld.x, rd.x, ld.y, rd.y,
              fma(abs_sum_d, 0x1p-17f, 0x1p-100f), fma(abs_sum_d + abs_gd, 0x1p-17f, 0x1p-100f),
              err_hd, min_w, sp.reg_lambda, ts_d)) {
        flag_d = true;
      }
    }
  }
  if (!(isfinite(abs_sum_b) && (abs_sum_b * scale.x < 0x1p62f))) flag_b = true;
  if (!(isfinite(abs_sum_d) && (abs_sum_d * scale.x < 0x1p62f))) flag_d = true;

  }
  if (!Terminal) {
    for (uint bin = count + lane; bin <= sp.bins; bin += 32u) {
      if (ParentU64) { hist_u64[out_b + bin] = 0ul; hist_u64[out_d + bin] = 0ul; }
      else { hist4[out_b + bin] = uint4(0); hist4[out_d + bin] = uint4(0); }
    }
  }

  ulong idx_b = ulong(built_node) * sp.cols + feature;
  if (!simd_any(flag_b)) {
    if (lane == 0u) {
      uint key = obs_b;
      if (!key && node_cut_enabled) key = atomic_load_explicit(cell_b, memory_order_relaxed);
      if (key != 0u) screen_store_losing(candidates, cand_gains, idx_b, scr.inherit);
      else fused_eval_store_default_leaf(candidates, cand_gains, idx_b, tot_b, scale, bnd_b, inherited, built_node, sp, scr);
    }
  } else {
    fused_eval_exact_rare<true, false, ParentU64>(
        local_u, parent_histogram, cuts, minima, inherited, candidates, cand_gains,
        f, feature, count, built_node, false, 2048u, par_base, idx_b,
        tot_b, tot_b, false, scale, fs, cert, bnd_b,
        gain_b.lo, gain_b.hi, true, cut_b, cell_b, node_cut_enabled,
        0u, count_mask, count_shift, unit_hi, unit_h, mask_b, sp, scr, lane);
  }

  ulong idx_d = ulong(derived_node) * sp.cols + feature;
  if (!simd_any(flag_d)) {
    if (lane == 0u) {
      uint key = obs_d;
      if (!key && node_cut_enabled) key = atomic_load_explicit(cell_d, memory_order_relaxed);
      if (key != 0u) screen_store_losing(candidates, cand_gains, idx_d, scr.inherit);
      else fused_eval_store_default_leaf(candidates, cand_gains, idx_d, tot_d, scale, bnd_d, inherited, derived_node, sp, scr);
    }
  } else {
    fused_eval_exact_rare<true, false, ParentU64>(
        local_u, parent_histogram, cuts, minima, inherited, candidates, cand_gains,
        f, feature, count, derived_node, true, 2048u, par_base, idx_d,
        tot_d, tot_d, false, scale, fs, cert, bnd_d,
        gain_d.lo, gain_d.hi, true, cut_d, cell_d, node_cut_enabled,
        0u, count_mask, count_shift, unit_hi, unit_h, mask_d, sp, scr, lane);
  }
}

// Self-contained async-sound cold fallback for `histogram_and_eval_*` unit-H kernels
// when `unit_mismatch != 0 || or_h_lo != 0 || count_mask == 0 || (Features == 8 && (chunk & 1))`.
// Processes 1 feature per pass in 4 KiB (`local[0..1023]` + `local[1024..1027]` missing),
// directly producing exact `candidates[]` / `cand_gains[]` (+ `histogram` if `!Terminal`)
// with ZERO extra dispatches and ZERO hot-path VGPR impact.
template <uint Features, bool Masked, bool Terminal, bool OrderedGrad>
__attribute__((noinline))
static void histogram_and_eval_unit_cold_fallback(
    device const uint* packed_words, device const uint* row_ids,
    device const long2* gradients, device const float2* scales,
    device const FusedHistTask& ft, device uint* histogram,
    device const uint* parent_histogram, device const float* cuts,
    device const uint* counts, device const float* minima,
    device const int* monotone, device const float2* bounds,
    device const uchar* allowed, device const long2* node_sums,
    device atomic_uint* node_cut, device const Split* inherited,
    device Split* candidates, device float* cand_gains,
    constant SplitParams& sp, constant FusedHistEvalParams& fp,
    GradCert cert, bool runtime_ord, uint feature0, uint features,
    uint tid, uint threads, threadgroup atomic_uint* local) {
  constant HistParams& hp = fp.hp;
  constant ScreenParams& scr = fp.scr;
  uint parent_node = ft.parent, built_node = ft.built, derived_node = built_node ^ 1u;
  uint chunk = hp.tasks >> kHistogramPackedShift;
  ulong entries = ulong(sp.cols) * (sp.bins + 1u);
  auto hist4 = reinterpret_cast<device uint4*>(histogram);
  auto mask_shorts = reinterpret_cast<device const ushort*>(packed_words);
  ulong plane = Masked ? packed_missing_plane(hp.rows, hp.cols, chunk) : 0ul;
  device const long2* group_grads = (OrderedGrad || runtime_ord) ? gradients : (gradients + ulong(hp.group) * hp.rows);
  auto ord_g = reinterpret_cast<device const float*>(gradients);
  auto rounded1 = (!OrderedGrad && !runtime_ord && cert.has_rounded_plane == 1u) ?
      reinterpret_cast<device const float*>(gradients + ulong(hp.rows) * hp.groups) + ulong(hp.group) * hp.rows :
      nullptr;
  bool unit_active = !cert.unit_mismatch;
  long unit = (unit_active && hp.rows) ? as_type<long>((ulong(cert.or_h_hi) << 32) | ulong(cert.or_h_lo)) : 0;
  float2 scale = scales[sp.group];
  uint lane = tid & 31u;
  uint warp = tid >> 5;

  for (uint f = 0; f < features; ++f) {
    uint feature = feature0 + f;
    uint count = counts[feature];
    uint wg = feature >> 2;
    uint bshift = 8u * (feature & 3u);
    ulong wbase = ulong(wg / chunk) * hp.rows * chunk + (wg % chunk);
    ulong mbase = Masked ? (plane + ulong(wg / chunk) * hp.rows) : 0ul;
    uint mshift = Masked ? (4u * (wg % chunk) + (feature & 3u)) : 0u;
    ulong feat_off = ulong(feature) * (sp.bins + 1u);
    ulong parent_bin_base = ulong(parent_node) * entries + feat_off;

    if (f > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1028u; i += threads)
      atomic_store_explicit(local + i, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong2 miss(0);
    for (uint i = ft.begin + tid; i < ft.end; i += threads) {
      uint row = row_ids[i];
      uint code = (packed_words[wbase + ulong(row) * chunk] >> bshift) & 255u;
      bool is_miss = Masked && (((uint(mask_shorts[mbase + row]) >> mshift) & 1u) != 0u);
      long2 val = (OrderedGrad || (runtime_ord && unit_active)) ? long2(long(ord_g[i]), unit) :
                  (rounded1 && unit_active) ? long2(long(rounded1[row]), unit) : group_grads[row];
      if (is_miss) {
        miss += as_type<ulong2>(val);
      } else {
        add64(local + code * 4u, val.x);
        add64(local + code * 4u + 2u, val.y);
      }
    }
    if (Masked) {
      ulong2 msum = histogram_missing_reduce(miss, lane);
      if (!lane && (msum.x != 0ul || msum.y != 0ul)) {
        add64(local + 1024u, as_type<long>(msum.x));
        add64(local + 1026u, as_type<long>(msum.y));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Warp 0 evaluates `built`, Warp 1 evaluates `derived` concurrently.
    if (warp < 2u) {
      bool is_derived = (warp != 0u);
      uint node = is_derived ? derived_node : built_node;
      ulong cand_idx = ulong(node) * sp.cols + feature;
      long2 total_int = node_sums[node];
      float2 node_bounds = bounds[node];
      ScreenInterval gain = ft.gain[warp];
      if (gain.lo == INFINITY) {
        if (lane == 0u) {
          if (feature == 0u)
            fused_eval_store_default_leaf(candidates, cand_gains, cand_idx, total_int,
                                          scale, node_bounds, inherited, node, sp, scr);
          else
            screen_store_losing(candidates, cand_gains, cand_idx, scr.inherit);
        }
      } else {
        long2 built_miss = Masked ? long2(load64(local + 1024u), load64(local + 1026u)) : long2(0);
        long2 node_miss = Masked ? (is_derived ? (screen_load_bin(parent_histogram, (parent_bin_base + sp.bins) * 4ul) - built_miss)
                                               : built_miss) : long2(0);
        long2 assumed_present = Masked ? (total_int - node_miss) : total_int;
        bool has_missing = Masked && (node_miss.x != 0 || node_miss.y != 0);
        if (!Terminal) {
          ulong out_base = ulong(node) * entries + feat_off;
          for (uint b = lane; b < sp.bins; b += 32u) {
            long2 bv = b < count ? long2(load64(local + b * 4u), load64(local + b * 4u + 2u)) : long2(0);
            long2 v = is_derived ? (screen_load_bin(parent_histogram, (parent_bin_base + b) * 4ul) - bv) : bv;
            hist4[out_base + b] = as_type<uint4>(v);
          }
          if (lane == 0u) hist4[out_base + sp.bins] = Masked ? as_type<uint4>(node_miss) : uint4(0);
        }
        bool open = (allowed[cand_idx] != 0);
        if (!open) {
          uint key = 0u;
          if (scr.node_cut) {
            if (lane == 0u) key = atomic_load_explicit(node_cut + scr.cut_offset + node, memory_order_relaxed);
            key = simd_broadcast(key, 0);
          }
          if (lane == 0u) {
            if (key != 0u) screen_store_losing(candidates, cand_gains, cand_idx, scr.inherit);
            else fused_eval_store_default_leaf(candidates, cand_gains, cand_idx, total_int,
                                               scale, node_bounds, inherited, node, sp, scr);
          }
        } else {
          int mono = monotone[feature];
          float3 node_stats = (scr.inherit & 1u) ?
              screen_inherited_parent<2>(total_int, scale, inherited + node / 2u, node & 1u) :
              screen_parent_stats<2>(total_int, scale, sp, node_bounds);
          ulong2 parent_sum = scalar_histogram_sum(total_int, scale);
          ulong parent_gain_bits = hist_parent_gain(parent_sum, node_stats.x, node_bounds, sp);
          float w = node_stats.x;
          Split initial = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, node_stats.y, node_stats.z};
          initial.parent_weight = w;
          Split best = initial;
          uint order = 0xffffffffu;
          long2 carry(0);
          for (uint base = 0; base < count; base += 32u) {
            uint bin = base + lane;
            bool in_range = bin < count;
            long2 v(0);
            if (in_range) {
              long2 bv(load64(local + bin * 4u), load64(local + bin * 4u + 2u));
              v = is_derived ? (screen_load_bin(parent_histogram, (parent_bin_base + bin) * 4ul) - bv) : bv;
            }
            long2 left = carry + histogram_prefix(v, lane);
            carry = histogram_broadcast(left, 31u);
            bool nonzero = (v.x != 0 || v.y != 0);
            if (in_range && (nonzero || bin == 0u)) {
              float threshold = cuts[ulong(feature) * sp.bins + bin];
              Split cand = initial;
              consider_split_gain<false>(cand, left, total_int - left, scale, threshold, 0u,
                                         feature, mono, node_bounds, parent_gain_bits, sp);
              if (cand.gain > best.gain || (cand.gain == best.gain && cand.gain > -INFINITY && bin < order)) {
                if ((scr.inherit & kScreenBinCut) && cand.feature >= 0)
                  cand.reserved = screen_encode_bin_cut(bin, false, count, feature, threshold, cuts, sp);
                best = cand;
                order = bin;
              }
            }
            if (Masked && has_missing && in_range && (nonzero || bin + 1u == count)) {
              long2 b_right = assumed_present - (left - v);
              long2 b_left = total_int - b_right;
              float threshold = bin == 0u ? minima[feature] : cuts[ulong(feature) * sp.bins + bin - 1u];
              uint cand_ord = count + (count - 1u - bin);
              Split cand = initial;
              consider_split_gain<false>(cand, b_left, b_right, scale, threshold, 1u,
                                         feature, mono, node_bounds, parent_gain_bits, sp);
              if (cand.gain > best.gain || (cand.gain == best.gain && cand.gain > -INFINITY && cand_ord < order)) {
                if ((scr.inherit & kScreenBinCut) && cand.feature >= 0)
                  cand.reserved = screen_encode_bin_cut(bin, true, count, feature, threshold, cuts, sp);
                best = cand;
                order = cand_ord;
              }
            }
          }
          float maximum = simd_max(best.gain);
          uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
          uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
          if (lane == winner) screen_store_split(candidates, cand_gains, cand_idx, best, scr.inherit);
        }
      }
    }
  }
}

// 1. Single-Pass Direct Fused w8 Dense Unit-Hessian (16 KiB TG SRAM = 2 TGs/core, fixed 256 thr).
// Phase 1 (256 thr): builds 8 features in TG SRAM via 8B uint2 loads.
// Phase 2 (8 warps = 1 warp/feature): paired-sibling single-pass FP32 fast-reject + rare exact B64.
template <bool Terminal, bool ParentU64, bool OrderedGrad>
inline void histogram_and_eval_w8_unit_body(
    device const uint* packed_words, device const uint* row_ids,
    device const long2* gradients, device const float2* scales,
    device const FusedHistTask* fused_tasks, device uint* histogram,
    device const uint* parent_histogram, device const float* cuts,
    device const uint* counts, device const float* minima,
    device const int* monotone, device const float2* bounds,
    device const uchar* allowed, device const long2* node_sums,
    device atomic_uint* node_cut, device const Split* inherited,
    device Split* candidates, device float* cand_gains,
    device const uint* node_counts, constant SplitParams& sp,
    constant FusedHistEvalParams& fp,
    uint block, uint blocks, uint tid, threadgroup atomic_uint* local) {
  constant HistParams& hp = fp.hp;
  constant ScreenParams& scr = fp.scr;
  uint groups = (hp.cols + 7u) >> 3;
  uint pairs = max(blocks / groups, 1u);
  uint pair_slot = block % pairs;
  uint group = block / pairs;
  device const FusedHistTask& ft = fused_tasks[pair_slot];
  uint feature0 = group * 8u;
  uint features = min(8u, hp.cols - feature0);
  uint parent_node = ft.parent, built_node = ft.built, derived_node = built_node ^ 1u;
  float2 scale = scales[sp.group];

  // Dead-pair fast exit: zero TG SRAM clear, zero row scan.
  if (ft.gain[0].lo == INFINITY && ft.gain[1].lo == INFINITY) {
    if (tid < 2u * features) {
      uint side = tid >= features ? 1u : 0u;
      uint f = side ? (tid - features) : tid;
      uint node = side ? derived_node : built_node;
      uint feature = feature0 + f;
      ulong cand_idx = ulong(node) * sp.cols + feature;
      if (feature == 0u)
        fused_eval_store_default_leaf(candidates, cand_gains, cand_idx, node_sums[node],
                                      scale, bounds[node], inherited, node, sp, scr);
      else
        screen_store_losing(candidates, cand_gains, cand_idx, scr.inherit);
    }
    return;
  }

  GradCert cert = reinterpret_cast<device const GradCert*>(scales + hp.groups)[hp.group];
  bool runtime_ord = !OrderedGrad && ((hp.tasks & kHistogramOrderedGradBit) != 0u);
  device const long2* group_grads = (OrderedGrad || runtime_ord) ? gradients : (gradients + ulong(hp.group) * hp.rows);
  auto ord_g = reinterpret_cast<device const float*>(gradients);
  auto rounded1 = (OrderedGrad || runtime_ord) ? ord_g :
      (cert.has_rounded_plane == 1u ?
          reinterpret_cast<device const float*>(gradients + ulong(hp.rows) * hp.groups) + ulong(hp.group) * hp.rows :
          nullptr);
  uint unit_hi = hp.rows ? cert.or_h_hi : 0u;
  ulong unit_h = hp.rows ? ((ulong(cert.or_h_hi) << 32) | ulong(cert.or_h_lo)) : 0ul;
  uint chunk = hp.tasks >> kHistogramPackedShift;

  uint count_mask = 0u, count_shift = 0u;
  if (!ParentU64) {
    ulong or_g = (ulong(cert.or_g_hi) << 32) | ulong(cert.or_g_lo);
    ulong max_g = (ulong(cert.max_g_hi) << 32) | ulong(cert.max_g_lo);
    uint shift_g = or_g ? uint(63 - clz(or_g & (0ul - or_g))) : 0u;
    uint tile_rows = ft.end - ft.begin;
    count_mask = tile_rows ? histogram_count_mask(tile_rows, shift_g, max_g, count_shift) : 1u;
    if (cert.unit_mismatch != 0u || cert.or_h_lo != 0u || count_mask == 0u || (chunk & 1u) != 0u) {
      histogram_and_eval_unit_cold_fallback<8, false, Terminal, OrderedGrad>(
          packed_words, row_ids, gradients, scales, ft, histogram, parent_histogram,
          cuts, counts, minima, monotone, bounds, allowed, node_sums, node_cut, inherited,
          candidates, cand_gains, sp, fp, cert, runtime_ord, feature0, features, tid, 256u, local);
      return;
    }
  }

  // Flat branchless clear of 16 KiB TG SRAM (16 stores/thread at 256 thr).
  for (uint idx = tid; idx < 4096u; idx += 256u)
    atomic_store_explicit(local + idx, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 1: accumulate built child (8 features/row via 8B uint2 load, minimal VGPRs).
  uint wg = group * 2u;
  auto words = packed_words + (ulong(wg / chunk) * hp.rows * chunk + (wg % chunk));
  for (uint i = ft.begin + tid; i < ft.end; i += 256u) {
    uint row = row_ids[i];
    uint2 pair = *reinterpret_cast<device const uint2*>(words + ulong(row) * chunk);
    long g = OrderedGrad ? long(ord_g[i]) : (rounded1 ? long(rounded1[runtime_ord ? i : row]) : group_grads[row].x);
    ulong value = ParentU64 ? (as_type<ulong>(g) | 1ul) : ((as_type<ulong>(g) << count_shift) | 1ul);
    uint lo = uint(value), hi = uint(value >> 32);
    uint4 idx[2], old[2];
    #pragma unroll
    for (uint k = 0; k < 2u; ++k) {
      idx[k] = uint4(as_type<uchar4>(pair[k])) + uint4(0u, 256u, 512u, 768u) + k * 1024u;
      #pragma unroll
      for (uint f = 0; f < 4u; ++f)
        old[k][f] = atomic_fetch_add_explicit(local + idx[k][f], lo, memory_order_relaxed);
    }
    #pragma unroll
    for (uint k = 0; k < 2u; ++k) {
      #pragma unroll
      for (uint f = 0; f < 4u; ++f)
        atomic_fetch_add_explicit(local + 2048u + idx[k][f],
                                  hi + uint(old[k][f] + lo < old[k][f]), memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: 8 warps = 1 warp per feature, paired-sibling FP32 fast-reject + rare exact B64.
  auto local_u = reinterpret_cast<threadgroup const uint*>(local);
  uint f = (tid >> 5) & 7u;
  uint lane = tid & 31u;
  if (f >= features) return;
  uint feature = feature0 + f;
  uint count = counts[feature];
  ScreenFastScale fs = make_screen_fast_scale(scale, sp);
  uint u64_cb = ParentU64 ? (((scr.inherit >> 8) & 0xffu) ? ((scr.inherit >> 8) & 0xffu) : sp.padding2) : 0u;
  uint mask_b = ParentU64 ? (u64_cb ? ((1u << u64_cb) - 1u)
                                    : ((1u << (32u - clz(max(node_counts[built_node], 1u)))) - 1u))
                          : count_mask;
  uint mask_d = ParentU64 ? (u64_cb ? ((1u << u64_cb) - 1u)
                                    : ((1u << (32u - clz(max(node_counts[derived_node], 1u)))) - 1u))
                          : count_mask;
  bool open_b = (allowed[ulong(built_node) * sp.cols + feature] != 0);
  bool open_d = (allowed[ulong(derived_node) * sp.cols + feature] != 0);
  fused_eval_w8_paired_phase2<Terminal, ParentU64>(
      local_u, histogram, parent_histogram, cuts, minima, monotone, bounds,
      node_sums, node_cut, inherited, candidates, cand_gains,
      f, feature, count, built_node, derived_node, parent_node,
      ft.gain[0], ft.gain[1], open_b, open_d, scale, fs, cert,
      count_mask, count_shift, unit_hi, unit_h, mask_b, mask_d, sp, scr, lane);
}

// 2. Single-Pass Direct Fused w4_packed_mask Unit-Hessian (8 KiB TG SRAM = 4 TGs/core, 256 thr).
// Warps 0..3 evaluate `built` and Warps 4..7 evaluate `derived` concurrently!
template <bool Terminal, bool ParentU64, bool OrderedGrad>
inline void histogram_and_eval_w4_mask_unit_body(
    device const uint* packed_words, device const uint* row_ids,
    device const long2* gradients, device const float2* scales,
    device const FusedHistTask* fused_tasks, device uint* histogram,
    device const uint* parent_histogram, device const float* cuts,
    device const uint* counts, device const float* minima,
    device const int* monotone, device const float2* bounds,
    device const uchar* allowed, device const long2* node_sums,
    device atomic_uint* node_cut, device const Split* inherited,
    device Split* candidates, device float* cand_gains,
    device const uint* node_counts, constant SplitParams& sp,
    constant FusedHistEvalParams& fp,
    uint block, uint blocks, uint tid,
    threadgroup atomic_uint* local) {
  constant HistParams& hp = fp.hp;
  constant ScreenParams& scr = fp.scr;
  uint groups = (hp.cols + 3u) >> 2;
  uint pairs = max(blocks / groups, 1u);
  uint pair_slot = block % pairs;
  uint group = block / pairs;
  device const FusedHistTask& ft = fused_tasks[pair_slot];
  uint feature0 = group * 4u;
  uint features = min(4u, hp.cols - feature0);
  uint parent_node = ft.parent, built_node = ft.built, derived_node = built_node ^ 1u;
  float2 scale = scales[sp.group];

  if (ft.gain[0].lo == INFINITY && ft.gain[1].lo == INFINITY) {
    if (tid < 2u * features) {
      uint side = tid >= features ? 1u : 0u;
      uint f = side ? (tid - features) : tid;
      uint node = side ? derived_node : built_node;
      uint feature = feature0 + f;
      ulong cand_idx = ulong(node) * sp.cols + feature;
      if (feature == 0u)
        fused_eval_store_default_leaf(candidates, cand_gains, cand_idx, node_sums[node],
                                      scale, bounds[node], inherited, node, sp, scr);
      else
        screen_store_losing(candidates, cand_gains, cand_idx, scr.inherit);
    }
    return;
  }

  GradCert cert = reinterpret_cast<device const GradCert*>(scales + hp.groups)[hp.group];
  bool runtime_ord = !OrderedGrad && ((hp.tasks & kHistogramOrderedGradBit) != 0u);
  device const long2* group_grads = (OrderedGrad || runtime_ord) ? gradients : (gradients + ulong(hp.group) * hp.rows);
  auto ord_g = reinterpret_cast<device const float*>(gradients);
  auto rounded1 = (OrderedGrad || runtime_ord) ? ord_g :
      (cert.has_rounded_plane == 1u ?
          reinterpret_cast<device const float*>(gradients + ulong(hp.rows) * hp.groups) + ulong(hp.group) * hp.rows :
          nullptr);
  uint unit_hi = hp.rows ? cert.or_h_hi : 0u;
  ulong unit_h = hp.rows ? ((ulong(cert.or_h_hi) << 32) | ulong(cert.or_h_lo)) : 0ul;

  uint count_mask = 0u, count_shift = 0u;
  if (!ParentU64) {
    ulong or_g = (ulong(cert.or_g_hi) << 32) | ulong(cert.or_g_lo);
    ulong max_g = (ulong(cert.max_g_hi) << 32) | ulong(cert.max_g_lo);
    uint shift_g = or_g ? uint(63 - clz(or_g & (0ul - or_g))) : 0u;
    uint tile_rows = ft.end - ft.begin;
    count_mask = tile_rows ? histogram_count_mask(tile_rows, shift_g, max_g, count_shift) : 1u;
    if (cert.unit_mismatch != 0u || cert.or_h_lo != 0u || count_mask == 0u) {
      histogram_and_eval_unit_cold_fallback<4, true, Terminal, OrderedGrad>(
          packed_words, row_ids, gradients, scales, ft, histogram, parent_histogram,
          cuts, counts, minima, monotone, bounds, allowed, node_sums, node_cut, inherited,
          candidates, cand_gains, sp, fp, cert, runtime_ord, feature0, features, tid, 256u, local);
      return;
    }
  }

  for (uint idx = tid; idx < 2048u; idx += 256u)
    atomic_store_explicit(local + idx, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint chunk = hp.tasks >> kHistogramPackedShift;
  ulong packed_base = ulong(group / chunk) * hp.rows * chunk + (group % chunk);
  auto mask_shorts = reinterpret_cast<device const ushort*>(packed_words);
  ulong mask_base = packed_missing_plane(hp.rows, hp.cols, chunk) + ulong(group / chunk) * hp.rows;
  uint mask_shift = 4u * (group % chunk);

  for (uint i = ft.begin + tid; i < ft.end; i += 256u) {
    uint row = row_ids[i];
    uint word = packed_words[packed_base + ulong(row) * chunk];
    long g = OrderedGrad ? long(ord_g[i]) : (rounded1 ? long(rounded1[runtime_ord ? i : row]) : group_grads[row].x);
    ulong value = ParentU64 ? (as_type<ulong>(g) | 1ul) : ((as_type<ulong>(g) << count_shift) | 1ul);
    uint4 lo = uint4(uint(value)), hi = uint4(uint(value >> 32));
    uint absent = uint(mask_shorts[mask_base + row]) >> mask_shift;
    uint4 valid = 1u - ((uint4(absent) >> uint4(0, 1, 2, 3)) & 1u);
    lo &= 0u - valid;
    hi &= 0u - valid;
    uint4 codes = select(uint4(tid & 255u), uint4(as_type<uchar4>(word)), valid != 0u);
    uint4 idx = codes + uint4(0u, 256u, 512u, 768u);
    uint4 old;
    #pragma unroll
    for (uint f = 0; f < 4u; ++f)
      old[f] = atomic_fetch_add_explicit(local + idx[f], lo[f], memory_order_relaxed);
    #pragma unroll
    for (uint f = 0; f < 4u; ++f) {
      uint carry = uint(old[f] + lo[f] < old[f]);
      atomic_fetch_add_explicit(local + 1024u + idx[f], hi[f] + carry, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: 8 warps concurrently (warps 0..3 = built, warps 4..7 = derived).
  // Built missing sum is recovered exactly as `built_total - sum(local[f, 0..count-1])`,
  // keeping TG SRAM at EXACTLY 8192 B (4 concurrent TGs/core!).
  bool is_derived = (tid >= 128u);
  uint f = (tid >> 5) & 3u;
  uint lane = tid & 31u;
  if (f >= features) return;
  uint feature = feature0 + f;
  uint count = counts[feature];
  uint node = is_derived ? derived_node : built_node;
  bool open = (allowed[ulong(node) * sp.cols + feature] != 0);

  auto local_u = reinterpret_cast<threadgroup const uint*>(local);
  ulong entries = ulong(sp.cols) * (sp.bins + 1u);
  ulong feat_off = ulong(feature) * (sp.bins + 1u);
  ulong parent_bin_base = ulong(parent_node) * entries + feat_off;
  auto parent_u64 = reinterpret_cast<device const ulong*>(parent_histogram);

  uint u64_cb = ParentU64 ? (((scr.inherit >> 8) & 0xffu) ? ((scr.inherit >> 8) & 0xffu) : sp.padding2) : 0u;
  uint node_mask = ParentU64 ? (u64_cb ? ((1u << u64_cb) - 1u)
                                       : ((1u << (32u - clz(max(node_counts[node], 1u)))) - 1u))
                             : count_mask;

  ulong sum_present_u64 = 0ul;
  for (uint bin = lane; bin < count; bin += 32u) {
    uint lidx = f * 256u + bin;
    sum_present_u64 += as_type<ulong>(uint2(local_u[lidx], local_u[1024u + lidx]));
  }
  #pragma unroll
  for (ushort d = 16; d > 0; d >>= 1)
    sum_present_u64 += as_type<ulong>(simd_shuffle_xor(as_type<uint2>(sum_present_u64), d));

  ulong node_miss_u64 = 0ul;
  long2 node_miss(0);
  if (ParentU64) {
    ulong built_total_u64 = as_type<ulong>(node_sums[built_node].x) | ulong(ft.end - ft.begin);
    ulong built_miss_packed = built_total_u64 - sum_present_u64;
    node_miss_u64 = is_derived ? (parent_u64[parent_bin_base + sp.bins] - built_miss_packed) : built_miss_packed;
    node_miss = fused_eval_unpack_u64(node_miss_u64, node_mask, unit_h);
  } else {
    uint pcnt = uint(sum_present_u64) & count_mask;
    long pg = as_type<long>(sum_present_u64 - ulong(pcnt)) >> count_shift;
    long2 built_present = as_type<long2>(uint4(as_type<uint2>(pg), 0u, pcnt * unit_hi));
    long2 built_miss = node_sums[built_node] - built_present;
    node_miss = is_derived ? (screen_load_bin(parent_histogram, (parent_bin_base + sp.bins) * 4ul) - built_miss)
                           : built_miss;
  }

  ScreenFastScale fs = make_screen_fast_scale(scale, sp);
  fused_eval_phase2_sibling<Terminal, true, true, ParentU64>(
      local_u, histogram, parent_histogram, cuts, minima, monotone, bounds,
      node_sums, node_cut, inherited, candidates, cand_gains,
      f, feature, count, node, is_derived, parent_node, 1024u, ft.gain[uint(is_derived)], open,
      node_miss, node_miss_u64, scale, fs, cert, 0u, count_mask, count_shift, unit_hi, unit_h,
      node_mask, sp, scr, lane);
}

// 3. Single-Pass Direct Fused w4_packed General Dense (16 KiB TG SRAM = 2 TGs/core, 256 thr).
// Handles binary:logistic, multi:softprob/softmax (abs_mode 0, 1, 2, 3/i32hi), and subsample!
// Warps 0..3 evaluate `built` and Warps 4..7 evaluate `derived` concurrently!
template <bool Terminal, bool OrderedGrad>
inline void histogram_and_eval_w4_packed_body(
    device const uint* packed_words, device const uint* row_ids,
    device const long2* gradients, device const float2* scales,
    device const FusedHistTask* fused_tasks, device uint* histogram,
    device const uint* parent_histogram, device const float* cuts,
    device const uint* counts, device const float* minima,
    device const int* monotone, device const float2* bounds,
    device const uchar* allowed, device const long2* node_sums,
    device atomic_uint* node_cut, device const Split* inherited,
    device Split* candidates, device float* cand_gains,
    constant SplitParams& sp, constant FusedHistEvalParams& fp,
    uint block, uint blocks, uint tid, threadgroup atomic_uint* local) {
  constant HistParams& hp = fp.hp;
  constant ScreenParams& scr = fp.scr;
  uint groups = (hp.cols + 3u) >> 2;
  uint pairs = max(blocks / groups, 1u);
  uint pair_slot = block % pairs;
  uint group = block / pairs;
  device const FusedHistTask& ft = fused_tasks[pair_slot];
  uint feature0 = group * 4u;
  uint features = min(4u, hp.cols - feature0);
  uint parent_node = ft.parent, built_node = ft.built, derived_node = built_node ^ 1u;
  float2 scale = scales[sp.group];

  if (ft.gain[0].lo == INFINITY && ft.gain[1].lo == INFINITY) {
    if (tid < 2u * features) {
      uint side = tid >= features ? 1u : 0u;
      uint f = side ? (tid - features) : tid;
      uint node = side ? derived_node : built_node;
      uint feature = feature0 + f;
      ulong cand_idx = ulong(node) * sp.cols + feature;
      if (feature == 0u)
        fused_eval_store_default_leaf(candidates, cand_gains, cand_idx, node_sums[node],
                                      scale, bounds[node], inherited, node, sp, scr);
      else
        screen_store_losing(candidates, cand_gains, cand_idx, scr.inherit);
    }
    return;
  }

  GradCert cert = reinterpret_cast<device const GradCert*>(scales + hp.groups)[hp.group];
  bool runtime_ord = !OrderedGrad && ((hp.tasks & kHistogramOrderedGradBit) != 0u);
  device const long2* group_grads = (OrderedGrad || runtime_ord) ? gradients : (gradients + ulong(hp.group) * hp.rows);
  auto rounded1 = (!OrderedGrad && !runtime_ord && cert.has_rounded_plane == 1u) ?
      reinterpret_cast<device const float*>(gradients + ulong(hp.rows) * hp.groups) + ulong(hp.group) * hp.rows :
      nullptr;
  auto rounded2 = (OrderedGrad || runtime_ord) ?
      reinterpret_cast<device const float2*>(gradients) :
      (cert.has_rounded_plane == 2u ?
          reinterpret_cast<device const float2*>(gradients + ulong(hp.rows) * hp.groups) + ulong(hp.group) * hp.rows :
          nullptr);

  uint abs_mode = cert.abs_mismatch == 0u ? 1u : (cert.abs_mismatch == 1u ? 2u : 0u);
  uint shift_g = 0u, shift_h = 0u, h_bias = 0u;
  bool h_signed = false;
  if (features == 4u && abs_mode == 0u && (hp.tasks & kHistogramI32Hi) != 0u) {
    ulong or_g = (ulong(cert.or_g_hi) << 32) | ulong(cert.or_g_lo);
    ulong max_g = (ulong(cert.max_g_hi) << 32) | ulong(cert.max_g_lo);
    ulong or_h = (ulong(cert.or_h_hi) << 32) | ulong(cert.or_h_lo);
    ulong max_h = (ulong(cert.max_h_hi) << 32) | ulong(cert.max_h_lo);
    shift_g = or_g ? uint(63 - clz(or_g & (0ul - or_g))) : 0u;
    shift_h = or_h ? uint(63 - clz(or_h & (0ul - or_h))) : 0u;
    h_signed = (cert.or_h_hi & 0x80000000u) != 0u;
    if ((max_g >> shift_g) <= 0x7ffffffful &&
        (max_h >> shift_h) <= (h_signed ? 0x7ffffffful : 0xfffffffful)) {
      abs_mode = 3u;
      h_bias = h_signed ? 0x80000000u : 0u;
    }
  }
  uint g_init = abs_mode == 3u ? 0x80000000u : 0u;
  uint h_init = abs_mode == 3u ? h_bias : 0u;
  for (uint idx = tid; idx < 4096u; idx += 256u) {
    uint init = idx < 1024u ? g_init : (idx < 2048u ? h_init : 0u);
    atomic_store_explicit(local + idx, init, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint chunk = hp.tasks >> kHistogramPackedShift;
  ulong packed_base = ulong(group / chunk) * hp.rows * chunk + (group % chunk);

  if (features == 4u) {
    if (abs_mode == 3u) {
      uint i = ft.begin + tid;
      if (i < ft.end) {
        uint row = row_ids[i];
        uint w0 = packed_words[packed_base + ulong(row) * chunk];
        long2 v0 = histogram_load_grad2_mode<OrderedGrad>(group_grads, rounded2, row, i, runtime_ord);
        for (;;) {
          uint next_i = i + 256u;
          uint next_w = 0u;
          long2 next_v(0);
          if (next_i < ft.end) {
            uint next_row = row_ids[next_i];
            next_w = packed_words[packed_base + ulong(next_row) * chunk];
            next_v = histogram_load_grad2_mode<OrderedGrad>(group_grads, rounded2, next_row, next_i, runtime_ord);
          }
          int gs = int(v0.x >> shift_g);
          long hs = v0.y >> shift_h;
          histogram_soa_add_pair4_i32hi(local, w0, gs, uint(hs), h_signed ? uint(hs >> 32) : 0u);
          if (next_i >= ft.end) break;
          i = next_i; w0 = next_w; v0 = next_v;
        }
      }
    } else if (abs_mode == 1u) {
      for (uint i = ft.begin + tid; i < ft.end; i += 256u) {
        uint row = row_ids[i];
        uint w = packed_words[packed_base + ulong(row) * chunk];
        long g = histogram_load_grad_x_mode<OrderedGrad>(group_grads, rounded1, rounded2, row, i, runtime_ord, true);
        histogram_soa_add_side4(local, w, g < 0 ? 1024u : 0u, as_type<ulong>(g));
      }
    } else if (abs_mode == 2u) {
      for (uint i = ft.begin + tid; i < ft.end; i += 256u) {
        uint row = row_ids[i];
        uint w = packed_words[packed_base + ulong(row) * chunk];
        long2 v = histogram_load_grad2_mode<OrderedGrad>(group_grads, rounded2, row, i, runtime_ord);
        histogram_soa_add_doubled4(local, w, v);
      }
    } else {
      for (uint i = ft.begin + tid; i < ft.end; i += 256u) {
        uint row = row_ids[i];
        uint w = packed_words[packed_base + ulong(row) * chunk];
        uint4 p0 = as_type<uint4>(histogram_load_grad2_mode<OrderedGrad>(group_grads, rounded2, row, i, runtime_ord));
        histogram_soa_add_pair4(local, w, p0);
      }
    }
  } else {
    for (uint i = ft.begin + tid; i < ft.end; i += 256u) {
      uint row = row_ids[i];
      uint word = packed_words[packed_base + ulong(row) * chunk];
      if (abs_mode == 1u) {
        long g = histogram_load_grad_x_mode<OrderedGrad>(group_grads, rounded1, rounded2, row, i, runtime_ord, true);
        uint side = g < 0 ? 1024u : 0u;
        uint2 bits = as_type<uint2>(as_type<ulong>(g));
        for (uint f = 0; f < features; ++f, word >>= 8) {
          uint idx = f * 256u + (word & 255u);
          uint o = atomic_fetch_add_explicit(local + side + idx, bits.x, memory_order_relaxed);
          atomic_fetch_add_explicit(local + 2048u + side + idx, bits.y + uint(o + bits.x < o), memory_order_relaxed);
        }
      } else if (abs_mode == 2u) {
        long2 v = histogram_load_grad2_mode<OrderedGrad>(group_grads, rounded2, row, i, runtime_ord);
        ulong h = as_type<ulong>(v.y);
        ulong ag = v.x < 0 ? (0ul - as_type<ulong>(v.x)) : as_type<ulong>(v.x);
        ulong main_v = h + ag, other_v = h - ag;
        uint side = v.x < 0 ? 1024u : 0u;
        uint2 mb = as_type<uint2>(main_v), ob = as_type<uint2>(other_v);
        for (uint f = 0; f < features; ++f, word >>= 8) {
          uint idx = f * 256u + (word & 255u);
          if (main_v) {
            uint o = atomic_fetch_add_explicit(local + side + idx, mb.x, memory_order_relaxed);
            atomic_fetch_add_explicit(local + 2048u + side + idx, mb.y + uint(o + mb.x < o), memory_order_relaxed);
          }
          if (other_v) {
            uint o = atomic_fetch_add_explicit(local + (side ^ 1024u) + idx, ob.x, memory_order_relaxed);
            atomic_fetch_add_explicit(local + 2048u + (side ^ 1024u) + idx, ob.y + uint(o + ob.x < o), memory_order_relaxed);
          }
        }
      } else {
        uint4 vb = as_type<uint4>(histogram_load_grad2_mode<OrderedGrad>(group_grads, rounded2, row, i, runtime_ord));
        for (uint f = 0; f < features; ++f, word >>= 8) {
          uint idx = f * 256u + (word & 255u);
          uint og = atomic_fetch_add_explicit(local + idx, vb.x, memory_order_relaxed);
          atomic_fetch_add_explicit(local + 2048u + idx, vb.y + uint(og + vb.x < og), memory_order_relaxed);
          uint oh = atomic_fetch_add_explicit(local + 1024u + idx, vb.z, memory_order_relaxed);
          atomic_fetch_add_explicit(local + 3072u + idx, vb.w + uint(oh + vb.z < oh), memory_order_relaxed);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: 8 warps concurrently (warps 0..3 = built, warps 4..7 = derived).
  bool is_derived = (tid >= 128u);
  uint f = (tid >> 5) & 3u;
  uint lane = tid & 31u;
  if (f >= features) return;
  uint feature = feature0 + f;
  uint count = counts[feature];
  uint node = is_derived ? derived_node : built_node;
  bool open = (allowed[ulong(node) * sp.cols + feature] != 0);
  auto local_u = reinterpret_cast<threadgroup const uint*>(local);
  ScreenFastScale fs = make_screen_fast_scale(scale, sp);

  fused_eval_phase2_sibling<Terminal, false, false, false>(
      local_u, histogram, parent_histogram, cuts, minima, monotone, bounds,
      node_sums, node_cut, inherited, candidates, cand_gains,
      f, feature, count, node, is_derived, parent_node, 1024u, ft.gain[uint(is_derived)], open,
      long2(0), 0ul, scale, fs, cert, abs_mode, shift_g, shift_h, h_bias, 0ul,
      0u, sp, scr, lane);
}

// 21-buffer Single-Pass Direct Fused ABI (zero survivors[], zero exact_pairs[], zero fused_state).
#define FUSED_HIST_EVAL_ARGS \
    device const uint* packed_words [[buffer(0)]], device const uint* row_ids [[buffer(1)]], \
    device const long2* gradients [[buffer(2)]], device const float2* scales [[buffer(3)]], \
    device const FusedHistTask* fused_tasks [[buffer(4)]], device uint* histogram [[buffer(5)]], \
    device const uint* parent_histogram [[buffer(6)]], device const float* cuts [[buffer(7)]], \
    device const uint* counts [[buffer(8)]], device const float* minima [[buffer(9)]], \
    device const int* monotone [[buffer(10)]], device const float2* bounds [[buffer(11)]], \
    device const uchar* allowed [[buffer(12)]], device const long2* node_sums [[buffer(13)]], \
    device atomic_uint* node_cut [[buffer(14)]], device const Split* inherited [[buffer(15)]], \
    device Split* candidates [[buffer(16)]], device float* cand_gains [[buffer(17)]], \
    device const uint* node_counts [[buffer(18)]], constant SplitParams& sp [[buffer(19)]], \
    constant FusedHistEvalParams& fp [[buffer(20)]], \
    uint block [[threadgroup_position_in_grid]], uint blocks [[threadgroups_per_grid]], \
    uint tid [[thread_index_in_threadgroup]]

#define FUSED_EVAL_W8_KERNEL(name, term, u64, ord) \
  kernel void name(FUSED_HIST_EVAL_ARGS) { \
    threadgroup atomic_uint local[4 * 1024]; \
    histogram_and_eval_w8_unit_body<term, u64, ord>( \
        packed_words, row_ids, gradients, scales, fused_tasks, histogram, parent_histogram, \
        cuts, counts, minima, monotone, bounds, allowed, node_sums, node_cut, inherited, \
        candidates, cand_gains, node_counts, sp, fp, block, blocks, tid, local); \
  }

#define FUSED_EVAL_W4_MASK_KERNEL(name, term, u64, ord) \
  kernel void name(FUSED_HIST_EVAL_ARGS) { \
    threadgroup atomic_uint local[2 * 1024]; \
    histogram_and_eval_w4_mask_unit_body<term, u64, ord>( \
        packed_words, row_ids, gradients, scales, fused_tasks, histogram, parent_histogram, \
        cuts, counts, minima, monotone, bounds, allowed, node_sums, node_cut, inherited, \
        candidates, cand_gains, node_counts, sp, fp, block, blocks, tid, local); \
  }

#define FUSED_EVAL_W4_PACKED_KERNEL(name, term, ord) \
  kernel void name(FUSED_HIST_EVAL_ARGS) { \
    threadgroup atomic_uint local[4 * 1024]; \
    histogram_and_eval_w4_packed_body<term, ord>( \
        packed_words, row_ids, gradients, scales, fused_tasks, histogram, parent_histogram, \
        cuts, counts, minima, monotone, bounds, allowed, node_sums, node_cut, inherited, \
        candidates, cand_gains, sp, fp, block, blocks, tid, local); \
  }

// Terminal Single-Pass Direct Fused Kernels (zero built DRAM write/read!)
FUSED_EVAL_W8_KERNEL(histogram_and_eval_w8_packed_unit_term, true, false, false)
FUSED_EVAL_W8_KERNEL(histogram_and_eval_w8_packed_unit_term_u64, true, true, false)
FUSED_EVAL_W8_KERNEL(histogram_and_eval_w8_packed_unit_term_ord, true, false, true)
FUSED_EVAL_W8_KERNEL(histogram_and_eval_w8_packed_unit_term_u64_ord, true, true, true)

FUSED_EVAL_W4_MASK_KERNEL(histogram_and_eval_w4_packed_mask_unit_term, true, false, false)
FUSED_EVAL_W4_MASK_KERNEL(histogram_and_eval_w4_packed_mask_unit_term_u64, true, true, false)
FUSED_EVAL_W4_MASK_KERNEL(histogram_and_eval_w4_packed_mask_unit_term_ord, true, false, true)
FUSED_EVAL_W4_MASK_KERNEL(histogram_and_eval_w4_packed_mask_unit_term_u64_ord, true, true, true)

FUSED_EVAL_W4_PACKED_KERNEL(histogram_and_eval_w4_packed_term, true, false)
FUSED_EVAL_W4_PACKED_KERNEL(histogram_and_eval_w4_packed_term_ord, true, true)

// Non-Terminal Single-Pass Direct Fused Kernels (writes built & derived histograms + emits Split/cand_gains!)
FUSED_EVAL_W8_KERNEL(histogram_and_eval_w8_packed_unit_sub, false, false, false)
FUSED_EVAL_W8_KERNEL(histogram_and_eval_w8_packed_unit_sub_u64, false, true, false)
FUSED_EVAL_W8_KERNEL(histogram_and_eval_w8_packed_unit_sub_ord, false, false, true)
FUSED_EVAL_W8_KERNEL(histogram_and_eval_w8_packed_unit_sub_u64_ord, false, true, true)

FUSED_EVAL_W4_MASK_KERNEL(histogram_and_eval_w4_packed_mask_unit_sub, false, false, false)
FUSED_EVAL_W4_MASK_KERNEL(histogram_and_eval_w4_packed_mask_unit_sub_u64, false, true, false)
FUSED_EVAL_W4_MASK_KERNEL(histogram_and_eval_w4_packed_mask_unit_sub_ord, false, false, true)
FUSED_EVAL_W4_MASK_KERNEL(histogram_and_eval_w4_packed_mask_unit_sub_u64_ord, false, true, true)

FUSED_EVAL_W4_PACKED_KERNEL(histogram_and_eval_w4_packed_sub, false, false)
FUSED_EVAL_W4_PACKED_KERNEL(histogram_and_eval_w4_packed_sub_ord, false, true)

#undef FUSED_EVAL_W4_PACKED_KERNEL
#undef FUSED_EVAL_W4_MASK_KERNEL
#undef FUSED_EVAL_W8_KERNEL
#undef FUSED_HIST_EVAL_ARGS
