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

inline long2 fused_load_local_bin(threadgroup atomic_uint* local, threadgroup atomic_uint* local_counts,
                                  uint f, uint b, uint bins, bool unit_active, bool abs_active, long unit) {
  uint idx = f * bins + b;
  if (unit_active) {
    long g = load64(local + idx * 2u);
    ulong cnt = ulong(atomic_load_explicit(local_counts + idx, memory_order_relaxed));
    return long2(g, as_type<long>(cnt * as_type<ulong>(unit)));
  }
  uint off = idx * 4u;
  if (abs_active) {
    long g = load64(local + off);
    long nsum = load64(local + off + 2u);
    return long2(g, as_type<long>(as_type<ulong>(g) + (as_type<ulong>(nsum) << 1)));
  }
  return long2(load64(local + off), load64(local + off + 2u));
}

inline void fused_stage_chunk(uint f_mask, uint bin, uint f_class, float f_hi, long2 left,
                              long2 total_int, float2 scale, float parent_lo, float parent_hi,
                              constant SplitParams& sp, thread float& best_lower, thread float& cutoff,
                              uint lane, thread uint& held_bin, thread float& held_hi,
                              thread long2& held_left, thread uint& surv_n, thread bool& overflow) {
  if (!f_mask || overflow) return;
  uint add_n = popcount(f_mask);
  if (surv_n + add_n > 32) {
    uint keep_mask = uint(simd_vote::vote_t(simd_ballot((lane < surv_n) && (held_hi >= cutoff))));
    uint new_n = popcount(keep_mask);
    if (new_n + add_n > 32) {
      float t_lo = -INFINITY;
      if (lane < surv_n && held_hi >= cutoff) {
        float lo = 0, hi = 0;
        uint cls = screen_candidate_tight(held_left, total_int - held_left, scale, parent_lo, parent_hi, sp, lo, hi);
        if (cls == kScreenValid) { held_hi = hi; t_lo = lo; }
        else if (cls == kScreenInvalid) { held_hi = -INFINITY; }
      }
      if ((f_mask & (1u << lane)) != 0) {
        float lo = 0, hi = 0;
        uint cls = screen_candidate_tight(left, total_int - left, scale, parent_lo, parent_hi, sp, lo, hi);
        if (cls == kScreenValid) { f_class = kScreenValid; f_hi = hi; t_lo = max(t_lo, lo); }
        else if (cls == kScreenInvalid) { f_class = kScreenInvalid; f_hi = -INFINITY; }
        else { f_class = kScreenUncertain; }
      }
      float max_tlo = simd_max(t_lo);
      if (max_tlo > best_lower) {
        best_lower = max_tlo;
        if (best_lower > -INFINITY) cutoff = max(cutoff, screen_safe_cutoff(best_lower));
      }
      keep_mask = uint(simd_vote::vote_t(simd_ballot((lane < surv_n) && (held_hi >= cutoff))));
      new_n = popcount(keep_mask);
      bool f_surv2 = ((f_mask & (1u << lane)) != 0) &&
                     ((f_class == kScreenUncertain) || (f_class == kScreenValid && f_hi >= cutoff));
      f_mask = uint(simd_vote::vote_t(simd_ballot(f_surv2)));
      add_n = popcount(f_mask);
    }
    if (new_n + add_n <= 32) {
      uint ksrc = lane < new_n ? screen_select_nth_bit(keep_mask, lane) : 0u;
      held_bin = simd_shuffle(held_bin, ksrc);
      held_hi = simd_shuffle(held_hi, ksrc);
      held_left = screen_shuffle_long2(held_left, ksrc);
      surv_n = new_n;
    }
  }
  if (!f_mask) return;
  if (surv_n + add_n <= 32) {
    uint idx = lane >= surv_n ? lane - surv_n : 0u;
    bool take = (lane >= surv_n) && (idx < add_n);
    uint src = take ? screen_select_nth_bit(f_mask, idx) : 0u;
    uint s_bin = simd_shuffle(bin, src);
    float s_hi = simd_shuffle(f_class == kScreenUncertain ? INFINITY : f_hi, src);
    long2 s_left = screen_shuffle_long2(left, src);
    if (take) { held_bin = s_bin; held_hi = s_hi; held_left = s_left; }
    surv_n += add_n;
  } else {
    overflow = true;
  }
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

inline bool fused_dead_leaf(long2 total_int, float2 scale, constant SplitParams& sp) {
  if (total_int.y <= 0) return true;
  float minimum = fabs(sp.min_child_weight);
  if (minimum <= 0.0f || minimum > 0x1p100f) return false;
  float h_tot = screen_native_magnitude(total_int.y, scale.y);
  if (h_tot >= 0x1p-60f && h_tot <= 0x1p30f) {
    return screen_up_positive(h_tot * (1.0f + 0x1p-18f), 2) < 2.0f * minimum;
  }
  float h_lo, h_hi;
  if (screen_statistic(total_int.y, scale.y, h_lo, h_hi))
    return h_hi < 2.0f * minimum;
  return false;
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
  if (base + n_keep > surv_cap) return true;
  uint rank = simd_prefix_exclusive_sum(uint(keep));
  if (keep) {
    survivors[base + rank] = ScreenSurvivor{node, feature, held_bin, held_hi,
                                            IntPair{held_left.x, held_left.y}};
  }
  return false;
}

template <bool Terminal, bool Unit, bool SkipFirstBin, bool Missing = false>
inline void histogram_and_screen_w4_body(
    device const uint* packed_words, device const uint* row_ids,
    device const long2* gradients, device const float2* scales,
    device const HistTask* fused_tasks, device uint* histogram,
    device const uint* parent_histogram, device const HistSubtract* subtraction,
    device const uint* counts, device const int* monotone,
    device const float2* bounds, device const uchar* allowed,
    device const long2* node_sums, device atomic_uint* node_cut,
    device atomic_uint* fused_state, device ScreenSurvivor* survivors,
    device ScreenExactPair* exact_pairs, constant SplitParams& sp,
    device const uchar* parent_nz_mask, device const uchar* parent_nz_valid,
    device uchar* child_nz_mask, device const uint* node_counts,
    constant FusedHistEvalParams& fp,
    uint block, uint tid, threadgroup atomic_uint* local) {
  constant HistParams& hp = fp.hp;
  constant ScreenParams& scr = fp.scr;
  uint groups = (hp.cols + 3u) >> 2;
  uint pair_slot = block / groups;
  uint group = block - pair_slot * groups;
  HistTask ft = fused_tasks[pair_slot];
  uint feature0 = group * 4u;
  uint features = min(4u, hp.cols - feature0);
  HistSubtract sub = subtraction[ft.node];
  uint parent_node = sub.parent, built_node = sub.built, derived_node = sub.other;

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
  bool unit_active = Unit && !cert.unit_mismatch;
  bool abs_active = !Unit && !cert.abs_mismatch;
  long unit = unit_active ? gradients[ulong(hp.group) * hp.rows].y : 0;
  auto local_counts = local + 2u * (features * hp.bins);
  auto local_miss = local + 3u * 1024u;
  ulong mask_base = 0;
  uint mask_shift = 0;
  auto mask_shorts = reinterpret_cast<device const ushort*>(packed_words);
  ulong entries = ulong(sp.cols) * (sp.bins + 1u);
  auto hist4 = reinterpret_cast<device uint4*>(histogram);
  auto hist_atomic = reinterpret_cast<device atomic_uint*>(histogram);
  if (Missing) {
    uint chunk_m = hp.tasks >> kHistogramPackedShift;
    mask_base = packed_missing_plane(hp.rows, hp.cols, chunk_m) + ulong(group / chunk_m) * hp.rows;
    mask_shift = 4u * (group % chunk_m);
  }

  // Phase 1a (256 threads): clear only active bins [0..count_f-1] (or [1..count_f-1]).
  if (SkipFirstBin && tid == 0) atomic_store_explicit(local + 0, 0u, memory_order_relaxed);
  if (Missing) {
    if (unit_active) {
      if (tid < 16u) atomic_store_explicit(local_miss + tid, 0u, memory_order_relaxed);
    } else if (tid < features) {
      hist4[ulong(built_node) * entries + ulong(feature0 + tid) * (sp.bins + 1u) + sp.bins] = uint4(0);
    }
  }
  for (uint f = 0; f < features; ++f) {
    if (SkipFirstBin && !(p_mask & (1u << f))) continue;
    uint cf = counts4[f];
    if (unit_active) {
      if (tid < cf) {
        uint idx = f * hp.bins + tid;
        atomic_store_explicit(local + idx * 2u, 0u, memory_order_relaxed);
        atomic_store_explicit(local + idx * 2u + 1u, 0u, memory_order_relaxed);
        atomic_store_explicit(local_counts + idx, 0u, memory_order_relaxed);
      }
    } else {
      uint b = SkipFirstBin ? (tid + 1u) : tid;
      if (b < cf) {
        uint off = (f * hp.bins + b) * 4u;
        atomic_store_explicit(local + off + 0u, 0u, memory_order_relaxed);
        atomic_store_explicit(local + off + 1u, 0u, memory_order_relaxed);
        atomic_store_explicit(local + off + 2u, 0u, memory_order_relaxed);
        atomic_store_explicit(local + off + 3u, 0u, memory_order_relaxed);
      }
    }
  }
  if (Missing && !unit_active) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  else threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 1b (256 threads): accumulate built child rows into 16 KiB TG SRAM.
  uint chunk = hp.tasks >> kHistogramPackedShift;
  ulong packed_base = ulong(group / chunk) * hp.rows * chunk + (group % chunk);
  device const long2* group_grads = gradients + ulong(hp.group) * hp.rows;
  if (Missing) {
    ulong2 miss[4] = {ulong2(0), ulong2(0), ulong2(0), ulong2(0)};
    if (unit_active && features == 4 && hp.bins == 256) {
      for (uint i = ft.begin + tid; i < ft.end; i += 256) {
        uint row = row_ids[i];
        uint absent = (uint(mask_shorts[mask_base + row]) >> mask_shift) & 15u;
        uint word = packed_words[packed_base + ulong(row) * chunk];
        ulong bits = as_type<ulong>(reinterpret_cast<device const long*>(group_grads + row)[0]);
        uint lo = uint(bits), hi = uint(bits >> 32);
        if (absent == 0u) {
          uint b0 = word & 255u;
          uint b1 = 256u + ((word >> 8) & 255u);
          uint b2 = 512u + ((word >> 16) & 255u);
          uint b3 = 768u + (word >> 24);
          uint o0 = atomic_fetch_add_explicit(local + b0 * 2u, lo, memory_order_relaxed);
          uint o1 = atomic_fetch_add_explicit(local + b1 * 2u, lo, memory_order_relaxed);
          uint o2 = atomic_fetch_add_explicit(local + b2 * 2u, lo, memory_order_relaxed);
          uint o3 = atomic_fetch_add_explicit(local + b3 * 2u, lo, memory_order_relaxed);
          atomic_fetch_add_explicit(local + b0 * 2u + 1u, hi + uint(o0 + lo < o0), memory_order_relaxed);
          atomic_fetch_add_explicit(local + b1 * 2u + 1u, hi + uint(o1 + lo < o1), memory_order_relaxed);
          atomic_fetch_add_explicit(local + b2 * 2u + 1u, hi + uint(o2 + lo < o2), memory_order_relaxed);
          atomic_fetch_add_explicit(local + b3 * 2u + 1u, hi + uint(o3 + lo < o3), memory_order_relaxed);
          atomic_fetch_add_explicit(local_counts + b0, 1u, memory_order_relaxed);
          atomic_fetch_add_explicit(local_counts + b1, 1u, memory_order_relaxed);
          atomic_fetch_add_explicit(local_counts + b2, 1u, memory_order_relaxed);
          atomic_fetch_add_explicit(local_counts + b3, 1u, memory_order_relaxed);
        } else {
          #pragma unroll
          for (uint f = 0; f < 4u; ++f) {
            if ((absent >> f) & 1u) {
              miss[f] += ulong2(bits, 1ul);
            } else {
              uint b = f * 256u + ((word >> (8u * f)) & 255u);
              uint o = atomic_fetch_add_explicit(local + b * 2u, lo, memory_order_relaxed);
              atomic_fetch_add_explicit(local + b * 2u + 1u, hi + uint(o + lo < o), memory_order_relaxed);
              atomic_fetch_add_explicit(local_counts + b, 1u, memory_order_relaxed);
            }
          }
        }
      }
    } else {
      for (uint i = ft.begin + tid; i < ft.end; i += 256) {
        uint row = row_ids[i];
        uint absent = (uint(mask_shorts[mask_base + row]) >> mask_shift) & 15u;
        uint word = packed_words[packed_base + ulong(row) * chunk];
        if (unit_active) {
          long gx = reinterpret_cast<device const long*>(group_grads + row)[0];
          #pragma unroll
          for (uint f = 0; f < 4u; ++f, word >>= 8) {
            if (f >= features) break;
            if ((absent >> f) & 1u) {
              miss[f] += ulong2(as_type<ulong>(gx), 1ul);
            } else {
              uint idx = f * hp.bins + (word & 255u);
              add64(local + idx * 2u, gx);
              atomic_fetch_add_explicit(local_counts + idx, 1u, memory_order_relaxed);
            }
          }
        } else {
          long2 val = group_grads[row];
          #pragma unroll
          for (uint f = 0; f < 4u; ++f, word >>= 8) {
            if (f >= features) break;
            if ((absent >> f) & 1u) {
              miss[f] += as_type<ulong2>(val);
            } else {
              uint off = (f * hp.bins + (word & 255u)) * 4u;
              add64(local + off, val.x);
              add64(local + off + 2u, val.y);
            }
          }
        }
      }
    }
    uint mlane = tid & 31u;
    for (uint f = 0; f < features; ++f) {
      ulong2 val = histogram_missing_reduce(miss[f], mlane);
      if (unit_active) val.y *= as_type<ulong>(unit);
      if (mlane == 0 && (val.x != 0 || val.y != 0)) {
        if (unit_active) {
          add64(local_miss + f * 4u, as_type<long>(val.x));
          add64(local_miss + f * 4u + 2u, as_type<long>(val.y));
        } else {
          ulong moff = (ulong(built_node) * entries + ulong(feature0 + f) * (sp.bins + 1u) + sp.bins) * 4ul;
          add64(hist_atomic + moff, as_type<long>(val.x));
          add64(hist_atomic + moff + 2ul, as_type<long>(val.y));
        }
      }
    }
  } else if (SkipFirstBin) {
    uint word_mask = ((p_mask & 1u) ? 0x000000ffu : 0u) | ((p_mask & 2u) ? 0x0000ff00u : 0u) |
                     ((p_mask & 4u) ? 0x00ff0000u : 0u) | ((p_mask & 8u) ? 0xff000000u : 0u);
    uint thread_nz = 0u;
    for (uint i = ft.begin + tid; i < ft.end; i += 256u) {
      uint row = row_ids[i];
      uint word = packed_words[packed_base + ulong(row) * chunk] & word_mask;
      if (!word) continue;
      if (abs_active) {
        long gx = reinterpret_cast<device const long*>(group_grads + row)[0];
        bool neg = gx < 0;
        long ng = neg ? as_type<long>(0ul - as_type<ulong>(gx)) : 0;
        #pragma unroll
        for (uint f = 0; f < 4; ++f, word >>= 8) {
          uint bin = word & 255u;
          if (!bin) continue;
          thread_nz |= (1u << f);
          uint off = (f * hp.bins + bin) * 4u;
          add64(local + off, gx);
          if (neg) add64(local + off + 2u, ng);
        }
      } else {
        long2 val = group_grads[row];
        #pragma unroll
        for (uint f = 0; f < 4; ++f, word >>= 8) {
          uint bin = word & 255u;
          if (!bin) continue;
          thread_nz |= (1u << f);
          uint off = (f * hp.bins + bin) * 4u;
          add64(local + off, val.x);
          add64(local + off + 2u, val.y);
        }
      }
    }
    uint warp_nz = simd_or(thread_nz);
    if ((tid & 31) == 0 && warp_nz)
      atomic_fetch_or_explicit(local + 0, warp_nz, memory_order_relaxed);
  } else if (unit_active && features == 4 && hp.bins == 256) {
    for (uint i = ft.begin + tid; i < ft.end; i += 256) {
      uint row = row_ids[i];
      uint word = packed_words[packed_base + ulong(row) * chunk];
      ulong bits = as_type<ulong>(reinterpret_cast<device const long*>(group_grads + row)[0]);
      uint lo = uint(bits), hi = uint(bits >> 32);
      uint b0 = word & 255u;
      uint b1 = 256u + ((word >> 8) & 255u);
      uint b2 = 512u + ((word >> 16) & 255u);
      uint b3 = 768u + (word >> 24);
      uint o0 = atomic_fetch_add_explicit(local + b0 * 2u, lo, memory_order_relaxed);
      uint o1 = atomic_fetch_add_explicit(local + b1 * 2u, lo, memory_order_relaxed);
      uint o2 = atomic_fetch_add_explicit(local + b2 * 2u, lo, memory_order_relaxed);
      uint o3 = atomic_fetch_add_explicit(local + b3 * 2u, lo, memory_order_relaxed);
      atomic_fetch_add_explicit(local + b0 * 2u + 1u, hi + uint(o0 + lo < o0), memory_order_relaxed);
      atomic_fetch_add_explicit(local + b1 * 2u + 1u, hi + uint(o1 + lo < o1), memory_order_relaxed);
      atomic_fetch_add_explicit(local + b2 * 2u + 1u, hi + uint(o2 + lo < o2), memory_order_relaxed);
      atomic_fetch_add_explicit(local + b3 * 2u + 1u, hi + uint(o3 + lo < o3), memory_order_relaxed);
      atomic_fetch_add_explicit(local_counts + b0, 1u, memory_order_relaxed);
      atomic_fetch_add_explicit(local_counts + b1, 1u, memory_order_relaxed);
      atomic_fetch_add_explicit(local_counts + b2, 1u, memory_order_relaxed);
      atomic_fetch_add_explicit(local_counts + b3, 1u, memory_order_relaxed);
    }
  } else {
    for (uint i = ft.begin + tid; i < ft.end; i += 256) {
      uint row = row_ids[i];
      uint word = packed_words[packed_base + ulong(row) * chunk];
      if (unit_active) {
        long gx = reinterpret_cast<device const long*>(group_grads + row)[0];
        #pragma unroll
        for (uint f = 0; f < 4; ++f, word >>= 8) {
          if (f >= features) break;
          uint idx = f * hp.bins + (word & 255u);
          add64(local + idx * 2u, gx);
          atomic_fetch_add_explicit(local_counts + idx, 1u, memory_order_relaxed);
        }
      } else if (abs_active) {
        long gx = reinterpret_cast<device const long*>(group_grads + row)[0];
        bool neg = gx < 0;
        long ng = neg ? as_type<long>(0ul - as_type<ulong>(gx)) : 0;
        #pragma unroll
        for (uint f = 0; f < 4; ++f, word >>= 8) {
          if (f >= features) break;
          uint off = (f * hp.bins + (word & 255u)) * 4u;
          add64(local + off, gx);
          if (neg) add64(local + off + 2u, ng);
        }
      } else {
        long2 val = group_grads[row];
        #pragma unroll
        for (uint f = 0; f < 4; ++f, word >>= 8) {
          if (f >= features) break;
          uint off = (f * hp.bins + (word & 255u)) * 4u;
          add64(local + off, val.x);
          add64(local + off + 2u, val.y);
        }
      }
    }
  }
  if (Missing && !unit_active) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  else threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: 8 concurrent warps (warps 0..3 = built, warps 4..7 = derived).
  bool is_derived = (tid >= 128u);
  uint f = (tid >> 5) & 3u;
  uint lane = tid & 31u;
  if (f >= features) return;
  uint feature = feature0 + f;
  uint count = counts4[f];
  uint all_nz = SkipFirstBin ? atomic_load_explicit(local + 0, memory_order_relaxed) : 0xfu;
  bool has_nz = !SkipFirstBin || ((all_nz & (1u << f)) != 0);

  uint node = is_derived ? derived_node : built_node;
  long2 total_int = node_sums[node];
  ulong feat_off = ulong(feature) * (sp.bins + 1u);
  ulong out_bin_base = ulong(node) * entries + feat_off;
  ulong parent_word_base = (ulong(parent_node) * entries + feat_off) * 4ul;
  long2 node_miss(0);
  if (Missing) {
    long2 built_miss = unit_active ?
        long2(load64(local_miss + f * 4u), load64(local_miss + f * 4u + 2u)) :
        screen_load_bin(histogram, (ulong(built_node) * entries + feat_off + sp.bins) * 4ul);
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
  bool dead = fused_dead_leaf(total_int, scale, sp);
  // A dead leaf (H < 2 * min_child_weight or H <= 0) has no valid split and
  // can never expand, so no child ever reads its histogram.
  if (dead) return;
  bool open = (allowed[index] != 0);

  bool node_cut_enabled = scr.node_cut != 0;
  device atomic_uint* cell = node_cut_enabled ? node_cut + scr.cut_offset + node : node_cut;
  uint observed_key = 0;
  float cutoff = -INFINITY;
  if (node_cut_enabled) {
    if (lane == 0) observed_key = atomic_load_explicit(cell, memory_order_relaxed);
    observed_key = simd_broadcast(observed_key, 0);
    if (observed_key) cutoff = screen_safe_cutoff(screen_decode_key(observed_key));
  }
  float2 node_bounds = bounds[node];
  float parent_lo = 0, parent_hi = 0;
  bool screen = open &&
                !(as_type<uint>(sp.reg_alpha) & 0x7fffffffu) &&
                !(as_type<uint>(sp.max_delta_step) & 0x7fffffffu) &&
                isfinite(sp.reg_lambda) && monotone[feature] == 0 &&
                as_type<uint>(node_bounds.x) == 0xff800000u &&
                as_type<uint>(node_bounds.y) == 0x7f800000u &&
                screen_parent_gain_tight(total_int, scale, sp, parent_lo, parent_hi);
  ScreenFastScale fs = make_screen_fast_scale(scale, sp);
  uint held_bin = 0;
  float held_hi = -INFINITY;
  long2 held_left(0);
  uint surv_n = 0;
  bool overflow = open && !screen;
  float best_lower = -INFINITY;
  long2 node_bin0(0);

  if (SkipFirstBin) {
    // Both built and derived stream top-down over bins 1..count-1 and derive bin 0
    // independently from total_int - suffix_carry (zero dependency between warps!).
    uint n_nz = count > 1u ? (count - 1u) : 0u;
    uint n_chunks = (n_nz + 31u) >> 5;
    long2 suffix_carry(0);
    bool any_h_nz = false;
    for (uint ci = n_chunks; ci-- > 0;) {
      uint s = (ci << 5) + lane;
      bool in_range = s < n_nz;
      uint bin = s + 1u;
      long2 v(0);
      if (in_range) {
        long2 bv = has_nz ? fused_load_local_bin(local, local_counts, f, bin, hp.bins,
                                                 unit_active, abs_active, unit) : long2(0);
        v = is_derived ? (screen_load_bin(parent_histogram, parent_word_base + ulong(bin) * 4ul) - bv) : bv;
        if (!Terminal) hist4[out_bin_base + bin] = as_type<uint4>(v);
      }
      if (in_range && v.y != 0) any_h_nz = true;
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
        f_class = screen_candidate_fast<true>(left, right, scale, fs, parent_lo, parent_hi, sp, lo, hi);
        if (f_class == kScreenValid) { f_hi = hi; lane_lo = lo; }
      }
      float chunk_lo = simd_max(lane_lo);
      if (chunk_lo > best_lower) {
        best_lower = chunk_lo;
        if (best_lower > -INFINITY) cutoff = max(cutoff, screen_safe_cutoff(best_lower));
      }
      bool f_surv = (f_class == kScreenUncertain) || (f_class == kScreenValid && f_hi >= cutoff);
      uint f_mask = uint(simd_vote::vote_t(simd_ballot(f_surv)));
      fused_stage_chunk(f_mask, bin, f_class, f_hi, left, total_int, scale, parent_lo, parent_hi,
                        sp, best_lower, cutoff, lane, held_bin, held_hi, held_left, surv_n, overflow);
    }
    node_bin0 = total_int - suffix_carry;
    if (!Terminal) {
      bool warp_any_h = simd_any(any_h_nz);
      if (lane == 0) {
        bool out_nz = (abs_active || (unit_active && unit > 0)) ? warp_any_h : true;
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
        f0_class = screen_candidate_fast<true>(node_bin0, suffix_carry, scale, fs, parent_lo, parent_hi, sp, lo, hi);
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
    long2 carry(0);
    for (uint base = 0; base < count; base += 32) {
      uint bin = base + lane;
      bool in_range = bin < count;
      long2 v(0);
      if (in_range) {
        long2 bv = fused_load_local_bin(local, local_counts, f, bin, hp.bins,
                                        unit_active, abs_active, unit);
        v = is_derived ? (screen_load_bin(parent_histogram, parent_word_base + ulong(bin) * 4ul) - bv) : bv;
        if (!Terminal) hist4[out_bin_base + bin] = as_type<uint4>(v);
      }
      if (!open || overflow) continue;
      bool nonzero = (v.x != 0 || v.y != 0);
      uint nz_mask = uint(simd_vote::vote_t(simd_ballot(nonzero)));
      if (!nz_mask && base > 0 && (!Missing || !has_missing || base + 32 < count)) continue;
      long2 pfx = histogram_prefix(v, lane);
      long2 left = carry + pfx;
      carry = histogram_broadcast(left, 31);
      bool forward = in_range && (nonzero || bin == 0);
      uint f_class = kScreenInvalid;
      float f_hi = 0, lane_lo = -INFINITY;
      if (forward) {
        float lo = 0, hi = 0;
        f_class = screen_candidate_fast<true>(left, total_int - left, scale, fs, parent_lo, parent_hi, sp, lo, hi);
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
          b_class = screen_candidate_fast<true>(total_int - b_right, b_right, scale, fs, parent_lo, parent_hi, sp, lo, hi);
          if (b_class == kScreenValid) { b_hi = hi; lane_lo = max(lane_lo, lo); }
        }
      }
      float chunk_lo = simd_max(lane_lo);
      if (chunk_lo > best_lower) {
        best_lower = chunk_lo;
        if (best_lower > -INFINITY) cutoff = max(cutoff, screen_safe_cutoff(best_lower));
      }
      bool f_surv = (f_class == kScreenUncertain) || (f_class == kScreenValid && f_hi >= cutoff);
      uint f_mask = uint(simd_vote::vote_t(simd_ballot(f_surv)));
      fused_stage_chunk(f_mask, bin, f_class, f_hi, left, total_int, scale, parent_lo, parent_hi,
                        sp, best_lower, cutoff, lane, held_bin, held_hi, held_left, surv_n, overflow);
      if (Missing && has_missing) {
        bool b_surv = (b_class == kScreenUncertain) || (b_class == kScreenValid && b_hi >= cutoff);
        uint b_mask = uint(simd_vote::vote_t(simd_ballot(b_surv)));
        fused_stage_chunk(b_mask, bin | 0x100u, b_class, b_hi, total_int - b_right, total_int, scale,
                          parent_lo, parent_hi, sp, best_lower, cutoff, lane, held_bin, held_hi,
                          held_left, surv_n, overflow);
      }
    }
    if (!Terminal && lane == 0) hist4[out_bin_base + sp.bins] = Missing ? as_type<uint4>(node_miss) : uint4(0);
  }

  if (open) {
    float final_cutoff = fused_publish_cutoff_only(cutoff, best_lower, node_cut_enabled,
                                                   observed_key, cell, lane);
    bool need_exact = fused_emit_survivors(node, feature, final_cutoff, held_bin, held_hi,
                                           held_left, surv_n, overflow, fp.surv_cap,
                                           fused_state, survivors, lane);
    if (need_exact) {
      if (Terminal) {
        for (uint b = lane; b < count; b += 32) {
          long2 v;
          if (SkipFirstBin && b == 0) {
            v = node_bin0;
          } else {
            long2 bv = has_nz ? fused_load_local_bin(local, local_counts, f, b, hp.bins,
                                                     unit_active, abs_active, unit) : long2(0);
            v = is_derived ? (screen_load_bin(parent_histogram, parent_word_base + ulong(b) * 4ul) - bv) : bv;
          }
          hist4[out_bin_base + b] = as_type<uint4>(v);
        }
        if (lane == 0) hist4[out_bin_base + sp.bins] = Missing ? as_type<uint4>(node_miss) : uint4(0);
      }
      if (lane == 0) {
        uint slot = atomic_fetch_add_explicit(fused_state + 2, 1u, memory_order_relaxed);
        exact_pairs[slot] = ScreenExactPair{node, feature};
      }
    }
  }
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
    uint gid) {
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
  device atomic_uint* best_gain_cell = node_sync + s.node * 2u + 1u;
  uint cur_best = atomic_load_explicit(best_gain_cell, memory_order_relaxed);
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
  float4 node_stats = scr.inherit ?
      screen_inherited_parent<Scorer>(total_int, scale, sp, inherited + s.node / 2, s.node & 1) :
      screen_parent_stats<Scorer>(total_int, scale, sp, node_bounds);
  float w = node_stats.x;
  Split cand = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, node_stats.y, node_stats.z};
  cand.parent_weight = w;
  uint bin = s.bin & 0xffu;
  bool reverse = (s.bin >> 8) != 0;
  float threshold = reverse ? (bin == 0 ? minima[s.feature] : cuts[ulong(s.feature) * sp.bins + bin - 1]) :
                              cuts[ulong(s.feature) * sp.bins + bin];
  screen_exact<Scorer>(cand, left, right, scale, threshold, uint(reverse), s.feature,
                       monotone[s.feature], node_bounds, node_stats.w, sp);
  if (cand.feature < 0 || !(cand.gain > -INFINITY)) return;
  uint gkey = fp32_order_key(cand.gain);
  cur_best = atomic_load_explicit(best_gain_cell, memory_order_relaxed);
  if (gkey < cur_best) return;
  if (gkey > cur_best) {
    atomic_fetch_max_explicit(best_gain_cell, gkey, memory_order_relaxed);
    if (scr.node_cut) {
      uint cut_key = fp32_order_key(screen_safe_cutoff(cand.gain));
      atomic_fetch_max_explicit(node_cut + scr.cut_offset + s.node, cut_key, memory_order_relaxed);
    }
  }
  uint slot = atomic_fetch_add_explicit(fused_state + 1, 1u, memory_order_relaxed);
  if (slot < fp.scored_cap) {
    scored_splits[slot] = cand;
    uint ord = reverse ? (256u + (255u - bin)) : bin;
    uint tie = (s.feature << 10) | ord;
    uint prev = atomic_exchange_explicit(node_sync + s.node * 2u, slot + 1u, memory_order_relaxed);
    scored_meta[slot] = uint2(tie, prev);
  }
}

// Stage 2b: Rare fallback for features that overflowed >32 survivors or !screen.
// Re-screens against final node_cut before running exact binary64 math.
template <uint Scorer>
inline void evaluate_exact_pairs_body(
    device const uint* histogram, device const float2* scales,
    device const float* cuts, device const uint* counts, device const float* minima,
    device const int* monotone, device const float2* bounds,
    device const long2* node_sums, device atomic_uint* node_cut,
    device const Split* inherited,
    device const ScreenExactPair* exact_pairs, device atomic_uint* fused_state,
    device Split* scored_splits, device uint2* scored_meta,
    device atomic_uint* node_sync, constant SplitParams& sp,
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
  float4 node_stats = scr.inherit ?
      screen_inherited_parent<Scorer>(total_int, scale, sp, inherited + node / 2, node & 1) :
      screen_parent_stats<Scorer>(total_int, scale, sp, node_bounds);
  float w = node_stats.x;
  Split initial = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, node_stats.y, node_stats.z};
  initial.parent_weight = w;
  Split best = initial;
  uint order = 0xffffffffu;
  int sign = monotone[feature];
  ulong offset = (ulong(node) * sp.cols + feature) * (sp.bins + 1u) * 4ul;
  long2 miss = screen_load_bin(histogram, offset + ulong(sp.bins) * 4ul);
  bool has_missing = (miss.x != 0 || miss.y != 0);
  long2 present = total_int - miss;
  long2 carry(0);
  for (uint base = 0; base < count; base += 32) {
    uint bin = base + lane;
    bool in_range = bin < count;
    long2 v = in_range ? screen_load_bin(histogram, offset + ulong(bin) * 4ul) : long2(0);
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
        screen_simd_score<Scorer, false>(best, order, held, initial, count, feature, sign,
                                         scale, node_bounds, node_stats.w, cuts, minima, sp);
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
        screen_simd_score<Scorer, false>(best, order, held, initial, count, feature, sign,
                                         scale, node_bounds, node_stats.w, cuts, minima, sp);
      }
    }
  }
  float maximum = simd_max(best.gain);
  uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
  uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
  if (lane == winner && best.feature >= 0 && best.gain > -INFINITY) {
    uint slot = atomic_fetch_add_explicit(fused_state + 1, 1u, memory_order_relaxed);
    if (slot < fp.scored_cap) {
      scored_splits[slot] = best;
      uint tie = (feature << 10) | order;
      uint prev = atomic_exchange_explicit(node_sync + node * 2u, slot + 1u, memory_order_relaxed);
      scored_meta[slot] = uint2(tie, prev);
    }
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
      float4 stats;
      if (scr.inherit) {
        Split source = inherited[node / 2];
        auto sum_g = split_stat_value_bits_fast(total_int.x, scale.x);
        stats = (node & 1) ? float4(source.right_weight, cox_float_result(sum_g), source.right_h, 0)
                           : float4(source.left_weight, cox_float_result(sum_g), source.left_h, 0);
      } else {
        stats = screen_parent_stats<Scorer>(total_int, scale, sp, node_bounds);
      }
      result = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, stats.x, stats.x, stats.y, stats.z};
      result.parent_weight = stats.x;
      best_out[node] = result;
      return;
    }
    uint best_idx = 0xffffffffu, best_tie = 0xffffffffu;
    float best_gain = -INFINITY;
    while (cur != 0u) {
      uint idx = cur - 1u;
      float g = scored_splits[idx].gain;
      uint2 meta = scored_meta[idx];
      if (g > best_gain || (g == best_gain && meta.x < best_tie)) {
        best_gain = g;
        best_tie = meta.x;
        best_idx = idx;
      }
      cur = meta.y;
    }
    result = scored_splits[best_idx];
    if (!Deferred && result.feature >= 0) {
      auto sums = split_parent_sums(long2(result.left_sum.g, result.left_sum.h),
                                    long2(result.right_sum.g, result.right_sum.h), scales[sp.group]);
      result.applied_parent_weight = split_parent_weight(sums, sp.reg_alpha, sp.reg_lambda,
                                                         sp.max_delta_step, bounds[node]);
      result.applied_parent_hessian = cox_float_result(sums.y);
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
    auto sums = split_parent_sums(long2(result.left_sum.g, result.left_sum.h),
                                  long2(result.right_sum.g, result.right_sum.h), scales[sp.group]);
    result.applied_parent_weight = split_parent_weight(sums, sp.reg_alpha, sp.reg_lambda,
                                                       sp.max_delta_step, bounds[node]);
    result.applied_parent_hessian = cox_float_result(sums.y);
  }
  best_out[node] = result;
}

#define FUSED_HIST_SCREEN_ARGS \
    device const uint* packed_words [[buffer(0)]], device const uint* row_ids [[buffer(1)]], \
    device const long2* gradients [[buffer(2)]], device const float2* scales [[buffer(3)]], \
    device const HistTask* fused_tasks [[buffer(4)]], device uint* histogram [[buffer(5)]], \
    device const uint* parent_histogram [[buffer(6)]], device const HistSubtract* subtraction [[buffer(7)]], \
    device const uint* counts [[buffer(8)]], device const int* monotone [[buffer(9)]], \
    device const float2* bounds [[buffer(10)]], device const uchar* allowed [[buffer(11)]], \
    device const long2* node_sums [[buffer(12)]], device atomic_uint* node_cut [[buffer(13)]], \
    device atomic_uint* fused_state [[buffer(14)]], device ScreenSurvivor* survivors [[buffer(15)]], \
    device ScreenExactPair* exact_pairs [[buffer(16)]], constant SplitParams& sp [[buffer(17)]], \
    device const uchar* parent_nz_mask [[buffer(18)]], device const uchar* parent_nz_valid [[buffer(19)]], \
    device uchar* child_nz_mask [[buffer(20)]], device const uint* node_counts [[buffer(21)]], \
    constant FusedHistEvalParams& fp [[buffer(22)]], \
    uint block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define FUSED_HIST_SCREEN_KERNEL(name, terminal, unit, skip_first, missing) \
  kernel void name(FUSED_HIST_SCREEN_ARGS) { \
    threadgroup atomic_uint local[4 * 1024]; \
    histogram_and_screen_w4_body<terminal, unit, skip_first, missing>( \
        packed_words, row_ids, gradients, scales, fused_tasks, histogram, parent_histogram, \
        subtraction, counts, monotone, bounds, allowed, node_sums, node_cut, fused_state, \
        survivors, exact_pairs, sp, parent_nz_mask, parent_nz_valid, child_nz_mask, \
        node_counts, fp, block, tid, local); \
  }

FUSED_HIST_SCREEN_KERNEL(histogram_and_screen_w4_packed_skip_z, false, false, true, false)
FUSED_HIST_SCREEN_KERNEL(histogram_and_screen_w4_packed_skip_z_term, true, false, true, false)
FUSED_HIST_SCREEN_KERNEL(histogram_and_screen_w4_packed_unit, false, true, false, false)
FUSED_HIST_SCREEN_KERNEL(histogram_and_screen_w4_packed_unit_term, true, true, false, false)
FUSED_HIST_SCREEN_KERNEL(histogram_and_screen_w4_packed_mask_unit, false, true, false, true)
FUSED_HIST_SCREEN_KERNEL(histogram_and_screen_w4_packed_mask_unit_term, true, true, false, true)
FUSED_HIST_SCREEN_KERNEL(histogram_and_screen_w4_packed, false, false, false, false)
FUSED_HIST_SCREEN_KERNEL(histogram_and_screen_w4_packed_term, true, false, false, false)

#define SCORE_SURV_ARGS \
    device const ScreenSurvivor* survivors [[buffer(0)]], device atomic_uint* fused_state [[buffer(1)]], \
    device const float2* scales [[buffer(2)]], device const float* cuts [[buffer(3)]], \
    device const float* minima [[buffer(4)]], device const int* monotone [[buffer(5)]], \
    device const float2* bounds [[buffer(6)]], device const long2* node_sums [[buffer(7)]], \
    device atomic_uint* node_cut [[buffer(8)]], device const Split* inherited [[buffer(9)]], \
    device Split* scored_splits [[buffer(10)]], device uint2* scored_meta [[buffer(11)]], \
    device atomic_uint* node_sync [[buffer(12)]], constant SplitParams& sp [[buffer(13)]], \
    constant FusedHistEvalParams& fp [[buffer(14)]], uint gid [[thread_position_in_grid]]

kernel void score_screened_survivors_stats(SCORE_SURV_ARGS) {
  score_screened_survivors_body<1>(survivors, fused_state, scales, cuts, minima, monotone, bounds,
      node_sums, node_cut, inherited, scored_splits, scored_meta, node_sync, sp, fp, gid);
}
kernel void score_screened_survivors_score(SCORE_SURV_ARGS) {
  score_screened_survivors_body<2>(survivors, fused_state, scales, cuts, minima, monotone, bounds,
      node_sums, node_cut, inherited, scored_splits, scored_meta, node_sync, sp, fp, gid);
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
    constant FusedHistEvalParams& fp [[buffer(16)]], \
    uint block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]

kernel void evaluate_exact_pairs_stats(EXACT_PAIRS_ARGS) {
  if (lane >= 32) return;
  evaluate_exact_pairs_body<1>(histogram, scales, cuts, counts, minima, monotone, bounds, node_sums,
      node_cut, inherited, exact_pairs, fused_state, scored_splits, scored_meta, node_sync, sp, fp, block, lane);
}
kernel void evaluate_exact_pairs_score(EXACT_PAIRS_ARGS) {
  if (lane >= 32) return;
  evaluate_exact_pairs_body<2>(histogram, scales, cuts, counts, minima, monotone, bounds, node_sums,
      node_cut, inherited, exact_pairs, fused_state, scored_splits, scored_meta, node_sync, sp, fp, block, lane);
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
