// Last-TG-out helpers for fusing gradient_scales directly into partial-sum
// gradient kernels (zero spin-wait, self-resetting accumulator + counter in
// the 16-byte-aligned tail of the scales buffer).
inline uint gradient_scales_acc_offset(uint groups) {
  return (groups * 18u + 3u) & ~3u;
}

// Tail offsets when Certified FP32 Sum Enclosure is active (16-byte aligned):
//   acc_lo        : [acc_off, acc_off + W)
//   acc_hi        : [acc_off + W, acc_off + 2*W)
//   bad_flags     : [acc_off + 2*W, acc_off + 2*W + B)
//   done_counter  : acc_off + 2*W + B (padded to 4 uints)
//   fallback_args : [fb_args_off, fb_args_off + 4)  (TreeDriverDispatch + pad)
//   fallback_acc  : [fb_args_off + 4, fb_args_off + 4 + W)
//   fallback_done : [fb_args_off + 4 + W, fb_args_off + 4 + W + groups)
inline uint gradient_scales_fp32_fb_args_offset(uint groups) {
  uint acc_off = gradient_scales_acc_offset(groups);
  uint w = groups * kGradientPartialWords;
  uint b = (groups * 2u + 3u) & ~3u;
  return acc_off + 2u * w + b + 4u;
}

// Consume and zero a 320-bit atomic ObjectiveMass accumulator, returning its
// exact scale exponent (floor(log2(S)) + 1 for S >= 1, else 0).
inline int gradient_scales_consume_mass_exp(device atomic_uint* src) {
  int exponent = 0;
  bool found = false;
  for (uint w = kObjectiveMassWords; w-- > 0;) {
    uint val = atomic_exchange_explicit(src + w, 0u, memory_order_relaxed);
    if (!found && val) {
      exponent = max(0, int(w * 32u + 32u - clz(val)) - 149);
      found = true;
    }
  }
  return exponent;
}

// Certified FP32 enclosure for a tile sum of <= 4096 nonnegative finite float32
// values across <= 53 additions (<=16 rows/thread + 32-lane simd_sum + 8-warp
// tree) under FTZ subnormal flushing:
//   tile_lo = ts * (1 - 2^-17) <= S_tile <= fma(ts, 1 + 2^-17, 2^-113) = tile_hi.
inline void gradient_scales_fp32_accumulate_tile(device atomic_uint* acc_lo,
                                                 device atomic_uint* acc_hi,
                                                 device atomic_uint* bad_flags,
                                                 uint comp_idx, float ts,
                                                 bool is_bad, bool is_nz) {
  if (!is_bad && is_nz) {
    float t_lo = ts * (1.0f - 0x1p-17f);
    float t_hi = fma(ts, 1.0f + 0x1p-17f, 0x1p-113f);
    if (!isfinite(t_hi)) {
      is_bad = true;
    } else {
      ulong off = ulong(comp_idx) * kObjectiveMassWords;
      if (t_lo > 0.0f) mass_atomic_float(acc_lo + off, t_lo);
      mass_atomic_float(acc_hi + off, t_hi);
    }
  }
  if (is_bad) atomic_store_explicit(bad_flags + comp_idx, 1u, memory_order_relaxed);
}

inline void gradient_scales_fp32_finish_single(device uint* scales_buf,
                                               threadgroup float* warp_sum,
                                               threadgroup uint* warp_meta,
                                               float sg, float sh,
                                               bool bad_g, bool nz_g,
                                               bool bad_h, bool nz_h,
                                               constant GradientParams& p,
                                               bool unit_h, uint tiles, uint lane) {
  uint warp = lane >> 5;
  uint slane = lane & 31u;
  float wg = simd_sum(sg);
  float wh = unit_h ? 0.0f : simd_sum(sh);
  uint wm = (simd_any(bad_g) ? 1u : 0u) | (simd_any(nz_g) ? 2u : 0u) |
            ((!unit_h && simd_any(bad_h)) ? 4u : 0u) | ((!unit_h && simd_any(nz_h)) ? 8u : 0u);
  if (slane == 0u) {
    warp_sum[warp] = wg;
    if (!unit_h) warp_sum[8u + warp] = wh;
    warp_meta[warp] = wm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint acc_off = gradient_scales_acc_offset(1u);
  auto acc_lo = reinterpret_cast<device atomic_uint*>(scales_buf) + acc_off;
  auto acc_hi = acc_lo + kGradientPartialWords;
  auto bad_flags = acc_hi + kGradientPartialWords;
  auto done_counter = bad_flags + 4u;
  auto fb_args = scales_buf + gradient_scales_fp32_fb_args_offset(1u);
  if (warp == 0u) {
    float tg_g = simd_sum(slane < 8u ? warp_sum[slane] : 0.0f);
    float tg_h = unit_h ? 0.0f : simd_sum(slane < 8u ? warp_sum[8u + slane] : 0.0f);
    uint tg_meta = simd_or(slane < 8u ? warp_meta[slane] : 0u);
    uint n_lanes = unit_h ? 2u : 4u;
    if (slane < n_lanes) {
      uint comp = slane >> 1;
      bool is_hi = bool(slane & 1u);
      float ts = (comp == 0u) ? tg_g : tg_h;
      bool is_bad = bool(tg_meta & (comp == 0u ? 1u : 4u));
      bool is_nz = bool(tg_meta & (comp == 0u ? 2u : 8u));
      if (!is_bad && is_nz) {
        float t_val = is_hi ? fma(ts, 1.0f + 0x1p-17f, 0x1p-113f) : (ts * (1.0f - 0x1p-17f));
        if (is_hi && !isfinite(t_val)) {
          is_bad = true;
        } else if (t_val > 0.0f) {
          mass_atomic_float((is_hi ? acc_hi : acc_lo) + ulong(comp) * kObjectiveMassWords, t_val);
        }
      }
      if (is_bad && is_hi) atomic_store_explicit(bad_flags + comp, 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (lane == 0u) {
    uint done = atomic_fetch_add_explicit(done_counter, 1u, memory_order_relaxed) + 1u;
    warp_meta[0] = uint(done == tiles);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp_meta[0]) {
    threadgroup_barrier(mem_flags::mem_device);
    if (warp != 0u) return;
    if (slane == 0u) atomic_store_explicit(done_counter, 0u, memory_order_relaxed);
    auto scales = reinterpret_cast<device float2*>(scales_buf);
    uint active_comps = unit_h ? 1u : 2u;
    uint need_fb = 0u;
    for (uint comp = 0u; comp < active_comps; ++comp) {
      int bit_lo = -1, bit_hi = -1;
      if (slane < kObjectiveMassWords) {
        uint v_lo = atomic_exchange_explicit(acc_lo + comp * kObjectiveMassWords + slane, 0u, memory_order_relaxed);
        if (v_lo) bit_lo = int(slane * 32u + 32u - clz(v_lo));
      } else if (slane < 2u * kObjectiveMassWords) {
        uint w = slane - kObjectiveMassWords;
        uint v_hi = atomic_exchange_explicit(acc_hi + comp * kObjectiveMassWords + w, 0u, memory_order_relaxed);
        if (v_hi) bit_hi = int(w * 32u + 32u - clz(v_hi));
      }
      int max_lo = simd_max(bit_lo);
      int max_hi = simd_max(bit_hi);
      if (slane == 0u) {
        int exp_lo = max_lo >= 0 ? max(0, max_lo - 149) : 0;
        int exp_hi = max_hi >= 0 ? max(0, max_hi - 149) : 0;
        uint bad = atomic_exchange_explicit(bad_flags + comp, 0u, memory_order_relaxed);
        if (!bad && exp_lo == exp_hi) {
          reinterpret_cast<device float*>(scales)[comp] =
              as_type<float>(uint(62 - exp_lo + 127) << 23);
        } else {
          need_fb = 1u;
        }
      }
    }
    if (slane == 0u) {
      if (unit_h) {
        int exponent = 0;
        ulong v = ulong(p.rows) << 21;
        uint hi = uint(v >> 32), lo = uint(v);
        if (hi) exponent = max(0, int(5u * 32u + 32u - clz(hi)) - 149);
        else if (lo) exponent = max(0, int(4u * 32u + 32u - clz(lo)) - 149);
        reinterpret_cast<device float*>(scales)[1] =
            as_type<float>(uint(62 - exponent + 127) << 23);
      }
      uint rounded_kind = (p.flags & kGradientRoundedPairPlane) ? 2u :
                          uint(bool(p.flags & kGradientRoundedPlane));
      reinterpret_cast<device GradCert*>(scales + 1u)[0] =
          GradCert{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, rounded_kind, 0, 0, 0, 0, 0};
      uint fb_tiles = uint((ulong(p.rows) + kGradientRowsPerTile - 1ul) / kGradientRowsPerTile);
      fb_args[0] = need_fb ? fb_tiles : 0u;
      fb_args[1] = 1u;
      fb_args[2] = 1u;
    }
  }
}

template <uint MaxK>
inline void gradient_scales_fp32_finish_multi(device uint* scales_buf,
                                              threadgroup float* warp_sum,
                                              threadgroup uint* warp_masks,
                                              uint nz_g_mask, uint nz_h_mask,
                                              uint bad_g_mask, uint bad_h_mask,
                                              constant GradientParams& p,
                                              uint tiles, uint lane) {
  uint warp = lane >> 5;
  uint slane = lane & 31u;
  uint wn_g = simd_or(nz_g_mask);
  uint wn_h = simd_or(nz_h_mask);
  uint wb_g = simd_or(bad_g_mask);
  uint wb_h = simd_or(bad_h_mask);
  if (slane == 0u) {
    warp_masks[warp] = wn_g;
    warp_masks[8u + warp] = wn_h;
    warp_masks[16u + warp] = wb_g;
    warp_masks[24u + warp] = wb_h;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint groups = p.groups;
  uint total_comps = 2u * groups;
  uint acc_off = gradient_scales_acc_offset(groups);
  uint w_words = groups * kGradientPartialWords;
  uint b_words = (total_comps + 3u) & ~3u;
  auto acc_lo = reinterpret_cast<device atomic_uint*>(scales_buf) + acc_off;
  auto acc_hi = acc_lo + w_words;
  auto bad_flags = acc_hi + w_words;
  auto done_counter = bad_flags + b_words;
  auto fb_args = scales_buf + gradient_scales_fp32_fb_args_offset(groups);
  if (lane < total_comps) {
    uint k = lane >> 1;
    uint comp = lane & 1u;
    uint base_off = comp ? (MaxK + k) : k;
    float s0 = warp_sum[0u * (2u * MaxK) + base_off] + warp_sum[1u * (2u * MaxK) + base_off];
    float s1 = warp_sum[2u * (2u * MaxK) + base_off] + warp_sum[3u * (2u * MaxK) + base_off];
    float s2 = warp_sum[4u * (2u * MaxK) + base_off] + warp_sum[5u * (2u * MaxK) + base_off];
    float s3 = warp_sum[6u * (2u * MaxK) + base_off] + warp_sum[7u * (2u * MaxK) + base_off];
    float ts = (s0 + s1) + (s2 + s3);
    uint nz_m = 0u, bad_m = 0u;
    uint n_base = comp ? 8u : 0u;
    uint b_base = comp ? 24u : 16u;
    #pragma unroll
    for (uint w = 0u; w < 8u; ++w) {
      nz_m |= warp_masks[n_base + w];
      bad_m |= warp_masks[b_base + w];
    }
    bool is_nz = bool((nz_m >> k) & 1u);
    bool is_bad = bool((bad_m >> k) & 1u);
    gradient_scales_fp32_accumulate_tile(acc_lo, acc_hi, bad_flags, lane, ts, is_bad, is_nz);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (lane == 0u) {
    uint done = atomic_fetch_add_explicit(done_counter, 1u, memory_order_relaxed) + 1u;
    warp_masks[0] = uint(done == tiles);
    warp_masks[1] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp_masks[0]) {
    threadgroup_barrier(mem_flags::mem_device);
    if (lane == 0u) atomic_store_explicit(done_counter, 0u, memory_order_relaxed);
    auto scales = reinterpret_cast<device float2*>(scales_buf);
    uint need_fb = 0u;
    for (uint slot = lane; slot < total_comps; slot += 256u) {
      int exp_lo = gradient_scales_consume_mass_exp(acc_lo + ulong(slot) * kObjectiveMassWords);
      int exp_hi = gradient_scales_consume_mass_exp(acc_hi + ulong(slot) * kObjectiveMassWords);
      uint bad = atomic_exchange_explicit(bad_flags + slot, 0u, memory_order_relaxed);
      if (!bad && exp_lo == exp_hi) {
        reinterpret_cast<device float*>(scales)[slot] =
            as_type<float>(uint(62 - exp_lo + 127) << 23);
      } else {
        need_fb = 1u;
      }
      if ((slot & 1u) == 0u) {
        uint k = slot >> 1;
        uint rounded_kind = (p.flags & kGradientRoundedPairPlane) ? 2u :
                            uint(bool(p.flags & kGradientRoundedPlane));
        reinterpret_cast<device GradCert*>(scales + groups)[k] =
            GradCert{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, rounded_kind, 0, 0, 0, 0, 0};
      }
    }
    if (simd_any(need_fb != 0u) && slane == 0u)
      atomic_store_explicit(reinterpret_cast<threadgroup atomic_uint*>(warp_masks + 1), 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
      uint any_fb = warp_masks[1];
      uint fb_tiles = uint((ulong(p.rows) + kGradientRowsPerTile - 1ul) / kGradientRowsPerTile);
      fb_args[0] = any_fb ? fb_tiles : 0u;
      fb_args[1] = groups;
      fb_args[2] = 1u;
    }
  }
}

inline void gradient_scales_finish_component(device atomic_uint* acc,
                                             device float2* scales,
                                             uint group, uint groups, uint comp,
                                             uint rows, uint flags, bool unit_h_comp) {
  int exponent = 0;
  if (unit_h_comp) {
    ulong v = ulong(rows) << 21;
    uint hi = uint(v >> 32), lo = uint(v);
    if (hi) exponent = max(0, int(5u * 32u + 32u - clz(hi)) - 149);
    else if (lo) exponent = max(0, int(4u * 32u + 32u - clz(lo)) - 149);
  } else {
    device atomic_uint* src = acc + (ulong(group) * 2u + comp) * kObjectiveMassWords;
    bool found = false;
    for (uint w = kObjectiveMassWords; w-- > 0;) {
      uint val = atomic_exchange_explicit(src + w, 0u, memory_order_relaxed);
      if (!found && val) {
        exponent = max(0, int(w * 32u + 32u - clz(val)) - 149);
        found = true;
      }
    }
  }
  reinterpret_cast<device float*>(scales)[group * 2u + comp] =
      as_type<float>(uint(62 - exponent + 127) << 23);
  if (comp == 0u) {
    uint rounded_kind = (flags & kGradientRoundedPairPlane) ? 2u :
                        uint(bool(flags & kGradientRoundedPlane));
    reinterpret_cast<device GradCert*>(scales + groups)[group] =
        GradCert{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, rounded_kind, 0, 0, 0, 0, 0};
  }
}

inline void gradient_scales_last_tg_single(device uint* partial_or_scales,
                                           threadgroup atomic_uint* mass,
                                           constant GradientParams& p,
                                           bool unit_h, uint tiles, uint lane) {
  auto scales = reinterpret_cast<device float2*>(partial_or_scales);
  auto acc = reinterpret_cast<device atomic_uint*>(partial_or_scales) + gradient_scales_acc_offset(1u);
  auto done_counter = acc + kGradientPartialWords;
  uint active_words = unit_h ? kObjectiveMassWords : kGradientPartialWords;
  if (lane < active_words) {
    uint out_word = atomic_load_explicit(mass + lane, memory_order_relaxed);
    if (out_word) {
      uint comp = lane < kObjectiveMassWords ? 0u : 1u;
      uint w = comp ? lane - kObjectiveMassWords : lane;
      mass_atomic_word(acc + comp * kObjectiveMassWords, w, out_word);
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (lane == 0u) {
    uint done = atomic_fetch_add_explicit(done_counter, 1u, memory_order_relaxed) + 1u;
    atomic_store_explicit(mass, uint(done == tiles), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (atomic_load_explicit(mass, memory_order_relaxed)) {
    threadgroup_barrier(mem_flags::mem_device);
    if (lane == 0u) atomic_store_explicit(done_counter, 0u, memory_order_relaxed);
    if (lane < 2u) {
      gradient_scales_finish_component(acc, scales, 0u, 1u, lane, p.rows, p.flags, unit_h && lane == 1u);
    }
  }
}

inline void gradient_scales_last_tg_multi(device uint* partial_or_scales,
                                          threadgroup atomic_uint* mass,
                                          constant GradientParams& p,
                                          uint tiles, uint lane) {
  uint groups = p.groups;
  uint total_words = groups * kGradientPartialWords;
  auto scales = reinterpret_cast<device float2*>(partial_or_scales);
  auto acc = reinterpret_cast<device atomic_uint*>(partial_or_scales) + gradient_scales_acc_offset(groups);
  auto done_counter = acc + total_words;
  for (uint i = lane; i < total_words; i += 256u) {
    uint out_word = atomic_load_explicit(mass + i, memory_order_relaxed);
    if (out_word) {
      uint k = i / kGradientPartialWords;
      uint rem = i - k * kGradientPartialWords;
      uint comp = rem < kObjectiveMassWords ? 0u : 1u;
      uint w = comp ? rem - kObjectiveMassWords : rem;
      mass_atomic_word(acc + (ulong(k) * 2u + comp) * kObjectiveMassWords, w, out_word);
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (lane == 0u) {
    uint done = atomic_fetch_add_explicit(done_counter, 1u, memory_order_relaxed) + 1u;
    atomic_store_explicit(mass, uint(done == tiles), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (atomic_load_explicit(mass, memory_order_relaxed)) {
    threadgroup_barrier(mem_flags::mem_device);
    if (lane == 0u) atomic_store_explicit(done_counter, 0u, memory_order_relaxed);
    for (uint slot = lane; slot < 2u * groups; slot += 256u) {
      gradient_scales_finish_component(acc, scales, slot >> 1, groups, slot & 1u, p.rows, p.flags, false);
    }
  }
}

// CUDA budgets 62 bits for reproducible signed gradient sums. Use an exact
// magnitude bound here: float32 magnitudes are integers in units of 2^-149,
// and ten limbs also cover UINT32_MAX rows of the largest finite float32.
kernel void gradient_partial_sums(device const Pair* gradient [[buffer(0)]],
                                   device uint* partial [[buffer(1)]],
                                   constant GradientParams& p [[buffer(2)]],
                                   uint2 block [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint mass[kGradientPartialWords];
  if (lane < kGradientPartialWords) atomic_store_explicit(mass + lane, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong begin = ulong(block.x) * kGradientRowsPerTile;
  ulong end = min(begin + kGradientRowsPerTile, ulong(p.rows));
  for (uint step = 0; step < kGradientRowsPerTile; step += 256u) {
    ulong row = begin + step + lane;
    uint g_bits = 0u, h_bits = 0u;
    if (row < end) {
      auto value = gradient[row * p.groups + block.y];
      g_bits = as_type<uint>(value.g) & 0x7fffffffu;
      h_bits = as_type<uint>(value.h) & 0x7fffffffu;
    }
    mass_simd_add(mass, g_bits);
    mass_simd_add(mass + kObjectiveMassWords, h_bits);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong tiles = (ulong(p.rows) + kGradientRowsPerTile - 1) / kGradientRowsPerTile;
  ulong offset = (ulong(block.y) * tiles + block.x) * kGradientPartialWords;
  if (lane < kGradientPartialWords)
    partial[offset + lane] = atomic_load_explicit(mass + lane, memory_order_relaxed);
}

kernel void gradients_and_partial_sums(device const float* predictions [[buffer(0)]],
                                       device const float* labels [[buffer(1)]],
                                       device const float* weights [[buffer(2)]],
                                       device Pair* output [[buffer(3)]],
                                       device uint* partial [[buffer(4)]],
                                       constant GradientParams& p [[buffer(5)]],
                                       uint2 block [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint mass[kGradientPartialWords];
  bool unit_h = (p.objective == 0u || p.objective == kSquaredLog1p) && !p.has_weight;
  if (lane < (unit_h ? kObjectiveMassWords : kGradientPartialWords))
    atomic_store_explicit(mass + lane, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong begin = ulong(block.x) * kGradientRowsPerTile;
  ulong end = min(begin + kGradientRowsPerTile, ulong(p.rows));
  uint group = block.y;
  for (uint step = 0; step < kGradientRowsPerTile; step += 256u) {
    ulong row = begin + step + lane;
    uint g_bits = 0u, h_bits = 0u;
    if (row < end) {
      Pair value = compute_gradient_pair(predictions, labels, weights, p, uint(row), group);
      output[row * p.groups + group] = value;
      g_bits = as_type<uint>(value.g) & 0x7fffffffu;
      if (!unit_h) h_bits = as_type<uint>(value.h) & 0x7fffffffu;
    }
    mass_simd_add(mass, g_bits);
    if (!unit_h) mass_simd_add(mass + kObjectiveMassWords, h_bits);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong tiles = (ulong(p.rows) + kGradientRowsPerTile - 1) / kGradientRowsPerTile;
  if ((p.flags & kGradientFusedScales) && p.groups == 1u) {
    gradient_scales_last_tg_single(partial, mass, p, unit_h, uint(tiles), lane);
    return;
  }
  ulong offset = (ulong(group) * tiles + block.x) * kGradientPartialWords;
  if (lane < kGradientPartialWords) {
    uint out_word;
    if (unit_h && lane >= kObjectiveMassWords) {
      uint tile_rows = uint(end - begin);
      out_word = (lane == kObjectiveMassWords + 4u) ? (tile_rows << 21) : 0u;
    } else {
      out_word = atomic_load_explicit(mass + lane, memory_order_relaxed);
    }
    partial[offset + lane] = out_word;
  }
}

// Fused softmax gradients + exact per-class partial sums.
// Uses compact non-unrolled loops (matching gradients_softmax register footprint)
// to avoid register spill across survival_exp and mass_simd_add.
template <uint MaxK>
inline void gradients_softmax_and_partial_sums_body(device const float* predictions,
                                                    device const float* labels,
                                                    device const float* weights,
                                                    device Pair* output,
                                                    device uint* partial,
                                                    constant GradientParams& p,
                                                    uint block, uint lane,
                                                    threadgroup atomic_uint* mass) {
  uint groups = p.groups;
  uint total_words = groups * kGradientPartialWords;
  for (uint i = lane; i < total_words; i += 256u)
    atomic_store_explicit(mass + i, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong begin = ulong(block) * kGradientRowsPerTile;
  ulong end = min(begin + kGradientRowsPerTile, ulong(p.rows));
  uint label_cols = p.label_cols;
  for (uint step = 0; step < kGradientRowsPerTile; step += 256u) {
    ulong row = begin + step + lane;
    bool valid = row < end;
    float exps[MaxK];
    float d = 1.0f;
    float weight = 1.0f;
    if (valid) {
      ulong base = row * groups;
      float max_value = -INFINITY;
      for (uint k = 0; k < groups; ++k) max_value = max(max_value, predictions[base + k]);
      float2 denom = 0;
      for (uint k = 0; k < groups; ++k) {
        float e = extended_result(survival_exp(sr(predictions[base + k] - max_value)));
        exps[k] = e;
        denom = accurate_add(denom, float2(e, 0));
      }
      d = denom.x + denom.y;
      weight = p.has_weight ? weights[row] : 1.0f;
    }
    for (uint k = 0; k < groups; ++k) {
      uint g_bits = 0u, h_bits = 0u;
      if (valid) {
        float label = labels[row * label_cols + min(k, label_cols - 1u)];
        float prob = exps[k] / d;
        float g = prob - float(uint(label) == k);
        Pair pair{g * weight, max(fabs(g) * weight, 1.0e-16f)};
        output[row * groups + k] = pair;
        g_bits = as_type<uint>(pair.g) & 0x7fffffffu;
        h_bits = as_type<uint>(pair.h) & 0x7fffffffu;
      }
      mass_simd_add(mass + k * kGradientPartialWords, g_bits);
      mass_simd_add(mass + k * kGradientPartialWords + kObjectiveMassWords, h_bits);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong tiles = (ulong(p.rows) + kGradientRowsPerTile - 1) / kGradientRowsPerTile;
  if (p.flags & kGradientFusedScales) {
    gradient_scales_last_tg_multi(partial, mass, p, uint(tiles), lane);
    return;
  }
  for (uint i = lane; i < total_words; i += 256u) {
    uint k = i / kGradientPartialWords;
    uint w = i - k * kGradientPartialWords;
    partial[(ulong(k) * tiles + block) * kGradientPartialWords + w] =
        atomic_load_explicit(mass + i, memory_order_relaxed);
  }
}

kernel void gradients_softmax_and_partial_sums_8(device const float* predictions [[buffer(0)]],
                                                 device const float* labels [[buffer(1)]],
                                                 device const float* weights [[buffer(2)]],
                                                 device Pair* output [[buffer(3)]],
                                                 device uint* partial [[buffer(4)]],
                                                 constant GradientParams& p [[buffer(5)]],
                                                 uint block [[threadgroup_position_in_grid]],
                                                 uint lane [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint mass[8 * kGradientPartialWords];
  gradients_softmax_and_partial_sums_body<8>(predictions, labels, weights, output, partial, p, block, lane, mass);
}

kernel void gradients_softmax_and_partial_sums_16(device const float* predictions [[buffer(0)]],
                                                  device const float* labels [[buffer(1)]],
                                                  device const float* weights [[buffer(2)]],
                                                  device Pair* output [[buffer(3)]],
                                                  device uint* partial [[buffer(4)]],
                                                  constant GradientParams& p [[buffer(5)]],
                                                  uint block [[threadgroup_position_in_grid]],
                                                  uint lane [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint mass[16 * kGradientPartialWords];
  gradients_softmax_and_partial_sums_body<16>(predictions, labels, weights, output, partial, p, block, lane, mass);
}

kernel void gradients_softmax_and_partial_sums(device const float* predictions [[buffer(0)]],
                                               device const float* labels [[buffer(1)]],
                                               device const float* weights [[buffer(2)]],
                                               device Pair* output [[buffer(3)]],
                                               device uint* partial [[buffer(4)]],
                                               constant GradientParams& p [[buffer(5)]],
                                               uint block [[threadgroup_position_in_grid]],
                                               uint lane [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint mass[32 * kGradientPartialWords];
  gradients_softmax_and_partial_sums_body<32>(predictions, labels, weights, output, partial, p, block, lane, mass);
}

// Fused deferred single-tree bin prediction + single-group gradients + partial sums.
// Uses compact 8B PredictBinNode TG SRAM cache (up to 2048 nodes = 16 KiB)
// and eliminates the DRAM round-trip of next_prediction.
kernel void predict_bins_and_gradients_partial_sums(
    device const float* data [[buffer(0)]],
    device const Node* nodes [[buffer(1)]],
    device const TreeMeta* trees [[buffer(2)]],
    device const float* base_score [[buffer(3)]],
    device const float* base_margin [[buffer(4)]],
    device float* next_prediction [[buffer(5)]],
    device const ushort* bins [[buffer(6)]],
    device const float* cuts [[buffer(7)]],
    device const uint* cut_counts [[buffer(8)]],
    device const PredictBinNode* bin_nodes [[buffer(9)]],
    device const float* labels [[buffer(10)]],
    device const float* weights [[buffer(11)]],
    device Pair* output [[buffer(12)]],
    device uint* partial [[buffer(13)]],
    device const uint* categories [[buffer(14)]],
    constant PredictGradParams& pg [[buffer(15)]],
    threadgroup PredictBinNode* s_nodes [[threadgroup(0)]],
    uint block [[threadgroup_position_in_grid]],
    uint grid [[threadgroups_per_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  constant PredictParams& pp = pg.pred;
  constant GradientParams& gp = pg.grad;
  threadgroup atomic_uint mass[kGradientPartialWords];
  threadgroup atomic_uint tg_fallback;
  bool unit_h = (gp.objective == 0u || gp.objective == kSquaredLog1p) && !gp.has_weight;
  if (lane < (unit_h ? kObjectiveMassWords : kGradientPartialWords))
    atomic_store_explicit(mass + lane, 0, memory_order_relaxed);
  if (lane == 0u) atomic_store_explicit(&tg_fallback, 0u, memory_order_relaxed);
  uint match = 0xffffffffu, match_count = 0u;
  for (uint t = pp.tree_begin; t < pp.trees; ++t) {
    TreeMeta tm = trees[t];
    if ((tm.outputs == 1u && tm.group != 0u) || tm.round < pp.begin || tm.round >= pp.end) continue;
    match = t;
    ++match_count;
  }
  bool use_tg_cache = false;
  bool use_dev_bin = false;
  uint tree_begin = 0u, tree_count = 0u;
  if (match_count == 1u && !pp.has_tree_weights) {
    TreeMeta tm = trees[match];
    tree_begin = tm.begin;
    tree_count = tm.count;
    if (tm.outputs == 1u && tree_count > 0u) {
      if (tree_count <= pg.tree_node_cap && tree_count <= 2048u) {
        use_tg_cache = true;
        bool bad = false;
        if (pg.use_bin_nodes) {
          for (uint i = lane; i < tree_count; i += 256u) {
            PredictBinNode bn = bin_nodes[tree_begin + i];
            s_nodes[i] = bn;
            bad = bad || (bn.meta == 0xe0000000u);
          }
        } else {
          for (uint i = lane; i < tree_count; i += 256u) {
            PredictBinNode bn = pack_node_to_bin_node(nodes[tree_begin + i], cuts, cut_counts, pg.hist_bins);
            s_nodes[i] = bn;
            bad = bad || (bn.meta == 0xe0000000u);
          }
        }
        if (bad) atomic_store_explicit(&tg_fallback, 1u, memory_order_relaxed);
      } else if (pg.use_bin_nodes == 1u && pp.cols < 32768u && tree_count <= 16384u) {
        use_dev_bin = true;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (use_tg_cache && atomic_load_explicit(&tg_fallback, memory_order_relaxed)) use_tg_cache = false;
  ulong begin = ulong(block) * kGradientRowsPerTile;
  ulong end = min(begin + kGradientRowsPerTile, ulong(gp.rows));
  for (uint step = 0; step < kGradientRowsPerTile; step += 256u) {
    ulong row = begin + step + lane;
    uint g_bits = 0u, h_bits = 0u;
    if (row < end) {
      float pred = pp.has_margin ? base_margin[row] : base_score[0];
      if (use_tg_cache) {
        pred += traverse_predict_bin_nodes(s_nodes, bins, data, uint(row), pp.rows, pp.cols);
      } else if (use_dev_bin) {
        pred += traverse_predict_bin_nodes(bin_nodes + tree_begin, bins, data, uint(row), pp.rows, pp.cols);
      } else if (match_count == 1u && tree_count > 0u) {
        pred += leaf_value_general(data, uint(row), pp.cols, nodes, tree_begin, categories);
      } else if (match_count > 1u) {
        for (uint t = pp.tree_begin; t < pp.trees; ++t) {
          TreeMeta tm = trees[t];
          if ((tm.outputs == 1u && tm.group != 0u) || tm.round < pp.begin || tm.round >= pp.end) continue;
          pred += leaf_value_general(data, uint(row), pp.cols, nodes, tm.begin, categories);
        }
      }
      next_prediction[row] = pred;
      Pair value = compute_gradient_pair_value(pred, next_prediction, labels, weights, gp, uint(row), 0u);
      output[row] = value;
      g_bits = as_type<uint>(value.g) & 0x7fffffffu;
      if (!unit_h) h_bits = as_type<uint>(value.h) & 0x7fffffffu;
    }
    mass_simd_add(mass, g_bits);
    if (!unit_h) mass_simd_add(mass + kObjectiveMassWords, h_bits);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (gp.flags & kGradientFusedScales) {
    uint tiles = uint((ulong(gp.rows) + kGradientRowsPerTile - 1) / kGradientRowsPerTile);
    gradient_scales_last_tg_single(partial, mass, gp, unit_h, tiles, lane);
    return;
  }
  ulong offset = ulong(block) * kGradientPartialWords;
  if (lane < kGradientPartialWords) {
    uint out_word;
    if (unit_h && lane >= kObjectiveMassWords) {
      uint tile_rows = uint(end - begin);
      out_word = (lane == kObjectiveMassWords + 4u) ? (tile_rows << 21) : 0u;
    } else {
      out_word = atomic_load_explicit(mass + lane, memory_order_relaxed);
    }
    partial[offset + lane] = out_word;
  }
}

// Fused deferred multiclass bin prediction + softmax gradients + partial sums
// (zero-spill unrolled single-buffer specializations for MaxK = 8 and 16).
template <uint MaxK>
inline void predict_bins_and_gradients_softmax_partial_sums_body(
    device const float* data, device const Node* nodes, device const TreeMeta* trees,
    device const float* base_score, device const float* base_margin,
    device float* next_prediction, device const ushort* bins,
    device const float* cuts, device const uint* cut_counts,
    device const PredictBinNode* bin_nodes, device const float* labels,
    device const float* weights, device Pair* output, device uint* partial,
    constant PredictGradParams& pg, threadgroup PredictBinNode* s_nodes,
    uint block, uint lane, threadgroup atomic_uint* mass, threadgroup uint* tree_ok) {
  constant PredictParams& pp = pg.pred;
  constant GradientParams& gp = pg.grad;
  uint groups = gp.groups;
  uint cap = pg.tree_node_cap;
  uint total_words = groups * kGradientPartialWords;
  for (uint i = lane; i < total_words; i += 256u)
    atomic_store_explicit(mass + i, 0, memory_order_relaxed);
  if (lane < groups) {
    uint t = pp.tree_begin + lane;
    bool ok = false;
    if (t < pp.trees) {
      TreeMeta tm = trees[t];
      ok = tm.outputs == 1u && tm.group == lane && tm.round >= pp.begin && tm.round < pp.end &&
           tm.count > 0u && tm.count <= cap;
    }
    tree_ok[lane] = uint(ok);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint total_nodes = groups * cap;
  for (uint idx = lane; idx < total_nodes; idx += 256u) {
    uint k = idx / cap;
    uint i = idx - k * cap;
    if (tree_ok[k]) {
      TreeMeta tm = trees[pp.tree_begin + k];
      if (i < tm.count) {
        PredictBinNode bn = pg.use_bin_nodes ? bin_nodes[tm.begin + i] :
            pack_node_to_bin_node(nodes[tm.begin + i], cuts, cut_counts, pg.hist_bins);
        s_nodes[idx] = bn;
        if (bn.meta == 0xe0000000u)
          atomic_store_explicit(reinterpret_cast<threadgroup atomic_uint*>(tree_ok + k), 0u, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong begin = ulong(block) * kGradientRowsPerTile;
  ulong end = min(begin + kGradientRowsPerTile, ulong(gp.rows));
  uint label_cols = gp.label_cols;
  for (uint step = 0; step < kGradientRowsPerTile; step += 256u) {
    ulong row = begin + step + lane;
    bool valid = row < end;
    float buf[MaxK];
    float d = 1.0f;
    float weight = 1.0f;
    if (valid) {
      ulong base = row * groups;
      float max_value = -INFINITY;
      for (uint k = 0; k < groups; ++k) {
        float pval = pp.has_margin ? base_margin[row * pp.margin_groups + k] : base_score[k];
        if (tree_ok[k]) {
          pval += traverse_predict_bin_nodes(s_nodes + k * cap, bins, data, uint(row), pp.rows, pp.cols);
        } else {
          for (uint t = pp.tree_begin; t < pp.trees; ++t) {
            TreeMeta tm = trees[t];
            if ((tm.outputs == 1u && tm.group != k) || tm.round < pp.begin || tm.round >= pp.end) continue;
            pval += leaf_value_numeric(data, uint(row), pp.cols, nodes, tm.begin);
          }
        }
        next_prediction[base + k] = pval;
        buf[k] = pval;
        max_value = max(max_value, pval);
      }
      float2 denom = 0;
      for (uint k = 0; k < groups; ++k) {
        float e = extended_result(survival_exp(sr(buf[k] - max_value)));
        buf[k] = e;
        denom = accurate_add(denom, float2(e, 0));
      }
      d = denom.x + denom.y;
      weight = gp.has_weight ? weights[row] : 1.0f;
    }
    for (uint k = 0; k < groups; ++k) {
      uint g_bits = 0u, h_bits = 0u;
      if (valid) {
        float label = labels[row * label_cols + min(k, label_cols - 1u)];
        float prob = buf[k] / d;
        float g = prob - float(uint(label) == k);
        Pair pair{g * weight, max(fabs(g) * weight, 1.0e-16f)};
        output[row * groups + k] = pair;
        g_bits = as_type<uint>(pair.g) & 0x7fffffffu;
        h_bits = as_type<uint>(pair.h) & 0x7fffffffu;
      }
      mass_simd_add(mass + k * kGradientPartialWords, g_bits);
      mass_simd_add(mass + k * kGradientPartialWords + kObjectiveMassWords, h_bits);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong tiles = (ulong(gp.rows) + kGradientRowsPerTile - 1) / kGradientRowsPerTile;
  if (gp.flags & kGradientFusedScales) {
    gradient_scales_last_tg_multi(partial, mass, gp, uint(tiles), lane);
    return;
  }
  for (uint i = lane; i < total_words; i += 256u) {
    uint k = i / kGradientPartialWords;
    uint w = i - k * kGradientPartialWords;
    partial[(ulong(k) * tiles + block) * kGradientPartialWords + w] =
        atomic_load_explicit(mass + i, memory_order_relaxed);
  }
}

kernel void predict_bins_and_gradients_softmax_partial_sums_8(
    device const float* data [[buffer(0)]], device const Node* nodes [[buffer(1)]],
    device const TreeMeta* trees [[buffer(2)]], device const float* base_score [[buffer(3)]],
    device const float* base_margin [[buffer(4)]], device float* next_prediction [[buffer(5)]],
    device const ushort* bins [[buffer(6)]], device const float* cuts [[buffer(7)]],
    device const uint* cut_counts [[buffer(8)]], device const PredictBinNode* bin_nodes [[buffer(9)]],
    device const float* labels [[buffer(10)]], device const float* weights [[buffer(11)]],
    device Pair* output [[buffer(12)]], device uint* partial [[buffer(13)]],
    constant PredictGradParams& pg [[buffer(14)]],
    threadgroup PredictBinNode* s_nodes [[threadgroup(0)]],
    uint block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint mass[8 * kGradientPartialWords];
  threadgroup uint tree_ok[8];
  predict_bins_and_gradients_softmax_partial_sums_body<8>(
      data, nodes, trees, base_score, base_margin, next_prediction, bins, cuts, cut_counts,
      bin_nodes, labels, weights, output, partial, pg, s_nodes, block, lane, mass, tree_ok);
}

kernel void predict_bins_and_gradients_softmax_partial_sums(
    device const float* data [[buffer(0)]], device const Node* nodes [[buffer(1)]],
    device const TreeMeta* trees [[buffer(2)]], device const float* base_score [[buffer(3)]],
    device const float* base_margin [[buffer(4)]], device float* next_prediction [[buffer(5)]],
    device const ushort* bins [[buffer(6)]], device const float* cuts [[buffer(7)]],
    device const uint* cut_counts [[buffer(8)]], device const PredictBinNode* bin_nodes [[buffer(9)]],
    device const float* labels [[buffer(10)]], device const float* weights [[buffer(11)]],
    device Pair* output [[buffer(12)]], device uint* partial [[buffer(13)]],
    constant PredictGradParams& pg [[buffer(14)]],
    threadgroup PredictBinNode* s_nodes [[threadgroup(0)]],
    uint block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint mass[16 * kGradientPartialWords];
  threadgroup uint tree_ok[16];
  predict_bins_and_gradients_softmax_partial_sums_body<16>(
      data, nodes, trees, base_score, base_margin, next_prediction, bins, cuts, cut_counts,
      bin_nodes, labels, weights, output, partial, pg, s_nodes, block, lane, mass, tree_ok);
}

kernel void gradient_scales(device const uint* partial [[buffer(0)]],
                             device float2* scales [[buffer(1)]],
                             constant GradientParams& p [[buffer(2)]],
                             uint2 block [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]]) {
  // Distribute limbs across the eight SIMD groups, then propagate
  // carries once. At 512 rows per tile there are at most 2^23 tiles.
  // Each limb sum is below 2^55, so both parts of the SIMD sum fit uint.
  threadgroup ulong sums[kObjectiveMassWords];
  ulong tiles = (ulong(p.rows) + kGradientRowsPerTile - 1) / kGradientRowsPerTile;
  for (uint word = lane / 32; word < kObjectiveMassWords; word += 8) {
    ulong sum = 0;
    for (ulong tile = lane & 31u; tile < tiles; tile += 32) {
      ulong offset = ((ulong(block.y) * tiles + tile) * 2 + block.x) * kObjectiveMassWords;
      sum += partial[offset + word];
    }
    uint low = simd_sum(uint(sum) & 0x07ffffffu);
    uint high = simd_sum(uint(sum >> 27));
    if (simd_is_first()) sums[word] = (ulong(high) << 27) + low;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!lane) {
    ObjectiveMass total;
    ulong carry = 0;
    for (uint word = 0; word < kObjectiveMassWords; ++word) {
      ulong v = sums[word] + carry;
      total.word[word] = uint(v);
      carry = v >> 32;
    }
    int exponent = 0;
    for (uint word = kObjectiveMassWords; word-- > 0;) if (total.word[word]) {
      // Strict next power, as in CUDA CreateRoundingFactor; retain a minimum
      // magnitude bound of one. The scale exponent lies in [-98, 62].
      exponent = max(0, int(word * 32 + 32 - clz(total.word[word])) - 149);
      break;
    }
    // The scaled absolute sum is at most 2^62. Nearest-even quantization adds
    // at most rows/2, keeping every partial signed sum strictly below 2^63.
    reinterpret_cast<device float*>(scales)[block.y * 2 + block.x] =
        as_type<float>(uint(62 - exponent + 127) << 23);
    if (block.x == 0) {
      uint rounded_kind = (p.flags & kGradientRoundedPairPlane) ? 2u :
                          uint(bool(p.flags & kGradientRoundedPlane));
      reinterpret_cast<device GradCert*>(scales + p.groups)[block.y] =
          GradCert{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, rounded_kind, 0, 0, 0, 0, 0};
    }
  }
}

// Certified FP32 sum enclosure gradient kernels (replace per-row 320-bit
// mass_simd_add with 1-cycle FP32 accumulation + tile-level certified enclosure
// [tile_lo, tile_hi]; seamlessly trigger gradient_exact_scales_fallback on the
// <0.002% power-of-2 boundary or overflow/non-finite rounds).
kernel void gradients_and_partial_sums_fp32(device const float* predictions [[buffer(0)]],
                                            device const float* labels [[buffer(1)]],
                                            device const float* weights [[buffer(2)]],
                                            device Pair* output [[buffer(3)]],
                                            device uint* scales_buf [[buffer(4)]],
                                            constant GradientParams& p [[buffer(5)]],
                                            uint2 block [[threadgroup_position_in_grid]],
                                            uint2 grid [[threadgroups_per_grid]],
                                            uint lane [[thread_index_in_threadgroup]]) {
  threadgroup float warp_sum[16];
  threadgroup uint warp_meta[8];
  bool unit_h = (p.objective == 0u || p.objective == kSquaredLog1p) && !p.has_weight;
  uint rpt = ((p.rows + grid.x - 1u) / grid.x + 255u) & ~255u;
  ulong begin = ulong(block.x) * rpt;
  ulong end = min(begin + rpt, ulong(p.rows));
  uint group = block.y;
  float sg = 0.0f, sh = 0.0f;
  uint nz_g = 0u, nz_h = 0u;
  bool bad_g = false, bad_h = false;
  for (ulong row = begin + lane; row < end; row += 256ul) {
    Pair value = compute_gradient_pair(predictions, labels, weights, p, uint(row), group);
    output[row * p.groups + group] = value;
    uint gb = as_type<uint>(value.g) & 0x7fffffffu;
    bad_g = bad_g || (gb >= 0x7f800000u);
    nz_g |= gb;
    sg += as_type<float>(gb);
    if (!unit_h) {
      uint hb = as_type<uint>(value.h) & 0x7fffffffu;
      bad_h = bad_h || (hb >= 0x7f800000u);
      nz_h |= hb;
      sh += as_type<float>(hb);
    }
  }
  gradient_scales_fp32_finish_single(scales_buf, warp_sum, warp_meta,
                                     sg, sh, bad_g, nz_g != 0u, bad_h, nz_h != 0u,
                                     p, unit_h, grid.x, lane);
}

template <uint MaxK>
inline void gradients_softmax_and_partial_sums_fp32_body(device const float* predictions,
                                                         device const float* labels,
                                                         device const float* weights,
                                                         device Pair* output,
                                                         device uint* scales_buf,
                                                         constant GradientParams& p,
                                                         uint block, uint lane,
                                                         threadgroup float* warp_sum,
                                                         threadgroup uint* warp_masks) {
  uint groups = p.groups;
  uint warp = lane >> 5;
  uint slane = lane & 31u;
  ulong begin = ulong(block) * kGradientRowsPerTile;
  ulong end = min(begin + kGradientRowsPerTile, ulong(p.rows));
  uint label_cols = p.label_cols;
  uint nz_g_mask = 0u, nz_h_mask = 0u, bad_g_mask = 0u, bad_h_mask = 0u;
  for (uint step = 0u; step < kGradientRowsPerTile; step += 256u) {
    ulong row = begin + step + lane;
    bool valid = row < end;
    float exps[MaxK];
    float d = 1.0f;
    float weight = 1.0f;
    if (valid) {
      ulong base = row * groups;
      float max_value = -INFINITY;
      for (uint k = 0u; k < groups; ++k) max_value = max(max_value, predictions[base + k]);
      float2 denom = 0;
      for (uint k = 0u; k < groups; ++k) {
        float e = extended_result(survival_exp(sr(predictions[base + k] - max_value)));
        exps[k] = e;
        denom = accurate_add(denom, float2(e, 0));
      }
      d = denom.x + denom.y;
      weight = p.has_weight ? weights[row] : 1.0f;
    }
    for (uint k = 0u; k < groups; ++k) {
      float g_abs = 0.0f, h_abs = 0.0f;
      if (valid) {
        float label = labels[row * label_cols + min(k, label_cols - 1u)];
        float prob = exps[k] / d;
        float g = prob - float(uint(label) == k);
        Pair pair{g * weight, max(fabs(g) * weight, 1.0e-16f)};
        output[row * groups + k] = pair;
        uint gb = as_type<uint>(pair.g) & 0x7fffffffu;
        uint hb = as_type<uint>(pair.h) & 0x7fffffffu;
        if (gb >= 0x7f800000u) bad_g_mask |= (1u << k);
        if (hb >= 0x7f800000u) bad_h_mask |= (1u << k);
        if (gb) nz_g_mask |= (1u << k);
        if (hb) nz_h_mask |= (1u << k);
        g_abs = as_type<float>(gb);
        h_abs = as_type<float>(hb);
      }
      float wg = simd_sum(g_abs);
      float wh = simd_sum(h_abs);
      if (slane == 0u) {
        uint slot = warp * (2u * MaxK) + k;
        if (step == 0u) {
          warp_sum[slot] = wg;
          warp_sum[slot + MaxK] = wh;
        } else {
          warp_sum[slot] += wg;
          warp_sum[slot + MaxK] += wh;
        }
      }
    }
  }
  uint tiles = uint((ulong(p.rows) + kGradientRowsPerTile - 1ul) / kGradientRowsPerTile);
  gradient_scales_fp32_finish_multi<MaxK>(scales_buf, warp_sum, warp_masks,
                                          nz_g_mask, nz_h_mask, bad_g_mask, bad_h_mask,
                                          p, tiles, lane);
}

kernel void gradients_softmax_and_partial_sums_8_fp32(device const float* predictions [[buffer(0)]],
                                                      device const float* labels [[buffer(1)]],
                                                      device const float* weights [[buffer(2)]],
                                                      device Pair* output [[buffer(3)]],
                                                      device uint* scales_buf [[buffer(4)]],
                                                      constant GradientParams& p [[buffer(5)]],
                                                      uint block [[threadgroup_position_in_grid]],
                                                      uint lane [[thread_index_in_threadgroup]]) {
  threadgroup float warp_sum[8 * 2 * 8];
  threadgroup uint warp_masks[32];
  gradients_softmax_and_partial_sums_fp32_body<8>(predictions, labels, weights, output, scales_buf, p, block, lane, warp_sum, warp_masks);
}

kernel void gradients_softmax_and_partial_sums_16_fp32(device const float* predictions [[buffer(0)]],
                                                       device const float* labels [[buffer(1)]],
                                                       device const float* weights [[buffer(2)]],
                                                       device Pair* output [[buffer(3)]],
                                                       device uint* scales_buf [[buffer(4)]],
                                                       constant GradientParams& p [[buffer(5)]],
                                                       uint block [[threadgroup_position_in_grid]],
                                                       uint lane [[thread_index_in_threadgroup]]) {
  threadgroup float warp_sum[8 * 2 * 16];
  threadgroup uint warp_masks[32];
  gradients_softmax_and_partial_sums_fp32_body<16>(predictions, labels, weights, output, scales_buf, p, block, lane, warp_sum, warp_masks);
}

kernel void gradients_softmax_and_partial_sums_fp32(device const float* predictions [[buffer(0)]],
                                                    device const float* labels [[buffer(1)]],
                                                    device const float* weights [[buffer(2)]],
                                                    device Pair* output [[buffer(3)]],
                                                    device uint* scales_buf [[buffer(4)]],
                                                    constant GradientParams& p [[buffer(5)]],
                                                    uint block [[threadgroup_position_in_grid]],
                                                    uint lane [[thread_index_in_threadgroup]]) {
  threadgroup float warp_sum[8 * 2 * 32];
  threadgroup uint warp_masks[32];
  gradients_softmax_and_partial_sums_fp32_body<32>(predictions, labels, weights, output, scales_buf, p, block, lane, warp_sum, warp_masks);
}

kernel void predict_bins_and_gradients_partial_sums_fp32(
    device const float* data [[buffer(0)]],
    device const Node* nodes [[buffer(1)]],
    device const TreeMeta* trees [[buffer(2)]],
    device const float* base_score [[buffer(3)]],
    device const float* base_margin [[buffer(4)]],
    device float* next_prediction [[buffer(5)]],
    device const ushort* bins [[buffer(6)]],
    device const float* cuts [[buffer(7)]],
    device const uint* cut_counts [[buffer(8)]],
    device const PredictBinNode* bin_nodes [[buffer(9)]],
    device const float* labels [[buffer(10)]],
    device const float* weights [[buffer(11)]],
    device Pair* output [[buffer(12)]],
    device uint* scales_buf [[buffer(13)]],
    device const uint* categories [[buffer(14)]],
    constant PredictGradParams& pg [[buffer(15)]],
    threadgroup PredictBinNode* s_nodes [[threadgroup(0)]],
    uint block [[threadgroup_position_in_grid]],
    uint grid [[threadgroups_per_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  constant PredictParams& pp = pg.pred;
  constant GradientParams& gp = pg.grad;
  threadgroup float warp_sum[16];
  threadgroup uint warp_meta[8];
  threadgroup atomic_uint tg_fallback;
  bool unit_h = (gp.objective == 0u || gp.objective == kSquaredLog1p) && !gp.has_weight;
  if (lane == 0u) atomic_store_explicit(&tg_fallback, 0u, memory_order_relaxed);
  uint match = 0xffffffffu, match_count = 0u;
  for (uint t = pp.tree_begin; t < pp.trees; ++t) {
    TreeMeta tm = trees[t];
    if ((tm.outputs == 1u && tm.group != 0u) || tm.round < pp.begin || tm.round >= pp.end) continue;
    match = t;
    ++match_count;
  }
  bool use_tg_cache = false;
  bool use_dev_bin = false;
  uint tree_begin = 0u, tree_count = 0u;
  if (match_count == 1u && !pp.has_tree_weights) {
    TreeMeta tm = trees[match];
    tree_begin = tm.begin;
    tree_count = tm.count;
    if (tm.outputs == 1u && tree_count > 0u) {
      if (tree_count <= pg.tree_node_cap && tree_count <= 2048u) {
        use_tg_cache = true;
        bool bad = false;
        if (pg.use_bin_nodes) {
          for (uint i = lane; i < tree_count; i += 256u) {
            PredictBinNode bn = bin_nodes[tree_begin + i];
            s_nodes[i] = bn;
            bad = bad || (bn.meta == 0xe0000000u);
          }
        } else {
          for (uint i = lane; i < tree_count; i += 256u) {
            PredictBinNode bn = pack_node_to_bin_node(nodes[tree_begin + i], cuts, cut_counts, pg.hist_bins);
            s_nodes[i] = bn;
            bad = bad || (bn.meta == 0xe0000000u);
          }
        }
        if (bad) atomic_store_explicit(&tg_fallback, 1u, memory_order_relaxed);
      } else if (pg.use_bin_nodes == 1u && pp.cols < 32768u && tree_count <= 16384u) {
        use_dev_bin = true;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (use_tg_cache && atomic_load_explicit(&tg_fallback, memory_order_relaxed)) use_tg_cache = false;
  uint rpt = ((gp.rows + grid - 1u) / grid + 255u) & ~255u;
  ulong begin = ulong(block) * rpt;
  ulong end = min(begin + rpt, ulong(gp.rows));
  float sg = 0.0f, sh = 0.0f;
  uint nz_g = 0u, nz_h = 0u;
  bool bad_g = false, bad_h = false;
  for (ulong row = begin + lane; row < end; row += 256ul) {
    float pred = pp.has_margin ? base_margin[row] : base_score[0];
    if (use_tg_cache) {
      pred += traverse_predict_bin_nodes(s_nodes, bins, data, uint(row), pp.rows, pp.cols);
    } else if (use_dev_bin) {
      pred += traverse_predict_bin_nodes(bin_nodes + tree_begin, bins, data, uint(row), pp.rows, pp.cols);
    } else if (match_count == 1u && tree_count > 0u) {
      pred += leaf_value_general(data, uint(row), pp.cols, nodes, tree_begin, categories);
    } else if (match_count > 1u) {
      for (uint t = pp.tree_begin; t < pp.trees; ++t) {
        TreeMeta tm = trees[t];
        if ((tm.outputs == 1u && tm.group != 0u) || tm.round < pp.begin || tm.round >= pp.end) continue;
        pred += leaf_value_general(data, uint(row), pp.cols, nodes, tm.begin, categories);
      }
    }
    next_prediction[row] = pred;
    Pair value = compute_gradient_pair_value(pred, next_prediction, labels, weights, gp, uint(row), 0u);
    output[row] = value;
    uint gb = as_type<uint>(value.g) & 0x7fffffffu;
    bad_g = bad_g || (gb >= 0x7f800000u);
    nz_g |= gb;
    sg += as_type<float>(gb);
    if (!unit_h) {
      uint hb = as_type<uint>(value.h) & 0x7fffffffu;
      bad_h = bad_h || (hb >= 0x7f800000u);
      nz_h |= hb;
      sh += as_type<float>(hb);
    }
  }
  gradient_scales_fp32_finish_single(scales_buf, warp_sum, warp_meta,
                                     sg, sh, bad_g, nz_g != 0u, bad_h, nz_h != 0u,
                                     gp, unit_h, grid, lane);
}

template <uint MaxK>
inline void predict_bins_and_gradients_softmax_partial_sums_fp32_body(
    device const float* data, device const Node* nodes, device const TreeMeta* trees,
    device const float* base_score, device const float* base_margin,
    device float* next_prediction, device const ushort* bins,
    device const float* cuts, device const uint* cut_counts,
    device const PredictBinNode* bin_nodes, device const float* labels,
    device const float* weights, device Pair* output, device uint* scales_buf,
    constant PredictGradParams& pg, threadgroup PredictBinNode* s_nodes,
    uint block, uint lane, threadgroup float* warp_sum, threadgroup uint* warp_masks,
    threadgroup uint* tree_ok) {
  constant PredictParams& pp = pg.pred;
  constant GradientParams& gp = pg.grad;
  uint groups = gp.groups;
  uint cap = pg.tree_node_cap;
  uint warp = lane >> 5;
  uint slane = lane & 31u;
  if (lane < groups) {
    uint t = pp.tree_begin + lane;
    bool ok = false;
    if (t < pp.trees) {
      TreeMeta tm = trees[t];
      ok = tm.outputs == 1u && tm.group == lane && tm.round >= pp.begin && tm.round < pp.end &&
           tm.count > 0u && tm.count <= cap;
    }
    tree_ok[lane] = uint(ok);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint total_nodes = groups * cap;
  for (uint idx = lane; idx < total_nodes; idx += 256u) {
    uint k = idx / cap;
    uint i = idx - k * cap;
    if (tree_ok[k]) {
      TreeMeta tm = trees[pp.tree_begin + k];
      if (i < tm.count) {
        PredictBinNode bn = pg.use_bin_nodes ? bin_nodes[tm.begin + i] :
            pack_node_to_bin_node(nodes[tm.begin + i], cuts, cut_counts, pg.hist_bins);
        s_nodes[idx] = bn;
        if (bn.meta == 0xe0000000u)
          atomic_store_explicit(reinterpret_cast<threadgroup atomic_uint*>(tree_ok + k), 0u, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong begin = ulong(block) * kGradientRowsPerTile;
  ulong end = min(begin + kGradientRowsPerTile, ulong(gp.rows));
  uint label_cols = gp.label_cols;
  uint nz_g_mask = 0u, nz_h_mask = 0u, bad_g_mask = 0u, bad_h_mask = 0u;
  for (uint step = 0u; step < kGradientRowsPerTile; step += 256u) {
    ulong row = begin + step + lane;
    bool valid = row < end;
    float buf[MaxK];
    float d = 1.0f;
    float weight = 1.0f;
    if (valid) {
      ulong base = row * groups;
      float max_value = -INFINITY;
      for (uint k = 0u; k < groups; ++k) {
        float pval = pp.has_margin ? base_margin[row * pp.margin_groups + k] : base_score[k];
        if (tree_ok[k]) {
          pval += traverse_predict_bin_nodes(s_nodes + k * cap, bins, data, uint(row), pp.rows, pp.cols);
        } else {
          for (uint t = pp.tree_begin; t < pp.trees; ++t) {
            TreeMeta tm = trees[t];
            if ((tm.outputs == 1u && tm.group != k) || tm.round < pp.begin || tm.round >= pp.end) continue;
            pval += leaf_value_numeric(data, uint(row), pp.cols, nodes, tm.begin);
          }
        }
        next_prediction[base + k] = pval;
        buf[k] = pval;
        max_value = max(max_value, pval);
      }
      float2 denom = 0;
      for (uint k = 0u; k < groups; ++k) {
        float e = extended_result(survival_exp(sr(buf[k] - max_value)));
        buf[k] = e;
        denom = accurate_add(denom, float2(e, 0));
      }
      d = denom.x + denom.y;
      weight = gp.has_weight ? weights[row] : 1.0f;
    }
    for (uint k = 0u; k < groups; ++k) {
      float g_abs = 0.0f, h_abs = 0.0f;
      if (valid) {
        float label = labels[row * label_cols + min(k, label_cols - 1u)];
        float prob = buf[k] / d;
        float g = prob - float(uint(label) == k);
        Pair pair{g * weight, max(fabs(g) * weight, 1.0e-16f)};
        output[row * groups + k] = pair;
        uint gb = as_type<uint>(pair.g) & 0x7fffffffu;
        uint hb = as_type<uint>(pair.h) & 0x7fffffffu;
        if (gb >= 0x7f800000u) bad_g_mask |= (1u << k);
        if (hb >= 0x7f800000u) bad_h_mask |= (1u << k);
        if (gb) nz_g_mask |= (1u << k);
        if (hb) nz_h_mask |= (1u << k);
        g_abs = as_type<float>(gb);
        h_abs = as_type<float>(hb);
      }
      float wg = simd_sum(g_abs);
      float wh = simd_sum(h_abs);
      if (slane == 0u) {
        uint slot = warp * (2u * MaxK) + k;
        if (step == 0u) {
          warp_sum[slot] = wg;
          warp_sum[slot + MaxK] = wh;
        } else {
          warp_sum[slot] += wg;
          warp_sum[slot + MaxK] += wh;
        }
      }
    }
  }
  uint tiles = uint((ulong(gp.rows) + kGradientRowsPerTile - 1ul) / kGradientRowsPerTile);
  gradient_scales_fp32_finish_multi<MaxK>(scales_buf, warp_sum, warp_masks,
                                          nz_g_mask, nz_h_mask, bad_g_mask, bad_h_mask,
                                          gp, tiles, lane);
}

kernel void predict_bins_and_gradients_softmax_partial_sums_8_fp32(
    device const float* data [[buffer(0)]], device const Node* nodes [[buffer(1)]],
    device const TreeMeta* trees [[buffer(2)]], device const float* base_score [[buffer(3)]],
    device const float* base_margin [[buffer(4)]], device float* next_prediction [[buffer(5)]],
    device const ushort* bins [[buffer(6)]], device const float* cuts [[buffer(7)]],
    device const uint* cut_counts [[buffer(8)]], device const PredictBinNode* bin_nodes [[buffer(9)]],
    device const float* labels [[buffer(10)]], device const float* weights [[buffer(11)]],
    device Pair* output [[buffer(12)]], device uint* scales_buf [[buffer(13)]],
    constant PredictGradParams& pg [[buffer(14)]],
    threadgroup PredictBinNode* s_nodes [[threadgroup(0)]],
    uint block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  threadgroup float warp_sum[8 * 2 * 8];
  threadgroup uint warp_masks[32];
  threadgroup uint tree_ok[8];
  predict_bins_and_gradients_softmax_partial_sums_fp32_body<8>(
      data, nodes, trees, base_score, base_margin, next_prediction, bins, cuts, cut_counts,
      bin_nodes, labels, weights, output, scales_buf, pg, s_nodes, block, lane, warp_sum, warp_masks, tree_ok);
}

kernel void predict_bins_and_gradients_softmax_partial_sums_fp32(
    device const float* data [[buffer(0)]], device const Node* nodes [[buffer(1)]],
    device const TreeMeta* trees [[buffer(2)]], device const float* base_score [[buffer(3)]],
    device const float* base_margin [[buffer(4)]], device float* next_prediction [[buffer(5)]],
    device const ushort* bins [[buffer(6)]], device const float* cuts [[buffer(7)]],
    device const uint* cut_counts [[buffer(8)]], device const PredictBinNode* bin_nodes [[buffer(9)]],
    device const float* labels [[buffer(10)]], device const float* weights [[buffer(11)]],
    device Pair* output [[buffer(12)]], device uint* scales_buf [[buffer(13)]],
    constant PredictGradParams& pg [[buffer(14)]],
    threadgroup PredictBinNode* s_nodes [[threadgroup(0)]],
    uint block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  threadgroup float warp_sum[8 * 2 * 16];
  threadgroup uint warp_masks[32];
  threadgroup uint tree_ok[16];
  predict_bins_and_gradients_softmax_partial_sums_fp32_body<16>(
      data, nodes, trees, base_score, base_margin, next_prediction, bins, cuts, cut_counts,
      bin_nodes, labels, weights, output, scales_buf, pg, s_nodes, block, lane, warp_sum, warp_masks, tree_ok);
}

// Rare (<0.002%) exact 320-bit ObjectiveMass fallback invoked via indirect
// dispatch ({0, 1, 1} on certified fast-path rounds, {tiles, groups, 1} when
// any component hits a power-of-2 boundary or non-finite/overflow).
kernel void gradient_exact_scales_fallback(device const Pair* gradient [[buffer(0)]],
                                           device uint* scales_buf [[buffer(1)]],
                                           constant GradientParams& p [[buffer(2)]],
                                           uint2 block [[threadgroup_position_in_grid]],
                                           uint lane [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint mass[kGradientPartialWords];
  bool unit_h = (p.objective == 0u || p.objective == kSquaredLog1p) && !p.has_weight && p.groups == 1u;
  uint active_words = unit_h ? kObjectiveMassWords : kGradientPartialWords;
  if (lane < active_words) atomic_store_explicit(mass + lane, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong begin = ulong(block.x) * kGradientRowsPerTile;
  ulong end = min(begin + kGradientRowsPerTile, ulong(p.rows));
  uint group = block.y;
  for (uint step = 0u; step < kGradientRowsPerTile; step += 256u) {
    ulong row = begin + step + lane;
    uint g_bits = 0u, h_bits = 0u;
    if (row < end) {
      auto value = gradient[row * p.groups + group];
      g_bits = as_type<uint>(value.g) & 0x7fffffffu;
      if (!unit_h) h_bits = as_type<uint>(value.h) & 0x7fffffffu;
    }
    mass_simd_add(mass, g_bits);
    if (!unit_h) mass_simd_add(mass + kObjectiveMassWords, h_bits);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint fb_acc_off = gradient_scales_fp32_fb_args_offset(p.groups) + 4u;
  auto fb_acc = reinterpret_cast<device atomic_uint*>(scales_buf) + fb_acc_off;
  auto fb_done = fb_acc + ulong(p.groups) * kGradientPartialWords + group;
  if (lane < active_words) {
    uint out_word = atomic_load_explicit(mass + lane, memory_order_relaxed);
    if (out_word) {
      uint comp = lane < kObjectiveMassWords ? 0u : 1u;
      uint w = comp ? (lane - kObjectiveMassWords) : lane;
      mass_atomic_word(fb_acc + (ulong(group) * 2u + comp) * kObjectiveMassWords, w, out_word);
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  uint tiles = uint((ulong(p.rows) + kGradientRowsPerTile - 1ul) / kGradientRowsPerTile);
  if (lane == 0u) {
    uint done = atomic_fetch_add_explicit(fb_done, 1u, memory_order_relaxed) + 1u;
    atomic_store_explicit(mass, uint(done == tiles), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (atomic_load_explicit(mass, memory_order_relaxed)) {
    threadgroup_barrier(mem_flags::mem_device);
    if (lane == 0u) atomic_store_explicit(fb_done, 0u, memory_order_relaxed);
    if (lane < 2u) {
      gradient_scales_finish_component(fb_acc, reinterpret_cast<device float2*>(scales_buf),
                                       group, p.groups, lane, p.rows, p.flags, unit_h && lane == 1u);
    }
  }
}
