// Certified float32 screening of scalar numeric split candidates. Each lane
// encloses the exact float32 gain that the software scorer returns
// for its forward/backward candidates. Only candidates whose upper bound
// reaches the best certified lower bound of the same node, or that cannot be
// classified, run that exact scorer. A skipped candidate's exact gain is
// strictly below another candidate's, so it can neither win nor tie. With a
// per-feature cutoff the Split written here is byte-identical to the
// unscreened kernel. The node cutoff below relaxes this only for features
// that cannot reach the node maximum.
//
// When forming native float32 bounds, each result passes
// through an outward step before further use, which keeps each bound valid for
// correctly rounded RTE or RTZ arithmetic and prevents contraction. Magnitude
// guards keep operands finite and normal. Values near zero widen to a normal
// absolute floor, so flushed subnormal results cannot shrink an interval.
constant float kScreenFloor = 0x1p-100f;
enum : uint { kScreenInvalid = 0, kScreenValid = 1, kScreenUncertain = 2 };
enum : uint { kScreenSubtracted = 0, kScreenTerminal = 1, kScreenRoot = 2 };

inline float screen_down(float value, uint steps = 1) {
  uint bits = as_type<uint>(value), magnitude = bits & 0x7fffffffu;
  if (magnitude < 0x0d800000u) return -kScreenFloor;  // |value| < 2^-100
  if (magnitude > 0x7f800000u || bits == 0xff800000u) return value;  // NaN, -inf
  return as_type<float>((bits >> 31) ? bits + steps : bits - steps);
}
inline float screen_up(float value, uint steps = 1) {
  uint bits = as_type<uint>(value), magnitude = bits & 0x7fffffffu;
  if (magnitude < 0x0d800000u) return kScreenFloor;
  if (magnitude > 0x7f800000u || bits == 0x7f800000u) return value;  // NaN, +inf
  return as_type<float>((bits >> 31) ? bits - steps : bits + steps);
}

// One-sided steps for values known to be positive: zero becomes NaN going
// down and +inf becomes NaN going up, so range checks reject them.
inline float screen_down_positive(float value, uint steps) { return as_type<float>(as_type<uint>(value) - steps); }
inline float screen_up_positive(float value, uint steps) { return as_type<float>(as_type<uint>(value) + steps); }

// Metal comparisons may flush subnormal gains. A skipped candidate must still
// compare strictly below the certified one, so a cutoff never lies inside the
// open subnormal/zero band; values there drop to -2^-126 (still a lower bound).
inline float screen_safe_cutoff(float value) {
  uint magnitude = as_type<uint>(value) & 0x7fffffffu;
  return magnitude < 0x00800000u ? -0x1p-126f : value;
}
inline float screen_decode_key(uint key) {
  // Inverse of fp32_order_key for finite values; zero is the cleared state.
  if (!key) return -INFINITY;
  return as_type<float>((key & 0x80000000u) ? key ^ 0x80000000u : ~key);
}

// Enclose the scorer's binary64 statistic RN64(value) * 2^-E between floats.
// The leading 24 bits of |value| truncate to an exact float32 significand;
// RN64 cannot leave that 24-bit cell, whose ends are representable. E is the
// scorer's own scale decoding. Magnitudes outside [2^-60, 2^61) are refused.
inline bool screen_statistic(long value, float scale, thread float& lo, thread float& hi) {
  if (!value) { lo = hi = 0; return true; }
  ulong bits = as_type<ulong>(value);
  ulong magnitude = value < 0 ? 0ul - bits : bits;
  uint top = 63 - uint(clz(magnitude));
  uint significand = top > 23 ? uint(magnitude >> (top - 23)) : uint(magnitude << (23 - top));
  bool inexact = top > 23 && (magnitude & ((1ul << (top - 23)) - 1));
  uint scale_bits = as_type<uint>(scale), power = (scale_bits >> 23) & 255;
  int exponent = power ? int(power) - 127 : 31 - int(clz(scale_bits & 0x7fffffu)) - 149;
  int biased = int(top) - exponent + 127;
  if (biased < 67 || biased > 187) return false;
  uint low = (uint(biased) << 23) | (significand & 0x7fffffu);
  float a = as_type<float>(low), b = as_type<float>(low + uint(inexact));
  lo = value < 0 ? -b : a;
  hi = value < 0 ? -a : b;
  return true;
}

// Bound RN64(RN64(G * G) / RN64(H + lambda)) for zero L1 and no
// clamps. The 2^-22 allowance also encloses the legacy float-weight
// gain checked by the native probe. The guards below keep that weight,
// its square and the gain normal. A zero gradient gives a zero score.
inline bool screen_gain(long gradient, float scale, float h_lo, float h_hi,
                        constant SplitParams& p, thread float& lo, thread float& hi) {
  if (!gradient) { lo = hi = 0; return true; }
  float g_lo, g_hi;
  if (!screen_statistic(gradient, scale, g_lo, g_hi)) return false;
  float small = gradient < 0 ? -g_hi : g_lo, large = gradient < 0 ? -g_lo : g_hi;
  float d_lo = screen_down(h_lo + p.reg_lambda), d_hi = screen_up(h_hi + p.reg_lambda);
  if (!(d_lo >= 0x1p-62f && d_hi <= 0x1p62f)) return false;
  // Positive normal operands: small/d_hi > 2^(e(small) - e(d_hi) - 1) and
  // large/d_lo < 2^(e(large) + 1 - e(d_lo)) keep |w| inside (2^-62, 2^62).
  int w_min = int(as_type<uint>(small) >> 23) - int(as_type<uint>(d_hi) >> 23) - 1;
  int w_max = int(as_type<uint>(large) >> 23) - int(as_type<uint>(d_lo) >> 23) + 1;
  if (w_min < -62 || w_max > 62) return false;
  // The remaining operands and results are positive. A one-sided bit step is
  // then outward for finite results; an underflowed or overflowed quotient
  // becomes NaN or out of range and fails the checks below. Wider steps on
  // quotients tolerate a non-correctly rounded native division.
  float x_lo = screen_down_positive(screen_down_positive(small * small, 1) / d_hi, 4);
  float x_hi = screen_up_positive(screen_up_positive(large * large, 1) / d_lo, 4);
  if (!(x_lo >= 0x1p-100f && x_hi <= 0x1p100f)) return false;
  lo = screen_down_positive(x_lo * (1 - 0x1p-22f), 1);
  hi = screen_up_positive(x_hi * (1 + 0x1p-22f), 1);
  return true;
}

// Convert the two unsigned 32-bit limbs, add them, and apply the scorer's
// power-of-two scale. On the guarded normal range the scaling is exact. Each
// conversion and the addition err by at most 2^-23 relative (RTE or RTZ).
inline float screen_native_magnitude(long value, float scale) {
  uint power = (as_type<uint>(scale) >> 23) & 255u;
  if (power < 2 || power > 253) return INFINITY;
  ulong bits = as_type<ulong>(value);
  ulong magnitude = value < 0 ? 0ul - bits : bits;
  float unscaled = fma(float(uint(magnitude >> 32)), 0x1p32f, float(uint(magnitude)));
  return unscaled * as_type<float>((254u - power) << 23);
}

// Reject a poor native quotient before using it in an enclosure. The callers
// bound the operands away from overflow and underflow. The fused residual
// gives a relative quotient error below 2^-19 when this check passes.
inline bool screen_native_quotient(float numerator, float denominator, thread float& quotient) {
  quotient = fast::divide(numerator, denominator);
  return fabs(fma(-quotient, denominator, numerator)) <= numerator * 0x1p-20f;
}

// For nonnegative lambda the curvature addition cannot cancel. The guarded
// ranges keep G^2, G/D, its square, and G^2/D finite and normal. Converting
// G and H, forming the quotient, and the software scorer's rounding cost
// less than 2^-16 relative in total, including the native division error
// budget used by screen_gain. Step outward again at the interval endpoints.
inline bool screen_native_gain(long gradient, float scale, float hessian, float lambda,
                               thread float& lo, thread float& hi) {
  if (!gradient) { lo = hi = 0; return true; }
  float g = screen_native_magnitude(gradient, scale);
  float d = hessian + lambda;
  if (!(lambda >= 0 && g >= 0x1p-30f && g <= 0x1p30f && d >= 0x1p-30f && d <= 0x1p30f))
    return false;
  float gain;
  if (!screen_native_quotient(g * g, d, gain)) return false;
  lo = screen_down_positive(gain * (1 - 0x1p-19f), 1);
  hi = screen_up_positive(gain * (1 + 0x1p-19f), 1);
  return true;
}

// Classify one child: kScreenInvalid when the exact scorer certainly rejects
// its Hessian, kScreenUncertain when that or its gain bound is undecided.
__attribute__((noinline))
static uint screen_child(long2 sums, float2 scale, constant SplitParams& p,
                         thread float& lo, thread float& hi) {
  if (sums.y <= 0) return kScreenInvalid;
  float h_lo, h_hi;
  if (!screen_statistic(sums.y, scale.y, h_lo, h_hi)) return kScreenUncertain;
  // The scorer compares binary64 H against abs(min_child_weight).
  float minimum = fabs(p.min_child_weight);
  if (h_hi < minimum) return kScreenInvalid;
  if (!(h_lo >= minimum)) return kScreenUncertain;
  return screen_gain(sums.x, scale.x, h_lo, h_hi, p, lo, hi) ? kScreenValid : kScreenUncertain;
}

// The parent gain is the same expression for the node total, without the
// min_child_weight test. A nonpositive Hessian gives exactly zero.
template <bool NativeOnly = false>
inline bool screen_parent_gain(long2 sums, float2 scale, constant SplitParams& p,
                               thread float& lo, thread float& hi) {
  if (sums.y <= 0) { lo = hi = 0; return true; }
  float h = screen_native_magnitude(sums.y, scale.y);
  if (h >= 0x1p-60f && h <= 0x1p30f && screen_native_gain(sums.x, scale.x, h, p.reg_lambda, lo, hi))
    return true;
  if (NativeOnly) return false;
  float h_lo, h_hi;
  return screen_statistic(sums.y, scale.y, h_lo, h_hi) &&
         screen_gain(sums.x, scale.x, h_lo, h_hi, p, lo, hi);
}

// Tight +-2^-22 parent gain enclosure using exact integer-to-fp32 screen_gain
// (zero binary64). Used in fused screening to avoid wide +-2^-16
// uncertainty bands when parent_gain >> split_gain.
inline bool screen_parent_gain_tight(long2 sums, float2 scale, constant SplitParams& p,
                                     thread float& lo, thread float& hi) {
  if (sums.y <= 0) { lo = hi = 0; return true; }
  float h_lo, h_hi;
  return screen_statistic(sums.y, scale.y, h_lo, h_hi) &&
         screen_gain(sums.x, scale.x, h_lo, h_hi, p, lo, hi);
}

// Tight +-2^-22 candidate enclosure using screen_child (zero binary64).
// Used only on rare lanes that survive the fast native filter to prune
// false-positive survivors before emitting or overflowing.
__attribute__((noinline))
static uint screen_candidate_tight(long2 left, long2 right, float2 scale, float parent_lo,
                                   float parent_hi, constant SplitParams& p,
                                   thread float& lo, thread float& hi) {
  if (left.y <= 0 || right.y <= 0) return kScreenInvalid;
  float a_lo, a_hi, b_lo, b_hi;
  uint a = screen_child(left, scale, p, a_lo, a_hi);
  if (a == kScreenInvalid) return kScreenInvalid;
  uint b = screen_child(right, scale, p, b_lo, b_hi);
  if (b == kScreenInvalid) return kScreenInvalid;
  if (a != kScreenValid || b != kScreenValid) return kScreenUncertain;
  float sum_lo = screen_down(a_lo + b_lo), sum_hi = screen_up(a_hi + b_hi);
  lo = screen_down(sum_lo - parent_hi);
  hi = screen_up(sum_hi - parent_lo);
  return kScreenValid;
}

// A certainly invalid child makes the exact scorer return before any write,
// whatever the other child is. Otherwise enclose RN32(RN64(RN64(lg + rg)
// - parent_gain)), using monotonicity of each rounding.
struct ScreenFastScale {
  float inv_g, inv_h;
  ulong minimum_h;
  bool valid;
};

inline ScreenFastScale make_screen_fast_scale(float2 scale, constant SplitParams& p) {
  uint pg = (as_type<uint>(scale.x) >> 23) & 255u;
  uint ph = (as_type<uint>(scale.y) >> 23) & 255u;
  bool valid = pg >= 2u && pg <= 253u && ph >= 2u && ph <= 253u && p.reg_lambda >= 0.0f;
  return ScreenFastScale{
      valid ? as_type<float>((254u - pg) << 23) : INFINITY,
      valid ? as_type<float>((254u - ph) << 23) : INFINITY,
      screen_minimum_hessian(p.min_child_weight, ph), valid};
}

inline float screen_native_pos(long value, float inv_scale) {
  ulong magnitude = as_type<ulong>(value);
  float unscaled = fma(float(uint(magnitude >> 32)), 0x1p32f, float(uint(magnitude)));
  return unscaled * inv_scale;
}

inline float screen_native_mag(long value, float inv_scale) {
  ulong bits = as_type<ulong>(value);
  ulong magnitude = value < 0 ? 0ul - bits : bits;
  float unscaled = fma(float(uint(magnitude >> 32)), 0x1p32f, float(uint(magnitude)));
  return unscaled * inv_scale;
}

inline float screen_native_sgn(long value, float inv_scale) {
  ulong bits = as_type<ulong>(value);
  bool neg = value < 0;
  ulong magnitude = neg ? (0ul - bits) : bits;
  float unscaled = fma(float(uint(magnitude >> 32)), 0x1p32f, float(uint(magnitude)));
  float scaled = unscaled * inv_scale;
  return neg ? -scaled : scaled;
}

// Compute safe nowrap upper bound min(2^26, 1.875 * 2^62 * inv_scale) without
// overflowing to infinity when inv_scale is large.
inline float screen_fp32_nowrap_limit(float inv_scale) {
  float raw = inv_scale < 0x1p60f ? (0x1.e0p62f * inv_scale) : 0x1p26f;
  return fmin(0x1p26f, raw);
}

// Branchless outward step for finite values |a| <= 2^102.
inline float screen_down_fast(float a) { return a - fmax(fabs(a) * 0x1p-22f, kScreenFloor); }
inline float screen_up_fast(float a) { return a + fmax(fabs(a) * 0x1p-22f, kScreenFloor); }

// Precomputed node-level constants for the exact half-child symmetric identity:
//   Delta = G_A * Q_P - G_P * D_A,  Q_P = H_P + 2*lambda,  D_B = Q_P - D_A,
//   Gain  = Delta^2 / (D_A * D_B * Q_P) - lambda * S_P / Q_P.
// Choosing A = smaller-Hessian child (H_A <= H_P/2) ensures D_B >= Q_P/2 (zero
// cancellation) and halves int64->float32 conversions from 4 to 2 per candidate.
struct ScreenDeltaNode {
  float q_p, inv_qp, abs_gp, c_lo, c_hi;
};

inline ScreenDeltaNode make_screen_delta_node(long2 total_int, ScreenFastScale fs,
                                              float parent_lo, float parent_hi,
                                              constant SplitParams& p) {
  ScreenDeltaNode dn{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (!fs.valid || total_int.y <= 0 || !(p.reg_lambda >= 0.0f)) return dn;
  if (p.reg_lambda > 0.0f && !(p.reg_lambda >= 0x1p-120f)) return dn;
  float h_p = screen_native_pos(total_int.y, fs.inv_h);
  float abs_gp = screen_native_mag(total_int.x, fs.inv_g);
  float q_p = h_p + 2.0f * p.reg_lambda;
  if (!(h_p >= 0x1p-60f && h_p <= 0x1p30f && q_p >= 0x1p-20f && q_p <= 0x1p22f &&
        (abs_gp == 0.0f || abs_gp >= 0x1p-38f) && abs_gp <= 0x1p21f &&
        parent_hi >= 0.0f && parent_hi <= 0x1p64f)) return dn;
  float inv_qp;
  if (!screen_native_quotient(1.0f, q_p, inv_qp)) return dn;
  if (parent_hi == 0.0f) {
    dn.q_p = q_p; dn.inv_qp = inv_qp; dn.abs_gp = abs_gp;
    return dn;
  }
  float base_lo = 0.0f, base_hi = 0.0f;
  if (p.reg_lambda > 0.0f) {
    float r_num_hi = p.reg_lambda * parent_hi;
    if (r_num_hi < 0x1p-100f) {
      base_hi = 0x1p-78f;
    } else {
      float r_hi = r_num_hi * inv_qp;
      if (!(r_hi <= 0x1p100f)) return dn;
      base_hi = fmax(r_hi * (1.0f + 0x1p-16f), 0x1p-98f);
      float r_num_lo = p.reg_lambda * max(parent_lo, 0.0f);
      if (r_num_lo >= 0x1p-100f) {
        float r_lo = r_num_lo * inv_qp;
        if (r_lo >= 0x1p-99f) base_lo = r_lo * (1.0f - 0x1p-16f);
      }
    }
  }
  float eps_p = fmax(parent_hi * 0x1p-44f, kScreenFloor);
  float c_hi = screen_up_fast(base_hi + eps_p);
  float c_lo = screen_down_fast(base_lo - eps_p);
  if (isfinite(c_lo) && isfinite(c_hi)) {
    dn.q_p = q_p;
    dn.inv_qp = inv_qp;
    dn.abs_gp = abs_gp;
    dn.c_lo = c_lo;
    dn.c_hi = c_hi;
  }
  return dn;
}

// Fused parent-gain + Delta node setup. For NativeOnly kernels this eliminates
// duplicate int64->fp32 conversions, IEEE divisions, and parent_lo/parent_hi state.
template <bool NativeOnly>
inline bool screen_prepare_delta_node(long2 total_int, float2 scale, ScreenFastScale fs,
                                      constant SplitParams& p, thread float& parent_lo,
                                      thread float& parent_hi, thread ScreenDeltaNode& dn) {
  dn = ScreenDeltaNode{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (!NativeOnly) {
    if (!screen_parent_gain<false>(total_int, scale, p, parent_lo, parent_hi)) return false;
    dn = make_screen_delta_node(total_int, fs, parent_lo, parent_hi, p);
    return true;
  }
  if (!fs.valid || !(p.reg_lambda >= 0.0f)) return false;
  if (total_int.y <= 0) return true;
  if (p.reg_lambda > 0.0f && !(p.reg_lambda >= 0x1p-120f)) return false;
  float h_p = screen_native_pos(total_int.y, fs.inv_h);
  float abs_gp = screen_native_mag(total_int.x, fs.inv_g);
  float d_p = h_p + p.reg_lambda;
  float q_p = d_p + p.reg_lambda;
  if (!(h_p >= 0x1p-60f && h_p <= 0x1p30f && q_p >= 0x1p-20f && q_p <= 0x1p22f &&
        (abs_gp == 0.0f || abs_gp >= 0x1p-38f) && abs_gp <= 0x1p21f)) return false;
  float inv_qp;
  if (!screen_native_quotient(1.0f, q_p, inv_qp)) return false;
  if (abs_gp == 0.0f) {
    dn = ScreenDeltaNode{q_p, inv_qp, 0.0f, 0.0f, 0.0f};
    return true;
  }
  float sp_gain;
  if (!screen_native_quotient(abs_gp * abs_gp, d_p, sp_gain)) return false;
  if (!(sp_gain >= 0x1p-99f && sp_gain <= 0x1p64f)) return false;
  float base_lo = 0.0f, base_hi = 0.0f;
  if (p.reg_lambda > 0.0f) {
    float r_num = p.reg_lambda * sp_gain;
    if (r_num < 0x1p-100f) {
      base_hi = 0x1p-78f;
    } else {
      float r = r_num * inv_qp;
      if (!(r <= 0x1p100f)) return false;
      base_hi = fmax(r * (1.0f + 0x1p-15f), 0x1p-98f);
      base_lo = r >= 0x1p-99f ? r * (1.0f - 0x1p-15f) : 0.0f;
    }
  }
  float eps_p = fmax((sp_gain * (1.0f + 0x1p-16f)) * 0x1p-44f, kScreenFloor);
  float c_hi = screen_up_fast(base_hi + eps_p);
  float c_lo = screen_down_fast(base_lo - eps_p);
  if (!(isfinite(c_lo) && isfinite(c_hi))) return false;
  dn = ScreenDeltaNode{q_p, inv_qp, abs_gp, c_lo, c_hi};
  return true;
}

// Certified division-free multiply-only reject constant K_rej for Stage-1 Delta:
// when d_hi^2 < K_rej * (D_A * D_B), exact split gain is strictly < cutoff.
inline float screen_delta_reject_k(ScreenDeltaNode dn, float cutoff) {
  if (!(dn.inv_qp > 0.0f) || !(cutoff > -INFINITY)) return 0.0f;
  float need_t1 = screen_down_fast(cutoff + dn.c_lo);
  if (!(need_t1 >= 0x1p-60f && need_t1 <= 0x1p60f)) return 0.0f;
  float k_raw = need_t1 * dn.q_p;
  return (k_raw >= 0x1p-80f && k_raw <= 0x1p80f) ? (k_raw * (1.0f - 0x1p-15f)) : 0.0f;
}

// Node-level setup for cancellation-free Certified FP32 Delta screening:
//   Delta = G_L * Q_P - G_P * D_L,  Q_P = H_P + 2*lambda,
//   Gain  = Delta^2 / (D_L * D_R * Q_P) - lambda * S_P / Q_P.
// Eliminates parent_gain cancellation completely (up to 8000x tighter than
// G_L^2/D_L + G_R^2/D_R - parent_gain when parent_gain >> split_gain!) while
// supporting up to 67M rows (2^26).
inline bool screen_prepare_fp32_delta(long2 total_int, ScreenFastScale fs, constant SplitParams& p,
                                      thread ScreenDeltaNode& dn, thread float& tot_g,
                                      thread float& tot_h) {
  dn = ScreenDeltaNode{0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (!fs.valid || total_int.y <= 0 || !(p.reg_lambda >= 0.0f)) return false;
  if (p.reg_lambda > 0.0f && !(p.reg_lambda >= 0x1p-120f)) return false;
  tot_h = screen_native_pos(total_int.y, fs.inv_h);
  tot_g = screen_native_sgn(total_int.x, fs.inv_g);
  float abs_gp = fabs(tot_g);
  float d_p = tot_h + p.reg_lambda;
  float q_p = d_p + p.reg_lambda;
  float max_h = screen_fp32_nowrap_limit(fs.inv_h);
  float max_g = screen_fp32_nowrap_limit(fs.inv_g);
  if (!(tot_h >= 0x1p-60f && tot_h <= max_h && q_p >= 0x1p-20f && q_p <= 0x1p26f &&
        abs_gp <= max_g)) return false;
  float inv_qp;
  if (!screen_native_quotient(1.0f, q_p, inv_qp)) return false;
  if (abs_gp == 0.0f || p.reg_lambda == 0.0f) {
    dn = ScreenDeltaNode{q_p, inv_qp, abs_gp, 0.0f, 0.0f};
    return true;
  }
  float sp_gain = 0.0f;
  if (abs_gp >= 0x1p-38f) {
    if (!screen_native_quotient(abs_gp * abs_gp, d_p, sp_gain) || !(sp_gain <= 0x1p64f))
      return false;
  }
  float base_lo = 0.0f, base_hi = 0.0f;
  float r_num = p.reg_lambda * sp_gain;
  if (r_num < 0x1p-100f) {
    base_hi = 0x1p-78f;
  } else {
    float r = r_num * inv_qp;
    if (!(r <= 0x1p100f)) return false;
    base_hi = fmax(r * (1.0f + 0x1p-15f), 0x1p-98f);
    base_lo = r >= 0x1p-99f ? r * (1.0f - 0x1p-15f) : 0.0f;
  }
  float eps_p = fmax((sp_gain * (1.0f + 0x1p-16f)) * 0x1p-44f, kScreenFloor);
  float c_hi = screen_up_fast(base_hi + eps_p);
  float c_lo = screen_down_fast(base_lo - eps_p);
  if (!(isfinite(c_lo) && isfinite(c_hi))) return false;
  dn = ScreenDeltaNode{q_p, inv_qp, abs_gp, c_lo, c_hi};
  return true;
}

inline float screen_fp32_delta_k(ScreenDeltaNode dn, float cutoff) {
  float k_raw = screen_delta_reject_k(dn, cutoff);
  return (k_raw > 0.0f && k_raw <= 0x1p70f) ? (k_raw * (1.0f - 0x1p-16f)) : 0.0f;
}

// Zero-division Certified FP32 Delta multiply-reject filter (~10 single-cycle ops).
// Rejects ~98.5% of bins with ZERO divisions and ZERO live enclosure VGPRs.
// Always pass the SMALLER child A=(lg, lh) so Delta = G_A*Q_P - G_P*D_A has zero
// cancellation even on 99.5% sparse columns (where pres << miss).
inline bool screen_fp32_delta_may_beat(float lg, float lh, float rh, float tot_g,
                                       ScreenDeltaNode dn, float err_g, float err_hl,
                                       float err_hr, float mcw, float lam, float k_rej,
                                       bool a_nonneg, bool b_nonneg) {
  float hl_hi = lh + err_hl;
  float hr_hi = rh + err_hr;
  if ((a_nonneg ? (lh <= 0.0f) : (hl_hi <= 0.0f)) ||
      (b_nonneg ? (rh <= 0.0f) : (hr_hi <= 0.0f)) ||
      hl_hi < mcw || hr_hi < mcw) return false;
  float dl = fmax(lh, 0.0f) + lam;
  float p1 = lg * dn.q_p;
  float p2 = tot_g * dl;
  float d_hi = fabs(p1 - p2) +
               fma(err_g, dn.q_p, fma(dn.abs_gp, err_hl, (fabs(p1) + fabs(p2)) * 0x1p-19f));
  float den_lo = (fmax(lh - err_hl, mcw) + lam) * (fmax(rh - err_hr, mcw) + lam);
  return !(d_hi * d_hi < k_rej * den_lo);
}

// Cancellation-free Certified FP32 Delta enclosure (invoked ONLY on chunks where
// simd_any(may_beat) is true — ~1.5% of chunks when node_cut is warm).
inline uint screen_fp32_delta_enclose(float lg, float lh, float rh,
                                      float tot_g, ScreenDeltaNode dn,
                                      float err_g, float err_hl, float err_hr,
                                      float mcw, float lam, float k_rej_fp32,
                                      bool a_nonneg, bool b_nonneg,
                                      thread float& lo, thread float& hi) {
  float hl_hi = lh + err_hl;
  float hr_hi = rh + err_hr;
  if ((a_nonneg ? (lh <= 0.0f) : (hl_hi <= 0.0f)) ||
      (b_nonneg ? (rh <= 0.0f) : (hr_hi <= 0.0f)) ||
      hl_hi < mcw || hr_hi < mcw) return kScreenInvalid;
  float dl = fmax(lh, 0.0f) + lam;
  float p1 = lg * dn.q_p;
  float p2 = tot_g * dl;
  float ad = fabs(p1 - p2);
  float err_d = fma(err_g, dn.q_p, fma(dn.abs_gp, err_hl, (fabs(p1) + fabs(p2)) * 0x1p-19f));
  float d_hi = ad + err_d;
  float sq_hi = d_hi * d_hi;
  float dl_lo = fmax(lh - err_hl, mcw) + lam;
  float dr_lo = fmax(rh - err_hr, mcw) + lam;
  float den_lo = dl_lo * dr_lo;
  if (sq_hi < k_rej_fp32 * den_lo) {
    lo = -INFINITY;
    hi = -INFINITY;
    return kScreenValid;
  }
  float inv_den;
  if (!screen_native_quotient(dn.inv_qp, den_lo, inv_den)) return kScreenUncertain;
  float q_hi = sq_hi * inv_den;
  if (!(q_hi <= 0x1p100f)) return kScreenUncertain;
  float t1_hi = fmax(q_hi * (1.0f + 0x1p-16f), 0x1p-98f);
  hi = screen_up_fast(t1_hi - dn.c_lo);
  lo = -INFINITY;
  float hl_lo = lh - err_hl;
  float hr_lo = rh - err_hr;
  if (hl_lo > 0.0f && hr_lo > 0.0f && hl_lo >= mcw && hr_lo >= mcw) {
    float d_lo = fmax(0.0f, ad - err_d);
    float den_hi = (hl_hi + lam) * (hr_hi + lam);
    float scale_lo = fmax(0.0f, fma(-fmax(0.0f, den_hi - den_lo),
                                    inv_den * (dn.q_p * (1.0f + 0x1p-16f)), 1.0f));
    float q_lo = ((d_lo * d_lo) * inv_den) * scale_lo;
    float t1_lo = q_lo >= 0x1p-60f ? q_lo * (1.0f - 0x1p-16f) : 0.0f;
    lo = screen_down_fast(t1_lo - dn.c_hi);
  }
  return kScreenValid;
}

inline float screen_reject_threshold(float parent_lo, float cutoff) {
  if (!(cutoff > -INFINITY)) return 0.0f;
  float cut_below = screen_down(cutoff, 2);
  float t_raw = screen_down(parent_lo + cut_below, 2);
  if (!(t_raw >= 0x1p-60f && t_raw <= 0x1p60f)) return 0.0f;
  return screen_down_positive(t_raw * (1.0f - 0x1p-17f), 2);
}

template <bool NativeOnly = false>
inline uint screen_candidate_delta(long2 left, long2 right, long2 total_int, float2 scale,
                                   ScreenFastScale fs, ScreenDeltaNode dn,
                                   float parent_lo, float parent_hi, constant SplitParams& p,
                                   thread float& lo, thread float& hi, float k_rej = 0.0f) {
  if (left.y <= 0 || right.y <= 0) return kScreenInvalid;
  if (fs.valid) {
    if (ulong(min(left.y, right.y)) < fs.minimum_h) return kScreenInvalid;
    bool x_no_wrap = ((left.x ^ total_int.x) & (right.x ^ total_int.x)) >= 0;
    if (dn.inv_qp > 0.0f && x_no_wrap) {
      long2 a = (left.y <= right.y) ? left : right;
      float h = screen_native_pos(a.y, fs.inv_h);
      float g = screen_native_mag(a.x, fs.inv_g);
      float d_a = h + p.reg_lambda;
      if (h >= 0x1p-60f && d_a >= 0x1p-20f && d_a <= 0x1p21f &&
          (g == 0.0f || g >= 0x1p-20f) && g <= 0x1p20f) {
        float p1 = g * dn.q_p;
        float p2 = dn.abs_gp * d_a;
        float m = p1 + p2;
        float ad = ((a.x ^ total_int.x) < 0) ? m : fabs(p1 - p2);
        float err = m * 0x1p-19f;
        float d_hi = ad + err;
        float sq_hi = d_hi * d_hi;
        float den = d_a * (dn.q_p - d_a);
        if (sq_hi < k_rej * den) {
          lo = -INFINITY;
          hi = -INFINITY;
          return kScreenValid;
        }
        float inv_den;
        if (screen_native_quotient(dn.inv_qp, den, inv_den)) {
          float q_hi = sq_hi * inv_den;
          if (q_hi <= 0x1p100f) {
            float t1_hi = fmax(q_hi * (1.0f + 0x1p-16f), 0x1p-98f);
            float d_lo = fmax(0.0f, ad - err);
            float q_lo = (d_lo * d_lo) * inv_den;
            float t1_lo = q_lo >= 0x1p-60f ? q_lo * (1.0f - 0x1p-16f) : 0.0f;
            lo = screen_down_fast(t1_lo - dn.c_hi);
            hi = screen_up_fast(t1_hi - dn.c_lo);
            return kScreenValid;
          }
        }
      }
    }
  }
  if (NativeOnly) return kScreenUncertain;
  float a_lo, a_hi, b_lo, b_hi;
  uint a = screen_child(left, scale, p, a_lo, a_hi);
  if (a == kScreenInvalid) return kScreenInvalid;
  uint b = screen_child(right, scale, p, b_lo, b_hi);
  if (b == kScreenInvalid) return kScreenInvalid;
  if (a != kScreenValid || b != kScreenValid) return kScreenUncertain;
  float sum_lo = screen_down(a_lo + b_lo), sum_hi = screen_up(a_hi + b_hi);
  lo = screen_down(sum_lo - parent_hi);
  hi = screen_up(sum_hi - parent_lo);
  return kScreenValid;
}

// Ultra-lean cancellation-free Stage-2 Delta bound (zero ScreenDeltaNode struct).
// Invoked ONLY on rare candidates surviving Stage-1 screen_candidate_fast.
inline bool screen_delta_bound_lean(long2 left, long2 total_int, ScreenFastScale fs,
                                    float parent_lo, float parent_hi, constant SplitParams& p,
                                    thread float& lo, thread float& hi) {
  long2 right = total_int - left;
  if (!fs.valid || left.y <= 0 || right.y <= 0 || total_int.y <= 0 ||
      ((left.x ^ total_int.x) & (right.x ^ total_int.x)) < 0) return false;
  if (p.reg_lambda > 0.0f && !(p.reg_lambda >= 0x1p-120f)) return false;
  float h_p = screen_native_pos(total_int.y, fs.inv_h);
  float q_p = h_p + 2.0f * p.reg_lambda;
  float abs_gp = screen_native_mag(total_int.x, fs.inv_g);
  if (!(h_p >= 0x1p-60f && h_p <= 0x1p30f && q_p >= 0x1p-20f && q_p <= 0x1p22f &&
        (abs_gp == 0.0f || abs_gp >= 0x1p-38f) && abs_gp <= 0x1p21f &&
        parent_hi >= 0.0f && parent_hi <= 0x1p64f)) return false;
  long2 a = (left.y <= right.y) ? left : right;
  float h = screen_native_pos(a.y, fs.inv_h);
  float g = screen_native_mag(a.x, fs.inv_g);
  float d_a = h + p.reg_lambda;
  if (!(h >= 0x1p-60f && d_a >= 0x1p-20f && d_a <= 0x1p21f &&
        (g == 0.0f || g >= 0x1p-20f) && g <= 0x1p20f)) return false;
  float p1 = g * q_p, p2 = abs_gp * d_a, m = p1 + p2;
  float ad = ((a.x ^ total_int.x) < 0) ? m : fabs(p1 - p2);
  float err = m * 0x1p-19f;
  float d_hi = ad + err, d_lo = fmax(0.0f, ad - err);
  float den = (d_a * (q_p - d_a)) * q_p;
  float q_hi;
  if (!screen_native_quotient(d_hi * d_hi, den, q_hi) || !(q_hi <= 0x1p100f)) return false;
  float t1_hi = fmax(q_hi * (1.0f + 0x1p-16f), 0x1p-98f);
  float q_lo = 0.0f;
  if (d_lo > 0.0f && !screen_native_quotient(d_lo * d_lo, den, q_lo)) return false;
  float t1_lo = q_lo >= 0x1p-60f ? q_lo * (1.0f - 0x1p-16f) : 0.0f;
  float r_lo = 0.0f, r_hi = 0.0f;
  if (p.reg_lambda > 0.0f && parent_hi > 0.0f) {
    float inv_qp;
    if (!screen_native_quotient(1.0f, q_p, inv_qp)) return false;
    float r_num_hi = p.reg_lambda * parent_hi;
    if (r_num_hi < 0x1p-100f) {
      r_hi = 0x1p-78f;
    } else {
      float rv = r_num_hi * inv_qp;
      if (!(rv <= 0x1p100f)) return false;
      r_hi = fmax(rv * (1.0f + 0x1p-16f), 0x1p-98f);
      float r_num_lo = p.reg_lambda * max(parent_lo, 0.0f);
      if (r_num_lo >= 0x1p-100f) {
        float rl = r_num_lo * inv_qp;
        if (rl >= 0x1p-99f) r_lo = rl * (1.0f - 0x1p-16f);
      }
    }
  }
  float eps = fmax(parent_hi * 0x1p-44f, kScreenFloor);
  lo = screen_down_fast(t1_lo - screen_up_fast(r_hi + eps));
  hi = screen_up_fast(t1_hi - screen_down_fast(r_lo - eps));
  return isfinite(lo) && isfinite(hi);
}

// Stage-2 cancellation-free Delta survivor filter for up to 32 candidates held
// in a single SIMD group. Kept inline and uses screen_delta_bound_lean so
// Stage-1 VGPRs stay minimal and *_native kernels remain leaf kernels.
inline bool screen_delta_filter_warp(
    bool keep, long2 held_left, long2 total_int, ScreenFastScale fs,
    float parent_lo, float parent_hi, constant SplitParams& p,
    bool node_cut_enabled, device atomic_uint* cell, uint lane,
    thread float& held_hi, thread float& final_cutoff) {
  float d_lo = -INFINITY;
  if (keep) {
    float lo = 0, hi = 0;
    if (screen_delta_bound_lean(held_left, total_int, fs, parent_lo, parent_hi, p, lo, hi)) {
      held_hi = min(held_hi, hi);
      d_lo = lo;
    }
  }
  float max_lo = simd_max(d_lo);
  if (max_lo > -INFINITY) {
    float safe_lo = screen_safe_cutoff(max_lo);
    if (safe_lo > final_cutoff) {
      final_cutoff = safe_lo;
      if (node_cut_enabled && lane == 0) {
        uint key = fp32_order_key(safe_lo);
        uint cur = atomic_load_explicit(cell, memory_order_relaxed);
        if (key > cur) atomic_fetch_max_explicit(cell, key, memory_order_relaxed);
      }
    }
  }
  return keep && (held_hi >= final_cutoff);
}

template <bool NativeOnly = false>
inline uint screen_candidate_fast(long2 left, long2 right, float2 scale, ScreenFastScale fs,
                                  float parent_lo, float parent_hi, constant SplitParams& p,
                                  thread float& lo, thread float& hi, float t_safe = 0.0f) {
  if (left.y <= 0 || right.y <= 0) return kScreenInvalid;
  if (fs.valid) {
    if (ulong(min(left.y, right.y)) < fs.minimum_h) return kScreenInvalid;
    float2 h(screen_native_pos(left.y, fs.inv_h), screen_native_pos(right.y, fs.inv_h));
    if (all(h >= 0x1p-60f) && all(h <= 0x1p30f)) {
      float2 d = h + p.reg_lambda;
      if (all(d >= 0x1p-20f) && all(d <= 0x1p20f)) {
        float2 g(screen_native_mag(left.x, fs.inv_g), screen_native_mag(right.x, fs.inv_g));
        if (all((g == 0 || g >= 0x1p-20f) && g <= 0x1p20f)) {
          float2 products = (g * g) * d.yx;
          float num = products.x + products.y;
          float den = d.x * d.y;
          if (num < t_safe * den) {
            lo = -INFINITY;
            hi = -INFINITY;
            return kScreenValid;
          }
          float gain;
          // A 2^-18 relative allowance covers both input conversions (<=2^-21.5),
          // products (<=2^-20.5), sum (<=2^-19.5), native division (<=2^-20),
          // and the exact scorer's roundings.
          if (screen_native_quotient(num, den, gain)) {
            // FMA rounds each endpoint just once. The outward step also
            // covers a subnormal difference after cancellation.
            lo = screen_down(fma(gain, 1 - 0x1p-18f, -parent_hi));
            hi = screen_up(fma(gain, 1 + 0x1p-18f, -parent_lo));
            return kScreenValid;
          }
        }
      }
    }
  }
  if (NativeOnly) return kScreenUncertain;
  float a_lo, a_hi, b_lo, b_hi;
  uint a = screen_child(left, scale, p, a_lo, a_hi);
  if (a == kScreenInvalid) return kScreenInvalid;
  uint b = screen_child(right, scale, p, b_lo, b_hi);
  if (b == kScreenInvalid) return kScreenInvalid;
  if (a != kScreenValid || b != kScreenValid) return kScreenUncertain;
  float sum_lo = screen_down(a_lo + b_lo), sum_hi = screen_up(a_hi + b_hi);
  lo = screen_down(sum_lo - parent_hi);
  hi = screen_up(sum_hi - parent_lo);
  return kScreenValid;
}

template <bool NativeOnly = false>
inline uint screen_candidate(long2 left, long2 right, float2 scale, float parent_lo,
                             float parent_hi, constant SplitParams& p,
                             thread float& lo, thread float& hi) {
  ScreenFastScale fs = make_screen_fast_scale(scale, p);
  long2 total = left + right;
  ScreenDeltaNode dn = make_screen_delta_node(total, fs, parent_lo, parent_hi, p);
  return screen_candidate_delta<NativeOnly>(left, right, total, scale, fs, dn,
                                            parent_lo, parent_hi, p, lo, hi);
}

// Screened kernels only run when split_screening_eligible() has ruled out
// L1, weight clipping and monotone constraints. Store the weight, gradient
// and cover for the node record. A float parent gain would lose precision
// before the binary64 subtraction in the 3.6 scorer.
template <uint Scorer>
inline float3 screen_parent_stats(long2 total_int, float2 scale, constant SplitParams& p, float2 bounds) {
  auto total = Scorer ? scalar_histogram_sum_fast(total_int, scale) : scalar_histogram_sum(total_int, scale);
  return float3(scalar_weight(total, p, bounds), cox_float_result(total.x), cox_float_result(total.y));
}

template <uint Scorer>
inline void screen_parent(long2 total_int, float2 scale, constant SplitParams& p,
                          float2 bounds, threadgroup uint* parent) {
  float3 stats = screen_parent_stats<Scorer>(total_int, scale, p, bounds);
  for (uint k = 0; k < 3; ++k) parent[k] = as_type<uint>(stats[k]);
}

template <uint Scorer>
inline float3 screen_inherited_parent(long2 total_int, float2 scale, device const Split* source, bool right) {
  ulong g = Scorer ? split_stat_value_bits_fast(total_int.x, scale.x)
                   : split_stat_value_bits(total_int.x, scale.x);
  float w = right ? source->right_weight : source->left_weight;
  float h = right ? source->right_h : source->left_h;
  return float3(w, cox_float_result(g), h);
}

// Fast radix-2048 quotient digit loop using 1-cycle native float reciprocal
// inside the exact Euclidean-division fixup loops (100% bit-exact IEEE-754!).
template <uint Digits>
inline ulong screen_quotient_digits_fast(ulong d, thread ulong& r) {
  float scale = fast::divide(2048.0f, float(uint(d >> 32)));
  ulong fraction = 0;
  #pragma clang loop unroll(full)
  for (uint i = 0; i < Digits; ++i) {
    uint digit = min(uint(float(uint(r >> 32)) * scale), 2047u);
    ulong target = r << 11;
    ulong trial = ulong(digit) * d;
    while (trial > target) { --digit; trial -= d; }
    r = target - trial;
    while (r >= d) { ++digit; r -= d; }
    fraction = (fraction << 11) | digit;
  }
  return fraction;
}

// 100% bit-exact RN32(RN64(a / b)) matching scalar_divide_float, using
// screen_quotient_digits_fast<2> instead of -fno-fast-math IEEE float divide.
inline bool screen_divide_float_fast(ulong a, ulong b, thread float& result) {
  uint ae = uint((a >> 52) & 2047), be = uint((b >> 52) & 2047);
  if (ae == 2047 || be == 2047 || !(a & ~kCoxSign) || !(b & ~kCoxSign)) return false;
  int ax, bx;
  ulong numerator = cox_finite_significand(a, ax);
  ulong denominator = cox_finite_significand(b, bx);
  int exponent = ax - bx;
  if (numerator < denominator) { numerator <<= 1; --exponent; }
  uint sign = uint((a ^ b) >> 32) & 0x80000000u;
  if (exponent > 127) { result = as_type<float>(sign | 0x7f800000u); return true; }
  if (exponent < -150) { result = as_type<float>(sign); return true; }
  if (exponent == -150) {
    result = as_type<float>(sign | uint(numerator != denominator));
    return true;
  }
  uint precision = uint(min(23, exponent + 149));
  ulong remainder = numerator - denominator;
  uint quotient = 1;
  uint consumed = 0;
  if (precision == 23) {
    quotient = (1u << 22) | uint(screen_quotient_digits_fast<2>(denominator, remainder));
    consumed = 22;
  }
  for (uint bit = consumed; bit < precision; ++bit) {
    remainder <<= 1;
    bool selected = remainder >= denominator;
    if (selected) remainder -= denominator;
    quotient = (quotient << 1) | uint(selected);
  }
  ulong twice = remainder << 1;
  ulong distance = twice >= denominator ? twice - denominator : denominator - twice;
  bool tie = distance <= (denominator >> (52 - precision));
  if (tie ? bool(quotient & 1) : twice > denominator) ++quotient;
  uint bits;
  if (exponent < -126) {
    bits = quotient;
  } else {
    if (quotient & 0x1000000u) { quotient >>= 1; ++exponent; }
    bits = exponent > 127 ? 0x7f800000u :
        (uint(exponent + 127) << 23) | (quotient & 0x7fffffu);
  }
  result = as_type<float>(sign | bits);
  return true;
}

// Evaluate RN64(RN64(G * G) / (H + lambda)) for a positive Hessian.
// A nonzero scaled histogram sum is a rounded int64 times a power of two
// from a float scale, so its magnitude lies between 2^-128 and 2^213.
// Adding finite nonnegative float lambda keeps the square and quotient
// normal in binary64. The zero-gradient case is handled separately.
inline ulong screen_score(ulong g, ulong curvature) {
  g &= ~kCoxSign;
  if (!g) return 0;
  int gx = int(g >> 52) - 1023, hx = int(curvature >> 52) - 1023;
  ulong m = (g & kCoxFraction) | (1ul << 52);
  // Keep all 106 product bits through the first ties-to-even rounding.
  ulong2 product = cox_wide_product(m, m);
  uint extra = uint(product.y >> 41);  // leading bit 104 or 105
  uint shift = 52 + extra;
  ulong n = (product.y << (64 - shift)) | (product.x >> shift);
  ulong midpoint = 1ul << (shift - 1);
  ulong rest = product.x & ((midpoint << 1) - 1);
  n += ulong(rest > midpoint || (rest == midpoint && (n & 1)));
  int power = 2 * gx + int(extra) - hx + 1023;
  if (n == (1ul << 53)) { n >>= 1; ++power; }
  ulong d = (curvature & kCoxFraction) | (1ul << 52);
  if (n < d) { n <<= 1; --power; }

  // Five base-2048 digits supply 52 fraction bits and three rounding bits.
  ulong r = n - d;
  ulong fraction = screen_quotient_digits_fast<5>(d, r);
  uint tail = uint(fraction & 7);
  ulong up = ulong(tail > 4 || (tail == 4 && (r || (fraction & 8))));
  return (ulong(power) << 52) + (fraction >> 3) + up;
}

template <uint Scorer>
inline void screen_exact(thread Split& best, long2 left_int, long2 right_int, float2 scale,
                         float threshold, uint default_left, uint feature, constant SplitParams& p) {
  if (Scorer == 0) {
    auto parent = scalar_histogram_sum(left_int + right_int, scale);
    consider_split_gain<false>(best, left_int, right_int, scale, threshold, default_left,
                               feature, 0, float2(-INFINITY, INFINITY), hist_gain_bits(parent, 0, false, p), p);
    return;
  }
  int2 sexp(split_stat_scale_exponent(scale.x), split_stat_scale_exponent(scale.y));
  auto left = scalar_histogram_sum_exp(left_int, sexp);
  auto right = scalar_histogram_sum_exp(right_int, sexp);
  if (!scalar_valid_hessian(left.y, p.min_child_weight) ||
      !scalar_valid_hessian(right.y, p.min_child_weight)) return;
  auto total = scalar_histogram_sum_exp(left_int + right_int, sexp);
  ulong lambda = cox_float_bits(p.reg_lambda);
  ulong ld = cox_add_bits(left.y, lambda);
  ulong rd = cox_add_bits(right.y, lambda);
  ulong pd = cox_add_bits(total.y, lambda);
  ulong before = scalar_valid_hessian(total.y, 0) ? screen_score(total.x, pd) : 0;
  ulong after = cox_add_bits(screen_score(left.x, ld), screen_score(right.x, rd));
  float gain = hist_rounded_loss_change(before, after);
  if (gain > best.gain) {
    best.gain = gain; best.threshold = threshold; best.feature = feature;
    best.default_left = default_left;
    best.left_h = cox_float_result(left.y);
    best.right_h = cox_float_result(right.y);
    // Weight rounding is independent of split scoring. Reuse the same
    // curvatures and preserve -0 for a zero gradient (no division).
    float lw = -0.0f, rw = -0.0f;
    scalar_divide_float(left.x ^ kCoxSign, ld, lw);
    scalar_divide_float(right.x ^ kCoxSign, rd, rw);
    best.left_weight = lw; best.right_weight = rw;
    best.left_sum = IntPair{left_int.x, left_int.y};
    best.right_sum = IntPair{right_int.x, right_int.y};
  }
}

// One 256-thread group per (node, feature); thread tid owns bin tid. The
// candidates are the skip-empty set of the sparse/compact kernels: forward at
// the first or a nonzero bin, backward (with missing statistics) at the last
// or a nonzero bin. Omitted zero bins duplicate an adjacent candidate's
// integer sums, with a later order, so they never win.
//
// Screening uses a float enclosure of the parent gain, so the exact parent
// statistics are computed only when exact work or the default record needs
// them. With the node cutoff, a group without survivors that has seen a
// certified bound writes a losing record instead: some candidate of this
// node then has a finite gain above every candidate of this feature, and
// split selection (select_splits or select_splits_simd) keeps only the first
// strictly greater feature gain.
// One 16-byte load per histogram bin: {g_lo, g_hi, h_lo, h_hi}. Bins start
// at multiples of four words, so the vector access is aligned.
inline long2 screen_load_bin(device const uint* hist, ulong offset) {
  return as_type<long2>(*reinterpret_cast<device const uint4*>(hist + offset));
}

inline long2 screen_root_total(device const float2* scales, constant SplitParams& p) {
  auto cert = reinterpret_cast<device const GradCert*>(scales + p.padding0)[p.group];
  return long2(as_type<long>((ulong(cert.root_g_hi) << 32) | ulong(cert.root_g_lo)),
               as_type<long>((ulong(cert.root_h_hi) << 32) | ulong(cert.root_h_lo)));
}

inline long2 screen_shuffle_long2(long2 value, uint src) {
  return as_type<long2>(simd_shuffle(as_type<uint4>(value), ushort(src)));
}

// Return the bit index (0..31) of the r-th set bit in `mask` (r < popcount(mask)).
inline uint screen_select_nth_bit(uint mask, uint r) {
  if (!r) return ctz(mask);
  uint pos = 0;
  uint c = popcount(mask & 0x0000ffffu);
  if (r >= c) { r -= c; pos += 16; mask >>= 16; }
  c = popcount(mask & 0x00ffu);
  if (r >= c) { r -= c; pos += 8; mask >>= 8; }
  c = popcount(mask & 0x0fu);
  if (r >= c) { r -= c; pos += 4; mask >>= 4; }
  c = popcount(mask & 0x3u);
  if (r >= c) { r -= c; pos += 2; mask >>= 2; }
  if (r >= (mask & 1u)) pos += 1;
  return pos;
}

inline float screen_encode_bin_cut(uint bin, bool reverse, uint count, uint feature,
                                   float threshold, device const float* cuts, constant SplitParams& p) {
  if (count <= 1u || p.bins > 65534u) return as_type<float>(kSplitBinCutNone);
  device const float* col = cuts + ulong(feature) * p.bins;
  if (!reverse) {
    if (bin + 1u < count) {
      if (bin == 0u || fp32_less(col[bin - 1u], threshold))
        return as_type<float>(kSplitBinCutTag | bin);
      return 0.0f;
    }
    if (fp32_less(col[count - 2u], threshold)) return as_type<float>(kSplitBinCutNone);
    return 0.0f;
  }
  if (bin == 0u) {
    if (fp32_less(threshold, col[0])) return as_type<float>(kSplitBinCutNone);
    if (fp32_equal(threshold, col[0])) return as_type<float>(kSplitBinCutTag | 0u);
    return 0.0f;
  }
  uint k = bin - 1u;
  if (k + 1u < count && (k == 0u || fp32_less(col[k - 1u], threshold)))
    return as_type<float>(kSplitBinCutTag | k);
  return 0.0f;
}

inline void screen_store_split(device Split* output, device float* cand_gains,
                               ulong index, Split value, uint inherit) {
  output[index] = value;
  if (inherit & kScreenCompactGains) cand_gains[index] = value.gain;
}

inline void screen_store_losing(device Split* output, device float* cand_gains,
                                ulong index, uint inherit) {
  if (inherit & kScreenCompactGains) {
    cand_gains[index] = -INFINITY;
  } else {
    Split losing = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0};
    output[index] = losing;
  }
}

// With at most 15 candidates, assign adjacent lanes to the two children
// and lane 31 to the common parent. This evaluates all three binary64
// scores in a single straight-line pass (ZERO loop-carried VGPRs!), then
// defers screen_divide_float_fast to ONLY the winning pair (lanes 0, 1).
template <bool Dense>
inline void screen_paired_score(device Split* output, device float* cand_gains, ulong index,
                                uint entry, long2 left, long2 total,
                                float2 scale, float3 stats, uint count, uint feature,
                                device const float* cuts, device const float* minima,
                                constant SplitParams& p, uint candidates, uint lane, uint inherit) {
  bool active = lane < 2u * candidates, parent = lane == 31u;
  long2 right = total - left;
  auto sums = scalar_histogram_sum_fast(parent ? total : (lane & 1u) ? right : left, scale);
  bool valid = (active || parent) && scalar_valid_hessian(sums.y, parent ? 0.0f : p.min_child_weight);
  ulong d = 0ul, score = 0ul;
  if (valid) {
    d = cox_add_bits(sums.y, cox_float_bits(p.reg_lambda));
    score = screen_score(sums.x, d);
  }
  ulong before = as_type<ulong>(simd_broadcast(as_type<uint2>(score), 31));
  ulong peer = as_type<ulong>(simd_shuffle_xor(as_type<uint2>(score), 1));
  bool sibling_valid = simd_shuffle_xor(uint(valid), 1) != 0;
  float gain = -INFINITY;
  if (!(lane & 1u) && active && valid && sibling_valid)
    gain = hist_rounded_loss_change(before, cox_add_bits(score, peer));
  uint bin = entry & 255u;
  bool reverse = !Dense && (entry >> 8);
  uint order = reverse ? count + (count - 1u - bin) : bin;
  float maximum = simd_max(gain);
  uint first = simd_min(gain == maximum ? order : 0xffffffffu);
  uint win_lane = maximum > -INFINITY ? simd_min(gain == maximum && order == first ? lane : 0xffffffffu) : 0u;
  uint src_lane = (lane == 0u) ? win_lane : (win_lane | 1u);
  ulong w_g = as_type<ulong>(simd_shuffle(as_type<uint2>(sums.x), ushort(src_lane)));
  ulong w_y = as_type<ulong>(simd_shuffle(as_type<uint2>(sums.y), ushort(src_lane)));
  ulong w_d = as_type<ulong>(simd_shuffle(as_type<uint2>(d), ushort(src_lane)));
  float w_val = -0.0f;
  if (lane < 2u && maximum > -INFINITY)
    screen_divide_float_fast(w_g ^ kCoxSign, w_d, w_val);
  float lw = simd_broadcast(w_val, 0);
  float rw = simd_broadcast(w_val, 1);
  float lh = cox_float_result(w_y);
  float rh = simd_broadcast(lh, 1);
  uint win_entry = simd_shuffle(entry, ushort(win_lane));
  long2 win_left = screen_shuffle_long2(left, win_lane);
  if (lane == 0u) {
    Split best = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, stats.x, stats.x, stats.y, stats.z};
    best.parent_weight = stats.x;
    if (maximum > -INFINITY) {
      uint wb = win_entry & 255u;
      bool wrev = !Dense && (win_entry >> 8);
      best.gain = maximum;
      best.threshold = wrev ? (wb ? cuts[ulong(feature) * p.bins + wb - 1] : minima[feature])
                            : cuts[ulong(feature) * p.bins + wb];
      if (inherit & kScreenBinCut)
        best.reserved = screen_encode_bin_cut(wb, wrev, count, feature, best.threshold, cuts, p);
      best.feature = feature;
      best.default_left = uint(wrev);
      best.left_h = lh;
      best.right_h = rh;
      best.left_weight = lw;
      best.right_weight = rw;
      best.left_sum = IntPair{win_left.x, win_left.y};
      long2 wr = total - win_left;
      best.right_sum = IntPair{wr.x, wr.y};
    }
    screen_store_split(output, cand_gains, index, best, inherit);
  }
}

// Multi-batch paired binary64 scorer for 1..32 survivors held in lane registers
// (0..candidates-1). Evaluates 15 candidates per pass (1 pass for <=15, 2 passes
// for 16..30, 3 passes for 31..32) reusing the parent score `before` computed in
// batch 0 — ZERO duplicate Split structs and ZERO fallback to 256-bin scans.
template <bool Dense>
inline void screen_paired_score_multi(
    device Split* output, device float* cand_gains, ulong index,
    uint lane_entry, long2 lane_left, long2 total,
    float2 scale, float3 stats, uint count, uint feature,
    device const float* cuts, device const float* minima,
    constant SplitParams& p, uint candidates, uint lane, uint inherit) {
  float best_gain = -INFINITY;
  uint best_order = 0xffffffffu;
  uint best_entry = 0u;
  float2 best_own(0.0f), best_sib(0.0f);
  long2 best_left(0);
  ulong before = 0ul;
  for (uint base = 0u; base < candidates; base += 15u) {
    uint batch = min(15u, candidates - base);
    uint psrc = min(base + (lane >> 1), candidates - 1u);
    uint entry = simd_shuffle(lane_entry, ushort(psrc));
    long2 left = screen_shuffle_long2(lane_left, psrc);
    bool active = lane < 2u * batch;
    bool parent = (base == 0u) && (lane == 31u);
    long2 right = total - left;
    auto sums = scalar_histogram_sum_fast(parent ? total : ((lane & 1u) ? right : left), scale);
    bool valid = (active || parent) && scalar_valid_hessian(sums.y, parent ? 0.0f : p.min_child_weight);
    ulong score = 0ul;
    float weight = -0.0f;
    if (valid) {
      ulong d = cox_add_bits(sums.y, cox_float_bits(p.reg_lambda));
      score = screen_score(sums.x, d);
      screen_divide_float_fast(sums.x ^ kCoxSign, d, weight);
    }
    if (base == 0u) before = as_type<ulong>(simd_broadcast(as_type<uint2>(score), 31));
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
    if (maximum > -INFINITY && maximum >= best_gain) {
      uint first = simd_min(gain == maximum ? order : 0xffffffffu);
      uint wlane = simd_min(gain == maximum && order == first ? lane : 0xffffffffu);
      if (maximum > best_gain || first < best_order) {
        best_gain = maximum;
        best_order = first;
        best_entry = simd_shuffle(entry, ushort(wlane));
        best_own = simd_shuffle(own, ushort(wlane));
        best_sib = simd_shuffle(sibling, ushort(wlane));
        best_left = screen_shuffle_long2(left, wlane);
      }
    }
  }
  if (lane == 0u) {
    Split best = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, stats.x, stats.x, stats.y, stats.z};
    best.parent_weight = stats.x;
    if (best_gain > -INFINITY) {
      uint bin = best_entry & 255u;
      bool reverse = !Dense && (best_entry >> 8);
      best.gain = best_gain;
      best.threshold = reverse ? (bin ? cuts[ulong(feature) * p.bins + bin - 1] : minima[feature])
                               : cuts[ulong(feature) * p.bins + bin];
      if (inherit & kScreenBinCut)
        best.reserved = screen_encode_bin_cut(bin, reverse, count, feature, best.threshold, cuts, p);
      best.feature = feature;
      best.default_left = uint(reverse);
      best.left_h = best_own.y;
      best.right_h = best_sib.y;
      best.left_weight = best_own.x;
      best.right_weight = best_sib.x;
      best.left_sum = IntPair{best_left.x, best_left.y};
      long2 bright = total - best_left;
      best.right_sum = IntPair{bright.x, bright.y};
    }
    screen_store_split(output, cand_gains, index, best, inherit);
  }
}

// Phase-5 v8 straight-line 100%-LEAF paired binary64 scorer (0..15 candidates,
// ZERO loops, ZERO Split structs, ZERO cox_divide_bits, winner-only deferred
// screen_divide_float_fast on lanes 0/1 + in-lane-31 parent weight on lane 2!).
template <bool Dense, uint Mode>
inline void screen_paired_score_v8(
    device Split* output, device float* cand_gains, ulong index,
    uint entry, long2 left, long2 total, float2 scale, float2 node_bounds,
    device const Split* inherited, uint node, uint count, uint feature,
    device const float* cuts, device const float* minima,
    constant SplitParams& p, uint candidates, uint lane, uint inherit) {
  bool active = lane < 2u * candidates, parent = lane == 31u;
  long2 right = total - left;
  auto sums = scalar_histogram_sum_fast(parent ? total : ((lane & 1u) ? right : left), scale);
  bool valid = (active || parent) && scalar_valid_hessian(sums.y, parent ? 0.0f : p.min_child_weight);
  ulong d = 0ul, score = 0ul;
  if (valid) {
    d = cox_add_bits(sums.y, cox_float_bits(p.reg_lambda));
    if (candidates > 0u) score = screen_score(sums.x, d);
  }
  float maximum = -INFINITY;
  uint win_lane = 0u;
  if (candidates > 0u) {
    ulong before = as_type<ulong>(simd_broadcast(as_type<uint2>(score), 31u));
    ulong peer = as_type<ulong>(simd_shuffle_xor(as_type<uint2>(score), 1));
    bool sibling_valid = simd_shuffle_xor(uint(valid), 1) != 0;
    float gain = -INFINITY;
    if (!(lane & 1u) && active && valid && sibling_valid)
      gain = hist_rounded_loss_change(before, cox_add_bits(score, peer));
    uint bin = entry & 255u;
    bool reverse = !Dense && (entry >> 8);
    uint order = reverse ? count + (count - 1u - bin) : bin;
    maximum = simd_max(gain);
    if (maximum > -INFINITY) {
      uint first = simd_min(gain == maximum ? order : 0xffffffffu);
      win_lane = simd_min(gain == maximum && order == first ? lane : 0xffffffffu);
    }
  }
  bool need_par_w = (Mode == kScreenRoot) || !(inherit & 1u);
  uint src_lane = (lane == 0u) ? win_lane : ((lane == 1u) ? (win_lane | 1u) : 31u);
  ulong w_g = as_type<ulong>(simd_shuffle(as_type<uint2>(sums.x), ushort(src_lane)));
  ulong w_y = as_type<ulong>(simd_shuffle(as_type<uint2>(sums.y), ushort(src_lane)));
  ulong w_d = as_type<ulong>(simd_shuffle(as_type<uint2>(d), ushort(src_lane)));
  float w_val = 0.0f;
  if (lane < 2u && maximum > -INFINITY) {
    w_val = -0.0f;
    screen_divide_float_fast(w_g ^ kCoxSign, w_d, w_val);
  } else if (lane == 2u && need_par_w) {
    if (!(w_y & kCoxSign) && (w_y & ~kCoxSign)) {
      w_val = -0.0f;
      if (w_g & ~kCoxSign) screen_divide_float_fast(w_g ^ kCoxSign, w_d, w_val);
    }
    if (fp32_less(w_val, node_bounds.x)) w_val = node_bounds.x;
    if (fp32_less(node_bounds.y, w_val)) w_val = node_bounds.y;
  }
  float lw = simd_broadcast(w_val, 0);
  float rw = simd_broadcast(w_val, 1);
  float pw = need_par_w ? simd_broadcast(w_val, 2)
                        : ((node & 1u) ? inherited[node / 2u].right_weight : inherited[node / 2u].left_weight);
  float lh = cox_float_result(w_y);
  float rh = simd_broadcast(lh, 1);
  float th = need_par_w ? simd_broadcast(lh, 2)
                        : ((node & 1u) ? inherited[node / 2u].right_h : inherited[node / 2u].left_h);
  float tg = cox_float_result(as_type<ulong>(simd_broadcast(as_type<uint2>(sums.x), 31u)));
  uint win_entry = simd_shuffle(entry, ushort(win_lane));
  long2 win_left = screen_shuffle_long2(left, win_lane);
  if (lane == 0u) {
    device Split& dst = output[index];
    dst.parent_weight = pw;
    dst.total_g = tg;
    dst.total_h = th;
    dst.split_type = 0u;
    dst.category_begin = 0u;
    dst.category_count = 0u;
    dst.reserved = 0.0f;
    if (maximum > -INFINITY) {
      uint wb = win_entry & 255u;
      bool wrev = !Dense && (win_entry >> 8);
      float thr = wrev ? (wb ? cuts[ulong(feature) * p.bins + wb - 1u] : minima[feature])
                       : cuts[ulong(feature) * p.bins + wb];
      dst.gain = maximum;
      dst.threshold = thr;
      if (inherit & kScreenBinCut)
        dst.reserved = screen_encode_bin_cut(wb, wrev, count, feature, thr, cuts, p);
      dst.feature = int(feature);
      dst.default_left = uint(wrev);
      dst.left_h = lh;
      dst.right_h = rh;
      dst.left_weight = lw;
      dst.right_weight = rw;
      dst.left_sum = IntPair{win_left.x, win_left.y};
      long2 wr = total - win_left;
      dst.right_sum = IntPair{wr.x, wr.y};
    } else {
      dst.gain = -INFINITY;
      dst.threshold = 0.0f;
      dst.feature = -1;
      dst.default_left = 0u;
      dst.left_h = 0.0f;
      dst.right_h = 0.0f;
      dst.left_weight = pw;
      dst.right_weight = pw;
      dst.left_sum = IntPair{0, 0};
      dst.right_sum = IntPair{0, 0};
    }
    if (inherit & kScreenCompactGains) cand_gains[index] = maximum;
  }
}

template <uint Scorer, uint Mode, bool Dense = false, bool FastBounds = Dense,
          bool HasNodeCut = (Mode != kScreenRoot)>
inline void evaluate_screened_feature(
    device uint* histogram, device const float2* scales,
    device const float* cuts, device const uint* counts, device const float* minima,
    device const int* monotone, device const float2* bounds, device const uchar* allowed,
    device Split* output, device float* cand_gains, device const long2* node_sums, constant SplitParams& p,
    device const uint* parent_histogram, device const HistSubtract* subtraction,
    device atomic_uint* node_cut, device atomic_uint* statistics, device const Split* inherited,
    constant ScreenParams& sp,
    uint2 id, uint tid, threadgroup long2* group_sums, threadgroup long2* prefixes,
    threadgroup float* group_lower, threadgroup uint* bounded, threadgroup ushort* survivors,
    threadgroup atomic_uint* survivor_count, threadgroup uint* choices, threadgroup uint* parent) {
  if (id.x >= p.cols || id.y >= p.nodes) return;
  uint lane = tid & 31, group = tid >> 5;
  uint feature = id.x, node = id.y, count = counts[feature];
  long2 derived_value(0);
  bool csr_missing = !Dense && (sp.inherit & kScreenCsrMissing);
  bool derived = false;
  if (Mode != kScreenRoot) {
    // Identical fused sibling subtraction to the unscreened kernels.
    HistSubtract task = subtraction[id.y / 2];
    derived = id.y == task.other;
    if (derived) {
      ulong entries = ulong(p.cols) * (p.bins + 1);
      ulong feature_offset = ulong(id.x) * (p.bins + 1);
      ulong parent_offset = (ulong(task.parent) * entries + feature_offset) * 4;
      ulong built_offset = (ulong(task.built) * entries + feature_offset) * 4;
      ulong output_offset = (ulong(task.other) * entries + feature_offset) * 4;
      if (Mode == kScreenSubtracted) {
        if (tid < p.bins) {
          ulong word = ulong(tid) * 4;
          long2 value = screen_load_bin(parent_histogram, parent_offset + word) -
                        screen_load_bin(histogram, built_offset + word);
          *reinterpret_cast<device uint4*>(histogram + output_offset + word) = as_type<uint4>(value);
          derived_value = value;
        }
        if (tid == 0 && !csr_missing) {
          ulong missing_word = ulong(p.bins) * 4;
          long2 miss = Dense ? long2(0) :
              screen_load_bin(parent_histogram, parent_offset + missing_word) -
              screen_load_bin(histogram, built_offset + missing_word);
          *reinterpret_cast<device uint4*>(histogram + output_offset + missing_word) = as_type<uint4>(miss);
        }
      } else if (tid < count) {
        ulong word = ulong(tid) * 4;
        derived_value = screen_load_bin(parent_histogram, parent_offset + word) -
                        screen_load_bin(histogram, built_offset + word);
      }
    }
  }
  ulong index = ulong(node) * p.cols + feature;
  ulong offset = index * (p.bins + 1) * 4;
  long2 value = tid < count ?
      (Mode != kScreenRoot && derived ? derived_value :
       screen_load_bin(histogram, offset + ulong(tid) * 4)) : long2(0);
  long2 prefix = histogram_prefix(value, lane);
  if (lane == 31) group_sums[group] = prefix;
  bool node_cut_enabled = HasNodeCut && sp.node_cut;
  device atomic_uint* cell = node_cut_enabled ? node_cut + sp.cut_offset + node : node_cut;
  if (tid == 0) {
    atomic_store_explicit(survivor_count, 0u, memory_order_relaxed);
    bounded[2] = node_cut_enabled ? atomic_load_explicit(cell, memory_order_relaxed) : 0u;
    bounded[3] = 0u;
  }
  float2 scale = scales[p.group];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  long2 present;
  long2 preceding = histogram_group_scan(group_sums, group, lane, present);
  long2 total_int = Mode != kScreenRoot ? node_sums[node] :
      csr_missing ? screen_root_total(scales, p) :
      Dense ? (p.use_parent_sums ? node_sums[node] :
               (p.padding0 != 0 ? screen_root_total(scales, p) : present)) :
      (p.use_parent_sums ? node_sums[node] : present + screen_load_bin(histogram, offset + ulong(p.bins) * 4));
  long2 left = preceding + prefix;
  long2 missing = Dense ? long2(0) : (total_int - present);
  if (Mode != kScreenTerminal && csr_missing && tid == 0)
    *reinterpret_cast<device long2*>(histogram + offset + ulong(p.bins) * 4) = missing;
  if (tid < count) prefixes[tid] = left;
  bool open = tid < count && allowed[index];
  bool nonzero = value.x != 0 || value.y != 0;
  bool forward = open && (nonzero || tid == 0);
  bool backward = !Dense && open && (missing.x != 0 || missing.y != 0) && (nonzero || tid + 1 == count);
  // Uniform eligibility; anything else treats every candidate as uncertain.
  // Bit tests keep subnormal L1/limits (which comparisons may flush) out.
  float2 node_bounds = bounds[node];
  ScreenFastScale fs = make_screen_fast_scale(scale, p);
  float parent_lo = 0, parent_hi = 0;
  bool screen = !(as_type<uint>(p.reg_alpha) & 0x7fffffffu) &&
                !(as_type<uint>(p.max_delta_step) & 0x7fffffffu) && isfinite(p.reg_lambda) &&
                monotone[feature] == 0 && as_type<uint>(node_bounds.x) == 0xff800000u &&
                as_type<uint>(node_bounds.y) == 0x7f800000u &&
                screen_parent_gain<FastBounds>(total_int, scale, p, parent_lo, parent_hi);
  uint pre_key = node_cut_enabled ? bounded[2] : 0u;
  float pre_cutoff = pre_key ? screen_safe_cutoff(screen_decode_key(pre_key)) : -INFINITY;
  float t_safe = (node_cut_enabled && screen) ? screen_reject_threshold(parent_lo, pre_cutoff) : 0.0f;
  uint forward_class = kScreenInvalid, backward_class = kScreenInvalid;
  float forward_hi = 0, backward_hi = 0, lower = -INFINITY;
  if (forward) {
    float lo = 0, hi = 0;
    forward_class = screen ? screen_candidate_fast<FastBounds>(left, total_int - left, scale, fs, parent_lo, parent_hi, p, lo, hi, t_safe) :
                             kScreenUncertain;
    if (forward_class == kScreenValid) { forward_hi = hi; lower = lo; }
  }
  if (backward) {
    float lo = 0, hi = 0;
    long2 right = present - (left - value);
    backward_class = screen ? screen_candidate_fast<FastBounds>(total_int - right, right, scale, fs, parent_lo, parent_hi, p, lo, hi, t_safe) :
                              kScreenUncertain;
    if (backward_class == kScreenValid) { backward_hi = hi; lower = max(lower, lo); }
  }
  float simd_lower = simd_max(lower);
  if (lane == 0) group_lower[group] = simd_lower;
  if (FastBounds && node_cut_enabled && pre_key) {
    bool may_f = forward_class == kScreenUncertain || (forward_class == kScreenValid && forward_hi >= pre_cutoff);
    bool may_b = !Dense && (backward_class == kScreenUncertain || (backward_class == kScreenValid && backward_hi >= pre_cutoff));
    if (simd_any(may_f || may_b) && lane == 0) bounded[3] = 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (FastBounds && node_cut_enabled && pre_key && !bounded[3]) {
    if (tid == 0) screen_store_losing(output, cand_gains, index, sp.inherit);
    return;
  }
  float local_cutoff = simd_max(lane < 8 ? group_lower[lane] : -INFINITY);
  if (node_cut_enabled && tid == 0) {
    uint key = pre_key;
    uint local_key = local_cutoff > -INFINITY ? fp32_order_key(screen_safe_cutoff(local_cutoff)) : 0u;
    if (local_key > key)
      key = max(local_key, atomic_fetch_max_explicit(cell, local_key, memory_order_relaxed));
    else
      key = max(key, atomic_load_explicit(cell, memory_order_relaxed));
    bounded[0] = key;
  }
  if (node_cut_enabled) threadgroup_barrier(mem_flags::mem_threadgroup);
  float cutoff = max(pre_cutoff, local_cutoff);
  if (node_cut_enabled) cutoff = max(cutoff, screen_decode_key(bounded[0]));
  cutoff = cutoff > -INFINITY ? screen_safe_cutoff(cutoff) : cutoff;
  if (tid == 0) bounded[1] = uint(cutoff > -INFINITY);
  bool forward_survives = forward_class == kScreenUncertain ||
                          (forward_class == kScreenValid && forward_hi >= cutoff);
  bool backward_survives = !Dense && (backward_class == kScreenUncertain ||
                           (backward_class == kScreenValid && backward_hi >= cutoff));
  uint mine = uint(forward_survives) + uint(backward_survives);
  uint rank = simd_prefix_exclusive_sum(mine);
  uint simd_total = simd_sum(mine);
  uint base = 0;
  if (lane == 0 && simd_total)
    base = atomic_fetch_add_explicit(survivor_count, simd_total, memory_order_relaxed);
  base = simd_broadcast(base, 0) + rank;
  if (forward_survives && base < 256) survivors[base] = ushort(tid);
  if (backward_survives && base + uint(forward_survives) < 256)
    survivors[base + uint(forward_survives)] = ushort(tid | 0x100u);
  if (!FastBounds && sp.statistics) {
    uint3 local(uint(forward) + uint(backward),
                uint(forward_class == kScreenValid) + uint(backward_class == kScreenValid),
                uint(forward_class == kScreenUncertain) + uint(backward_class == kScreenUncertain));
    uint3 totals = simd_sum(local);
    if (lane == 0)
      for (uint k = 0; k < 3; ++k) atomic_fetch_add_explicit(statistics + k, totals[k], memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint survivor_total = atomic_load_explicit(survivor_count, memory_order_relaxed);
  if (!FastBounds && sp.statistics && tid == 0)
    atomic_fetch_add_explicit(statistics + 4, 1u, memory_order_relaxed);
  bool certified = bounded[1] != 0;
  if (!survivor_total && certified) {
    if (tid == 0) screen_store_losing(output, cand_gains, index, sp.inherit);
    return;
  }
  // The survivor queue is compact. When it fits in one SIMD group the
  // remaining groups can retire without the final two election barriers.
  bool single = survivor_total <= 32;
  if (single && group) return;
  if (!FastBounds && sp.statistics && tid == 0 && survivor_total) {
    atomic_fetch_add_explicit(statistics + 3, survivor_total, memory_order_relaxed);
    atomic_fetch_add_explicit(statistics + 5, 1u, memory_order_relaxed);
  }
  if (FastBounds && Scorer && survivor_total <= 15) {
    uint entry = survivor_total ? uint(survivors[min(lane / 2u, survivor_total - 1u)]) : 0u;
    uint bin = entry & 255u;
    long2 sum = survivor_total
        ? (!Dense && (entry >> 8) ? missing + (bin ? prefixes[bin - 1] : long2(0)) : prefixes[bin])
        : long2(0);
    screen_paired_score_v8<Dense, Mode>(
        output, cand_gains, index, entry, sum, total_int, scale, node_bounds,
        inherited, node, count, feature, cuts, minima, p, survivor_total, lane, sp.inherit);
    return;
  }
  float3 node_stats;
  if (Mode != kScreenRoot && (sp.inherit & 1u)) {
    // Uniform per node, so every SIMD group derives it without a barrier.
    node_stats = screen_inherited_parent<Scorer>(total_int, scale, inherited + node / 2, node & 1);
  } else if (single) {
    node_stats = screen_parent_stats<Scorer>(total_int, scale, p, node_bounds);
  } else {
    if (tid == 0) screen_parent<Scorer>(total_int, scale, p, node_bounds, parent);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    node_stats = float3(as_type<float>(parent[0]), as_type<float>(parent[1]), as_type<float>(parent[2]));
  }
  if (Scorer && survivor_total && survivor_total <= 15) {
    uint entry = survivors[min(lane / 2, survivor_total - 1)];
    uint bin = entry & 255u;
    long2 sum = !Dense && (entry >> 8) ? missing + (bin ? prefixes[bin - 1] : long2(0)) : prefixes[bin];
    screen_paired_score<Dense>(output, cand_gains, index, entry, sum, total_int, scale, node_stats,
                               count, feature, cuts, minima, p, survivor_total, lane, sp.inherit);
    return;
  }
  float w = node_stats.x;
  Split best = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, node_stats.y, node_stats.z};
  best.parent_weight = w;
  uint order = 0xffffffffu;
  uint pending = 0, first = 0, second = 0;
  if (survivor_total <= 256) {
    if (tid < survivor_total) { first = survivors[tid]; pending = 1; }
  } else {
    if (forward_survives) first = tid;
    if (backward_survives) { if (forward_survives) second = tid | 0x100u; else first = tid | 0x100u; }
    pending = mine;
  }
  for (uint k = 0; k < pending; ++k) {
    uint entry = k ? second : first;
    uint bin = entry & 0xffu;
    bool reverse = !Dense && (entry >> 8);
    long2 inclusive = prefixes[bin];
    long2 exclusive = bin ? prefixes[bin - 1] : long2(0);
    long2 right = reverse ? present - exclusive : total_int - inclusive;
    long2 candidate_left = reverse ? total_int - right : inclusive;
    float threshold = reverse ? (bin == 0 ? minima[feature] : cuts[ulong(feature) * p.bins + bin - 1]) :
                                cuts[ulong(feature) * p.bins + bin];
    float previous = best.gain;
    screen_exact<Scorer>(best, candidate_left, right, scale, threshold, uint(reverse), feature, p);
    if (best.gain > previous) {
      order = reverse ? count + (count - 1 - bin) : bin;
      if (sp.inherit & kScreenBinCut)
        best.reserved = screen_encode_bin_cut(bin, reverse, count, feature, threshold, cuts, p);
    }
  }
  float maximum = simd_max(best.gain);
  uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
  uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
  if (single) {
    if (lane == winner) screen_store_split(output, cand_gains, index, best, sp.inherit);
    return;
  }
  if (lane == winner) {
    choices[group * 3] = as_type<uint>(best.gain);
    choices[group * 3 + 1] = order;
    choices[group * 3 + 2] = tid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group == 0) {
    float gain = lane < 8 ? as_type<float>(choices[lane * 3]) : -INFINITY;
    uint position = lane < 8 ? choices[lane * 3 + 1] : 0xffffffffu;
    float group_maximum = simd_max(gain);
    uint group_first = simd_min(gain == group_maximum ? position : 0xffffffffu);
    uint selected = simd_min(lane < 8 && gain == group_maximum && position == group_first ? lane : 0xffffffffu);
    if (lane == 0) choices[24] = choices[selected * 3 + 2];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == choices[24]) screen_store_split(output, cand_gains, index, best, sp.inherit);
}

struct ScreenHeld { uint entry, kind; float hi; long2 left, right; };

template <uint Scorer, bool Dense>
inline void screen_simd_score(thread Split& best, thread uint& order, ScreenHeld held, Split initial,
                              uint count, uint feature, float2 scale, device const float* cuts,
                              device const float* minima, constant SplitParams& p, uint inherit = 0u) {
  uint bin = held.entry & 0xffu;
  bool reverse = !Dense && (held.entry >> 8);
  float threshold = reverse ? (bin == 0 ? minima[feature] : cuts[ulong(feature) * p.bins + bin - 1]) :
                              cuts[ulong(feature) * p.bins + bin];
  Split candidate = initial;
  screen_exact<Scorer>(candidate, held.left, held.right, scale, threshold, uint(reverse), feature, p);
  uint candidate_order = reverse ? count + (count - 1 - bin) : bin;
  if (candidate.gain > best.gain ||
      (candidate.gain == best.gain && candidate.gain > -INFINITY && candidate_order < order)) {
    if ((inherit & kScreenBinCut) && candidate.feature >= 0)
      candidate.reserved = screen_encode_bin_cut(bin, reverse, count, feature, threshold, cuts, p);
    best = candidate;
    order = candidate_order;
  }
}

// SIMD-group tier of evaluate_screened_feature, after the frontier kernels of
// mlx-learn's Metal CART: one 32-lane SIMD group per (node, feature), with zero
// threadgroup memory and zero barriers. Coalesced chunk-32 streaming loads 512 B
// per step, skips empty 32-bin chunks, and compacts survivors into lane registers
// in O(1) via simd_shuffle + select_nth_bit with stale-candidate eviction.
inline void screen_simd_statistics(device atomic_uint* statistics, uint4 local, uint survivors, uint lane) {
  uint4 totals = simd_sum(local);
  if (lane == 0) {
    for (uint k = 0; k < 4; ++k) atomic_fetch_add_explicit(statistics + k, totals[k], memory_order_relaxed);
    atomic_fetch_add_explicit(statistics + 4, 1u, memory_order_relaxed);
    if (survivors) atomic_fetch_add_explicit(statistics + 5, 1u, memory_order_relaxed);
  }
}

// One mask per 32-bin chunk, held by lanes 0..7. Keep both end
// bins even when empty, since the two missing-value directions use
// different boundary candidates. The scan still visits bins in order.
struct CsrScreenBins {
  uint size, begin, mask;

  inline void append(uint lane, uint chunk, bool keep) {
    uint active = uint(simd_vote::vote_t(simd_ballot(keep)));
    if (lane == chunk) {
      begin = size;
      mask = active;
    }
    size += popcount(active);
  }

  inline uint select_bin(uint rank) const {
    uint chunk = rank >= simd_broadcast(begin, 4) ? 4u : 0u;
    chunk += rank >= simd_shuffle(begin, ushort(chunk + 2)) ? 2u : 0u;
    chunk += rank >= simd_shuffle(begin, ushort(chunk + 1)) ? 1u : 0u;
    uint bits = simd_shuffle(mask, ushort(chunk));
    uint index = rank - simd_shuffle(begin, ushort(chunk));
    return chunk * 32 + screen_select_nth_bit(bits, index);
  }
};

template <uint Scorer, uint Mode, bool Dense, bool FastBounds = Dense, bool NodeList = false,
          bool PackCsr = false, bool HasNodeCut = (Mode != kScreenRoot)>
inline void evaluate_screened_feature_simd(
    device uint* histogram, device const float2* scales,
    device const float* cuts, device const uint* counts, device const float* minima,
    device const int* monotone, device const float2* bounds, device const uchar* allowed,
    device Split* output, device float* cand_gains, device const long2* node_sums, constant SplitParams& p,
    device const uint* parent_histogram, device const HistSubtract* subtraction,
    device atomic_uint* node_cut, device atomic_uint* statistics, device const Split* inherited,
    constant ScreenParams& sp, uint2 id, uint lane,
    device const uint* node_list = nullptr) {
  if (id.x >= p.cols || (!NodeList && id.y >= p.nodes)) return;
  uint feature = id.x, node = NodeList ? node_list[id.y] : id.y, count = counts[feature];
  bool csr_missing = PackCsr || (!Dense && (sp.inherit & kScreenCsrMissing));
  ulong index = ulong(node) * p.cols + feature;
  // At the terminal level the built and derived child read the same slot.
  // Keep the true node index for split candidates and parent statistics.
  bool paired = Mode == kScreenTerminal && (NodeList || (sp.inherit & kScreenPairSlots));
  ulong slot = paired ? ulong(node / 2u) * p.cols + feature : index;
  ulong offset = slot * (p.bins + 1) * 4;
  bool derived = false;
  ulong parent_offset = 0, built_offset = 0;
  if (Mode != kScreenRoot) {
    HistSubtract task = subtraction[node / 2];
    derived = node == task.other;
    if (derived) {
      ulong entries = ulong(p.cols) * (p.bins + 1);
      ulong feature_offset = ulong(feature) * (p.bins + 1);
      parent_offset = (ulong(task.parent) * entries + feature_offset) * 4;
      built_offset = paired ? offset : (ulong(task.built) * entries + feature_offset) * 4;
      if (Mode == kScreenSubtracted && lane == 0 && !csr_missing) {
        ulong missing_offset = ulong(p.bins) * 4;
        long2 value = Dense ? long2(0) :
            screen_load_bin(parent_histogram, parent_offset + missing_offset) -
            screen_load_bin(histogram, built_offset + missing_offset);
        *reinterpret_cast<device uint4*>(histogram + offset + missing_offset) = as_type<uint4>(value);
      }
    }
  }
  // Obtain exact node total and (for non-dense) assumed present sum before streaming.
  long2 total_int(0), assumed_present(0);
  bool has_missing = false;
  CsrScreenBins packed{0u, 0xffffffffu, 0u};
  // Single-register 32-bin cache for sparse CSR features: eliminates Pass-2 DRAM
  // reads when <=32 active bins are present, with zero cost when PackCsr == false.
  uint rbin = 0u;
  long2 rv(0);
  bool cached_csr = false;
  if (PackCsr) {
    // Collect nonempty bins while computing the implicit missing sum.
    // Build the entire derived histogram now, even if the cover check
    // below rules out all of this feature's splits.
    total_int = node_sums[node];
    ulong2 part(0);
    uint extent = Mode == kScreenSubtracted && derived ? p.bins : count;
    for (uint base = 0; base < extent; base += 32) {
      uint bin = base + lane;
      ulong word = ulong(bin) * 4;
      long2 v(0);
      if (bin < extent) {
        if (derived) {
          v = screen_load_bin(parent_histogram, parent_offset + word) -
              screen_load_bin(histogram, built_offset + word);
          if (Mode == kScreenSubtracted)
            *reinterpret_cast<device uint4*>(histogram + offset + word) = as_type<uint4>(v);
        } else v = screen_load_bin(histogram, offset + word);
      }
      if (bin < count) part += as_type<ulong2>(v);
      bool keep_bin = bin < count && (bin == 0 || bin + 1 == count || any(v != long2(0)));
      uint active = uint(simd_vote::vote_t(simd_ballot(keep_bin)));
      uint prev_size = packed.size;
      if (lane == base / 32) { packed.begin = prev_size; packed.mask = active; }
      uint add_n = popcount(active);
      if (active && prev_size + add_n <= 32u) {
        bool take = lane >= prev_size && lane < prev_size + add_n;
        uint src = take ? screen_select_nth_bit(active, lane - prev_size) : 0u;
        uint sb = simd_shuffle(bin, ushort(src));
        long2 sv = screen_shuffle_long2(v, src);
        if (take) { rbin = sb; rv = sv; }
      }
      packed.size = prev_size + add_n;
    }
    assumed_present = as_type<long2>(histogram_simd_total<false>(part));
    long2 miss = total_int - assumed_present;
    if (Mode != kScreenTerminal && !lane)
      *reinterpret_cast<device long2*>(histogram + offset + ulong(p.bins) * 4) = miss;
    has_missing = miss.x != 0 || miss.y != 0;
    cached_csr = packed.size <= 32u;
    if (!cached_csr && Mode == kScreenSubtracted && derived) simdgroup_barrier(mem_flags::mem_device);
  } else if (csr_missing) {
    // Both siblings can independently sum the built (smaller) child's
    // present bins. Never read its missing bin here: the sibling may still
    // be writing it. Only the preceding level's missing bin is an input.
    total_int = Mode == kScreenRoot ? screen_root_total(scales, p) : node_sums[node];
    long2 built_total = derived ? node_sums[node ^ 1u] : total_int;
    ulong src = derived ? built_offset : offset;
    ulong2 part(0);
    for (uint bin = lane; bin < count; bin += 32)
      part += as_type<ulong2>(screen_load_bin(histogram, src + ulong(bin) * 4));
    long2 miss = built_total - as_type<long2>(histogram_simd_total<false>(part));
    ulong word = ulong(p.bins) * 4;
    if (derived) miss = screen_load_bin(parent_histogram, parent_offset + word) - miss;
    if (Mode != kScreenTerminal && !lane)
      *reinterpret_cast<device long2*>(histogram + offset + word) = miss;
    assumed_present = total_int - miss;
    has_missing = miss.x != 0 || miss.y != 0;
  } else if (Mode == kScreenRoot) {
    if (Dense && p.padding0 != 0) {
      total_int = screen_root_total(scales, p);
      assumed_present = total_int;
    } else {
      long2 part(0);
      for (uint base = 0; base < count; base += 32) {
        uint bin = base + lane;
        if (bin < count) part += screen_load_bin(histogram, offset + ulong(bin) * 4);
      }
      long2 present = histogram_broadcast(histogram_prefix(part, lane), 31);
      // With a complete histogram the host driver can also use this
      // path below the root. Reconstruct missing sums from the inherited
      // total when recoded categories changed the partitioned row set.
      long2 miss = Dense ? long2(0) : screen_load_bin(histogram, offset + ulong(p.bins) * 4);
      if (p.use_parent_sums) miss = node_sums[node] - present;
      total_int = present + miss;
      assumed_present = present;
      has_missing = !Dense && (miss.x != 0 || miss.y != 0);
    }
  } else {
    total_int = node_sums[node];
    if (!Dense) {
      ulong missing_offset = ulong(p.bins) * 4;
      long2 miss = derived ?
          (screen_load_bin(parent_histogram, parent_offset + missing_offset) -
           screen_load_bin(histogram, built_offset + missing_offset)) :
          screen_load_bin(histogram, offset + missing_offset);
      assumed_present = total_int - miss;
      has_missing = (miss.x != 0 || miss.y != 0);
    }
  }
  float2 scale = scales[p.group];
  ScreenFastScale fs = make_screen_fast_scale(scale, p);
  bool open = allowed[index] != 0;
  // With implicit CSR totals every candidate sends a subset of the
  // present rows to one child. The OR of quantized Hessian sign bits
  // certifies when that child's cover cannot exceed the present total.
  // Leave statistics-enabled kernels and signed Hessians unchanged.
  if (FastBounds && csr_missing && fs.valid && ulong(assumed_present.y) < fs.minimum_h) {
    auto cert = reinterpret_cast<device const GradCert*>(scales + p.padding0);
    if (!(cert[p.group].or_h_hi & 0x80000000u)) open = false;
  }
  float2 node_bounds = bounds[node];
  bool node_cut_enabled = HasNodeCut && sp.node_cut;
  device atomic_uint* cell = node_cut_enabled ? node_cut + sp.cut_offset + node : node_cut;
  // Preload node cutoff so candidates below another feature's certified bound
  // are discarded immediately in registers during the coalesced streaming pass.
  float cutoff = -INFINITY;
  uint observed_key = 0;
  if (node_cut_enabled) {
    if (lane == 0) observed_key = atomic_load_explicit(cell, memory_order_relaxed);
    observed_key = simd_broadcast(observed_key, 0);
    if (observed_key) cutoff = screen_safe_cutoff(screen_decode_key(observed_key));
  }
  float initial_cutoff = cutoff;
  float parent_lo = 0, parent_hi = 0;
  bool screen = open && !(as_type<uint>(p.reg_alpha) & 0x7fffffffu) &&
                !(as_type<uint>(p.max_delta_step) & 0x7fffffffu) && isfinite(p.reg_lambda) &&
                monotone[feature] == 0 && as_type<uint>(node_bounds.x) == 0xff800000u &&
                as_type<uint>(node_bounds.y) == 0x7f800000u &&
                screen_parent_gain<FastBounds>(total_int, scale, p, parent_lo, parent_hi);
  float t_safe = screen ? screen_reject_threshold(parent_lo, cutoff) : 0.0f;
  // Coalesced chunk-32 streaming pass: 32 lanes load 512 contiguous bytes per
  // step, skip empty 32-bin chunks, and compact rare survivors into lane
  // registers in O(1) via simd_shuffle + select_nth_bit with zero TG memory.
  uint held_entry = 0;
  float held_hi = -INFINITY;
  long2 held_left(0);
  uint surv_n = 0;
  bool overflow = false;
  float best_lower = -INFINITY;
  uint4 local_stats(0);
  long2 carry(0);
  bool compact = PackCsr && !cached_csr && packed.size + 32u < count && packed.size <= 128u;
  bool materialize = !PackCsr && Mode == kScreenSubtracted && derived;
  uint extent = (cached_csr || compact) ? packed.size : count;
  uint loop_limit = materialize && !Dense ? max(count, p.bins) : extent;
  if (!open && !materialize) loop_limit = 0;
  for (uint base = 0; base < loop_limit; base += 32) {
    uint bin = base + lane;
    bool in_range = bin < extent;
    long2 v(0);
    if (PackCsr && cached_csr) {
      bin = rbin;
      v = in_range ? rv : long2(0);
    } else {
      if (compact) bin = packed.select_bin(min(bin, packed.size - 1u));
      if (materialize) {
        if (bin < loop_limit) {
          ulong word = ulong(bin) * 4;
          long2 sub = screen_load_bin(parent_histogram, parent_offset + word) -
                      screen_load_bin(histogram, built_offset + word);
          *reinterpret_cast<device uint4*>(histogram + offset + word) = as_type<uint4>(sub);
          if (in_range) v = sub;
        }
      } else if (in_range) {
        ulong word = ulong(bin) * 4;
        v = (Mode == kScreenTerminal && derived) ?
            (screen_load_bin(parent_histogram, parent_offset + word) -
             screen_load_bin(histogram, built_offset + word)) :
            screen_load_bin(histogram, offset + word);
      }
    }
    if (!open || base >= extent) continue;
    bool nonzero = (v.x != 0 || v.y != 0);
    uint nz_mask = uint(simd_vote::vote_t(simd_ballot(nonzero)));
    if (!nz_mask && base > 0 && (Dense || !has_missing || base + 32 < extent)) continue;
    long2 pfx = histogram_prefix(v, lane);
    long2 left = carry + pfx;
    carry = histogram_broadcast(left, 31);
    bool forward = in_range && (nonzero || bin == 0);
    bool backward = !Dense && has_missing && in_range && (nonzero || bin + 1 == count);
    uint f_class = kScreenInvalid, b_class = kScreenInvalid;
    float f_hi = 0, b_hi = 0, lane_lo = -INFINITY;
    if (forward) {
      float lo = 0, hi = 0;
      f_class = screen ? screen_candidate_fast<FastBounds>(left, total_int - left, scale, fs, parent_lo, parent_hi, p, lo, hi, t_safe)
                       : kScreenUncertain;
      if (f_class == kScreenValid) { f_hi = hi; lane_lo = lo; }
    }
    long2 b_right(0);
    if (backward) {
      float lo = 0, hi = 0;
      b_right = assumed_present - (left - v);
      b_class = screen ? screen_candidate_fast<FastBounds>(total_int - b_right, b_right, scale, fs, parent_lo, parent_hi, p, lo, hi, t_safe)
                       : kScreenUncertain;
      if (b_class == kScreenValid) { b_hi = hi; lane_lo = max(lane_lo, lo); }
    }
    if (!FastBounds && sp.statistics) {
      local_stats += uint4(uint(forward) + uint(backward),
                           uint(f_class == kScreenValid) + uint(b_class == kScreenValid),
                           uint(f_class == kScreenUncertain) + uint(b_class == kScreenUncertain), 0);
    }
    float chunk_lo = simd_max(lane_lo);
    if (chunk_lo > best_lower) {
      best_lower = chunk_lo;
      if (best_lower > -INFINITY) {
        cutoff = max(cutoff, screen_safe_cutoff(best_lower));
        if (screen) t_safe = screen_reject_threshold(parent_lo, cutoff);
      }
    }
    bool f_surv = (f_class == kScreenUncertain) || (f_class == kScreenValid && f_hi >= cutoff);
    uint f_mask = uint(simd_vote::vote_t(simd_ballot(f_surv)));
    if (f_mask && !overflow) {
      uint add_n = popcount(f_mask);
      if (surv_n + add_n > 32) {
        uint keep_mask = uint(simd_vote::vote_t(simd_ballot((lane < surv_n) && (held_hi >= cutoff))));
        uint new_n = popcount(keep_mask);
        if (new_n + add_n <= 32) {
          uint ksrc = lane < new_n ? screen_select_nth_bit(keep_mask, lane) : 0u;
          held_entry = simd_shuffle(held_entry, ksrc);
          held_hi = simd_shuffle(held_hi, ksrc);
          held_left = screen_shuffle_long2(held_left, ksrc);
          surv_n = new_n;
        }
      }
      if (surv_n + add_n <= 32) {
        uint idx = lane >= surv_n ? lane - surv_n : 0u;
        bool take = (lane >= surv_n) && (idx < add_n);
        uint src = take ? screen_select_nth_bit(f_mask, idx) : 0u;
        uint s_bin = simd_shuffle(bin, src);
        float s_hi = simd_shuffle(f_class == kScreenUncertain ? INFINITY : f_hi, src);
        long2 s_left = screen_shuffle_long2(left, src);
        if (take) { held_entry = s_bin; held_hi = s_hi; held_left = s_left; }
        surv_n += add_n;
      } else {
        overflow = true;
      }
    }
    if (!Dense && has_missing && !overflow) {
      bool b_surv = (b_class == kScreenUncertain) || (b_class == kScreenValid && b_hi >= cutoff);
      uint b_mask = uint(simd_vote::vote_t(simd_ballot(b_surv)));
      if (b_mask) {
        uint add_n = popcount(b_mask);
        if (surv_n + add_n > 32) {
          uint keep_mask = uint(simd_vote::vote_t(simd_ballot((lane < surv_n) && (held_hi >= cutoff))));
          uint new_n = popcount(keep_mask);
          if (new_n + add_n <= 32) {
            uint ksrc = lane < new_n ? screen_select_nth_bit(keep_mask, lane) : 0u;
            held_entry = simd_shuffle(held_entry, ksrc);
            held_hi = simd_shuffle(held_hi, ksrc);
            held_left = screen_shuffle_long2(held_left, ksrc);
            surv_n = new_n;
          }
        }
        if (surv_n + add_n <= 32) {
          uint idx = lane >= surv_n ? lane - surv_n : 0u;
          bool take = (lane >= surv_n) && (idx < add_n);
          uint src = take ? screen_select_nth_bit(b_mask, idx) : 0u;
          uint s_bin = simd_shuffle(bin | 0x100u, src);
          float s_hi = simd_shuffle(b_class == kScreenUncertain ? INFINITY : b_hi, src);
          long2 s_left = screen_shuffle_long2(total_int - b_right, src);
          if (take) { held_entry = s_bin; held_hi = s_hi; held_left = s_left; }
          surv_n += add_n;
        } else {
          overflow = true;
        }
      }
    }
  }
  // Verify assumed_present for non-dense (e.g. metal_histogram_present=1 leaves
  // hist[p.bins] zero while present != total_int). On mismatch, re-scan with true carry.
  bool present_mismatch = !Dense && open && (carry.x != assumed_present.x || carry.y != assumed_present.y);
  if (present_mismatch) {
    long2 true_present = carry;
    bool true_missing = (total_int.x != true_present.x || total_int.y != true_present.y);
    if (true_missing || has_missing) {
      // Re-run backward screening / overflow path with exact true_present.
      // Reset bounds polluted by Pass 1's mismatched assumed_present.
      has_missing = true_missing;
      assumed_present = true_present;
      overflow = true;
      best_lower = -INFINITY;
      cutoff = initial_cutoff;
      if (!FastBounds && sp.statistics) local_stats = uint4(0);
      // Compute tightest lower bound across true forward+backward before exact pass.
      long2 c2(0);
      for (uint base = 0; base < count; base += 32) {
        uint bin = base + lane;
        bool in_range = bin < count;
        long2 v(0);
        if (in_range) {
          ulong word = ulong(bin) * 4;
          v = (Mode == kScreenTerminal && derived) ?
              (screen_load_bin(parent_histogram, parent_offset + word) -
               screen_load_bin(histogram, built_offset + word)) :
              screen_load_bin(histogram, offset + word);
        }
        long2 pfx = histogram_prefix(v, lane);
        long2 left = c2 + pfx;
        c2 = histogram_broadcast(left, 31);
        bool nonzero = (v.x != 0 || v.y != 0);
        bool forward = in_range && (nonzero || bin == 0);
        bool backward = true_missing && in_range && (nonzero || bin + 1 == count);
        float lo = 0, hi = 0;
        if (forward && screen) {
          if (screen_candidate_fast<FastBounds>(left, total_int - left, scale, fs, parent_lo, parent_hi, p, lo, hi) == kScreenValid)
            best_lower = max(best_lower, lo);
        }
        if (backward && screen) {
          long2 right = true_present - (left - v);
          if (screen_candidate_fast<FastBounds>(total_int - right, right, scale, fs, parent_lo, parent_hi, p, lo, hi) == kScreenValid)
            best_lower = max(best_lower, lo);
        }
      }
      best_lower = simd_max(best_lower);
    }
  }
  // Publish local certified lower bound (only if it improves observed_key) and reload final cutoff.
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
  if (!overflow) {
    bool keep = (lane < surv_n) && (held_hi >= final_cutoff);
    uint final_survivors = simd_sum(uint(keep));
    if (!FastBounds && sp.statistics)
      screen_simd_statistics(statistics, uint4(local_stats.xyz, uint(keep)), final_survivors, lane);
    if (!final_survivors && final_cutoff > -INFINITY) {
      if (lane == 0) screen_store_losing(output, cand_gains, index, sp.inherit);
      return;
    }
    if (!final_survivors) {
      // No valid split candidate survived, and no feature has certified a bound yet:
      // emit the default parent statistics record (no parent gain needed).
      if (lane == 0) {
        Split result = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0};
        float3 stats;
        if (Mode != kScreenRoot && (sp.inherit & 1u)) {
          stats = screen_inherited_parent<Scorer>(total_int, scale, inherited + node / 2, node & 1);
        } else {
          stats = screen_parent_stats<Scorer>(total_int, scale, p, node_bounds);
        }
        result.left_weight = result.right_weight = result.parent_weight = stats.x;
        result.total_g = stats.y;
        result.total_h = stats.z;
        screen_store_split(output, cand_gains, index, result, sp.inherit);
      }
      return;
    }
    float3 node_stats = Mode != kScreenRoot && (sp.inherit & 1u) ?
        screen_inherited_parent<Scorer>(total_int, scale, inherited + node / 2, node & 1) :
        screen_parent_stats<Scorer>(total_int, scale, p, node_bounds);
    if (Scorer && final_survivors <= 15) {
      uint mask = uint(simd_vote::vote_t(simd_ballot(keep)));
      uint src = screen_select_nth_bit(mask, min(lane / 2, final_survivors - 1));
      uint entry = simd_shuffle(held_entry, ushort(src));
      long2 sum = screen_shuffle_long2(held_left, src);
      screen_paired_score<Dense>(output, cand_gains, index, entry, sum, total_int, scale, node_stats,
                                 count, feature, cuts, minima, p, final_survivors, lane, sp.inherit);
      return;
    }
    float w = node_stats.x;
    Split initial = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, node_stats.y, node_stats.z};
    initial.parent_weight = w;
    Split best = initial;
    uint order = 0xffffffffu;
    if (keep) {
      ScreenHeld held = {held_entry, kScreenValid, held_hi, held_left, total_int - held_left};
      screen_simd_score<Scorer, Dense>(best, order, held, initial, count, feature, scale,
                                       cuts, minima, p, sp.inherit);
    }
    float maximum = simd_max(best.gain);
    uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
    uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
    if (lane == winner) screen_store_split(output, cand_gains, index, best, sp.inherit);
    return;
  }
  // Rare overflow (>32 survivors) or present-mismatch fallback: exact rescan over
  // L1-resident histogram bins using lean screen_candidate_fast (zero Delta VGPR bloat).
  float3 node_stats = Mode != kScreenRoot && (sp.inherit & 1u) ?
      screen_inherited_parent<Scorer>(total_int, scale, inherited + node / 2, node & 1) :
      screen_parent_stats<Scorer>(total_int, scale, p, node_bounds);
  float w = node_stats.x;
  Split initial = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, node_stats.y, node_stats.z};
  initial.parent_weight = w;
  Split best = initial;
  uint order = 0xffffffffu;
  uint4 fb_stats(0);
  uint fb_surv_total = 0;
  long2 fb_carry(0);
  float fb_t_safe = screen ? screen_reject_threshold(parent_lo, final_cutoff) : 0.0f;
  for (uint base = 0; base < count; base += 32) {
    uint bin = base + lane;
    bool in_range = bin < count;
    long2 v(0);
    if (in_range) {
      ulong word = ulong(bin) * 4;
      v = (Mode == kScreenTerminal && derived) ?
          (screen_load_bin(parent_histogram, parent_offset + word) -
           screen_load_bin(histogram, built_offset + word)) :
          screen_load_bin(histogram, offset + word);
    }
    long2 pfx = histogram_prefix(v, lane);
    long2 left = fb_carry + pfx;
    fb_carry = histogram_broadcast(left, 31);
    bool nonzero = (v.x != 0 || v.y != 0);
    bool forward = open && in_range && (nonzero || bin == 0);
    bool backward = open && !Dense && has_missing && in_range && (nonzero || bin + 1 == count);
    bool f_surv = false, b_surv = false;
    uint f_cls = kScreenInvalid, b_cls = kScreenInvalid;
    if (forward) {
      float lo = 0, hi = 0;
      f_cls = screen ? screen_candidate_fast<FastBounds>(left, total_int - left, scale, fs, parent_lo, parent_hi, p, lo, hi, fb_t_safe)
                     : kScreenUncertain;
      f_surv = (f_cls == kScreenUncertain) || (f_cls == kScreenValid && hi >= final_cutoff);
    }
    long2 b_right(0);
    if (backward) {
      float lo = 0, hi = 0;
      b_right = assumed_present - (left - v);
      b_cls = screen ? screen_candidate_fast<FastBounds>(total_int - b_right, b_right, scale, fs, parent_lo, parent_hi, p, lo, hi, fb_t_safe)
                     : kScreenUncertain;
      b_surv = (b_cls == kScreenUncertain) || (b_cls == kScreenValid && hi >= final_cutoff);
    }
    uint mine = uint(f_surv) + uint(b_surv);
    fb_surv_total += simd_sum(mine);
    if (!FastBounds && sp.statistics) {
      fb_stats += uint4(uint(forward) + uint(backward),
                        uint(f_cls == kScreenValid) + uint(b_cls == kScreenValid),
                        uint(f_cls == kScreenUncertain) + uint(b_cls == kScreenUncertain), mine);
    }
    uint pending = 0;
    uint e0 = 0, e1 = 0;
    long2 l0(0), r0(0), l1(0), r1(0);
    if (f_surv) { e0 = bin; l0 = left; r0 = total_int - left; pending = 1; }
    if (b_surv) {
      if (pending) { e1 = bin | 0x100u; l1 = total_int - b_right; r1 = b_right; pending = 2; }
      else { e0 = bin | 0x100u; l0 = total_int - b_right; r0 = b_right; pending = 1; }
    }
    for (uint k = 0; k < pending; ++k) {
      ScreenHeld held = k ? ScreenHeld{e1, kScreenValid, 0, l1, r1}
                          : ScreenHeld{e0, kScreenValid, 0, l0, r0};
      screen_simd_score<Scorer, Dense>(best, order, held, initial, count, feature, scale,
                                       cuts, minima, p, sp.inherit);
    }
  }
  if (!FastBounds && sp.statistics)
    screen_simd_statistics(statistics, fb_stats, fb_surv_total, lane);
  if (!fb_surv_total && final_cutoff > -INFINITY) {
    if (lane == 0) screen_store_losing(output, cand_gains, index, sp.inherit);
    return;
  }
  float maximum = simd_max(best.gain);
  uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
  uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
  if (lane == winner) screen_store_split(output, cand_gains, index, best, sp.inherit);
}

// Minimal 2-register (uint entry, float hi) survivor compactor for Certified FP32 Stage-1.
// Zero long2 lane registers or shuffles in the hot streaming loop!
inline void screen_fp32_compact(uint mask, uint entry_val, uint cls, float hi_val,
                                float cutoff, uint lane, thread uint& held_entry,
                                thread float& held_hi, thread uint& surv_n,
                                thread bool& overflow) {
  if (!mask || overflow) return;
  uint add_n = popcount(mask);
  if (surv_n + add_n > 32u) {
    uint keep_mask = uint(simd_vote::vote_t(simd_ballot((lane < surv_n) && (held_hi >= cutoff))));
    uint new_n = popcount(keep_mask);
    if (new_n + add_n <= 32u) {
      uint ksrc = lane < new_n ? screen_select_nth_bit(keep_mask, lane) : 0u;
      held_entry = simd_shuffle(held_entry, ushort(ksrc));
      held_hi = simd_shuffle(held_hi, ushort(ksrc));
      surv_n = new_n;
    }
  }
  if (surv_n + add_n <= 32u) {
    uint idx = lane >= surv_n ? lane - surv_n : 0u;
    bool take = (lane >= surv_n) && (idx < add_n);
    uint src = take ? screen_select_nth_bit(mask, idx) : 0u;
    uint s_entry = simd_shuffle(entry_val, ushort(src));
    float s_hi = simd_shuffle(cls == kScreenUncertain ? INFINITY : hi_val, ushort(src));
    if (take) { held_entry = s_entry; held_hi = s_hi; }
    surv_n += add_n;
  } else {
    overflow = true;
  }
}

// Phase-4 Certified FP32 Prefix Scan + Division-Free Multiply-Reject SIMD screener.
// Replaces 64-bit warp prefix scans and 4-8x int64->float conversions per bin with
// 1-cycle FP32 simd_prefix_inclusive_sum and reconstructs exact int64 sums ONLY on
// the <1.5% of feature-nodes where at least one candidate survives final_cutoff.
template <uint Scorer, uint Mode, bool Dense, bool NodeList = false,
          bool PackCsr = false, bool HasNodeCut = (Mode != kScreenRoot)>
inline void evaluate_screened_feature_simd_fp32(
    device uint* histogram, device const float2* scales,
    device const float* cuts, device const uint* counts, device const float* minima,
    device const int* monotone, device const float2* bounds, device const uchar* allowed,
    device Split* output, device float* cand_gains, device const long2* node_sums, constant SplitParams& p,
    device const uint* parent_histogram, device const HistSubtract* subtraction,
    device atomic_uint* node_cut, device const Split* inherited,
    constant ScreenParams& sp, uint2 id, uint lane,
    device const uint* node_list = nullptr) {
  if (id.x >= p.cols || (!NodeList && id.y >= p.nodes)) return;
  uint feature = id.x, node = NodeList ? node_list[id.y] : id.y, count = counts[feature];
  bool csr_missing = PackCsr || (!Dense && (sp.inherit & kScreenCsrMissing));
  ulong index = ulong(node) * p.cols + feature;
  bool paired = Mode == kScreenTerminal && (NodeList || (sp.inherit & kScreenPairSlots));
  ulong slot = paired ? ulong(node / 2u) * p.cols + feature : index;
  ulong stride = ulong(p.bins) + 1ul;
  device uint4* hist_p = reinterpret_cast<device uint4*>(histogram) + slot * stride;
  device const uint4* par_p = reinterpret_cast<device const uint4*>(parent_histogram);
  device const uint4* built_p = hist_p;
  bool derived = false;
  if (Mode != kScreenRoot) {
    HistSubtract task = subtraction[node / 2u];
    derived = node == task.other;
    if (derived) {
      ulong entries = ulong(p.cols) * stride;
      ulong feature_offset = ulong(feature) * stride;
      par_p += ulong(task.parent) * entries + feature_offset;
      built_p = paired ? hist_p : (reinterpret_cast<device const uint4*>(histogram) + ulong(task.built) * entries + feature_offset);
      if (Mode == kScreenSubtracted && Dense && lane == 0u)
        hist_p[p.bins] = uint4(0);
    }
  }
  long2 total_int(0), assumed_present(0);
  bool has_missing = false;
  CsrScreenBins packed{0u, 0xffffffffu, 0u};
  uint rbin = 0u;
  long2 rv(0);
  bool cached_csr = false;
  if (PackCsr) {
    total_int = node_sums[node];
    ulong2 part(0);
    uint extent = Mode == kScreenSubtracted && derived ? p.bins : count;
    for (uint base = 0; base < extent; base += 32u) {
      uint bin = base + lane;
      long2 v(0);
      if (bin < extent) {
        if (derived) {
          v = as_type<long2>(par_p[bin]) - as_type<long2>(built_p[bin]);
          if (Mode == kScreenSubtracted) hist_p[bin] = as_type<uint4>(v);
        } else {
          v = as_type<long2>(hist_p[bin]);
        }
      }
      if (bin < count) part += as_type<ulong2>(v);
      bool keep_bin = bin < count && (bin == 0 || bin + 1u == count || any(v != long2(0)));
      uint active = uint(simd_vote::vote_t(simd_ballot(keep_bin)));
      uint prev_size = packed.size;
      if (lane == base / 32u) { packed.begin = prev_size; packed.mask = active; }
      uint add_n = popcount(active);
      if (active && prev_size + add_n <= 32u) {
        bool take = lane >= prev_size && lane < prev_size + add_n;
        uint src = take ? screen_select_nth_bit(active, lane - prev_size) : 0u;
        uint sb = simd_shuffle(bin, ushort(src));
        long2 sv = screen_shuffle_long2(v, src);
        if (take) { rbin = sb; rv = sv; }
      }
      packed.size = prev_size + add_n;
    }
    assumed_present = as_type<long2>(histogram_simd_total<false>(part));
    long2 miss = total_int - assumed_present;
    if (Mode != kScreenTerminal && !lane) hist_p[p.bins] = as_type<uint4>(miss);
    has_missing = miss.x != 0 || miss.y != 0;
    cached_csr = packed.size <= 32u;
    if (!cached_csr && Mode == kScreenSubtracted && derived) simdgroup_barrier(mem_flags::mem_device);
  } else if (csr_missing) {
    total_int = Mode == kScreenRoot ? screen_root_total(scales, p) : node_sums[node];
    long2 built_total = derived ? node_sums[node ^ 1u] : total_int;
    device const uint4* src_p = derived ? built_p : hist_p;
    ulong2 part(0);
    for (uint bin = lane; bin < count; bin += 32u)
      part += as_type<ulong2>(src_p[bin]);
    long2 miss = built_total - as_type<long2>(histogram_simd_total<false>(part));
    if (derived) miss = as_type<long2>(par_p[p.bins]) - miss;
    if (Mode != kScreenTerminal && !lane) hist_p[p.bins] = as_type<uint4>(miss);
    assumed_present = total_int - miss;
    has_missing = miss.x != 0 || miss.y != 0;
  } else if (Mode == kScreenRoot) {
    if (Dense && p.padding0 != 0 && !p.use_parent_sums) {
      total_int = screen_root_total(scales, p);
      assumed_present = total_int;
    } else if (Dense && p.use_parent_sums) {
      total_int = node_sums[node];
      assumed_present = total_int;
    } else {
      ulong2 part(0);
      for (uint base = 0; base < count; base += 32u) {
        uint bin = base + lane;
        if (bin < count) part += as_type<ulong2>(hist_p[bin]);
      }
      long2 present = as_type<long2>(histogram_simd_total<false>(part));
      long2 miss = Dense ? long2(0) : as_type<long2>(hist_p[p.bins]);
      if (p.use_parent_sums) miss = node_sums[node] - present;
      total_int = present + miss;
      assumed_present = present;
      has_missing = !Dense && (miss.x != 0 || miss.y != 0);
    }
  } else {
    total_int = node_sums[node];
    if (!Dense) {
      long2 miss = derived ?
          (as_type<long2>(par_p[p.bins]) - as_type<long2>(built_p[p.bins])) :
          as_type<long2>(hist_p[p.bins]);
      if (Mode == kScreenSubtracted && derived && lane == 0u)
        hist_p[p.bins] = as_type<uint4>(miss);
      assumed_present = total_int - miss;
      has_missing = (miss.x != 0 || miss.y != 0);
    } else {
      assumed_present = total_int;
    }
  }

  ScreenFastScale fs = make_screen_fast_scale(scales[p.group], p);
  bool open = allowed[index] != 0;
  if (csr_missing && fs.valid && ulong(assumed_present.y) < fs.minimum_h) {
    auto cert = reinterpret_cast<device const GradCert*>(scales + p.padding0);
    if (!(cert[p.group].or_h_hi & 0x80000000u)) open = false;
  }
  bool node_cut_enabled = HasNodeCut && sp.node_cut;
  device atomic_uint* cell = node_cut_enabled ? node_cut + sp.cut_offset + node : node_cut;
  float cutoff = -INFINITY;
  uint observed_key = 0u;
  if (node_cut_enabled) {
    if (lane == 0u) observed_key = atomic_load_explicit(cell, memory_order_relaxed);
    observed_key = simd_broadcast(observed_key, 0);
    if (observed_key) cutoff = screen_safe_cutoff(screen_decode_key(observed_key));
  }
  float2 init_bounds = bounds[node];
  bool screen_elig = open && !(as_type<uint>(p.reg_alpha) & 0x7fffffffu) &&
                     !(as_type<uint>(p.max_delta_step) & 0x7fffffffu) && isfinite(p.reg_lambda) &&
                     monotone[feature] == 0 && as_type<uint>(init_bounds.x) == 0xff800000u &&
                     as_type<uint>(init_bounds.y) == 0x7f800000u;
  bool compact = PackCsr && !cached_csr && packed.size + 32u < count && packed.size <= 128u;
  bool materialize = !PackCsr && Mode == kScreenSubtracted && derived;
  uint extent = (cached_csr || compact) ? packed.size : count;
  float inv_g = fs.inv_g, inv_h = fs.inv_h;

  // Phase-4 Cancellation-Free Unified Certified FP32 Delta Streaming Screener:
  // Handles ALL warps (cold & warm node_cut, balanced & huge parent_gain) in
  // ONE FP32 pass with zero int64 prefix scans and zero long2 survivor registers.
  // Exact int64 prefix runs ONLY on the <1.5% of warps retaining >=1 survivor!
  bool already_materialized = false;
  bool have_true_present = Dense || PackCsr || csr_missing || (Mode == kScreenRoot && !Dense);
  ScreenDeltaNode dn;
  float tot_g = 0.0f, tot_h = 0.0f;
  if (screen_elig && count <= 256u &&
      screen_prepare_fp32_delta(total_int, fs, p, dn, tot_g, tot_h)) {
    long2 miss_int = Dense ? long2(0) : (total_int - assumed_present);
    float mcw = fabs(p.min_child_weight);
    float lam = p.reg_lambda;
    float pres_g = Dense ? tot_g : screen_native_sgn(assumed_present.x, inv_g);
    float pres_h = Dense ? tot_h : screen_native_pos(assumed_present.y, inv_h);
    float miss_g = Dense ? 0.0f : screen_native_sgn(miss_int.x, inv_g);
    float miss_h = Dense ? 0.0f : screen_native_pos(miss_int.y, inv_h);
    bool b_use_pres = (Mode == kScreenRoot) && !Dense && (pres_h < miss_h);
    float b_base_g = b_use_pres ? pres_g : miss_g;
    float b_base_h = b_use_pres ? pres_h : miss_h;
    float b_other_h = b_use_pres ? miss_h : pres_h;
    float b_sign = b_use_pres ? -1.0f : 1.0f;
    float max_abs_g0 = screen_fp32_nowrap_limit(inv_g);
    float max_h0 = screen_fp32_nowrap_limit(inv_h);
    bool fp32_ok = (mcw + lam >= 0x1p-24f) && (mcw <= 0x1p26f) && (lam <= 0x1p26f) &&
                   (Dense || (assumed_present.y >= 0 && miss_int.y >= 0 &&
                              pres_h <= max_h0 && miss_h <= max_h0 && fabs(b_base_g) <= max_abs_g0));
    if (fp32_ok) {
      float err_hr_f = fma(tot_h, 0x1p-17f, kScreenFloor);
      float err_pres_h = Dense ? 0.0f : fma(pres_h, 0x1p-17f, kScreenFloor);
      float err_b_base = Dense ? 0.0f : fma(fabs(b_base_g), 0x1p-20f, 0x1p-40f);
      float k_rej = screen_fp32_delta_k(dn, cutoff);
      float2 fcarry(0.0f);
      float sum_abs_g = 0.0f;
      ulong2 present_part(0);
      uint held_entry = 0u, surv_n = 0u;
      float held_hi = -INFINITY, best_lower = -INFINITY;
      bool overflow = false;
      bool neg_h_seen = false;
      for (uint base = 0; base < extent; base += 32u) {
        uint pos = base + lane;
        uint bin = pos;
        bool in_range = pos < extent;
        long2 v(0);
        if (PackCsr && cached_csr) {
          bin = rbin;
          v = in_range ? rv : long2(0);
        } else {
          if (compact) bin = packed.select_bin(min(pos, packed.size - 1u));
          if (in_range) {
            if (Mode != kScreenRoot && derived && (!PackCsr || Mode == kScreenTerminal)) {
              v = as_type<long2>(par_p[bin]) - as_type<long2>(built_p[bin]);
              if (materialize) hist_p[bin] = as_type<uint4>(v);
            } else {
              v = as_type<long2>(hist_p[bin]);
            }
          }
        }
        bool nonzero = (v.x != 0 || v.y != 0);
        uint nz_mask = uint(simd_vote::vote_t(simd_ballot(nonzero)));
        if (!nz_mask && base > 0 && (Dense || !has_missing || base + 32u < extent)) continue;
        if (!Dense && !have_true_present && in_range) present_part += as_type<ulong2>(v);
        neg_h_seen = neg_h_seen || (v.y < 0);
        float2 fv(screen_native_sgn(v.x, inv_g), screen_native_pos(v.y, inv_h));
        float2 fpfx = simd_prefix_inclusive_sum(fv);
        float2 fleft = fcarry + fpfx;
        float2 fexcl = (!Dense && has_missing) ?
            ((lane == 0u) ? fcarry : simd_shuffle_up(fleft, 1)) : float2(0.0f);
        fcarry = simd_broadcast(fleft, 31);
        sum_abs_g += simd_sum(fabs(fv.x));
        float err_g_f = fma(sum_abs_g, 0x1p-17f, 0x1p-40f);
        float err_g_b = Dense ? err_g_f : fma(sum_abs_g, 0x1p-17f, err_b_base);
        bool forward = in_range && (nonzero || bin == 0u) && (!Dense || bin + 1u < count);
        bool backward = !Dense && has_missing && pres_h > 0.0f && in_range && (nonzero || bin + 1u == count);
        bool f_may = forward && screen_fp32_delta_may_beat(
            fleft.x, fleft.y, tot_h - fleft.y, tot_g, dn, err_g_f,
            fma(fleft.y, 0x1p-17f, kScreenFloor), err_hr_f, mcw, lam, k_rej, true, false);
        float b_lg = (!Dense && has_missing) ? fma(b_sign, fexcl.x, b_base_g) : 0.0f;
        float b_lh = (!Dense && has_missing) ? fma(b_sign, fexcl.y, b_base_h) : 0.0f;
        float b_rh = (!Dense && has_missing) ? fma(-b_sign, fexcl.y, b_other_h) : 0.0f;
        float b_ehl = b_use_pres ? err_pres_h : fma(b_lh, 0x1p-17f, kScreenFloor);
        float b_ehr = b_use_pres ? fma(b_rh, 0x1p-17f, kScreenFloor) : err_pres_h;
        bool b_may = backward && screen_fp32_delta_may_beat(
            b_lg, b_lh, b_rh, tot_g, dn, err_g_b, b_ehl, b_ehr, mcw, lam, k_rej, !b_use_pres, b_use_pres);
        if (simd_any(f_may || b_may)) {
          float lane_lo = -INFINITY;
          float f_hi = -INFINITY, b_hi = -INFINITY;
          uint f_cls = kScreenInvalid, b_cls = kScreenInvalid;
          for (uint dir = 0u; dir < (Dense ? 1u : 2u); ++dir) {
            bool act = dir ? b_may : f_may;
            float hi = -INFINITY;
            uint cls = kScreenInvalid;
            if (act) {
              float lg = dir ? b_lg : fleft.x;
              float lh = dir ? b_lh : fleft.y;
              float rh = dir ? b_rh : (tot_h - fleft.y);
              float eg = dir ? err_g_b : err_g_f;
              float ehl = dir ? b_ehl : fma(fleft.y, 0x1p-17f, kScreenFloor);
              float ehr = dir ? b_ehr : err_hr_f;
              bool a_nn = dir ? !b_use_pres : true;
              bool b_nn = dir ? b_use_pres : false;
              float lo = -INFINITY;
              cls = screen_fp32_delta_enclose(lg, lh, rh, tot_g, dn, eg, ehl, ehr,
                                              mcw, lam, k_rej, a_nn, b_nn, lo, hi);
              if (cls == kScreenValid) lane_lo = max(lane_lo, lo);
            }
            if (dir) { b_cls = cls; b_hi = hi; } else { f_cls = cls; f_hi = hi; }
          }
          float chunk_lo = simd_max(lane_lo);
          if (chunk_lo > best_lower) {
            best_lower = chunk_lo;
            if (best_lower > -INFINITY) {
              cutoff = max(cutoff, screen_safe_cutoff(best_lower));
              k_rej = screen_fp32_delta_k(dn, cutoff);
            }
          }
          for (uint dir = 0u; dir < (Dense ? 1u : 2u); ++dir) {
            if (dir && !has_missing) break;
            uint cls = dir ? b_cls : f_cls;
            float hi = dir ? b_hi : f_hi;
            bool surv = (cls == kScreenUncertain) || (cls == kScreenValid && hi >= cutoff);
            uint mask = uint(simd_vote::vote_t(simd_ballot(surv)));
            if (mask)
              screen_fp32_compact(mask, bin | (dir ? 0x100u : 0u) | (pos << 16), cls, hi,
                                  cutoff, lane, held_entry, held_hi, surv_n, overflow);
          }
        }
      }
      if (materialize && !Dense && count < p.bins) {
        for (uint b = count + lane; b < p.bins; b += 32u)
          hist_p[b] = as_type<uint4>(as_type<long2>(par_p[b]) - as_type<long2>(built_p[b]));
      }
      already_materialized = materialize;
      bool present_ok = true;
      if (!Dense && !have_true_present) {
        long2 true_present = as_type<long2>(histogram_simd_total<false>(present_part));
        present_ok = (true_present.x == assumed_present.x && true_present.y == assumed_present.y);
        if (!present_ok) {
          assumed_present = true_present;
          has_missing = (total_int.x != true_present.x || total_int.y != true_present.y);
          have_true_present = true;
        }
      }
      bool fp32_post_ok = present_ok && !simd_any(neg_h_seen) && isfinite(sum_abs_g) &&
                          (sum_abs_g <= screen_fp32_nowrap_limit(inv_g)) && isfinite(fcarry.x) &&
                          isfinite(fcarry.y) && (fcarry.y <= screen_fp32_nowrap_limit(inv_h));
      if (fp32_post_ok) {
        float final_cutoff = max(cutoff, best_lower > -INFINITY ? screen_safe_cutoff(best_lower) : -INFINITY);
        if (node_cut_enabled) {
          uint key = observed_key;
          if (lane == 0u) {
            uint local_key = best_lower > -INFINITY ? fp32_order_key(screen_safe_cutoff(best_lower)) : 0u;
            if (local_key > key)
              key = max(local_key, atomic_fetch_max_explicit(cell, local_key, memory_order_relaxed));
            else
              key = max(key, atomic_load_explicit(cell, memory_order_relaxed));
          }
          float node_val = screen_decode_key(simd_broadcast(key, 0));
          if (node_val > -INFINITY) final_cutoff = max(final_cutoff, screen_safe_cutoff(node_val));
        }
        if (!overflow) {
          bool keep = (lane < surv_n) && (held_hi >= final_cutoff);
          uint final_survivors = simd_sum(uint(keep));
          if (!final_survivors && final_cutoff > -INFINITY) {
            if (lane == 0u) screen_store_losing(output, cand_gains, index, sp.inherit);
            return;
          }
          float2 scale = scales[p.group];
          float3 node_stats = Mode != kScreenRoot && (sp.inherit & 1u) ?
              screen_inherited_parent<Scorer>(total_int, scale, inherited + node / 2u, node & 1u) :
              screen_parent_stats<Scorer>(total_int, scale, p, bounds[node]);
          if (!final_survivors) {
            if (lane == 0u) {
              Split result = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, node_stats.x, node_stats.x, node_stats.y, node_stats.z};
              result.parent_weight = node_stats.x;
              screen_store_split(output, cand_gains, index, result, sp.inherit);
            }
            return;
          }
          // Rare (<1.5%) warp with 1..32 post-final_cutoff survivors: compact entries,
          // reconstruct ONLY their exact int64 prefix sums, and score via multi-batch paired B64!
          uint keep_mask = uint(simd_vote::vote_t(simd_ballot(keep)));
          uint ksrc = lane < final_survivors ? screen_select_nth_bit(keep_mask, lane) : 0u;
          uint s_entry = simd_shuffle(held_entry, ushort(ksrc));
          uint target_pos = s_entry >> 16;
          bool target_rev = !Dense && ((s_entry & 0x100u) != 0u);
          uint max_pos = simd_max(lane < final_survivors ? target_pos : 0u);
          long2 s_left(0), rcarry(0);
          for (uint base = 0; base <= max_pos; base += 32u) {
            uint pos = base + lane;
            uint bin = pos;
            bool in_r = pos < extent;
            long2 v(0);
            if (PackCsr && cached_csr) {
              v = in_r ? rv : long2(0);
            } else {
              if (compact) bin = packed.select_bin(min(pos, packed.size - 1u));
              if (in_r) {
                v = (Mode != kScreenRoot && derived && (!PackCsr || Mode == kScreenTerminal)) ?
                    (as_type<long2>(par_p[bin]) - as_type<long2>(built_p[bin])) :
                    as_type<long2>(hist_p[bin]);
              }
            }
            long2 pfx = histogram_prefix(v, lane);
            long2 left = rcarry + pfx;
            rcarry = histogram_broadcast(left, 31);
            uint src = target_pos & 31u;
            long2 picked = screen_shuffle_long2(left, src);
            long2 picked_v = (!Dense && has_missing) ? screen_shuffle_long2(v, src) : long2(0);
            if (lane < final_survivors && (target_pos & ~31u) == base)
              s_left = target_rev ? (total_int - (assumed_present - (picked - picked_v))) : picked;
          }
          screen_paired_score_multi<Dense>(output, cand_gains, index, s_entry & 0x1ffu, s_left,
                                           total_int, scale, node_stats, count, feature, cuts,
                                           minima, p, final_survivors, lane, sp.inherit);
          return;
        }
      }
    }
  }

  // Ultra-rare exact fallback (!open, !screen, negative H, int64 wrap, mismatch, or >32 ties).
  // Kept strictly minimal (SINGLE materialize loop, SINGLE screen_simd_score call site).
  if (materialize && !already_materialized) {
    uint mat_lim = Dense ? count : max(count, p.bins);
    for (uint pos = lane; pos < mat_lim; pos += 32u)
      hist_p[pos] = as_type<uint4>(as_type<long2>(par_p[pos]) - as_type<long2>(built_p[pos]));
  }
  if (!open) {
    if (node_cut_enabled) {
      uint key = observed_key;
      if (lane == 0u) key = max(key, atomic_load_explicit(cell, memory_order_relaxed));
      float node_val = screen_decode_key(simd_broadcast(key, 0));
      if (node_val > -INFINITY) cutoff = max(cutoff, screen_safe_cutoff(node_val));
    }
    if (cutoff > -INFINITY) {
      if (lane == 0u) screen_store_losing(output, cand_gains, index, sp.inherit);
      return;
    }
  } else if (!Dense && !have_true_present) {
    ulong2 part(0);
    for (uint bin = lane; bin < count; bin += 32u) {
      long2 v = (Mode != kScreenRoot && derived && (!PackCsr || Mode == kScreenTerminal)) ?
          (as_type<long2>(par_p[bin]) - as_type<long2>(built_p[bin])) :
          as_type<long2>(hist_p[bin]);
      part += as_type<ulong2>(v);
    }
    assumed_present = as_type<long2>(histogram_simd_total<false>(part));
    has_missing = (total_int.x != assumed_present.x || total_int.y != assumed_present.y);
  }
  float2 scale = scales[p.group];
  float3 node_stats = Mode != kScreenRoot && (sp.inherit & 1u) ?
      screen_inherited_parent<Scorer>(total_int, scale, inherited + node / 2u, node & 1u) :
      screen_parent_stats<Scorer>(total_int, scale, p, bounds[node]);
  float w = node_stats.x;
  Split initial = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, node_stats.y, node_stats.z};
  initial.parent_weight = w;
  Split best = initial;
  uint order = 0xffffffffu;
  long2 fb_carry(0);
  uint fb_extent = open ? ((PackCsr && (cached_csr || compact)) ? packed.size : count) : 0u;
  for (uint base = 0; base < fb_extent; base += 32u) {
    uint pos = base + lane;
    uint bin = pos;
    bool in_range = pos < fb_extent;
    long2 v(0);
    if (PackCsr && cached_csr) {
      bin = rbin;
      v = in_range ? rv : long2(0);
    } else {
      if (PackCsr && compact) bin = packed.select_bin(min(pos, packed.size - 1u));
      if (in_range) {
        v = (Mode != kScreenRoot && derived && (!PackCsr || Mode == kScreenTerminal)) ?
            (as_type<long2>(par_p[bin]) - as_type<long2>(built_p[bin])) :
            as_type<long2>(hist_p[bin]);
      }
    }
    long2 pfx = histogram_prefix(v, lane);
    long2 left = fb_carry + pfx;
    fb_carry = histogram_broadcast(left, 31);
    bool nonzero = (v.x != 0 || v.y != 0);
    bool f_act = in_range && (nonzero || bin == 0u);
    bool b_act = !Dense && has_missing && in_range && (nonzero || bin + 1u == count);
    for (uint dir = 0u; dir < (Dense ? 1u : 2u); ++dir) {
      bool active = dir ? b_act : f_act;
      if (active) {
        long2 lsum = dir ? (total_int - (assumed_present - (left - v))) : left;
        ScreenHeld held = {dir ? (bin | 0x100u) : bin, kScreenValid, 0.0f, lsum, total_int - lsum};
        screen_simd_score<Scorer, Dense>(best, order, held, initial, count, feature, scale,
                                         cuts, minima, p, sp.inherit);
      }
    }
  }
  float maximum = simd_max(best.gain);
  uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
  uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
  if (lane == winner) screen_store_split(output, cand_gains, index, best, sp.inherit);
}

// Ultra-lean 14-op cancellation-free exact-int64 Delta candidate screener
// (identical mathematical enclosure to screen_candidate_delta<true>, 2x fewer
// int64->fp32 conversions than screen_candidate_fast, zero division on rejected bins).
inline uint screen_candidate_delta_fast(long2 left, long2 right, long2 total_int,
                                        ScreenFastScale fs, ScreenDeltaNode dn,
                                        float lam, float k_rej,
                                        thread float& lo, thread float& hi) {
  if (left.y <= 0 || right.y <= 0) return kScreenInvalid;
  if (ulong(min(left.y, right.y)) < fs.minimum_h) return kScreenInvalid;
  if (ulong(left.y) >= ulong(total_int.y) ||
      ((left.x ^ total_int.x) & (right.x ^ total_int.x)) < 0) return kScreenUncertain;
  long2 a = (left.y <= right.y) ? left : right;
  float h = screen_native_pos(a.y, fs.inv_h);
  float g = screen_native_mag(a.x, fs.inv_g);
  float d_a = h + lam;
  if (h >= 0x1p-60f && d_a >= 0x1p-20f && d_a <= 0x1p21f &&
      (g == 0.0f || g >= 0x1p-20f) && g <= 0x1p20f) {
    float p1 = g * dn.q_p;
    float p2 = dn.abs_gp * d_a;
    float m = p1 + p2;
    float ad = ((a.x ^ total_int.x) < 0) ? m : fabs(p1 - p2);
    float err = m * 0x1p-19f;
    float d_hi = ad + err;
    float sq_hi = d_hi * d_hi;
    float den = d_a * (dn.q_p - d_a);
    if (sq_hi < k_rej * den) {
      lo = -INFINITY;
      hi = -INFINITY;
      return kScreenValid;
    }
    float inv_den;
    if (screen_native_quotient(dn.inv_qp, den, inv_den)) {
      float q_hi = sq_hi * inv_den;
      if (q_hi <= 0x1p100f) {
        float t1_hi = fmax(q_hi * (1.0f + 0x1p-16f), 0x1p-98f);
        float d_lo = fmax(0.0f, ad - err);
        float q_lo = (d_lo * d_lo) * inv_den;
        float t1_lo = q_lo >= 0x1p-60f ? q_lo * (1.0f - 0x1p-16f) : 0.0f;
        lo = screen_down_fast(t1_lo - dn.c_hi);
        hi = screen_up_fast(t1_hi - dn.c_lo);
        return kScreenValid;
      }
    }
  }
  return kScreenUncertain;
}

// Cold out-of-line default-split emitter (used by high-occupancy SIMD CSR kernels).
template <uint Scorer, uint Mode>
__attribute__((noinline))
static void screen_store_default_split(
    device Split* output, device float* cand_gains, ulong index,
    long2 total_int, float2 scale, float2 node_bounds,
    device const Split* inherited, uint node,
    constant SplitParams& p, uint inherit) {
  float3 stats = (Mode != kScreenRoot && (inherit & 1u)) ?
      screen_inherited_parent<Scorer>(total_int, scale, inherited + node / 2u, node & 1u) :
      screen_parent_stats<Scorer>(total_int, scale, p, node_bounds);
  Split result = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, stats.x, stats.x, stats.y, stats.z};
  result.parent_weight = stats.x;
  screen_store_split(output, cand_gains, index, result, inherit);
}

// Phase-5 v8 100%-LEAF 128-thread shallow split kernel (400 B TG SRAM, 12x
// smaller than 256-thr -> 100% M4 Max 32-warp occupancy):
// - 1 single exact int64 prefix scan + cancellation-free screen_candidate_delta_fast
// - 2-barrier instant exit for warm rejected TGs (ZERO cell atomic!)
// - 3-barrier instant exit for Wave-1 features pruned by peer's cell update!
// - Straight-line ZERO-LOOP screen_paired_score_v8 (zero Split structs, zero
//   cox_divide_bits, winner-only deferred weights, in-lane-31 parent)!
template <uint Scorer, uint Mode, bool Dense, bool HasNodeCut = (Mode != kScreenRoot)>
inline void evaluate_screened_feature_shallow128_v8(
    device uint* histogram, device const float2* scales,
    device const float* cuts, device const uint* counts, device const float* minima,
    device const int* monotone, device const float2* bounds, device const uchar* allowed,
    device Split* output, device float* cand_gains, device const long2* node_sums, constant SplitParams& p,
    device const uint* parent_histogram, device const HistSubtract* subtraction,
    device atomic_uint* node_cut, device const Split* inherited,
    constant ScreenParams& sp, uint2 id, uint tid,
    threadgroup float* wlo, threadgroup float* whi,
    threadgroup long2* isums, threadgroup ushort* surv_entry, threadgroup long2* surv_left,
    threadgroup uint* bkey, threadgroup atomic_uint* surv_count) {
  if (id.x >= p.cols || id.y >= p.nodes || tid >= 128u) return;
  uint lane = tid & 31u, group = tid >> 5;
  uint feature = id.x, node = id.y, count = counts[feature];
  uint bin0 = group * 64u + lane, bin1 = bin0 + 32u;
  bool csr_missing = !Dense && (sp.inherit & kScreenCsrMissing);
  bool paired = Mode == kScreenTerminal && (sp.inherit & kScreenPairSlots);
  ulong index = ulong(node) * p.cols + feature;
  ulong slot = paired ? ulong(node / 2u) * p.cols + feature : index;
  ulong stride = ulong(p.bins) + 1ul;
  device uint4* hist_p = reinterpret_cast<device uint4*>(histogram) + slot * stride;
  long2 v0(0), v1(0);
  if (Mode != kScreenRoot) {
    HistSubtract task = subtraction[node / 2u];
    bool derived = node == task.other;
    if (derived) {
      ulong entries = ulong(p.cols) * stride;
      ulong feat_off = ulong(feature) * stride;
      device const uint4* par_p = reinterpret_cast<device const uint4*>(parent_histogram) +
                                  ulong(task.parent) * entries + feat_off;
      device const uint4* built_p = paired ? hist_p :
          (reinterpret_cast<device const uint4*>(histogram) + ulong(task.built) * entries + feat_off);
      if (Mode == kScreenSubtracted) {
        if (bin0 < p.bins) {
          long2 s0 = as_type<long2>(par_p[bin0]) - as_type<long2>(built_p[bin0]);
          hist_p[bin0] = as_type<uint4>(s0);
          if (bin0 < count) v0 = s0;
        }
        if (bin1 < p.bins) {
          long2 s1 = as_type<long2>(par_p[bin1]) - as_type<long2>(built_p[bin1]);
          hist_p[bin1] = as_type<uint4>(s1);
          if (bin1 < count) v1 = s1;
        }
        if (tid == 0u && !csr_missing) {
          long2 miss = Dense ? long2(0) :
              (as_type<long2>(par_p[p.bins]) - as_type<long2>(built_p[p.bins]));
          hist_p[p.bins] = as_type<uint4>(miss);
        }
      } else {
        if (bin0 < count) v0 = as_type<long2>(par_p[bin0]) - as_type<long2>(built_p[bin0]);
        if (bin1 < count) v1 = as_type<long2>(par_p[bin1]) - as_type<long2>(built_p[bin1]);
      }
    } else {
      if (bin0 < count) v0 = as_type<long2>(hist_p[bin0]);
      if (bin1 < count) v1 = as_type<long2>(hist_p[bin1]);
    }
  } else {
    if (bin0 < count) v0 = as_type<long2>(hist_p[bin0]);
    if (bin1 < count) v1 = as_type<long2>(hist_p[bin1]);
  }

  long2 ip0 = histogram_prefix(v0, lane);
  long2 ic0 = histogram_broadcast(ip0, 31u);
  long2 ip1 = ic0 + histogram_prefix(v1, lane);
  if (lane == 31u) isums[group] = ip1;
  bool node_cut_enabled = HasNodeCut && sp.node_cut;
  device atomic_uint* cell = node_cut_enabled ? node_cut + sp.cut_offset + node : node_cut;
  if (tid == 0u) {
    atomic_store_explicit(surv_count, 0u, memory_order_relaxed);
    if (HasNodeCut) bkey[0] = node_cut_enabled ? atomic_load_explicit(cell, memory_order_relaxed) : 0u;
  }
  float2 scale = scales[p.group];
  threadgroup_barrier(mem_flags::mem_threadgroup); // BARRIER 1

  long2 icarry(0), exact_present(0);
  #pragma unroll
  for (uint w = 0u; w < 4u; ++w) {
    long2 t = isums[w];
    if (w < group) icarry += t;
    exact_present += t;
  }
  long2 ex_l0 = icarry + ip0;
  long2 ex_l1 = icarry + ip1;
  long2 total_int(0);
  if (Mode != kScreenRoot) {
    total_int = node_sums[node];
  } else if (csr_missing) {
    total_int = screen_root_total(scales, p);
  } else if (Dense) {
    total_int = p.use_parent_sums ? node_sums[node] :
                (p.padding0 != 0 ? screen_root_total(scales, p) : exact_present);
  } else {
    long2 miss_r = p.use_parent_sums ? (node_sums[node] - exact_present)
                                     : as_type<long2>(hist_p[p.bins]);
    total_int = exact_present + miss_r;
  }
  long2 missing = Dense ? long2(0) : (total_int - exact_present);
  if (Mode != kScreenTerminal && csr_missing && tid == 0u)
    hist_p[p.bins] = as_type<uint4>(missing);
  bool has_missing = !Dense && (missing.x != 0 || missing.y != 0);
  ScreenFastScale fs = make_screen_fast_scale(scale, p);
  bool open = allowed[index] != 0;
  if (!Dense && csr_missing && fs.valid && p.padding0 != 0 && ulong(exact_present.y) < fs.minimum_h) {
    auto cert = reinterpret_cast<device const GradCert*>(scales + p.padding0);
    if (!(cert[p.group].or_h_hi & 0x80000000u)) open = false;
  }
  float2 node_bounds = bounds[node];
  uint pre_key = HasNodeCut ? bkey[0] : 0u;
  if (!open) {
    if (HasNodeCut) {
      if (node_cut_enabled && pre_key == 0u) {
        if (tid == 0u) bkey[1] = atomic_load_explicit(cell, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pre_key = bkey[1];
      }
      if (pre_key) {
        if (tid == 0u) screen_store_losing(output, cand_gains, index, sp.inherit);
        return;
      }
    }
    if (group == 0u)
      screen_paired_score_v8<Dense, Mode>(
          output, cand_gains, index, 0u, long2(0), total_int, scale, node_bounds,
          inherited, node, count, feature, cuts, minima, p, 0u, lane, sp.inherit);
    return;
  }

  float dlo = 0.0f, dhi = 0.0f;
  ScreenDeltaNode dn;
  bool screen = !(as_type<uint>(p.reg_alpha) & 0x7fffffffu) &&
                !(as_type<uint>(p.max_delta_step) & 0x7fffffffu) && isfinite(p.reg_lambda) &&
                monotone[feature] == 0 && as_type<uint>(node_bounds.x) == 0xff800000u &&
                as_type<uint>(node_bounds.y) == 0x7f800000u &&
                screen_prepare_delta_node<true>(total_int, scale, fs, p, dlo, dhi, dn) &&
                dn.inv_qp > 0.0f;
  float pre_cut = pre_key ? screen_safe_cutoff(screen_decode_key(pre_key)) : -INFINITY;
  float k_rej = (HasNodeCut && screen) ? screen_delta_reject_k(dn, pre_cut) : 0.0f;
  uint fc0 = kScreenInvalid, bc0 = kScreenInvalid, fc1 = kScreenInvalid, bc1 = kScreenInvalid;
  float fh0 = -INFINITY, bh0 = -INFINITY, fh1 = -INFINITY, bh1 = -INFINITY;
  float lo = -INFINITY;
  for (uint s = 0u; s < 2u; ++s) {
    uint b = s ? bin1 : bin0;
    long2 v = s ? v1 : v0;
    long2 ex_l = s ? ex_l1 : ex_l0;
    bool nz = (v.x != 0 || v.y != 0);
    for (uint dir = 0u; dir < (Dense ? 1u : 2u); ++dir) {
      bool act = dir ? (has_missing && b < count && (nz || b + 1u == count))
                     : (b < count && (nz || b == 0u) && (!Dense || b + 1u < count));
      uint cls = kScreenInvalid;
      float hi = -INFINITY;
      if (act) {
        if (screen) {
          long2 cl = dir ? (total_int - (exact_present - (ex_l - v))) : ex_l;
          float l_i = -INFINITY;
          cls = screen_candidate_delta_fast(cl, total_int - cl, total_int, fs, dn, p.reg_lambda, k_rej, l_i, hi);
          if (cls == kScreenValid) lo = max(lo, l_i);
          else if (cls == kScreenUncertain) hi = INFINITY;
        } else {
          cls = kScreenUncertain;
          hi = INFINITY;
        }
      }
      if (s == 0u) { if (dir) { bc0 = cls; bh0 = hi; } else { fc0 = cls; fh0 = hi; } }
      else         { if (dir) { bc1 = cls; bh1 = hi; } else { fc1 = cls; fh1 = hi; } }
    }
  }
  float mlo = simd_max(lo);
  if (lane == 0u) wlo[group] = mlo;
  if (HasNodeCut) {
    float lhi = max(max(fh0, bh0), max(fh1, bh1));
    float mhi = simd_max(lhi);
    if (lane == 0u) whi[group] = mhi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup); // BARRIER 2

  float final_cut = -INFINITY;
  uint final_key = 0u;
  if (HasNodeCut) {
    float tg_max_hi = max(max(whi[0], whi[1]), max(whi[2], whi[3]));
    if (pre_key && tg_max_hi < pre_cut) {
      if (tid == 0u) screen_store_losing(output, cand_gains, index, sp.inherit);
      return;
    }
    float loc_cut = max(max(wlo[0], wlo[1]), max(wlo[2], wlo[3]));
    if (tid == 0u) {
      uint k = pre_key;
      uint lk = loc_cut > -INFINITY ? fp32_order_key(screen_safe_cutoff(loc_cut)) : 0u;
      if (node_cut_enabled) {
        if (lk > k) k = max(lk, atomic_fetch_max_explicit(cell, lk, memory_order_relaxed));
        else k = max(k, atomic_load_explicit(cell, memory_order_relaxed));
      } else {
        k = max(k, lk);
      }
      bkey[1] = k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // BARRIER 3
    final_key = bkey[1];
    final_cut = final_key ? screen_safe_cutoff(screen_decode_key(final_key)) : -INFINITY;
    if (final_key && tg_max_hi < final_cut) {
      if (tid == 0u) screen_store_losing(output, cand_gains, index, sp.inherit);
      return;
    }
  } else {
    float loc_cut = max(max(wlo[0], wlo[1]), max(wlo[2], wlo[3]));
    final_cut = loc_cut > -INFINITY ? screen_safe_cutoff(loc_cut) : -INFINITY;
  }

  bool r_f0 = (fc0 == kScreenUncertain) || (fc0 == kScreenValid && fh0 >= final_cut);
  bool r_b0 = !Dense && ((bc0 == kScreenUncertain) || (bc0 == kScreenValid && bh0 >= final_cut));
  bool r_f1 = (fc1 == kScreenUncertain) || (fc1 == kScreenValid && fh1 >= final_cut);
  bool r_b1 = !Dense && ((bc1 == kScreenUncertain) || (bc1 == kScreenValid && bh1 >= final_cut));
  uint mine = uint(r_f0) + uint(r_b0) + uint(r_f1) + uint(r_b1);
  uint wt = simd_sum(mine);
  if (wt) {
    uint rank = simd_prefix_exclusive_sum(mine);
    uint base = 0u;
    if (lane == 0u) base = atomic_fetch_add_explicit(surv_count, wt, memory_order_relaxed);
    base = simd_broadcast(base, 0u) + rank;
    if (r_f0) { if (base < 16u) { surv_entry[base] = ushort(bin0); surv_left[base] = ex_l0; } ++base; }
    if (!Dense && r_b0) {
      if (base < 16u) { surv_entry[base] = ushort(bin0 | 0x100u); surv_left[base] = total_int - (exact_present - (ex_l0 - v0)); }
      ++base;
    }
    if (r_f1) { if (base < 16u) { surv_entry[base] = ushort(bin1); surv_left[base] = ex_l1; } ++base; }
    if (!Dense && r_b1 && base < 16u) {
      surv_entry[base] = ushort(bin1 | 0x100u); surv_left[base] = total_int - (exact_present - (ex_l1 - v1));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup); // BARRIER 3 (root) or 4 (sub)
  uint st = atomic_load_explicit(surv_count, memory_order_relaxed);
  if (st == 0u && final_key) {
    if (tid == 0u) screen_store_losing(output, cand_gains, index, sp.inherit);
    return;
  }

  uint n_score = st;
  if (st > 15u) {
    // Rare (>15 survivors / ties) 4-warp exact reduction (1 screen_score loop!).
    int2 sexp(split_stat_scale_exponent(scale.x), split_stat_scale_exponent(scale.y));
    ulong lam_b = cox_float_bits(p.reg_lambda);
    auto tot_s = scalar_histogram_sum_exp(total_int, sexp);
    ulong before = scalar_valid_hessian(tot_s.y, 0.0f) ? screen_score(tot_s.x, cox_add_bits(tot_s.y, lam_b)) : 0ul;
    float best_gain = -INFINITY;
    uint best_order = 0xffffffffu, best_entry = 0u;
    long2 best_left(0);
    for (uint s = 0u; s < 2u; ++s) {
      uint b = s ? bin1 : bin0;
      long2 v = s ? v1 : v0;
      long2 ex_l = s ? ex_l1 : ex_l0;
      for (uint dir = 0u; dir < (Dense ? 1u : 2u); ++dir) {
        bool act = s ? (dir ? r_b1 : r_f1) : (dir ? r_b0 : r_f0);
        if (act) {
          long2 cl = dir ? (total_int - (exact_present - (ex_l - v))) : ex_l;
          long2 cr = total_int - cl;
          auto ls = scalar_histogram_sum_exp(cl, sexp);
          auto rs = scalar_histogram_sum_exp(cr, sexp);
          if (scalar_valid_hessian(ls.y, p.min_child_weight) &&
              scalar_valid_hessian(rs.y, p.min_child_weight)) {
            ulong after = cox_add_bits(screen_score(ls.x, cox_add_bits(ls.y, lam_b)),
                                       screen_score(rs.x, cox_add_bits(rs.y, lam_b)));
            float g = hist_rounded_loss_change(before, after);
            uint ord = dir ? (count + (count - 1u - b)) : b;
            if (g > best_gain || (g == best_gain && g > -INFINITY && ord < best_order)) {
              best_gain = g;
              best_order = ord;
              best_entry = dir ? (b | 0x100u) : b;
              best_left = cl;
            }
          }
        }
      }
    }
    float wmax = simd_max(best_gain);
    uint wfirst = simd_min(best_gain == wmax ? best_order : 0xffffffffu);
    uint wwin = simd_min(best_gain == wmax && best_order == wfirst ? lane : 0xffffffffu);
    if (lane == wwin) {
      wlo[group] = best_gain;
      whi[group] = as_type<float>(best_order);
      surv_entry[group] = ushort(best_entry);
      surv_left[group] = best_left;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group != 0u) return;
    float g = lane < 4u ? wlo[lane] : -INFINITY;
    uint ord = lane < 4u ? as_type<uint>(whi[lane]) : 0xffffffffu;
    float gmax = simd_max(g);
    if (gmax > -INFINITY) {
      uint gfirst = simd_min(g == gmax ? ord : 0xffffffffu);
      uint sel = simd_min(lane < 4u && g == gmax && ord == gfirst ? lane : 0xffffffffu);
      if (lane == 0u) {
        surv_entry[0] = surv_entry[sel];
        surv_left[0] = surv_left[sel];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      n_score = 1u;
    } else {
      n_score = 0u;
    }
  }

  if (group != 0u) return;
  uint slot_i = n_score ? min(lane >> 1, n_score - 1u) : 0u;
  uint s_ent = n_score ? uint(surv_entry[slot_i]) : 0u;
  long2 s_lft = n_score ? surv_left[slot_i] : long2(0);
  screen_paired_score_v8<Dense, Mode>(
      output, cand_gains, index, s_ent, s_lft, total_int, scale, node_bounds,
      inherited, node, count, feature, cuts, minima, p, n_score, lane, sp.inherit);
}

#define SCREEN_SPLIT_STORAGE \
  threadgroup long2 sums[8], prefixes[256]; \
  threadgroup float lower[8]; \
  threadgroup uint bounded[8]; \
  threadgroup ushort survivors[256]; \
  threadgroup atomic_uint survivor_count; \
  threadgroup uint choices[25], parent[3]

#define SCREEN_SPLIT_ARGUMENTS \
    device uint* histogram [[buffer(0)]], device const float2* scales [[buffer(1)]], \
    device const float* cuts [[buffer(2)]], device const uint* counts [[buffer(3)]], \
    device const float* minima [[buffer(4)]], device const int* monotone [[buffer(5)]], \
    device const float2* bounds [[buffer(6)]], device const uchar* allowed [[buffer(7)]], \
    device Split* output [[buffer(8)]], device const uchar* categorical [[buffer(9)]], \
    device float* cand_gains [[buffer(10)]], device const uint* ranks [[buffer(11)]], \
    device uint* categories [[buffer(12)]], device const long2* node_sums [[buffer(13)]], \
    constant SplitParams& p [[buffer(14)]], device const uint* parent_histogram [[buffer(15)]], \
    device const HistSubtract* subtraction [[buffer(16)]], device atomic_uint* node_cut [[buffer(17)]], \
    device atomic_uint* statistics [[buffer(18)]], device const Split* inherited [[buffer(19)]], \
    constant ScreenParams& sp [[buffer(20)]], \
    uint2 id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define SCREEN_SPLIT_KERNEL(name, scorer, mode, dense, fast_bounds) \
  kernel void name(SCREEN_SPLIT_ARGUMENTS) { \
    SCREEN_SPLIT_STORAGE; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    evaluate_screened_feature<scorer, mode, dense, fast_bounds>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, parent_histogram, subtraction, node_cut, statistics, \
        inherited, sp, pair_id, tid, sums, prefixes, lower, bounded, survivors, &survivor_count, choices, parent); \
  }

#define SCREEN_SPLIT_NATIVE_KERNEL(name, scorer, mode, dense) \
  SCREEN_SPLIT_KERNEL(name, scorer, mode, dense, true)

SCREEN_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain, 0, kScreenSubtracted, false, false)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats, 1, kScreenSubtracted, false, false)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score, 2, kScreenSubtracted, false, false)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain, 0, kScreenTerminal, false, false)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats, 1, kScreenTerminal, false, false)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score, 2, kScreenTerminal, false, false)
SCREEN_SPLIT_NATIVE_KERNEL(evaluate_splits_screened_subtracted_gain_stats_missing_native, 1, kScreenSubtracted, false)
SCREEN_SPLIT_NATIVE_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_missing_native, 2, kScreenSubtracted, false)
SCREEN_SPLIT_NATIVE_KERNEL(evaluate_splits_screened_terminal_gain_stats_missing_native, 1, kScreenTerminal, false)
SCREEN_SPLIT_NATIVE_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_missing_native, 2, kScreenTerminal, false)
SCREEN_SPLIT_NATIVE_KERNEL(evaluate_splits_screened_subtracted_gain_stats_native, 1, kScreenSubtracted, true)
SCREEN_SPLIT_NATIVE_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_native, 2, kScreenSubtracted, true)
SCREEN_SPLIT_NATIVE_KERNEL(evaluate_splits_screened_terminal_gain_stats_native, 1, kScreenTerminal, true)
SCREEN_SPLIT_NATIVE_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_native, 2, kScreenTerminal, true)

// The root twin has the root kernels' first fifteen bindings.
#define SCREEN_ROOT_ARGUMENTS \
    device uint* histogram [[buffer(0)]], device const float2* scales [[buffer(1)]], \
    device const float* cuts [[buffer(2)]], device const uint* counts [[buffer(3)]], \
    device const float* minima [[buffer(4)]], device const int* monotone [[buffer(5)]], \
    device const float2* bounds [[buffer(6)]], device const uchar* allowed [[buffer(7)]], \
    device Split* output [[buffer(8)]], device const uchar* categorical [[buffer(9)]], \
    device float* cand_gains [[buffer(10)]], device const uint* ranks [[buffer(11)]], \
    device uint* categories [[buffer(12)]], device const long2* node_sums [[buffer(13)]], \
    constant SplitParams& p [[buffer(14)]], device atomic_uint* statistics [[buffer(15)]], \
    constant ScreenParams& sp [[buffer(16)]], \
    uint2 id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define SCREEN_ROOT_KERNEL(name, scorer, dense, fast_bounds) \
  kernel void name(SCREEN_ROOT_ARGUMENTS) { \
    SCREEN_SPLIT_STORAGE; \
    evaluate_screened_feature<scorer, kScreenRoot, dense, fast_bounds>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, histogram, nullptr, nullptr, statistics, nullptr, \
        sp, id, tid, sums, prefixes, lower, bounded, survivors, &survivor_count, choices, parent); \
  }

#define SCREEN_ROOT_NATIVE_KERNEL(name, scorer, dense) \
  SCREEN_ROOT_KERNEL(name, scorer, dense, true)

SCREEN_ROOT_KERNEL(evaluate_splits_screened_root_gain, 0, false, false)
SCREEN_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats, 1, false, false)
SCREEN_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score, 2, false, false)
SCREEN_ROOT_NATIVE_KERNEL(evaluate_splits_screened_root_gain_stats_missing_native, 1, false)
SCREEN_ROOT_NATIVE_KERNEL(evaluate_splits_screened_root_gain_stats_score_missing_native, 2, false)
SCREEN_ROOT_NATIVE_KERNEL(evaluate_splits_screened_root_gain_stats_native, 1, true)
SCREEN_ROOT_NATIVE_KERNEL(evaluate_splits_screened_root_gain_stats_score_native, 2, true)

// Root-with-node_cut twins: identical first 16 bindings plus node_cut at
// buffer(16) and ScreenParams at buffer(17). Enables node_cut pruning at d=0.
#define SCREEN_ROOT_CUT_ARGUMENTS \
    device uint* histogram [[buffer(0)]], device const float2* scales [[buffer(1)]], \
    device const float* cuts [[buffer(2)]], device const uint* counts [[buffer(3)]], \
    device const float* minima [[buffer(4)]], device const int* monotone [[buffer(5)]], \
    device const float2* bounds [[buffer(6)]], device const uchar* allowed [[buffer(7)]], \
    device Split* output [[buffer(8)]], device const uchar* categorical [[buffer(9)]], \
    device float* cand_gains [[buffer(10)]], device const uint* ranks [[buffer(11)]], \
    device uint* categories [[buffer(12)]], device const long2* node_sums [[buffer(13)]], \
    constant SplitParams& p [[buffer(14)]], device atomic_uint* statistics [[buffer(15)]], \
    device atomic_uint* node_cut [[buffer(16)]], constant ScreenParams& sp [[buffer(17)]], \
    uint2 id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define SCREEN_ROOT_CUT_KERNEL(name, scorer, dense) \
  kernel void name(SCREEN_ROOT_CUT_ARGUMENTS) { \
    SCREEN_SPLIT_STORAGE; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    evaluate_screened_feature<scorer, kScreenRoot, dense, true, true>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, histogram, nullptr, node_cut, statistics, nullptr, \
        sp, pair_id, tid, sums, prefixes, lower, bounded, survivors, &survivor_count, choices, parent); \
  }

SCREEN_ROOT_CUT_KERNEL(evaluate_splits_screened_root_cut_gain_stats_missing_native, 1, false)
SCREEN_ROOT_CUT_KERNEL(evaluate_splits_screened_root_cut_gain_stats_score_missing_native, 2, false)
SCREEN_ROOT_CUT_KERNEL(evaluate_splits_screened_root_cut_gain_stats_native, 1, true)
SCREEN_ROOT_CUT_KERNEL(evaluate_splits_screened_root_cut_gain_stats_score_native, 2, true)

// SIMD-group twins: dispatched with 32 threads per (node, feature). When bit 1
// of sp.inherit is set, the grid is node-major {nodes, cols} so earlier features
// populate node_cut before later features of the same node begin scanning.
#define SCREEN_SIMD_SPLIT_IMPL(name, scorer, mode, dense, fast_bounds, pack_csr) \
  kernel void name(SCREEN_SPLIT_ARGUMENTS) { \
    if (tid >= 32) return; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    evaluate_screened_feature_simd<scorer, mode, dense, fast_bounds, false, pack_csr>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, parent_histogram, subtraction, node_cut, statistics, \
        inherited, sp, pair_id, tid); \
  }
#define SCREEN_SIMD_SPLIT_FP32_IMPL(name, scorer, mode, dense, pack_csr) \
  kernel void name(SCREEN_SPLIT_ARGUMENTS) { \
    if (tid >= 32) return; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    evaluate_screened_feature_simd_fp32<scorer, mode, dense, false, pack_csr>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, parent_histogram, subtraction, node_cut, \
        inherited, sp, pair_id, tid); \
  }
SCREEN_SIMD_SPLIT_FP32_IMPL(evaluate_splits_screened_subtracted_csr, 2, kScreenSubtracted, false, true)
SCREEN_SIMD_SPLIT_FP32_IMPL(evaluate_splits_screened_terminal_csr, 2, kScreenTerminal, false, true)
#define SCREEN_SIMD_SPLIT_KERNEL(name, scorer, mode, dense, fast_bounds) \
  SCREEN_SIMD_SPLIT_IMPL(name, scorer, mode, dense, fast_bounds, false)
#define SCREEN_SIMD_SPLIT_NATIVE_KERNEL(name, scorer, mode, dense) \
  SCREEN_SIMD_SPLIT_FP32_IMPL(name, scorer, mode, dense, false)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_simd, 0, kScreenSubtracted, false, false)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_simd, 1, kScreenSubtracted, false, false)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_simd, 2, kScreenSubtracted, false, false)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_simd, 0, kScreenTerminal, false, false)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_simd, 1, kScreenTerminal, false, false)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_simd, 2, kScreenTerminal, false, false)
SCREEN_SIMD_SPLIT_NATIVE_KERNEL(evaluate_splits_screened_subtracted_gain_stats_simd_missing_native, 1, kScreenSubtracted, false)
SCREEN_SIMD_SPLIT_NATIVE_KERNEL(evaluate_splits_screened_terminal_gain_stats_simd_missing_native, 1, kScreenTerminal, false)
SCREEN_SIMD_SPLIT_NATIVE_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_simd_missing_native, 2, kScreenSubtracted, false)
SCREEN_SIMD_SPLIT_NATIVE_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_simd_missing_native, 2, kScreenTerminal, false)
SCREEN_SIMD_SPLIT_NATIVE_KERNEL(evaluate_splits_screened_subtracted_gain_stats_simd_native, 1, kScreenSubtracted, true)
SCREEN_SIMD_SPLIT_NATIVE_KERNEL(evaluate_splits_screened_terminal_gain_stats_simd_native, 1, kScreenTerminal, true)
SCREEN_SIMD_SPLIT_NATIVE_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_simd_native, 2, kScreenSubtracted, true)
SCREEN_SIMD_SPLIT_NATIVE_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_simd_native, 2, kScreenTerminal, true)

#define SCREEN_SIMD_LIST_KERNEL(name, scorer, mode, dense) \
  kernel void name( \
      device uint* histogram [[buffer(0)]], device const float2* scales [[buffer(1)]], \
      device const float* cuts [[buffer(2)]], device const uint* counts [[buffer(3)]], \
      device const float* minima [[buffer(4)]], device const int* monotone [[buffer(5)]], \
      device const float2* bounds [[buffer(6)]], device const uchar* allowed [[buffer(7)]], \
      device Split* output [[buffer(8)]], device const uchar* categorical [[buffer(9)]], \
      device float* cand_gains [[buffer(10)]], device const uint* ranks [[buffer(11)]], \
      device uint* categories [[buffer(12)]], device const long2* node_sums [[buffer(13)]], \
      constant SplitParams& p [[buffer(14)]], device const uint* parent_histogram [[buffer(15)]], \
      device const HistSubtract* subtraction [[buffer(16)]], device atomic_uint* node_cut [[buffer(17)]], \
      device atomic_uint* statistics [[buffer(18)]], device const Split* inherited [[buffer(19)]], \
      device const uint* node_list [[buffer(20)]], constant ScreenParams& sp [[buffer(21)]], \
      uint2 id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    if (tid >= 32) return; \
    evaluate_screened_feature_simd_fp32<scorer, mode, dense, true>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, parent_histogram, subtraction, node_cut, \
        inherited, sp, id, tid, node_list); \
  }
SCREEN_SIMD_LIST_KERNEL(evaluate_splits_screened_subtracted_gain_stats_list_simd_native, 1, kScreenSubtracted, true)
SCREEN_SIMD_LIST_KERNEL(evaluate_splits_screened_terminal_gain_stats_list_simd_native, 1, kScreenTerminal, true)
SCREEN_SIMD_LIST_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_list_simd_native, 2, kScreenSubtracted, true)
SCREEN_SIMD_LIST_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_list_simd_native, 2, kScreenTerminal, true)
SCREEN_SIMD_LIST_KERNEL(evaluate_splits_screened_subtracted_gain_stats_list_simd_missing_native, 1, kScreenSubtracted, false)
SCREEN_SIMD_LIST_KERNEL(evaluate_splits_screened_terminal_gain_stats_list_simd_missing_native, 1, kScreenTerminal, false)
SCREEN_SIMD_LIST_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_list_simd_missing_native, 2, kScreenSubtracted, false)
SCREEN_SIMD_LIST_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_list_simd_missing_native, 2, kScreenTerminal, false)
#undef SCREEN_SIMD_LIST_KERNEL

#define SCREEN_SIMD_ROOT_KERNEL(name, scorer, dense, fast_bounds) \
  kernel void name(SCREEN_ROOT_ARGUMENTS) { \
    if (tid >= 32) return; \
    evaluate_screened_feature_simd<scorer, kScreenRoot, dense, fast_bounds>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, histogram, nullptr, nullptr, statistics, nullptr, \
        sp, id, tid); \
  }
#define SCREEN_SIMD_ROOT_NATIVE_KERNEL(name, scorer, dense) \
  kernel void name(SCREEN_ROOT_ARGUMENTS) { \
    if (tid >= 32) return; \
    evaluate_screened_feature_simd_fp32<scorer, kScreenRoot, dense>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, histogram, nullptr, nullptr, nullptr, \
        sp, id, tid); \
  }
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_simd, 0, false, false)
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_simd, 1, false, false)
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score_simd, 2, false, false)
SCREEN_SIMD_ROOT_NATIVE_KERNEL(evaluate_splits_screened_root_gain_stats_simd_missing_native, 1, false)
SCREEN_SIMD_ROOT_NATIVE_KERNEL(evaluate_splits_screened_root_gain_stats_score_simd_missing_native, 2, false)
SCREEN_SIMD_ROOT_NATIVE_KERNEL(evaluate_splits_screened_root_gain_stats_simd_native, 1, true)
SCREEN_SIMD_ROOT_NATIVE_KERNEL(evaluate_splits_screened_root_gain_stats_score_simd_native, 2, true)

#define SCREEN_SIMD_ROOT_CUT_KERNEL(name, scorer, dense) \
  kernel void name(SCREEN_ROOT_CUT_ARGUMENTS) { \
    if (tid >= 32) return; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    evaluate_screened_feature_simd_fp32<scorer, kScreenRoot, dense, false, false, true>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, histogram, nullptr, node_cut, nullptr, \
        sp, pair_id, tid); \
  }
SCREEN_SIMD_ROOT_CUT_KERNEL(evaluate_splits_screened_root_cut_gain_stats_simd_missing_native, 1, false)
SCREEN_SIMD_ROOT_CUT_KERNEL(evaluate_splits_screened_root_cut_gain_stats_score_simd_missing_native, 2, false)
SCREEN_SIMD_ROOT_CUT_KERNEL(evaluate_splits_screened_root_cut_gain_stats_simd_native, 1, true)
SCREEN_SIMD_ROOT_CUT_KERNEL(evaluate_splits_screened_root_cut_gain_stats_score_simd_native, 2, true)

// ---------------------------------------------------------------------------
// Wave-2 ready-to-wire kernels (HEAD-compatible additions):
// 1. Paired-sibling (built, derived) SIMD split kernels: read built histogram
//    from DRAM ONCE for both siblings. Same 21-buffer SCREEN_SPLIT_ARGUMENTS;
//    dispatch with grid {cols, nodes/2, 1} (or {nodes/2, cols, 1} if inherit&2)
//    and threadgroup {32, 1, 1}.
// 2. Low-barrier 128-thread shallow split kernels (2 barriers, 880B TG SRAM)
//    for depths 0..2. Same SCREEN_ROOT_ARGUMENTS / SCREEN_SPLIT_ARGUMENTS;
//    dispatch with threadgroup {128, 1, 1}.
// 3. Sparse-masked CSR split kernels paired with histogram_csr_rows_masked /
//    histogram_csr_clear_masked.
// ---------------------------------------------------------------------------

template <bool Dense>
inline void screen_simd_eval_fast_chunk(
    uint bin, long2 v, bool in_range, uint count, bool screen, bool has_missing,
    long2 total_int, long2 assumed_present, float2 scale, ScreenFastScale fs,
    float parent_lo, float parent_hi, constant SplitParams& p, uint lane,
    thread long2& carry, thread float& best_lower, thread float& cutoff, thread float& t_safe,
    thread uint& held_entry, thread float& held_hi, thread long2& held_left,
    thread uint& surv_n, thread bool& overflow) {
  long2 pfx = histogram_prefix(v, lane);
  long2 left = carry + pfx;
  carry = histogram_broadcast(left, 31);
  bool nonzero = in_range && (v.x != 0 || v.y != 0);
  bool forward = in_range && (nonzero || bin == 0);
  bool backward = !Dense && has_missing && in_range && (nonzero || bin + 1 == count);
  uint f_class = kScreenInvalid, b_class = kScreenInvalid;
  float f_hi = 0, b_hi = 0, lane_lo = -INFINITY;
  if (forward) {
    float lo = 0, hi = 0;
    f_class = screen ? screen_candidate_fast<true>(left, total_int - left, scale, fs,
                                                   parent_lo, parent_hi, p, lo, hi, t_safe)
                     : kScreenUncertain;
    if (f_class == kScreenValid) { f_hi = hi; lane_lo = lo; }
  }
  long2 b_right(0);
  if (backward) {
    float lo = 0, hi = 0;
    b_right = assumed_present - (left - v);
    b_class = screen ? screen_candidate_fast<true>(total_int - b_right, b_right, scale, fs,
                                                   parent_lo, parent_hi, p, lo, hi, t_safe)
                     : kScreenUncertain;
    if (b_class == kScreenValid) { b_hi = hi; lane_lo = max(lane_lo, lo); }
  }
  float chunk_lo = simd_max(lane_lo);
  if (chunk_lo > best_lower) {
    best_lower = chunk_lo;
    if (best_lower > -INFINITY) {
      cutoff = max(cutoff, screen_safe_cutoff(best_lower));
      if (screen) t_safe = screen_reject_threshold(parent_lo, cutoff);
    }
  }
  bool f_surv = (f_class == kScreenUncertain) || (f_class == kScreenValid && f_hi >= cutoff);
  uint f_mask = uint(simd_vote::vote_t(simd_ballot(f_surv)));
  if (f_mask && !overflow) {
    uint add_n = popcount(f_mask);
    if (surv_n + add_n > 32) {
      uint keep_mask = uint(simd_vote::vote_t(simd_ballot((lane < surv_n) && (held_hi >= cutoff))));
      uint new_n = popcount(keep_mask);
      if (new_n + add_n <= 32) {
        uint ksrc = lane < new_n ? screen_select_nth_bit(keep_mask, lane) : 0u;
        held_entry = simd_shuffle(held_entry, ksrc);
        held_hi = simd_shuffle(held_hi, ksrc);
        held_left = screen_shuffle_long2(held_left, ksrc);
        surv_n = new_n;
      }
    }
    if (surv_n + add_n <= 32) {
      uint idx = lane >= surv_n ? lane - surv_n : 0u;
      bool take = (lane >= surv_n) && (idx < add_n);
      uint src = take ? screen_select_nth_bit(f_mask, idx) : 0u;
      uint s_bin = simd_shuffle(bin, src);
      float s_hi = simd_shuffle(f_class == kScreenUncertain ? INFINITY : f_hi, src);
      long2 s_left = screen_shuffle_long2(left, src);
      if (take) { held_entry = s_bin; held_hi = s_hi; held_left = s_left; }
      surv_n += add_n;
    } else {
      overflow = true;
    }
  }
  if (!Dense && has_missing && !overflow) {
    bool b_surv = (b_class == kScreenUncertain) || (b_class == kScreenValid && b_hi >= cutoff);
    uint b_mask = uint(simd_vote::vote_t(simd_ballot(b_surv)));
    if (b_mask) {
      uint add_n = popcount(b_mask);
      if (surv_n + add_n > 32) {
        uint keep_mask = uint(simd_vote::vote_t(simd_ballot((lane < surv_n) && (held_hi >= cutoff))));
        uint new_n = popcount(keep_mask);
        if (new_n + add_n <= 32) {
          uint ksrc = lane < new_n ? screen_select_nth_bit(keep_mask, lane) : 0u;
          held_entry = simd_shuffle(held_entry, ksrc);
          held_hi = simd_shuffle(held_hi, ksrc);
          held_left = screen_shuffle_long2(held_left, ksrc);
          surv_n = new_n;
        }
      }
      if (surv_n + add_n <= 32) {
        uint idx = lane >= surv_n ? lane - surv_n : 0u;
        bool take = (lane >= surv_n) && (idx < add_n);
        uint src = take ? screen_select_nth_bit(b_mask, idx) : 0u;
        uint s_bin = simd_shuffle(bin | 0x100u, src);
        float s_hi = simd_shuffle(b_class == kScreenUncertain ? INFINITY : b_hi, src);
        long2 s_left = screen_shuffle_long2(total_int - b_right, src);
        if (take) { held_entry = s_bin; held_hi = s_hi; held_left = s_left; }
        surv_n += add_n;
      } else {
        overflow = true;
      }
    }
  }
}

template <uint Scorer, uint Mode, bool Dense>
inline void screen_simd_finalize_sibling(
    device const uint* histogram, device const uint* parent_histogram,
    device const float* cuts, device const float* minima,
    device Split* output, device float* cand_gains, device atomic_uint* node_cut, device const Split* inherited,
    constant SplitParams& p, constant ScreenParams& sp,
    uint node, uint feature, uint count, bool derived, bool open, bool screen, bool has_missing,
    ulong hist_offset, ulong parent_offset, ulong built_offset,
    long2 total_int, long2 assumed_present, long2 carry, float2 scale, ScreenFastScale fs,
    float2 node_bounds, float parent_lo, float parent_hi,
    float initial_cutoff, uint observed_key, float best_lower, float cutoff,
    uint held_entry, float held_hi, long2 held_left, uint surv_n, bool overflow, uint lane) {
  ulong index = ulong(node) * p.cols + feature;
  bool present_mismatch = !Dense && open && (carry.x != assumed_present.x || carry.y != assumed_present.y);
  if (present_mismatch) {
    long2 true_present = carry;
    bool true_missing = (total_int.x != true_present.x || total_int.y != true_present.y);
    if (true_missing || has_missing) {
      has_missing = true_missing;
      assumed_present = true_present;
      overflow = true;
      best_lower = -INFINITY;
      cutoff = initial_cutoff;
      long2 c2(0);
      for (uint base = 0; base < count; base += 32) {
        uint bin = base + lane;
        bool in_range = bin < count;
        long2 v(0);
        if (in_range) {
          ulong word = ulong(bin) * 4;
          v = (Mode == kScreenTerminal && derived) ?
              (screen_load_bin(parent_histogram, parent_offset + word) -
               screen_load_bin(histogram, built_offset + word)) :
              screen_load_bin(histogram, hist_offset + word);
        }
        long2 pfx = histogram_prefix(v, lane);
        long2 left = c2 + pfx;
        c2 = histogram_broadcast(left, 31);
        bool nonzero = (v.x != 0 || v.y != 0);
        bool forward = in_range && (nonzero || bin == 0);
        bool backward = true_missing && in_range && (nonzero || bin + 1 == count);
        float lo = 0, hi = 0;
        if (forward && screen &&
            screen_candidate_fast<true>(left, total_int - left, scale, fs, parent_lo, parent_hi, p, lo, hi) == kScreenValid)
          best_lower = max(best_lower, lo);
        if (backward && screen) {
          long2 right = true_present - (left - v);
          if (screen_candidate_fast<true>(total_int - right, right, scale, fs, parent_lo, parent_hi, p, lo, hi) == kScreenValid)
            best_lower = max(best_lower, lo);
        }
      }
      best_lower = simd_max(best_lower);
    }
  }
  bool node_cut_enabled = sp.node_cut != 0u;
  device atomic_uint* cell = node_cut_enabled ? node_cut + sp.cut_offset + node : node_cut;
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
  if (!overflow) {
    bool keep = (lane < surv_n) && (held_hi >= final_cutoff);
    uint final_survivors = simd_sum(uint(keep));
    if (final_survivors && screen) {
      keep = screen_delta_filter_warp(keep, held_left, total_int, fs, parent_lo, parent_hi, p,
                                      node_cut_enabled, cell, lane, held_hi, final_cutoff);
      final_survivors = simd_sum(uint(keep));
    }
    if (!final_survivors && final_cutoff > -INFINITY) {
      if (lane == 0) screen_store_losing(output, cand_gains, index, sp.inherit);
      return;
    }
    float3 node_stats = (sp.inherit & 1u) ?
        screen_inherited_parent<Scorer>(total_int, scale, inherited + node / 2, node & 1) :
        screen_parent_stats<Scorer>(total_int, scale, p, node_bounds);
    if (!final_survivors) {
      if (lane == 0) {
        Split result = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, node_stats.x, node_stats.x, node_stats.y, node_stats.z};
        result.parent_weight = node_stats.x;
        screen_store_split(output, cand_gains, index, result, sp.inherit);
      }
      return;
    }
    if (Scorer && final_survivors <= 15) {
      uint mask = uint(simd_vote::vote_t(simd_ballot(keep)));
      uint src = screen_select_nth_bit(mask, min(lane / 2, final_survivors - 1));
      uint entry = simd_shuffle(held_entry, ushort(src));
      long2 sum = screen_shuffle_long2(held_left, src);
      screen_paired_score<Dense>(output, cand_gains, index, entry, sum, total_int, scale, node_stats,
                                 count, feature, cuts, minima, p, final_survivors, lane, sp.inherit);
      return;
    }
    float w = node_stats.x;
    Split initial = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, node_stats.y, node_stats.z};
    initial.parent_weight = w;
    Split best = initial;
    uint order = 0xffffffffu;
    if (keep) {
      ScreenHeld held = {held_entry, kScreenValid, held_hi, held_left, total_int - held_left};
      screen_simd_score<Scorer, Dense>(best, order, held, initial, count, feature, scale,
                                       cuts, minima, p, sp.inherit);
    }
    float maximum = simd_max(best.gain);
    uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
    uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
    if (lane == winner) screen_store_split(output, cand_gains, index, best, sp.inherit);
    return;
  }
  if (Mode == kScreenSubtracted && derived) simdgroup_barrier(mem_flags::mem_device);
  float3 node_stats = (sp.inherit & 1u) ?
      screen_inherited_parent<Scorer>(total_int, scale, inherited + node / 2, node & 1) :
      screen_parent_stats<Scorer>(total_int, scale, p, node_bounds);
  float w = node_stats.x;
  Split initial = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, node_stats.y, node_stats.z};
  initial.parent_weight = w;
  Split best = initial;
  uint order = 0xffffffffu;
  uint fb_surv_total = 0;
  long2 fb_carry(0);
  ScreenDeltaNode dn = screen ? make_screen_delta_node(total_int, fs, parent_lo, parent_hi, p)
                              : ScreenDeltaNode{0, 0, 0, 0, 0};
  float fb_k_rej = screen ? screen_delta_reject_k(dn, final_cutoff) : 0.0f;
  float fb_best_lo = -INFINITY;
  for (uint base = 0; base < count; base += 32) {
    uint bin = base + lane;
    bool in_range = bin < count;
    long2 v(0);
    if (in_range) {
      ulong word = ulong(bin) * 4;
      v = (Mode == kScreenTerminal && derived) ?
          (screen_load_bin(parent_histogram, parent_offset + word) -
           screen_load_bin(histogram, built_offset + word)) :
          screen_load_bin(histogram, hist_offset + word);
    }
    long2 pfx = histogram_prefix(v, lane);
    long2 left = fb_carry + pfx;
    fb_carry = histogram_broadcast(left, 31);
    bool nonzero = (v.x != 0 || v.y != 0);
    bool forward = open && in_range && (nonzero || bin == 0);
    bool backward = open && !Dense && has_missing && in_range && (nonzero || bin + 1 == count);
    bool f_surv = false, b_surv = false;
    float f_hi = 0, b_hi = 0, lane_lo = -INFINITY;
    uint f_cls = kScreenInvalid, b_cls = kScreenInvalid;
    if (forward) {
      float lo = 0, hi = 0;
      f_cls = screen ? screen_candidate_delta<true>(left, total_int - left, total_int, scale, fs, dn,
                                                    parent_lo, parent_hi, p, lo, hi, fb_k_rej)
                     : kScreenUncertain;
      if (f_cls == kScreenValid) { f_hi = hi; lane_lo = lo; }
    }
    long2 b_right(0);
    if (backward) {
      float lo = 0, hi = 0;
      b_right = assumed_present - (left - v);
      b_cls = screen ? screen_candidate_delta<true>(total_int - b_right, b_right, total_int, scale, fs, dn,
                                                    parent_lo, parent_hi, p, lo, hi, fb_k_rej)
                     : kScreenUncertain;
      if (b_cls == kScreenValid) { b_hi = hi; lane_lo = max(lane_lo, lo); }
    }
    float cl = simd_max(lane_lo);
    if (cl > fb_best_lo) {
      fb_best_lo = cl;
      float sc = screen_safe_cutoff(cl);
      if (sc > final_cutoff) {
        final_cutoff = sc;
        if (screen) fb_k_rej = screen_delta_reject_k(dn, final_cutoff);
      }
    }
    f_surv = (f_cls == kScreenUncertain) || (f_cls == kScreenValid && f_hi >= final_cutoff);
    b_surv = (b_cls == kScreenUncertain) || (b_cls == kScreenValid && b_hi >= final_cutoff);
    fb_surv_total += simd_sum(uint(f_surv) + uint(b_surv));
    if (f_surv) {
      ScreenHeld held = {bin, kScreenValid, 0, left, total_int - left};
      screen_simd_score<Scorer, Dense>(best, order, held, initial, count, feature, scale,
                                       cuts, minima, p, sp.inherit);
    }
    if (b_surv) {
      ScreenHeld held = {bin | 0x100u, kScreenValid, 0, total_int - b_right, b_right};
      screen_simd_score<Scorer, Dense>(best, order, held, initial, count, feature, scale,
                                       cuts, minima, p, sp.inherit);
    }
  }
  if (node_cut_enabled && fb_best_lo > -INFINITY && lane == 0) {
    uint key = fp32_order_key(screen_safe_cutoff(fb_best_lo));
    uint cur = atomic_load_explicit(cell, memory_order_relaxed);
    if (key > cur) atomic_fetch_max_explicit(cell, key, memory_order_relaxed);
  }
  if (!fb_surv_total && final_cutoff > -INFINITY) {
    if (lane == 0) screen_store_losing(output, cand_gains, index, sp.inherit);
    return;
  }
  float maximum = simd_max(best.gain);
  uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
  uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
  if (lane == winner) screen_store_split(output, cand_gains, index, best, sp.inherit);
}

template <uint Scorer, uint Mode, bool Dense, bool PackCsr = false>
inline void evaluate_screened_pair_simd(
    device uint* histogram, device const float2* scales,
    device const float* cuts, device const uint* counts, device const float* minima,
    device const int* monotone, device const float2* bounds, device const uchar* allowed,
    device Split* output, device float* cand_gains, device const long2* node_sums, constant SplitParams& p,
    device const uint* parent_histogram, device const HistSubtract* subtraction,
    device atomic_uint* node_cut, device const Split* inherited,
    constant ScreenParams& sp, uint2 id, uint lane) {
  uint feature = id.x, pair_idx = id.y;
  if (feature >= p.cols || pair_idx >= p.nodes / 2u) return;
  uint count = counts[feature];
  HistSubtract task = subtraction[pair_idx];
  uint node_b = task.built, node_d = task.other;
  bool pair_slots = Mode == kScreenTerminal && (sp.inherit & kScreenPairSlots);
  ulong entries = ulong(p.cols) * (p.bins + 1u);
  ulong feat_off = ulong(feature) * (p.bins + 1u);
  ulong built_slot = pair_slots ? ulong(pair_idx) : ulong(node_b);
  ulong built_offset = (built_slot * entries + feat_off) * 4ul;
  ulong parent_offset = (ulong(task.parent) * entries + feat_off) * 4ul;
  ulong derived_offset = (ulong(node_d) * entries + feat_off) * 4ul;
  bool csr_missing = PackCsr || (!Dense && (sp.inherit & kScreenCsrMissing));

  long2 total_b = node_sums[node_b], total_d = node_sums[node_d];
  long2 pres_b(0), pres_d(0);
  bool has_miss_b = false, has_miss_d = false;
  uint rb_bin = 0u, rd_bin = 0u, nb = 0u, nd = 0u;
  long2 rb_v(0), rd_v(0);
  if (PackCsr) {
    ulong2 pb(0), pd(0);
    uint extent = Mode == kScreenSubtracted ? p.bins : count;
    for (uint base = 0; base < extent; base += 32) {
      uint bin = base + lane;
      ulong word = ulong(bin) * 4ul;
      long2 bv(0), dv(0);
      if (bin < extent) {
        bv = screen_load_bin(histogram, built_offset + word);
        dv = screen_load_bin(parent_histogram, parent_offset + word) - bv;
        if (Mode == kScreenSubtracted)
          *reinterpret_cast<device uint4*>(histogram + derived_offset + word) = as_type<uint4>(dv);
      }
      if (bin < count) {
        pb += as_type<ulong2>(bv);
        pd += as_type<ulong2>(dv);
      }
      bool kb = bin < count && (bin == 0 || bin + 1 == count || any(bv != long2(0)));
      bool kd = bin < count && (bin == 0 || bin + 1 == count || any(dv != long2(0)));
      uint mb = uint(simd_vote::vote_t(simd_ballot(kb)));
      uint md = uint(simd_vote::vote_t(simd_ballot(kd)));
      if (mb) {
        uint add = popcount(mb);
        if (nb + add <= 32u) {
          bool take = lane >= nb && lane < nb + add;
          uint src = take ? screen_select_nth_bit(mb, lane - nb) : 0u;
          uint sb = simd_shuffle(bin, ushort(src));
          long2 sv = screen_shuffle_long2(bv, src);
          if (take) { rb_bin = sb; rb_v = sv; }
        }
        nb += add;
      }
      if (md) {
        uint add = popcount(md);
        if (nd + add <= 32u) {
          bool take = lane >= nd && lane < nd + add;
          uint src = take ? screen_select_nth_bit(md, lane - nd) : 0u;
          uint sb = simd_shuffle(bin, ushort(src));
          long2 sv = screen_shuffle_long2(dv, src);
          if (take) { rd_bin = sb; rd_v = sv; }
        }
        nd += add;
      }
    }
    pres_b = as_type<long2>(histogram_simd_total<false>(pb));
    pres_d = as_type<long2>(histogram_simd_total<false>(pd));
    long2 miss_b = total_b - pres_b, miss_d = total_d - pres_d;
    if (Mode != kScreenTerminal && !lane) {
      ulong mword = ulong(p.bins) * 4ul;
      *reinterpret_cast<device long2*>(histogram + built_offset + mword) = miss_b;
      *reinterpret_cast<device long2*>(histogram + derived_offset + mword) = miss_d;
    }
    has_miss_b = miss_b.x != 0 || miss_b.y != 0;
    has_miss_d = miss_d.x != 0 || miss_d.y != 0;
    if (Mode == kScreenSubtracted && nd > 32u) simdgroup_barrier(mem_flags::mem_device);
  } else if (!Dense) {
    ulong mword = ulong(p.bins) * 4ul;
    if (csr_missing) {
      ulong2 pb(0);
      for (uint bin = lane; bin < count; bin += 32)
        pb += as_type<ulong2>(screen_load_bin(histogram, built_offset + ulong(bin) * 4ul));
      long2 miss_b = total_b - as_type<long2>(histogram_simd_total<false>(pb));
      long2 miss_d = screen_load_bin(parent_histogram, parent_offset + mword) - miss_b;
      if (Mode != kScreenTerminal && !lane) {
        *reinterpret_cast<device long2*>(histogram + built_offset + mword) = miss_b;
        *reinterpret_cast<device long2*>(histogram + derived_offset + mword) = miss_d;
      }
      pres_b = total_b - miss_b;
      pres_d = total_d - miss_d;
      has_miss_b = miss_b.x != 0 || miss_b.y != 0;
      has_miss_d = miss_d.x != 0 || miss_d.y != 0;
    } else {
      long2 miss_b = screen_load_bin(histogram, built_offset + mword);
      long2 miss_d = screen_load_bin(parent_histogram, parent_offset + mword) - miss_b;
      if (Mode == kScreenSubtracted && !lane)
        *reinterpret_cast<device uint4*>(histogram + derived_offset + mword) = as_type<uint4>(miss_d);
      pres_b = total_b - miss_b;
      pres_d = total_d - miss_d;
      has_miss_b = miss_b.x != 0 || miss_b.y != 0;
      has_miss_d = miss_d.x != 0 || miss_d.y != 0;
    }
  } else if (Mode == kScreenSubtracted && !lane) {
    *reinterpret_cast<device uint4*>(histogram + derived_offset + ulong(p.bins) * 4ul) = uint4(0);
  }

  float2 scale = scales[p.group];
  ScreenFastScale fs = make_screen_fast_scale(scale, p);
  bool open_b = allowed[ulong(node_b) * p.cols + feature] != 0;
  bool open_d = allowed[ulong(node_d) * p.cols + feature] != 0;
  if (csr_missing && fs.valid) {
    auto cert = reinterpret_cast<device const GradCert*>(scales + p.padding0);
    if (!(cert[p.group].or_h_hi & 0x80000000u)) {
      if (ulong(pres_b.y) < fs.minimum_h) open_b = false;
      if (ulong(pres_d.y) < fs.minimum_h) open_d = false;
    }
  }
  float2 bounds_b = bounds[node_b], bounds_d = bounds[node_d];
  bool common_elig = !(as_type<uint>(p.reg_alpha) & 0x7fffffffu) &&
                     !(as_type<uint>(p.max_delta_step) & 0x7fffffffu) &&
                     isfinite(p.reg_lambda) && monotone[feature] == 0;
  float plo_b = 0, phi_b = 0, plo_d = 0, phi_d = 0;
  bool screen_b = open_b && common_elig &&
                  as_type<uint>(bounds_b.x) == 0xff800000u && as_type<uint>(bounds_b.y) == 0x7f800000u &&
                  screen_parent_gain<true>(total_b, scale, p, plo_b, phi_b);
  bool screen_d = open_d && common_elig &&
                  as_type<uint>(bounds_d.x) == 0xff800000u && as_type<uint>(bounds_d.y) == 0x7f800000u &&
                  screen_parent_gain<true>(total_d, scale, p, plo_d, phi_d);

  uint obs_b = 0u, obs_d = 0u;
  float cut_b = -INFINITY, cut_d = -INFINITY;
  if (sp.node_cut) {
    if (lane == 0) {
      obs_b = atomic_load_explicit(node_cut + sp.cut_offset + node_b, memory_order_relaxed);
      obs_d = atomic_load_explicit(node_cut + sp.cut_offset + node_d, memory_order_relaxed);
    }
    obs_b = simd_broadcast(obs_b, 0);
    obs_d = simd_broadcast(obs_d, 0);
    if (obs_b) cut_b = screen_safe_cutoff(screen_decode_key(obs_b));
    if (obs_d) cut_d = screen_safe_cutoff(screen_decode_key(obs_d));
  }
  float init_cut_b = cut_b, init_cut_d = cut_d;
  float t_safe_b = screen_b ? screen_reject_threshold(plo_b, cut_b) : 0.0f;
  float t_safe_d = screen_d ? screen_reject_threshold(plo_d, cut_d) : 0.0f;

  uint he_b = 0, he_d = 0, sn_b = 0, sn_d = 0;
  float hh_b = -INFINITY, hh_d = -INFINITY, bl_b = -INFINITY, bl_d = -INFINITY;
  long2 hl_b(0), hl_d(0), cy_b(0), cy_d(0);
  bool ov_b = false, ov_d = false;

  if (PackCsr) {
    if (open_b) {
      bool cached_b = nb <= 32u;
      uint lim_b = cached_b ? nb : count;
      for (uint base = 0; base < lim_b; base += 32) {
        uint bin = cached_b ? rb_bin : (base + lane);
        bool in = (base + lane) < lim_b;
        long2 v = cached_b ? (in ? rb_v : long2(0)) : (in ? screen_load_bin(histogram, built_offset + ulong(bin) * 4ul) : long2(0));
        uint nz = uint(simd_vote::vote_t(simd_ballot(v.x != 0 || v.y != 0)));
        if (!nz && base > 0 && (!has_miss_b || base + 32 < lim_b)) continue;
        screen_simd_eval_fast_chunk<false>(
            bin, v, in, count, screen_b, has_miss_b, total_b, pres_b, scale, fs, plo_b, phi_b, p, lane,
            cy_b, bl_b, cut_b, t_safe_b, he_b, hh_b, hl_b, sn_b, ov_b);
      }
    }
    if (open_d) {
      bool cached_d = nd <= 32u;
      uint lim_d = cached_d ? nd : count;
      for (uint base = 0; base < lim_d; base += 32) {
        uint bin = cached_d ? rd_bin : (base + lane);
        bool in = (base + lane) < lim_d;
        long2 v(0);
        if (cached_d) {
          v = in ? rd_v : long2(0);
        } else if (in) {
          ulong word = ulong(bin) * 4ul;
          v = Mode == kScreenTerminal ?
              (screen_load_bin(parent_histogram, parent_offset + word) -
               screen_load_bin(histogram, built_offset + word)) :
              screen_load_bin(histogram, derived_offset + word);
        }
        uint nz = uint(simd_vote::vote_t(simd_ballot(v.x != 0 || v.y != 0)));
        if (!nz && base > 0 && (!has_miss_d || base + 32 < lim_d)) continue;
        screen_simd_eval_fast_chunk<false>(
            bin, v, in, count, screen_d, has_miss_d, total_d, pres_d, scale, fs, plo_d, phi_d, p, lane,
            cy_d, bl_d, cut_d, t_safe_d, he_d, hh_d, hl_d, sn_d, ov_d);
      }
    }
  } else {
    // Single DRAM pass over built + parent histograms for both siblings!
    bool materialize = Mode == kScreenSubtracted;
    uint loop_limit = materialize && !Dense ? max(count, p.bins) : count;
    if (!open_b && !open_d && !materialize) loop_limit = 0;
    for (uint base = 0; base < loop_limit; base += 32) {
      uint bin = base + lane;
      bool in = bin < count;
      ulong word = ulong(bin) * 4ul;
      long2 bv(0), dv(0);
      if (bin < loop_limit) {
        bv = screen_load_bin(histogram, built_offset + word);
        if (materialize || (open_d && in)) {
          dv = screen_load_bin(parent_histogram, parent_offset + word) - bv;
          if (materialize)
            *reinterpret_cast<device uint4*>(histogram + derived_offset + word) = as_type<uint4>(dv);
        }
      }
      if (base >= count) continue;
      if (open_b) {
        uint nz = uint(simd_vote::vote_t(simd_ballot(bv.x != 0 || bv.y != 0)));
        if (nz || base == 0 || (!Dense && has_miss_b && base + 32 >= count)) {
          screen_simd_eval_fast_chunk<Dense>(
              bin, in ? bv : long2(0), in, count, screen_b, has_miss_b, total_b, pres_b, scale, fs, plo_b, phi_b, p, lane,
              cy_b, bl_b, cut_b, t_safe_b, he_b, hh_b, hl_b, sn_b, ov_b);
        }
      }
      if (open_d) {
        uint nz = uint(simd_vote::vote_t(simd_ballot(dv.x != 0 || dv.y != 0)));
        if (nz || base == 0 || (!Dense && has_miss_d && base + 32 >= count)) {
          screen_simd_eval_fast_chunk<Dense>(
              bin, in ? dv : long2(0), in, count, screen_d, has_miss_d, total_d, pres_d, scale, fs, plo_d, phi_d, p, lane,
              cy_d, bl_d, cut_d, t_safe_d, he_d, hh_d, hl_d, sn_d, ov_d);
        }
      }
    }
  }

  screen_simd_finalize_sibling<Scorer, Mode, Dense>(
      histogram, parent_histogram, cuts, minima, output, cand_gains, node_cut, inherited, p, sp,
      node_b, feature, count, false, open_b, screen_b, has_miss_b,
      built_offset, parent_offset, built_offset,
      total_b, pres_b, cy_b, scale, fs, bounds_b, plo_b, phi_b,
      init_cut_b, obs_b, bl_b, cut_b, he_b, hh_b, hl_b, sn_b, ov_b, lane);
  screen_simd_finalize_sibling<Scorer, Mode, Dense>(
      histogram, parent_histogram, cuts, minima, output, cand_gains, node_cut, inherited, p, sp,
      node_d, feature, count, true, open_d, screen_d, has_miss_d,
      derived_offset, parent_offset, built_offset,
      total_d, pres_d, cy_d, scale, fs, bounds_d, plo_d, phi_d,
      init_cut_d, obs_d, bl_d, cut_d, he_d, hh_d, hl_d, sn_d, ov_d, lane);
}

#define SCREEN_PAIRED_KERNEL(name, scorer, mode, dense, pack_csr) \
  kernel void name(SCREEN_SPLIT_ARGUMENTS) { \
    if (tid >= 32) return; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    evaluate_screened_pair_simd<scorer, mode, dense, pack_csr>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, parent_histogram, subtraction, node_cut, inherited, sp, pair_id, tid); \
  }
SCREEN_PAIRED_KERNEL(evaluate_splits_screened_paired_subtracted_gain_stats_native, 1, kScreenSubtracted, true, false)
SCREEN_PAIRED_KERNEL(evaluate_splits_screened_paired_subtracted_gain_stats_score_native, 2, kScreenSubtracted, true, false)
SCREEN_PAIRED_KERNEL(evaluate_splits_screened_paired_terminal_gain_stats_native, 1, kScreenTerminal, true, false)
SCREEN_PAIRED_KERNEL(evaluate_splits_screened_paired_terminal_gain_stats_score_native, 2, kScreenTerminal, true, false)
SCREEN_PAIRED_KERNEL(evaluate_splits_screened_paired_subtracted_gain_stats_missing_native, 1, kScreenSubtracted, false, false)
SCREEN_PAIRED_KERNEL(evaluate_splits_screened_paired_subtracted_gain_stats_score_missing_native, 2, kScreenSubtracted, false, false)
SCREEN_PAIRED_KERNEL(evaluate_splits_screened_paired_terminal_gain_stats_missing_native, 1, kScreenTerminal, false, false)
SCREEN_PAIRED_KERNEL(evaluate_splits_screened_paired_terminal_gain_stats_score_missing_native, 2, kScreenTerminal, false, false)
SCREEN_PAIRED_KERNEL(evaluate_splits_screened_paired_subtracted_csr, 2, kScreenSubtracted, false, true)
SCREEN_PAIRED_KERNEL(evaluate_splits_screened_paired_terminal_csr, 2, kScreenTerminal, false, true)
#undef SCREEN_PAIRED_KERNEL

#define SCREEN_SHALLOW_STORAGE \
  threadgroup float wlo[4], whi[4]; \
  threadgroup long2 isums[4]; \
  threadgroup ushort surv_entry[16]; \
  threadgroup long2 surv_left[16]; \
  threadgroup uint bkey[2]; \
  threadgroup atomic_uint surv_count

#define SCREEN_SHALLOW_SPLIT_KERNEL(name, scorer, mode, dense) \
  kernel void name(SCREEN_SPLIT_ARGUMENTS) { \
    SCREEN_SHALLOW_STORAGE; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    evaluate_screened_feature_shallow128_v8<scorer, mode, dense>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, parent_histogram, subtraction, node_cut, inherited, sp, pair_id, tid, \
        wlo, whi, isums, surv_entry, surv_left, bkey, &surv_count); \
  }

#define SCREEN_SHALLOW_ROOT_KERNEL(name, scorer, dense) \
  kernel void name(SCREEN_ROOT_ARGUMENTS) { \
    SCREEN_SHALLOW_STORAGE; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    evaluate_screened_feature_shallow128_v8<scorer, kScreenRoot, dense, false>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, histogram, nullptr, nullptr, nullptr, sp, pair_id, tid, \
        wlo, whi, isums, surv_entry, surv_left, bkey, &surv_count); \
  }

#define SCREEN_SHALLOW_ROOT_CUT_KERNEL(name, scorer, dense) \
  kernel void name(SCREEN_ROOT_CUT_ARGUMENTS) { \
    SCREEN_SHALLOW_STORAGE; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    evaluate_screened_feature_shallow128_v8<scorer, kScreenRoot, dense, true>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, histogram, nullptr, node_cut, nullptr, sp, pair_id, tid, \
        wlo, whi, isums, surv_entry, surv_left, bkey, &surv_count); \
  }

SCREEN_SHALLOW_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_native_shallow128, 1, true)
SCREEN_SHALLOW_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score_native_shallow128, 2, true)
SCREEN_SHALLOW_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_missing_native_shallow128, 1, false)
SCREEN_SHALLOW_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score_missing_native_shallow128, 2, false)
SCREEN_SHALLOW_ROOT_CUT_KERNEL(evaluate_splits_screened_root_cut_gain_stats_native_shallow128, 1, true)
SCREEN_SHALLOW_ROOT_CUT_KERNEL(evaluate_splits_screened_root_cut_gain_stats_score_native_shallow128, 2, true)
SCREEN_SHALLOW_ROOT_CUT_KERNEL(evaluate_splits_screened_root_cut_gain_stats_missing_native_shallow128, 1, false)
SCREEN_SHALLOW_ROOT_CUT_KERNEL(evaluate_splits_screened_root_cut_gain_stats_score_missing_native_shallow128, 2, false)
SCREEN_SHALLOW_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_native_shallow128, 1, kScreenSubtracted, true)
SCREEN_SHALLOW_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_native_shallow128, 2, kScreenSubtracted, true)
SCREEN_SHALLOW_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_missing_native_shallow128, 1, kScreenSubtracted, false)
SCREEN_SHALLOW_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_missing_native_shallow128, 2, kScreenSubtracted, false)
SCREEN_SHALLOW_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_native_shallow128, 1, kScreenTerminal, true)
SCREEN_SHALLOW_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_native_shallow128, 2, kScreenTerminal, true)
SCREEN_SHALLOW_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_missing_native_shallow128, 1, kScreenTerminal, false)
SCREEN_SHALLOW_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_missing_native_shallow128, 2, kScreenTerminal, false)
#undef SCREEN_SHALLOW_ROOT_CUT_KERNEL
#undef SCREEN_SHALLOW_ROOT_KERNEL
#undef SCREEN_SHALLOW_SPLIT_KERNEL
#undef SCREEN_SHALLOW_STORAGE

// Rare (<1.5%) out-of-line winning-warp exact int64 prefix reconstruct + paired
// B64 scorer for >32-bin CSR masked columns.
template <uint Mode>
__attribute__((noinline))
static void screen_csr_masked_win_score(
    device const uint4* hist_p, device const uint4* par_p, device const uint4* built_p,
    device const float* cuts, device const float* minima,
    device Split* output, device float* cand_gains, device const Split* inherited,
    constant SplitParams& p, uint inherit,
    uint node, uint feature, uint count, ulong index,
    bool derived, bool has_missing, uint nz_read, uint w_read, uint w_par, uint w_blt,
    long2 total_int, long2 assumed_present, float2 scale, float2 node_bounds,
    uint s_entry, uint final_survivors, uint lane) {
  uint target_bin = s_entry & 0xffu;
  bool target_rev = (s_entry & 0x100u) != 0u;
  uint max_bin = simd_max(lane < final_survivors ? target_bin : 0u);
  long2 s_left(0), rcarry(0);
  uint bit = 1u << lane;
  uint rc = nz_read;
  while (rc) {
    uint c = ctz(rc);
    rc &= rc - 1u;
    if (c * 32u > max_bin) break;
    uint bin = c * 32u + lane;
    uint m_read = simd_broadcast(w_read, ushort(c));
    uint m_par = derived ? simd_broadcast(w_par, ushort(c)) : 0u;
    uint m_blt = derived ? simd_broadcast(w_blt, ushort(c)) : 0u;
    long2 v(0);
    if ((m_read & bit) && bin < count) {
      if (Mode == kScreenSubtracted) {
        v = as_type<long2>(hist_p[bin]);
      } else if (derived) {
        long2 pv = (m_par & bit) ? as_type<long2>(par_p[bin]) : long2(0);
        long2 bv = (m_blt & bit) ? as_type<long2>(built_p[bin]) : long2(0);
        v = pv - bv;
      } else {
        v = as_type<long2>(hist_p[bin]);
      }
    }
    long2 pfx = histogram_prefix(v, lane);
    long2 left = rcarry + pfx;
    rcarry = histogram_broadcast(left, 31u);
    uint src = target_bin & 31u;
    long2 picked = screen_shuffle_long2(left, src);
    long2 picked_v = has_missing ? screen_shuffle_long2(v, src) : long2(0);
    if (lane < final_survivors && (target_bin >> 5) == c)
      s_left = target_rev ? (total_int - (assumed_present - (picked - picked_v))) : picked;
  }
  float3 node_stats = (inherit & 1u) ?
      screen_inherited_parent<2>(total_int, scale, inherited + node / 2u, node & 1u) :
      screen_parent_stats<2>(total_int, scale, p, node_bounds);
  screen_paired_score_multi<false>(output, cand_gains, index, s_entry & 0x1ffu, s_left,
                                   total_int, scale, node_stats, count, feature, cuts,
                                   minima, p, final_survivors, lane, inherit);
}

// Ultra-rare (<0.01%) out-of-line exact int64 fallback for CSR masked SIMD.
template <uint Mode>
__attribute__((noinline))
static void screen_csr_masked_exact_fallback(
    device uint4* hist_p, device const uint4* par_p, device const uint4* built_p,
    device uint* cur_bin_mask, ulong cur_mask_off,
    device const float* cuts, device const float* minima,
    device Split* output, device float* cand_gains, device const Split* inherited,
    constant SplitParams& p, uint inherit,
    uint node, uint feature, uint count, ulong index,
    bool derived, bool do_mat, bool has_missing,
    uint nz_read, uint nz_touch, uint w_read, uint w_par, uint w_blt, uint w_touch,
    long2 total_int, long2 assumed_present, float2 scale, float2 node_bounds, uint lane) {
  float3 node_stats = (inherit & 1u) ?
      screen_inherited_parent<2>(total_int, scale, inherited + node / 2u, node & 1u) :
      screen_parent_stats<2>(total_int, scale, p, node_bounds);
  float w = node_stats.x;
  Split initial = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, node_stats.y, node_stats.z};
  initial.parent_weight = w;
  Split best = initial;
  uint order = 0xffffffffu;
  long2 fb_carry(0);
  uint bit = 1u << lane;
  uint new_mask_lane = 0u;
  uint ac = do_mat ? nz_touch : nz_read;
  while (ac) {
    uint c = ctz(ac);
    ac &= ac - 1u;
    uint bin = c * 32u + lane;
    bool in_range = bin < count;
    uint m_read = simd_broadcast(w_read, ushort(c));
    uint m_par = derived ? simd_broadcast(w_par, ushort(c)) : 0u;
    uint m_blt = derived ? simd_broadcast(w_blt, ushort(c)) : 0u;
    long2 v(0);
    if ((m_read & bit) && bin < p.bins) {
      if (derived) {
        if (!do_mat && Mode == kScreenSubtracted) {
          v = as_type<long2>(hist_p[bin]);
        } else {
          long2 pv = (m_par & bit) ? as_type<long2>(par_p[bin]) : long2(0);
          long2 bv = (m_blt & bit) ? as_type<long2>(built_p[bin]) : long2(0);
          v = pv - bv;
        }
      } else {
        v = as_type<long2>(hist_p[bin]);
      }
    }
    if (do_mat) {
      uint m_touch = simd_broadcast(w_touch, ushort(c));
      if ((m_touch & bit) && bin < p.bins) hist_p[bin] = as_type<uint4>(v);
      bool nz_m = in_range && (v.x != 0 || v.y != 0);
      uint nz_bits = uint(simd_vote::vote_t(simd_ballot(nz_m)));
      if (lane == c) new_mask_lane = nz_bits;
      if (!m_read) continue;
    }
    if (!in_range) v = long2(0);
    long2 pfx = histogram_prefix(v, lane);
    long2 left = fb_carry + pfx;
    fb_carry = histogram_broadcast(left, 31u);
    bool nonzero = (v.x != 0 || v.y != 0);
    bool f_act = in_range && (nonzero || bin == 0u);
    bool b_act = has_missing && in_range && (nonzero || bin + 1u == count);
    for (uint dir = 0u; dir < 2u; ++dir) {
      bool active = dir ? b_act : f_act;
      if (active) {
        long2 lsum = dir ? (total_int - (assumed_present - (left - v))) : left;
        ScreenHeld held = {dir ? (bin | 0x100u) : bin, kScreenValid, 0.0f, lsum, total_int - lsum};
        screen_simd_score<2, false>(best, order, held, initial, count, feature, scale,
                                    cuts, minima, p, inherit);
      }
    }
  }
  if (do_mat && lane < 8u) cur_bin_mask[cur_mask_off + lane] = new_mask_lane;
  float maximum = simd_max(best.gain);
  uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
  uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
  if (lane == winner) screen_store_split(output, cand_gains, index, best, inherit);
}

// Phase-5 Idea-B sparse-masked CSR split kernel (zero-overhead 128 B
// histogram_csr_rows_masked + L1-hot built_p pre-sum + par_p[p.bins] single-pass
// over par_p[0..255], ZERO mem_device barrier, ZERO rbin/rv cache bloat, and
// out-of-line noinline B64 tails for full M4 Max SIMD occupancy!).
template <uint Mode>
inline void evaluate_screened_csr_masked_simd(
    device uint* histogram, device const float2* scales,
    device const float* cuts, device const uint* counts, device const float* minima,
    device const int* monotone, device const float2* bounds, device const uchar* allowed,
    device Split* output, device float* cand_gains, device const long2* node_sums, constant SplitParams& p,
    device const uint* parent_histogram, device const HistSubtract* subtraction,
    device atomic_uint* node_cut, device const Split* inherited,
    device uint* cur_bin_mask, device const uint* parent_bin_mask,
    constant ScreenParams& sp, uint2 id, uint lane) {
  if (id.x >= p.cols || id.y >= p.nodes) return;
  uint feature = id.x, node = id.y, count = counts[feature];
  ulong index = ulong(node) * p.cols + feature;
  bool pair_slots = Mode == kScreenTerminal && (sp.inherit & kScreenPairSlots);
  ulong slot = pair_slots ? ulong(node / 2u) * p.cols + feature : index;
  ulong stride = ulong(p.bins) + 1ul;
  device uint4* hist_p = reinterpret_cast<device uint4*>(histogram) + slot * stride;
  HistSubtract task = subtraction[node / 2u];
  bool derived = node == task.other;
  ulong entries = ulong(p.cols) * stride;
  ulong feat_off = ulong(feature) * stride;
  device const uint4* par_p = reinterpret_cast<device const uint4*>(parent_histogram) +
                              ulong(task.parent) * entries + feat_off;
  device const uint4* built_p = pair_slots ? hist_p :
      (reinterpret_cast<device const uint4*>(histogram) + ulong(task.built) * entries + feat_off);

  ulong cur_mask_off = slot * 8ul;
  ulong par_mask_off = (ulong(task.parent) * p.cols + feature) * 8ul;
  ulong blt_mask_off = (pair_slots ? ulong(node / 2u) * p.cols + feature : ulong(task.built) * p.cols + feature) * 8ul;
  uint w_old = lane < 8u ? cur_bin_mask[cur_mask_off + lane] : 0u;
  uint w_par = (derived && lane < 8u) ? parent_bin_mask[par_mask_off + lane] : 0u;
  uint w_blt = (derived && lane < 8u) ? cur_bin_mask[blt_mask_off + lane] : w_old;
  uint w_read = derived ? (w_par | w_blt) : w_blt;
  bool materialize = (Mode == kScreenSubtracted) && derived;
  uint w_touch = materialize ? (w_read | w_old) : w_read;

  long2 total_int = node_sums[node];
  uint max_chunks = min(8u, (max(count, materialize ? p.bins : count) + 31u) >> 5);
  uint chunk_mask = (1u << max_chunks) - 1u;
  uint nz_read = uint(simd_vote::vote_t(simd_ballot(w_read != 0u))) & chunk_mask;
  if (!nz_read) {
    if (Mode == kScreenSubtracted) {
      if (derived) {
        uint nz_old = uint(simd_vote::vote_t(simd_ballot(w_old != 0u))) & chunk_mask;
        if (nz_old) {
          if (lane < 8u && w_old) cur_bin_mask[cur_mask_off + lane] = 0u;
          uint bit = 1u << lane;
          while (nz_old) {
            uint c = ctz(nz_old);
            nz_old &= nz_old - 1u;
            uint m = simd_broadcast(w_old, ushort(c));
            uint bin = c * 32u + lane;
            if ((m & bit) && bin < p.bins) hist_p[bin] = uint4(0);
          }
        }
      }
      if (!lane) hist_p[p.bins] = uint4(0);
    }
    if (sp.node_cut) {
      uint key = 0u;
      if (!lane) key = atomic_load_explicit(node_cut + sp.cut_offset + node, memory_order_relaxed);
      if (simd_broadcast(key, 0) != 0u) {
        if (!lane) screen_store_losing(output, cand_gains, index, sp.inherit);
        return;
      }
    }
    if (!lane)
      screen_store_default_split<2, Mode>(output, cand_gains, index, total_int, scales[p.group],
                                          bounds[node], inherited, node, p, sp.inherit);
    return;
  }

  uint nz_blt = uint(simd_vote::vote_t(simd_ballot(w_blt != 0u))) & chunk_mask;
  uint bit = 1u << lane;
  long2 built_present(0);
  if (nz_blt) {
    ulong2 bpart(0);
    uint bc = nz_blt;
    while (bc) {
      uint c = ctz(bc);
      bc &= bc - 1u;
      uint m_blt = simd_broadcast(w_blt, ushort(c));
      uint bin = c * 32u + lane;
      if ((m_blt & bit) && bin < count) bpart += as_type<ulong2>(built_p[bin]);
    }
    built_present = as_type<long2>(histogram_simd_total<false>(bpart));
  }
  long2 assumed_present;
  if (derived) {
    long2 par_present;
    if (sp.cut_offset == 1u) {
      long2 par_total = node_sums[task.built] + node_sums[task.other];
      par_present = par_total - as_type<long2>(par_p[p.bins]);
    } else {
      par_present = as_type<long2>(par_p[p.bins]);
    }
    assumed_present = par_present - built_present;
  } else {
    assumed_present = built_present;
  }
  if (Mode == kScreenSubtracted && !lane) hist_p[p.bins] = as_type<uint4>(assumed_present);
  long2 miss = total_int - assumed_present;
  bool has_missing = miss.x != 0 || miss.y != 0;

  uint nz_touch = materialize ? (uint(simd_vote::vote_t(simd_ballot(w_touch != 0u))) & chunk_mask) : nz_read;

  float2 scale = scales[p.group];
  ScreenFastScale fs = make_screen_fast_scale(scale, p);
  bool open = allowed[index] != 0;
  if (fs.valid && (assumed_present.y <= 0 || ulong(assumed_present.y) < fs.minimum_h)) {
    auto cert = reinterpret_cast<device const GradCert*>(scales + p.padding0);
    if (!(cert[p.group].or_h_hi & 0x80000000u)) open = false;
  }
  float2 node_bounds = bounds[node];
  bool node_cut_enabled = sp.node_cut != 0u;
  device atomic_uint* cell = node_cut_enabled ? node_cut + sp.cut_offset + node : node_cut;
  uint obs_key = 0u;
  float cutoff = -INFINITY;
  if (node_cut_enabled) {
    if (lane == 0u) obs_key = atomic_load_explicit(cell, memory_order_relaxed);
    obs_key = simd_broadcast(obs_key, 0);
    if (obs_key) cutoff = screen_safe_cutoff(screen_decode_key(obs_key));
  }
  if (!open) {
    if (materialize) {
      uint new_mask_lane = 0u;
      uint tc = nz_touch;
      while (tc) {
        uint c = ctz(tc);
        tc &= tc - 1u;
        uint bin = c * 32u + lane;
        uint m_touch = simd_broadcast(w_touch, ushort(c));
        uint m_read = simd_broadcast(w_read, ushort(c));
        uint m_par = simd_broadcast(w_par, ushort(c));
        uint m_blt = simd_broadcast(w_blt, ushort(c));
        long2 v(0);
        if ((m_read & bit) && bin < p.bins) {
          long2 pv = (m_par & bit) ? as_type<long2>(par_p[bin]) : long2(0);
          long2 bv = (m_blt & bit) ? as_type<long2>(built_p[bin]) : long2(0);
          v = pv - bv;
        }
        if ((m_touch & bit) && bin < p.bins) hist_p[bin] = as_type<uint4>(v);
        bool nz = bin < count && (v.x != 0 || v.y != 0);
        uint nz_bits = uint(simd_vote::vote_t(simd_ballot(nz)));
        if (lane == c) new_mask_lane = nz_bits;
      }
      if (lane < 8u) cur_bin_mask[cur_mask_off + lane] = new_mask_lane;
    }
    if (cutoff > -INFINITY) {
      if (lane == 0u) screen_store_losing(output, cand_gains, index, sp.inherit);
      return;
    }
    if (lane == 0u)
      screen_store_default_split<2, Mode>(output, cand_gains, index, total_int, scale,
                                          node_bounds, inherited, node, p, sp.inherit);
    return;
  }

  bool screen_elig = !(as_type<uint>(p.reg_alpha) & 0x7fffffffu) &&
                     !(as_type<uint>(p.max_delta_step) & 0x7fffffffu) && isfinite(p.reg_lambda) &&
                     monotone[feature] == 0 && as_type<uint>(node_bounds.x) == 0xff800000u &&
                     as_type<uint>(node_bounds.y) == 0x7f800000u;

  bool already_materialized = false;
  ScreenDeltaNode dn;
  float tot_g = 0.0f, tot_h = 0.0f;
  if (screen_elig && count <= 256u && assumed_present.y >= 0 && miss.y >= 0 &&
      screen_prepare_fp32_delta(total_int, fs, p, dn, tot_g, tot_h)) {
    float mcw = fabs(p.min_child_weight);
    float lam = p.reg_lambda;
    float max_abs_g = screen_fp32_nowrap_limit(fs.inv_g);
    float max_h = screen_fp32_nowrap_limit(fs.inv_h);
    float pres_g = screen_native_sgn(assumed_present.x, fs.inv_g);
    float pres_h = screen_native_pos(assumed_present.y, fs.inv_h);
    float miss_h = screen_native_pos(miss.y, fs.inv_h);
    float abs_pres_g = fabs(pres_g);
    if ((mcw + lam >= 0x1p-24f) && (mcw <= 0x1p26f) && (lam <= 0x1p26f) &&
        (pres_h <= max_h) && (miss_h <= max_h) && (abs_pres_g <= max_abs_g)) {
      float err_hr_f = fma(tot_h, 0x1p-17f, kScreenFloor);
      float err_hl_b = fma(pres_h, 0x1p-17f, kScreenFloor);
      float err_b_base = fma(abs_pres_g, 0x1p-20f, 0x1p-40f);
      float k_rej = screen_fp32_delta_k(dn, cutoff);
      float2 fcarry(0.0f);
      float sum_abs_g = 0.0f;
      uint held_entry = 0u, surv_n = 0u;
      float held_hi = -INFINITY, best_lower = -INFINITY;
      bool overflow = false;
      bool neg_h_seen = false;
      uint new_mask_lane = 0u;
      uint ac = nz_touch;
      while (ac) {
        uint c = ctz(ac);
        ac &= ac - 1u;
        uint bin = c * 32u + lane;
        bool in = bin < count;
        uint m_read = simd_broadcast(w_read, ushort(c));
        uint m_par = derived ? simd_broadcast(w_par, ushort(c)) : 0u;
        uint m_blt = derived ? simd_broadcast(w_blt, ushort(c)) : 0u;
        long2 v(0);
        if ((m_read & bit) && bin < p.bins) {
          if (derived) {
            long2 pv = (m_par & bit) ? as_type<long2>(par_p[bin]) : long2(0);
            long2 bv = (m_blt & bit) ? as_type<long2>(built_p[bin]) : long2(0);
            v = pv - bv;
          } else {
            v = as_type<long2>(hist_p[bin]);
          }
        }
        if (materialize) {
          uint m_touch = simd_broadcast(w_touch, ushort(c));
          if ((m_touch & bit) && bin < p.bins) hist_p[bin] = as_type<uint4>(v);
          bool nz_m = in && (v.x != 0 || v.y != 0);
          uint nz_bits = uint(simd_vote::vote_t(simd_ballot(nz_m)));
          if (lane == c) new_mask_lane = nz_bits;
          if (!m_read) continue;
        }
        bool nonzero = in && (v.x != 0 || v.y != 0);
        uint nz = uint(simd_vote::vote_t(simd_ballot(nonzero)));
        if (!nz && bin > 31u && (!has_missing || c * 32u + 32u < count)) continue;
        neg_h_seen = neg_h_seen || (in && v.y < 0);
        float2 fv = in ? float2(screen_native_sgn(v.x, fs.inv_g), screen_native_pos(v.y, fs.inv_h)) : float2(0.0f);
        float2 fpfx = simd_prefix_inclusive_sum(fv);
        float2 fleft = fcarry + fpfx;
        float2 fexcl = has_missing ? ((lane == 0u) ? fcarry : simd_shuffle_up(fleft, 1)) : float2(0.0f);
        fcarry = simd_broadcast(fleft, 31u);
        sum_abs_g += simd_sum(fabs(fv.x));
        float err_g_f = fma(sum_abs_g, 0x1p-17f, 0x1p-40f);
        float err_g_b = fma(sum_abs_g, 0x1p-17f, err_b_base);
        bool forward = in && (nonzero || bin == 0u);
        bool backward = has_missing && pres_h > 0.0f && in && (nonzero || bin + 1u == count);
        bool f_may = forward && screen_fp32_delta_may_beat(
            fleft.x, fleft.y, tot_h - fleft.y, tot_g, dn, err_g_f,
            fma(fleft.y, 0x1p-17f, kScreenFloor), err_hr_f, mcw, lam, k_rej, true, false);
        float b_rh = has_missing ? (miss_h + fexcl.y) : 0.0f;
        bool b_may = backward && screen_fp32_delta_may_beat(
            pres_g - fexcl.x, pres_h - fexcl.y, b_rh, tot_g, dn, err_g_b,
            err_hl_b, fma(b_rh, 0x1p-17f, kScreenFloor), mcw, lam, k_rej, false, true);
        if (simd_any(f_may || b_may)) {
          float lane_lo = -INFINITY;
          float f_hi = -INFINITY, b_hi = -INFINITY;
          uint f_cls = kScreenInvalid, b_cls = kScreenInvalid;
          for (uint dir = 0u; dir < 2u; ++dir) {
            bool act = dir ? b_may : f_may;
            float hi = -INFINITY;
            uint cls = kScreenInvalid;
            if (act) {
              float lg = dir ? (pres_g - fexcl.x) : fleft.x;
              float lh = dir ? (pres_h - fexcl.y) : fleft.y;
              float rh = dir ? b_rh : (tot_h - fleft.y);
              float eg = dir ? err_g_b : err_g_f;
              float ehl = dir ? err_hl_b : fma(fleft.y, 0x1p-17f, kScreenFloor);
              float ehr = dir ? fma(b_rh, 0x1p-17f, kScreenFloor) : err_hr_f;
              float lo = -INFINITY;
              cls = screen_fp32_delta_enclose(lg, lh, rh, tot_g, dn, eg, ehl, ehr,
                                              mcw, lam, k_rej, !dir, dir != 0u, lo, hi);
              if (cls == kScreenValid) lane_lo = max(lane_lo, lo);
            }
            if (dir) { b_cls = cls; b_hi = hi; } else { f_cls = cls; f_hi = hi; }
          }
          float chunk_lo = simd_max(lane_lo);
          if (chunk_lo > best_lower) {
            best_lower = chunk_lo;
            if (best_lower > -INFINITY) {
              float safe_lo = screen_safe_cutoff(best_lower);
              if (safe_lo > cutoff) {
                cutoff = safe_lo;
                if (node_cut_enabled) {
                  uint lk = fp32_order_key(safe_lo);
                  if (lk > obs_key) {
                    uint gk = obs_key;
                    if (lane == 0u)
                      gk = max(lk, atomic_fetch_max_explicit(cell, lk, memory_order_relaxed));
                    obs_key = simd_broadcast(gk, 0);
                    float nv = screen_decode_key(obs_key);
                    if (nv > -INFINITY) cutoff = max(cutoff, screen_safe_cutoff(nv));
                  }
                }
                k_rej = screen_fp32_delta_k(dn, cutoff);
              }
            }
          }
          for (uint dir = 0u; dir < 2u; ++dir) {
            if (dir && !has_missing) break;
            uint cls = dir ? b_cls : f_cls;
            float hi = dir ? b_hi : f_hi;
            bool surv = (cls == kScreenUncertain) || (cls == kScreenValid && hi >= cutoff);
            uint mask = uint(simd_vote::vote_t(simd_ballot(surv)));
            if (mask)
              screen_fp32_compact(mask, bin | (dir ? 0x100u : 0u), cls, hi,
                                  cutoff, lane, held_entry, held_hi, surv_n, overflow);
          }
        }
      }
      if (materialize) {
        if (lane < 8u) cur_bin_mask[cur_mask_off + lane] = new_mask_lane;
        already_materialized = true;
      }
      if (!simd_any(neg_h_seen) && isfinite(sum_abs_g) &&
          (sum_abs_g <= max_abs_g) && isfinite(fcarry.x) &&
          isfinite(fcarry.y) && (fcarry.y <= max_h)) {
        float final_cutoff = max(cutoff, best_lower > -INFINITY ? screen_safe_cutoff(best_lower) : -INFINITY);
        if (node_cut_enabled) {
          uint key = obs_key;
          if (lane == 0u) {
            uint local_key = best_lower > -INFINITY ? fp32_order_key(screen_safe_cutoff(best_lower)) : 0u;
            uint cur = atomic_load_explicit(cell, memory_order_relaxed);
            if (local_key > cur)
              key = max(local_key, atomic_fetch_max_explicit(cell, local_key, memory_order_relaxed));
            else
              key = max(key, cur);
          }
          float node_val = screen_decode_key(simd_broadcast(key, 0));
          if (node_val > -INFINITY) final_cutoff = max(final_cutoff, screen_safe_cutoff(node_val));
        }
        if (!overflow) {
          bool keep = (lane < surv_n) && (held_hi >= final_cutoff);
          uint final_survivors = simd_sum(uint(keep));
          if (!final_survivors && final_cutoff > -INFINITY) {
            if (lane == 0u) screen_store_losing(output, cand_gains, index, sp.inherit);
            return;
          }
          if (!final_survivors) {
            if (lane == 0u)
              screen_store_default_split<2, Mode>(output, cand_gains, index, total_int, scale,
                                                  node_bounds, inherited, node, p, sp.inherit);
            return;
          }
          uint keep_mask = uint(simd_vote::vote_t(simd_ballot(keep)));
          uint ksrc = lane < final_survivors ? screen_select_nth_bit(keep_mask, lane) : 0u;
          uint s_entry = simd_shuffle(held_entry, ushort(ksrc));
          screen_csr_masked_win_score<Mode>(hist_p, par_p, built_p, cuts, minima, output, cand_gains,
              inherited, p, sp.inherit, node, feature, count, index, derived, has_missing,
              nz_read, w_read, w_par, w_blt, total_int, assumed_present, scale, node_bounds,
              s_entry, final_survivors, lane);
          return;
        }
      }
    }
  }

  // Ultra-rare (<0.01%) exact int64 fallback:
  screen_csr_masked_exact_fallback<Mode>(hist_p, par_p, built_p, cur_bin_mask, cur_mask_off,
      cuts, minima, output, cand_gains, inherited, p, sp.inherit, node, feature, count, index,
      derived, materialize && !already_materialized, has_missing, nz_read, nz_touch,
      w_read, w_par, w_blt, w_touch, total_int, assumed_present, scale, node_bounds, lane);
}

#define SCREEN_CSR_MASKED_KERNEL(name, mode) \
  kernel void name( \
      device uint* histogram [[buffer(0)]], device const float2* scales [[buffer(1)]], \
      device const float* cuts [[buffer(2)]], device const uint* counts [[buffer(3)]], \
      device const float* minima [[buffer(4)]], device const int* monotone [[buffer(5)]], \
      device const float2* bounds [[buffer(6)]], device const uchar* allowed [[buffer(7)]], \
      device Split* output [[buffer(8)]], device const uchar* categorical [[buffer(9)]], \
      device float* cand_gains [[buffer(10)]], device const uint* ranks [[buffer(11)]], \
      device uint* categories [[buffer(12)]], device const long2* node_sums [[buffer(13)]], \
      constant SplitParams& p [[buffer(14)]], device const uint* parent_histogram [[buffer(15)]], \
      device const HistSubtract* subtraction [[buffer(16)]], device atomic_uint* node_cut [[buffer(17)]], \
      device atomic_uint* statistics [[buffer(18)]], device const Split* inherited [[buffer(19)]], \
      device uint* cur_bin_mask [[buffer(20)]], device const uint* parent_bin_mask [[buffer(21)]], \
      constant ScreenParams& sp [[buffer(22)]], \
      uint2 id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    if (tid >= 32) return; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    evaluate_screened_csr_masked_simd<mode>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, parent_histogram, subtraction, node_cut, inherited, \
        cur_bin_mask, parent_bin_mask, sp, pair_id, tid); \
  }
SCREEN_CSR_MASKED_KERNEL(evaluate_splits_screened_subtracted_csr_masked, kScreenSubtracted)
SCREEN_CSR_MASKED_KERNEL(evaluate_splits_screened_terminal_csr_masked, kScreenTerminal)
#undef SCREEN_CSR_MASKED_KERNEL

// ---------------------------------------------------------------------------
// Phase-3 Zero-Binary64 Ultra-Lean Screening Kernels (16B uint4 & 8B ulong).
//
// Strips ALL software binary64 arithmetic, Split structs, cuts/minima loads,
// and overflow/mismatch rescan loops out of the screening kernel to minimize
// VGPR pressure and maximize M4 Max occupancy.
//
// Emits ONLY rare surviving candidates into `survivors[]` (ScreenSurvivor, 32B)
// and rare overflow / non-screenable pairs into `exact_pairs[]` (ScreenExactPair,
// 8B), using the exact `fused_state` counter/indirect-arg layout shared with
// histogram_fused_eval.metal.h and driver-p3's score_select_apply_prepare_block:
//   fused_state[0]    : atomic surv_count
//   fused_state[2..4] : exact_args = {exact_pair_count, 1, 1}
//   fused_state[5..7] : surv_args  = {div_up(min(surv_count, surv_cap), 64), 1, 1}
//
// ScreenParams contract:
//   cut_offset : level offset into node_cut (0 at root d=0)
//   node_cut   : 0|1 (enabled at ALL depths including root d=0!)
//   statistics : surv_cap (capacity of survivors[] buffer in elements)
//   inherit    : bit 1 (2u) = Node-Major grid {nodes, cols}
//                bit 2 (4u) = kScreenCsrMissing (implicit CSR missing sums)
//                bit 3 (8u) = kScreenPairSlots (terminal pair-slot storage)
//                bits 8..15 = count_bits (1..31) for 8B packed ulong mode
//
// 8B packed ulong contract (matches histogram_counted_unit with shift==0, spill==0):
//   word = (uint64_t(qg) << count_bits) | uint64_t(count) == as_type<ulong>(g) | ulong(count)
//   stride = (p.bins + 1) ulongs per (node_slot, feature)
//   unit_h = (ulong(cert.or_h_hi) << 32) | ulong(cert.or_h_lo) from GradCert at scales + p.padding0
// ---------------------------------------------------------------------------

inline ulong screen_broadcast_u64(ulong v, uint lane) {
  return as_type<ulong>(simd_broadcast(as_type<uint2>(v), ushort(lane)));
}

inline ulong screen_shuffle_u64(ulong v, uint src) {
  return as_type<ulong>(simd_shuffle(as_type<uint2>(v), ushort(src)));
}

inline ulong screen_prefix_u64(ulong v, uint lane) {
  #pragma unroll
  for (ushort d = 1; d < 32; d <<= 1) {
    ulong prev = as_type<ulong>(simd_shuffle_up(as_type<uint2>(v), d));
    if (lane >= d) v += prev;
  }
  return v;
}

inline long2 screen_unpack_u64(ulong w, uint count_mask, ulong unit_h) {
  uint c = uint(w) & count_mask;
  return long2(as_type<long>(w - ulong(c)), as_type<long>(ulong(c) * unit_h));
}

inline float screen_only_publish_cutoff(float cutoff, float best_lower, bool node_cut_enabled,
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

inline void screen_only_emit_exact(uint node, uint feature, device atomic_uint* fused_state,
                                   device ScreenExactPair* exact_pairs, uint lane) {
  if (lane == 0) {
    uint slot = atomic_fetch_add_explicit(fused_state + 2, 1u, memory_order_relaxed);
    exact_pairs[slot] = ScreenExactPair{node, feature};
  }
}

inline void screen_only_emit(uint node, uint feature, float final_cutoff,
                             uint held_entry, float held_hi, long2 held_left,
                             uint surv_n, bool overflow, uint surv_cap,
                             device atomic_uint* fused_state,
                             device ScreenSurvivor* survivors,
                             device ScreenExactPair* exact_pairs, uint lane) {
  if (!overflow) {
    bool keep = (lane < surv_n) && (held_hi >= final_cutoff);
    uint n_keep = simd_sum(uint(keep));
    if (!n_keep) return;
    uint base = 0;
    if (lane == 0) {
      base = atomic_fetch_add_explicit(fused_state + 0, n_keep, memory_order_relaxed);
      uint end_clamped = min(base + n_keep, surv_cap);
      uint groups = (end_clamped + 63u) >> 6;
      if (groups > atomic_load_explicit(fused_state + 5, memory_order_relaxed))
        atomic_fetch_max_explicit(fused_state + 5, groups, memory_order_relaxed);
    }
    base = simd_broadcast(base, 0);
    uint rank = simd_prefix_exclusive_sum(uint(keep));
    if (keep && base + rank < surv_cap) {
      survivors[base + rank] = ScreenSurvivor{node, feature, held_entry, held_hi,
                                              IntPair{held_left.x, held_left.y}};
    }
    if (base + n_keep <= surv_cap) return;
  }
  screen_only_emit_exact(node, feature, fused_state, exact_pairs, lane);
}

inline void screen_only_compact_u64(uint f_mask, uint bin, uint f_class, float f_hi, ulong left_u64,
                                    float cutoff, uint lane, thread uint& held_entry, thread float& held_hi,
                                    thread ulong& held_left_u64, thread uint& surv_n, thread bool& overflow) {
  if (!f_mask || overflow) return;
  uint add_n = popcount(f_mask);
  if (surv_n + add_n > 32) {
    uint keep_mask = uint(simd_vote::vote_t(simd_ballot((lane < surv_n) && (held_hi >= cutoff))));
    uint new_n = popcount(keep_mask);
    if (new_n + add_n <= 32) {
      uint ksrc = lane < new_n ? screen_select_nth_bit(keep_mask, lane) : 0u;
      held_entry = simd_shuffle(held_entry, ksrc);
      held_hi = simd_shuffle(held_hi, ksrc);
      held_left_u64 = screen_shuffle_u64(held_left_u64, ksrc);
      surv_n = new_n;
    }
  }
  if (surv_n + add_n <= 32) {
    uint idx = lane >= surv_n ? lane - surv_n : 0u;
    bool take = (lane >= surv_n) && (idx < add_n);
    uint src = take ? screen_select_nth_bit(f_mask, idx) : 0u;
    uint s_bin = simd_shuffle(bin, src);
    float s_hi = simd_shuffle(f_class == kScreenUncertain ? INFINITY : f_hi, src);
    ulong s_left = screen_shuffle_u64(left_u64, src);
    if (take) { held_entry = s_bin; held_hi = s_hi; held_left_u64 = s_left; }
    surv_n += add_n;
  } else {
    overflow = true;
  }
}

inline void screen_only_compact_long2(uint f_mask, uint bin, uint f_class, float f_hi, long2 left,
                                      float cutoff, uint lane, thread uint& held_entry, thread float& held_hi,
                                      thread long2& held_left, thread uint& surv_n, thread bool& overflow) {
  if (!f_mask || overflow) return;
  uint add_n = popcount(f_mask);
  if (surv_n + add_n > 32) {
    uint keep_mask = uint(simd_vote::vote_t(simd_ballot((lane < surv_n) && (held_hi >= cutoff))));
    uint new_n = popcount(keep_mask);
    if (new_n + add_n <= 32) {
      uint ksrc = lane < new_n ? screen_select_nth_bit(keep_mask, lane) : 0u;
      held_entry = simd_shuffle(held_entry, ksrc);
      held_hi = simd_shuffle(held_hi, ksrc);
      held_left = screen_shuffle_long2(held_left, ksrc);
      surv_n = new_n;
    }
  }
  if (surv_n + add_n <= 32) {
    uint idx = lane >= surv_n ? lane - surv_n : 0u;
    bool take = (lane >= surv_n) && (idx < add_n);
    uint src = take ? screen_select_nth_bit(f_mask, idx) : 0u;
    uint s_bin = simd_shuffle(bin, src);
    float s_hi = simd_shuffle(f_class == kScreenUncertain ? INFINITY : f_hi, src);
    long2 s_left = screen_shuffle_long2(left, src);
    if (take) { held_entry = s_bin; held_hi = s_hi; held_left = s_left; }
    surv_n += add_n;
  } else {
    overflow = true;
  }
}

// 16B uint4 Zero-Binary64 ultra-lean screening body (32 lanes/feature, 0 KiB TG SRAM).
template <uint Mode, bool Dense>
inline void screen_only_feature_simd(
    device uint* histogram, device const float2* scales,
    device const uint* counts, device const int* monotone,
    device const float2* bounds, device const uchar* allowed,
    device const long2* node_sums, constant SplitParams& p,
    device const uint* parent_histogram, device const HistSubtract* subtraction,
    device atomic_uint* node_cut, device atomic_uint* fused_state,
    device ScreenSurvivor* survivors, device ScreenExactPair* exact_pairs,
    constant ScreenParams& sp, uint2 id, uint lane) {
  if (id.x >= p.cols || id.y >= p.nodes) return;
  uint feature = id.x, node = id.y, count = counts[feature];
  bool csr_missing = !Dense && (sp.inherit & kScreenCsrMissing);
  ulong index = ulong(node) * p.cols + feature;
  bool paired = Mode == kScreenTerminal && (sp.inherit & kScreenPairSlots);
  ulong slot = paired ? ulong(node / 2u) * p.cols + feature : index;
  ulong offset = slot * (p.bins + 1u) * 4ul;
  bool derived = false;
  ulong parent_offset = 0, built_offset = 0;
  if (Mode != kScreenRoot) {
    HistSubtract task = subtraction[node / 2u];
    derived = node == task.other;
    if (derived) {
      ulong entries = ulong(p.cols) * (p.bins + 1u);
      ulong feat_off = ulong(feature) * (p.bins + 1u);
      parent_offset = (ulong(task.parent) * entries + feat_off) * 4ul;
      built_offset = paired ? offset : (ulong(task.built) * entries + feat_off) * 4ul;
      if (Mode == kScreenSubtracted && lane == 0 && !csr_missing) {
        ulong mword = ulong(p.bins) * 4ul;
        long2 mv = Dense ? long2(0) :
            screen_load_bin(parent_histogram, parent_offset + mword) -
            screen_load_bin(histogram, built_offset + mword);
        *reinterpret_cast<device uint4*>(histogram + offset + mword) = as_type<uint4>(mv);
      }
    }
  }
  long2 total_int(0), assumed_present(0);
  bool has_missing = false;
  if (csr_missing) {
    total_int = Mode == kScreenRoot ? screen_root_total(scales, p) : node_sums[node];
    long2 built_total = (Mode != kScreenRoot && derived) ? node_sums[node ^ 1u] : total_int;
    ulong src = (Mode != kScreenRoot && derived) ? built_offset : offset;
    ulong2 part(0);
    for (uint bin = lane; bin < count; bin += 32)
      part += as_type<ulong2>(screen_load_bin(histogram, src + ulong(bin) * 4ul));
    long2 miss = built_total - as_type<long2>(histogram_simd_total<false>(part));
    ulong mword = ulong(p.bins) * 4ul;
    if (Mode != kScreenRoot && derived)
      miss = screen_load_bin(parent_histogram, parent_offset + mword) - miss;
    if (Mode != kScreenTerminal && !lane)
      *reinterpret_cast<device long2*>(histogram + offset + mword) = miss;
    assumed_present = total_int - miss;
    has_missing = miss.x != 0 || miss.y != 0;
  } else if (Mode == kScreenRoot) {
    if (Dense && p.padding0 != 0 && !p.use_parent_sums) {
      total_int = screen_root_total(scales, p);
      assumed_present = total_int;
    } else if (Dense && p.use_parent_sums) {
      total_int = node_sums[node];
      assumed_present = total_int;
    } else {
      long2 part(0);
      for (uint base = 0; base < count; base += 32) {
        uint bin = base + lane;
        if (bin < count) part += screen_load_bin(histogram, offset + ulong(bin) * 4ul);
      }
      long2 present = histogram_broadcast(histogram_prefix(part, lane), 31);
      long2 miss = Dense ? long2(0) : screen_load_bin(histogram, offset + ulong(p.bins) * 4ul);
      if (p.use_parent_sums) miss = node_sums[node] - present;
      total_int = present + miss;
      assumed_present = present;
      has_missing = !Dense && (miss.x != 0 || miss.y != 0);
    }
  } else {
    total_int = node_sums[node];
    if (!Dense) {
      ulong mword = ulong(p.bins) * 4ul;
      long2 miss = derived ?
          (screen_load_bin(parent_histogram, parent_offset + mword) -
           screen_load_bin(histogram, built_offset + mword)) :
          screen_load_bin(histogram, offset + mword);
      assumed_present = total_int - miss;
      has_missing = miss.x != 0 || miss.y != 0;
    }
  }
  float2 scale = scales[p.group];
  ScreenFastScale fs = make_screen_fast_scale(scale, p);
  bool open = allowed[index] != 0;
  if (csr_missing && fs.valid && ulong(assumed_present.y) < fs.minimum_h) {
    auto cert = reinterpret_cast<device const GradCert*>(scales + p.padding0);
    if (!(cert[p.group].or_h_hi & 0x80000000u)) open = false;
  }
  bool materialize = Mode == kScreenSubtracted && derived;
  if (!open && !materialize) return;
  float2 node_bounds = bounds[node];
  float parent_lo = 0, parent_hi = 0;
  bool screen = open && !(as_type<uint>(p.reg_alpha) & 0x7fffffffu) &&
                !(as_type<uint>(p.max_delta_step) & 0x7fffffffu) && isfinite(p.reg_lambda) &&
                monotone[feature] == 0 && as_type<uint>(node_bounds.x) == 0xff800000u &&
                as_type<uint>(node_bounds.y) == 0x7f800000u &&
                screen_parent_gain<true>(total_int, scale, p, parent_lo, parent_hi);
  if (open && !screen) {
    if (materialize) {
      uint mlim = max(count, p.bins);
      for (uint bin = lane; bin < mlim; bin += 32) {
        ulong word = ulong(bin) * 4ul;
        long2 sub = screen_load_bin(parent_histogram, parent_offset + word) -
                    screen_load_bin(histogram, built_offset + word);
        *reinterpret_cast<device uint4*>(histogram + offset + word) = as_type<uint4>(sub);
      }
    }
    screen_only_emit_exact(node, feature, fused_state, exact_pairs, lane);
    return;
  }
  bool node_cut_enabled = sp.node_cut != 0u;
  device atomic_uint* cell = node_cut_enabled ? node_cut + sp.cut_offset + node : node_cut;
  float cutoff = -INFINITY;
  uint observed_key = 0u;
  if (node_cut_enabled && open) {
    if (lane == 0) observed_key = atomic_load_explicit(cell, memory_order_relaxed);
    observed_key = simd_broadcast(observed_key, 0);
    if (observed_key) cutoff = screen_safe_cutoff(screen_decode_key(observed_key));
  }
  float t_safe = screen ? screen_reject_threshold(parent_lo, cutoff) : 0.0f;
  uint held_entry = 0u, surv_n = 0u;
  float held_hi = -INFINITY, best_lower = -INFINITY;
  long2 held_left(0), carry(0);
  bool overflow = false;
  uint loop_limit = materialize ? max(count, p.bins) : count;
  for (uint base = 0; base < loop_limit; base += 32) {
    uint bin = base + lane;
    bool in_range = bin < count;
    long2 v(0);
    if (materialize) {
      if (bin < loop_limit) {
        ulong word = ulong(bin) * 4ul;
        long2 sub = screen_load_bin(parent_histogram, parent_offset + word) -
                    screen_load_bin(histogram, built_offset + word);
        *reinterpret_cast<device uint4*>(histogram + offset + word) = as_type<uint4>(sub);
        if (in_range) v = sub;
      }
    } else if (in_range) {
      ulong word = ulong(bin) * 4ul;
      v = (Mode == kScreenTerminal && derived) ?
          (screen_load_bin(parent_histogram, parent_offset + word) -
           screen_load_bin(histogram, built_offset + word)) :
          screen_load_bin(histogram, offset + word);
    }
    if (!open || base >= count) continue;
    bool nonzero = (v.x != 0 || v.y != 0);
    uint nz_mask = uint(simd_vote::vote_t(simd_ballot(nonzero)));
    if (!nz_mask && base > 0 && (Dense || !has_missing || base + 32 < count)) continue;
    long2 pfx = histogram_prefix(v, lane);
    long2 left = carry + pfx;
    carry = histogram_broadcast(left, 31);
    bool forward = in_range && (nonzero || bin == 0);
    bool backward = !Dense && has_missing && in_range && (nonzero || bin + 1 == count);
    uint f_class = kScreenInvalid, b_class = kScreenInvalid;
    float f_hi = 0, b_hi = 0, lane_lo = -INFINITY;
    if (forward) {
      float lo = 0, hi = 0;
      f_class = screen_candidate_fast<true>(left, total_int - left, scale, fs,
                                            parent_lo, parent_hi, p, lo, hi, t_safe);
      if (f_class == kScreenValid) { f_hi = hi; lane_lo = lo; }
    }
    long2 b_right(0);
    if (backward) {
      float lo = 0, hi = 0;
      b_right = assumed_present - (left - v);
      b_class = screen_candidate_fast<true>(total_int - b_right, b_right, scale, fs,
                                            parent_lo, parent_hi, p, lo, hi, t_safe);
      if (b_class == kScreenValid) { b_hi = hi; lane_lo = max(lane_lo, lo); }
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
    if (f_mask && !overflow) {
      screen_only_compact_long2(f_mask, bin, f_class, f_hi, left, cutoff, lane,
                                held_entry, held_hi, held_left, surv_n, overflow);
    }
    if (!Dense && has_missing && !overflow) {
      bool b_surv = (b_class == kScreenUncertain) || (b_class == kScreenValid && b_hi >= cutoff);
      uint b_mask = uint(simd_vote::vote_t(simd_ballot(b_surv)));
      if (b_mask) {
        screen_only_compact_long2(b_mask, bin | 0x100u, b_class, b_hi, total_int - b_right, cutoff, lane,
                                  held_entry, held_hi, held_left, surv_n, overflow);
      }
    }
  }
  if (!open) return;
  if (!Dense && (carry.x != assumed_present.x || carry.y != assumed_present.y)) {
    screen_only_emit_exact(node, feature, fused_state, exact_pairs, lane);
    return;
  }
  float final_cutoff = screen_only_publish_cutoff(cutoff, best_lower, node_cut_enabled,
                                                  observed_key, cell, lane);
  screen_only_emit(node, feature, final_cutoff, held_entry, held_hi, held_left,
                   surv_n, overflow, sp.statistics, fused_state, survivors, exact_pairs, lane);
}

// 8B packed ulong Zero-Binary64 ultra-lean screening body (32 lanes/feature, 0 KiB TG SRAM).
// Halves histogram DRAM bandwidth and uses 1x 64-bit warp prefix scan instead of 2x.
template <uint Mode, bool Dense>
inline void screen_only_feature_simd_u64(
    device ulong* histogram, device const float2* scales,
    device const uint* counts, device const int* monotone,
    device const float2* bounds, device const uchar* allowed,
    device const long2* node_sums, constant SplitParams& p,
    device const ulong* parent_histogram, device const HistSubtract* subtraction,
    device atomic_uint* node_cut, device atomic_uint* fused_state,
    device ScreenSurvivor* survivors, device ScreenExactPair* exact_pairs,
    constant ScreenParams& sp, uint2 id, uint lane) {
  if (id.x >= p.cols || id.y >= p.nodes) return;
  uint feature = id.x, node = id.y, count = counts[feature];
  uint count_bits = (sp.inherit >> 8) & 0xffu;
  if (!count_bits) count_bits = p.padding2;
  if (!count_bits && p.padding0) {
    auto cert0 = reinterpret_cast<device const GradCert*>(scales + p.padding0)[p.group];
    ulong or_g = (ulong(cert0.or_g_hi) << 32) | ulong(cert0.or_g_lo);
    count_bits = or_g ? min(uint(ctz(or_g)), 31u) : 31u;
  }
  ulong index = ulong(node) * p.cols + feature;
  bool paired = Mode == kScreenTerminal && (sp.inherit & kScreenPairSlots);
  ulong slot = paired ? ulong(node / 2u) * p.cols + feature : index;
  ulong stride = ulong(p.bins) + 1ul;
  ulong offset = slot * stride;
  bool derived = false;
  ulong parent_offset = 0, built_offset = 0;
  if (Mode != kScreenRoot) {
    HistSubtract task = subtraction[node / 2u];
    derived = node == task.other;
    if (derived) {
      ulong entries = ulong(p.cols) * stride;
      ulong feat_off = ulong(feature) * stride;
      parent_offset = ulong(task.parent) * entries + feat_off;
      built_offset = paired ? offset : (ulong(task.built) * entries + feat_off);
      if (Mode == kScreenSubtracted && lane == 0) {
        ulong mv = Dense ? 0ul :
            (parent_histogram[parent_offset + p.bins] - histogram[built_offset + p.bins]);
        histogram[offset + p.bins] = mv;
      }
    }
  }
  bool open = allowed[index] != 0;
  bool materialize = Mode == kScreenSubtracted && derived;
  if (!open && !materialize) return;
  if (!count_bits || count_bits > 31u || !p.padding0) {
    if (materialize) {
      uint mlim = max(count, p.bins);
      for (uint bin = lane; bin < mlim; bin += 32)
        histogram[offset + bin] = parent_histogram[parent_offset + bin] - histogram[built_offset + bin];
    }
    if (open) screen_only_emit_exact(node, feature, fused_state, exact_pairs, lane);
    return;
  }
  uint count_mask = (1u << count_bits) - 1u;
  auto cert = reinterpret_cast<device const GradCert*>(scales + p.padding0)[p.group];
  ulong unit_h = (ulong(cert.or_h_hi) << 32) | ulong(cert.or_h_lo);
  long2 total_int(0), assumed_present(0);
  bool has_missing = false;
  if (Mode == kScreenRoot) {
    if (Dense) {
      total_int = p.use_parent_sums ? node_sums[node] : screen_root_total(scales, p);
      assumed_present = total_int;
    } else {
      ulong part_u64 = 0ul;
      for (uint base = 0; base < count; base += 32) {
        uint bin = base + lane;
        if (bin < count) part_u64 += histogram[offset + bin];
      }
      ulong pres_u64 = screen_broadcast_u64(screen_prefix_u64(part_u64, lane), 31);
      long2 present = screen_unpack_u64(pres_u64, count_mask, unit_h);
      long2 miss = p.use_parent_sums ? (node_sums[node] - present)
                                     : screen_unpack_u64(histogram[offset + p.bins], count_mask, unit_h);
      total_int = present + miss;
      assumed_present = present;
      has_missing = miss.x != 0 || miss.y != 0;
    }
  } else {
    total_int = node_sums[node];
    if (!Dense) {
      ulong miss_u64 = derived ?
          (parent_histogram[parent_offset + p.bins] - histogram[built_offset + p.bins]) :
          histogram[offset + p.bins];
      long2 miss = screen_unpack_u64(miss_u64, count_mask, unit_h);
      assumed_present = total_int - miss;
      has_missing = miss.x != 0 || miss.y != 0;
    }
  }
  float2 scale = scales[p.group];
  ScreenFastScale fs = make_screen_fast_scale(scale, p);
  float2 node_bounds = bounds[node];
  float parent_lo = 0, parent_hi = 0;
  bool screen = open && !(as_type<uint>(p.reg_alpha) & 0x7fffffffu) &&
                !(as_type<uint>(p.max_delta_step) & 0x7fffffffu) && isfinite(p.reg_lambda) &&
                monotone[feature] == 0 && as_type<uint>(node_bounds.x) == 0xff800000u &&
                as_type<uint>(node_bounds.y) == 0x7f800000u &&
                screen_parent_gain<true>(total_int, scale, p, parent_lo, parent_hi);
  if (open && !screen) {
    if (materialize) {
      uint mlim = max(count, p.bins);
      for (uint bin = lane; bin < mlim; bin += 32)
        histogram[offset + bin] = parent_histogram[parent_offset + bin] - histogram[built_offset + bin];
    }
    screen_only_emit_exact(node, feature, fused_state, exact_pairs, lane);
    return;
  }
  bool node_cut_enabled = sp.node_cut != 0u;
  device atomic_uint* cell = node_cut_enabled ? node_cut + sp.cut_offset + node : node_cut;
  float cutoff = -INFINITY;
  uint observed_key = 0u;
  if (node_cut_enabled && open) {
    if (lane == 0) observed_key = atomic_load_explicit(cell, memory_order_relaxed);
    observed_key = simd_broadcast(observed_key, 0);
    if (observed_key) cutoff = screen_safe_cutoff(screen_decode_key(observed_key));
  }
  float t_safe = screen ? screen_reject_threshold(parent_lo, cutoff) : 0.0f;
  uint held_entry = 0u, surv_n = 0u;
  float held_hi = -INFINITY, best_lower = -INFINITY;
  ulong held_left_u64 = 0ul, carry_u64 = 0ul;
  long2 held_left_m(0);
  bool overflow = false;
  uint loop_limit = materialize ? max(count, p.bins) : count;
  for (uint base = 0; base < loop_limit; base += 32) {
    uint bin = base + lane;
    bool in_range = bin < count;
    ulong w = 0ul;
    if (materialize) {
      if (bin < loop_limit) {
        ulong sub = parent_histogram[parent_offset + bin] - histogram[built_offset + bin];
        histogram[offset + bin] = sub;
        if (in_range) w = sub;
      }
    } else if (in_range) {
      w = (Mode == kScreenTerminal && derived) ?
          (parent_histogram[parent_offset + bin] - histogram[built_offset + bin]) :
          histogram[offset + bin];
    }
    if (!open || base >= count) continue;
    bool nonzero = (w != 0ul);
    uint nz_mask = uint(simd_vote::vote_t(simd_ballot(nonzero)));
    if (!nz_mask && base > 0 && (Dense || !has_missing || base + 32 < count)) continue;
    ulong pfx = screen_prefix_u64(w, lane);
    ulong left_u64 = carry_u64 + pfx;
    carry_u64 = screen_broadcast_u64(left_u64, 31);
    long2 left = screen_unpack_u64(left_u64, count_mask, unit_h);
    bool forward = in_range && (nonzero || bin == 0);
    bool backward = !Dense && has_missing && in_range && (nonzero || bin + 1 == count);
    uint f_class = kScreenInvalid, b_class = kScreenInvalid;
    float f_hi = 0, b_hi = 0, lane_lo = -INFINITY;
    if (forward) {
      float lo = 0, hi = 0;
      f_class = screen_candidate_fast<true>(left, total_int - left, scale, fs,
                                            parent_lo, parent_hi, p, lo, hi, t_safe);
      if (f_class == kScreenValid) { f_hi = hi; lane_lo = lo; }
    }
    long2 b_right(0);
    if (backward) {
      float lo = 0, hi = 0;
      b_right = assumed_present - screen_unpack_u64(left_u64 - w, count_mask, unit_h);
      b_class = screen_candidate_fast<true>(total_int - b_right, b_right, scale, fs,
                                            parent_lo, parent_hi, p, lo, hi, t_safe);
      if (b_class == kScreenValid) { b_hi = hi; lane_lo = max(lane_lo, lo); }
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
    if (f_mask && !overflow) {
      if (Dense) {
        screen_only_compact_u64(f_mask, bin, f_class, f_hi, left_u64, cutoff, lane,
                                held_entry, held_hi, held_left_u64, surv_n, overflow);
      } else {
        screen_only_compact_long2(f_mask, bin, f_class, f_hi, left, cutoff, lane,
                                  held_entry, held_hi, held_left_m, surv_n, overflow);
      }
    }
    if (!Dense && has_missing && !overflow) {
      bool b_surv = (b_class == kScreenUncertain) || (b_class == kScreenValid && b_hi >= cutoff);
      uint b_mask = uint(simd_vote::vote_t(simd_ballot(b_surv)));
      if (b_mask) {
        screen_only_compact_long2(b_mask, bin | 0x100u, b_class, b_hi, total_int - b_right, cutoff, lane,
                                  held_entry, held_hi, held_left_m, surv_n, overflow);
      }
    }
  }
  if (!open) return;
  if (!Dense) {
    long2 carry_unpacked = screen_unpack_u64(carry_u64, count_mask, unit_h);
    if (carry_unpacked.x != assumed_present.x || carry_unpacked.y != assumed_present.y) {
      screen_only_emit_exact(node, feature, fused_state, exact_pairs, lane);
      return;
    }
  }
  float final_cutoff = screen_only_publish_cutoff(cutoff, best_lower, node_cut_enabled,
                                                  observed_key, cell, lane);
  long2 out_left = Dense ? screen_unpack_u64(held_left_u64, count_mask, unit_h) : held_left_m;
  screen_only_emit(node, feature, final_cutoff, held_entry, held_hi, out_left,
                   surv_n, overflow, sp.statistics, fused_state, survivors, exact_pairs, lane);
}

// 16B uint4 CSR-masked Zero-Binary64 ultra-lean screening body (32 lanes/feature, 0 KiB TG SRAM).
template <uint Mode>
inline void screen_only_csr_masked_simd(
    device uint* histogram, device const float2* scales,
    device const uint* counts, device const int* monotone,
    device const float2* bounds, device const uchar* allowed,
    device const long2* node_sums, constant SplitParams& p,
    device const uint* parent_histogram, device const HistSubtract* subtraction,
    device atomic_uint* node_cut, device atomic_uint* fused_state,
    device ScreenSurvivor* survivors, device ScreenExactPair* exact_pairs,
    device uint* cur_bin_mask, device const uint* parent_bin_mask,
    constant ScreenParams& sp, uint2 id, uint lane) {
  if (id.x >= p.cols || id.y >= p.nodes) return;
  uint feature = id.x, node = id.y, count = counts[feature];
  ulong index = ulong(node) * p.cols + feature;
  bool pair_slots = Mode == kScreenTerminal && (sp.inherit & kScreenPairSlots);
  ulong slot = pair_slots ? ulong(node / 2u) * p.cols + feature : index;
  ulong offset = slot * (p.bins + 1u) * 4ul;
  HistSubtract task = subtraction[node / 2u];
  bool derived = node == task.other;
  ulong entries = ulong(p.cols) * (p.bins + 1u);
  ulong feat_off = ulong(feature) * (p.bins + 1u);
  ulong parent_offset = (ulong(task.parent) * entries + feat_off) * 4ul;
  ulong built_offset = pair_slots ? offset : (ulong(task.built) * entries + feat_off) * 4ul;

  ulong cur_mask_off = slot * 8ul;
  ulong par_mask_off = (ulong(task.parent) * p.cols + feature) * 8ul;
  ulong blt_mask_off = (pair_slots ? ulong(node / 2u) * p.cols + feature : ulong(task.built) * p.cols + feature) * 8ul;
  uint w_old = lane < 8u ? cur_bin_mask[cur_mask_off + lane] : 0u;
  uint w_par = (derived && lane < 8u) ? parent_bin_mask[par_mask_off + lane] : 0u;
  uint w_blt = (derived && lane < 8u) ? cur_bin_mask[blt_mask_off + lane] : w_old;
  uint w_read = derived ? (w_par | w_blt) : w_blt;
  uint w_touch = (Mode == kScreenSubtracted && derived) ? (w_read | w_old) : w_read;

  long2 total_int = node_sums[node];
  uint max_chunks = min(8u, (max(count, Mode == kScreenSubtracted && derived ? p.bins : count) + 31u) >> 5);
  uint chunk_mask = (1u << max_chunks) - 1u;
  uint nz_read = uint(simd_vote::vote_t(simd_ballot(w_read != 0u))) & chunk_mask;
  bool materialize = (Mode == kScreenSubtracted) && derived;
  if (!nz_read) {
    if (Mode == kScreenSubtracted) {
      if (derived) {
        uint nz_old = uint(simd_vote::vote_t(simd_ballot(w_old != 0u))) & chunk_mask;
        if (nz_old) {
          if (lane < 8u && w_old) cur_bin_mask[cur_mask_off + lane] = 0u;
          uint bit = 1u << lane;
          while (nz_old) {
            uint c = ctz(nz_old);
            nz_old &= nz_old - 1u;
            uint m = simd_broadcast(w_old, ushort(c));
            uint bin = c * 32u + lane;
            if ((m & bit) && bin < p.bins)
              *reinterpret_cast<device uint4*>(histogram + offset + ulong(bin) * 4ul) = uint4(0);
          }
        }
      }
      if (!lane)
        *reinterpret_cast<device uint4*>(histogram + offset + ulong(p.bins) * 4ul) = uint4(0);
    }
    return;
  }

  uint nz_blt = uint(simd_vote::vote_t(simd_ballot(w_blt != 0u))) & chunk_mask;
  uint bit = 1u << lane;
  long2 built_present(0);
  if (nz_blt) {
    ulong2 bpart(0);
    uint bc = nz_blt;
    while (bc) {
      uint c = ctz(bc);
      bc &= bc - 1u;
      uint m_blt = simd_broadcast(w_blt, ushort(c));
      uint bin = c * 32u + lane;
      if ((m_blt & bit) && bin < count)
        bpart += as_type<ulong2>(screen_load_bin(histogram, built_offset + ulong(bin) * 4ul));
    }
    built_present = as_type<long2>(histogram_simd_total<false>(bpart));
  }
  long2 assumed_present;
  if (derived) {
    long2 par_present;
    if (sp.cut_offset == 1u) {
      long2 par_total = node_sums[task.built] + node_sums[task.other];
      par_present = par_total - screen_load_bin(parent_histogram, parent_offset + ulong(p.bins) * 4ul);
    } else {
      par_present = screen_load_bin(parent_histogram, parent_offset + ulong(p.bins) * 4ul);
    }
    assumed_present = par_present - built_present;
  } else {
    assumed_present = built_present;
  }
  if (Mode == kScreenSubtracted && !lane)
    *reinterpret_cast<device long2*>(histogram + offset + ulong(p.bins) * 4ul) = assumed_present;
  long2 miss = total_int - assumed_present;
  bool has_missing = miss.x != 0 || miss.y != 0;

  float2 scale = scales[p.group];
  ScreenFastScale fs = make_screen_fast_scale(scale, p);
  bool open = allowed[index] != 0;
  if (fs.valid && ulong(assumed_present.y) < fs.minimum_h) {
    auto cert = reinterpret_cast<device const GradCert*>(scales + p.padding0);
    if (!(cert[p.group].or_h_hi & 0x80000000u)) open = false;
  }
  uint nz_touch = materialize ? (uint(simd_vote::vote_t(simd_ballot(w_touch != 0u))) & chunk_mask) : nz_read;
  if (!open && !materialize) return;
  float2 node_bounds = bounds[node];
  float plo = 0, phi = 0;
  bool screen = open && !(as_type<uint>(p.reg_alpha) & 0x7fffffffu) &&
                !(as_type<uint>(p.max_delta_step) & 0x7fffffffu) && isfinite(p.reg_lambda) &&
                monotone[feature] == 0 && as_type<uint>(node_bounds.x) == 0xff800000u &&
                as_type<uint>(node_bounds.y) == 0x7f800000u &&
                screen_parent_gain<true>(total_int, scale, p, plo, phi);
  bool node_cut_enabled = sp.node_cut != 0u;
  device atomic_uint* cell = node_cut_enabled ? node_cut + sp.cut_offset + node : node_cut;
  uint obs_key = 0u;
  float cutoff = -INFINITY;
  if (node_cut_enabled && screen) {
    if (lane == 0) obs_key = atomic_load_explicit(cell, memory_order_relaxed);
    obs_key = simd_broadcast(obs_key, 0);
    if (obs_key) cutoff = screen_safe_cutoff(screen_decode_key(obs_key));
  }
  float t_safe = screen ? screen_reject_threshold(plo, cutoff) : 0.0f;
  uint held_entry = 0u, surv_n = 0u;
  float held_hi = -INFINITY, best_lower = -INFINITY;
  long2 held_left(0), carry(0);
  bool overflow = false;
  uint new_mask_lane = 0u;
  uint ac = nz_touch;
  while (ac) {
    uint c = ctz(ac);
    ac &= ac - 1u;
    uint bin = c * 32u + lane;
    bool in = bin < count;
    uint m_read = simd_broadcast(w_read, ushort(c));
    uint m_par = derived ? simd_broadcast(w_par, ushort(c)) : 0u;
    uint m_blt = derived ? simd_broadcast(w_blt, ushort(c)) : 0u;
    long2 v(0);
    if ((m_read & bit) && bin < p.bins) {
      ulong word = ulong(bin) * 4ul;
      if (derived) {
        long2 pv = (m_par & bit) ? screen_load_bin(parent_histogram, parent_offset + word) : long2(0);
        long2 bv = (m_blt & bit) ? screen_load_bin(histogram, built_offset + word) : long2(0);
        v = pv - bv;
      } else {
        v = screen_load_bin(histogram, offset + word);
      }
    }
    if (materialize) {
      uint m_touch = simd_broadcast(w_touch, ushort(c));
      if ((m_touch & bit) && bin < p.bins)
        *reinterpret_cast<device uint4*>(histogram + offset + ulong(bin) * 4ul) = as_type<uint4>(v);
      bool nz_m = in && (v.x != 0 || v.y != 0);
      uint nz_bits = uint(simd_vote::vote_t(simd_ballot(nz_m)));
      if (lane == c) new_mask_lane = nz_bits;
      if (!m_read) continue;
    }
    if (!screen) continue;
    if (!in) v = long2(0);
    uint nz = uint(simd_vote::vote_t(simd_ballot(v.x != 0 || v.y != 0)));
    if (!nz && c > 0u && (!has_missing || c * 32u + 32u < count)) continue;
    screen_simd_eval_fast_chunk<false>(
        bin, v, in, count, true, has_missing, total_int, assumed_present, scale, fs, plo, phi, p, lane,
        carry, best_lower, cutoff, t_safe, held_entry, held_hi, held_left, surv_n, overflow);
  }
  if (materialize && lane < 8u) cur_bin_mask[cur_mask_off + lane] = new_mask_lane;
  if (!open) return;
  if (!screen) {
    screen_only_emit_exact(node, feature, fused_state, exact_pairs, lane);
    return;
  }
  float final_cutoff = screen_only_publish_cutoff(cutoff, best_lower, node_cut_enabled,
                                                  obs_key, cell, lane);
  screen_only_emit(node, feature, final_cutoff, held_entry, held_hi, held_left,
                   surv_n, overflow, sp.statistics, fused_state, survivors, exact_pairs, lane);
}

#define SCREEN_ONLY_SPLIT_ARGUMENTS(hist_ty) \
    device hist_ty* histogram [[buffer(0)]], device const float2* scales [[buffer(1)]], \
    device const uint* counts [[buffer(2)]], device const int* monotone [[buffer(3)]], \
    device const float2* bounds [[buffer(4)]], device const uchar* allowed [[buffer(5)]], \
    device const long2* node_sums [[buffer(6)]], constant SplitParams& p [[buffer(7)]], \
    device const hist_ty* parent_histogram [[buffer(8)]], device const HistSubtract* subtraction [[buffer(9)]], \
    device atomic_uint* node_cut [[buffer(10)]], device atomic_uint* fused_state [[buffer(11)]], \
    device ScreenSurvivor* survivors [[buffer(12)]], device ScreenExactPair* exact_pairs [[buffer(13)]], \
    constant ScreenParams& sp [[buffer(14)]], \
    uint2 id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define SCREEN_ONLY_ROOT_ARGUMENTS(hist_ty) \
    device hist_ty* histogram [[buffer(0)]], device const float2* scales [[buffer(1)]], \
    device const uint* counts [[buffer(2)]], device const int* monotone [[buffer(3)]], \
    device const float2* bounds [[buffer(4)]], device const uchar* allowed [[buffer(5)]], \
    device const long2* node_sums [[buffer(6)]], constant SplitParams& p [[buffer(7)]], \
    device atomic_uint* node_cut [[buffer(8)]], device atomic_uint* fused_state [[buffer(9)]], \
    device ScreenSurvivor* survivors [[buffer(10)]], device ScreenExactPair* exact_pairs [[buffer(11)]], \
    constant ScreenParams& sp [[buffer(12)]], \
    uint2 id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define SCREEN_ONLY_SPLIT_KERNEL(name, mode, dense) \
  kernel void name(SCREEN_ONLY_SPLIT_ARGUMENTS(uint)) { \
    if (tid >= 32) return; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    screen_only_feature_simd<mode, dense>(histogram, scales, counts, monotone, bounds, allowed, \
        node_sums, p, parent_histogram, subtraction, node_cut, fused_state, survivors, exact_pairs, \
        sp, pair_id, tid); \
  }

#define SCREEN_ONLY_ROOT_KERNEL(name, dense) \
  kernel void name(SCREEN_ONLY_ROOT_ARGUMENTS(uint)) { \
    if (tid >= 32) return; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    screen_only_feature_simd<kScreenRoot, dense>(histogram, scales, counts, monotone, bounds, allowed, \
        node_sums, p, histogram, nullptr, node_cut, fused_state, survivors, exact_pairs, \
        sp, pair_id, tid); \
  }

#define SCREEN_ONLY_U64_SPLIT_KERNEL(name, mode, dense) \
  kernel void name(SCREEN_ONLY_SPLIT_ARGUMENTS(ulong)) { \
    if (tid >= 32) return; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    screen_only_feature_simd_u64<mode, dense>(histogram, scales, counts, monotone, bounds, allowed, \
        node_sums, p, parent_histogram, subtraction, node_cut, fused_state, survivors, exact_pairs, \
        sp, pair_id, tid); \
  }

#define SCREEN_ONLY_U64_ROOT_KERNEL(name, dense) \
  kernel void name(SCREEN_ONLY_ROOT_ARGUMENTS(ulong)) { \
    if (tid >= 32) return; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    screen_only_feature_simd_u64<kScreenRoot, dense>(histogram, scales, counts, monotone, bounds, allowed, \
        node_sums, p, histogram, nullptr, node_cut, fused_state, survivors, exact_pairs, \
        sp, pair_id, tid); \
  }

#define SCREEN_ONLY_CSR_MASKED_KERNEL(name, mode) \
  kernel void name( \
      device uint* histogram [[buffer(0)]], device const float2* scales [[buffer(1)]], \
      device const uint* counts [[buffer(2)]], device const int* monotone [[buffer(3)]], \
      device const float2* bounds [[buffer(4)]], device const uchar* allowed [[buffer(5)]], \
      device const long2* node_sums [[buffer(6)]], constant SplitParams& p [[buffer(7)]], \
      device const uint* parent_histogram [[buffer(8)]], device const HistSubtract* subtraction [[buffer(9)]], \
      device atomic_uint* node_cut [[buffer(10)]], device atomic_uint* fused_state [[buffer(11)]], \
      device ScreenSurvivor* survivors [[buffer(12)]], device ScreenExactPair* exact_pairs [[buffer(13)]], \
      device uint* cur_bin_mask [[buffer(14)]], device const uint* parent_bin_mask [[buffer(15)]], \
      constant ScreenParams& sp [[buffer(16)]], \
      uint2 id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    if (tid >= 32) return; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    screen_only_csr_masked_simd<mode>(histogram, scales, counts, monotone, bounds, allowed, \
        node_sums, p, parent_histogram, subtraction, node_cut, fused_state, survivors, exact_pairs, \
        cur_bin_mask, parent_bin_mask, sp, pair_id, tid); \
  }

SCREEN_ONLY_ROOT_KERNEL(screen_splits_root_simd_native, true)
SCREEN_ONLY_ROOT_KERNEL(screen_splits_root_simd_missing_native, false)
SCREEN_ONLY_SPLIT_KERNEL(screen_splits_subtracted_simd_native, kScreenSubtracted, true)
SCREEN_ONLY_SPLIT_KERNEL(screen_splits_subtracted_simd_missing_native, kScreenSubtracted, false)
SCREEN_ONLY_SPLIT_KERNEL(screen_splits_terminal_simd_native, kScreenTerminal, true)
SCREEN_ONLY_SPLIT_KERNEL(screen_splits_terminal_simd_missing_native, kScreenTerminal, false)
SCREEN_ONLY_CSR_MASKED_KERNEL(screen_splits_subtracted_csr_masked, kScreenSubtracted)
SCREEN_ONLY_CSR_MASKED_KERNEL(screen_splits_terminal_csr_masked, kScreenTerminal)

SCREEN_ONLY_U64_ROOT_KERNEL(screen_splits_root_simd_u64_native, true)
SCREEN_ONLY_U64_ROOT_KERNEL(screen_splits_root_simd_u64_missing_native, false)
SCREEN_ONLY_U64_SPLIT_KERNEL(screen_splits_subtracted_simd_u64_native, kScreenSubtracted, true)
SCREEN_ONLY_U64_SPLIT_KERNEL(screen_splits_subtracted_simd_u64_missing_native, kScreenSubtracted, false)
SCREEN_ONLY_U64_SPLIT_KERNEL(screen_splits_terminal_simd_u64_native, kScreenTerminal, true)
SCREEN_ONLY_U64_SPLIT_KERNEL(screen_splits_terminal_simd_u64_missing_native, kScreenTerminal, false)

// ---------------------------------------------------------------------------
// Phase-4 GPU-Dynamic 8-Byte Packed `ulong` (`G | count`) Inline-B64 Readers
// (Certified FP32 Delta + Exact Integer Count Prefix + 1x u64 Reconstruction)
// AND Multi-Warp {128, 1, 1} (`_mw128`) Entry Points.
//
// Breaks the 16B DRAM wall (2.40x faster DRAM floor: 8B read & 8B derived write,
// exact 1-cycle integer count prefix, zero Zero-B64 survivor staging!).
// Identical SCREEN_SPLIT_ARGUMENTS / SCREEN_ROOT_ARGUMENTS / SCREEN_ROOT_CUT_ARGUMENTS
// ABI — writes directly to Split* output + cand_gains!
//
// `count_bits` resolution order (matches hist-p4 #52 & driver-p4 #53):
//   1. (sp.inherit >> 8) & 0xffu
//   2. p.padding2 (ctrl->split.padding2)
//   3. GradCert::or_g trailing zeros at scales + p.padding0
// `unit_h` read from GradCert at scales + p.padding0.
//
// `FromU16 == true` handles the transition level (16B parent, 8B built -> 8B derived)
// using a 2-cycle mod-2^32 modular inverse to recover exact parent_cnt (even when
// parent_cnt >= (1 << count_bits) or unit_h is a non-power-of-2 constant weight!).
// ---------------------------------------------------------------------------

inline uint screen_resolve_u64_count_bits(constant SplitParams& p, constant ScreenParams& sp,
                                          device const float2* scales) {
  uint count_bits = (sp.inherit >> 8) & 0xffu;
  if (!count_bits) count_bits = p.padding2;
  if (!count_bits && p.padding0) {
    auto cert = reinterpret_cast<device const GradCert*>(scales + p.padding0)[p.group];
    ulong or_g = (ulong(cert.or_g_hi) << 32) | ulong(cert.or_g_lo);
    count_bits = or_g ? min(uint(ctz(or_g)), 31u) : 31u;
  }
  return count_bits;
}

inline void screen_unit_h_inv(ulong unit_h, thread uint& tz_h, thread uint& inv_odd_h) {
  tz_h = unit_h ? uint(ctz(unit_h)) : 0u;
  uint odd_h = unit_h ? uint(unit_h >> tz_h) : 1u;
  uint inv = 1u;
  #pragma unroll
  for (int k = 0; k < 5; ++k) inv *= 2u - odd_h * inv;
  inv_odd_h = inv;
}

inline uint screen_div_unit_h(ulong h_val, ulong unit_h, uint tz_h, uint inv_odd_h) {
  return unit_h ? (uint(h_val >> tz_h) * inv_odd_h) : 0u;
}

inline ulong screen_sub_u64_from_u16(long2 pv, ulong bw, uint count_mask,
                                     ulong unit_h, uint tz_h, uint inv_odd_h) {
  uint pcnt = screen_div_unit_h(as_type<ulong>(pv.y), unit_h, tz_h, inv_odd_h);
  uint bcnt = uint(bw) & count_mask;
  long bg = as_type<long>(bw - ulong(bcnt));
  long dg = pv.x - bg;
  uint dcnt = pcnt - bcnt;
  return as_type<ulong>(dg) | ulong(dcnt);
}

template <uint Scorer, uint Mode, bool Dense, bool FromU16 = false,
          bool HasNodeCut = (Mode != kScreenRoot)>
inline void evaluate_screened_feature_simd_u64(
    device uint* histogram_raw, device const float2* scales,
    device const float* cuts, device const uint* counts, device const float* minima,
    device const int* monotone, device const float2* bounds, device const uchar* allowed,
    device Split* output, device float* cand_gains, device const long2* node_sums, constant SplitParams& p,
    device const uint* parent_histogram_raw, device const HistSubtract* subtraction,
    device atomic_uint* node_cut, device const Split* inherited,
    constant ScreenParams& sp, uint2 id, uint lane) {
  if (id.x >= p.cols || id.y >= p.nodes) return;
  uint feature = id.x, node = id.y, count = counts[feature];
  ulong index = ulong(node) * p.cols + feature;
  bool paired = Mode == kScreenTerminal && (sp.inherit & kScreenPairSlots);
  ulong slot = paired ? ulong(node / 2u) * p.cols + feature : index;
  ulong stride = ulong(p.bins) + 1ul;
  device ulong* hist_p = reinterpret_cast<device ulong*>(histogram_raw) + slot * stride;
  device const ulong* par_p = reinterpret_cast<device const ulong*>(parent_histogram_raw);
  device const uint4* par16_p = reinterpret_cast<device const uint4*>(parent_histogram_raw);
  device const ulong* built_p = hist_p;

  uint count_bits = screen_resolve_u64_count_bits(p, sp, scales);
  uint count_mask = (count_bits >= 1u && count_bits <= 31u) ? ((1u << count_bits) - 1u) : 1u;
  auto cert = reinterpret_cast<device const GradCert*>(scales + p.padding0)[p.group];
  ulong unit_h = p.padding0 ? ((ulong(cert.or_h_hi) << 32) | ulong(cert.or_h_lo)) : 0ul;
  uint tz_h = 0u, inv_odd_h = 1u;
  screen_unit_h_inv(unit_h, tz_h, inv_odd_h);

  bool derived = false;
  if (Mode != kScreenRoot) {
    HistSubtract task = subtraction[node / 2u];
    derived = node == task.other;
    if (derived) {
      ulong entries = ulong(p.cols) * stride;
      ulong feat_off = ulong(feature) * stride;
      ulong p_off = ulong(task.parent) * entries + feat_off;
      par_p += p_off;
      par16_p += p_off;
      built_p = paired ? hist_p : (reinterpret_cast<device const ulong*>(histogram_raw) + ulong(task.built) * entries + feat_off);
      if (Mode == kScreenSubtracted && Dense && lane == 0u)
        hist_p[p.bins] = 0ul;
    }
  }

  long2 total_int(0), assumed_present(0);
  bool has_missing = false;
  if (Mode == kScreenRoot) {
    if (Dense) {
      total_int = p.use_parent_sums ? node_sums[node] : screen_root_total(scales, p);
      assumed_present = total_int;
    } else {
      ulong part_u64 = 0ul;
      for (uint bin = lane; bin < count; bin += 32u) part_u64 += hist_p[bin];
      ulong pres_u64 = screen_broadcast_u64(screen_prefix_u64(part_u64, lane), 31u);
      long2 present = screen_unpack_u64(pres_u64, count_mask, unit_h);
      long2 miss = p.use_parent_sums ? (node_sums[node] - present)
                                     : screen_unpack_u64(hist_p[p.bins], count_mask, unit_h);
      total_int = present + miss;
      assumed_present = present;
      has_missing = (miss.x != 0 || miss.y != 0);
    }
  } else {
    total_int = node_sums[node];
    if (!Dense) {
      ulong miss_u64;
      if (derived) {
        miss_u64 = FromU16
            ? screen_sub_u64_from_u16(as_type<long2>(par16_p[p.bins]), built_p[p.bins],
                                      count_mask, unit_h, tz_h, inv_odd_h)
            : (par_p[p.bins] - built_p[p.bins]);
        if (Mode == kScreenSubtracted && lane == 0u) hist_p[p.bins] = miss_u64;
      } else {
        miss_u64 = hist_p[p.bins];
      }
      long2 miss = screen_unpack_u64(miss_u64, count_mask, unit_h);
      assumed_present = total_int - miss;
      has_missing = (miss.x != 0 || miss.y != 0);
    } else {
      assumed_present = total_int;
    }
  }

  ScreenFastScale fs = make_screen_fast_scale(scales[p.group], p);
  bool open = allowed[index] != 0;
  bool node_cut_enabled = HasNodeCut && sp.node_cut;
  device atomic_uint* cell = node_cut_enabled ? node_cut + sp.cut_offset + node : node_cut;
  float cutoff = -INFINITY;
  uint observed_key = 0u;
  if (node_cut_enabled) {
    if (lane == 0u) observed_key = atomic_load_explicit(cell, memory_order_relaxed);
    observed_key = simd_broadcast(observed_key, 0);
    if (observed_key) cutoff = screen_safe_cutoff(screen_decode_key(observed_key));
  }
  bool materialize = Mode == kScreenSubtracted && derived;
  float2 init_bounds = bounds[node];
  bool screen_elig = open && !(as_type<uint>(p.reg_alpha) & 0x7fffffffu) &&
                     !(as_type<uint>(p.max_delta_step) & 0x7fffffffu) && isfinite(p.reg_lambda) &&
                     monotone[feature] == 0 && as_type<uint>(init_bounds.x) == 0xff800000u &&
                     as_type<uint>(init_bounds.y) == 0x7f800000u;
  float inv_g = fs.inv_g, inv_h = fs.inv_h;
  bool already_materialized = false;
  bool have_true_present = Dense || (Mode == kScreenRoot && !Dense);
  ScreenDeltaNode dn;
  float tot_g = 0.0f, tot_h = 0.0f;
  if (screen_elig && count <= 256u && unit_h != 0ul &&
      screen_prepare_fp32_delta(total_int, fs, p, dn, tot_g, tot_h)) {
    long2 miss_int = Dense ? long2(0) : (total_int - assumed_present);
    uint tot_cnt = screen_div_unit_h(as_type<ulong>(total_int.y), unit_h, tz_h, inv_odd_h);
    uint pres_cnt = Dense ? tot_cnt : screen_div_unit_h(as_type<ulong>(assumed_present.y), unit_h, tz_h, inv_odd_h);
    uint miss_cnt = Dense ? 0u : screen_div_unit_h(as_type<ulong>(miss_int.y), unit_h, tz_h, inv_odd_h);
    bool cnt_exact = (ulong(tot_cnt) * unit_h == as_type<ulong>(total_int.y)) &&
                     (Dense || (assumed_present.y >= 0 && miss_int.y >= 0 &&
                                ulong(pres_cnt) * unit_h == as_type<ulong>(assumed_present.y) &&
                                ulong(miss_cnt) * unit_h == as_type<ulong>(miss_int.y) &&
                                pres_cnt + miss_cnt == tot_cnt));
    float mcw = fabs(p.min_child_weight);
    float lam = p.reg_lambda;
    float unit_h_f = screen_native_pos(long(unit_h), inv_h);
    float pres_g = Dense ? tot_g : screen_native_sgn(assumed_present.x, inv_g);
    float miss_g = Dense ? 0.0f : screen_native_sgn(miss_int.x, inv_g);
    bool b_use_pres = (Mode == kScreenRoot) && !Dense && (pres_cnt < miss_cnt);
    float b_base_g = b_use_pres ? pres_g : miss_g;
    float b_sign = b_use_pres ? -1.0f : 1.0f;
    bool fp32_ok = cnt_exact && isfinite(unit_h_f) && (unit_h_f >= 0x1p-120f) &&
                   (mcw + lam >= 0x1p-24f) && (mcw <= 0x1p26f) && (lam <= 0x1p26f) &&
                   (Dense || (fabs(b_base_g) <= screen_fp32_nowrap_limit(inv_g)));
    if (fp32_ok) {
      float err_b_base = Dense ? 0.0f : fma(fabs(b_base_g), 0x1p-20f, 0x1p-40f);
      float k_rej = screen_fp32_delta_k(dn, cutoff);
      float g_carry = 0.0f, sum_abs_g = 0.0f;
      uint c_carry = 0u;
      ulong present_u64_part = 0ul;
      uint held_entry = 0u, surv_n = 0u;
      float held_hi = -INFINITY, best_lower = -INFINITY;
      bool overflow = false;
      for (uint base = 0; base < count; base += 32u) {
        uint bin = base + lane;
        bool in_range = bin < count;
        ulong w = 0ul;
        if (in_range) {
          if (Mode != kScreenRoot && derived) {
            w = FromU16
                ? screen_sub_u64_from_u16(as_type<long2>(par16_p[bin]), built_p[bin],
                                          count_mask, unit_h, tz_h, inv_odd_h)
                : (par_p[bin] - built_p[bin]);
            if (materialize) hist_p[bin] = w;
          } else {
            w = hist_p[bin];
          }
        }
        bool nonzero = (w != 0ul);
        uint nz_mask = uint(simd_vote::vote_t(simd_ballot(nonzero)));
        if (!nz_mask && base > 0 && (Dense || !has_missing || base + 32u < count)) continue;
        if (!Dense && !have_true_present && in_range) present_u64_part += w;
        uint cnt = uint(w) & count_mask;
        long g_bin = as_type<long>(w - ulong(cnt));
        float fg = screen_native_sgn(g_bin, inv_g);
        float fleft_g = g_carry + simd_prefix_inclusive_sum(fg);
        uint c_left = c_carry + simd_prefix_inclusive_sum(cnt);
        float fexcl_g = (!Dense && has_missing) ?
            ((lane == 0u) ? g_carry : simd_shuffle_up(fleft_g, 1)) : 0.0f;
        uint c_excl = (!Dense && has_missing) ?
            ((lane == 0u) ? c_carry : simd_shuffle_up(c_left, 1)) : 0u;
        g_carry = simd_broadcast(fleft_g, 31);
        c_carry = simd_broadcast(c_left, 31);
        sum_abs_g += simd_sum(fabs(fg));
        float err_g_f = fma(sum_abs_g, 0x1p-17f, 0x1p-40f);
        float err_g_b = Dense ? err_g_f : fma(sum_abs_g, 0x1p-17f, err_b_base);
        float f_lh = float(c_left) * unit_h_f;
        float f_rh = float(tot_cnt - c_left) * unit_h_f;
        float f_ehl = fma(f_lh, 0x1p-19f, kScreenFloor);
        float f_ehr = fma(f_rh, 0x1p-19f, kScreenFloor);
        bool forward = in_range && (nonzero || bin == 0u) && (c_left > 0u) && (c_left < tot_cnt);
        bool f_may = forward && screen_fp32_delta_may_beat(
            fleft_g, f_lh, f_rh, tot_g, dn, err_g_f, f_ehl, f_ehr, mcw, lam, k_rej, true, true);
        uint b_c_a = (!Dense && has_missing) ? (b_use_pres ? (pres_cnt - c_excl) : (miss_cnt + c_excl)) : 0u;
        uint b_c_b = (!Dense && has_missing) ? (b_use_pres ? (miss_cnt + c_excl) : (pres_cnt - c_excl)) : 0u;
        float b_lg = (!Dense && has_missing) ? fma(b_sign, fexcl_g, b_base_g) : 0.0f;
        float b_lh = float(b_c_a) * unit_h_f;
        float b_rh = float(b_c_b) * unit_h_f;
        float b_ehl = fma(b_lh, 0x1p-19f, kScreenFloor);
        float b_ehr = fma(b_rh, 0x1p-19f, kScreenFloor);
        bool backward = !Dense && has_missing && in_range && (nonzero || bin + 1u == count) &&
                        (c_excl < pres_cnt) && (b_c_a > 0u) && (b_c_b > 0u);
        bool b_may = backward && screen_fp32_delta_may_beat(
            b_lg, b_lh, b_rh, tot_g, dn, err_g_b, b_ehl, b_ehr, mcw, lam, k_rej, true, true);
        if (simd_any(f_may || b_may)) {
          float lane_lo = -INFINITY;
          float f_hi = -INFINITY, b_hi = -INFINITY;
          uint f_cls = kScreenInvalid, b_cls = kScreenInvalid;
          for (uint dir = 0u; dir < (Dense ? 1u : 2u); ++dir) {
            bool act = dir ? b_may : f_may;
            float hi = -INFINITY;
            uint cls = kScreenInvalid;
            if (act) {
              float lg = dir ? b_lg : fleft_g;
              float lh = dir ? b_lh : f_lh;
              float rh = dir ? b_rh : f_rh;
              float eg = dir ? err_g_b : err_g_f;
              float ehl = dir ? b_ehl : f_ehl;
              float ehr = dir ? b_ehr : f_ehr;
              float lo = -INFINITY;
              cls = screen_fp32_delta_enclose(lg, lh, rh, tot_g, dn, eg, ehl, ehr,
                                              mcw, lam, k_rej, true, true, lo, hi);
              if (cls == kScreenValid) lane_lo = max(lane_lo, lo);
            }
            if (dir) { b_cls = cls; b_hi = hi; } else { f_cls = cls; f_hi = hi; }
          }
          float chunk_lo = simd_max(lane_lo);
          if (chunk_lo > best_lower) {
            best_lower = chunk_lo;
            if (best_lower > -INFINITY) {
              cutoff = max(cutoff, screen_safe_cutoff(best_lower));
              k_rej = screen_fp32_delta_k(dn, cutoff);
            }
          }
          for (uint dir = 0u; dir < (Dense ? 1u : 2u); ++dir) {
            if (dir && !has_missing) break;
            uint cls = dir ? b_cls : f_cls;
            float hi = dir ? b_hi : f_hi;
            bool surv = (cls == kScreenUncertain) || (cls == kScreenValid && hi >= cutoff);
            uint mask = uint(simd_vote::vote_t(simd_ballot(surv)));
            if (mask)
              screen_fp32_compact(mask, bin | (dir ? 0x100u : 0u), cls, hi,
                                  cutoff, lane, held_entry, held_hi, surv_n, overflow);
          }
        }
      }
      if (materialize && !Dense && count < p.bins) {
        for (uint b = count + lane; b < p.bins; b += 32u) {
          hist_p[b] = FromU16
              ? screen_sub_u64_from_u16(as_type<long2>(par16_p[b]), built_p[b],
                                        count_mask, unit_h, tz_h, inv_odd_h)
              : (par_p[b] - built_p[b]);
        }
      }
      already_materialized = materialize;
      bool present_ok = true;
      if (!Dense && !have_true_present) {
        ulong true_pres_u64 = screen_broadcast_u64(screen_prefix_u64(present_u64_part, lane), 31u);
        long2 true_present = screen_unpack_u64(true_pres_u64, count_mask, unit_h);
        present_ok = (true_present.x == assumed_present.x && true_present.y == assumed_present.y);
        if (!present_ok) {
          assumed_present = true_present;
          has_missing = (total_int.x != true_present.x || total_int.y != true_present.y);
          have_true_present = true;
        }
      }
      bool fp32_post_ok = present_ok && isfinite(sum_abs_g) &&
                          (sum_abs_g <= screen_fp32_nowrap_limit(inv_g)) &&
                          isfinite(g_carry) && (c_carry == pres_cnt);
      if (fp32_post_ok) {
        float final_cutoff = max(cutoff, best_lower > -INFINITY ? screen_safe_cutoff(best_lower) : -INFINITY);
        if (node_cut_enabled) {
          uint key = observed_key;
          if (lane == 0u) {
            uint local_key = best_lower > -INFINITY ? fp32_order_key(screen_safe_cutoff(best_lower)) : 0u;
            if (local_key > key)
              key = max(local_key, atomic_fetch_max_explicit(cell, local_key, memory_order_relaxed));
            else
              key = max(key, atomic_load_explicit(cell, memory_order_relaxed));
          }
          float node_val = screen_decode_key(simd_broadcast(key, 0));
          if (node_val > -INFINITY) final_cutoff = max(final_cutoff, screen_safe_cutoff(node_val));
        }
        if (!overflow) {
          bool keep = (lane < surv_n) && (held_hi >= final_cutoff);
          uint final_survivors = simd_sum(uint(keep));
          if (!final_survivors && final_cutoff > -INFINITY) {
            if (lane == 0u) screen_store_losing(output, cand_gains, index, sp.inherit);
            return;
          }
          float2 scale = scales[p.group];
          float3 node_stats = Mode != kScreenRoot && (sp.inherit & 1u) ?
              screen_inherited_parent<Scorer>(total_int, scale, inherited + node / 2u, node & 1u) :
              screen_parent_stats<Scorer>(total_int, scale, p, bounds[node]);
          if (!final_survivors) {
            if (lane == 0u) {
              Split result = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, node_stats.x, node_stats.x, node_stats.y, node_stats.z};
              result.parent_weight = node_stats.x;
              screen_store_split(output, cand_gains, index, result, sp.inherit);
            }
            return;
          }
          // Rare (<1.5%) surviving warp (1..32 survivors): exact 1x 64-bit u64 prefix -> paired B64!
          uint keep_mask = uint(simd_vote::vote_t(simd_ballot(keep)));
          uint ksrc = lane < final_survivors ? screen_select_nth_bit(keep_mask, lane) : 0u;
          uint s_entry = simd_shuffle(held_entry, ushort(ksrc));
          uint target_bin = s_entry & 0xffu;
          bool target_rev = !Dense && ((s_entry & 0x100u) != 0u);
          uint max_bin = simd_max(lane < final_survivors ? target_bin : 0u);
          long2 s_left(0);
          ulong carry_u64 = 0ul;
          for (uint base = 0; base <= max_bin; base += 32u) {
            uint bin = base + lane;
            ulong w = 0ul;
            if (bin < count) {
              if (Mode != kScreenRoot && derived) {
                w = FromU16
                    ? screen_sub_u64_from_u16(as_type<long2>(par16_p[bin]), built_p[bin],
                                              count_mask, unit_h, tz_h, inv_odd_h)
                    : (par_p[bin] - built_p[bin]);
              } else {
                w = hist_p[bin];
              }
            }
            ulong left_u64 = carry_u64 + screen_prefix_u64(w, lane);
            carry_u64 = screen_broadcast_u64(left_u64, 31u);
            uint src = target_bin & 31u;
            ulong picked = screen_shuffle_u64(left_u64, src);
            ulong picked_w = (!Dense && has_missing) ? screen_shuffle_u64(w, src) : 0ul;
            if (lane < final_survivors && (target_bin & ~31u) == base) {
              s_left = target_rev
                  ? (total_int - (assumed_present - screen_unpack_u64(picked - picked_w, count_mask, unit_h)))
                  : screen_unpack_u64(picked, count_mask, unit_h);
            }
          }
          screen_paired_score_multi<Dense>(output, cand_gains, index, s_entry, s_left,
                                           total_int, scale, node_stats, count, feature, cuts,
                                           minima, p, final_survivors, lane, sp.inherit);
          return;
        }
      }
    }
  }

  // Ultra-rare exact fallback (!open, !screen, overflow, present mismatch): 1x u64 prefix + exact score.
  if (materialize && !already_materialized) {
    uint mat_lim = Dense ? count : max(count, p.bins);
    for (uint bin = lane; bin < mat_lim; bin += 32u) {
      hist_p[bin] = FromU16
          ? screen_sub_u64_from_u16(as_type<long2>(par16_p[bin]), built_p[bin],
                                    count_mask, unit_h, tz_h, inv_odd_h)
          : (par_p[bin] - built_p[bin]);
    }
  }
  if (!open) {
    if (node_cut_enabled) {
      uint key = observed_key;
      if (lane == 0u) key = max(key, atomic_load_explicit(cell, memory_order_relaxed));
      float node_val = screen_decode_key(simd_broadcast(key, 0));
      if (node_val > -INFINITY) cutoff = max(cutoff, screen_safe_cutoff(node_val));
    }
    if (cutoff > -INFINITY) {
      if (lane == 0u) screen_store_losing(output, cand_gains, index, sp.inherit);
      return;
    }
  } else if (!Dense && !have_true_present) {
    ulong part_u64 = 0ul;
    for (uint bin = lane; bin < count; bin += 32u) {
      ulong w = (Mode != kScreenRoot && derived)
          ? (FromU16 ? screen_sub_u64_from_u16(as_type<long2>(par16_p[bin]), built_p[bin],
                                               count_mask, unit_h, tz_h, inv_odd_h)
                     : (par_p[bin] - built_p[bin]))
          : hist_p[bin];
      part_u64 += w;
    }
    assumed_present = screen_unpack_u64(screen_broadcast_u64(screen_prefix_u64(part_u64, lane), 31u),
                                        count_mask, unit_h);
    has_missing = (total_int.x != assumed_present.x || total_int.y != assumed_present.y);
  }
  float2 scale = scales[p.group];
  float3 node_stats = Mode != kScreenRoot && (sp.inherit & 1u) ?
      screen_inherited_parent<Scorer>(total_int, scale, inherited + node / 2u, node & 1u) :
      screen_parent_stats<Scorer>(total_int, scale, p, bounds[node]);
  float w_par = node_stats.x;
  Split initial = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w_par, w_par, node_stats.y, node_stats.z};
  initial.parent_weight = w_par;
  Split best = initial;
  uint order = 0xffffffffu;
  ulong fb_carry = 0ul;
  uint fb_extent = open ? count : 0u;
  for (uint base = 0; base < fb_extent; base += 32u) {
    uint bin = base + lane;
    bool in_range = bin < fb_extent;
    ulong w = 0ul;
    if (in_range) {
      w = (Mode != kScreenRoot && derived)
          ? (FromU16 ? screen_sub_u64_from_u16(as_type<long2>(par16_p[bin]), built_p[bin],
                                               count_mask, unit_h, tz_h, inv_odd_h)
                     : (par_p[bin] - built_p[bin]))
          : hist_p[bin];
    }
    ulong left_u64 = fb_carry + screen_prefix_u64(w, lane);
    fb_carry = screen_broadcast_u64(left_u64, 31u);
    bool nonzero = (w != 0ul);
    bool f_act = in_range && (nonzero || bin == 0u);
    bool b_act = !Dense && has_missing && in_range && (nonzero || bin + 1u == count);
    for (uint dir = 0u; dir < (Dense ? 1u : 2u); ++dir) {
      bool active = dir ? b_act : f_act;
      if (active) {
        long2 lsum = dir
            ? (total_int - (assumed_present - screen_unpack_u64(left_u64 - w, count_mask, unit_h)))
            : screen_unpack_u64(left_u64, count_mask, unit_h);
        ScreenHeld held = {dir ? (bin | 0x100u) : bin, kScreenValid, 0.0f, lsum, total_int - lsum};
        screen_simd_score<Scorer, Dense>(best, order, held, initial, count, feature, scale,
                                         cuts, minima, p, sp.inherit);
      }
    }
  }
  float maximum = simd_max(best.gain);
  uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
  uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
  if (lane == winner) screen_store_split(output, cand_gains, index, best, sp.inherit);
}

// 1D multi-warp {128, 1, 1} grid helper: 4 independent warps/TG, 0 TG barriers.
// Dispatch with grid {div_up(p.nodes * p.cols, 4), 1, 1} and TG {128, 1, 1}.
inline bool screen_mw128_pair(uint tg_x, uint tid, uint nodes, uint cols, uint inherit,
                              thread uint2& pair_id, thread uint& lane) {
  uint warp_idx = tg_x * 4u + (tid >> 5);
  lane = tid & 31u;
  uint total = nodes * cols;
  if (warp_idx >= total) return false;
  if (inherit & 2u) {
    uint feat = warp_idx / nodes;
    uint node = warp_idx - feat * nodes;
    pair_id = uint2(feat, node);
  } else {
    uint node = warp_idx / cols;
    uint feat = warp_idx - node * cols;
    pair_id = uint2(feat, node);
  }
  return true;
}

#define SCREEN_SIMD_U64_SPLIT_KERNEL(name, scorer, mode, dense, from_u16) \
  kernel void name(SCREEN_SPLIT_ARGUMENTS) { \
    if (tid >= 32u) return; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    evaluate_screened_feature_simd_u64<scorer, mode, dense, from_u16, true>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, parent_histogram, subtraction, node_cut, \
        inherited, sp, pair_id, tid); \
  }

#define SCREEN_SIMD_U64_ROOT_KERNEL(name, scorer, dense) \
  kernel void name(SCREEN_ROOT_ARGUMENTS) { \
    if (tid >= 32u) return; \
    evaluate_screened_feature_simd_u64<scorer, kScreenRoot, dense, false, false>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, histogram, nullptr, nullptr, nullptr, \
        sp, id, tid); \
  }

#define SCREEN_SIMD_U64_ROOT_CUT_KERNEL(name, scorer, dense) \
  kernel void name(SCREEN_ROOT_CUT_ARGUMENTS) { \
    if (tid >= 32u) return; \
    uint2 pair_id = (sp.inherit & 2u) ? uint2(id.y, id.x) : id; \
    evaluate_screened_feature_simd_u64<scorer, kScreenRoot, dense, false, true>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, histogram, nullptr, node_cut, nullptr, \
        sp, pair_id, tid); \
  }

#define SCREEN_MW128_SPLIT_KERNEL(name, scorer, mode, dense) \
  kernel void name(SCREEN_SPLIT_ARGUMENTS) { \
    uint2 pair_id; uint lane; \
    if (!screen_mw128_pair(id.x, tid, p.nodes, p.cols, sp.inherit, pair_id, lane)) return; \
    evaluate_screened_feature_simd_fp32<scorer, mode, dense, false, false, true>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, parent_histogram, subtraction, node_cut, \
        inherited, sp, pair_id, lane); \
  }

#define SCREEN_MW128_U64_SPLIT_KERNEL(name, scorer, mode, dense, from_u16) \
  kernel void name(SCREEN_SPLIT_ARGUMENTS) { \
    uint2 pair_id; uint lane; \
    if (!screen_mw128_pair(id.x, tid, p.nodes, p.cols, sp.inherit, pair_id, lane)) return; \
    evaluate_screened_feature_simd_u64<scorer, mode, dense, from_u16, true>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, parent_histogram, subtraction, node_cut, \
        inherited, sp, pair_id, lane); \
  }

// 24 GPU-dynamic 8B packed ulong inline-B64 kernels (root, root_cut, subtracted, terminal + from_u16 transitions)
SCREEN_SIMD_U64_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_simd_u64_native, 1, true)
SCREEN_SIMD_U64_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score_simd_u64_native, 2, true)
SCREEN_SIMD_U64_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_simd_u64_missing_native, 1, false)
SCREEN_SIMD_U64_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score_simd_u64_missing_native, 2, false)
SCREEN_SIMD_U64_ROOT_CUT_KERNEL(evaluate_splits_screened_root_cut_gain_stats_simd_u64_native, 1, true)
SCREEN_SIMD_U64_ROOT_CUT_KERNEL(evaluate_splits_screened_root_cut_gain_stats_score_simd_u64_native, 2, true)
SCREEN_SIMD_U64_ROOT_CUT_KERNEL(evaluate_splits_screened_root_cut_gain_stats_simd_u64_missing_native, 1, false)
SCREEN_SIMD_U64_ROOT_CUT_KERNEL(evaluate_splits_screened_root_cut_gain_stats_score_simd_u64_missing_native, 2, false)
SCREEN_SIMD_U64_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_simd_u64_native, 1, kScreenSubtracted, true, false)
SCREEN_SIMD_U64_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_simd_u64_native, 2, kScreenSubtracted, true, false)
SCREEN_SIMD_U64_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_simd_u64_missing_native, 1, kScreenSubtracted, false, false)
SCREEN_SIMD_U64_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_simd_u64_missing_native, 2, kScreenSubtracted, false, false)
SCREEN_SIMD_U64_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_simd_u64_from_u16_native, 1, kScreenSubtracted, true, true)
SCREEN_SIMD_U64_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_simd_u64_from_u16_native, 2, kScreenSubtracted, true, true)
SCREEN_SIMD_U64_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_simd_u64_from_u16_missing_native, 1, kScreenSubtracted, false, true)
SCREEN_SIMD_U64_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_simd_u64_from_u16_missing_native, 2, kScreenSubtracted, false, true)
SCREEN_SIMD_U64_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_simd_u64_native, 1, kScreenTerminal, true, false)
SCREEN_SIMD_U64_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_simd_u64_native, 2, kScreenTerminal, true, false)
SCREEN_SIMD_U64_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_simd_u64_missing_native, 1, kScreenTerminal, false, false)
SCREEN_SIMD_U64_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_simd_u64_missing_native, 2, kScreenTerminal, false, false)
SCREEN_SIMD_U64_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_simd_u64_from_u16_native, 1, kScreenTerminal, true, true)
SCREEN_SIMD_U64_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_simd_u64_from_u16_native, 2, kScreenTerminal, true, true)
SCREEN_SIMD_U64_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_simd_u64_from_u16_missing_native, 1, kScreenTerminal, false, true)
SCREEN_SIMD_U64_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_simd_u64_from_u16_missing_native, 2, kScreenTerminal, false, true)

// Multi-warp {128, 1, 1} (4 independent warps/TG) entry points for large grids (d >= 5)
SCREEN_MW128_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_simd_native_mw128, 2, kScreenSubtracted, true)
SCREEN_MW128_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_simd_missing_native_mw128, 2, kScreenSubtracted, false)
SCREEN_MW128_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_simd_native_mw128, 2, kScreenTerminal, true)
SCREEN_MW128_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_simd_missing_native_mw128, 2, kScreenTerminal, false)
SCREEN_MW128_U64_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_simd_u64_native_mw128, 2, kScreenSubtracted, true, false)
SCREEN_MW128_U64_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_simd_u64_missing_native_mw128, 2, kScreenSubtracted, false, false)
SCREEN_MW128_U64_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_simd_u64_native_mw128, 2, kScreenTerminal, true, false)
SCREEN_MW128_U64_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_simd_u64_missing_native_mw128, 2, kScreenTerminal, false, false)
SCREEN_MW128_U64_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_simd_u64_from_u16_native_mw128, 2, kScreenSubtracted, true, true)
SCREEN_MW128_U64_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_simd_u64_from_u16_missing_native_mw128, 2, kScreenSubtracted, false, true)
SCREEN_MW128_U64_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_simd_u64_from_u16_native_mw128, 2, kScreenTerminal, true, true)
SCREEN_MW128_U64_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_simd_u64_from_u16_missing_native_mw128, 2, kScreenTerminal, false, true)

#undef SCREEN_MW128_U64_SPLIT_KERNEL
#undef SCREEN_MW128_SPLIT_KERNEL
#undef SCREEN_SIMD_U64_ROOT_CUT_KERNEL
#undef SCREEN_SIMD_U64_ROOT_KERNEL
#undef SCREEN_SIMD_U64_SPLIT_KERNEL

#undef SCREEN_ONLY_CSR_MASKED_KERNEL
#undef SCREEN_ONLY_U64_ROOT_KERNEL
#undef SCREEN_ONLY_U64_SPLIT_KERNEL
#undef SCREEN_ONLY_ROOT_KERNEL
#undef SCREEN_ONLY_SPLIT_KERNEL
#undef SCREEN_ONLY_ROOT_ARGUMENTS
#undef SCREEN_ONLY_SPLIT_ARGUMENTS

#undef SCREEN_SIMD_ROOT_CUT_KERNEL
#undef SCREEN_ROOT_CUT_KERNEL
#undef SCREEN_ROOT_CUT_ARGUMENTS
#undef SCREEN_SIMD_ROOT_NATIVE_KERNEL
#undef SCREEN_SIMD_ROOT_KERNEL
#undef SCREEN_SIMD_SPLIT_NATIVE_KERNEL
#undef SCREEN_SIMD_SPLIT_FP32_IMPL
#undef SCREEN_SIMD_SPLIT_KERNEL
#undef SCREEN_SIMD_SPLIT_IMPL
#undef SCREEN_ROOT_NATIVE_KERNEL
#undef SCREEN_ROOT_KERNEL
#undef SCREEN_ROOT_ARGUMENTS
#undef SCREEN_SPLIT_NATIVE_KERNEL
#undef SCREEN_SPLIT_KERNEL
#undef SCREEN_SPLIT_ARGUMENTS
#undef SCREEN_SPLIT_STORAGE
