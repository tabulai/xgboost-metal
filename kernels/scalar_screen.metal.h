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
  lo = screen_down_positive(gain * (1 - 0x1p-16f), 1);
  hi = screen_up_positive(gain * (1 + 0x1p-16f), 1);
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

// Tight +-2^-22 + cancellation-free Delta = G_L*D_R - G_R*D_L candidate enclosure
// (zero binary64). Intersects the standard +-2^-22 bound with the exact algebraic
// identity Gain = (Delta^2 - lambda*(G_L^2*D_R + G_R^2*D_L)) / (D_L*D_R*D_P),
// eliminating catastrophic cancellation when parent_gain >> split_gain.
__attribute__((noinline))
static uint screen_candidate_tight(long2 left, long2 right, float2 scale, float parent_lo,
                                   float parent_hi, constant SplitParams& p,
                                   thread float& lo, thread float& hi) {
  if (left.y <= 0 || right.y <= 0) return kScreenInvalid;
  float lh_lo, lh_hi, rh_lo, rh_hi;
  if (!screen_statistic(left.y, scale.y, lh_lo, lh_hi)) return kScreenUncertain;
  float minimum = fabs(p.min_child_weight);
  if (lh_hi < minimum) return kScreenInvalid;
  if (!screen_statistic(right.y, scale.y, rh_lo, rh_hi)) return kScreenUncertain;
  if (rh_hi < minimum) return kScreenInvalid;
  if (!(lh_lo >= minimum && rh_lo >= minimum)) return kScreenUncertain;
  float a_lo, a_hi, b_lo, b_hi;
  if (!screen_gain(left.x, scale.x, lh_lo, lh_hi, p, a_lo, a_hi) ||
      !screen_gain(right.x, scale.x, rh_lo, rh_hi, p, b_lo, b_hi))
    return kScreenUncertain;
  float sum_lo = screen_down(a_lo + b_lo), sum_hi = screen_up(a_hi + b_hi);
  lo = screen_down(sum_lo - parent_hi);
  hi = screen_up(sum_hi - parent_lo);

  long2 total = left + right;
  bool x_no_wrap = ((left.x ^ total.x) & (right.x ^ total.x)) >= 0;
  float lambda = p.reg_lambda;
  if (x_no_wrap && total.y > 0 && lambda >= 0.0f && lambda <= 0x1p30f &&
      sum_hi <= 0x1p60f && parent_hi <= 0x1p60f) {
    float lg_lo = 0, lg_hi = 0, rg_lo = 0, rg_hi = 0;
    if (screen_statistic(left.x, scale.x, lg_lo, lg_hi) &&
        screen_statistic(right.x, scale.x, rg_lo, rg_hi)) {
      float dL_lo = screen_down(lh_lo + lambda), dL_hi = screen_up(lh_hi + lambda);
      float dR_lo = screen_down(rh_lo + lambda), dR_hi = screen_up(rh_hi + lambda);
      float dP_lo = screen_down(max(0.0f, screen_down(lh_lo + rh_lo)) + lambda);
      float dP_hi = screen_up(screen_up(lh_hi + rh_hi) + lambda);
      if (dL_lo >= 0x1p-30f && dL_hi <= 0x1p30f &&
          dR_lo >= 0x1p-30f && dR_hi <= 0x1p30f &&
          dP_lo >= 0x1p-30f && dP_hi <= 0x1p30f &&
          fabs(lg_lo) <= 0x1p30f && fabs(lg_hi) <= 0x1p30f &&
          fabs(rg_lo) <= 0x1p30f && fabs(rg_hi) <= 0x1p30f) {
        float p1_lo = left.x ? screen_down(lg_lo * (lg_lo >= 0.0f ? dR_lo : dR_hi)) : 0.0f;
        float p1_hi = left.x ? screen_up(lg_hi * (lg_hi >= 0.0f ? dR_hi : dR_lo)) : 0.0f;
        float p2_lo = right.x ? screen_down(rg_lo * (rg_lo >= 0.0f ? dL_lo : dL_hi)) : 0.0f;
        float p2_hi = right.x ? screen_up(rg_hi * (rg_hi >= 0.0f ? dL_hi : dL_lo)) : 0.0f;
        float delta_lo = screen_down(p1_lo - p2_hi);
        float delta_hi = screen_up(p1_hi - p2_lo);
        float abs_hi = max(fabs(delta_lo), fabs(delta_hi));
        float abs_lo = delta_lo > 0.0f ? delta_lo : (delta_hi < 0.0f ? -delta_hi : 0.0f);
        if (abs_hi <= 0x1p60f) {
          float sq_hi = abs_hi > 0.0f ? screen_up(abs_hi * abs_hi) : 0.0f;
          float sq_lo = abs_lo >= 0x1p-50f ? max(0.0f, screen_down(abs_lo * abs_lo)) : 0.0f;
          float den_lo = screen_down_positive(screen_down_positive(dL_lo * dR_lo, 1) * dP_lo, 1);
          float den_hi = screen_up_positive(screen_up_positive(dL_hi * dR_hi, 1) * dP_hi, 1);
          if (den_lo >= 0x1p-100f && den_hi <= 0x1p100f) {
            float q_hi = sq_hi / den_lo;
            if (q_hi <= 0x1p100f) {
              float t1_hi = q_hi >= 0x1p-99f ? screen_up_positive(q_hi, 4) : 0x1p-98f;
              float q_lo = sq_lo > 0.0f ? (sq_lo / den_hi) : 0.0f;
              float t1_lo = q_lo >= 0x1p-99f ? screen_down_positive(q_lo, 4) : 0.0f;
              float reg_lo = 0.0f, reg_hi = 0.0f;
              bool reg_ok = true;
              if (lambda > 0.0f) {
                float r_num_hi = screen_up(lambda * sum_hi);
                float r_hi = r_num_hi / dP_lo;
                if (r_hi <= 0x1p100f) {
                  reg_hi = r_hi >= 0x1p-99f ? screen_up_positive(r_hi, 4) : 0x1p-98f;
                  float r_num_lo = screen_down(lambda * max(sum_lo, 0.0f));
                  float r_lo = r_num_lo > 0.0f ? (r_num_lo / dP_hi) : 0.0f;
                  reg_lo = r_lo >= 0x1p-99f ? screen_down_positive(r_lo, 4) : 0.0f;
                } else {
                  reg_ok = false;
                }
              }
              if (reg_ok) {
                float eps64 = screen_up(max(sum_hi, parent_hi) * 0x1p-44f);
                float d_lo = screen_down(screen_down(t1_lo - reg_hi) - eps64);
                float d_hi = screen_up(screen_up(t1_hi - reg_lo) + eps64);
                if (isfinite(d_lo) && isfinite(d_hi)) {
                  lo = max(lo, d_lo);
                  hi = min(hi, d_hi);
                }
              }
            }
          }
        }
      }
    }
  }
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
          // A 2^-16 relative allowance covers both input conversions, the
          // products, sum, native division, and exact scorer's roundings.
          if (screen_native_quotient(num, den, gain)) {
            // FMA rounds each endpoint just once. The outward step also
            // covers a subnormal difference after cancellation.
            lo = screen_down(fma(gain, 1 - 0x1p-16f, -parent_hi));
            hi = screen_up(fma(gain, 1 + 0x1p-16f, -parent_lo));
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
  ulong fraction = quotient_digits<5>(d, r);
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
// scores in a single pass through the software divider. Even lanes retain
// the original forward/backward ordering for the final tie break.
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
    }
    screen_store_split(output, cand_gains, index, best, inherit);
  }
}

template <uint Scorer, uint Mode, bool Dense = false, bool FastBounds = Dense>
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
  bool node_cut_enabled = Mode != kScreenRoot && sp.node_cut;
  device atomic_uint* cell = node_cut_enabled ? node_cut + sp.cut_offset + node : node_cut;
  if (tid == 0) {
    atomic_store_explicit(survivor_count, 0u, memory_order_relaxed);
    bounded[2] = node_cut_enabled ? atomic_load_explicit(cell, memory_order_relaxed) : 0u;
  }
  float2 scale = scales[p.group];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  long2 present;
  long2 preceding = histogram_group_scan(group_sums, group, lane, present);
  long2 total_int = Mode != kScreenRoot ? node_sums[node] :
      csr_missing ? screen_root_total(scales, p) :
      Dense ? present : present + screen_load_bin(histogram, offset + ulong(p.bins) * 4);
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
  ScreenDeltaNode dn{0, 0, 0, 0, 0};
  bool screen = !(as_type<uint>(p.reg_alpha) & 0x7fffffffu) &&
                !(as_type<uint>(p.max_delta_step) & 0x7fffffffu) && isfinite(p.reg_lambda) &&
                monotone[feature] == 0 && as_type<uint>(node_bounds.x) == 0xff800000u &&
                as_type<uint>(node_bounds.y) == 0x7f800000u &&
                screen_prepare_delta_node<FastBounds>(total_int, scale, fs, p, parent_lo, parent_hi, dn);
  uint pre_key = (Mode != kScreenRoot && sp.node_cut) ? bounded[2] : 0u;
  float pre_cutoff = pre_key ? screen_safe_cutoff(screen_decode_key(pre_key)) : -INFINITY;
  float k_rej = (Mode != kScreenRoot && screen) ? screen_delta_reject_k(dn, pre_cutoff) : 0.0f;
  uint forward_class = kScreenInvalid, backward_class = kScreenInvalid;
  float forward_hi = 0, backward_hi = 0, lower = -INFINITY;
  if (forward) {
    float lo = 0, hi = 0;
    forward_class = screen ? screen_candidate_delta<FastBounds>(left, total_int - left, total_int, scale, fs, dn, parent_lo, parent_hi, p, lo, hi, k_rej) :
                             kScreenUncertain;
    if (forward_class == kScreenValid) { forward_hi = hi; lower = lo; }
  }
  if (backward) {
    float lo = 0, hi = 0;
    long2 right = present - (left - value);
    backward_class = screen ? screen_candidate_delta<FastBounds>(total_int - right, right, total_int, scale, fs, dn, parent_lo, parent_hi, p, lo, hi, k_rej) :
                              kScreenUncertain;
    if (backward_class == kScreenValid) { backward_hi = hi; lower = max(lower, lo); }
  }
  float simd_lower = simd_max(lower);
  if (lane == 0) group_lower[group] = simd_lower;
  threadgroup_barrier(mem_flags::mem_threadgroup);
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
    uint4 local(uint(forward) + uint(backward),
                uint(forward_class == kScreenValid) + uint(backward_class == kScreenValid),
                uint(forward_class == kScreenUncertain) + uint(backward_class == kScreenUncertain), mine);
    uint4 totals = simd_sum(local);
    if (lane == 0)
      for (uint k = 0; k < 4; ++k) atomic_fetch_add_explicit(statistics + k, totals[k], memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint survivor_total = atomic_load_explicit(survivor_count, memory_order_relaxed);
  if (!FastBounds && sp.statistics && tid == 0) {
    atomic_fetch_add_explicit(statistics + 4, 1u, memory_order_relaxed);
    if (survivor_total) atomic_fetch_add_explicit(statistics + 5, 1u, memory_order_relaxed);
  }
  bool certified = bounded[1] != 0;
  if (!survivor_total && certified) {
    if (tid == 0) screen_store_losing(output, cand_gains, index, sp.inherit);
    return;
  }
  // The survivor queue is compact. When it fits in one SIMD group the
  // remaining groups can retire without the final two election barriers.
  bool single = survivor_total <= 32;
  if (single && group) return;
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
          bool PackCsr = false>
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
  bool node_cut_enabled = Mode != kScreenRoot && sp.node_cut;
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
  ScreenDeltaNode dn{0, 0, 0, 0, 0};
  bool screen = open && !(as_type<uint>(p.reg_alpha) & 0x7fffffffu) &&
                !(as_type<uint>(p.max_delta_step) & 0x7fffffffu) && isfinite(p.reg_lambda) &&
                monotone[feature] == 0 && as_type<uint>(node_bounds.x) == 0xff800000u &&
                as_type<uint>(node_bounds.y) == 0x7f800000u &&
                screen_prepare_delta_node<FastBounds>(total_int, scale, fs, p, parent_lo, parent_hi, dn);
  float k_rej = screen ? screen_delta_reject_k(dn, cutoff) : 0.0f;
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
      f_class = screen ? screen_candidate_delta<FastBounds>(left, total_int - left, total_int, scale, fs, dn, parent_lo, parent_hi, p, lo, hi, k_rej)
                       : kScreenUncertain;
      if (f_class == kScreenValid) { f_hi = hi; lane_lo = lo; }
    }
    long2 b_right(0);
    if (backward) {
      float lo = 0, hi = 0;
      b_right = assumed_present - (left - v);
      b_class = screen ? screen_candidate_delta<FastBounds>(total_int - b_right, b_right, total_int, scale, fs, dn, parent_lo, parent_hi, p, lo, hi, k_rej)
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
        if (screen) k_rej = screen_delta_reject_k(dn, cutoff);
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
          if (screen_candidate_delta<FastBounds>(left, total_int - left, total_int, scale, fs, dn, parent_lo, parent_hi, p, lo, hi) == kScreenValid)
            best_lower = max(best_lower, lo);
        }
        if (backward && screen) {
          long2 right = true_present - (left - v);
          if (screen_candidate_delta<FastBounds>(total_int - right, right, total_int, scale, fs, dn, parent_lo, parent_hi, p, lo, hi) == kScreenValid)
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
  // L1-resident histogram bins, scoring surviving candidates via a single call site.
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
  float fb_k_rej = screen ? screen_delta_reject_k(dn, final_cutoff) : 0.0f;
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
      f_cls = screen ? screen_candidate_delta<FastBounds>(left, total_int - left, total_int, scale, fs, dn, parent_lo, parent_hi, p, lo, hi, fb_k_rej)
                     : kScreenUncertain;
      f_surv = (f_cls == kScreenUncertain) || (f_cls == kScreenValid && hi >= final_cutoff);
    }
    long2 b_right(0);
    if (backward) {
      float lo = 0, hi = 0;
      b_right = assumed_present - (left - v);
      b_cls = screen ? screen_candidate_delta<FastBounds>(total_int - b_right, b_right, total_int, scale, fs, dn, parent_lo, parent_hi, p, lo, hi, fb_k_rej)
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
    evaluate_screened_feature<scorer, mode, dense, fast_bounds>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, parent_histogram, subtraction, node_cut, statistics, \
        inherited, sp, id, tid, sums, prefixes, lower, bounded, survivors, &survivor_count, choices, parent); \
  }

SCREEN_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain, 0, kScreenSubtracted, false, false)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats, 1, kScreenSubtracted, false, false)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score, 2, kScreenSubtracted, false, false)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain, 0, kScreenTerminal, false, false)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats, 1, kScreenTerminal, false, false)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score, 2, kScreenTerminal, false, false)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_missing_native, 1, kScreenSubtracted, false, true)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_missing_native, 2, kScreenSubtracted, false, true)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_missing_native, 1, kScreenTerminal, false, true)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_missing_native, 2, kScreenTerminal, false, true)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_native, 1, kScreenSubtracted, true, true)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_native, 2, kScreenSubtracted, true, true)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_native, 1, kScreenTerminal, true, true)
SCREEN_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_native, 2, kScreenTerminal, true, true)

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

SCREEN_ROOT_KERNEL(evaluate_splits_screened_root_gain, 0, false, false)
SCREEN_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats, 1, false, false)
SCREEN_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score, 2, false, false)
SCREEN_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_missing_native, 1, false, true)
SCREEN_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score_missing_native, 2, false, true)
SCREEN_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_native, 1, true, true)
SCREEN_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score_native, 2, true, true)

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
SCREEN_SIMD_SPLIT_IMPL(evaluate_splits_screened_subtracted_csr, 2, kScreenSubtracted, false, true, true)
SCREEN_SIMD_SPLIT_IMPL(evaluate_splits_screened_terminal_csr, 2, kScreenTerminal, false, true, true)
#define SCREEN_SIMD_SPLIT_KERNEL(name, scorer, mode, dense, fast_bounds) \
  SCREEN_SIMD_SPLIT_IMPL(name, scorer, mode, dense, fast_bounds, false)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_simd, 0, kScreenSubtracted, false, false)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_simd, 1, kScreenSubtracted, false, false)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_simd, 2, kScreenSubtracted, false, false)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_simd, 0, kScreenTerminal, false, false)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_simd, 1, kScreenTerminal, false, false)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_simd, 2, kScreenTerminal, false, false)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_simd_missing_native, 1, kScreenSubtracted, false, true)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_simd_missing_native, 1, kScreenTerminal, false, true)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_simd_missing_native, 2, kScreenSubtracted, false, true)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_simd_missing_native, 2, kScreenTerminal, false, true)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_simd_native, 1, kScreenSubtracted, true, true)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_simd_native, 1, kScreenTerminal, true, true)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_simd_native, 2, kScreenSubtracted, true, true)
SCREEN_SIMD_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_simd_native, 2, kScreenTerminal, true, true)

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
    evaluate_screened_feature_simd<scorer, mode, dense, true, true>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, parent_histogram, subtraction, node_cut, statistics, \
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
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_simd, 0, false, false)
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_simd, 1, false, false)
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score_simd, 2, false, false)
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_simd_missing_native, 1, false, true)
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score_simd_missing_native, 2, false, true)
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_simd_native, 1, true, true)
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score_simd_native, 2, true, true)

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
inline void screen_simd_eval_delta_chunk(
    uint bin, long2 v, bool in_range, uint count, bool screen, bool has_missing,
    long2 total_int, long2 assumed_present, float2 scale, ScreenFastScale fs,
    ScreenDeltaNode dn, constant SplitParams& p, uint lane,
    thread long2& carry, thread float& best_lower, thread float& cutoff, thread float& k_rej,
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
    f_class = screen ? screen_candidate_delta<true>(left, total_int - left, total_int, scale, fs, dn,
                                                    0.0f, 0.0f, p, lo, hi, k_rej)
                     : kScreenUncertain;
    if (f_class == kScreenValid) { f_hi = hi; lane_lo = lo; }
  }
  long2 b_right(0);
  if (backward) {
    float lo = 0, hi = 0;
    b_right = assumed_present - (left - v);
    b_class = screen ? screen_candidate_delta<true>(total_int - b_right, b_right, total_int, scale, fs, dn,
                                                    0.0f, 0.0f, p, lo, hi, k_rej)
                     : kScreenUncertain;
    if (b_class == kScreenValid) { b_hi = hi; lane_lo = max(lane_lo, lo); }
  }
  float chunk_lo = simd_max(lane_lo);
  if (chunk_lo > best_lower) {
    best_lower = chunk_lo;
    if (best_lower > -INFINITY) {
      cutoff = max(cutoff, screen_safe_cutoff(best_lower));
      if (screen) k_rej = screen_delta_reject_k(dn, cutoff);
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
    float2 node_bounds, ScreenDeltaNode dn,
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
            screen_candidate_delta<true>(left, total_int - left, total_int, scale, fs, dn, 0.0f, 0.0f, p, lo, hi) == kScreenValid)
          best_lower = max(best_lower, lo);
        if (backward && screen) {
          long2 right = true_present - (left - v);
          if (screen_candidate_delta<true>(total_int - right, right, total_int, scale, fs, dn, 0.0f, 0.0f, p, lo, hi) == kScreenValid)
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
  float fb_k_rej = screen ? screen_delta_reject_k(dn, final_cutoff) : 0.0f;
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
    if (forward) {
      float lo = 0, hi = 0;
      uint cls = screen ? screen_candidate_delta<true>(left, total_int - left, total_int, scale, fs, dn,
                                                       0.0f, 0.0f, p, lo, hi, fb_k_rej)
                        : kScreenUncertain;
      f_surv = (cls == kScreenUncertain) || (cls == kScreenValid && hi >= final_cutoff);
    }
    long2 b_right(0);
    if (backward) {
      float lo = 0, hi = 0;
      b_right = assumed_present - (left - v);
      uint cls = screen ? screen_candidate_delta<true>(total_int - b_right, b_right, total_int, scale, fs, dn,
                                                       0.0f, 0.0f, p, lo, hi, fb_k_rej)
                        : kScreenUncertain;
      b_surv = (cls == kScreenUncertain) || (cls == kScreenValid && hi >= final_cutoff);
    }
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
  float plo = 0, phi = 0;
  ScreenDeltaNode dn_b{0, 0, 0, 0, 0}, dn_d{0, 0, 0, 0, 0};
  bool screen_b = open_b && common_elig &&
                  as_type<uint>(bounds_b.x) == 0xff800000u && as_type<uint>(bounds_b.y) == 0x7f800000u &&
                  screen_prepare_delta_node<true>(total_b, scale, fs, p, plo, phi, dn_b);
  bool screen_d = open_d && common_elig &&
                  as_type<uint>(bounds_d.x) == 0xff800000u && as_type<uint>(bounds_d.y) == 0x7f800000u &&
                  screen_prepare_delta_node<true>(total_d, scale, fs, p, plo, phi, dn_d);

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
  float k_rej_b = screen_b ? screen_delta_reject_k(dn_b, cut_b) : 0.0f;
  float k_rej_d = screen_d ? screen_delta_reject_k(dn_d, cut_d) : 0.0f;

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
        screen_simd_eval_delta_chunk<false>(
            bin, v, in, count, screen_b, has_miss_b, total_b, pres_b, scale, fs, dn_b, p, lane,
            cy_b, bl_b, cut_b, k_rej_b, he_b, hh_b, hl_b, sn_b, ov_b);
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
        screen_simd_eval_delta_chunk<false>(
            bin, v, in, count, screen_d, has_miss_d, total_d, pres_d, scale, fs, dn_d, p, lane,
            cy_d, bl_d, cut_d, k_rej_d, he_d, hh_d, hl_d, sn_d, ov_d);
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
          screen_simd_eval_delta_chunk<Dense>(
              bin, in ? bv : long2(0), in, count, screen_b, has_miss_b, total_b, pres_b, scale, fs, dn_b, p, lane,
              cy_b, bl_b, cut_b, k_rej_b, he_b, hh_b, hl_b, sn_b, ov_b);
        }
      }
      if (open_d) {
        uint nz = uint(simd_vote::vote_t(simd_ballot(dv.x != 0 || dv.y != 0)));
        if (nz || base == 0 || (!Dense && has_miss_d && base + 32 >= count)) {
          screen_simd_eval_delta_chunk<Dense>(
              bin, in ? dv : long2(0), in, count, screen_d, has_miss_d, total_d, pres_d, scale, fs, dn_d, p, lane,
              cy_d, bl_d, cut_d, k_rej_d, he_d, hh_d, hl_d, sn_d, ov_d);
        }
      }
    }
  }

  screen_simd_finalize_sibling<Scorer, Mode, Dense>(
      histogram, parent_histogram, cuts, minima, output, cand_gains, node_cut, inherited, p, sp,
      node_b, feature, count, false, open_b, screen_b, has_miss_b,
      built_offset, parent_offset, built_offset,
      total_b, pres_b, cy_b, scale, fs, bounds_b, dn_b,
      init_cut_b, obs_b, bl_b, cut_b, he_b, hh_b, hl_b, sn_b, ov_b, lane);
  screen_simd_finalize_sibling<Scorer, Mode, Dense>(
      histogram, parent_histogram, cuts, minima, output, cand_gains, node_cut, inherited, p, sp,
      node_d, feature, count, true, open_d, screen_d, has_miss_d,
      derived_offset, parent_offset, built_offset,
      total_d, pres_d, cy_d, scale, fs, bounds_d, dn_d,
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

// Low-barrier 128-thread (4 warps x 2 contiguous 32-bin chunks) shallow split kernel
// for depths 0..2: 2 barriers and 880B TG SRAM on the common path (<=32 survivors).
template <uint Scorer, uint Mode, bool Dense>
inline void evaluate_screened_feature_shallow128(
    device uint* histogram, device const float2* scales,
    device const float* cuts, device const uint* counts, device const float* minima,
    device const int* monotone, device const float2* bounds, device const uchar* allowed,
    device Split* output, device float* cand_gains, device const long2* node_sums, constant SplitParams& p,
    device const uint* parent_histogram, device const HistSubtract* subtraction,
    device atomic_uint* node_cut, device const Split* inherited,
    constant ScreenParams& sp, uint2 id, uint tid,
    threadgroup long2* group_sums, threadgroup float* group_lower, threadgroup uint* bounded,
    threadgroup ushort* surv_entry, threadgroup float* surv_hi, threadgroup long2* surv_left,
    threadgroup atomic_uint* surv_count, threadgroup uint* choices, threadgroup uint* parent) {
  if (id.x >= p.cols || id.y >= p.nodes || tid >= 128u) return;
  uint lane = tid & 31u, group = tid >> 5;
  uint feature = id.x, node = id.y, count = counts[feature];
  uint bin0 = group * 64u + lane, bin1 = bin0 + 32u;
  bool csr_missing = !Dense && (sp.inherit & kScreenCsrMissing);
  ulong index = ulong(node) * p.cols + feature;
  ulong offset = index * (p.bins + 1u) * 4ul;
  long2 v0(0), v1(0);
  if (Mode != kScreenRoot) {
    HistSubtract task = subtraction[node / 2u];
    bool derived = node == task.other;
    if (derived) {
      ulong entries = ulong(p.cols) * (p.bins + 1u);
      ulong feat_off = ulong(feature) * (p.bins + 1u);
      ulong p_off = (ulong(task.parent) * entries + feat_off) * 4ul;
      ulong b_off = (ulong(task.built) * entries + feat_off) * 4ul;
      ulong o_off = (ulong(task.other) * entries + feat_off) * 4ul;
      if (Mode == kScreenSubtracted) {
        if (bin0 < p.bins) {
          ulong w0 = ulong(bin0) * 4ul;
          long2 s0 = screen_load_bin(parent_histogram, p_off + w0) - screen_load_bin(histogram, b_off + w0);
          *reinterpret_cast<device uint4*>(histogram + o_off + w0) = as_type<uint4>(s0);
          if (bin0 < count) v0 = s0;
        }
        if (bin1 < p.bins) {
          ulong w1 = ulong(bin1) * 4ul;
          long2 s1 = screen_load_bin(parent_histogram, p_off + w1) - screen_load_bin(histogram, b_off + w1);
          *reinterpret_cast<device uint4*>(histogram + o_off + w1) = as_type<uint4>(s1);
          if (bin1 < count) v1 = s1;
        }
        if (tid == 0 && !csr_missing) {
          ulong mw = ulong(p.bins) * 4ul;
          long2 miss = Dense ? long2(0) :
              screen_load_bin(parent_histogram, p_off + mw) - screen_load_bin(histogram, b_off + mw);
          *reinterpret_cast<device uint4*>(histogram + o_off + mw) = as_type<uint4>(miss);
        }
      } else {
        if (bin0 < count) {
          ulong w0 = ulong(bin0) * 4ul;
          v0 = screen_load_bin(parent_histogram, p_off + w0) - screen_load_bin(histogram, b_off + w0);
        }
        if (bin1 < count) {
          ulong w1 = ulong(bin1) * 4ul;
          v1 = screen_load_bin(parent_histogram, p_off + w1) - screen_load_bin(histogram, b_off + w1);
        }
      }
    } else {
      if (bin0 < count) v0 = screen_load_bin(histogram, offset + ulong(bin0) * 4ul);
      if (bin1 < count) v1 = screen_load_bin(histogram, offset + ulong(bin1) * 4ul);
    }
  } else {
    if (bin0 < count) v0 = screen_load_bin(histogram, offset + ulong(bin0) * 4ul);
    if (bin1 < count) v1 = screen_load_bin(histogram, offset + ulong(bin1) * 4ul);
  }
  long2 p0 = histogram_prefix(v0, lane);
  long2 s0 = histogram_broadcast(p0, 31);
  long2 p1 = s0 + histogram_prefix(v1, lane);
  if (lane == 31u) group_sums[group] = p1;
  bool node_cut_enabled = Mode != kScreenRoot && sp.node_cut;
  device atomic_uint* cell = node_cut_enabled ? node_cut + sp.cut_offset + node : node_cut;
  if (tid == 0) {
    atomic_store_explicit(surv_count, 0u, memory_order_relaxed);
    bounded[2] = node_cut_enabled ? atomic_load_explicit(cell, memory_order_relaxed) : 0u;
  }
  float2 scale = scales[p.group];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  long2 gpart = (lane && lane <= 4u) ? group_sums[lane - 1u] : long2(0);
  long2 gscan = histogram_prefix(gpart, lane);
  long2 present = histogram_broadcast(gscan, 4);
  long2 preceding = histogram_broadcast(gscan, group);
  long2 left0 = preceding + p0, left1 = preceding + p1;
  long2 total_int = Mode != kScreenRoot ? node_sums[node] :
      csr_missing ? screen_root_total(scales, p) :
      Dense ? present : present + screen_load_bin(histogram, offset + ulong(p.bins) * 4ul);
  long2 missing = Dense ? long2(0) : (total_int - present);
  if (Mode != kScreenTerminal && csr_missing && tid == 0)
    *reinterpret_cast<device long2*>(histogram + offset + ulong(p.bins) * 4ul) = missing;

  bool feat_open = allowed[index] != 0;
  bool has_missing = !Dense && (missing.x != 0 || missing.y != 0);
  float2 node_bounds = bounds[node];
  ScreenFastScale fs = make_screen_fast_scale(scale, p);
  float plo = 0, phi = 0;
  ScreenDeltaNode dn{0, 0, 0, 0, 0};
  bool screen = feat_open && !(as_type<uint>(p.reg_alpha) & 0x7fffffffu) &&
                !(as_type<uint>(p.max_delta_step) & 0x7fffffffu) && isfinite(p.reg_lambda) &&
                monotone[feature] == 0 && as_type<uint>(node_bounds.x) == 0xff800000u &&
                as_type<uint>(node_bounds.y) == 0x7f800000u &&
                screen_prepare_delta_node<true>(total_int, scale, fs, p, plo, phi, dn);
  uint pre_key = (Mode != kScreenRoot && sp.node_cut) ? bounded[2] : 0u;
  float pre_cutoff = pre_key ? screen_safe_cutoff(screen_decode_key(pre_key)) : -INFINITY;
  float k_rej = (Mode != kScreenRoot && screen) ? screen_delta_reject_k(dn, pre_cutoff) : 0.0f;

  uint cls[4] = {kScreenInvalid, kScreenInvalid, kScreenInvalid, kScreenInvalid};
  float hi_v[4] = {0, 0, 0, 0};
  long2 cand_l[4] = {left0, long2(0), left1, long2(0)};
  ushort cand_e[4] = {ushort(bin0), ushort(bin0 | 0x100u), ushort(bin1), ushort(bin1 | 0x100u)};
  bool act[4] = {false, false, false, false};
  if (feat_open) {
    bool nz0 = v0.x != 0 || v0.y != 0, nz1 = v1.x != 0 || v1.y != 0;
    act[0] = bin0 < count && (nz0 || bin0 == 0);
    act[2] = bin1 < count && (nz1 || bin1 == 0);
    if (has_missing) {
      act[1] = bin0 < count && (nz0 || bin0 + 1u == count);
      act[3] = bin1 < count && (nz1 || bin1 + 1u == count);
      cand_l[1] = total_int - (present - (left0 - v0));
      cand_l[3] = total_int - (present - (left1 - v1));
    }
  }
  float lane_lo = -INFINITY;
  #pragma unroll
  for (uint k = 0; k < 4u; ++k) {
    if (Dense && (k & 1u)) continue;
    if (act[k]) {
      float lo = 0, hi = 0;
      cls[k] = screen ? screen_candidate_delta<true>(cand_l[k], total_int - cand_l[k], total_int, scale, fs, dn,
                                                     0.0f, 0.0f, p, lo, hi, k_rej)
                      : kScreenUncertain;
      if (cls[k] == kScreenValid) { hi_v[k] = hi; lane_lo = max(lane_lo, lo); }
    }
  }
  float warp_lower = simd_max(lane_lo);
  float warp_cutoff = pre_cutoff;
  if (warp_lower > -INFINITY) warp_cutoff = max(warp_cutoff, screen_safe_cutoff(warp_lower));
  bool surv[4] = {false, false, false, false};
  #pragma unroll
  for (uint k = 0; k < 4u; ++k) {
    if (Dense && (k & 1u)) continue;
    surv[k] = cls[k] == kScreenUncertain || (cls[k] == kScreenValid && hi_v[k] >= warp_cutoff);
  }
  if (lane == 0) group_lower[group] = warp_lower;
  uint mine = uint(surv[0]) + uint(surv[1]) + uint(surv[2]) + uint(surv[3]);
  uint rank = simd_prefix_exclusive_sum(mine);
  uint simd_total = simd_sum(mine);
  uint base = 0;
  if (lane == 0 && simd_total)
    base = atomic_fetch_add_explicit(surv_count, simd_total, memory_order_relaxed);
  base = simd_broadcast(base, 0) + rank;
  uint cur = base;
  #pragma unroll
  for (uint k = 0; k < 4u; ++k) {
    if (Dense && (k & 1u)) continue;
    if (surv[k]) {
      if (cur < 32u) {
        surv_entry[cur] = cand_e[k];
        surv_hi[cur] = cls[k] == kScreenUncertain ? INFINITY : hi_v[k];
        surv_left[cur] = cand_l[k];
      }
      ++cur;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint surv_total = atomic_load_explicit(surv_count, memory_order_relaxed);
  if (surv_total <= 32u) {
    if (group) return;
    float local_cutoff = simd_max(lane < 4u ? group_lower[lane] : -INFINITY);
    float final_cutoff = max(pre_cutoff, local_cutoff > -INFINITY ? screen_safe_cutoff(local_cutoff) : -INFINITY);
    if (node_cut_enabled) {
      uint key = pre_key;
      if (lane == 0) {
        uint local_key = local_cutoff > -INFINITY ? fp32_order_key(screen_safe_cutoff(local_cutoff)) : 0u;
        if (local_key > key)
          key = max(local_key, atomic_fetch_max_explicit(cell, local_key, memory_order_relaxed));
        else
          key = max(key, atomic_load_explicit(cell, memory_order_relaxed));
      }
      float node_val = screen_decode_key(simd_broadcast(key, 0));
      if (node_val > -INFINITY) final_cutoff = max(final_cutoff, screen_safe_cutoff(node_val));
    }
    bool keep = lane < surv_total && surv_hi[lane] >= final_cutoff;
    uint final_survivors = simd_sum(uint(keep));
    if (!final_survivors && final_cutoff > -INFINITY) {
      if (lane == 0) screen_store_losing(output, cand_gains, index, sp.inherit);
      return;
    }
    float3 node_stats = Mode != kScreenRoot && (sp.inherit & 1u) ?
        screen_inherited_parent<Scorer>(total_int, scale, inherited + node / 2u, node & 1u) :
        screen_parent_stats<Scorer>(total_int, scale, p, node_bounds);
    if (!final_survivors) {
      if (lane == 0) {
        Split result = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, node_stats.x, node_stats.x, node_stats.y, node_stats.z};
        result.parent_weight = node_stats.x;
        screen_store_split(output, cand_gains, index, result, sp.inherit);
      }
      return;
    }
    if (Scorer && final_survivors <= 15u) {
      uint mask = uint(simd_vote::vote_t(simd_ballot(keep)));
      uint src = screen_select_nth_bit(mask, min(lane / 2u, final_survivors - 1u));
      screen_paired_score<Dense>(output, cand_gains, index, surv_entry[src], surv_left[src], total_int, scale,
                                 node_stats, count, feature, cuts, minima, p, final_survivors, lane, sp.inherit);
      return;
    }
    float w = node_stats.x;
    Split initial = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, node_stats.y, node_stats.z};
    initial.parent_weight = w;
    Split best = initial;
    uint order = 0xffffffffu;
    if (keep) {
      ScreenHeld held = {surv_entry[lane], kScreenValid, surv_hi[lane], surv_left[lane], total_int - surv_left[lane]};
      screen_simd_score<Scorer, Dense>(best, order, held, initial, count, feature, scale, cuts, minima, p, sp.inherit);
    }
    float maximum = simd_max(best.gain);
    uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
    uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
    if (lane == winner) screen_store_split(output, cand_gains, index, best, sp.inherit);
    return;
  }
  // Rare >32 survivor overflow: score directly from register-held cand_l[0..3].
  float local_cutoff = simd_max(lane < 4u ? group_lower[lane] : -INFINITY);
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
  float final_cutoff = max(pre_cutoff, local_cutoff > -INFINITY ? screen_safe_cutoff(local_cutoff) : -INFINITY);
  if (node_cut_enabled) {
    float node_val = screen_decode_key(bounded[0]);
    if (node_val > -INFINITY) final_cutoff = max(final_cutoff, screen_safe_cutoff(node_val));
  }
  float3 node_stats;
  if (Mode != kScreenRoot && (sp.inherit & 1u)) {
    node_stats = screen_inherited_parent<Scorer>(total_int, scale, inherited + node / 2u, node & 1u);
  } else {
    if (tid == 0) screen_parent<Scorer>(total_int, scale, p, node_bounds, parent);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    node_stats = float3(as_type<float>(parent[0]), as_type<float>(parent[1]), as_type<float>(parent[2]));
  }
  float w = node_stats.x;
  Split initial = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, node_stats.y, node_stats.z};
  initial.parent_weight = w;
  Split best = initial;
  uint order = 0xffffffffu;
  #pragma unroll
  for (uint k = 0; k < 4u; ++k) {
    if (Dense && (k & 1u)) continue;
    if (surv[k] && (cls[k] == kScreenUncertain || hi_v[k] >= final_cutoff)) {
      ScreenHeld held = {cand_e[k], kScreenValid, 0, cand_l[k], total_int - cand_l[k]};
      screen_simd_score<Scorer, Dense>(best, order, held, initial, count, feature, scale, cuts, minima, p, sp.inherit);
    }
  }
  float maximum = simd_max(best.gain);
  uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
  uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
  if (lane == winner) {
    choices[group * 3u] = as_type<uint>(best.gain);
    choices[group * 3u + 1u] = order;
    choices[group * 3u + 2u] = tid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group == 0) {
    float g = lane < 4u ? as_type<float>(choices[lane * 3u]) : -INFINITY;
    uint pos = lane < 4u ? choices[lane * 3u + 1u] : 0xffffffffu;
    float gmax = simd_max(g);
    uint gfirst = simd_min(g == gmax ? pos : 0xffffffffu);
    uint sel = simd_min(lane < 4u && g == gmax && pos == gfirst ? lane : 0xffffffffu);
    if (lane == 0) choices[12] = choices[sel * 3u + 2u];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == choices[12]) screen_store_split(output, cand_gains, index, best, sp.inherit);
}

#define SCREEN_SHALLOW_STORAGE \
  threadgroup long2 group_sums[4]; \
  threadgroup float group_lower[4]; \
  threadgroup uint bounded[4]; \
  threadgroup ushort surv_entry[32]; \
  threadgroup float surv_hi[32]; \
  threadgroup long2 surv_left[32]; \
  threadgroup atomic_uint surv_count; \
  threadgroup uint choices[13], parent[3]

#define SCREEN_SHALLOW_SPLIT_KERNEL(name, scorer, mode, dense) \
  kernel void name(SCREEN_SPLIT_ARGUMENTS) { \
    SCREEN_SHALLOW_STORAGE; \
    evaluate_screened_feature_shallow128<scorer, mode, dense>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, parent_histogram, subtraction, node_cut, inherited, sp, id, tid, \
        group_sums, group_lower, bounded, surv_entry, surv_hi, surv_left, &surv_count, choices, parent); \
  }

#define SCREEN_SHALLOW_ROOT_KERNEL(name, scorer, dense) \
  kernel void name(SCREEN_ROOT_ARGUMENTS) { \
    SCREEN_SHALLOW_STORAGE; \
    evaluate_screened_feature_shallow128<scorer, kScreenRoot, dense>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, cand_gains, node_sums, p, histogram, nullptr, nullptr, nullptr, sp, id, tid, \
        group_sums, group_lower, bounded, surv_entry, surv_hi, surv_left, &surv_count, choices, parent); \
  }

SCREEN_SHALLOW_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_native_shallow128, 1, true)
SCREEN_SHALLOW_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score_native_shallow128, 2, true)
SCREEN_SHALLOW_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_missing_native_shallow128, 1, false)
SCREEN_SHALLOW_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score_missing_native_shallow128, 2, false)
SCREEN_SHALLOW_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_native_shallow128, 1, kScreenSubtracted, true)
SCREEN_SHALLOW_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_native_shallow128, 2, kScreenSubtracted, true)
SCREEN_SHALLOW_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_missing_native_shallow128, 1, kScreenSubtracted, false)
SCREEN_SHALLOW_SPLIT_KERNEL(evaluate_splits_screened_subtracted_gain_stats_score_missing_native_shallow128, 2, kScreenSubtracted, false)
SCREEN_SHALLOW_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_native_shallow128, 1, kScreenTerminal, true)
SCREEN_SHALLOW_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_native_shallow128, 2, kScreenTerminal, true)
SCREEN_SHALLOW_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_missing_native_shallow128, 1, kScreenTerminal, false)
SCREEN_SHALLOW_SPLIT_KERNEL(evaluate_splits_screened_terminal_gain_stats_score_missing_native_shallow128, 2, kScreenTerminal, false)
#undef SCREEN_SHALLOW_ROOT_KERNEL
#undef SCREEN_SHALLOW_SPLIT_KERNEL
#undef SCREEN_SHALLOW_STORAGE

// Wave-2 sparse-masked CSR split kernel (companion to histogram_csr_rows_masked +
// histogram_csr_clear_masked). Uses 256-bit per-(node, feature) dirty-bin masks
// (8 uint words/feature) to skip empty CSR columns and untouched 32-bin chunks.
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
  ulong2 part(0);
  CsrScreenBins packed{0u, 0xffffffffu, 0u};
  uint rbin = 0u;
  long2 rv(0);
  uint chunks = min(8u, (max(count, Mode == kScreenSubtracted && derived ? p.bins : count) + 31u) >> 5);
  uint new_mask_lane = 0u;
  for (uint c = 0; c < chunks; ++c) {
    uint base = c * 32u;
    uint bin = base + lane;
    uint m_touch = simd_broadcast(w_touch, ushort(c));
    uint m_read = simd_broadcast(w_read, ushort(c));
    uint m_par = simd_broadcast(w_par, ushort(c));
    uint m_blt = simd_broadcast(w_blt, ushort(c));
    long2 v(0);
    if (m_touch) {
      uint bit = 1u << lane;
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
      if (Mode == kScreenSubtracted && derived && (m_touch & bit) && bin < p.bins) {
        *reinterpret_cast<device uint4*>(histogram + offset + ulong(bin) * 4ul) = as_type<uint4>(v);
      }
    }
    bool nz = bin < count && (v.x != 0 || v.y != 0);
    uint nz_bits = uint(simd_vote::vote_t(simd_ballot(nz)));
    if (lane == c) new_mask_lane = nz_bits;
    if (nz) part += as_type<ulong2>(v);
    bool keep_bin = bin < count && (bin == 0 || bin + 1 == count || nz);
    uint active = uint(simd_vote::vote_t(simd_ballot(keep_bin)));
    uint prev_size = packed.size;
    if (lane == c) { packed.begin = prev_size; packed.mask = active; }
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
  if (Mode == kScreenSubtracted && derived && lane < 8u)
    cur_bin_mask[cur_mask_off + lane] = new_mask_lane;

  long2 assumed_present = as_type<long2>(histogram_simd_total<false>(part));
  long2 miss = total_int - assumed_present;
  if (Mode != kScreenTerminal && !lane)
    *reinterpret_cast<device long2*>(histogram + offset + ulong(p.bins) * 4ul) = miss;
  bool has_missing = miss.x != 0 || miss.y != 0;
  bool cached = packed.size <= 32u;
  if (!cached && Mode == kScreenSubtracted && derived)
    simdgroup_barrier(mem_flags::mem_device);

  float2 scale = scales[p.group];
  ScreenFastScale fs = make_screen_fast_scale(scale, p);
  bool open = allowed[index] != 0;
  if (fs.valid && ulong(assumed_present.y) < fs.minimum_h) {
    auto cert = reinterpret_cast<device const GradCert*>(scales + p.padding0);
    if (!(cert[p.group].or_h_hi & 0x80000000u)) open = false;
  }
  float2 node_bounds = bounds[node];
  uint obs_key = 0u;
  float cutoff = -INFINITY;
  if (sp.node_cut) {
    if (lane == 0) obs_key = atomic_load_explicit(node_cut + sp.cut_offset + node, memory_order_relaxed);
    obs_key = simd_broadcast(obs_key, 0);
    if (obs_key) cutoff = screen_safe_cutoff(screen_decode_key(obs_key));
  }
  float init_cutoff = cutoff;
  float plo = 0, phi = 0;
  ScreenDeltaNode dn{0, 0, 0, 0, 0};
  bool screen = open && !(as_type<uint>(p.reg_alpha) & 0x7fffffffu) &&
                !(as_type<uint>(p.max_delta_step) & 0x7fffffffu) && isfinite(p.reg_lambda) &&
                monotone[feature] == 0 && as_type<uint>(node_bounds.x) == 0xff800000u &&
                as_type<uint>(node_bounds.y) == 0x7f800000u &&
                screen_prepare_delta_node<true>(total_int, scale, fs, p, plo, phi, dn);
  float k_rej = screen ? screen_delta_reject_k(dn, cutoff) : 0.0f;
  uint held_entry = 0, surv_n = 0;
  float held_hi = -INFINITY, best_lower = -INFINITY;
  long2 held_left(0), carry(0);
  bool overflow = false;
  if (open) {
    bool compact = !cached && packed.size + 32u < count && packed.size <= 128u;
    uint extent = (cached || compact) ? packed.size : count;
    for (uint base = 0; base < extent; base += 32) {
      uint bin = base + lane;
      bool in = bin < extent;
      long2 v(0);
      if (cached) {
        bin = rbin;
        v = in ? rv : long2(0);
      } else {
        if (compact) bin = packed.select_bin(min(bin, packed.size - 1u));
        if (in) {
          ulong word = ulong(bin) * 4ul;
          v = (Mode == kScreenTerminal && derived) ?
              (screen_load_bin(parent_histogram, parent_offset + word) -
               screen_load_bin(histogram, built_offset + word)) :
              screen_load_bin(histogram, offset + word);
        }
      }
      uint nz = uint(simd_vote::vote_t(simd_ballot(v.x != 0 || v.y != 0)));
      if (!nz && base > 0 && (!has_missing || base + 32 < extent)) continue;
      screen_simd_eval_delta_chunk<false>(
          bin, v, in, count, screen, has_missing, total_int, assumed_present, scale, fs, dn, p, lane,
          carry, best_lower, cutoff, k_rej, held_entry, held_hi, held_left, surv_n, overflow);
    }
  }
  screen_simd_finalize_sibling<2, Mode, false>(
      histogram, parent_histogram, cuts, minima, output, cand_gains, node_cut, inherited, p, sp,
      node, feature, count, derived, open, screen, has_missing,
      offset, parent_offset, built_offset,
      total_int, assumed_present, carry, scale, fs, node_bounds, dn,
      init_cutoff, obs_key, best_lower, cutoff, held_entry, held_hi, held_left, surv_n, overflow, lane);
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

#undef SCREEN_SIMD_ROOT_KERNEL
#undef SCREEN_SIMD_SPLIT_KERNEL
#undef SCREEN_SIMD_SPLIT_IMPL
#undef SCREEN_ROOT_KERNEL
#undef SCREEN_ROOT_ARGUMENTS
#undef SCREEN_SPLIT_KERNEL
#undef SCREEN_SPLIT_ARGUMENTS
#undef SCREEN_SPLIT_STORAGE
