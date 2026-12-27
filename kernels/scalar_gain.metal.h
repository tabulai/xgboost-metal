// Histogram sums use binary64. Leaf weights and stored gains use float32.
// The Apple CPU build contracts linear and L1 terms into multiply-adds.
inline ulong2 scalar_histogram_sum(long2 value, float2 scale) {
  return ulong2(split_stat_value_bits(value.x, scale.x), split_stat_value_bits(value.y, scale.y));
}
// Scalar scoring needs RN32(RN64(a / b)), not the full binary64 quotient.
// For a normalized N/D, retain p <= 23 fraction bits and remainder R. A float32
// midpoint has an even binary64 significand; its complete binary64 rounding
// cell is abs(2R-D) <= floor(D / 2^(52-p)). Treat that cell as a float32 tie.
// Two radix-2048 digits and a final bit cover the normal binary32 case.
inline bool scalar_divide_float(ulong a, ulong b, thread float& result) {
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
    // Any positive gap from the zero/subnormal midpoint is >= 1/D > 2^-53,
    // so binary64 rounding reaches that midpoint only when N == D.
    result = as_type<float>(sign | uint(numerator != denominator));
    return true;
  }
  uint precision = uint(min(23, exponent + 149));
  ulong remainder = numerator - denominator;
  uint quotient = 1;
  uint consumed = 0;
  if (precision == 23) {
    quotient = (1u << 22) | uint(quotient_digits<2>(denominator, remainder));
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
    // Subnormal encodings also carry directly into the smallest normal.
    bits = quotient;
  } else {
    if (quotient & 0x1000000u) { quotient >>= 1; ++exponent; }
    bits = exponent > 127 ? 0x7f800000u :
        (uint(exponent + 127) << 23) | (quotient & 0x7fffffu);
  }
  result = as_type<float>(sign | bits);
  return true;
}
inline float scalar_weight(ulong2 sums, constant SplitParams& p, float2 bounds) {
  float weight = 0;
  if (!(sums.y & kCoxSign) && (sums.y & ~kCoxSign)) {
    ulong alpha = cox_float_bits(p.reg_alpha) & ~kCoxSign;
    ulong gradient = sums.x;
    if ((gradient & ~kCoxSign) <= alpha) gradient = 0;
    else gradient = cox_add_bits(gradient, gradient & kCoxSign ? alpha : alpha ^ kCoxSign);
    ulong denominator = cox_add_bits(sums.y, cox_float_bits(p.reg_lambda));
    uint limit = as_type<uint>(p.max_delta_step) & 0x7fffffffu;
    bool finite_limit = (limit & 0x7f800000u) != 0x7f800000u;
    if (finite_limit && scalar_divide_float(gradient ^ kCoxSign, denominator, weight)) {
      uint bits = as_type<uint>(weight);
      // A clamp to a finite float32 bound commutes with rounding.
      if (limit && (bits & 0x7fffffffu) > limit)
        weight = as_type<float>((bits & 0x80000000u) | limit);
    } else {
      // Keep the existing zero/nonfinite division and NaN clamp behavior.
      ulong result = cox_divide_bits(gradient ^ kCoxSign, denominator);
      ulong bound = cox_float_bits(p.max_delta_step) & ~kCoxSign;
      if (bound && (result & ~kCoxSign) > bound) result = (result & kCoxSign) | bound;
      weight = cox_float_result(result);
    }
  }
  if (fp32_less(weight, bounds.x)) weight = bounds.x;
  if (fp32_less(bounds.y, weight)) weight = bounds.y;
  return weight;
}
inline float scalar_float_add(float a, float b) {
  return cox_float_result(cox_add_bits(cox_float_bits(a), cox_float_bits(b)));
}
inline bool scalar_valid_hessian(ulong value, float minimum) {
  // The nonnegative parameter also accepts -0.0; its sign must not affect
  // the unsigned ordering of positive binary64 Hessians.
  return !(value & kCoxSign) && (value & ~kCoxSign) && value >= (cox_float_bits(minimum) & ~kCoxSign);
}
inline float scalar_gain(ulong2 value, float weight, constant SplitParams& p) {
  if ((value.y & kCoxSign) || !(value.y & ~kCoxSign)) return 0;
  auto w = cox_float_bits(weight);
  // Software float32 rounding also preserves subnormal squares, which ordinary
  // Metal multiplication would flush. Float32 operands multiply exactly in f64.
  auto square = cox_float_bits(cox_float_result(cox_multiply_bits(w, w)));
  auto curvature = cox_add_bits(value.y, cox_float_bits(p.reg_lambda));
  auto quadratic = cox_multiply_bits(curvature, square);
  auto sum = cox_fma_bits(cox_add_bits(value.x, value.x), w, quadratic);
  auto alpha = cox_float_bits(p.reg_alpha);
  sum = cox_fma_bits(cox_add_bits(alpha, alpha), w & ~kCoxSign, sum);
  return cox_float_result(sum ^ kCoxSign);
}

// XGBoost 3.6 accumulates the two child scores and subtracts the parent in
// binary64. With no monotone constraints it scores the optimal weight before
// rounding the stored leaf to float. Use the same arithmetic for all searches.
inline ulong hist_gain_bits(ulong2 sum, float leaf, bool constrained, constant SplitParams& p) {
  if (!scalar_valid_hessian(sum.y, 0)) return 0;
  ulong alpha = cox_float_bits(p.reg_alpha) & ~kCoxSign;
  ulong curvature = cox_add_bits(sum.y, cox_float_bits(p.reg_lambda));
  ulong w, square;
  if (constrained) {
    w = cox_float_bits(leaf);
    square = scalar_square_fast_bits(leaf, w);
  } else {
    ulong g = sum.x & ~kCoxSign;
    if (g <= alpha) return 0;
    if (alpha) g = cox_add_bits(g, alpha ^ kCoxSign);
    if (p.max_delta_step == 0)
      return cox_divide_bits(cox_multiply_bits(g, g), curvature);
    w = min(cox_divide_bits(g, curvature), cox_float_bits(p.max_delta_step));
    w |= (sum.x ^ kCoxSign) & kCoxSign;
    square = cox_multiply_bits(w, w);
  }
  ulong cost = cox_fma_bits(cox_add_bits(sum.x, sum.x), w, cox_multiply_bits(curvature, square));
  // The fused add of +0 preserves a finite cost except for the sign of -0.
  if (!alpha && ((w >> 52) & 2047) != 2047 && ((cost >> 52) & 2047) != 2047)
    return ((cost & ~kCoxSign) ? cost : 0ul) ^ kCoxSign;
  return cox_fma_bits(cox_add_bits(alpha, alpha), w & ~kCoxSign, cost) ^ kCoxSign;
}

inline float hist_rounded_loss_change(ulong before, ulong after) {
  float gain = cox_float_result(cox_add_bits(after, before ^ kCoxSign));
  // SplitEntry rejects overflow when the binary64 change is stored in f32.
  if (!isfinite(gain)) return -INFINITY;
  // A gain at or below one binary64 epsilon of the parent is rounding noise.
  return gain > 0 && cox_float_bits(gain) <= cox_scale_bits(before & ~kCoxSign, -52) ? 0 : gain;
}

// Every candidate partitions the same integer total. Share its exact
// binary64 gain, including the rounded and bounded weight for monotone
// trees. Converting this gain to float before subtraction can change ties.
inline ulong hist_parent_gain(ulong2 total, float weight, float2 bounds, constant SplitParams& p) {
  return hist_gain_bits(total, weight, isfinite(bounds.x) || isfinite(bounds.y), p);
}

inline float hist_loss_change(ulong2 left, ulong2 right, ulong before,
                              float lw, float rw, float2 bounds, constant SplitParams& p) {
  bool constrained = isfinite(bounds.x) || isfinite(bounds.y);
  if (constrained && lw == rw) return -INFINITY;
  ulong after = cox_add_bits(hist_gain_bits(left, lw, constrained, p),
                            hist_gain_bits(right, rw, constrained, p));
  return hist_rounded_loss_change(before, after);
}
