// Specialize the existing integer -> binary64 conversion without changing its
// rounding point. A nonzero int64 magnitude has exponent e in [0, 63], hence
// its binary64 result is always finite and normal. At most 11 low bits need
// rounding; wide normalization, sticky shifts and underflow handling are not
// needed here. Keep scaling separate below: RN64(integer) is observable before
// cox_scale_bits, including if scaling introduces a second rounding.
inline ulong split_stat_integer_bits_fast(long value) {
  if (!value) return 0;
  ulong bits = as_type<ulong>(value);
  ulong sign = value < 0 ? kCoxSign : 0;
  // Unsigned subtraction also represents abs(INT64_MIN) without signed UB.
  ulong magnitude = sign ? 0ul - bits : bits;
  uint exponent = 63 - uint(clz(magnitude));
  ulong mantissa;
  if (exponent <= 52) {
    mantissa = magnitude << (52 - exponent);
  } else {
    uint shift = exponent - 52;  // 1..11, so every shift below is defined.
    // Branchless RTNE: mantissa lies in [2^52, 2^53]; adding to (exponent + 1022) << 52
    // folds the implicit bit and any carry into the exponent without a branch.
    mantissa = (magnitude + ((1ul << (shift - 1)) - 1ul) + ((magnitude >> shift) & 1ul)) >> shift;
  }
  return sign | ((ulong(exponent + 1022) << 52) + mantissa);
}

inline int split_stat_scale_exponent(float scale) {
  // This is deliberately the original scale decoding operation.
  uint bits = as_type<uint>(scale), power = (bits >> 23) & 255;
  return power ? int(power) - 127 : 31 - int(clz(bits & 0x7fffffu)) - 149;
}

inline ulong split_stat_value_bits_exp(long value, int exponent) {
  if (!value) return 0;
  // RN64(int64) has exponent 0..63. A float scale shifts it by at
  // most 149, so the binary64 result is always finite and normal.
  return split_stat_integer_bits_fast(value) - (ulong(exponent) << 52);
}

inline ulong split_stat_value_bits_fast(long value, float scale) {
  if (!value) return 0;
  return split_stat_value_bits_exp(value, split_stat_scale_exponent(scale));
}

inline ulong2 scalar_histogram_sum_exp(long2 value, int2 exponent) {
  return ulong2(split_stat_value_bits_exp(value.x, exponent.x),
                split_stat_value_bits_exp(value.y, exponent.y));
}

inline ulong2 scalar_histogram_sum_fast(long2 value, float2 scale) {
  return ulong2(split_stat_value_bits_fast(value.x, scale.x),
                split_stat_value_bits_fast(value.y, scale.y));
}

// Candidate order, validation, weight/gain arithmetic and writes are identical
// to the existing consider_split paths. Only the four int64 conversions use
// the specialized normal binary64 construction above.
template <bool FastWeight, bool FastGain>
inline void consider_split_stats_fast(thread Split& best, long2 left_int, long2 right_int,
                                     float2 scale, float threshold, uint default_left,
                                     uint feature, int monotone, float2 bounds,
                                     ulong parent_gain, constant SplitParams& p) {
  auto left = scalar_histogram_sum_fast(left_int, scale);
  auto right = scalar_histogram_sum_fast(right_int, scale);
  if (!scalar_valid_hessian(left.y, p.min_child_weight) ||
      !scalar_valid_hessian(right.y, p.min_child_weight)) return;
  float lw = FastWeight ? scalar_weight_fast(left, p, bounds) : scalar_weight(left, p, bounds);
  float rw = FastWeight ? scalar_weight_fast(right, p, bounds) : scalar_weight(right, p, bounds);
  if ((monotone > 0 && !fp32_less_equal(lw, rw)) ||
      (monotone < 0 && !fp32_greater_equal(lw, rw))) return;
  float gain = hist_loss_change(left, right, parent_gain, lw, rw, bounds, p);
  if (gain > best.gain) {
    best.gain = gain; best.threshold = threshold; best.feature = feature;
    best.default_left = default_left;
    best.left_h = cox_float_result(left.y);
    best.right_h = cox_float_result(right.y);
    best.left_weight = lw; best.right_weight = rw;
    best.left_sum = IntPair{left_int.x, left_int.y};
    best.right_sum = IntPair{right_int.x, right_int.y};
  }
}
