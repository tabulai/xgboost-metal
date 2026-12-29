// Dense scalar CPU roots add the first feature's binary64 histogram bins in
// order. A selected numeric child also retains its ordered prefix, with its
// sibling formed by subtraction from that root. Preserve this history when
// storing root weights, including a root that never expands.
struct ScalarRootRange { ulong offset; uint count, reverse; };
struct ScalarRootCertificate { ulong2 sum, prefix, bound, lattice; uint2 overflow; };
struct ScalarRootValues { ulong2 sum, prefix; };

inline ScalarRootCertificate scalar_root_zero() {
  return ScalarRootCertificate{ulong2(0), ulong2(0), ulong2(0), ulong2(0), uint2(0)};
}
inline ulong2 scalar_root_shuffle(ulong2 value, ushort lane) {
  return as_type<ulong2>(simd_shuffle(as_type<uint4>(value), lane));
}
inline ulong2 scalar_root_shuffle_up(ulong2 value, ushort distance) {
  return as_type<ulong2>(simd_shuffle_up(as_type<uint4>(value), distance));
}
// Return the exact integer magnitude represented after int64 -> binary64 RNE.
inline ulong scalar_root_magnitude(long value) {
  ulong bits = as_type<ulong>(value);
  ulong magnitude = value < 0 ? 0ul - bits : bits;
  uint width = 64 - clz(magnitude);
  if (width <= 53) return magnitude;
  uint shift = width - 53;
  ulong whole = magnitude >> shift, tail = magnitude & ((1ul << shift) - 1);
  ulong midpoint = 1ul << (shift - 1);
  return (whole + ulong(tail > midpoint || (tail == midpoint && (whole & 1)))) << shift;
}
inline ScalarRootCertificate scalar_root_certificate(device const uint* histogram, ScalarRootRange range,
                                                       uint capture, uint tid, uint stride = 256) {
  auto value = scalar_root_zero();
  for (ulong step = tid; step < range.count; step += stride) {
    ulong bin = range.reverse ? range.count - step - 1 : step;
    auto pair = load_hist_int(histogram, range.offset + 4 * bin);
    ulong2 magnitude(scalar_root_magnitude(pair.x), scalar_root_magnitude(pair.y));
    ulong2 rounded(pair.x < 0 ? 0ul - magnitude.x : magnitude.x,
                     pair.y < 0 ? 0ul - magnitude.y : magnitude.y);
    value.sum += rounded;
    if (step < capture) value.prefix += rounded;
    auto previous = value.bound;
    value.bound += magnitude;
    value.overflow += uint2(value.bound < previous);
    value.lattice |= magnitude;
  }
  return value;
}
inline ScalarRootCertificate scalar_root_reduce(ScalarRootCertificate value, uint lane) {
  for (ushort distance = 1; distance < 32; distance *= 2) {
    ScalarRootCertificate previous{scalar_root_shuffle_up(value.sum, distance),
        scalar_root_shuffle_up(value.prefix, distance), scalar_root_shuffle_up(value.bound, distance),
        scalar_root_shuffle_up(value.lattice, distance), simd_shuffle_up(value.overflow, distance)};
    if (lane >= distance) {
      value.sum += previous.sum;
      value.prefix += previous.prefix;
      auto before = value.bound;
      value.bound += previous.bound;
      value.overflow += previous.overflow + uint2(value.bound < before);
      value.lattice |= previous.lattice;
    }
  }
  return ScalarRootCertificate{scalar_root_shuffle(value.sum, 31), scalar_root_shuffle(value.prefix, 31),
      scalar_root_shuffle(value.bound, 31), scalar_root_shuffle(value.lattice, 31), simd_shuffle(value.overflow, 31)};
}
inline bool scalar_root_exact(ulong bound, ulong lattice, uint overflow) {
  if (overflow || bound >= kCoxSign) return false;
  if (!lattice) return true;
  uint trailing = 63 - clz(lattice & (0ul - lattice));
  // All rounded bins lie on this power-of-two lattice. If their absolute
  // bound fits in 53 bits on that lattice, every partial sum is exact.
  return (64 - clz(bound)) - trailing <= 53;
}
template <bool NeedG = true>
inline ScalarRootValues scalar_root_ordered(device const uint* histogram, ScalarRootRange range,
                                            float2 scale, uint capture, ScalarRootCertificate proof, uint lane) {
  bool2 exact(!NeedG || scalar_root_exact(proof.bound.x, proof.lattice.x, proof.overflow.x),
              scalar_root_exact(proof.bound.y, proof.lattice.y, proof.overflow.y));
  int2 scale_exp(split_stat_scale_exponent(scale.x), split_stat_scale_exponent(scale.y));
  ulong2 sum(NeedG ? split_stat_value_bits_exp(as_type<long>(proof.sum.x), scale_exp.x) : 0ul,
             split_stat_value_bits_exp(as_type<long>(proof.sum.y), scale_exp.y));
  ulong2 prefix(NeedG ? split_stat_value_bits_exp(as_type<long>(proof.prefix.x), scale_exp.x) : 0ul,
                split_stat_value_bits_exp(as_type<long>(proof.prefix.y), scale_exp.y));
  if (all(exact)) return ScalarRootValues{sum, prefix};
  ulong2 carry = 0;
  for (ulong begin = 0; begin < range.count; begin += 32) {
    ulong step = begin + lane;
    long2 pair = 0;
    if (step < range.count) {
      ulong bin = range.reverse ? range.count - step - 1 : step;
      pair = load_hist_int(histogram, range.offset + 4 * bin);
    }
    ulong g, h;
    uint active = min(32ul, range.count - begin);
    ulong gx = exact.x ? 0 : cox_ordered_warp(split_stat_value_bits_exp(pair.x, scale_exp.x), 0,
                                             carry.x, lane, active, g);
    ulong hx = exact.y ? 0 : cox_ordered_warp(split_stat_value_bits_exp(pair.y, scale_exp.y), 0,
                                             carry.y, lane, active, h);
    if (!exact.x) carry.x = g;
    if (!exact.y) carry.y = h;
    if (capture > begin && capture <= begin + active) {
      if (!exact.x) prefix.x = cox_shuffle_bits(gx, ushort(capture - begin - 1));
      if (!exact.y) prefix.y = cox_shuffle_bits(hx, ushort(capture - begin - 1));
    }
  }
  if (!exact.x) sum.x = carry.x;
  if (!exact.y) sum.y = carry.y;
  return ScalarRootValues{sum, prefix};
}

kernel void select_dense_root_split(device const Split* candidates [[buffer(0)]],
                                      device Split* best [[buffer(1)]],
                                      device const float2* scales [[buffer(2)]],
                                      device const float2* bounds [[buffer(3)]],
                                      device const uint* histogram [[buffer(4)]],
                                      device const uint* counts [[buffer(5)]],
                                      device const float* cuts [[buffer(6)]],
                                      device const float* minima [[buffer(7)]],
                                      constant SplitParams& p [[buffer(8)]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup ScalarRootCertificate warps[16];
  threadgroup float warp_gains[8];
  threadgroup uint warp_feats[8];
  uint lane = tid & 31, warp = tid / 32;
  float gain = -INFINITY;
  uint feature = 0xffffffffu;
  for (uint f = tid; f < p.cols; f += 256) {
    float other = candidates[f].gain;
    if (other > gain || (other == gain && f < feature)) { gain = other; feature = f; }
  }
  float maximum = simd_max(gain);
  feature = simd_min(gain == maximum ? feature : 0xffffffffu);
  if (lane == 0) { warp_gains[warp] = maximum; warp_feats[warp] = feature; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float wg = lane < 8 ? warp_gains[lane] : -INFINITY;
  uint wf = lane < 8 ? warp_feats[lane] : 0xffffffffu;
  float wmax = simd_max(wg);
  feature = simd_min(wg == wmax ? wf : 0xffffffffu);
  Split result = candidates[feature];
  bool numeric = result.feature >= 0 && !result.split_type;
  // Quantization bounds each absolute sum below 2^63. Ten common
  // trailing zeros leave at most 53 significant bits in every bin, ordered
  // partial sum and complementary child. The scorer's weight and cover are
  // then already exact for the root. Otherwise, check an exact dynamic-range
  // interval around cert.root_{g,h}: per-bin binary64 rounding plus ordered
  // addition across count bins deviates by at most count * 2^10 (use 2^12),
  // plus at most 4096 for applied_parent_hessian = c + (s - c). When all
  // stored float32 outputs agree bit-for-bit across the interval corners,
  // the ordered binary64 scan is guaranteed to produce identical bits.
  if ((numeric || result.feature < 0) && p.padding0) {
    auto cert = reinterpret_cast<device const GradCert*>(scales + p.padding0)[p.group];
    if (numeric && !((cert.or_g_lo | cert.or_h_lo) & 1023u)) {
      if (!tid) {
        result.applied_parent_hessian = result.total_h;
        best[0] = result;
      }
      return;
    }
    float2 scale = scales[p.group];
    uint c0 = counts[0];
    if (c0 <= 1024u && isfinite(scale.x) && isfinite(scale.y) && scale.x >= 0x1p-126f && scale.y >= 0x1p-126f &&
        isfinite(p.reg_alpha) && isfinite(p.reg_lambda) && p.reg_lambda >= 0.0f &&
        isfinite(p.max_delta_step)) {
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
          // Strict same sign on [g_lo, g_hi] (or exact zero): weight extrema sit at opposite corners.
          ulong2 c_a = root_g < 0 ? ulong2(ug_lo, uh_lo) : ulong2(ug_hi, uh_lo);
          ulong2 c_b = root_g < 0 ? ulong2(ug_hi, uh_hi) : ulong2(ug_lo, uh_hi);
          float w_a = split_parent_weight(c_a, p.reg_alpha, p.reg_lambda, p.max_delta_step, bounds[0]);
          float w_b = split_parent_weight(c_b, p.reg_alpha, p.reg_lambda, p.max_delta_step, bounds[0]);
          if (as_type<uint>(w_a) == as_type<uint>(w_b)) {
            if (!tid) {
              result.parent_weight = w_a;
              result.total_g = fg_lo;
              result.total_h = fh_lo;
              if (numeric) result.applied_parent_hessian = fh_lo;
              best[0] = result;
            }
            return;
          }
        }
      }
    }
  }
  ScalarRootRange root{0, counts[0], 0}, selected{0, 0, 0};
  uint capture = 0;
  bool separate = false;
  if (numeric) {
    uint count = counts[feature], lo = 0, hi = count;
    auto column = cuts + ulong(feature) * p.bins;
    while (lo < hi) {
      uint middle = lo + (hi - lo) / 2;
      if (fp32_less(column[middle], result.threshold)) lo = middle + 1; else hi = middle;
    }
    uint steps = lo + 1;
    if (result.default_left) {
      uint bin = fp32_equal(result.threshold, minima[feature]) ? 0 : lo + 1;
      steps = count - bin;
    }
    if (feature == 0 && !result.default_left) capture = steps;
    else {
      separate = true;
      selected = ScalarRootRange{(ulong(feature) * (p.bins + 1) +
                                   (result.default_left ? count - steps : 0)) * 4, steps, result.default_left};
    }
  }
  auto root_proof = scalar_root_reduce(scalar_root_certificate(histogram, root, capture, tid), lane);
  if (lane == 31) warps[warp] = root_proof;
  if (separate) {
    auto proof = scalar_root_reduce(scalar_root_certificate(histogram, selected, 0, tid), lane);
    if (lane == 31) warps[8 + warp] = proof;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp) return;
  root_proof = scalar_root_reduce(lane < 8 ? warps[lane] : scalar_root_zero(), lane);
  auto scale = scales[p.group];
  auto values = scalar_root_ordered(histogram, root, scale, capture, root_proof, lane);
  if (!lane) {
    result.parent_weight = split_parent_weight(values.sum, p.reg_alpha, p.reg_lambda, p.max_delta_step, bounds[0]);
    result.total_g = cox_float_result(values.sum.x);
    result.total_h = cox_float_result(values.sum.y);
  }
  if (numeric) {
    auto child = values.prefix;
    if (separate) {
      auto proof = scalar_root_reduce(lane < 8 ? warps[8 + lane] : scalar_root_zero(), lane);
      child = scalar_root_ordered<false>(histogram, selected, scale, 0, proof, lane).sum;
    }
    if (!lane) {
      ulong other = cox_add_bits(values.sum.y, child.y ^ kCoxSign);
      result.applied_parent_hessian = cox_float_result(cox_add_bits(child.y, other));
    }
  } else if (!lane && result.feature >= 0) {
    result.applied_parent_hessian = split_parent_cover(result, scale.y);
  }
  if (!lane) best[0] = result;
}
