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

template <bool NativeOnly = false>
inline uint screen_candidate_fast(long2 left, long2 right, float2 scale, ScreenFastScale fs,
                                  float parent_lo, float parent_hi, constant SplitParams& p,
                                  thread float& lo, thread float& hi) {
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
          float gain;
          // A 2^-16 relative allowance covers both input conversions, the
          // products, sum, native division, and exact scorer's roundings.
          if (screen_native_quotient(products.x + products.y, d.x * d.y, gain)) {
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
  return screen_candidate_fast<NativeOnly>(left, right, scale, make_screen_fast_scale(scale, p),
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
  auto left = scalar_histogram_sum_fast(left_int, scale);
  auto right = scalar_histogram_sum_fast(right_int, scale);
  if (!scalar_valid_hessian(left.y, p.min_child_weight) ||
      !scalar_valid_hessian(right.y, p.min_child_weight)) return;
  auto total = scalar_histogram_sum_fast(left_int + right_int, scale);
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

// With at most 15 candidates, assign adjacent lanes to the two children
// and lane 31 to the common parent. This evaluates all three binary64
// scores in a single pass through the software divider. Even lanes retain
// the original forward/backward ordering for the final tie break.
template <bool Dense>
inline void screen_paired_score(device Split* output, uint entry, long2 left, long2 total,
                                float2 scale, float3 stats, uint count, uint feature,
                                device const float* cuts, device const float* minima,
                                constant SplitParams& p, uint candidates, uint lane) {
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
      best.feature = feature;
      best.default_left = uint(reverse);
      best.left_h = own.y;
      best.right_h = sibling.y;
      best.left_weight = own.x;
      best.right_weight = sibling.x;
      best.left_sum = IntPair{left.x, left.y};
      best.right_sum = IntPair{right.x, right.y};
    }
    *output = best;
  }
}

template <uint Scorer, uint Mode, bool Dense = false, bool FastBounds = Dense>
inline void evaluate_screened_feature(
    device uint* histogram, device const float2* scales,
    device const float* cuts, device const uint* counts, device const float* minima,
    device const int* monotone, device const float2* bounds, device const uchar* allowed,
    device Split* output, device const long2* node_sums, constant SplitParams& p,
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
  if (tid == 0) atomic_store_explicit(survivor_count, 0u, memory_order_relaxed);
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
  float parent_lo = 0, parent_hi = 0;
  bool screen = !(as_type<uint>(p.reg_alpha) & 0x7fffffffu) &&
                !(as_type<uint>(p.max_delta_step) & 0x7fffffffu) && isfinite(p.reg_lambda) &&
                monotone[feature] == 0 && as_type<uint>(node_bounds.x) == 0xff800000u &&
                as_type<uint>(node_bounds.y) == 0x7f800000u &&
                screen_parent_gain<FastBounds>(total_int, scale, p, parent_lo, parent_hi);
  ScreenFastScale fs = make_screen_fast_scale(scale, p);
  uint forward_class = kScreenInvalid, backward_class = kScreenInvalid;
  float forward_hi = 0, backward_hi = 0, lower = -INFINITY;
  if (forward) {
    float lo = 0, hi = 0;
    forward_class = screen ? screen_candidate_fast<FastBounds>(left, total_int - left, scale, fs, parent_lo, parent_hi, p, lo, hi) :
                             kScreenUncertain;
    if (forward_class == kScreenValid) { forward_hi = hi; lower = lo; }
  }
  if (backward) {
    float lo = 0, hi = 0;
    long2 right = present - (left - value);
    backward_class = screen ? screen_candidate_fast<FastBounds>(total_int - right, right, scale, fs, parent_lo, parent_hi, p, lo, hi) :
                              kScreenUncertain;
    if (backward_class == kScreenValid) { backward_hi = hi; lower = max(lower, lo); }
  }
  float simd_lower = simd_max(lower);
  bool node_cut_enabled = Mode != kScreenRoot && sp.node_cut;
  device atomic_uint* cell = node_cut_enabled ? node_cut + sp.cut_offset + node : node_cut;
  if (lane == 0) group_lower[group] = simd_lower;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float local_cutoff = simd_max(lane < 8 ? group_lower[lane] : -INFINITY);
  if (node_cut_enabled && tid == 0) {
    uint key = atomic_load_explicit(cell, memory_order_relaxed);
    uint local_key = local_cutoff > -INFINITY ? fp32_order_key(screen_safe_cutoff(local_cutoff)) : 0u;
    if (local_key > key)
      key = max(local_key, atomic_fetch_max_explicit(cell, local_key, memory_order_relaxed));
    bounded[0] = key;
  }
  if (node_cut_enabled) threadgroup_barrier(mem_flags::mem_threadgroup);
  float cutoff = local_cutoff;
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
    if (tid == 0) {
      Split losing = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0};
      output[index] = losing;
    }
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
    screen_paired_score<Dense>(output + index, entry, sum, total_int, scale, node_stats,
                               count, feature, cuts, minima, p, survivor_total, lane);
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
    if (best.gain > previous) order = reverse ? count + (count - 1 - bin) : bin;
  }
  float maximum = simd_max(best.gain);
  uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
  uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
  if (single) {
    if (lane == winner) output[index] = best;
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
  if (tid == choices[24]) output[index] = best;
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
                              device const float* minima, constant SplitParams& p) {
  uint bin = held.entry & 0xffu;
  bool reverse = !Dense && (held.entry >> 8);
  float threshold = reverse ? (bin == 0 ? minima[feature] : cuts[ulong(feature) * p.bins + bin - 1]) :
                              cuts[ulong(feature) * p.bins + bin];
  Split candidate = initial;
  screen_exact<Scorer>(candidate, held.left, held.right, scale, threshold, uint(reverse), feature, p);
  uint candidate_order = reverse ? count + (count - 1 - bin) : bin;
  if (candidate.gain > best.gain ||
      (candidate.gain == best.gain && candidate.gain > -INFINITY && candidate_order < order)) {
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
    device Split* output, device const long2* node_sums, constant SplitParams& p,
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
      packed.append(lane, base / 32, bin < count && (bin == 0 || bin + 1 == count || any(v != long2(0))));
    }
    assumed_present = as_type<long2>(histogram_simd_total<false>(part));
    long2 miss = total_int - assumed_present;
    if (Mode != kScreenTerminal && !lane)
      *reinterpret_cast<device long2*>(histogram + offset + ulong(p.bins) * 4) = miss;
    has_missing = miss.x != 0 || miss.y != 0;
    if (Mode == kScreenSubtracted && derived) simdgroup_barrier(mem_flags::mem_device);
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
  bool screen = open && !(as_type<uint>(p.reg_alpha) & 0x7fffffffu) &&
                !(as_type<uint>(p.max_delta_step) & 0x7fffffffu) && isfinite(p.reg_lambda) &&
                monotone[feature] == 0 && as_type<uint>(node_bounds.x) == 0xff800000u &&
                as_type<uint>(node_bounds.y) == 0x7f800000u &&
                screen_parent_gain<FastBounds>(total_int, scale, p, parent_lo, parent_hi);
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
  bool compact = PackCsr && packed.size + 32u < count && packed.size <= 128u;
  bool materialize = !PackCsr && Mode == kScreenSubtracted && derived;
  uint extent = compact ? packed.size : count;
  uint loop_limit = materialize && !Dense ? max(count, p.bins) : extent;
  if (!open && !materialize) loop_limit = 0;
  for (uint base = 0; base < loop_limit; base += 32) {
    uint bin = base + lane;
    bool in_range = bin < extent;
    if (compact) bin = packed.select_bin(min(bin, packed.size - 1u));
    long2 v(0);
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
    if (!open || base >= count) continue;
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
      f_class = screen ? screen_candidate_fast<FastBounds>(left, total_int - left, scale, fs, parent_lo, parent_hi, p, lo, hi)
                       : kScreenUncertain;
      if (f_class == kScreenValid) { f_hi = hi; lane_lo = lo; }
    }
    long2 b_right(0);
    if (backward) {
      float lo = 0, hi = 0;
      b_right = assumed_present - (left - v);
      b_class = screen ? screen_candidate_fast<FastBounds>(total_int - b_right, b_right, scale, fs, parent_lo, parent_hi, p, lo, hi)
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
      if (best_lower > -INFINITY) cutoff = max(cutoff, screen_safe_cutoff(best_lower));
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
      if (lane == 0) {
        Split losing = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0};
        output[index] = losing;
      }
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
        output[index] = result;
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
      screen_paired_score<Dense>(output + index, entry, sum, total_int, scale, node_stats,
                                 count, feature, cuts, minima, p, final_survivors, lane);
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
                                       cuts, minima, p);
    }
    float maximum = simd_max(best.gain);
    uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
    uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
    if (lane == winner) output[index] = best;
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
      f_cls = screen ? screen_candidate_fast<FastBounds>(left, total_int - left, scale, fs, parent_lo, parent_hi, p, lo, hi)
                     : kScreenUncertain;
      f_surv = (f_cls == kScreenUncertain) || (f_cls == kScreenValid && hi >= final_cutoff);
    }
    long2 b_right(0);
    if (backward) {
      float lo = 0, hi = 0;
      b_right = assumed_present - (left - v);
      b_cls = screen ? screen_candidate_fast<FastBounds>(total_int - b_right, b_right, scale, fs, parent_lo, parent_hi, p, lo, hi)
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
                                       cuts, minima, p);
    }
  }
  if (!FastBounds && sp.statistics)
    screen_simd_statistics(statistics, fb_stats, fb_surv_total, lane);
  if (!fb_surv_total && final_cutoff > -INFINITY) {
    if (lane == 0) {
      Split losing = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0};
      output[index] = losing;
    }
    return;
  }
  float maximum = simd_max(best.gain);
  uint first_order = simd_min(best.gain == maximum ? order : 0xffffffffu);
  uint winner = simd_min(best.gain == maximum && order == first_order ? lane : 0xffffffffu);
  if (lane == winner) output[index] = best;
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
    device const float2* sorted [[buffer(10)]], device const uint* ranks [[buffer(11)]], \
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
        bounds, allowed, output, node_sums, p, parent_histogram, subtraction, node_cut, statistics, \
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
    device const float2* sorted [[buffer(10)]], device const uint* ranks [[buffer(11)]], \
    device uint* categories [[buffer(12)]], device const long2* node_sums [[buffer(13)]], \
    constant SplitParams& p [[buffer(14)]], device atomic_uint* statistics [[buffer(15)]], \
    constant ScreenParams& sp [[buffer(16)]], \
    uint2 id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]

#define SCREEN_ROOT_KERNEL(name, scorer, dense, fast_bounds) \
  kernel void name(SCREEN_ROOT_ARGUMENTS) { \
    SCREEN_SPLIT_STORAGE; \
    evaluate_screened_feature<scorer, kScreenRoot, dense, fast_bounds>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, node_sums, p, histogram, nullptr, nullptr, statistics, nullptr, \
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
        bounds, allowed, output, node_sums, p, parent_histogram, subtraction, node_cut, statistics, \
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
      device const float2* sorted [[buffer(10)]], device const uint* ranks [[buffer(11)]], \
      device uint* categories [[buffer(12)]], device const long2* node_sums [[buffer(13)]], \
      constant SplitParams& p [[buffer(14)]], device const uint* parent_histogram [[buffer(15)]], \
      device const HistSubtract* subtraction [[buffer(16)]], device atomic_uint* node_cut [[buffer(17)]], \
      device atomic_uint* statistics [[buffer(18)]], device const Split* inherited [[buffer(19)]], \
      device const uint* node_list [[buffer(20)]], constant ScreenParams& sp [[buffer(21)]], \
      uint2 id [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    if (tid >= 32) return; \
    evaluate_screened_feature_simd<scorer, mode, dense, true, true>(histogram, scales, cuts, counts, minima, monotone, \
        bounds, allowed, output, node_sums, p, parent_histogram, subtraction, node_cut, statistics, \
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
        bounds, allowed, output, node_sums, p, histogram, nullptr, nullptr, statistics, nullptr, \
        sp, id, tid); \
  }
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_simd, 0, false, false)
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_simd, 1, false, false)
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score_simd, 2, false, false)
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_simd_missing_native, 1, false, true)
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score_simd_missing_native, 2, false, true)
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_simd_native, 1, true, true)
SCREEN_SIMD_ROOT_KERNEL(evaluate_splits_screened_root_gain_stats_score_simd_native, 2, true, true)
#undef SCREEN_SIMD_ROOT_KERNEL
#undef SCREEN_SIMD_SPLIT_KERNEL
#undef SCREEN_SIMD_SPLIT_IMPL
#undef SCREEN_ROOT_KERNEL
#undef SCREEN_ROOT_ARGUMENTS
#undef SCREEN_SPLIT_KERNEL
#undef SCREEN_SPLIT_ARGUMENTS
#undef SCREEN_SPLIT_STORAGE
