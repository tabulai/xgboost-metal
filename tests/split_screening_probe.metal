// Test-only library: the production metallib does not contain this entry point.
// For each candidate, run every exact scalar scorer family and the screening
// enclosure used by scalar_screen.metal.h on the same integer statistics.
#include "boost.metal"

// The full and screened scorers share the significand divider. Keep a
// separate one-bit-at-a-time oracle for both its quotient and remainder.
inline bool digits_match(long2 raw) {
  ulong d = (as_type<ulong>(raw.y) & kCoxFraction) | (1ul << 52);
  ulong r = (raw.x & 1) ? d - 1 : as_type<ulong>(raw.x) & kCoxFraction;
  ulong remainder = r, fraction = quotient_digits<5>(d, remainder), expected = 0;
  ulong short_rem = r, short_fraction = quotient_digits<2>(d, short_rem);
  for (uint i = 0; i < 55; ++i) {
    r <<= 1;
    expected = (expected << 1) | ulong(r >= d);
    if (r >= d) r -= d;
    if (i == 21 && (short_rem != r || short_fraction != expected)) return false;
  }
  return remainder == r && fraction == expected;
}

inline bool minimum_matches(float scale, float minimum) {
  uint power = (as_type<uint>(scale) >> 23) & 255u;
  if (power < 2 || power > 253) return true;
  ulong first = screen_minimum_hessian(minimum, power);
  if (first < kCoxSign && !scalar_valid_hessian(split_stat_value_bits(long(first), scale), minimum))
    return false;
  long previous = long(min(first - 1, kCoxSign - 1));
  return !scalar_valid_hessian(split_stat_value_bits(previous, scale), minimum);
}

// Check the unrounded score as well as the final gain. A binary64 error
// may disappear in float32 until two nearly equal scores are subtracted.
inline bool score_matches(long2 raw, float2 scale, constant SplitParams& p) {
  if (raw.y <= 0) return true;
  auto sum = scalar_histogram_sum(raw, scale);
  auto curvature = cox_add_bits(sum.y, cox_float_bits(p.reg_lambda));
  return screen_score(sum.x, curvature) == hist_gain_bits(sum, 0, false, p);
}

kernel void screen_probe_candidates(device const long4* sums [[buffer(0)]],
                                    device const float2* scales [[buffer(1)]],
                                    device uint4* exact [[buffer(2)]],
                                    device float4* enclosure [[buffer(3)]],
                                    device uint4* parents [[buffer(4)]],
                                    device uint4* screened [[buffer(5)]],
                                    constant SplitParams& p [[buffer(6)]],
                                    uint i [[thread_position_in_grid]]) {
  if (i >= p.nodes) return;
  long4 value = sums[i];
  long2 left(value.x, value.y), right(value.z, value.w), total = left + right;
  float2 scale = scales[i], bounds(-INFINITY, INFINITY);
  auto fast = scalar_histogram_sum_fast(total, scale);
  auto generic = scalar_histogram_sum(total, scale);
  float2 fused = scalar_weight_gain_fused(fast, p, bounds);
  float stats_gain = scalar_gain_fast(fast, scalar_weight(fast, p, bounds), p);
  float generic_gain = scalar_gain_fast(generic, scalar_weight(generic, p, bounds), p);
  Split a = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0}, b = a, c = a, d = a;
  ulong before = hist_parent_gain(fast, fused.x, bounds, p);
  consider_split_score_fused(a, left, right, scale, 0, 0, 0, 0, bounds, before, p);
  consider_split_stats_fast<false, true>(b, left, right, scale, 0, 0, 0, 0, bounds, before, p);
  consider_split_gain<false>(c, left, right, scale, 0, 0, 0, 0, bounds, hist_gain_bits(generic, 0, false, p), p);
  float parent_lo = 0, parent_hi = 0, lo = 0, hi = 0;
  bool parent = screen_parent_gain(total, scale, p, parent_lo, parent_hi);
  uint result = parent ? screen_candidate(left, right, scale, parent_lo, parent_hi, p, lo, hi) : 3u;
  exact[i] = uint4(as_type<uint>(a.gain), as_type<uint>(b.gain), as_type<uint>(c.gain), result);
  enclosure[i] = float4(lo, hi, parent_lo, parent_hi);
  parents[i] = uint4(as_type<uint>(fused.y), as_type<uint>(stats_gain), as_type<uint>(generic_gain), uint(parent));
  screen_exact<2>(d, left, right, scale, 0, 0, 0, p);
  uint check = uint(score_matches(left, scale, p) && score_matches(right, scale, p) &&
                    score_matches(total, scale, p));
  if (!digits_match(left) || !digits_match(right)) check = 2u;
  if (!minimum_matches(scale.y, p.min_child_weight)) check = 3u;
  ulong2 serial(0);
  for (uint row = i & ~31u; row <= i; ++row) serial += as_type<ulong2>(sums[row].xy);
  if (any(histogram_simd_total<true>(as_type<ulong2>(left)) != serial)) check = 4u;
  screened[i] = uint4(as_type<uint>(d.gain),
                      as_type<uint>(a.left_weight) ^ as_type<uint>(d.left_weight),
                      as_type<uint>(a.right_weight) ^ as_type<uint>(d.right_weight),
                      check);
}
