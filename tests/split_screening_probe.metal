// Test-only library: the production metallib does not contain this entry point.
// For each candidate, run every exact scalar scorer family and the screening
// enclosure used by scalar_screen.metal.h on the same integer statistics.
#include "boost.metal"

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
  consider_split_score_fused(a, left, right, scale, 0, 0, 0, 0, bounds, fused.y, p);
  consider_split_stats_fast<false, true>(b, left, right, scale, 0, 0, 0, 0, bounds, stats_gain, p);
  consider_split_gain<false>(c, left, right, scale, 0, 0, 0, 0, bounds, generic_gain, p);
  float parent_lo = 0, parent_hi = 0, lo = 0, hi = 0;
  bool parent = screen_parent_gain(total, scale, p, parent_lo, parent_hi);
  uint result = parent ? screen_candidate(left, right, scale, parent_lo, parent_hi, p, lo, hi) : 3u;
  exact[i] = uint4(as_type<uint>(a.gain), as_type<uint>(b.gain), as_type<uint>(c.gain), result);
  enclosure[i] = float4(lo, hi, parent_lo, parent_hi);
  parents[i] = uint4(as_type<uint>(fused.y), as_type<uint>(stats_gain), as_type<uint>(generic_gain), uint(parent));
  screen_exact<2>(d, left, right, scale, 0, 0, 0, p);
  screened[i] = uint4(as_type<uint>(d.gain),
                      as_type<uint>(a.left_weight) ^ as_type<uint>(d.left_weight),
                      as_type<uint>(a.right_weight) ^ as_type<uint>(d.right_weight),
                      uint(score_matches(left, scale, p) && score_matches(right, scale, p) &&
                           score_matches(total, scale, p)));
}
