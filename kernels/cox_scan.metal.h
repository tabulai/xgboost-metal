// An ordered binary64 sum cannot be replaced by an ordinary parallel reduction.
// Inside one binade, however, each addition is an integer translation on the
// accumulator's ULP lattice. Only exact halfway cases depend on its low bit.
// Compose both parity paths per tile, then check the actual carry against the
// interval where every intermediate stays inside that binade. A failed check
// replays the tile with binary64 addition. Estimates only choose the lattice;
// they never determine an accepted result.
struct CoxEstimate { SurvivalSum sum; uint4 reset; };
struct CoxTransform { long2 increment; long lower, upper; int exponent; uint kind; };
static_assert(sizeof(CoxEstimate) == kCoxEstimateBytes, "Cox estimate layout");
static_assert(sizeof(CoxTransform) == kCoxTransformBytes, "Cox transform layout");

inline bool cox_segment_start(device const float* labels, device const uint* order, ulong row) {
  return !row || (as_type<uint>(labels[order[row]]) & 0x7fffffffu) !=
                    (as_type<uint>(labels[order[row - 1]]) & 0x7fffffffu);
}
inline SurvivalReal cox_estimate(ulong value) {
  uint power = uint((value >> 52) & 2047);
  if (power == 2047) return sr((value & kCoxFraction) ? NAN : (value & kCoxSign ? -INFINITY : INFINITY));
  if (!(value & ~kCoxSign)) return sr(value & kCoxSign ? -0.0f : 0.0f);
  int exponent;
  ulong mantissa = cox_finite_significand(value, exponent);
  float high = float(mantissa), low = float(long(mantissa) - long(high));
  auto result = extended_normalize(float2(high, low), exponent - 52);
  return value & kCoxSign ? -result : result;
}
inline CoxEstimate cox_estimate_zero() { return CoxEstimate{survival_zero(), uint4(0)}; }
inline CoxEstimate cox_estimate_join(CoxEstimate a, CoxEstimate b) {
  return CoxEstimate{SurvivalSum{b.reset.x ? b.sum.value : a.sum.value + b.sum.value,
                                 a.sum.weight + b.sum.weight}, a.reset | b.reset};
}
inline CoxEstimate cox_estimate_warp(CoxEstimate value, uint lane) {
  for (ushort delta = 1; delta < 32; delta *= 2) {
    CoxEstimate previous{SurvivalSum{survival_shuffle_up(value.sum.value, delta),
                                     survival_shuffle_up(value.sum.weight, delta)},
                          simd_shuffle_up(value.reset, delta)};
    if (lane >= delta) value = cox_estimate_join(previous, value);
  }
  return value;
}
inline CoxEstimate cox_estimate_tile(CoxEstimate value, threadgroup CoxEstimate* warps, uint tid) {
  uint lane = tid & 31, warp = tid / 32;
  value = cox_estimate_warp(value, lane);
  if (lane == 31) warps[warp] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!warp) {
    auto total = cox_estimate_warp(lane < 8 ? warps[lane] : cox_estimate_zero(), lane);
    if (lane < 8) warps[lane] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return warp ? cox_estimate_join(warps[warp - 1], value) : value;
}
kernel void cox_scan_estimates(device const ulong2* input [[buffer(0)]],
                                device const float* labels [[buffer(1)]],
                                device const uint* order [[buffer(2)]],
                                device CoxEstimate* totals [[buffer(3)]],
                                constant CoxScanParams& p [[buffer(4)]],
                                uint block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup CoxEstimate warps[8];
  ulong row = ulong(block) * kCoxScanRows + tid;
  auto value = cox_estimate_zero();
  if (row < p.rows) {
    auto bits = input[row];
    value.sum = SurvivalSum{cox_estimate(bits.x), cox_estimate(bits.y)};
    value.reset.x = p.segmented && cox_segment_start(labels, order, row);
  }
  value = cox_estimate_tile(value, warps, tid);
  if (tid == 255) totals[block] = value;
}
kernel void cox_estimate_scan_tiles(device const CoxEstimate* input [[buffer(0)]],
                                    device CoxEstimate* output [[buffer(1)]],
                                    device CoxEstimate* totals [[buffer(2)]],
                                    constant CoxScanParams& p [[buffer(3)]],
                                    uint block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup CoxEstimate warps[8];
  ulong row = ulong(block) * kCoxScanRows + tid;
  auto value = cox_estimate_tile(row < p.rows ? input[row] : cox_estimate_zero(), warps, tid);
  if (row < p.rows) output[row] = value;
  if (tid == 255) totals[block] = value;
}
kernel void cox_estimate_scan_offsets(device CoxEstimate* output [[buffer(0)]],
                                      device const CoxEstimate* totals [[buffer(1)]],
                                      constant CoxScanParams& p [[buffer(2)]], uint row [[thread_position_in_grid]]) {
  if (row >= p.rows || row < kCoxScanRows) return;
  output[row] = cox_estimate_join(totals[row / kCoxScanRows - 1], output[row]);
}

inline bool cox_lattice_increment(ulong value, int exponent, thread long2& result) {
  if (!(value & ~kCoxSign)) { result = 0; return true; }
  if (((value >> 52) & 2047) == 2047) return false;
  int power;
  ulong mantissa = cox_finite_significand(value, power);
  int shift = exponent - power;
  if (shift < -1) return false;  // Keeps 256 composed increments inside int64.
  if (shift <= 0) result = long2(long(mantissa << uint(-shift)));
  else if (shift > 53) result = 0;
  else {
    ulong whole = mantissa >> uint(shift), remainder = mantissa & ((1ul << uint(shift)) - 1);
    ulong halfway = 1ul << uint(shift - 1);
    if (remainder == halfway) result = long2(long(whole + (whole & 1)), long(whole + ((whole & 1) ^ 1)));
    else result = long2(long(whole + ulong(remainder > halfway)));
  }
  if (value & kCoxSign) result = -result;
  return true;
}
inline long cox_shuffle_up_integer(long value, ushort delta) {
  return as_type<long>(simd_shuffle_up(as_type<uint2>(value), delta));
}
inline long2 cox_compose_increments(long2 before, long2 after) {
  return before + long2(after[ulong(before.x) & 1], after[ulong(before.y + 1) & 1]);
}
inline long2 cox_increment_prefix(long2 increment, uint lane) {
  for (ushort delta = 1; delta < 32; delta *= 2) {
    long2 previous(cox_shuffle_up_integer(increment.x, delta), cox_shuffle_up_integer(increment.y, delta));
    if (lane >= delta) increment = cox_compose_increments(previous, increment);
  }
  return increment;
}

// Each segment can start at its own last reset. Keep all shuffle
// sources active even when the lanes have different segment lengths.
inline ulong cox_segmented_warp(ulong own, uint resets, ulong initial, uint lane, uint count,
                                thread ulong& carry) {
  uint through = min(lane, count - 1u);
  uint prior = resets & (0xffffffffu >> (31u - through));
  uint begin = prior ? 32u - clz(prior) : 0u;
  ulong restart = cox_shuffle_bits(own, ushort(begin ? begin - 1u : 0u));
  ulong result = begin ? restart : initial;
  uint length = through + 1u - begin;
  uint iterations = simd_max(length);
  for (uint i = 0; i < iterations; ++i) {
    auto value = cox_shuffle_bits(own, ushort(min(through, begin + i)));
    if (i < length) result = cox_add_bits(result, value);
  }
  carry = cox_shuffle_bits(result, ushort(count - 1u));
  return result;
}

// Accept the longest exact run within one binade. Perform a single
// ordered addition at its boundary and restart the lattice at the new
// exponent. Bound the retries for cancellation or special values.
inline ulong cox_ordered_warp(ulong own, uint reset, ulong initial, uint lane, uint count,
                              thread ulong& carry) {
  uint resets = uint(simd_vote::vote_t(simd_ballot(reset != 0)));
  if (resets) return cox_segmented_warp(own, resets, initial, lane, count, carry);
  if (simd_all(own == 0)) { carry = cox_add_bits(initial, 0); return carry; }
  ulong result = 0;
  carry = initial;
  uint start = 0;
  for (uint attempt = 0; attempt < 4; ++attempt) {
    uint power = uint((carry >> 52) & 2047);
    long2 increment(0);
    bool valid = cox_lattice_increment(lane < start ? 0ul : own, int(power) - 1023, increment);
    increment = cox_increment_prefix(increment, lane);
    bool negative = (carry & kCoxSign) != 0;
    long mantissa = long((carry & kCoxFraction) | (1ul << 52));
    if (negative) mantissa = -mantissa;
    long next = mantissa + increment[ulong(mantissa) & 1];
    long lower = negative ? -(1l << 53) + 2 : (1l << 52) + 2;
    long upper = negative ? -(1l << 52) - 2 : (1l << 53) - 2;
    valid = valid && power && power != 2047 && mantissa >= lower && mantissa <= upper &&
            next >= lower && next <= upper;
    uint failed = uint(simd_vote::vote_t(simd_ballot(lane >= start && !valid)));
    uint stop = failed ? min(count, ctz(failed)) : count;
    if (stop > start) {
      if (lane >= start && lane < stop)
        result = (carry & ~kCoxFraction) | (ulong(negative ? -next : next) & kCoxFraction);
      carry = cox_shuffle_bits(result, ushort(stop - 1u));
    }
    if (stop == count) return result;
    carry = cox_add_bits(carry, cox_shuffle_bits(own, ushort(stop)));
    if (lane == stop) result = carry;
    start = stop + 1;
    if (start == count) return result;
  }
  for (uint i = start; i < count; ++i) {
    carry = cox_add_bits(carry, cox_shuffle_bits(own, ushort(i)));
    if (lane == i) result = carry;
  }
  return result;
}

inline CoxTransform cox_build_transform(device const ulong2* input, device const float* labels,
                                        device const uint* order, uint block, uint channel,
                                        SurvivalReal estimate, ulong seed, constant CoxScanParams& p, uint lane) {
  CoxTransform result{long2(0), 0, -1, 0, 0};
  ulong begin = ulong(block) * kCoxScanRows, end = min(begin + kCoxScanRows, ulong(p.rows));
  // The last reset makes the outgoing carry independent of all earlier
  // rows. The first tile likewise starts with a known seed. Resolve both
  // here so they do not stall the serial part of the scan.
  uint last = 0;
  if (!channel && p.segmented) {
    for (ulong row = begin + lane; row < end; row += 32)
      if (cox_segment_start(labels, order, row)) last = uint(row - begin + 1);
    last = simd_max(last);
  }
  if (!block || last) {
    ulong sum = last ? input[begin + last - 1][channel] : seed;
    for (ulong base = begin + last; base < end; base += 32) {
      ulong own = base + lane < end ? input[base + lane][channel] : 0;
      cox_ordered_warp(own, 0, sum, lane, uint(min(32ul, end - base)), sum);
    }
    result.kind = 2;
    result.increment.x = as_type<long>(sum);
    return result;
  }

  int exponent = estimate.exponent - 1;
  bool valid = isfinite(estimate.significand.x) && estimate.significand.x != 0 &&
               exponent >= -1022 && exponent <= 1023;
  bool all_zero = true, minus_zero = true;
  long2 carry(0);
  long low = 0, high = 0;
  for (ulong base = begin; base < end; base += 32) {
    ulong row = base + lane;
    ulong value = row < end ? input[row][channel] : 0;
    all_zero = all_zero && !(value & ~kCoxSign);
    minus_zero = minus_zero && (row >= end || (value & kCoxSign));
    long2 increment(0);
    if (valid) valid = cox_lattice_increment(value, exponent, increment);
    // Unlike a real-valued reduction, integer translation composition is
    // associative. Save the extremes over *all* prefixes and both incoming
    // parities, including the prefixes inside each SIMD group.
    auto path = cox_compose_increments(carry, cox_increment_prefix(increment, lane));
    low = min(low, min(path.x, path.y));
    high = max(high, max(path.x, path.y));
    carry = as_type<long2>(simd_broadcast(as_type<uint4>(path), 31));
  }
  if (simd_all(all_zero)) {
    result.kind = 3;
    result.increment.x = as_type<long>(simd_all(minus_zero) ? kCoxSign : 0ul);
  } else if (simd_all(valid)) {
    for (ushort delta = 16; delta; delta >>= 1) {
      long2 peer = as_type<long2>(simd_shuffle_down(as_type<uint4>(long2(low, high)), delta));
      low = min(low, peer.x);
      high = max(high, peer.y);
    }
    // A two-ULP guard keeps both rounded and unrounded intermediates away from
    // the boundary where the spacing changes. Include both incoming parities.
    bool negative = estimate.significand.x < 0;
    long lower = negative ? -(1l << 53) + 2 : (1l << 52) + 2;
    long upper = negative ? -(1l << 52) - 2 : (1l << 53) - 2;
    result.increment = carry;
    result.lower = lower - low;
    result.upper = upper - high;
    result.exponent = exponent;
    result.kind = 1;
  }
  return result;
}

kernel void cox_scan_transforms(device const ulong2* input [[buffer(0)]],
                                 device const float* labels [[buffer(1)]],
                                 device const uint* order [[buffer(2)]],
                                 device const ulong2* seed [[buffer(3)]],
                                 device const CoxEstimate* estimates [[buffer(4)]],
                                 device CoxTransform* output [[buffer(5)]],
                                 constant CoxScanParams& p [[buffer(6)]],
                                 uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  uint block = group.x, channel = group.y;
  ulong initial = seed[0][channel];
  auto estimate = cox_estimate(initial);
  if (block) {
    auto prefix = estimates[block - 1];
    if (channel) estimate = estimate + prefix.sum.weight;
    else estimate = prefix.reset.x ? prefix.sum.value : estimate + prefix.sum.value;
  }
  auto transform = cox_build_transform(input, labels, order, block, channel, estimate, initial, p, lane);
  if (!lane) output[2 * block + channel] = transform;
}

inline CoxTransform cox_shuffle_transform(CoxTransform value, ushort lane) {
  value.increment.x = as_type<long>(cox_shuffle_bits(as_type<ulong>(value.increment.x), lane));
  value.increment.y = as_type<long>(cox_shuffle_bits(as_type<ulong>(value.increment.y), lane));
  value.lower = as_type<long>(cox_shuffle_bits(as_type<ulong>(value.lower), lane));
  value.upper = as_type<long>(cox_shuffle_bits(as_type<ulong>(value.upper), lane));
  value.exponent = simd_shuffle(value.exponent, lane);
  value.kind = simd_shuffle(value.kind, lane);
  return value;
}
inline bool cox_apply_transform(CoxTransform t, thread ulong& sum) {
  if (t.kind == 2) { sum = as_type<ulong>(t.increment.x); return true; }
  uint power = uint((sum >> 52) & 2047);
  if (t.kind == 3 && power != 2047) {
    if (!(sum & ~kCoxSign)) sum &= as_type<ulong>(t.increment.x);
    return true;
  }
  if (t.kind != 1 || !power || power == 2047 || int(power) - 1023 != t.exponent) return false;
  long mantissa = long((sum & kCoxFraction) | (1ul << 52));
  if (sum & kCoxSign) mantissa = -mantissa;
  if (mantissa < t.lower || mantissa > t.upper) return false;
  mantissa += t.increment[ulong(mantissa) & 1];
  ulong magnitude = ulong(mantissa < 0 ? -mantissa : mantissa);
  sum = (mantissa < 0 ? kCoxSign : 0) | (ulong(power) << 52) | (magnitude & kCoxFraction);
  return true;
}
// Compose up to 32 tile transforms in parallel. A known reset produces
// its own output. For a common binade, check each *incoming* mantissa
// against its tile's certified interval before accepting any carries.
inline bool cox_carry_batch(CoxTransform t, uint lane, uint count, ulong sum,
                             thread ulong& incoming, thread ulong& next) {
  if (simd_all(t.kind == 2 || lane >= count)) {
    next = as_type<ulong>(t.increment.x);
  } else {
    uint power = uint((sum >> 52) & 2047);
    if (simd_all(t.kind == 3 || lane >= count) && power != 2047 && sum != kCoxSign) {
      incoming = next = sum;
      return true;
    }
    // A nonempty interval bounds each translation by the width of
    // one binade (2^52). Even 32 composed translations fit in int64.
    bool use = lane < count && t.kind == 1 && t.exponent == int(power) - 1023 && t.lower <= t.upper;
    if (!power || power == 2047 || !simd_all(use || t.kind == 3 || lane >= count)) return false;
    long2 path = cox_increment_prefix(use ? t.increment : long2(0), lane);
    bool negative = (sum & kCoxSign) != 0;
    long mantissa = long((sum & kCoxFraction) | (1ul << 52));
    if (negative) mantissa = -mantissa;
    long after = mantissa + path[ulong(mantissa) & 1];
    long before = cox_shuffle_up_integer(after, 1);
    if (!lane) before = mantissa;
    if (!simd_all(!use || (before >= t.lower && before <= t.upper))) return false;
    next = (sum & ~kCoxFraction) | (ulong(negative ? -after : after) & kCoxFraction);
  }
  incoming = as_type<ulong>(simd_shuffle_up(as_type<uint2>(next), 1));
  if (!lane) incoming = sum;
  next = cox_shuffle_bits(next, ushort(count - 1u));
  return true;
}
kernel void cox_scan_carries(device const ulong2* input [[buffer(0)]],
                              device const ulong2* seed [[buffer(1)]],
                              device const CoxTransform* transforms [[buffer(2)]],
                              device ulong* starts [[buffer(3)]],
                              constant CoxScanParams& p [[buffer(4)]],
                              uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  // A reset fixes its tile's outgoing sum regardless of the incoming
  // carry. Start one independent chain per such tile. The preceding
  // chain still supplies that tile's incoming carry for the replay.
  uint channel = p.segmented ? uint(group == 0) : group;
  bool chain = p.segmented && !channel;
  ulong sum = seed[0][channel], first = 0;
  if (chain) {
    first = group;
    if (first == 1 && !lane) starts[0] = sum;
    auto head = transforms[2 * (first - 1)];
    if (head.kind != 2) return;
    sum = as_type<ulong>(head.increment.x);
  }
  for (ulong base = first; base < p.blocks; base += 32) {
    CoxTransform empty{long2(0), 0, -1, 0, 0};
    auto local = base + lane < p.blocks ? transforms[2 * (base + lane) + channel] : empty;
    uint count = uint(min(32ul, p.blocks - base));
    if (chain) {
      uint reset = uint(simd_vote::vote_t(simd_ballot(local.kind == 2)));
      if (reset) count = ctz(reset);
    }
    ulong incoming, next;
    if (count && cox_carry_batch(local, lane, count, sum, incoming, next)) {
      if (lane < count) starts[2 * (base + lane) + channel] = incoming;
      sum = next;
    } else for (ushort j = 0; j < count; ++j) {
      if (j == lane) starts[2 * (base + j) + channel] = sum;
      if (cox_apply_transform(cox_shuffle_transform(local, j), sum)) continue;
      ulong begin = (base + j) * kCoxScanRows, end = min(begin + kCoxScanRows, ulong(p.rows));
      for (ulong batch = begin; batch < end; batch += 32) {
        ulong row = batch + lane;
        ulong own = row < end ? input[row][channel] : 0;
        // Every reset tile was resolved by cox_build_transform.
        cox_ordered_warp(own, 0, sum, lane, uint(min(32ul, end - batch)), sum);
      }
    }
    if (count < 32) {
      if (!lane) starts[2 * (base + count) + channel] = sum;
      return;
    }
  }
  if (!lane) starts[2 * p.blocks + channel] = sum;
}

kernel void cox_scan_replay(device const ulong2* input [[buffer(0)]],
                             device const float* labels [[buffer(1)]],
                             device const uint* order [[buffer(2)]],
                             device const ulong2* starts [[buffer(3)]],
                             device ulong* output [[buffer(4)]],
                             constant CoxScanParams& p [[buffer(5)]],
                             uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  uint block = group.x, channel = group.y;
  ulong sum = starts[block][channel];
  ulong begin = ulong(block) * kCoxScanRows, end = min(begin + kCoxScanRows, ulong(p.rows));
  for (ulong base = begin; base < end; base += 32) {
    ulong row = base + lane;
    ulong own = row < end ? input[row][channel] : 0;
    uint reset = row < end && !channel && p.segmented && cox_segment_start(labels, order, row);
    uint count = uint(min(32ul, end - base));
    ulong result = cox_ordered_warp(own, reset, sum, lane, count, sum);
    if (row < end) output[2 * row + channel] = result;
  }
}
