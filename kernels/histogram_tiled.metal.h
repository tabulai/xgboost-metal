// Histogram dataflow variants for scalar GPU-driven trees (at most 256 bins).
// They change only where bin codes are loaded from, how threadgroups find their
// task, how a single owner publishes its slice, and how a verified constant
// Hessian is summed. Every (row, feature) pair still contributes the same exact
// modulo-2^64 integer gradient and Hessian, so the resulting histograms are
// bit-identical to the original kernels.

// Derived uint8 bin copy. Word group g holds features 4g..4g+3, one byte each,
// and `chunk` consecutive word groups are interleaved per row:
// index = (g / chunk * rows + row) * chunk + g % chunk. A grouped task then
// replaces up to four scattered 2-byte column gathers with one 4-byte load.
// Code 255 marks a missing value only when histogram bins <= 255; with 256
// bins it is an ordinary bin. Missing values then need `mask`: their byte is
// zero and pack_histogram_missing flags them in a plane after the words.
// Any code that cannot be represented sets `invalid`, and the host keeps
// using the canonical uint16 storage instead.
kernel void pack_histogram_bins(device const ushort* bins [[buffer(0)]],
                                device uint* packed [[buffer(1)]],
                                device atomic_uint* invalid [[buffer(2)]],
                                constant PackBinsParams& p [[buffer(3)]],
                                uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.rows) return;
  uint word = 0;
  bool unrepresentable = false;
  for (uint k = 0; k < 4; ++k) {
    uint feature = id.y * 4 + k;
    if (feature >= p.cols) break;
    uint code = load_bin(bins, ulong(feature) * p.rows + id.x, p.bins);
    if (code == 0xffffffffu) {
      unrepresentable = unrepresentable || (p.bins > 255 && !p.mask);
      code = p.mask ? 0u : 255u;
    } else {
      unrepresentable = unrepresentable || code > 255 || (code == 255 && p.bins <= 255);
    }
    word |= (code & 255u) << (8 * k);
  }
  if (unrepresentable) atomic_store_explicit(invalid, 1, memory_order_relaxed);
  packed[(ulong(id.y / p.chunk) * p.rows + id.x) * p.chunk + id.y % p.chunk] = word;
}

// Missing-flag plane for 256 bins with missing values, where no byte code is
// free. One ushort per row and chunk follows the packed words (two ushorts
// each); bit 4 * (word group % chunk) + k flags feature k of a word group.
// A chunk holds at most four word groups, so sixteen bits suffice.
inline ulong packed_missing_plane(uint rows, uint cols, uint chunk) {
  return ulong((((cols + 3) / 4 + chunk - 1) / chunk) * chunk) * rows * 2;
}
kernel void pack_histogram_missing(device const ushort* bins [[buffer(0)]],
                                   device ushort* packed [[buffer(1)]],
                                   constant PackBinsParams& p [[buffer(2)]],
                                   uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.rows) return;
  uint flags = 0;
  for (uint k = 0; k < 4 * p.chunk; ++k) {
    uint feature = id.y * 4 * p.chunk + k;
    if (feature >= p.cols) break;
    if (load_bin(bins, ulong(feature) * p.rows + id.x, p.bins) == 0xffffffffu) flags |= 1u << k;
  }
  packed[packed_missing_plane(p.rows, p.cols, p.chunk) + ulong(id.y) * p.rows + id.x] = ushort(flags);
}

struct HistogramWork { uint begin, end, node, feature, tile; bool single, first_tile; };

// Original records name their feature group. Row-tile records name only rows:
// the threadgroup index supplies the group, either group-major (all tiles of a
// group adjacent) or tile-major (all groups of a tile adjacent). The grid then
// holds tiles x groups threadgroups, so the tile count is grid / groups.
inline HistogramWork histogram_work(device const HistTask* tasks, constant HistParams& p,
                                    uint block, uint grid) {
  HistTask task;
  uint feature, tile = block;
  if (p.tasks & kHistogramTileRecords) {
    uint groups = (p.cols - 1) / p.padding0 + 1;
    uint group;
    if (p.tasks & kHistogramTileMajor) {
      tile = block / groups;
      group = block - tile * groups;
    } else {
      uint tiles = grid / groups;
      group = block / tiles;
      tile = block - group * tiles;
    }
    // A nonsampled root has one contiguous range and no parent. Its
    // single output group leaves padding1 free to carry the tile width.
    if (p.tasks & kHistogramDirectRoot) {
      uint begin = tile * p.padding1;
      uint tags = (tile == 0 ? kHistogramFirstTileTag : 0u) |
                  (p.rows <= p.padding1 ? kHistogramSingleOwnerTag : 0u);
      task = HistTask{begin, begin + min(p.padding1, p.rows - begin), tags, 0};
    } else {
      task = tasks[tile];
    }
    feature = group * p.padding0;
  } else {
    task = tasks[block];
    feature = task.feature;
  }
  return HistogramWork{task.begin, task.end, task.node & kHistogramNodeMask, feature, tile,
                       (task.node & kHistogramSingleOwnerTag) != 0,
                       (task.node & kHistogramFirstTileTag) != 0};
}

// Every feature group of a row tile has the same total. Compute it once so
// a dense histogram can recover bin 0 even when it skipped those rows.
kernel void histogram_tile_sums(device const uint* row_ids [[buffer(0)]],
                                device const long2* gradients [[buffer(1)]],
                                device const HistTask* tasks [[buffer(2)]],
                                device const uint* histogram_grid [[buffer(3)]],
                                device long2* totals [[buffer(4)]],
                                constant HistParams& p [[buffer(5)]],
                                uint tile [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  uint groups = (p.cols - 1) / p.padding0 + 1;
  if (tile >= histogram_grid[0] / groups) return;
  HistTask task = tasks[tile];
  ulong2 total(0);
  for (uint i = task.begin + tid; i < task.end; i += 256)
    total += as_type<ulong2>(gradients[ulong(p.group) * p.rows + row_ids[i]]);
  threadgroup ulong2 partial[8];
  uint lane = tid & 31;
  total = histogram_missing_reduce(total, lane);
  if (lane == 0) partial[tid >> 5] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    total = 0;
    for (uint i = 0; i < 8; ++i) total += partial[i];
    totals[tile] = as_type<long2>(total);
  }
}

// Constant quantized Hessians. When every row's quantized Hessian equals the
// first row's (unweighted squared error: rint(1.0f * scale) for each row), a
// bin's Hessian sum is its row count times that constant, modulo 2^64. The
// histogram kernels then add only gradients plus a 32-bit count and multiply
// at flush. Any other value sets `mismatch`, and every task of the tree then
// uses the original 16-byte sums.
kernel void histogram_unit_hessian_check(device const long2* gradients [[buffer(0)]],
                                         device atomic_uint* mismatch [[buffer(1)]],
                                         constant HistParams& p [[buffer(2)]],
                                         uint id [[thread_position_in_grid]]) {
  ulong base = ulong(p.group) * p.rows;
  long unit = gradients[base].y;
  bool differs = id < p.rows && gradients[base + id].y != unit;
  if (simd_any(differs) && simd_is_first()) atomic_store_explicit(mismatch, 1, memory_order_relaxed);
}

struct HistogramSlice {
  uint begin, end, feature, features, length, bins_per_feature;
  ulong global_begin;
  bool single;
};

inline uint histogram_row(device const uint* ids, constant HistParams& p, uint index) {
  return (p.tasks & kHistogramDirectRoot) ? index : ids[index];
}

template <bool CertI32> struct HistogramFirstBinSum { using Type = ulong2; };
template <> struct HistogramFirstBinSum<true> { using Type = uint2; };

inline void histogram_publish_bin(device atomic_uint* hist, ulong offset, long2 value, bool single) {
  if (single) {
    *reinterpret_cast<device uint4*>(hist + offset) = as_type<uint4>(value);
  } else if (value.x != 0 || value.y != 0) {
    add64(hist + offset, value.x);
    add64(hist + offset + 2, value.y);
  }
}

// With a certified H = |G|, accumulate positive and negative gradients
// separately. Each row contributes to just one 64-bit sum. Combining them
// after the barrier recovers both statistics, including cancellation.
inline void histogram_add_signed(threadgroup atomic_uint* dst, long g) {
  add64(dst + (g < 0 ? 2u : 0u), g);
}
// The four packed features are independent. Issue all low halves before
// consuming the returned words to propagate their individual carries.
template <bool SkipZero>
inline void histogram_add_side4(threadgroup atomic_uint* local, uint word, uint bins, uint side, ulong amount) {
  uint4 codes = uint4(as_type<uchar4>(word));
  uint4 idx = (codes + uint4(0, 1, 2, 3) * bins) * 4u + side;
  uint2 bits = as_type<uint2>(amount);
  uint4 old(0);
  #pragma unroll
  for (uint f = 0; f < 4; ++f)
    if (!SkipZero || codes[f])
      old[f] = atomic_fetch_add_explicit(local + idx[f], bits.x, memory_order_relaxed);
  #pragma unroll
  for (uint f = 0; f < 4; ++f)
    if (!SkipZero || codes[f])
      atomic_fetch_add_explicit(local + idx[f] + 1, bits.y + uint(old[f] + bits.x < old[f]), memory_order_relaxed);
}
template <bool SkipZero>
inline void histogram_add_signed4(threadgroup atomic_uint* local, uint word, uint bins, long gradient) {
  histogram_add_side4<SkipZero>(local, word, bins, gradient < 0 ? 2u : 0u, as_type<ulong>(gradient));
}

// Keep all four features in one loop even when only some lanes see
// missing values. An absent lane adds zero to a lane-dependent slot,
// avoiding the otherwise heavily contended zero-bin address.
inline void histogram_masked_unit4(threadgroup atomic_uint* local, threadgroup atomic_uint* counts,
                                    thread ulong2* missing, uint word, uint absent, ulong bits, uint tid) {
  uint4 valid = 1u - ((uint4(absent) >> uint4(0, 1, 2, 3)) & 1u);
  uint4 code = select(uint4(tid & 255u), uint4(as_type<uchar4>(word)), valid != 0u);
  uint4 idx = code + uint4(0, 256, 512, 768);
  uint4 lo = uint(bits) & (0u - valid), hi = uint(bits >> 32) & (0u - valid);
  uint4 old;
  #pragma unroll
  for (uint f = 0; f < 4; ++f)
    old[f] = atomic_fetch_add_explicit(local + 2u * idx[f], lo[f], memory_order_relaxed);
  #pragma unroll
  for (uint f = 0; f < 4; ++f) {
    uint carry = uint(old[f] + lo[f] < old[f]);
    atomic_fetch_add_explicit(local + 2u * idx[f] + 1u, hi[f] + carry, memory_order_relaxed);
    atomic_fetch_add_explicit(counts + idx[f], valid[f], memory_order_relaxed);
    missing[f] += ulong2(valid[f] ? 0ul : bits, 1u - valid[f]);
  }
}

inline long2 histogram_signed_pair(threadgroup atomic_uint* src, bool doubled = false) {
  ulong positive = as_type<ulong>(load64(src));
  ulong negative = as_type<ulong>(load64(src + 2));
  if (doubled) {
    // Store H+G and H-G, one of which vanishes except on floored rows.
    // Their sum is 2H. An unsigned shift recovers H exactly since
    // the certificate guarantees 0 <= sum(H) < 2^63.
    ulong h = (positive + negative) >> 1;
    return as_type<long2>(ulong2(positive - h, h));
  }
  return as_type<long2>(ulong2(positive + negative, positive - negative));
}

template <bool CertI32, bool AbsHess = false>
inline void histogram_packed_nonzero(device const uint* words, device const uint* row_ids,
                                     device const long2* gradients, device atomic_uint* hist,
                                     constant HistParams& p, HistogramSlice slice, long2 node_total,
                                     bool first_tile, uint shift_g, uint shift_h, uint tid, uint threads,
                                     threadgroup atomic_uint* local) {
  uint chunk = p.tasks >> kHistogramPackedShift;
  uint word_group = slice.feature >> 2;
  ulong packed_base = ulong(word_group / chunk) * p.rows * chunk + word_group % chunk;
  device const long2* group_grads = gradients + ulong(p.group) * p.rows;
  for (uint i = slice.begin + tid; i < slice.end; i += threads) {
    uint row = histogram_row(row_ids, p, i);
    uint word = words[packed_base + ulong(row) * chunk];
    if (!word) continue;
    if (AbsHess && !CertI32) {
      long gx = reinterpret_cast<device const long*>(group_grads + row)[0];
      histogram_add_signed4<true>(local, word, p.bins, gx);
    } else {
      long2 value = group_grads[row];
      uint2 shifted(uint(value.x >> shift_g), uint(value.y >> shift_h));
      // Trailing features in the packed word are zero padded.
      #pragma unroll
      for (uint f = 0; f < 4; ++f, word >>= 8) {
        uint bin = word & 255u;
        if (!bin) continue;
        uint offset = (f * p.bins + bin) * (CertI32 ? 2u : 4u);
        if (CertI32) {
          atomic_fetch_add_explicit(local + offset, shifted.x, memory_order_relaxed);
          atomic_fetch_add_explicit(local + offset + 1, shifted.y, memory_order_relaxed);
        } else {
          add64(local + offset, value.x);
          add64(local + offset + 2, value.y);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Sum the bins while publishing them so rows need only update the histogram.
  // Leave each feature's accumulated nonzero sum in its unused local bin 0.
  uint lane = tid & 31;
  for (uint f = 0; f < slice.features; ++f) {
    uint start = f * p.bins;
    ulong base = slice.global_begin + ulong(f) * slice.bins_per_feature * 4;
    ulong2 sum(0);
    for (uint b = tid + 1; b < p.bins; b += threads) {
      uint offset = (start + b) * (CertI32 ? 2u : 4u);
      long2 value;
      if (CertI32) {
        uint g = atomic_load_explicit(local + offset, memory_order_relaxed);
        uint h = atomic_load_explicit(local + offset + 1, memory_order_relaxed);
        sum += ulong2(g, h);
        value = long2(as_type<long>(as_type<ulong>(long(as_type<int>(g))) << shift_g),
                      as_type<long>(as_type<ulong>(long(as_type<int>(h))) << shift_h));
      } else if (AbsHess) {
        value = histogram_signed_pair(local + offset);
        sum += as_type<ulong2>(value);
      } else {
        value = long2(load64(local + offset), load64(local + offset + 2));
        sum += as_type<ulong2>(value);
      }
      histogram_publish_bin(hist, base + ulong(b) * 4, value, slice.single);
    }
    sum = CertI32 ? ulong2(simd_sum(uint2(sum))) : histogram_missing_reduce(sum, lane);
    if (lane == 0) {
      if (CertI32) {
        atomic_fetch_add_explicit(local + start * 2, uint(sum.x), memory_order_relaxed);
        atomic_fetch_add_explicit(local + start * 2 + 1, uint(sum.y), memory_order_relaxed);
      } else {
        add64(local + start * 4, as_type<long>(sum.x));
        add64(local + start * 4 + 2, as_type<long>(sum.y));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < slice.features) {
    uint start = tid * p.bins;
    ulong2 nonzero;
    if (CertI32) {
      uint g = atomic_load_explicit(local + start * 2, memory_order_relaxed);
      uint h = atomic_load_explicit(local + start * 2 + 1, memory_order_relaxed);
      nonzero = ulong2(as_type<ulong>(long(as_type<int>(g))) << shift_g,
                       as_type<ulong>(long(as_type<int>(h))) << shift_h);
    } else {
      nonzero = as_type<ulong2>(long2(load64(local + start * 4), load64(local + start * 4 + 2)));
    }
    ulong2 bin0 = first_tile ? (as_type<ulong2>(node_total) - nonzero) : (ulong2(0) - nonzero);
    histogram_publish_bin(hist, slice.global_begin + ulong(tid) * slice.bins_per_feature * 4,
                          as_type<long2>(bin0), slice.single);
  }
}

// Accumulate and publish one task, after its threadgroup scratch is cleared.
// - Packed: 0 reads the uint16 bins, 1 the packed bytes (code 255 is missing
//   below 256 bins), 2 the packed bytes plus the missing-flag plane.
// - Missing: missing rows are summed privately and reduced per SIMD group.
//   Otherwise (fully dense input) a missing code cannot occur; it would be
//   added directly to the device missing bin, as the original dense kernels do.
// - Present: nonroot missing rows are skipped before their gradient load and
//   the built missing bin stays zero (see histogram_present.metal.h).
// - Unit: scratch holds [g_lo, g_hi] per bin followed by one count per bin;
//   Hessians are materialized as count * unit at flush.
// - A single owner stores every bin, zeros included, instead of adding into a
//   cleared slice: 0 + total is the same modulo-2^64 value. Shared slices skip
//   adding zero pairs, which leaves their sums unchanged.
template <uint Packed, bool Missing, bool Present, bool Unit, bool CertI32, uint MaxFeatures, bool FirstBin, bool AbsHess = false>
inline void histogram_tiled_body(device const ushort* bins, device const uint* row_ids,
                                 device const long2* gradients, device atomic_uint* hist,
                                 constant HistParams& p, HistogramSlice slice, long unit,
                                 uint shift_g, uint shift_h,
                                 uint2 block, uint tid, uint threads, threadgroup atomic_uint* local) {
  uint features = slice.features, length = slice.length, bins_per_feature = slice.bins_per_feature;
  ulong global_begin = slice.global_begin;
  auto counts = local + (CertI32 ? length : 2 * length);
  // Packed words: hoist the chunk arithmetic, which is uniform per task.
  ulong packed_base = 0, packed_base_hi = 0;
  uint packed_stride = 1, packed_shift = 0;
  uint missing_code = p.bins <= 255 ? 255u : 256u;
  // With a missing-flag plane (Packed == 2), flags replace the code comparison:
  // 256 never matches a byte. An even chunk keeps both word groups of an
  // eight-feature task in one ushort, where their flags are adjacent.
  constexpr bool masked = Packed == 2;
  ulong mask_base = 0, mask_base_hi = 0;
  uint mask_shift = 0, mask_shift_hi = 0;
  if (Packed) {
    uint chunk = p.tasks >> kHistogramPackedShift;
    uint word_group = slice.feature >> 2;
    packed_base = ulong(word_group / chunk) * p.rows * chunk + word_group % chunk;
    if (MaxFeatures == 8) {
      uint hi_group = word_group + 1;
      packed_base_hi = ulong(hi_group / chunk) * p.rows * chunk + hi_group % chunk;
    }
    packed_stride = chunk;
    packed_shift = 8 * (slice.feature & 3);
    if (masked) {
      ulong plane = packed_missing_plane(p.rows, p.cols, chunk);
      mask_base = plane + ulong(word_group / chunk) * p.rows;
      mask_shift = 4 * (word_group % chunk) + (slice.feature & 3);
      if (MaxFeatures == 8) {
        uint hi_group = word_group + 1;
        mask_base_hi = plane + ulong(hi_group / chunk) * p.rows;
        mask_shift_hi = 4 * (hi_group % chunk);
      }
    }
  }
  auto words = reinterpret_cast<device const uint*>(bins);
  ulong2 missing[MaxFeatures];
  for (uint f = 0; f < MaxFeatures; ++f) missing[f] = ulong2(0);
  // FirstBin: bin 0 holds each feature's smallest values, so zeros of
  // nonnegative data (pixels, counts, one-hot or ReLU features) land there
  // and every lane would contend for its atomics. Sum it privately, like
  // missing values, and add once per SIMD group: integer sums are exact and
  // associative. The host selects these twins only when bin 0 dominates;
  // otherwise the private sums cost occupancy.
  using BinSum = typename HistogramFirstBinSum<CertI32>::Type;
  BinSum bin_sums[MaxFeatures];
  for (uint f = 0; f < MaxFeatures; ++f) bin_sums[f] = BinSum(0);
  if (Packed == 1 && !Missing && !Present && !FirstBin && !CertI32 && MaxFeatures == 4 &&
      features == 4 && p.bins == 256) {
    device const long2* group_grads = gradients + ulong(p.group + block.y) * p.rows;
    if (AbsHess) {
      for (uint i = slice.begin + tid; i < slice.end; i += threads) {
        uint row = histogram_row(row_ids, p, i);
        uint word = words[packed_base + ulong(row) * packed_stride];
        histogram_add_signed4<false>(local, word, 256u, group_grads[row].x);
      }
    } else if (Unit) {
      for (uint i = slice.begin + tid; i < slice.end; i += threads) {
        uint row = histogram_row(row_ids, p, i);
        uint word = words[packed_base + ulong(row) * packed_stride];
        ulong bits = as_type<ulong>(reinterpret_cast<device const long*>(group_grads + row)[0]);
        uint lo = uint(bits), hi = uint(bits >> 32);
        uint b0 = word & 255u;
        uint b1 = 256u + ((word >> 8) & 255u);
        uint b2 = 512u + ((word >> 16) & 255u);
        uint b3 = 768u + (word >> 24);
        uint o0 = atomic_fetch_add_explicit(local + b0 * 2u, lo, memory_order_relaxed);
        uint o1 = atomic_fetch_add_explicit(local + b1 * 2u, lo, memory_order_relaxed);
        uint o2 = atomic_fetch_add_explicit(local + b2 * 2u, lo, memory_order_relaxed);
        uint o3 = atomic_fetch_add_explicit(local + b3 * 2u, lo, memory_order_relaxed);
        atomic_fetch_add_explicit(local + b0 * 2u + 1u, hi + uint(o0 + lo < o0), memory_order_relaxed);
        atomic_fetch_add_explicit(local + b1 * 2u + 1u, hi + uint(o1 + lo < o1), memory_order_relaxed);
        atomic_fetch_add_explicit(local + b2 * 2u + 1u, hi + uint(o2 + lo < o2), memory_order_relaxed);
        atomic_fetch_add_explicit(local + b3 * 2u + 1u, hi + uint(o3 + lo < o3), memory_order_relaxed);
        atomic_fetch_add_explicit(counts + b0, 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(counts + b1, 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(counts + b2, 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(counts + b3, 1u, memory_order_relaxed);
      }
    } else {
      for (uint i = slice.begin + tid; i < slice.end; i += threads) {
        uint row = histogram_row(row_ids, p, i);
        uint word = words[packed_base + ulong(row) * packed_stride];
        // Consecutive bins occupy consecutive banks. Process the low
        // words of all four features before consuming their carry bits.
        uint4 pair = as_type<uint4>(group_grads[row]);
        uint4 idx = uint4(as_type<uchar4>(word)) + uint4(0, 256, 512, 768);
        uint4 og, oh;
        #pragma unroll
        for (uint f = 0; f < 4; ++f) {
          og[f] = atomic_fetch_add_explicit(local + idx[f], pair.x, memory_order_relaxed);
          oh[f] = atomic_fetch_add_explicit(local + 1024 + idx[f], pair.z, memory_order_relaxed);
        }
        #pragma unroll
        for (uint f = 0; f < 4; ++f) {
          uint g = pair.y + uint(og[f] + pair.x < og[f]);
          uint h = pair.w + uint(oh[f] + pair.z < oh[f]);
          atomic_fetch_add_explicit(local + 2048 + idx[f], g, memory_order_relaxed);
          atomic_fetch_add_explicit(local + 3072 + idx[f], h, memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint bin = tid; bin < 1024; bin += threads) {
        uint gl = atomic_load_explicit(local + bin, memory_order_relaxed);
        uint hl = atomic_load_explicit(local + bin + 1024, memory_order_relaxed);
        uint gh = atomic_load_explicit(local + bin + 2048, memory_order_relaxed);
        uint hh = atomic_load_explicit(local + bin + 3072, memory_order_relaxed);
        auto value = as_type<long2>(uint4(gl, gh, hl, hh));
        histogram_publish_bin(hist, global_begin + (bin + (bin >> 8)) * 4u, value, slice.single);
      }
      return;
    }
  } else if (Packed == 1 && !Missing && !Present && !FirstBin && !CertI32 && MaxFeatures == 8 &&
             Unit && features == 8 && p.bins == 256 && (packed_stride & 1u) == 0u) {
    device const long2* group_grads = gradients + ulong(p.group + block.y) * p.rows;
    for (uint i = slice.begin + tid; i < slice.end; i += threads) {
      uint row = histogram_row(row_ids, p, i);
      uint2 pair = *reinterpret_cast<device const uint2*>(words + packed_base + ulong(row) * packed_stride);
      ulong bits = as_type<ulong>(reinterpret_cast<device const long*>(group_grads + row)[0]);
      uint lo = uint(bits), hi = uint(bits >> 32);
      uint b0 = pair.x & 255u;
      uint b1 = 256u + ((pair.x >> 8) & 255u);
      uint b2 = 512u + ((pair.x >> 16) & 255u);
      uint b3 = 768u + (pair.x >> 24);
      uint o0 = atomic_fetch_add_explicit(local + b0 * 2u, lo, memory_order_relaxed);
      uint o1 = atomic_fetch_add_explicit(local + b1 * 2u, lo, memory_order_relaxed);
      uint o2 = atomic_fetch_add_explicit(local + b2 * 2u, lo, memory_order_relaxed);
      uint o3 = atomic_fetch_add_explicit(local + b3 * 2u, lo, memory_order_relaxed);
      atomic_fetch_add_explicit(local + b0 * 2u + 1u, hi + uint(o0 + lo < o0), memory_order_relaxed);
      atomic_fetch_add_explicit(local + b1 * 2u + 1u, hi + uint(o1 + lo < o1), memory_order_relaxed);
      atomic_fetch_add_explicit(local + b2 * 2u + 1u, hi + uint(o2 + lo < o2), memory_order_relaxed);
      atomic_fetch_add_explicit(local + b3 * 2u + 1u, hi + uint(o3 + lo < o3), memory_order_relaxed);
      atomic_fetch_add_explicit(counts + b0, 1u, memory_order_relaxed);
      atomic_fetch_add_explicit(counts + b1, 1u, memory_order_relaxed);
      atomic_fetch_add_explicit(counts + b2, 1u, memory_order_relaxed);
      atomic_fetch_add_explicit(counts + b3, 1u, memory_order_relaxed);
      uint b4 = 1024u + (pair.y & 255u);
      uint b5 = 1280u + ((pair.y >> 8) & 255u);
      uint b6 = 1536u + ((pair.y >> 16) & 255u);
      uint b7 = 1792u + (pair.y >> 24);
      uint o4 = atomic_fetch_add_explicit(local + b4 * 2u, lo, memory_order_relaxed);
      uint o5 = atomic_fetch_add_explicit(local + b5 * 2u, lo, memory_order_relaxed);
      uint o6 = atomic_fetch_add_explicit(local + b6 * 2u, lo, memory_order_relaxed);
      uint o7 = atomic_fetch_add_explicit(local + b7 * 2u, lo, memory_order_relaxed);
      atomic_fetch_add_explicit(local + b4 * 2u + 1u, hi + uint(o4 + lo < o4), memory_order_relaxed);
      atomic_fetch_add_explicit(local + b5 * 2u + 1u, hi + uint(o5 + lo < o5), memory_order_relaxed);
      atomic_fetch_add_explicit(local + b6 * 2u + 1u, hi + uint(o6 + lo < o6), memory_order_relaxed);
      atomic_fetch_add_explicit(local + b7 * 2u + 1u, hi + uint(o7 + lo < o7), memory_order_relaxed);
      atomic_fetch_add_explicit(counts + b4, 1u, memory_order_relaxed);
      atomic_fetch_add_explicit(counts + b5, 1u, memory_order_relaxed);
      atomic_fetch_add_explicit(counts + b6, 1u, memory_order_relaxed);
      atomic_fetch_add_explicit(counts + b7, 1u, memory_order_relaxed);
    }
  } else if (Packed == 2 && Missing && !Present && !FirstBin && !CertI32 && MaxFeatures == 4 &&
             Unit && features == 4 && p.bins == 256) {
    device const long2* group_grads = gradients + ulong(p.group + block.y) * p.rows;
    for (uint i = slice.begin + tid; i < slice.end; i += threads) {
      uint row = histogram_row(row_ids, p, i);
      uint absent = (uint(bins[mask_base + row]) >> mask_shift) & 15u;
      uint word = words[packed_base + ulong(row) * packed_stride];
      ulong bits = as_type<ulong>(reinterpret_cast<device const long*>(group_grads + row)[0]);
      histogram_masked_unit4(local, counts, missing, word, absent, bits, tid);
    }
  } else for (uint i = slice.begin + tid; i < slice.end; i += threads) {
    uint row = histogram_row(row_ids, p, i);
    uint codes[MaxFeatures];
    uint absent = 0;
    if (masked) {
      absent = uint(bins[mask_base + row]) >> mask_shift;
      if (MaxFeatures == 8 && features > 4 && mask_base_hi != mask_base)
        absent = (absent & 15u) | ((uint(bins[mask_base_hi + row]) >> mask_shift_hi) << 4);
    }
    if (Packed) {
      if (MaxFeatures == 8) {
        uint2 pair;
        if ((packed_stride & 1u) == 0u) {
          pair = *reinterpret_cast<device const uint2*>(words + packed_base + ulong(row) * packed_stride);
        } else {
          pair.x = words[packed_base + ulong(row) * packed_stride];
          pair.y = features > 4 ? words[packed_base_hi + ulong(row) * packed_stride] : 0u;
        }
        for (uint f = 0; f < 4; ++f) {
          uint code = (pair.x >> (8 * f)) & 255u;
          codes[f] = code == missing_code || ((absent >> f) & 1u) ? 0xffffffffu : code;
        }
        for (uint f = 4; f < MaxFeatures; ++f) {
          uint code = (pair.y >> (8 * (f - 4))) & 255u;
          codes[f] = code == missing_code || ((absent >> f) & 1u) ? 0xffffffffu : code;
        }
      } else {
        uint word = words[packed_base + ulong(row) * packed_stride] >> packed_shift;
        for (uint f = 0; f < MaxFeatures; ++f) {
          uint code = (word >> (8 * f)) & 255u;
          codes[f] = code == missing_code || ((absent >> f) & 1u) ? 0xffffffffu : code;
        }
      }
    } else {
      for (uint f = 0; f < MaxFeatures; ++f)
        codes[f] = f < features ? load_bin(bins, ulong(slice.feature + f) * p.rows + row, p.bins) : 0u;
    }
    if (Present) {
      bool any_present = false;
      for (uint f = 0; f < MaxFeatures; ++f)
        any_present = any_present || (f < features && codes[f] != 0xffffffffu);
      if (!any_present) continue;
    }
    auto source = gradients + ulong(p.group + block.y) * p.rows + row;
    long gx_only = (Unit || (AbsHess && !CertI32)) ? reinterpret_cast<device const long*>(source)[0] : 0;
    bool neg_g = (AbsHess && !Unit && !CertI32) && (gx_only < 0);
    long ng_only = neg_g ? as_type<long>(0ul - as_type<ulong>(gx_only)) : 0;
    long2 value = Unit ? long2(gx_only, unit) :
                  (AbsHess && !CertI32) ? long2(gx_only, neg_g ? ng_only : gx_only) : source[0];
    uint sg_bits = CertI32 ? as_type<uint>(int(value.x >> shift_g)) : 0u;
    uint sh_bits = (CertI32 && !Unit) ? as_type<uint>(int(value.y >> shift_h)) : 0u;
    BinSum first_contribution(0);
    if (FirstBin) {
      if (CertI32) first_contribution = BinSum(sg_bits, Unit ? 1u : sh_bits);
      else if (AbsHess && !Unit) first_contribution = neg_g ? BinSum(0, as_type<ulong>(gx_only)) :
                                                            BinSum(as_type<ulong>(gx_only), 0);
      else first_contribution = BinSum(as_type<ulong>(value.x), Unit ? 1ul : as_type<ulong>(value.y));
    }
    for (uint f = 0; f < MaxFeatures; ++f) {
      if (f >= features) break;
      uint bin = codes[f];
      if (bin == 0xffffffffu) {
        if (Present) continue;
        if (Missing) {
          missing[f] += Unit ? ulong2(as_type<ulong>(value.x), 1) : as_type<ulong2>(value);
        } else {
          ulong offset = global_begin + (f * bins_per_feature + p.bins) * 4;
          add64(hist + offset, value.x); add64(hist + offset + 2, value.y);
        }
      } else if (FirstBin && bin == 0) {
        // CertI32 keeps 32-bit words, whose sums wrap exactly like the atomics.
        bin_sums[f] += first_contribution;
      } else if (CertI32) {
        if (Unit) {
          uint idx = f * p.bins + bin;
          atomic_fetch_add_explicit(local + idx, sg_bits, memory_order_relaxed);
          atomic_fetch_add_explicit(counts + idx, 1u, memory_order_relaxed);
        } else {
          uint offset = (f * p.bins + bin) * 2;
          atomic_fetch_add_explicit(local + offset, sg_bits, memory_order_relaxed);
          atomic_fetch_add_explicit(local + offset + 1, sh_bits, memory_order_relaxed);
        }
      } else if (Unit) {
        add64(local + (f * p.bins + bin) * 2, value.x);
        atomic_fetch_add_explicit(counts + f * p.bins + bin, 1u, memory_order_relaxed);
      } else if (AbsHess) {
        uint offset = (f * p.bins + bin) * 4;
        histogram_add_signed(local + offset, gx_only);
      } else {
        uint offset = (f * p.bins + bin) * 4;
        add64(local + offset, value.x); add64(local + offset + 2, value.y);
      }
    }
  }
  if (Missing && !Present) {
    uint lane = tid & 31;
    for (uint f = 0; f < MaxFeatures; ++f) {
      if (f >= features) break;
      ulong2 value = histogram_missing_reduce(missing[f], lane);
      if (Unit) value.y *= as_type<ulong>(unit);
      if (lane == 0 && (value.x != 0 || value.y != 0)) {
        ulong offset = global_begin + (f * bins_per_feature + p.bins) * 4;
        add64(hist + offset, as_type<long>(value.x));
        add64(hist + offset + 2, as_type<long>(value.y));
      }
    }
  }
  if (FirstBin) {
    uint lane = tid & 31;
    for (uint f = 0; f < MaxFeatures; ++f) {
      if (f >= features) break;
      BinSum sum = bin_sums[f];
      ulong2 value = CertI32 ? ulong2(simd_sum(uint2(sum))) : histogram_missing_reduce(ulong2(sum), lane);
      if (lane != 0 || (value.x == 0 && value.y == 0)) continue;
      uint idx = f * p.bins;
      if (CertI32) {
        if (Unit) {
          atomic_fetch_add_explicit(local + idx, uint(value.x), memory_order_relaxed);
          atomic_fetch_add_explicit(counts + idx, uint(value.y), memory_order_relaxed);
        } else {
          atomic_fetch_add_explicit(local + idx * 2, uint(value.x), memory_order_relaxed);
          atomic_fetch_add_explicit(local + idx * 2 + 1, uint(value.y), memory_order_relaxed);
        }
      } else if (Unit) {
        add64(local + idx * 2, as_type<long>(value.x));
        atomic_fetch_add_explicit(counts + idx, uint(value.y), memory_order_relaxed);
      } else {
        add64(local + idx * 4, as_type<long>(value.x));
        add64(local + idx * 4 + 2, as_type<long>(value.y));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint bin = tid; bin < length; bin += threads) {
    uint f = MaxFeatures == 1 ? 0u : bin / p.bins;
    ulong offset = global_begin + (f * bins_per_feature + bin - f * p.bins) * 4;
    long2 value;
    if (CertI32) {
      if (Unit) {
        long sg = long(as_type<int>(atomic_load_explicit(local + bin, memory_order_relaxed)));
        ulong cnt = ulong(atomic_load_explicit(counts + bin, memory_order_relaxed));
        value = long2(as_type<long>(as_type<ulong>(sg) << shift_g),
                      as_type<long>(cnt * as_type<ulong>(unit)));
      } else {
        long sg = long(as_type<int>(atomic_load_explicit(local + bin * 2, memory_order_relaxed)));
        long sh = long(as_type<int>(atomic_load_explicit(local + bin * 2 + 1, memory_order_relaxed)));
        value = long2(as_type<long>(as_type<ulong>(sg) << shift_g),
                      as_type<long>(as_type<ulong>(sh) << shift_h));
      }
    } else if (Unit) {
      value = long2(load64(local + bin * 2),
                    as_type<long>(ulong(atomic_load_explicit(counts + bin, memory_order_relaxed)) * as_type<ulong>(unit)));
    } else if (AbsHess) {
      value = histogram_signed_pair(local + bin * 4);
    } else {
      value = long2(load64(local + bin * 4), load64(local + bin * 4 + 2));
    }
    histogram_publish_bin(hist, offset, value, slice.single);
  }
}

// With a constant Hessian, a count can share a 64-bit gradient sum.
// Reserve enough low bits for *every* row in the tile. The certificate
// gives the gradient's trailing zeros, and a conservative upper bound on
// the absolute sum proves any extra left shift is reversible. With no
// shift the usual modulo-2^64 semantics suffice. Counts cannot carry into G.
inline uint histogram_count_mask(uint rows, uint zeros, ulong max_g, thread uint& shift) {
  if (!rows || rows > 65535u) return 0u;
  uint bits = 32u - clz(rows);
  shift = bits - min(bits, zeros);
  uint growth = rows == 1 ? 0u : 32u - clz(rows - 1u);
  if (shift && shift + growth >= uint(clz(max_g | 1ul))) return 0u;
  return (1u << bits) - 1u;
}

// The low half of the unit Hessian is zero. Add only its high half,
// including on tiles where other groups are updating this bin.
inline void histogram_publish_count(device atomic_uint* dst, ulong sum, uint mask, uint shift,
                                     uint unit_hi, bool single) {
  uint count = uint(sum) & mask;
  long g = as_type<long>(sum - ulong(count)) >> shift;
  if (single)
    *reinterpret_cast<device uint4*>(dst) = uint4(as_type<uint2>(g), 0u, count * unit_hi);
  else if (count) {
    add64(dst, g);
    atomic_fetch_add_explicit(dst + 3, count * unit_hi, memory_order_relaxed);
  }
}

template <uint Features, bool Masked>
inline void histogram_counted_unit(device const ushort* bins, device const uint* row_ids,
                                   device const long2* gradients, device const float* rounded,
                                   device atomic_uint* hist,
                                   constant HistParams& p, HistogramSlice slice,
                                   uint mask, uint shift, uint unit_hi, uint tid, uint threads,
                                   threadgroup atomic_uint* local) {
  constexpr uint length = 256u * Features;
  uint chunk = p.tasks >> kHistogramPackedShift;
  uint group = slice.feature >> 2;
  ulong base = ulong(group / chunk) * p.rows * chunk + group % chunk;
  auto words = reinterpret_cast<device const uint*>(bins) + base;
  ulong missing_base = 0;
  if (Masked) missing_base = packed_missing_plane(p.rows, p.cols, chunk) + ulong(group / chunk) * p.rows;
  ulong missing[4] = {};
  for (uint i = slice.begin + tid; i < slice.end; i += threads) {
    uint row = histogram_row(row_ids, p, i);
    uint2 pair;
    if (Features == 8) pair = *reinterpret_cast<device const uint2*>(words + ulong(row) * chunk);
    else pair.x = words[ulong(row) * chunk];
    // Identical to quantize_gradients: rint was applied before storing.
    long g = rounded ? long(rounded[row]) : gradients[row].x;
    ulong value = (as_type<ulong>(g) << shift) | 1ul;
    uint4 lo = uint4(uint(value)), hi = uint4(uint(value >> 32));
    uint4 valid(1u);
    if (Masked) {
      uint absent = uint(bins[missing_base + row]) >> (4u * (group % chunk));
      valid -= (uint4(absent) >> uint4(0, 1, 2, 3)) & 1u;
      lo &= 0u - valid;
      hi &= 0u - valid;
    }
    // Keep low and high words in separate arrays for contiguous bins.
    // Send every low half before consuming the resulting carries.
    uint4 idx[2], old[2];
    #pragma unroll
    for (uint k = 0; k < Features / 4; ++k) {
      uint4 codes = uint4(as_type<uchar4>(pair[k]));
      if (Masked) codes = select(uint4(tid & 255u), codes, valid != 0u);
      idx[k] = codes + uint4(0, 256, 512, 768) + k * 1024u;
      #pragma unroll
      for (uint f = 0; f < 4; ++f)
        old[k][f] = atomic_fetch_add_explicit(local + idx[k][f], lo[f], memory_order_relaxed);
    }
    #pragma unroll
    for (uint k = 0; k < Features / 4; ++k) {
      #pragma unroll
      for (uint f = 0; f < 4; ++f) {
        uint carry = uint(old[k][f] + lo[f] < old[k][f]);
        atomic_fetch_add_explicit(local + length + idx[k][f], hi[f] + carry, memory_order_relaxed);
        if (Masked && !valid[f]) missing[f] += value;
      }
    }
  }
  if (Masked) {
    uint lane = tid & 31u;
    for (uint f = 0; f < 4; f += 2) {
      auto sums = histogram_missing_reduce(ulong2(missing[f], missing[f + 1]), lane);
      if (!lane) {
        auto dst = hist + slice.global_begin + (f * 257u + 256u) * 4u;
        histogram_publish_count(dst, sums.x, mask, shift, unit_hi, false);
        histogram_publish_count(dst + 257u * 4u, sums.y, mask, shift, unit_hi, false);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint b = tid; b < length; b += threads) {
    uint lo = atomic_load_explicit(local + b, memory_order_relaxed);
    uint hi = atomic_load_explicit(local + length + b, memory_order_relaxed);
    auto dst = hist + slice.global_begin + (b + (b >> 8)) * 4u;
    histogram_publish_count(dst, as_type<ulong>(uint2(lo, hi)), mask, shift, unit_hi, slice.single);
  }
}

// One threadgroup builds up to MaxFeatures features of one row range, like
// histogram_grouped(_missing/_present). A single-owner task is the only task
// of its (node, feature group) slice, whose fill was skipped. Its missing bin
// is cleared before the device barrier that precedes any missing-bin atomic,
// so missing sums still add into zero. Unit kernels select count-based
// Hessians only when the tree's check found no mismatch.
template <uint Packed, bool Missing, bool Present, bool Unit, uint LocalWords, uint MaxFeatures,
          bool FirstBin, bool SkipFirstBin = false>
inline void histogram_tiled(device const ushort* bins, device const uint* row_ids,
                            device const long2* gradients, device const float2* scales,
                            device const HistTask* tasks,
                            device atomic_uint* hist, device const uint* unit_mismatch,
                            constant HistParams& p, uint2 block, uint2 grid, uint tid, uint threads,
                            threadgroup atomic_uint* local) {
  HistogramWork work = histogram_work(tasks, p, block.x, grid.x);
  HistogramSlice slice;
  slice.begin = work.begin;
  slice.end = work.end;
  slice.feature = work.feature;
  slice.features = min(min(p.padding0, MaxFeatures), p.cols - work.feature);
  slice.bins_per_feature = p.bins + 1;
  slice.length = slice.features * p.bins;
  // Only storage is paired. The first-bin correction reads the original node total.
  uint slot = (p.tasks & kHistogramPairSlots) ? work.node / 2u : work.node;
  slice.global_begin = ((ulong(slot) * max(p.padding1, 1u) + block.y) * p.cols + work.feature) *
                       slice.bins_per_feature * 4;
  slice.single = work.single;
  GradCert c = reinterpret_cast<device const GradCert*>(scales + p.groups)[p.group + block.y];
  long2 node_total = long2(0);
  if (SkipFirstBin && work.first_tile) {
    if (p.tasks & kHistogramRootDepth)
      node_total = long2(as_type<long>((ulong(c.root_g_hi) << 32) | ulong(c.root_g_lo)),
                         as_type<long>((ulong(c.root_h_hi) << 32) | ulong(c.root_h_lo)));
    else
      node_total = reinterpret_cast<device const long2*>(unit_mismatch)[work.node];
  }
  bool unit_active = Unit && !c.unit_mismatch;
  bool abs_active = !Unit && !c.abs_mismatch;
  long unit = unit_active ? gradients[ulong(p.group + block.y) * p.rows].y : 0;
  uint shift_g = 0, shift_h = 0;
  bool cert_i32 = false;
  constexpr bool counted = Unit && !Present && !FirstBin &&
      ((Packed == 1 && !Missing && (MaxFeatures == 4 || MaxFeatures == 8)) ||
       (Packed == 2 && Missing && MaxFeatures == 4));
  uint count_shift = 0, count_mask = 0;
  if (p.tasks & kHistogramCertI32) {
    ulong or_g = (ulong(c.or_g_hi) << 32) | ulong(c.or_g_lo);
    ulong max_g = (ulong(c.max_g_hi) << 32) | ulong(c.max_g_lo);
    shift_g = or_g ? uint(63 - clz(or_g & (0ul - or_g))) : 0u;
    ulong smax_g = max_g >> shift_g;
    ulong rows_in_task = ulong(slice.end - slice.begin);
    bool fit_g = smax_g <= 0x7ffffffful && smax_g * rows_in_task <= 0x7ffffffful;
    if (unit_active) {
      cert_i32 = fit_g;
      if (counted && slice.features == MaxFeatures && p.bins == 256u &&
          (MaxFeatures == 4 || !((p.tasks >> kHistogramPackedShift) & 1u)) && uint(unit) == 0u)
        count_mask = histogram_count_mask(slice.end - slice.begin, shift_g, max_g, count_shift);
    } else {
      ulong or_h = (ulong(c.or_h_hi) << 32) | ulong(c.or_h_lo);
      ulong max_h = (ulong(c.max_h_hi) << 32) | ulong(c.max_h_lo);
      shift_h = or_h ? uint(63 - clz(or_h & (0ul - or_h))) : 0u;
      ulong smax_h = max_h >> shift_h;
      bool fit_h = smax_h <= 0x7ffffffful && smax_h * rows_in_task <= 0x7ffffffful;
      cert_i32 = fit_g && fit_h;
    }
  }
  uint words_per_bin = (cert_i32 || count_mask) ? 2u : (unit_active ? 3u : 4u);
  if (MaxFeatures == 8 && slice.features > 4 && slice.length * words_per_bin > LocalWords) {
    constexpr uint SubMax = MaxFeatures == 8 ? 4u : MaxFeatures;
    uint total_features = slice.features;
    for (uint sub = 0; sub < 2; ++sub) {
      uint sub_offset = sub * 4;
      if (sub_offset >= total_features) break;
      HistogramSlice sub_slice = slice;
      sub_slice.feature = slice.feature + sub_offset;
      sub_slice.features = min(4u, total_features - sub_offset);
      sub_slice.length = sub_slice.features * p.bins;
      sub_slice.global_begin = slice.global_begin + ulong(sub_offset) * slice.bins_per_feature * 4;
      if (sub == 0 && work.single && tid < total_features)
        reinterpret_cast<device uint4*>(hist)[slice.global_begin / 4 + tid * slice.bins_per_feature + p.bins] = uint4(0);
      if (sub > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < sub_slice.length * words_per_bin && i < LocalWords; i += threads)
        atomic_store_explicit(local + i, 0, memory_order_relaxed);
      if ((Missing || Present) && sub == 0 && work.single)
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
      else threadgroup_barrier(mem_flags::mem_threadgroup);
      if (unit_active) {
        histogram_tiled_body<Packed, Missing, Present, true, false, SubMax, FirstBin>(
            bins, row_ids, gradients, hist, p, sub_slice, unit, 0, 0, block, tid, threads, local);
      } else {
        histogram_tiled_body<Packed, Missing, Present, false, false, SubMax, FirstBin>(
            bins, row_ids, gradients, hist, p, sub_slice, 0, 0, 0, block, tid, threads, local);
      }
    }
    return;
  }
  if (work.single && tid < slice.features)
    reinterpret_cast<device uint4*>(hist)[slice.global_begin / 4 + tid * slice.bins_per_feature + p.bins] = uint4(0);
  for (uint i = tid; i < slice.length * words_per_bin && i < LocalWords; i += threads)
    atomic_store_explicit(local + i, 0, memory_order_relaxed);
  // Only missing-value variants may update the missing bin again.
  if ((Missing || Present) && work.single) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  else threadgroup_barrier(mem_flags::mem_threadgroup);
  if (counted && count_mask) {
    auto rounded = c.has_rounded_plane ?
        reinterpret_cast<device const float*>(gradients + ulong(p.rows) * p.groups) : nullptr;
    histogram_counted_unit<MaxFeatures, Packed == 2>(
        bins, row_ids, gradients + ulong(p.group + block.y) * p.rows, rounded, hist, p, slice, count_mask,
        count_shift, uint(as_type<ulong>(unit) >> 32), tid, threads, local);
    return;
  }
  if (SkipFirstBin) {
    auto words = reinterpret_cast<device const uint*>(bins);
    if (cert_i32)
      histogram_packed_nonzero<true, false>(words, row_ids, gradients, hist, p, slice, node_total,
                                            work.first_tile, shift_g, shift_h, tid, threads, local);
    else if (abs_active)
      histogram_packed_nonzero<false, true>(words, row_ids, gradients, hist, p, slice, node_total,
                                            work.first_tile, 0, 0, tid, threads, local);
    else
      histogram_packed_nonzero<false, false>(words, row_ids, gradients, hist, p, slice, node_total,
                                             work.first_tile, 0, 0, tid, threads, local);
    return;
  }
  if (unit_active) {
    if (cert_i32)
      histogram_tiled_body<Packed, Missing, Present, true, true, MaxFeatures, FirstBin, false>(
          bins, row_ids, gradients, hist, p, slice, unit, shift_g, 0, block, tid, threads, local);
    else
      histogram_tiled_body<Packed, Missing, Present, true, false, MaxFeatures, FirstBin, false>(
          bins, row_ids, gradients, hist, p, slice, unit, 0, 0, block, tid, threads, local);
  } else {
    if (cert_i32)
      histogram_tiled_body<Packed, Missing, Present, false, true, MaxFeatures, FirstBin, false>(
          bins, row_ids, gradients, hist, p, slice, 0, shift_g, shift_h, block, tid, threads, local);
    else if (abs_active)
      histogram_tiled_body<Packed, Missing, Present, false, false, MaxFeatures, FirstBin, true>(
          bins, row_ids, gradients, hist, p, slice, 0, 0, 0, block, tid, threads, local);
    else
      histogram_tiled_body<Packed, Missing, Present, false, false, MaxFeatures, FirstBin, false>(
          bins, row_ids, gradients, hist, p, slice, 0, 0, 0, block, tid, threads, local);
  }
}

#define HISTOGRAM_TILED_ARGUMENTS \
    device const ushort* bins [[buffer(0)]], device const uint* row_ids [[buffer(1)]], \
    device const long2* gradients [[buffer(2)]], device const float2* scales [[buffer(3)]], \
    device const HistTask* tasks [[buffer(4)]], device atomic_uint* hist [[buffer(5)]], \
    device const uint* unit_mismatch [[buffer(6)]], constant HistParams& p [[buffer(7)]], \
    uint2 block [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]], \
    uint tid [[thread_index_in_threadgroup]]

kernel void histogram_tiled_dense_w4_packed_skip_z(HISTOGRAM_TILED_ARGUMENTS,
                                                  uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  histogram_tiled<1, false, false, false, 4 * 1024, 4, true, true>(
      bins, row_ids, gradients, scales, tasks, hist, unit_mismatch, p, block, grid, tid, threads.x, local);
}

// Scratch suffixes follow metal_histogram_compact_scratch: c1/c2 are the
// compact one/two-feature sizes, w1/w4/w8 the single and grouped sizes.
// The layout argument is histogram_tiled_body's Packed selector.
#define HISTOGRAM_TILED_KERNEL_BODY(name, packed, missing, present, unit, words, features, first) \
  kernel void name(HISTOGRAM_TILED_ARGUMENTS, uint2 threads [[threads_per_threadgroup]]) { \
    threadgroup atomic_uint local[words]; \
    histogram_tiled<packed, missing, present, unit, words, features, first>( \
        bins, row_ids, gradients, scales, tasks, hist, unit_mismatch, p, block, grid, tid, threads.x, local); \
  }
// Each kernel has a _z twin that sums bin 0 privately (FirstBin).
#define HISTOGRAM_TILED_KERNEL(name, packed, missing, present, unit, words, features) \
  HISTOGRAM_TILED_KERNEL_BODY(name, packed, missing, present, unit, words, features, false) \
  HISTOGRAM_TILED_KERNEL_BODY(name##_z, packed, missing, present, unit, words, features, true)
#define HISTOGRAM_TILED_SOURCES(name, missing, present, words, features) \
  HISTOGRAM_TILED_KERNEL(name, 0, missing, present, false, words, features) \
  HISTOGRAM_TILED_KERNEL(name##_packed, 1, missing, present, false, words, features) \
  HISTOGRAM_TILED_KERNEL(name##_unit, 0, missing, present, true, words, features) \
  HISTOGRAM_TILED_KERNEL(name##_packed_unit, 1, missing, present, true, words, features)
// Missing-flag twins exist only where missing values can occur.
#define HISTOGRAM_TILED_MASK_SOURCES(name, present, words, features) \
  HISTOGRAM_TILED_SOURCES(name, true, present, words, features) \
  HISTOGRAM_TILED_KERNEL(name##_packed_mask, 2, true, present, false, words, features) \
  HISTOGRAM_TILED_KERNEL(name##_packed_mask_unit, 2, true, present, true, words, features)

HISTOGRAM_TILED_SOURCES(histogram_tiled_dense_c1, false, false, 4 * 256, 1)
HISTOGRAM_TILED_SOURCES(histogram_tiled_dense_c2, false, false, 4 * 512, 2)
HISTOGRAM_TILED_SOURCES(histogram_tiled_dense_w1, false, false, 4 * 513, 1)
HISTOGRAM_TILED_SOURCES(histogram_tiled_dense_w4, false, false, 4 * 1024, 4)
HISTOGRAM_TILED_KERNEL(histogram_tiled_dense_w8, 0, false, false, false, 4 * 1024, 8)
HISTOGRAM_TILED_KERNEL(histogram_tiled_dense_w8_packed, 1, false, false, false, 4 * 1024, 8)
HISTOGRAM_TILED_KERNEL(histogram_tiled_dense_w8_unit, 0, false, false, true, 6 * 1024, 8)
HISTOGRAM_TILED_KERNEL(histogram_tiled_dense_w8_packed_unit, 1, false, false, true, 6 * 1024, 8)
HISTOGRAM_TILED_KERNEL(histogram_tiled_dense_w8_unit_small, 0, false, false, true, 4 * 1024, 8)
HISTOGRAM_TILED_KERNEL(histogram_tiled_dense_w8_packed_unit_small, 1, false, false, true, 4 * 1024, 8)
HISTOGRAM_TILED_MASK_SOURCES(histogram_tiled_missing_c1, false, 4 * 256, 1)
HISTOGRAM_TILED_MASK_SOURCES(histogram_tiled_missing_c2, false, 4 * 512, 2)
HISTOGRAM_TILED_MASK_SOURCES(histogram_tiled_missing_w1, false, 4 * 513, 1)
HISTOGRAM_TILED_MASK_SOURCES(histogram_tiled_missing_w4, false, 4 * 1024, 4)
HISTOGRAM_TILED_MASK_SOURCES(histogram_tiled_missing_w8, false, 4 * 1024, 8)
HISTOGRAM_TILED_MASK_SOURCES(histogram_tiled_present_w1, true, 4 * 513, 1)
HISTOGRAM_TILED_MASK_SOURCES(histogram_tiled_present_w4, true, 4 * 1024, 4)
HISTOGRAM_TILED_MASK_SOURCES(histogram_tiled_present_w8, true, 4 * 1024, 8)
#undef HISTOGRAM_TILED_MASK_SOURCES
#undef HISTOGRAM_TILED_SOURCES
#undef HISTOGRAM_TILED_KERNEL
#undef HISTOGRAM_TILED_KERNEL_BODY
#undef HISTOGRAM_TILED_ARGUMENTS

// Build a compact column-major nonzero bin list: each uint32 packs (row << 8) | bin
// for bin in [1, bins). Used by multi-class fused root histograms on zero-heavy data.
kernel void count_nonzero_bins(device const ushort* bins [[buffer(0)]],
                               device uint* col_counts [[buffer(1)]],
                               constant PackBinsParams& p [[buffer(2)]],
                               uint col [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  if (col >= p.cols) return;
  threadgroup uint warp_cnt[8];
  ulong col_base = ulong(col) * p.rows;
  uint cnt = 0;
  for (uint r = tid; r < p.rows; r += 256) {
    uint b = uint(bins[col_base + r]);
    if (b != 0u && b < p.bins) ++cnt;
  }
  uint wsum = simd_sum(cnt);
  if ((tid & 31) == 0) warp_cnt[tid >> 5] = wsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint total = 0;
    for (uint w = 0; w < 8; ++w) total += warp_cnt[w];
    col_counts[col] = total;
  }
}

kernel void fill_nonzero_bins(device const ushort* bins [[buffer(0)]],
                              device const uint* col_ptr [[buffer(1)]],
                              device uint* entries [[buffer(2)]],
                              constant PackBinsParams& p [[buffer(3)]],
                              uint col [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  if (col >= p.cols) return;
  uint cursor = col_ptr[col], end_ptr = col_ptr[col + 1];
  if (cursor == end_ptr) return;
  threadgroup uint warp_tot[8];
  ulong col_base = ulong(col) * p.rows;
  uint lane = tid & 31, warp = tid >> 5;
  for (uint base = 0; base < p.rows; base += 256) {
    uint r = base + tid;
    uint b = r < p.rows ? uint(bins[col_base + r]) : 0u;
    bool nz = (r < p.rows) && (b != 0u) && (b < p.bins);
    uint r_in_warp = simd_prefix_exclusive_sum(uint(nz));
    uint w_sum = simd_sum(uint(nz));
    if (lane == 0) warp_tot[warp] = w_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint block_off = 0, block_tot = 0;
    for (uint w = 0; w < 8; ++w) {
      if (w < warp) block_off += warp_tot[w];
      block_tot += warp_tot[w];
    }
    if (nz) entries[cursor + block_off + r_in_warp] = (r << 8) | b;
    cursor += block_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Each quantized gradient was rounded from a scaled binary32 value. Its
// integer magnitude therefore has at most 24 significant bits. Store those
// bits, the exact shift (0..39), and its sign. Bit 30 marks the exceptional
// H > |G| case, where the certificate bounds both operands to 511.
kernel void pack_root_gradients(device const long2* gradients [[buffer(0)]],
                               device const float2* scales [[buffer(1)]],
                               device uint* codes [[buffer(2)]],
                               constant HistParams& p [[buffer(3)]],
                               uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.rows) return;
  uint index = id.y * p.rows + id.x;
  if (reinterpret_cast<device const GradCert*>(scales + p.groups)[id.y].abs_mismatch > 1u) {
    // The partition scatter may still copy this slot. The histogram
    // checks the certificate before deciding whether to decode it.
    codes[index] = 0;
    return;
  }
  long2 v = gradients[index];
  ulong magnitude = abs(v.x);
  uint sign = v.x < 0 ? 0x80000000u : 0u;
  uint shift = uint(max(0, 40 - int(clz(magnitude))));
  uint code = (shift << 24) | uint(magnitude >> shift);
  if (magnitude != ulong(v.y))
    code = 0x40000000u | (uint(v.y) + uint(magnitude)) | ((uint(v.y) - uint(magnitude)) << 10);
  codes[index] = sign | code;
}

// Accumulate the nonnegative pair H+G, H-G. Normally just one is nonzero.
inline void histogram_csc_add_code(threadgroup atomic_uint* dst, uint code) {
  uint side = (code >> 31) * 2u;
  ulong value = ulong(code & 0xffffffu) << (1u + ((code >> 24) & 63u));
  if (code & 0x40000000u) {
    value = code & 1023u;
    add64(dst + (side ^ 2u), long((code >> 10) & 1023u));
  }
  add64(dst + side, as_type<long>(value));
}

inline void histogram_csc_add(threadgroup atomic_uint* dst, long2 value, uint mismatch) {
  if (!mismatch) {
    histogram_add_signed(dst, value.x);
  } else if (mismatch == 1u) {
    long positive = value.y + value.x, negative = value.y - value.x;
    if (positive) add64(dst, positive);
    if (negative) add64(dst + 2, negative);
  } else {
    add64(dst, value.x);
    add64(dst + 2, value.y);
  }
}

// One group per (feature, output) uses 4 KiB of local storage. Each
// output can independently use its |G| certificate, even when other classes
// in the same round need both gradient and Hessian atomics.
kernel void histogram_root_csc_multiclass(device const uint* col_ptr [[buffer(0)]],
                                          device const uint* entries [[buffer(1)]],
                                          device const long2* gradients [[buffer(2)]],
                                          device const float2* scales [[buffer(3)]],
                                          device const uint* cut_counts [[buffer(4)]],
                                          device uint4* hist [[buffer(5)]],
                                          device const uint* codes [[buffer(6)]],
                                          constant HistParams& p [[buffer(7)]],
                                          uint2 block [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint local[1024];
  uint f = block.x, group = block.y;
  uint begin = col_ptr[f], end = col_ptr[f + 1];
  uint count = min(cut_counts[f], p.bins);
  GradCert cert = reinterpret_cast<device const GradCert*>(scales + p.groups)[group];
  ulong base = (ulong(group) * p.cols + f) * (p.bins + 1u);
  ulong2 total((ulong(cert.root_g_hi) << 32) | cert.root_g_lo,
               (ulong(cert.root_h_hi) << 32) | cert.root_h_lo);
  // Feature 0 supplies the reference's ordered parent sum even for a
  // single leaf. Once a split is impossible the other features need only
  // preserve the total. No child will request any of their bins.
  if (f && cert.abs_mismatch <= 1u &&
      insufficient_cover(as_type<long>(total.y), scales[group].y, as_type<float>(p.padding0))) {
    if (tid < p.bins) hist[base + tid] = tid ? uint4(0) : as_type<uint4>(total);
    if (!tid) hist[base + p.bins] = uint4(0);
    return;
  }
  device const long2* grad = gradients + ulong(group) * p.rows;
  // Bin zero is scratch for the sum over all other bins.
  for (uint i = tid; i < max(count, 1u) * 4u; i += 256)
    atomic_store_explicit(local + i, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Read independent sparse entries together to overlap the dependent
  // gradient gathers. A scalar tail covers any remaining partial block.
  ulong i = ulong(begin) + tid;
  bool compact = (p.tasks & kHistogramGradientCodes) && cert.abs_mismatch <= 1u;
  if (compact) {
    auto packed = codes + group * p.rows;
    for (; i + 3u * 256u < end; i += 4u * 256u) {
      uint4 e, g;
      #pragma unroll
      for (uint k = 0; k < 4; ++k) e[k] = entries[i + k * 256u];
      #pragma unroll
      for (uint k = 0; k < 4; ++k) g[k] = packed[e[k] >> 8];
      #pragma unroll
      for (uint k = 0; k < 4; ++k)
        histogram_csc_add_code(local + (e[k] & 255u) * 4u, g[k]);
    }
    for (; i < end; i += 256) {
      uint e = entries[i];
      histogram_csc_add_code(local + (e & 255u) * 4u, packed[e >> 8]);
    }
  } else {
    for (; i + 3u * 256u < end; i += 4u * 256u) {
      uint4 e;
      long2 values[4];
      #pragma unroll
      for (uint k = 0; k < 4; ++k) e[k] = entries[i + k * 256u];
      #pragma unroll
      for (uint k = 0; k < 4; ++k) values[k] = grad[e[k] >> 8];
      #pragma unroll
      for (uint k = 0; k < 4; ++k) {
        auto dst = local + (e[k] & 255u) * 4u;
        histogram_csc_add(dst, values[k], cert.abs_mismatch);
      }
    }
    for (; i < end; i += 256) {
      uint e = entries[i];
      uint row = e >> 8;
      auto dst = local + (e & 255u) * 4u;
      histogram_csc_add(dst, grad[row], cert.abs_mismatch);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  long2 val(0);
  if (tid > 0 && tid < count) {
    auto bin = local + tid * 4;
    val = cert.abs_mismatch <= 1u ? histogram_signed_pair(bin, compact || cert.abs_mismatch == 1u)
                                   : long2(load64(bin), load64(bin + 2));
  }
  if (tid > 0 && tid < p.bins) hist[base + tid] = as_type<uint4>(val);
  if (tid == 0) hist[base + p.bins] = uint4(0);
  ulong2 partial = histogram_missing_reduce(as_type<ulong2>(val), tid & 31u);
  if ((tid & 31u) == 0) {
    add64(local, as_type<long>(partial.x));
    add64(local + 2, as_type<long>(partial.y));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    ulong2 nonzero = as_type<ulong2>(long2(load64(local), load64(local + 2)));
    hist[base] = as_type<uint4>(total - nonzero);
  }
}
