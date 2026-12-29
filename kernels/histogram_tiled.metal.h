// Histogram dataflow variants for scalar GPU-driven trees (at most 256 bins).
// They change only where bin codes are loaded from, how threadgroups find their
// task, how a single owner publishes its slice, and how a verified constant
// Hessian is summed. Every (row, feature) pair still contributes the same exact
// modulo-2^64 integer gradient and Hessian, so the resulting histograms are
// bit-identical to the original kernels.

// Bit 10 (1024) of HistParams::tasks: buffer(2) (`gradients`) holds sequential
// ordered_grad compacted during partition (float[rows] for unit-H, float2[rows]
// for general binary/multi/subsample), indexed by tile position `i` instead of
// `row_ids[i]`. Defined locally so this header compiles cleanly both before and
// after Wave-5 merges `kHistogramOrderedGrad = 1024` into `shared.h`.
constant uint kHistogramOrderedGradBit = 1024u;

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

template <bool OrderedGrad = false>
inline long2 histogram_load_grad2_mode(device const long2* group_grads,
                                       device const float2* rounded2,
                                       uint row, uint pos, bool runtime_ord) {
  if (OrderedGrad) {
    float2 r = reinterpret_cast<device const float2*>(group_grads)[pos];
    return long2(long(r.x), long(r.y));
  }
  if (rounded2) {
    float2 r = rounded2[runtime_ord ? pos : row];
    return long2(long(r.x), long(r.y));
  }
  return group_grads[row];
}

template <bool OrderedGrad = false>
inline long histogram_load_grad_x_mode(device const long2* group_grads,
                                       device const float* rounded1,
                                       device const float2* rounded2,
                                       uint row, uint pos, bool runtime_ord,
                                       bool ord_is_pair = true) {
  if (OrderedGrad) {
    if (ord_is_pair) return long(reinterpret_cast<device const float2*>(group_grads)[pos].x);
    return long(reinterpret_cast<device const float*>(group_grads)[pos]);
  }
  uint idx = runtime_ord ? pos : row;
  if (rounded1) return long(rounded1[idx]);
  if (rounded2) return long(rounded2[idx].x);
  return reinterpret_cast<device const long*>(group_grads + row)[0];
}

inline long2 histogram_load_grad2(device const long2* group_grads,
                                  device const float2* rounded2, uint row) {
  if (rounded2) {
    float2 r = rounded2[row];
    return long2(long(r.x), long(r.y));
  }
  return group_grads[row];
}

inline long histogram_load_grad_x(device const long2* group_grads,
                                  device const float* rounded1,
                                  device const float2* rounded2, uint row) {
  if (rounded1) return long(rounded1[row]);
  if (rounded2) return long(rounded2[row].x);
  return reinterpret_cast<device const long*>(group_grads + row)[0];
}

// SOA bank-conflict-free accumulation helpers for 4 packed features (256 bins).
// local[0..1023] = channel A low, local[1024..2047] = channel B low,
// local[2048..3071] = channel A high, local[3072..4095] = channel B high.
inline void histogram_soa_add_side4(threadgroup atomic_uint* local, uint word, uint side_off, ulong amount) {
  uint4 idx = uint4(as_type<uchar4>(word)) + uint4(0u, 256u, 512u, 768u);
  uint2 bits = as_type<uint2>(amount);
  uint4 old;
  #pragma unroll
  for (uint f = 0; f < 4; ++f)
    old[f] = atomic_fetch_add_explicit(local + side_off + idx[f], bits.x, memory_order_relaxed);
  #pragma unroll
  for (uint f = 0; f < 4; ++f)
    atomic_fetch_add_explicit(local + 2048u + side_off + idx[f],
                              bits.y + uint(old[f] + bits.x < old[f]), memory_order_relaxed);
}

// Warp-uniform conditional-carry skip for unsigned 32-bit shifted magnitudes
// (abs_mode == 1 when smax_g <= 0xffffffff): skips all 4 hi atomics via one
// simd_any jump whenever no lane in the warp wraps 2^32 (~99%+ of warps).
inline void histogram_soa_add_side4_u32hi(threadgroup atomic_uint* local, uint word, uint side_off, uint lo) {
  uint4 idx = uint4(as_type<uchar4>(word)) + uint4(0u, 256u, 512u, 768u);
  uint4 old;
  #pragma unroll
  for (uint f = 0; f < 4; ++f)
    old[f] = atomic_fetch_add_explicit(local + side_off + idx[f], lo, memory_order_relaxed);
  uint4 carry = uint4(old + lo < old);
  if (simd_any((carry.x | carry.y | carry.z | carry.w) != 0u)) {
    #pragma unroll
    for (uint f = 0; f < 4; ++f)
      if (carry[f]) atomic_fetch_add_explicit(local + 2048u + side_off + idx[f], 1u, memory_order_relaxed);
  }
}

inline void histogram_soa_add_pair4(threadgroup atomic_uint* local, uint word, uint4 pair) {
  uint4 idx = uint4(as_type<uchar4>(word)) + uint4(0u, 256u, 512u, 768u);
  uint4 og, oh;
  #pragma unroll
  for (uint f = 0; f < 4; ++f) {
    og[f] = atomic_fetch_add_explicit(local + idx[f], pair.x, memory_order_relaxed);
    oh[f] = atomic_fetch_add_explicit(local + 1024u + idx[f], pair.z, memory_order_relaxed);
  }
  #pragma unroll
  for (uint f = 0; f < 4; ++f) {
    uint g = pair.y + uint(og[f] + pair.x < og[f]);
    uint h = pair.w + uint(oh[f] + pair.z < oh[f]);
    atomic_fetch_add_explicit(local + 2048u + idx[f], g, memory_order_relaxed);
    atomic_fetch_add_explicit(local + 3072u + idx[f], h, memory_order_relaxed);
  }
}

// Warp-uniform two's-complement conditional-carry skip for shifted 32-bit (g, h):
// local_lo[g] is pre-biased by 0x80000000 so signed sums in [-2^31, 2^31-1]
// never cross 0/2^32; both positive (hi=0, carry=0) and negative (hi=-1, carry=1)
// yield hi + carry == 0, skipping all 8 hi atomics with one uniform simd_any jump.
inline void histogram_soa_add_pair4_i32hi(threadgroup atomic_uint* local, uint word,
                                          int gs, uint hlo, uint hhi) {
  uint4 idx = uint4(as_type<uchar4>(word)) + uint4(0u, 256u, 512u, 768u);
  uint glo = as_type<uint>(gs);
  uint ghi = as_type<uint>(gs >> 31);
  uint4 og, oh;
  #pragma unroll
  for (uint f = 0; f < 4; ++f) {
    og[f] = atomic_fetch_add_explicit(local + idx[f], glo, memory_order_relaxed);
    oh[f] = atomic_fetch_add_explicit(local + 1024u + idx[f], hlo, memory_order_relaxed);
  }
  uint4 dg = uint4(ghi) + uint4(og + glo < og);
  uint4 dh = uint4(hhi) + uint4(oh + hlo < oh);
  if (simd_any((dg.x | dg.y | dg.z | dg.w | dh.x | dh.y | dh.z | dh.w) != 0u)) {
    #pragma unroll
    for (uint f = 0; f < 4; ++f) {
      if (dg[f]) atomic_fetch_add_explicit(local + 2048u + idx[f], dg[f], memory_order_relaxed);
      if (dh[f]) atomic_fetch_add_explicit(local + 3072u + idx[f], dh[f], memory_order_relaxed);
    }
  }
}

inline void histogram_soa_add_doubled4(threadgroup atomic_uint* local, uint word, long2 val, uint shift_gh = 0u) {
  ulong h = as_type<ulong>(val.y) >> shift_gh;
  ulong ag = (val.x < 0 ? (0ul - as_type<ulong>(val.x)) : as_type<ulong>(val.x)) >> shift_gh;
  ulong main_v = h + ag;
  if (!main_v) return;
  uint side = val.x < 0 ? 1024u : 0u;
  ulong other_v = h - ag;
  histogram_soa_add_side4(local, word, side, main_v);
  if (other_v) histogram_soa_add_side4(local, word, side ^ 1024u, other_v);
}

template <bool CertI32, uint AbsMode = 0>
inline void histogram_packed_nonzero(device const uint* words, device const uint* row_ids,
                                     device const long2* gradients,
                                     device const float* rounded1, device const float2* rounded2,
                                     device atomic_uint* hist,
                                     constant HistParams& p, HistogramSlice slice, long2 node_total,
                                     bool first_tile, uint shift_g, uint shift_h, uint tid, uint threads,
                                     threadgroup atomic_uint* local) {
  bool runtime_ord = (p.tasks & kHistogramOrderedGradBit) != 0u;
  uint chunk = p.tasks >> kHistogramPackedShift;
  uint word_group = slice.feature >> 2;
  ulong packed_base = ulong(word_group / chunk) * p.rows * chunk + word_group % chunk;
  device const long2* group_grads = runtime_ord ? gradients : (gradients + ulong(p.group) * p.rows);
  for (uint i = slice.begin + tid; i < slice.end; i += threads) {
    uint row = histogram_row(row_ids, p, i);
    uint word = words[packed_base + ulong(row) * chunk];
    if (!word) continue;
    if (AbsMode == 1 && !CertI32) {
      long gx = histogram_load_grad_x_mode<false>(group_grads, rounded1, rounded2, row, i, runtime_ord, true);
      histogram_add_signed4<true>(local, word, p.bins, gx);
    } else if (AbsMode == 2 && !CertI32) {
      long2 value = histogram_load_grad2_mode<false>(group_grads, rounded2, row, i, runtime_ord);
      ulong h = as_type<ulong>(value.y);
      ulong ag = value.x < 0 ? (0ul - as_type<ulong>(value.x)) : as_type<ulong>(value.x);
      ulong main_v = h + ag;
      if (!main_v) continue;
      uint side = value.x < 0 ? 2u : 0u;
      ulong other_v = h - ag;
      histogram_add_side4<true>(local, word, p.bins, side, main_v);
      if (other_v) histogram_add_side4<true>(local, word, p.bins, side ^ 2u, other_v);
    } else {
      long2 value = histogram_load_grad2_mode<false>(group_grads, rounded2, row, i, runtime_ord);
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
      } else if (AbsMode != 0) {
        value = histogram_signed_pair(local + offset, AbsMode == 2);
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
template <uint Packed, bool Missing, bool Present, bool Unit, bool CertI32, uint MaxFeatures, bool FirstBin, uint AbsMode = 0, bool OrderedGrad = false>
inline void histogram_tiled_body(device const ushort* bins, device const uint* row_ids,
                                 device const long2* gradients,
                                 device const float* rounded1, device const float2* rounded2,
                                 device atomic_uint* hist,
                                 constant HistParams& p, HistogramSlice slice, long unit,
                                 uint shift_g, uint shift_h,
                                 uint2 block, uint tid, uint threads, threadgroup atomic_uint* local) {
  bool runtime_ord = !OrderedGrad && ((p.tasks & kHistogramOrderedGradBit) != 0u);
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
    device const long2* group_grads = OrderedGrad ? gradients : (gradients + ulong(p.group + block.y) * p.rows);
    if (AbsMode == 1) {
      for (uint i = slice.begin + tid; i < slice.end; i += threads) {
        uint row = histogram_row(row_ids, p, i);
        uint w0 = words[packed_base + ulong(row) * packed_stride];
        long g0 = histogram_load_grad_x_mode<OrderedGrad>(group_grads, rounded1, rounded2, row, i, runtime_ord, !Unit);
        histogram_soa_add_side4(local, w0, g0 < 0 ? 1024u : 0u, as_type<ulong>(g0));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint bin = tid; bin < 1024u; bin += threads) {
        ulong pos = as_type<ulong>(uint2(atomic_load_explicit(local + bin, memory_order_relaxed),
                                         atomic_load_explicit(local + 2048u + bin, memory_order_relaxed)));
        ulong neg = as_type<ulong>(uint2(atomic_load_explicit(local + 1024u + bin, memory_order_relaxed),
                                         atomic_load_explicit(local + 3072u + bin, memory_order_relaxed)));
        auto value = as_type<long2>(ulong2(pos + neg, pos - neg));
        histogram_publish_bin(hist, global_begin + (bin + (bin >> 8)) * 4u, value, slice.single);
      }
      return;
    } else if (AbsMode == 2) {
      for (uint i = slice.begin + tid; i < slice.end; i += threads) {
        uint row = histogram_row(row_ids, p, i);
        uint w0 = words[packed_base + ulong(row) * packed_stride];
        long2 v0 = histogram_load_grad2_mode<OrderedGrad>(group_grads, rounded2, row, i, runtime_ord);
        histogram_soa_add_doubled4(local, w0, v0, 0u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint bin = tid; bin < 1024u; bin += threads) {
        ulong pos = as_type<ulong>(uint2(atomic_load_explicit(local + bin, memory_order_relaxed),
                                         atomic_load_explicit(local + 2048u + bin, memory_order_relaxed)));
        ulong neg = as_type<ulong>(uint2(atomic_load_explicit(local + 1024u + bin, memory_order_relaxed),
                                         atomic_load_explicit(local + 3072u + bin, memory_order_relaxed)));
        ulong h = (pos + neg) >> 1;
        auto value = as_type<long2>(ulong2(pos - h, h));
        histogram_publish_bin(hist, global_begin + (bin + (bin >> 8)) * 4u, value, slice.single);
      }
      return;
    } else if (Unit) {
      for (uint i = slice.begin + tid; i < slice.end; i += threads) {
        uint row = histogram_row(row_ids, p, i);
        uint word = words[packed_base + ulong(row) * packed_stride];
        ulong bits = as_type<ulong>(histogram_load_grad_x_mode<OrderedGrad>(group_grads, rounded1, rounded2, row, i, runtime_ord, false));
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
        uint w0 = words[packed_base + ulong(row) * packed_stride];
        uint4 p0 = as_type<uint4>(histogram_load_grad2_mode<OrderedGrad>(group_grads, rounded2, row, i, runtime_ord));
        histogram_soa_add_pair4(local, w0, p0);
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
    device const long2* group_grads = OrderedGrad ? gradients : (gradients + ulong(p.group + block.y) * p.rows);
    for (uint i = slice.begin + tid; i < slice.end; i += threads) {
      uint row = histogram_row(row_ids, p, i);
      uint2 pair = *reinterpret_cast<device const uint2*>(words + packed_base + ulong(row) * packed_stride);
      ulong bits = as_type<ulong>(histogram_load_grad_x_mode<OrderedGrad>(group_grads, rounded1, rounded2, row, i, runtime_ord, false));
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
    device const long2* group_grads = OrderedGrad ? gradients : (gradients + ulong(p.group + block.y) * p.rows);
    for (uint i = slice.begin + tid; i < slice.end; i += threads) {
      uint row = histogram_row(row_ids, p, i);
      uint absent = (uint(bins[mask_base + row]) >> mask_shift) & 15u;
      uint word = words[packed_base + ulong(row) * packed_stride];
      ulong bits = as_type<ulong>(histogram_load_grad_x_mode<OrderedGrad>(group_grads, rounded1, rounded2, row, i, runtime_ord, false));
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
    device const long2* group_grads = OrderedGrad ? gradients : (gradients + ulong(p.group + block.y) * p.rows);
    long gx_only = (Unit || (AbsMode == 1 && !CertI32)) ?
        histogram_load_grad_x_mode<OrderedGrad>(group_grads, rounded1, rounded2, row, i, runtime_ord, !Unit) : 0;
    bool neg_g = (AbsMode == 1 && !Unit && !CertI32) && (gx_only < 0);
    long ng_only = neg_g ? as_type<long>(0ul - as_type<ulong>(gx_only)) : 0;
    long2 value = Unit ? long2(gx_only, unit) :
                  (AbsMode == 1 && !CertI32) ? long2(gx_only, neg_g ? ng_only : gx_only) :
                  histogram_load_grad2_mode<OrderedGrad>(group_grads, rounded2, row, i, runtime_ord);
    uint sg_bits = CertI32 ? as_type<uint>(int(value.x >> shift_g)) : 0u;
    uint sh_bits = (CertI32 && !Unit) ? as_type<uint>(int(value.y >> shift_h)) : 0u;
    BinSum first_contribution(0);
    if (FirstBin) {
      if (CertI32) first_contribution = BinSum(sg_bits, Unit ? 1u : sh_bits);
      else if (AbsMode == 1 && !Unit) first_contribution = neg_g ? BinSum(0, as_type<ulong>(gx_only)) :
                                                                   BinSum(as_type<ulong>(gx_only), 0);
      else if (AbsMode == 2 && !Unit) first_contribution = BinSum(as_type<ulong>(value.y + value.x),
                                                                  as_type<ulong>(value.y - value.x));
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
      } else if (AbsMode == 1) {
        uint offset = (f * p.bins + bin) * 4;
        histogram_add_signed(local + offset, gx_only);
      } else if (AbsMode == 2) {
        uint offset = (f * p.bins + bin) * 4;
        ulong h = as_type<ulong>(value.y);
        ulong ag = value.x < 0 ? (0ul - as_type<ulong>(value.x)) : as_type<ulong>(value.x);
        ulong main_v = h + ag;
        ulong other_v = h - ag;
        uint side = value.x < 0 ? 2u : 0u;
        if (main_v) add64(local + offset + side, as_type<long>(main_v));
        if (other_v) add64(local + offset + (side ^ 2u), as_type<long>(other_v));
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
    } else if (AbsMode != 0) {
      value = histogram_signed_pair(local + bin * 4, AbsMode == 2);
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
  if (shift) {
    ulong limit = (1ul << (63u - shift)) - 1ul;
    if (max_g > limit / ulong(rows)) return 0u;
  }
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
  else if (sum) {
    if (g) add64(dst, g);
    if (count) atomic_fetch_add_explicit(dst + 3, count * unit_hi, memory_order_relaxed);
  }
}

template <uint Features, bool Masked>
inline void histogram_counted_accum(threadgroup atomic_uint* local, thread ulong* missing,
                                    uint2 pair, uint absent, ulong value, uint byte_shift, uint tid) {
  constexpr uint length = 256u * Features;
  if (Features == 1) {
    uint code = (pair.x >> byte_shift) & 255u;
    uint lo = uint(value), hi = uint(value >> 32);
    uint old = atomic_fetch_add_explicit(local + code, lo, memory_order_relaxed);
    atomic_fetch_add_explicit(local + 256u + code, hi + uint(old + lo < old), memory_order_relaxed);
    return;
  }
  uint4 lo = uint4(uint(value)), hi = uint4(uint(value >> 32));
  uint4 valid(1u);
  if (Masked) {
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

// Ultra-lean counted accumulation & flush helper (NO Spill, NO BinaryH, NO rounded2).
// - OutU64 == false: writes 16-byte uint4 (G, 0, count * unit_hi) to device atomic_uint* hist
//   (slice.global_begin is in uint32 word units, stride = 4 * (p.bins + 1) words/feature).
// - OutU64 == true: writes exact 8-byte packed ulong (as_type<ulong>(sum_qg) | ulong(count))
//   directly to device atomic_uint* hist with shift == 0, ZERO unpack, HALF DRAM write
//   (slice.global_begin is in ulong units, stride = (p.bins + 1) ulongs/feature).
// - OrderedGrad == true: buffer(2) (`gradients`) points directly to sequential float[rows]
//   compacted during partition, indexed by tile position `i` (ZERO random grad gather, ZERO branch).
template <uint Features, bool Masked, bool OutU64, bool DirectRoot = false, bool OrderedGrad = false>
inline void histogram_counted_unit_clean(device const ushort* bins, device const uint* row_ids,
                                         device const long2* gradients, device const float* rounded1,
                                         device atomic_uint* hist,
                                         constant HistParams& p, HistogramSlice slice,
                                         uint mask, uint shift, uint unit_hi,
                                         uint tid, uint threads, threadgroup atomic_uint* local,
                                         bool runtime_ord = false) {
  constexpr uint length = 256u * Features;
  uint chunk = p.tasks >> kHistogramPackedShift;
  uint group = slice.feature >> 2;
  uint byte_shift = Features == 1u ? 8u * (slice.feature & 3u) : 0u;
  ulong base = ulong(group / chunk) * p.rows * chunk + (group % chunk);
  auto words = reinterpret_cast<device const uint*>(bins) + base;
  ulong missing_base = Masked ? (packed_missing_plane(p.rows, p.cols, chunk) + ulong(group / chunk) * p.rows) : 0ul;
  uint mask_shift = Masked ? (4u * (group % chunk)) : 0u;
  auto ord_g = reinterpret_cast<device const float*>(gradients);
  ulong missing[4] = {};

  if (!Masked) {
    uint i = slice.begin + tid;
    if (i < slice.end) {
      uint row = DirectRoot ? i : histogram_row(row_ids, p, i);
      uint2 pair;
      if (Features == 8u) pair = *reinterpret_cast<device const uint2*>(words + ulong(row) * chunk);
      else pair.x = words[ulong(row) * chunk];
      long g = OrderedGrad ? long(ord_g[i]) : (rounded1 ? long(rounded1[runtime_ord ? i : row]) : gradients[row].x);
      for (;;) {
        uint next_i = i + threads;
        uint2 next_pair;
        long next_g = 0;
        if (next_i < slice.end) {
          uint next_row = DirectRoot ? next_i : histogram_row(row_ids, p, next_i);
          if (Features == 8u) next_pair = *reinterpret_cast<device const uint2*>(words + ulong(next_row) * chunk);
          else next_pair.x = words[ulong(next_row) * chunk];
          next_g = OrderedGrad ? long(ord_g[next_i]) : (rounded1 ? long(rounded1[runtime_ord ? next_i : next_row]) : gradients[next_row].x);
        }
        ulong value = OutU64 ? (as_type<ulong>(g) | 1ul) : ((as_type<ulong>(g) << shift) | 1ul);
        if (Features == 1u) {
          uint code = (pair.x >> byte_shift) & 255u;
          uint lo = uint(value), hi = uint(value >> 32);
          uint old = atomic_fetch_add_explicit(local + code, lo, memory_order_relaxed);
          atomic_fetch_add_explicit(local + 256u + code, hi + uint(old + lo < old), memory_order_relaxed);
        } else {
          uint lo = uint(value), hi = uint(value >> 32);
          uint4 idx[2], old[2];
          #pragma unroll
          for (uint k = 0; k < Features / 4u; ++k) {
            idx[k] = uint4(as_type<uchar4>(pair[k])) + uint4(0u, 256u, 512u, 768u) + k * 1024u;
            #pragma unroll
            for (uint f = 0; f < 4u; ++f)
              old[k][f] = atomic_fetch_add_explicit(local + idx[k][f], lo, memory_order_relaxed);
          }
          #pragma unroll
          for (uint k = 0; k < Features / 4u; ++k) {
            #pragma unroll
            for (uint f = 0; f < 4u; ++f)
              atomic_fetch_add_explicit(local + length + idx[k][f],
                                        hi + uint(old[k][f] + lo < old[k][f]), memory_order_relaxed);
          }
        }
        if (next_i >= slice.end) break;
        i = next_i;
        pair = next_pair;
        g = next_g;
      }
    }
  } else {
    for (uint i = slice.begin + tid; i < slice.end; i += threads) {
      uint row = DirectRoot ? i : histogram_row(row_ids, p, i);
      uint word = words[ulong(row) * chunk];
      long g = OrderedGrad ? long(ord_g[i]) : (rounded1 ? long(rounded1[runtime_ord ? i : row]) : gradients[row].x);
      ulong value = OutU64 ? (as_type<ulong>(g) | 1ul) : ((as_type<ulong>(g) << shift) | 1ul);
      uint4 lo = uint4(uint(value)), hi = uint4(uint(value >> 32));
      uint absent = uint(bins[missing_base + row]) >> mask_shift;
      uint4 valid = 1u - ((uint4(absent) >> uint4(0, 1, 2, 3)) & 1u);
      lo &= 0u - valid;
      hi &= 0u - valid;
      uint4 codes = select(uint4(tid & 255u), uint4(as_type<uchar4>(word)), valid != 0u);
      uint4 idx = codes + uint4(0u, 256u, 512u, 768u);
      uint4 old;
      #pragma unroll
      for (uint f = 0; f < 4u; ++f)
        old[f] = atomic_fetch_add_explicit(local + idx[f], lo[f], memory_order_relaxed);
      #pragma unroll
      for (uint f = 0; f < 4u; ++f) {
        uint carry = uint(old[f] + lo[f] < old[f]);
        atomic_fetch_add_explicit(local + length + idx[f], hi[f] + carry, memory_order_relaxed);
        if (!valid[f]) missing[f] += value;
      }
    }
  }

  if (Masked) {
    uint lane = tid & 31u;
    if (!OutU64) {
      for (uint f = 0; f < slice.features; f += 2u) {
        auto sums = histogram_missing_reduce(
            ulong2(missing[f], (f + 1u < slice.features) ? missing[f + 1u] : 0ul), lane);
        if (!lane) {
          auto dst = hist + slice.global_begin + ulong(f) * slice.bins_per_feature * 4ul + ulong(p.bins) * 4ul;
          histogram_publish_count(dst, sums.x, mask, shift, unit_hi, false);
          if (f + 1u < slice.features)
            histogram_publish_count(dst + ulong(slice.bins_per_feature) * 4ul, sums.y, mask, shift, unit_hi, false);
        }
      }
    } else {
      for (uint f = 0; f < slice.features; f += 2u) {
        auto sums = histogram_missing_reduce(
            ulong2(missing[f], (f + 1u < slice.features) ? missing[f + 1u] : 0ul), lane);
        if (!lane) {
          ulong m0 = slice.global_begin + ulong(f) * slice.bins_per_feature + p.bins;
          if (sums.x) add64(hist + m0 * 2ul, as_type<long>(sums.x));
          if (f + 1u < slice.features && sums.y)
            add64(hist + (m0 + slice.bins_per_feature) * 2ul, as_type<long>(sums.y));
        }
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint active_bins = slice.features * p.bins;
  if (OutU64) {
    auto hist_u64 = reinterpret_cast<device ulong*>(hist);
    if (Features == 1u || p.bins == 256u) {
      for (uint b = tid; b < active_bins; b += threads) {
        uint lo = atomic_load_explicit(local + b, memory_order_relaxed);
        uint hi = atomic_load_explicit(local + length + b, memory_order_relaxed);
        ulong sum = as_type<ulong>(uint2(lo, hi));
        ulong off = slice.global_begin + (Features == 1u ? ulong(b) : ulong(b + (b >> 8)));
        if (slice.single) hist_u64[off] = sum;
        else if (sum) add64(hist + off * 2ul, as_type<long>(sum));
      }
    } else {
      for (uint idx = tid; idx < active_bins; idx += threads) {
        uint f = idx / p.bins;
        uint bin = idx - f * p.bins;
        uint lb = f * 256u + bin;
        uint lo = atomic_load_explicit(local + lb, memory_order_relaxed);
        uint hi = atomic_load_explicit(local + length + lb, memory_order_relaxed);
        ulong sum = as_type<ulong>(uint2(lo, hi));
        ulong off = slice.global_begin + ulong(f) * slice.bins_per_feature + bin;
        if (slice.single) hist_u64[off] = sum;
        else if (sum) add64(hist + off * 2ul, as_type<long>(sum));
      }
    }
  } else {
    if (Features == 1u || p.bins == 256u) {
      for (uint b = tid; b < active_bins; b += threads) {
        uint lo = atomic_load_explicit(local + b, memory_order_relaxed);
        uint hi = atomic_load_explicit(local + length + b, memory_order_relaxed);
        auto dst = hist + slice.global_begin + (Features == 1u ? ulong(b) : ulong(b + (b >> 8))) * 4ul;
        ulong sum = as_type<ulong>(uint2(lo, hi));
        histogram_publish_count(dst, sum, mask, shift, unit_hi, slice.single);
      }
    } else {
      for (uint idx = tid; idx < active_bins; idx += threads) {
        uint f = idx / p.bins;
        uint bin = idx - f * p.bins;
        uint lb = f * 256u + bin;
        uint lo = atomic_load_explicit(local + lb, memory_order_relaxed);
        uint hi = atomic_load_explicit(local + length + lb, memory_order_relaxed);
        auto dst = hist + slice.global_begin + (ulong(f) * slice.bins_per_feature + bin) * 4ul;
        ulong sum = as_type<ulong>(uint2(lo, hi));
        histogram_publish_count(dst, sum, mask, shift, unit_hi, slice.single);
      }
    }
  }
}

// Isolated low-bit spill path for counted histograms when clean shift fails
// (e.g. large_1m_d6 late rounds). Kept out-of-line so hot counted kernels stay lean.
template <uint Features, bool Masked, bool OrderedGrad = false>
inline void histogram_counted_unit_spill(device const ushort* bins, device const uint* row_ids,
                                         device const long2* gradients, device const float* rounded1,
                                         device atomic_uint* hist,
                                         constant HistParams& p, HistogramSlice slice,
                                         uint mask, uint unit_hi,
                                         uint tid, uint threads, threadgroup atomic_uint* local,
                                         bool runtime_ord = false) {
  constexpr uint length = 256u * Features;
  if (slice.single) {
    auto hist4 = reinterpret_cast<device uint4*>(hist) + slice.global_begin / 4ul;
    uint total_bins = slice.features * slice.bins_per_feature;
    for (uint i = tid; i < total_bins; i += threads) hist4[i] = uint4(0);
  }
  for (uint i = tid; i < length * 2u; i += threads)
    atomic_store_explicit(local + i, 0u, memory_order_relaxed);
  if (slice.single) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  else threadgroup_barrier(mem_flags::mem_threadgroup);

  uint chunk = p.tasks >> kHistogramPackedShift;
  uint group = slice.feature >> 2;
  uint byte_shift = Features == 1u ? 8u * (slice.feature & 3u) : 0u;
  ulong base = ulong(group / chunk) * p.rows * chunk + (group % chunk);
  auto words = reinterpret_cast<device const uint*>(bins) + base;
  ulong missing_base = Masked ? (packed_missing_plane(p.rows, p.cols, chunk) + ulong(group / chunk) * p.rows) : 0ul;
  uint mask_shift = Masked ? (4u * (group % chunk)) : 0u;
  auto ord_g = reinterpret_cast<device const float*>(gradients);
  ulong missing[4] = {};
  for (uint i = slice.begin + tid; i < slice.end; i += threads) {
    uint row = histogram_row(row_ids, p, i);
    uint2 pair;
    if (Features == 8u) pair = *reinterpret_cast<device const uint2*>(words + ulong(row) * chunk);
    else pair.x = words[ulong(row) * chunk];
    long g = OrderedGrad ? long(ord_g[i]) : (rounded1 ? long(rounded1[runtime_ord ? i : row]) : gradients[row].x);
    ulong gu = as_type<ulong>(g);
    uint low_spill = uint(gu) & mask;
    ulong value = (gu - ulong(low_spill)) | 1ul;
    if (Features == 1u) {
      uint code = (pair.x >> byte_shift) & 255u;
      uint lo = uint(value), hi = uint(value >> 32);
      uint old = atomic_fetch_add_explicit(local + code, lo, memory_order_relaxed);
      atomic_fetch_add_explicit(local + 256u + code, hi + uint(old + lo < old), memory_order_relaxed);
      if (low_spill) add64(hist + slice.global_begin + ulong(code) * 4u, long(low_spill));
      continue;
    }
    uint4 lo = uint4(uint(value)), hi = uint4(uint(value >> 32));
    uint4 valid(1u);
    if (Masked) {
      uint absent = uint(bins[missing_base + row]) >> mask_shift;
      valid -= (uint4(absent) >> uint4(0, 1, 2, 3)) & 1u;
      lo &= 0u - valid;
      hi &= 0u - valid;
    }
    uint4 idx[2], old[2];
    #pragma unroll
    for (uint k = 0; k < Features / 4u; ++k) {
      uint4 codes = uint4(as_type<uchar4>(pair[k]));
      if (Masked) codes = select(uint4(tid & 255u), codes, valid != 0u);
      idx[k] = codes + uint4(0u, 256u, 512u, 768u) + k * 1024u;
      #pragma unroll
      for (uint f = 0; f < 4u; ++f)
        old[k][f] = atomic_fetch_add_explicit(local + idx[k][f], lo[f], memory_order_relaxed);
    }
    #pragma unroll
    for (uint k = 0; k < Features / 4u; ++k) {
      #pragma unroll
      for (uint f = 0; f < 4u; ++f) {
        uint carry = uint(old[k][f] + lo[f] < old[k][f]);
        atomic_fetch_add_explicit(local + length + idx[k][f], hi[f] + carry, memory_order_relaxed);
        if (Masked && !valid[f]) missing[f] += value;
      }
    }
    if (low_spill) {
      #pragma unroll
      for (uint k = 0; k < Features / 4u; ++k) {
        uint w = pair[k];
        #pragma unroll
        for (uint f = 0; f < 4u; ++f, w >>= 8) {
          uint feat = k * 4u + f;
          if (feat >= slice.features) break;
          uint bin = (Masked && !valid[f]) ? 256u : (w & 255u);
          add64(hist + slice.global_begin + ulong(feat * 257u + bin) * 4u, long(low_spill));
        }
      }
    }
  }
  if (Masked) {
    uint lane = tid & 31u;
    for (uint f = 0; f < slice.features; f += 2u) {
      auto sums = histogram_missing_reduce(
          ulong2(missing[f], (f + 1u < slice.features) ? missing[f + 1u] : 0ul), lane);
      if (!lane) {
        auto dst = hist + slice.global_begin + (f * 257u + 256u) * 4u;
        histogram_publish_count(dst, sums.x, mask, 0u, unit_hi, false);
        if (f + 1u < slice.features)
          histogram_publish_count(dst + 257u * 4u, sums.y, mask, 0u, unit_hi, false);
      }
    }
  }
  if (slice.single) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  else threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint b = tid; b < slice.features * 256u; b += threads) {
    uint lo = atomic_load_explicit(local + b, memory_order_relaxed);
    uint hi = atomic_load_explicit(local + length + b, memory_order_relaxed);
    auto dst = hist + slice.global_begin + (b + (b >> 8)) * 4u;
    ulong sum = as_type<ulong>(uint2(lo, hi));
    if (slice.single) {
      uint count = uint(sum) & mask;
      ulong g = sum - ulong(count);
      auto dst4 = reinterpret_cast<device uint4*>(dst);
      uint4 prev = *dst4;
      ulong total_g = as_type<ulong>(prev.xy) + g;
      *dst4 = uint4(as_type<uint2>(total_g), 0u, count * unit_hi);
    } else {
      histogram_publish_count(dst, sum, mask, 0u, unit_hi, false);
    }
  }
}

// Ultra-compact cold fallback for backwards-compatible counted kernels when
// !unit_active, p.bins < 256, odd chunk for w8, uint(unit) != 0, or tile_rows > 65535.
// Processes one feature per pass inside <= 4 * p.bins (<= 1024 words) so VGPRs stay tiny.
template <bool Masked, bool OrderedGrad = false>
inline void histogram_tiled_counted_fallback(device const ushort* bins, device const uint* row_ids,
                                             device const long2* gradients, device const float* rounded1,
                                             long unit, bool unit_active,
                                             device atomic_uint* hist,
                                             constant HistParams& p, HistogramSlice slice,
                                             uint tid, uint threads, threadgroup atomic_uint* local,
                                             bool runtime_ord = false) {
  uint chunk = p.tasks >> kHistogramPackedShift;
  auto words = reinterpret_cast<device const uint*>(bins);
  auto ord_g = reinterpret_cast<device const float*>(gradients);
  uint missing_code = (!Masked && p.bins <= 255u) ? 255u : 256u;
  ulong plane = Masked ? packed_missing_plane(p.rows, p.cols, chunk) : 0ul;
  for (uint f = 0; f < slice.features; ++f) {
    uint feat = slice.feature + f;
    uint wg = feat >> 2;
    uint bshift = 8u * (feat & 3u);
    ulong wbase = ulong(wg / chunk) * p.rows * chunk + (wg % chunk);
    ulong mbase = Masked ? (plane + ulong(wg / chunk) * p.rows) : 0ul;
    uint mshift = Masked ? (4u * (wg % chunk) + (feat & 3u)) : 0u;
    ulong f_global = slice.global_begin + ulong(f) * slice.bins_per_feature * 4ul;
    if (f > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slice.single && tid == 0u)
      reinterpret_cast<device uint4*>(hist)[f_global / 4ul + p.bins] = uint4(0);
    for (uint i = tid; i < p.bins * 4u; i += threads)
      atomic_store_explicit(local + i, 0u, memory_order_relaxed);
    if (Masked && slice.single) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong2 miss(0);
    for (uint i = slice.begin + tid; i < slice.end; i += threads) {
      uint row = histogram_row(row_ids, p, i);
      uint code = (words[wbase + ulong(row) * chunk] >> bshift) & 255u;
      bool is_miss = Masked ? (((uint(bins[mbase + row]) >> mshift) & 1u) != 0u) : (code == missing_code);
      long2 val;
      if (OrderedGrad) {
        val = long2(long(ord_g[i]), unit);
      } else if (unit_active && (runtime_ord || rounded1)) {
        val = long2(long(rounded1[runtime_ord ? i : row]), unit);
      } else {
        val = gradients[row];
      }
      if (is_miss) {
        if (Masked) miss += as_type<ulong2>(val);
        else {
          add64(hist + f_global + ulong(p.bins) * 4ul, val.x);
          add64(hist + f_global + ulong(p.bins) * 4ul + 2ul, val.y);
        }
      } else {
        add64(local + code * 4u, val.x);
        add64(local + code * 4u + 2u, val.y);
      }
    }
    if (Masked) {
      uint lane = tid & 31u;
      ulong2 msum = histogram_missing_reduce(miss, lane);
      if (!lane && (msum.x != 0ul || msum.y != 0ul)) {
        add64(hist + f_global + ulong(p.bins) * 4ul, as_type<long>(msum.x));
        add64(hist + f_global + ulong(p.bins) * 4ul + 2ul, as_type<long>(msum.y));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < p.bins; b += threads) {
      long2 val(load64(local + b * 4u), load64(local + b * 4u + 2u));
      histogram_publish_bin(hist, f_global + ulong(b) * 4ul, val, slice.single);
    }
  }
}

// VGPR-isolated entry point for backwards-compatible counted packed unit kernels
// (w8_packed_unit, w4_packed_unit, w4_packed_mask_unit, w1_packed_unit).
// Removes all 4 bloated histogram_tiled_body copies & rounded2 from the hot kernel.
// Reads `unit` from GradCert::or_h_lo/hi so skip-16B-long2 and ordered_grad both work.
template <uint Features, bool Masked, bool OrderedGrad = false>
inline void histogram_tiled_counted_entry(device const ushort* bins, device const uint* row_ids,
                                          device const long2* gradients, device const float2* scales,
                                          device const HistTask* tasks, device atomic_uint* hist,
                                          constant HistParams& p, uint2 block, uint2 grid,
                                          uint tid, uint threads, threadgroup atomic_uint* local) {
  constexpr uint length = 256u * Features;
  bool runtime_ord = !OrderedGrad && ((p.tasks & kHistogramOrderedGradBit) != 0u);
  HistogramWork work = histogram_work(tasks, p, block.x, grid.x);
  HistogramSlice slice;
  slice.begin = work.begin;
  slice.end = work.end;
  slice.feature = work.feature;
  slice.features = min(min(p.padding0, Features), p.cols - work.feature);
  slice.bins_per_feature = p.bins + 1u;
  slice.length = slice.features * p.bins;
  uint slot = (p.tasks & kHistogramPairSlots) ? (work.node / 2u) : work.node;
  slice.global_begin = ((ulong(slot) * max(p.padding1, 1u) + block.y) * p.cols + work.feature) *
                       slice.bins_per_feature * 4ul;
  slice.single = work.single;

  GradCert c = reinterpret_cast<device const GradCert*>(scales + p.groups)[p.group + block.y];
  device const long2* grp_grads = (OrderedGrad || runtime_ord) ? gradients : (gradients + ulong(p.group + block.y) * p.rows);
  uint chunk = p.tasks >> kHistogramPackedShift;
  bool unit_active = !c.unit_mismatch;
  long unit = (unit_active && p.rows) ? as_type<long>((ulong(c.or_h_hi) << 32) | ulong(c.or_h_lo)) : 0;
  uint tile_rows = slice.end - slice.begin;
  auto rounded1 = (OrderedGrad || runtime_ord) ?
      reinterpret_cast<device const float*>(gradients) :
      (c.has_rounded_plane == 1u ?
          reinterpret_cast<device const float*>(gradients + ulong(p.rows) * p.groups) + ulong(p.group + block.y) * p.rows :
          nullptr);
  bool can_counted = unit_active && (p.tasks & kHistogramCertI32) &&
                     slice.features == Features && p.bins == 256u &&
                     (Features != 8u || !(chunk & 1u)) &&
                     uint(unit) == 0u && tile_rows > 0u && tile_rows <= 65535u;
  if (can_counted) {
    ulong or_g = (ulong(c.or_g_hi) << 32) | ulong(c.or_g_lo);
    ulong max_g = (ulong(c.max_g_hi) << 32) | ulong(c.max_g_lo);
    uint shift_g = or_g ? uint(63 - clz(or_g & (0ul - or_g))) : 0u;
    uint count_shift = 0u;
    uint count_mask = histogram_count_mask(tile_rows, shift_g, max_g, count_shift);
    uint unit_hi = c.or_h_hi;
    if (count_mask) {
      if (work.single && tid < slice.features)
        reinterpret_cast<device uint4*>(hist)[slice.global_begin / 4ul + tid * slice.bins_per_feature + p.bins] = uint4(0);
      for (uint i = tid; i < length * 2u; i += threads)
        atomic_store_explicit(local + i, 0u, memory_order_relaxed);
      if (Masked && work.single) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
      else threadgroup_barrier(mem_flags::mem_threadgroup);
      histogram_counted_unit_clean<Features, Masked, false, false, OrderedGrad>(
          bins, row_ids, grp_grads, rounded1, hist, p, slice,
          count_mask, count_shift, unit_hi, tid, threads, local, runtime_ord);
      return;
    }
    uint bits = 32u - clz(tile_rows);
    histogram_counted_unit_spill<Features, Masked, OrderedGrad>(
        bins, row_ids, grp_grads, rounded1, hist, p, slice,
        (1u << bits) - 1u, unit_hi, tid, threads, local, runtime_ord);
    return;
  }
  histogram_tiled_counted_fallback<Masked, OrderedGrad>(
      bins, row_ids, grp_grads, rounded1, unit, unit_active, hist, p, slice, tid, threads, local, runtime_ord);
}

// Pure zero-fallback, zero-spill minimal-VGPR entry point for Phase-3/4 split clean & u64 kernels.
// Reads `unit_hi` from GradCert::or_h_hi so skip-16B-long2 and ordered_grad both work.
template <uint Features, bool Masked, bool OutU64, bool DirectRoot = false, bool OrderedGrad = false>
inline void histogram_tiled_clean_entry(device const ushort* bins, device const uint* row_ids,
                                        device const long2* gradients, device const float2* scales,
                                        device const HistTask* tasks, device atomic_uint* hist,
                                        constant HistParams& p, uint2 block, uint2 grid,
                                        uint tid, uint threads, threadgroup atomic_uint* local) {
  constexpr uint length = 256u * Features;
  bool runtime_ord = !OrderedGrad && !DirectRoot && ((p.tasks & kHistogramOrderedGradBit) != 0u);
  HistogramWork work;
  if (DirectRoot) {
    uint fgroups = (p.cols + Features - 1u) / Features;
    uint tile, fgroup;
    if (p.tasks & kHistogramTileMajor) {
      tile = block.x / fgroups;
      fgroup = block.x - tile * fgroups;
    } else {
      uint tiles = (p.rows + p.padding0 - 1u) / p.padding0;
      fgroup = block.x / tiles;
      tile = block.x - fgroup * tiles;
    }
    uint begin = tile * p.padding0;
    work = HistogramWork{begin, begin + min(p.padding0, p.rows > begin ? (p.rows - begin) : 0u),
                         0u, fgroup * Features, tile, p.rows <= p.padding0, tile == 0u};
  } else {
    work = histogram_work(tasks, p, block.x, grid.x);
  }
  HistogramSlice slice;
  slice.begin = work.begin;
  slice.end = work.end;
  slice.feature = work.feature;
  slice.features = min(Features, p.cols - work.feature);
  slice.bins_per_feature = p.bins + 1u;
  slice.length = slice.features * p.bins;
  uint slot = (p.tasks & kHistogramPairSlots) ? (work.node / 2u) : work.node;
  ulong stride_units = ((ulong(slot) * max(p.padding1, 1u) + block.y) * p.cols + work.feature) *
                       slice.bins_per_feature;
  slice.global_begin = OutU64 ? stride_units : (stride_units * 4ul);
  slice.single = work.single;

  GradCert c = reinterpret_cast<device const GradCert*>(scales + p.groups)[p.group + block.y];
  device const long2* grp_grads = (OrderedGrad || runtime_ord) ? gradients : (gradients + ulong(p.group + block.y) * p.rows);
  auto rounded1 = (OrderedGrad || runtime_ord) ?
      reinterpret_cast<device const float*>(gradients) :
      (c.has_rounded_plane == 1u ?
          reinterpret_cast<device const float*>(gradients + ulong(p.rows) * p.groups) + ulong(p.group + block.y) * p.rows :
          nullptr);

  uint count_mask = 0u, count_shift = 0u, unit_hi = 0u;
  if (!OutU64) {
    uint tile_rows = slice.end - slice.begin;
    ulong or_g = (ulong(c.or_g_hi) << 32) | ulong(c.or_g_lo);
    ulong max_g = (ulong(c.max_g_hi) << 32) | ulong(c.max_g_lo);
    uint shift_g = or_g ? uint(63 - clz(or_g & (0ul - or_g))) : 0u;
    count_mask = tile_rows ? histogram_count_mask(tile_rows, shift_g, max_g, count_shift) : 1u;
    unit_hi = p.rows ? c.or_h_hi : 0u;
  }

  if (work.single && tid < slice.features) {
    if (OutU64)
      reinterpret_cast<device ulong*>(hist)[slice.global_begin + ulong(tid) * slice.bins_per_feature + p.bins] = 0ul;
    else
      reinterpret_cast<device uint4*>(hist)[slice.global_begin / 4ul + ulong(tid) * slice.bins_per_feature + p.bins] = uint4(0);
  }
  for (uint i = tid; i < length * 2u; i += threads)
    atomic_store_explicit(local + i, 0u, memory_order_relaxed);
  if (Masked && work.single) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  else threadgroup_barrier(mem_flags::mem_threadgroup);

  histogram_counted_unit_clean<Features, Masked, OutU64, DirectRoot, OrderedGrad>(
      bins, row_ids, grp_grads, rounded1, hist, p, slice,
      count_mask, count_shift, unit_hi, tid, threads, local, runtime_ord);
}

template <uint Features, bool Masked, bool BinaryH = false, bool Spill = false, bool OrderedGrad = false>
inline void histogram_counted_unit(device const ushort* bins, device const uint* row_ids,
                                   device const long2* gradients,
                                   device const float* rounded1, device const float2* rounded2,
                                   device atomic_uint* hist,
                                   constant HistParams& p, HistogramSlice slice,
                                   uint mask, uint shift, uint unit_hi,
                                   uint tid, uint threads, threadgroup atomic_uint* local) {
  constexpr uint length = 256u * Features;
  bool runtime_ord = !OrderedGrad && ((p.tasks & kHistogramOrderedGradBit) != 0u);
  uint chunk = p.tasks >> kHistogramPackedShift;
  uint group = slice.feature >> 2;
  uint byte_shift = Features == 1 ? 8u * (slice.feature & 3u) : 0u;
  ulong base = ulong(group / chunk) * p.rows * chunk + group % chunk;
  auto words = reinterpret_cast<device const uint*>(bins) + base;
  ulong missing_base = 0;
  uint mask_shift = Masked ? 4u * (group % chunk) : 0u;
  if (Masked) missing_base = packed_missing_plane(p.rows, p.cols, chunk) + ulong(group / chunk) * p.rows;
  ulong missing[4] = {};
  for (uint i = slice.begin + tid; i < slice.end; i += threads) {
    uint row = histogram_row(row_ids, p, i);
    uint2 pair;
    if (Features == 8) pair = *reinterpret_cast<device const uint2*>(words + ulong(row) * chunk);
    else pair.x = words[ulong(row) * chunk];
    ulong value;
    uint low_spill = 0u;
    if (BinaryH) {
      long2 gh = histogram_load_grad2_mode<OrderedGrad>(gradients, rounded2, row, i, runtime_ord);
      value = (as_type<ulong>(gh.x) << shift) | ulong(gh.y != 0);
    } else {
      // Identical to quantize_gradients: rint was applied before storing.
      long g = OrderedGrad ? long(reinterpret_cast<device const float*>(gradients)[i]) :
               (rounded1 ? long(rounded1[runtime_ord ? i : row]) : gradients[row].x);
      if (Spill) {
        // Exact modulo-2^64 split: gu = (gu - low_spill) + low_spill with shift == 0.
        // Low bits vanish on 99.9%+ of rows; rare residuals spill to global hist.
        ulong gu = as_type<ulong>(g);
        low_spill = uint(gu) & mask;
        value = (gu - ulong(low_spill)) | 1ul;
      } else {
        value = (as_type<ulong>(g) << shift) | 1ul;
      }
    }
    if (Features == 1) {
      uint code = (pair.x >> byte_shift) & 255u;
      uint lo = uint(value), hi = uint(value >> 32);
      uint old = atomic_fetch_add_explicit(local + code, lo, memory_order_relaxed);
      atomic_fetch_add_explicit(local + 256u + code, hi + uint(old + lo < old), memory_order_relaxed);
      if (Spill && low_spill)
        add64(hist + slice.global_begin + ulong(code) * 4u, long(low_spill));
      continue;
    }
    uint4 lo = uint4(uint(value)), hi = uint4(uint(value >> 32));
    uint4 valid(1u);
    if (Masked) {
      uint absent = uint(bins[missing_base + row]) >> mask_shift;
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
    if (Spill && low_spill) {
      #pragma unroll
      for (uint k = 0; k < Features / 4; ++k) {
        uint w = pair[k];
        #pragma unroll
        for (uint f = 0; f < 4; ++f, w >>= 8) {
          uint feat = k * 4u + f;
          uint bin = (Masked && !valid[f]) ? 256u : (w & 255u);
          add64(hist + slice.global_begin + ulong(feat * 257u + bin) * 4u, long(low_spill));
        }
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
  if (Spill && slice.single)
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  else
    threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint b = tid; b < length; b += threads) {
    uint lo = atomic_load_explicit(local + b, memory_order_relaxed);
    uint hi = atomic_load_explicit(local + length + b, memory_order_relaxed);
    auto dst = hist + slice.global_begin + (b + (b >> 8)) * 4u;
    ulong sum = as_type<ulong>(uint2(lo, hi));
    if (Spill && slice.single) {
      uint count = uint(sum) & mask;
      ulong g = sum - ulong(count);
      auto dst4 = reinterpret_cast<device uint4*>(dst);
      uint4 prev = *dst4;
      ulong total_g = as_type<ulong>(prev.xy) + g;
      *dst4 = uint4(as_type<uint2>(total_g), 0u, count * unit_hi);
    } else {
      histogram_publish_count(dst, sum, mask, shift, unit_hi, slice.single);
    }
  }
}

// One threadgroup builds up to MaxFeatures features of one row range, like
// histogram_grouped(_missing/_present). A single-owner task is the only task
// of its (node, feature group) slice, whose fill was skipped. Its missing bin
// is cleared before the device barrier that precedes any missing-bin atomic,
// so missing sums still add into zero. Unit kernels select count-based
// Hessians only when the tree's check found no mismatch.
template <uint Packed, bool Missing, bool Present, bool Unit, uint LocalWords, uint MaxFeatures,
          bool FirstBin, bool SkipFirstBin = false, bool OrderedGrad = false>
inline void histogram_tiled(device const ushort* bins, device const uint* row_ids,
                            device const long2* gradients, device const float2* scales,
                            device const HistTask* tasks,
                            device atomic_uint* hist, device const uint* unit_mismatch,
                            constant HistParams& p, uint2 block, uint2 grid, uint tid, uint threads,
                            threadgroup atomic_uint* local) {
  bool runtime_ord = !OrderedGrad && ((p.tasks & kHistogramOrderedGradBit) != 0u);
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
  device const float* rounded1 = nullptr;
  device const float2* rounded2 = nullptr;
  if (OrderedGrad || runtime_ord) {
    if (Unit) rounded1 = reinterpret_cast<device const float*>(gradients);
    else rounded2 = reinterpret_cast<device const float2*>(gradients);
  } else {
    rounded1 = c.has_rounded_plane == 1u ?
        reinterpret_cast<device const float*>(gradients + ulong(p.rows) * p.groups) + ulong(p.group + block.y) * p.rows :
        nullptr;
    rounded2 = c.has_rounded_plane == 2u ?
        reinterpret_cast<device const float2*>(gradients + ulong(p.rows) * p.groups) + ulong(p.group + block.y) * p.rows :
        nullptr;
  }
  long2 node_total = long2(0);
  if (SkipFirstBin && work.first_tile) {
    if (p.tasks & kHistogramRootDepth)
      node_total = long2(as_type<long>((ulong(c.root_g_hi) << 32) | ulong(c.root_g_lo)),
                         as_type<long>((ulong(c.root_h_hi) << 32) | ulong(c.root_h_lo)));
    else
      node_total = reinterpret_cast<device const long2*>(unit_mismatch)[work.node];
  }
  bool unit_active = Unit && !c.unit_mismatch;
  uint abs_mode = !Unit ? (c.abs_mismatch == 0u ? 1u : (c.abs_mismatch == 1u ? 2u : 0u)) : 0u;
  long unit = (unit_active && p.rows) ? as_type<long>((ulong(c.or_h_hi) << 32) | ulong(c.or_h_lo)) : 0;
  uint shift_g = 0, shift_h = 0;
  bool cert_i32 = false;
  constexpr bool counted = Unit && !Present && !FirstBin &&
      ((Packed == 1 && !Missing && (MaxFeatures == 1 || MaxFeatures == 4 || MaxFeatures == 8)) ||
       (Packed == 2 && Missing && MaxFeatures == 4));
  constexpr bool binary_h_eligible = !Unit && !Present && !FirstBin && !SkipFirstBin &&
      Packed == 1 && !Missing && MaxFeatures == 4;
  uint count_shift = 0, count_mask = 0;
  bool count_spill = false;
  uint binary_h_unit_hi = 0;
  bool binary_h_active = false;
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
          (MaxFeatures != 8 || !((p.tasks >> kHistogramPackedShift) & 1u)) && uint(unit) == 0u) {
        uint tile_rows = slice.end - slice.begin;
        count_mask = histogram_count_mask(tile_rows, shift_g, max_g, count_shift);
        if (!count_mask && tile_rows > 0u && tile_rows <= 65535u) {
          uint bits = 32u - clz(tile_rows);
          count_mask = (1u << bits) - 1u;
          count_shift = 0u;
          count_spill = true;
        }
      }
    } else {
      ulong or_h = (ulong(c.or_h_hi) << 32) | ulong(c.or_h_lo);
      ulong max_h = (ulong(c.max_h_hi) << 32) | ulong(c.max_h_lo);
      shift_h = or_h ? uint(63 - clz(or_h & (0ul - or_h))) : 0u;
      ulong smax_h = max_h >> shift_h;
      bool fit_h = smax_h <= 0x7ffffffful && smax_h * rows_in_task <= 0x7ffffffful;
      cert_i32 = fit_g && fit_h;
      if (binary_h_eligible && !cert_i32 && slice.features == 4u && p.bins == 256u &&
          or_h == max_h && max_h != 0ul && (max_h >> 63) == 0ul &&
          (max_h & (max_h - 1ul)) == 0ul && uint(max_h) == 0u) {
        count_mask = histogram_count_mask(slice.end - slice.begin, shift_g, max_g, count_shift);
        if (count_mask) {
          binary_h_active = true;
          binary_h_unit_hi = uint(max_h >> 32);
        }
      }
    }
  }
  if (counted && count_mask) {
    if (work.single) {
      if (count_spill) {
        auto hist4 = reinterpret_cast<device uint4*>(hist) + slice.global_begin / 4ul;
        uint total_bins = slice.features * slice.bins_per_feature;
        for (uint i = tid; i < total_bins; i += threads) hist4[i] = uint4(0);
      } else if (tid < slice.features) {
        reinterpret_cast<device uint4*>(hist)[slice.global_begin / 4 + tid * slice.bins_per_feature + p.bins] = uint4(0);
      }
    }
    for (uint i = tid; i < slice.length * 2u; i += threads)
      atomic_store_explicit(local + i, 0, memory_order_relaxed);
    if ((Missing || count_spill) && work.single)
      threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
    auto grp_grads = (OrderedGrad || runtime_ord) ? gradients : (gradients + ulong(p.group + block.y) * p.rows);
    uint unit_hi = c.or_h_hi;
    if (count_spill)
      histogram_counted_unit<MaxFeatures, Packed == 2, false, true, OrderedGrad>(
          bins, row_ids, grp_grads, rounded1, nullptr, hist, p, slice,
          count_mask, 0u, unit_hi, tid, threads, local);
    else
      histogram_counted_unit<MaxFeatures, Packed == 2, false, false, OrderedGrad>(
          bins, row_ids, grp_grads, rounded1, nullptr, hist, p, slice,
          count_mask, count_shift, unit_hi, tid, threads, local);
    return;
  }
  uint words_per_bin = (cert_i32 || binary_h_active) ? 2u : (unit_active ? 3u : 4u);
  constexpr uint SubMax = MaxFeatures == 8 ? 4u : (MaxFeatures == 4 ? 2u : MaxFeatures);
  constexpr bool subpass_only_uncert = (MaxFeatures == 8 || MaxFeatures == 4) &&
                                       (LocalWords < MaxFeatures * 256u * 3u);
  if ((MaxFeatures == 8 || MaxFeatures == 4) &&
      ((subpass_only_uncert && !cert_i32 && !binary_h_active) ||
       (slice.features > SubMax && slice.length * words_per_bin > LocalWords))) {
    uint total_features = slice.features;
    for (uint sub = 0; sub < 2; ++sub) {
      uint sub_offset = sub * SubMax;
      if (sub_offset >= total_features) break;
      HistogramSlice sub_slice = slice;
      sub_slice.feature = slice.feature + sub_offset;
      sub_slice.features = min(SubMax, total_features - sub_offset);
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
        histogram_tiled_body<Packed, Missing, Present, true, false, SubMax, FirstBin, 0, OrderedGrad>(
            bins, row_ids, gradients, rounded1, rounded2, hist, p, sub_slice, unit, 0, 0, block, tid, threads, local);
      } else {
        histogram_tiled_body<Packed, Missing, Present, false, false, SubMax, FirstBin, 0, OrderedGrad>(
            bins, row_ids, gradients, rounded1, rounded2, hist, p, sub_slice, 0, 0, 0, block, tid, threads, local);
      }
    }
    return;
  }
  if (work.single && tid < slice.features)
    reinterpret_cast<device uint4*>(hist)[slice.global_begin / 4 + tid * slice.bins_per_feature + p.bins] = uint4(0);
  for (uint i = tid; i < slice.length * words_per_bin && i < LocalWords; i += threads)
    atomic_store_explicit(local + i, 0u, memory_order_relaxed);
  // Only missing-value variants may update the missing bin again.
  if ((Missing || Present) && work.single) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  else threadgroup_barrier(mem_flags::mem_threadgroup);
  if (binary_h_eligible && binary_h_active) {
    auto grp_grads = (OrderedGrad || runtime_ord) ? gradients : (gradients + ulong(p.group + block.y) * p.rows);
    histogram_counted_unit<4, false, true, false, OrderedGrad>(
        bins, row_ids, grp_grads, nullptr, rounded2, hist, p, slice,
        count_mask, count_shift, binary_h_unit_hi, tid, threads, local);
    return;
  }
  if (SkipFirstBin) {
    auto words = reinterpret_cast<device const uint*>(bins);
    if (cert_i32)
      histogram_packed_nonzero<true, 0>(words, row_ids, gradients, rounded1, rounded2, hist, p, slice, node_total,
                                        work.first_tile, shift_g, shift_h, tid, threads, local);
    else if (abs_mode == 1u)
      histogram_packed_nonzero<false, 1>(words, row_ids, gradients, rounded1, rounded2, hist, p, slice, node_total,
                                         work.first_tile, 0, 0, tid, threads, local);
    else if (abs_mode == 2u)
      histogram_packed_nonzero<false, 2>(words, row_ids, gradients, rounded1, rounded2, hist, p, slice, node_total,
                                         work.first_tile, 0, 0, tid, threads, local);
    else
      histogram_packed_nonzero<false, 0>(words, row_ids, gradients, rounded1, rounded2, hist, p, slice, node_total,
                                         work.first_tile, 0, 0, tid, threads, local);
    return;
  }
  if (unit_active) {
    if (cert_i32)
      histogram_tiled_body<Packed, Missing, Present, true, true, MaxFeatures, FirstBin, 0, OrderedGrad>(
          bins, row_ids, gradients, rounded1, rounded2, hist, p, slice, unit, shift_g, 0, block, tid, threads, local);
    else if (!subpass_only_uncert)
      histogram_tiled_body<Packed, Missing, Present, true, false, MaxFeatures, FirstBin, 0, OrderedGrad>(
          bins, row_ids, gradients, rounded1, rounded2, hist, p, slice, unit, 0, 0, block, tid, threads, local);
  } else {
    if (cert_i32)
      histogram_tiled_body<Packed, Missing, Present, false, true, MaxFeatures, FirstBin, 0, OrderedGrad>(
          bins, row_ids, gradients, rounded1, rounded2, hist, p, slice, 0, shift_g, shift_h, block, tid, threads, local);
    else if (!subpass_only_uncert) {
      if (!Unit && abs_mode == 1u)
        histogram_tiled_body<Packed, Missing, Present, false, false, MaxFeatures, FirstBin, 1, OrderedGrad>(
            bins, row_ids, gradients, rounded1, rounded2, hist, p, slice, 0, 0, 0, block, tid, threads, local);
      else if (!Unit && abs_mode == 2u)
        histogram_tiled_body<Packed, Missing, Present, false, false, MaxFeatures, FirstBin, 2, OrderedGrad>(
            bins, row_ids, gradients, rounded1, rounded2, hist, p, slice, 0, 0, 0, block, tid, threads, local);
      else
        histogram_tiled_body<Packed, Missing, Present, false, false, MaxFeatures, FirstBin, 0, OrderedGrad>(
            bins, row_ids, gradients, rounded1, rounded2, hist, p, slice, 0, 0, 0, block, tid, threads, local);
    }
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

// Packed single-feature kernels only run for bins <= 256 (4 KiB); unpacked w1
// supports up to 512 bins without storing the missing bin in local (8.0 KiB).
#define HISTOGRAM_TILED_W1_SOURCES(name, missing, present) \
  HISTOGRAM_TILED_KERNEL(name, 0, missing, present, false, 4 * 512, 1) \
  HISTOGRAM_TILED_KERNEL(name##_packed, 1, missing, present, false, 4 * 256, 1) \
  HISTOGRAM_TILED_KERNEL(name##_unit, 0, missing, present, true, 4 * 512, 1) \
  HISTOGRAM_TILED_KERNEL(name##_packed_unit, 1, missing, present, true, 4 * 256, 1)
#define HISTOGRAM_TILED_W1_MASK_SOURCES(name, present) \
  HISTOGRAM_TILED_W1_SOURCES(name, true, present) \
  HISTOGRAM_TILED_KERNEL(name##_packed_mask, 2, true, present, false, 4 * 256, 1) \
  HISTOGRAM_TILED_KERNEL(name##_packed_mask_unit, 2, true, present, true, 4 * 256, 1)

HISTOGRAM_TILED_SOURCES(histogram_tiled_dense_c1, false, false, 4 * 256, 1)
HISTOGRAM_TILED_SOURCES(histogram_tiled_dense_c2, false, false, 4 * 512, 2)
HISTOGRAM_TILED_KERNEL(histogram_tiled_dense_w1, 0, false, false, false, 4 * 512, 1)
HISTOGRAM_TILED_KERNEL(histogram_tiled_dense_w1_packed, 1, false, false, false, 4 * 256, 1)
HISTOGRAM_TILED_KERNEL(histogram_tiled_dense_w1_unit, 0, false, false, true, 4 * 512, 1)
kernel void histogram_tiled_dense_w1_packed_unit(HISTOGRAM_TILED_ARGUMENTS,
                                                 uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 256];
  histogram_tiled_counted_entry<1, false>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
HISTOGRAM_TILED_KERNEL_BODY(histogram_tiled_dense_w1_packed_unit_z, 1, false, false, true, 4 * 256, 1, true)
HISTOGRAM_TILED_KERNEL(histogram_tiled_dense_w4, 0, false, false, false, 4 * 1024, 4)
HISTOGRAM_TILED_KERNEL(histogram_tiled_dense_w4_packed, 1, false, false, false, 4 * 1024, 4)
HISTOGRAM_TILED_KERNEL(histogram_tiled_dense_w4_unit, 0, false, false, true, 4 * 1024, 4)
// Counted w4_packed_unit fits in 8 KiB (4 TGs/core on 32 KiB SRAM) with isolated cold fallback.
kernel void histogram_tiled_dense_w4_packed_unit(HISTOGRAM_TILED_ARGUMENTS,
                                                 uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[2 * 1024];
  histogram_tiled_counted_entry<4, false>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
HISTOGRAM_TILED_KERNEL_BODY(histogram_tiled_dense_w4_packed_unit_z, 1, false, false, true, 4 * 1024, 4, true)
HISTOGRAM_TILED_KERNEL(histogram_tiled_dense_w8, 0, false, false, false, 4 * 1024, 8)
HISTOGRAM_TILED_KERNEL(histogram_tiled_dense_w8_packed, 1, false, false, false, 4 * 1024, 8)
// Counted/i32 w8_unit fits in 16 KiB (2 TGs/core vs 1 TG/core at 24 KiB);
// w8_packed_unit routes through VGPR-isolated counted entry point (fixes R3).
HISTOGRAM_TILED_KERNEL_BODY(histogram_tiled_dense_w8_unit, 0, false, false, true, 4 * 1024, 8, false)
HISTOGRAM_TILED_KERNEL_BODY(histogram_tiled_dense_w8_unit_z, 0, false, false, true, 6 * 1024, 8, true)
kernel void histogram_tiled_dense_w8_packed_unit(HISTOGRAM_TILED_ARGUMENTS,
                                                 uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  histogram_tiled_counted_entry<8, false>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
HISTOGRAM_TILED_KERNEL_BODY(histogram_tiled_dense_w8_packed_unit_z, 1, false, false, true, 6 * 1024, 8, true)
HISTOGRAM_TILED_KERNEL(histogram_tiled_dense_w8_unit_small, 0, false, false, true, 4 * 1024, 8)
HISTOGRAM_TILED_KERNEL(histogram_tiled_dense_w8_packed_unit_small, 1, false, false, true, 4 * 1024, 8)
HISTOGRAM_TILED_MASK_SOURCES(histogram_tiled_missing_c1, false, 4 * 256, 1)
HISTOGRAM_TILED_MASK_SOURCES(histogram_tiled_missing_c2, false, 4 * 512, 2)
HISTOGRAM_TILED_W1_MASK_SOURCES(histogram_tiled_missing_w1, false)
HISTOGRAM_TILED_SOURCES(histogram_tiled_missing_w4, true, false, 4 * 1024, 4)
HISTOGRAM_TILED_KERNEL(histogram_tiled_missing_w4_packed_mask, 2, true, false, false, 4 * 1024, 4)
// Counted w4_packed_mask_unit fits in 8 KiB (4 TGs/core on 32 KiB SRAM) with isolated cold fallback.
kernel void histogram_tiled_missing_w4_packed_mask_unit(HISTOGRAM_TILED_ARGUMENTS,
                                                        uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[2 * 1024];
  histogram_tiled_counted_entry<4, true>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
HISTOGRAM_TILED_KERNEL_BODY(histogram_tiled_missing_w4_packed_mask_unit_z, 2, true, false, true, 4 * 1024, 4, true)
HISTOGRAM_TILED_MASK_SOURCES(histogram_tiled_missing_w8, false, 4 * 1024, 8)
HISTOGRAM_TILED_W1_MASK_SOURCES(histogram_tiled_present_w1, true)
HISTOGRAM_TILED_MASK_SOURCES(histogram_tiled_present_w4, true, 4 * 1024, 4)
HISTOGRAM_TILED_MASK_SOURCES(histogram_tiled_present_w8, true, 4 * 1024, 8)

// Phase-3 VGPR-split minimal clean counted_unit kernels (ZERO Spill, ZERO fallback, ZERO rounded2).
// Precondition: unit_mismatch == 0, p.bins == 256, (Features != 8 || !(chunk & 1)), uint(unit) == 0,
// histogram_count_mask(rows_per_tile, tz_g, max_g, shift) != 0. Same 8-buffer ABI as histogram_tiled_*.
kernel void histogram_tiled_dense_w8_packed_unit_clean(HISTOGRAM_TILED_ARGUMENTS,
                                                       uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  histogram_tiled_clean_entry<8, false, false, false>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_dense_w4_packed_unit_clean(HISTOGRAM_TILED_ARGUMENTS,
                                                       uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[2 * 1024];
  histogram_tiled_clean_entry<4, false, false, false>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_missing_w4_packed_mask_unit_clean(HISTOGRAM_TILED_ARGUMENTS,
                                                              uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[2 * 1024];
  histogram_tiled_clean_entry<4, true, false, false>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_dense_w1_packed_unit_clean(HISTOGRAM_TILED_ARGUMENTS,
                                                       uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[2 * 256];
  histogram_tiled_clean_entry<1, false, false, false>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
// Dedicated Spill=true twin for large_1m_d6 late rounds when host splits clean vs spill.
template <bool OrderedGrad>
inline void histogram_tiled_dense_w8_spill_body(HISTOGRAM_TILED_ARGUMENTS, uint threads,
                                                threadgroup atomic_uint* local) {
  bool runtime_ord = !OrderedGrad && ((p.tasks & kHistogramOrderedGradBit) != 0u);
  HistogramWork work = histogram_work(tasks, p, block.x, grid.x);
  HistogramSlice slice{work.begin, work.end, work.feature, min(8u, p.cols - work.feature),
                       (p.bins + 1u) * min(8u, p.cols - work.feature), p.bins + 1u, 0ul, work.single};
  slice.length = slice.features * p.bins;
  uint slot = (p.tasks & kHistogramPairSlots) ? (work.node / 2u) : work.node;
  slice.global_begin = ((ulong(slot) * max(p.padding1, 1u) + block.y) * p.cols + work.feature) *
                       slice.bins_per_feature * 4ul;
  GradCert c = reinterpret_cast<device const GradCert*>(scales + p.groups)[p.group + block.y];
  device const long2* grp_grads = (OrderedGrad || runtime_ord) ? gradients : (gradients + ulong(p.group + block.y) * p.rows);
  auto rounded1 = (OrderedGrad || runtime_ord) ?
      reinterpret_cast<device const float*>(gradients) :
      (c.has_rounded_plane == 1u ?
          reinterpret_cast<device const float*>(gradients + ulong(p.rows) * p.groups) + ulong(p.group + block.y) * p.rows :
          nullptr);
  uint tile_rows = slice.end - slice.begin;
  uint bits = tile_rows ? (32u - clz(tile_rows)) : 1u;
  uint unit_hi = p.rows ? c.or_h_hi : 0u;
  histogram_counted_unit_spill<8, false, OrderedGrad>(bins, row_ids, grp_grads, rounded1, hist, p, slice,
                                                      (1u << bits) - 1u, unit_hi, tid, threads, local, runtime_ord);
}

kernel void histogram_tiled_dense_w8_packed_unit_spill(HISTOGRAM_TILED_ARGUMENTS,
                                                       uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  histogram_tiled_dense_w8_spill_body<false>(bins, row_ids, gradients, scales, tasks, hist, unit_mismatch, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_dense_w8_packed_unit_spill_ord(HISTOGRAM_TILED_ARGUMENTS,
                                                           uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  histogram_tiled_dense_w8_spill_body<true>(bins, row_ids, gradients, scales, tasks, hist, unit_mismatch, p, block, grid, tid, threads.x, local);
}

// Phase-4 Dedicated Zero-Branch Sequential ordered_grad Entry Points (-9% to -17.3% hardware proven!).
// Contract: buffer(2) (`gradients`) points directly to sequential float[rows] (unit-H) or
// float2[rows] (general binary/multi/subsample) compacted during partition, indexed by `pos`.
kernel void histogram_tiled_dense_w8_packed_unit_ord(HISTOGRAM_TILED_ARGUMENTS,
                                                     uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  histogram_tiled_counted_entry<8, false, true>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_dense_w4_packed_unit_ord(HISTOGRAM_TILED_ARGUMENTS,
                                                     uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[2 * 1024];
  histogram_tiled_counted_entry<4, false, true>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_missing_w4_packed_mask_unit_ord(HISTOGRAM_TILED_ARGUMENTS,
                                                            uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[2 * 1024];
  histogram_tiled_counted_entry<4, true, true>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_dense_w1_packed_unit_ord(HISTOGRAM_TILED_ARGUMENTS,
                                                     uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 256];
  histogram_tiled_counted_entry<1, false, true>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_dense_w8_packed_unit_clean_ord(HISTOGRAM_TILED_ARGUMENTS,
                                                           uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  histogram_tiled_clean_entry<8, false, false, false, true>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_dense_w4_packed_unit_clean_ord(HISTOGRAM_TILED_ARGUMENTS,
                                                           uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[2 * 1024];
  histogram_tiled_clean_entry<4, false, false, false, true>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_missing_w4_packed_mask_unit_clean_ord(HISTOGRAM_TILED_ARGUMENTS,
                                                                  uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[2 * 1024];
  histogram_tiled_clean_entry<4, true, false, false, true>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_dense_w1_packed_unit_clean_ord(HISTOGRAM_TILED_ARGUMENTS,
                                                           uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[2 * 256];
  histogram_tiled_clean_entry<1, false, false, false, true>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_dense_w4_packed_ord(HISTOGRAM_TILED_ARGUMENTS,
                                                uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  histogram_tiled<1, false, false, false, 4 * 1024, 4, false, false, true>(
      bins, row_ids, gradients, scales, tasks, hist, unit_mismatch, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_missing_w4_packed_mask_ord(HISTOGRAM_TILED_ARGUMENTS,
                                                       uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  histogram_tiled<2, true, false, false, 4 * 1024, 4, false, false, true>(
      bins, row_ids, gradients, scales, tasks, hist, unit_mismatch, p, block, grid, tid, threads.x, local);
}

// Phase-3/4 8-byte packed ulong output kernels (ZERO unpack, *dst_u64 = sum, 2x less DRAM write).
// Precondition: shift == 0, spill == 0 (GradCert::zeros >= bits(node_rows)), unit_mismatch == 0,
// p.bins <= 256, (Features != 8 || !(chunk & 1)).
// Output layout: device ulong* hist (buffer(5) for tiled, buffer(3) for root),
//   offset = ((slot * max(p.padding1, 1) + block.y) * p.cols + feature) * (p.bins + 1) + bin,
//   word   = as_type<ulong>(sum_qg) | ulong(bin_count).
kernel void histogram_tiled_dense_w8_packed_unit_u64(HISTOGRAM_TILED_ARGUMENTS,
                                                     uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  histogram_tiled_clean_entry<8, false, true, false>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_dense_w4_packed_unit_u64(HISTOGRAM_TILED_ARGUMENTS,
                                                     uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[2 * 1024];
  histogram_tiled_clean_entry<4, false, true, false>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_missing_w4_packed_mask_unit_u64(HISTOGRAM_TILED_ARGUMENTS,
                                                            uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[2 * 1024];
  histogram_tiled_clean_entry<4, true, true, false>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_dense_w1_packed_unit_u64(HISTOGRAM_TILED_ARGUMENTS,
                                                     uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[2 * 256];
  histogram_tiled_clean_entry<1, false, true, false>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_dense_w8_packed_unit_u64_ord(HISTOGRAM_TILED_ARGUMENTS,
                                                         uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  histogram_tiled_clean_entry<8, false, true, false, true>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_dense_w4_packed_unit_u64_ord(HISTOGRAM_TILED_ARGUMENTS,
                                                         uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[2 * 1024];
  histogram_tiled_clean_entry<4, false, true, false, true>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_missing_w4_packed_mask_unit_u64_ord(HISTOGRAM_TILED_ARGUMENTS,
                                                                uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[2 * 1024];
  histogram_tiled_clean_entry<4, true, true, false, true>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_dense_w1_packed_unit_u64_ord(HISTOGRAM_TILED_ARGUMENTS,
                                                         uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[2 * 256];
  histogram_tiled_clean_entry<1, false, true, false, true>(bins, row_ids, gradients, scales, tasks, hist, p, block, grid, tid, threads.x, local);
}

#define HISTOGRAM_ROOT_U64_ARGUMENTS \
    device const ushort* bins [[buffer(0)]], device const long2* gradients [[buffer(1)]], \
    device const float2* scales [[buffer(2)]], device atomic_uint* hist [[buffer(3)]], \
    constant HistParams& p [[buffer(4)]], \
    uint2 block [[threadgroup_position_in_grid]], uint2 grid [[threadgroups_per_grid]], \
    uint tid [[thread_index_in_threadgroup]], uint2 threads [[threads_per_threadgroup]]

kernel void histogram_root_dense_w8_packed_unit_u64(HISTOGRAM_ROOT_U64_ARGUMENTS) {
  threadgroup atomic_uint local[4 * 1024];
  histogram_tiled_clean_entry<8, false, true, true>(bins, nullptr, gradients, scales, nullptr, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_root_dense_w4_packed_unit_u64(HISTOGRAM_ROOT_U64_ARGUMENTS) {
  threadgroup atomic_uint local[2 * 1024];
  histogram_tiled_clean_entry<4, false, true, true>(bins, nullptr, gradients, scales, nullptr, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_root_missing_w4_packed_mask_unit_u64(HISTOGRAM_ROOT_U64_ARGUMENTS) {
  threadgroup atomic_uint local[2 * 1024];
  histogram_tiled_clean_entry<4, true, true, true>(bins, nullptr, gradients, scales, nullptr, hist, p, block, grid, tid, threads.x, local);
}
kernel void histogram_root_dense_w1_packed_unit_u64(HISTOGRAM_ROOT_U64_ARGUMENTS) {
  threadgroup atomic_uint local[2 * 256];
  histogram_tiled_clean_entry<1, false, true, true>(bins, nullptr, gradients, scales, nullptr, hist, p, block, grid, tid, threads.x, local);
}
#undef HISTOGRAM_ROOT_U64_ARGUMENTS

template <bool OrderedGrad = false>
__attribute__((noinline))
static void histogram_tiled_dense_w4_packed_fallback(
    device const ushort* bins, device const uint* row_ids,
    device const long2* gradients, device const float2* scales,
    device const HistTask* tasks, device atomic_uint* hist,
    device const uint* unit_mismatch, constant HistParams& p,
    uint2 block, uint2 grid, uint tid, uint threads,
    threadgroup atomic_uint* local) {
  histogram_tiled<1, false, false, false, 4 * 1024, 4, false, false, OrderedGrad>(
      bins, row_ids, gradients, scales, tasks, hist, unit_mismatch, p, block, grid, tid, threads, local);
}

// Dedicated VGPR-clean two's-complement conditional-carry skip kernels for binary & multi
// (zero bloat from other AbsMode/CertI32/BinaryH paths).
// Async-sound: falls back via noinline if GradCert fails i32hi bounds or cert_i32/binary_h applies.
template <bool OrderedGrad>
inline void histogram_tiled_dense_w4_i32hi_body(HISTOGRAM_TILED_ARGUMENTS, uint threads,
                                                threadgroup atomic_uint* local) {
  bool runtime_ord = !OrderedGrad && ((p.tasks & kHistogramOrderedGradBit) != 0u);
  HistogramWork work = histogram_work(tasks, p, block.x, grid.x);
  uint features = min(4u, p.cols - work.feature);
  GradCert c = reinterpret_cast<device const GradCert*>(scales + p.groups)[p.group + block.y];
  ulong or_g = (ulong(c.or_g_hi) << 32) | ulong(c.or_g_lo);
  ulong max_g = (ulong(c.max_g_hi) << 32) | ulong(c.max_g_lo);
  ulong or_h = (ulong(c.or_h_hi) << 32) | ulong(c.or_h_lo);
  ulong max_h = (ulong(c.max_h_hi) << 32) | ulong(c.max_h_lo);
  uint shift_g = or_g ? uint(63 - clz(or_g & (0ul - or_g))) : 0u;
  uint shift_h = or_h ? uint(63 - clz(or_h & (0ul - or_h))) : 0u;
  ulong smax_g = max_g >> shift_g;
  ulong smax_h = max_h >> shift_h;
  ulong rows_in_task = ulong(work.end - work.begin);
  bool cert_i32 = (p.tasks & kHistogramCertI32) != 0u &&
                  smax_g <= 0x7ffffffful && smax_g * rows_in_task <= 0x7ffffffful &&
                  smax_h <= 0x7ffffffful && smax_h * rows_in_task <= 0x7ffffffful;
  bool h_signed = (c.or_h_hi & 0x80000000u) != 0u;
  bool binary_h = (p.tasks & kHistogramCertI32) != 0u && !cert_i32 &&
                  or_h == max_h && max_h != 0ul && (max_h >> 63) == 0ul &&
                  (max_h & (max_h - 1ul)) == 0ul && uint(max_h) == 0u;
  bool use_i32hi = !cert_i32 && !binary_h && features == 4u && p.bins == 256u &&
                   c.abs_mismatch > 1u && smax_g <= 0x7ffffffful &&
                   smax_h <= (h_signed ? 0x7ffffffful : 0xfffffffful);
  if (!use_i32hi) {
    histogram_tiled_dense_w4_packed_fallback<OrderedGrad>(
        bins, row_ids, gradients, scales, tasks, hist, unit_mismatch, p, block, grid, tid, threads, local);
    return;
  }
  uint slot = (p.tasks & kHistogramPairSlots) ? (work.node / 2u) : work.node;
  ulong global_begin = ((ulong(slot) * max(p.padding1, 1u) + block.y) * p.cols + work.feature) * 257ul * 4ul;
  uint h_bias = h_signed ? 0x80000000u : 0u;
  if (work.single && tid < 4u)
    reinterpret_cast<device uint4*>(hist)[global_begin / 4ul + tid * 257u + 256u] = uint4(0);
  for (uint i = tid; i < 4096u; i += threads) {
    uint init = i < 1024u ? 0x80000000u : (i < 2048u ? h_bias : 0u);
    atomic_store_explicit(local + i, init, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint chunk = p.tasks >> kHistogramPackedShift;
  uint wg = work.feature >> 2;
  auto words = reinterpret_cast<device const uint*>(bins) + (ulong(wg / chunk) * p.rows * chunk + (wg % chunk));
  device const long2* grp_grads = (OrderedGrad || runtime_ord) ? gradients : (gradients + ulong(p.group + block.y) * p.rows);
  auto rounded2 = (OrderedGrad || runtime_ord) ?
      reinterpret_cast<device const float2*>(gradients) :
      (c.has_rounded_plane == 2u ?
          reinterpret_cast<device const float2*>(gradients + ulong(p.rows) * p.groups) + ulong(p.group + block.y) * p.rows :
          nullptr);
  uint i = work.begin + tid;
  if (i < work.end) {
    uint row = histogram_row(row_ids, p, i);
    uint w0 = words[ulong(row) * chunk];
    long2 v0 = histogram_load_grad2_mode<OrderedGrad>(grp_grads, rounded2, row, i, runtime_ord);
    for (;;) {
      uint next_i = i + threads;
      uint next_w = 0u;
      long2 next_v(0);
      if (next_i < work.end) {
        uint next_row = histogram_row(row_ids, p, next_i);
        next_w = words[ulong(next_row) * chunk];
        next_v = histogram_load_grad2_mode<OrderedGrad>(grp_grads, rounded2, next_row, next_i, runtime_ord);
      }
      int gs = int(v0.x >> shift_g);
      long hs = v0.y >> shift_h;
      histogram_soa_add_pair4_i32hi(local, w0, gs, uint(hs), h_signed ? uint(hs >> 32) : 0u);
      if (next_i >= work.end) break;
      i = next_i; w0 = next_w; v0 = next_v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint b = tid; b < 1024u; b += threads) {
    uint gl = atomic_load_explicit(local + b, memory_order_relaxed);
    uint hl = atomic_load_explicit(local + 1024u + b, memory_order_relaxed);
    uint gh = atomic_load_explicit(local + 2048u + b, memory_order_relaxed);
    uint hh = atomic_load_explicit(local + 3072u + b, memory_order_relaxed);
    ulong g_u = (as_type<ulong>(uint2(gl, gh)) - 0x80000000ul) << shift_g;
    ulong h_u = (as_type<ulong>(uint2(hl, hh)) - ulong(h_bias)) << shift_h;
    histogram_publish_bin(hist, global_begin + (b + (b >> 8)) * 4u, as_type<long2>(ulong2(g_u, h_u)), work.single);
  }
}

kernel void histogram_tiled_dense_w4_packed_i32hi(HISTOGRAM_TILED_ARGUMENTS,
                                                  uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  histogram_tiled_dense_w4_i32hi_body<false>(bins, row_ids, gradients, scales, tasks, hist, unit_mismatch, p, block, grid, tid, threads.x, local);
}
kernel void histogram_tiled_dense_w4_packed_i32hi_ord(HISTOGRAM_TILED_ARGUMENTS,
                                                      uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  histogram_tiled_dense_w4_i32hi_body<true>(bins, row_ids, gradients, scales, tasks, hist, unit_mismatch, p, block, grid, tid, threads.x, local);
}

kernel void histogram_tiled_dense_w4_packed_abs1_u32hi(HISTOGRAM_TILED_ARGUMENTS,
                                                       uint2 threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  bool runtime_ord = (p.tasks & kHistogramOrderedGradBit) != 0u;
  HistogramWork work = histogram_work(tasks, p, block.x, grid.x);
  uint slot = (p.tasks & kHistogramPairSlots) ? (work.node / 2u) : work.node;
  ulong global_begin = ((ulong(slot) * max(p.padding1, 1u) + block.y) * p.cols + work.feature) * 257ul * 4ul;
  GradCert c = reinterpret_cast<device const GradCert*>(scales + p.groups)[p.group + block.y];
  ulong or_g = (ulong(c.or_g_hi) << 32) | ulong(c.or_g_lo);
  uint shift_g = or_g ? uint(63 - clz(or_g & (0ul - or_g))) : 0u;
  if (work.single && tid < 4u)
    reinterpret_cast<device uint4*>(hist)[global_begin / 4ul + tid * 257u + 256u] = uint4(0);
  for (uint i = tid; i < 4096u; i += threads.x)
    atomic_store_explicit(local + i, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint chunk = p.tasks >> kHistogramPackedShift;
  uint wg = work.feature >> 2;
  auto words = reinterpret_cast<device const uint*>(bins) + (ulong(wg / chunk) * p.rows * chunk + (wg % chunk));
  device const long2* grp_grads = runtime_ord ? gradients : (gradients + ulong(p.group + block.y) * p.rows);
  auto rounded1 = (!runtime_ord && c.has_rounded_plane == 1u) ?
      reinterpret_cast<device const float*>(gradients + ulong(p.rows) * p.groups) + ulong(p.group + block.y) * p.rows :
      nullptr;
  auto rounded2 = runtime_ord ?
      reinterpret_cast<device const float2*>(gradients) :
      (c.has_rounded_plane == 2u ?
          reinterpret_cast<device const float2*>(gradients + ulong(p.rows) * p.groups) + ulong(p.group + block.y) * p.rows :
          nullptr);
  uint i = work.begin + tid;
  if (i < work.end) {
    uint row = histogram_row(row_ids, p, i);
    uint w0 = words[ulong(row) * chunk];
    long g0 = histogram_load_grad_x_mode<false>(grp_grads, rounded1, rounded2, row, i, runtime_ord, true);
    for (;;) {
      uint next_i = i + threads.x;
      uint next_w = 0u;
      long next_g = 0;
      if (next_i < work.end) {
        uint next_row = histogram_row(row_ids, p, next_i);
        next_w = words[ulong(next_row) * chunk];
        next_g = histogram_load_grad_x_mode<false>(grp_grads, rounded1, rounded2, next_row, next_i, runtime_ord, true);
      }
      uint ag = uint((g0 < 0 ? (0ul - as_type<ulong>(g0)) : as_type<ulong>(g0)) >> shift_g);
      if (ag) histogram_soa_add_side4_u32hi(local, w0, g0 < 0 ? 1024u : 0u, ag);
      if (next_i >= work.end) break;
      i = next_i; w0 = next_w; g0 = next_g;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint b = tid; b < 1024u; b += threads.x) {
    ulong pos = as_type<ulong>(uint2(atomic_load_explicit(local + b, memory_order_relaxed),
                                     atomic_load_explicit(local + 2048u + b, memory_order_relaxed))) << shift_g;
    ulong neg = as_type<ulong>(uint2(atomic_load_explicit(local + 1024u + b, memory_order_relaxed),
                                     atomic_load_explicit(local + 3072u + b, memory_order_relaxed))) << shift_g;
    histogram_publish_bin(hist, global_begin + (b + (b >> 8)) * 4u, as_type<long2>(ulong2(pos - neg, pos + neg)), work.single);
  }
}
#undef HISTOGRAM_TILED_W1_MASK_SOURCES
#undef HISTOGRAM_TILED_W1_SOURCES
#undef HISTOGRAM_TILED_MASK_SOURCES
#undef HISTOGRAM_TILED_SOURCES
#undef HISTOGRAM_TILED_KERNEL
#undef HISTOGRAM_TILED_KERNEL_BODY
#undef HISTOGRAM_TILED_ARGUMENTS

// Shared-bin dense multiclass root histogram (Wave-2 host wiring target).
// Schedules all K classes for each (row tile, 4-feature group) back-to-back in
// block.x so packed_bins tiles remain hot in L2 across classes while keeping
// 4-feature gradient reuse and 16 KiB TG SRAM (2 TGs/core).
// Contract:
//   buffer(0): packed_words (uint*), chunk = p.tasks >> kHistogramPackedShift
//   buffer(1): gradients (long2*, group-major; optional float/float2 rounded plane appended)
//   buffer(2): scales (float2[p.groups] followed by GradCert[p.groups])
//   buffer(3): hist (atomic_uint*, K * p.cols * (p.bins + 1) * 4 words, zeroed if p.rows > p.padding0)
//   buffer(4): HistParams p: rows, cols, bins (<= 256), groups (total classes in gradients),
//              group (starting class), tasks ((chunk << kHistogramPackedShift) | optional kHistogramCertI32),
//              padding0 (rows_per_tile), padding1 (K classes to build)
//   Grid: {div_up(p.rows, p.padding0) * div_up(p.cols, 4) * p.padding1, 1, 1}, TG: {256, 1, 1}.
kernel void histogram_root_dense_w4_packed_multiclass(
    device const uint* packed_words [[buffer(0)]],
    device const long2* gradients [[buffer(1)]],
    device const float2* scales [[buffer(2)]],
    device atomic_uint* hist [[buffer(3)]],
    constant HistParams& p [[buffer(4)]],
    uint block [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  uint k_count = max(p.padding1, 1u);
  uint fgroups = (p.cols + 3u) >> 2;
  uint k = block % k_count;
  uint tf = block / k_count;
  uint tile = tf / fgroups;
  uint fgroup = tf - tile * fgroups;
  uint begin = tile * p.padding0;
  if (begin >= p.rows) return;
  uint end = min(begin + p.padding0, p.rows);
  uint feature0 = fgroup * 4u;
  uint features = min(4u, p.cols - feature0);
  uint bins_per_feature = p.bins + 1u;
  bool single = (p.rows <= p.padding0);
  uint group_id = p.group + k;
  ulong global_begin = (ulong(k) * p.cols + feature0) * bins_per_feature * 4ul;

  GradCert c = reinterpret_cast<device const GradCert*>(scales + p.groups)[group_id];
  device const long2* group_grads = gradients + ulong(group_id) * p.rows;
  auto rounded1 = c.has_rounded_plane == 1u ?
      reinterpret_cast<device const float*>(gradients + ulong(p.rows) * p.groups) + ulong(group_id) * p.rows :
      nullptr;
  auto rounded2 = c.has_rounded_plane == 2u ?
      reinterpret_cast<device const float2*>(gradients + ulong(p.rows) * p.groups) + ulong(group_id) * p.rows :
      nullptr;

  uint shift_g = 0, shift_h = 0;
  bool cert_i32 = false;
  bool i32hi_active = false;
  bool h_signed = (c.or_h_hi & 0x80000000u) != 0u;
  uint count_shift = 0, count_mask = 0, binary_h_unit_hi = 0;
  bool binary_h_active = false;
  if (p.tasks & kHistogramCertI32) {
    ulong or_g = (ulong(c.or_g_hi) << 32) | ulong(c.or_g_lo);
    ulong max_g = (ulong(c.max_g_hi) << 32) | ulong(c.max_g_lo);
    shift_g = or_g ? uint(63 - clz(or_g & (0ul - or_g))) : 0u;
    ulong smax_g = max_g >> shift_g;
    ulong or_h = (ulong(c.or_h_hi) << 32) | ulong(c.or_h_lo);
    ulong max_h = (ulong(c.max_h_hi) << 32) | ulong(c.max_h_lo);
    shift_h = or_h ? uint(63 - clz(or_h & (0ul - or_h))) : 0u;
    ulong smax_h = max_h >> shift_h;
    ulong rows_in_task = ulong(end - begin);
    cert_i32 = (smax_g <= 0x7ffffffful && smax_g * rows_in_task <= 0x7ffffffful) &&
               (smax_h <= 0x7ffffffful && smax_h * rows_in_task <= 0x7ffffffful);
    if (!cert_i32 && features == 4u && p.bins == 256u &&
        or_h == max_h && max_h != 0ul && (max_h >> 63) == 0ul &&
        (max_h & (max_h - 1ul)) == 0ul && uint(max_h) == 0u) {
      count_mask = histogram_count_mask(end - begin, shift_g, max_g, count_shift);
      if (count_mask) {
        binary_h_active = true;
        binary_h_unit_hi = uint(max_h >> 32);
      }
    }
    if ((p.tasks & kHistogramI32Hi) != 0u && !cert_i32 && !binary_h_active &&
        features == 4u && p.bins == 256u && c.abs_mismatch > 1u &&
        smax_g <= 0x7ffffffful && smax_h <= (h_signed ? 0x7ffffffful : 0xfffffffful)) {
      i32hi_active = true;
    }
  }

  uint abs_mode = c.abs_mismatch == 0u ? 1u : (c.abs_mismatch == 1u ? 2u : 0u);
  uint length = features * p.bins;
  uint clear_words = (cert_i32 || binary_h_active) ? (length * 2u) : (length * 4u);
  uint h_bias = h_signed ? 0x80000000u : 0u;
  if (single && tid < features)
    reinterpret_cast<device uint4*>(hist)[global_begin / 4ul + tid * bins_per_feature + p.bins] = uint4(0);
  if (i32hi_active) {
    for (uint j = tid; j < 4096u; j += threads) {
      uint init = j < 1024u ? 0x80000000u : (j < 2048u ? h_bias : 0u);
      atomic_store_explicit(local + j, init, memory_order_relaxed);
    }
  } else {
    for (uint j = tid; j < clear_words; j += threads)
      atomic_store_explicit(local + j, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint chunk = p.tasks >> kHistogramPackedShift;
  ulong packed_base = ulong(fgroup / chunk) * p.rows * chunk + (fgroup % chunk);
  auto words = packed_words + packed_base;

  if (i32hi_active) {
    uint r = begin + tid;
    if (r < end) {
      uint w0 = words[ulong(r) * chunk];
      long2 v0 = histogram_load_grad2(group_grads, rounded2, r);
      for (;;) {
        uint next_r = r + threads;
        uint next_w = 0u;
        long2 next_v(0);
        if (next_r < end) {
          next_w = words[ulong(next_r) * chunk];
          next_v = histogram_load_grad2(group_grads, rounded2, next_r);
        }
        int gs = int(v0.x >> shift_g);
        long hs = v0.y >> shift_h;
        histogram_soa_add_pair4_i32hi(local, w0, gs, uint(hs), h_signed ? uint(hs >> 32) : 0u);
        if (next_r >= end) break;
        r = next_r; w0 = next_w; v0 = next_v;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < 1024u; b += threads) {
      uint gl = atomic_load_explicit(local + b, memory_order_relaxed);
      uint hl = atomic_load_explicit(local + 1024u + b, memory_order_relaxed);
      uint gh = atomic_load_explicit(local + 2048u + b, memory_order_relaxed);
      uint hh = atomic_load_explicit(local + 3072u + b, memory_order_relaxed);
      ulong g_u = (as_type<ulong>(uint2(gl, gh)) - 0x80000000ul) << shift_g;
      ulong h_u = (as_type<ulong>(uint2(hl, hh)) - ulong(h_bias)) << shift_h;
      histogram_publish_bin(hist, global_begin + (b + (b >> 8)) * 4u, as_type<long2>(ulong2(g_u, h_u)), single);
    }
    return;
  }

  if (binary_h_active) {
    ulong dummy_miss[4] = {};
    for (uint r = begin + tid; r < end; r += threads) {
      uint2 p0(words[ulong(r) * chunk], 0u);
      long2 gh0 = histogram_load_grad2(group_grads, rounded2, r);
      ulong v0 = (as_type<ulong>(gh0.x) << count_shift) | ulong(gh0.y != 0);
      histogram_counted_accum<4, false>(local, dummy_miss, p0, 0u, v0, 0u, tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < 1024u; b += threads) {
      uint lo = atomic_load_explicit(local + b, memory_order_relaxed);
      uint hi = atomic_load_explicit(local + 1024u + b, memory_order_relaxed);
      auto dst = hist + global_begin + (b + (b >> 8)) * 4u;
      histogram_publish_count(dst, as_type<ulong>(uint2(lo, hi)), count_mask, count_shift, binary_h_unit_hi, single);
    }
    return;
  }

  if (!cert_i32 && features == 4u && p.bins == 256u) {
    if (abs_mode == 1u) {
      for (uint r = begin + tid; r < end; r += threads) {
        uint w0 = words[ulong(r) * chunk];
        long g0 = histogram_load_grad_x(group_grads, rounded1, rounded2, r);
        histogram_soa_add_side4(local, w0, g0 < 0 ? 1024u : 0u, as_type<ulong>(g0));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint b = tid; b < 1024u; b += threads) {
        ulong pos = as_type<ulong>(uint2(atomic_load_explicit(local + b, memory_order_relaxed),
                                         atomic_load_explicit(local + 2048u + b, memory_order_relaxed)));
        ulong neg = as_type<ulong>(uint2(atomic_load_explicit(local + 1024u + b, memory_order_relaxed),
                                         atomic_load_explicit(local + 3072u + b, memory_order_relaxed)));
        histogram_publish_bin(hist, global_begin + (b + (b >> 8)) * 4u,
                              as_type<long2>(ulong2(pos + neg, pos - neg)), single);
      }
      return;
    }
    if (abs_mode == 2u) {
      for (uint r = begin + tid; r < end; r += threads) {
        uint w0 = words[ulong(r) * chunk];
        long2 v0 = histogram_load_grad2(group_grads, rounded2, r);
        histogram_soa_add_doubled4(local, w0, v0, 0u);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint b = tid; b < 1024u; b += threads) {
        ulong pos = as_type<ulong>(uint2(atomic_load_explicit(local + b, memory_order_relaxed),
                                         atomic_load_explicit(local + 2048u + b, memory_order_relaxed)));
        ulong neg = as_type<ulong>(uint2(atomic_load_explicit(local + 1024u + b, memory_order_relaxed),
                                         atomic_load_explicit(local + 3072u + b, memory_order_relaxed)));
        ulong h = (pos + neg) >> 1;
        histogram_publish_bin(hist, global_begin + (b + (b >> 8)) * 4u,
                              as_type<long2>(ulong2(pos - h, h)), single);
      }
      return;
    }
    for (uint r = begin + tid; r < end; r += threads) {
      uint w0 = words[ulong(r) * chunk];
      uint4 p0 = as_type<uint4>(histogram_load_grad2(group_grads, rounded2, r));
      histogram_soa_add_pair4(local, w0, p0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < 1024u; b += threads) {
      uint gl = atomic_load_explicit(local + b, memory_order_relaxed);
      uint hl = atomic_load_explicit(local + 1024u + b, memory_order_relaxed);
      uint gh = atomic_load_explicit(local + 2048u + b, memory_order_relaxed);
      uint hh = atomic_load_explicit(local + 3072u + b, memory_order_relaxed);
      histogram_publish_bin(hist, global_begin + (b + (b >> 8)) * 4u,
                            as_type<long2>(uint4(gl, gh, hl, hh)), single);
    }
    return;
  }

  // Generic path: cert_i32, trailing features < 4, or p.bins < 256.
  for (uint r = begin + tid; r < end; r += threads) {
    uint word = words[ulong(r) * chunk];
    long2 val = histogram_load_grad2(group_grads, rounded2, r);
    uint sg = cert_i32 ? as_type<uint>(int(val.x >> shift_g)) : 0u;
    uint sh = cert_i32 ? as_type<uint>(int(val.y >> shift_h)) : 0u;
    #pragma unroll
    for (uint f = 0; f < 4u; ++f, word >>= 8) {
      if (f >= features) break;
      uint bin = word & 255u;
      if (cert_i32) {
        uint off = (f * p.bins + bin) * 2u;
        atomic_fetch_add_explicit(local + off, sg, memory_order_relaxed);
        atomic_fetch_add_explicit(local + off + 1u, sh, memory_order_relaxed);
      } else {
        uint off = (f * p.bins + bin) * 4u;
        add64(local + off, val.x);
        add64(local + off + 2u, val.y);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint b = tid; b < length; b += threads) {
    uint f = b / p.bins;
    ulong offset = global_begin + (f * bins_per_feature + (b - f * p.bins)) * 4ul;
    long2 value;
    if (cert_i32) {
      long sg = long(as_type<int>(atomic_load_explicit(local + b * 2u, memory_order_relaxed)));
      long sh = long(as_type<int>(atomic_load_explicit(local + b * 2u + 1u, memory_order_relaxed)));
      value = long2(as_type<long>(as_type<ulong>(sg) << shift_g),
                    as_type<long>(as_type<ulong>(sh) << shift_h));
    } else {
      value = long2(load64(local + b * 4u), load64(local + b * 4u + 2u));
    }
    histogram_publish_bin(hist, offset, value, single);
  }
}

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
