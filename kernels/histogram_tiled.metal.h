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
    task = tasks[tile];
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
    uint row = row_ids[i];
    uint word = words[packed_base + ulong(row) * chunk];
    if (!word) continue;
    if (AbsHess && !CertI32) {
      long gx = reinterpret_cast<device const long*>(group_grads + row)[0];
      bool neg = gx < 0;
      long ng = neg ? as_type<long>(0ul - as_type<ulong>(gx)) : 0;
      #pragma unroll
      for (uint f = 0; f < 4; ++f, word >>= 8) {
        uint bin = word & 255u;
        if (!bin) continue;
        uint offset = (f * p.bins + bin) * 4u;
        add64(local + offset, gx);
        if (neg) add64(local + offset + 2, ng);
      }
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
        long g = load64(local + offset);
        long nsum = load64(local + offset + 2);
        long h = as_type<long>(as_type<ulong>(g) + (as_type<ulong>(nsum) << 1));
        value = long2(g, h);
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
      features == 4 && p.bins == 256 && (Unit || !AbsHess)) {
    device const long2* group_grads = gradients + ulong(p.group + block.y) * p.rows;
    if (Unit) {
      for (uint i = slice.begin + tid; i < slice.end; i += threads) {
        uint row = row_ids[i];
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
        uint row = row_ids[i];
        uint word = words[packed_base + ulong(row) * packed_stride];
        long2 val = group_grads[row];
        ulong gb = as_type<ulong>(val.x), hb = as_type<ulong>(val.y);
        uint glo = uint(gb), ghi = uint(gb >> 32), hlo = uint(hb), hhi = uint(hb >> 32);
        uint o0 = (word & 255u) * 4u;
        uint o1 = (256u + ((word >> 8) & 255u)) * 4u;
        uint o2 = (512u + ((word >> 16) & 255u)) * 4u;
        uint o3 = (768u + (word >> 24)) * 4u;
        uint og0 = atomic_fetch_add_explicit(local + o0, glo, memory_order_relaxed);
        uint oh0 = atomic_fetch_add_explicit(local + o0 + 2u, hlo, memory_order_relaxed);
        uint og1 = atomic_fetch_add_explicit(local + o1, glo, memory_order_relaxed);
        uint oh1 = atomic_fetch_add_explicit(local + o1 + 2u, hlo, memory_order_relaxed);
        uint og2 = atomic_fetch_add_explicit(local + o2, glo, memory_order_relaxed);
        uint oh2 = atomic_fetch_add_explicit(local + o2 + 2u, hlo, memory_order_relaxed);
        uint og3 = atomic_fetch_add_explicit(local + o3, glo, memory_order_relaxed);
        uint oh3 = atomic_fetch_add_explicit(local + o3 + 2u, hlo, memory_order_relaxed);
        atomic_fetch_add_explicit(local + o0 + 1u, ghi + uint(og0 + glo < og0), memory_order_relaxed);
        atomic_fetch_add_explicit(local + o0 + 3u, hhi + uint(oh0 + hlo < oh0), memory_order_relaxed);
        atomic_fetch_add_explicit(local + o1 + 1u, ghi + uint(og1 + glo < og1), memory_order_relaxed);
        atomic_fetch_add_explicit(local + o1 + 3u, hhi + uint(oh1 + hlo < oh1), memory_order_relaxed);
        atomic_fetch_add_explicit(local + o2 + 1u, ghi + uint(og2 + glo < og2), memory_order_relaxed);
        atomic_fetch_add_explicit(local + o2 + 3u, hhi + uint(oh2 + hlo < oh2), memory_order_relaxed);
        atomic_fetch_add_explicit(local + o3 + 1u, ghi + uint(og3 + glo < og3), memory_order_relaxed);
        atomic_fetch_add_explicit(local + o3 + 3u, hhi + uint(oh3 + hlo < oh3), memory_order_relaxed);
      }
    }
  } else if (Packed == 1 && !Missing && !Present && !FirstBin && !CertI32 && MaxFeatures == 8 &&
             Unit && features == 8 && p.bins == 256 && (packed_stride & 1u) == 0u) {
    device const long2* group_grads = gradients + ulong(p.group + block.y) * p.rows;
    for (uint i = slice.begin + tid; i < slice.end; i += threads) {
      uint row = row_ids[i];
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
      uint row = row_ids[i];
      uint absent = (uint(bins[mask_base + row]) >> mask_shift) & 15u;
      uint word = words[packed_base + ulong(row) * packed_stride];
      ulong bits = as_type<ulong>(reinterpret_cast<device const long*>(group_grads + row)[0]);
      uint lo = uint(bits), hi = uint(bits >> 32);
      if (absent == 0u) {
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
      } else {
        #pragma unroll
        for (uint f = 0; f < 4u; ++f) {
          if ((absent >> f) & 1u) {
            missing[f] += ulong2(bits, 1ul);
          } else {
            uint b = f * 256u + ((word >> (8u * f)) & 255u);
            uint o = atomic_fetch_add_explicit(local + b * 2u, lo, memory_order_relaxed);
            atomic_fetch_add_explicit(local + b * 2u + 1u, hi + uint(o + lo < o), memory_order_relaxed);
            atomic_fetch_add_explicit(counts + b, 1u, memory_order_relaxed);
          }
        }
      }
    }
  } else for (uint i = slice.begin + tid; i < slice.end; i += threads) {
    uint row = row_ids[i];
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
      else if (AbsHess && !Unit) first_contribution = BinSum(as_type<ulong>(gx_only), as_type<ulong>(ng_only));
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
        add64(local + offset, gx_only);
        if (neg_g) add64(local + offset + 2, ng_only);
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
      long g = load64(local + bin * 4);
      long nsum = load64(local + bin * 4 + 2);
      value = long2(g, as_type<long>(as_type<ulong>(g) + (as_type<ulong>(nsum) << 1)));
    } else {
      value = long2(load64(local + bin * 4), load64(local + bin * 4 + 2));
    }
    histogram_publish_bin(hist, offset, value, slice.single);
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
  slice.global_begin = ((ulong(work.node) * max(p.padding1, 1u) + block.y) * p.cols + work.feature) *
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
  if (p.tasks & kHistogramCertI32) {
    ulong or_g = (ulong(c.or_g_hi) << 32) | ulong(c.or_g_lo);
    ulong max_g = (ulong(c.max_g_hi) << 32) | ulong(c.max_g_lo);
    shift_g = or_g ? uint(63 - clz(or_g & (0ul - or_g))) : 0u;
    ulong smax_g = max_g >> shift_g;
    ulong rows_in_task = ulong(slice.end - slice.begin);
    bool fit_g = smax_g <= 0x7ffffffful && smax_g * rows_in_task <= 0x7ffffffful;
    if (unit_active) {
      cert_i32 = fit_g;
    } else {
      ulong or_h = (ulong(c.or_h_hi) << 32) | ulong(c.or_h_lo);
      ulong max_h = (ulong(c.max_h_hi) << 32) | ulong(c.max_h_lo);
      shift_h = or_h ? uint(63 - clz(or_h & (0ul - or_h))) : 0u;
      ulong smax_h = max_h >> shift_h;
      bool fit_h = smax_h <= 0x7ffffffful && smax_h * rows_in_task <= 0x7ffffffful;
      cert_i32 = fit_g && fit_h;
    }
  }
  uint words_per_bin = cert_i32 ? 2u : (unit_active ? 3u : 4u);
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
      if (sub == 0 && work.single) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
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
  if (work.single && !SkipFirstBin) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  else threadgroup_barrier(mem_flags::mem_threadgroup);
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

// Fused multi-class root histogram over the column-major nonzero bin list.
// Processes up to 4 output classes per 256-thread TG in 16 KiB TG SRAM (3 passes
// for 10 classes), privatizes the top bin to reduce atomic contention, and only
// clears/flushes active bins [0..cut_counts[f]-1].
kernel void histogram_root_csc_multiclass(device const uint* col_ptr [[buffer(0)]],
                                          device const uint* entries [[buffer(1)]],
                                          device const long2* gradients [[buffer(2)]],
                                          device const float2* scales [[buffer(3)]],
                                          device const uint* cut_counts [[buffer(4)]],
                                          device uint4* hist [[buffer(5)]],
                                          constant HistParams& p [[buffer(6)]],
                                          uint2 block [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint local[4 * 1024];
  uint f = block.x, g0 = block.y * 4;
  if (f >= p.cols || g0 >= p.groups) return;
  uint g_cnt = min(4u, p.groups - g0);
  uint col_begin = col_ptr[f], col_end = col_ptr[f + 1];
  uint count = min(cut_counts[f], p.bins);
  auto certs = reinterpret_cast<device const GradCert*>(scales + p.groups);
  long2 root_sums[4];
  bool all_abs = true;
  for (uint k = 0; k < g_cnt; ++k) {
    GradCert c = certs[g0 + k];
    root_sums[k] = long2(as_type<long>((ulong(c.root_g_hi) << 32) | ulong(c.root_g_lo)),
                         as_type<long>((ulong(c.root_h_hi) << 32) | ulong(c.root_h_lo)));
    all_abs = all_abs && !c.abs_mismatch;
  }
  uint stride = p.bins + 1;
  if (col_begin == col_end) {
    for (uint k = 0; k < g_cnt; ++k) {
      ulong base = (ulong(g0 + k) * p.cols + f) * stride;
      if (tid == 0) {
        hist[base] = as_type<uint4>(root_sums[k]);
        hist[base + p.bins] = uint4(0);
      } else if (tid < p.bins) {
        hist[base + tid] = uint4(0);
      }
    }
    return;
  }
  for (uint k = 0; k < g_cnt; ++k) {
    uint base_w = k * 1024u;
    if (tid < 4) atomic_store_explicit(local + base_w + tid, 0, memory_order_relaxed);
    for (uint i = tid; i < count * 4u; i += 256)
      atomic_store_explicit(local + base_w + i, 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = col_begin + tid; i < col_end; i += 256) {
    uint e = entries[i];
    uint row = e >> 8;
    uint bin = e & 255u;
    if (all_abs) {
      for (uint k = 0; k < g_cnt; ++k) {
        long gx = reinterpret_cast<device const long*>(gradients + ulong(g0 + k) * p.rows + row)[0];
        uint off = (k * 256u + bin) * 4u;
        add64(local + off, gx);
        if (gx < 0) add64(local + off + 2, as_type<long>(0ul - as_type<ulong>(gx)));
      }
    } else {
      for (uint k = 0; k < g_cnt; ++k) {
        long2 val = gradients[ulong(g0 + k) * p.rows + row];
        uint off = (k * 256u + bin) * 4u;
        add64(local + off, val.x);
        add64(local + off + 2, val.y);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint lane = tid & 31;
  for (uint k = 0; k < g_cnt; ++k) {
    ulong base = (ulong(g0 + k) * p.cols + f) * stride;
    long2 val(0);
    if (tid > 0 && tid < count) {
      uint off = (k * 256u + tid) * 4u;
      if (all_abs) {
        long g = load64(local + off);
        long nsum = load64(local + off + 2);
        val = long2(g, as_type<long>(as_type<ulong>(g) + (as_type<ulong>(nsum) << 1)));
      } else {
        val = long2(load64(local + off), load64(local + off + 2));
      }
      hist[base + tid] = as_type<uint4>(val);
    } else if (tid >= count && tid < p.bins) {
      hist[base + tid] = uint4(0);
    }
    if (tid == 0) hist[base + p.bins] = uint4(0);
    ulong2 wsum = histogram_missing_reduce(as_type<ulong2>(val), lane);
    if (lane == 0) {
      add64(local + k * 1024u, as_type<long>(wsum.x));
      add64(local + k * 1024u + 2, as_type<long>(wsum.y));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < g_cnt) {
    ulong2 nz = as_type<ulong2>(long2(load64(local + tid * 1024u), load64(local + tid * 1024u + 2)));
    ulong base = (ulong(g0 + tid) * p.cols + f) * stride;
    hist[base] = as_type<uint4>(as_type<ulong2>(root_sums[tid]) - nz);
  }
}
