// Native Metal 3.1 Sparse-Bin CSR Histograms, CSR Partitioning, CSR Prediction,
// CSR TreeSHAP / Saabas, and CSC/CSR Linear Coordinate Descent.

struct CsrRow {
  device const uint* col_idx;
  device const float* val;
  uint begin, end;
  float get(uint feature) const {
    uint lo = begin, hi = end;
    if (lo >= hi) return NAN;
    while (hi - lo > 24) {
      uint mid = lo + ((hi - lo) >> 1);
      uint col = col_idx[mid];
      if (col < feature) lo = mid + 1;
      else if (col > feature) hi = mid;
      else return val[mid];
    }
    // Short sorted rows fit in a handful of independent branchless vector loads.
    // Count elements below the target, then verify its exact position.
    uint rank = lo;
    while (hi - lo >= 4) {
      uint4 cols = *reinterpret_cast<device const packed_uint4*>(col_idx + lo);
      uint4 lt = uint4(cols < feature);
      rank += lt.x + lt.y + lt.z + lt.w;
      lo += 4;
    }
    while (lo < hi) rank += uint(col_idx[lo++] < feature);
    if (rank < hi && col_idx[rank] == feature) return val[rank];
    return NAN;
  }
};

// Training with dropout changes the contribution of old trees on every
// round. Keep their unweighted leaves in tree-major order so neighboring
// threads read consecutive rows. Accumulate in the same order as predict().
kernel void predict_dropout(device const float* data [[buffer(0)]],
                            device const Node* nodes [[buffer(1)]],
                            device const TreeMeta* trees [[buffer(2)]],
                            device const float* base [[buffer(3)]],
                            device const float* margin [[buffer(4)]],
                            device float* output [[buffer(5)]],
                            device const uint* categories [[buffer(6)]],
                            device const float* weights [[buffer(7)]],
                            device float* leaves [[buffer(8)]],
                            device const uint* offsets [[buffer(9)]],
                            device const uint* columns [[buffer(10)]],
                            constant DropoutPrediction& args [[buffer(11)]],
                            uint2 id [[thread_position_in_grid]]) {
  auto p = args.p;
  if (id.x >= p.rows) return;
  ulong idx = ulong(id.x) * p.groups + id.y;
  float sum = p.has_margin ? margin[idx] : base[id.y];
  uint t = id.y;
  // Overlap independent leaf loads without reordering the weighted additions.
  #pragma clang loop unroll_count(4)
  for (; t < args.cached; t += p.groups)
    sum += leaves[ulong(t) * p.rows + id.x] * weights[t];
  for (; t < p.trees; t += p.groups) {
    uint begin = trees[t].begin;
    uint index = args.sparse
        ? leaf_index(CsrRow{columns, data, offsets[id.x], offsets[id.x + 1]}, nodes, begin, categories)
        : leaf_index(DenseRow{data + ulong(id.x) * p.cols}, nodes, begin, categories);
    float leaf = nodes[begin + index].leaf;
    if (t < args.capacity) leaves[ulong(t) * p.rows + id.x] = leaf;
    sum += leaf * weights[t];
  }
  output[idx] = sum;
}

// For very wide input with few stored values, a full row consumes too much
// threadgroup memory. Up to 32 entries share a 64-slot table with linear
// probing. Longer rows use the sorted CSR arrays directly.
struct CsrLookup {
  threadgroup atomic_uint* keys;
  threadgroup float* values;
  CsrRow row;

  uint slot(uint column) const { return (column * 2654435769u) >> 26; }
  bool small() const { return row.end - row.begin <= 32u; }
  void insert(uint index) const {
    uint column = row.col_idx[index];
    uint i = slot(column);
    for (;;) {
      uint empty = 0xffffffffu;
      if (atomic_compare_exchange_weak_explicit(keys + i, &empty, column,
                                                memory_order_relaxed, memory_order_relaxed)) {
        values[i] = row.val[index];
        return;
      }
      if (empty != 0xffffffffu) i = (i + 1) & 63u;
    }
  }
  float operator[](uint column) const {
    if (!small()) return row.get(column);
    uint i = slot(column);
    for (;;) {
      uint key = atomic_load_explicit(keys + i, memory_order_relaxed);
      if (key == column) return values[i];
      if (key == 0xffffffffu) return NAN;
      i = (i + 1) & 63u;
    }
  }
};

#define PREDICT_CSR_TABLE(name, lanes) \
kernel void name(device const uint* offsets [[buffer(0)]], device const uint* columns [[buffer(1)]], \
                 device const float* values [[buffer(2)]], device const uint4* nodes [[buffer(3)]], \
                 device const TreeMeta* trees [[buffer(4)]], device const float* base [[buffer(5)]], \
                 device const float* margin [[buffer(6)]], device float* output [[buffer(7)]], \
                 constant PredictParams& p [[buffer(8)]], uint2 id [[thread_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup atomic_uint keys[16 * 64]; \
  threadgroup float table[16 * 64]; \
  uint row = id.x / lanes, local = lane % lanes, start = (tid / lanes) * 64; \
  CsrRow csr{columns, values, row < p.rows ? offsets[row] : 0, row < p.rows ? offsets[row + 1] : 0}; \
  CsrLookup lookup{keys + start, table + start, csr}; \
  for (uint i = local; i < 64; i += lanes) \
    atomic_store_explicit(keys + start + i, 0xffffffffu, memory_order_relaxed); \
  simdgroup_barrier(mem_flags::mem_threadgroup); \
  if (lookup.small()) \
    for (uint i = local; i < csr.end - csr.begin; i += lanes) lookup.insert(csr.begin + i); \
  simdgroup_barrier(mem_flags::mem_threadgroup); \
  predict_numeric_body<lanes, true>(lookup, nodes, trees, base, margin, output, p, id, lane); \
}
PREDICT_CSR_TABLE(predict_csr_table_4, 4)
PREDICT_CSR_TABLE(predict_csr_table_8, 8)
PREDICT_CSR_TABLE(predict_csr_table_16, 16)
#undef PREDICT_CSR_TABLE

// A bitmap for every 16-column block avoids hash collisions. CSR
// column IDs are sorted and unique. The first ID in each block stores
// its row-relative offset in the high half of the word. The low half
// records the occupied positions. The host limits the width to 4096.
struct CsrBitmap {
  threadgroup atomic_uint* words;
  device const float* values;
  uint begin;

  float operator[](uint col) const {
    uint word = atomic_load_explicit(words + (col >> 4), memory_order_relaxed);
    uint bit = 1u << (col & 15u);
    if (!(word & bit)) return NAN;
    uint rank = popcount(word & (bit - 1u));
    return values[begin + (word >> 16) + rank];
  }
};

template <uint Lanes>
kernel void predict_csr_bitmap(device const uint* offsets [[buffer(0)]],
                               device const uint* columns [[buffer(1)]],
                               device const float* values [[buffer(2)]],
                               device const uint4* nodes [[buffer(3)]],
                               device const TreeMeta* trees [[buffer(4)]],
                               device const float* base [[buffer(5)]],
                               device const float* margin [[buffer(6)]],
                               device float* output [[buffer(7)]],
                               constant PredictParams& p [[buffer(8)]],
                               threadgroup atomic_uint* scratch [[threadgroup(0)]],
                               uint2 id [[thread_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  uint row = id.x / Lanes;
  uint local = lane % Lanes, size = (p.cols + 15u) >> 4;
  auto words = scratch + (tid / Lanes) * size;
  uint begin = row < p.rows ? offsets[row] : 0;
  uint end = row < p.rows ? offsets[row + 1] : 0;
  for (uint i = local; i < size; i += Lanes)
    atomic_store_explicit(words + i, 0u, memory_order_relaxed);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = local; i < end - begin; i += Lanes) {
    uint col = columns[begin + i];
    uint bits = 1u << (col & 15u);
    if (!i || (columns[begin + i - 1] >> 4) != (col >> 4)) bits |= i << 16;
    atomic_fetch_or_explicit(words + (col >> 4), bits, memory_order_relaxed);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  predict_numeric_body<Lanes, true>(CsrBitmap{words, values, begin}, nodes, trees,
                                    base, margin, output, p, id, lane);
}

#define CSR_BITMAP(name, lanes) \
  template [[host_name(name)]] kernel void predict_csr_bitmap<lanes>( \
    device const uint*, device const uint*, device const float*, device const uint4*, \
    device const TreeMeta*, device const float*, device const float*, device float*, \
    constant PredictParams&, threadgroup atomic_uint*, uint2, uint, uint)
CSR_BITMAP("predict_csr_bitmap_4", 4);
CSR_BITMAP("predict_csr_bitmap_8", 8);
CSR_BITMAP("predict_csr_bitmap_16", 16);
#undef CSR_BITMAP

inline void csr_add_tile_total(ulong2 sum, threadgroup uint4* scratch,
                               device atomic_uint* node_totals, ulong offset, uint tid) {
  sum = histogram_simd_total<false>(sum);
  if (!(tid & 31u)) scratch[tid >> 5] = as_type<uint4>(sum);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32) {
    auto total = histogram_simd_total<false>(tid < 8 ? as_type<ulong2>(scratch[tid]) : ulong2(0));
    if (!tid) {
      add64(node_totals + offset, as_type<long>(total.x));
      add64(node_totals + offset + 2, as_type<long>(total.y));
    }
  }
}

// The root sees every row. Transpose the quantized entries once so that
// each bin can reduce its own gradients without per-entry atomics.
kernel void csr_root_count(device const uint* columns [[buffer(0)]],
                           device const ushort* bins [[buffer(1)]],
                           device atomic_uint* counts [[buffer(2)]],
                           constant uint2& p [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
  if (i >= p.x) return;
  uint bin = load_bin(bins, i, p.y);
  if (bin != 0xffffffffu)
    atomic_fetch_add_explicit(counts + columns[i] * (p.y + 1u) + bin, 1u, memory_order_relaxed);
}

// Each bin is reduced by a small group. Split long runs into extra
// SIMD tasks so even a single common value can occupy the entire GPU.
kernel void csr_root_plan(device const uint* offsets [[buffer(0)]],
                          device uint* cursors [[buffer(1)]],
                          device uint2* chunks [[buffer(2)]],
                          device atomic_uint* total [[buffer(3)]],
                          constant uint& slots [[buffer(4)]],
                          uint slot [[thread_position_in_grid]]) {
  if (slot >= slots) return;
  uint start = offsets[slot], n = offsets[slot + 1] - start;
  cursors[slot] = start;
  if (n <= kCsrRootChunk) return;
  uint count = (n - 1) / kCsrRootChunk;
  uint out = atomic_fetch_add_explicit(total, count, memory_order_relaxed);
  for (uint i = 0; i < count; ++i)
    chunks[out + i] = uint2(slot, start + (i + 1) * kCsrRootChunk);
}

kernel void csr_root_scatter(device const uint* row_ptr [[buffer(0)]],
                             device const uint* columns [[buffer(1)]],
                             device const ushort* bins [[buffer(2)]],
                             device atomic_uint* cursors [[buffer(3)]],
                             device uint* rows [[buffer(4)]],
                             constant uint2& p [[buffer(5)]],
                             uint row [[thread_position_in_grid]]) {
  if (row >= p.x) return;
  for (uint j = row_ptr[row]; j < row_ptr[row + 1]; ++j) {
    uint bin = load_bin(bins, j, p.y);
    if (bin == 0xffffffffu) continue;
    uint slot = columns[j] * (p.y + 1u) + bin;
    uint pos = atomic_fetch_add_explicit(cursors + slot, 1u, memory_order_relaxed);
    rows[pos] = row;
  }
}

template<uint W>
kernel void histogram_csr_root(device const uint* offsets [[buffer(0)]],
                               device const uint* rows [[buffer(1)]],
                               device const long2* gradients [[buffer(2)]],
                               device ulong2* histogram [[buffer(3)]],
                               constant HistParams& p [[buffer(4)]],
                               uint2 id [[thread_position_in_grid]]) {
  uint slots = p.cols * (p.bins + 1);
  uint slot = id.x / W, lane = id.x % W;
  if (slot >= slots) return;
  uint group = p.padding1 > 1 ? id.y : p.group;
  auto g = gradients + ulong(group) * p.rows;
  ulong2 sum(0);
  uint begin = offsets[slot], end = min(offsets[slot + 1], begin + kCsrRootChunk);
  uint i = begin + lane;
  for (; i + W < end; i += 2u * W) {
    uint r0 = rows[i];
    uint r1 = rows[i + W];
    sum += as_type<ulong2>(g[r0]);
    sum += as_type<ulong2>(g[r1]);
  }
  if (i < end) sum += as_type<ulong2>(g[rows[i]]);
  if (W == 32) sum = histogram_simd_total<false>(sum);
  else {
    #pragma unroll
    for (uint stride = W / 2; stride > 0; stride >>= 1)
      sum += as_type<ulong2>(simd_shuffle_xor(as_type<uint4>(sum), stride));
  }
  if (!lane) histogram[ulong(id.y) * slots + slot] = sum;
}

#define CSR_ROOT(name, lanes) \
  template [[host_name(name)]] kernel void histogram_csr_root<lanes>( \
    device const uint*, device const uint*, device const long2*, device ulong2*, \
    constant HistParams&, uint2)
CSR_ROOT("histogram_csr_root_1", 1);
CSR_ROOT("histogram_csr_root_4", 4);
CSR_ROOT("histogram_csr_root_8", 8);
CSR_ROOT("histogram_csr_root_32", 32);
#undef CSR_ROOT

kernel void histogram_csr_root_chunks(device const uint* offsets [[buffer(0)]],
                                      device const uint* rows [[buffer(1)]],
                                      device const uint2* chunks [[buffer(2)]],
                                      device const long2* gradients [[buffer(3)]],
                                      device atomic_uint* histogram [[buffer(4)]],
                                      constant HistParams& p [[buffer(5)]],
                                      uint2 id [[thread_position_in_grid]]) {
  uint index = id.x / 32, lane = id.x % 32;
  if (index >= p.tasks) return;
  uint2 chunk = chunks[index];
  uint end = min(offsets[chunk.x + 1], chunk.y + kCsrRootChunk);
  uint group = p.padding1 > 1 ? id.y : p.group;
  auto g = gradients + ulong(group) * p.rows;
  ulong2 sum(0);
  for (uint i = chunk.y + lane; i < end; i += 32)
    sum += as_type<ulong2>(g[rows[i]]);
  sum = histogram_simd_total<false>(sum);
  if (!lane) {
    auto dst = histogram + (ulong(id.y) * p.cols * (p.bins + 1) + chunk.x) * 4;
    add64(dst, as_type<long>(sum.x));
    add64(dst + 2, as_type<long>(sum.y));
  }
}

// Short rows have little work to balance. Keep one gradient in registers
// per row and walk its entries without a prefix scan or per-entry search.
kernel void histogram_csr_rows(device const uint* csr_row_ptr [[buffer(0)]],
                               device const uint* csr_col_idx [[buffer(1)]],
                               device const ushort* csr_bins [[buffer(2)]],
                               device const uint* row_ids [[buffer(3)]],
                               device const long2* gradients [[buffer(4)]],
                               device const HistTask* tasks [[buffer(5)]],
                               device atomic_uint* hist [[buffer(6)]],
                               device atomic_uint* node_totals [[buffer(7)]],
                               constant HistParams& p [[buffer(8)]],
                               uint2 block [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint4 sums[8];
  HistTask task = tasks[block.x];
  uint target = block.y;
  uint grad_group = p.padding1 > 1 ? target : p.group;
  ulong stride = ulong(p.bins) + 1;
  uint slot = task.node & kHistogramNodeMask;
  if (p.tasks & kHistogramPairSlots) slot >>= 1;
  ulong node = ulong(slot) * p.padding1 + target;
  ulong base = node * p.cols * stride * 4;
  ulong2 sum(0);
  bool implicit_total = (p.tasks & kHistogramImplicitTotal) != 0;
  for (ulong pos = ulong(task.begin) + tid; pos < task.end; pos += 256) {
    uint row = row_ids[pos];
    long2 grad = gradients[ulong(grad_group) * p.rows + row];
    if (!implicit_total) sum += as_type<ulong2>(grad);
    uint end = csr_row_ptr[row + 1];
    uint e = csr_row_ptr[row];
    if (p.bins <= 65534 && uint(grad.y) == 0u) {
      // Submit independent low-word additions before consuming their
      // carries. Packed vectors only require the element's alignment.
      uint4 bits = as_type<uint4>(grad);
      if (bits.x == 0u && bits.y == 0u && bits.w == 0u) continue;
      for (; end - e >= 4; e += 4) {
        uint4 bin = uint4(*reinterpret_cast<device const packed_ushort4*>(csr_bins + e));
        uint4 col = *reinterpret_cast<device const packed_uint4*>(csr_col_idx + e);
        uint4 old(0);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
          if (bin[i] == 65535u) continue;
          auto dst = hist + base + (ulong(col[i]) * stride + bin[i]) * 4;
          if (bits.x) old[i] = atomic_fetch_add_explicit(dst, bits.x, memory_order_relaxed);
          if (bits.w) atomic_fetch_add_explicit(dst + 3, bits.w, memory_order_relaxed);
        }
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
          if (bin[i] == 65535u) continue;
          uint hi_add = bits.y + (bits.x ? uint(old[i] + bits.x < old[i]) : 0u);
          if (hi_add) {
            auto dst = hist + base + (ulong(col[i]) * stride + bin[i]) * 4;
            atomic_fetch_add_explicit(dst + 1, hi_add, memory_order_relaxed);
          }
        }
      }
    }
    for (; e < end; ++e) {
      uint bin = load_bin(csr_bins, e, p.bins);
      if (bin == 0xffffffffu) continue;
      auto dst = hist + base + (ulong(csr_col_idx[e]) * stride + bin) * 4;
      add64(dst, grad.x);
      // Constant Hessians often have no low word and generate no carry.
      if (uint(grad.y) == 0u)
        atomic_fetch_add_explicit(dst + 3, uint(as_type<ulong>(grad.y) >> 32), memory_order_relaxed);
      else add64(dst + 2, grad.y);
    }
  }
  if (!implicit_total)
    csr_add_tile_total(sum, sums, node_totals, node * 4, tid);
}

// Wave-2 sparse-clear CSR accumulation (Phase-5 v5): 128 B TG SRAM (full
// M4 Max occupancy, zero present_sum atomic contention), 4x vectorized
// pipelined accumulation, and zero-load first-touch dirty-bin mask via old_h == 0u.
kernel void histogram_csr_rows_masked(device const uint* csr_row_ptr [[buffer(0)]],
                                      device const uint* csr_col_idx [[buffer(1)]],
                                      device const ushort* csr_bins [[buffer(2)]],
                                      device const uint* row_ids [[buffer(3)]],
                                      device const long2* gradients [[buffer(4)]],
                                      device const HistTask* tasks [[buffer(5)]],
                                      device atomic_uint* hist [[buffer(6)]],
                                      device atomic_uint* node_totals [[buffer(7)]],
                                      device atomic_uint* bin_mask [[buffer(8)]],
                                      constant HistParams& p [[buffer(9)]],
                                      uint2 block [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint4 sums[8];
  HistTask task = tasks[block.x];
  if (task.begin >= task.end) return;
  uint target = block.y;
  uint grad_group = p.padding1 > 1 ? target : p.group;
  ulong stride = ulong(p.bins) + 1;
  uint slot = task.node & kHistogramNodeMask;
  if (p.tasks & kHistogramPairSlots) slot >>= 1;
  ulong node = ulong(slot) * p.padding1 + target;
  ulong base = node * p.cols * stride * 4;
  ulong mask_base = node * p.cols * 8ul;
  ulong2 sum(0);
  bool implicit_total = (p.tasks & kHistogramImplicitTotal) != 0;
  for (ulong pos = ulong(task.begin) + tid; pos < task.end; pos += 256) {
    uint row = row_ids[pos];
    long2 grad = gradients[ulong(grad_group) * p.rows + row];
    if (!implicit_total) sum += as_type<ulong2>(grad);
    uint end = csr_row_ptr[row + 1];
    uint e = csr_row_ptr[row];
    uint4 bits = as_type<uint4>(grad);
    if ((bits.x | bits.y | bits.z | bits.w) == 0u) continue;
    if (p.bins <= 65534 && bits.z == 0u && bits.w != 0u) {
      for (; end - e >= 4; e += 4) {
        uint4 bin = uint4(*reinterpret_cast<device const packed_ushort4*>(csr_bins + e));
        uint4 col = *reinterpret_cast<device const packed_uint4*>(csr_col_idx + e);
        uint4 old_g(0), old_h(1u);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
          if (bin[i] == 65535u) continue;
          auto dst = hist + base + (ulong(col[i]) * stride + bin[i]) * 4;
          old_g[i] = atomic_fetch_add_explicit(dst, bits.x, memory_order_relaxed);
          old_h[i] = atomic_fetch_add_explicit(dst + 3, bits.w, memory_order_relaxed);
        }
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
          if (bin[i] == 65535u) continue;
          auto dst = hist + base + (ulong(col[i]) * stride + bin[i]) * 4;
          uint hi_b = bits.y + uint(old_g[i] + bits.x < old_g[i]);
          if (hi_b) atomic_fetch_add_explicit(dst + 1, hi_b, memory_order_relaxed);
          if (old_h[i] == 0u && bin[i] < 256u) {
            device atomic_uint* mcell = bin_mask + mask_base + ulong(col[i]) * 8ul + (bin[i] >> 5);
            atomic_fetch_or_explicit(mcell, 1u << (bin[i] & 31u), memory_order_relaxed);
          }
        }
      }
      for (; e < end; ++e) {
        uint bin = csr_bins[e];
        if (bin == 65535u) continue;
        uint col = csr_col_idx[e];
        auto dst = hist + base + (ulong(col) * stride + bin) * 4;
        uint old_g = atomic_fetch_add_explicit(dst, bits.x, memory_order_relaxed);
        uint old_h = atomic_fetch_add_explicit(dst + 3, bits.w, memory_order_relaxed);
        uint hi_b = bits.y + uint(old_g + bits.x < old_g);
        if (hi_b) atomic_fetch_add_explicit(dst + 1, hi_b, memory_order_relaxed);
        if (old_h == 0u && bin < 256u) {
          device atomic_uint* mcell = bin_mask + mask_base + ulong(col) * 8ul + (bin >> 5);
          atomic_fetch_or_explicit(mcell, 1u << (bin & 31u), memory_order_relaxed);
        }
      }
      continue;
    }
    for (; e < end; ++e) {
      uint bin = load_bin(csr_bins, e, p.bins);
      if (bin == 0xffffffffu) continue;
      uint col = csr_col_idx[e];
      auto dst = hist + base + (ulong(col) * stride + bin) * 4;
      if (bits.x | bits.y) add64(dst, grad.x);
      if (bits.z == 0u) {
        if (bits.w) atomic_fetch_add_explicit(dst + 3, bits.w, memory_order_relaxed);
      } else {
        add64(dst + 2, grad.y);
      }
      if (bin < 256u) {
        device atomic_uint* mcell = bin_mask + mask_base + ulong(col) * 8ul + (bin >> 5);
        uint bit = 1u << (bin & 31u);
        if (!(atomic_load_explicit(mcell, memory_order_relaxed) & bit))
          atomic_fetch_or_explicit(mcell, bit, memory_order_relaxed);
      }
    }
  }
  if (!implicit_total)
    csr_add_tile_total(sum, sums, node_totals, node * 4, tid);
}

// Wave-2 sparse non-empty CSR root dirty-bin mask initializer (32 threads/col).
// Populates slot 0's 256-bit bin_mask directly from static CSR root offsets.
kernel void histogram_csr_root_mask(device const uint* offsets [[buffer(0)]],
                                    device uint* bin_mask [[buffer(1)]],
                                    constant HistParams& p [[buffer(2)]],
                                    uint col [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_threadgroup]]) {
  if (col >= p.cols || lane >= 32u) return;
  ulong base = ulong(col) * (p.bins + 1u);
  uint chunks = min(8u, (p.bins + 31u) >> 5);
  uint word = 0u;
  for (uint c = 0; c < chunks; ++c) {
    uint bin = c * 32u + lane;
    bool nz = bin < p.bins && offsets[base + bin + 1u] > offsets[base + bin];
    uint m = uint(simd_vote::vote_t(simd_ballot(nz)));
    if (lane == c) word = m;
  }
  if (lane < 8u) bin_mask[ulong(col) * 8ul + lane] = word;
}

// Wave-2 sparse non-empty CSR histogram clear (32 threads per (col, built_node, target)).
// Reads the 32-byte 256-bit dirty-bin mask and zeroes only previously touched bins
// plus the mask itself, skipping empty CSR columns with zero histogram writes.
kernel void histogram_csr_clear_masked(device uint4* histogram [[buffer(0)]],
                                       device const uint* fill_nodes [[buffer(1)]],
                                       device uint* bin_mask [[buffer(2)]],
                                       constant HistParams& p [[buffer(3)]],
                                       uint3 block [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_threadgroup]]) {
  if (block.x >= p.cols || lane >= 32u) return;
  uint node = fill_nodes[block.y];
  if (p.tasks & kHistogramPairSlots) node >>= 1;
  ulong slice = ulong(node) * max(p.padding1, 1u) + block.z;
  ulong mask_off = (slice * p.cols + block.x) * 8ul;
  ulong hist_off = (slice * p.cols + block.x) * (p.bins + 1u);
  if (lane == 0u && !(p.tasks & kHistogramImplicitTotal))
    histogram[hist_off + p.bins] = uint4(0);
  uint word = lane < 8u ? bin_mask[mask_off + lane] : 0u;
  uint nz_chunks = uint(simd_vote::vote_t(simd_ballot(word != 0u)));
  if (!nz_chunks) return;
  if (lane < 8u && word) bin_mask[mask_off + lane] = 0u;
  uint bit = 1u << lane;
  uint max_chunks = min(8u, (p.bins + 31u) >> 5);
  nz_chunks &= (1u << max_chunks) - 1u;
  while (nz_chunks) {
    uint c = ctz(nz_chunks);
    nz_chunks &= nz_chunks - 1u;
    uint m = simd_broadcast(word, ushort(c));
    if (m & bit) histogram[hist_off + c * 32u + lane] = uint4(0);
  }
}

// Threadgroup-cooperative flattened CSR histogram accumulation + exact node-total reduction.
kernel void histogram_csr_accumulate(device const uint* csr_row_ptr [[buffer(0)]],
                                     device const uint* csr_col_idx [[buffer(1)]],
                                     device const ushort* csr_bins [[buffer(2)]],
                                     device const uint* row_ids [[buffer(3)]],
                                     device const long2* gradients [[buffer(4)]],
                                     device const HistTask* tasks [[buffer(5)]],
                                     device atomic_uint* hist [[buffer(6)]],
                                     device atomic_uint* node_totals [[buffer(7)]],
                                     constant HistParams& p [[buffer(8)]],
                                     uint2 block [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint s_row_off[257];
  threadgroup uint s_row_begin[256];
  threadgroup uint4 s_grads[256];
  threadgroup uint s_warp_nnz[8];

  HistTask task = tasks[block.x];
  uint node = task.node & ~kHistogramSingleOwnerTag;
  if (p.tasks & kHistogramPairSlots) node >>= 1;
  uint target = block.y;
  uint grad_group = p.padding1 > 1 ? target : p.group;
  ulong stride = ulong(p.bins) + 1;
  ulong hist_base = ((ulong(node) * p.padding1 + target) * p.cols) * stride * 4;

  ulong2 thread_node_sum = ulong2(0);

  for (uint chunk = task.begin; chunk < task.end; chunk += 256) {
    uint chunk_rows = min(256u, task.end - chunk);
    uint row_nnz = 0;
    if (tid < chunk_rows) {
      uint row = row_ids[chunk + tid];
      long2 g = gradients[ulong(grad_group) * p.rows + row];
      thread_node_sum += as_type<ulong2>(g);
      uint rb = csr_row_ptr[row], re = csr_row_ptr[row + 1];
      row_nnz = re - rb;
      s_row_begin[tid] = rb;
      s_grads[tid] = as_type<uint4>(g);
    } else {
      s_row_begin[tid] = 0;
      s_grads[tid] = uint4(0);
    }

    uint warp_excl = simd_prefix_exclusive_sum(row_nnz);
    uint warp_tot = simd_sum(row_nnz);
    if ((tid & 31u) == 0u) s_warp_nnz[tid >> 5] = warp_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint block_excl = 0, total_nnz = 0;
    for (uint w = 0; w < 8; ++w) {
      if (w < (tid >> 5)) block_excl += s_warp_nnz[w];
      total_nnz += s_warp_nnz[w];
    }
    s_row_off[tid] = block_excl + warp_excl;
    if (tid == 0) s_row_off[256] = total_nnz;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = tid; k < total_nnz; k += 256) {
      // Binary search for largest r_local in [0, chunk_rows - 1] with s_row_off[r_local] <= k.
      uint lo = 0, hi = chunk_rows;
      while (lo + 1 < hi) {
        uint mid = (lo + hi) >> 1;
        if (s_row_off[mid] <= k) lo = mid;
        else hi = mid;
      }
      uint e = s_row_begin[lo] + (k - s_row_off[lo]);
      uint feature = csr_col_idx[e];
      uint bin = load_bin(csr_bins, e, p.bins);
      if (bin != 0xffffffffu) {
        long2 grad = as_type<long2>(s_grads[lo]);
        ulong dst = hist_base + (ulong(feature) * stride + bin) * 4;
        add64(hist + dst, grad.x);
        add64(hist + dst + 2, grad.y);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!(p.tasks & kHistogramImplicitTotal))
    csr_add_tile_total(thread_node_sum, s_grads, node_totals,
                       (ulong(node) * p.padding1 + target) * 4, tid);
}

// Compute exact missing-bin sum: hist[p.bins] = node_total - sum_{b=0..count-1} hist[b] (mod 2^64).
kernel void histogram_csr_finalize_missing(device uint* hist [[buffer(0)]],
                                           device const uint* node_totals [[buffer(1)]],
                                           device const uint* cut_counts [[buffer(2)]],
                                           device const uint* node_counts [[buffer(3)]],
                                           constant SparseParams& p [[buffer(4)]],
                                           uint3 block [[threadgroup_position_in_grid]],
                                           uint lane [[thread_index_in_threadgroup]]) {
  uint feature = block.x, node = block.y, target = block.z;
  if (feature >= p.cols) return;
  uint actual_node = p.flags ? (p.flags - 1u) : node;
  if (p.subtract) {
    uint first = actual_node & ~1u;
    uint small = node_counts[first] <= node_counts[first + 1] ? first : first + 1;
    if (actual_node != small) return;
  }
  ulong stride = ulong(p.bins) + 1;
  ulong feat_base = ((ulong(actual_node) * p.targets + target) * p.cols + feature) * stride * 4;
  uint count = cut_counts[feature];
  ulong2 present = ulong2(0);
  for (uint b = lane; b < count; b += 32) {
    present += as_type<ulong2>(load_hist_int(hist, feat_base + ulong(b) * 4));
  }
  present = histogram_simd_total<false>(present);
  if (lane == 0) {
    ulong2 total = as_type<ulong2>(load_hist_int(node_totals, (ulong(actual_node) * p.targets + target) * 4));
    ulong2 missing = total - present;
    ulong m_off = feat_base + ulong(p.bins) * 4;
    hist[m_off] = uint(missing.x);
    hist[m_off + 1] = uint(missing.x >> 32);
    hist[m_off + 2] = uint(missing.y);
    hist[m_off + 3] = uint(missing.y >> 32);
  }
}

// All rows in one partition task test the same feature. Group four
// 32-bit masks with one absolute CSR offset. Within the group the
// number of occupied columns before a feature is its relative offset.
kernel void make_csr_lookup(device const uint* ptr [[buffer(0)]],
                            device const uint* columns [[buffer(1)]],
                            device uint* lookup [[buffer(2)]],
                            constant uint2& dimensions [[buffer(3)]],
                            uint row [[thread_position_in_grid]]) {
  if (row >= dimensions.x) return;
  uint pos = ptr[row], end = ptr[row + 1];
  uint dst = row;
  for (uint block = 0; block < dimensions.y; ++block) {
    if ((block & 3u) == 0) {
      lookup[dst] = pos;
      dst += dimensions.x;
    }
    uint bits = 0;
    while (pos < end && (columns[pos] >> 5) == block)
      bits |= 1u << (columns[pos++] & 31u);
    lookup[dst] = bits;
    dst += dimensions.x;
  }
}

struct CsrIndexedRow {
  device const uint* lookup;
  device const float* values;
  uint rows, row;
  float get(uint col) const {
    auto block = lookup + (col >> 7) * 5u * rows + row;
    uint word = (col >> 5) & 3u;
    uint bits = block[(word + 1u) * rows];
    uint bit = 1u << (col & 31u);
    if (!(bits & bit)) return NAN;
    uint rank = block[0] + popcount(bits & (bit - 1u));
    #pragma unroll
    for (uint j = 0; j < 3; ++j)
      if (j < word) rank += popcount(block[(j + 1u) * rows]);
    return values[rank];
  }
};

// CSR uses the same row reservation and optional last-tile planner as
// contiguous input. Only the split predicate needs a sparse feature lookup.
template <bool Plan>
inline uint partition_csr_tile(device const uint* csr_row_ptr, device const uint* csr_col_idx,
                               device const float* csr_val, device const uint* rows,
                               device const Split* splits, device const PartitionTask* tasks,
                               device const PartitionSegment* segments, device atomic_uint* cursors,
                               device uint* output, device const uint* categories, uint block, uint tid,
                               threadgroup uint* sums, threadgroup uint* bases, uint lookup_rows) {
  PartitionTask task = tasks[block];
  Split split = splits[task.node];
  uint feature = uint(split.feature);
  bool default_left = split.default_left != 0u;
  bool numeric = split.split_type == 0u;
  uint index = task.begin + tid, row = 0;
  bool valid = index < task.end, left = false;
  if (Plan && lookup_rows) {
    ulong blk_off = ulong(feature >> 7) * 5ul * ulong(lookup_rows);
    uint word = (feature >> 5) & 3u;
    uint bit = 1u << (feature & 31u);
    uint low_mask = bit - 1u;
    device const uint* blk_base = csr_col_idx + blk_off;
    device const uint* word_base = blk_base + ulong(word + 1u) * ulong(lookup_rows);
    if (valid) {
      row = rows[index];
      uint bits = word_base[row];
      if (!(bits & bit)) {
        left = default_left;
      } else {
        uint rank = blk_base[row] + popcount(bits & low_mask);
        #pragma unroll
        for (uint j = 0; j < 3; ++j)
          if (j < word) rank += popcount(blk_base[ulong(j + 1u) * ulong(lookup_rows) + row]);
        float value = csr_val[rank];
        left = numeric ? (isnan(value) ? default_left : fp32_less(value, split.threshold))
                       : split_left(value, split.threshold, split.default_left, split.split_type,
                                    split.category_begin, split.category_count, categories);
      }
    }
  } else if (valid) {
    row = rows[index];
    uint rb = csr_row_ptr[row], re = csr_row_ptr[row + 1];
    if (rb == re) {
      left = default_left;
    } else {
      CsrRow r{csr_col_idx, csr_val, rb, re};
      float value = r.get(feature);
      left = numeric ? (isnan(value) ? default_left : fp32_less(value, split.threshold))
                     : split_left(value, split.threshold, split.default_left, split.split_type,
                                  split.category_begin, split.category_count, categories);
    }
  }
  uint votes = uint(simd_vote::vote_t(simd_ballot(left)));
  return partition_scatter<Plan, 1>(task, segments[task.segment], &row, &votes, cursors, output,
                                    tid, sums, bases);
}

#define PARTITION_CSR_ARGUMENTS \
    device const uint* csr_row_ptr [[buffer(0)]], device const uint* csr_col_idx [[buffer(1)]], \
    device const float* csr_val [[buffer(2)]], device const uint* rows [[buffer(3)]], \
    device const Split* splits [[buffer(4)]], device const PartitionTask* tasks [[buffer(5)]], \
    device const PartitionSegment* segments [[buffer(6)]], device atomic_uint* cursors [[buffer(7)]], \
    device uint* output [[buffer(8)]], device const uint* categories [[buffer(9)]], \
    constant PartitionParams& p [[buffer(10)]]
kernel void partition_two_ended_csr(PARTITION_CSR_ARGUMENTS,
                                    uint block [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint sums[8], bases[2];
  partition_csr_tile<false>(csr_row_ptr, csr_col_idx, csr_val, rows, splits, tasks, segments, cursors,
                            output, categories, block, tid, sums, bases, 0u);
}

kernel void partition_and_plan_csr(PARTITION_CSR_ARGUMENTS,
                                   device uint* offsets [[buffer(11)]],
                                   device const uint* parents [[buffer(12)]],
                                   device HistTask* histogram_tasks [[buffer(13)]],
                                   device HistSubtract* subtraction [[buffer(14)]],
                                   device atomic_uint* arguments [[buffer(15)]],
                                   device uint* fill_nodes [[buffer(16)]],
                                   device atomic_uint* fill_args [[buffer(17)]],
                                   constant HistogramPlanParams& hp [[buffer(18)]],
                                   uint block [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint sums[8], bases[2];
  uint left = partition_csr_tile<true>(csr_row_ptr, csr_col_idx, csr_val, rows, splits, tasks, segments,
                                       cursors, output, categories, block, tid, sums, bases,
                                       (p.padding & kPartitionCsrIndex) ? p.rows : 0u);
  if (left != 0xffffffffu) {
    uint id = tasks[block].segment;
    plan_child_histograms(segments[id], id, left, offsets, parents, histogram_tasks, subtraction,
                          arguments, fill_nodes, fill_args, hp);
  }
}
#undef PARTITION_CSR_ARGUMENTS

kernel void partition_segment_flags_csr(device const uint* csr_row_ptr [[buffer(0)]],
                                        device const uint* csr_col_idx [[buffer(1)]],
                                        device const float* csr_val [[buffer(2)]],
                                        device const uint* rows [[buffer(3)]],
                                        device const Split* splits [[buffer(4)]],
                                        device const PartitionTask* tasks [[buffer(5)]],
                                        device uint* ranks [[buffer(6)]],
                                        device uint* counts [[buffer(7)]],
                                        device const uint* categories [[buffer(8)]],
                                        constant PartitionParams& p [[buffer(9)]],
                                        uint block [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint sums[8];
  PartitionTask task = tasks[block];
  uint index = task.begin + tid;
  bool left = false;
  if (index < task.end) {
    Split split = splits[task.node];
    uint row = rows[index];
    CsrRow r{csr_col_idx, csr_val, csr_row_ptr[row], csr_row_ptr[row + 1]};
    float value = r.get(uint(split.feature));
    left = split_left(value, split.threshold, split.default_left, split.split_type,
                      split.category_begin, split.category_count, categories);
  }
  uint prefix = simd_prefix_exclusive_sum(uint(left));
  uint sum = simd_sum(uint(left));
  if ((tid & 31) == 0) sums[tid / 32] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = 0; i < tid / 32; ++i) prefix += sums[i];
  if (index < task.end) ranks[index] = prefix | (left ? 0x80000000u : 0u);
  if (tid == 255) counts[block] = prefix + uint(left);
}

kernel void partition_atomic_count_csr(device const uint* csr_row_ptr [[buffer(0)]],
                                       device const uint* csr_col_idx [[buffer(1)]],
                                       device const float* csr_val [[buffer(2)]],
                                       device const uint* rows [[buffer(3)]],
                                       device const Split* splits [[buffer(4)]],
                                       device const PartitionTask* tasks [[buffer(5)]],
                                       device uint* ranks [[buffer(6)]],
                                       device atomic_uint* counts [[buffer(7)]],
                                       device const uint* categories [[buffer(8)]],
                                       constant PartitionParams& p [[buffer(9)]],
                                       uint block [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  PartitionTask task = tasks[block];
  uint index = task.begin + tid;
  bool valid = index < task.end, left = false;
  if (valid) {
    Split split = splits[task.node];
    uint row = rows[index];
    CsrRow r{csr_col_idx, csr_val, csr_row_ptr[row], csr_row_ptr[row + 1]};
    float value = r.get(uint(split.feature));
    left = split_left(value, split.threshold, split.default_left, split.split_type,
                      split.category_begin, split.category_count, categories);
    ranks[index] = uint(left);
  }
  if (p.padding) {
    uint sum = simd_sum(uint(valid && left));
    if (simd_is_first() && sum) atomic_fetch_add_explicit(counts + 2 * task.segment, sum, memory_order_relaxed);
  } else if (valid && left) atomic_fetch_add_explicit(counts + 2 * task.segment, 1, memory_order_relaxed);
}

kernel void vector_leaf_sums_csr(device const uint* csr_row_ptr [[buffer(0)]],
                                 device const uint* csr_col_idx [[buffer(1)]],
                                 device const float* csr_val [[buffer(2)]],
                                 device const Node* nodes [[buffer(3)]],
                                 device const uint* categories [[buffer(4)]],
                                 device const long2* gradient [[buffer(5)]],
                                 device atomic_uint* sums [[buffer(6)]],
                                 device const float* category_bounds [[buffer(7)]],
                                 constant VectorLeafParams& p [[buffer(8)]],
                                 uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.rows || id.y >= p.targets) return;
  CsrRow r{csr_col_idx, csr_val, csr_row_ptr[id.x], csr_row_ptr[id.x + 1]};
  uint index = 0;
  Node node = nodes[index];
  while (node.left >= 0) {
    float value = r.get(uint(node.feature));
    bool numeric_category = node.split_type && p.padding;
    bool left = split_left(value, numeric_category ? category_bounds[node.feature] : node.threshold,
                           node.default_left, numeric_category ? 0 : node.split_type,
                           node.category_begin, node.category_count, categories);
    index = left ? uint(node.left) : uint(node.right);
    node = nodes[index];
  }
  auto pair = gradient[ulong(id.y) * p.rows + id.x];
  auto offset = (ulong(index) * p.targets + id.y) * 4;
  add64(sums + offset, pair.x);
  add64(sums + offset + 2, pair.y);
}

// Sparse CSR Prediction, Leaf Index, TreeSHAP & Approximate Contributions.
kernel void predict_csr(device const uint* csr_row_ptr [[buffer(0)]],
                        device const uint* csr_col_idx [[buffer(1)]],
                        device const float* csr_val [[buffer(2)]],
                        device const Node* nodes [[buffer(3)]],
                        device const TreeMeta* trees [[buffer(4)]],
                        device const float* base_score [[buffer(5)]],
                        device const float* base_margin [[buffer(6)]],
                        device float* output [[buffer(7)]],
                        device const uint* categories [[buffer(8)]],
                        device const float* weights [[buffer(9)]],
                        device const float* leaf_weights [[buffer(10)]],
                        device const float* category_bounds [[buffer(11)]],
                        constant PredictParams& p [[buffer(12)]],
                        uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.rows || id.y >= p.groups) return;
  ulong idx = ulong(id.x) * p.groups + id.y;
  float sum = p.has_margin ? base_margin[ulong(id.x) * p.margin_groups + id.y] : base_score[id.y];
  CsrRow row{csr_col_idx, csr_val, csr_row_ptr[id.x], csr_row_ptr[id.x + 1]};
  for (uint t = p.tree_begin; t < p.trees; ++t) {
    TreeMeta tree = trees[t];
    if ((tree.outputs == 1 && tree.group != id.y) || tree.round < p.begin || tree.round >= p.end) continue;
    uint node = leaf_index(row, nodes, tree.begin, categories, p.bin_partition ? category_bounds : nullptr);
    float leaf = tree.outputs > 1 ? leaf_weights[tree.leaf_begin + ulong(nodes[tree.begin + node].right) * tree.outputs + id.y]
                                  : nodes[tree.begin + node].leaf;
    sum += leaf * (p.has_tree_weights ? weights[t] : 1.0f);
  }
  output[idx] = sum;
}

kernel void predict_csr_tree_cached(device const uint* csr_row_ptr [[buffer(0)]],
                                    device const uint* csr_col_idx [[buffer(1)]],
                                    device const float* csr_val [[buffer(2)]],
                                    device const Node* nodes [[buffer(3)]],
                                    device const TreeMeta* trees [[buffer(4)]],
                                    device const float* base_score [[buffer(5)]],
                                    device const float* base_margin [[buffer(6)]],
                                    device float* output [[buffer(7)]],
                                    device const uint* categories [[buffer(8)]],
                                    device const float* weights [[buffer(9)]],
                                    device const float* leaf_weights [[buffer(10)]],
                                    device const float* category_bounds [[buffer(11)]],
                                    constant PredictParams& p [[buffer(12)]],
                                    uint2 block [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup Node s_nodes[256];
  uint row_id = block.x * 256 + tid, group = block.y;
  if (group >= p.groups) return;
  bool valid = row_id < p.rows;
  float sum = valid ? (p.has_margin ? base_margin[ulong(row_id) * p.margin_groups + group] : base_score[group]) : 0.0f;
  CsrRow row{csr_col_idx, csr_val, valid ? csr_row_ptr[row_id] : 0u, valid ? csr_row_ptr[row_id + 1] : 0u};
  device const float* cat_bounds = p.bin_partition ? category_bounds : nullptr;
  for (uint t = p.tree_begin; t < p.trees; ++t) {
    TreeMeta tree = trees[t];
    if ((tree.outputs == 1 && tree.group != group) || tree.round < p.begin || tree.round >= p.end) continue;
    float tw = p.has_tree_weights ? weights[t] : 1.0f;
    if (tree.count <= 256) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid < tree.count) s_nodes[tid] = nodes[tree.begin + tid];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (valid) {
        uint node = leaf_index_tg(row, s_nodes, categories, cat_bounds);
        float leaf = tree.outputs > 1 ? leaf_weights[tree.leaf_begin + ulong(s_nodes[node].right) * tree.outputs + group]
                                      : s_nodes[node].leaf;
        sum += leaf * tw;
      }
    } else if (valid) {
      uint node = leaf_index(row, nodes, tree.begin, categories, cat_bounds);
      float leaf = tree.outputs > 1 ? leaf_weights[tree.leaf_begin + ulong(nodes[tree.begin + node].right) * tree.outputs + group]
                                    : nodes[tree.begin + node].leaf;
      sum += leaf * tw;
    }
  }
  if (valid) output[ulong(row_id) * p.groups + group] = sum;
}

kernel void predict_leaf_csr(device const uint* csr_row_ptr [[buffer(0)]],
                             device const uint* csr_col_idx [[buffer(1)]],
                             device const float* csr_val [[buffer(2)]],
                             device const Node* nodes [[buffer(3)]],
                             device const TreeMeta* trees [[buffer(4)]],
                             device float* output [[buffer(5)]],
                             device const uint* categories [[buffer(6)]],
                             constant PredictParams& p [[buffer(7)]],
                             uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.rows || id.y >= p.trees) return;
  TreeMeta tree = trees[id.y];
  CsrRow row{csr_col_idx, csr_val, csr_row_ptr[id.x], csr_row_ptr[id.x + 1]};
  output[ulong(id.x) * p.trees + id.y] = float(leaf_index(row, nodes, tree.begin, categories));
}

kernel void shap_contributions_csr(device const uint* csr_row_ptr [[buffer(0)]],
                                   device const uint* csr_col_idx [[buffer(1)]],
                                   device const float* csr_val [[buffer(2)]],
                                   device const ShapPath* paths [[buffer(3)]],
                                   device const ShapLeaf* leaves [[buffer(4)]],
                                   device const float* base [[buffer(5)]],
                                   device const float* margin [[buffer(6)]],
                                   device float* output [[buffer(7)]],
                                   device const uint* categories [[buffer(8)]],
                                   device const float* weights [[buffer(9)]],
                                   constant PredictParams& p [[buffer(10)]],
                                   uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.rows || id.y >= p.groups) return;
  bool interactions = p.type == 4;
  ulong columns = ulong(p.cols) + 1;
  ulong elements = interactions ? columns * columns : columns;
  ulong offset = (ulong(id.x) * p.groups + id.y) * elements;
  for (ulong i = 0; i < elements; ++i) output[offset + i] = 0;
  float bias = p.has_margin ? margin[ulong(id.x) * p.groups + id.y] : base[id.y];
  CsrRow row{csr_col_idx, csr_val, csr_row_ptr[id.x], csr_row_ptr[id.x + 1]};
  for (uint leaf_id = 0; leaf_id < p.trees; ++leaf_id) {
    ShapLeaf leaf = leaves[leaf_id];
    if (leaf.group != id.y || leaf.round < p.begin || leaf.round >= p.end) continue;
    float weight = p.has_tree_weights ? weights[leaf.tree] : 1.0f;
    bias += leaf.expectation * weight;
    eval_shap_leaf_global(row, leaf, weight, interactions, columns, paths, categories, output + offset, p.bin_partition != 0);
  }
  output[offset + elements - 1] = bias;
}

kernel void shap_contributions_csr_fast(device const uint* csr_row_ptr [[buffer(0)]],
                                        device const uint* csr_col_idx [[buffer(1)]],
                                        device const float* csr_val [[buffer(2)]],
                                        device const ShapPath* paths [[buffer(3)]],
                                        device const ShapLeaf* leaves [[buffer(4)]],
                                        device const float* base [[buffer(5)]],
                                        device const float* margin [[buffer(6)]],
                                        device float* output [[buffer(7)]],
                                        device const uint* categories [[buffer(8)]],
                                        device const float* weights [[buffer(9)]],
                                        constant PredictParams& p [[buffer(10)]],
                                        uint2 block [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_threadgroup]]) {
  threadgroup float s_x[32][33];
  threadgroup float s_out[32][33];
  uint base_row = block.x * 32, group = block.y;
  if (group >= p.groups || base_row >= p.rows) return;
  uint valid_rows = min(32u, p.rows - base_row);
  if (lane < valid_rows) {
    uint row_id = base_row + lane;
    for (uint c = 0; c < p.cols; ++c) {
      s_x[lane][c] = NAN;
      s_out[lane][c] = 0.0f;
    }
    uint beg = csr_row_ptr[row_id], end = csr_row_ptr[row_id + 1];
    for (uint e = beg; e < end; ++e) {
      uint col = csr_col_idx[e];
      if (col < p.cols) s_x[lane][col] = csr_val[e];
    }
    float bias = p.has_margin ? margin[ulong(row_id) * p.groups + group] : base[group];
    SramRow row_view{s_x[lane]};
    for (uint leaf_id = 0; leaf_id < p.trees; ++leaf_id) {
      ShapLeaf leaf = leaves[leaf_id];
      if (leaf.group != group || leaf.round < p.begin || leaf.round >= p.end) continue;
      float weight = p.has_tree_weights ? weights[leaf.tree] : 1.0f;
      bias += leaf.expectation * weight;
      eval_shap_leaf_sram(row_view, leaf, weight, paths, categories, s_out[lane]);
    }
    s_out[lane][p.cols] = bias;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0; r < valid_rows; ++r) {
    ulong offset = (ulong(base_row + r) * p.groups + group) * (ulong(p.cols) + 1);
    if (lane < p.cols) output[offset + lane] = s_out[r][lane];
    if (lane == 0) output[offset + p.cols] = s_out[r][p.cols];
  }
}

kernel void approximate_contributions_csr(device const uint* csr_row_ptr [[buffer(0)]],
                                          device const uint* csr_col_idx [[buffer(1)]],
                                          device const float* csr_val [[buffer(2)]],
                                          device const Node* nodes [[buffer(3)]],
                                          device const TreeMeta* trees [[buffer(4)]],
                                          device const float* means [[buffer(5)]],
                                          device const float* base [[buffer(6)]],
                                          device const float* margin [[buffer(7)]],
                                          device float* output [[buffer(8)]],
                                          device const uint* categories [[buffer(9)]],
                                          device const float* weights [[buffer(10)]],
                                          constant PredictParams& p [[buffer(11)]],
                                          uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.rows || id.y >= p.groups) return;
  ulong elements = ulong(p.cols) + 1;
  ulong offset = (ulong(id.x) * p.groups + id.y) * elements;
  for (ulong i = 0; i < elements; ++i) output[offset + i] = 0;
  float bias = p.has_margin ? margin[ulong(id.x) * p.groups + id.y] : base[id.y];
  CsrRow row{csr_col_idx, csr_val, csr_row_ptr[id.x], csr_row_ptr[id.x + 1]};
  for (uint t = 0; t < p.trees; ++t) {
    TreeMeta tree = trees[t];
    if (tree.group != id.y || tree.round < p.begin || tree.round >= p.end) continue;
    uint index = 0;
    float weight = p.has_tree_weights ? weights[t] : 1.0f;
    bias += means[tree.begin] * weight;
    while (nodes[tree.begin + index].left >= 0) {
      Node node = nodes[tree.begin + index];
      float value = row.get(uint(node.feature));
      bool left = split_left(value, node.threshold, node.default_left, node.split_type,
                             node.category_begin, node.category_count, categories);
      uint next = uint(left ? node.left : node.right);
      output[offset + uint(node.feature)] += (means[tree.begin + next] - means[tree.begin + index]) * weight;
      index = next;
    }
  }
  output[offset + elements - 1] = bias;
}

// Sparse CSC/CSR gblinear kernels (O(nnz) instead of O(rows * cols)).
kernel void linear_partial_csc(device const uint* csc_col_ptr [[buffer(0)]],
                               device const uint* csc_row_idx [[buffer(1)]],
                               device const float* csc_val [[buffer(2)]],
                               device const Pair* gradient [[buffer(3)]],
                               device SurvivalSum* partial [[buffer(4)]],
                               device const uint* feature_order [[buffer(5)]],
                               constant LinearParams& p [[buffer(6)]],
                               uint2 block [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  #pragma clang fp contract(off)
  threadgroup SurvivalSum scratch[256];
  uint feature = (p.all_features & 1u) ? block.y : ((p.all_features & 2u) ? feature_order[ulong(p.group) * p.cols + p.feature] : p.feature);
  uint tile_rows = (p.has_weight >> 1) ? (p.has_weight >> 1) : kLinearRowsPerTile;
  bool bias = feature == p.cols;
  auto sum = survival_zero();
  if (bias) {
    ulong end = min(ulong(p.rows), (ulong(block.x) + 1) * tile_rows);
    for (ulong row = ulong(block.x) * tile_rows + tid; row < end; row += 256) {
      auto pair = gradient[row * p.groups + p.group];
      if (pair.h >= 0) sum = sum + SurvivalSum{sr(pair.g), sr(pair.h)};
    }
  } else {
    uint col_begin = csc_col_ptr[feature], col_end = csc_col_ptr[feature + 1];
    uint col_len = col_end - col_begin;
    ulong end = min(ulong(col_len), (ulong(block.x) + 1) * tile_rows);
    for (ulong k = ulong(block.x) * tile_rows + tid; k < end; k += 256) {
      uint row = csc_row_idx[col_begin + k];
      float value = csc_val[col_begin + k];
      auto pair = gradient[ulong(row) * p.groups + p.group];
      if (isnan(value) || pair.h < 0) continue;
      float g = pair.g * value, h = (pair.h * value) * value;
      sum = sum + SurvivalSum{sr(g), sr(h)};
    }
  }
  auto total = survival_block_reduce(sum, scratch, tid);
  if (!tid) partial[ulong(block.y) * p.tiles + block.x] = total;
}

kernel void linear_residual_csc(device const uint* csc_col_ptr [[buffer(0)]],
                                device const uint* csc_row_idx [[buffer(1)]],
                                device const float* csc_val [[buffer(2)]],
                                device Pair* gradient [[buffer(3)]],
                                device const LinearUpdate* update [[buffer(4)]],
                                constant LinearParams& p [[buffer(5)]],
                                uint idx [[thread_position_in_grid]]) {
  #pragma clang fp contract(off)
  if (update->value == 0) return;
  if (update->feature == p.cols) {
    if (idx >= p.rows) return;
    ulong index = ulong(idx) * p.groups + p.group;
    auto pair = gradient[index];
    if (pair.h < 0) return;
    gradient[index].g = pair.g + pair.h * update->value;
  } else {
    uint begin = csc_col_ptr[update->feature], end = csc_col_ptr[update->feature + 1];
    if (idx >= end - begin) return;
    uint row = csc_row_idx[begin + idx];
    float value = csc_val[begin + idx];
    if (isnan(value)) return;
    ulong index = ulong(row) * p.groups + p.group;
    auto pair = gradient[index];
    if (pair.h < 0) return;
    gradient[index].g = pair.g + (pair.h * value) * update->value;
  }
}

kernel void linear_coord_fused_csc(device const uint* csc_col_ptr [[buffer(0)]],
                                   device const uint* csc_row_idx [[buffer(1)]],
                                   device const float* csc_val [[buffer(2)]],
                                   device Pair* gradient [[buffer(3)]],
                                   device float* weights [[buffer(4)]],
                                   device const SurvivalReal* mass [[buffer(5)]],
                                   device const uint* feature_order [[buffer(6)]],
                                   constant LinearParams& p [[buffer(7)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  #pragma clang fp contract(off)
  threadgroup SurvivalSum scratch[256];
  threadgroup float s_dw;
  if (group >= p.groups) return;
  float alpha = extended_result(sr(p.reg_alpha) * mass[0]);
  float lambda = extended_result(sr(p.reg_lambda) * mass[0]);
  uint steps = p.feature;
  for (uint step = 0; step < steps; ++step) {
    uint feature = feature_order[ulong(group) * p.cols + step];
    uint begin = csc_col_ptr[feature], end = csc_col_ptr[feature + 1];
    auto sum = survival_zero();
    for (uint e = begin + tid; e < end; e += 256) {
      float value = csc_val[e];
      uint row = csc_row_idx[e];
      auto pair = gradient[ulong(row) * p.groups + group];
      if (isnan(value) || pair.h < 0) continue;
      float g = pair.g * value, h = (pair.h * value) * value;
      sum = sum + SurvivalSum{sr(g), sr(h)};
    }
    auto total = survival_block_reduce(sum, scratch, tid);
    if (!tid) {
      ulong w_idx = ulong(feature) * p.groups + group;
      auto delta = linear_delta(total, weights[w_idx], alpha, lambda);
      float dw = extended_result(sr(p.learning_rate) * delta);
      weights[w_idx] += dw;
      s_dw = dw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float dw = s_dw;
    if (dw != 0) {
      for (uint e = begin + tid; e < end; e += 256) {
        float value = csc_val[e];
        if (isnan(value)) continue;
        ulong idx = ulong(csc_row_idx[e]) * p.groups + group;
        auto pair = gradient[idx];
        if (pair.h < 0) continue;
        gradient[idx].g = pair.g + (pair.h * value) * dw;
      }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }
}

kernel void linear_predict_csr(device const uint* csr_row_ptr [[buffer(0)]],
                               device const uint* csr_col_idx [[buffer(1)]],
                               device const float* csr_val [[buffer(2)]],
                               device const float* weights [[buffer(3)]],
                               device const float* base [[buffer(4)]],
                               device const float* margins [[buffer(5)]],
                               device float* output [[buffer(6)]],
                               constant PredictParams& p [[buffer(7)]],
                               uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.rows) return;
  ulong index = ulong(id.x) * p.groups + id.y;
  float bias = weights[ulong(p.trees) * p.groups + id.y] + (p.has_margin ? margins[index] : base[0]);
  uint begin = csr_row_ptr[id.x], end = csr_row_ptr[id.x + 1];
  if (p.type == 2 || p.type == 3) {
    ulong base_out = index * (ulong(p.trees) + 1);
    for (uint f = 0; f < p.trees; ++f) output[base_out + f] = 0;
    for (uint e = begin; e < end; ++e) {
      uint f = csr_col_idx[e];
      if (f < p.trees) {
        float value = csr_val[e];
        if (!isnan(value)) output[base_out + f] = value * weights[ulong(f) * p.groups + id.y];
      }
    }
    output[base_out + p.trees] = bias;
  } else {
    float sum = bias;
    for (uint e = begin; e < end; ++e) {
      uint f = csr_col_idx[e];
      if (f < p.cols) {
        float value = csr_val[e];
        if (!isnan(value)) sum = fma(value, weights[ulong(f) * p.groups + id.y], sum);
      }
    }
    output[index] = sum;
  }
}
