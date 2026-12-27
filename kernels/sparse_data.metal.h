// Native Metal 3.1 Sparse Data Pipeline: CSR/CSC/COO canonicalization,
// GPU prefix sums, CSR->CSC transpose, CSC quantile input queues, and CSR slicing.

kernel void sparse_prefix_tiles(device const uint* counts [[buffer(0)]],
                                device uint* offsets [[buffer(1)]],
                                device uint* tile_sums [[buffer(2)]],
                                constant uint& n [[buffer(3)]],
                                uint block [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint warp_sums[8];
  uint base = block * 1024;
  uint vals[4];
  uint thread_sum = 0;
  for (uint i = 0; i < 4; ++i) {
    uint idx = base + tid * 4 + i;
    vals[i] = idx < n ? counts[idx] : 0u;
    thread_sum += vals[i];
  }
  uint warp_excl = simd_prefix_exclusive_sum(thread_sum);
  uint warp_tot = simd_sum(thread_sum);
  if ((tid & 31u) == 0u) warp_sums[tid >> 5] = warp_tot;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint block_excl = 0;
  uint block_tot = 0;
  for (uint w = 0; w < 8; ++w) {
    if (w < (tid >> 5)) block_excl += warp_sums[w];
    block_tot += warp_sums[w];
  }
  uint running = block_excl + warp_excl;
  for (uint i = 0; i < 4; ++i) {
    uint idx = base + tid * 4 + i;
    if (idx < n) offsets[idx] = running;
    running += vals[i];
  }
  if (tid == 0) {
    tile_sums[block] = block_tot;
    if (n <= 1024 && block == 0) offsets[n] = block_tot;
  }
}

kernel void sparse_prefix_add(device uint* offsets [[buffer(0)]],
                              device const uint* tile_offsets [[buffer(1)]],
                              device const uint* tile_totals [[buffer(2)]],
                              constant uint& n [[buffer(3)]],
                              uint block [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  uint add = tile_offsets[block];
  uint base = block * 1024;
  for (uint i = 0; i < 4; ++i) {
    uint idx = base + tid * 4 + i;
    if (idx < n) offsets[idx] += add;
  }
  uint tiles = (n + 1023u) / 1024u;
  if (block + 1 == tiles && tid == 0) {
    offsets[n] = add + tile_totals[block];
  }
}

kernel void sparse_count_csr(device const uint* in_row_ptr [[buffer(0)]],
                             device const uint* in_col_idx [[buffer(1)]],
                             device const float* in_val [[buffer(2)]],
                             device uint* row_counts [[buffer(3)]],
                             device uchar* row_dirty [[buffer(4)]],
                             device atomic_uint* flags [[buffer(5)]],
                             constant SparseParams& p [[buffer(6)]],
                             uint id [[thread_position_in_grid]]) {
  bool parallel = p.flags & kSparseParallelRows;
  uint row = parallel ? id >> 5 : id;
  if (row >= p.rows) return;
  uint lane = parallel ? id & 31u : 0u;
  uint begin = in_row_ptr[row], end = in_row_ptr[row + 1];
  if (begin > end || end > p.nnz) {
    if (lane) return;
    atomic_fetch_or_explicit(flags, 1u, memory_order_relaxed);
    row_counts[row] = 0;
    row_dirty[row] = 0;
    return;
  }
  uint valid = 0;
  bool dirty = false;
  bool have_prev = false;
  uint prev_col = 0;
  for (uint i = begin + lane; i < end; i += parallel ? 32 : 1) {
    uint col = in_col_idx[i];
    // Testing all adjacent indices is conservative when some entries
    // will be filtered. Every retained inversion still has a witness.
    if (parallel && i > begin && col <= in_col_idx[i - 1]) dirty = true;
    if (col >= p.cols) {
      atomic_fetch_or_explicit(flags, 2u, memory_order_relaxed);
      continue;
    }
    float val = in_val[i];
    if (!isnan(val) && !fp32_equal(val, p.missing)) {
      if (isinf(val)) atomic_fetch_or_explicit(flags, 4u, memory_order_relaxed);
      if (!parallel && have_prev && col <= prev_col) dirty = true;
      prev_col = col;
      have_prev = true;
      ++valid;
    }
  }
  if (parallel) {
    valid = simd_sum(valid);
    dirty = simd_any(dirty);
    if (lane) return;
  }
  row_counts[row] = valid;
  row_dirty[row] = uchar(dirty);
  if (dirty) atomic_fetch_or_explicit(flags + 1, 1u, memory_order_relaxed);
}

kernel void sparse_compact_csr(device const uint* in_row_ptr [[buffer(0)]],
                               device const uint* in_col_idx [[buffer(1)]],
                               device const float* in_val [[buffer(2)]],
                               device const uint* out_row_ptr [[buffer(3)]],
                               device uint* out_col_idx [[buffer(4)]],
                               device float* out_val [[buffer(5)]],
                               constant SparseParams& p [[buffer(6)]],
                               uint id [[thread_position_in_grid]]) {
  bool parallel = p.flags & kSparseParallelRows;
  uint row = parallel ? id >> 5 : id;
  if (row >= p.rows) return;
  uint lane = parallel ? id & 31u : 0u;
  uint begin = in_row_ptr[row], end = in_row_ptr[row + 1];
  uint dst = out_row_ptr[row];
  if (parallel) {
    for (uint base = begin; base < end; base += 32) {
      uint i = base + lane;
      float val = i < end ? in_val[i] : NAN;
      uint keep = !isnan(val) && !fp32_equal(val, p.missing);
      uint offset = simd_prefix_exclusive_sum(keep);
      if (keep) {
        out_col_idx[dst + offset] = in_col_idx[i];
        out_val[dst + offset] = val;
      }
      dst += simd_sum(keep);
    }
    return;
  }
  for (uint i = begin; i < end; ++i) {
    float val = in_val[i];
    if (!isnan(val) && !fp32_equal(val, p.missing)) {
      out_col_idx[dst] = in_col_idx[i];
      out_val[dst] = val;
      ++dst;
    }
  }
}

kernel void sparse_sort_dedup_rows(device const uint* row_ptr [[buffer(0)]],
                                   device const uchar* row_dirty [[buffer(1)]],
                                   device uint* col_idx [[buffer(2)]],
                                   device float* val [[buffer(3)]],
                                   device uint* orig_pos [[buffer(4)]],
                                   device uint* new_counts [[buffer(5)]],
                                   device atomic_uint* has_dups [[buffer(6)]],
                                   constant SparseParams& p [[buffer(7)]],
                                   uint row [[thread_position_in_grid]]) {
  if (row >= p.rows) return;
  uint begin = row_ptr[row], end = row_ptr[row + 1];
  uint len = end - begin;
  if (!row_dirty[row] || len <= 1) {
    new_counts[row] = len;
    return;
  }
  for (uint i = 0; i < len; ++i) orig_pos[begin + i] = i;
  // Shell sort by (col_idx, orig_pos) so duplicate columns preserve exact input order.
  for (uint gap = len >> 1; gap > 0; gap >>= 1) {
    for (uint i = gap; i < len; ++i) {
      uint kc = col_idx[begin + i];
      uint kp = orig_pos[begin + i];
      float kv = val[begin + i];
      uint j = i;
      while (j >= gap) {
        uint pc = col_idx[begin + j - gap];
        uint pp = orig_pos[begin + j - gap];
        if (pc < kc || (pc == kc && pp < kp)) break;
        col_idx[begin + j] = pc;
        orig_pos[begin + j] = pp;
        val[begin + j] = val[begin + j - gap];
        j -= gap;
      }
      col_idx[begin + j] = kc;
      orig_pos[begin + j] = kp;
      val[begin + j] = kv;
    }
  }
  // Deduplicate keeping the LAST occurrence per column (matching dense last-write-wins).
  uint write = 0;
  for (uint i = 0; i < len; ++i) {
    if (i + 1 == len || col_idx[begin + i] != col_idx[begin + i + 1]) {
      col_idx[begin + write] = col_idx[begin + i];
      val[begin + write] = val[begin + i];
      ++write;
    }
  }
  new_counts[row] = write;
  if (write < len) atomic_store_explicit(has_dups, 1u, memory_order_relaxed);
}

kernel void sparse_recompact_csr(device const uint* old_row_ptr [[buffer(0)]],
                                 device const uint* old_col_idx [[buffer(1)]],
                                 device const float* old_val [[buffer(2)]],
                                 device const uint* new_row_ptr [[buffer(3)]],
                                 device uint* new_col_idx [[buffer(4)]],
                                 device float* new_val [[buffer(5)]],
                                 constant SparseParams& p [[buffer(6)]],
                                 uint row [[thread_position_in_grid]]) {
  if (row >= p.rows) return;
  uint src = old_row_ptr[row];
  uint dst = new_row_ptr[row];
  uint len = new_row_ptr[row + 1] - dst;
  for (uint i = 0; i < len; ++i) {
    new_col_idx[dst + i] = old_col_idx[src + i];
    new_val[dst + i] = old_val[src + i];
  }
}

// Direct GPU COO validation, row counting, scatter, and duplicate summation into CSR.
kernel void sparse_coo_count_rows(device const uint* coo_row [[buffer(0)]],
                                  device const uint* coo_col [[buffer(1)]],
                                  device const float* coo_val [[buffer(2)]],
                                  device atomic_uint* row_counts [[buffer(3)]],
                                  device atomic_uint* flags [[buffer(4)]],
                                  constant SparseParams& p [[buffer(5)]],
                                  uint idx [[thread_position_in_grid]]) {
  if (idx >= p.nnz) return;
  uint r = coo_row[idx], c = coo_col[idx];
  if (r >= p.rows || c >= p.cols) {
    atomic_fetch_or_explicit(flags, 2u, memory_order_relaxed);
    return;
  }
  (void)coo_val;
  atomic_fetch_add_explicit(row_counts + r, 1u, memory_order_relaxed);
}

kernel void sparse_coo_scatter_csr(device const uint* coo_row [[buffer(0)]],
                                   device const uint* coo_col [[buffer(1)]],
                                   device const float* coo_val [[buffer(2)]],
                                   device atomic_uint* cursors [[buffer(3)]],
                                   device uint* csr_col [[buffer(4)]],
                                   device float* csr_val [[buffer(5)]],
                                   device uint* csr_orig [[buffer(6)]],
                                   constant SparseParams& p [[buffer(7)]],
                                   uint idx [[thread_position_in_grid]]) {
  if (idx >= p.nnz) return;
  uint r = coo_row[idx], c = coo_col[idx];
  uint pos = atomic_fetch_add_explicit(cursors + r, 1u, memory_order_relaxed);
  csr_col[pos] = c;
  csr_val[pos] = coo_val[idx];
  csr_orig[pos] = idx;
}

kernel void sparse_coo_sort_dedup_rows(device const uint* row_ptr [[buffer(0)]],
                                       device uint* col_idx [[buffer(1)]],
                                       device float* val [[buffer(2)]],
                                       device uint* orig_pos [[buffer(3)]],
                                       device uint* new_counts [[buffer(4)]],
                                       device atomic_uint* has_dups [[buffer(5)]],
                                       constant SparseParams& p [[buffer(6)]],
                                       uint row [[thread_position_in_grid]]) {
  if (row >= p.rows) return;
  uint begin = row_ptr[row], end = row_ptr[row + 1];
  uint len = end - begin;
  if (len == 0) {
    new_counts[row] = 0;
    return;
  }
  for (uint gap = len >> 1; gap > 0; gap >>= 1) {
    for (uint i = gap; i < len; ++i) {
      uint kc = col_idx[begin + i];
      uint kp = orig_pos[begin + i];
      float kv = val[begin + i];
      uint j = i;
      while (j >= gap) {
        uint pc = col_idx[begin + j - gap];
        uint pp = orig_pos[begin + j - gap];
        if (pc < kc || (pc == kc && pp < kp)) break;
        col_idx[begin + j] = pc;
        orig_pos[begin + j] = pp;
        val[begin + j] = val[begin + j - gap];
        j -= gap;
      }
      col_idx[begin + j] = kc;
      orig_pos[begin + j] = kp;
      val[begin + j] = kv;
    }
  }
  uint write = 0;
  float acc = 0.0f;
  bool has_acc = false;
  for (uint i = 0; i < len; ++i) {
    acc = has_acc ? (acc + val[begin + i]) : val[begin + i];
    has_acc = true;
    if (i + 1 == len || col_idx[begin + i] != col_idx[begin + i + 1]) {
      if (!isnan(acc) && !fp32_equal(acc, p.missing)) {
        if (isinf(acc)) atomic_fetch_or_explicit(has_dups, 4u, memory_order_relaxed);
        col_idx[begin + write] = col_idx[begin + i];
        val[begin + write] = acc;
        ++write;
      }
      has_acc = false;
    }
  }
  new_counts[row] = write;
  if (write < len) atomic_fetch_or_explicit(has_dups, 1u, memory_order_relaxed);
}

// GPU CSR -> CSC Transpose (with deterministic ascending row order per column).
kernel void csr_to_csc_counts(device const uint* csr_col_idx [[buffer(0)]],
                              device atomic_uint* col_counts [[buffer(1)]],
                              constant SparseParams& p [[buffer(2)]],
                              uint e [[thread_position_in_grid]]) {
  if (e >= p.nnz) return;
  atomic_fetch_add_explicit(col_counts + csr_col_idx[e], 1u, memory_order_relaxed);
}

kernel void csr_to_csc_init_cursors(device const uint* csc_col_ptr [[buffer(0)]],
                                    device uint* cursors [[buffer(1)]],
                                    device atomic_uint* max_col_len [[buffer(2)]],
                                    constant uint& cols [[buffer(3)]],
                                    uint col [[thread_position_in_grid]]) {
  if (col >= cols) return;
  uint begin = csc_col_ptr[col], end = csc_col_ptr[col + 1];
  cursors[col] = begin;
  uint len = end - begin;
  uint m = simd_max(len);
  if (simd_is_first() && m > 0) atomic_fetch_max_explicit(max_col_len, m, memory_order_relaxed);
}

kernel void csr_to_csc_scatter(device const uint* csr_row_ptr [[buffer(0)]],
                               device const uint* csr_col_idx [[buffer(1)]],
                               device const float* csr_val [[buffer(2)]],
                               device atomic_uint* cursors [[buffer(3)]],
                               device uint* csc_row_idx [[buffer(4)]],
                               device float* csc_val [[buffer(5)]],
                               constant SparseParams& p [[buffer(6)]],
                               uint block [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  bool parallel = p.flags & kSparseParallelRows;
  uint row = parallel ? block : block * 256 + tid;
  if (row >= p.rows) return;
  uint begin = csr_row_ptr[row], end = csr_row_ptr[row + 1];
  for (uint e = begin + (parallel ? tid : 0); e < end; e += parallel ? 256 : 1) {
    uint col = csr_col_idx[e];
    uint pos = atomic_fetch_add_explicit(cursors + col, 1u, memory_order_relaxed);
    csc_row_idx[pos] = row;
    csc_val[pos] = csr_val[e];
  }
}

kernel void csc_sort_small_columns(device const uint* csc_col_ptr [[buffer(0)]],
                                   device uint* csc_row_idx [[buffer(1)]],
                                   device float* csc_val [[buffer(2)]],
                                   constant uint& cols [[buffer(3)]],
                                   uint block [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  // Canonical CSR has at most one entry per row and column. The row
  // index therefore suffices as the sort key, including explicit zeros.
  uint col = block * 8u + tid / 32u, lane = tid & 31u;
  if (col >= cols) return;
  uint begin = csc_col_ptr[col], len = csc_col_ptr[col + 1] - begin;
  if (len <= 1 || len > 32) return;
  uint2 value = lane < len ? uint2(csc_row_idx[begin + lane], as_type<uint>(csc_val[begin + lane]))
                           : uint2(0xffffffffu, 0u);
  for (uint k = 2; k <= 32; k <<= 1) for (uint j = k >> 1; j; j >>= 1) {
    uint2 peer = simd_shuffle_xor(value, ushort(j));
    bool take_min = ((lane & k) == 0) == ((lane & j) == 0);
    if (take_min ? peer.x < value.x : peer.x > value.x) value = peer;
  }
  if (lane < len) {
    csc_row_idx[begin + lane] = value.x;
    csc_val[begin + lane] = as_type<float>(value.y);
  }
}

// Longer columns require max(ceil(log2(len)) - 8, 0) merges. Start
// odd-length sequences in scratch so the last pass lands in CSC.
kernel void csc_sort_blocks_256(device uint* row_idx [[buffer(0)]],
                                device float* val [[buffer(1)]],
                                device uint* tmp_row [[buffer(2)]],
                                device float* tmp_val [[buffer(3)]],
                                device const CscSortTile* tiles [[buffer(4)]],
                                uint block [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  CscSortTile p = tiles[block];
  threadgroup uint2 values[256];
  uint idx = p.offset + tid;
  uint2 value = idx < p.len ? uint2(row_idx[p.begin + idx], as_type<uint>(val[p.begin + idx])) :
                              uint2(0xffffffffu, 0u);
  for (uint k = 2; k <= 256; k <<= 1) for (uint j = k >> 1; j; j >>= 1) {
    uint2 peer = bitonic_peer(value, values, tid, j);
    bool take_min = ((tid & k) == 0) == ((tid & j) == 0);
    if (take_min ? peer.x < value.x : peer.x > value.x) value = peer;
  }
  if (idx < p.len) {
    bool odd = p.len > 256 && (clz(p.len - 1u) & 1u);
    uint dest = (odd ? p.scratch : p.begin) + idx;
    (odd ? tmp_row : row_idx)[dest] = value.x;
    (odd ? tmp_val : val)[dest] = as_type<float>(value.y);
  }
}

kernel void csc_merge_pass(device uint* row_idx [[buffer(0)]],
                           device float* val [[buffer(1)]],
                           device uint* tmp_row [[buffer(2)]],
                           device float* tmp_val [[buffer(3)]],
                           device const CscSortTile* tiles [[buffer(4)]],
                           constant uint& width [[buffer(5)]],
                           uint block [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  CscSortTile p = tiles[block];
  uint pos = p.offset + tid;
  if (pos >= p.len || width >= p.len) return;
  bool from_tmp = (clz(p.len - 1u) ^ ctz(width)) & 1u;
  device const uint* in_row = from_tmp ? tmp_row + p.scratch : row_idx + p.begin;
  device const float* in_val = from_tmp ? tmp_val + p.scratch : val + p.begin;
  device uint* out_row = from_tmp ? row_idx + p.begin : tmp_row + p.scratch;
  device float* out_val = from_tmp ? val + p.begin : tmp_val + p.scratch;
  uint pair_base = pos & ~(2u * width - 1u);
  uint mid = pair_base + min(width, p.len - pair_base);
  uint end = mid + min(width, p.len - mid);
  if (mid >= end) {
    out_row[pos] = in_row[pos];
    out_val[pos] = in_val[pos];
    return;
  }
  uint local = pos - pair_base;
  uint len_a = mid - pair_base, len_b = end - mid;
  uint lo = local > len_b ? local - len_b : 0u;
  uint hi = min(local, len_a);
  while (lo < hi) {
    uint i = lo + ((hi - lo) >> 1);
    uint j = local - i;
    if (j > 0 && i < len_a && in_row[mid + j - 1] > in_row[pair_base + i]) {
      lo = i + 1;
    } else {
      hi = i;
    }
  }
  uint i = lo, j = local - lo;
  bool take_a = j >= len_b || (i < len_a && in_row[pair_base + i] < in_row[mid + j]);
  uint src = (take_a ? pair_base + i : mid + j);
  out_row[pos] = in_row[src];
  out_val[pos] = in_val[src];
}

// Categorical validation & bin counts on CSR nonzeros.
kernel void category_statistics_csr(device const uint* csr_col_idx [[buffer(0)]],
                                    device const float* csr_val [[buffer(1)]],
                                    device const uchar* categorical [[buffer(2)]],
                                    device atomic_uint* counts [[buffer(3)]],
                                    device atomic_uint* invalid [[buffer(4)]],
                                    constant SparseParams& p [[buffer(5)]],
                                    uint e [[thread_position_in_grid]]) {
  if (e >= p.nnz) return;
  uint col = csr_col_idx[e];
  if (!categorical[col]) return;
  float value = csr_val[e];
  bool bad = !isnan(value) && (fp32_less(value, 0) || value >= 16777216.0f);
  if (bad) {
    atomic_store_explicit(invalid, 1u, memory_order_relaxed);
  } else if (!isnan(value)) {
    atomic_fetch_max_explicit(counts + col, uint(value) + 1u, memory_order_relaxed);
  }
}

// Quantize CSR values directly into compact csr_bins (nnz entries, no rows * cols dense allocation).
kernel void sparse_quantize_csr(device const uint* csr_col_idx [[buffer(0)]],
                                device const float* csr_val [[buffer(1)]],
                                device const float* cuts [[buffer(2)]],
                                device const uint* counts [[buffer(3)]],
                                device ushort* csr_bins [[buffer(4)]],
                                device const uchar* categorical [[buffer(5)]],
                                constant SparseParams& p [[buffer(6)]],
                                uint e [[thread_position_in_grid]]) {
  if (e >= p.nnz) return;
  uint col = csr_col_idx[e];
  uint bin = quantize_bin(csr_val[e], cuts + ulong(col) * p.bins, counts[col], categorical[col] != 0);
  store_bin(csr_bins, e, bin, p.bins);
}

// Decode quantized CSR bins back into CSR values (for QuantileDMatrix on sparse storage).
kernel void sparse_decode_quantiles_csr(device const uint* csr_col_idx [[buffer(0)]],
                                        device const ushort* csr_bins [[buffer(1)]],
                                        device const float* cuts [[buffer(2)]],
                                        device const uchar* categorical [[buffer(3)]],
                                        device float* out_val [[buffer(4)]],
                                        constant QuantileValueParams& p [[buffer(5)]],
                                        uint e [[thread_position_in_grid]]) {
  // Note: p.rows carries nnz in this call.
  if (e >= p.rows) return;
  uint column = csr_col_idx[e];
  uint bin = load_bin(csr_bins, e, p.bins);
  float value = NAN;
  if (bin != 0xffffffffu) {
    auto feature_cuts = cuts + ulong(column) * p.bins;
    if (categorical[column] && !p.numeric_only) value = feature_cuts[bin];
    else if (bin) value = feature_cuts[bin - 1];
    else value = p.representative ? fp32_next_down(feature_cuts[0]) : -INFINITY;
  }
  out_val[e] = value;
}

// Lazy fallback materialization (ONLY for legacy callers like refresh updater).
kernel void sparse_fill_nan(device float* dense [[buffer(0)]],
                            constant ulong& total [[buffer(1)]],
                            uint idx [[thread_position_in_grid]]) {
  if (ulong(idx) < total) dense[idx] = NAN;
}

// sparse_fill_nan initializes every slot to NAN. An exchange both
// writes the value and detects duplicates without racing another row.
// The host discards the whole result on collision or invalid input.
kernel void sparse_materialize_checked(device const uint* ptr [[buffer(0)]],
                                       device const uint* idx [[buffer(1)]],
                                       device const float* values [[buffer(2)]],
                                       device atomic_uint* invalid [[buffer(3)]],
                                       device atomic_uint* output [[buffer(4)]],
                                       constant SparseParams& p [[buffer(5)]],
                                       uint block [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  bool parallel = p.flags & kSparseParallelRows;
  bool coo = p.flags & kSparseCoordinate;
  uint id = parallel ? block : block * 256u + tid;
  if (id >= (coo ? p.nnz : p.rows)) return;
  uint row = coo ? ptr[id] : id;
  uint begin = coo ? id : ptr[id], end = coo ? id + 1u : ptr[id + 1];
  if (row >= p.rows || begin > end || end > p.nnz) {
    atomic_store_explicit(invalid, 1u, memory_order_relaxed);
    return;
  }
  for (uint i = begin + (parallel ? tid : 0u); i < end; i += parallel ? 256u : 1u) {
    uint col = idx[i];
    float v = values[i];
    bool skip = isnan(v) || fp32_equal(v, p.missing);
    if (col >= p.cols || (!skip && isinf(v))) {
      atomic_store_explicit(invalid, 1u, memory_order_relaxed);
      continue;
    }
    // COO sums duplicate values before filtering the result, so even
    // a missing value must occupy its coordinate. Use a distinct NaN
    // payload to distinguish that case from a never-written slot.
    if (skip && !coo) continue;
    uint bits = skip ? (as_type<uint>(NAN) ^ 1u) : as_type<uint>(v);
    uint offset = p.flags & kSparseTranspose ? col * p.rows + row : row * p.cols + col;
    uint prior = atomic_exchange_explicit(output + offset, bits, memory_order_relaxed);
    if (prior != as_type<uint>(NAN))
      atomic_store_explicit(invalid, 1u, memory_order_relaxed);
  }
}

kernel void sparse_scatter_dense(device const uint* csr_row_ptr [[buffer(0)]],
                                 device const uint* csr_col_idx [[buffer(1)]],
                                 device const float* csr_val [[buffer(2)]],
                                 device float* dense [[buffer(3)]],
                                 constant SparseParams& p [[buffer(4)]],
                                 uint row [[thread_position_in_grid]]) {
  if (row >= p.rows) return;
  ulong base = ulong(row) * p.cols;
  for (uint e = csr_row_ptr[row]; e < csr_row_ptr[row + 1]; ++e) {
    dense[base + csr_col_idx[e]] = csr_val[e];
  }
}

kernel void sparse_fill_missing_bins(device ushort* bins [[buffer(0)]],
                                     constant SparseParams& p [[buffer(1)]],
                                     uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.rows || id.y >= p.cols) return;
  store_bin(bins, ulong(id.y) * p.rows + id.x, 0xffffffffu, p.bins);
}

kernel void sparse_scatter_dense_bins(device const uint* csr_row_ptr [[buffer(0)]],
                                      device const uint* csr_col_idx [[buffer(1)]],
                                      device const ushort* csr_bins [[buffer(2)]],
                                      device ushort* dense_bins [[buffer(3)]],
                                      constant SparseParams& p [[buffer(4)]],
                                      uint row [[thread_position_in_grid]]) {
  if (row >= p.rows) return;
  for (uint e = csr_row_ptr[row]; e < csr_row_ptr[row + 1]; ++e) {
    uint col = csr_col_idx[e];
    uint bin = load_bin(csr_bins, e, p.bins);
    store_bin(dense_bins, ulong(col) * p.rows + row, bin, p.bins);
  }
}

// GPU CSR row slicing (preserves CSR values and optional quantized csr_bins).
kernel void sparse_slice_scatter(device const uint* parent_row_ptr [[buffer(0)]],
                                 device const uint* parent_col_idx [[buffer(1)]],
                                 device const float* parent_val [[buffer(2)]],
                                 device const ushort* parent_bins [[buffer(3)]],
                                 device const int* slice_indices [[buffer(4)]],
                                 device const uint* out_row_ptr [[buffer(5)]],
                                 device uint* out_col_idx [[buffer(6)]],
                                 device float* out_val [[buffer(7)]],
                                 device ushort* out_bins [[buffer(8)]],
                                 constant SparseParams& p [[buffer(9)]],
                                 uint i [[thread_position_in_grid]]) {
  if (i >= p.rows) return;
  uint src = uint(slice_indices[i]);
  uint src_begin = parent_row_ptr[src];
  uint dst_begin = out_row_ptr[i];
  uint len = out_row_ptr[i + 1] - dst_begin;
  bool copy_bins = (p.flags & 1u) != 0u;
  for (uint k = 0; k < len; ++k) {
    out_col_idx[dst_begin + k] = parent_col_idx[src_begin + k];
    out_val[dst_begin + k] = parent_val[src_begin + k];
    if (copy_bins) {
      uint bin = load_bin(parent_bins, src_begin + k, p.bins);
      store_bin(out_bins, dst_begin + k, bin, p.bins);
    }
  }
}

// CSC Quantile Sketching Input Queue Builder (O(nnz) instead of O(rows * cols)).
kernel void sketch_csc_tile_counts(device const uint* csc_col_ptr [[buffer(0)]],
                                   device const uchar* categorical [[buffer(1)]],
                                   device uint* tile_counts [[buffer(2)]],
                                   constant uint& cols [[buffer(3)]],
                                   uint col [[thread_position_in_grid]]) {
  if (col >= cols) return;
  if (categorical[col]) {
    tile_counts[col] = 0;
    return;
  }
  uint len = csc_col_ptr[col + 1] - csc_col_ptr[col];
  tile_counts[col] = (len + 127u) / 128u;
}

kernel void sketch_csc_populate_tiles(device const uint* col_tile_offsets [[buffer(0)]],
                                      device uint2* tile_map [[buffer(1)]],
                                      constant uint& cols [[buffer(2)]],
                                      uint col [[thread_position_in_grid]]) {
  if (col >= cols) return;
  uint begin = col_tile_offsets[col], end = col_tile_offsets[col + 1];
  for (uint t = begin; t < end; ++t) {
    tile_map[t] = uint2(col, t - begin);
  }
}

kernel void sketch_csc_blocks(device const uint* csc_col_ptr [[buffer(0)]],
                              device const uint* csc_row_idx [[buffer(1)]],
                              device const float* csc_val [[buffer(2)]],
                              device const float* weights [[buffer(3)]],
                              device const uint2* tile_map [[buffer(4)]],
                              device float2* temp_values [[buffer(5)]],
                              device SketchInputBlock* blocks [[buffer(6)]],
                              constant SketchCscParams& p [[buffer(7)]],
                              uint block_idx [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  uint tile = block_idx * 8 + (tid >> 5);
  uint lane = tid & 31u;
  if (tile >= p.total_tiles) return;
  uint2 info = tile_map[tile];
  uint feature = info.x, local_tile = info.y;
  uint col_begin = csc_col_ptr[feature], col_end = csc_col_ptr[feature + 1];
  uint col_len = col_end - col_begin;

  sketch_input_tile(csc_val + col_begin, weights, csc_row_idx + col_begin, local_tile * 128,
                    col_len, 1, p.unit_weights, temp_values + ulong(tile) * 128,
                    blocks + tile, lane);
}

kernel void sketch_csc_offsets(device const uint* col_tile_offsets [[buffer(0)]],
                               device SketchInputBlock* blocks [[buffer(1)]],
                               device SketchStats* stats [[buffer(2)]],
                               constant SketchCscParams& p [[buffer(3)]],
                               uint feature [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]]) {
  uint begin = col_tile_offsets[feature];
  sketch_column_offsets(blocks + begin, col_tile_offsets[feature + 1] - begin,
                        p.unit_weights, stats + feature, lane);
}

kernel void sketch_csc_compact(device const uint* csc_col_ptr [[buffer(0)]],
                               device const uint2* tile_map [[buffer(1)]],
                               device const float2* temp_values [[buffer(2)]],
                               device const SketchInputBlock* blocks [[buffer(3)]],
                               device float2* compact [[buffer(4)]],
                               device uint* starts [[buffer(5)]],
                               constant SketchCscParams& p [[buffer(6)]],
                               uint block_idx [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  uint tile = block_idx * 8 + (tid >> 5);
  uint lane = tid & 31u;
  if (tile >= p.total_tiles) return;
  auto block = blocks[tile];
  if (!block.elements) return;
  uint feature = tile_map[tile].x;
  ulong column = ulong(csc_col_ptr[feature]);
  auto source = temp_values + ulong(tile) * 128;
  if (p.unit_weights) sketch_unit_tile(source, block, compact + column, lane);
  else sketch_compact_tile(source, block, compact + column, starts + column, lane);
}

kernel void sketch_csc_runs(device const uint* csc_col_ptr [[buffer(0)]],
                            device const uint2* tile_map [[buffer(1)]],
                            device const float2* compact [[buffer(2)]],
                            device const uint* starts [[buffer(3)]],
                            device const SketchStats* stats [[buffer(4)]],
                            device float2* queue [[buffer(5)]],
                            constant SketchCscParams& p [[buffer(6)]],
                            uint gid [[thread_position_in_grid]]) {
  uint tile = gid / 128;
  uint local_run = gid % 128;
  if (tile >= p.total_tiles) return;
  uint2 info = tile_map[tile];
  uint feature = info.x;
  uint run_idx = info.y * 128 + local_run;
  if (run_idx >= stats[feature].runs) return;
  ulong column = ulong(csc_col_ptr[feature]);
  queue[column + run_idx] = sketch_weighted_run(compact + column, starts + column, stats[feature], run_idx);
}
