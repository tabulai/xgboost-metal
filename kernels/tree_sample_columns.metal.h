// GPU row compaction for subsampled trees, monotone bound propagation, and
// exact MT19937 Fisher-Yates column sampling for depthwise GPU trees.

kernel void tree_rows_compact_sampled(device const long2* gradients [[buffer(0)]],
                                      device uint* rows [[buffer(1)]],
                                      device atomic_uint* sampled_count [[buffer(2)]],
                                      constant HistParams& p [[buffer(3)]],
                                      uint block [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint warp_sums[8];
  threadgroup uint tile_base;
  uint row = block * 256 + tid;
  bool keep = false;
  if (row < p.rows) {
    long2 q = gradients[ulong(p.group) * p.rows + row];
    keep = (q.x != 0 || q.y != 0);
  }
  uint prefix = simd_prefix_exclusive_sum(uint(keep));
  uint sum = simd_sum(uint(keep));
  if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint total = 0;
  for (uint w = 0; w < 8; ++w) {
    if (w < (tid >> 5)) prefix += warp_sums[w];
    total += warp_sums[w];
  }
  if (tid == 0)
    tile_base = total ? atomic_fetch_add_explicit(sampled_count, total, memory_order_relaxed) : 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (keep) rows[tile_base + prefix] = row;
}

kernel void tree_init_bounds(device float2* bank_bounds [[buffer(0)]],
                             uint tid [[thread_position_in_grid]]) {
  if (!tid) bank_bounds[0] = float2(-FLT_MAX, FLT_MAX);
}

kernel void tree_propagate_child_bounds(device const TreeDriverState* state [[buffer(0)]],
                                        device const uint* parent_indices [[buffer(1)]],
                                        device const Split* selected_splits [[buffer(2)]],
                                        device const int* monotone [[buffer(3)]],
                                        device const float2* parent_bounds [[buffer(4)]],
                                        device float2* child_bounds [[buffer(5)]],
                                        uint rank [[thread_position_in_grid]]) {
  TreeDriverState s = state[0];
  uint parents = s.error ? 0u : s.frontier_count / 2u;
  if (rank >= parents) return;
  uint slot = parent_indices[rank];
  Split split = selected_splits[rank];
  float2 lb = parent_bounds[slot], rb = lb;
  int constraint = split.feature >= 0 ? monotone[split.feature] : 0;
  if (constraint != 0) {
    float sum = scalar_float_add(split.left_weight, split.right_weight);
    float mid = as_type<float>(tree_emit_multiply(as_type<uint>(sum), 0x3f000000u));
    if (constraint > 0) {
      if (fp32_less(mid, lb.y)) lb.y = mid;
      if (fp32_less(rb.x, mid)) rb.x = mid;
    } else {
      if (fp32_less(lb.x, mid)) lb.x = mid;
      if (fp32_less(mid, rb.y)) rb.y = mid;
    }
  }
  child_bounds[2 * rank] = lb;
  child_bounds[2 * rank + 1] = rb;
}

inline void mt19937_seed(threadgroup uint* mt, uint seed) {
  mt[0] = seed;
  for (uint i = 1; i < 624; ++i) {
    seed = 1812433253u * (seed ^ (seed >> 30)) + i;
    mt[i] = seed;
  }
}

// Exact libc++ std::mersenne_twister_engine::operator()() incremental twist.
inline uint mt19937_next(threadgroup uint* mt, thread uint& idx) {
  uint j = idx + 1 == 624 ? 0u : idx + 1;
  uint yp = (mt[idx] & 0x80000000u) | (mt[j] & 0x7fffffffu);
  uint k = idx + 397 >= 624 ? idx + 397 - 624 : idx + 397;
  uint x = mt[k] ^ (yp >> 1) ^ (0x9908b0dfu * (yp & 1u));
  mt[idx] = x;
  idx = j;
  uint z = x ^ (x >> 11);
  z ^= (z << 7) & 0x9d2c5680u;
  z ^= (z << 15) & 0xefc60000u;
  return z ^ (z >> 18);
}

// Exact libc++ std::shuffle prefix [0, keep) over `n` elements in `work`.
inline void mt19937_shuffle_prefix(threadgroup uint* mt, threadgroup uint* work,
                                   uint n, uint keep, uint seed) {
  mt19937_seed(mt, seed);
  uint idx = 0;
  for (uint pos = 0; pos < keep && pos + 1 < n; ++pos) {
    uint rp = n - pos;
    uint mask = 0xffffffffu >> clz(rp - 1u);
    uint u;
    do {
      u = mt19937_next(mt, idx) & mask;
    } while (u >= rp);
    if (u != 0) {
      uint tmp = work[pos];
      work[pos] = work[pos + u];
      work[pos + u] = tmp;
    }
  }
}

// The number of nodes on future levels depends on earlier split decisions.
// Build permutations for all possible draws once, in parallel. A draw can
// be a level or a node, so prepare both masks when both fractions are set.
// Each mask uses positions in its sorted input, independent of feature IDs.
kernel void tree_sample_masks(device const uint* seeds [[buffer(0)]],
                              device uint* masks [[buffer(1)]],
                              constant TreeSampleParams& p [[buffer(2)]],
                              uint2 block [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
  threadgroup uint mt[624];
  threadgroup uint work[2048];
  threadgroup atomic_uint bits[64];
  bool level = block.y < p.bylevel;
  uint n = level ? p.tree_features : p.level_features;
  uint keep = level ? p.level_features : p.node_features;
  uint words = (p.tree_features + 31u) >> 5;
  for (uint i = lane; i < n; i += 32) work[i] = i;
  for (uint i = lane; i < words; i += 32)
    atomic_store_explicit(bits + i, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (!lane) mt19937_shuffle_prefix(mt, work, n, keep, seeds[block.x]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = lane; i < keep; i += 32) {
    uint index = work[i];
    atomic_fetch_or_explicit(bits + (index >> 5), 1u << (index & 31u), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base = (block.y * p.draws + block.x) * words;
  for (uint i = lane; i < words; i += 32)
    masks[base + i] = atomic_load_explicit(bits + i, memory_order_relaxed);
}

// One SIMD group per node. A feature's exclusive rank in the level mask
// is its position in the sorted list from which the node sampler draws.
// Record only the seeds consumed by the actual frontier. Using distinct
// cursor slots for input and output avoids a race between threadgroups.
kernel void tree_sample_columns(device const TreeDriverState* state [[buffer(0)]],
                                device const uint* masks [[buffer(1)]],
                                device const uint* tree_ranks [[buffer(2)]],
                                device uint* cursors [[buffer(3)]],
                                device uchar* allowed [[buffer(4)]],
                                constant TreeSampleParams& p [[buffer(5)]],
                                uint node [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_threadgroup]]) {
  uint nodes = state->error ? 0u : state->frontier_count;
  uint cursor = p.depth ? cursors[p.depth - 1] : 0u;
  if (!node && !lane) cursors[p.depth] = cursor + (nodes ? p.bylevel + p.bynode * nodes : 0u);
  if (node >= nodes) return;
  uint words = (p.tree_features + 31u) >> 5;
  uint level_base = cursor * words;
  uint node_base = (p.bylevel * p.draws + cursor + p.bylevel + node) * words;
  uint offset = 0;
  for (uint begin = 0; begin < p.cols; begin += 32) {
    uint col = begin + lane;
    uint rank = col < p.cols ? tree_ranks[col] : UINT_MAX;
    bool keep = rank < p.tree_features;
    if (keep && p.bylevel) keep = masks[level_base + (rank >> 5)] & (1u << (rank & 31u));
    if (p.bynode) {
      uint pos = offset + simd_prefix_exclusive_sum(uint(keep));
      offset += simd_sum(uint(keep));
      if (keep) keep = masks[node_base + (pos >> 5)] & (1u << (pos & 31u));
    }
    if (col < p.cols) allowed[ulong(node) * p.cols + col] = uchar(keep);
  }
}
