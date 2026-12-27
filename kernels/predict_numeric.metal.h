// Compact inference-only nodes. The host limits the packed forest to
// 2^22 nodes, leaving high bits of the left child free for split flags.
// Numeric thresholds follow fp32_less, including signed zero and subnormals.
constant uint kPredictionMask = 1u << 30;
constant uint kPredictionList = 1u << 29;
kernel void pack_prediction_nodes(device const Node* nodes [[buffer(0)]],
                                  device uint4* packed [[buffer(1)]],
                                  device const uint* categories [[buffer(2)]],
                                  constant uint& count [[buffer(3)]],
                                  uint idx [[thread_position_in_grid]]) {
  if (idx >= count) return;
  Node n = nodes[idx];
  uint feature = uint(n.feature) | (uint(n.default_left != 0) << 31);
  uint key = isnan(n.threshold) ? 0u : fp32_order_key(n.threshold);
  // An empty set sends every non-missing value left. Such a forest
  // can have no category buffer, so keep this as an ordinary key.
  if (n.split_type && !n.category_count) key = 0xffffffffu;
  if (n.left >= 0 && n.split_type && n.category_count) {
    // Adjacent children leave two words for a 64-bit membership mask.
    // Retain both child IDs for imported trees with non-adjacent siblings.
    if (n.right == n.left + 1 && n.category_count <= 64) {
      uint2 mask(0);
      uint i = 0;
      for (; i < n.category_count; ++i) {
        uint c = categories[n.category_begin + i];
        if (c >= 64) break;
        mask[c >> 5] |= 1u << (c & 31);
      }
      if (i == n.category_count) {
        packed[idx] = uint4(uint(n.left) | kPredictionMask, mask.y, feature, mask.x);
        return;
      }
    }
    packed[idx] = uint4(uint(n.left) | kPredictionList, uint(n.right), feature, idx);
    return;
  }
  packed[idx] = uint4(uint(n.left), uint(n.right), feature, n.left < 0 ? as_type<uint>(n.leaf) : key);
}

template <bool Categorical>
inline uint packed_child(uint4 node, float value, device const Node* nodes, device const uint* categories) {
  bool left = fp32_order_key(value) < node.w;
  uint a = node.x, b = node.y;
  if (Categorical && (a & kPredictionMask)) {
    a ^= kPredictionMask;
    b = a + 1;
    left = true;
    if (!fp32_less(value, 0) && value < 64.0f) {
      uint c = uint(value);
      left = (((c < 32 ? node.w : node.y) >> (c & 31)) & 1u) == 0;
    }
  } else if (Categorical && (a & kPredictionList)) {
    a ^= kPredictionList;
    Node n = nodes[node.w];
    if (!isnan(value)) left = !category_member(categories, n.category_begin, n.category_count, value);
  }
  if (isnan(value)) left = bool(node.z >> 31);
  return left ? a : b;
}

template <bool Categorical = false, typename Row>
inline uint3 predict_packed_leaf(Row row, device const uint4* tree,
                                 device const Node* nodes = nullptr,
                                 device const uint* categories = nullptr) {
  uint cur = 0u;
  uint4 node = tree[cur];
  while (int(node.x) >= 0) {
    float value = row[node.z & 0x7fffffffu];
    cur = packed_child<Categorical>(node, value, nodes, categories);
    node = tree[cur];
  }
  return uint3(cur, node.w, node.y);
}

// Consecutive lanes traverse consecutive boosting rounds. Gather leaves
// within each SIMD group and add them in model order, including the partial
// last group. A parallel floating-point reduction would change model output.
template <uint Lanes, bool Sparse, typename Row>
inline void predict_numeric_body(Row values, device const uint4* nodes,
                                  device const TreeMeta* trees, device const float* base,
                                  device const float* margin, device float* output,
                                  constant PredictParams& p, uint2 id, uint lane) {
  uint row = id.x / Lanes, group = id.y;
  if (row >= p.rows) return;
  uint local = lane % Lanes;
  if (Sparse && p.type == 6) {
    // Reuse the CSR row tile for a lane's block of consecutive trees.
    uint t = id.y * Lanes + local;
    if (t < p.trees)
      output[ulong(row) * p.trees + t] = float(predict_packed_leaf(values, nodes + trees[t].begin).x);
    return;
  }
  ulong idx = ulong(row) * p.groups + group;
  float sum = p.has_margin ? margin[idx] : base[group];
  for (uint first = p.begin; first < p.end; first += Lanes) {
    uint count = min(Lanes, p.end - first);
    float leaf = 0;
    if (local < count) {
      uint t = (first + local) * p.groups + group;
      leaf = as_type<float>(predict_packed_leaf(values, nodes + trees[t].begin).y);
    }
    #pragma clang loop unroll(full)
    for (uint j = 0; j < Lanes; ++j) {
      float value = simd_shuffle(leaf, lane - local + j);
      if (j < count) sum += value;
    }
  }
  if (!local) output[idx] = sum;
}

#define PREDICT_NUMERIC(name, lanes) \
kernel void name(device const float* data [[buffer(0)]], device const uint4* nodes [[buffer(1)]], \
                 device const TreeMeta* trees [[buffer(2)]], device const float* base [[buffer(3)]], \
                 device const float* margin [[buffer(4)]], device float* output [[buffer(5)]], \
                 constant PredictParams& p [[buffer(6)]], uint2 id [[thread_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
  if (id.x / lanes >= p.rows) return; \
  predict_numeric_body<lanes, false>(data + ulong(id.x / lanes) * p.cols, nodes, trees, base, margin, output, p, id, lane); \
}
PREDICT_NUMERIC(predict_numeric_1, 1)
PREDICT_NUMERIC(predict_numeric_4, 4)
PREDICT_NUMERIC(predict_numeric_8, 8)
PREDICT_NUMERIC(predict_numeric_16, 16)
PREDICT_NUMERIC(predict_numeric_32, 32)
#undef PREDICT_NUMERIC

// A row is shared by all trees assigned to its lanes. Expand only the
// current threadgroup's rows so sparse queries never need a full dense
// matrix. A complete row always lives within a single SIMD group.
#define PREDICT_CSR_NUMERIC(name, lanes) \
kernel void name(device const uint* offsets [[buffer(0)]], device const uint* columns [[buffer(1)]], \
                 device const float* values [[buffer(2)]], device const uint4* nodes [[buffer(3)]], \
                 device const TreeMeta* trees [[buffer(4)]], device const float* base [[buffer(5)]], \
                 device const float* margin [[buffer(6)]], device float* output [[buffer(7)]], \
                 constant PredictParams& p [[buffer(8)]], uint2 id [[thread_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float rows[kPredictCsrEntries]; \
  uint row = id.x / lanes, local = lane % lanes; \
  threadgroup float* data = rows + (tid / lanes) * p.cols; \
  for (uint i = local; i < p.cols; i += lanes) data[i] = NAN; \
  simdgroup_barrier(mem_flags::mem_threadgroup); \
  if (row < p.rows) { \
    uint end = offsets[row + 1]; \
    for (ulong i = ulong(offsets[row]) + local; i < end; i += lanes) data[columns[i]] = values[i]; \
  } \
  simdgroup_barrier(mem_flags::mem_threadgroup); \
  predict_numeric_body<lanes, true>(data, nodes, trees, base, margin, output, p, id, lane); \
}
PREDICT_CSR_NUMERIC(predict_csr_numeric_4, 4)
PREDICT_CSR_NUMERIC(predict_csr_numeric_8, 8)
PREDICT_CSR_NUMERIC(predict_csr_numeric_16, 16)
#undef PREDICT_CSR_NUMERIC

// Neighboring lanes read one row and write adjacent tree IDs. Leaf
// indices are local to each tree, including those with vector outputs.
kernel void predict_leaf_packed(device const float* data [[buffer(0)]],
                                device const uint4* packed [[buffer(1)]],
                                device const TreeMeta* trees [[buffer(2)]],
                                device float* output [[buffer(3)]],
                                device const Node* nodes [[buffer(4)]],
                                device const uint* categories [[buffer(5)]],
                                constant PredictParams& p [[buffer(6)]],
                                uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.trees || id.y >= p.rows) return;
  auto leaf = predict_packed_leaf<true>(data + ulong(id.y) * p.cols, packed + trees[id.x].begin,
                                        nodes, categories);
  output[ulong(id.y) * p.trees + id.x] = float(leaf.x);
}

// A regular vector forest has one tree per round. Reuse its traversal for
// up to four consecutive outputs. Regular scalar trees with split categories
// or dropout weights also benefit from traversing several rounds together.
template <uint Lanes, uint Width>
kernel void predict_regular(device const float* data [[buffer(0)]],
                            device const uint4* packed [[buffer(1)]],
                            device const TreeMeta* trees [[buffer(2)]],
                            device const float* base [[buffer(3)]],
                            device const float* margin [[buffer(4)]],
                            device float* output [[buffer(5)]],
                            device const uint* categories [[buffer(6)]],
                            device const float* weights [[buffer(7)]],
                            device const float* leaf_weights [[buffer(8)]],
                            device const Node* nodes [[buffer(9)]],
                            constant PredictParams& p [[buffer(10)]],
                            uint2 id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  uint row = id.x / Lanes, group = id.y * Width;
  if (row >= p.rows) return;
  auto values = data + ulong(row) * p.cols;
  uint local = lane % Lanes;
  ulong idx = ulong(row) * p.groups + group;
  float4 sum(0);
  #pragma unroll
  for (uint i = 0; i < Width; ++i) {
    if (group + i < p.groups) sum[i] = p.has_margin ? margin[idx + i] : base[group + i];
  }
  for (uint first = p.begin; first < p.end; first += Lanes) {
    uint count = min(Lanes, p.end - first);
    float4 leaf(0);
    float weight = 1;
    if (local < count) {
      uint t = Width == 1 ? (first + local) * p.groups + group : first + local;
      TreeMeta tree = trees[t];
      auto n = predict_packed_leaf<true>(values, packed + tree.begin, nodes, categories);
      weight = p.has_tree_weights ? weights[t] : 1.0f;
      if (Width == 1) leaf.x = as_type<float>(n.y);
      else {
        ulong offset = tree.leaf_begin + ulong(n.z) * p.groups + group;
        #pragma unroll
        for (uint i = 0; i < Width; ++i)
          if (group + i < p.groups) leaf[i] = leaf_weights[offset + i];
      }
    }
    #pragma unroll
    for (uint j = 0; j < Lanes; ++j) {
      auto value = simd_shuffle(leaf, lane - local + j);
      float factor = simd_shuffle(weight, lane - local + j);
      if (j < count) sum += value * factor;
    }
  }
  if (!local) {
    #pragma unroll
    for (uint i = 0; i < Width; ++i)
      if (group + i < p.groups) output[idx + i] = sum[i];
  }
}

#define PREDICT_REGULAR(name, lanes, width) \
  template [[host_name(name)]] kernel void predict_regular<lanes, width>( \
      device const float*, device const uint4*, device const TreeMeta*, device const float*, \
      device const float*, device float*, device const uint*, device const float*, \
      device const float*, device const Node*, constant PredictParams&, uint2, uint);
PREDICT_REGULAR("predict_scalar_1", 1, 1)
PREDICT_REGULAR("predict_scalar_4", 4, 1)
PREDICT_REGULAR("predict_scalar_8", 8, 1)
PREDICT_REGULAR("predict_scalar_16", 16, 1)
PREDICT_REGULAR("predict_scalar_32", 32, 1)
PREDICT_REGULAR("predict_vector_1", 1, 4)
PREDICT_REGULAR("predict_vector_4", 4, 4)
PREDICT_REGULAR("predict_vector_8", 8, 4)
PREDICT_REGULAR("predict_vector_16", 16, 4)
PREDICT_REGULAR("predict_vector_32", 32, 4)
#undef PREDICT_REGULAR

// Approximate contributions add successive differences in node means.
// Assign each lane one row and keep its accumulators in a column-major
// tile so even unrelated feature updates use separate banks.
struct PackedContributionParams {
  PredictParams p;
  uint sparse;
};
kernel void approximate_packed(device const float* data [[buffer(0)]],
                               device const uint4* packed [[buffer(1)]],
                               device const TreeMeta* trees [[buffer(2)]],
                               device const float* means [[buffer(3)]],
                               device const float* base [[buffer(4)]],
                               device const float* margin [[buffer(5)]],
                               device float* output [[buffer(6)]],
                               device const uint* categories [[buffer(7)]],
                               device const float* weights [[buffer(8)]],
                               device const Node* nodes [[buffer(9)]],
                               device const uint* offsets [[buffer(10)]],
                               device const uint* columns [[buffer(11)]],
                               constant PackedContributionParams& args [[buffer(12)]],
                               threadgroup float* tile [[threadgroup(0)]],
                               uint2 id [[thread_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint2 group_size [[threads_per_threadgroup]]) {
  uint threads = group_size.x;
  auto p = args.p;
  if (id.x >= p.rows) return;
  auto accum = tile + tid;
  auto values = args.sparse ? accum + p.cols * threads : accum;
  for (uint f = 0; f < p.cols; ++f) accum[f * threads] = 0;
  if (args.sparse) {
    for (uint f = 0; f < p.cols; ++f) values[f * threads] = NAN;
    for (uint i = offsets[id.x]; i < offsets[id.x + 1]; ++i) values[columns[i] * threads] = data[i];
  }
  ulong idx = ulong(id.x) * p.groups + id.y;
  float bias = p.has_margin ? margin[idx] : base[id.y];
  for (uint r = p.begin; r < p.end; ++r) {
    uint t = r * p.groups + id.y;
    uint begin = trees[t].begin;
    float weight = p.has_tree_weights ? weights[t] : 1.0f;
    float mean = means[begin];
    bias += mean * weight;
    uint4 node = packed[begin];
    while (int(node.x) >= 0) {
      uint f = node.z & 0x7fffffffu;
      float value = args.sparse ? values[f * threads] : data[ulong(id.x) * p.cols + f];
      uint next = begin + packed_child<true>(node, value, nodes, categories);
      float child_mean = means[next];
      accum[f * threads] += (child_mean - mean) * weight;
      node = packed[next];
      mean = child_mean;
    }
  }
  ulong out = idx * (p.cols + 1);
  for (uint f = 0; f < p.cols; ++f) output[out + f] = accum[f * threads];
  output[out + p.cols] = bias;
}
