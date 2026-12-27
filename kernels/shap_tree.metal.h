// Zero-Division, Zero-Alloca Multi-Row (r64 / r32) Tree-Walk Quadrature-TreeSHAP (Metal 3.1, v6).
//
// Full optimization stack:
// 1. O(L) Twig- & Leaf-Child-Folded Tree Walk with Unified U_dq(t) = z_p*(1-t)/D_q(t)
//    single-FMA algebra: ZERO GPU FP32 divisions, ZERO catastrophic cancellation down to z_p=1e-38.
// 2. High-occupancy r64 (2 rows/thread = 64 rows/SIMD, explicit scalar registers, ZERO allocas)
//    paired with coalesced ColMajorOut (out_t) + zero-atomic K-way grid.z tree-chunking fused
//    into shap_transpose_out_bias (drops SRAM from 15-31 KB -> 3.8-7 KB, 4x-8x higher occupancy!).
// 3. Zero-SRAM r32 RegValStack + TightQuad for Q=2,3 (0 B SRAM -> max occupancy on wide/smaller
//    batches) and SRAM-stack r64/r32. Preorder traversal uses one cursor and follows
//    parent links when ascending, for every supported tree depth.
// 4. Adaptive exact Gauss-Legendre order: GL-2 (<=4 distinct), GL-3 (<=6), GL-4 (<=8),
//    GL-5 (<=10), GL-8 (<=16 / arbitrary depth) with smart two-tier bucketing for deep trees.
// 5. 128-bit register Bloom Filter + coalesced ColMajorOut for wide sparse CSR.
// 6. Pure-register RegStackInter upper-triangle-only K-way grid.z chunked atomic_float
//    interactions for Q=2,3,4 (depth <= 8), SRAM-stack chunked for Q=5 / depth <= 12,
//    and GL-8 r4 fallback for arbitrary depth <= 31.

// ---- Gauss-Legendre 2-point on [0, 1] (exact for max_distinct <= 4) ----
constant float2 kGL2_T          = {0.211324871f, 0.788675129f};
constant float2 kGL2_W          = {0.5f, 0.5f};
constant float2 kGL2_OMT        = {0.788675129f, 0.211324871f};
constant float2 kGL2_NEG_INVOMT = {-1.26794922f, -4.7320509f};
constant float2 kGL2_EFAIL      = {-0.633974612f, -2.36602545f};
constant float2 kGL2_INVW       = {2.0f, 2.0f};

// ---- Gauss-Legendre 3-point on [0, 1] (exact for max_distinct <= 6) ----
constant float3 kGL3_T          = {0.112701662f, 0.5f, 0.887298346f};
constant float3 kGL3_W          = {0.277777791f, 0.444444448f, 0.277777791f};
constant float3 kGL3_OMT        = {0.887298346f, 0.5f, 0.112701662f};
constant float3 kGL3_NEG_INVOMT = {-1.12701666f, -2.0f, -8.87298298f};
constant float3 kGL3_EFAIL      = {-0.313060194f, -0.888888896f, -2.46471763f};
constant float3 kGL3_INVW       = {3.5999999f, 2.25f, 3.5999999f};

// ---- Gauss-Legendre 4-point on [0, 1] (exact for max_distinct <= 8) ----
constant float4 kGL4_T          = {0.0694318414f, 0.33000949f, 0.66999054f, 0.930568159f};
constant float4 kGL4_W          = {0.173927426f, 0.326072574f, 0.326072574f, 0.173927426f};
constant float4 kGL4_OMT        = {0.930568159f, 0.66999054f, 0.33000949f, 0.0694318414f};
constant float4 kGL4_NEG_INVOMT = {-1.07461226f, -1.49255848f, -3.03021598f, -14.4026136f};
constant float4 kGL4_EFAIL      = {-0.18690455f, -0.486682385f, -0.988070369f, -2.50500941f};
constant float4 kGL4_INVW       = {5.74952459f, 3.06680179f, 3.06680179f, 5.74952459f};

// ---- Gauss-Legendre 5-point on [0, 1] (exact for max_distinct <= 10) ----
constant float4 kGL5_T_LO          = {0.0469100773f, 0.230765343f, 0.5f, 0.769234657f};
constant float  kGL5_T_HI          = 0.953089952f;
constant float4 kGL5_W_LO          = {0.118463442f, 0.239314333f, 0.284444451f, 0.239314333f};
constant float  kGL5_W_HI          = 0.118463442f;
constant float4 kGL5_OMT_LO        = {0.953089952f, 0.769234657f, 0.5f, 0.230765343f};
constant float  kGL5_OMT_HI        = 0.0469100773f;
constant float4 kGL5_EFAIL_LO      = {-0.124294087f, -0.311107069f, -0.568888903f, -1.03704619f};
constant float  kGL5_EFAIL_HI      = -2.52533031f;
constant float4 kGL5_NEG_INVOMT_LO = {-1.04921889f, -1.2999934f, -2.0f, -4.33340645f};
constant float  kGL5_NEG_INVOMT_HI = -21.3173809f;
constant float4 kGL5_INVW_LO       = {8.44142246f, 4.1786046f, 3.515625f, 4.1786046f};
constant float  kGL5_INVW_HI       = 8.44142246f;

// ---- Gauss-Legendre 8-point on [0, 1] (exact for max_distinct <= 16 / arbitrary depth) ----
constant float kGL8_T[8]          = {0.0198550709f, 0.101666763f, 0.237233788f, 0.408282667f,
                                     0.591717303f, 0.762766182f, 0.898333251f, 0.980144918f};
constant float kGL8_W[8]          = {0.0506142676f, 0.11119052f, 0.156853318f, 0.181341887f,
                                     0.181341887f, 0.156853318f, 0.11119052f, 0.0506142676f};
constant float kGL8_OMT[8]        = {0.980144918f, 0.898333251f, 0.762766182f, 0.591717303f,
                                     0.408282667f, 0.237233788f, 0.101666763f, 0.0198550709f};
constant float kGL8_NEG_INVOMT[8] = {-1.02025723f, -1.11317265f, -1.31101775f, -1.68999612f,
                                     -2.44928336f, -4.21525097f, -9.83605671f, -50.3649635f};
constant float kGL8_EFAIL[8]      = {-0.0516395755f, -0.123774245f, -0.205637485f, -0.306467086f,
                                     -0.44415769f, -0.661176145f, -1.09367621f, -2.54918575f};
constant float kGL8_INVW[8]       = {19.7572746f, 8.99357224f, 6.3753829f, 5.51444578f,
                                     5.51444578f, 6.3753829f, 8.99357224f, 19.7572746f};

constant float4 kGL8_T_LO         = {0.0198550709f, 0.101666763f, 0.237233788f, 0.408282667f};
constant float4 kGL8_T_HI         = {0.591717303f, 0.762766182f, 0.898333251f, 0.980144918f};
constant float4 kGL8_W_LO         = {0.0506142676f, 0.11119052f, 0.156853318f, 0.181341887f};
constant float4 kGL8_W_HI         = {0.181341887f, 0.156853318f, 0.11119052f, 0.0506142676f};
constant float4 kGL8_OMT_LO       = {0.980144918f, 0.898333251f, 0.762766182f, 0.591717303f};
constant float4 kGL8_OMT_HI       = {0.408282667f, 0.237233788f, 0.101666763f, 0.0198550709f};
constant float4 kGL8_EFAIL_LO     = {-0.0516395755f, -0.123774245f, -0.205637485f, -0.306467086f};
constant float4 kGL8_EFAIL_HI     = {-0.44415769f, -0.661176145f, -1.09367621f, -2.54918575f};

// ============================================================================
// COALESCED TRANSPOSE, ZERO-ATOMIC K-CHUNK REDUCE & MIRROR HELPERS
// ============================================================================

kernel void shap_transpose_x(device const float* data [[buffer(0)]],
                             device float* x_t [[buffer(1)]],
                             constant ShapTreeParams& p [[buffer(2)]],
                             uint2 block [[threadgroup_position_in_grid]],
                             uint2 lid [[thread_position_in_threadgroup]]) {
  threadgroup float tile[32][33];
  uint col_base = block.x * 32u;
  uint row_base = block.y * 32u;
  uint c_in = col_base + lid.x;
  for (uint j = 0; j < 32u; j += 8u) {
    uint r = row_base + lid.y + j;
    tile[lid.y + j][lid.x] = (r < p.rows && c_in < p.cols) ? data[ulong(r) * p.cols + c_in] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint r_out = row_base + lid.x;
  for (uint j = 0; j < 32u; j += 8u) {
    uint c = col_base + lid.y + j;
    if (c < p.cols && r_out < p.rows) {
      x_t[ulong(c) * p.rows + r_out] = tile[lid.x][lid.y + j];
    }
  }
}

// Reduce K chunks of column-major out_t[K, groups, cols, rows] -> row-major output[rows, groups, cols+1]
// and fuse the bias column in ONE coalesced pass (ZERO atomics!).
kernel void shap_transpose_out_bias(device const float* out_t [[buffer(0)]],
                                    device const float* group_bias [[buffer(1)]],
                                    device const float* margin [[buffer(2)]],
                                    device float* output [[buffer(3)]],
                                    constant ShapTreeParams& p [[buffer(4)]],
                                    uint3 block [[threadgroup_position_in_grid]],
                                    uint3 lid [[thread_position_in_threadgroup]]) {
  threadgroup float tile[32][33];
  uint col_base = block.x * 32u;
  uint row_base = block.y * 32u;
  uint group = block.z;
  if (group >= p.groups) return;
  uint chunks = max(1u, p.padding >> 8);
  ulong plane = ulong(p.cols) * ulong(p.rows);
  ulong chunk_stride = ulong(p.groups) * plane;
  ulong g_src = ulong(group) * plane;
  uint r_in = row_base + lid.x;
  for (uint j = 0; j < 32u; j += 8u) {
    uint c = col_base + lid.y + j;
    float sum = 0.0f;
    if (c < p.cols && r_in < p.rows) {
      ulong idx = g_src + ulong(c) * p.rows + r_in;
      for (uint ch = 0; ch < chunks; ++ch) {
        sum += out_t[ulong(ch) * chunk_stride + idx];
      }
    }
    tile[lid.y + j][lid.x] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong out_cols = ulong(p.cols) + 1ul;
  uint c_out = col_base + lid.x;
  for (uint j = 0; j < 32u; j += 8u) {
    uint r = row_base + lid.y + j;
    if (r < p.rows && c_out < p.cols) {
      output[(ulong(r) * p.groups + group) * out_cols + c_out] = tile[lid.x][lid.y + j];
    }
  }
  if (block.x == 0u && lid.y == 0u) {
    uint r = row_base + lid.x;
    if (r < p.rows) {
      float b = group_bias[group] + (p.has_margin ? margin[ulong(r) * p.groups + group] : 0.0f);
      output[(ulong(r) * p.groups + group) * out_cols + p.cols] = b;
    }
  }
}

kernel void shap_inter_mirror_bias(device float* output [[buffer(0)]],
                                   device const float* group_bias [[buffer(1)]],
                                   device const float* margin [[buffer(2)]],
                                   constant ShapTreeParams& p [[buffer(3)]],
                                   uint2 block [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
  uint row = block.x, group = block.y;
  if (row >= p.rows || group >= p.groups) return;
  ulong cols1 = ulong(p.cols) + 1ul;
  ulong mat_off = (ulong(row) * p.groups + group) * (cols1 * cols1);
  device float* mat = output + mat_off;
  for (uint i = 0; i < p.cols; ++i) {
    for (uint j = i + 1u + lane; j < p.cols; j += 32u) {
      mat[ulong(j) * cols1 + i] = mat[ulong(i) * cols1 + j];
    }
  }
  if (lane == 0u) {
    float b = group_bias[group] + (p.has_margin ? margin[ulong(row) * p.groups + group] : 0.0f);
    mat[cols1 * cols1 - 1ul] = b;
  }
}

// ============================================================================
// ROW & OUTPUT ACCESSORS
// ============================================================================

// Column offsets dominate inner-node lookups. The host checks rows * cols
// before selecting the narrow specializations. Use the general variants
// for larger planes and for interaction kernels.
template<bool Wide>
struct ColMajorRow {
  device const float* base; // x_t + my_row
  uint row_stride;
  __attribute__((always_inline)) inline float get(uint f) const {
    return base[Wide ? ulong(f) * row_stride : f * row_stride];
  }
};

struct CsrFastRow {
  device const uint* col_idx;
  device const float* val;
  uint begin, end, first_col, last_col;
  ulong bloom_lo, bloom_hi;
  __attribute__((always_inline)) inline float get(uint feature) const {
    if (begin >= end || feature < first_col || feature > last_col) return NAN;
    uint bit = feature & 127u;
    ulong word = (bit < 64u) ? bloom_lo : bloom_hi;
    if (((word >> (bit & 63u)) & 1ul) == 0ul) return NAN;
    uint lo = begin, hi = end;
    while (lo < hi) {
      uint mid = (lo + hi) >> 1;
      uint col = col_idx[mid];
      if (col < feature) lo = mid + 1u;
      else hi = mid;
    }
    return (lo < end && col_idx[lo] == feature) ? val[lo] : NAN;
  }
};

__attribute__((always_inline)) inline CsrFastRow make_csr_fast_row(device const uint* row_ptr,
                                                                   device const uint* col_idx,
                                                                   device const float* val,
                                                                   uint row) {
  uint b = row_ptr[row], e = row_ptr[row + 1u];
  uint fc = (b < e) ? col_idx[b] : 0xffffffffu;
  uint lc = (b < e) ? col_idx[e - 1u] : 0u;
  ulong blo = 0ul, bhi = 0ul;
  if (e > b) {
    if ((e - b) <= 96u) {
      for (uint k = b; k < e; ++k) {
        uint bit = col_idx[k] & 127u;
        if (bit < 64u) blo |= (1ul << bit);
        else bhi |= (1ul << (bit - 64u));
      }
    } else {
      blo = ~0ul;
      bhi = ~0ul;
    }
  }
  return CsrFastRow{col_idx, val, b, e, fc, lc, blo, bhi};
}

struct ColSramOut33 {
  threadgroup float* base; // s_out + lane
  __attribute__((always_inline)) inline void add(uint f, float v) const { base[f * 33u] += v; }
};

struct ColSramOut65 {
  threadgroup float* base; // s_out + k*32 + lane
  __attribute__((always_inline)) inline void add(uint f, float v) const { base[f * 65u] += v; }
};

// Branchless (uniform `valid`) coalesced column-major output!
template<bool Wide>
struct ColMajorOut {
  device float* base; // out_t + c_off + my_row
  uint row_stride;
  bool valid;
  __attribute__((always_inline)) inline void add(uint f, float v) const {
    if (valid) base[Wide ? ulong(f) * row_stride : f * row_stride] += v;
  }
};

struct ShapDeviceOut {
  device float* dst;
  bool valid;
  __attribute__((always_inline)) inline void add(uint f, float v) const {
    if (valid && v != 0.0f) dst[f] += v;
  }
};

template<bool HasExtra, class Row>
__attribute__((always_inline)) inline bool eval_shap_tree_node(Row row, ShapTreeNode node, uint flags,
                                                               device const ShapCatNode* cat_nodes,
                                                               device const uint* categories) {
  float val = row.get(node.feature);
  if (HasExtra && (flags & kShapFlagCategorical)) {
    if (isnan(val)) return (flags & kShapFlagDefaultLeft) != 0u;
    ShapCatNode cn = cat_nodes[as_type<uint>(node.threshold)];
    if (flags & kShapFlagCatMask) {
      if (fp32_less(val, 0.0f) || val >= 64.0f) return true;
      uint c = uint(val);
      return (((c < 32u ? cn.lo : cn.hi) >> (c & 31u)) & 1u) == 0u;
    }
    return !category_member(categories, cn.lo, cn.hi, val);
  }
  if (HasExtra && (flags & kShapFlagSubnormalCmp)) {
    if (isnan(val)) return (flags & kShapFlagDefaultLeft) != 0u;
    return fp32_less(val, node.threshold);
  }
  return (flags & kShapFlagDefaultLeft) ? !(val >= node.threshold) : (val < node.threshold);
}

__attribute__((always_inline)) inline uint shap_inv_dq_offset(ShapTreeNode node, uint flags) {
  uint off = node.table_idx;
  if (!(flags & kShapFlagLeftLeaf)) off += 1u;
  if (!(flags & kShapFlagRightLeaf)) off += 1u;
  return off;
}

// ============================================================================
// UNIFIED QUADRATURE TRAITS (Q = 2, 3, 4, 5, 8)
// ============================================================================

struct Q5 { float4 lo; float hi; };
struct Q8 { float4 lo; float4 hi; };

template<uint Q> struct QTraits;

template<> struct QTraits<2> {
  using Vec = float2;
  enum : uint { kFloats = 2 };
  __attribute__((always_inline)) static inline Vec one() { return float2(1.0f); }
  __attribute__((always_inline)) static inline Vec zero() { return float2(0.0f); }
  __attribute__((always_inline)) static inline Vec add(Vec a, Vec b) { return a + b; }
  __attribute__((always_inline)) static inline Vec mul(Vec a, Vec b) { return a * b; }
  __attribute__((always_inline)) static inline Vec mul_s(Vec a, float s) { return a * s; }
  __attribute__((always_inline)) static inline Vec sel(Vec a, Vec b, bool cond) { return cond ? a : b; }
  __attribute__((always_inline)) static inline Vec lin_t(float a, float b) { return fma(a, kGL2_T, float2(b)); }
  __attribute__((always_inline)) static inline Vec fma_s(float a, Vec v, float b) { return fma(float2(a), v, float2(b)); }
  __attribute__((always_inline)) static inline Vec omt() { return kGL2_OMT; }
  __attribute__((always_inline)) static inline Vec omt_s(float s) { return s * kGL2_OMT; }
  __attribute__((always_inline)) static inline Vec efail() { return kGL2_EFAIL; }
  __attribute__((always_inline)) static inline Vec w_vec() { return kGL2_W; }
  __attribute__((always_inline)) static inline Vec neg_invomt() { return kGL2_NEG_INVOMT; }
  __attribute__((always_inline)) static inline Vec invw() { return kGL2_INVW; }
  __attribute__((always_inline)) static inline float vdot(Vec a, Vec b) { return dot(a, b); }
  __attribute__((always_inline)) static inline float wdot(Vec a) { return 0.5f * (a.x + a.y); }
  __attribute__((always_inline)) static inline Vec load_q(device const float4* tbl, uint idx) {
    float4 pair = tbl[idx >> 1];
    return (idx & 1u) ? pair.zw : pair.xy;
  }
  __attribute__((always_inline)) static inline Vec sram_load(threadgroup const float* s, uint slot, uint lane) {
    uint base = slot * 64u + lane;
    return float2(s[base], s[base + 32u]);
  }
  __attribute__((always_inline)) static inline void sram_store(threadgroup float* s, uint slot, uint lane, Vec v) {
    uint base = slot * 64u + lane;
    s[base] = v.x; s[base + 32u] = v.y;
  }
};

template<> struct QTraits<3> {
  using Vec = float3;
  enum : uint { kFloats = 3 };
  __attribute__((always_inline)) static inline Vec one() { return float3(1.0f); }
  __attribute__((always_inline)) static inline Vec zero() { return float3(0.0f); }
  __attribute__((always_inline)) static inline Vec add(Vec a, Vec b) { return a + b; }
  __attribute__((always_inline)) static inline Vec mul(Vec a, Vec b) { return a * b; }
  __attribute__((always_inline)) static inline Vec mul_s(Vec a, float s) { return a * s; }
  __attribute__((always_inline)) static inline Vec sel(Vec a, Vec b, bool cond) { return cond ? a : b; }
  __attribute__((always_inline)) static inline Vec lin_t(float a, float b) { return fma(a, kGL3_T, float3(b)); }
  __attribute__((always_inline)) static inline Vec fma_s(float a, Vec v, float b) { return fma(float3(a), v, float3(b)); }
  __attribute__((always_inline)) static inline Vec omt() { return kGL3_OMT; }
  __attribute__((always_inline)) static inline Vec omt_s(float s) { return s * kGL3_OMT; }
  __attribute__((always_inline)) static inline Vec efail() { return kGL3_EFAIL; }
  __attribute__((always_inline)) static inline Vec w_vec() { return kGL3_W; }
  __attribute__((always_inline)) static inline Vec neg_invomt() { return kGL3_NEG_INVOMT; }
  __attribute__((always_inline)) static inline Vec invw() { return kGL3_INVW; }
  __attribute__((always_inline)) static inline float vdot(Vec a, Vec b) { return dot(a, b); }
  __attribute__((always_inline)) static inline float wdot(Vec a) { return fma(a.x + a.z, 0.277777791f, a.y * 0.444444448f); }
  __attribute__((always_inline)) static inline Vec load_q(device const float4* tbl, uint idx) { return tbl[idx].xyz; }
  __attribute__((always_inline)) static inline Vec sram_load(threadgroup const float* s, uint slot, uint lane) {
    uint base = slot * 96u + lane;
    return float3(s[base], s[base + 32u], s[base + 64u]);
  }
  __attribute__((always_inline)) static inline void sram_store(threadgroup float* s, uint slot, uint lane, Vec v) {
    uint base = slot * 96u + lane;
    s[base] = v.x; s[base + 32u] = v.y; s[base + 64u] = v.z;
  }
};

template<> struct QTraits<4> {
  using Vec = float4;
  enum : uint { kFloats = 4 };
  __attribute__((always_inline)) static inline Vec one() { return float4(1.0f); }
  __attribute__((always_inline)) static inline Vec zero() { return float4(0.0f); }
  __attribute__((always_inline)) static inline Vec add(Vec a, Vec b) { return a + b; }
  __attribute__((always_inline)) static inline Vec mul(Vec a, Vec b) { return a * b; }
  __attribute__((always_inline)) static inline Vec mul_s(Vec a, float s) { return a * s; }
  __attribute__((always_inline)) static inline Vec sel(Vec a, Vec b, bool cond) { return cond ? a : b; }
  __attribute__((always_inline)) static inline Vec lin_t(float a, float b) { return fma(a, kGL4_T, float4(b)); }
  __attribute__((always_inline)) static inline Vec fma_s(float a, Vec v, float b) { return fma(float4(a), v, float4(b)); }
  __attribute__((always_inline)) static inline Vec omt() { return kGL4_OMT; }
  __attribute__((always_inline)) static inline Vec omt_s(float s) { return s * kGL4_OMT; }
  __attribute__((always_inline)) static inline Vec efail() { return kGL4_EFAIL; }
  __attribute__((always_inline)) static inline Vec w_vec() { return kGL4_W; }
  __attribute__((always_inline)) static inline Vec neg_invomt() { return kGL4_NEG_INVOMT; }
  __attribute__((always_inline)) static inline Vec invw() { return kGL4_INVW; }
  __attribute__((always_inline)) static inline float vdot(Vec a, Vec b) { return dot(a, b); }
  __attribute__((always_inline)) static inline float wdot(Vec a) { return fma(a.x + a.w, 0.173927426f, (a.y + a.z) * 0.326072574f); }
  __attribute__((always_inline)) static inline Vec load_q(device const float4* tbl, uint idx) { return tbl[idx]; }
  __attribute__((always_inline)) static inline Vec sram_load(threadgroup const float* s, uint slot, uint lane) {
    uint base = slot * 128u + lane;
    return float4(s[base], s[base + 32u], s[base + 64u], s[base + 96u]);
  }
  __attribute__((always_inline)) static inline void sram_store(threadgroup float* s, uint slot, uint lane, Vec v) {
    uint base = slot * 128u + lane;
    s[base] = v.x; s[base + 32u] = v.y; s[base + 64u] = v.z; s[base + 96u] = v.w;
  }
};

template<> struct QTraits<5> {
  using Vec = Q5;
  enum : uint { kFloats = 5 };
  __attribute__((always_inline)) static inline Vec one() { return Q5{float4(1.0f), 1.0f}; }
  __attribute__((always_inline)) static inline Vec zero() { return Q5{float4(0.0f), 0.0f}; }
  __attribute__((always_inline)) static inline Vec add(Vec a, Vec b) { return Q5{a.lo + b.lo, a.hi + b.hi}; }
  __attribute__((always_inline)) static inline Vec mul(Vec a, Vec b) { return Q5{a.lo * b.lo, a.hi * b.hi}; }
  __attribute__((always_inline)) static inline Vec mul_s(Vec a, float s) { return Q5{a.lo * s, a.hi * s}; }
  __attribute__((always_inline)) static inline Vec sel(Vec a, Vec b, bool cond) { return Q5{cond ? a.lo : b.lo, cond ? a.hi : b.hi}; }
  __attribute__((always_inline)) static inline Vec lin_t(float a, float b) { return Q5{fma(a, kGL5_T_LO, float4(b)), fma(a, kGL5_T_HI, b)}; }
  __attribute__((always_inline)) static inline Vec fma_s(float a, Vec v, float b) { return Q5{fma(float4(a), v.lo, float4(b)), fma(a, v.hi, b)}; }
  __attribute__((always_inline)) static inline Vec omt() { return Q5{kGL5_OMT_LO, kGL5_OMT_HI}; }
  __attribute__((always_inline)) static inline Vec omt_s(float s) { return Q5{s * kGL5_OMT_LO, s * kGL5_OMT_HI}; }
  __attribute__((always_inline)) static inline Vec efail() { return Q5{kGL5_EFAIL_LO, kGL5_EFAIL_HI}; }
  __attribute__((always_inline)) static inline Vec w_vec() { return Q5{kGL5_W_LO, kGL5_W_HI}; }
  __attribute__((always_inline)) static inline Vec neg_invomt() { return Q5{kGL5_NEG_INVOMT_LO, kGL5_NEG_INVOMT_HI}; }
  __attribute__((always_inline)) static inline Vec invw() { return Q5{kGL5_INVW_LO, kGL5_INVW_HI}; }
  __attribute__((always_inline)) static inline float vdot(Vec a, Vec b) { return fma(a.hi, b.hi, dot(a.lo, b.lo)); }
  __attribute__((always_inline)) static inline float wdot(Vec a) {
    return fma(a.lo.x + a.hi, 0.118463442f, fma(a.lo.y + a.lo.w, 0.239314333f, a.lo.z * 0.284444451f));
  }
  __attribute__((always_inline)) static inline Vec load_q(device const float4* tbl, uint idx) {
    return Q5{tbl[idx * 2u], tbl[idx * 2u + 1u].x};
  }
  __attribute__((always_inline)) static inline Vec sram_load(threadgroup const float* s, uint slot, uint lane) {
    uint base = slot * 160u + lane;
    return Q5{float4(s[base], s[base + 32u], s[base + 64u], s[base + 96u]), s[base + 128u]};
  }
  __attribute__((always_inline)) static inline void sram_store(threadgroup float* s, uint slot, uint lane, Vec v) {
    uint base = slot * 160u + lane;
    s[base] = v.lo.x; s[base + 32u] = v.lo.y; s[base + 64u] = v.lo.z; s[base + 96u] = v.lo.w; s[base + 128u] = v.hi;
  }
};

template<> struct QTraits<8> {
  using Vec = Q8;
  enum : uint { kFloats = 8 };
  __attribute__((always_inline)) static inline Vec one() { return Q8{float4(1.0f), float4(1.0f)}; }
  __attribute__((always_inline)) static inline Vec zero() { return Q8{float4(0.0f), float4(0.0f)}; }
  __attribute__((always_inline)) static inline Vec add(Vec a, Vec b) { return Q8{a.lo + b.lo, a.hi + b.hi}; }
  __attribute__((always_inline)) static inline Vec mul(Vec a, Vec b) { return Q8{a.lo * b.lo, a.hi * b.hi}; }
  __attribute__((always_inline)) static inline Vec mul_s(Vec a, float s) { return Q8{a.lo * s, a.hi * s}; }
  __attribute__((always_inline)) static inline Vec sel(Vec a, Vec b, bool cond) { return Q8{cond ? a.lo : b.lo, cond ? a.hi : b.hi}; }
  __attribute__((always_inline)) static inline Vec lin_t(float a, float b) { return Q8{fma(a, kGL8_T_LO, float4(b)), fma(a, kGL8_T_HI, float4(b))}; }
  __attribute__((always_inline)) static inline Vec fma_s(float a, Vec v, float b) { return Q8{fma(float4(a), v.lo, float4(b)), fma(float4(a), v.hi, float4(b))}; }
  __attribute__((always_inline)) static inline Vec omt() { return Q8{kGL8_OMT_LO, kGL8_OMT_HI}; }
  __attribute__((always_inline)) static inline Vec omt_s(float s) { return Q8{s * kGL8_OMT_LO, s * kGL8_OMT_HI}; }
  __attribute__((always_inline)) static inline Vec efail() { return Q8{kGL8_EFAIL_LO, kGL8_EFAIL_HI}; }
  __attribute__((always_inline)) static inline Vec w_vec() { return Q8{kGL8_W_LO, kGL8_W_HI}; }
  __attribute__((always_inline)) static inline float vdot(Vec a, Vec b) { return dot(a.lo, b.lo) + dot(a.hi, b.hi); }
  __attribute__((always_inline)) static inline float wdot(Vec a) { return dot(a.lo, kGL8_W_LO) + dot(a.hi, kGL8_W_HI); }
  __attribute__((always_inline)) static inline Vec load_q(device const float4* tbl, uint idx) {
    return Q8{tbl[idx * 2u], tbl[idx * 2u + 1u]};
  }
  __attribute__((always_inline)) static inline Vec sram_load(threadgroup const float* s, uint slot, uint lane) {
    uint base = slot * 256u + lane;
    return Q8{float4(s[base], s[base + 32u], s[base + 64u], s[base + 96u]),
              float4(s[base + 128u], s[base + 160u], s[base + 192u], s[base + 224u])};
  }
  __attribute__((always_inline)) static inline void sram_store(threadgroup float* s, uint slot, uint lane, Vec v) {
    uint base = slot * 256u + lane;
    s[base] = v.lo.x; s[base + 32u] = v.lo.y; s[base + 64u] = v.lo.z; s[base + 96u] = v.lo.w;
    s[base + 128u] = v.hi.x; s[base + 160u] = v.hi.y; s[base + 192u] = v.hi.z; s[base + 224u] = v.hi.w;
  }
};

// ============================================================================
// REGISTER VALUE & INTERACTION STACKS
// ============================================================================

// Sequential push and pop keep the top of the value stack in a
// statically addressed register. Replacing a completed left subtree
// then touches only that one entry.
template<typename Vec, uint CAP> struct ShapValueStack {
  Vec values[CAP];
  __attribute__((always_inline)) inline void push(Vec v) {
    #pragma unroll
    for (uint i = CAP - 1; i > 0; --i) values[i] = values[i - 1];
    values[0] = v;
  }
  __attribute__((always_inline)) inline void pop() {
    #pragma unroll
    for (uint i = 1; i < CAP; ++i) values[i - 1] = values[i];
  }
};

template<typename Vec, uint CAP> struct RegStack {
  Vec s0, s1, s2, s3, s4, s5, s6;
  __attribute__((always_inline)) inline Vec load(uint d) const {
    if (CAP <= 4) {
      switch (d) { case 0: return s0; case 1: return s1; case 2: return s2; default: return s3; }
    } else if (CAP == 5) {
      switch (d) { case 0: return s0; case 1: return s1; case 2: return s2; case 3: return s3; default: return s4; }
    } else {
      switch (d) { case 0: return s0; case 1: return s1; case 2: return s2; case 3: return s3; case 4: return s4; case 5: return s5; default: return s6; }
    }
  }
  __attribute__((always_inline)) inline void store(uint d, Vec v) {
    if (CAP <= 4) {
      switch (d) { case 0: s0 = v; break; case 1: s1 = v; break; case 2: s2 = v; break; default: s3 = v; break; }
    } else if (CAP == 5) {
      switch (d) { case 0: s0 = v; break; case 1: s1 = v; break; case 2: s2 = v; break; case 3: s3 = v; break; default: s4 = v; break; }
    } else {
      switch (d) { case 0: s0 = v; break; case 1: s1 = v; break; case 2: s2 = v; break; case 3: s3 = v; break; case 4: s4 = v; break; case 5: s5 = v; break; default: s6 = v; break; }
    }
  }
};

template<uint CAP> struct RegFeatStack {
  uint f0, f1, f2, f3, f4, f5, f6;
  __attribute__((always_inline)) inline uint load(uint d) const {
    if (CAP <= 4) {
      switch (d) { case 0: return f0; case 1: return f1; case 2: return f2; default: return f3; }
    } else if (CAP == 5) {
      switch (d) { case 0: return f0; case 1: return f1; case 2: return f2; case 3: return f3; default: return f4; }
    } else {
      switch (d) { case 0: return f0; case 1: return f1; case 2: return f2; case 3: return f3; case 4: return f4; case 5: return f5; default: return f6; }
    }
  }
  __attribute__((always_inline)) inline void store(uint d, uint v) {
    if (CAP <= 4) {
      switch (d) { case 0: f0 = v; break; case 1: f1 = v; break; case 2: f2 = v; break; default: f3 = v; break; }
    } else if (CAP == 5) {
      switch (d) { case 0: f0 = v; break; case 1: f1 = v; break; case 2: f2 = v; break; case 3: f3 = v; break; default: f4 = v; break; }
    } else {
      switch (d) { case 0: f0 = v; break; case 1: f1 = v; break; case 2: f2 = v; break; case 3: f3 = v; break; case 4: f4 = v; break; case 5: f5 = v; break; default: f6 = v; break; }
    }
  }
};

// ============================================================================
// UNIFIED U_dq SINGLE-FMA DESCENT & TWIG UNIFORM PREP
// ============================================================================

template<uint Q>
__attribute__((always_inline)) inline typename QTraits<Q>::Vec q_descend_u(
    typename QTraits<Q>::Vec G, float w_c, typename QTraits<Q>::Vec U_dq,
    bool prev_alive, bool sat) {
  using QT = QTraits<Q>;
  float a = prev_alive ? (sat ? (w_c - 1.0f) : w_c) : 0.0f;
  float b = prev_alive ? (sat ? 1.0f : 0.0f) : w_c;
  return QT::mul(G, QT::fma_s(a, U_dq, b));
}

// Store one bit per edge. The low bit says whether the current edge
// and every earlier test of its feature passed. The initial 1 remains
// just above the root, so a new feature always has a live prefix.
inline bool shap_live(uint path, uint flags) {
  return ((path >> (flags & 0x3fu)) & 1u) != 0u;
}

struct TwigUniform {
  float m_u, d_L, d_R, vL, vR;
  bool has_repeat;
};

template<bool HasExtra>
__attribute__((always_inline)) inline TwigUniform prep_twig_uniform(
    ShapTreeNode node, uint flags, bool is_vec, uint group, float tw,
    device const float* leaf_values, uint leaf_begin, uint outputs) {
  TwigUniform tu;
  tu.has_repeat = (flags & kShapFlagRepeat) != 0u;
  if (is_vec) {
    uint packed = as_type<uint>(node.c);
    tu.vL = leaf_values[leaf_begin + (packed & 0xffffu) * outputs + group] * tw;
    tu.vR = leaf_values[leaf_begin + (packed >> 16) * outputs + group] * tw;
    tu.m_u = tu.vL * node.a + tu.vR * node.b;
    tu.d_L = tu.vL * (1.0f - node.a) - tu.vR * node.b;
    tu.d_R = tu.vR * (1.0f - node.b) - tu.vL * node.a;
  } else {
    tu.vL = 0.0f; tu.vR = 0.0f;
    tu.m_u = node.a; tu.d_L = node.b; tu.d_R = node.c;
    if (HasExtra) { tu.m_u *= tw; tu.d_L *= tw; tu.d_R *= tw; }
  }
  return tu;
}

template<uint Q, bool HasExtra, class OutAcc>
__attribute__((always_inline)) inline typename QTraits<Q>::Vec eval_twig_single(
    bool b, OutAcc out, ShapTreeNode node, uint flags, bool is_vec, uint group, float tw,
    typename QTraits<Q>::Vec cur_G, uint alive_mask,
    device const float4* quad_tbl, device const float* leaf_values,
    uint leaf_begin, uint outputs) {
  using QT = QTraits<Q>;
  using Vec = typename QT::Vec;
  TwigUniform tu = prep_twig_uniform<HasExtra>(node, flags, is_vec, group, tw,
                                               leaf_values, leaf_begin, outputs);
  if (!tu.has_repeat) {
    float d = b ? tu.d_L : tu.d_R;
    out.add(node.feature, d * QT::wdot(cur_G));
    return QT::mul(cur_G, QT::lin_t(d, tu.m_u));
  }
  Vec inv_Dq = QT::load_q(quad_tbl, node.table_idx);
  Vec U_dq = QT::mul(QT::omt_s(node.d), inv_Dq);
  Vec dw = QT::mul(QT::mul_s(QT::w_vec(), node.d), QT::mul(inv_Dq, inv_Dq));
  bool pa = shap_live(alive_mask, flags);
  float d = pa ? (b ? tu.d_L : tu.d_R) : 0.0f;
  float base = is_vec ? (pa ? (b ? tu.vL : tu.vR) : tu.m_u) : (tu.m_u + d);
  out.add(node.feature, d * QT::vdot(cur_G, dw));
  return QT::mul(cur_G, QT::fma_s(-d, U_dq, base));
}

// Both children consist of one split with two leaf children. Visit
// the three nodes without any stack traffic. Keep each walker's
// original order of additions, including when the feature repeats.
template<uint Q, bool HasExtra, bool Combined, class Row, class OutAcc>
__attribute__((always_inline)) inline typename QTraits<Q>::Vec eval_shap_quad(
    Row row, OutAcc out, ShapTreeNode node, uint flags, bool is_vec, uint group, float tw,
    typename QTraits<Q>::Vec cur_G, uint alive_mask, device const ShapTreeNode* children,
    device const float4* quad_tbl, device const ShapCatNode* cat_nodes,
    device const uint* categories, device const float* leaf_values, uint leaf_begin, uint outputs) {
  using QT = QTraits<Q>;
  using Vec = typename QT::Vec;
  // Issue all three feature reads together for shallow trees. Larger
  // quadrature vectors need the registers for live path values.
  constexpr bool early = Q <= 4 && !HasExtra;
  ShapTreeNode lnode = children[0], rnode;
  bool gl_l = eval_shap_tree_node<HasExtra>(row, lnode, lnode.flags_parent, cat_nodes, categories);
  bool gl_r;
  if (early) {
    rnode = children[1];
    gl_r = eval_shap_tree_node<HasExtra>(row, rnode, rnode.flags_parent, cat_nodes, categories);
  }
  bool gl_u = eval_shap_tree_node<HasExtra>(row, node, flags, cat_nodes, categories);
  bool has_repeat = (flags & kShapFlagRepeat) != 0u;
  bool pa = shap_live(alive_mask, flags);
  Vec inv_Dq = QT::one(), U_dq = QT::omt();
  if (has_repeat) {
    inv_Dq = QT::load_q(quad_tbl, node.table_idx + 2u);
    U_dq = QT::mul(QT::omt_s(node.d), inv_Dq);
  }
  Vec e_fail = has_repeat ? QT::mul(QT::efail(), inv_Dq) : QT::efail();

  Vec G_L = q_descend_u<Q>(cur_G, node.a, U_dq, pa, gl_u);
  Vec H_L = eval_twig_single<Q, HasExtra>(gl_l, out, lnode, lnode.flags_parent & 0xffffu, is_vec, group, tw,
                                          G_L, (alive_mask << 1) | uint(pa && gl_u),
                                          quad_tbl, leaf_values, leaf_begin, outputs);
  float c_u = pa ? QT::vdot(H_L, QT::sel(QT::load_q(quad_tbl, node.table_idx), e_fail, gl_u)) : 0.0f;

  if (!Combined) out.add(node.feature, c_u);
  Vec G_R = q_descend_u<Q>(cur_G, node.b, U_dq, pa, !gl_u);
  if (!early) {
    rnode = children[1];
    gl_r = eval_shap_tree_node<HasExtra>(row, rnode, rnode.flags_parent, cat_nodes, categories);
  }
  Vec H_R = eval_twig_single<Q, HasExtra>(gl_r, out, rnode, rnode.flags_parent & 0xffffu, is_vec, group, tw,
                                          G_R, (alive_mask << 1) | uint(pa && !gl_u),
                                          quad_tbl, leaf_values, leaf_begin, outputs);
  float right = pa ? QT::vdot(H_R, QT::sel(QT::load_q(quad_tbl, node.table_idx + 1u), e_fail, !gl_u)) : 0.0f;
  out.add(node.feature, Combined ? c_u + right : right);
  return Combined ? QT::add(H_L, H_R) : QT::add(H_R, H_L);
}

// ============================================================================
// FAMILY 1A: ZERO-ALLOCA r64 ENGINE (2 ROWS PER THREAD = 64 ROWS / SIMD!)
// ============================================================================

template<uint Q, bool HasExtra, class Row, class OutAcc>
__attribute__((always_inline)) inline void walk_tree_r64_sram(
    Row row0, Row row1, OutAcc out0, OutAcc out1,
    ShapTreeMeta meta, uint group, float tw,
    device const ShapTreeNode* nodes, device const float4* quad_tbl,
    device const ShapCatNode* cat_nodes, device const uint* categories,
    device const float* leaf_values, threadgroup float* s_stack, uint lane) {
  using QT = QTraits<Q>;
  using Vec = typename QT::Vec;


  uint cur_idx = 0u, depth = 0u;
  uint am0 = 1u, am1 = 1u;
  Vec cur_G0 = QT::one(), cur_G1 = QT::one();
  Vec ret0 = QT::zero(), ret1 = QT::zero();
  bool is_vec = HasExtra && (meta.outputs > 1u);

  for (;;) {
    ShapTreeNode node = nodes[meta.node_begin + cur_idx++];
    uint flags = node.flags_parent & 0xffffu;

    if ((flags & kShapFlagTwigMask) == kShapFlagTwigMask) {
      TwigUniform tu = prep_twig_uniform<HasExtra>(node, flags, is_vec, group, tw,
                                                   leaf_values, meta.leaf_begin, meta.outputs);
      bool b0 = eval_shap_tree_node<HasExtra>(row0, node, flags, cat_nodes, categories);
      bool b1 = eval_shap_tree_node<HasExtra>(row1, node, flags, cat_nodes, categories);
      if (!tu.has_repeat) {
        float d0 = b0 ? tu.d_L : tu.d_R;
        float d1 = b1 ? tu.d_L : tu.d_R;
        out0.add(node.feature, d0 * QT::wdot(cur_G0));
        out1.add(node.feature, d1 * QT::wdot(cur_G1));
        ret0 = QT::mul(cur_G0, QT::lin_t(d0, tu.m_u));
        ret1 = QT::mul(cur_G1, QT::lin_t(d1, tu.m_u));
      } else {
        Vec inv_Dq = QT::load_q(quad_tbl, node.table_idx);
        Vec U_dq = QT::mul(QT::omt_s(node.d), inv_Dq);
        Vec dw = QT::mul(QT::mul_s(QT::w_vec(), node.d), QT::mul(inv_Dq, inv_Dq));
        bool pa0 = shap_live(am0, flags);
        bool pa1 = shap_live(am1, flags);
        float d0 = pa0 ? (b0 ? tu.d_L : tu.d_R) : 0.0f;
        float d1 = pa1 ? (b1 ? tu.d_L : tu.d_R) : 0.0f;
        float base0 = is_vec ? (pa0 ? (b0 ? tu.vL : tu.vR) : tu.m_u) : (tu.m_u + d0);
        float base1 = is_vec ? (pa1 ? (b1 ? tu.vL : tu.vR) : tu.m_u) : (tu.m_u + d1);
        out0.add(node.feature, d0 * QT::vdot(cur_G0, dw));
        out1.add(node.feature, d1 * QT::vdot(cur_G1, dw));
        ret0 = QT::mul(cur_G0, QT::fma_s(-d0, U_dq, base0));
        ret1 = QT::mul(cur_G1, QT::fma_s(-d1, U_dq, base1));
      }
    } else if (flags & kShapFlagLeftLeaf) {
      bool has_repeat = (flags & kShapFlagRepeat) != 0u;
      Vec inv_Dq = has_repeat ? QT::load_q(quad_tbl, node.table_idx + 1u) : QT::one();
      Vec U_dq = has_repeat ? QT::mul(QT::omt_s(node.d), inv_Dq) : QT::omt();
      float vL;
      if (is_vec) {
        uint l_idx = as_type<uint>(node.c) & 0xffffu;
        vL = leaf_values[meta.leaf_begin + l_idx * meta.outputs + group] * tw;
      } else {
        vL = HasExtra ? (node.c * tw) : node.c;
      }
      float vw = vL * node.a;
      float d_sat = vL * (1.0f - node.a);
      bool b0 = eval_shap_tree_node<HasExtra>(row0, node, flags, cat_nodes, categories);
      bool b1 = eval_shap_tree_node<HasExtra>(row1, node, flags, cat_nodes, categories);
      bool pa0 = shap_live(am0, flags);
      bool pa1 = shap_live(am1, flags);
      float d0 = pa0 ? (b0 ? d_sat : -vw) : 0.0f;
      float d1 = pa1 ? (b1 ? d_sat : -vw) : 0.0f;
      Vec HL0, HL1;
      if (!has_repeat) {
        out0.add(node.feature, d0 * QT::wdot(cur_G0));
        out1.add(node.feature, d1 * QT::wdot(cur_G1));
        HL0 = QT::mul(cur_G0, QT::lin_t(d0, vw));
        HL1 = QT::mul(cur_G1, QT::lin_t(d1, vw));
      } else {
        Vec dw = QT::mul(QT::mul_s(QT::w_vec(), node.d), QT::mul(inv_Dq, inv_Dq));
        float base0 = pa0 ? (b0 ? vL : 0.0f) : vw;
        float base1 = pa1 ? (b1 ? vL : 0.0f) : vw;
        out0.add(node.feature, d0 * QT::vdot(cur_G0, dw));
        out1.add(node.feature, d1 * QT::vdot(cur_G1, dw));
        HL0 = QT::mul(cur_G0, QT::fma_s(-d0, U_dq, base0));
        HL1 = QT::mul(cur_G1, QT::fma_s(-d1, U_dq, base1));
      }
      QT::sram_store(s_stack, depth * 2u, lane, HL0);
      QT::sram_store(s_stack, depth * 2u + 1u, lane, HL1);
      am0 = (am0 << 1) | uint(pa0 && !b0);
      am1 = (am1 << 1) | uint(pa1 && !b1);
      cur_G0 = q_descend_u<Q>(cur_G0, node.b, U_dq, pa0, !b0);
      cur_G1 = q_descend_u<Q>(cur_G1, node.b, U_dq, pa1, !b1);
      ++depth;
      continue;
    } else {
      bool has_repeat = (flags & kShapFlagRepeat) != 0u;
      Vec U_dq = QT::omt();
      if (has_repeat) {
        Vec inv_Dq = QT::load_q(quad_tbl, shap_inv_dq_offset(node, flags));
        U_dq = QT::mul(QT::omt_s(node.d), inv_Dq);
      }
      bool b0 = eval_shap_tree_node<HasExtra>(row0, node, flags, cat_nodes, categories);
      bool b1 = eval_shap_tree_node<HasExtra>(row1, node, flags, cat_nodes, categories);
      bool pa0 = shap_live(am0, flags);
      bool pa1 = shap_live(am1, flags);
      QT::sram_store(s_stack, depth * 2u, lane, cur_G0);
      QT::sram_store(s_stack, depth * 2u + 1u, lane, cur_G1);
      am0 = (am0 << 1) | uint(pa0 && b0);
      am1 = (am1 << 1) | uint(pa1 && b1);
      cur_G0 = q_descend_u<Q>(cur_G0, node.a, U_dq, pa0, b0);
      cur_G1 = q_descend_u<Q>(cur_G1, node.a, U_dq, pa1, b1);
      ++depth;
      continue;
    }

    uint edge = node.flags_parent;
    while (depth > 0u) {
      --depth;
      bool passed0 = (am0 & 1u) != 0u;
      bool passed1 = (am1 & 1u) != 0u;
      am0 >>= 1;
      am1 >>= 1;
      bool from_right = (edge & kShapFlagRightChild) != 0;
      ShapTreeNode pnode = nodes[meta.node_begin + (edge >> 16)];
      edge = pnode.flags_parent;
      uint pflags = pnode.flags_parent & 0xffffu;
      bool p_has_repeat = (pflags & kShapFlagRepeat) != 0u;
      Vec p_inv_Dq = p_has_repeat ? QT::load_q(quad_tbl, shap_inv_dq_offset(pnode, pflags)) : QT::one();
      Vec p_efail = p_has_repeat ? QT::mul(QT::efail(), p_inv_Dq) : QT::efail();
      bool p_pa0 = shap_live(am0, pflags);
      bool p_pa1 = shap_live(am1, pflags);

      if (!from_right) {
        Vec e_pass_L = QT::load_q(quad_tbl, pnode.table_idx);
        float c0 = p_pa0 ? QT::vdot(ret0, QT::sel(e_pass_L, p_efail, passed0)) : 0.0f;
        float c1 = p_pa1 ? QT::vdot(ret1, QT::sel(e_pass_L, p_efail, passed1)) : 0.0f;
        Vec Gp0 = QT::sram_load(s_stack, depth * 2u, lane);
        Vec Gp1 = QT::sram_load(s_stack, depth * 2u + 1u, lane);
        Vec p_U_dq = p_has_repeat ? QT::mul(QT::omt_s(pnode.d), p_inv_Dq) : QT::omt();
        if (pflags & kShapFlagRightLeaf) {
          float vR;
          if (is_vec) {
            uint r_idx = as_type<uint>(pnode.c) >> 16;
            vR = leaf_values[meta.leaf_begin + r_idx * meta.outputs + group] * tw;
          } else {
            vR = HasExtra ? (pnode.c * tw) : pnode.c;
          }
          float vw = vR * pnode.b;
          float d_sat = vR * (1.0f - pnode.b);
          float d0 = p_pa0 ? (!passed0 ? d_sat : -vw) : 0.0f;
          float d1 = p_pa1 ? (!passed1 ? d_sat : -vw) : 0.0f;
          Vec HR0, HR1;
          if (!p_has_repeat) {
            c0 += d0 * QT::wdot(Gp0);
            c1 += d1 * QT::wdot(Gp1);
            HR0 = QT::mul(Gp0, QT::lin_t(d0, vw));
            HR1 = QT::mul(Gp1, QT::lin_t(d1, vw));
          } else {
            Vec p_dw = QT::mul(QT::mul_s(QT::w_vec(), pnode.d), QT::mul(p_inv_Dq, p_inv_Dq));
            float base0 = p_pa0 ? (!passed0 ? vR : 0.0f) : vw;
            float base1 = p_pa1 ? (!passed1 ? vR : 0.0f) : vw;
            c0 += d0 * QT::vdot(Gp0, p_dw);
            c1 += d1 * QT::vdot(Gp1, p_dw);
            HR0 = QT::mul(Gp0, QT::fma_s(-d0, p_U_dq, base0));
            HR1 = QT::mul(Gp1, QT::fma_s(-d1, p_U_dq, base1));
          }
          out0.add(pnode.feature, c0);
          out1.add(pnode.feature, c1);
          ret0 = QT::add(ret0, HR0);
          ret1 = QT::add(ret1, HR1);
          continue;
        }
        out0.add(pnode.feature, c0);
        out1.add(pnode.feature, c1);
        QT::sram_store(s_stack, depth * 2u, lane, ret0);
        QT::sram_store(s_stack, depth * 2u + 1u, lane, ret1);
        am0 = (am0 << 1) | uint(p_pa0 && !passed0);
        am1 = (am1 << 1) | uint(p_pa1 && !passed1);
        cur_G0 = q_descend_u<Q>(Gp0, pnode.b, p_U_dq, p_pa0, !passed0);
        cur_G1 = q_descend_u<Q>(Gp1, pnode.b, p_U_dq, p_pa1, !passed1);
        ++depth;
        break;
      } else {
        uint e_r_off = pnode.table_idx + ((pflags & kShapFlagLeftLeaf) ? 0u : 1u);
        Vec e_pass_R = QT::load_q(quad_tbl, e_r_off);
        float c0 = p_pa0 ? QT::vdot(ret0, QT::sel(e_pass_R, p_efail, passed0)) : 0.0f;
        float c1 = p_pa1 ? QT::vdot(ret1, QT::sel(e_pass_R, p_efail, passed1)) : 0.0f;
        out0.add(pnode.feature, c0);
        out1.add(pnode.feature, c1);
        ret0 = QT::add(ret0, QT::sram_load(s_stack, depth * 2u, lane));
        ret1 = QT::add(ret1, QT::sram_load(s_stack, depth * 2u + 1u, lane));
      }
    }
    if (depth == 0u) break;
  }
}

// ============================================================================
// FAMILY 1B: ZERO-SRAM r32 REG-VALSTACK + TIGHT-QUAD ENGINE (Q=2, 3, max_quad<=5)
// ZERO threadgroup SRAM when paired with ColMajorOut -> max SIMD occupancy!
// ============================================================================

template<uint Q, uint CAP, bool HasExtra, bool UseQuad, class Row, class OutAcc>
__attribute__((always_inline)) inline void walk_tree_r32_reg(
    Row row, OutAcc out, ShapTreeMeta meta, uint group, float tw,
    device const ShapTreeNode* nodes, device const float4* quad_tbl,
    device const ShapCatNode* cat_nodes, device const uint* categories,
    device const float* leaf_values) {
  using QT = QTraits<Q>;
  using Vec = typename QT::Vec;

  ShapValueStack<Vec, CAP> val_stack{};

  uint cur_idx = 0u;
  uint alive_mask = 1u;
  Vec cur_G = QT::one(), ret = QT::zero();
  bool is_vec = HasExtra && (meta.outputs > 1u);

  for (;;) {
    ShapTreeNode node = nodes[meta.node_begin + cur_idx++];
    uint flags = node.flags_parent & 0xffffu;

    if ((flags & kShapFlagTwigMask) == kShapFlagTwigMask) {
      bool gl = eval_shap_tree_node<HasExtra>(row, node, flags, cat_nodes, categories);
      ret = eval_twig_single<Q, HasExtra>(gl, out, node, flags, is_vec, group, tw,
                                          cur_G, alive_mask, quad_tbl, leaf_values, meta.leaf_begin, meta.outputs);
    } else if (UseQuad && (flags & kShapFlagQuad)) {
      auto children = nodes + meta.node_begin + cur_idx;
      ret = eval_shap_quad<Q, HasExtra, true>(row, out, node, flags, is_vec, group, tw,
          cur_G, alive_mask, children, quad_tbl, cat_nodes, categories,
          leaf_values, meta.leaf_begin, meta.outputs);
      cur_idx += 2u;
    } else if (flags & kShapFlagLeftLeaf) {
      bool b = eval_shap_tree_node<HasExtra>(row, node, flags, cat_nodes, categories);
      bool has_repeat = (flags & kShapFlagRepeat) != 0u;
      bool pa = shap_live(alive_mask, flags);
      Vec inv_Dq = QT::one(), U_dq = QT::omt();
      if (has_repeat) {
        inv_Dq = QT::load_q(quad_tbl, node.table_idx + 1u);
        U_dq = QT::mul(QT::omt_s(node.d), inv_Dq);
      }
      float vL;
      if (is_vec) {
        uint l_idx = as_type<uint>(node.c) & 0xffffu;
        vL = leaf_values[meta.leaf_begin + l_idx * meta.outputs + group] * tw;
      } else {
        vL = HasExtra ? (node.c * tw) : node.c;
      }
      float vw = vL * node.a;
      float d = pa ? (b ? (vL * (1.0f - node.a)) : -vw) : 0.0f;
      Vec HL;
      if (!has_repeat) {
        out.add(node.feature, d * QT::wdot(cur_G));
        HL = QT::mul(cur_G, QT::lin_t(d, vw));
      } else {
        Vec dw = QT::mul(QT::mul_s(QT::w_vec(), node.d), QT::mul(inv_Dq, inv_Dq));
        float base = pa ? (b ? vL : 0.0f) : vw;
        out.add(node.feature, d * QT::vdot(cur_G, dw));
        HL = QT::mul(cur_G, QT::fma_s(-d, U_dq, base));
      }
      val_stack.push(HL);
      alive_mask = (alive_mask << 1) | uint(pa && !b);
      cur_G = q_descend_u<Q>(cur_G, node.b, U_dq, pa, !b);
      continue;
    } else {
      bool b = eval_shap_tree_node<HasExtra>(row, node, flags, cat_nodes, categories);
      bool has_repeat = (flags & kShapFlagRepeat) != 0u;
      bool pa = shap_live(alive_mask, flags);
      Vec U_dq = QT::omt();
      if (has_repeat) {
        Vec inv_Dq = QT::load_q(quad_tbl, shap_inv_dq_offset(node, flags));
        U_dq = QT::mul(QT::omt_s(node.d), inv_Dq);
      }
      val_stack.push(cur_G);
      alive_mask = (alive_mask << 1) | uint(pa && b);
      cur_G = q_descend_u<Q>(cur_G, node.a, U_dq, pa, b);
      continue;
    }

    uint edge = node.flags_parent;
    // The sentinel bit is set on entry and shifted once per edge.
    // Only the root has no path bits below it.
    while (alive_mask != 1u) {
      bool passed = (alive_mask & 1u) != 0u;
      alive_mask >>= 1;
      bool from_right = (edge & kShapFlagRightChild) != 0;
      ShapTreeNode pnode = nodes[meta.node_begin + (edge >> 16)];
      edge = pnode.flags_parent;
      uint pflags = pnode.flags_parent & 0xffffu;
      bool p_has_repeat = (pflags & kShapFlagRepeat) != 0u;
      bool p_pa = shap_live(alive_mask, pflags);
      Vec p_inv_Dq = QT::one();
      if (p_has_repeat) {
        p_inv_Dq = QT::load_q(quad_tbl, shap_inv_dq_offset(pnode, pflags));
      }
      Vec p_efail = p_has_repeat ? QT::mul(QT::efail(), p_inv_Dq) : QT::efail();

      if (!from_right) {
        Vec e_pass_L = QT::load_q(quad_tbl, pnode.table_idx);
        float c = p_pa ? QT::vdot(ret, QT::sel(e_pass_L, p_efail, passed)) : 0.0f;
        Vec Gp = val_stack.values[0];
        Vec p_U_dq = p_has_repeat ? QT::mul(QT::omt_s(pnode.d), p_inv_Dq) : QT::omt();
        if (pflags & kShapFlagRightLeaf) {
          float vR;
          if (is_vec) {
            uint r_idx = as_type<uint>(pnode.c) >> 16;
            vR = leaf_values[meta.leaf_begin + r_idx * meta.outputs + group] * tw;
          } else {
            vR = HasExtra ? (pnode.c * tw) : pnode.c;
          }
          float vw = vR * pnode.b;
          float d = p_pa ? (!passed ? (vR * (1.0f - pnode.b)) : -vw) : 0.0f;
          Vec HR;
          if (!p_has_repeat) {
            c += d * QT::wdot(Gp);
            HR = QT::mul(Gp, QT::lin_t(d, vw));
          } else {
            Vec p_dw = QT::mul(QT::mul_s(QT::w_vec(), pnode.d), QT::mul(p_inv_Dq, p_inv_Dq));
            float base = p_pa ? (!passed ? vR : 0.0f) : vw;
            c += d * QT::vdot(Gp, p_dw);
            HR = QT::mul(Gp, QT::fma_s(-d, p_U_dq, base));
          }
          out.add(pnode.feature, c);
          ret = QT::add(ret, HR);
          val_stack.pop();
          continue;
        }
        out.add(pnode.feature, c);
        val_stack.values[0] = ret;
        alive_mask = (alive_mask << 1) | uint(p_pa && !passed);
        cur_G = q_descend_u<Q>(Gp, pnode.b, p_U_dq, p_pa, !passed);
        break;
      } else {
        uint e_r_off = pnode.table_idx + ((pflags & kShapFlagLeftLeaf) ? 0u : 1u);
        Vec e_pass_R = QT::load_q(quad_tbl, e_r_off);
        float c = p_pa ? QT::vdot(ret, QT::sel(e_pass_R, p_efail, passed)) : 0.0f;
        out.add(pnode.feature, c);
        ret = QT::add(ret, val_stack.values[0]);
        val_stack.pop();
      }
    }
    if (alive_mask == 1u) break;
  }
}

// ============================================================================
// FAMILY 1C: ZERO-ALLOCA r32 SRAM-STACK ENGINE (Q=4, 5, 8 & deep trees)
// ============================================================================

template<uint Q, bool HasExtra, class Row, class OutAcc>
__attribute__((always_inline)) inline void walk_tree_r32_sram(
    Row row, OutAcc out, ShapTreeMeta meta, uint group, float tw,
    device const ShapTreeNode* nodes, device const float4* quad_tbl,
    device const ShapCatNode* cat_nodes, device const uint* categories,
    device const float* leaf_values, threadgroup float* s_stack, uint lane) {
  using QT = QTraits<Q>;
  using Vec = typename QT::Vec;


  uint cur_idx = 0u, depth = 0u;
  uint alive_mask = 1u;
  Vec cur_G = QT::one(), ret = QT::zero();
  bool is_vec = HasExtra && (meta.outputs > 1u);

  for (;;) {
    ShapTreeNode node = nodes[meta.node_begin + cur_idx++];
    uint flags = node.flags_parent & 0xffffu;

    if ((flags & kShapFlagTwigMask) == kShapFlagTwigMask) {
      bool gl = eval_shap_tree_node<HasExtra>(row, node, flags, cat_nodes, categories);
      ret = eval_twig_single<Q, HasExtra>(gl, out, node, flags, is_vec, group, tw,
                                          cur_G, alive_mask, quad_tbl, leaf_values, meta.leaf_begin, meta.outputs);
    } else if (flags & kShapFlagQuad) {
      auto children = nodes + meta.node_begin + cur_idx;
      ret = eval_shap_quad<Q, HasExtra, false>(row, out, node, flags, is_vec, group, tw,
          cur_G, alive_mask, children, quad_tbl, cat_nodes, categories,
          leaf_values, meta.leaf_begin, meta.outputs);
      cur_idx += 2u;
    } else if (flags & kShapFlagLeftLeaf) {
      bool b = eval_shap_tree_node<HasExtra>(row, node, flags, cat_nodes, categories);
      bool has_repeat = (flags & kShapFlagRepeat) != 0u;
      bool pa = shap_live(alive_mask, flags);
      Vec inv_Dq = QT::one(), U_dq = QT::omt();
      if (has_repeat) {
        inv_Dq = QT::load_q(quad_tbl, node.table_idx + 1u);
        U_dq = QT::mul(QT::omt_s(node.d), inv_Dq);
      }
      float vL;
      if (is_vec) {
        uint l_idx = as_type<uint>(node.c) & 0xffffu;
        vL = leaf_values[meta.leaf_begin + l_idx * meta.outputs + group] * tw;
      } else {
        vL = HasExtra ? (node.c * tw) : node.c;
      }
      float vw = vL * node.a;
      float d = pa ? (b ? (vL * (1.0f - node.a)) : -vw) : 0.0f;
      Vec HL;
      if (!has_repeat) {
        out.add(node.feature, d * QT::wdot(cur_G));
        HL = QT::mul(cur_G, QT::lin_t(d, vw));
      } else {
        Vec dw = QT::mul(QT::mul_s(QT::w_vec(), node.d), QT::mul(inv_Dq, inv_Dq));
        float base = pa ? (b ? vL : 0.0f) : vw;
        out.add(node.feature, d * QT::vdot(cur_G, dw));
        HL = QT::mul(cur_G, QT::fma_s(-d, U_dq, base));
      }
      QT::sram_store(s_stack, depth, lane, HL);
      alive_mask = (alive_mask << 1) | uint(pa && !b);
      cur_G = q_descend_u<Q>(cur_G, node.b, U_dq, pa, !b);
      ++depth;
      continue;
    } else {
      bool b = eval_shap_tree_node<HasExtra>(row, node, flags, cat_nodes, categories);
      bool has_repeat = (flags & kShapFlagRepeat) != 0u;
      bool pa = shap_live(alive_mask, flags);
      Vec U_dq = QT::omt();
      if (has_repeat) {
        Vec inv_Dq = QT::load_q(quad_tbl, shap_inv_dq_offset(node, flags));
        U_dq = QT::mul(QT::omt_s(node.d), inv_Dq);
      }
      QT::sram_store(s_stack, depth, lane, cur_G);
      alive_mask = (alive_mask << 1) | uint(pa && b);
      cur_G = q_descend_u<Q>(cur_G, node.a, U_dq, pa, b);
      ++depth;
      continue;
    }

    uint edge = node.flags_parent;
    while (depth > 0u) {
      --depth;
      bool passed = (alive_mask & 1u) != 0u;
      alive_mask >>= 1;
      bool from_right = (edge & kShapFlagRightChild) != 0;
      ShapTreeNode pnode = nodes[meta.node_begin + (edge >> 16)];
      edge = pnode.flags_parent;
      uint pflags = pnode.flags_parent & 0xffffu;
      bool p_has_repeat = (pflags & kShapFlagRepeat) != 0u;
      bool p_pa = shap_live(alive_mask, pflags);
      Vec p_inv_Dq = QT::one();
      if (p_has_repeat) {
        p_inv_Dq = QT::load_q(quad_tbl, shap_inv_dq_offset(pnode, pflags));
      }
      Vec p_efail = p_has_repeat ? QT::mul(QT::efail(), p_inv_Dq) : QT::efail();

      if (!from_right) {
        Vec e_pass_L = QT::load_q(quad_tbl, pnode.table_idx);
        float c = p_pa ? QT::vdot(ret, QT::sel(e_pass_L, p_efail, passed)) : 0.0f;
        Vec Gp = QT::sram_load(s_stack, depth, lane);
        Vec p_U_dq = p_has_repeat ? QT::mul(QT::omt_s(pnode.d), p_inv_Dq) : QT::omt();
        if (pflags & kShapFlagRightLeaf) {
          float vR;
          if (is_vec) {
            uint r_idx = as_type<uint>(pnode.c) >> 16;
            vR = leaf_values[meta.leaf_begin + r_idx * meta.outputs + group] * tw;
          } else {
            vR = HasExtra ? (pnode.c * tw) : pnode.c;
          }
          float vw = vR * pnode.b;
          float d = p_pa ? (!passed ? (vR * (1.0f - pnode.b)) : -vw) : 0.0f;
          Vec HR;
          if (!p_has_repeat) {
            c += d * QT::wdot(Gp);
            HR = QT::mul(Gp, QT::lin_t(d, vw));
          } else {
            Vec p_dw = QT::mul(QT::mul_s(QT::w_vec(), pnode.d), QT::mul(p_inv_Dq, p_inv_Dq));
            float base = p_pa ? (!passed ? vR : 0.0f) : vw;
            c += d * QT::vdot(Gp, p_dw);
            HR = QT::mul(Gp, QT::fma_s(-d, p_U_dq, base));
          }
          out.add(pnode.feature, c);
          ret = QT::add(ret, HR);
          continue;
        }
        out.add(pnode.feature, c);
        QT::sram_store(s_stack, depth, lane, ret);
        alive_mask = (alive_mask << 1) | uint(p_pa && !passed);
        cur_G = q_descend_u<Q>(Gp, pnode.b, p_U_dq, p_pa, !passed);
        ++depth;
        break;
      } else {
        uint e_r_off = pnode.table_idx + ((pflags & kShapFlagLeftLeaf) ? 0u : 1u);
        Vec e_pass_R = QT::load_q(quad_tbl, e_r_off);
        float c = p_pa ? QT::vdot(ret, QT::sel(e_pass_R, p_efail, passed)) : 0.0f;
        out.add(pnode.feature, c);
        ret = QT::add(ret, QT::sram_load(s_stack, depth, lane));
      }
    }
    if (depth == 0u) break;
  }
}

// ============================================================================
// DISPATCH WRAPPERS FOR r64 AND r32 (WITH ZERO-ATOMIC K-WAY grid.z CHUNKING!)
// ============================================================================

template<uint Q, bool HasExtra, uint OutMode>
__attribute__((always_inline)) inline void run_shap_r64_xt(
    device const float* x_t,
    device const ShapTreeNode* nodes,
    device const ShapTreeMeta* metas,
    device const float4* quad_tbl,
    device const ShapCatNode* cat_nodes,
    device const uint* categories,
    device const float* leaf_values,
    device const float* group_bias,
    device const float* margin,
    device const float* weights,
    device float* output,
    constant ShapTreeParams& p,
    threadgroup float* smem,
    uint3 block, uint tid, uint tg_threads) {
  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint num_sgs = tg_threads >> 5;
  uint base_row = (block.x * num_sgs + sg) * 64u;
  uint group = block.y;
  uint chunk = block.z;
  if (group >= p.groups || base_row >= p.rows) return;
  uint valid_rows = min(64u, p.rows - base_row);
  ulong out_cols = ulong(p.cols) + 1ul;
  bool accum = (p.padding & 1u) != 0u;
  uint chunks = (OutMode == 1u) ? max(1u, p.padding >> 8) : 1u;
  uint t_per = (p.trees + chunks - 1u) / chunks;
  uint t_beg = chunk * t_per;
  uint t_end = min(p.trees, t_beg + t_per);

  uint stack_floats = p.active_cols * 2u * QTraits<Q>::kFloats * 32u;
  uint out_floats = (OutMode == 0u) ? (p.cols * 65u) : 0u;
  threadgroup float* sg_mem = smem + sg * (stack_floats + out_floats);
  threadgroup float* s_stack = sg_mem;
  threadgroup float* s_out = sg_mem + stack_floats;

  ulong c_off = (ulong(chunk) * p.groups + group) * ulong(p.cols) * ulong(p.rows);
  if (OutMode == 0u) {
    for (uint c = 0; c < p.cols; ++c) {
      s_out[c * 65u + lane] = 0.0f;
      s_out[c * 65u + 32u + lane] = 0.0f;
    }
  } else {
    if (!accum) {
      if (lane < valid_rows) {
        device float* col_base = output + c_off + (base_row + lane);
        for (uint c = 0; c < p.cols; ++c) col_base[ulong(c) * p.rows] = 0.0f;
      }
      if (32u + lane < valid_rows) {
        device float* col_base = output + c_off + (base_row + 32u + lane);
        for (uint c = 0; c < p.cols; ++c) col_base[ulong(c) * p.rows] = 0.0f;
      }
    }
    if (t_beg >= t_end) return;
  }

  uint my_r0 = min(lane, valid_rows - 1u);
  uint my_r1 = min(32u + lane, valid_rows - 1u);
  uint my_row0 = base_row + my_r0;
  uint my_row1 = base_row + my_r1;
  bool v0 = lane < valid_rows;
  bool v1 = (32u + lane) < valid_rows;

  ColMajorRow<HasExtra> r0{x_t + my_row0, p.rows}, r1{x_t + my_row1, p.rows};
  for (uint t = t_beg; t < t_end; ++t) {
    ShapTreeMeta meta = metas[t];
    if ((meta.outputs == 1u && meta.group != group) || meta.round < p.begin || meta.round >= p.end) continue;
    float tw = (HasExtra && p.has_tree_weights) ? weights[meta.tree_id] : 1.0f;
    if (HasExtra && tw == 0.0f) continue;

    if (OutMode == 0u) {
      ColSramOut65 o0{s_out + lane}, o1{s_out + 32u + lane};
      walk_tree_r64_sram<Q, HasExtra>(r0, r1, o0, o1, meta, group, tw, nodes, quad_tbl,
                                            cat_nodes, categories, leaf_values, s_stack, lane);
    } else {
      ColMajorOut<HasExtra> o0{output + c_off + my_row0, p.rows, v0};
      ColMajorOut<HasExtra> o1{output + c_off + my_row1, p.rows, v1};
      walk_tree_r64_sram<Q, HasExtra>(r0, r1, o0, o1, meta, group, tw, nodes, quad_tbl,
                                            cat_nodes, categories, leaf_values, s_stack, lane);
    }
  }

  if (OutMode == 0u) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float g_bias = group_bias[group];
    if (!accum) {
      for (uint r = 0; r < valid_rows; ++r) {
        ulong row_off = (ulong(base_row + r) * p.groups + group) * out_cols;
        for (uint c = lane; c < p.cols; c += 32u) output[row_off + c] = s_out[c * 65u + r];
        if (lane == 0u) {
          float b = g_bias + (p.has_margin ? margin[ulong(base_row + r) * p.groups + group] : 0.0f);
          output[row_off + p.cols] = b;
        }
      }
    } else {
      for (uint r = 0; r < valid_rows; ++r) {
        ulong row_off = (ulong(base_row + r) * p.groups + group) * out_cols;
        for (uint c = lane; c < p.cols; c += 32u) output[row_off + c] += s_out[c * 65u + r];
      }
    }
  }
}

// UseReg: true -> walk_tree_r32_reg (0 B stack SRAM!), false -> walk_tree_r32_sram (SRAM stack!)
template<uint Q, uint CAP, bool HasExtra, bool UseReg, bool UseQuad, uint InMode, uint OutMode>
__attribute__((always_inline)) inline void run_shap_r32(
    device const float* data,
    device const uint* csr_row_ptr,
    device const uint* csr_col_idx,
    device const float* csr_val,
    device const ShapTreeNode* nodes,
    device const ShapTreeMeta* metas,
    device const float4* quad_tbl,
    device const ShapCatNode* cat_nodes,
    device const uint* categories,
    device const float* leaf_values,
    device const float* group_bias,
    device const float* margin,
    device const float* weights,
    device float* output,
    constant ShapTreeParams& p,
    threadgroup float* smem,
    uint3 block, uint tid, uint tg_threads) {
  uint sg = tid >> 5;
  uint lane = tid & 31u;
  uint num_sgs = tg_threads >> 5;
  uint base_row = (block.x * num_sgs + sg) * 32u;
  uint group = block.y;
  uint chunk = block.z;
  if (group >= p.groups || base_row >= p.rows) return;
  uint valid_rows = min(32u, p.rows - base_row);
  ulong out_cols = ulong(p.cols) + 1ul;
  bool accum = (p.padding & 1u) != 0u;
  uint chunks = (OutMode == 1u) ? max(1u, p.padding >> 8) : 1u;
  uint t_per = (p.trees + chunks - 1u) / chunks;
  uint t_beg = chunk * t_per;
  uint t_end = min(p.trees, t_beg + t_per);

  uint stack_floats = UseReg ? 0u : (p.active_cols * QTraits<Q>::kFloats * 32u);
  uint out_floats = (OutMode == 0u) ? (p.cols * 33u) : 0u;
  uint x_stride = p.stride;
  uint x_floats = (InMode == 2u) ? (32u * x_stride) : 0u;
  threadgroup float* sg_mem = smem + sg * (stack_floats + out_floats + x_floats);
  threadgroup float* s_stack = sg_mem;
  threadgroup float* s_out = sg_mem + stack_floats;
  threadgroup float* s_x = s_out + out_floats;

  ulong c_off = (ulong(chunk) * p.groups + group) * ulong(p.cols) * ulong(p.rows);
  if (OutMode == 0u) {
    for (uint c = 0; c < p.cols; ++c) s_out[c * 33u + lane] = 0.0f;
  } else if (OutMode == 1u) {
    if (!accum && lane < valid_rows) {
      device float* col_base = output + c_off + (base_row + lane);
      for (uint c = 0; c < p.cols; ++c) col_base[ulong(c) * p.rows] = 0.0f;
    }
    if (t_beg >= t_end) return;
  } else {
    if (!accum) {
      for (uint r = 0; r < valid_rows; ++r) {
        ulong row_off = (ulong(base_row + r) * p.groups + group) * out_cols;
        for (uint c = lane; c < p.cols; c += 32u) output[row_off + c] = 0.0f;
      }
      simdgroup_barrier(mem_flags::mem_device);
    }
  }

  if (InMode == 2u) {
    for (uint r = 0; r < valid_rows; ++r) {
      for (uint c = lane; c < p.cols; c += 32u) s_x[r * x_stride + c] = NAN;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < valid_rows; ++r) {
      uint beg = csr_row_ptr[base_row + r], end = csr_row_ptr[base_row + r + 1u];
      for (uint e = beg + lane; e < end; e += 32u) {
        uint col = csr_col_idx[e];
        if (col < p.cols) s_x[r * x_stride + col] = csr_val[e];
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint my_r = min(lane, valid_rows - 1u);
  uint my_row = base_row + my_r;
  bool row_valid = lane < valid_rows;
  CsrFastRow csr_row = (InMode == 3u) ? make_csr_fast_row(csr_row_ptr, csr_col_idx, csr_val, my_row)
                                      : CsrFastRow{nullptr, nullptr, 0u, 0u, 0xffffffffu, 0u, 0ul, 0ul};

  for (uint t = t_beg; t < t_end; ++t) {
    ShapTreeMeta meta = metas[t];
    if ((meta.outputs == 1u && meta.group != group) || meta.round < p.begin || meta.round >= p.end) continue;
    float tw = (HasExtra && p.has_tree_weights) ? weights[meta.tree_id] : 1.0f;
    if (HasExtra && tw == 0.0f) continue;

    if (OutMode == 0u) {
      ColSramOut33 out_acc{s_out + lane};
      if (InMode == 0u) {
        ColMajorRow<HasExtra> rview{data + my_row, p.rows};
        if (UseReg) walk_tree_r32_reg<Q, CAP, HasExtra, UseQuad>(rview, out_acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values);
        else walk_tree_r32_sram<Q, HasExtra>(rview, out_acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values, s_stack, lane);
      } else if (InMode == 2u) {
        SramRow rview{s_x + my_r * x_stride};
        if (UseReg) walk_tree_r32_reg<Q, CAP, HasExtra, UseQuad>(rview, out_acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values);
        else walk_tree_r32_sram<Q, HasExtra>(rview, out_acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values, s_stack, lane);
      } else {
        DenseRow rview{data + ulong(my_row) * p.cols};
        if (UseReg) walk_tree_r32_reg<Q, CAP, HasExtra, UseQuad>(rview, out_acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values);
        else walk_tree_r32_sram<Q, HasExtra>(rview, out_acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values, s_stack, lane);
      }
    } else if (OutMode == 1u) {
      ColMajorOut<HasExtra> out_acc{output + c_off + my_row, p.rows, row_valid};
      if (InMode == 0u) {
        ColMajorRow<HasExtra> rview{data + my_row, p.rows};
        if (UseReg) walk_tree_r32_reg<Q, CAP, HasExtra, UseQuad>(rview, out_acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values);
        else walk_tree_r32_sram<Q, HasExtra>(rview, out_acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values, s_stack, lane);
      } else {
        if (UseReg) walk_tree_r32_reg<Q, CAP, HasExtra, UseQuad>(csr_row, out_acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values);
        else walk_tree_r32_sram<Q, HasExtra>(csr_row, out_acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values, s_stack, lane);
      }
    } else {
      ulong row_off = (ulong(my_row) * p.groups + group) * out_cols;
      ShapDeviceOut out_acc{output + row_off, row_valid};
      if (InMode == 1u) {
        DenseRow rview{data + ulong(my_row) * p.cols};
        walk_tree_r32_sram<Q, HasExtra>(rview, out_acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values, s_stack, lane);
      } else {
        walk_tree_r32_sram<Q, HasExtra>(csr_row, out_acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values, s_stack, lane);
      }
    }
  }

  if (OutMode == 0u) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float g_bias = group_bias[group];
    if (!accum) {
      for (uint r = 0; r < valid_rows; ++r) {
        ulong row_off = (ulong(base_row + r) * p.groups + group) * out_cols;
        for (uint c = lane; c < p.cols; c += 32u) output[row_off + c] = s_out[c * 33u + r];
        if (lane == 0u) {
          float b = g_bias + (p.has_margin ? margin[ulong(base_row + r) * p.groups + group] : 0.0f);
          output[row_off + p.cols] = b;
        }
      }
    } else {
      for (uint r = 0; r < valid_rows; ++r) {
        ulong row_off = (ulong(base_row + r) * p.groups + group) * out_cols;
        for (uint c = lane; c < p.cols; c += 32u) output[row_off + c] += s_out[c * 33u + r];
      }
    }
  } else if (OutMode == 2u) {
    if (!accum && row_valid) {
      ulong row_off = (ulong(my_row) * p.groups + group) * out_cols;
      float b = group_bias[group] + (p.has_margin ? margin[ulong(my_row) * p.groups + group] : 0.0f);
      output[row_off + p.cols] = b;
    }
  }
}

#define DEFINE_SHAP_R64_XT(NAME, Q, EXTRA, OUT_MODE) \
kernel void NAME(device const float* data [[buffer(0)]], \
                 device const ShapTreeNode* nodes [[buffer(1)]], \
                 device const ShapTreeMeta* metas [[buffer(2)]], \
                 device const float4* quad_tbl [[buffer(3)]], \
                 device const ShapCatNode* cat_nodes [[buffer(4)]], \
                 device const uint* categories [[buffer(5)]], \
                 device const float* leaf_values [[buffer(6)]], \
                 device const float* group_bias [[buffer(7)]], \
                 device const float* margin [[buffer(8)]], \
                 device const float* weights [[buffer(9)]], \
                 device float* output [[buffer(10)]], \
                 constant ShapTreeParams& p [[buffer(11)]], \
                 threadgroup float* smem [[threadgroup(0)]], \
                 uint3 block [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]], \
                 uint3 tg_threads [[threads_per_threadgroup]]) { \
  run_shap_r64_xt<Q, EXTRA, OUT_MODE>( \
      data, nodes, metas, quad_tbl, cat_nodes, categories, \
      leaf_values, group_bias, margin, weights, output, p, smem, block, tid, tg_threads.x); \
}

#define DEFINE_SHAP_R32_DENSE(NAME, Q, CAP, EXTRA, USE_REG, USE_QUAD, IN_MODE, OUT_MODE) \
kernel void NAME(device const float* data [[buffer(0)]], \
                 device const ShapTreeNode* nodes [[buffer(1)]], \
                 device const ShapTreeMeta* metas [[buffer(2)]], \
                 device const float4* quad_tbl [[buffer(3)]], \
                 device const ShapCatNode* cat_nodes [[buffer(4)]], \
                 device const uint* categories [[buffer(5)]], \
                 device const float* leaf_values [[buffer(6)]], \
                 device const float* group_bias [[buffer(7)]], \
                 device const float* margin [[buffer(8)]], \
                 device const float* weights [[buffer(9)]], \
                 device float* output [[buffer(10)]], \
                 constant ShapTreeParams& p [[buffer(11)]], \
                 threadgroup float* smem [[threadgroup(0)]], \
                 uint3 block [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]], \
                 uint3 tg_threads [[threads_per_threadgroup]]) { \
  run_shap_r32<Q, CAP, EXTRA, USE_REG, USE_QUAD, IN_MODE, OUT_MODE>( \
      data, nullptr, nullptr, nullptr, nodes, metas, quad_tbl, cat_nodes, categories, \
      leaf_values, group_bias, margin, weights, output, p, smem, block, tid, tg_threads.x); \
}

#define DEFINE_SHAP_R32_CSR(NAME, Q, CAP, USE_REG, USE_QUAD, IN_MODE, OUT_MODE) \
kernel void NAME(device const uint* csr_row_ptr [[buffer(0)]], \
                 device const uint* csr_col_idx [[buffer(1)]], \
                 device const float* csr_val [[buffer(2)]], \
                 device const ShapTreeNode* nodes [[buffer(3)]], \
                 device const ShapTreeMeta* metas [[buffer(4)]], \
                 device const float4* quad_tbl [[buffer(5)]], \
                 device const ShapCatNode* cat_nodes [[buffer(6)]], \
                 device const uint* categories [[buffer(7)]], \
                 device const float* leaf_values [[buffer(8)]], \
                 device const float* group_bias [[buffer(9)]], \
                 device const float* margin [[buffer(10)]], \
                 device const float* weights [[buffer(11)]], \
                 device float* output [[buffer(12)]], \
                 constant ShapTreeParams& p [[buffer(13)]], \
                 threadgroup float* smem [[threadgroup(0)]], \
                 uint3 block [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]], \
                 uint3 tg_threads [[threads_per_threadgroup]]) { \
  run_shap_r32<Q, CAP, true, USE_REG, USE_QUAD, IN_MODE, OUT_MODE>( \
      nullptr, csr_row_ptr, csr_col_idx, csr_val, nodes, metas, quad_tbl, cat_nodes, categories, \
      leaf_values, group_bias, margin, weights, output, p, smem, block, tid, tg_threads.x); \
}

// ---- Primary r64 Dense (X_T + ColMajorOut / ColSramOut, ZERO allocas!) ----
DEFINE_SHAP_R64_XT(shap_r64_q2_col_fast,  2, false, 1)
DEFINE_SHAP_R64_XT(shap_r64_q2_col_full,  2, true,  1)
DEFINE_SHAP_R64_XT(shap_r64_q3_col_fast,  3, false, 1)
DEFINE_SHAP_R64_XT(shap_r64_q3_col_full,  3, true,  1)
DEFINE_SHAP_R64_XT(shap_r64_q4_col_fast,  4, false, 1)
DEFINE_SHAP_R64_XT(shap_r64_q4_col_full,  4, true,  1)
DEFINE_SHAP_R64_XT(shap_r64_q5_col_fast,  5, false, 1)
DEFINE_SHAP_R64_XT(shap_r64_q5_col_full,  5, true,  1)

// ---- Zero-SRAM r32 RegValStack + TightQuad (Q=2,3: 0 B SRAM with ColMajorOut!) ----
DEFINE_SHAP_R32_DENSE(shap_r32_q2_reg_col_fast, 2, 4, false, true, true, 0, 1)
DEFINE_SHAP_R32_DENSE(shap_r32_q2_reg_col_full, 2, 4, true,  true, true, 0, 1)
DEFINE_SHAP_R32_DENSE(shap_r32_q3_reg_col_fast, 3, 5, false, true, true, 0, 1)
DEFINE_SHAP_R32_DENSE(shap_r32_q3_reg_col_full, 3, 5, true,  true, true, 0, 1)

// ---- r32 SRAM-Stack Dense (ColMajorOut + K-way chunked for d8/d10/smaller batches) ----
DEFINE_SHAP_R32_DENSE(shap_r32_q3_stk_col_fast, 3, 5, false, false, false, 0, 1)
DEFINE_SHAP_R32_DENSE(shap_r32_q3_stk_col_full, 3, 5, true,  false, false, 0, 1)
DEFINE_SHAP_R32_DENSE(shap_r32_q4_stk_col_fast, 4, 7, false, false, false, 0, 1)
DEFINE_SHAP_R32_DENSE(shap_r32_q4_stk_col_full, 4, 7, true,  false, false, 0, 1)
DEFINE_SHAP_R32_DENSE(shap_r32_q5_stk_col_fast, 5, 4, false, false, false, 0, 1)
DEFINE_SHAP_R32_DENSE(shap_r32_q5_stk_col_full, 5, 4, true,  false, false, 0, 1)

// ---- r32 fallback for narrow trees, order eight or direct row-major output ----
DEFINE_SHAP_R32_DENSE(shap_r32_q2_deep_col,  2, 4, true, false, false, 0, 1)
DEFINE_SHAP_R32_DENSE(shap_r32_q2_deep_glob, 2, 4, true, false, false, 1, 2)
DEFINE_SHAP_R32_DENSE(shap_r32_q3_deep_glob, 3, 5, true, false, false, 1, 2)
DEFINE_SHAP_R32_DENSE(shap_r32_q4_deep_glob, 4, 7, true, false, false, 1, 2)
DEFINE_SHAP_R32_DENSE(shap_r32_q5_deep_glob, 5, 4, true, false, false, 1, 2)
DEFINE_SHAP_R32_DENSE(shap_r32_q8_xt_col,    8, 4, true, false, false, 0, 1)
DEFINE_SHAP_R32_DENSE(shap_r32_q8_glob,      8, 4, true, false, false, 1, 2)

// ---- r32 CSR (RegValStack+Quad for narrow SRAM unpack; SRAM-stack+Bloom+ColMajorOut for wide!) ----
DEFINE_SHAP_R32_CSR(shap_r32_csr_q2_reg_sram, 2, 4, true,  true,  2, 0)
DEFINE_SHAP_R32_CSR(shap_r32_csr_q2_stk_col,  2, 4, false, false, 3, 1)
DEFINE_SHAP_R32_CSR(shap_r32_csr_q2_deep_glob,2, 4, false, false, 3, 2)

DEFINE_SHAP_R32_CSR(shap_r32_csr_q3_reg_sram, 3, 5, true,  true,  2, 0)
DEFINE_SHAP_R32_CSR(shap_r32_csr_q3_stk_col,  3, 5, false, false, 3, 1)
DEFINE_SHAP_R32_CSR(shap_r32_csr_q3_deep_glob,3, 5, false, false, 3, 2)

DEFINE_SHAP_R32_CSR(shap_r32_csr_q4_sram,     4, 7, false, false, 2, 0)
DEFINE_SHAP_R32_CSR(shap_r32_csr_q4_stk_col,  4, 7, false, false, 3, 1)
DEFINE_SHAP_R32_CSR(shap_r32_csr_q4_deep_glob,4, 7, false, false, 3, 2)

DEFINE_SHAP_R32_CSR(shap_r32_csr_q5_sram,     5, 4, false, false, 2, 0)
DEFINE_SHAP_R32_CSR(shap_r32_csr_q5_stk_col,  5, 4, false, false, 3, 1)
DEFINE_SHAP_R32_CSR(shap_r32_csr_q5_deep_glob,5, 4, false, false, 3, 2)

DEFINE_SHAP_R32_CSR(shap_r32_csr_q8_col,      8, 4, false, false, 3, 1)
DEFINE_SHAP_R32_CSR(shap_r32_csr_q8_glob,     8, 4, false, false, 3, 2)

// ============================================================================
// FAMILY 2: PURE-REGISTER r32 UPPER-TRIANGLE + TREE-CHUNKED INTERACTIONS!
// (RegStack for Q=2,3,4 depth <= 8 -> 1.7ms d6, 2.4ms d8; SRAM-stack for Q=5/d12)
// ============================================================================

struct InterUpperDirectAcc {
  threadgroup float* diag; // s_diag + lane (stride 33)
  device float* mat;
  ulong cols1;
  __attribute__((always_inline)) inline threadgroup float* diagonal(uint f) const { return diag + f * 33u; }
  __attribute__((always_inline)) inline void add_partner(uint fi, uint fj, float pair_val) const {
    float hval = 0.5f * pair_val;
    uint lo = min(fi, fj), hi = max(fi, fj);
    mat[ulong(lo) * cols1 + hi] += hval;
    diag[fj * 33u] -= hval;
  }
};

struct InterUpperAtomicAcc {
  threadgroup float* diag; // s_diag + lane (stride 33)
  device atomic_float* mat;
  ulong cols1;
  __attribute__((always_inline)) inline threadgroup float* diagonal(uint f) const { return diag + f * 33u; }
  __attribute__((always_inline)) inline void add_partner(uint fi, uint fj, float pair_val) const {
    float hval = 0.5f * pair_val;
    uint lo = min(fi, fj), hi = max(fi, fj);
    atomic_fetch_add_explicit(mat + ulong(lo) * cols1 + hi, hval, memory_order_relaxed);
    diag[fj * 33u] -= hval;
  }
};

struct InterDeviceFullAcc {
  device float* mat;
  ulong cols1;
  __attribute__((always_inline)) inline device float* diagonal(uint f) const { return mat + ulong(f) * cols1 + f; }
  __attribute__((always_inline)) inline void add_diag(uint f, float v) const { *diagonal(f) += v; }
  __attribute__((always_inline)) inline void add_partner(uint fi, uint fj, float pair_val) const {
    float hval = 0.5f * pair_val;
    mat[ulong(fi) * cols1 + fj] += hval;
    mat[ulong(fj) * cols1 + fi] += hval;
    mat[ulong(fj) * cols1 + fj] -= hval;
  }
  __attribute__((always_inline)) inline void add_pair(uint fi, uint fj, float pair_val) const {
    add_partner(fi, fj, pair_val);
    *diagonal(fi) -= 0.5f * pair_val;
  }
};

template<uint Q, uint CAP, class InterAcc>
__attribute__((always_inline)) inline void emit_inter_reg(
    InterAcc acc, uint fi, typename QTraits<Q>::Vec ed, uint active_partners,
    RegFeatStack<CAP> feat_stack, RegStack<typename QTraits<Q>::Vec, CAP> gamma_stk) {
  using QT = QTraits<Q>;
  float diag_v = QT::vdot(ed, QT::one());
  // An active partner cannot be the current feature. Keep its diagonal
  // in a register until all pair subtractions are complete.
  auto dst = acc.diagonal(fi);
  float diag = *dst;
  if (diag_v != 0.0f) diag += diag_v;
  while (active_partners != 0u) {
    uint pd = ctz(active_partners);
    active_partners &= (active_partners - 1u);
    float pair_v = QT::vdot(ed, gamma_stk.load(pd));
    if (pair_v != 0.0f) {
      acc.add_partner(fi, feat_stack.load(pd), pair_v);
      diag -= 0.5f * pair_v;
    }
  }
  *dst = diag;
}

template<uint Q, uint CAP, class Row, class InterAcc>
__attribute__((always_inline)) inline void walk_tree_inter_reg(
    Row row, InterAcc acc, ShapTreeMeta meta, uint group, float tw,
    device const ShapTreeNode* nodes, device const float4* quad_tbl,
    device const ShapCatNode* cat_nodes, device const uint* categories,
    device const float* leaf_values) {
  using QT = QTraits<Q>;
  using Vec = typename QT::Vec;

  RegFeatStack<CAP> feat_stack;
  RegStack<Vec, CAP> val_stack;
  RegStack<Vec, CAP> gamma_stack;

  uint shadowed_mask = 0u, gl_mask = 0u, alive_mask = 0u;
  uint cur_idx = 0u, depth = 0u;
  Vec cur_G = QT::one(), ret = QT::zero();
  bool is_vec = meta.outputs > 1u;

  for (;;) {
    ShapTreeNode node = nodes[meta.node_begin + cur_idx++];
    uint flags = node.flags_parent & 0xffffu;
    bool goes_left = eval_shap_tree_node<true>(row, node, flags, cat_nodes, categories);
    bool has_repeat = (flags & kShapFlagRepeat) != 0u;
    uint anc_d = has_repeat ? (depth - (flags & 0x3fu) - 1u) : 0u;
    bool prev_alive = true;
    Vec inv_Dq = QT::one(), U_dq = QT::omt();
    if (has_repeat) {
      prev_alive = ((alive_mask >> anc_d) & 1u) != 0u;
      inv_Dq = QT::load_q(quad_tbl, shap_inv_dq_offset(node, flags));
      U_dq = QT::mul(QT::omt_s(node.d), inv_Dq);
    }
    uint cur_partners = ((1u << depth) - 1u) & ~shadowed_mask;
    if (has_repeat) cur_partners &= ~(1u << anc_d);

    if ((flags & kShapFlagTwigMask) == kShapFlagTwigMask) {
      TwigUniform tu = prep_twig_uniform<true>(node, flags, is_vec, group, tw,
                                               leaf_values, meta.leaf_begin, meta.outputs);
      float d = prev_alive ? (goes_left ? tu.d_L : tu.d_R) : 0.0f;
      if (!has_repeat) {
        Vec ed = QT::mul_s(QT::mul(cur_G, QT::w_vec()), d);
        emit_inter_reg<Q, CAP>(acc, node.feature, ed, cur_partners, feat_stack, gamma_stack);
        ret = QT::mul(cur_G, QT::lin_t(d, tu.m_u));
      } else {
        float base = is_vec ? (prev_alive ? (goes_left ? tu.vL : tu.vR) : tu.m_u) : (tu.m_u + d);
        Vec dw = QT::mul(QT::mul_s(QT::w_vec(), node.d), QT::mul(inv_Dq, inv_Dq));
        Vec ed = QT::mul_s(QT::mul(cur_G, dw), d);
        emit_inter_reg<Q, CAP>(acc, node.feature, ed, cur_partners, feat_stack, gamma_stack);
        ret = QT::mul(cur_G, QT::fma_s(-d, U_dq, base));
      }
    } else if (flags & kShapFlagLeftLeaf) {
      float vL;
      if (is_vec) {
        uint l_idx = as_type<uint>(node.c) & 0xffffu;
        vL = leaf_values[meta.leaf_begin + l_idx * meta.outputs + group] * tw;
      } else {
        vL = node.c * tw;
      }
      float vw = vL * node.a;
      float d_c = prev_alive ? (goes_left ? (vL * (1.0f - node.a)) : -vw) : 0.0f;
      Vec H_L;
      if (!has_repeat) {
        Vec ed = QT::mul_s(QT::mul(cur_G, QT::w_vec()), d_c);
        emit_inter_reg<Q, CAP>(acc, node.feature, ed, cur_partners, feat_stack, gamma_stack);
        H_L = QT::mul(cur_G, QT::lin_t(d_c, vw));
      } else {
        float base = prev_alive ? (goes_left ? vL : 0.0f) : vw;
        Vec dw = QT::mul(QT::mul_s(QT::w_vec(), node.d), QT::mul(inv_Dq, inv_Dq));
        Vec ed = QT::mul_s(QT::mul(cur_G, dw), d_c);
        emit_inter_reg<Q, CAP>(acc, node.feature, ed, cur_partners, feat_stack, gamma_stack);
        H_L = QT::mul(cur_G, QT::fma_s(-d_c, U_dq, base));
      }
      feat_stack.store(depth, node.feature);
      val_stack.store(depth, H_L);
      uint bit = 1u << depth;
      gl_mask = (gl_mask << 1) | uint(goes_left);
      shadowed_mask &= ~bit;
      if (has_repeat) shadowed_mask |= (1u << anc_d);
      bool right_alive = prev_alive && !goes_left;
      if (right_alive) alive_mask |= bit; else alive_mask &= ~bit;
      Vec g_pass = QT::mul(QT::load_q(quad_tbl, node.table_idx), QT::invw());
      if (has_repeat) g_pass = QT::add(g_pass, QT::mul_s(inv_Dq, 1.0f - node.d));
      gamma_stack.store(depth, QT::sel(g_pass, QT::neg_invomt(), right_alive));
      cur_G = q_descend_u<Q>(cur_G, node.b, U_dq, prev_alive, !goes_left);
      ++depth;
      continue;
    } else {
      feat_stack.store(depth, node.feature);
      val_stack.store(depth, cur_G);
      uint bit = 1u << depth;
      gl_mask = (gl_mask << 1) | uint(goes_left);
      shadowed_mask &= ~bit;
      if (has_repeat) shadowed_mask |= (1u << anc_d);
      bool left_alive = prev_alive && goes_left;
      if (left_alive) alive_mask |= bit; else alive_mask &= ~bit;
      Vec g_pass = QT::mul(QT::load_q(quad_tbl, node.table_idx), QT::invw());
      if (has_repeat) g_pass = QT::add(g_pass, QT::mul_s(inv_Dq, 1.0f - node.d));
      gamma_stack.store(depth, QT::sel(g_pass, QT::neg_invomt(), left_alive));
      cur_G = q_descend_u<Q>(cur_G, node.a, U_dq, prev_alive, goes_left);
      ++depth;
      continue;
    }

    uint edge = node.flags_parent;
    while (depth > 0u) {
      --depth;
      bool from_right = (edge & kShapFlagRightChild) != 0;
      ShapTreeNode pnode = nodes[meta.node_begin + (edge >> 16)];
      edge = pnode.flags_parent;
      uint pflags = pnode.flags_parent & 0xffffu;
      bool p_has_repeat = (pflags & kShapFlagRepeat) != 0u;
      uint p_anc_d = p_has_repeat ? (depth - (pflags & 0x3fu) - 1u) : 0u;
      bool p_prev_alive = true;
      Vec p_inv_Dq = QT::one();
      if (p_has_repeat) {
        p_prev_alive = ((alive_mask >> p_anc_d) & 1u) != 0u;
        p_inv_Dq = QT::load_q(quad_tbl, shap_inv_dq_offset(pnode, pflags));
      }
      bool p_goes_left = (gl_mask & 1u) != 0u;
      uint active_partners = ((1u << depth) - 1u) & ~shadowed_mask;
      Vec p_efail = p_has_repeat ? QT::mul(QT::efail(), p_inv_Dq) : QT::efail();

      if (!from_right) {
        Vec e_pass_L = QT::load_q(quad_tbl, pnode.table_idx);
        Vec ed = QT::sel(QT::mul(ret, QT::sel(e_pass_L, p_efail, p_goes_left)), QT::zero(), p_prev_alive);
        emit_inter_reg<Q, CAP>(acc, pnode.feature, ed, active_partners, feat_stack, gamma_stack);

        Vec G_p = val_stack.load(depth);
        Vec p_U_dq = p_has_repeat ? QT::mul(QT::omt_s(pnode.d), p_inv_Dq) : QT::omt();
        if (pflags & kShapFlagRightLeaf) {
          float vR;
          if (is_vec) {
            uint r_idx = as_type<uint>(pnode.c) >> 16;
            vR = leaf_values[meta.leaf_begin + r_idx * meta.outputs + group] * tw;
          } else {
            vR = pnode.c * tw;
          }
          float vw = vR * pnode.b;
          float d_c = p_prev_alive ? (!p_goes_left ? (vR * (1.0f - pnode.b)) : -vw) : 0.0f;
          Vec H_R;
          if (!p_has_repeat) {
            Vec ed_r = QT::mul_s(QT::mul(G_p, QT::w_vec()), d_c);
            emit_inter_reg<Q, CAP>(acc, pnode.feature, ed_r, active_partners, feat_stack, gamma_stack);
            H_R = QT::mul(G_p, QT::lin_t(d_c, vw));
          } else {
            float base = p_prev_alive ? (!p_goes_left ? vR : 0.0f) : vw;
            Vec dw = QT::mul(QT::mul_s(QT::w_vec(), pnode.d), QT::mul(p_inv_Dq, p_inv_Dq));
            Vec ed_r = QT::mul_s(QT::mul(G_p, dw), d_c);
            emit_inter_reg<Q, CAP>(acc, pnode.feature, ed_r, active_partners, feat_stack, gamma_stack);
            H_R = QT::mul(G_p, QT::fma_s(-d_c, p_U_dq, base));
          }
          if (p_has_repeat) shadowed_mask &= ~(1u << p_anc_d);
          ret = QT::add(ret, H_R);
          gl_mask >>= 1;
          continue;
        }
        val_stack.store(depth, ret);
        uint bit = 1u << depth;
        bool right_alive = p_prev_alive && !p_goes_left;
        if (right_alive) alive_mask |= bit; else alive_mask &= ~bit;
        Vec g_pass = QT::mul(QT::load_q(quad_tbl, pnode.table_idx + 1u), QT::invw());
        if (p_has_repeat) g_pass = QT::add(g_pass, QT::mul_s(p_inv_Dq, 1.0f - pnode.d));
        gamma_stack.store(depth, QT::sel(g_pass, QT::neg_invomt(), right_alive));
        cur_G = q_descend_u<Q>(G_p, pnode.b, p_U_dq, p_prev_alive, !p_goes_left);
        ++depth;
        break;
      } else {
        uint e_r_off = pnode.table_idx + ((pflags & kShapFlagLeftLeaf) ? 0u : 1u);
        Vec e_pass_R = QT::load_q(quad_tbl, e_r_off);
        Vec ed = QT::sel(QT::mul(ret, QT::sel(e_pass_R, p_efail, !p_goes_left)), QT::zero(), p_prev_alive);
        emit_inter_reg<Q, CAP>(acc, pnode.feature, ed, active_partners, feat_stack, gamma_stack);
        if (p_has_repeat) shadowed_mask &= ~(1u << p_anc_d);
        ret = QT::add(ret, val_stack.load(depth));
        gl_mask >>= 1;
      }
    }
    if (depth == 0u) break;
  }
}

template<uint Q, uint CAP, bool IsCsr>
__attribute__((always_inline)) inline void run_shap_inter_chunked(
    device const float* x_t,
    device const uint* csr_row_ptr,
    device const uint* csr_col_idx,
    device const float* csr_val,
    device const ShapTreeNode* nodes,
    device const ShapTreeMeta* metas,
    device const float4* quad_tbl,
    device const ShapCatNode* cat_nodes,
    device const uint* categories,
    device const float* leaf_values,
    device const float* weights,
    device atomic_float* output,
    constant ShapTreeParams& p,
    threadgroup float* smem,
    uint3 block, uint lane) {
  uint base_row = block.x * 32u, group = block.y, chunk = block.z;
  if (group >= p.groups || base_row >= p.rows) return;
  uint chunks = p.padding;
  uint t_per = (p.trees + chunks - 1u) / chunks;
  uint t_beg = chunk * t_per;
  uint t_end = min(p.trees, t_beg + t_per);
  if (t_beg >= t_end) return;

  uint valid_rows = min(32u, p.rows - base_row);
  ulong cols1 = ulong(p.cols) + 1ul;
  ulong mat_elems = cols1 * cols1;
  for (uint c = 0; c < p.cols; ++c) smem[c * 33u + lane] = 0.0f;

  uint my_r = min(lane, valid_rows - 1u);
  uint my_row = base_row + my_r;
  if (lane < valid_rows) {
    ulong mat_off = (ulong(my_row) * p.groups + group) * mat_elems;
    InterUpperAtomicAcc acc{smem + lane, output + mat_off, cols1};
    CsrFastRow csr_row = IsCsr ? make_csr_fast_row(csr_row_ptr, csr_col_idx, csr_val, my_row)
                               : CsrFastRow{nullptr, nullptr, 0u, 0u, 0xffffffffu, 0u, 0ul, 0ul};
    for (uint t = t_beg; t < t_end; ++t) {
      ShapTreeMeta meta = metas[t];
      if ((meta.outputs == 1u && meta.group != group) || meta.round < p.begin || meta.round >= p.end) continue;
      float tw = p.has_tree_weights ? weights[meta.tree_id] : 1.0f;
      if (tw == 0.0f) continue;
      if (IsCsr)
        walk_tree_inter_reg<Q, CAP>(csr_row, acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values);
      else {
        ColMajorRow<true> rview{x_t + my_row, p.rows};
        walk_tree_inter_reg<Q, CAP>(rview, acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values);
      }
    }
    for (uint f = 0; f < p.cols; ++f) {
      float dv = smem[f * 33u + lane];
      if (dv != 0.0f) atomic_fetch_add_explicit(output + mat_off + ulong(f) * cols1 + f, dv, memory_order_relaxed);
    }
  }
}

template<uint Q, uint CAP, bool IsCsr, bool UseDiagSram>
__attribute__((always_inline)) inline void run_shap_inter_r32(
    device const float* data,
    device const uint* csr_row_ptr,
    device const uint* csr_col_idx,
    device const float* csr_val,
    device const ShapTreeNode* nodes,
    device const ShapTreeMeta* metas,
    device const float4* quad_tbl,
    device const ShapCatNode* cat_nodes,
    device const uint* categories,
    device const float* leaf_values,
    device const float* group_bias,
    device const float* margin,
    device const float* weights,
    device float* output,
    constant ShapTreeParams& p,
    threadgroup float* smem,
    uint2 block, uint lane) {
  uint base_row = block.x * 32u, group = block.y;
  if (group >= p.groups || base_row >= p.rows) return;
  uint valid_rows = min(32u, p.rows - base_row);
  ulong cols1 = ulong(p.cols) + 1ul;
  ulong mat_elems = cols1 * cols1;
  bool accum = (p.padding & 1u) != 0u;

  if (!accum) {
    for (uint r = 0; r < valid_rows; ++r) {
      ulong mat_off = (ulong(base_row + r) * p.groups + group) * mat_elems;
      for (ulong i = lane; i < mat_elems; i += 32ul) output[mat_off + i] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_device);
  }
  if (UseDiagSram) {
    for (uint c = 0; c < p.cols; ++c) smem[c * 33u + lane] = 0.0f;
  }

  uint my_r = min(lane, valid_rows - 1u);
  uint my_row = base_row + my_r;
  if (lane < valid_rows) {
    ulong mat_off = (ulong(my_row) * p.groups + group) * mat_elems;
    CsrFastRow csr_row = IsCsr ? make_csr_fast_row(csr_row_ptr, csr_col_idx, csr_val, my_row)
                               : CsrFastRow{nullptr, nullptr, 0u, 0u, 0xffffffffu, 0u, 0ul, 0ul};
    for (uint t = 0; t < p.trees; ++t) {
      ShapTreeMeta meta = metas[t];
      if ((meta.outputs == 1u && meta.group != group) || meta.round < p.begin || meta.round >= p.end) continue;
      float tw = p.has_tree_weights ? weights[meta.tree_id] : 1.0f;
      if (tw == 0.0f) continue;
      if (UseDiagSram) {
        InterUpperDirectAcc acc{smem + lane, output + mat_off, cols1};
        if (IsCsr)
          walk_tree_inter_reg<Q, CAP>(csr_row, acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values);
        else {
          ColMajorRow<true> rview{data + my_row, p.rows};
          walk_tree_inter_reg<Q, CAP>(rview, acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values);
        }
      } else {
        InterDeviceFullAcc acc{output + mat_off, cols1};
        if (IsCsr)
          walk_tree_inter_reg<Q, CAP>(csr_row, acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values);
        else {
          ColMajorRow<true> rview{data + my_row, p.rows};
          walk_tree_inter_reg<Q, CAP>(rview, acc, meta, group, tw, nodes, quad_tbl, cat_nodes, categories, leaf_values);
        }
      }
    }
    if (UseDiagSram) {
      if (!accum) {
        for (uint f = 0; f < p.cols; ++f) output[mat_off + ulong(f) * cols1 + f] = smem[f * 33u + lane];
      } else {
        for (uint f = 0; f < p.cols; ++f) output[mat_off + ulong(f) * cols1 + f] += smem[f * 33u + lane];
      }
      if ((p.padding & 2u) == 0u) {
        for (uint i = 0; i < p.cols; ++i) {
          for (uint j = i + 1u; j < p.cols; ++j) {
            output[mat_off + ulong(j) * cols1 + i] = output[mat_off + ulong(i) * cols1 + j];
          }
        }
      }
    }
    if (!accum) {
      float b = group_bias[group] + (p.has_margin ? margin[ulong(my_row) * p.groups + group] : 0.0f);
      output[mat_off + mat_elems - 1ul] = b;
    }
  }
}

#define DEFINE_SHAP_INTER_CHUNKED(NAME, Q, CAP) \
kernel void NAME(device const float* x_t [[buffer(0)]], \
                 device const ShapTreeNode* nodes [[buffer(1)]], \
                 device const ShapTreeMeta* metas [[buffer(2)]], \
                 device const float4* quad_tbl [[buffer(3)]], \
                 device const ShapCatNode* cat_nodes [[buffer(4)]], \
                 device const uint* categories [[buffer(5)]], \
                 device const float* leaf_values [[buffer(6)]], \
                 device const float* weights [[buffer(7)]], \
                 device atomic_float* output [[buffer(8)]], \
                 constant ShapTreeParams& p [[buffer(9)]], \
                 threadgroup float* smem [[threadgroup(0)]], \
                 uint3 block [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_threadgroup]]) { \
  run_shap_inter_chunked<Q, CAP, false>(x_t, nullptr, nullptr, nullptr, nodes, metas, quad_tbl, \
                                        cat_nodes, categories, leaf_values, weights, output, p, smem, block, lane); \
}

#define DEFINE_SHAP_INTER_CHUNKED_CSR(NAME, Q, CAP) \
kernel void NAME(device const uint* csr_row_ptr [[buffer(0)]], \
                 device const uint* csr_col_idx [[buffer(1)]], \
                 device const float* csr_val [[buffer(2)]], \
                 device const ShapTreeNode* nodes [[buffer(3)]], \
                 device const ShapTreeMeta* metas [[buffer(4)]], \
                 device const float4* quad_tbl [[buffer(5)]], \
                 device const ShapCatNode* cat_nodes [[buffer(6)]], \
                 device const uint* categories [[buffer(7)]], \
                 device const float* leaf_values [[buffer(8)]], \
                 device const float* weights [[buffer(9)]], \
                 device atomic_float* output [[buffer(10)]], \
                 constant ShapTreeParams& p [[buffer(11)]], \
                 threadgroup float* smem [[threadgroup(0)]], \
                 uint3 block [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_threadgroup]]) { \
  run_shap_inter_chunked<Q, CAP, true>(nullptr, csr_row_ptr, csr_col_idx, csr_val, nodes, metas, quad_tbl, \
                                       cat_nodes, categories, leaf_values, weights, output, p, smem, block, lane); \
}

#define DEFINE_SHAP_INTER_R32_DENSE(NAME, Q, CAP, HYBRID) \
kernel void NAME(device const float* data [[buffer(0)]], \
                 device const ShapTreeNode* nodes [[buffer(1)]], \
                 device const ShapTreeMeta* metas [[buffer(2)]], \
                 device const float4* quad_tbl [[buffer(3)]], \
                 device const ShapCatNode* cat_nodes [[buffer(4)]], \
                 device const uint* categories [[buffer(5)]], \
                 device const float* leaf_values [[buffer(6)]], \
                 device const float* group_bias [[buffer(7)]], \
                 device const float* margin [[buffer(8)]], \
                 device const float* weights [[buffer(9)]], \
                 device float* output [[buffer(10)]], \
                 constant ShapTreeParams& p [[buffer(11)]], \
                 threadgroup float* smem [[threadgroup(0)]], \
                 uint2 block [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_threadgroup]]) { \
  run_shap_inter_r32<Q, CAP, false, HYBRID>(data, nullptr, nullptr, nullptr, nodes, metas, quad_tbl, \
                                            cat_nodes, categories, leaf_values, group_bias, margin, \
                                            weights, output, p, smem, block, lane); \
}

#define DEFINE_SHAP_INTER_R32_CSR(NAME, Q, CAP) \
kernel void NAME(device const uint* csr_row_ptr [[buffer(0)]], \
                 device const uint* csr_col_idx [[buffer(1)]], \
                 device const float* csr_val [[buffer(2)]], \
                 device const ShapTreeNode* nodes [[buffer(3)]], \
                 device const ShapTreeMeta* metas [[buffer(4)]], \
                 device const float4* quad_tbl [[buffer(5)]], \
                 device const ShapCatNode* cat_nodes [[buffer(6)]], \
                 device const uint* categories [[buffer(7)]], \
                 device const float* leaf_values [[buffer(8)]], \
                 device const float* group_bias [[buffer(9)]], \
                 device const float* margin [[buffer(10)]], \
                 device const float* weights [[buffer(11)]], \
                 device float* output [[buffer(12)]], \
                 constant ShapTreeParams& p [[buffer(13)]], \
                 threadgroup float* smem [[threadgroup(0)]], \
                 uint2 block [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_threadgroup]]) { \
  run_shap_inter_r32<Q, CAP, true, false>(nullptr, csr_row_ptr, csr_col_idx, csr_val, nodes, metas, quad_tbl, \
                                          cat_nodes, categories, leaf_values, group_bias, margin, \
                                          weights, output, p, smem, block, lane); \
}

DEFINE_SHAP_INTER_CHUNKED    (shap_inter_chunked_q2,       2, 4)
DEFINE_SHAP_INTER_CHUNKED    (shap_inter_chunked_q3,       3, 5)
DEFINE_SHAP_INTER_CHUNKED    (shap_inter_chunked_q4,       4, 7)
DEFINE_SHAP_INTER_CHUNKED_CSR(shap_inter_chunked_csr_q2,   2, 4)
DEFINE_SHAP_INTER_CHUNKED_CSR(shap_inter_chunked_csr_q3,   3, 5)
DEFINE_SHAP_INTER_CHUNKED_CSR(shap_inter_chunked_csr_q4,   4, 7)
DEFINE_SHAP_INTER_R32_DENSE  (shap_inter_r32_q2_hybrid,    2, 4, true)
DEFINE_SHAP_INTER_R32_DENSE  (shap_inter_r32_q2_glob,      2, 4, false)
DEFINE_SHAP_INTER_R32_DENSE  (shap_inter_r32_q3_hybrid,    3, 5, true)
DEFINE_SHAP_INTER_R32_DENSE  (shap_inter_r32_q3_glob,      3, 5, false)
DEFINE_SHAP_INTER_R32_DENSE  (shap_inter_r32_q4_hybrid,    4, 7, true)
DEFINE_SHAP_INTER_R32_DENSE  (shap_inter_r32_q4_glob,      4, 7, false)
DEFINE_SHAP_INTER_R32_CSR    (shap_inter_csr_r32_q2_glob,  2, 4)
DEFINE_SHAP_INTER_R32_CSR    (shap_inter_csr_r32_q3_glob,  3, 5)
DEFINE_SHAP_INTER_R32_CSR    (shap_inter_csr_r32_q4_glob,  4, 7)

// ============================================================================
// FAMILY 3: DEEP / ARBITRARY-DEPTH INTERACTIONS (Q=8, 4 rows/SIMD, depth <= 31)
// ============================================================================

inline float shap_subgroup_sum8(float v) {
  v += simd_shuffle_xor(v, 4);
  v += simd_shuffle_xor(v, 2);
  v += simd_shuffle_xor(v, 1);
  return v;
}

inline float q8_descend_s(float G, float w_c, float z_prev, float omt_k,
                          bool has_repeat, bool prev_alive, bool sat, float inv_Dq) {
  float U_dq = has_repeat ? ((z_prev * omt_k) * inv_Dq) : omt_k;
  float a = prev_alive ? (sat ? (w_c - 1.0f) : w_c) : 0.0f;
  float b = prev_alive ? (sat ? 1.0f : 0.0f) : w_c;
  return G * fma(a, U_dq, b);
}

inline void emit_inter_edge8(InterDeviceFullAcc acc, bool can_write, uint fi, float edge_delta_k,
                             uint active_partners, thread const uint* feat_stack,
                             threadgroup const float* s_gamma, uint lane) {
  float diag_v = shap_subgroup_sum8(edge_delta_k);
  if (can_write && diag_v != 0.0f) acc.add_diag(fi, diag_v);
  while (active_partners != 0u) {
    uint pd = ctz(active_partners);
    active_partners &= (active_partners - 1u);
    float pair_v = shap_subgroup_sum8(edge_delta_k * s_gamma[pd * 32u + lane]);
    if (can_write && pair_v != 0.0f) acc.add_pair(fi, feat_stack[pd], pair_v);
  }
}

template<class Row>
inline void walk_tree_inter_q8_r4(Row row, InterDeviceFullAcc acc, bool can_write,
                                  ShapTreeMeta meta, uint group, float tw,
                                  device const ShapTreeNode* nodes,
                                  device const float* quad8,
                                  device const ShapCatNode* cat_nodes,
                                  device const uint* categories,
                                  device const float* leaf_values,
                                  threadgroup float* s_stack,
                                  threadgroup float* s_gamma,
                                  uint lane, uint pt) {
  uint feat_stack[32];
  uint shadowed_mask = 0u, gl_mask = 0u, alive_mask = 0u;
  uint cur_idx = 0u, depth = 0u;
  float cur_G = 1.0f, ret = 0.0f;
  bool is_vec = meta.outputs > 1u;
  uint leader_lane = lane & ~7u;
  float t_k = kGL8_T[pt], w_k = kGL8_W[pt], omt_k = kGL8_OMT[pt];
  float neg_invomt_k = kGL8_NEG_INVOMT[pt], efail_k = kGL8_EFAIL[pt], invw_k = kGL8_INVW[pt];

  for (;;) {
    ShapTreeNode node = nodes[meta.node_begin + cur_idx++];
    uint flags = node.flags_parent & 0xffffu;
    bool gl_leader = (pt == 0u) ? eval_shap_tree_node<true>(row, node, flags, cat_nodes, categories) : false;
    bool goes_left = simd_shuffle(uint(gl_leader), leader_lane) != 0u;
    bool has_repeat = (flags & kShapFlagRepeat) != 0u;
    uint anc_d = has_repeat ? (depth - (flags & 0x3fu) - 1u) : 0u;
    bool prev_alive = true;
    float inv_Dq = 1.0f;
    if (has_repeat) {
      prev_alive = ((alive_mask >> anc_d) & 1u) != 0u;
      inv_Dq = quad8[shap_inv_dq_offset(node, flags) * 8u + pt];
    }
    uint cur_partners = ((1u << depth) - 1u) & ~shadowed_mask;
    if (has_repeat) cur_partners &= ~(1u << anc_d);

    if ((flags & kShapFlagTwigMask) == kShapFlagTwigMask) {
      TwigUniform tu = prep_twig_uniform<true>(node, flags, is_vec, group, tw,
                                               leaf_values, meta.leaf_begin, meta.outputs);
      float d = goes_left ? tu.d_L : tu.d_R;
      if (!has_repeat) {
        emit_inter_edge8(acc, can_write, node.feature, (w_k * cur_G) * d, cur_partners, feat_stack, s_gamma, lane);
        ret = cur_G * fma(d, t_k, tu.m_u);
      } else {
        float d_eff = prev_alive ? d : 0.0f;
        float base = is_vec ? (prev_alive ? (goes_left ? tu.vL : tu.vR) : tu.m_u) : (tu.m_u + d_eff);
        float U_dq = (node.d * omt_k) * inv_Dq;
        float dw = (w_k * node.d) * (inv_Dq * inv_Dq);
        emit_inter_edge8(acc, can_write, node.feature, (cur_G * dw) * d_eff, cur_partners, feat_stack, s_gamma, lane);
        ret = cur_G * fma(-d_eff, U_dq, base);
      }
    } else if (flags & kShapFlagLeftLeaf) {
      float vL = is_vec ? (leaf_values[meta.leaf_begin + (as_type<uint>(node.c) & 0xffffu) * meta.outputs + group] * tw)
                        : (node.c * tw);
      float vw = vL * node.a;
      float d_c = prev_alive ? (goes_left ? (vL * (1.0f - node.a)) : -vw) : 0.0f;
      float H_L;
      if (!has_repeat) {
        emit_inter_edge8(acc, can_write, node.feature, (w_k * cur_G) * d_c, cur_partners, feat_stack, s_gamma, lane);
        H_L = cur_G * fma(d_c, t_k, vw);
      } else {
        float base = prev_alive ? (goes_left ? vL : 0.0f) : vw;
        float U_dq = (node.d * omt_k) * inv_Dq;
        float dw = (w_k * node.d) * (inv_Dq * inv_Dq);
        emit_inter_edge8(acc, can_write, node.feature, (cur_G * dw) * d_c, cur_partners, feat_stack, s_gamma, lane);
        H_L = cur_G * fma(-d_c, U_dq, base);
      }
      feat_stack[depth] = node.feature;
      s_stack[depth * 32u + lane] = H_L;
      uint bit = 1u << depth;
      shadowed_mask &= ~bit;
      if (has_repeat) shadowed_mask |= (1u << anc_d);
      if (goes_left) gl_mask |= bit; else gl_mask &= ~bit;
      bool right_alive = prev_alive && !goes_left;
      if (right_alive) alive_mask |= bit; else alive_mask &= ~bit;
      float gp = quad8[node.table_idx * 8u + pt] * invw_k;
      if (has_repeat) gp = fma(1.0f - node.d, inv_Dq, gp);
      s_gamma[depth * 32u + lane] = right_alive ? gp : neg_invomt_k;
      cur_G = q8_descend_s(cur_G, node.b, node.d, omt_k, has_repeat, prev_alive, !goes_left, inv_Dq);
      ++depth;
      continue;
    } else {
      feat_stack[depth] = node.feature;
      s_stack[depth * 32u + lane] = cur_G;
      uint bit = 1u << depth;
      shadowed_mask &= ~bit;
      if (has_repeat) shadowed_mask |= (1u << anc_d);
      if (goes_left) gl_mask |= bit; else gl_mask &= ~bit;
      bool left_alive = prev_alive && goes_left;
      if (left_alive) alive_mask |= bit; else alive_mask &= ~bit;
      float gp = quad8[node.table_idx * 8u + pt] * invw_k;
      if (has_repeat) gp = fma(1.0f - node.d, inv_Dq, gp);
      s_gamma[depth * 32u + lane] = left_alive ? gp : neg_invomt_k;
      cur_G = q8_descend_s(cur_G, node.a, node.d, omt_k, has_repeat, prev_alive, goes_left, inv_Dq);
      ++depth;
      continue;
    }

    uint edge = node.flags_parent;
    while (depth > 0u) {
      --depth;
      bool from_right = (edge & kShapFlagRightChild) != 0;
      ShapTreeNode pnode = nodes[meta.node_begin + (edge >> 16)];
      edge = pnode.flags_parent;
      uint pflags = pnode.flags_parent & 0xffffu;
      bool p_has_repeat = (pflags & kShapFlagRepeat) != 0u;
      uint p_anc_d = p_has_repeat ? (depth - (pflags & 0x3fu) - 1u) : 0u;
      bool p_prev_alive = true;
      float p_inv_Dq = 1.0f;
      if (p_has_repeat) {
        p_prev_alive = ((alive_mask >> p_anc_d) & 1u) != 0u;
        p_inv_Dq = quad8[shap_inv_dq_offset(pnode, pflags) * 8u + pt];
      }
      uint bit = 1u << depth;
      bool p_goes_left = (gl_mask & bit) != 0u;
      uint active_partners = ((1u << depth) - 1u) & ~shadowed_mask;

      if (!from_right) {
        float ed = p_prev_alive
                       ? (ret * (p_goes_left ? quad8[pnode.table_idx * 8u + pt] : (p_has_repeat ? efail_k * p_inv_Dq : efail_k)))
                       : 0.0f;
        emit_inter_edge8(acc, can_write, pnode.feature, ed, active_partners, feat_stack, s_gamma, lane);
        float G_p = s_stack[depth * 32u + lane];
        if (pflags & kShapFlagRightLeaf) {
          float vR = is_vec ? (leaf_values[meta.leaf_begin + (as_type<uint>(pnode.c) >> 16) * meta.outputs + group] * tw)
                            : (pnode.c * tw);
          float vw = vR * pnode.b;
          float d_c = p_prev_alive ? (!p_goes_left ? (vR * (1.0f - pnode.b)) : -vw) : 0.0f;
          float H_R;
          if (!p_has_repeat) {
            emit_inter_edge8(acc, can_write, pnode.feature, (w_k * G_p) * d_c, active_partners, feat_stack, s_gamma, lane);
            H_R = G_p * fma(d_c, t_k, vw);
          } else {
            float base = p_prev_alive ? (!p_goes_left ? vR : 0.0f) : vw;
            float U_dq = (pnode.d * omt_k) * p_inv_Dq;
            float dw = (w_k * pnode.d) * (p_inv_Dq * p_inv_Dq);
            emit_inter_edge8(acc, can_write, pnode.feature, (G_p * dw) * d_c, active_partners, feat_stack, s_gamma, lane);
            H_R = G_p * fma(-d_c, U_dq, base);
          }
          if (p_has_repeat) shadowed_mask &= ~(1u << p_anc_d);
          ret += H_R;
          continue;
        }
        s_stack[depth * 32u + lane] = ret;
        bool right_alive = p_prev_alive && !p_goes_left;
        if (right_alive) alive_mask |= bit; else alive_mask &= ~bit;
        float gp = quad8[(pnode.table_idx + 1u) * 8u + pt] * invw_k;
        if (p_has_repeat) gp = fma(1.0f - pnode.d, p_inv_Dq, gp);
        s_gamma[depth * 32u + lane] = right_alive ? gp : neg_invomt_k;
        cur_G = q8_descend_s(G_p, pnode.b, pnode.d, omt_k, p_has_repeat, p_prev_alive, !p_goes_left, p_inv_Dq);
        ++depth;
        break;
      } else {
        uint e_r_off = pnode.table_idx + ((pflags & kShapFlagLeftLeaf) ? 0u : 1u);
        float ed = p_prev_alive
                       ? (ret * (!p_goes_left ? quad8[e_r_off * 8u + pt] : (p_has_repeat ? efail_k * p_inv_Dq : efail_k)))
                       : 0.0f;
        emit_inter_edge8(acc, can_write, pnode.feature, ed, active_partners, feat_stack, s_gamma, lane);
        if (p_has_repeat) shadowed_mask &= ~(1u << p_anc_d);
        ret += s_stack[depth * 32u + lane];
      }
    }
    if (depth == 0u) break;
  }
}

template<bool IsCsr>
inline void run_shap_inter_q8_r4(device const float* data,
                                 device const uint* csr_row_ptr,
                                 device const uint* csr_col_idx,
                                 device const float* csr_val,
                                 device const ShapTreeNode* nodes,
                                 device const ShapTreeMeta* metas,
                                 device const float* quad8,
                                 device const ShapCatNode* cat_nodes,
                                 device const uint* categories,
                                 device const float* leaf_values,
                                 device const float* group_bias,
                                 device const float* margin,
                                 device const float* weights,
                                 device float* output,
                                 constant ShapTreeParams& p,
                                 threadgroup float* smem,
                                 uint2 block, uint lane) {
  uint base_row = block.x * 4u, group = block.y;
  if (group >= p.groups || base_row >= p.rows) return;
  uint valid_rows = min(4u, p.rows - base_row);
  uint row_slot = lane >> 3;
  uint pt = lane & 7u;
  uint my_r = min(row_slot, valid_rows - 1u);
  uint my_row = base_row + my_r;
  bool can_write = (pt == 0u) && (row_slot < valid_rows);
  ulong cols1 = ulong(p.cols) + 1ul;
  ulong mat_elems = cols1 * cols1;
  uint stack_cap = p.active_cols;
  bool accum = (p.padding & 1u) != 0u;
  threadgroup float* s_stack = smem;
  threadgroup float* s_gamma = smem + stack_cap * 32u;

  if (!accum) {
    for (uint r = 0; r < valid_rows; ++r) {
      ulong mat_off = (ulong(base_row + r) * p.groups + group) * mat_elems;
      for (ulong i = lane; i < mat_elems; i += 32ul) output[mat_off + i] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_device);
  }

  ulong mat_off = (ulong(my_row) * p.groups + group) * mat_elems;
  InterDeviceFullAcc acc{output + mat_off, cols1};
  CsrFastRow csr_row = IsCsr ? make_csr_fast_row(csr_row_ptr, csr_col_idx, csr_val, my_row)
                             : CsrFastRow{nullptr, nullptr, 0u, 0u, 0xffffffffu, 0u, 0ul, 0ul};
  for (uint t = 0; t < p.trees; ++t) {
    ShapTreeMeta meta = metas[t];
    if ((meta.outputs == 1u && meta.group != group) || meta.round < p.begin || meta.round >= p.end) continue;
    float tw = p.has_tree_weights ? weights[meta.tree_id] : 1.0f;
    if (tw == 0.0f) continue;
    if (IsCsr)
      walk_tree_inter_q8_r4(csr_row, acc, can_write, meta, group, tw, nodes, quad8, cat_nodes, categories, leaf_values, s_stack, s_gamma, lane, pt);
    else {
      DenseRow rview{data + ulong(my_row) * p.cols};
      walk_tree_inter_q8_r4(rview, acc, can_write, meta, group, tw, nodes, quad8, cat_nodes, categories, leaf_values, s_stack, s_gamma, lane, pt);
    }
  }
  if (!accum && can_write) {
    float b = group_bias[group] + (p.has_margin ? margin[ulong(my_row) * p.groups + group] : 0.0f);
    output[mat_off + mat_elems - 1ul] = b;
  }
}

kernel void shap_inter_q8_r4_dense(device const float* data [[buffer(0)]],
                                   device const ShapTreeNode* nodes [[buffer(1)]],
                                   device const ShapTreeMeta* metas [[buffer(2)]],
                                   device const float* quad8 [[buffer(3)]],
                                   device const ShapCatNode* cat_nodes [[buffer(4)]],
                                   device const uint* categories [[buffer(5)]],
                                   device const float* leaf_values [[buffer(6)]],
                                   device const float* group_bias [[buffer(7)]],
                                   device const float* margin [[buffer(8)]],
                                   device const float* weights [[buffer(9)]],
                                   device float* output [[buffer(10)]],
                                   constant ShapTreeParams& p [[buffer(11)]],
                                   threadgroup float* smem [[threadgroup(0)]],
                                   uint2 block [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
  run_shap_inter_q8_r4<false>(data, nullptr, nullptr, nullptr, nodes, metas, quad8, cat_nodes,
                              categories, leaf_values, group_bias, margin, weights, output, p, smem, block, lane);
}

kernel void shap_inter_q8_r4_csr(device const uint* csr_row_ptr [[buffer(0)]],
                                 device const uint* csr_col_idx [[buffer(1)]],
                                 device const float* csr_val [[buffer(2)]],
                                 device const ShapTreeNode* nodes [[buffer(3)]],
                                 device const ShapTreeMeta* metas [[buffer(4)]],
                                 device const float* quad8 [[buffer(5)]],
                                 device const ShapCatNode* cat_nodes [[buffer(6)]],
                                 device const uint* categories [[buffer(7)]],
                                 device const float* leaf_values [[buffer(8)]],
                                 device const float* group_bias [[buffer(9)]],
                                 device const float* margin [[buffer(10)]],
                                 device const float* weights [[buffer(11)]],
                                 device float* output [[buffer(12)]],
                                 constant ShapTreeParams& p [[buffer(13)]],
                                 threadgroup float* smem [[threadgroup(0)]],
                                 uint2 block [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
  run_shap_inter_q8_r4<true>(nullptr, csr_row_ptr, csr_col_idx, csr_val, nodes, metas, quad8, cat_nodes,
                             categories, leaf_values, group_bias, margin, weights, output, p, smem, block, lane);
}
