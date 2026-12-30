#include "metalgb/shared.h"
#include "float_order.metal.h"

// Vector stores keep zeroing within a serial compute encoder. Grid-stride
// iteration also supports buffers larger than a single 32-bit thread grid.
kernel void fill_zero(device uint4* output [[buffer(0)]],
                       constant ulong& bytes [[buffer(1)]],
                       uint3 id [[thread_position_in_grid]],
                       uint3 threads [[threads_per_grid]]) {
  ulong vectors = bytes / 16;
  for (ulong i = id.x; i < vectors; i += threads.x) output[i] = uint4(0);
  if (id.x == 0) {
    auto tail = reinterpret_cast<device uchar*>(output);
    for (ulong i = vectors * 16; i < bytes; ++i) tail[i] = 0;
  }
}

// Fixed-point histogram sums are independent of thread scheduling. Two 32-bit
// atomics implement an exact 64-bit sum on every supported Apple GPU.
inline void add64(threadgroup atomic_uint* dst, long value) {
  ulong bits = as_type<ulong>(value);
  uint low = uint(bits);
  uint old = atomic_fetch_add_explicit(dst, low, memory_order_relaxed);
  atomic_fetch_add_explicit(dst + 1, uint(bits >> 32) + uint(old + low < old), memory_order_relaxed);
}
inline void add64(device atomic_uint* dst, long value) {
  ulong bits = as_type<ulong>(value);
  uint low = uint(bits);
  uint old = atomic_fetch_add_explicit(dst, low, memory_order_relaxed);
  atomic_fetch_add_explicit(dst + 1, uint(bits >> 32) + uint(old + low < old), memory_order_relaxed);
}
inline long load64(threadgroup atomic_uint* src) {
  uint lo = atomic_load_explicit(src, memory_order_relaxed);
  uint hi = atomic_load_explicit(src + 1, memory_order_relaxed);
  return as_type<long>(uint2(lo, hi));
}
inline float2 load_hist(device const uint* hist, ulong offset, float2 scale) {
  ulong g = ulong(hist[offset]) | (ulong(hist[offset + 1]) << 32);
  ulong h = ulong(hist[offset + 2]) | (ulong(hist[offset + 3]) << 32);
  return float2(float(as_type<long>(g)), float(as_type<long>(h))) / scale;
}
inline long2 load_hist_int(device const uint* hist, ulong offset) {
  ulong g = ulong(hist[offset]) | (ulong(hist[offset + 1]) << 32);
  ulong h = ulong(hist[offset + 2]) | (ulong(hist[offset + 3]) << 32);
  return long2(as_type<long>(g), as_type<long>(h));
}
inline uint hash32(uint x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16);
}
inline float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float log1p_stable(float x) {
  float y = 1 + x;
  return y == 1 ? x : log(y) * x / (y - 1);
}
inline float expm1_stable(float x) {
  // Avoid subtracting nearly equal values around zero.
  if (fabs(x) < 0.01f) return x * (1.0f + x * (0.5f + x * (1.0f / 6 + x / 24)));
  return exp(x) - 1.0f;
}
inline float huber_curvature(float slope, float residual) {
  float scale = max(fabs(slope), fabs(residual));
  float a = slope / scale, b = residual / scale;
  return fabs(a) / sqrt(a * a + b * b);
}

// Bitonic tiles contain eight 32-lane SIMD groups. Exchange registers
// within a group, using threadgroup memory only for cross-group strides.
// All lanes in the tile must participate in the same sequence of strides.
template <typename T>
inline T bitonic_peer(T value, threadgroup T* scratch, uint tid, uint stride) {
  if (stride < 32) return simd_shuffle_xor(value, ushort(stride));
  scratch[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  T peer = scratch[tid ^ stride];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return peer;
}

#include "objectives.metal.h"
#include "distributions.metal.h"
#include "survival.metal.h"
#include "ranking.metal.h"
#include "linear.metal.h"
#include "sampling.metal.h"

kernel void normalize_data(device float* data [[buffer(0)]],
                           device atomic_uint* invalid [[buffer(1)]],
                           constant NormalizeParams& p [[buffer(2)]],
                           uint2 block [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  ulong index = (ulong(block.y) * p.block_stride + block.x) * 256 + tid;
  if (index >= ulong(p.rows) * p.cols) return;
  float value = data[index];
  if (fp32_equal(value, p.missing)) data[index] = NAN;
  else if (isinf(value)) atomic_store_explicit(invalid, 1, memory_order_relaxed);
}

kernel void transpose_columns(device const float* columns [[buffer(0)]],
                               device float* data [[buffer(1)]],
                               device atomic_uint* invalid [[buffer(2)]],
                               constant NormalizeParams& p [[buffer(3)]],
                               uint2 block [[threadgroup_position_in_grid]],
                               uint2 lane [[thread_position_in_threadgroup]]) {
  threadgroup float tile[32][33];
  ulong tile_index = ulong(block.y) * p.block_stride + block.x;
  uint row_tiles = uint((ulong(p.rows) + 31) / 32);
  uint row_begin = uint(tile_index % row_tiles) * 32;
  ulong column_begin = (tile_index / row_tiles) * 32;
  if (column_begin >= p.cols) return;
  for (uint j = 0; j < 32; j += 8) {
    uint row = row_begin + lane.x;
    ulong column = column_begin + lane.y + j;
    tile[lane.y + j][lane.x] = row < p.rows && column < p.cols ? columns[column * p.rows + row] : NAN;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0; j < 32; j += 8) {
    uint row = row_begin + lane.y + j;
    ulong column = column_begin + lane.x;
    if (row < p.rows && column < p.cols) {
      float value = tile[lane.x][lane.y + j];
      if (fp32_equal(value, p.missing)) value = NAN;
      else if (isinf(value)) atomic_store_explicit(invalid, 1, memory_order_relaxed);
      data[ulong(row) * p.cols + column] = value;
    }
  }
}

inline ushort ingest_load_u16(device const uchar* p, ulong off) {
  if ((off & 1ul) == 0) return *reinterpret_cast<device const ushort*>(p + off);
  return ushort(p[off]) | (ushort(p[off + 1]) << 8);
}
inline uint ingest_load_u32(device const uchar* p, ulong off) {
  if ((off & 3ul) == 0) return *reinterpret_cast<device const uint*>(p + off);
  return uint(p[off]) | (uint(p[off + 1]) << 8) | (uint(p[off + 2]) << 16) | (uint(p[off + 3]) << 24);
}
inline ulong ingest_load_u64(device const uchar* p, ulong off) {
  if ((off & 7ul) == 0) return *reinterpret_cast<device const ulong*>(p + off);
  ulong lo = ingest_load_u32(p, off), hi = ingest_load_u32(p, off + 4);
  return lo | (hi << 32);
}
// Exact IEEE-754 binary64 -> binary32 round-to-nearest-even conversion.
inline float f64_bits_to_f32(ulong bits) {
  uint lo = uint(bits), hi = uint(bits >> 32);
  uint sign = hi & 0x80000000u;
  int exp64 = int((hi >> 20) & 0x7ffu);
  uint frac_hi = hi & 0x000fffffu;
  if (exp64 == 0x7ff) return (frac_hi == 0 && lo == 0) ? as_type<float>(sign | 0x7f800000u) : NAN;
  if (exp64 == 0) return as_type<float>(sign);  // +-0.0 and all f64 subnormals (< 2^-1022) underflow to +-0.0f
  int e = exp64 - 1023;
  if (e > 127) return as_type<float>(sign | 0x7f800000u);
  ulong sig53 = (ulong(0x00100000u | frac_hi) << 32) | ulong(lo);
  if (e >= -126) {
    int exp32 = e + 127;
    uint mant24 = uint(sig53 >> 29);
    uint rem29 = uint(sig53) & 0x1fffffffu;
    if (rem29 > 0x10000000u || (rem29 == 0x10000000u && (mant24 & 1u))) {
      mant24 += 1u;
      if (mant24 == 0x01000000u) {
        mant24 = 0x00800000u;
        exp32 += 1;
        if (exp32 >= 255) return as_type<float>(sign | 0x7f800000u);
      }
    }
    return as_type<float>(sign | (uint(exp32) << 23) | (mant24 & 0x007fffffu));
  }
  if (e < -150) return as_type<float>(sign);
  int shift = -97 - e;  // in [30, 53]
  ulong q = (shift == 53) ? 0ul : (sig53 >> uint(shift));
  ulong half_bit = 1ul << uint(shift - 1);
  ulong rem = (shift == 53) ? (sig53 & 0x001ffffffffffffful) : (sig53 & ((half_bit << 1) - 1ul));
  uint mant = uint(q);
  if (rem > half_bit || (rem == half_bit && (mant & 1u))) mant += 1u;
  return as_type<float>(sign | mant);
}
inline float ingest_decode_scalar(device const uchar* src, ulong byte_off, uint dtype) {
  switch (dtype) {
    case kIngestF32: return as_type<float>(ingest_load_u32(src, byte_off));
    case kIngestF64: return f64_bits_to_f32(ingest_load_u64(src, byte_off));
    case kIngestF16: return float(as_type<half>(ingest_load_u16(src, byte_off)));
    case kIngestBF16: return as_type<float>(uint(ingest_load_u16(src, byte_off)) << 16);
    case kIngestI8: return float(as_type<char>(src[byte_off]));
    case kIngestI16: return float(as_type<short>(ingest_load_u16(src, byte_off)));
    case kIngestI32: return float(as_type<int>(ingest_load_u32(src, byte_off)));
    case kIngestI64: return float(as_type<long>(ingest_load_u64(src, byte_off)));
    case kIngestU8: return float(src[byte_off]);
    case kIngestU16: return float(ingest_load_u16(src, byte_off));
    case kIngestU32: return float(ingest_load_u32(src, byte_off));
    case kIngestU64: return float(ingest_load_u64(src, byte_off));
    case kIngestBool: return float(src[byte_off] != 0);
    default: return NAN;
  }
}

// Packed vector loads require only the source element's alignment.
// No row/column divmod or byte assembly is needed for contiguous arrays.
inline float4 ingest_load4(device const uchar* src, uint dtype) {
  switch (dtype) {
    case kIngestF32: return *reinterpret_cast<device const packed_float4*>(src);
    case kIngestF16: return float4(*reinterpret_cast<device const packed_half4*>(src));
    case kIngestBF16: return as_type<float4>(uint4(*reinterpret_cast<device const packed_ushort4*>(src)) << 16);
    case kIngestI8: return float4(*reinterpret_cast<device const packed_char4*>(src));
    case kIngestI16: return float4(*reinterpret_cast<device const packed_short4*>(src));
    case kIngestI32: return float4(*reinterpret_cast<device const packed_int4*>(src));
    case kIngestI64: return float4(*reinterpret_cast<device const packed_long4*>(src));
    case kIngestU8: return float4(*reinterpret_cast<device const packed_uchar4*>(src));
    case kIngestU16: return float4(*reinterpret_cast<device const packed_ushort4*>(src));
    case kIngestU32: return float4(*reinterpret_cast<device const packed_uint4*>(src));
    case kIngestU64: return float4(*reinterpret_cast<device const packed_ulong4*>(src));
    case kIngestBool: return float4(uchar4(*reinterpret_cast<device const packed_uchar4*>(src)) != 0);
    default: return float4(NAN);
  }
}

kernel void ingest_contiguous(device const uchar* src [[buffer(0)]],
                                  device float* dst [[buffer(1)]],
                                  device atomic_uint* invalid [[buffer(2)]],
                                  constant IngestParams& p [[buffer(3)]],
                                  uint2 block [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  ulong base = ((ulong(block.y) * p.block_stride + block.x) * 256 + tid) * 4ul;
  ulong total = ulong(p.rows) * p.cols;
  auto input = src + p.data_offset;
  bool bad = false;
  if (base + 3ul < total) {
    uint4 bits = as_type<uint4>(ingest_load4(input + base * p.stride_c, p.dtype_code));
    uint missing = as_type<uint>(p.missing);
    uint magnitude = missing & 0x7fffffffu;
    // NaNs never compare equal, both signs of zero do, and comparing the
    // remaining bit patterns preserves subnormals on devices that flush.
    if (magnitude <= 0x7f800000u) {
      bool4 absent = magnitude ? bits == missing : (bits & 0x7fffffffu) == 0u;
      bits = select(bits, uint4(as_type<uint>(NAN)), absent);
    }
    bad = any((bits & 0x7fffffffu) == 0x7f800000u);
    reinterpret_cast<device uint4*>(dst)[base >> 2] = bits;
  } else {
    for (ulong idx = base; idx < total; ++idx) {
      float v = ingest_decode_scalar(input, idx * p.stride_c, p.dtype_code);
      if (fp32_equal(v, p.missing)) v = NAN;
      else if (isinf(v)) bad = true;
      dst[idx] = v;
    }
  }
  uint any_bad = simd_sum(uint(bad));
  if (simd_is_first() && any_bad) atomic_store_explicit(invalid, 1, memory_order_relaxed);
}

kernel void ingest_contiguous_f64(device const ulong* src [[buffer(0)]],
                                  device float* dst [[buffer(1)]],
                                  device atomic_uint* invalid [[buffer(2)]],
                                  constant IngestParams& p [[buffer(3)]],
                                  uint2 block [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  ulong base = ((ulong(block.y) * p.block_stride + block.x) * 512ul + tid);
  ulong total = ulong(p.rows) * p.cols;
  ulong src_off = ulong(p.data_offset) >> 3;
  bool bad = false;
  for (uint k = 0; k < 2; ++k) {
    ulong idx = base + k * 256u;
    if (idx < total) {
      float v = f64_bits_to_f32(src[src_off + idx]);
      if (fp32_equal(v, p.missing)) v = NAN;
      else if (isinf(v)) bad = true;
      dst[idx] = v;
    }
  }
  uint any_bad = simd_sum(uint(bad));
  if (simd_is_first() && any_bad) atomic_store_explicit(invalid, 1, memory_order_relaxed);
}

inline float ingest_transpose_value(float value) { return value; }
inline float ingest_transpose_value(ulong bits) { return f64_bits_to_f32(bits); }

template <typename T>
inline void ingest_transpose(device const T* columns, device float* data,
                             device atomic_uint* invalid, constant IngestParams& p,
                             uint2 block, uint2 lane, threadgroup float (*tile)[33]) {
  ulong tile_index = ulong(block.y) * p.block_stride + block.x;
  uint row_tiles = uint((ulong(p.rows) + 31) / 32);
  uint row_begin = uint(tile_index % row_tiles) * 32;
  ulong column_begin = (tile_index / row_tiles) * 32;
  if (column_begin >= p.cols) return;
  ulong src_off = ulong(p.data_offset) / sizeof(T);
  for (uint j = 0; j < 32; j += 8) {
    uint row = row_begin + lane.x;
    ulong column = column_begin + lane.y + j;
    tile[lane.y + j][lane.x] = row < p.rows && column < p.cols ?
        ingest_transpose_value(columns[src_off + column * p.rows + row]) : NAN;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bool bad = false;
  for (uint j = 0; j < 32; j += 8) {
    uint row = row_begin + lane.y + j;
    ulong column = column_begin + lane.x;
    if (row < p.rows && column < p.cols) {
      float value = tile[lane.x][lane.y + j];
      if (fp32_equal(value, p.missing)) value = NAN;
      else if (isinf(value)) bad = true;
      data[ulong(row) * p.cols + column] = value;
    }
  }
  uint any_bad = simd_sum(uint(bad));
  if (simd_is_first() && any_bad) atomic_store_explicit(invalid, 1, memory_order_relaxed);
}

kernel void ingest_transpose_f32(device const float* columns [[buffer(0)]],
                                 device float* data [[buffer(1)]],
                                 device atomic_uint* invalid [[buffer(2)]],
                                 constant IngestParams& p [[buffer(3)]],
                                 uint2 block [[threadgroup_position_in_grid]],
                                 uint2 lane [[thread_position_in_threadgroup]]) {
  threadgroup float tile[32][33];
  ingest_transpose(columns, data, invalid, p, block, lane, tile);
}

kernel void ingest_transpose_f64(device const ulong* columns [[buffer(0)]],
                                 device float* data [[buffer(1)]],
                                 device atomic_uint* invalid [[buffer(2)]],
                                 constant IngestParams& p [[buffer(3)]],
                                 uint2 block [[threadgroup_position_in_grid]],
                                 uint2 lane [[thread_position_in_threadgroup]]) {
  threadgroup float tile[32][33];
  ingest_transpose(columns, data, invalid, p, block, lane, tile);
}

inline float ingest_strided_value(device const uchar* raw_src, device const uchar* mask_src,
                                  constant IngestParams& p, uint row, uint col, thread bool& bad) {
  bool valid = true;
  if (p.mask_mode == kIngestMaskValidBits) {
    ulong bit_idx = ulong(long(row) + p.mask_bit_offset);
    valid = (mask_src[bit_idx >> 3] & uchar(1u << (bit_idx & 7ul))) != 0;
  } else if (p.mask_mode == kIngestMaskValidBytes) {
    valid = mask_src[ulong(long(row) + p.mask_bit_offset)] != 0;
  } else if (p.mask_mode == kIngestMaskInvalidBytes) {
    valid = mask_src[ulong(long(row) + p.mask_bit_offset)] == 0;
  }
  float value = NAN;
  if (valid) {
    if (p.dtype_code == kIngestF32) {
      long byte_off = p.data_offset + long(row) * p.stride_r + long(col) * p.stride_c;
      value = as_type<float>(ingest_load_u32(raw_src, ulong(byte_off)));
    } else if (p.dtype_code == kIngestBoolBits) {
      ulong bit_idx = ulong(p.data_offset + long(row));
      value = float((raw_src[bit_idx >> 3] & uchar(1u << (bit_idx & 7ul))) != 0);
    } else {
      long byte_off = p.data_offset + long(row) * p.stride_r + long(col) * p.stride_c;
      value = ingest_decode_scalar(raw_src, ulong(byte_off), p.dtype_code);
    }
    if (fp32_equal(value, p.missing)) value = NAN;
    else if (isinf(value)) bad = true;
  }
  return value;
}

kernel void ingest_columns4(device const uchar* data0 [[buffer(0)]],
                            device const uchar* data1 [[buffer(1)]],
                            device const uchar* data2 [[buffer(2)]],
                            device const uchar* data3 [[buffer(3)]],
                            device const uchar* mask0 [[buffer(4)]],
                            device const uchar* mask1 [[buffer(5)]],
                            device const uchar* mask2 [[buffer(6)]],
                            device const uchar* mask3 [[buffer(7)]],
                            device float* dst [[buffer(8)]],
                            device atomic_uint* invalid [[buffer(9)]],
                            constant IngestParams* cols [[buffer(10)]],
                            uint row [[thread_position_in_grid]]) {
  bool bad = false;
  if (row < cols[0].rows) {
    float4 values;
    values.x = ingest_strided_value(data0, mask0, cols[0], row, 0, bad);
    values.y = ingest_strided_value(data1, mask1, cols[1], row, 0, bad);
    values.z = ingest_strided_value(data2, mask2, cols[2], row, 0, bad);
    values.w = ingest_strided_value(data3, mask3, cols[3], row, 0, bad);
    auto out = dst + ulong(row) * cols[0].dst_cols + cols[0].dst_col_offset;
    *reinterpret_cast<device packed_float4*>(out) = packed_float4(values);
  }
  if (simd_any(bad) && simd_is_first()) atomic_store_explicit(invalid, 1u, memory_order_relaxed);
}

kernel void ingest_strided_typed(device const uchar* raw_src [[buffer(0)]],
                                 device const uchar* mask_src [[buffer(1)]],
                                 device float* dst [[buffer(2)]],
                                 device atomic_uint* invalid [[buffer(3)]],
                                 constant IngestParams& p [[buffer(4)]],
                                 uint2 block [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  ulong base = ((ulong(block.y) * p.block_stride + block.x) * 256 + tid) * 4ul;
  ulong total = ulong(p.rows) * p.cols;
  bool bad = false;
  for (uint k = 0; k < 4; ++k) {
    ulong index = base + k;
    if (index < total) {
      uint row, col;
      if (p.cols == 1u) {
        row = uint(index);
        col = 0u;
      } else if (total <= 0xfffffffful) {
        uint idx32 = uint(index);
        row = idx32 / p.cols;
        col = idx32 % p.cols;
      } else {
        row = uint(index / p.cols);
        col = uint(index % p.cols);
      }
      dst[ulong(row) * p.dst_cols + p.dst_col_offset + col] =
          ingest_strided_value(raw_src, mask_src, p, row, col, bad);
    }
  }
  uint any_bad = simd_sum(uint(bad));
  if (simd_is_first() && any_bad) atomic_store_explicit(invalid, 1, memory_order_relaxed);
}

inline float recode_value(float value, uint2 segment, device const uint* mapping,
                          device atomic_uint* invalid) {
  if (!isnan(value) && segment.x != 0xffffffffu) {
    if (fp32_less(value, 0) || value >= float(segment.y) || !fp32_equal(floor(value), value)) {
      atomic_fetch_or_explicit(invalid, 1, memory_order_relaxed);
      value = NAN;
    } else value = float(mapping[segment.x + uint(value)]);
  }
  return value;
}

// A binary matrix may reload as CSR even if it originated as a data
// frame. Remapping codes preserves the locations of all stored entries.
kernel void recode_csr_categories(device const float* input [[buffer(0)]],
                                  device const uint2* offsets [[buffer(1)]],
                                  device const uint* mapping [[buffer(2)]],
                                  device float* output [[buffer(3)]],
                                  device atomic_uint* invalid [[buffer(4)]],
                                  device const uint* columns [[buffer(5)]],
                                  constant uint& count [[buffer(6)]],
                                  uint i [[thread_position_in_grid]]) {
  if (i < count) output[i] = recode_value(input[i], offsets[columns[i]], mapping, invalid);
}

kernel void recode_categories(device const float* input [[buffer(0)]],
                              device const uint2* offsets [[buffer(1)]],
                              device const uint* mapping [[buffer(2)]],
                              device float* output [[buffer(3)]],
                              device atomic_uint* invalid [[buffer(4)]],
                              constant CategoryRecodeParams& p [[buffer(5)]],
                              uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.cols || id.y >= p.rows) return;
  ulong index = ulong(id.y) * p.cols + id.x;
  float value = recode_value(input[index], offsets[id.x], mapping, invalid);
  if (p.normalize) {
    if (fp32_equal(value, p.missing)) value = NAN;
    else if (isinf(value)) atomic_fetch_or_explicit(invalid, 2, memory_order_relaxed);
  }
  output[index] = value;
}

kernel void category_statistics(device const float* data [[buffer(0)]],
                                device const uchar* categorical [[buffer(1)]],
                                device atomic_uint* counts [[buffer(2)]],
                                device atomic_uint* invalid [[buffer(3)]],
                                constant MatrixParams& p [[buffer(4)]],
                                uint2 id [[thread_position_in_grid]]) {
  if (id.y >= p.cols || !categorical[id.y]) return;
  float value = id.x < p.rows ? data[ulong(id.x) * p.cols + id.y] : NAN;
  bool bad = !isnan(value) && (fp32_less(value, 0) || value >= 16777216.0f);
  uint count = !isnan(value) && !bad ? uint(value) + 1 : 0;
  uint maximum = simd_max(count), errors = simd_sum(uint(bad));
  if (simd_is_first()) {
    atomic_fetch_max_explicit(counts + id.y, maximum, memory_order_relaxed);
    if (errors) atomic_store_explicit(invalid, 1, memory_order_relaxed);
  }
}

kernel void base_partial(device const float* labels [[buffer(0)]],
                          device const float* weights [[buffer(1)]],
                          device SurvivalSum* partial [[buffer(2)]],
                          constant GradientParams& p [[buffer(3)]],
                          uint2 block [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  threadgroup SurvivalSum values[256];
  uint row = block.x * 256 + tid;
  SurvivalSum pair{sr(0), sr(0)};
  if (row < p.rows) {
    float y = labels[ulong(row) * p.label_cols + min(block.y, p.label_cols - 1)];
    float w = p.has_weight ? weights[row] : 1;
    if (p.objective == 1 || p.objective == 2) w *= y == 1 ? p.scale_pos_weight : 1;
    if (p.objective == 3 || p.objective == 4) y = float(uint(y) == block.y);
    if (p.objective == 6 || p.objective == kSquaredLog1p) y = log1p_stable(y);
    if (p.objective == 9) {
      float h = huber_curvature(p.parameter, y);
      pair = SurvivalSum{sr(y * h * w), sr(h * w)};
    } else {
      // GLM intercepts reduce weighted labels with wider intermediates in
      // both reference backends. Keep low bits and range through the mean.
      auto product = sr(y) * sr(w);
      // The reweighted logistic intercept first emits float32 gradient pairs.
      if ((p.objective == 1 || p.objective == 2) && fabs(p.scale_pos_weight - 1) > 1.0e-6f)
        product = sr(y * w);
      pair = SurvivalSum{product, sr(w)};
    }
  }
  values[tid] = pair;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint delta = 128; delta; delta >>= 1) {
    if (tid < delta) values[tid] = values[tid] + values[tid + delta];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) partial[ulong(block.y) * ((p.rows + 255) / 256) + block.x] = values[0];
}
kernel void base_reduce(device const SurvivalSum* partial [[buffer(0)]],
                        device float* values [[buffer(1)]],
                        constant GradientParams& p [[buffer(2)]],
                        uint group [[thread_position_in_grid]]) {
  if (group >= p.groups) return;
  SurvivalSum sum{sr(0), sr(0)};
  uint blocks = (p.rows + 255) / 256;
  for (uint i = 0; i < blocks; ++i) sum = sum + partial[ulong(group) * blocks + i];
  float value = survival_less(sr(0), sum.weight) ? extended_result(sum.value / sum.weight) :
                (p.objective == 0 && p.rows == 0 ? 0.0f : 0.5f);
  if (p.objective == 6 || p.objective == kSquaredLog1p) value = min(expm1_stable(value), FLT_MAX);
  values[group] = value;
}
kernel void base_finalize(device const float* values [[buffer(0)]],
                          device float* scores [[buffer(1)]],
                          device float* margins [[buffer(2)]],
                          constant GradientParams& p [[buffer(3)]],
                          uint group [[thread_position_in_grid]]) {
  if (group >= p.groups) return;
  float score = values[group], margin = score;
  if (p.objective == 3 || p.objective == 4) {
    float mean = 0;
    for (uint k = 0; k < p.groups; ++k) mean += log(max(values[k], 1.0e-6f));
    margin = log(max(score, 1.0e-6f)) - mean / float(p.groups);
    score = margin;
  } else if (p.objective == 1 || p.objective == 2) {
    float v = clamp(score, 1.0e-6f, 1.0f - 1.0e-6f);
    margin = log(v / (1 - v));
    if (p.objective == 2) score = margin;
  } else if (p.objective == 5 || p.objective == 7 || p.objective == 8) margin = log(max(score, 1.0e-16f));
  scores[group] = score; margins[group] = margin;
}

kernel void merge_sorted(device const float2* source [[buffer(0)]],
                         device float2* dest [[buffer(1)]],
                         constant SortParams& p [[buffer(2)]],
                         uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.stride || id.y >= p.cols) return;
  uint pair_begin = (id.x / (2 * p.width)) * (2 * p.width);
  uint middle = min(pair_begin + p.width, p.stride);
  uint end = min(pair_begin + 2 * p.width, p.stride);
  bool left = id.x < middle;
  uint own_begin = left ? pair_begin : middle;
  uint other_begin = left ? middle : pair_begin;
  uint other_end = left ? end : middle;
  ulong col = ulong(id.y) * p.stride;
  float2 value = source[col + id.x];
  uint lo = other_begin, hi = other_end;
  while (lo < hi) {
    uint mid = lo + (hi - lo) / 2;
    float other = source[col + mid].x;
    if (other < value.x || (!left && other == value.x)) lo = mid + 1;
    else hi = mid;
  }
  dest[col + pair_begin + (id.x - own_begin) + (lo - other_begin)] = value;
}

#include "quantile.metal.h"

inline void store_bin(device ushort* output, ulong index, uint value, uint capacity) {
  if (capacity <= 65534) output[index] = ushort(value);
  else reinterpret_cast<device uint*>(output)[index] = value;
}
inline uint load_bin(device const ushort* input, ulong index, uint capacity) {
  if (capacity > 65534) return reinterpret_cast<device const uint*>(input)[index];
  uint value = input[index];
  return value == 65535 ? 0xffffffffu : value;
}

// Numeric cuts use upper_bound, category codes lower_bound. The last
// cut need never be tested since either result is clamped to count - 1.
// Keeping a common search width makes every lane of a column finish
// together, including when the number of cuts is not a power of two.
inline uint quantize_bin(float value, device const float* cuts, uint count, bool category) {
  if (!count || isnan(value)) return 0xffffffffu;
  if (category) {
    value = float(int(value));
    uint candidate = uint(max(value, 0.0f));
    if (candidate < count && fp32_equal(cuts[candidate], value)) return candidate;
  }
  uint key = fp32_order_key(value);
  uint begin = 0;
  while (count > 1) {
    uint step = count >> 1;
    uint pivot = fp32_order_key(cuts[begin + step - 1]);
    if (category ? pivot < key : pivot <= key) begin += step;
    count -= step;
  }
  return begin;
}

kernel void quantize(device const float* data [[buffer(0)]],
                     device const float* cuts [[buffer(1)]],
                     device const uint* counts [[buffer(2)]],
                     device ushort* bins [[buffer(3)]],
                     device const uchar* categorical [[buffer(4)]],
                     device atomic_uint* missing [[buffer(5)]],
                     constant MatrixParams& p [[buffer(6)]],
                     uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.rows || id.y >= p.cols) return;
  float value = data[ulong(id.x) * p.cols + id.y];
  bool has_missing = simd_any(isnan(value));
  if (!(id.x & 31) && has_missing) atomic_store_explicit(missing, 1, memory_order_relaxed);
  uint bin = quantize_bin(value, cuts + ulong(id.y) * p.bins, counts[id.y], categorical[id.y] != 0);
  store_bin(bins, ulong(id.y) * p.rows + id.x, bin, p.bins);
}

// Like CUDA's EllpackLoader, prediction reads numerical bin lower bounds.
// CSR export instead uses NumericBinValue: one float below the first cut.
// A tiled transpose coalesces feature-major bin reads and row-major stores.
kernel void quantile_values(device const ushort* bins [[buffer(0)]],
                            device const float* cuts [[buffer(1)]],
                            device const uchar* categorical [[buffer(2)]],
                            device float* output [[buffer(3)]],
                            constant QuantileValueParams& p [[buffer(4)]],
                            uint2 block [[threadgroup_position_in_grid]],
                            uint2 lane [[thread_position_in_threadgroup]]) {
  threadgroup float tile[32][33];
  ulong row_begin = ulong(block.x) * 32, column_begin = ulong(block.y) * 32;
  for (uint j = 0; j < 32; j += 8) {
    ulong row = row_begin + lane.x, column = column_begin + lane.y + j;
    float value = NAN;
    if (row < p.rows && column < p.cols) {
      uint bin = load_bin(bins, column * p.rows + row, p.bins);
      if (bin != 0xffffffffu) {
        auto feature_cuts = cuts + column * p.bins;
        if (categorical[column] && !p.numeric_only) value = feature_cuts[bin];
        else if (bin) value = feature_cuts[bin - 1];
        else value = p.representative ? fp32_next_down(feature_cuts[0]) : -INFINITY;
      }
    }
    tile[lane.y + j][lane.x] = value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0; j < 32; j += 8) {
    ulong row = row_begin + lane.y + j, column = column_begin + lane.x;
    if (row < p.rows && column < p.cols) output[row * p.cols + column] = tile[lane.x][lane.y + j];
  }
}

kernel void quantile_category_bounds(device const float* cuts [[buffer(0)]],
                                     device const uint* counts [[buffer(1)]],
                                     device float* output [[buffer(2)]],
                                     constant MatrixParams& p [[buffer(3)]],
                                     uint feature [[thread_position_in_grid]]) {
  if (feature >= p.cols) return;
  // A numeric-only cut cache keeps numeric row partitioning after a type
  // change. CommonRowPartitioner searches for the category node's bit-1
  // split condition and uses bin -1 when that value is absent from the cuts.
  float condition = as_type<float>(1u);
  auto column = cuts + ulong(feature) * p.bins;
  uint lo = 0, hi = counts[feature];
  while (lo < hi) {
    uint mid = lo + (hi - lo) / 2;
    if (fp32_less(column[mid], condition)) lo = mid + 1; else hi = mid;
  }
  output[feature] = lo < counts[feature] && fp32_equal(column[lo], condition) ? condition : -INFINITY;
}

inline Pair compute_gradient_pair_value(float pred,
                                        device const float* predictions,
                                        device const float* labels,
                                        device const float* weights,
                                        constant GradientParams& p,
                                        uint row, uint group) {
  float label = labels[ulong(row) * p.label_cols + min(group, p.label_cols - 1)];
  float weight = p.has_weight ? weights[row] : 1.0f;
  float g = pred - label, h = 1.0f;
  switch (p.objective) {
    case 1: case 2: {
      float prob = sigmoid(pred);
      weight *= label == 1.0f ? p.scale_pos_weight : 1.0f;
      g = prob - label; h = max(prob * (1.0f - prob), 1.0e-16f); break;
    }
    case 3: case 4: {
      float max_value = -INFINITY;
      float2 denom = 0;
      for (uint k = 0; k < p.groups; ++k) max_value = max(max_value, predictions[ulong(row) * p.groups + k]);
      for (uint k = 0; k < p.groups; ++k)
        denom = accurate_add(denom, float2(extended_result(survival_exp(sr(predictions[ulong(row) * p.groups + k] - max_value))), 0));
      float prob = extended_result(survival_exp(sr(pred - max_value))) / (denom.x + denom.y);
      g = prob - float(uint(label) == group);
      return Pair{g * weight, max(fabs(g) * weight, 1.0e-16f)};
    }
    case 5: { float mu = exp(pred); g = mu - label; h = (2 * mu + label) / 3; break; }
    case kSquaredLog1p: g = pred - log1p_stable(label); h = 1; break;
    case 6: {
      pred = max(pred, -1.0f + 1.0e-6f);
      float diff = log1p_stable(pred) - log1p_stable(label);
      g = diff / (pred + 1); h = max((1 - diff) / ((pred + 1) * (pred + 1)), 1.0e-6f); break;
    }
    case 7: { float ratio = label / exp(pred); g = 1 - ratio; h = (2 * ratio + 1) / 3; break; }
    case 8: {
      float a = exp((1 - p.parameter) * pred), b = exp((2 - p.parameter) * pred);
      g = -label * a + b; h = (p.parameter * label * a + (3 - p.parameter) * b) / 3; break;
    }
    case 9: {
      h = huber_curvature(p.parameter, pred - label);
      g = (pred - label) * h; break;
    }
    case 10: g = pred * (2 * label - 1) < 1 ? -(2 * label - 1) : 0; h = g == 0 ? 1.0e-16f : 1; break;
  }
  return Pair{g * weight, h * weight};
}

inline Pair compute_gradient_pair(device const float* predictions,
                                  device const float* labels,
                                  device const float* weights,
                                  constant GradientParams& p,
                                  uint row, uint group) {
  float pred = predictions[ulong(row) * p.groups + group];
  return compute_gradient_pair_value(pred, predictions, labels, weights, p, row, group);
}

inline float leaf_value_numeric(device const float* data, uint row, uint cols,
                                device const Node* nodes, uint begin) {
  uint cur = 0;
  while (true) {
    Node n = nodes[begin + cur];
    if (n.left < 0) return n.leaf;
    float value = data[ulong(row) * cols + uint(n.feature)];
    bool left = isnan(value) ? bool(n.default_left) : fp32_less(value, n.threshold);
    cur = uint(left ? n.left : n.right);
  }
}

inline float leaf_value_general(device const float* data, uint row, uint cols,
                                device const Node* nodes, uint begin,
                                device const uint* categories) {
  uint cur = 0;
  while (true) {
    Node n = nodes[begin + cur];
    if (n.left < 0) return n.leaf;
    float value = data[ulong(row) * cols + uint(n.feature)];
    bool left;
    if (isnan(value)) {
      left = bool(n.default_left);
    } else if (n.split_type) {
      bool member = false;
      if (!fp32_less(value, 0.0f) && value < 16777216.0f) {
        uint cat = uint(value), lo = 0, hi = n.category_count;
        while (lo < hi) {
          uint mid = lo + (hi - lo) / 2;
          if (categories[n.category_begin + mid] < cat) lo = mid + 1;
          else hi = mid;
        }
        member = lo < n.category_count && categories[n.category_begin + lo] == cat;
      }
      left = !member;
    } else {
      left = fp32_less(value, n.threshold);
    }
    cur = uint(left ? n.left : n.right);
  }
}

inline PredictBinNode pack_node_to_bin_node(Node n, device const float* cuts,
                                            device const uint* cut_counts, uint hist_bins) {
  if (n.left < 0) return PredictBinNode{0xc0000000u, as_type<uint>(n.leaf)};
  if (n.split_type || n.feature < 0 || n.right != n.left + 1 || n.left >= 16384)
    return PredictBinNode{0xe0000000u, 0u};
  uint feat = uint(n.feature);
  uint nbins = cut_counts[feat];
  device const float* col = cuts + ulong(feat) * hist_bins;
  uint lo = 0, hi = nbins;
  while (lo < hi) {
    uint mid = lo + ((hi - lo) >> 1);
    if (fp32_less(col[mid], n.threshold)) lo = mid + 1;
    else hi = mid;
  }
  if (lo + 1 < nbins && fp32_equal(col[lo], n.threshold))
    return PredictBinNode{(n.default_left ? 0x40000000u : 0u) | (uint(n.left) << 16) | lo, feat};
  if (feat < 32768u)
    return PredictBinNode{0x80000000u | (n.default_left ? 0x20000000u : 0u) | (uint(n.left) << 15) | feat,
                          as_type<uint>(n.threshold)};
  return PredictBinNode{0xe0000000u, 0u};
}

template <class NodePtr>
inline float traverse_predict_bin_nodes(NodePtr nodes, device const ushort* bins,
                                        device const float* data, uint row, uint rows, uint cols) {
  uint cur = 0;
  while (true) {
    PredictBinNode bn = nodes[cur];
    uint meta = bn.meta;
    if (meta == 0xc0000000u) return as_type<float>(bn.data);
    bool go_left;
    uint left;
    if ((meta & 0x80000000u) == 0u) {
      uint bin = load_bin(bins, ulong(bn.data) * rows + row, 0);
      go_left = bin == 0xffffffffu ? bool((meta >> 30) & 1u) : bin <= (meta & 0xffffu);
      left = (meta >> 16) & 0x3fffu;
    } else if ((meta & 0x40000000u) == 0u) {
      float value = data[ulong(row) * cols + (meta & 0x7fffu)];
      go_left = isnan(value) ? bool((meta >> 29) & 1u) : fp32_less(value, as_type<float>(bn.data));
      left = (meta >> 15) & 0x3fffu;
    } else {
      float value = data[ulong(row) * cols + (meta & 0x7fffu)];
      bool member = !fp32_less(value, 0.0f) && value < 16777216.0f && uint(value) == bn.data;
      go_left = isnan(value) ? bool((meta >> 29) & 1u) : !member;
      left = (meta >> 15) & 0x3fffu;
    }
    cur = go_left ? left : (left + 1u);
  }
}

kernel void gradients(device const float* predictions [[buffer(0)]],
                      device const float* labels [[buffer(1)]],
                      device const float* weights [[buffer(2)]],
                      device Pair* output [[buffer(3)]],
                      constant GradientParams& p [[buffer(4)]],
                      uint2 id [[thread_position_in_grid]]) {
  uint row = id.x, group = id.y;
  if (row >= p.rows || group >= p.groups) return;
  output[ulong(row) * p.groups + group] = compute_gradient_pair(predictions, labels, weights, p, row, group);
}

kernel void gradients_softmax(device const float* predictions [[buffer(0)]],
                              device const float* labels [[buffer(1)]],
                              device const float* weights [[buffer(2)]],
                              device Pair* output [[buffer(3)]],
                              constant GradientParams& p [[buffer(4)]],
                              uint row [[thread_position_in_grid]]) {
  if (row >= p.rows) return;
  ulong base = ulong(row) * p.groups;
  float max_value = -INFINITY;
  for (uint k = 0; k < p.groups; ++k) max_value = max(max_value, predictions[base + k]);
  float exps[32];
  float2 denom = 0;
  for (uint k = 0; k < p.groups; ++k) {
    float e = extended_result(survival_exp(sr(predictions[base + k] - max_value)));
    exps[k] = e;
    denom = accurate_add(denom, float2(e, 0));
  }
  float d = denom.x + denom.y;
  float weight = p.has_weight ? weights[row] : 1.0f;
  uint label_cols = p.label_cols;
  for (uint k = 0; k < p.groups; ++k) {
    float label = labels[ulong(row) * label_cols + min(k, label_cols - 1)];
    float prob = exps[k] / d;
    float g = prob - float(uint(label) == k);
    output[base + k] = Pair{g * weight, max(fabs(g) * weight, 1.0e-16f)};
  }
}

#include "gradient_quantization.metal.h"

// The high words wrap modulo 2^32, just like add64.
template <bool Prefix>
inline ulong2 histogram_simd_total(ulong2 value) {
  auto bits = as_type<uint4>(value);
  if (Prefix) {
    // The inclusive sum modulo 2^32 falls below this lane's addend
    // precisely when the lane generated a carry. The high-word prefix
    // then includes each carry exactly once, even across multiple wraps.
    uint2 lo = simd_prefix_inclusive_sum(bits.xz);
    uint2 hi = simd_prefix_inclusive_sum(bits.yw + uint2(lo < bits.xz));
    return as_type<ulong2>(uint4(lo.x, hi.x, lo.y, hi.y));
  }
  // A reduction has no per-lane prefixes. Split its low words into 27
  // and 5 bits so neither sum of 32 lanes can lose a carry.
  uint2 lo = simd_sum(bits.xz & 0x07ffffffu);
  uint2 mid = simd_sum(bits.xz >> 27) + (lo >> 27);
  uint2 hi = simd_sum(bits.yw);
  uint4 result;
  result.xz = (lo & 0x07ffffffu) | (mid << 27);
  result.yw = hi + (mid >> 5);
  return as_type<ulong2>(result);
}

kernel void quantize_gradients(device const Pair* gradient [[buffer(0)]],
                               device const float2* scales [[buffer(1)]],
                               device long2* output [[buffer(2)]],
                               constant GradientParams& p [[buffer(3)]],
                               uint2 block [[threadgroup_position_in_grid]],
                               uint2 grid [[threadgroups_per_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  if (block.y >= p.groups) return;
  threadgroup uint4 warp_stats[8 * 2];
  threadgroup uint warp_flags[8];
  threadgroup ulong2 warp_sums[8];
  uint rpt = ((p.rows + grid.x - 1u) / grid.x + 255u) & ~255u;
  uint begin = block.x * rpt;
  uint end = min(begin + rpt, p.rows);
  float2 scale = scales[block.y];
  long qh0 = p.rows ? long(rint(gradient[block.y].h * scale.y)) : 0;
  ulong mag_g = 0, or_g = 0, mag_h = 0, or_h = 0;
  ulong2 row_sum(0);
  bool abs_diff = false, unit_diff = false, non_floor = false;
  bool skip_l2 = (p.flags & kGradientSkipLong2) != 0u;
  bool pair_plane = (p.flags & kGradientRoundedPairPlane) != 0u;
  bool scalar_plane = (p.flags & kGradientRoundedPlane) != 0u;
  auto rounded_f2 = reinterpret_cast<device float2*>(output + ulong(p.rows) * p.groups);
  auto rounded_f1 = reinterpret_cast<device float*>(output + ulong(p.rows) * p.groups);
  for (uint row = begin + tid; row < end; row += 256u) {
    ulong index = ulong(row) * p.groups + block.y;
    Pair value = gradient[index];
    float rounded = rint(value.g * scale.x);
    long qg = long(rounded);
    float rounded_h = rint(value.h * scale.y);
    long qh = long(rounded_h);
    ulong dst = ulong(block.y) * p.rows + row;
    if (pair_plane) rounded_f2[dst] = float2(rounded, rounded_h);
    else if (scalar_plane) rounded_f1[index] = rounded;
    // Group-major layout makes every single-group histogram read contiguous.
    if (!skip_l2 || row == 0u) output[dst] = long2(qg, qh);
    ulong ug = as_type<ulong>(qg), uh = as_type<ulong>(qh);
    row_sum += ulong2(ug, uh);
    ulong mg = qg < 0 ? (0ul - ug) : ug;
    ulong mh = qh < 0 ? (0ul - uh) : uh;
    mag_g = max(mag_g, mg);
    mag_h = max(mag_h, mh);
    or_g |= ug;
    or_h |= uh;
    bool ad = (qh < 0) || (uh != mg);
    abs_diff = abs_diff || ad;
    // Softmax clamps the Hessian to 1e-16 once probabilities saturate.
    // Certify the actual quantized pairs, including any custom gradients.
    non_floor = non_floor || (ad && (uh < mg || uh > 511u));
    unit_diff = unit_diff || (qh != qh0);
  }
  uint4 max_lh = simd_max(uint4(uint(mag_g), uint(mag_g >> 32), uint(mag_h), uint(mag_h >> 32)));
  uint4 or_lh = simd_or(uint4(uint(or_g), uint(or_g >> 32), uint(or_h), uint(or_h >> 32)));
  uint wf = (simd_any(abs_diff) ? 1u : 0u) | (simd_any(unit_diff) ? 2u : 0u) |
            (simd_any(non_floor) ? 4u : 0u);
  // 64-bit SIMD sum of quantized (qg, qh) for exact root totals.
  uint lane = tid & 31;
  ulong2 wsum = histogram_simd_total<false>(row_sum);
  if (lane == 0) {
    uint w = (tid >> 5) * 2;
    warp_stats[w + 0] = max_lh;
    warp_stats[w + 1] = or_lh;
    warp_flags[tid >> 5] = wf;
    warp_sums[tid >> 5] = wsum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32u) {
    uint4 tg_max = simd_max(tid < 8 ? warp_stats[tid * 2] : uint4(0));
    uint4 tg_or = simd_or(tid < 8 ? warp_stats[tid * 2 + 1] : uint4(0));
    uint tg_flags = simd_or(tid < 8 ? warp_flags[tid] : 0u);
    ulong2 tg_sum = histogram_simd_total<false>(tid < 8 ? warp_sums[tid] : ulong2(0));
    if (tid) return;
    auto cert = reinterpret_cast<device atomic_uint*>(
        const_cast<device float2*>(scales) + p.groups) + block.y * 16;
    if (tg_max.x || tg_max.y) {
      atomic_fetch_max_explicit(cert + 0, tg_max.x, memory_order_relaxed);
      atomic_fetch_max_explicit(cert + 1, tg_max.y, memory_order_relaxed);
      atomic_fetch_or_explicit(cert + 2, tg_or.x, memory_order_relaxed);
      atomic_fetch_or_explicit(cert + 3, tg_or.y, memory_order_relaxed);
    }
    if (tg_max.z || tg_max.w) {
      atomic_fetch_max_explicit(cert + 4, tg_max.z, memory_order_relaxed);
      atomic_fetch_max_explicit(cert + 5, tg_max.w, memory_order_relaxed);
      atomic_fetch_or_explicit(cert + 6, tg_or.z, memory_order_relaxed);
      atomic_fetch_or_explicit(cert + 7, tg_or.w, memory_order_relaxed);
    }
    if (tg_flags & 1u) atomic_fetch_or_explicit(cert + 8, (tg_flags & 4u) ? 3u : 1u, memory_order_relaxed);
    if (tg_flags & 2u) atomic_store_explicit(cert + 9, 1u, memory_order_relaxed);
    if (tg_sum.x) add64(cert + 12, as_type<long>(tg_sum.x));
    if (tg_sum.y) add64(cert + 14, as_type<long>(tg_sum.y));
  }
}

// Generate work from GPU-resident row ranges, so a level can partition and build
// child histograms without copying counts to the CPU between the two stages.
kernel void plan_histograms(device const uint* counts [[buffer(0)]],
                            device const uint* offsets [[buffer(1)]],
                            device const uint* parents [[buffer(2)]],
                            device HistTask* tasks [[buffer(3)]],
                            device HistSubtract* subtraction [[buffer(4)]],
                            device atomic_uint* arguments [[buffer(5)]],
                            constant HistogramPlanParams& p [[buffer(6)]],
                            uint node [[thread_position_in_grid]]) {
  if (node >= p.nodes) return;
  if (p.subtract) {
    uint first = node & ~1u;
    uint small = counts[first] <= counts[first + 1] ? first : first + 1;
    if (node == first) subtraction[first / 2] = HistSubtract{parents[first / 2], small, small ^ 1u, 0};
    if (node != small) return;
  }
  uint count = counts[node];
  uint tiles = count / p.rows_per_tile + uint(count % p.rows_per_tile != 0);
  uint groups = (p.cols - 1) / p.features + 1;
  uint cursor = atomic_fetch_add_explicit(arguments, tiles * groups, memory_order_relaxed);
  // Only GPU-tree histogram variants set these flags; they decode tagged nodes
  // and derive the feature group of a row-tile record from the threadgroup.
  bool tiled_tags = (p.padding & (kHistogramPlanTiles | kHistogramPlanSingleOwner)) != 0;
  uint tag = (p.padding & kHistogramPlanSingleOwner) && tiles == 1 ? kHistogramSingleOwnerTag : 0u;
  if (p.padding & kHistogramPlanTiles) {
    // Every reservation is a multiple of groups, so it also names a tile slot.
    cursor /= groups;
    for (uint tile = 0; tile < tiles; ++tile) {
      uint row = tile * p.rows_per_tile;
      uint begin = offsets[node] + row, end = begin + min(p.rows_per_tile, count - row);
      uint tile_tag = tag | (tile == 0 ? kHistogramFirstTileTag : 0u);
      tasks[cursor++] = HistTask{begin, end, node | tile_tag, 0};
    }
    return;
  }
  for (uint f = 0; f < groups; ++f) for (uint tile = 0; tile < tiles; ++tile) {
    uint row = tile * p.rows_per_tile;
    uint begin = offsets[node] + row, end = begin + min(p.rows_per_tile, count - row);
    uint tile_tag = tag | (tiled_tags && tile == 0 ? kHistogramFirstTileTag : 0u);
    tasks[cursor++] = HistTask{begin, end, node | tile_tag, f * p.features};
  }
}

inline void plan_child_histograms(PartitionSegment segment, uint id, uint left_count,
    device uint* offsets, device const uint* parents, device HistTask* tasks,
    device HistSubtract* subtraction, device atomic_uint* arguments,
    device uint* fill_nodes, device atomic_uint* fill_args, HistogramPlanParams p) {
  uint right_count = segment.end - segment.begin - left_count;
  offsets[segment.left] = segment.begin;
  offsets[segment.right] = segment.begin + left_count;
  uint small = left_count <= right_count ? segment.left : segment.right;
  uint small_count = left_count <= right_count ? left_count : right_count;
  uint small_offset = left_count <= right_count ? segment.begin : segment.begin + left_count;
  subtraction[id] = HistSubtract{parents[id], small, small ^ 1u, 0};
  bool single_owner = (p.padding & kHistogramPlanSingleOwner) != 0;
  bool no_fill = (p.padding & kHistogramPlanNoFill) != 0;
  if (!single_owner || (small_count == 0 && !no_fill) || small_count > p.rows_per_tile) {
    uint slot = atomic_fetch_add_explicit(fill_args + 1, 1u, memory_order_relaxed);
    fill_nodes[slot] = small;
  }
  uint tiles = small_count ? (small_count / p.rows_per_tile + uint(small_count % p.rows_per_tile != 0))
                           : uint(no_fill);
  if (!tiles) return;
  uint groups = (p.cols - 1) / p.features + 1;
  uint cursor = atomic_fetch_add_explicit(arguments, tiles * groups, memory_order_relaxed);
  bool tiled_tags = (p.padding & (kHistogramPlanTiles | kHistogramPlanSingleOwner)) != 0;
  uint tag = single_owner && tiles == 1 ? kHistogramSingleOwnerTag : 0u;
  if (p.padding & kHistogramPlanTiles) {
    cursor /= groups;
    for (uint tile = 0; tile < tiles; ++tile) {
      uint row = tile * p.rows_per_tile;
      uint begin = small_offset + row, end = begin + min(p.rows_per_tile, small_count - row);
      uint tile_tag = tag | (tile == 0 ? kHistogramFirstTileTag : 0u);
      tasks[cursor++] = HistTask{begin, end, small | tile_tag, 0};
    }
    return;
  }
  for (uint f = 0; f < groups; ++f) for (uint tile = 0; tile < tiles; ++tile) {
    uint row = tile * p.rows_per_tile;
    uint begin = small_offset + row, end = begin + min(p.rows_per_tile, small_count - row);
    uint tile_tag = tag | (tiled_tags && tile == 0 ? kHistogramFirstTileTag : 0u);
    tasks[cursor++] = HistTask{begin, end, small | tile_tag, f * p.features};
  }
}

// Fuse partition_atomic_offsets + plan_histograms + built-node fill list.
kernel void plan_histograms_from_partition(
    device const PartitionSegment* segments [[buffer(0)]],
    device uint* counts [[buffer(1)]],
    device uint* offsets [[buffer(2)]],
    device const uint* parents [[buffer(3)]],
    device HistTask* tasks [[buffer(4)]],
    device HistSubtract* subtraction [[buffer(5)]],
    device atomic_uint* arguments [[buffer(6)]],
    device uint* fill_nodes [[buffer(7)]],
    device atomic_uint* fill_args [[buffer(8)]],
    constant PartitionParams& pp [[buffer(9)]],
    constant HistogramPlanParams& p [[buffer(10)]],
    uint id [[thread_position_in_grid]]) {
  if (id >= pp.nodes / 2) return;
  PartitionSegment segment = segments[id];
  uint left_count = counts[segment.left];
  counts[segment.right] = segment.end - segment.begin - left_count;
  plan_child_histograms(segment, id, left_count, offsets, parents, tasks, subtraction,
                        arguments, fill_nodes, fill_args, p);
}

// Smallest positive quantized H for which RN64(H) / scale >= minimum.
// The threshold is binary32 times a power of two, hence exactly representable
// and even in binary64. For large integers, include the lower half of its
// rounding cell. Immediately below a power of two the spacing is halved.
inline ulong screen_minimum_hessian(float minimum, uint scale_power) {
  uint bits = as_type<uint>(minimum) & 0x7fffffffu;
  uint power = bits >> 23;
  if (power == 255) return ~0ul;
  if (!power) return 1ul;  // scale_power <= 253 on the fast path
  uint m = (bits & 0x7fffffu) | 0x800000u;
  int shift = int(power + scale_power) - 254 - 23;
  if (shift <= -24) return 1ul;
  if (shift < 0) return ulong(((m - 1u) >> uint(-shift)) + 1u);
  if (shift > 40) return ~0ul;
  int half_ulp = shift - 30 - int(m == 0x800000u);
  return (ulong(m) << uint(shift)) - (half_ulp < 0 ? 0ul : 1ul << uint(half_ulp));
}

// Both sides of a valid split consume at least this many integer
// Hessian units. Comparing to half the total avoids threshold overflow.
inline bool insufficient_cover(long h, float scale, float minimum) {
  uint power = (as_type<uint>(scale) >> 23) & 255u;
  return h <= 0 || (power >= 2u && power <= 253u && minimum >= 0 &&
                    (ulong(h) >> 1) < screen_minimum_hessian(minimum, power));
}

inline ScreenInterval fused_parent_interval(long2 total, float2 scale, constant SplitParams& sp);

inline void plan_child_histograms_fused(
    PartitionSegment segment, uint id, uint left_count,
    device uint* offsets, device const uint* parents,
    device HistTask* tasks, device HistSubtract* subtraction,
    device atomic_uint* arguments, device uint* fill_nodes,
    device atomic_uint* fill_args, device FusedHistTask* fused_tasks,
    device atomic_uint* fused_args, device uint* eval_nodes,
    device atomic_uint* eval_args, device uint2* node_sync,
    device uchar* node_fused, device uchar* node_nz_valid,
    HistogramPlanParams p, device const long2* sums,
    device const float2* scales, constant SplitParams& sp, uint fused_max_rows) {
  uint right_count = segment.end - segment.begin - left_count;
  offsets[segment.left] = segment.begin;
  offsets[segment.right] = segment.begin + left_count;
  uint small = left_count <= right_count ? segment.left : segment.right;
  uint small_count = left_count <= right_count ? left_count : right_count;
  uint small_offset = left_count <= right_count ? segment.begin : segment.begin + left_count;
  subtraction[id] = HistSubtract{parents[id], small, small ^ 1u, 0};
  node_sync[small] = uint2(0u, 0u);
  node_sync[small ^ 1u] = uint2(0u, 0u);
  uint groups = (p.cols - 1) / p.features + 1;
  uint max_rows = fused_max_rows & kFusedPlanMaxRowsMask;
  if (small_count <= max_rows) {
    uint fgroups = (fused_max_rows & kFusedPlanW8) ? ((p.cols + 7u) >> 3) : ((p.cols + 3u) >> 2);
    node_fused[small] = 1u;
    node_fused[small ^ 1u] = 1u;
    node_nz_valid[small] = 1u;
    node_nz_valid[small ^ 1u] = 1u;
    float2 scale = scales[sp.group];
    ScreenInterval built = fused_parent_interval(sums[small], scale, sp);
    ScreenInterval derived = fused_parent_interval(sums[small ^ 1u], scale, sp);
    bool dead = (built.lo == INFINITY && derived.lo == INFINITY);
    if (dead && !(fused_max_rows & kFusedPlanDirectEval)) return;
    uint fslot = atomic_fetch_add_explicit(fused_args, fgroups, memory_order_relaxed) / fgroups;
    fused_tasks[fslot] = FusedHistTask{small_offset, dead ? small_offset : (small_offset + small_count),
                                       parents[id], small, {built, derived}};
    return;
  }
  node_fused[small] = 0u;
  node_fused[small ^ 1u] = 0u;
  node_nz_valid[small] = 0u;
  node_nz_valid[small ^ 1u] = 0u;
  uint fill_slot = atomic_fetch_add_explicit(fill_args + 1, 1u, memory_order_relaxed);
  fill_nodes[fill_slot] = small;
  uint eval_slot = atomic_fetch_add_explicit(eval_args + 1, 2u, memory_order_relaxed);
  eval_nodes[eval_slot] = small;
  eval_nodes[eval_slot + 1] = small ^ 1u;
  uint tiles = small_count / p.rows_per_tile + uint(small_count % p.rows_per_tile != 0);
  if (!tiles) return;
  uint cursor = atomic_fetch_add_explicit(arguments, tiles * groups, memory_order_relaxed);
  if (p.padding & kHistogramPlanTiles) {
    cursor /= groups;
    for (uint tile = 0; tile < tiles; ++tile) {
      uint row = tile * p.rows_per_tile;
      uint begin = small_offset + row, end = begin + min(p.rows_per_tile, small_count - row);
      uint tile_tag = (tile == 0 ? kHistogramFirstTileTag : 0u);
      tasks[cursor++] = HistTask{begin, end, small | tile_tag, 0};
    }
    return;
  }
  for (uint f = 0; f < groups; ++f) for (uint tile = 0; tile < tiles; ++tile) {
    uint row = tile * p.rows_per_tile;
    uint begin = small_offset + row, end = begin + min(p.rows_per_tile, small_count - row);
    uint tile_tag = (tile == 0 ? kHistogramFirstTileTag : 0u);
    tasks[cursor++] = HistTask{begin, end, small | tile_tag, f * p.features};
  }
}

// Split child pairs into single-owner fused hist+eval tasks and multi-tile/zero
// fallback tasks in one pass after single-pass partitioning.
kernel void plan_histograms_fused_eval(
    device const PartitionSegment* segments [[buffer(0)]],
    device uint* counts [[buffer(1)]],
    device uint* offsets [[buffer(2)]],
    device const uint* parents [[buffer(3)]],
    device HistTask* tasks [[buffer(4)]],
    device HistSubtract* subtraction [[buffer(5)]],
    device atomic_uint* arguments [[buffer(6)]],
    device uint* fill_nodes [[buffer(7)]],
    device atomic_uint* fill_args [[buffer(8)]],
    device FusedHistTask* fused_tasks [[buffer(9)]],
    device atomic_uint* fused_args [[buffer(10)]],
    device uint* eval_nodes [[buffer(11)]],
    device atomic_uint* eval_args [[buffer(12)]],
    device uint* fused_state [[buffer(13)]],
    device uint2* node_sync [[buffer(14)]],
    device uchar* node_fused [[buffer(15)]],
    device uchar* node_nz_valid [[buffer(16)]],
    constant PartitionParams& pp [[buffer(17)]],
    constant HistogramPlanParams& p [[buffer(18)]],
    device const long2* sums [[buffer(19)]],
    device const float2* scales [[buffer(20)]],
    constant SplitParams& sp [[buffer(21)]],
    constant uint& fused_max_rows [[buffer(22)]],
    uint id [[thread_position_in_grid]]) {
  if (id == 0) {
    // fused_state[0]=surv_count, [1]=scored_count, [2..4]=exact_args, [5..7]=surv_args
    fused_state[0] = 0u;
    fused_state[1] = 0u;
    fused_state[2] = 0u;
    fused_state[3] = 1u;
    fused_state[4] = 1u;
    fused_state[5] = 0u;
    fused_state[6] = 1u;
    fused_state[7] = 1u;
  }
  if (id >= pp.nodes / 2) return;
  PartitionSegment segment = segments[id];
  uint left_count = counts[segment.left];
  counts[segment.right] = segment.end - segment.begin - left_count;
  plan_child_histograms_fused(segment, id, left_count, offsets, parents, tasks, subtraction,
                              arguments, fill_nodes, fill_args, fused_tasks, fused_args,
                              eval_nodes, eval_args, node_sync, node_fused, node_nz_valid,
                              p, sums, scales, sp, fused_max_rows);
}

kernel void histogram(device const ushort* bins [[buffer(0)]],
                       device const uint* row_ids [[buffer(1)]],
                       device const long2* gradients [[buffer(2)]],
                       device const float2* scales [[buffer(3)]],
                       device const HistTask* tasks [[buffer(4)]],
                       device atomic_uint* hist [[buffer(5)]],
                       constant HistParams& p [[buffer(6)]],
                       uint2 block [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint local[4 * 513];
  HistTask task = tasks[block.x];
  uint length = (p.bins + 1) * 4;
  if (p.bins <= 512) {
    for (uint i = tid; i < length; i += 256) atomic_store_explicit(local + i, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  ulong offset = ((ulong(task.node) * max(p.padding1, 1u) + block.y) * p.cols + task.feature) * length;
  for (uint i = task.begin + tid; i < task.end; i += 256) {
    uint row = row_ids[i];
    uint bin = load_bin(bins, ulong(task.feature) * p.rows + row, p.bins);
    if (bin == 0xffffffffu) bin = p.bins;
    long2 value = gradients[ulong(p.group + block.y) * p.rows + row];
    long g = value.x, h = value.y;
    if (p.bins <= 512) { add64(local + bin * 4, g); add64(local + bin * 4 + 2, h); }
    else { add64(hist + offset + bin * 4, g); add64(hist + offset + bin * 4 + 2, h); }
  }
  if (p.bins <= 512) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint bin = tid; bin <= p.bins; bin += 256) {
      add64(hist + offset + bin * 4, load64(local + bin * 4));
      add64(hist + offset + bin * 4 + 2, load64(local + bin * 4 + 2));
    }
  }
}

kernel void histogram_grouped(device const ushort* bins [[buffer(0)]],
                              device const uint* row_ids [[buffer(1)]],
                              device const long2* gradients [[buffer(2)]],
                              device const float2* scales [[buffer(3)]],
                              device const HistTask* tasks [[buffer(4)]],
                              device atomic_uint* hist [[buffer(5)]],
                              constant HistParams& p [[buffer(6)]],
                              uint2 block [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  // Stay within 16 KiB, including under shader validation's shadow allocation.
  threadgroup atomic_uint local[4 * 1024];
  HistTask task = tasks[block.x];
  uint features = min(p.padding0, p.cols - task.feature);
  uint bins_per_feature = p.bins + 1;
  uint length = features * p.bins;
  ulong global_begin = ((ulong(task.node) * max(p.padding1, 1u) + block.y) * p.cols + task.feature) * bins_per_feature * 4;
  for (uint i = tid; i < length * 4; i += 256) atomic_store_explicit(local + i, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = task.begin + tid; i < task.end; i += 256) {
    uint row = row_ids[i];
    long2 value = gradients[ulong(p.group + block.y) * p.rows + row];
    for (uint f = 0; f < features; ++f) {
      uint bin = load_bin(bins, ulong(task.feature + f) * p.rows + row, p.bins);
      if (bin == 0xffffffffu) {
        ulong offset = global_begin + (f * bins_per_feature + p.bins) * 4;
        add64(hist + offset, value.x); add64(hist + offset + 2, value.y);
      } else {
        uint offset = (f * p.bins + bin) * 4;
        add64(local + offset, value.x); add64(local + offset + 2, value.y);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint bin = tid; bin < length; bin += 256) {
    ulong offset = global_begin + (bin / p.bins * bins_per_feature + bin % p.bins) * 4;
    add64(hist + offset, load64(local + bin * 4));
    add64(hist + offset + 2, load64(local + bin * 4 + 2));
  }
}

#include "histogram_missing.metal.h"
#include "histogram_present.metal.h"
#include "histogram_compact.metal.h"
#include "histogram_tiled.metal.h"

kernel void subtract_histograms(device const uint* parent [[buffer(0)]],
                                device const HistSubtract* tasks [[buffer(1)]],
                                device uint* histogram [[buffer(2)]],
                                constant HistParams& p [[buffer(3)]],
                                uint2 id [[thread_position_in_grid]]) {
  ulong entries = ulong(max(p.padding1, 1u)) * p.cols * (p.bins + 1);
  if (id.x >= entries) return;
  HistSubtract task = tasks[id.y];
  long2 value = load_hist_int(parent, (ulong(task.parent) * entries + id.x) * 4) -
                load_hist_int(histogram, (ulong(task.built) * entries + id.x) * 4);
  ulong g = as_type<ulong>(value.x), h = as_type<ulong>(value.y);
  ulong offset = (ulong(task.other) * entries + id.x) * 4;
  histogram[offset] = uint(g); histogram[offset + 1] = uint(g >> 32);
  histogram[offset + 2] = uint(h); histogram[offset + 3] = uint(h >> 32);
}

kernel void copy_histograms(device const uint* source [[buffer(0)]],
                            device const uint2* mapping [[buffer(1)]],
                            device uint* destination [[buffer(2)]],
                            constant HistParams& p [[buffer(3)]],
                            uint2 id [[thread_position_in_grid]]) {
  ulong words = ulong(max(p.padding1, 1u)) * p.cols * (p.bins + 1) * 4;
  if (id.x >= words) return;
  uint2 nodes = mapping[id.y];
  destination[ulong(nodes.y) * words + id.x] = source[ulong(nodes.x) * words + id.x];
}

#include "split_statistics.metal.h"
#include "scalar_gain_fast.metal.h"
#include "scalar_gain.metal.h"
#include "scalar_weight_fast.metal.h"
#include "scalar_statistics_fast.metal.h"
#include "scalar_score_fused.metal.h"

inline SurvivalReal histogram_value(long integer, float scale) {
  auto value = ranking_integer(integer);
  // The histogram scale is a power of two. Retain the low bits of the integer
  // sum through weight and gain evaluation instead of rounding each child to f32.
  int exponent = 0;
  frexp(scale, exponent);
  value.exponent -= exponent - 1;
  return value;
}
inline SurvivalSum histogram_sum(long2 value, float2 scale) {
  return SurvivalSum{histogram_value(value.x, scale.x), histogram_value(value.y, scale.y)};
}
inline bool histogram_fast_value(SurvivalReal value) {
  return value.significand.x == 0 || (isfinite(value.significand.x) && value.exponent >= -30 && value.exponent <= 30);
}
inline bool histogram_fast_scalar(float value) {
  return value == 0 || (fabs(value) >= 0x1p-30f && fabs(value) <= 0x1p30f);
}
inline bool histogram_fast_sum(SurvivalSum value, constant SplitParams& p) {
  return histogram_fast_value(value.value) && histogram_fast_value(value.weight) &&
         histogram_fast_scalar(p.reg_lambda) && histogram_fast_scalar(p.reg_alpha);
}
inline float2 histogram_significand(SurvivalReal value) {
  return ldexp(value.significand, int2(value.exponent));
}
inline float leaf_weight(SurvivalSum value, constant SplitParams& p, float2 bounds) {
  if (!survival_less(sr(0), value.weight)) return 0;
  if (histogram_fast_sum(value, p)) {
    auto gradient = histogram_significand(value.value);
    auto positive = accurate_add(gradient, float2(-p.reg_alpha, 0));
    auto negative = accurate_add(gradient, float2(p.reg_alpha, 0));
    gradient = positive.x > 0 ? positive : negative.x < 0 ? negative : float2(0);
    auto denominator = accurate_add(histogram_significand(value.weight), float2(p.reg_lambda, 0));
    auto weight = accurate_divide(-gradient, denominator);
    float w = gradient.x == 0 ? -0.0f : weight.x + weight.y;
    if (p.max_delta_step != 0) w = clamp(w, -p.max_delta_step, p.max_delta_step);
    return clamp(w, bounds.x, bounds.y);
  }
  auto gradient = sr(0);
  if (survival_less(sr(p.reg_alpha), value.value)) gradient = value.value - sr(p.reg_alpha);
  else if (survival_less(value.value, sr(-p.reg_alpha))) gradient = value.value + sr(p.reg_alpha);
  float w = gradient.significand.x == 0 ? -0.0f : extended_result(-gradient / (value.weight + sr(p.reg_lambda)));
  if (p.max_delta_step != 0) w = clamp(w, -p.max_delta_step, p.max_delta_step);
  return clamp(w, bounds.x, bounds.y);
}
// As in CUDA XGBoost, sort categorical bins by their leaf weight. Stable bin-ID
// ties make split selection reproducible; merges handle features above 256 bins.
kernel void category_sort_blocks(device const uint* histogram [[buffer(0)]],
                                 device const float2* scales [[buffer(1)]],
                                 device const uint* counts [[buffer(2)]],
                                 device const uchar* categorical [[buffer(3)]],
                                 device float2* output [[buffer(4)]],
                                 constant SplitParams& p [[buffer(5)]],
                                 uint2 block [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float2 values[256];
  uint bin = block.x * 256 + tid, feature = block.y % p.cols;
  if (!categorical[feature]) return;
  float weight = INFINITY;
  if (bin < counts[feature]) {
    auto sum = scalar_histogram_sum(load_hist_int(histogram, (ulong(block.y) * (p.bins + 1) + bin) * 4), scales[p.group]);
    // Regularization applies to whole children. Sort individual bins by -G/H.
    weight = scalar_valid_hessian(sum.y, 0) ? cox_float_result(cox_divide_bits(sum.x ^ kCoxSign, sum.y)) : 0;
  }
  float2 value = float2(weight, float(bin));
  for (uint k = 2; k <= 256; k <<= 1) for (uint j = k >> 1; j; j >>= 1) {
    float2 peer = bitonic_peer(value, values, tid, j);
    bool take_min = ((tid & k) == 0) == ((tid & j) == 0);
    bool ordered = value.x < peer.x || (value.x == peer.x && value.y <= peer.y);
    if (take_min != ordered) value = peer;
  }
  output[ulong(block.y) * p.sort_stride + bin] = value;
}

kernel void category_sort_ranks(device const float2* sorted [[buffer(0)]],
                                device const uint* counts [[buffer(1)]],
                                device const uchar* categorical [[buffer(2)]],
                                device uint* ranks [[buffer(3)]],
                                constant SplitParams& p [[buffer(4)]],
                                uint2 id [[thread_position_in_grid]]) {
  if (id.y >= p.nodes * p.cols || !categorical[id.y % p.cols] || id.x >= counts[id.y % p.cols]) return;
  uint bin = uint(sorted[ulong(id.y) * p.sort_stride + id.x].y);
  ranks[ulong(id.y) * p.bins + bin] = id.x;
}
inline void consider_split(thread Split& best, long2 left_int, long2 right_int, float2 scale, float threshold,
                           uint default_left, uint feature, int monotone,
                           float2 bounds, ulong parent_gain, constant SplitParams& p) {
  auto left = scalar_histogram_sum(left_int, scale), right = scalar_histogram_sum(right_int, scale);
  if (!scalar_valid_hessian(left.y, p.min_child_weight) ||
      !scalar_valid_hessian(right.y, p.min_child_weight)) return;
  float lw = scalar_weight(left, p, bounds), rw = scalar_weight(right, p, bounds);
  if ((monotone > 0 && !fp32_less_equal(lw, rw)) || (monotone < 0 && !fp32_greater_equal(lw, rw))) return;
  float gain = hist_loss_change(left, right, parent_gain, lw, rw, bounds, p);
  if (gain > best.gain) {
    best.gain = gain; best.threshold = threshold; best.feature = feature;
    best.default_left = default_left;
    best.left_h = cox_float_result(left.y);
    best.right_h = cox_float_result(right.y);
    best.left_weight = lw; best.right_weight = rw;
    best.left_sum = IntPair{left_int.x, left_int.y};
    best.right_sum = IntPair{right_int.x, right_int.y};
  }
}
inline void evaluate_feature(device const uint* histogram, device const float2* scales,
                              device const float* cuts, device const uint* counts, device const float* minima,
                              device const int* monotone, device const float2* bounds, device const uchar* allowed,
                              device Split* output, device const uchar* categorical, device const float2* sorted,
                              device const uint* ranks, device uint* categories, device const long2* node_sums,
                              constant SplitParams& p, uint2 id) {
  if (id.x >= p.cols || id.y >= p.nodes) return;
  uint feature = id.x, node = id.y, count = counts[feature];
  ulong offset = (ulong(node) * p.cols + feature) * (p.bins + 1) * 4;
  float2 scale = scales[p.group];
  long2 missing = load_hist_int(histogram, offset + p.bins * 4);
  long2 present = 0;
  for (uint b = 0; b < count; ++b) present += load_hist_int(histogram, offset + b * 4);
  long2 total_int = p.use_parent_sums ? node_sums[node] : present + missing;
  missing = total_int - present;
  auto total = scalar_histogram_sum(total_int, scale);
  float w = scalar_weight(total, p, bounds[node]);
  Split best = {-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, cox_float_result(total.x), cox_float_result(total.y)};
  best.parent_weight = w;
  if (allowed[ulong(node) * p.cols + feature]) {
    ulong parent_gain = hist_parent_gain(total, w, bounds[node], p);
    if (p.has_categorical && categorical[feature]) {
      ulong cat_offset = (ulong(node) * p.cols + feature) * p.bins;
      if (count < p.max_cat_to_onehot) {
        uint chosen = 0;
        for (uint b = 0; b < count; ++b) {
          long2 right = load_hist_int(histogram, offset + b * 4);
          float previous = best.gain;
          consider_split(best, total_int - right, right, scale, 0, 1,
                         feature, monotone[feature], bounds[node], parent_gain, p);
          if (best.gain > previous) { chosen = b; best.category_count = 1; }
          right += missing;
          previous = best.gain;
          consider_split(best, total_int - right, right, scale, 0, 0,
                         feature, monotone[feature], bounds[node], parent_gain, p);
          if (best.gain > previous) { chosen = b; best.category_count = 1; }
        }
        if (best.category_count) categories[cat_offset] = uint(cuts[ulong(feature) * p.bins + chosen]);
      } else {
        uint limit = min(count, p.max_cat_threshold);
        ulong order = (ulong(node) * p.cols + feature) * p.sort_stride;
        long2 right = 0, left = 0;
        for (uint i = 0; i + 1 < limit; ++i) {
          uint b = uint(sorted[order + i].y);
          right += load_hist_int(histogram, offset + b * 4);
          float previous = best.gain;
          consider_split(best, total_int - right, right, scale, 0, 1,
                         feature, monotone[feature], bounds[node], parent_gain, p);
          if (best.gain > previous) best.category_count = i + 1;
        }
        for (uint step = 1; step < limit; ++step) {
          uint i = count - step, b = uint(sorted[order + i].y);
          left += load_hist_int(histogram, offset + b * 4);
          float previous = best.gain;
          consider_split(best, left, total_int - left, scale, 0, 0,
                         feature, monotone[feature], bounds[node], parent_gain, p);
          if (best.gain > previous) best.category_count = i;
        }
        uint written = 0;
        for (uint b = 0; b < count; ++b) if (ranks[cat_offset + b] < best.category_count) {
          uint code = uint(cuts[ulong(feature) * p.bins + b]);
          if (!written || categories[cat_offset + written - 1] != code) categories[cat_offset + written++] = code;
        }
        best.category_count = written;
      }
      best.split_type = 1; best.category_begin = uint(cat_offset);
      output[ulong(node) * p.cols + feature] = best;
      return;
    }
    long2 left = 0;
    for (uint b = 0; b < count; ++b) {
      left += load_hist_int(histogram, offset + b * 4);
      consider_split(best, left, total_int - left, scale, cuts[ulong(feature) * p.bins + b], 0,
                     feature, monotone[feature], bounds[node], parent_gain, p);
    }
    long2 right = 0;
    for (int b = (missing.x != 0 || missing.y != 0) ? int(count) - 1 : -1; b >= 0; --b) {
      right += load_hist_int(histogram, offset + uint(b) * 4);
      float threshold = b == 0 ? minima[feature] : cuts[ulong(feature) * p.bins + b - 1];
      consider_split(best, total_int - right, right, scale, threshold, 1,
                     feature, monotone[feature], bounds[node], parent_gain, p);
    }
  }
  output[ulong(node) * p.cols + feature] = best;
}

kernel void evaluate_splits(device const uint* histogram [[buffer(0)]], device const float2* scales [[buffer(1)]],
                            device const float* cuts [[buffer(2)]], device const uint* counts [[buffer(3)]],
                            device const float* minima [[buffer(4)]], device const int* monotone [[buffer(5)]],
                            device const float2* bounds [[buffer(6)]], device const uchar* allowed [[buffer(7)]],
                            device Split* output [[buffer(8)]], device const uchar* categorical [[buffer(9)]],
                            device const float2* sorted [[buffer(10)]], device const uint* ranks [[buffer(11)]],
                            device uint* categories [[buffer(12)]], device const long2* node_sums [[buffer(13)]],
                            constant SplitParams& p [[buffer(14)]],
                            uint2 id [[thread_position_in_grid]]) {
  evaluate_feature(histogram, scales, cuts, counts, minima, monotone, bounds, allowed, output,
                     categorical, sorted, ranks, categories, node_sums, p, id);
}

inline long2 histogram_prefix(long2 value, uint lane) {
  return as_type<long2>(histogram_simd_total<true>(as_type<ulong2>(value)));
}
inline long2 histogram_broadcast(long2 value, uint lane) {
  return as_type<long2>(simd_broadcast(as_type<uint4>(value), lane));
}

// Each of the eight SIMD groups needs its incoming carry and the
// complete feature total. Scan the eight subtotals with a leading zero
// so lane g always holds the exclusive prefix for group g.
inline long2 histogram_group_scan(threadgroup const long2* sums, uint group, uint lane,
                                  thread long2& present) {
  long2 part = lane && lane <= 8 ? sums[lane - 1] : long2(0);
  long2 prefix = histogram_prefix(part, lane);
  present = histogram_broadcast(prefix, 8);
  return histogram_broadcast(prefix, group);
}

#include "scalar_fused.metal.h"
#include "scalar_parallel.metal.h"
#include "scalar_compact.metal.h"
#include "scalar_root_parallel.metal.h"
#include "scalar_screen.metal.h"
#include "scalar_sparse.metal.h"
#include "histogram_fused_eval.metal.h"

// Split long numeric features across SIMD groups. Integer carries and the
// original forward/backward candidate positions preserve the scalar tie order.
kernel void scalar_tile_sums(device const uint* histogram [[buffer(0)]],
                              device const uint* counts [[buffer(1)]],
                              device const uchar* categorical [[buffer(2)]],
                              device long2* sums [[buffer(3)]],
                              constant ScalarTileParams& p [[buffer(4)]],
                              uint3 block [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
  uint feature = block.x, node = block.y;
  if (p.split.has_categorical && categorical[feature]) return;
  auto index = ulong(node) * p.split.cols + feature;
  auto histogram_begin = index * (p.split.bins + 1) * 4;
  uint begin = block.z * p.bin_tile, end = min(counts[feature], begin + p.bin_tile);
  long2 sum = 0;
  for (uint bin = begin + lane; bin < end; bin += 32)
    sum += load_hist_int(histogram, histogram_begin + bin * 4);
  auto total = histogram_prefix(sum, lane);
  if (lane == 31) sums[index * p.bin_tiles + block.z] = total;
}

kernel void scalar_tile_carries(device const long2* sums [[buffer(0)]],
                                 device const uchar* categorical [[buffer(1)]],
                                 device long2* carries [[buffer(2)]],
                                 constant ScalarTileParams& p [[buffer(3)]],
                                 uint2 block [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  if (p.split.has_categorical && categorical[block.x]) return;
  auto index = ulong(block.y) * p.split.cols + block.x;
  auto source = index * p.bin_tiles, destination = index * (p.bin_tiles + 1);
  long2 preceding = 0;
  for (uint begin = 0; begin < p.bin_tiles; begin += 32) {
    uint tile = begin + lane;
    auto value = tile < p.bin_tiles ? sums[source + tile] : long2(0);
    auto prefix = histogram_prefix(value, lane);
    if (tile < p.bin_tiles) carries[destination + tile] = preceding + prefix - value;
    preceding += histogram_broadcast(prefix, 31);
  }
  if (!lane) carries[destination + p.bin_tiles] = preceding;
}

kernel void evaluate_scalar_tiles(device const uint* histogram [[buffer(0)]], device const float2* scales [[buffer(1)]],
                                   device const float* cuts [[buffer(2)]], device const uint* counts [[buffer(3)]],
                                   device const float* minima [[buffer(4)]], device const int* monotone [[buffer(5)]],
                                   device const float2* bounds [[buffer(6)]], device const uchar* allowed [[buffer(7)]],
                                   device Split* output [[buffer(8)]], device const uchar* categorical [[buffer(9)]],
                                   device const float2* sorted [[buffer(10)]], device const uint* ranks [[buffer(11)]],
                                   device uint* categories [[buffer(12)]], device const long2* node_sums [[buffer(13)]],
                                   device const long2* carries [[buffer(14)]], device ScalarTileChoice* tiles [[buffer(15)]],
                                   constant ScalarTileParams& p [[buffer(16)]],
                                   uint3 block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  constant SplitParams& sp = p.split;
  uint feature = block.x, node = block.y, count = counts[feature];
  if (sp.has_categorical && categorical[feature]) {
    if (!block.z)
      evaluate_category_simd(histogram, scales, cuts, counts, monotone, bounds, allowed, output,
                             sorted, ranks, categories, node_sums, sp, uint2(feature, node), lane);
    return;
  }
  auto index = ulong(node) * sp.cols + feature;
  auto offset = index * (sp.bins + 1) * 4, carry = index * (p.bin_tiles + 1);
  uint begin = block.z * p.bin_tile, end = min(count, begin + p.bin_tile);
  auto present = carries[carry + p.bin_tiles];
  auto total_int = sp.use_parent_sums ? node_sums[node] : present + load_hist_int(histogram, offset + sp.bins * 4);
  auto missing = total_int - present;
  float2 scale = scales[sp.group];
  auto total = scalar_histogram_sum(total_int, scale);
  float w = scalar_weight(total, sp, bounds[node]);
  Split best{-INFINITY, 0, 0, 0, 0, 0, -1, 0, w, w, cox_float_result(total.x), cox_float_result(total.y)};
  best.parent_weight = w;
  uint order = 0xffffffffu;
  if (begin < end && allowed[index]) {
    ulong parent_gain = hist_parent_gain(total, w, bounds[node], sp);
    long2 preceding = carries[carry + block.z];
    for (uint first = begin; first < end; first += 32) {
      uint bin = first + lane;
      auto value = bin < end ? load_hist_int(histogram, offset + bin * 4) : long2(0);
      auto prefix = histogram_prefix(value, lane);
      auto left = preceding + prefix;
      preceding += histogram_broadcast(prefix, 31);
      if (bin < end) {
        float previous = best.gain;
        consider_split(best, left, total_int - left, scale, cuts[ulong(feature) * sp.bins + bin], 0,
                       feature, monotone[feature], bounds[node], parent_gain, sp);
        if (best.gain > previous) order = bin;
      }
    }
    // The suffix beyond this physical tile is present minus its inclusive carry.
    preceding = present - carries[carry + block.z + 1];
    uint length = end - begin;
    for (uint first = 0; first < ((missing.x != 0 || missing.y != 0) ? length : 0); first += 32) {
      uint step = first + lane, bin = end - min(step + 1, length);
      auto value = step < length ? load_hist_int(histogram, offset + bin * 4) : long2(0);
      auto prefix = histogram_prefix(value, lane);
      auto right = preceding + prefix;
      preceding += histogram_broadcast(prefix, 31);
      if (step < length) {
        float previous = best.gain;
        float threshold = bin == 0 ? minima[feature] : cuts[ulong(feature) * sp.bins + bin - 1];
        consider_split(best, total_int - right, right, scale, threshold, 1,
                       feature, monotone[feature], bounds[node], parent_gain, sp);
        if (best.gain > previous) order = count + (count - 1 - bin);
      }
    }
  }
  float maximum = simd_max(best.gain);
  uint first = simd_min(best.gain == maximum ? order : 0xffffffffu);
  uint winner = simd_min(best.gain == maximum && order == first ? lane : 0xffffffffu);
  if (lane == winner) tiles[index * p.bin_tiles + block.z] = ScalarTileChoice{best, order, 0, 0, 0};
}

kernel void reduce_scalar_tiles(device const ScalarTileChoice* tiles [[buffer(0)]],
                                 device const uchar* categorical [[buffer(1)]],
                                 device Split* output [[buffer(2)]],
                                 constant ScalarTileParams& p [[buffer(3)]],
                                 uint2 block [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  if (p.split.has_categorical && categorical[block.x]) return;
  auto index = ulong(block.y) * p.split.cols + block.x;
  float best_gain = -INFINITY;
  uint best_order = 0xffffffffu, best_tile = 0xffffffffu;
  for (uint tile = lane; tile < p.bin_tiles; tile += 32) {
    auto candidate = index * p.bin_tiles + tile;
    float gain = tiles[candidate].split.gain;
    uint order = tiles[candidate].order;
    if (gain > best_gain || (gain == best_gain && (order < best_order ||
        (order == best_order && tile < best_tile)))) {
      best_gain = gain; best_order = order; best_tile = tile;
    }
  }
  float maximum = simd_max(best_gain);
  uint order = simd_min(best_gain == maximum ? best_order : 0xffffffffu);
  uint tile = simd_min(best_gain == maximum && best_order == order ? best_tile : 0xffffffffu);
  if (!lane) output[index] = tiles[index * p.bin_tiles + tile].split;
}

#include "scalar_root.metal.h"

kernel void select_splits(device const Split* candidates [[buffer(0)]],
                          device Split* best [[buffer(1)]],
                          device const float2* scales [[buffer(2)]],
                          device const float2* bounds [[buffer(3)]],
                          constant SplitParams& p [[buffer(4)]],
                          uint node [[thread_position_in_grid]]) {
  if (node >= p.nodes) return;
  Split result = candidates[ulong(node) * p.cols];
  for (uint f = 1; f < p.cols; ++f) {
    Split other = candidates[ulong(node) * p.cols + f];
    if (other.gain > result.gain) result = other;
  }
  if (result.feature >= 0) {
    result.applied_parent_hessian = split_parent_cover(result, scales[p.group].y);
  }
  best[node] = result;
}

// One 32-thread threadgroup selects each node. Every lane scans its features
// in increasing order and keeps the earliest gain that no later one exceeds;
// the SIMD maximum and then the smallest matching feature reproduce the serial
// first-strictly-greater chain above (+0 and -0 compare equal in both). NaN
// gains are never chosen, and a NaN first candidate keeps feature zero, as no
// comparison against it succeeds. Lane zero then applies the unchanged split
// and parent-statistic arithmetic to the same candidate bytes. Deferred
// selection leaves the applied statistics to tree_driver_applied_statistics:
// only the host replay and asynchronous node emission read them.
template <bool Applied>
inline void select_split_group(device const Split* candidates, device Split* best,
                               device const float2* scales, device const float2* bounds,
                               constant SplitParams& p, uint node, uint lane) {
  if (node >= p.nodes) return;
  device const Split* row = candidates + ulong(node) * p.cols;
  float gain = -INFINITY;
  uint feature = 0xffffffffu;
  for (uint f = lane; f < p.cols; f += 32) {
    float other = row[f].gain;
    if (other > gain || (other == gain && f < feature)) { gain = other; feature = f; }
  }
  float maximum = simd_max(gain);
  uint chosen = simd_min(gain == maximum ? feature : 0xffffffffu);
  if (lane) return;
  // The serial scan also reads candidate zero when there are no features.
  if (chosen == 0xffffffffu || isnan(row[0].gain)) chosen = 0;
  Split result = row[chosen];
  if (Applied && result.feature >= 0) {
    result.applied_parent_hessian = split_parent_cover(result, scales[p.group].y);
  }
  best[node] = result;
}
#define SELECT_SPLIT_ARGUMENTS \
    device const Split* candidates [[buffer(0)]], device Split* best [[buffer(1)]], \
    device const float2* scales [[buffer(2)]], device const float2* bounds [[buffer(3)]], \
    constant SplitParams& p [[buffer(4)]], uint node [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_threadgroup]]
kernel void select_splits_simd(SELECT_SPLIT_ARGUMENTS) {
  select_split_group<true>(candidates, best, scales, bounds, p, node, lane);
}
kernel void select_splits_simd_deferred(SELECT_SPLIT_ARGUMENTS) {
  select_split_group<false>(candidates, best, scales, bounds, p, node, lane);
}
#undef SELECT_SPLIT_ARGUMENTS

kernel void select_splits_simd_deferred_compact(device const Split* candidates [[buffer(0)]],
                                                device Split* best [[buffer(1)]],
                                                device const float2* scales [[buffer(2)]],
                                                device const float2* bounds [[buffer(3)]],
                                                device const float* cand_gains [[buffer(4)]],
                                                constant SplitParams& p [[buffer(5)]],
                                                uint node [[threadgroup_position_in_grid]],
                                                uint lane [[thread_index_in_threadgroup]]) {
  if (node >= p.nodes) return;
  device const float* grow = cand_gains + ulong(node) * p.cols;
  float gain = -INFINITY;
  uint feature = 0xffffffffu;
  if ((p.cols & 3u) == 0u) {
    device const float4* grow4 = reinterpret_cast<device const float4*>(grow);
    uint cols4 = p.cols >> 2;
    for (uint f4 = lane; f4 < cols4; f4 += 32u) {
      float4 v = grow4[f4];
      uint bf = f4 << 2;
      if (v.x > gain || (v.x == gain && bf < feature)) { gain = v.x; feature = bf; }
      if (v.y > gain || (v.y == gain && bf + 1u < feature)) { gain = v.y; feature = bf + 1u; }
      if (v.z > gain || (v.z == gain && bf + 2u < feature)) { gain = v.z; feature = bf + 2u; }
      if (v.w > gain || (v.w == gain && bf + 3u < feature)) { gain = v.w; feature = bf + 3u; }
    }
  } else {
    for (uint f = lane; f < p.cols; f += 32u) {
      float other = grow[f];
      if (other > gain || (other == gain && f < feature)) { gain = other; feature = f; }
    }
  }
  float maximum = simd_max(gain);
  uint chosen = simd_min(gain == maximum ? feature : 0xffffffffu);
  if (lane) return;
  if (chosen == 0xffffffffu || isnan(grow[0])) chosen = 0;
  best[node] = candidates[ulong(node) * p.cols + chosen];
}

// Multi-warp per-node compact selector (128 or 256 threads/TG across all
// frontier nodes concurrently — eliminates the single-TG bottleneck when
// frontier * cols is large, e.g. sparse_200k_d6 / sparse_wide_d6 / wide_65k_d8).
kernel void select_splits_wide_deferred_compact(device const Split* candidates [[buffer(0)]],
                                                device Split* best [[buffer(1)]],
                                                device const float2* scales [[buffer(2)]],
                                                device const float2* bounds [[buffer(3)]],
                                                device const float* cand_gains [[buffer(4)]],
                                                constant SplitParams& p [[buffer(5)]],
                                                uint node [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]],
                                                uint threads [[threads_per_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]],
                                                uint warp [[simdgroup_index_in_threadgroup]],
                                                uint warps [[simdgroups_per_threadgroup]]) {
  if (node >= p.nodes) return;
  threadgroup float warp_gain[32];
  threadgroup uint warp_feat[32];
  device const float* grow = cand_gains + ulong(node) * p.cols;
  float gain = -INFINITY;
  uint feature = 0xffffffffu;
  if ((p.cols & 3u) == 0u) {
    device const float4* grow4 = reinterpret_cast<device const float4*>(grow);
    uint cols4 = p.cols >> 2;
    for (uint f4 = tid; f4 < cols4; f4 += threads) {
      float4 v = grow4[f4];
      uint bf = f4 << 2;
      if (v.x > gain || (v.x == gain && bf < feature)) { gain = v.x; feature = bf; }
      if (v.y > gain || (v.y == gain && bf + 1u < feature)) { gain = v.y; feature = bf + 1u; }
      if (v.z > gain || (v.z == gain && bf + 2u < feature)) { gain = v.z; feature = bf + 2u; }
      if (v.w > gain || (v.w == gain && bf + 3u < feature)) { gain = v.w; feature = bf + 3u; }
    }
  } else {
    for (uint f = tid; f < p.cols; f += threads) {
      float other = grow[f];
      if (other > gain || (other == gain && f < feature)) { gain = other; feature = f; }
    }
  }
  float wmax = simd_max(gain);
  uint wfeat = simd_min(gain == wmax ? feature : 0xffffffffu);
  if (lane == 0u) {
    warp_gain[warp] = wmax;
    warp_feat[warp] = wfeat;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp != 0u) return;
  float g = lane < warps ? warp_gain[lane] : -INFINITY;
  uint f = lane < warps ? warp_feat[lane] : 0xffffffffu;
  float maximum = simd_max(g);
  uint chosen = simd_min(g == maximum ? f : 0xffffffffu);
  if (lane) return;
  if (chosen == 0xffffffffu || isnan(grow[0])) chosen = 0;
  best[node] = candidates[ulong(node) * p.cols + chosen];
}

inline bool category_member(device const uint* categories, uint begin, uint count, float value) {
  if (fp32_less(value, 0) || value >= 16777216.0f) return false;
  uint category = uint(value), lo = 0, hi = count;
  while (lo < hi) {
    uint mid = lo + (hi - lo) / 2;
    if (categories[begin + mid] < category) lo = mid + 1; else hi = mid;
  }
  return lo < count && categories[begin + lo] == category;
}
inline bool split_left(float value, float threshold, uint default_left, uint split_type,
                       uint begin, uint count, device const uint* categories) {
  if (isnan(value)) return bool(default_left);
  return split_type ? !category_member(categories, begin, count, value) : fp32_less(value, threshold);
}

#include "vector_tree.metal.h"

// Segmented scans follow the GPU row-partitioner design in CUDA XGBoost. Each
// threadgroup scans one tile; a second kernel scans its node's tile counts.
kernel void plan_partitions(device const uint* counts [[buffer(0)]],
                            device const uint* offsets [[buffer(1)]],
                            device const int2* children [[buffer(2)]],
                            device PartitionTask* tasks [[buffer(3)]],
                            device PartitionSegment* segments [[buffer(4)]],
                            device atomic_uint* arguments [[buffer(5)]],
                            constant uint& parents [[buffer(6)]],
                            uint node [[thread_position_in_grid]]) {
  if (node >= parents || children[node].x < 0) return;
  uint count = counts[node], tiles = count / 256 + uint(count % 256 != 0);
  uint first = atomic_fetch_add_explicit(arguments, tiles, memory_order_relaxed);
  uint segment = uint(children[node].x) / 2;
  segments[segment] = PartitionSegment{offsets[node], offsets[node] + count, first, first + tiles,
                                      uint(children[node].x), uint(children[node].y)};
  for (uint tile = 0; tile < tiles; ++tile) {
    uint row = tile * 256;
    uint begin = offsets[node] + row, end = begin + min(256u, count - row);
    tasks[first + tile] = PartitionTask{begin, end, node, segment};
  }
}
// GPU-driver planners. Each parent still reserves one contiguous task range,
// so segments and tasks are the records plan_partitions writes. With Cursors,
// the planner also zeroes both children's counts: the two-ended partition
// accumulates them atomically as its left and right cursors.
#define PLAN_PARTITION_ARGUMENTS \
    device const uint* counts [[buffer(0)]], device const uint* offsets [[buffer(1)]], \
    device const int2* children [[buffer(2)]], device PartitionTask* tasks [[buffer(3)]], \
    device PartitionSegment* segments [[buffer(4)]], device atomic_uint* arguments [[buffer(5)]], \
    device uint* child_counts [[buffer(6)]], constant uint& parents [[buffer(7)]]
// One thread per parent, as in plan_partitions.
kernel void plan_partitions_cursors(PLAN_PARTITION_ARGUMENTS, uint node [[thread_position_in_grid]]) {
  if (node >= parents || children[node].x < 0) return;
  int2 child = children[node];
  uint count = counts[node], begin = offsets[node], tiles = count / 256 + uint(count % 256 != 0);
  uint first = atomic_fetch_add_explicit(arguments, tiles, memory_order_relaxed);
  uint segment = uint(child.x) / 2;
  segments[segment] = PartitionSegment{begin, begin + count, first, first + tiles, uint(child.x), uint(child.y)};
  child_counts[child.x] = 0;
  child_counts[child.y] = 0;
  for (uint tile = 0; tile < tiles; ++tile) {
    uint row = tile * 256;
    tasks[first + tile] = PartitionTask{begin + row, begin + row + min(256u, count - row), node, segment};
  }
}
// One threadgroup per parent writes its tiles in parallel. Serially, the
// depth-one root segment would write every 256-row tile from one thread.
//
// With Bins, it also finds the cut index k whose value equals the parent's
// numeric threshold. quantize stores bin = min(#{j : value >= cut_j}, n - 1)
// for sorted cuts, so value < cut_k exactly when that count is at most k, and
// for k < n - 1 exactly when bin <= k (fp32 comparisons are complementary for
// non-NaN values, with the same signed-zero and subnormal order). The last
// cut (clamped bin), a minimum threshold, unsorted cuts or a categorical
// split store all ones and keep the float comparison.
template <bool Cursors, bool Bins, uint TileRows = 256u>
inline void plan_partitions_group(device const uint* counts, device const uint* offsets,
                                  device const int2* children, device PartitionTask* tasks,
                                  device PartitionSegment* segments, device atomic_uint* arguments,
                                  device uint* child_counts, uint parents, uint node, uint tid,
                                  uint threads, threadgroup uint* reserved,
                                  device const Split* splits = nullptr, device const float* cuts = nullptr,
                                  device const uint* cut_counts = nullptr, uint stride = 0,
                                  device uint* bin_splits = nullptr,
                                  threadgroup atomic_uint* search = nullptr) {
  if (node >= parents || children[node].x < 0) return;
  int2 child = children[node];
  uint count = counts[node], begin = offsets[node], tiles = count / TileRows + uint(count % TileRows != 0);
  uint segment = uint(child.x) / 2;
  if (!tid) {
    uint first = atomic_fetch_add_explicit(arguments, tiles, memory_order_relaxed);
    reserved[0] = first;
    segments[segment] = PartitionSegment{begin, begin + count, first, first + tiles,
                                        uint(child.x), uint(child.y)};
    if (Cursors) { child_counts[child.x] = 0; child_counts[child.y] = 0; }
    if (Bins) {
      atomic_store_explicit(search, 0xffffffffu, memory_order_relaxed);
      atomic_store_explicit(search + 1, 0, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint first = reserved[0];
  for (uint tile = tid; tile < tiles; tile += threads) {
    uint row = tile * TileRows;
    tasks[first + tile] = PartitionTask{begin + row, begin + row + min(TileRows, count - row), node, segment};
  }
  if (!Bins) return;
  Split split = splits[node];
  bool numeric = split.feature >= 0 && !split.split_type;
  uint feature = numeric ? uint(split.feature) : 0, bins = numeric ? cut_counts[feature] : 0;
  auto column = cuts + ulong(feature) * stride;
  for (uint j = tid; j < bins; j += threads) {
    float cut = column[j];
    if (fp32_equal(cut, split.threshold)) atomic_fetch_min_explicit(search, j, memory_order_relaxed);
    if (j + 1 < bins && !fp32_less_equal(cut, column[j + 1]))
      atomic_store_explicit(search + 1, 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid) return;
  uint k = atomic_load_explicit(search, memory_order_relaxed);
  bool sorted = !atomic_load_explicit(search + 1, memory_order_relaxed);
  bin_splits[node] = numeric && sorted && k != 0xffffffffu && k + 1 < bins ? k : 0xffffffffu;
}
kernel void plan_partitions_parallel(PLAN_PARTITION_ARGUMENTS,
                                     uint node [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint threads [[threads_per_threadgroup]]) {
  threadgroup uint reserved[1];
  plan_partitions_group<false, false>(counts, offsets, children, tasks, segments, arguments, child_counts,
                                      parents, node, tid, threads, reserved);
}
kernel void plan_partitions_parallel_cursors(PLAN_PARTITION_ARGUMENTS,
                                             uint node [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint threads [[threads_per_threadgroup]]) {
  threadgroup uint reserved[1];
  plan_partitions_group<true, false>(counts, offsets, children, tasks, segments, arguments, child_counts,
                                     parents, node, tid, threads, reserved);
}
kernel void plan_partitions_parallel_bins(PLAN_PARTITION_ARGUMENTS,
                                          device const Split* splits [[buffer(8)]],
                                          device const float* cuts [[buffer(9)]],
                                          device const uint* cut_counts [[buffer(10)]],
                                          device uint* bin_splits [[buffer(11)]],
                                          constant SplitParams& p [[buffer(12)]],
                                          uint node [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint threads [[threads_per_threadgroup]]) {
  threadgroup uint reserved[1];
  threadgroup atomic_uint search[2];
  plan_partitions_group<true, true, 256u>(counts, offsets, children, tasks, segments, arguments, child_counts,
                                          parents, node, tid, threads, reserved, splits, cuts, cut_counts,
                                          p.bins, bin_splits, search);
}
kernel void plan_partitions_parallel_bins_512(PLAN_PARTITION_ARGUMENTS,
                                              device const Split* splits [[buffer(8)]],
                                              device const float* cuts [[buffer(9)]],
                                              device const uint* cut_counts [[buffer(10)]],
                                              device uint* bin_splits [[buffer(11)]],
                                              constant SplitParams& p [[buffer(12)]],
                                              uint node [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]],
                                              uint threads [[threads_per_threadgroup]]) {
  threadgroup uint reserved[1];
  threadgroup atomic_uint search[2];
  plan_partitions_group<true, true, 512u>(counts, offsets, children, tasks, segments, arguments, child_counts,
                                          parents, node, tid, threads, reserved, splits, cuts, cut_counts,
                                          p.bins, bin_splits, search);
}
#undef PLAN_PARTITION_ARGUMENTS

// Single-pass partition for the GPU driver. Each 256-row tile reserves one
// run at the front (left rows) and one at the back (right rows) of its parent
// segment with a relaxed atomic per side, then writes each run in ascending
// row-position order. The final cursors are the children's row counts, from
// which partition_atomic_offsets derives their offsets. Only row order inside
// a child depends on tile arrival; its row set is the stable partition's.
// Every consumer is order independent: histograms add exact modulo-2^64
// integers, planners use counts, and the next partition is set based.
template <bool Plan, uint Rows, typename GradT = uint, bool HasGrad = false, uint TileRows = 256u>
inline uint partition_scatter(PartitionTask task, PartitionSegment segment,
                              thread const uint* row, thread const uint* votes,
                              device atomic_uint* cursors, device uint* output,
                              uint tid, threadgroup uint* sums, threadgroup uint* bases,
                              device const uint* codes = nullptr, device uint* ordered = nullptr,
                              thread const GradT* grad_vals = nullptr, device GradT* grad_out = nullptr) {
  constexpr uint kWarps = (TileRows / 32u) / Rows;
  uint lane = tid & 31u, warp = tid >> 5;
  uint first = warp * (Rows * 32) + lane, count = task.end - task.begin;
  uint total = 0, prefix = 0;
  #pragma unroll
  for (uint k = 0; k < Rows; ++k) total += popcount(votes[k]);
  if (!lane) sums[warp] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  total = 0;
  #pragma unroll
  for (uint i = 0; i < kWarps; ++i) {
    if (i < warp) prefix += sums[i];
    total += sums[i];
  }
  uint final_left = 0xffffffffu;
  if (tid == 0) {
    uint right = count - total;
    uint left, rbase;
    if (Plan) {
      // The last tile knows the exact child counts and can emit the
      // histogram plan without observing other workgroups' row stores.
      uint add = kPartitionTileStep + total;
      uint prior = atomic_fetch_add_explicit(cursors + segment.left, add, memory_order_relaxed);
      left = prior & (kPartitionTileStep - 1u);
      if ((prior + add) / kPartitionTileStep == segment.task_end - segment.task_begin) {
        final_left = left + total;
        atomic_store_explicit(cursors + segment.left, final_left, memory_order_relaxed);
      }
    } else {
      left = total ? atomic_fetch_add_explicit(cursors + segment.left, total, memory_order_relaxed) : 0;
    }
    rbase = right ? atomic_fetch_add_explicit(cursors + segment.right, right, memory_order_relaxed) : 0;
    bases[0] = segment.begin + left;
    bases[1] = segment.end - rbase - right;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (uint k = 0; k < Rows; ++k) {
    uint pos = first + k * 32;
    if (pos < count) {
      uint rank = prefix + popcount(votes[k] & ((1u << lane) - 1u));
      uint dst = (votes[k] & (1u << lane)) ? bases[0] + rank : bases[1] + (pos - rank);
      output[dst] = row[k];
      if (HasGrad) grad_out[dst] = grad_vals[k];
      if (ordered) ordered[dst] = codes[row[k]];
    }
    prefix += popcount(votes[k]);
  }
  return final_left;
}

// With Bins, a parent whose planner found an equal cut compares the
// feature-major bin (or 1B packed_bins when Packed is true)
// of the same data instead of gathering row-major floats.
template <bool Bins, bool Plan = false, uint Rows = 1, typename GradT = uint,
          bool HasGrad = false, uint TileRows = 256u, bool Packed = false>
inline uint partition_two_ended_tile(device const float* data, device const uint* rows,
                                     device const Split* splits, device const PartitionTask* tasks,
                                     device const PartitionSegment* segments, device atomic_uint* cursors,
                                     device uint* output, device const uint* categories,
                                     PartitionParams p, uint block, uint tid,
                                     threadgroup uint* sums, threadgroup uint* bases,
                                     threadgroup uint* cat_mask, threadgroup uint* cat_fast,
                                     thread uint& segment_id,
                                     device const ushort* bins = nullptr,
                                     device const uint* bin_splits = nullptr,
                                     device const uint* codes = nullptr, device uint* ordered = nullptr,
                                     device const GradT* grad_in = nullptr, device GradT* grad_out = nullptr) {
  PartitionTask task;
  if (Bins && (p.padding & kPartitionImplicitTiles)) {
    // Locate the owning range in the sorted segment ends without per-tile
    // task records. Coalesced 32-lane SIMD scan with warp-uniform early exit:
    // 1 iteration for <=32 parents, ~1.5 iterations avg for 64 parents (d=7).
    uint lane = tid & 31u;
    uint parents = p.nodes >> 1;
    uint id = 0u;
    for (uint base = 0u; base < parents; base += 32u) {
      uint idx = base + lane;
      uint end = idx < parents ? segments[idx].task_end : 0xffffffffu;
      uint step = simd_sum(uint(end <= block));
      id += step;
      if (step < 32u) break;
    }
    PartitionSegment segment = segments[id];
    uint begin = segment.begin + (block - segment.task_begin) * TileRows;
    task = PartitionTask{begin, begin + min(TileRows, segment.end - begin), id, id};
  } else {
    task = tasks[block];
  }
  // Each SIMD group handles one contiguous stripe of the tile with
  // one ballot per 32 rows. Keep task boundaries and within-tile order.
  uint lane = tid & 31u, warp = tid >> 5;
  segment_id = task.segment;
  PartitionSegment segment = segments[task.segment];
  Split split = splits[task.node];
  uint bin_split = Bins ? bin_splits[task.node] : 0xffffffffu;
  if (split.split_type) {
    if (tid < 8u) cat_mask[tid] = 0u;
    if (tid == 0u) cat_fast[0] = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool ok = true;
    for (uint i = tid; i < split.category_count; i += (TileRows / Rows)) {
      uint c = categories[split.category_begin + i];
      if (c < 256u) {
        atomic_fetch_or_explicit(reinterpret_cast<threadgroup atomic_uint*>(cat_mask + (c >> 5)),
                                 1u << (c & 31u), memory_order_relaxed);
      } else {
        ok = false;
      }
    }
    if (!ok) atomic_store_explicit(reinterpret_cast<threadgroup atomic_uint*>(cat_fast), 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  bool use_packed_mask = Packed && ((p.padding & kPartitionPackedMask) != 0u);
  uint packed_chunk = Packed ? max(p.padding >> 16, 1u) : 1u;
  uint feat_u = uint(split.feature);
  uint wg = Packed ? (feat_u >> 2) : 0u;
  uint byte_shift = Packed ? ((feat_u & 3u) * 8u) : 0u;
  uint mask_bit = Packed ? (4u * (wg % packed_chunk) + (feat_u & 3u)) : 0u;
  device const uint* packed_words = Packed
      ? (reinterpret_cast<device const uint*>(bins) + ulong(wg / packed_chunk) * p.rows * packed_chunk + (wg % packed_chunk))
      : nullptr;
  device const ushort* packed_miss = (Packed && use_packed_mask)
      ? (bins + packed_missing_plane(p.rows, p.cols, packed_chunk) + ulong(wg / packed_chunk) * p.rows)
      : nullptr;
  bool seq_grad = HasGrad && ((p.padding & kPartitionOrderedGradIn) != 0u);
  uint row[Rows], votes[Rows];
  GradT grad_vals[Rows];
  uint first = warp * (Rows * 32) + lane, count = task.end - task.begin;
  #pragma unroll
  for (uint k = 0; k < Rows; ++k) {
    uint pos = first + k * 32;
    bool left = false;
    if (pos < count) {
      uint index = task.begin + pos;
      row[k] = p.padding & kPartitionIdentityRows ? index : rows[index];
      if (HasGrad) grad_vals[k] = grad_in[seq_grad ? index : row[k]];
      if (Bins && bin_split != 0xffffffffu) {
        if (Packed) {
          bool is_miss = use_packed_mask && (((packed_miss[row[k]] >> mask_bit) & 1u) != 0u);
          uint bin = (packed_words[ulong(row[k]) * packed_chunk] >> byte_shift) & 255u;
          left = is_miss ? bool(split.default_left) : (bin <= bin_split);
        } else {
          uint bin = load_bin(bins, ulong(feat_u) * p.rows + row[k], 0);
          left = bin == 0xffffffffu ? bool(split.default_left) : bin <= bin_split;
        }
      } else {
        float v = data[ulong(row[k]) * p.cols + feat_u];
        if (split.split_type && cat_fast[0]) {
          if (isnan(v)) left = bool(split.default_left);
          else if (!fp32_less(v, 0.0f) && v < 256.0f) {
            uint c = uint(v);
            left = ((cat_mask[c >> 5] >> (c & 31u)) & 1u) == 0u;
          } else {
            left = true;
          }
        } else {
          left = split_left(v, split.threshold, split.default_left, split.split_type,
                            split.category_begin, split.category_count, categories);
        }
      }
    }
    votes[k] = uint(simd_vote::vote_t(simd_ballot(left)));
  }
  return partition_scatter<Plan, Rows, GradT, HasGrad, TileRows>(
      task, segment, row, votes, cursors, output, tid, sums, bases, codes, ordered, grad_vals, grad_out);
}
#define PARTITION_TWO_ENDED_ARGUMENTS \
    device const float* data [[buffer(0)]], device const uint* rows [[buffer(1)]], \
    device const Split* splits [[buffer(2)]], device const PartitionTask* tasks [[buffer(3)]], \
    device const PartitionSegment* segments [[buffer(4)]], device atomic_uint* cursors [[buffer(5)]], \
    device uint* output [[buffer(6)]], device const uint* categories [[buffer(7)]], \
    constant PartitionParams& p [[buffer(8)]]
kernel void partition_two_ended(PARTITION_TWO_ENDED_ARGUMENTS,
                                uint block [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint sums[8], bases[2], cat_mask[8], cat_fast[1];
  uint id;
  partition_two_ended_tile<false>(data, rows, splits, tasks, segments, cursors, output, categories,
                                  p, block, tid, sums, bases, cat_mask, cat_fast, id);
}
kernel void partition_two_ended_bins(PARTITION_TWO_ENDED_ARGUMENTS,
                                     device const ushort* bins [[buffer(9)]],
                                     device const uint* bin_splits [[buffer(10)]],
                                     uint block [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint sums[8], bases[2], cat_mask[8], cat_fast[1];
  uint id;
  partition_two_ended_tile<true>(data, rows, splits, tasks, segments, cursors, output, categories,
                                 p, block, tid, sums, bases, cat_mask, cat_fast, id, bins, bin_splits);
}
kernel void partition_bins_codes(PARTITION_TWO_ENDED_ARGUMENTS,
                                     device const ushort* bins [[buffer(9)]],
                                     device const uint* bin_splits [[buffer(10)]],
                                     device const uint* codes [[buffer(11)]],
                                     device uint* ordered [[buffer(12)]],
                                     uint block [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint sums[8], bases[2], cat_mask[8], cat_fast[1];
  uint id;
  partition_two_ended_tile<true>(data, rows, splits, tasks, segments, cursors, output, categories,
                                 p, block, tid, sums, bases, cat_mask, cat_fast, id, bins, bin_splits, codes, ordered);
}
#define PARTITION_PLAN_BINS(name, n, tr, pk) \
kernel void name(PARTITION_TWO_ENDED_ARGUMENTS, \
                                    device const ushort* bins [[buffer(9)]], \
                                    device const uint* bin_splits [[buffer(10)]], \
                                    device uint* offsets [[buffer(11)]], \
                                    device const uint* parents [[buffer(12)]], \
                                    device HistTask* histogram_tasks [[buffer(13)]], \
                                    device HistSubtract* subtraction [[buffer(14)]], \
                                    device atomic_uint* arguments [[buffer(15)]], \
                                    device uint* fill_nodes [[buffer(16)]], \
                                    device atomic_uint* fill_args [[buffer(17)]], \
                                    constant HistogramPlanParams& hp [[buffer(18)]], \
                                    uint block [[threadgroup_position_in_grid]], \
                                    uint tid [[thread_index_in_threadgroup]]) { \
  threadgroup uint sums[8], bases[2], cat_mask[8], cat_fast[1]; \
  uint id; \
  uint left = partition_two_ended_tile<true, true, n, uint, false, tr, pk>(data, rows, splits, tasks, segments, cursors, output, \
                                                    categories, p, block, tid, sums, bases, cat_mask, cat_fast, id, bins, bin_splits); \
  if (left != 0xffffffffu) { \
    plan_child_histograms(segments[id], id, left, offsets, parents, histogram_tasks, subtraction, \
                          arguments, fill_nodes, fill_args, hp); \
  } \
}
PARTITION_PLAN_BINS(partition_and_plan_bins, 1, 256u, false)
PARTITION_PLAN_BINS(partition_and_plan_bins_4, 4, 256u, false)
PARTITION_PLAN_BINS(partition_and_plan_bins_4_512, 4, 512u, false)
PARTITION_PLAN_BINS(partition_and_plan_bins_4_packed, 4, 256u, true)
PARTITION_PLAN_BINS(partition_and_plan_bins_4_512_packed, 4, 512u, true)
#undef PARTITION_PLAN_BINS

// GPU-dynamic dual-grid (16B vs 8B u64) partition+plan helper reading ctrl->level_u64.
#define PARTITION_PLAN_BINS_CTRL(name, n, GradT, has_grad, tr, pk) \
kernel void name(device const float* data [[buffer(0)]], \
                 device const uint* rows [[buffer(1)]], \
                 device const Split* splits [[buffer(2)]], \
                 device const PartitionTask* tasks [[buffer(3)]], \
                 device const PartitionSegment* segments [[buffer(4)]], \
                 device atomic_uint* cursors [[buffer(5)]], \
                 device uint* output [[buffer(6)]], \
                 device const uint* categories [[buffer(7)]], \
                 device TreeDriverControlBlock* ctrl [[buffer(8)]], \
                 device const ushort* bins [[buffer(9)]], \
                 device const uint* bin_splits [[buffer(10)]], \
                 device uint* offsets [[buffer(11)]], \
                 device const uint* parents [[buffer(12)]], \
                 device HistTask* histogram_tasks [[buffer(13)]], \
                 device HistSubtract* subtraction [[buffer(14)]], \
                 device uint* fill_nodes [[buffer(15)]], \
                 device const GradT* grad_in [[buffer(16)]], \
                 device GradT* grad_out [[buffer(17)]], \
                 uint block [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]]) { \
  threadgroup uint sums[8], bases[2], cat_mask[8], cat_fast[1]; \
  PartitionParams pp = ctrl->partition; \
  uint id; \
  uint left = partition_two_ended_tile<true, true, n, GradT, has_grad, tr, pk>( \
      data, rows, splits, tasks, segments, cursors, output, \
      categories, pp, block, tid, sums, bases, cat_mask, cat_fast, id, \
      bins, bin_splits, nullptr, nullptr, grad_in, grad_out); \
  if (left != 0xffffffffu) { \
    bool u64 = ctrl->level_u64 != 0u; \
    auto h_args = reinterpret_cast<device atomic_uint*>(u64 ? &ctrl->hist_u64_grid.x : &ctrl->hist_16b_grid.x); \
    auto f_args = reinterpret_cast<device atomic_uint*>(u64 ? &ctrl->fill_u64_grid.x : &ctrl->fill_16b_grid.x); \
    plan_child_histograms(segments[id], id, left, offsets, parents, histogram_tasks, subtraction, \
                          h_args, fill_nodes, f_args, ctrl->histogram); \
  } \
}
PARTITION_PLAN_BINS_CTRL(partition_and_plan_bins_ctrl, 1, uint, false, 256u, false)
PARTITION_PLAN_BINS_CTRL(partition_and_plan_bins_4_ctrl, 4, uint, false, 256u, false)
PARTITION_PLAN_BINS_CTRL(partition_and_plan_bins_4_512_ctrl, 4, uint, false, 512u, false)
PARTITION_PLAN_BINS_CTRL(partition_and_plan_bins_ord_f32_ctrl, 1, float, true, 256u, false)
PARTITION_PLAN_BINS_CTRL(partition_and_plan_bins_4_ord_f32_ctrl, 4, float, true, 256u, false)
PARTITION_PLAN_BINS_CTRL(partition_and_plan_bins_4_512_ord_f32_ctrl, 4, float, true, 512u, false)
#undef PARTITION_PLAN_BINS_CTRL

#define PARTITION_PLAN_BINS_ORD(name, n, GradT, tr, pk) \
kernel void name(PARTITION_TWO_ENDED_ARGUMENTS, \
                                    device const ushort* bins [[buffer(9)]], \
                                    device const uint* bin_splits [[buffer(10)]], \
                                    device uint* offsets [[buffer(11)]], \
                                    device const uint* parents [[buffer(12)]], \
                                    device HistTask* histogram_tasks [[buffer(13)]], \
                                    device HistSubtract* subtraction [[buffer(14)]], \
                                    device atomic_uint* arguments [[buffer(15)]], \
                                    device uint* fill_nodes [[buffer(16)]], \
                                    device atomic_uint* fill_args [[buffer(17)]], \
                                    constant HistogramPlanParams& hp [[buffer(18)]], \
                                    device const GradT* grad_in [[buffer(19)]], \
                                    device GradT* grad_out [[buffer(20)]], \
                                    uint block [[threadgroup_position_in_grid]], \
                                    uint tid [[thread_index_in_threadgroup]]) { \
  threadgroup uint sums[8], bases[2], cat_mask[8], cat_fast[1]; \
  uint id; \
  uint left = partition_two_ended_tile<true, true, n, GradT, true, tr, pk>( \
      data, rows, splits, tasks, segments, cursors, output, \
      categories, p, block, tid, sums, bases, cat_mask, cat_fast, id, \
      bins, bin_splits, nullptr, nullptr, grad_in, grad_out); \
  if (left != 0xffffffffu) { \
    plan_child_histograms(segments[id], id, left, offsets, parents, histogram_tasks, subtraction, \
                          arguments, fill_nodes, fill_args, hp); \
  } \
}
PARTITION_PLAN_BINS_ORD(partition_and_plan_bins_ord_f32, 1, float, 256u, false)
PARTITION_PLAN_BINS_ORD(partition_and_plan_bins_4_ord_f32, 4, float, 256u, false)
PARTITION_PLAN_BINS_ORD(partition_and_plan_bins_4_512_ord_f32, 4, float, 512u, false)
PARTITION_PLAN_BINS_ORD(partition_and_plan_bins_ord_f32x2, 1, float2, 256u, false)
PARTITION_PLAN_BINS_ORD(partition_and_plan_bins_4_ord_f32x2, 4, float2, 256u, false)
PARTITION_PLAN_BINS_ORD(partition_and_plan_bins_4_512_ord_f32x2, 4, float2, 512u, false)
#undef PARTITION_PLAN_BINS_ORD

#define PARTITION_PLAN_BINS_FUSED(name, n, tr, pk) \
kernel void name(device const float* data [[buffer(0)]], \
                 device const uint* rows [[buffer(1)]], \
                 device const Split* splits [[buffer(2)]], \
                 device const PartitionTask* tasks [[buffer(3)]], \
                 device const PartitionSegment* segments [[buffer(4)]], \
                 device atomic_uint* cursors [[buffer(5)]], \
                 device uint* output [[buffer(6)]], \
                 device const uint* categories [[buffer(7)]], \
                 device TreeDriverControlBlock* ctrl [[buffer(8)]], \
                 device const ushort* bins [[buffer(9)]], \
                 device const uint* bin_splits [[buffer(10)]], \
                 device uint* offsets [[buffer(11)]], \
                 device const uint* parents [[buffer(12)]], \
                 device HistTask* histogram_tasks [[buffer(13)]], \
                 device HistSubtract* subtraction [[buffer(14)]], \
                 device uint* fill_nodes [[buffer(15)]], \
                 device FusedHistTask* fused_tasks [[buffer(16)]], \
                 device uint* eval_nodes [[buffer(17)]], \
                 device uint* fused_state [[buffer(18)]], \
                 device uint2* node_sync [[buffer(19)]], \
                 device uchar* node_fused [[buffer(20)]], \
                 device uchar* node_nz_valid [[buffer(21)]], \
                 device const long2* sums [[buffer(22)]], \
                 device const float2* scales [[buffer(23)]], \
                 constant SplitParams& sp [[buffer(24)]], \
                 constant uint& fused_max_rows [[buffer(25)]], \
                 uint block [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]]) { \
  threadgroup uint sums_tg[8], bases[2], cat_mask[8], cat_fast[1]; \
  if (block == 0u && tid == 0u) { \
    fused_state[0] = 0u; fused_state[1] = 0u; \
    fused_state[2] = 0u; fused_state[3] = 1u; fused_state[4] = 1u; \
    fused_state[5] = 0u; fused_state[6] = 1u; fused_state[7] = 1u; \
  } \
  PartitionParams pp = ctrl->partition; \
  uint id; \
  uint left = partition_two_ended_tile<true, true, n, uint, false, tr, pk>(data, rows, splits, tasks, segments, cursors, output, \
                                                    categories, pp, block, tid, sums_tg, bases, cat_mask, cat_fast, \
                                                    id, bins, bin_splits); \
  if (left != 0xffffffffu) { \
    auto fused_grid = reinterpret_cast<device atomic_uint*>( \
        (fused_max_rows & kFusedPlanDynU64) \
            ? (ctrl->parent_u64 ? &ctrl->hist_u64_grid.x : &ctrl->hist_16b_grid.x) \
            : &ctrl->plan_histogram_args.x); \
    plan_child_histograms_fused(segments[id], id, left, offsets, parents, histogram_tasks, subtraction, \
                                reinterpret_cast<device atomic_uint*>(&ctrl->histogram_args.x), \
                                fill_nodes, \
                                reinterpret_cast<device atomic_uint*>(&ctrl->subtract_args.x), \
                                fused_tasks, fused_grid, \
                                eval_nodes, \
                                reinterpret_cast<device atomic_uint*>(&ctrl->evaluate_args.x), \
                                node_sync, node_fused, node_nz_valid, \
                                ctrl->histogram, sums, scales, sp, fused_max_rows); \
  } \
}
PARTITION_PLAN_BINS_FUSED(partition_and_plan_bins_fused, 1, 256u, false)
PARTITION_PLAN_BINS_FUSED(partition_and_plan_bins_fused_4, 4, 256u, false)
PARTITION_PLAN_BINS_FUSED(partition_and_plan_bins_fused_4_512, 4, 512u, false)
PARTITION_PLAN_BINS_FUSED(partition_and_plan_bins_fused_4_packed, 4, 256u, true)
PARTITION_PLAN_BINS_FUSED(partition_and_plan_bins_fused_4_512_packed, 4, 512u, true)
#undef PARTITION_PLAN_BINS_FUSED

#define PARTITION_PLAN_BINS_FUSED_ORD(name, n, GradT, tr, pk) \
kernel void name(device const float* data [[buffer(0)]], \
                 device const uint* rows [[buffer(1)]], \
                 device const Split* splits [[buffer(2)]], \
                 device const PartitionTask* tasks [[buffer(3)]], \
                 device const PartitionSegment* segments [[buffer(4)]], \
                 device atomic_uint* cursors [[buffer(5)]], \
                 device uint* output [[buffer(6)]], \
                 device const uint* categories [[buffer(7)]], \
                 device TreeDriverControlBlock* ctrl [[buffer(8)]], \
                 device const ushort* bins [[buffer(9)]], \
                 device const uint* bin_splits [[buffer(10)]], \
                 device uint* offsets [[buffer(11)]], \
                 device const uint* parents [[buffer(12)]], \
                 device HistTask* histogram_tasks [[buffer(13)]], \
                 device HistSubtract* subtraction [[buffer(14)]], \
                 device uint* fill_nodes [[buffer(15)]], \
                 device FusedHistTask* fused_tasks [[buffer(16)]], \
                 device uint* eval_nodes [[buffer(17)]], \
                 device uint* fused_state [[buffer(18)]], \
                 device uint2* node_sync [[buffer(19)]], \
                 device uchar* node_fused [[buffer(20)]], \
                 device uchar* node_nz_valid [[buffer(21)]], \
                 device const long2* sums [[buffer(22)]], \
                 device const float2* scales [[buffer(23)]], \
                 constant SplitParams& sp [[buffer(24)]], \
                 device const GradT* grad_in [[buffer(25)]], \
                 device GradT* grad_out [[buffer(26)]], \
                 constant uint& fused_max_rows [[buffer(27)]], \
                 uint block [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]]) { \
  threadgroup uint sums_tg[8], bases[2], cat_mask[8], cat_fast[1]; \
  if (block == 0u && tid == 0u) { \
    fused_state[0] = 0u; fused_state[1] = 0u; \
    fused_state[2] = 0u; fused_state[3] = 1u; fused_state[4] = 1u; \
    fused_state[5] = 0u; fused_state[6] = 1u; fused_state[7] = 1u; \
  } \
  PartitionParams pp = ctrl->partition; \
  uint id; \
  uint left = partition_two_ended_tile<true, true, n, GradT, true, tr, pk>( \
      data, rows, splits, tasks, segments, cursors, output, \
      categories, pp, block, tid, sums_tg, bases, cat_mask, cat_fast, \
      id, bins, bin_splits, nullptr, nullptr, grad_in, grad_out); \
  if (left != 0xffffffffu) { \
    auto fused_grid = reinterpret_cast<device atomic_uint*>( \
        (fused_max_rows & kFusedPlanDynU64) \
            ? (ctrl->parent_u64 ? &ctrl->hist_u64_grid.x : &ctrl->hist_16b_grid.x) \
            : &ctrl->plan_histogram_args.x); \
    plan_child_histograms_fused(segments[id], id, left, offsets, parents, histogram_tasks, subtraction, \
                                reinterpret_cast<device atomic_uint*>(&ctrl->histogram_args.x), \
                                fill_nodes, \
                                reinterpret_cast<device atomic_uint*>(&ctrl->subtract_args.x), \
                                fused_tasks, fused_grid, \
                                eval_nodes, \
                                reinterpret_cast<device atomic_uint*>(&ctrl->evaluate_args.x), \
                                node_sync, node_fused, node_nz_valid, \
                                ctrl->histogram, sums, scales, sp, fused_max_rows); \
  } \
}
PARTITION_PLAN_BINS_FUSED_ORD(partition_and_plan_bins_fused_ord_f32, 1, float, 256u, false)
PARTITION_PLAN_BINS_FUSED_ORD(partition_and_plan_bins_fused_4_ord_f32, 4, float, 256u, false)
PARTITION_PLAN_BINS_FUSED_ORD(partition_and_plan_bins_fused_4_512_ord_f32, 4, float, 512u, false)
PARTITION_PLAN_BINS_FUSED_ORD(partition_and_plan_bins_fused_ord_f32x2, 1, float2, 256u, false)
PARTITION_PLAN_BINS_FUSED_ORD(partition_and_plan_bins_fused_4_ord_f32x2, 4, float2, 256u, false)
PARTITION_PLAN_BINS_FUSED_ORD(partition_and_plan_bins_fused_4_512_ord_f32x2, 4, float2, 512u, false)
#undef PARTITION_PLAN_BINS_FUSED_ORD
#undef PARTITION_TWO_ENDED_ARGUMENTS

kernel void partition_segment_flags(device const float* data [[buffer(0)]],
                                    device const uint* rows [[buffer(1)]],
                                    device const Split* splits [[buffer(2)]],
                                    device const PartitionTask* tasks [[buffer(3)]],
                                    device uint* ranks [[buffer(4)]],
                                    device uint* counts [[buffer(5)]],
                                    device const uint* categories [[buffer(6)]],
                                    constant PartitionParams& p [[buffer(7)]],
                                    uint block [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint sums[8];
  PartitionTask task = tasks[block];
  uint index = task.begin + tid;
  bool left = false;
  if (index < task.end) {
    Split split = splits[task.node];
    float value = data[ulong(rows[index]) * p.cols + uint(split.feature)];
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
kernel void partition_segment_scan(device const PartitionSegment* segments [[buffer(0)]],
                                   device uint* block_counts [[buffer(1)]],
                                   device uint* counts [[buffer(2)]],
                                   device uint* offsets [[buffer(3)]],
                                   constant PartitionParams& p [[buffer(4)]],
                                   uint id [[thread_position_in_grid]]) {
  if (id >= p.nodes / 2) return;
  PartitionSegment segment = segments[id];
  uint sum = 0;
  for (uint block = segment.task_begin; block < segment.task_end; ++block) {
    uint count = block_counts[block];
    block_counts[block] = sum;
    sum += count;
  }
  counts[segment.left] = sum; counts[segment.right] = segment.end - segment.begin - sum;
  offsets[segment.left] = segment.begin; offsets[segment.right] = segment.begin + sum;
}
kernel void partition_segment_scatter(device const uint* rows [[buffer(0)]],
                                      device const PartitionTask* tasks [[buffer(1)]],
                                      device const PartitionSegment* segments [[buffer(2)]],
                                      device const uint* ranks [[buffer(3)]],
                                      device const uint* block_counts [[buffer(4)]],
                                      device const uint* offsets [[buffer(5)]],
                                      device uint* output [[buffer(6)]],
                                      constant PartitionParams& p [[buffer(7)]],
                                      uint block [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  PartitionTask task = tasks[block];
  uint index = task.begin + tid;
  if (index >= task.end) return;
  PartitionSegment segment = segments[task.segment];
  uint packed = ranks[index];
  uint rank = (packed & 0x7fffffffu) + block_counts[block];
  uint address = (packed >> 31) ? offsets[segment.left] + rank
                               : offsets[segment.right] + index - segment.begin - rank;
  output[address] = rows[index];
}
// Atomics use the same persistent node segments as the stable scan path.
// Each task belongs to one parent, so a SIMD group has at most two child keys.
kernel void partition_atomic_count(device const float* data [[buffer(0)]],
                                   device const uint* rows [[buffer(1)]],
                                   device const Split* splits [[buffer(2)]],
                                   device const PartitionTask* tasks [[buffer(3)]],
                                   device uint* ranks [[buffer(4)]],
                                   device atomic_uint* counts [[buffer(5)]],
                                   device const uint* categories [[buffer(6)]],
                                   constant PartitionParams& p [[buffer(7)]],
                                   uint block [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  PartitionTask task = tasks[block];
  uint index = task.begin + tid;
  bool valid = index < task.end, left = false;
  if (valid) {
    Split split = splits[task.node];
    float value = data[ulong(rows[index]) * p.cols + uint(split.feature)];
    left = split_left(value, split.threshold, split.default_left, split.split_type,
                      split.category_begin, split.category_count, categories);
    ranks[index] = uint(left);
  }
  if (p.padding) {
    uint sum = simd_sum(uint(valid && left));
    if (simd_is_first() && sum) atomic_fetch_add_explicit(counts + 2 * task.segment, sum, memory_order_relaxed);
  } else if (valid && left) atomic_fetch_add_explicit(counts + 2 * task.segment, 1, memory_order_relaxed);
}
kernel void partition_atomic_offsets(device const PartitionSegment* segments [[buffer(0)]],
                                     device uint* counts [[buffer(1)]],
                                     device uint* offsets [[buffer(2)]],
                                     constant PartitionParams& p [[buffer(3)]],
                                     uint id [[thread_position_in_grid]]) {
  if (id >= p.nodes / 2) return;
  PartitionSegment segment = segments[id];
  uint left = counts[segment.left];
  counts[segment.right] = segment.end - segment.begin - left;
  offsets[segment.left] = segment.begin;
  offsets[segment.right] = segment.begin + left;
}
kernel void partition_atomic_scatter(device const uint* rows [[buffer(0)]],
                                     device const PartitionTask* tasks [[buffer(1)]],
                                     device const uint* ranks [[buffer(2)]],
                                     device const uint* offsets [[buffer(3)]],
                                     device atomic_uint* cursors [[buffer(4)]],
                                     device uint* output [[buffer(5)]],
                                     constant PartitionParams& p [[buffer(6)]],
                                     uint block [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
  PartitionTask task = tasks[block];
  uint index = task.begin + tid;
  bool valid = index < task.end;
  bool left = valid && ranks[index] != 0;
  if (p.padding) {
    for (uint side = 0; side < 2; ++side) {
      bool match = valid && uint(!left) == side;
      uint count = simd_sum(uint(match)), rank = simd_prefix_exclusive_sum(uint(match));
      uint child = 2 * task.segment + side, begin = 0;
      if (simd_is_first() && count) begin = atomic_fetch_add_explicit(cursors + child, count, memory_order_relaxed);
      begin = simd_broadcast_first(begin);
      if (match) output[offsets[child] + begin + rank] = rows[index];
    }
  } else if (valid) {
    uint child = 2 * task.segment + uint(!left);
    uint begin = atomic_fetch_add_explicit(cursors + child, 1, memory_order_relaxed);
    output[offsets[child] + begin] = rows[index];
  }
}
kernel void partition_segment_copy(device const uint* source [[buffer(0)]],
                                   device const PartitionTask* tasks [[buffer(1)]],
                                   device uint* destination [[buffer(2)]],
                                   constant PartitionParams& p [[buffer(3)]],
                                   uint block [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  PartitionTask task = tasks[block];
  uint index = task.begin + tid;
  if (index < task.end) destination[index] = source[index];
}

#include "tree_emit.metal.h"
#include "tree_driver.metal.h"
#include "tree_driver_fused.metal.h"
#include "tree_driver_parallel.metal.h"
#include "tree_sample_columns.metal.h"

struct DenseRow {
  device const float* values;
  float get(uint feature) const { return values[feature]; }
};
struct CachedRow {
  threadgroup const float* values;
  uint stride;
  float get(uint feature) const { return values[feature * stride]; }
};
template<class Row>
inline uint leaf_index(Row row, device const Node* nodes, uint begin,
                       device const uint* categories, device const float* category_bounds = nullptr) {
  uint node = 0;
  while (nodes[begin + node].left >= 0) {
    Node n = nodes[begin + node];
    float value = row.get(uint(n.feature));
    bool numeric_category = n.split_type && category_bounds != nullptr;
    bool left = split_left(value, numeric_category ? category_bounds[n.feature] : n.threshold,
                           n.default_left, numeric_category ? 0 : n.split_type,
                           n.category_begin, n.category_count, categories);
    node = uint(left ? n.left : n.right);
  }
  return node;
}
template<class Row>
inline uint leaf_index_tg(Row row, threadgroup const Node* nodes,
                          device const uint* categories, device const float* category_bounds = nullptr) {
  uint node = 0;
  while (nodes[node].left >= 0) {
    Node n = nodes[node];
    float value = row.get(uint(n.feature));
    bool numeric_category = n.split_type && category_bounds != nullptr;
    bool left = split_left(value, numeric_category ? category_bounds[n.feature] : n.threshold,
                           n.default_left, numeric_category ? 0 : n.split_type,
                           n.category_begin, n.category_count, categories);
    node = uint(left ? n.left : n.right);
  }
  return node;
}
kernel void predict(device const float* data [[buffer(0)]],
                    device const Node* nodes [[buffer(1)]],
                    device const TreeMeta* trees [[buffer(2)]],
                    device const float* base_score [[buffer(3)]],
                    device const float* base_margin [[buffer(4)]],
                    device float* output [[buffer(5)]],
                    device const uint* categories [[buffer(6)]],
                    device const float* weights [[buffer(7)]],
                    device const float* leaf_weights [[buffer(8)]],
                    device const float* category_bounds [[buffer(9)]],
                    constant PredictParams& p [[buffer(10)]],
                    uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.rows || id.y >= p.groups) return;
  ulong idx = ulong(id.x) * p.groups + id.y;
  float sum = p.has_margin ? base_margin[ulong(id.x) * p.margin_groups + id.y] : base_score[id.y];
  for (uint t = p.tree_begin; t < p.trees; ++t) {
    TreeMeta tree = trees[t];
    if ((tree.outputs == 1 && tree.group != id.y) || tree.round < p.begin || tree.round >= p.end) continue;
    uint node = leaf_index(DenseRow{data + ulong(id.x) * p.cols}, nodes, tree.begin, categories,
                           p.bin_partition ? category_bounds : nullptr);
    float leaf = tree.outputs > 1 ? leaf_weights[tree.leaf_begin + ulong(nodes[tree.begin + node].right) * tree.outputs + id.y]
                                 : nodes[tree.begin + node].leaf;
    sum += leaf * (p.has_tree_weights ? weights[t] : 1.0f);
  }
  output[idx] = sum;
}

// Coalesced column-major bin prediction for deferred single-round numeric margin
// updates (one tree per output group, compact 8B PredictBinNode TG SRAM cache
// up to 2048 nodes = 16 KiB, eliminating the 512-node cliff at depth 10).
// Reuses pre-emitted bin_nodes when available (zero cuts binary searches).
kernel void predict_bins(device const float* data [[buffer(0)]],
                         device const Node* nodes [[buffer(1)]],
                         device const TreeMeta* trees [[buffer(2)]],
                         device const float* base_score [[buffer(3)]],
                         device const float* base_margin [[buffer(4)]],
                         device float* output [[buffer(5)]],
                         device const uint* categories [[buffer(6)]],
                         device const float* weights [[buffer(7)]],
                         device const float* leaf_weights [[buffer(8)]],
                         device const float* category_bounds [[buffer(9)]],
                         device const ushort* bins [[buffer(10)]],
                         device const float* cuts [[buffer(11)]],
                         device const uint* cut_counts [[buffer(12)]],
                         device const PredictBinNode* bin_nodes [[buffer(13)]],
                         constant PredictBinsParams& bp [[buffer(14)]],
                         threadgroup PredictBinNode* s_nodes [[threadgroup(0)]],
                         uint2 block [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  constant PredictParams& p = bp.p;
  threadgroup atomic_uint tg_fallback;
  uint group = block.y;
  uint row = block.x * 256u + tid;
  if (group >= p.groups) return;
  if (tid == 0u) atomic_store_explicit(&tg_fallback, 0u, memory_order_relaxed);
  uint match = 0xffffffffu, match_count = 0u;
  for (uint t = p.tree_begin; t < p.trees; ++t) {
    TreeMeta tm = trees[t];
    if ((tm.outputs == 1u && tm.group != group) || tm.round < p.begin || tm.round >= p.end) continue;
    match = t;
    ++match_count;
  }
  bool use_tg_cache = false;
  bool use_dev_bin = false;
  uint tree_begin = 0u;
  if (match_count == 1u && !p.has_tree_weights) {
    TreeMeta tm = trees[match];
    tree_begin = tm.begin;
    if (tm.outputs == 1u && tm.count > 0u) {
      if (tm.count <= bp.tree_node_cap && tm.count <= 2048u) {
        use_tg_cache = true;
        bool bad = false;
        if (bp.use_bin_nodes) {
          for (uint i = tid; i < tm.count; i += 256u) {
            PredictBinNode bn = bin_nodes[tree_begin + i];
            s_nodes[i] = bn;
            bad = bad || (bn.meta == 0xe0000000u);
          }
        } else {
          for (uint i = tid; i < tm.count; i += 256u) {
            PredictBinNode bn = pack_node_to_bin_node(nodes[tree_begin + i], cuts, cut_counts, bp.hist_bins);
            s_nodes[i] = bn;
            bad = bad || (bn.meta == 0xe0000000u);
          }
        }
        if (bad) atomic_store_explicit(&tg_fallback, 1u, memory_order_relaxed);
      } else if (bp.use_bin_nodes == 1u && p.cols < 32768u && tm.count <= 16384u) {
        use_dev_bin = true;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (use_tg_cache && atomic_load_explicit(&tg_fallback, memory_order_relaxed)) use_tg_cache = false;
  if (row >= p.rows) return;
  ulong idx = ulong(row) * p.groups + group;
  float sum = p.has_margin ? base_margin[ulong(row) * p.margin_groups + group] : base_score[group];
  if (use_tg_cache) {
    output[idx] = sum + traverse_predict_bin_nodes(s_nodes, bins, data, row, p.rows, p.cols);
    return;
  }
  if (use_dev_bin) {
    output[idx] = sum + traverse_predict_bin_nodes(bin_nodes + tree_begin, bins, data, row, p.rows, p.cols);
    return;
  }
  for (uint t = p.tree_begin; t < p.trees; ++t) {
    TreeMeta tree = trees[t];
    if ((tree.outputs == 1u && tree.group != group) || tree.round < p.begin || tree.round >= p.end) continue;
    uint node = leaf_index(DenseRow{data + ulong(row) * p.cols}, nodes, tree.begin, categories,
                           p.bin_partition ? category_bounds : nullptr);
    float leaf = tree.outputs > 1u ? leaf_weights[tree.leaf_begin + ulong(nodes[tree.begin + node].right) * tree.outputs + group]
                                   : nodes[tree.begin + node].leaf;
    sum += leaf * (p.has_tree_weights ? weights[t] : 1.0f);
  }
  output[idx] = sum;
}
#include "predict_numeric.metal.h"

// Cooperative threadgroup tree-node caching: loads each shallow/medium tree
// (<= 256 nodes = 12 KiB SRAM) once per 256-row tile so all 256 rows traverse
// fast threadgroup SRAM instead of pointer-chasing global memory.
kernel void predict_tree_cached(device const float* data [[buffer(0)]],
                                device const Node* nodes [[buffer(1)]],
                                device const TreeMeta* trees [[buffer(2)]],
                                device const float* base_score [[buffer(3)]],
                                device const float* base_margin [[buffer(4)]],
                                device float* output [[buffer(5)]],
                                device const uint* categories [[buffer(6)]],
                                device const float* weights [[buffer(7)]],
                                device const float* leaf_weights [[buffer(8)]],
                                device const float* category_bounds [[buffer(9)]],
                                constant PredictParams& p [[buffer(10)]],
                                uint2 block [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  threadgroup Node s_nodes[256];
  uint row = block.x * 256 + tid, group = block.y;
  if (group >= p.groups) return;
  bool valid = row < p.rows;
  float sum = valid ? (p.has_margin ? base_margin[ulong(row) * p.margin_groups + group] : base_score[group]) : 0.0f;
  DenseRow row_view{data + (valid ? ulong(row) * p.cols : 0ul)};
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
        uint node = leaf_index_tg(row_view, s_nodes, categories, cat_bounds);
        float leaf = tree.outputs > 1 ? leaf_weights[tree.leaf_begin + ulong(s_nodes[node].right) * tree.outputs + group]
                                      : s_nodes[node].leaf;
        sum += leaf * tw;
      }
    } else if (valid) {
      uint node = leaf_index(row_view, nodes, tree.begin, categories, cat_bounds);
      float leaf = tree.outputs > 1 ? leaf_weights[tree.leaf_begin + ulong(nodes[tree.begin + node].right) * tree.outputs + group]
                                    : nodes[tree.begin + node].leaf;
      sum += leaf * tw;
    }
  }
  if (valid) output[ulong(row) * p.groups + group] = sum;
}
// Cooperatively load contiguous rows. Use an odd row stride to avoid the
// worst bank conflicts at power-of-two feature counts. All lanes reach the
// barrier, including tail rows.
inline void cache_rows(device const float* data, threadgroup float* cache,
                       uint block, uint lane, uint threads, constant PredictParams& p) {
  ulong start = ulong(block) * threads;
  for (uint i = lane; i < threads * p.cols; i += threads) {
    uint row = i / p.cols, feature = i % p.cols;
    cache[row * (p.cols | 1u) + feature] = start + row < p.rows ? data[(start + row) * p.cols + feature] : NAN;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
kernel void predict_cached(device const float* data [[buffer(0)]],
                           device const Node* nodes [[buffer(1)]],
                           device const TreeMeta* trees [[buffer(2)]],
                           device const float* base_score [[buffer(3)]],
                           device const float* base_margin [[buffer(4)]],
                           device float* output [[buffer(5)]],
                           device const uint* categories [[buffer(6)]],
                           device const float* weights [[buffer(7)]],
                           device const float* leaf_weights [[buffer(8)]],
                           device const float* category_bounds [[buffer(9)]],
                           constant PredictParams& p [[buffer(10)]],
                           threadgroup float* cache [[threadgroup(0)]],
                           uint2 block [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]],
                           uint2 shape [[threads_per_threadgroup]]) {
  uint threads = shape.x;
  cache_rows(data, cache, block.x, lane, threads, p);
  uint row = block.x * threads + lane, group = block.y;
  if (row >= p.rows || group >= p.groups) return;
  float sum = p.has_margin ? base_margin[ulong(row) * p.margin_groups + group] : base_score[group];
  CachedRow values{cache + lane * (p.cols | 1u), 1};
  for (uint t = p.tree_begin; t < p.trees; ++t) {
    TreeMeta tree = trees[t];
    if ((tree.outputs == 1 && tree.group != group) || tree.round < p.begin || tree.round >= p.end) continue;
    uint node = leaf_index(values, nodes, tree.begin, categories, p.bin_partition ? category_bounds : nullptr);
    float leaf = tree.outputs > 1 ? leaf_weights[tree.leaf_begin + ulong(nodes[tree.begin + node].right) * tree.outputs + group]
                                 : nodes[tree.begin + node].leaf;
    sum += leaf * (p.has_tree_weights ? weights[t] : 1.0f);
  }
  output[ulong(row) * p.groups + group] = sum;
}
inline void transform_values(device float* output, constant PredictParams& p, uint row) {
  if (row >= p.rows) return;
  if (p.objective == 3 || p.objective == 4) {
    float max_value = -INFINITY, denom = 0;
    for (uint k = 0; k < p.groups; ++k) max_value = max(max_value, output[ulong(row) * p.groups + k]);
    for (uint k = 0; k < p.groups; ++k) denom += exp(output[ulong(row) * p.groups + k] - max_value);
    for (uint k = 0; k < p.groups; ++k) output[ulong(row) * p.groups + k] = exp(output[ulong(row) * p.groups + k] - max_value) / denom;
  } else if (p.objective == 12) {
    // The reference returns ordered quantiles while preserving raw margin order.
    for (uint i = 1; i < p.groups; ++i) {
      float value = output[ulong(row) * p.groups + i];
      uint position = i;
      while (position && output[ulong(row) * p.groups + position - 1] > value) {
        output[ulong(row) * p.groups + position] = output[ulong(row) * p.groups + position - 1];
        --position;
      }
      output[ulong(row) * p.groups + position] = value;
    }
  } else if (p.objective == 13) {
    float prediction = output[ulong(row) * p.groups];
    for (uint k = 1; k < p.groups; ++k) {
      prediction += 1.0e-6f + softplus(output[ulong(row) * p.groups + k]);
      output[ulong(row) * p.groups + k] = prediction;
    }
  } else for (uint k = 0; k < p.groups; ++k) {
    ulong idx = ulong(row) * p.groups + k;
    float x = output[idx];
    if (p.objective == 1) x = sigmoid(x);
    if (p.objective == 5 || p.objective == 7 || p.objective == 8 || p.objective == 15) x = exp(x);
    if (p.objective == kSquaredLog1p) x = clamp(expm1_stable(x), -0x1.fffffep-1f, FLT_MAX);
    if (p.objective == 16) x = cox_platform_expf(x);
    if (p.objective == 10) x = float(x > 0);
    output[idx] = x;
  }
}
kernel void transform(device float* output [[buffer(0)]],
                      constant PredictParams& p [[buffer(1)]],
                      uint row [[thread_position_in_grid]]) {
  transform_values(output, p, row);
}
kernel void transform_copy(device const float* input [[buffer(0)]],
                           device float* output [[buffer(1)]],
                           constant PredictParams& p [[buffer(2)]],
                           uint row [[thread_position_in_grid]]) {
  if (row >= p.rows) return;
  for (uint k = 0; k < p.groups; ++k) output[ulong(row) * p.groups + k] = input[ulong(row) * p.groups + k];
  transform_values(output, p, row);
}
kernel void argmax(device const float* input [[buffer(0)]],
                   device float* output [[buffer(1)]],
                   constant PredictParams& p [[buffer(2)]],
                   uint row [[thread_position_in_grid]]) {
  if (row >= p.rows) return;
  uint best = 0;
  for (uint k = 1; k < p.groups; ++k) if (input[ulong(row) * p.groups + k] > input[ulong(row) * p.groups + best]) best = k;
  output[row] = float(best);
}
kernel void predict_leaf(device const float* data [[buffer(0)]],
                         device const Node* nodes [[buffer(1)]],
                         device const TreeMeta* trees [[buffer(2)]],
                         device float* output [[buffer(3)]],
                         device const uint* categories [[buffer(4)]],
                         constant PredictParams& p [[buffer(5)]],
                         uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.rows || id.y >= p.trees) return;
  TreeMeta tree = trees[id.y];
  output[ulong(id.x) * p.trees + id.y] = float(leaf_index(DenseRow{data + ulong(id.x) * p.cols}, nodes, tree.begin, categories));
}
kernel void predict_leaf_cached(device const float* data [[buffer(0)]],
                                device const Node* nodes [[buffer(1)]],
                                device const TreeMeta* trees [[buffer(2)]],
                                device float* output [[buffer(3)]],
                                device const uint* categories [[buffer(4)]],
                                constant PredictParams& p [[buffer(5)]],
                                threadgroup float* cache [[threadgroup(0)]],
                                uint block [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_threadgroup]],
                                uint threads [[threads_per_threadgroup]]) {
  cache_rows(data, cache, block, lane, threads, p);
  uint row = block * threads + lane;
  if (row >= p.rows) return;
  CachedRow values{cache + lane * (p.cols | 1u), 1};
  for (uint t = 0; t < p.trees; ++t) {
    output[ulong(row) * p.trees + t] = float(leaf_index(values, nodes, trees[t].begin, categories));
  }
}

// The pinned reference uses the same eight-point endpoint quadrature rule.
// Express each leaf as a product of conditional branch probabilities, merging
// repeated splits into a single interval for each feature.
constant float4 kQuadLow = {0.00039422386907972395f, 0.010336129926145077f,
                            0.056279875338077545f, 0.1666947454214096f};
constant float4 kQuadHigh = {0.3501293957233429f, 0.5818122625350952f,
                             0.807002604007721f, 0.960684061050415f};
constant float4 kWeightLow = {0.0020098998211324215f, 0.022608758881688118f,
                              0.07442181557416916f, 0.14807750284671783f};
constant float4 kWeightHigh = {0.21460627019405365f, 0.23928482830524445f,
                               0.19977226853370667f, 0.09921863675117493f};
inline float path_one(ShapPath path, float value, device const uint* categories) {
  if (isnan(value)) return float(path.missing);
  if (path.category_mode) {
    bool member = category_member(categories, path.category_begin, path.category_count, value);
    return float(path.category_mode == 1 ? member : !member);
  }
  return float(fp32_greater_equal(value, path.lower) && fp32_less(value, path.upper));
}
struct SramRow {
  threadgroup const float* ptr;
  inline float get(uint f) const { return ptr[f]; }
};

template<class Row>
inline void eval_shap_leaf_global(Row row_view, ShapLeaf leaf, float weight, bool interactions,
                                  ulong columns, device const ShapPath* paths,
                                  device const uint* categories, device float* dst, bool use_reg_cache) {
  if (leaf.value == 0.0f || weight == 0.0f || leaf.count == 0) return;
  if (use_reg_cache && leaf.count <= 32) {
    uint feat_cache[32];
    float zero_cache[32];
    float diff_cache[32];
    float4 product_lo = leaf.value * kWeightLow, product_hi = leaf.value * kWeightHigh;
    for (uint i = 0; i < leaf.count; ++i) {
      ShapPath term = paths[leaf.begin + i];
      float diff = path_one(term, row_view.get(term.feature), categories) - term.zero;
      feat_cache[i] = term.feature;
      zero_cache[i] = term.zero;
      diff_cache[i] = diff;
      product_lo *= term.zero + diff * kQuadLow;
      product_hi *= term.zero + diff * kQuadHigh;
    }
    if (!interactions) {
      for (uint i = 0; i < leaf.count; ++i) {
        float diff = diff_cache[i];
        if (diff == 0.0f) continue;
        float z = zero_cache[i];
        float4 di_lo = diff / (z + diff * kQuadLow);
        float4 di_hi = diff / (z + diff * kQuadHigh);
        dst[feat_cache[i]] += (dot(product_lo, di_lo) + dot(product_hi, di_hi)) * weight;
      }
    } else {
      float4 di_lo_cache[32];
      float4 di_hi_cache[32];
      for (uint i = 0; i < leaf.count; ++i) {
        float diff = diff_cache[i];
        if (diff == 0.0f) {
          di_lo_cache[i] = float4(0.0f);
          di_hi_cache[i] = float4(0.0f);
          continue;
        }
        float z = zero_cache[i];
        float4 di_lo = diff / (z + diff * kQuadLow);
        float4 di_hi = diff / (z + diff * kQuadHigh);
        di_lo_cache[i] = di_lo;
        di_hi_cache[i] = di_hi;
        uint fi = feat_cache[i];
        dst[ulong(fi) * columns + fi] += (dot(product_lo, di_lo) + dot(product_hi, di_hi)) * weight;
        for (uint j = 0; j < i; ++j) {
          if (diff_cache[j] == 0.0f) continue;
          uint fj = feat_cache[j];
          float interaction = (0.5f * (dot(product_lo * di_lo, di_lo_cache[j]) +
                                       dot(product_hi * di_hi, di_hi_cache[j]))) * weight;
          dst[ulong(fi) * columns + fj] += interaction;
          dst[ulong(fj) * columns + fi] += interaction;
          dst[ulong(fi) * columns + fi] -= interaction;
          dst[ulong(fj) * columns + fj] -= interaction;
        }
      }
    }
    return;
  }
  float4 product_lo = leaf.value * kWeightLow, product_hi = leaf.value * kWeightHigh;
  for (uint i = 0; i < leaf.count; ++i) {
    ShapPath term = paths[leaf.begin + i];
    float one = path_one(term, row_view.get(term.feature), categories);
    product_lo *= term.zero + (one - term.zero) * kQuadLow;
    product_hi *= term.zero + (one - term.zero) * kQuadHigh;
  }
  for (uint i = 0; i < leaf.count; ++i) {
    ShapPath term = paths[leaf.begin + i];
    float difference = path_one(term, row_view.get(term.feature), categories) - term.zero;
    if (difference == 0.0f) continue;
    float4 di_lo = difference / (term.zero + difference * kQuadLow);
    float4 di_hi = difference / (term.zero + difference * kQuadHigh);
    float contribution = dot(product_lo, di_lo) + dot(product_hi, di_hi);
    ulong index = interactions ? ulong(term.feature) * columns + term.feature : term.feature;
    dst[index] += contribution * weight;
    if (interactions) for (uint j = 0; j < i; ++j) {
      ShapPath partner = paths[leaf.begin + j];
      float delta = path_one(partner, row_view.get(partner.feature), categories) - partner.zero;
      if (delta == 0.0f) continue;
      float4 dj_lo = delta / (partner.zero + delta * kQuadLow);
      float4 dj_hi = delta / (partner.zero + delta * kQuadHigh);
      float interaction = (0.5f * (dot(product_lo * di_lo, dj_lo) + dot(product_hi * di_hi, dj_hi))) * weight;
      dst[ulong(term.feature) * columns + partner.feature] += interaction;
      dst[ulong(partner.feature) * columns + term.feature] += interaction;
      dst[ulong(term.feature) * columns + term.feature] -= interaction;
      dst[ulong(partner.feature) * columns + partner.feature] -= interaction;
    }
  }
}

template<class Row>
inline void eval_shap_leaf_sram(Row row_view, ShapLeaf leaf, float weight,
                                device const ShapPath* paths,
                                device const uint* categories, threadgroup float* s_dst) {
  if (leaf.value == 0.0f || weight == 0.0f || leaf.count == 0) return;
  if (leaf.count <= 32) {
    uint feat_cache[32];
    float zero_cache[32];
    float diff_cache[32];
    float4 product_lo = leaf.value * kWeightLow, product_hi = leaf.value * kWeightHigh;
    for (uint i = 0; i < leaf.count; ++i) {
      ShapPath term = paths[leaf.begin + i];
      float diff = path_one(term, row_view.get(term.feature), categories) - term.zero;
      feat_cache[i] = term.feature;
      zero_cache[i] = term.zero;
      diff_cache[i] = diff;
      product_lo *= term.zero + diff * kQuadLow;
      product_hi *= term.zero + diff * kQuadHigh;
    }
    for (uint i = 0; i < leaf.count; ++i) {
      float diff = diff_cache[i];
      if (diff == 0.0f) continue;
      float z = zero_cache[i];
      float4 di_lo = diff / (z + diff * kQuadLow);
      float4 di_hi = diff / (z + diff * kQuadHigh);
      s_dst[feat_cache[i]] += (dot(product_lo, di_lo) + dot(product_hi, di_hi)) * weight;
    }
    return;
  }
  float4 product_lo = leaf.value * kWeightLow, product_hi = leaf.value * kWeightHigh;
  for (uint i = 0; i < leaf.count; ++i) {
    ShapPath term = paths[leaf.begin + i];
    float one = path_one(term, row_view.get(term.feature), categories);
    product_lo *= term.zero + (one - term.zero) * kQuadLow;
    product_hi *= term.zero + (one - term.zero) * kQuadHigh;
  }
  for (uint i = 0; i < leaf.count; ++i) {
    ShapPath term = paths[leaf.begin + i];
    float difference = path_one(term, row_view.get(term.feature), categories) - term.zero;
    if (difference == 0.0f) continue;
    float4 di_lo = difference / (term.zero + difference * kQuadLow);
    float4 di_hi = difference / (term.zero + difference * kQuadHigh);
    s_dst[term.feature] += (dot(product_lo, di_lo) + dot(product_hi, di_hi)) * weight;
  }
}

kernel void shap_contributions(device const float* data [[buffer(0)]],
                                device const ShapPath* paths [[buffer(1)]],
                                device const ShapLeaf* leaves [[buffer(2)]],
                                device const float* base [[buffer(3)]],
                                device const float* margin [[buffer(4)]],
                                device float* output [[buffer(5)]],
                                device const uint* categories [[buffer(6)]],
                                device const float* weights [[buffer(7)]],
                                constant PredictParams& p [[buffer(8)]],
                                uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.rows || id.y >= p.groups) return;
  bool interactions = p.type == 4;
  ulong columns = ulong(p.cols) + 1;
  ulong elements = interactions ? columns * columns : columns;
  ulong offset = (ulong(id.x) * p.groups + id.y) * elements;
  for (ulong i = 0; i < elements; ++i) output[offset + i] = 0;
  float bias = p.has_margin ? margin[ulong(id.x) * p.groups + id.y] : base[id.y];
  DenseRow row_view{data + ulong(id.x) * p.cols};
  for (uint leaf_id = 0; leaf_id < p.trees; ++leaf_id) {
    ShapLeaf leaf = leaves[leaf_id];
    if (leaf.group != id.y || leaf.round < p.begin || leaf.round >= p.end) continue;
    float weight = p.has_tree_weights ? weights[leaf.tree] : 1.0f;
    bias += leaf.expectation * weight;
    eval_shap_leaf_global(row_view, leaf, weight, interactions, columns, paths, categories, output + offset, p.bin_partition != 0);
  }
  output[offset + elements - 1] = bias;
}

// Coalesced SRAM input+output TreeSHAP for p.cols <= 32 (32 threads/block, 8,448 B SRAM, odd bank stride 33).
kernel void shap_contributions_fast(device const float* data [[buffer(0)]],
                                    device const ShapPath* paths [[buffer(1)]],
                                    device const ShapLeaf* leaves [[buffer(2)]],
                                    device const float* base [[buffer(3)]],
                                    device const float* margin [[buffer(4)]],
                                    device float* output [[buffer(5)]],
                                    device const uint* categories [[buffer(6)]],
                                    device const float* weights [[buffer(7)]],
                                    constant PredictParams& p [[buffer(8)]],
                                    uint2 block [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_threadgroup]]) {
  threadgroup float s_x[32][33];
  threadgroup float s_out[32][33];
  uint base_row = block.x * 32, group = block.y;
  if (group >= p.groups || base_row >= p.rows) return;
  uint valid_rows = min(32u, p.rows - base_row);
  for (uint r = 0; r < valid_rows; ++r) {
    if (lane < p.cols) {
      s_x[r][lane] = data[ulong(base_row + r) * p.cols + lane];
      s_out[r][lane] = 0.0f;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (lane < valid_rows) {
    uint row = base_row + lane;
    float bias = p.has_margin ? margin[ulong(row) * p.groups + group] : base[group];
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
kernel void approximate_contributions(device const float* data [[buffer(0)]],
                                      device const Node* nodes [[buffer(1)]],
                                      device const TreeMeta* trees [[buffer(2)]],
                                      device const float* means [[buffer(3)]],
                                      device const float* base [[buffer(4)]],
                                      device const float* margin [[buffer(5)]],
                                      device float* output [[buffer(6)]],
                                      device const uint* categories [[buffer(7)]],
                                      device const float* weights [[buffer(8)]],
                                      constant PredictParams& p [[buffer(9)]],
                                      uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.rows || id.y >= p.groups) return;
  ulong elements = ulong(p.cols) + 1;
  ulong offset = (ulong(id.x) * p.groups + id.y) * elements;
  for (ulong i = 0; i < elements; ++i) output[offset + i] = 0;
  float bias = p.has_margin ? margin[ulong(id.x) * p.groups + id.y] : base[id.y];
  for (uint t = 0; t < p.trees; ++t) {
    TreeMeta tree = trees[t];
    if (tree.group != id.y || tree.round < p.begin || tree.round >= p.end) continue;
    uint index = 0;
    float weight = p.has_tree_weights ? weights[t] : 1.0f;
    bias += means[tree.begin] * weight;
    while (nodes[tree.begin + index].left >= 0) {
      Node node = nodes[tree.begin + index];
      float value = data[ulong(id.x) * p.cols + uint(node.feature)];
      bool left = split_left(value, node.threshold, node.default_left, node.split_type,
                             node.category_begin, node.category_count, categories);
      uint next = uint(left ? node.left : node.right);
      output[offset + uint(node.feature)] += (means[tree.begin + next] - means[tree.begin + index]) * weight;
      index = next;
    }
  }
  output[offset + elements - 1] = bias;
}

inline float log_gamma_positive(float x) {
  // Lanczos, g=7. The Poisson metric calls this only for x >= 1.
  float z = x - 1;
  float a = 0.99999999999980993f;
  a += 676.5203681218851f / (z + 1);
  a -= 1259.1392167224028f / (z + 2);
  a += 771.32342877765313f / (z + 3);
  a -= 176.61502916214059f / (z + 4);
  a += 12.507343278686905f / (z + 5);
  a -= 0.13857109526572012f / (z + 6);
  a += 9.9843695780195716e-6f / (z + 7);
  a += 1.5056327351493116e-7f / (z + 8);
  float t = z + 7.5f;
  return 0.91893853320467274f + (z + 0.5f) * log(t) - t + log(a);
}
kernel void metric_partial(device const float* predictions [[buffer(0)]],
                           device const float* labels [[buffer(1)]],
                           device const float* weights [[buffer(2)]],
                           device float2* partial [[buffer(3)]],
                           constant MetricParams& p [[buffer(4)]],
                           uint block [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float2 values[256];
  bool multiclass = p.type == 4 || p.type == 5;
  ulong count = ulong(p.rows) * (multiclass ? 1 : p.groups);
  ulong idx = ulong(block) * 256 + tid;
  float2 value = 0;
  if (idx < count) {
    uint row = uint(multiclass ? idx : idx / p.groups);
    uint group = multiclass ? 0 : uint(idx % p.groups);
    float weight = weights[row], loss = 0;
    float label = labels[ulong(row) * p.label_cols + min(group, p.label_cols - 1)];
    float pred = predictions[ulong(row) * p.groups + group];
    switch (p.type) {
      case 0: loss = (pred - label) * (pred - label); break;
      case 1: loss = fabs(pred - label); break;
      case 2: { float delta = log1p_stable(pred) - log1p_stable(label); loss = delta * delta; break; }
      case 3: loss = -label * log(max(pred, 1.0e-16f)) - (1 - label) * log(max(1 - pred, 1.0e-16f)); break;
      case 4: {
        uint best = 0;
        for (uint k = 1; k < p.groups; ++k) if (predictions[ulong(row) * p.groups + k] > predictions[ulong(row) * p.groups + best]) best = k;
        loss = float(best != uint(label)); break;
      }
      case 5: loss = -log(max(predictions[ulong(row) * p.groups + uint(label)], 1.0e-16f)); break;
      // As in the reference EvalError, a fractional label counts partially.
      case 6: loss = pred > p.parameter ? 1 - label : label; break;
      case 7: loss = fabs((pred - label) / label); break;
      case 8: {
        float a = fabs(pred - label), delta = p.parameter;
        float scale = max(a, delta), x = a / scale, y = delta / scale;
        loss = a * (delta * (x / (sqrt(x * x + y * y) + y))); break;
      }
      case 9: loss = log_gamma_positive(label + 1) + pred - label * log(max(pred, 1.0e-16f)); break;
      case 10: loss = 2 * (-log(label / pred) + label / pred - 1); break;
      case 11:
        if (p.parameter == 1) loss = label == 0 || isinf(pred) ? pred : pred - label * log(pred);
        else loss = -label * pow(pred, 1 - p.parameter) / (1 - p.parameter) + pow(pred, 2 - p.parameter) / (2 - p.parameter);
        break;
      case 12: loss = label / pred + log(pred); break;
    }
    value = float2(weight * loss, weight);
  }
  values[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint delta = 128; delta; delta >>= 1) {
    if (tid < delta) values[tid] += values[tid + delta];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) partial[block] = values[0];
}
kernel void metric_reduce(device const float2* partial [[buffer(0)]],
                          device float2* output [[buffer(1)]],
                          constant MetricParams& p [[buffer(2)]],
                          uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float2 values[256];
  ulong count = ulong(p.rows) * ((p.type == 4 || p.type == 5) ? 1 : p.groups);
  uint blocks = uint((count + 255) / 256);
  float2 sum = 0, correction = 0;
  for (uint i = tid; i < blocks; i += 256) {
    float2 y = partial[i] - correction, next = sum + y;
    correction = (next - sum) - y; sum = next;
  }
  values[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint delta = 128; delta; delta >>= 1) {
    if (tid < delta) values[tid] += values[tid + delta];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) output[0] = values[0];
}
kernel void metric_sort(device const float* predictions [[buffer(0)]],
                        device const float* labels [[buffer(1)]],
                        device const float* weights [[buffer(2)]],
                        device float4* output [[buffer(3)]],
                        constant MetricParams& p [[buffer(4)]],
                        uint2 block [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float4 values[256];
  uint row = block.x * 256 + tid;
  float4 value = float4(-INFINITY, 0, 0, 0);
  if (row < p.rows) {
    float y = labels[ulong(row) * p.label_cols + min(block.y, p.label_cols - 1)];
    if (p.multiclass) y = float(uint(y) == block.y);
    value = float4(predictions[ulong(row) * p.groups + block.y], y * weights[row], (1 - y) * weights[row], 0);
  }
  for (uint k = 2; k <= 256; k <<= 1) for (uint j = k >> 1; j; j >>= 1) {
    float4 peer = bitonic_peer(value, values, tid, j);
    bool take_max = ((tid & k) == 0) == ((tid & j) == 0);
    if (!(take_max ? value.x >= peer.x : value.x <= peer.x)) value = peer;
  }
  output[ulong(block.y) * p.stride + row] = value;
}
kernel void metric_merge(device const float4* source [[buffer(0)]],
                         device float4* dest [[buffer(1)]],
                         constant SortParams& p [[buffer(2)]],
                         uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.stride || id.y >= p.cols) return;
  uint begin = (id.x / (2 * p.width)) * (2 * p.width);
  uint middle = min(begin + p.width, p.stride), end = min(begin + 2 * p.width, p.stride);
  bool left = id.x < middle;
  uint own_begin = left ? begin : middle, other_begin = left ? middle : begin, other_end = left ? end : middle;
  ulong column = ulong(id.y) * p.stride;
  float4 value = source[column + id.x];
  uint lo = other_begin, hi = other_end;
  while (lo < hi) {
    uint mid = lo + (hi - lo) / 2;
    float other = source[column + mid].x;
    if (other > value.x || (!left && other == value.x)) lo = mid + 1; else hi = mid;
  }
  dest[column + begin + id.x - own_begin + lo - other_begin] = value;
}
// The reference accumulates (tp, fp) in double. A float sum stops growing once
// a class weight passes 2^24, so carry each sum as an unevaluated float pair
// (high + low), which keeps about 48 significand bits.
inline void auc_accumulate(thread float2& high, thread float2& low, float2 value) {
  float2 sum = high + value, value_part = sum - high, high_part = sum - value_part;
  float2 error = (high - high_part) + (value - value_part) + low;
  high = sum + error;
  low = error - (high - sum);
}
inline float auc_pr_segment(float2 previous, float2 step, float positives) {
  // The mean precision over this segment is r*L + q*(1-L), where r is
  // previous precision, q is this tie group's precision, and
  // L = log1p(u)/u for u = step mass / previous mass. All weights are
  // nonnegative, avoiding cancellation between the reference formula's terms.
  float step_scale = max(step.x, step.y);
  float2 normalized_step = step / step_scale;
  float q = normalized_step.x / (normalized_step.x + normalized_step.y);
  float rise = step.x / positives;
  float previous_scale = max(previous.x, previous.y);
  if (previous_scale == 0) return rise * q;
  float2 normalized_previous = previous / previous_scale;
  float r = normalized_previous.x / (normalized_previous.x + normalized_previous.y);

  // Scale before summing: each class total may be finite even when their
  // sum overflows. Separate scales above preserve each precision ratio.
  float scale = max(previous_scale, step_scale);
  float2 before = previous / scale, increment = step / scale;
  float cumulative = before.x + before.y, mass = increment.x + increment.y;
  float retained, added;
  if (mass <= 0.25f * cumulative) {
    float u = mass / cumulative, z = u / (2 + u);
    // (u - log1p(u))/u, using log1p(u) = 2*atanh(z). Computing this
    // normalized series directly avoids cancellation and squaring tiny u.
    added = z * (1 - z) * (1 + z * (2.0f / 3 + z * (1 + z * (0.8f + z * (1 + z * (6.0f / 7 + z * (1 + z * (8.0f / 9))))))));
    retained = 1 - added;
  } else if (mass <= cumulative) {
    // Here u is bounded by one; evaluate its logarithm directly to avoid
    // subtracting nearly equal logarithms in the reciprocal expression.
    float u = mass / cumulative;
    retained = log1p_stable(u) / u;
    added = 1 - retained;
  } else {
    // Use the reciprocal ratio, bounded by one, so neither u nor the
    // logarithm's intermediates can overflow. v==0 is the limiting value.
    float v = cumulative / mass;
    retained = v == 0 ? 0 : v * (log1p_stable(v) - log(v));
    added = 1 - retained;
  }
  return rise * (r * retained + q * added);
}
kernel void auc_reduce(device const float4* sorted [[buffer(0)]],
                       device float4* output [[buffer(1)]],
                       constant MetricParams& p [[buffer(2)]],
                       uint group [[thread_position_in_grid]]) {
  if (group >= p.groups) return;
  ulong column = ulong(group) * p.stride;
  float2 total_high = 0, total_low = 0;
  for (uint r = 0; r < p.rows; ++r) auc_accumulate(total_high, total_low, sorted[column + r].yz);
  float2 total = total_high + total_low;
  float2 high = 0, low = 0;
  float area = 0, correction = 0;
  for (uint row = 0; row < p.rows;) {
    // Each tie group's increment is summed on its own, so no step subtracts
    // two nearly equal cumulative sums.
    float2 previous = high + low, step_high = 0, step_low = 0;
    uint end = row;
    while (end < p.rows && sorted[column + end].x == sorted[column + row].x) {
      float2 value = sorted[column + end].yz;
      auc_accumulate(high, low, value); auc_accumulate(step_high, step_low, value); ++end;
    }
    float2 step = step_high + step_low;
    float delta = 0;
    if (p.type == 13) delta = step.y * (2 * previous.x + step.x) * 0.5f;
    else if (step.x != 0 && total.x > 0) delta = auc_pr_segment(previous, step, total.x);
    float y = delta - correction, next = area + y;
    correction = (next - area) - y; area = next;
    row = end;
  }
  if (p.type == 13) area /= total.x * total.y;
  output[group] = float4(area, total.x, total.y, 0);
}

kernel void stream_copy(device const float4* input [[buffer(0)]],
                        device float4* output [[buffer(1)]],
                        constant ulong& count [[buffer(2)]],
                        uint index [[thread_position_in_grid]]) {
  if (ulong(index) < count) output[index] = input[index];
}

#include "radix_sort.metal.h"
#include "refresh.metal.h"
#include "sparse_data.metal.h"
#include "histogram_csr.metal.h"
// CSR columns are unique within a row. The column-major query scratch
// has already been filled with NaNs, including rows with no stored values.
kernel void shap_scatter_xt(device const uint* row_ptr [[buffer(0)]],
                            device const uint* col_idx [[buffer(1)]],
                            device const float* values [[buffer(2)]],
                            device float* xt [[buffer(3)]],
                            constant ShapTreeParams& p [[buffer(4)]],
                            uint row [[thread_position_in_grid]]) {
  if (row >= p.rows) return;
  for (uint i = row_ptr[row]; i < row_ptr[row + 1]; ++i)
    xt[ulong(col_idx[i]) * p.rows + row] = values[i];
}

#include "shap_tree.metal.h"
