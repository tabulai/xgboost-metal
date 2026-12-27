// Exact positive-integer conversion, including bin counts above float32's
// consecutive-integer range. A uint's significand fits entirely in binary64.
inline ulong sketch_integer_bits(uint value) {
  if (!value) return 0;
  uint power = 31 - clz(value);
  return (ulong(power + 1023) << 52) | ((ulong(value) << (52 - power)) & kCoxFraction);
}

// Weighted rank summaries follow the pinned XGBoost sketch. Sorting is batched
// on Metal; CUDA's segmented merge/prune design motivates the device layout.
// Entry components are (minimum rank, maximum rank, minimum weight, value).
#include "sketch_sort.metal.h"
#include "sketch_arithmetic.metal.h"
inline float sketch_min_next(float4 entry) { return sketch_add(entry.x, entry.z); }
inline float sketch_max_previous(float4 entry) { return sketch_subtract(entry.y, entry.z); }

// When every column fits, cuts depend only on the sorted distinct
// values. The first word rejects the whole shortcut on overflow, an
// unresolved probe or negative zero (whose exact sign can depend on
// the sketch's tie order). Empty slots use zero, outside the ordered
// keys of all non-NaN values.
inline uint sketch_collect_slot(float value, uint feature, uint bins,
                                  device atomic_uint* table, device atomic_uint* counts) {
  if (isnan(value)) return 0xffffu;
  if (as_type<uint>(value) == 0x80000000u) return kDirectCutSlots;
  auto keys = table + 1 + feature * kDirectCutSlots;
  uint key = fp32_order_key(value);
  uint hash = (key ^ (key >> 16)) * 2654435769u;
  // Mix the exponent and mantissa, then take disjoint bits for the slot
  // and odd stride. Related float keys should not walk the same probe chain.
  hash = (hash ^ (hash >> 13)) * 0x85ebca6bu;
  uint slot = hash & (kDirectCutSlots - 1);
  uint step = (hash >> 16) | 1u;
  for (uint probe = 0; probe < 64u; ++probe) {
    uint old = atomic_load_explicit(keys + slot, memory_order_relaxed);
    if (!old && atomic_compare_exchange_weak_explicit(keys + slot, &old, key,
                                                      memory_order_relaxed, memory_order_relaxed))
      return atomic_fetch_add_explicit(counts + feature, 1u, memory_order_relaxed) < bins ? slot : kDirectCutSlots;
    if (old == key) return slot;
    // A spurious failure must retry the same slot to avoid duplicates.
    if (old) slot = (slot + step) & (kDirectCutSlots - 1);
  }
  return kDirectCutSlots;
}

inline bool sketch_collect_value(float value, uint feature, uint bins,
                                  device atomic_uint* table, device atomic_uint* counts) {
  return sketch_collect_slot(value, feature, bins, table, counts) != kDirectCutSlots;
}

// For unweighted dense inputs every non-missing element contributes to
// the dictionary. Remember its slot in the final bin buffer, then replace
// each slot by the corresponding sorted rank after the dictionary fits.
kernel void collect_cut_slots(device const float* data [[buffer(0)]],
                              device atomic_uint* table [[buffer(1)]],
                              device atomic_uint* counts [[buffer(2)]],
                              device ushort* slots [[buffer(3)]],
                              constant DistinctCutParams& p [[buffer(4)]],
                              uint2 id [[thread_position_in_grid]]) {
  if (id.x >= p.rows || atomic_load_explicit(table, memory_order_relaxed)) return;
  uint slot = sketch_collect_slot(data[ulong(id.x) * p.cols + id.y], id.y, p.bins, table, counts);
  if (slot == kDirectCutSlots) atomic_store_explicit(table, 1u, memory_order_relaxed);
  else slots[ulong(id.y) * p.rows + id.x] = ushort(slot);
}

kernel void resolve_cut_slots(device ushort* slots [[buffer(0)]],
                              device const uint* ranks [[buffer(1)]],
                              device atomic_uint* missing [[buffer(2)]],
                              constant MatrixParams& p [[buffer(3)]],
                              uint2 id [[thread_position_in_grid]]) {
  bool absent = false;
  if (id.x < p.rows) {
    ulong idx = ulong(id.y) * p.rows + id.x;
    uint slot = slots[idx];
    absent = slot == 0xffffu;
    if (!absent) slots[idx] = ushort(ranks[1 + id.y * kDirectCutSlots + slot]);
  }
  if (simd_any(absent) && !(id.x & 31u)) atomic_store_explicit(missing, 1u, memory_order_relaxed);
}

kernel void collect_cut_keys(device const float* data [[buffer(0)]],
                              device atomic_uint* table [[buffer(1)]],
                              device atomic_uint* counts [[buffer(2)]],
                              device const float* weights [[buffer(3)]],
                              constant DistinctCutParams& p [[buffer(4)]],
                              uint2 block [[threadgroup_position_in_grid]],
                              uint2 grid [[threadgroups_per_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  // Keep a SIMD group per column tile in wide inputs. For narrow
  // matrices pack as many whole rows as fit in the threadgroup.
  uint local_row = tid >> 5, rows = 8u;
  uint feature = block.x * 32u + (tid & 31u);
  if (p.cols < 32u) {
    rows = 256u / p.cols;
    local_row = tid / p.cols;
    feature = tid - local_row * p.cols;
  }
  if (local_row >= rows || feature >= p.cols) return;
  for (uint row = block.y * rows + local_row; row < p.rows; row += grid.y * rows) {
    if (atomic_load_explicit(table, memory_order_relaxed)) return;
    if (p.weighted && !(as_type<uint>(weights[row]) & 0x7fffffffu)) continue;
    if (!sketch_collect_value(data[ulong(row) * p.cols + feature], feature, p.bins, table, counts)) {
      atomic_store_explicit(table, 1u, memory_order_relaxed);
      return;
    }
  }
}

// Read the existing CSR directly. A successful dictionary also avoids
// constructing the column index used by the general sparse sketch.
kernel void collect_cut_keys_csr(device const uint* indptr [[buffer(0)]],
                                  device const uint* indices [[buffer(1)]],
                                  device const float* data [[buffer(2)]],
                                  device const float* weights [[buffer(3)]],
                                  device atomic_uint* table [[buffer(4)]],
                                  device atomic_uint* counts [[buffer(5)]],
                                  constant DistinctCutParams& p [[buffer(6)]],
                                  uint block [[threadgroup_position_in_grid]],
                                  uint grid [[threadgroups_per_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  if (!p.weighted) {
    // Without row weights, the column and value arrays are sufficient.
    // A contiguous pass keeps short rows from leaving most lanes idle.
    uint entries = indptr[p.rows];
    for (ulong i = block * 256u + tid; i < entries; i += grid * 256u) {
      if (atomic_load_explicit(table, memory_order_relaxed)) return;
      if (!sketch_collect_value(data[i], indices[i], p.bins, table, counts)) {
        atomic_store_explicit(table, 1u, memory_order_relaxed);
        return;
      }
    }
    return;
  }
  for (uint row = block * 8u + (tid >> 5); row < p.rows; row += grid * 8u) {
    if (atomic_load_explicit(table, memory_order_relaxed)) return;
    if (!(as_type<uint>(weights[row]) & 0x7fffffffu)) continue;
    for (ulong i = ulong(indptr[row]) + (tid & 31u); i < indptr[row + 1]; i += 32u) {
      if (!sketch_collect_value(data[i], indices[i], p.bins, table, counts)) {
        atomic_store_explicit(table, 1u, memory_order_relaxed);
        return;
      }
    }
  }
}

kernel void sort_cut_keys(device uint* table [[buffer(0)]],
                           device float* cuts [[buffer(1)]],
                           device uint* counts [[buffer(2)]],
                           device float* minima [[buffer(3)]],
                           constant MatrixParams& p [[buffer(4)]],
                           uint feature [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  if (table[0]) return;
  threadgroup uint2 values[kDirectCutSlots];
  auto column = table + 1 + feature * kDirectCutSlots;
  uint2 entry(column[tid], tid);
  threadgroup_barrier(mem_flags::mem_device);
  if (!entry.x) entry.x = 0xffffffffu;
  for (uint k = 2; k <= kDirectCutSlots; k <<= 1) {
    for (uint j = k >> 1; j; j >>= 1) {
      uint2 peer = bitonic_peer(entry, values, tid, j);
      bool low = ((tid & k) == 0) == ((tid & j) == 0);
      if (low ? peer.x < entry.x : peer.x > entry.x) entry = peer;
    }
  }
  uint key = entry.x;
  auto output = cuts + ulong(feature) * p.bins;
  if (!tid) {
    minima[feature] = -INFINITY;
    if (key == 0xffffffffu) {
      output[0] = 1e-5f;
      counts[feature] = 1;
    }
  }
  if (key == 0xffffffffu) return;
  column[entry.y] = tid;
  float value = as_type<float>(key & 0x80000000u ? key ^ 0x80000000u : ~key);
  if (tid) output[tid - 1u] = value;
  if (tid + 1u == counts[feature]) output[tid] = value + (fabs(value) + 1e-5f);
}

// Dense and CSC sketches differ only in where a tile starts and how
// to find row weights. First remove missing and zero-weight observations.
inline void sketch_input_tile(device const float* data, device const float* weights,
                              device const uint* row_ids, uint begin, uint size, uint stride,
                              bool unit_weights, device float2* values,
                              device SketchInputBlock* block, uint lane) {
  float2 local[4];
  bool valid[4];
  uint count = 0, nonmissing = 0;
  float first = 0, last = 0;
  for (uint i = 0; i < 4; ++i) {
    uint row = begin + lane * 4 + i;
    float value = row < size ? data[ulong(row) * stride] : NAN;
    float weight = unit_weights ? 1.0f : (row < size ? weights[row_ids ? row_ids[row] : row] : 0);
    nonmissing += !isnan(value);
    valid[i] = !isnan(value) && (as_type<uint>(weight) & 0x7fffffffu) != 0;
    local[i] = float2(value, weight);
    if (valid[i]) {
      if (!count) first = value;
      last = value; ++count;
    }
  }
  uint mask = simd_sum(uint(count != 0) << lane);
  uint before = mask & ((1u << lane) - 1);
  uint previous_lane = before ? 31u - clz(before) : 0;
  float previous = simd_shuffle(last, previous_lane);
  bool have_previous = before != 0;
  uint offset = simd_prefix_exclusive_sum(count), runs = 0, element = 0;
  uint starts = 0, leading = 128;
  for (uint i = 0; i < 4; ++i) if (valid[i]) {
    bool start = !have_previous || !fp32_equal(local[i].x, previous);
    if (unit_weights) {
      if (start) {
        starts |= 1u << i;
        if (offset + element) leading = min(leading, offset + element);
      }
    } else {
      values[offset + element] = local[i];
    }
    ++element;
    runs += start;
    previous = local[i].x; have_previous = true;
  }
  uint total = simd_sum(count), total_nonmissing = simd_sum(nonmissing), total_runs = simd_sum(runs);
  if (unit_weights) {
    // Store only the first value and local position of each run. A
    // repeated signed zero retains the bits of the first occurrence.
    leading = min(total, simd_min(leading));
    uint dest = simd_prefix_exclusive_sum(runs);
    for (uint i = 0; i < 4; ++i) if (valid[i]) {
      if ((starts >> i) & 1u) values[dest++] = float2(local[i].x, float(offset));
      ++offset;
    }
  }
  uint first_lane = mask ? 31u - clz(mask & (~mask + 1)) : 0;
  uint last_lane = mask ? 31u - clz(mask) : 0;
  float first_value = simd_shuffle(first, first_lane), last_value = simd_shuffle(last, last_lane);
  if (!lane) *block = SketchInputBlock{total, total_nonmissing, total_runs, 0, first_value, last_value, 0, leading};
}

// One SIMD group scans a column, keeping the last nonempty tile across
// groups of 32. A run can cross arbitrarily many empty or constant tiles.
// For unit weights each new run-owning tile closes its predecessor's last
// run. Only that successor writes the endpoint, except for the final run.
inline void sketch_column_offsets(device SketchInputBlock* blocks, uint tiles, bool unit_weights,
                                  device SketchStats* stats, uint lane) {
  uint3 totals(0);  // elements, nonmissing observations, runs
  float last = 0;
  uint owner = 0, owner_base = 0;
  uint lower = (1u << lane) - 1u;
  for (uint start = 0; start < tiles; start += 32u) {
    uint tile = start + lane;
    uint3 count(0);
    float first = 0, tail = 0;
    uint leading = 0;
    if (tile < tiles) {
      device const SketchInputBlock& block = blocks[tile];
      count = uint3(block.elements, block.nonmissing, block.runs);
      first = block.first;
      tail = block.last;
      leading = block.continued;
    }
    uint valid = simd_sum(uint(count.x != 0) << lane);
    uint prior = valid & lower;
    float prev = simd_shuffle(tail, 31u - clz(prior | 1u));
    uint continued = count.x && (prior || totals.x) && fp32_equal(first, prior ? prev : last);
    count.z -= continued;
    uint3 offset = totals + simd_prefix_exclusive_sum(count);
    if (tile < tiles) {
      blocks[tile].continued = continued;
      blocks[tile].run_offset = offset.z;
      if (!unit_weights) blocks[tile].offset = offset.x;
    }
    if (unit_weights) {
      uint owners = simd_sum(uint(count.z != 0) << lane);
      uint earlier = owners & lower;
      uint prev_lane = 31u - clz(earlier | 1u);
      uint prev_base = simd_shuffle(offset.x, prev_lane);
      if (count.z && offset.z) {
        uint end = offset.x + (continued ? leading : 0u);
        blocks[earlier ? start + prev_lane : owner].offset = end - (earlier ? prev_base : owner_base);
      }
      uint final_lane = 31u - clz(owners | 1u);
      uint base = simd_shuffle(offset.x, final_lane);
      if (owners) {
        owner = start + final_lane;
        owner_base = base;
      }
    }
    totals += simd_sum(count);
    float final_value = simd_shuffle(tail, 31u - clz(valid | 1u));
    if (valid) last = final_value;
  }
  if (!lane) {
    if (unit_weights && totals.z) blocks[owner].offset = totals.x - owner_base;
    *stats = SketchStats{totals.y, totals.x, totals.z, 0};
  }
}

// One SIMD group per feature and tile. The final run uses the
// extended endpoint supplied by sketch_column_offsets. Repeated float
// additions of one saturate at 2^24, including across tile boundaries.
inline void sketch_unit_tile(device const float2* source, SketchInputBlock block,
                             device float2* queue, uint lane) {
  for (uint i = block.continued + lane; i < block.runs; i += 32) {
    float2 entry = source[i];
    uint end = i + 1 < block.runs ? uint(source[i + 1].y) : block.offset;
    queue[block.run_offset + (i - block.continued)] =
        float2(entry.x, float(min(end - uint(entry.y), 1u << 24)));
  }
}

inline void sketch_compact_tile(device const float2* source, SketchInputBlock block,
                                device float2* compact, device uint* starts, uint lane) {
  bool new_run[4];
  float2 local[4];
  uint runs = 0;
  for (uint i = 0; i < 4; ++i) {
    uint index = lane * 4 + i;
    local[i] = index < block.elements ? source[index] : float2(0);
    new_run[i] = index < block.elements && (index ? !fp32_equal(local[i].x, source[index - 1].x) : !block.continued);
    runs += new_run[i];
  }
  uint run_offset = block.run_offset + simd_prefix_exclusive_sum(runs);
  for (uint i = 0; i < 4; ++i) {
    uint index = lane * 4 + i;
    if (index >= block.elements) continue;
    compact[block.offset + index] = local[i];
    if (new_run[i]) starts[run_offset++] = block.offset + index;
  }
}

inline float2 sketch_weighted_run(device const float2* compact, device const uint* starts,
                                   SketchStats stats, uint run) {
  uint begin = starts[run];
  uint end = run + 1 < stats.runs ? starts[run + 1] : stats.elements;
  float2 value = compact[begin];
  for (uint i = begin + 1; i < end; ++i) value.y = sketch_add(value.y, compact[i].y);
  return value;
}

// Eight independent feature segments per threadgroup. Each SIMD lane handles
// four consecutive rows, preserving the order of missing/zero-weight removal.
kernel void sketch_input_blocks(device const float* data [[buffer(0)]],
                                 device const float* weights [[buffer(1)]],
                                 device const uchar* categorical [[buffer(2)]],
                                 device float2* values [[buffer(3)]],
                                 device SketchInputBlock* blocks [[buffer(4)]],
                                 constant SketchInputParams& p [[buffer(5)]],
                                 uint2 block [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  uint feature = block.y * 8 + tid / 32, lane = tid & 31;
  if (feature >= p.cols) return;
  uint tiles = (p.rows + 127) / 128;
  ulong index = ulong(feature) * tiles + block.x;
  if (categorical[feature]) {
    if (!lane) blocks[index] = SketchInputBlock{};
    return;
  }
  sketch_input_tile(data + feature, weights, nullptr, block.x * 128, p.rows, p.cols,
                    p.unit_weights, values + ulong(feature) * p.stride + block.x * 128,
                    blocks + index, lane);
}

kernel void sketch_input_offsets(device SketchInputBlock* blocks [[buffer(0)]],
                                  device SketchStats* stats [[buffer(1)]],
                                  constant SketchInputParams& p [[buffer(2)]],
                                  uint feature [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]]) {
  uint tiles = (p.rows + 127) / 128;
  sketch_column_offsets(blocks + ulong(feature) * tiles, tiles, p.unit_weights, stats + feature, lane);
}

kernel void sketch_input_unit(device const float2* values [[buffer(0)]],
                              device const SketchInputBlock* blocks [[buffer(1)]],
                              device float2* queue [[buffer(2)]],
                              constant SketchInputParams& p [[buffer(3)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  uint feature = group.y * 8 + tid / 32, lane = tid & 31;
  if (feature >= p.cols) return;
  uint tiles = (p.rows + 127) / 128;
  auto block = blocks[ulong(feature) * tiles + group.x];
  ulong column = ulong(feature) * p.stride;
  auto source = values + column + group.x * 128;
  sketch_unit_tile(source, block, queue + column, lane);
}

kernel void sketch_input_compact(device const float2* values [[buffer(0)]],
                                  device const SketchInputBlock* blocks [[buffer(1)]],
                                  device float2* compact [[buffer(2)]],
                                  device uint* starts [[buffer(3)]],
                                  constant SketchInputParams& p [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  uint feature = group.y * 8 + tid / 32, lane = tid & 31;
  if (feature >= p.cols) return;
  uint tiles = (p.rows + 127) / 128;
  auto block = blocks[ulong(feature) * tiles + group.x];
  if (!block.elements) return;
  ulong column = ulong(feature) * p.stride;
  auto source = values + column + group.x * 128;
  sketch_compact_tile(source, block, compact + column, starts + column, lane);
}

kernel void sketch_input_runs(device const float2* compact [[buffer(0)]],
                               device const uint* starts [[buffer(1)]],
                               device const SketchStats* stats [[buffer(2)]],
                               device float2* queue [[buffer(3)]],
                               constant SketchInputParams& p [[buffer(4)]],
                               uint2 id [[thread_position_in_grid]]) {
  if (id.y >= p.cols || id.x >= stats[id.y].runs) return;
  ulong column = ulong(id.y) * p.stride;
  queue[column + id.x] = sketch_weighted_run(compact + column, starts + column, stats[id.y], id.x);
}

kernel void sketch_sort_blocks(device const float2* input [[buffer(0)]],
                                device const SketchBatch* batches [[buffer(1)]],
                                device float2* output [[buffer(2)]],
                                constant SketchParams& p [[buffer(3)]],
                                uint2 block [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  if (block.y >= p.tasks) return;
  auto task = batches[block.y];
  if (block.x * 256 >= task.stride) return;
  threadgroup uint2 values[256];
  uint index = block.x * 256 + tid;
  uint2 value = as_type<uint2>(index < task.size ? input[task.input + index] : float2(INFINITY, 0));
  // Missing values were removed before forming runs. Compare order keys
  // but exchange the original bits, including signed zeros and weights.
  // Only six of the 36 bitonic stages cross a SIMD-group boundary.
  for (uint k = 2; k <= 256; k <<= 1) {
    for (uint j = k >> 1; j; j >>= 1) {
      uint2 peer = bitonic_peer(value, values, tid, j);
      bool take_min = ((tid & k) == 0) == ((tid & j) == 0);
      uint a = fp32_order_key(as_type<float>(value.x));
      uint b = fp32_order_key(as_type<float>(peer.x));
      if (take_min ? b < a : b > a) value = peer;
    }
  }
  output[task.offset + index] = as_type<float2>(value);
}

kernel void sketch_merge_sorted(device const float2* input [[buffer(0)]],
                                 device const SketchBatch* batches [[buffer(1)]],
                                 device float2* output [[buffer(2)]],
                                 constant SketchParams& p [[buffer(3)]],
                                 uint2 id [[thread_position_in_grid]]) {
  if (id.y >= p.tasks) return;
  auto task = batches[id.y];
  // Both run lengths are multiples of 256, including the padded tail.
  // Find the co-rank of the first output, then merge a short contiguous
  // strip. Equal keys always consume the left run first.
  if (id.x >= task.stride / kSketchMergeItems) return;
  uint index = id.x * kSketchMergeItems;
  uint begin = index & ~(2 * p.width - 1);
  uint middle = min(begin + p.width, task.stride), end = min(begin + 2 * p.width, task.stride);
  auto source = input + task.offset;
  uint diagonal = index - begin, right_size = end - middle;
  uint lo = diagonal - min(diagonal, right_size), hi = min(diagonal, middle - begin);
  while (lo < hi) {
    uint mid = lo + (hi - lo) / 2;
    uint a = fp32_order_key(source[begin + mid].x);
    uint b = fp32_order_key(source[middle + diagonal - mid - 1].x);
    if (a <= b) lo = mid + 1;
    else hi = mid;
  }
  uint left = begin + lo, right = middle + diagonal - lo;
  for (uint i = 0; i < kSketchMergeItems; ++i) {
    float2 a = source[min(left, middle - 1)], b = source[min(right, end - 1)];
    bool take_left = left < middle && (right == end || fp32_order_key(a.x) <= fp32_order_key(b.x));
    output[task.offset + index + i] = take_left ? a : b;
    left += take_left;
    right += !take_left;
  }
}

template <bool Native>
inline float sketch_rank(uint k, float range, uint n, float begin) {
  if (Native) return 2 * ((float(k) * range) / float(n) + begin);
  return sketch_multiply(2, sketch_add(sketch_divide(sketch_multiply(float(k), range), float(n)), begin));
}

template <bool Native = false>
inline uint sketch_prune_serial(device float4* entries, uint size, uint capacity) {
  if (size <= capacity) return size;
  if (!capacity) return 0;
  if (capacity == 1) return 1;
  float begin = entries[0].y;
  float range = Native ? entries[size - 1].x - begin : sketch_subtract(entries[size - 1].x, begin);
  uint n = capacity - 1, count = 1, i = 1, last = 0;
  float4 tail = entries[size - 1], left = entries[1], right = entries[2];
  for (uint k = 1; k < n; ++k) {
    float rank = sketch_rank<Native>(k, range, n, begin);
    while (i < size - 1 && (Native ? rank >= right.y + right.x :
                                      fp32_greater_equal(rank, sketch_add(right.y, right.x)))) {
      ++i; left = right;
      if (i < size - 1) right = entries[i + 1];
    }
    if (i == size - 1) break;
    if (Native ? rank < (left.x + left.z) + (right.y - right.z) :
                 fp32_less(rank, sketch_add(sketch_min_next(left), sketch_max_previous(right)))) {
      if (i != last) { entries[count++] = left; last = i; }
    } else if (i + 1 != last) {
      entries[count++] = right; last = i + 1;
    }
  }
  if (last != size - 1) entries[count++] = tail;
  return count;
}

template <bool Native>
inline uint sketch_form_ordered(device const float2* source, SketchBatch task, device float4* output) {
  uint size = 0;
  float total = 0;
  for (uint i = 0; i < task.size;) {
    float2 value = source[i];
    uint j = i + 1;
    while (j < task.size && fp32_equal(source[j].x, value.x)) {
      float weight = source[j++].y;
      value.y = Native ? value.y + weight : sketch_add(value.y, weight);
    }
    float next = Native ? total + value.y : sketch_add(total, value.y);
    output[size++] = float4(total, next, value.y, value.x);
    total = next;
    i = j;
  }
  return sketch_prune_serial<Native>(output, size, task.limit);
}

inline uint sketch_summarize_ordered(device float2* source, SketchBatch task,
                                      device float4* output, device const float2* queue) {
  bool repair = false;
  for (uint i = 1; i < task.size; ++i) {
    float2 left = source[i - 1], right = source[i];
    if (fp32_equal(left.x, right.x) &&
        (as_type<uint>(left.x) != as_type<uint>(right.x) ||
         (!task.reserved && !fp32_equal(left.y, right.y)))) { repair = true; break; }
  }
  if (repair) {
    for (uint i = 0; i < task.size; ++i) source[i] = queue[task.input + i];
    sketch_tie_sort(source, task.size);
  }
  return sketch_form_ordered<false>(source, task, output);
}

kernel void sketch_summarize(device float2* input [[buffer(0)]],
                             device const SketchBatch* batches [[buffer(1)]],
                             device float4* summaries [[buffer(2)]],
                             device uint* sizes [[buffer(3)]],
                             device const float2* queue [[buffer(4)]],
                             constant SketchParams& p [[buffer(5)]],
                             uint batch [[thread_position_in_grid]]) {
  if (batch >= p.tasks) return;
  auto task = batches[batch];
  sizes[batch] = sketch_summarize_ordered(input + task.offset, task, summaries + task.offset, queue);
}

kernel void sketch_summarize_pending(device float2* input [[buffer(0)]],
                                     device const SketchBatch* batches [[buffer(1)]],
                                     device float4* summaries [[buffer(2)]],
                                     device uint* sizes [[buffer(3)]],
                                     device const float2* queue [[buffer(4)]],
                                     constant SketchParams& p [[buffer(5)]],
                                     uint batch [[thread_position_in_grid]]) {
  if (batch >= p.tasks || sizes[batch] != 0xffffffffu) return;
  auto task = batches[batch];
  sizes[batch] = sketch_summarize_ordered(input + task.offset, task, summaries + task.offset, queue);
}

inline uint sketch_combine_serial(device float4* current, uint n,
                                  device const float4* other, uint m,
                                  device float4* scratch) {
  if (!m) return n;
  if (!n) {
    for (uint i = 0; i < m; ++i) current[i] = other[i];
    return m;
  }
  uint a = 0, b = 0, count = 0;
  float previous_a = 0, previous_b = 0;
  while (a < n && b < m) {
    float4 x = current[a], y = other[b], result;
    if (fp32_equal(x.w, y.w)) {
      result = float4(sketch_add(x.x, y.x), sketch_add(x.y, y.y), sketch_add(x.z, y.z), x.w);
      previous_a = sketch_min_next(x); previous_b = sketch_min_next(y);
      ++a; ++b;
    } else if (fp32_less(x.w, y.w)) {
      result = float4(sketch_add(x.x, previous_b), sketch_add(x.y, sketch_max_previous(y)), x.z, x.w);
      previous_a = sketch_min_next(x); ++a;
    } else {
      result = float4(sketch_add(y.x, previous_a), sketch_add(y.y, sketch_max_previous(x)), y.z, y.w);
      previous_b = sketch_min_next(y); ++b;
    }
    scratch[count++] = result;
  }
  float tail_a = current[n - 1].y, tail_b = other[m - 1].y;
  while (a < n) {
    auto x = current[a++];
    scratch[count++] = float4(sketch_add(x.x, previous_b), sketch_add(x.y, tail_b), x.z, x.w);
  }
  while (b < m) {
    auto y = other[b++];
    scratch[count++] = float4(sketch_add(y.x, previous_a), sketch_add(y.y, tail_a), y.z, y.w);
  }
  float previous_min = 0, previous_max = 0;
  for (uint i = 0; i < count; ++i) {
    auto entry = scratch[i];
    if (fp32_less(entry.x, previous_min)) entry.x = previous_min;
    else previous_min = entry.x;
    if (fp32_less(entry.y, previous_max)) entry.y = previous_max;
    if (fp32_less(entry.y, sketch_min_next(entry))) entry.y = sketch_min_next(entry);
    previous_max = entry.y;
    current[i] = entry;
  }
  return count;
}

#include "sketch_merge.metal.h"
#include "sketch_summary.metal.h"
#include "sketch_weighted.metal.h"

kernel void sketch_reduce_serial(device const float4* summaries [[buffer(0)]],
                                 device const uint* sizes [[buffer(1)]],
                                 device const SketchBatch* batches [[buffer(2)]],
                                 device const SketchFeature* features [[buffer(3)]],
                                 device float4* levels [[buffer(4)]],
                                 device float4* workspace [[buffer(5)]],
                                 device SketchStats* stats [[buffer(6)]],
                                 constant SketchParams& p [[buffer(7)]],
                                 uint feature [[thread_position_in_grid]]) {
  if (feature >= p.features) return;
  auto column = features[feature];
  auto current = workspace + column.work_offset;
  auto scratch = current + 2 * column.limit;
  auto resident = levels + column.level_offset;
  uint counts[64] = {};
  for (uint batch = column.batch_begin; batch < column.batch_begin + column.batches; ++batch) {
    uint n = sizes[batch], level = 0;
    auto source = summaries + batches[batch].offset;
    for (uint i = 0; i < n; ++i) current[i] = source[i];
    while (true) {
      n = sketch_prune_serial(current, n, column.limit);
      n = sketch_combine_serial(current, n, resident + ulong(level) * column.limit, counts[level], scratch);
      counts[level] = 0;
      if (n <= column.limit) break;
      ++level;
    }
    counts[level] = n;
    for (uint i = 0; i < n; ++i) resident[ulong(level) * column.limit + i] = current[i];
  }
  uint n = 0;
  for (uint level = 0; level < column.levels; ++level) {
    n = sketch_combine_serial(current, n, resident + ulong(level) * column.limit, counts[level], scratch);
    n = sketch_prune_serial(current, n, max(column.budget, column.limit));
  }
  stats[feature].summary = sketch_prune_serial(current, n, column.budget);
}

inline void sketch_cuts_serial(device const float4* workspace,
                                device const SketchFeature* features,
                                device const SketchStats* stats,
                                device float* cuts, device uint* counts,
                                device float* minima, device const uchar* categorical,
                                constant MatrixParams& p, uint feature) {
  if (feature >= p.cols) return;
  auto output = cuts + ulong(feature) * p.bins;
  if (categorical[feature]) {
    for (uint i = 0; i < counts[feature]; ++i) output[i] = float(i);
    minima[feature] = 0;
    return;
  }
  minima[feature] = -INFINITY;
  uint size = stats[feature].summary, count = 0;
  if (!size) { output[0] = 1e-5f; counts[feature] = 1; return; }
  auto entries = workspace + features[feature].work_offset;
  if (size <= p.numeric_bins) {
    float last = entries[0].w;
    for (uint i = 1; i < size; ++i) {
      float value = entries[i].w;
      if (fp32_less(last, value)) { output[count++] = value; last = value; }
    }
  } else {
    float last = entries[0].w;
    uint next = 1, cursor = 0;
    ulong total = cox_float_bits(entries[size - 1].y), denominator = sketch_integer_bits(p.numeric_bins);
    for (uint i = 1; i < p.numeric_bins; ++i) {
      ulong rank = cox_scale_bits(cox_divide_bits(cox_multiply_bits(sketch_integer_bits(i), total), denominator), 1);
      while (cursor < size - 2 && rank >= cox_float_bits(sketch_add(entries[cursor + 1].x, entries[cursor + 1].y))) ++cursor;
      float boundary = sketch_add(sketch_min_next(entries[cursor]), sketch_max_previous(entries[cursor + 1]));
      float value = entries[cursor + uint(isnan(boundary) || rank >= cox_float_bits(boundary))].w;
      if (fp32_less_equal(value, last)) {
        while (next < size && fp32_less_equal(entries[next].w, last)) ++next;
        if (next == size) break;
        value = entries[next].w;
      } else if (next < size && fp32_less_equal(entries[next].w, value)) {
        do { ++next; } while (next < size && fp32_less_equal(entries[next].w, value));
      }
      output[count++] = value;
      last = value;
    }
  }
  float tail = entries[size - 1].w;
  output[count++] = tail + (fabs(tail) + 1e-5f);
  counts[feature] = count;
}

kernel void sketch_cuts(device const float4* workspace [[buffer(0)]],
                        device const SketchFeature* features [[buffer(1)]],
                        device const SketchStats* stats [[buffer(2)]],
                        device float* cuts [[buffer(3)]],
                        device uint* counts [[buffer(4)]],
                        device float* minima [[buffer(5)]],
                        device const uchar* categorical [[buffer(6)]],
                        constant MatrixParams& p [[buffer(7)]],
                        uint feature [[thread_position_in_grid]]) {
  sketch_cuts_serial(workspace, features, stats, cuts, counts, minima, categorical, p, feature);
}

#include "sketch_cuts.metal.h"
