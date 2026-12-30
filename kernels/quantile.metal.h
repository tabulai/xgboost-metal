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

// ---------------------------------------------------------------------------
// Phase 2 fast quantile sketching kernels:
// 1. Coalesced column-chunked input prep (SoA 4B vals + 1B pos for unit weights)
// 2. Single-TG 4-pass 8-bit warp-multisplit LSD radix sort (+ fused summary)
// 3. Monotonic-walk integer prune + wide parallel carry tree + pointer-swap reducer
// All kernels preserve 100% bit-exact cuts, signed zeros, subnormals, and weights.
// ---------------------------------------------------------------------------

struct SketchChunkInputParams {
  uint rows, cols, col_begin, chunk_cols;
  uint stride, unit_weights, padding0, padding1;
};

struct SketchFastBatch {
  ulong input;        // offset in vals (float) or queue (float2)
  ulong sort_offset;  // offset in tmpA / tmpB (elements)
  ulong sum_offset;   // offset in summaries / partial / carry_scratch (float4s)
  uint size;          // number of elements in batch
  uint limit;         // summary capacity limit
  uint flags;         // bit 0: 4B float unit input (in vals), bit 1: exact integer weights
  uint padding;
};

// 1-to-1 order-preserving bijection on all non-NaN binary32 values.
// -0.0f -> 0x7fffffff, +0.0f -> 0x80000000; exact original bits are recovered
// by fp32_from_reversible_key. Batches with BOTH -0.0f and +0.0f trigger the
// exact tie-sort repair path.
inline uint fp32_reversible_key(float value) {
  uint bits = as_type<uint>(value);
  return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}
inline float fp32_from_reversible_key(uint key) {
  uint bits = key ^ ((key & 0x80000000u) ? 0x80000000u : 0xffffffffu);
  return as_type<float>(bits);
}

// Coalesced 8-column x 128-row input tile for unit-weight dense chunks.
// Stores 4B value + 1B intra-tile position (SoA). When a column has
// stat.runs == rows, `vals` is already the contiguous column-major input
// and no compaction pass is needed.
kernel void sketch_chunk_input_blocks_unit(device const float* data [[buffer(0)]],
                                           device const uchar* categorical [[buffer(1)]],
                                           device float* vals [[buffer(2)]],
                                           device uchar* pos [[buffer(3)]],
                                           device SketchInputBlock* blocks [[buffer(4)]],
                                           constant SketchChunkInputParams& p [[buffer(5)]],
                                           uint2 block [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float tile[8][129];
  uint c_local = tid & 7u;
  uint r_base = tid >> 3;  // 0..31
  uint c_in_chunk = block.y * 8u + c_local;
  uint g_col = p.col_begin + c_in_chunk;
  bool col_ok = c_in_chunk < p.chunk_cols && !categorical[g_col];
  uint row_start = block.x * 128u;
  for (uint k = 0u; k < 4u; ++k) {
    uint r_off = r_base + k * 32u;
    uint row = row_start + r_off;
    tile[c_local][r_off] = (col_ok && row < p.rows) ? data[ulong(row) * p.cols + g_col] : NAN;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint warp = tid >> 5;
  uint lane = tid & 31u;
  uint col_c = block.y * 8u + warp;
  if (col_c >= p.chunk_cols) return;
  uint tiles = (p.rows + 127u) / 128u;
  ulong blk_idx = ulong(col_c) * tiles + block.x;
  if (categorical[p.col_begin + col_c]) {
    if (!lane) blocks[blk_idx] = SketchInputBlock{};
    return;
  }

  float local[4];
  bool valid[4];
  uint count = 0u;
  float first = 0.0f, last = 0.0f;
  for (uint i = 0u; i < 4u; ++i) {
    float v = tile[warp][lane * 4u + i];
    local[i] = v;
    valid[i] = !isnan(v);
    if (valid[i]) {
      if (!count) first = v;
      last = v;
      ++count;
    }
  }
  uint mask = simd_sum(uint(count != 0u) << lane);
  uint before = mask & ((1u << lane) - 1u);
  uint prev_lane = before ? 31u - clz(before) : 0u;
  float previous = simd_shuffle(last, prev_lane);
  bool have_prev = before != 0u;
  uint offset = simd_prefix_exclusive_sum(count);
  uint runs = 0u, element = 0u, starts = 0u, leading = 128u;
  for (uint i = 0u; i < 4u; ++i) if (valid[i]) {
    bool start = !have_prev || !fp32_equal(local[i], previous);
    if (start) {
      starts |= 1u << i;
      if (offset + element) leading = min(leading, offset + element);
    }
    ++element;
    runs += start;
    previous = local[i];
    have_prev = true;
  }
  uint total = simd_sum(count);
  uint total_runs = simd_sum(runs);
  leading = min(total, simd_min(leading));
  uint dest = simd_prefix_exclusive_sum(runs);
  ulong out_base = ulong(col_c) * p.stride + row_start;
  for (uint i = 0u; i < 4u; ++i) if (valid[i]) {
    if ((starts >> i) & 1u) {
      vals[out_base + dest] = local[i];
      pos[out_base + dest] = uchar(offset);
      ++dest;
    }
    ++offset;
  }
  uint first_lane = mask ? 31u - clz(mask & (~mask + 1u)) : 0u;
  uint last_lane = mask ? 31u - clz(mask) : 0u;
  float first_val = simd_shuffle(first, first_lane);
  float last_val = simd_shuffle(last, last_lane);
  if (!lane) blocks[blk_idx] = SketchInputBlock{total, total, total_runs, 0u, first_val, last_val, 0u, leading};
}

// Coalesced 8-column x 128-row input tile for weighted dense chunks.
kernel void sketch_chunk_input_blocks_weighted(device const float* data [[buffer(0)]],
                                               device const float* weights [[buffer(1)]],
                                               device const uchar* categorical [[buffer(2)]],
                                               device float2* values [[buffer(3)]],
                                               device SketchInputBlock* blocks [[buffer(4)]],
                                               constant SketchChunkInputParams& p [[buffer(5)]],
                                               uint2 block [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float tile[8][129];
  threadgroup float w_tile[128];
  uint c_local = tid & 7u;
  uint r_base = tid >> 3;
  uint c_in_chunk = block.y * 8u + c_local;
  uint g_col = p.col_begin + c_in_chunk;
  bool col_ok = c_in_chunk < p.chunk_cols && !categorical[g_col];
  uint row_start = block.x * 128u;
  for (uint k = 0u; k < 4u; ++k) {
    uint r_off = r_base + k * 32u;
    uint row = row_start + r_off;
    tile[c_local][r_off] = (col_ok && row < p.rows) ? data[ulong(row) * p.cols + g_col] : NAN;
  }
  if (tid < 128u) {
    uint row = row_start + tid;
    w_tile[tid] = row < p.rows ? weights[row] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint warp = tid >> 5;
  uint lane = tid & 31u;
  uint col_c = block.y * 8u + warp;
  if (col_c >= p.chunk_cols) return;
  uint tiles = (p.rows + 127u) / 128u;
  ulong blk_idx = ulong(col_c) * tiles + block.x;
  if (categorical[p.col_begin + col_c]) {
    if (!lane) blocks[blk_idx] = SketchInputBlock{};
    return;
  }

  float2 local[4];
  bool valid[4];
  uint count = 0u, nonmissing = 0u;
  float first = 0.0f, last = 0.0f;
  for (uint i = 0u; i < 4u; ++i) {
    uint r_off = lane * 4u + i;
    float v = tile[warp][r_off];
    float w = w_tile[r_off];
    nonmissing += !isnan(v);
    valid[i] = !isnan(v) && (as_type<uint>(w) & 0x7fffffffu) != 0u;
    local[i] = float2(v, w);
    if (valid[i]) {
      if (!count) first = v;
      last = v;
      ++count;
    }
  }
  uint mask = simd_sum(uint(count != 0u) << lane);
  uint before = mask & ((1u << lane) - 1u);
  uint prev_lane = before ? 31u - clz(before) : 0u;
  float previous = simd_shuffle(last, prev_lane);
  bool have_prev = before != 0u;
  uint offset = simd_prefix_exclusive_sum(count);
  uint runs = 0u, element = 0u;
  device float2* out = values + ulong(col_c) * p.stride + row_start;
  for (uint i = 0u; i < 4u; ++i) if (valid[i]) {
    bool start = !have_prev || !fp32_equal(local[i].x, previous);
    out[offset + element] = local[i];
    ++element;
    runs += start;
    previous = local[i].x;
    have_prev = true;
  }
  uint total = simd_sum(count);
  uint total_nonmissing = simd_sum(nonmissing);
  uint total_runs = simd_sum(runs);
  uint first_lane = mask ? 31u - clz(mask & (~mask + 1u)) : 0u;
  uint last_lane = mask ? 31u - clz(mask) : 0u;
  float first_val = simd_shuffle(first, first_lane);
  float last_val = simd_shuffle(last, last_lane);
  if (!lane) blocks[blk_idx] = SketchInputBlock{total, total_nonmissing, total_runs, 0u, first_val, last_val, 0u, 128u};
}

// 8-warp (256-thread) parallel column offset scan: 8x fewer iterations than 1-warp
// `sketch_column_offsets` while producing 100% bit-identical cross-tile run continuity
// and unit-weight run-owner closures.
kernel void sketch_chunk_input_offsets(device SketchInputBlock* blocks [[buffer(0)]],
                                       device SketchStats* stats [[buffer(1)]],
                                       constant SketchChunkInputParams& p [[buffer(2)]],
                                       uint feature [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  uint tiles = (p.rows + 127u) / 128u;
  device SketchInputBlock* col_blocks = blocks + ulong(feature) * tiles;
  bool unit_weights = p.unit_weights != 0u;

  threadgroup uint tg_valid[8];
  threadgroup float tg_last[8];
  threadgroup uint3 tg_sum[8];
  threadgroup uint tg_own_valid[8];
  threadgroup uint tg_own_tile[8];
  threadgroup uint tg_own_base[8];

  uint warp = tid >> 5;
  uint lane = tid & 31u;
  uint lower = (1u << lane) - 1u;

  uint3 totals(0u);
  float last = 0.0f;
  uint owner = 0u, owner_base = 0u;

  for (uint start = 0u; start < tiles; start += 256u) {
    uint tile = start + tid;
    uint3 count(0u);
    float first = 0.0f, tail = 0.0f;
    uint leading = 0u;
    if (tile < tiles) {
      device const SketchInputBlock& blk = col_blocks[tile];
      count = uint3(blk.elements, blk.nonmissing, blk.runs);
      first = blk.first;
      tail = blk.last;
      leading = blk.continued;
    }

    uint valid = simd_sum(uint(count.x != 0u) << lane);
    float w_last = simd_shuffle(tail, 31u - clz(valid | 1u));
    if (!lane) {
      tg_valid[warp] = uint(valid != 0u);
      tg_last[warp] = w_last;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint prior = valid & lower;
    float warp_prev_tail = simd_shuffle(tail, 31u - clz(prior | 1u));
    bool have_prev = false;
    float prev = last;
    if (prior != 0u) {
      prev = warp_prev_tail;
      have_prev = true;
    } else {
      for (int w = int(warp) - 1; w >= 0; --w) {
        if (tg_valid[w]) {
          prev = tg_last[w];
          have_prev = true;
          break;
        }
      }
      if (!have_prev && totals.x != 0u) {
        prev = last;
        have_prev = true;
      }
    }
    uint continued = (count.x != 0u) && have_prev && fp32_equal(first, prev);
    count.z -= continued;

    uint3 w_off = simd_prefix_exclusive_sum(count);
    uint3 w_sum = simd_sum(count);
    if (!lane) tg_sum[warp] = w_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint3 warp_base(0u);
    for (uint w = 0u; w < warp; ++w) warp_base += tg_sum[w];
    uint3 offset = totals + warp_base + w_off;

    if (tile < tiles) {
      col_blocks[tile].continued = continued;
      col_blocks[tile].run_offset = offset.z;
      if (!unit_weights) col_blocks[tile].offset = offset.x;
    }

    if (unit_weights) {
      uint owners = simd_sum(uint(count.z != 0u) << lane);
      uint fl = 31u - clz(owners | 1u);
      uint fbase = simd_shuffle(offset.x, fl);
      uint earlier = owners & lower;
      uint pl = 31u - clz(earlier | 1u);
      uint warp_prev_base = simd_shuffle(offset.x, pl);
      if (!lane) {
        tg_own_valid[warp] = uint(owners != 0u);
        tg_own_tile[warp] = start + warp * 32u + fl;
        tg_own_base[warp] = fbase;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (count.z != 0u && offset.z != 0u) {
        uint prev_owner = owner;
        uint prev_base = owner_base;
        if (earlier != 0u) {
          prev_owner = start + warp * 32u + pl;
          prev_base = warp_prev_base;
        } else {
          for (int w = int(warp) - 1; w >= 0; --w) {
            if (tg_own_valid[w]) {
              prev_owner = tg_own_tile[w];
              prev_base = tg_own_base[w];
              break;
            }
          }
        }
        uint end_pos = offset.x + (continued ? leading : 0u);
        col_blocks[prev_owner].offset = end_pos - prev_base;
      }
      for (int w = 7; w >= 0; --w) {
        if (tg_own_valid[w]) {
          owner = tg_own_tile[w];
          owner_base = tg_own_base[w];
          break;
        }
      }
    }

    uint3 iter_sum(0u);
    for (uint w = 0u; w < 8u; ++w) iter_sum += tg_sum[w];
    totals += iter_sum;
    for (int w = 7; w >= 0; --w) {
      if (tg_valid[w]) {
        last = tg_last[w];
        break;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!tid) {
    if (unit_weights && totals.z) col_blocks[owner].offset = totals.x - owner_base;
    stats[feature] = SketchStats{totals.y, totals.x, totals.z, 0u};
  }
}

// Compacts unit-weight columns that had missing values or consecutive runs.
// Per-column output byte offsets (in `compact_buf`) are provided in `col_offsets`:
// - runs == rows: skipped (already contiguous in `vals`)
// - runs == elements < rows: 4B floats at `compact_buf + col_offsets[c]`
// - runs < elements: 8B float2(value, run_weight) at `compact_buf + col_offsets[c]`
kernel void sketch_chunk_input_unit_compact(device const float* vals [[buffer(0)]],
                                            device const uchar* pos [[buffer(1)]],
                                            device const SketchInputBlock* blocks [[buffer(2)]],
                                            device const SketchStats* stats [[buffer(3)]],
                                            device const ulong* col_offsets [[buffer(4)]],
                                            device uchar* compact_buf [[buffer(5)]],
                                            constant SketchChunkInputParams& p [[buffer(6)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
  uint col_c = group.y * 8u + (tid >> 5);
  uint lane = tid & 31u;
  if (col_c >= p.chunk_cols) return;
  auto st = stats[col_c];
  if (st.runs == p.rows || !st.runs) return;
  uint tiles = (p.rows + 127u) / 128u;
  auto block = blocks[ulong(col_c) * tiles + group.x];
  ulong src_base = ulong(col_c) * p.stride + group.x * 128u;
  ulong byte_off = col_offsets[col_c];
  if (st.runs == st.elements) {
    device float* out_vals = reinterpret_cast<device float*>(compact_buf + byte_off);
    for (uint i = block.continued + lane; i < block.runs; i += 32u)
      out_vals[block.run_offset + (i - block.continued)] = vals[src_base + i];
  } else {
    device float2* out_pairs = reinterpret_cast<device float2*>(compact_buf + byte_off);
    for (uint i = block.continued + lane; i < block.runs; i += 32u) {
      float v = vals[src_base + i];
      uint start = uint(pos[src_base + i]);
      uint end = i + 1u < block.runs ? uint(pos[src_base + i + 1u]) : block.offset;
      out_pairs[block.run_offset + (i - block.continued)] =
          float2(v, float(min(end - start, 1u << 24)));
    }
  }
}

// Materializes all unit-weight columns of a chunk from SoA (vals, pos, blocks)
// into float2(value, run_weight) queue for the general (non-fast) sketch path.
kernel void sketch_chunk_materialize_unit_f2(device const float* vals [[buffer(0)]],
                                             device const uchar* pos [[buffer(1)]],
                                             device const SketchInputBlock* blocks [[buffer(2)]],
                                             device const SketchStats* stats [[buffer(3)]],
                                             device float2* queue [[buffer(4)]],
                                             constant SketchChunkInputParams& p [[buffer(5)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]]) {
  uint col_c = group.y * 8u + (tid >> 5);
  uint lane = tid & 31u;
  if (col_c >= p.chunk_cols) return;
  if (!stats[col_c].runs) return;
  uint tiles = (p.rows + 127u) / 128u;
  auto block = blocks[ulong(col_c) * tiles + group.x];
  ulong src_base = ulong(col_c) * p.stride + group.x * 128u;
  ulong col_base = ulong(col_c) * p.stride;
  for (uint i = block.continued + lane; i < block.runs; i += 32u) {
    float v = vals[src_base + i];
    uint start = uint(pos[src_base + i]);
    uint end = i + 1u < block.runs ? uint(pos[src_base + i + 1u]) : block.offset;
    queue[col_base + block.run_offset + (i - block.continued)] =
        float2(v, float(min(end - start, 1u << 24)));
  }
}

// Prefix-sum across 256 (8 warps) or 512 (16 warps) threads.
template <uint Warps>
inline uint sketch_prefix_count_n(uint value, uint tid, threadgroup uint* storage) {
  uint lane = tid & 31u, warp = tid >> 5;
  uint local = simd_prefix_exclusive_sum(value), total = simd_sum(value);
  if (!lane) storage[warp] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!warp) {
    uint count = lane < Warps ? storage[lane] : 0u;
    uint prefix = simd_prefix_exclusive_sum(count), all = simd_sum(count);
    if (lane < Warps) storage[lane] = prefix;
    if (!lane) storage[Warps] = all;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return local + storage[warp];
}

// Zero-spill monotonic-walk parallel prune for exact integer ranks (256 or 512 threads).
// Caches `entries[left]` and `entries[left + 1]` in registers across monotonic walk
// to cut global reads by ~3x. Caller guarantees capacity <= 4098 and size <= 65535.
template <uint Threads>
inline uint sketch_prune_fast_to(device const float4* entries, uint size, uint capacity,
                                 device float4* output, uint tid,
                                 threadgroup uint* scan, threadgroup ushort* tg_sel) {
  constexpr uint Warps = Threads / 32u;
  if (size <= capacity) {
    for (uint i = tid; i < size; i += Threads) output[i] = entries[i];
    threadgroup_barrier(mem_flags::mem_device);
    return size;
  }
  if (capacity < 2u) {
    if (capacity == 1u && !tid) output[0] = entries[0];
    threadgroup_barrier(mem_flags::mem_device);
    return capacity;
  }
  uint chunk = (capacity + Threads - 1u) / Threads;
  uint k_begin = min(tid * chunk, capacity);
  uint k_end = min(k_begin + chunk, capacity);
  float begin_r = entries[0].y;
  float range = entries[size - 1u].x - begin_r;
  uint n_div = capacity - 1u;

  uint local_unique = 0u;
  uint first_sel = 0xffffffffu, last_sel = 0xffffffffu;
  uint left = 1u;
  float4 cur_a = float4(0.0f), cur_b = float4(0.0f);
  bool have_left = false;

  for (uint k = k_begin; k < k_end; ++k) {
    uint s;
    if (k == 0u) {
      s = 0u;
    } else if (k == n_div) {
      s = size - 1u;
    } else {
      float rank = sketch_rank<true>(k, range, n_div, begin_r);
      if (!have_left) {
        uint lo = 2u, hi = size;
        while (lo < hi) {
          uint mid = lo + ((hi - lo) >> 1);
          auto e = entries[mid];
          if (rank >= e.y + e.x) lo = mid + 1u;
          else hi = mid;
        }
        left = lo - 1u;
        cur_a = entries[left];
        if (left + 1u < size) cur_b = entries[left + 1u];
        have_left = true;
      } else {
        while (left + 1u < size && rank >= cur_b.y + cur_b.x) {
          ++left;
          cur_a = cur_b;
          if (left + 1u < size) cur_b = entries[left + 1u];
        }
      }
      s = (left == size - 1u) ? left : (left + uint(rank >= (cur_a.x + cur_a.z) + (cur_b.y - cur_b.z)));
    }
    tg_sel[k] = ushort(s);
    if (k == k_begin) {
      first_sel = last_sel = s;
      local_unique = 1u;
    } else if (s != last_sel) {
      ++local_unique;
      last_sel = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  bool drop_first = (tid > 0u && k_begin < k_end) && (first_sel == uint(tg_sel[k_begin - 1u]));
  uint unique = local_unique - uint(drop_first);
  uint out_pos = sketch_prefix_count_n<Warps>(unique, tid, scan);
  if (k_begin < k_end) {
    uint prev = (k_begin > 0u) ? uint(tg_sel[k_begin - 1u]) : 0xffffffffu;
    for (uint k = k_begin; k < k_end; ++k) {
      uint s = uint(tg_sel[k]);
      if (s != prev) {
        output[out_pos++] = entries[s];
        prev = s;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  return scan[Warps];
}

// Zero-spill monotonic-walk prune from compact grouped uint2(group_end, group_key)
// directly into float4 summaries.
inline uint sketch_prune_groups_to(device const uint2* groups, uint size, uint capacity,
                                   device float4* output, device uint* dev_sel, uint tid,
                                   threadgroup uint* scan, threadgroup ushort* tg_sel) {
  bool use_tg = (capacity <= 4098u && size <= 65535u);
  uint chunk = (capacity + 255u) / 256u;
  uint k_begin = min(tid * chunk, capacity);
  uint k_end = min(k_begin + chunk, capacity);
  float begin_r = float(groups[0].x);
  float range = float(groups[size - 2u].x) - begin_r;
  uint n_div = capacity - 1u;

  uint local_unique = 0u;
  uint first_sel = 0xffffffffu, last_sel = 0xffffffffu;
  uint left = 1u;
  bool have_left = false;

  for (uint k = k_begin; k < k_end; ++k) {
    uint s;
    if (k == 0u) {
      s = 0u;
    } else if (k == n_div) {
      s = size - 1u;
    } else {
      float rank = sketch_rank<true>(k, range, n_div, begin_r);
      if (!have_left) {
        uint lo = 2u, hi = size;
        while (lo < hi) {
          uint mid = lo + ((hi - lo) >> 1);
          float ey = float(groups[mid].x);
          float ex = float(groups[mid - 1u].x);
          if (rank >= ey + ex) lo = mid + 1u;
          else hi = mid;
        }
        left = lo - 1u;
        have_left = true;
      } else {
        while (left + 1u < size) {
          float ey = float(groups[left + 1u].x);
          float ex = float(groups[left].x);
          if (rank >= ey + ex) ++left;
          else break;
        }
      }
      if (left == size - 1u) {
        s = left;
      } else {
        float ax = float(groups[left - 1u].x);
        float az = float(groups[left].x - groups[left - 1u].x);
        float by = float(groups[left + 1u].x);
        float bz = float(groups[left + 1u].x - groups[left].x);
        s = left + uint(rank >= (ax + az) + (by - bz));
      }
    }
    if (use_tg) tg_sel[k] = ushort(s);
    else dev_sel[k] = s;
    if (k == k_begin) {
      first_sel = last_sel = s;
      local_unique = 1u;
    } else if (s != last_sel) {
      ++local_unique;
      last_sel = s;
    }
  }
  if (use_tg) threadgroup_barrier(mem_flags::mem_threadgroup);
  else threadgroup_barrier(mem_flags::mem_device);

  bool drop_first = false;
  if (tid > 0u && k_begin < k_end) {
    uint prev = use_tg ? uint(tg_sel[k_begin - 1u]) : dev_sel[k_begin - 1u];
    drop_first = (first_sel == prev);
  }
  uint unique = local_unique - uint(drop_first);
  uint out_pos = sketch_prefix_count(unique, tid, scan);
  if (k_begin < k_end) {
    uint prev = (k_begin > 0u) ? (use_tg ? uint(tg_sel[k_begin - 1u]) : dev_sel[k_begin - 1u]) : 0xffffffffu;
    for (uint k = k_begin; k < k_end; ++k) {
      uint s = use_tg ? uint(tg_sel[k]) : dev_sel[k];
      if (s != prev) {
        uint prev_e = s ? groups[s - 1u].x : 0u;
        uint2 grp = groups[s];
        output[out_pos++] = float4(float(prev_e), float(grp.x), float(grp.x - prev_e),
                                   fp32_from_reversible_key(grp.y));
        prev = s;
      }
    }
  }
  return scan[8];
}

// Warp-multisplit 8-bit matching helper (100% stable for passes 1..3 scatter).
inline uint warp_match_byte(uint digit, uint valid_mask) {
  uint match = valid_mask;
  for (uint b = 0u; b < 8u; ++b) {
    bool bit = ((digit >> b) & 1u) != 0u;
    uint ballot = uint(simd_vote::vote_t(simd_ballot(bit)));
    match &= bit ? ballot : ~ballot;
  }
  return match;
}

// Prefix-sum the 8x256 atomic per-warp radix histogram in place (zero stack arrays).
inline void radix_prefix_hist_atomic(threadgroup atomic_uint* warp_hist, uint tid, threadgroup uint* scan) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint c0 = atomic_load_explicit(warp_hist + 0u * 256u + tid, memory_order_relaxed);
  uint c1 = atomic_load_explicit(warp_hist + 1u * 256u + tid, memory_order_relaxed);
  uint c2 = atomic_load_explicit(warp_hist + 2u * 256u + tid, memory_order_relaxed);
  uint c3 = atomic_load_explicit(warp_hist + 3u * 256u + tid, memory_order_relaxed);
  uint c4 = atomic_load_explicit(warp_hist + 4u * 256u + tid, memory_order_relaxed);
  uint c5 = atomic_load_explicit(warp_hist + 5u * 256u + tid, memory_order_relaxed);
  uint c6 = atomic_load_explicit(warp_hist + 6u * 256u + tid, memory_order_relaxed);
  uint c7 = atomic_load_explicit(warp_hist + 7u * 256u + tid, memory_order_relaxed);
  uint total = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
  uint base = sketch_prefix_count(total, tid, scan);
  atomic_store_explicit(warp_hist + 0u * 256u + tid, base, memory_order_relaxed); base += c0;
  atomic_store_explicit(warp_hist + 1u * 256u + tid, base, memory_order_relaxed); base += c1;
  atomic_store_explicit(warp_hist + 2u * 256u + tid, base, memory_order_relaxed); base += c2;
  atomic_store_explicit(warp_hist + 3u * 256u + tid, base, memory_order_relaxed); base += c3;
  atomic_store_explicit(warp_hist + 4u * 256u + tid, base, memory_order_relaxed); base += c4;
  atomic_store_explicit(warp_hist + 5u * 256u + tid, base, memory_order_relaxed); base += c5;
  atomic_store_explicit(warp_hist + 6u * 256u + tid, base, memory_order_relaxed); base += c6;
  atomic_store_explicit(warp_hist + 7u * 256u + tid, base, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Single-TG 4-pass 8-bit LSD radix sort + fused summary formation for compact
// unit-weight batches (both 4B float unit-weight AND 8B float2 run-encoded unit-weight!).
// Uses `partial[sum_offset]` as ping-pong scratch (`2*N` uints for 4B; paired with
// `carry_scratch[sum_offset]` for 8B float2), eliminating separate tmpA/tmpB allocations.
// Uses TG atomic counting + atomic pass-0 scatter + stable warp-multisplit passes 1..3.
// Shares ONE 8.2 KiB TG buffer between warp_hist[8][256] and tg_sel[4098].
kernel void sketch_radix_sort_u32_summarize(device const float* input_vals [[buffer(0)]],
                                            device const uchar* compact_buf [[buffer(1)]],
                                            device const SketchFastBatch* batches [[buffer(2)]],
                                            device float4* summaries [[buffer(3)]],
                                            device float4* partial [[buffer(4)]],
                                            device float4* carry_scratch [[buffer(5)]],
                                            device uint* sizes [[buffer(6)]],
                                            constant SketchParams& p [[buffer(7)]],
                                            uint batch [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
  if (batch >= p.tasks) return;
  auto task = batches[batch];
  uint N = task.size;
  if (!N) {
    if (!tid) sizes[batch] = 0u;
    return;
  }
  device float4* output = summaries + task.sum_offset;

  threadgroup uint tg_mem[2056];  // 8.2 KiB: atomic warp_hist[8][256] OR ushort tg_sel[4098]
  threadgroup atomic_uint* warp_hist = reinterpret_cast<threadgroup atomic_uint*>(tg_mem);
  threadgroup ushort* tg_sel = reinterpret_cast<threadgroup ushort*>(tg_mem);
  threadgroup uint scan[9];
  threadgroup uint tg_meta[3][8];

  uint warp = tid >> 5;
  uint lane = tid & 31u;
  uint per_warp = (N + 7u) >> 3;
  uint w_begin = min(warp * per_warp, N);
  uint w_end = min(w_begin + per_warp, N);
  uint lane_mask = (1u << lane) - 1u;

  for (uint w = 0u; w < 8u; ++w)
    atomic_store_explicit(warp_hist + w * 256u + tid, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (task.flags & 1u) {
    // 4-byte float unit-weight path (no runs: every element has weight 1.0f).
    device const float* src_f = (task.flags & 4u)
        ? (reinterpret_cast<device const float*>(compact_buf + task.sort_offset) + task.input)
        : (input_vals + task.input);
    // `partial[sum_offset]` holds `min(N, limit)` float4s = `4*min(N, limit) >= 2*N` uints.
    device uint* bufA = reinterpret_cast<device uint*>(partial + task.sum_offset);
    device uint* bufB = bufA + N;

    // Pass 0 count directly from src_f (no write to bufA yet -> halves Pass 0 DRAM traffic!).
    uint k_or = 0u, k_and = 0xffffffffu, z_flags = 0u;
    for (uint base = w_begin; base < w_end; base += 32u) {
      uint pos = base + lane;
      if (pos < w_end) {
        uint bits = as_type<uint>(src_f[pos]);
        z_flags |= uint(bits == 0x80000000u) | (uint(bits == 0x00000000u) << 1);
        uint key = bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
        k_or |= key;
        k_and &= key;
        atomic_fetch_add_explicit(warp_hist + warp * 256u + (key & 0xffu), 1u, memory_order_relaxed);
      }
    }
    uint w_or = simd_or(k_or);
    uint w_and = simd_and(k_and);
    uint w_zf = simd_or(z_flags);
    if (!lane) {
      tg_meta[0][warp] = w_or;
      tg_meta[1][warp] = w_and;
      tg_meta[2][warp] = w_zf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint all_or = simd_or(lane < 8u ? tg_meta[0][lane] : 0u);
    uint all_and = simd_and(lane < 8u ? tg_meta[1][lane] : 0xffffffffu);
    uint all_zf = simd_or(lane < 8u ? tg_meta[2][lane] : 0u);
    if (all_zf == 3u) {
      if (!tid) sizes[batch] = 0xffffffffu;
      return;
    }
    uint diff = all_or ^ all_and;
    if (diff == 0u) {
      if (!tid) {
        output[0] = float4(0.0f, float(N), float(N), fp32_from_reversible_key(all_or));
        sizes[batch] = 1u;
      }
      return;
    }

    device uint* cur = bufA;
    device uint* dst = bufB;

    // Pass 0 scatter directly from src_f -> bufA (or linear load into bufA if byte 0 is constant).
    if (diff & 0xffu) {
      radix_prefix_hist_atomic(warp_hist, tid, scan);
      for (uint base = w_begin; base < w_end; base += 32u) {
        uint pos = base + lane;
        if (pos < w_end) {
          uint bits = as_type<uint>(src_f[pos]);
          uint key = bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
          uint dpos = atomic_fetch_add_explicit(warp_hist + warp * 256u + (key & 0xffu), 1u, memory_order_relaxed);
          bufA[dpos] = key;
        }
      }
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    } else {
      for (uint i = tid; i < N; i += 256u) {
        uint bits = as_type<uint>(src_f[i]);
        bufA[i] = bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
      }
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // Passes 1, 2, 3: fast atomic count + stable warp-multisplit scatter (non-atomic TG hist in scatter).
    for (uint shift = 8u; shift <= 24u; shift += 8u) {
      if (!((diff >> shift) & 0xffu)) continue;
      for (uint w = 0u; w < 8u; ++w) tg_mem[w * 256u + tid] = 0u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint base = w_begin; base < w_end; base += 32u) {
        uint pos = base + lane;
        if (pos < w_end) {
          uint digit = (cur[pos] >> shift) & 0xffu;
          atomic_fetch_add_explicit(warp_hist + warp * 256u + digit, 1u, memory_order_relaxed);
        }
      }
      radix_prefix_hist_atomic(warp_hist, tid, scan);
      threadgroup uint* my_hist = tg_mem + warp * 256u;
      for (uint base = w_begin; base < w_end; base += 32u) {
        uint pos = base + lane;
        bool valid = pos < w_end;
        uint key = valid ? cur[pos] : 0u;
        uint valid_mask = uint(simd_vote::vote_t(simd_ballot(valid)));
        uint digit = valid ? ((key >> shift) & 0xffu) : 0u;
        uint match = warp_match_byte(digit, valid_mask);
        uint rank = popcount(match & lane_mask);
        uint pbase = valid ? my_hist[digit] : 0u;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (valid && rank == 0u) my_hist[digit] = pbase + popcount(match);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) dst[pbase + rank] = key;
      }
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      device uint* tmp = cur; cur = dst; dst = tmp;
    }

    uint chunk = (N + 255u) / 256u;
    uint begin = min(tid * chunk, N), end = min(begin + chunk, N);
    uint heads = 0u;
    for (uint i = begin; i < end; ++i) heads += (!i || cur[i] != cur[i - 1u]);
    uint group = sketch_prefix_count(heads, tid, scan);
    uint size = scan[8];

    if (size == N && (N <= task.limit || (N == 2u * task.limit && task.limit >= 2u && task.limit <= 65536u))) {
      uint n = min(N, task.limit);
      for (uint i = tid; i < n; i += 256u) {
        uint index = i;
        if (N > n && i)
          index = (i + 1u == n) ? (N - 1u)
                                : uint(0.5f * sketch_rank<true>(i, float(N - 2u), n - 1u, 1.0f));
        output[i] = float4(float(index), float(index + 1u), 1.0f, fp32_from_reversible_key(cur[index]));
      }
      if (!tid) sizes[batch] = n;
      return;
    }

    // General duplicate path: store compact (group_end, group_key) in carry_scratch[sum_offset].
    // Use scalar device uint* stores so concurrent head (.y) and tail (.x) writes
    // from adjacent threads never undergo vector read-modify-write tearing.
    device uint2* groups = reinterpret_cast<device uint2*>(carry_scratch + task.sum_offset);
    device uint* groups_u = reinterpret_cast<device uint*>(groups);
    uint g = group;
    for (uint i = begin; i < end; ++i) {
      uint k = cur[i];
      if (!i || k != cur[i - 1u]) {
        groups_u[ulong(g) * 2u + 1u] = k;
        ++g;
      }
      if (i + 1u == N || k != cur[i + 1u]) groups_u[ulong(g - 1u) * 2u] = i + 1u;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (size <= task.limit) {
      for (uint i = tid; i < size; i += 256u) {
        uint prev_e = i ? groups[i - 1u].x : 0u;
        uint2 grp = groups[i];
        output[i] = float4(float(prev_e), float(grp.x), float(grp.x - prev_e),
                           fp32_from_reversible_key(grp.y));
      }
      if (!tid) sizes[batch] = size;
      return;
    }
    if (task.limit < 2u) {
      if (task.limit == 1u && !tid) {
        uint2 grp = groups[0];
        output[0] = float4(0.0f, float(grp.x), float(grp.x), fp32_from_reversible_key(grp.y));
      }
      if (!tid) sizes[batch] = task.limit;
      return;
    }
    // `bufA` (partial[sum_offset]) is dead once `groups` is built; use as dev_sel if limit > 4098.
    uint n = sketch_prune_groups_to(groups, size, task.limit, output, bufA, tid, scan, tg_sel);
    if (!tid) sizes[batch] = n;
    return;
  }

  // 8-byte float2 run-encoded unit-weight path (exact integer weights, runs < elements).
  // Both `partial[sum_offset]` and `carry_scratch[sum_offset]` have `min(N, limit)` float4s
  // = `2*min(N, limit) >= N` float2s!
  device const float2* src_p = reinterpret_cast<device const float2*>(compact_buf + task.sort_offset) + task.input;
  device uint2* bufA = reinterpret_cast<device uint2*>(partial + task.sum_offset);
  device uint2* bufB = reinterpret_cast<device uint2*>(carry_scratch + task.sum_offset);

  uint k_or = 0u, k_and = 0xffffffffu, z_flags = 0u;
  for (uint base = w_begin; base < w_end; base += 32u) {
    uint pos = base + lane;
    if (pos < w_end) {
      uint2 raw = as_type<uint2>(src_p[pos]);
      z_flags |= uint(raw.x == 0x80000000u) | (uint(raw.x == 0x00000000u) << 1);
      uint key = raw.x ^ ((raw.x & 0x80000000u) ? 0xffffffffu : 0x80000000u);
      bufA[pos] = uint2(key, raw.y);
      k_or |= key;
      k_and &= key;
      atomic_fetch_add_explicit(warp_hist + warp * 256u + (key & 0xffu), 1u, memory_order_relaxed);
    }
  }
  uint w_or = simd_or(k_or);
  uint w_and = simd_and(k_and);
  uint w_zf = simd_or(z_flags);
  if (!lane) {
    tg_meta[0][warp] = w_or;
    tg_meta[1][warp] = w_and;
    tg_meta[2][warp] = w_zf;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  uint all_or = simd_or(lane < 8u ? tg_meta[0][lane] : 0u);
  uint all_and = simd_and(lane < 8u ? tg_meta[1][lane] : 0xffffffffu);
  uint all_zf = simd_or(lane < 8u ? tg_meta[2][lane] : 0u);
  if (all_zf == 3u) {
    if (!tid) sizes[batch] = 0xffffffffu;
    return;
  }
  uint diff = all_or ^ all_and;
  device uint2* cur = bufA;
  device uint2* dst = bufB;

  if (diff & 0xffu) {
    radix_prefix_hist_atomic(warp_hist, tid, scan);
    for (uint base = w_begin; base < w_end; base += 32u) {
      uint pos = base + lane;
      if (pos < w_end) {
        uint2 elem = cur[pos];
        uint dpos = atomic_fetch_add_explicit(warp_hist + warp * 256u + (elem.x & 0xffu), 1u, memory_order_relaxed);
        dst[dpos] = elem;
      }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    device uint2* tmp = cur; cur = dst; dst = tmp;
  }

  for (uint shift = 8u; shift <= 24u; shift += 8u) {
    if (!((diff >> shift) & 0xffu)) continue;
    for (uint w = 0u; w < 8u; ++w) tg_mem[w * 256u + tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = w_begin; base < w_end; base += 32u) {
      uint pos = base + lane;
      if (pos < w_end) {
        uint digit = (cur[pos].x >> shift) & 0xffu;
        atomic_fetch_add_explicit(warp_hist + warp * 256u + digit, 1u, memory_order_relaxed);
      }
    }
    radix_prefix_hist_atomic(warp_hist, tid, scan);
    threadgroup uint* my_hist = tg_mem + warp * 256u;
    for (uint base = w_begin; base < w_end; base += 32u) {
      uint pos = base + lane;
      bool valid = pos < w_end;
      uint2 elem = valid ? cur[pos] : uint2(0u);
      uint valid_mask = uint(simd_vote::vote_t(simd_ballot(valid)));
      uint digit = valid ? ((elem.x >> shift) & 0xffu) : 0u;
      uint match = warp_match_byte(digit, valid_mask);
      uint rank = popcount(match & lane_mask);
      uint pbase = valid ? my_hist[digit] : 0u;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (valid && rank == 0u) my_hist[digit] = pbase + popcount(match);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (valid) dst[pbase + rank] = elem;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    device uint2* tmp = cur; cur = dst; dst = tmp;
  }

  // Group integer-weight runs into compact uint2(group_end, group_key) in `dst`.
  uint chunk = (N + 255u) / 256u;
  uint begin = min(tid * chunk, N), end = min(begin + chunk, N);
  uint weight_sum = 0u, heads = 0u;
  for (uint i = begin; i < end; ++i) {
    uint2 e = cur[i];
    heads += (!i || e.x != cur[i - 1u].x);
    weight_sum += uint(as_type<float>(e.y));
  }
  uint rank = sketch_prefix_count(weight_sum, tid, scan);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint group = sketch_prefix_count(heads, tid, scan);
  uint size = scan[8];

  // Use scalar device uint* stores so concurrent head (odd) and tail (even) writes
  // from adjacent threads never undergo vector read-modify-write tearing.
  device uint2* groups = dst;  // `dst` is disjoint from `cur` and has >= N uint2s!
  device uint* groups_u = reinterpret_cast<device uint*>(groups);
  uint g = group;
  for (uint i = begin; i < end; ++i) {
    uint2 e = cur[i];
    if (!i || e.x != cur[i - 1u].x) {
      groups_u[ulong(g) * 2u + 1u] = e.x;
      ++g;
    }
    rank += uint(as_type<float>(e.y));
    if (i + 1u == N || e.x != cur[i + 1u].x) groups_u[ulong(g - 1u) * 2u] = rank;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (size <= task.limit) {
    for (uint i = tid; i < size; i += 256u) {
      uint prev_e = i ? groups[i - 1u].x : 0u;
      uint2 grp = groups[i];
      output[i] = float4(float(prev_e), float(grp.x), float(grp.x - prev_e),
                         fp32_from_reversible_key(grp.y));
    }
    if (!tid) sizes[batch] = size;
    return;
  }
  if (task.limit < 2u) {
    if (task.limit == 1u && !tid) {
      uint2 grp = groups[0];
      output[0] = float4(0.0f, float(grp.x), float(grp.x), fp32_from_reversible_key(grp.y));
    }
    if (!tid) sizes[batch] = task.limit;
    return;
  }
  uint n = sketch_prune_groups_to(groups, size, task.limit, output, reinterpret_cast<device uint*>(cur), tid, scan, tg_sel);
  if (!tid) sizes[batch] = n;
}

inline float4 sketch_pending_entry(device const float* cum, device const float2* work, uint idx) {
  return float4(idx ? cum[idx - 1u] : 0.0f, cum[idx], work[idx].y, work[idx].x);
}

// Handles any compact fast-path batch deferred due to mixed +/-0.0.
// Runs exact libc++ tie-sort + ordered formation + prune without writing
// more than `task.limit` float4s into `summaries`.
kernel void sketch_summarize_pending_fast(device const float* input_vals [[buffer(0)]],
                                          device const uchar* compact_buf [[buffer(1)]],
                                          device const SketchFastBatch* batches [[buffer(2)]],
                                          device float4* partial [[buffer(3)]],
                                          device float4* carry_scratch [[buffer(4)]],
                                          device float4* summaries [[buffer(5)]],
                                          device uint* sizes [[buffer(6)]],
                                          constant SketchParams& p [[buffer(7)]],
                                          uint batch [[thread_position_in_grid]]) {
  if (batch >= p.tasks || sizes[batch] != 0xffffffffu) return;
  auto task = batches[batch];
  uint N = task.size;
  device float2* work = reinterpret_cast<device float2*>(partial + task.sum_offset);
  device float* cum = reinterpret_cast<device float*>(carry_scratch + task.sum_offset);
  device float4* output = summaries + task.sum_offset;
  if (task.flags & 1u) {
    device const float* src_f = (task.flags & 4u)
        ? (reinterpret_cast<device const float*>(compact_buf + task.sort_offset) + task.input)
        : (input_vals + task.input);
    for (uint i = 0u; i < N; ++i) work[i] = float2(src_f[i], 1.0f);
  } else {
    device const float2* src_p = reinterpret_cast<device const float2*>(compact_buf + task.sort_offset) + task.input;
    for (uint i = 0u; i < N; ++i) work[i] = src_p[i];
  }
  sketch_tie_sort(work, N);
  uint size = 0u;
  float total = 0.0f;
  for (uint i = 0u; i < N;) {
    float2 val = work[i];
    uint j = i + 1u;
    while (j < N && fp32_equal(work[j].x, val.x)) {
      val.y = sketch_add(val.y, work[j++].y);
    }
    total = sketch_add(total, val.y);
    work[size] = val;
    cum[size] = total;
    ++size;
    i = j;
  }
  if (size <= task.limit) {
    for (uint i = 0u; i < size; ++i) {
      float prev = i ? cum[i - 1u] : 0.0f;
      output[i] = float4(prev, cum[i], work[i].y, work[i].x);
    }
    sizes[batch] = size;
    return;
  }
  if (!task.limit) { sizes[batch] = 0u; return; }
  if (task.limit == 1u) {
    output[0] = float4(0.0f, cum[0], work[0].y, work[0].x);
    sizes[batch] = 1u;
    return;
  }
  float begin_r = cum[0];
  float4 tail = sketch_pending_entry(cum, work, size - 1u);
  float range = sketch_subtract(tail.x, begin_r);
  uint n_div = task.limit - 1u, count = 1u, i = 1u, last = 0u;
  output[0] = sketch_pending_entry(cum, work, 0u);
  float4 left_e = sketch_pending_entry(cum, work, 1u);
  float4 right_e = sketch_pending_entry(cum, work, 2u);
  for (uint k = 1u; k < n_div; ++k) {
    float rank = sketch_rank<false>(k, range, n_div, begin_r);
    while (i < size - 1u && fp32_greater_equal(rank, sketch_add(right_e.y, right_e.x))) {
      ++i; left_e = right_e;
      if (i < size - 1u) right_e = sketch_pending_entry(cum, work, i + 1u);
    }
    if (i == size - 1u) break;
    if (fp32_less(rank, sketch_add(sketch_min_next(left_e), sketch_max_previous(right_e)))) {
      if (i != last) { output[count++] = left_e; last = i; }
    } else if (i + 1u != last) {
      output[count++] = right_e; last = i + 1u;
    }
  }
  if (last != size - 1u) output[count++] = tail;
  sizes[batch] = count;
}

// Single-TG 4-pass 8-bit LSD radix sort for general float2 batches
// (weighted, sparse, or serial fallback). Uses atomic count + atomic pass-0 scatter
// + stable warp-multisplit passes 1..3. Outputs sorted float2s into `dst_out`.
kernel void sketch_radix_sort_f2(device const float2* input [[buffer(0)]],
                                 device const SketchBatch* batches [[buffer(1)]],
                                 device uint2* dst_out [[buffer(2)]],
                                 device uint2* scratch [[buffer(3)]],
                                 constant SketchParams& p [[buffer(4)]],
                                 uint batch [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  if (batch >= p.tasks) return;
  auto task = batches[batch];
  uint N = task.size;
  if (!N) return;
  device const float2* src = input + task.input;
  device uint2* bufOut = dst_out + task.offset;
  device uint2* bufTmp = scratch + task.offset;

  threadgroup atomic_uint warp_hist[8 * 256];
  threadgroup uint scan[9];
  threadgroup uint tg_meta[2][8];

  uint warp = tid >> 5;
  uint lane = tid & 31u;
  uint per_warp = (N + 7u) >> 3;
  uint w_begin = min(warp * per_warp, N);
  uint w_end = min(w_begin + per_warp, N);
  uint lane_mask = (1u << lane) - 1u;

  for (uint w = 0u; w < 8u; ++w)
    atomic_store_explicit(warp_hist + w * 256u + tid, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint k_or = 0u, k_and = 0xffffffffu;
  for (uint base = w_begin; base < w_end; base += 32u) {
    uint pos = base + lane;
    if (pos < w_end) {
      uint2 raw = as_type<uint2>(src[pos]);
      uint key = raw.x ^ ((raw.x & 0x80000000u) ? 0xffffffffu : 0x80000000u);
      bufTmp[pos] = uint2(key, raw.y);
      k_or |= key;
      k_and &= key;
      atomic_fetch_add_explicit(warp_hist + warp * 256u + (key & 0xffu), 1u, memory_order_relaxed);
    }
  }
  uint w_or = simd_or(k_or);
  uint w_and = simd_and(k_and);
  if (!lane) {
    tg_meta[0][warp] = w_or;
    tg_meta[1][warp] = w_and;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  uint all_or = simd_or(lane < 8u ? tg_meta[0][lane] : 0u);
  uint all_and = simd_and(lane < 8u ? tg_meta[1][lane] : 0xffffffffu);
  uint diff = all_or ^ all_and;

  uint active_passes = ((diff & 0xffu) != 0u) + (((diff >> 8u) & 0xffu) != 0u) +
                       (((diff >> 16u) & 0xffu) != 0u) + (((diff >> 24u) & 0xffu) != 0u);
  if (active_passes == 0u) {
    for (uint i = tid; i < N; i += 256u) bufOut[i] = as_type<uint2>(src[i]);
    return;
  }

  device uint2* cur = bufTmp;
  device uint2* dst = bufOut;
  uint remaining = active_passes;

  if (diff & 0xffu) {
    bool last_pass = (remaining == 1u);
    radix_prefix_hist_atomic(warp_hist, tid, scan);
    for (uint base = w_begin; base < w_end; base += 32u) {
      uint pos = base + lane;
      if (pos < w_end) {
        uint2 elem = cur[pos];
        uint dpos = atomic_fetch_add_explicit(warp_hist + warp * 256u + (elem.x & 0xffu), 1u, memory_order_relaxed);
        if (last_pass) elem.x = as_type<uint>(fp32_from_reversible_key(elem.x));
        dst[dpos] = elem;
      }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    device uint2* tmp = cur; cur = dst; dst = tmp;
    --remaining;
  }

  for (uint shift = 8u; shift <= 24u; shift += 8u) {
    if (!((diff >> shift) & 0xffu)) continue;
    bool last_pass = (remaining == 1u);
    for (uint w = 0u; w < 8u; ++w)
      atomic_store_explicit(warp_hist + w * 256u + tid, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = w_begin; base < w_end; base += 32u) {
      uint pos = base + lane;
      if (pos < w_end) {
        uint digit = (cur[pos].x >> shift) & 0xffu;
        atomic_fetch_add_explicit(warp_hist + warp * 256u + digit, 1u, memory_order_relaxed);
      }
    }
    radix_prefix_hist_atomic(warp_hist, tid, scan);
    for (uint base = w_begin; base < w_end; base += 32u) {
      uint pos = base + lane;
      bool valid = pos < w_end;
      uint2 elem = valid ? cur[pos] : uint2(0u);
      uint valid_mask = uint(simd_vote::vote_t(simd_ballot(valid)));
      uint digit = valid ? ((elem.x >> shift) & 0xffu) : 0u;
      uint match = warp_match_byte(digit, valid_mask);
      uint rank = popcount(match & lane_mask);
      uint pbase = valid ? atomic_load_explicit(warp_hist + warp * 256u + digit, memory_order_relaxed) : 0u;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (valid && rank == 0u)
        atomic_store_explicit(warp_hist + warp * 256u + digit, pbase + popcount(match), memory_order_relaxed);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (valid) {
        if (last_pass && dst == bufOut) elem.x = as_type<uint>(fp32_from_reversible_key(elem.x));
        dst[pbase + rank] = elem;
      }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    device uint2* tmp = cur; cur = dst; dst = tmp;
    --remaining;
  }

  if (cur != bufOut) {
    for (uint i = tid; i < N; i += 256u) {
      uint2 e = cur[i];
      bufOut[i] = uint2(as_type<uint>(fp32_from_reversible_key(e.x)), e.y);
    }
  }
}

// Zero-copy fast integer merge (256 or 512 threads): writes strips directly into `strip_buf`.
// Caches `ka, kb, k_prev_a` to avoid redundant key conversions and subnormal checks.
template <uint Threads>
inline uint sketch_merge_integer_zerocopy(device const float4* current, uint n,
                                          device const float4* other, uint m,
                                          device float4* strip_buf, device float4* dest,
                                          uint tid, threadgroup uint* counts,
                                          thread bool& in_strip) {
  constexpr uint Warps = Threads / 32u;
  if (!m) {
    in_strip = false;
    if (dest != current) {
      for (uint i = tid; i < n; i += Threads) dest[i] = current[i];
      threadgroup_barrier(mem_flags::mem_device);
    }
    return n;
  }
  if (!n) {
    in_strip = false;
    for (uint i = tid; i < m; i += Threads) dest[i] = other[i];
    threadgroup_barrier(mem_flags::mem_device);
    return m;
  }
  uint size = n + m, chunk = (size + Threads - 1u) / Threads;
  uint begin = min(tid * chunk, size), end = min(begin + chunk, size);
  uint lo = begin - min(begin, m), hi = min(begin, n);
  while (lo < hi) {
    uint mid = (lo + hi) >> 1;
    if (fp32_order_key(current[mid].w) <= fp32_order_key(other[begin - mid - 1u].w))
      lo = mid + 1u;
    else hi = mid;
  }
  uint left = lo, right = begin - lo, unique = 0u;
  float4 a = current[min(left, n - 1u)], b = other[min(right, m - 1u)];
  uint ka = fp32_order_key(a.w), kb = fp32_order_key(b.w);
  float4 prev_a = left ? current[left - 1u] : float4(0.0f);
  uint k_prev_a = left ? fp32_order_key(prev_a.w) : 0u;
  float4 prev_b = right ? other[right - 1u] : float4(0.0f);
  for (uint i = begin; i < end; ++i) {
    bool take_left = left < n && (right == m || ka <= kb);
    if (take_left) {
      float upper = right == m ? b.y : b.y - b.z;
      strip_buf[begin + unique++] = (right < m && ka == kb)
          ? float4(a.xyz + b.xyz, a.w)
          : float4(a.x + (prev_b.x + prev_b.z), a.y + upper, a.zw);
      prev_a = a;
      k_prev_a = ka;
      if (++left < n) { a = current[left]; ka = fp32_order_key(a.w); }
    } else {
      if (!left || k_prev_a != kb) {
        float upper = left == n ? a.y : a.y - a.z;
        strip_buf[begin + unique++] = float4(b.x + (prev_a.x + prev_a.z), b.y + upper, b.zw);
      }
      prev_b = b;
      if (++right < m) { b = other[right]; kb = fp32_order_key(b.w); }
    }
  }
  uint output = sketch_prefix_count_n<Warps>(unique, tid, counts);
  uint total_n = counts[Warps];
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (total_n == size) {
    in_strip = true;
    return total_n;
  }
  in_strip = false;
  for (uint i = 0u; i < unique; ++i) dest[output + i] = strip_buf[begin + i];
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  return total_n;
}

// Register-streaming cursor for fused zero-spill merge + prune.
struct MergeCursor {
  uint left, right, pos, n, m;
  float4 a, b, prev_a, prev_b;
  uint ka, kb, k_prev_a;
};

inline bool merge_cursor_next(thread MergeCursor& c,
                              device const float4* newer,
                              device const float4* older,
                              thread float4& out_e,
                              thread uint& out_key,
                              thread uint& out_pos) {
  while (c.pos < c.n + c.m) {
    uint cur_pos = c.pos++;
    bool take_left = c.left < c.n && (c.right == c.m || c.ka <= c.kb);
    if (take_left) {
      float upper = (c.right == c.m) ? c.b.y : (c.b.y - c.b.z);
      out_e = (c.right < c.m && c.ka == c.kb)
          ? float4(c.a.xyz + c.b.xyz, c.a.w)
          : float4(c.a.x + (c.prev_b.x + c.prev_b.z), c.a.y + upper, c.a.zw);
      out_key = c.ka;
      out_pos = cur_pos;
      c.prev_a = c.a;
      c.k_prev_a = c.ka;
      if (++c.left < c.n) { c.a = newer[c.left]; c.ka = fp32_order_key(c.a.w); }
      return true;
    } else {
      bool emit = (!c.left || c.k_prev_a != c.kb);
      if (emit) {
        float upper = (c.left == c.n) ? c.a.y : (c.a.y - c.a.z);
        out_e = float4(c.b.x + (c.prev_a.x + c.prev_a.z), c.b.y + upper, c.b.zw);
        out_key = c.kb;
        out_pos = cur_pos;
      }
      c.prev_b = c.b;
      if (++c.right < c.m) { c.b = older[c.right]; c.kb = fp32_order_key(c.b.w); }
      if (emit) return true;
    }
  }
  return false;
}

// Fused zero-spill carry merge + exact prune (512 threads/TG, only 68B TG mem -> 100% occupancy).
// Eliminates ALL intermediate `strip_buf` DRAM writes/reads and `tg_sel` TG memory
// by evaluating the mathematically exact midpoint-interval prune predicate
// `T(s-1) <= sketch_rank<true>(k) < T(s)` directly during the register merge walk!
// Ping-pongs outputs between `partial` (odd levels) and `carry_scratch` (even levels).
kernel void sketch_merge_carries_fast_512(device const float4* summaries [[buffer(0)]],
                                          device const uint* sizes [[buffer(1)]],
                                          device const SketchFastBatch* batches [[buffer(2)]],
                                          device const SketchFeature* features [[buffer(3)]],
                                          device float4* partial [[buffer(4)]],
                                          device float4* carry_scratch [[buffer(5)]],
                                          device uint2* status [[buffer(6)]],
                                          constant SketchParams& p [[buffer(7)]],
                                          uint2 block [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint Threads = 512u;
  constexpr uint Warps = Threads / 32u;
  threadgroup uint scan[Warps + 1u];

  auto column = features[block.y];
  uint width = 2u * p.width, begin_batch = block.x * width;
  bool excludes_last = (column.reserved & 1u) != 0u;
  if (excludes_last ? (begin_batch + width >= column.batches) : (begin_batch + width > column.batches)) return;
  uint a = column.batch_begin + begin_batch, b = a + p.width;
  uint2 older = p.width == 1u ? uint2(sizes[a], 1u) : status[a];
  uint2 newer = p.width == 1u ? uint2(sizes[b], 1u) : status[b];
  threadgroup_barrier(mem_flags::mem_device);
  if (older.y != p.width || newer.y != p.width || older.x + newer.x <= column.limit) {
    if (!tid) status[a] = uint2(0u);
    return;
  }

  ulong off_a = batches[a].sum_offset;
  ulong off_b = batches[b].sum_offset;
  bool write_partial = ((ctz(width) & 1u) != 0u);
  device const float4* newer_ptr = (p.width == 1u) ? (summaries + off_b)
                                                   : ((write_partial ? carry_scratch : partial) + off_b);
  device const float4* older_ptr = (p.width == 1u) ? (summaries + off_a)
                                                   : ((write_partial ? carry_scratch : partial) + off_a);
  device float4* dst_out = (write_partial ? partial : carry_scratch) + off_a;

  uint n = newer.x, m = older.x;
  float4 a0 = newer_ptr[0], b0 = older_ptr[0];
  uint ka0 = fp32_order_key(a0.w), kb0 = fp32_order_key(b0.w);
  float4 m_first;
  if (ka0 == kb0) m_first = float4(a0.xyz + b0.xyz, a0.w);
  else if (ka0 < kb0) m_first = float4(a0.x, a0.y + (b0.y - b0.z), a0.zw);
  else m_first = float4(b0.x, b0.y + (a0.y - a0.z), b0.zw);
  uint k_first = min(ka0, kb0);

  float4 an = newer_ptr[n - 1u], bm = older_ptr[m - 1u];
  uint kan = fp32_order_key(an.w), kbm = fp32_order_key(bm.w);
  float m_last_x;
  if (kan == kbm) m_last_x = an.x + bm.x;
  else if (kan > kbm) m_last_x = an.x + (bm.x + bm.z);
  else m_last_x = bm.x + (an.x + an.z);

  float begin_r = m_first.y;
  float range = m_last_x - begin_r;
  uint n_div = (column.limit > 1u) ? (column.limit - 1u) : 1u;

  uint size = n + m;
  uint chunk = (size + Threads - 1u) / Threads;
  uint begin = min(tid * chunk, size), end = min(begin + chunk, size);
  uint lo = begin - min(begin, m), hi = min(begin, n);
  while (lo < hi) {
    uint mid = (lo + hi) >> 1;
    if (fp32_order_key(newer_ptr[mid].w) <= fp32_order_key(older_ptr[begin - mid - 1u].w))
      lo = mid + 1u;
    else hi = mid;
  }
  uint left0 = lo, right0 = begin - lo;
  float4 prev_a0 = left0 ? newer_ptr[left0 - 1u] : float4(0.0f);
  uint k_prev_a0 = left0 ? fp32_order_key(prev_a0.w) : 0u;
  float4 prev_b0 = right0 ? older_ptr[right0 - 1u] : float4(0.0f);
  uint k_prev_b0 = right0 ? fp32_order_key(prev_b0.w) : 0u;
  float prev_a_val = 0.0f;
  uint prev_key = 0u;
  if (begin > 0u) {
    if (left0 > 0u && (right0 == 0u || k_prev_a0 >= k_prev_b0)) {
      prev_key = k_prev_a0;
      if (right0 < m && k_prev_a0 == fp32_order_key(older_ptr[right0].w)) {
        float4 b_dup = older_ptr[right0];
        prev_a_val = (prev_a0.x + prev_a0.z) + (b_dup.x + b_dup.z);
      } else {
        prev_a_val = (prev_a0.x + prev_a0.z) + (prev_b0.x + prev_b0.z);
      }
    } else {
      prev_key = k_prev_b0;
      prev_a_val = (prev_b0.x + prev_b0.z) + (prev_a0.x + prev_a0.z);
    }
  }

  MergeCursor c;
  c.left = left0; c.right = right0; c.pos = begin; c.n = n; c.m = m;
  c.a = newer_ptr[min(left0, n - 1u)]; c.ka = fp32_order_key(c.a.w);
  c.b = older_ptr[min(right0, m - 1u)]; c.kb = fp32_order_key(c.b.w);
  c.prev_a = prev_a0; c.k_prev_a = k_prev_a0; c.prev_b = prev_b0;

  uint unique = 0u, kept = 0u;
  uint keep_bits = 0u;  // chunk <= 17 <= 32
  float4 cur_e;
  uint cur_key = 0u, cur_pos = 0u;
  bool have_cur = (begin < end) && merge_cursor_next(c, newer_ptr, older_ptr, cur_e, cur_key, cur_pos);
  bool have_k = false;
  uint k_cur = 1u;
  float r_cur = 0.0f;

  while (have_cur && cur_pos < end) {
    float4 next_e;
    uint next_key = 0u, next_pos = 0u;
    bool have_next = merge_cursor_next(c, newer_ptr, older_ptr, next_e, next_key, next_pos);
    bool is_s0 = (cur_pos == 0u);
    bool is_last = !have_next;
    bool keep = false;
    if (is_s0 || is_last) {
      keep = true;
    } else if (column.limit >= 2u) {
      float t_hi = (cur_e.x + cur_e.z) + (next_e.y - next_e.z);
      if (prev_key == k_first) {
        keep = (n_div > 1u) && (sketch_rank<true>(1u, range, n_div, begin_r) < t_hi);
      } else if (n_div > 1u) {
        float t_lo = prev_a_val + (cur_e.y - cur_e.z);
        if (!have_k) {
          if (range > 0.0f) {
            float kf = ((0.5f * t_lo - begin_r) * float(n_div)) / range;
            k_cur = uint(clamp(floor(kf), 1.0f, float(n_div - 1u)));
            while (k_cur > 1u && sketch_rank<true>(k_cur - 1u, range, n_div, begin_r) >= t_lo) --k_cur;
          } else {
            k_cur = 1u;
          }
          r_cur = sketch_rank<true>(k_cur, range, n_div, begin_r);
          have_k = true;
        }
        while (k_cur < n_div && r_cur < t_lo) {
          ++k_cur;
          if (k_cur < n_div) r_cur = sketch_rank<true>(k_cur, range, n_div, begin_r);
        }
        keep = (k_cur < n_div) && (r_cur < t_hi);
      }
    }
    if (keep) {
      keep_bits |= (1u << unique);
      ++kept;
    }
    ++unique;
    prev_a_val = cur_e.x + cur_e.z;
    prev_key = cur_key;
    cur_e = next_e;
    cur_key = next_key;
    cur_pos = next_pos;
    have_cur = have_next;
  }

  sketch_prefix_count_n<Warps>(unique, tid, scan);
  uint total_n = scan[Warps];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (total_n <= column.limit) {
    if (!tid) status[a] = uint2(0u);
    return;
  }
  if (column.limit < 2u) {
    if (column.limit == 1u && !tid) dst_out[0] = m_first;
    if (!tid) status[a] = uint2(column.limit, width);
    return;
  }
  uint out_pos = sketch_prefix_count_n<Warps>(kept, tid, scan);
  uint final_n = scan[Warps];
  if (kept > 0u) {
    c.left = left0; c.right = right0; c.pos = begin;
    c.a = newer_ptr[min(left0, n - 1u)]; c.ka = fp32_order_key(c.a.w);
    c.b = older_ptr[min(right0, m - 1u)]; c.kb = fp32_order_key(c.b.w);
    c.prev_a = prev_a0; c.k_prev_a = k_prev_a0; c.prev_b = prev_b0;
    uint bits = keep_bits;
    while (bits != 0u && merge_cursor_next(c, newer_ptr, older_ptr, cur_e, cur_key, cur_pos) && cur_pos < end) {
      if (bits & 1u) dst_out[out_pos++] = cur_e;
      bits >>= 1u;
    }
  }
  if (!tid) status[a] = uint2(final_n, width);
}

// Streaming integer reducer (512 threads/TG for 2x shorter latency when chunk_cols is small).
// Reads carry tree runs from ping-pong `partial` (odd levels) / `carry_scratch` (even levels).
kernel void sketch_reduce_integer_fast(device const float4* summaries [[buffer(0)]],
                                       device const uint* sizes [[buffer(1)]],
                                       device const SketchFastBatch* batches [[buffer(2)]],
                                       device const SketchFeature* features [[buffer(3)]],
                                       device float4* levels [[buffer(4)]],
                                       device float4* workspace [[buffer(5)]],
                                       device SketchStats* stats [[buffer(6)]],
                                       device const float4* partial [[buffer(7)]],
                                       device const float4* carry_scratch [[buffer(8)]],
                                       device const uint2* status [[buffer(9)]],
                                       device uint* saved_counts [[buffer(10)]],
                                       constant SketchParams& p [[buffer(11)]],
                                       uint feature [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
  if (feature >= p.features) return;
  auto column = features[feature];
  bool excludes_last = (column.reserved & 1u) != 0u;
  bool is_first = (column.reserved & 2u) != 0u;
  bool is_final = (column.reserved & 4u) != 0u;

  device float4* base_work = workspace + column.work_offset;
  device float4* cur = base_work;
  device float4* scr = base_work + 2ul * column.limit;
  device float4* resident = levels + column.level_offset;
  device uint* col_saved = saved_counts + ulong(feature) * 64u;
  threadgroup uint counts[64], scan[17];
  threadgroup ushort tg_sel[4098];
  if (tid < 64u) counts[tid] = is_first ? 0u : col_saved[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  bool use_carries = p.reserved != 0u;
  uint end = column.batch_begin + column.batches;
  uint min_carry_rem = excludes_last ? 3u : 2u;
  for (uint batch = column.batch_begin; batch < end;) {
    uint n = sizes[batch], level = 0u;
    device const float4* source = summaries + batches[batch].sum_offset;
    if (use_carries && (end - batch) >= min_carry_rem) {
      uint2 run = status[batch];
      if (run.y) {
        uint run_level = ctz(run.y);
        bool lower_empty = true;
        for (uint l = 0u; l < run_level; ++l) {
          if (counts[l] != 0u) { lower_empty = false; break; }
        }
        if (lower_empty) {
          n = run.x;
          level = run_level;
          source = (((run_level & 1u) != 0u) ? partial : carry_scratch) + batches[batch].sum_offset;
        } else {
          use_carries = false;
        }
      } else {
        use_carries = false;
      }
    }
    batch += 1u << level;
    for (uint i = tid; i < n; i += 512u) cur[i] = source[i];
    threadgroup_barrier(mem_flags::mem_device);
    while (true) {
      if (n > column.limit) {
        n = sketch_prune_fast_to<512u>(cur, n, column.limit, scr, tid, scan, tg_sel);
        device float4* t = cur; cur = scr; scr = t;
      }
      uint m = counts[level];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      bool in_strip = false;
      n = sketch_merge_integer_zerocopy<512u>(cur, n, resident + ulong(level) * column.limit, m, scr, cur, tid, scan, in_strip);
      if (in_strip) { device float4* t = cur; cur = scr; scr = t; }
      if (!tid) counts[level] = 0u;
      if (n <= column.limit) break;
      ++level;
    }
    if (!tid) counts[level] = n;
    for (uint i = tid; i < n; i += 512u) resident[ulong(level) * column.limit + i] = cur[i];
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }

  if (!is_final) {
    if (tid < 64u) col_saved[tid] = counts[tid];
    return;
  }

  uint n = 0u;
  uint cap = max(column.budget, column.limit);
  for (uint level = 0u; level < column.levels; ++level) {
    bool in_strip = false;
    n = sketch_merge_integer_zerocopy<512u>(cur, n, resident + ulong(level) * column.limit, counts[level], scr, cur, tid, scan, in_strip);
    if (in_strip) { device float4* t = cur; cur = scr; scr = t; }
    if (n > cap) {
      n = sketch_prune_fast_to<512u>(cur, n, cap, scr, tid, scan, tg_sel);
      device float4* t = cur; cur = scr; scr = t;
    }
  }
  if (n > column.budget) {
    n = sketch_prune_fast_to<512u>(cur, n, column.budget, scr, tid, scan, tg_sel);
    device float4* t = cur; cur = scr; scr = t;
  }
  if (cur != base_work) {
    for (uint i = tid; i < n; i += 512u) base_work[i] = cur[i];
    threadgroup_barrier(mem_flags::mem_device);
  }
  if (!tid) stats[feature].summary = n;
}

// ---------------------------------------------------------------------------
// Target 4: Coalesced, 3.2 KiB (4 TGs/core) fused quantize + pack_histogram_bins
// + pack_histogram_missing + GPU first_bin_share()
// ---------------------------------------------------------------------------

struct QuantizePackParams {
  uint rows, cols, bins, chunk;
  uint mask;        // 1 if bins == 256 and missing-flag plane follows packed words
  uint do_pack;     // 1 if writing packed_bins (always 1 when bins <= 256)
  uint row_stride;  // max(1, rows / 4096) for exact first_bin_share()
  uint col_stride;  // max(1, cols / 1024) for exact first_bin_share()
};

inline uint quantize_search_tg(float val, threadgroup const uint* col_cuts,
                               uint cnt, bool is_cat, bool fast_256) {
  if (isnan(val)) return 0xffffffffu;
  if (fast_256) {
    uint key = fp32_order_key(val);
    uint begin = 0u;
    begin += (col_cuts[begin + 127u] <= key) ? 128u : 0u;
    begin += (col_cuts[begin + 63u]  <= key) ? 64u  : 0u;
    begin += (col_cuts[begin + 31u]  <= key) ? 32u  : 0u;
    begin += (col_cuts[begin + 15u]  <= key) ? 16u  : 0u;
    begin += (col_cuts[begin + 7u]   <= key) ? 8u   : 0u;
    begin += (col_cuts[begin + 3u]   <= key) ? 4u   : 0u;
    begin += (col_cuts[begin + 1u]   <= key) ? 2u   : 0u;
    begin += (col_cuts[begin]        <= key) ? 1u   : 0u;
    return begin;
  }
  if (!cnt) return 0xffffffffu;
  if (is_cat) {
    float cv = float(int(val));
    uint key = fp32_order_key(cv);
    uint cand = uint(max(cv, 0.0f));
    if (cand < cnt && col_cuts[cand] == key) return cand;
    uint begin = 0u, rem = cnt;
    while (rem > 1u) {
      uint step = rem >> 1;
      if (col_cuts[begin + step - 1u] < key) begin += step;
      rem -= step;
    }
    return begin;
  }
  uint key = fp32_order_key(val);
  uint begin = 0u, rem = cnt;
  while (rem > 1u) {
    uint step = rem >> 1;
    if (col_cuts[begin + step - 1u] <= key) begin += step;
    rem -= step;
  }
  return begin;
}

// Coalesced 512-row x 1-chunk (up to 16 cols) fused quantize + pack + share.
// Processes 64 rows per iteration (8 iters/half, 2 rows/thread for 2x ILP and
// half the barriers) while aliasing `tg_pack`/`tg_miss` onto `tg_data` once loaded
// into registers: total TG memory = 10,784 B (< 10.9 KiB -> 3 TGs/core = 768 threads/core).
kernel void quantize_pack_dense(device const float* data [[buffer(0)]],
                                device const float* cuts [[buffer(1)]],
                                device const uint* counts [[buffer(2)]],
                                device const uchar* categorical [[buffer(3)]],
                                device ushort* bins [[buffer(4)]],
                                device uint* packed [[buffer(5)]],
                                device ushort* packed_mask [[buffer(6)]],
                                device atomic_uint* missing [[buffer(7)]],
                                device atomic_uint* invalid [[buffer(8)]],
                                device atomic_uint* share_counts [[buffer(9)]],
                                constant QuantizePackParams& p [[buffer(10)]],
                                uint2 block [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  uint ch = block.y;
  uint chunk_cols = p.chunk * 4u;
  uint base_col = ch * chunk_cols;
  uint row_tile_begin = block.x * 512u;
  uint warp = tid >> 5;
  uint lane = tid & 31u;
  uint lc = tid & 7u;
  uint lr = tid >> 3;  // 0..31

  threadgroup uint tg_cuts[8][256];    // 8,192 B
  threadgroup uint tg_scratch[520];    // 2,080 B: float[8][65] input OR uchar[64][8] pack + uchar[64][8] miss
  threadgroup uchar tg_mask_lo[512];   //   512 B (total = 10,784 B)
  threadgroup float* tg_data = reinterpret_cast<threadgroup float*>(tg_scratch);
  threadgroup uchar* tg_pack = reinterpret_cast<threadgroup uchar*>(tg_scratch);
  threadgroup uchar* tg_miss = tg_pack + 512u;

  uint halves = (chunk_cols > 8u) ? 2u : 1u;
  bool any_missing = false, any_invalid = false;
  uint step32 = 32u % p.row_stride;

  for (uint h = 0u; h < halves; ++h) {
    uint h_base = base_col + h * 8u;
    uint h_cols = min(8u, chunk_cols - h * 8u);
    for (uint k = 0u; k < h_cols; ++k) {
      uint gc = h_base + k;
      if (gc < p.cols && tid < counts[gc]) {
        tg_cuts[k][tid] = fp32_order_key(cuts[ulong(gc) * p.bins + tid]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gc = h_base + warp;
    bool col_valid = (warp < h_cols) && (gc < p.cols);
    uint cnt = col_valid ? counts[gc] : 0u;
    bool is_cat = col_valid ? (categorical[gc] != 0u) : false;
    bool fast_256 = col_valid && !is_cat && (cnt == 256u);
    bool samp = col_valid && ((gc % p.col_stride) == 0u);
    uint my_present = 0u, my_first = 0u;

    uint lgc = h_base + lc;
    bool lc_ok = (lc < h_cols) && (lgc < p.cols);
    uint w_base = h * 2u;
    uint w_count = min(2u, p.chunk - w_base);
    uint pack_threads = 64u * w_count;
    uint rmod0 = (row_tile_begin + lane) % p.row_stride;
    uint rmod1 = rmod0 + step32;
    if (rmod1 >= p.row_stride) rmod1 -= p.row_stride;
    uint step64 = step32 + step32;
    if (step64 >= p.row_stride) step64 -= p.row_stride;

    for (uint iter = 0u; iter < 8u; ++iter) {
      uint r_base = row_tile_begin + iter * 64u;
      if (r_base >= p.rows) break;

      uint lrow0 = r_base + lr;
      uint lrow1 = r_base + lr + 32u;
      tg_data[lc * 65u + lr]       = (lc_ok && lrow0 < p.rows) ? data[ulong(lrow0) * p.cols + lgc] : NAN;
      tg_data[lc * 65u + lr + 32u] = (lc_ok && lrow1 < p.rows) ? data[ulong(lrow1) * p.cols + lgc] : NAN;
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float val0 = tg_data[warp * 65u + lane];
      float val1 = tg_data[warp * 65u + lane + 32u];
      threadgroup_barrier(mem_flags::mem_threadgroup);

      uint row0 = r_base + lane;
      uint row1 = row0 + 32u;
      bool rv0 = row0 < p.rows;
      bool rv1 = row1 < p.rows;
      uint bin0 = 0xffffffffu, bin1 = 0xffffffffu;

      if (col_valid) {
        if (rv0) {
          if (isnan(val0)) any_missing = true;
          else bin0 = quantize_search_tg(val0, tg_cuts[warp], cnt, is_cat, fast_256);
          bins[ulong(gc) * p.rows + row0] = (bin0 == 0xffffffffu) ? ushort(65535u) : ushort(bin0);
          if (samp && rmod0 == 0u && bin0 != 0xffffffffu) {
            ++my_present;
            my_first += uint(bin0 == 0u);
          }
        }
        if (rv1) {
          if (isnan(val1)) any_missing = true;
          else bin1 = quantize_search_tg(val1, tg_cuts[warp], cnt, is_cat, fast_256);
          bins[ulong(gc) * p.rows + row1] = (bin1 == 0xffffffffu) ? ushort(65535u) : ushort(bin1);
          if (samp && rmod1 == 0u && bin1 != 0xffffffffu) {
            ++my_present;
            my_first += uint(bin1 == 0u);
          }
        }
      }

      if (p.do_pack) {
        uchar pcode0 = 0u, mflag0 = 0u;
        uchar pcode1 = 0u, mflag1 = 0u;
        if (col_valid && rv0) {
          if (bin0 == 0xffffffffu) {
            any_invalid = any_invalid || (p.bins > 255u && !p.mask);
            pcode0 = p.mask ? uchar(0u) : uchar(255u);
            mflag0 = uchar(1u);
          } else {
            any_invalid = any_invalid || (bin0 > 255u) || (bin0 == 255u && p.bins <= 255u);
            pcode0 = uchar(bin0 & 255u);
          }
        }
        if (col_valid && rv1) {
          if (bin1 == 0xffffffffu) {
            any_invalid = any_invalid || (p.bins > 255u && !p.mask);
            pcode1 = p.mask ? uchar(0u) : uchar(255u);
            mflag1 = uchar(1u);
          } else {
            any_invalid = any_invalid || (bin1 > 255u) || (bin1 == 255u && p.bins <= 255u);
            pcode1 = uchar(bin1 & 255u);
          }
        }
        tg_pack[lane * 8u + warp] = pcode0;
        tg_pack[(lane + 32u) * 8u + warp] = pcode1;
        if (p.mask) {
          tg_miss[lane * 8u + warp] = mflag0;
          tg_miss[(lane + 32u) * 8u + warp] = mflag1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < pack_threads) {
          uint r = (w_count == 2u) ? (tid >> 1) : tid;
          uint w = (w_count == 2u) ? (tid & 1u) : 0u;
          uint row_p = r_base + r;
          if (row_p < p.rows) {
            uint c0 = r * 8u + w * 4u;
            uint word = uint(tg_pack[c0 + 0u]) |
                        (uint(tg_pack[c0 + 1u]) << 8u) |
                        (uint(tg_pack[c0 + 2u]) << 16u) |
                        (uint(tg_pack[c0 + 3u]) << 24u);
            packed[(ulong(ch) * p.rows + row_p) * p.chunk + w_base + w] = word;
          }
        }
        if (p.mask && tid < 64u) {
          uint row_p = r_base + tid;
          if (row_p < p.rows) {
            uint mf = 0u;
            uint base_m = tid * 8u;
            for (uint c = 0u; c < h_cols; ++c) mf |= uint(tg_miss[base_m + c]) << c;
            if (halves == 1u) {
              packed_mask[ulong(ch) * p.rows + row_p] = ushort(mf);
            } else if (h == 0u) {
              tg_mask_lo[iter * 64u + tid] = uchar(mf);
            } else {
              packed_mask[ulong(ch) * p.rows + row_p] =
                  ushort(uint(tg_mask_lo[iter * 64u + tid]) | (mf << 8u));
            }
          }
        }
      }
      rmod0 += step64;
      if (rmod0 >= p.row_stride) rmod0 -= p.row_stride;
      rmod1 += step64;
      if (rmod1 >= p.row_stride) rmod1 -= p.row_stride;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (samp) {
      uint psum = simd_sum(my_present), fsum = simd_sum(my_first);
      if (!lane && psum > 0u) {
        atomic_fetch_add_explicit(share_counts + ulong(gc) * 2u + 0u, psum, memory_order_relaxed);
        if (fsum > 0u) atomic_fetch_add_explicit(share_counts + ulong(gc) * 2u + 1u, fsum, memory_order_relaxed);
      }
    }
    if (h + 1u < halves) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (simd_any(any_missing) && !lane) atomic_store_explicit(missing, 1u, memory_order_relaxed);
  if (simd_any(any_invalid) && !lane) atomic_store_explicit(invalid, 1u, memory_order_relaxed);
}

// Fused resolve_cut_slots + pack_histogram_bins + pack_histogram_missing + GPU first_bin_share.
// Each thread owns one row within a chunk (100% coalesced across all 256 threads).
kernel void resolve_cut_slots_pack(device ushort* bins [[buffer(0)]],
                                   device const uint* ranks [[buffer(1)]],
                                   device uint* packed [[buffer(2)]],
                                   device ushort* packed_mask [[buffer(3)]],
                                   device atomic_uint* missing [[buffer(4)]],
                                   device atomic_uint* invalid [[buffer(5)]],
                                   device atomic_uint* share_counts [[buffer(6)]],
                                   constant QuantizePackParams& p [[buffer(7)]],
                                   uint2 id [[thread_position_in_grid]]) {
  uint row = id.x;
  uint ch = id.y;
  bool row_valid = row < p.rows;
  bool row_sampled = row_valid && ((row % p.row_stride) == 0u);
  uint base_col = ch * p.chunk * 4u;
  uint mask_flags = 0u;
  bool any_missing = false, any_invalid = false;

  for (uint w = 0u; w < p.chunk; ++w) {
    uint word = 0u;
    for (uint k = 0u; k < 4u; ++k) {
      uint gc = base_col + w * 4u + k;
      if (gc >= p.cols) break;
      uint code = 0u;
      bool is_miss = false;
      if (row_valid) {
        ulong idx = ulong(gc) * p.rows + row;
        uint slot = bins[idx];
        if (slot == 0xffffu) {
          is_miss = true;
          any_missing = true;
          any_invalid = any_invalid || (p.bins > 255u && !p.mask);
          code = p.mask ? 0u : 255u;
        } else {
          uint bin = ranks[1u + ulong(gc) * kDirectCutSlots + slot];
          bins[idx] = ushort(bin);
          any_invalid = any_invalid || (bin > 255u) || (bin == 255u && p.bins <= 255u);
          code = bin & 255u;
          if (row_sampled && ((gc % p.col_stride) == 0u)) {
            atomic_fetch_add_explicit(share_counts + ulong(gc) * 2u + 0u, 1u, memory_order_relaxed);
            if (bin == 0u)
              atomic_fetch_add_explicit(share_counts + ulong(gc) * 2u + 1u, 1u, memory_order_relaxed);
          }
        }
      }
      if (is_miss) mask_flags |= 1u << (w * 4u + k);
      word |= (code & 255u) << (8u * k);
    }
    if (row_valid && p.do_pack) {
      packed[(ulong(ch) * p.rows + row) * p.chunk + w] = word;
    }
  }
  if (row_valid && p.do_pack && p.mask) {
    packed_mask[ulong(ch) * p.rows + row] = ushort(mask_flags);
  }
  if (simd_any(any_missing) && !(id.x & 31u)) atomic_store_explicit(missing, 1u, memory_order_relaxed);
  if (simd_any(any_invalid) && !(id.x & 31u)) atomic_store_explicit(invalid, 1u, memory_order_relaxed);
}
