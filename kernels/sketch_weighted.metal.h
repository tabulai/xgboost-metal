// CUDA's separate sort/scan stages motivate separate scheduling here. Arbitrary
// weights still require the CPU's tie permutation and ordered float32 sums.
// Detection is parallel; repair has a uniform batch owner; entry formation and
// pruning keep the original per-thread mapping. Counts hold repair flags until
// the final dispatch. All three passes share the existing command and buffers.
enum : uint { kSketchRepair = 1, kSketchWide = 2 };
kernel void sketch_weighted_detect(device const float2* input [[buffer(0)]],
                                   device const SketchBatch* batches [[buffer(1)]],
                                   device uint* flags [[buffer(2)]],
                                   constant SketchParams& p [[buffer(3)]],
                                   uint batch [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  if (batch >= p.tasks) return;
  auto task = batches[batch];
  auto source = input + task.offset;
  uint status = 0;
  for (uint i = tid; i < task.size; i += 256) {
    float2 right = source[i];
    // These positive weights are multiples of 2^-63. Their ordered
    // sums and differences stay on that lattice. Even division by a
    // uint leaves nonzero prune ranks normal, so ordinary float32
    // arithmetic has the same rounding as the gradual-underflow path.
    if (!(right.y >= 0x1p-40f && right.y <= 0x1p40f)) status |= kSketchWide;
    if (!i) continue;
    float2 left = source[i - 1];
    if (!fp32_equal(left.x, right.x)) continue;
    // Two weights have a single commutative addition. Only a third
    // equal value can make the association matter. Mixed signs of zero
    // still require the reference permutation to pick the first value.
    if (as_type<uint>(left.x) != as_type<uint>(right.x) ||
        (!task.reserved && !fp32_equal(left.y, right.y) &&
         ((i >= 2 && fp32_equal(source[i - 2].x, left.x)) ||
          (i + 1 < task.size && fp32_equal(source[i + 1].x, right.x)))))
      status |= kSketchRepair;
  }
  threadgroup uint partial[8];
  uint warp = simd_or(status);
  if ((tid & 31) == 0) partial[tid >> 5] = warp;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 32) {
    uint all = simd_or(tid < 8 ? partial[tid] : 0u);
    if (!tid) flags[batch] = all;
  }
}

// One thread per group makes the batch index uniform to the compiler while
// retaining the complete original queue and unchanged libc++ tie sort.
kernel void sketch_weighted_repair(device float2* input [[buffer(0)]],
                                   device const SketchBatch* batches [[buffer(1)]],
                                   device const uint* flags [[buffer(2)]],
                                   device const float2* queue [[buffer(3)]],
                                   constant SketchParams& p [[buffer(4)]],
                                   uint batch [[threadgroup_position_in_grid]]) {
  if (batch >= p.tasks || !(flags[batch] & kSketchRepair)) return;
  auto task = batches[batch];
  auto source = input + task.offset;
  for (uint i = 0; i < task.size; ++i) source[i] = queue[task.input + i];
  sketch_tie_sort(source, task.size);
}

// The 64-thread mapping is deliberate: giving all formation and pruning work
// to uniform owners regressed the earlier million-row weighted control.
kernel void sketch_weighted_form(device const float2* input [[buffer(0)]],
                                 device const SketchBatch* batches [[buffer(1)]],
                                 device float4* summaries [[buffer(2)]],
                                 device uint* sizes [[buffer(3)]],
                                 constant SketchParams& p [[buffer(4)]],
                                 uint batch [[thread_position_in_grid]]) {
  if (batch >= p.tasks) return;
  auto task = batches[batch];
  auto source = input + task.offset;
  auto output = summaries + task.offset;
  sizes[batch] = (sizes[batch] & kSketchWide) ? sketch_form_ordered<false>(source, task, output)
                                             : sketch_form_ordered<true>(source, task, output);
}
