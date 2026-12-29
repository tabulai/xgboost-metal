// Last-TG-out helpers for fusing gradient_scales directly into partial-sum
// gradient kernels (zero spin-wait, self-resetting accumulator + counter in
// the 16-byte-aligned tail of the scales buffer).
inline uint gradient_scales_acc_offset(uint groups) {
  return (groups * 18u + 3u) & ~3u;
}

inline void gradient_scales_finish_component(device atomic_uint* acc,
                                             device float2* scales,
                                             uint group, uint groups, uint comp,
                                             uint rows, uint flags, bool unit_h_comp) {
  int exponent = 0;
  if (unit_h_comp) {
    ulong v = ulong(rows) << 21;
    uint hi = uint(v >> 32), lo = uint(v);
    if (hi) exponent = max(0, int(5u * 32u + 32u - clz(hi)) - 149);
    else if (lo) exponent = max(0, int(4u * 32u + 32u - clz(lo)) - 149);
  } else {
    device atomic_uint* src = acc + (ulong(group) * 2u + comp) * kObjectiveMassWords;
    bool found = false;
    for (uint w = kObjectiveMassWords; w-- > 0;) {
      uint val = atomic_exchange_explicit(src + w, 0u, memory_order_relaxed);
      if (!found && val) {
        exponent = max(0, int(w * 32u + 32u - clz(val)) - 149);
        found = true;
      }
    }
  }
  reinterpret_cast<device float*>(scales)[group * 2u + comp] =
      as_type<float>(uint(62 - exponent + 127) << 23);
  if (comp == 0u) {
    uint rounded_kind = (flags & kGradientRoundedPairPlane) ? 2u :
                        uint(bool(flags & kGradientRoundedPlane));
    reinterpret_cast<device GradCert*>(scales + groups)[group] =
        GradCert{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, rounded_kind, 0, 0, 0, 0, 0};
  }
}

inline void gradient_scales_last_tg_single(device uint* partial_or_scales,
                                           threadgroup atomic_uint* mass,
                                           constant GradientParams& p,
                                           bool unit_h, uint tiles, uint lane) {
  auto scales = reinterpret_cast<device float2*>(partial_or_scales);
  auto acc = reinterpret_cast<device atomic_uint*>(partial_or_scales) + gradient_scales_acc_offset(1u);
  auto done_counter = acc + kGradientPartialWords;
  uint active_words = unit_h ? kObjectiveMassWords : kGradientPartialWords;
  if (lane < active_words) {
    uint out_word = atomic_load_explicit(mass + lane, memory_order_relaxed);
    if (out_word) {
      uint comp = lane < kObjectiveMassWords ? 0u : 1u;
      uint w = comp ? lane - kObjectiveMassWords : lane;
      mass_atomic_word(acc + comp * kObjectiveMassWords, w, out_word);
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (lane == 0u) {
    uint done = atomic_fetch_add_explicit(done_counter, 1u, memory_order_relaxed) + 1u;
    atomic_store_explicit(mass, uint(done == tiles), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (atomic_load_explicit(mass, memory_order_relaxed)) {
    threadgroup_barrier(mem_flags::mem_device);
    if (lane == 0u) atomic_store_explicit(done_counter, 0u, memory_order_relaxed);
    if (lane < 2u) {
      gradient_scales_finish_component(acc, scales, 0u, 1u, lane, p.rows, p.flags, unit_h && lane == 1u);
    }
  }
}

inline void gradient_scales_last_tg_multi(device uint* partial_or_scales,
                                          threadgroup atomic_uint* mass,
                                          constant GradientParams& p,
                                          uint tiles, uint lane) {
  uint groups = p.groups;
  uint total_words = groups * kGradientPartialWords;
  auto scales = reinterpret_cast<device float2*>(partial_or_scales);
  auto acc = reinterpret_cast<device atomic_uint*>(partial_or_scales) + gradient_scales_acc_offset(groups);
  auto done_counter = acc + total_words;
  for (uint i = lane; i < total_words; i += 256u) {
    uint out_word = atomic_load_explicit(mass + i, memory_order_relaxed);
    if (out_word) {
      uint k = i / kGradientPartialWords;
      uint rem = i - k * kGradientPartialWords;
      uint comp = rem < kObjectiveMassWords ? 0u : 1u;
      uint w = comp ? rem - kObjectiveMassWords : rem;
      mass_atomic_word(acc + (ulong(k) * 2u + comp) * kObjectiveMassWords, w, out_word);
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (lane == 0u) {
    uint done = atomic_fetch_add_explicit(done_counter, 1u, memory_order_relaxed) + 1u;
    atomic_store_explicit(mass, uint(done == tiles), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (atomic_load_explicit(mass, memory_order_relaxed)) {
    threadgroup_barrier(mem_flags::mem_device);
    if (lane == 0u) atomic_store_explicit(done_counter, 0u, memory_order_relaxed);
    for (uint slot = lane; slot < 2u * groups; slot += 256u) {
      gradient_scales_finish_component(acc, scales, slot >> 1, groups, slot & 1u, p.rows, p.flags, false);
    }
  }
}

// CUDA budgets 62 bits for reproducible signed gradient sums. Use an exact
// magnitude bound here: float32 magnitudes are integers in units of 2^-149,
// and ten limbs also cover UINT32_MAX rows of the largest finite float32.
kernel void gradient_partial_sums(device const Pair* gradient [[buffer(0)]],
                                   device uint* partial [[buffer(1)]],
                                   constant GradientParams& p [[buffer(2)]],
                                   uint2 block [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint mass[kGradientPartialWords];
  if (lane < kGradientPartialWords) atomic_store_explicit(mass + lane, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong begin = ulong(block.x) * kGradientRowsPerTile;
  ulong end = min(begin + kGradientRowsPerTile, ulong(p.rows));
  for (uint step = 0; step < kGradientRowsPerTile; step += 256u) {
    ulong row = begin + step + lane;
    uint g_bits = 0u, h_bits = 0u;
    if (row < end) {
      auto value = gradient[row * p.groups + block.y];
      g_bits = as_type<uint>(value.g) & 0x7fffffffu;
      h_bits = as_type<uint>(value.h) & 0x7fffffffu;
    }
    mass_simd_add(mass, g_bits);
    mass_simd_add(mass + kObjectiveMassWords, h_bits);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong tiles = (ulong(p.rows) + kGradientRowsPerTile - 1) / kGradientRowsPerTile;
  ulong offset = (ulong(block.y) * tiles + block.x) * kGradientPartialWords;
  if (lane < kGradientPartialWords)
    partial[offset + lane] = atomic_load_explicit(mass + lane, memory_order_relaxed);
}

kernel void gradients_and_partial_sums(device const float* predictions [[buffer(0)]],
                                       device const float* labels [[buffer(1)]],
                                       device const float* weights [[buffer(2)]],
                                       device Pair* output [[buffer(3)]],
                                       device uint* partial [[buffer(4)]],
                                       constant GradientParams& p [[buffer(5)]],
                                       uint2 block [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint mass[kGradientPartialWords];
  bool unit_h = (p.objective == 0u || p.objective == kSquaredLog1p) && !p.has_weight;
  if (lane < (unit_h ? kObjectiveMassWords : kGradientPartialWords))
    atomic_store_explicit(mass + lane, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong begin = ulong(block.x) * kGradientRowsPerTile;
  ulong end = min(begin + kGradientRowsPerTile, ulong(p.rows));
  uint group = block.y;
  for (uint step = 0; step < kGradientRowsPerTile; step += 256u) {
    ulong row = begin + step + lane;
    uint g_bits = 0u, h_bits = 0u;
    if (row < end) {
      Pair value = compute_gradient_pair(predictions, labels, weights, p, uint(row), group);
      output[row * p.groups + group] = value;
      g_bits = as_type<uint>(value.g) & 0x7fffffffu;
      if (!unit_h) h_bits = as_type<uint>(value.h) & 0x7fffffffu;
    }
    mass_simd_add(mass, g_bits);
    if (!unit_h) mass_simd_add(mass + kObjectiveMassWords, h_bits);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong tiles = (ulong(p.rows) + kGradientRowsPerTile - 1) / kGradientRowsPerTile;
  if ((p.flags & kGradientFusedScales) && p.groups == 1u) {
    gradient_scales_last_tg_single(partial, mass, p, unit_h, uint(tiles), lane);
    return;
  }
  ulong offset = (ulong(group) * tiles + block.x) * kGradientPartialWords;
  if (lane < kGradientPartialWords) {
    uint out_word;
    if (unit_h && lane >= kObjectiveMassWords) {
      uint tile_rows = uint(end - begin);
      out_word = (lane == kObjectiveMassWords + 4u) ? (tile_rows << 21) : 0u;
    } else {
      out_word = atomic_load_explicit(mass + lane, memory_order_relaxed);
    }
    partial[offset + lane] = out_word;
  }
}

// Fused softmax gradients + exact per-class partial sums.
// Uses compact non-unrolled loops (matching gradients_softmax register footprint)
// to avoid register spill across survival_exp and mass_simd_add.
template <uint MaxK>
inline void gradients_softmax_and_partial_sums_body(device const float* predictions,
                                                    device const float* labels,
                                                    device const float* weights,
                                                    device Pair* output,
                                                    device uint* partial,
                                                    constant GradientParams& p,
                                                    uint block, uint lane,
                                                    threadgroup atomic_uint* mass) {
  uint groups = p.groups;
  uint total_words = groups * kGradientPartialWords;
  for (uint i = lane; i < total_words; i += 256u)
    atomic_store_explicit(mass + i, 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong begin = ulong(block) * kGradientRowsPerTile;
  ulong end = min(begin + kGradientRowsPerTile, ulong(p.rows));
  uint label_cols = p.label_cols;
  for (uint step = 0; step < kGradientRowsPerTile; step += 256u) {
    ulong row = begin + step + lane;
    bool valid = row < end;
    float exps[MaxK];
    float d = 1.0f;
    float weight = 1.0f;
    if (valid) {
      ulong base = row * groups;
      float max_value = -INFINITY;
      for (uint k = 0; k < groups; ++k) max_value = max(max_value, predictions[base + k]);
      float2 denom = 0;
      for (uint k = 0; k < groups; ++k) {
        float e = extended_result(survival_exp(sr(predictions[base + k] - max_value)));
        exps[k] = e;
        denom = accurate_add(denom, float2(e, 0));
      }
      d = denom.x + denom.y;
      weight = p.has_weight ? weights[row] : 1.0f;
    }
    for (uint k = 0; k < groups; ++k) {
      uint g_bits = 0u, h_bits = 0u;
      if (valid) {
        float label = labels[row * label_cols + min(k, label_cols - 1u)];
        float prob = exps[k] / d;
        float g = prob - float(uint(label) == k);
        Pair pair{g * weight, max(fabs(g) * weight, 1.0e-16f)};
        output[row * groups + k] = pair;
        g_bits = as_type<uint>(pair.g) & 0x7fffffffu;
        h_bits = as_type<uint>(pair.h) & 0x7fffffffu;
      }
      mass_simd_add(mass + k * kGradientPartialWords, g_bits);
      mass_simd_add(mass + k * kGradientPartialWords + kObjectiveMassWords, h_bits);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong tiles = (ulong(p.rows) + kGradientRowsPerTile - 1) / kGradientRowsPerTile;
  if (p.flags & kGradientFusedScales) {
    gradient_scales_last_tg_multi(partial, mass, p, uint(tiles), lane);
    return;
  }
  for (uint i = lane; i < total_words; i += 256u) {
    uint k = i / kGradientPartialWords;
    uint w = i - k * kGradientPartialWords;
    partial[(ulong(k) * tiles + block) * kGradientPartialWords + w] =
        atomic_load_explicit(mass + i, memory_order_relaxed);
  }
}

kernel void gradients_softmax_and_partial_sums_8(device const float* predictions [[buffer(0)]],
                                                 device const float* labels [[buffer(1)]],
                                                 device const float* weights [[buffer(2)]],
                                                 device Pair* output [[buffer(3)]],
                                                 device uint* partial [[buffer(4)]],
                                                 constant GradientParams& p [[buffer(5)]],
                                                 uint block [[threadgroup_position_in_grid]],
                                                 uint lane [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint mass[8 * kGradientPartialWords];
  gradients_softmax_and_partial_sums_body<8>(predictions, labels, weights, output, partial, p, block, lane, mass);
}

kernel void gradients_softmax_and_partial_sums_16(device const float* predictions [[buffer(0)]],
                                                  device const float* labels [[buffer(1)]],
                                                  device const float* weights [[buffer(2)]],
                                                  device Pair* output [[buffer(3)]],
                                                  device uint* partial [[buffer(4)]],
                                                  constant GradientParams& p [[buffer(5)]],
                                                  uint block [[threadgroup_position_in_grid]],
                                                  uint lane [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint mass[16 * kGradientPartialWords];
  gradients_softmax_and_partial_sums_body<16>(predictions, labels, weights, output, partial, p, block, lane, mass);
}

kernel void gradients_softmax_and_partial_sums(device const float* predictions [[buffer(0)]],
                                               device const float* labels [[buffer(1)]],
                                               device const float* weights [[buffer(2)]],
                                               device Pair* output [[buffer(3)]],
                                               device uint* partial [[buffer(4)]],
                                               constant GradientParams& p [[buffer(5)]],
                                               uint block [[threadgroup_position_in_grid]],
                                               uint lane [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint mass[32 * kGradientPartialWords];
  gradients_softmax_and_partial_sums_body<32>(predictions, labels, weights, output, partial, p, block, lane, mass);
}

// Fused deferred single-tree bin prediction + single-group gradients + partial sums.
// Uses compact 8B PredictBinNode TG SRAM cache (up to 2048 nodes = 16 KiB)
// and eliminates the DRAM round-trip of next_prediction.
kernel void predict_bins_and_gradients_partial_sums(
    device const float* data [[buffer(0)]],
    device const Node* nodes [[buffer(1)]],
    device const TreeMeta* trees [[buffer(2)]],
    device const float* base_score [[buffer(3)]],
    device const float* base_margin [[buffer(4)]],
    device float* next_prediction [[buffer(5)]],
    device const ushort* bins [[buffer(6)]],
    device const float* cuts [[buffer(7)]],
    device const uint* cut_counts [[buffer(8)]],
    device const PredictBinNode* bin_nodes [[buffer(9)]],
    device const float* labels [[buffer(10)]],
    device const float* weights [[buffer(11)]],
    device Pair* output [[buffer(12)]],
    device uint* partial [[buffer(13)]],
    device const uint* categories [[buffer(14)]],
    constant PredictGradParams& pg [[buffer(15)]],
    threadgroup PredictBinNode* s_nodes [[threadgroup(0)]],
    uint block [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  constant PredictParams& pp = pg.pred;
  constant GradientParams& gp = pg.grad;
  threadgroup atomic_uint mass[kGradientPartialWords];
  threadgroup atomic_uint tg_fallback;
  bool unit_h = (gp.objective == 0u || gp.objective == kSquaredLog1p) && !gp.has_weight;
  if (lane < (unit_h ? kObjectiveMassWords : kGradientPartialWords))
    atomic_store_explicit(mass + lane, 0, memory_order_relaxed);
  if (lane == 0u) atomic_store_explicit(&tg_fallback, 0u, memory_order_relaxed);
  uint match = 0xffffffffu, match_count = 0u;
  for (uint t = pp.tree_begin; t < pp.trees; ++t) {
    TreeMeta tm = trees[t];
    if ((tm.outputs == 1u && tm.group != 0u) || tm.round < pp.begin || tm.round >= pp.end) continue;
    match = t;
    ++match_count;
  }
  bool use_tg_cache = false;
  bool use_dev_bin = false;
  uint tree_begin = 0u, tree_count = 0u;
  if (match_count == 1u && !pp.has_tree_weights) {
    TreeMeta tm = trees[match];
    tree_begin = tm.begin;
    tree_count = tm.count;
    if (tm.outputs == 1u && tree_count > 0u) {
      if (tree_count <= pg.tree_node_cap && tree_count <= 2048u) {
        use_tg_cache = true;
        bool bad = false;
        if (pg.use_bin_nodes) {
          for (uint i = lane; i < tree_count; i += 256u) {
            PredictBinNode bn = bin_nodes[tree_begin + i];
            s_nodes[i] = bn;
            bad = bad || (bn.meta == 0xe0000000u);
          }
        } else {
          for (uint i = lane; i < tree_count; i += 256u) {
            PredictBinNode bn = pack_node_to_bin_node(nodes[tree_begin + i], cuts, cut_counts, pg.hist_bins);
            s_nodes[i] = bn;
            bad = bad || (bn.meta == 0xe0000000u);
          }
        }
        if (bad) atomic_store_explicit(&tg_fallback, 1u, memory_order_relaxed);
      } else if (pg.use_bin_nodes == 1u && pp.cols < 32768u && tree_count <= 16384u) {
        use_dev_bin = true;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (use_tg_cache && atomic_load_explicit(&tg_fallback, memory_order_relaxed)) use_tg_cache = false;
  ulong begin = ulong(block) * kGradientRowsPerTile;
  ulong end = min(begin + kGradientRowsPerTile, ulong(gp.rows));
  for (uint step = 0; step < kGradientRowsPerTile; step += 256u) {
    ulong row = begin + step + lane;
    uint g_bits = 0u, h_bits = 0u;
    if (row < end) {
      float pred = pp.has_margin ? base_margin[row] : base_score[0];
      if (use_tg_cache) {
        pred += traverse_predict_bin_nodes(s_nodes, bins, data, uint(row), pp.rows, pp.cols);
      } else if (use_dev_bin) {
        pred += traverse_predict_bin_nodes(bin_nodes + tree_begin, bins, data, uint(row), pp.rows, pp.cols);
      } else if (match_count == 1u && tree_count > 0u) {
        pred += leaf_value_general(data, uint(row), pp.cols, nodes, tree_begin, categories);
      } else if (match_count > 1u) {
        for (uint t = pp.tree_begin; t < pp.trees; ++t) {
          TreeMeta tm = trees[t];
          if ((tm.outputs == 1u && tm.group != 0u) || tm.round < pp.begin || tm.round >= pp.end) continue;
          pred += leaf_value_general(data, uint(row), pp.cols, nodes, tm.begin, categories);
        }
      }
      next_prediction[row] = pred;
      Pair value = compute_gradient_pair_value(pred, next_prediction, labels, weights, gp, uint(row), 0u);
      output[row] = value;
      g_bits = as_type<uint>(value.g) & 0x7fffffffu;
      if (!unit_h) h_bits = as_type<uint>(value.h) & 0x7fffffffu;
    }
    mass_simd_add(mass, g_bits);
    if (!unit_h) mass_simd_add(mass + kObjectiveMassWords, h_bits);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (gp.flags & kGradientFusedScales) {
    uint tiles = uint((ulong(gp.rows) + kGradientRowsPerTile - 1) / kGradientRowsPerTile);
    gradient_scales_last_tg_single(partial, mass, gp, unit_h, tiles, lane);
    return;
  }
  ulong offset = ulong(block) * kGradientPartialWords;
  if (lane < kGradientPartialWords) {
    uint out_word;
    if (unit_h && lane >= kObjectiveMassWords) {
      uint tile_rows = uint(end - begin);
      out_word = (lane == kObjectiveMassWords + 4u) ? (tile_rows << 21) : 0u;
    } else {
      out_word = atomic_load_explicit(mass + lane, memory_order_relaxed);
    }
    partial[offset + lane] = out_word;
  }
}

// Fused deferred multiclass bin prediction + softmax gradients + partial sums
// (zero-spill unrolled single-buffer specializations for MaxK = 8 and 16).
template <uint MaxK>
inline void predict_bins_and_gradients_softmax_partial_sums_body(
    device const float* data, device const Node* nodes, device const TreeMeta* trees,
    device const float* base_score, device const float* base_margin,
    device float* next_prediction, device const ushort* bins,
    device const float* cuts, device const uint* cut_counts,
    device const PredictBinNode* bin_nodes, device const float* labels,
    device const float* weights, device Pair* output, device uint* partial,
    constant PredictGradParams& pg, threadgroup PredictBinNode* s_nodes,
    uint block, uint lane, threadgroup atomic_uint* mass, threadgroup uint* tree_ok) {
  constant PredictParams& pp = pg.pred;
  constant GradientParams& gp = pg.grad;
  uint groups = gp.groups;
  uint cap = pg.tree_node_cap;
  uint total_words = groups * kGradientPartialWords;
  for (uint i = lane; i < total_words; i += 256u)
    atomic_store_explicit(mass + i, 0, memory_order_relaxed);
  if (lane < groups) {
    uint t = pp.tree_begin + lane;
    bool ok = false;
    if (t < pp.trees) {
      TreeMeta tm = trees[t];
      ok = tm.outputs == 1u && tm.group == lane && tm.round >= pp.begin && tm.round < pp.end &&
           tm.count > 0u && tm.count <= cap;
    }
    tree_ok[lane] = uint(ok);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint total_nodes = groups * cap;
  for (uint idx = lane; idx < total_nodes; idx += 256u) {
    uint k = idx / cap;
    uint i = idx - k * cap;
    if (tree_ok[k]) {
      TreeMeta tm = trees[pp.tree_begin + k];
      if (i < tm.count) {
        PredictBinNode bn = pg.use_bin_nodes ? bin_nodes[tm.begin + i] :
            pack_node_to_bin_node(nodes[tm.begin + i], cuts, cut_counts, pg.hist_bins);
        s_nodes[idx] = bn;
        if (bn.meta == 0xe0000000u)
          atomic_store_explicit(reinterpret_cast<threadgroup atomic_uint*>(tree_ok + k), 0u, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong begin = ulong(block) * kGradientRowsPerTile;
  ulong end = min(begin + kGradientRowsPerTile, ulong(gp.rows));
  uint label_cols = gp.label_cols;
  for (uint step = 0; step < kGradientRowsPerTile; step += 256u) {
    ulong row = begin + step + lane;
    bool valid = row < end;
    float buf[MaxK];
    float d = 1.0f;
    float weight = 1.0f;
    if (valid) {
      ulong base = row * groups;
      float max_value = -INFINITY;
      for (uint k = 0; k < groups; ++k) {
        float pval = pp.has_margin ? base_margin[row * pp.margin_groups + k] : base_score[k];
        if (tree_ok[k]) {
          pval += traverse_predict_bin_nodes(s_nodes + k * cap, bins, data, uint(row), pp.rows, pp.cols);
        } else {
          for (uint t = pp.tree_begin; t < pp.trees; ++t) {
            TreeMeta tm = trees[t];
            if ((tm.outputs == 1u && tm.group != k) || tm.round < pp.begin || tm.round >= pp.end) continue;
            pval += leaf_value_numeric(data, uint(row), pp.cols, nodes, tm.begin);
          }
        }
        next_prediction[base + k] = pval;
        buf[k] = pval;
        max_value = max(max_value, pval);
      }
      float2 denom = 0;
      for (uint k = 0; k < groups; ++k) {
        float e = extended_result(survival_exp(sr(buf[k] - max_value)));
        buf[k] = e;
        denom = accurate_add(denom, float2(e, 0));
      }
      d = denom.x + denom.y;
      weight = gp.has_weight ? weights[row] : 1.0f;
    }
    for (uint k = 0; k < groups; ++k) {
      uint g_bits = 0u, h_bits = 0u;
      if (valid) {
        float label = labels[row * label_cols + min(k, label_cols - 1u)];
        float prob = buf[k] / d;
        float g = prob - float(uint(label) == k);
        Pair pair{g * weight, max(fabs(g) * weight, 1.0e-16f)};
        output[row * groups + k] = pair;
        g_bits = as_type<uint>(pair.g) & 0x7fffffffu;
        h_bits = as_type<uint>(pair.h) & 0x7fffffffu;
      }
      mass_simd_add(mass + k * kGradientPartialWords, g_bits);
      mass_simd_add(mass + k * kGradientPartialWords + kObjectiveMassWords, h_bits);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ulong tiles = (ulong(gp.rows) + kGradientRowsPerTile - 1) / kGradientRowsPerTile;
  if (gp.flags & kGradientFusedScales) {
    gradient_scales_last_tg_multi(partial, mass, gp, uint(tiles), lane);
    return;
  }
  for (uint i = lane; i < total_words; i += 256u) {
    uint k = i / kGradientPartialWords;
    uint w = i - k * kGradientPartialWords;
    partial[(ulong(k) * tiles + block) * kGradientPartialWords + w] =
        atomic_load_explicit(mass + i, memory_order_relaxed);
  }
}

kernel void predict_bins_and_gradients_softmax_partial_sums_8(
    device const float* data [[buffer(0)]], device const Node* nodes [[buffer(1)]],
    device const TreeMeta* trees [[buffer(2)]], device const float* base_score [[buffer(3)]],
    device const float* base_margin [[buffer(4)]], device float* next_prediction [[buffer(5)]],
    device const ushort* bins [[buffer(6)]], device const float* cuts [[buffer(7)]],
    device const uint* cut_counts [[buffer(8)]], device const PredictBinNode* bin_nodes [[buffer(9)]],
    device const float* labels [[buffer(10)]], device const float* weights [[buffer(11)]],
    device Pair* output [[buffer(12)]], device uint* partial [[buffer(13)]],
    constant PredictGradParams& pg [[buffer(14)]],
    threadgroup PredictBinNode* s_nodes [[threadgroup(0)]],
    uint block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint mass[8 * kGradientPartialWords];
  threadgroup uint tree_ok[8];
  predict_bins_and_gradients_softmax_partial_sums_body<8>(
      data, nodes, trees, base_score, base_margin, next_prediction, bins, cuts, cut_counts,
      bin_nodes, labels, weights, output, partial, pg, s_nodes, block, lane, mass, tree_ok);
}

kernel void predict_bins_and_gradients_softmax_partial_sums(
    device const float* data [[buffer(0)]], device const Node* nodes [[buffer(1)]],
    device const TreeMeta* trees [[buffer(2)]], device const float* base_score [[buffer(3)]],
    device const float* base_margin [[buffer(4)]], device float* next_prediction [[buffer(5)]],
    device const ushort* bins [[buffer(6)]], device const float* cuts [[buffer(7)]],
    device const uint* cut_counts [[buffer(8)]], device const PredictBinNode* bin_nodes [[buffer(9)]],
    device const float* labels [[buffer(10)]], device const float* weights [[buffer(11)]],
    device Pair* output [[buffer(12)]], device uint* partial [[buffer(13)]],
    constant PredictGradParams& pg [[buffer(14)]],
    threadgroup PredictBinNode* s_nodes [[threadgroup(0)]],
    uint block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint mass[16 * kGradientPartialWords];
  threadgroup uint tree_ok[16];
  predict_bins_and_gradients_softmax_partial_sums_body<16>(
      data, nodes, trees, base_score, base_margin, next_prediction, bins, cuts, cut_counts,
      bin_nodes, labels, weights, output, partial, pg, s_nodes, block, lane, mass, tree_ok);
}

kernel void gradient_scales(device const uint* partial [[buffer(0)]],
                             device float2* scales [[buffer(1)]],
                             constant GradientParams& p [[buffer(2)]],
                             uint2 block [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]]) {
  // Distribute limbs across the eight SIMD groups, then propagate
  // carries once. At 512 rows per tile there are at most 2^23 tiles.
  // Each limb sum is below 2^55, so both parts of the SIMD sum fit uint.
  threadgroup ulong sums[kObjectiveMassWords];
  ulong tiles = (ulong(p.rows) + kGradientRowsPerTile - 1) / kGradientRowsPerTile;
  for (uint word = lane / 32; word < kObjectiveMassWords; word += 8) {
    ulong sum = 0;
    for (ulong tile = lane & 31u; tile < tiles; tile += 32) {
      ulong offset = ((ulong(block.y) * tiles + tile) * 2 + block.x) * kObjectiveMassWords;
      sum += partial[offset + word];
    }
    uint low = simd_sum(uint(sum) & 0x07ffffffu);
    uint high = simd_sum(uint(sum >> 27));
    if (simd_is_first()) sums[word] = (ulong(high) << 27) + low;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!lane) {
    ObjectiveMass total;
    ulong carry = 0;
    for (uint word = 0; word < kObjectiveMassWords; ++word) {
      ulong v = sums[word] + carry;
      total.word[word] = uint(v);
      carry = v >> 32;
    }
    int exponent = 0;
    for (uint word = kObjectiveMassWords; word-- > 0;) if (total.word[word]) {
      // Strict next power, as in CUDA CreateRoundingFactor; retain a minimum
      // magnitude bound of one. The scale exponent lies in [-98, 62].
      exponent = max(0, int(word * 32 + 32 - clz(total.word[word])) - 149);
      break;
    }
    // The scaled absolute sum is at most 2^62. Nearest-even quantization adds
    // at most rows/2, keeping every partial signed sum strictly below 2^63.
    reinterpret_cast<device float*>(scales)[block.y * 2 + block.x] =
        as_type<float>(uint(62 - exponent + 127) << 23);
    if (block.x == 0) {
      uint rounded_kind = (p.flags & kGradientRoundedPairPlane) ? 2u :
                          uint(bool(p.flags & kGradientRoundedPlane));
      reinterpret_cast<device GradCert*>(scales + p.groups)[block.y] =
          GradCert{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, rounded_kind, 0, 0, 0, 0, 0};
    }
  }
}
