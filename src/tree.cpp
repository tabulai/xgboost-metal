#include "metalgb/engine.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <deque>
#include <numeric>
#include <optional>
#include <queue>
#include <set>

namespace metalgb {
struct PendingQuantize {
  Buffer source, scales, output;
  GradientParams params{};
  bool active{false};
  bool allow_skip_long2{false};
};
namespace {
thread_local PendingQuantize* g_pending_quantize = nullptr;
void flush_pending_quantize(Command* command) {
  if (!g_pending_quantize || !g_pending_quantize->active || !command) return;
  auto& pq = *g_pending_quantize;
  command->dispatch("quantize_gradients", {pq.source, pq.scales, pq.output}, pq.params,
                    {div_up(pq.params.rows, 256), pq.params.groups, 1});
  pq.active = false;
}
}  // namespace
void set_pending_quantize(PendingQuantize* pending) noexcept { g_pending_quantize = pending; }
namespace {
template<class T> Buffer upload(std::vector<T> const& v) { return Buffer(v.data(), v.size() * sizeof(T)); }

std::vector<int> monotone_constraints(std::string text, u32 columns) {
  std::vector<int> result(columns, 0);
  if (text.empty() || text == "()") return result;
  std::replace(text.begin(), text.end(), '(', '['); std::replace(text.begin(), text.end(), ')', ']');
  auto values = parse_json(text).get<std::vector<int>>();
  require(values.size() <= columns, "monotone_constraints has more entries than features.");
  for (std::size_t i = 0; i < values.size(); ++i) {
    require(values[i] >= -1 && values[i] <= 1, "Monotone constraints must be -1, 0 or 1.");
    result[i] = values[i];
  }
  return result;
}

std::vector<u32> sample_columns(std::vector<u32> values, float fraction, std::mt19937& context_rng,
                                std::span<float const> weights) {
  if (fraction < 1) {
    std::mt19937 rng(context_rng());
    if (weights.empty()) std::shuffle(values.begin(), values.end(), rng);
    else {
      // The host samples feature IDs, using the reference column sampler's
      // exponential keys. All row numerics remain on Metal.
      std::uniform_real_distribution<float> uniform;
      std::vector<float> keys(weights.size(), 0);
      for (auto feature : values) keys[feature] = std::log(uniform(rng)) / std::max(weights[feature], 1.0e-6f);
      std::stable_sort(values.begin(), values.end(), [&](u32 a, u32 b) { return keys[a] > keys[b]; });
    }
    values.resize(std::max<std::size_t>(1, std::floor(values.size() * fraction)));
    std::sort(values.begin(), values.end());
  }
  return values;
}

struct NodePlan {
  u32 id, depth;
  Pair bounds;
  std::vector<Pair> vector_bounds;
  IntPair sum{};
  std::vector<IntPair> vector_sums;
};
struct HistogramPage { Buffer data; std::size_t nodes; };
struct Leaf {
  NodePlan node;
  Split split;
  std::vector<u32> categories;
  std::shared_ptr<HistogramPage> page;
  u32 histogram, begin, count;
  std::vector<VectorWeight> weights;
};
struct LeafOrder {
  bool lossguide;
  bool operator()(Leaf const& a, Leaf const& b) const {
    if (lossguide && a.split.gain != b.split.gain) return a.split.gain < b.split.gain;
    return a.node.id > b.node.id;
  }
};
struct RowSegments { Buffer counts, offsets; };

class TreeWorkspace {
 public:
  TreeWorkspace(bool reuse, std::vector<Buffer>& buffers, std::vector<std::vector<std::uint8_t>>& inputs)
      : reuse_(reuse), buffers_(buffers), inputs_(inputs) {}
  // A batch owns distinct slots until its command completes and its results
  // have been copied into leaves. Cached histograms never use these slots.
  void reset() { next_ = retained_; }
  // These slots stay live throughout a tree; only later per-batch slots reset.
  void retain_prefix() { retained_ = next_; }
  Buffer get(std::size_t bytes) {
    ++requests;
    if (!reuse_) { ++allocations; return Buffer::for_overwrite(bytes); }
    auto& buffer = slot();
    // Any other use may rewrite this slot, so it no longer holds known input.
    inputs_[next_ - 1].clear();
    if (!buffer || buffer.size() < bytes) { buffer = Buffer::for_overwrite(bytes); ++allocations; }
    return buffer.prefix(bytes);
  }
  template<class Container> Buffer copy(Container const& values) {
    auto bytes = checked_product(values.size(), sizeof(*values.data()));
    auto buffer = get(bytes);
    if (bytes) std::memcpy(buffer.data(), values.data(), bytes);
    return buffer;
  }
  // Host inputs that usually repeat between trees (monotone constraints, GPU
  // feature masks and bounds; all read-only on the GPU). With `reuse`, a slot
  // whose last host write had identical bytes, and which no other request has
  // received since, is returned without a store. When committed asynchronous
  // rounds may still read the slot (`shared`), changed bytes go to a new
  // allocation and the slot keeps its previous contents.
  template<class Container> Buffer copy_input(Container const& values, bool reuse, bool shared) {
    auto bytes = checked_product(values.size(), sizeof(*values.data()));
    if (!reuse_ || !bytes) return copy(values);
    ++requests;
    auto& buffer = slot();
    auto& input = inputs_[next_ - 1];
    auto raw = reinterpret_cast<std::uint8_t const*>(values.data());
    if (reuse && buffer && buffer.size() >= bytes && input.size() == bytes &&
        std::equal(raw, raw + bytes, input.begin())) return buffer.prefix(bytes);
    if (shared) { ++allocations; return Buffer(values.data(), bytes); }
    if (!buffer || buffer.size() < bytes) { buffer = Buffer(bytes); ++allocations; }
    std::memcpy(buffer.data(), raw, bytes);
    if (reuse) input.assign(raw, raw + bytes);
    else input.clear();
    return buffer.prefix(bytes);
  }
  u32 requests{0}, allocations{0};
 private:
  Buffer& slot() {
    if (next_ == buffers_.size()) buffers_.emplace_back();
    if (inputs_.size() < buffers_.size()) inputs_.resize(buffers_.size());
    return buffers_[next_++];
  }
  bool reuse_;
  std::size_t next_{0}, retained_{0};
  std::vector<Buffer>& buffers_;
  std::vector<std::vector<std::uint8_t>>& inputs_;
};

class TreeBuilder {
 public:
  TreeBuilder(Learner& learner, Matrix& data, Buffer const& gradient, Buffer const& scales,
              std::mt19937& rng, u32 group, float eta, bool compact, u32 targets, u32 outputs,
              std::vector<Buffer>& workspace, std::vector<std::vector<std::uint8_t>>& inputs,
              Command* root_command, GpuTreeRound* async_round, Buffer const& precomputed_root,
              Buffer const& gradient_codes, CsrMaskedCache* csr_masked_cache)
      : learner_(learner), data_(data), gradient_(gradient), scales_(scales), rng_(rng),
        tree_{{Node{}}, group, learner.rounds, {}, {0}, 1, 1, {}}, eta_(eta), targets_(targets),
        max_depth_(learner.integer("max_depth", 6)), max_leaves_(learner.integer("max_leaves", 0)),
        min_gain_(learner.number("min_split_loss", 0) * (static_cast<float>(targets) / outputs)),
        colsample_bylevel_(learner.number("colsample_bylevel", 1)),
        colsample_bynode_(learner.number("colsample_bynode", 1)),
        vector_(outputs > 1), compact_(compact),
        lossguide_(learner.str("grow_policy", "depthwise") == "lossguide"),
        scan_(learner.integer("metal_partition_scan", 1) != 0),
        fused_(scan_ && learner.integer("metal_fused_partition", 1) != 0),
        subtract_(learner.integer("metal_histogram_subtraction", 1) != 0),
        coalesce_(learner.integer("metal_coalesce_encoders", 0) != 0),
        compute_fill_(learner.integer("metal_compute_fill", 0) != 0),
        parallel_splits_(learner.integer("metal_parallel_splits", 1) != 0),
        fixed_workspace_(learner.integer("metal_tree_fixed_workspace", 1) != 0),
        histogram_missing_(learner.integer("metal_histogram_missing", 1) != 0 && !data.quantized_dense),
        gpu_row_init_(learner.integer("metal_gpu_row_init", 1) != 0),
        constant_inputs_(learner.integer("metal_tree_constant_inputs", 1) != 0),
        path_elision_(learner.integer("metal_replay_path_elision", 1) != 0),
        split_simd_tier_(learner.integer("metal_split_simd_tier", 1) != 0),
        split_simd_pairs_(learner.integer("metal_split_simd_pairs", 512)),
        workspace_(learner.integer("metal_tree_workspace", 1) != 0, workspace, inputs),
        root_command_(root_command), async_round_(async_round), precomputed_root_(precomputed_root),
        gradient_codes_(gradient_codes), csr_masked_cache_(csr_masked_cache), queue_(LeafOrder{lossguide_}) {
    partition_input_ = data.partition_data();
    partition_bounds_ = data.partition_category_bounds();
    auto cache = learner.str("max_cached_hist_node", "18446744073709551615");
    std::size_t read;
    require(!cache.empty() && cache[0] != '-', "max_cached_hist_node must be positive.");
    auto limit = std::stoull(cache, &read);
    require(read == cache.size() && limit > 0, "max_cached_hist_node must be a positive integer.");
    cache_limit_ = limit == UINT64_MAX ? 4096 : limit;
    bool shared_init = learner.has_inflight_rounds() ||
                       (async_round && !async_round->emit_nodes && async_round->batch_index > 0);
    monotone_ = monotone_constraints(learner.str("monotone_constraints"), data.cols);
    monotone_buffer_ = fixed_workspace_ ?
        workspace_.copy_input(monotone_, constant_inputs_, shared_init) : upload(monotone_);
    if (vector_) {
      tree_.outputs = outputs; tree_.split_outputs = targets_;
      tree_.base_weights.resize(targets_);
      tree_.nodes[0].threshold = std::numeric_limits<float>::denorm_min();
    }
    if (!learner.str("interaction_constraints").empty()) {
      interactions_ = parse_json(learner.str("interaction_constraints")).get<std::vector<std::vector<u32>>>();
      if (!interactions_.empty()) paths_.resize(1);
    }
    for (auto const& set : interactions_) for (auto feature : set)
      require(feature < data.cols, "Interaction constraint feature is out of bounds.");
    std::vector<u32> all_features(data.cols); std::iota(all_features.begin(), all_features.end(), 0);
    tree_features_ = sample_columns(std::move(all_features), learner.number("colsample_bytree", 1),
                                    rng_, data.get_info("feature_weights"));
    // Row identities are written once the driver is known: on the GPU for
    // eligible GPU-driven trees, otherwise by initialize_rows().
    auto row_bytes = checked_product(data.rows, sizeof(u32));
    if (fixed_workspace_) {
      rows_ = workspace_.get(row_bytes);
      scratch_rows_ = workspace_.get(row_bytes);
      ranks_ = workspace_.get(row_bytes);
      workspace_.retain_prefix();
    } else {
      rows_ = Buffer(row_bytes);
      scratch_rows_ = Buffer(row_bytes);
      ranks_ = Buffer(row_bytes);
    }
    has_categories_ = std::any_of(data.categorical.as<std::uint8_t>(), data.categorical.as<std::uint8_t>() + data.cols,
                                [](auto type) { return type != 0; });
    sp_ = {1, data.cols, data.histogram_bins, compact ? 0u : group, learner.number("reg_lambda", 1),
           learner.number("reg_alpha", 0), learner.number("min_child_weight", 1),
           learner.number("max_delta_step", 0), learner.integer("max_cat_to_onehot", UINT32_MAX),
           learner.integer("max_cat_threshold", 64),
           static_cast<u32>(div_up(data.histogram_bins, 256) * 256), static_cast<u32>(has_categories_),
           0u, compact || vector_ ? targets_ : learner.groups, 0u, 0u};
    if (!vector_) {
      auto tile = learner.integer("metal_scalar_split_bin_tile", 256);
      require(tile == 0 || (tile >= 32 && tile <= 16384 && tile % 32 == 0),
              "metal_scalar_split_bin_tile must be zero or a multiple of 32 in [32, 16384].");
      u32 count = 0;
      if (parallel_splits_ && tile && data.histogram_bins > tile) {
        auto counts = data.cut_counts.as<u32>();
        auto categorical = data.categorical.as<std::uint8_t>();
        for (u32 feature = 0; feature < data.cols; ++feature)
          if (!categorical[feature]) count = std::max(count, counts[feature]);
      }
      scalar_tiles_ = tile ? std::max(1u, static_cast<u32>(div_up(count, tile))) : 1u;
      scalar_tile_ = scalar_tiles_ > 1 ? tile : 0;
      // The 256-thread host descendant scorer keeps one lane per bin, so it
      // overtakes the 32-lane evaluator plus separate subtraction only when
      // most lanes hold a cut: on an M4 Max, above a mean of about 192 numeric
      // cuts per feature for dense input and 160 with missing values.
      auto counts = data.cut_counts.as<u32>();
      auto categorical = data.categorical.as<std::uint8_t>();
      std::uint64_t cuts = 0, numeric = 0;
      for (u32 feature = 0; feature < data.cols; ++feature)
        if (!categorical[feature]) { cuts += counts[feature]; ++numeric; }
      fallback_wide_cuts_ = numeric && cuts > numeric * (data.quantized_dense ? 192u : 160u);
    }
    split_skip_empty_bins_ = learner.integer("metal_skip_empty_bins", 1) != 0 &&
                             !data.quantized_dense && !vector_ && parallel_splits_ && scalar_tiles_ == 1;
    sparse_pipeline_ = data.is_sparse() && data.cols > 0 && histogram_missing_;
    if (data.is_sparse() && !histogram_missing_) data.ensure_dense_bins();
    bool large = data.rows >= 262144 && data.cols >= 32;
    u32 default_hrows = 2048;
    if (sparse_pipeline_) default_hrows = 256;
    else if (learner.groups > 1 && data.quantized_dense && data.rows >= 32768 && data.cols >= 64) default_hrows = 16384;
    else if (learner.groups > 1 && data.quantized_dense && data.rows >= 32768 && data.cols >= 32) default_hrows = 8192;
    else if (large) default_hrows = 8192;
    else if (data.rows >= 65536 && data.cols >= 128 && data.quantized_dense) default_hrows = 8192;
    else if (data.rows >= 65536 && data.cols >= 32 && data.quantized_dense) default_hrows = 4096;
    rows_per_tile_ = learner.integer("metal_histogram_rows", default_hrows);
    // Packed uint8 bins serve four features with one 4-byte load, so dense
    // numeric inputs beyond a few row tiles also group four features. Lossguide
    // trees never use packed bins; their small nodes favor ungrouped histograms.
    bool packed_grouping = (data.quantized_dense ||
                            (histogram_missing_ && data.packed_bins_masked() && data.rows >= 32768 && data.cols >= 16)) &&
                           !lossguide_ &&
                           data.rows >= 16384 &&
                           learner.integer("metal_histogram_packed_bins", 16) != 0;
    bool unit_w8 = data.quantized_dense && packed_grouping && data.cols >= 32 && data.rows >= 65536 &&
                   data.histogram_bins <= 256 && learner.objective() == 0 &&
                   data.get_info("weight").empty() &&
                   learner.integer("metal_histogram_unit_hessian", 1) != 0 &&
                   !compact_ && (max_depth_ >= 2 && max_depth_ <= 12);
    auto feature_group = sparse_pipeline_ ? 1 : (data.histogram_bins <= 256 ?
        ((packed_grouping && data.cols >= 32 && data.histogram_bins <= 128) || unit_w8 ? 8 :
         large || packed_grouping ? 4 :
         !data.quantized_dense && !vector_ && !has_categories_ ? 2 : 1) : 1);
    features_per_group_ = learner.integer("metal_features_per_group", feature_group);
    require(features_per_group_ >= 1 && features_per_group_ <= 8, "metal_features_per_group must be in [1, 8].");
    if (data.histogram_bins > 256 || !(data.quantized_dense || histogram_missing_)) {
      features_per_group_ = std::min(features_per_group_, 4u);
      if (static_cast<std::size_t>(data.histogram_bins) * features_per_group_ > 1024) features_per_group_ = 1;
    }
    require(rows_per_tile_ >= 256 && rows_per_tile_ <= 16384 && rows_per_tile_ % 256 == 0,
            "metal_histogram_rows must be a multiple of 256 in [256, 16384].");
    histogram_words_ = checked_product(checked_product(targets_, data.cols), (static_cast<std::size_t>(data.histogram_bins) + 1) * 4);
    hp_ = {data.rows, data.cols, data.histogram_bins, compact || vector_ ? targets_ : learner.groups,
             compact ? 0u : group, 0, features_per_group_, targets_};
    learner.active_tuning = {{"histogram_rows", rows_per_tile_}, {"features_per_group", features_per_group_},
                            {"histogram_subtraction", subtract_}, {"partition_scan", scan_},
                            {"fused_partition", fused_}, {"lossguide", lossguide_}, {"histogram_rebuilds", 0},
                            {"coalesced_encoders", coalesce_}, {"compute_fill", compute_fill_}, {"tree_encoders", 0},
                            {"tree_workspace", learner.integer("metal_tree_workspace", 1)},
                            {"tree_fixed_workspace", fixed_workspace_},
                            {"histogram_missing", histogram_missing_},
                            {"sparse_pipeline", sparse_pipeline_},
                            {"split_skip_empty_bins", split_skip_empty_bins_},
                            {"tree_control_fusion", 0}, {"fused_subtraction", 0}, {"fast_weight", 0}, {"fast_gain", 0},
                            {"histogram_present", 0}, {"histogram_compact_scratch", 0}, {"histogram_clear_built", 0},
                            {"histogram_schedule", 0}, {"histogram_single_owner", 0}, {"histogram_packed_bins", 0},
                            {"histogram_packed_mask", 0},
                            {"histogram_unit_hessian", 0}, {"histogram_i32", 0}, {"histogram_first_bin", 0},
                            {"histogram_skip_first_bin", 0}, {"fused_hist_eval", 0},
                            {"split_threads", 32}, {"fast_stats", 0}, {"compact_splits", 0}, {"parallel_root", 0}, {"fused_score", 0},
                            {"fallback_parallel_root", 0}, {"fallback_parallel_splits", 0},
                            {"gpu_tree", 0}, {"gpu_tree_levels", 0}, {"gpu_tree_scratch_bytes", 0},
                            {"tree_fixed_buffer_allocations", fixed_workspace_ ? workspace_.allocations : 4},
                            {"tree_persistent_workspace", learner.integer("metal_tree_workspace", 1) &&
                                                          learner.integer("metal_tree_persistent_workspace", 1)},
                            {"parallel_splits", parallel_splits_},
                            {"scalar_split_bin_tile", scalar_tile_}, {"scalar_split_bin_tiles", scalar_tiles_},
                            {"quantile_direct", data.direct_cuts},
                            {"quantile_cut_tile", data.cut_tile_size}, {"quantile_cut_tiles", data.cut_tile_count},
                            {"quantile_summary_group", data.summary_group_size}, {"quantile_summary_batches", data.summary_batch_count},
                            {"quantile_weighted_summary_stages", data.weighted_summary_stages},
                            {"quantile_weighted_summary_batches", data.weighted_summary_batch_count},
                            {"terminal_histogram_elision", 0}, {"terminal_histogram_pairs", 0},
                            {"parallel_select", 0}, {"deferred_parent_statistics", 0},
                            {"parallel_tree_control", 0},
                            {"parallel_partition_plan", 0}, {"partition_single_pass", 0},
                            {"partition_bin_predicate", 0},
                            {"split_screening", 0}, {"root_screening", 0}, {"split_node_cutoff", 0},
                            {"split_inherit_parent", 0}, {"split_simd_tier", 0},
                            {"gpu_row_init", 0}, {"replay_path_elision", 0},
                            {"tree_constant_inputs", constant_inputs_ && fixed_workspace_ &&
                                                     learner.integer("metal_tree_workspace", 1)},
                            {"tree_buffer_requests", 0}, {"tree_buffer_allocations", 0}};
  }

  Tree grow(Command* gpu_lane) {
    return gpu_tree_eligible() ? grow_on_gpu(gpu_lane) : grow_on_host();
  }

  Tree grow_on_host() {
    flush_pending_quantize(root_command_);
    if (features_per_group_ > 4 || static_cast<std::size_t>(data_.histogram_bins) * features_per_group_ > 1024) {
      features_per_group_ = std::min(features_per_group_, 4u);
      if (static_cast<std::size_t>(data_.histogram_bins) * features_per_group_ > 1024) features_per_group_ = 1;
      hp_.padding0 = features_per_group_;
      learner_.active_tuning["features_per_group"] = features_per_group_;
    }
    if (async_round_ && async_round_->root_is_batch_only) root_command_ = nullptr;
    // Host-driven trees store into retained workspace between waits. Retire
    // committed asynchronous rounds before the first such store.
    if (learner_.has_inflight_rounds()) learner_.drain();
    initialize_rows();
    bool constrained = std::any_of(monotone_.begin(), monotone_.end(), [](auto value) { return value != 0; });
    float bound = constrained ? std::numeric_limits<float>::max() : std::numeric_limits<float>::infinity();
    NodePlan initial{0, 0, {-bound, bound}, {}, {}, {}};
    if (vector_) initial.vector_bounds.assign(targets_, initial.bounds);
    auto root = evaluate({initial}, {}, root_command_).front();
    if (vector_) {
      // Accumulate initial cover in f32. Only prediction leaves are scaled by eta.
      tree_.nodes[0].cover = 0;
      for (u32 target = 0; target < targets_; ++target) {
        tree_.base_weights[target] = root.weights[target].parent;
        tree_.nodes[0].cover += root.weights[target].hessian;
      }
    } else {
      tree_.base_weights[0] = root.split.parent_weight;
      tree_.nodes[0].leaf = root.split.parent_weight * eta_;
    }
    if (!vector_ && max_depth_ && max_depth_ <= 14) {
      auto cap = std::size_t{1} << (max_depth_ + 1);
      if (max_leaves_) cap = std::min(cap, static_cast<std::size_t>(max_leaves_) * 2);
      tree_.nodes.reserve(cap);
      tree_.base_weights.reserve(cap);
    }
    queue_.push(std::move(root));
    for (auto selected = pop(); !selected.empty(); selected = pop()) {
      std::vector<Leaf> parents;
      std::vector<NodePlan> children;
      parents.reserve(selected.size());
      children.reserve(selected.size() * 2);
      for (auto& leaf : selected) {
        auto next = apply(leaf);
        // Driver::Pop has already counted every split in this batch.
        // Skip both siblings when neither can produce two valid grandchildren.
        auto min_hessian = 2.0 * sp_.min_child_weight * targets_;
        if ((!max_depth_ || leaf.node.depth + 1 < max_depth_) && (!max_leaves_ || leaves_ < max_leaves_) &&
            std::max(leaf.split.left_h, leaf.split.right_h) >= min_hessian) {
          parents.push_back(std::move(leaf));
          children.push_back(std::move(next[0]));
          children.push_back(std::move(next[1]));
        }
      }
      if (!children.empty()) for (auto& leaf : evaluate(children, parents))
        if (leaf.split.gain > 0.0f) queue_.push(std::move(leaf));
    }
    learner_.active_tuning["tree_buffer_requests"] = workspace_.requests;
    learner_.active_tuning["tree_buffer_allocations"] = workspace_.allocations;
    if (vector_) for (std::size_t id = 0; id < tree_.nodes.size(); ++id) if (tree_.nodes[id].left < 0) {
      tree_.nodes[id].right = tree_.leaf_weights.size() / tree_.outputs;
      if (targets_ == tree_.outputs) {
        auto begin = tree_.base_weights.begin() + id * targets_;
        for (u32 k = 0; k < targets_; ++k) tree_.leaf_weights.push_back(begin[k] * eta_);
      } else tree_.leaf_weights.resize(tree_.leaf_weights.size() + tree_.outputs);
    }
    return std::move(tree_);
  }

 private:
  // Host row identities. A retained slot that a committed asynchronous round
  // may still read is replaced rather than overwritten.
  void initialize_rows() {
    bool shared = learner_.has_inflight_rounds() ||
                  (async_round_ && !async_round_->emit_nodes && async_round_->batch_index > 0);
    if (fixed_workspace_ && !shared) {
      auto row_ids = rows_.as<u32>();
      std::iota(row_ids, row_ids + data_.rows, u32{0});
    } else {
      std::vector<u32> initial_rows(data_.rows); std::iota(initial_rows.begin(), initial_rows.end(), 0);
      rows_ = upload(initial_rows);
    }
  }

  char const* csr_histogram_kernel() const {
    bool short_rows = data_.sparse_->nnz <= std::uint64_t(data_.rows) * 32;
    return learner_.integer("metal_csr_row_histogram", short_rows) ?
        "histogram_csr_rows" : "histogram_csr_accumulate";
  }

  std::size_t batch_limit() const {
    return !lossguide_ && !max_leaves_ && cache_limit_ >= 4096 && data_.rows >= 4096 &&
           colsample_bylevel_ == 1.0f && colsample_bynode_ == 1.0f ? 2048 : 256;
  }

  bool gpu_categorical_eligible() const {
    bool has_colsample_level_node = learner_.number("colsample_bylevel", 1) < 1.0f ||
                                    learner_.number("colsample_bynode", 1) < 1.0f;
    return has_categories_ && data_.rows >= 4096 && data_.histogram_bins <= 256 &&
           !partition_bounds_ && !sparse_pipeline_ && !has_colsample_level_node &&
           parallel_splits_ && split_screening_eligible() &&
           learner_.integer("metal_fused_subtraction", 1) != 0 &&
           learner_.integer("metal_parallel_select", 1) != 0 &&
           learner_.integer("metal_tree_control_fusion", 1) != 0 &&
           learner_.integer("metal_parallel_tree_control", 1) != 0 &&
           learner_.integer("metal_partition_single_pass", 1) != 0 &&
           learner_.integer("metal_gpu_categorical", 1) != 0;
  }

  bool gpu_tree_eligible() const {
    // Through depth ten, only the terminal frontier may exceed the CPU
    // driver's 256-parent batch, and terminal children are appended in ID
    // order without further evaluation. For deeper trees we require the
    // wide CPU batch so no parent needs to be deferred across levels.
    bool has_colsample_level_node = learner_.number("colsample_bylevel", 1) < 1.0f ||
                                    learner_.number("colsample_bynode", 1) < 1.0f;
    if (!learner_.integer("metal_gpu_tree", 1) || vector_ || lossguide_ ||
        (has_categories_ && !gpu_categorical_eligible()) || !scan_ || !fused_ || !subtract_ || max_leaves_ ||
        max_depth_ < 2 || max_depth_ > 12 || data_.histogram_bins > 256 || scalar_tiles_ != 1 ||
        !interactions_.empty() || (sparse_pipeline_ && !parallel_splits_)) return false;
    if (has_colsample_level_node &&
        (!data_.cols || data_.cols > 2048 || !data_.get_info("feature_weights").empty() || async_round_))
      return false;
    if (cache_limit_ < (std::size_t{1} << max_depth_) - 1) return false;
    if (max_depth_ > 10 && batch_limit() < (std::size_t{1} << (max_depth_ - 1))) return false;
    // Reject oversized requests before preparing packed bins. The final
    // estimate below includes the actual terminal storage layout.
    return gpu_tree_scratch_bytes(data_.rows >= 8192) <= gpu_tree_budget();
  }

  std::size_t gpu_tree_budget() const {
    if (max_depth_ <= 10) return 256u << 20;
    return std::min<std::uint64_t>(512ull << 20, Runtime::get().recommended_working_set() / 64);
  }

  std::size_t gpu_tree_scratch_bytes(bool pair_slots) const {
    auto n = std::size_t{1} << (max_depth_ - 1);
    auto parents = std::max<std::size_t>(1, n / 2);
    auto nodes = (std::size_t{1} << (max_depth_ + 1)) - 1;
    auto hist_tiles = div_up(data_.rows, rows_per_tile_) + n;
    auto hist_tasks = checked_product(hist_tiles,
                                      sparse_pipeline_ ? std::size_t{1} : div_up(data_.cols, features_per_group_));
    auto part_tasks = div_up(data_.rows, 256) + parents;
    bool has_monotone = std::any_of(monotone_.begin(), monotone_.end(), [](auto value) { return value != 0; });
    bool gpu_colsample = learner_.number("colsample_bylevel", 1) < 1.0f ||
                         learner_.number("colsample_bynode", 1) < 1.0f;
    std::size_t extra = 0;
    if (has_monotone) extra += 2 * n * sizeof(Pair);
    if (compact_) extra += sizeof(u32);
    if (sparse_pipeline_) extra += n * sizeof(IntPair);
    if (gpu_colsample) {
      auto draws = max_depth_ + (std::size_t{1} << max_depth_) - 1;
      extra += (data_.cols + max_depth_ + draws * (1 + 2 * div_up(data_.cols, 32))) * sizeof(u32);
    }
    // The compact queues are optional, but their high-water mark is
    // significant on wide matrices. Bound them for every eligible depth.
    if (!sparse_pipeline_ && data_.rows >= 8192 && features_per_group_ >= 4) {
      auto pairs = checked_product(n, data_.cols);
      auto survivors = std::min(pairs * 32, std::max<std::size_t>(65536, n * 64));
      extra += survivors * sizeof(ScreenSurvivor) + pairs * sizeof(ScreenExactPair) +
               (survivors + pairs) * (sizeof(Split) + 2 * sizeof(u32)) +
               2 * pairs + n * 16 + parents * sizeof(FusedHistTask);
    }
    if (async_round_) extra += nodes * sizeof(Node);
    if (has_categories_) {
      auto cat_ptr = data_.categorical.as<std::uint8_t>();
      std::size_t num_cat = std::count_if(cat_ptr, cat_ptr + data_.cols, [](auto t) { return t != 0; });
      extra += (checked_product(n, num_cat) + nodes + (async_round_ ? nodes / 2 : 0)) *
               checked_product(data_.histogram_bins, sizeof(u32));
    }
    // Small dense batches retain the previous speculative memory limit,
    // even if a nearly empty tree could fit in the smaller pair of banks.
    auto hist_slots = pair_slots ? 2 * parents : n + parents;
    if (!sparse_pipeline_ && data_.rows < 4096) hist_slots = 2 * n;
    return checked_product(hist_slots, histogram_words_ * sizeof(u32)) +
        checked_product(n, data_.cols * (sizeof(Split) + std::size_t{1})) +
        checked_product(hist_tasks, sizeof(HistTask)) +
        checked_product(part_tasks, sizeof(PartitionTask) + sizeof(u32)) +
        parents * (sizeof(PartitionSegment) + sizeof(Split) + 5 * sizeof(u32) + sizeof(HistSubtract)) +
        n * (2 * (3 * sizeof(u32) + sizeof(IntPair)) + sizeof(Pair) + sizeof(Split)) +
        nodes * (sizeof(Split) + sizeof(u32)) + (std::size_t{1} << max_depth_) * sizeof(u32) + 528 + extra;
  }

  // Certified screening (scalar_screen.metal.h) changes only which candidates
  // run the unchanged exact scorer. Its enclosures assume zero L1, no
  // max_delta_step clamp and unconstrained weights; kernels also recheck the
  // node bounds, feature constraints and parent gain before screening.
  bool split_screening_eligible() const {
    auto magnitude = [](float value) { return std::bit_cast<u32>(value) & 0x7fffffffu; };
    return learner_.integer("metal_split_screening", 1) != 0 && !magnitude(sp_.reg_alpha) &&
           !magnitude(sp_.max_delta_step) && std::isfinite(sp_.reg_lambda) &&
           std::isfinite(sp_.min_child_weight) &&
           std::none_of(monotone_.begin(), monotone_.end(), [](auto value) { return value != 0; });
  }

  // Screen dense roots with enough bins to amortize the bound. Missing
  // values also add a backward pass and benefit even with few bins.
  bool root_screening_eligible(bool dense_zero_heavy = false) const {
    bool large = data_.rows >= 1024 && data_.histogram_bins >= 128;
    return split_screening_eligible() &&
           learner_.integer("metal_split_screening_root", !data_.quantized_dense || dense_zero_heavy || large) != 0;
  }

  // SIMD-group twins (scalar_screen.metal.h) score one (node, feature) per
  // 32-lane group and are dispatched with 32 threads instead of 256.
  // Low-barrier shallow128 twins score one (node, feature) with 128 threads
  // (880 B TG SRAM, 2 barriers on common path) for bins <= 256 without pair_slots.
  static char const* screened_kernel(u32 mode, bool fast_stats, bool fused_score, bool simd = false,
                                     u32 native_mode = 0, bool shallow128 = false, bool root_cut = false) {
    if (root_cut && mode == 2 && native_mode && fast_stats) {
      if (shallow128 && !simd) {
        constexpr char const* rc_shallow[2][2] = {
          {"evaluate_splits_screened_root_cut_gain_stats_missing_native_shallow128",
           "evaluate_splits_screened_root_cut_gain_stats_score_missing_native_shallow128"},
          {"evaluate_splits_screened_root_cut_gain_stats_native_shallow128",
           "evaluate_splits_screened_root_cut_gain_stats_score_native_shallow128"}};
        return rc_shallow[native_mode == 2 ? 1 : 0][fused_score ? 1 : 0];
      }
      constexpr char const* rc_names[2][2][2] = {
        {{"evaluate_splits_screened_root_cut_gain_stats_missing_native",
          "evaluate_splits_screened_root_cut_gain_stats_score_missing_native"},
         {"evaluate_splits_screened_root_cut_gain_stats_simd_missing_native",
          "evaluate_splits_screened_root_cut_gain_stats_score_simd_missing_native"}},
        {{"evaluate_splits_screened_root_cut_gain_stats_native",
          "evaluate_splits_screened_root_cut_gain_stats_score_native"},
         {"evaluate_splits_screened_root_cut_gain_stats_simd_native",
          "evaluate_splits_screened_root_cut_gain_stats_score_simd_native"}}};
      return rc_names[native_mode == 2 ? 1 : 0][simd ? 1 : 0][fused_score ? 1 : 0];
    }
    constexpr char const* shallow_names[2][2][3] = {
      {{"evaluate_splits_screened_subtracted_gain_stats_missing_native_shallow128",
        "evaluate_splits_screened_terminal_gain_stats_missing_native_shallow128",
        "evaluate_splits_screened_root_gain_stats_missing_native_shallow128"},
       {"evaluate_splits_screened_subtracted_gain_stats_score_missing_native_shallow128",
        "evaluate_splits_screened_terminal_gain_stats_score_missing_native_shallow128",
        "evaluate_splits_screened_root_gain_stats_score_missing_native_shallow128"}},
      {{"evaluate_splits_screened_subtracted_gain_stats_native_shallow128",
        "evaluate_splits_screened_terminal_gain_stats_native_shallow128",
        "evaluate_splits_screened_root_gain_stats_native_shallow128"},
       {"evaluate_splits_screened_subtracted_gain_stats_score_native_shallow128",
        "evaluate_splits_screened_terminal_gain_stats_score_native_shallow128",
        "evaluate_splits_screened_root_gain_stats_score_native_shallow128"}}};
    if (shallow128 && !simd && native_mode && fast_stats)
      return shallow_names[native_mode == 2 ? 1 : 0][fused_score ? 1 : 0][mode];
    constexpr char const* native_names[2][2][2][3] = {
      {{{"evaluate_splits_screened_subtracted_gain_stats_missing_native",
         "evaluate_splits_screened_terminal_gain_stats_missing_native",
         "evaluate_splits_screened_root_gain_stats_missing_native"},
        {"evaluate_splits_screened_subtracted_gain_stats_score_missing_native",
         "evaluate_splits_screened_terminal_gain_stats_score_missing_native",
         "evaluate_splits_screened_root_gain_stats_score_missing_native"}},
       {{"evaluate_splits_screened_subtracted_gain_stats_simd_missing_native",
         "evaluate_splits_screened_terminal_gain_stats_simd_missing_native",
         "evaluate_splits_screened_root_gain_stats_simd_missing_native"},
        {"evaluate_splits_screened_subtracted_gain_stats_score_simd_missing_native",
         "evaluate_splits_screened_terminal_gain_stats_score_simd_missing_native",
         "evaluate_splits_screened_root_gain_stats_score_simd_missing_native"}}},
      {{{"evaluate_splits_screened_subtracted_gain_stats_native",
         "evaluate_splits_screened_terminal_gain_stats_native",
         "evaluate_splits_screened_root_gain_stats_native"},
        {"evaluate_splits_screened_subtracted_gain_stats_score_native",
         "evaluate_splits_screened_terminal_gain_stats_score_native",
         "evaluate_splits_screened_root_gain_stats_score_native"}},
       {{"evaluate_splits_screened_subtracted_gain_stats_simd_native",
         "evaluate_splits_screened_terminal_gain_stats_simd_native",
         "evaluate_splits_screened_root_gain_stats_simd_native"},
        {"evaluate_splits_screened_subtracted_gain_stats_score_simd_native",
         "evaluate_splits_screened_terminal_gain_stats_score_simd_native",
         "evaluate_splits_screened_root_gain_stats_score_simd_native"}}}};
    if (native_mode && fast_stats) return native_names[native_mode == 2 ? 1 : 0][simd ? 1 : 0][fused_score ? 1 : 0][mode];
    constexpr char const* names[2][3][3] = {
      {{"evaluate_splits_screened_subtracted_gain", "evaluate_splits_screened_subtracted_gain_stats",
        "evaluate_splits_screened_subtracted_gain_stats_score"},
       {"evaluate_splits_screened_terminal_gain", "evaluate_splits_screened_terminal_gain_stats",
        "evaluate_splits_screened_terminal_gain_stats_score"},
       {"evaluate_splits_screened_root_gain", "evaluate_splits_screened_root_gain_stats",
        "evaluate_splits_screened_root_gain_stats_score"}},
      {{"evaluate_splits_screened_subtracted_gain_simd", "evaluate_splits_screened_subtracted_gain_stats_simd",
        "evaluate_splits_screened_subtracted_gain_stats_score_simd"},
       {"evaluate_splits_screened_terminal_gain_simd", "evaluate_splits_screened_terminal_gain_stats_simd",
        "evaluate_splits_screened_terminal_gain_stats_score_simd"},
       {"evaluate_splits_screened_root_gain_simd", "evaluate_splits_screened_root_gain_stats_simd",
        "evaluate_splits_screened_root_gain_stats_score_simd"}}};
    return names[simd][mode][fused_score ? 2 : fast_stats ? 1 : 0];
  }
  // Few pairs leave most of the GPU idle, where the 256-thread form's shorter
  // per-pair screening latency wins; many pairs favor the SIMD-group form's
  // concurrency. On an M4 Max the two cross between 256 and 512 pairs.
  bool simd_tier_for(std::size_t pairs) const { return split_simd_tier_ && pairs >= split_simd_pairs_; }
  std::size_t capacity_nodes() const { return std::size_t{1} << (max_depth_ - 1); }

  // Counters are zeroed before encoding and read after the command completes.
  Buffer screening_statistics() {
    auto buffer = workspace_.get(6 * sizeof(u32));
    buffer.zero();
    return buffer;
  }
  void record_screening(Buffer const& counters) {
    auto values = counters.as<u32>();
    auto& stats = learner_.split_screening;
    stats.candidates += values[0]; stats.certified += values[1];
    stats.uncertain += values[2]; stats.exact += values[3];
    stats.groups += values[4]; stats.exact_groups += values[5];
  }

  Tree grow_on_gpu(Command* gpu_lane) {
    auto requested_split_threads = learner_.integer("metal_split_threads", 256);
    require(requested_split_threads == 32 || requested_split_threads == 256,
            "metal_split_threads must be 32 or 256.");
    bool histogram_present = histogram_missing_ && learner_.integer("metal_histogram_present", 0) != 0;
    bool control_fusion = learner_.integer("metal_tree_control_fusion", 1) != 0;
    // Parallel control kernels: SIMD-group node selection, a threadgroup scan
    // for expansion (fused control only), and threadgroup partition planning.
    // The single-pass partition replaces flags/scan/scatter with one two-ended
    // scatter plus the existing O(1)-per-parent offset kernel.
    bool parallel_select = learner_.integer("metal_parallel_select", 1) != 0;
    // Applied parent statistics feed only the host replay and asynchronous
    // node emission (dispatched after them); compute them once
    // per tree over expanded nodes instead of on every level's critical path.
    // The extra pass pays off from two per-level selections (a dense root
    // keeps its own select_dense_root_split statistics).
    auto selections = max_depth_ - static_cast<u32>(data_.quantized_dense);
    bool deferred_statistics = parallel_select &&
        learner_.integer("metal_deferred_parent_statistics", selections >= 2) != 0;
    bool parallel_control = control_fusion && learner_.integer("metal_parallel_tree_control", 1) != 0;
    bool parallel_plan = learner_.integer("metal_parallel_partition_plan", 1) != 0;
    bool single_pass = learner_.integer("metal_partition_single_pass", 1) != 0;
    // Bins are quantize(data, cuts) of the matrix's own float data, which a
    // QuantileDMatrix decodes back to the same bins. Recoded partition inputs
    // (changed feature types) keep the float comparison.
    bool bin_predicate = !data_.is_sparse() && single_pass && parallel_plan &&
                         partition_input_.native() == data_.data.native() &&
                         learner_.integer("metal_partition_bin_predicate", 1) != 0;
    std::size_t const fusion_min_rows = (data_.quantized_dense && !sparse_pipeline_) ? 3072u : 8192u;
    bool inline_partitions = bin_predicate && parallel_control && data_.cuts_sorted && data_.rows >= fusion_min_rows &&
                             learner_.integer("metal_partition_inline", 1) != 0;
    bool inline_csr_partitions = sparse_pipeline_ && single_pass && parallel_control &&
                                 data_.rows >= fusion_min_rows &&
                                 learner_.integer("metal_zero_b64_screen", 0) == 0 &&
                                 learner_.integer("metal_partition_inline", 1) != 0;
    auto controller_plans = [&](u32 depth) {
      return depth + 1 < max_depth_ && (1u << depth) <= kTreeDriverSlots &&
             ((inline_partitions && (parallel_control || (1u << depth) <= kTreeSelectSlots)) ||
              (inline_csr_partitions && parallel_control));
    };
    bool fused_subtraction = parallel_splits_ && learner_.integer("metal_fused_subtraction", 1) != 0;
    bool histogram_compact_scratch = !sparse_pipeline_ && !histogram_present && features_per_group_ <= 2 &&
        learner_.integer("metal_histogram_compact_scratch", !data_.quantized_dense) != 0;
    bool histogram_clear_built = fused_subtraction && learner_.integer("metal_histogram_clear_built", 1) != 0;
    std::string selected_histogram_kernel(histogram_kernel());
    if (histogram_compact_scratch)
      selected_histogram_kernel = histogram_missing_ ?
          (features_per_group_ == 1 ? "histogram_missing_compact" : "histogram_grouped_missing_compact") :
          (features_per_group_ == 1 ? "histogram_compact" : "histogram_grouped_compact");
    std::string present_histogram_kernel =
        features_per_group_ > 1 ? "histogram_grouped_present" : "histogram_present";
    // Histogram dataflow variants keep each row's exact integer contribution.
    // They need dense input or private missing sums; metal_histogram_missing=0
    // with missing values therefore keeps the original kernels.
    // With sparse root lists, the later levels read only a few rows per
    // node. Keep each four-feature word contiguous across those gathers.
    auto packed_request = learner_.integer("metal_histogram_packed_bins",
                                           precomputed_root_ && data_.first_bin_share() >= 0.5 && features_per_group_ == 4 ? 4 : 16);
    require(packed_request == 0 || packed_request == 4 || packed_request == 16,
            "metal_histogram_packed_bins must be 0, 4 or 16.");
    bool tiled_histograms = !sparse_pipeline_ && (data_.quantized_dense || histogram_missing_);
    // A packed word holds four features, so a group must not straddle words.
    // Code 255 marks missing values, which therefore need at most 255 bins;
    // with 256 bins a missing-flag plane after the words marks them instead.
    // Narrow matrices interleave only the word groups they have.
    bool packed_mask = data_.packed_bins_masked() &&
                       learner_.integer("metal_histogram_packed_mask", 1) != 0;
    Buffer packed_bins;
    auto packed_chunk = std::max<u32>(1, std::min<u32>(packed_request / 4, div_up(data_.cols, 4)));
    if (tiled_histograms && packed_request && (4 % features_per_group_ == 0 || features_per_group_ == 8) &&
        data_.histogram_bins <= (data_.quantized_dense || packed_mask ? 256u : 255u))
      packed_bins = data_.packed_bins(packed_chunk);
    packed_mask = packed_mask && packed_bins;
    // Group-major records keep one feature column hot across a level's nodes;
    // tile-major records let the groups sharing a 16-byte packed chunk, row
    // IDs and gradients run back to back.
    auto histogram_schedule = learner_.integer("metal_histogram_schedule",
                                              packed_bins && packed_request == 16 ? 2 : 1);
    require(histogram_schedule <= 2, "metal_histogram_schedule must be 0, 1 or 2.");
    if (!tiled_histograms) histogram_schedule = 0;
    bool single_owner = tiled_histograms && learner_.integer("metal_histogram_single_owner", 1) != 0;
    // Unweighted squared error quantizes every row's Hessian to one constant.
    // A per-tree GPU check verifies that before count-based Hessians are used,
    // so caller-supplied gradients reaching this path keep the 16-byte sums.
    // The check runs during quantization. Keep the count-based kernels
    // for trees with at least four feature groups times levels by default.
    auto unit_work = div_up(data_.cols, features_per_group_) * max_depth_;
    bool unit_hessian = tiled_histograms && !compact_ && data_.rows && learner_.objective() == 0 &&
                        data_.get_info("weight").empty() &&
                        learner_.integer("metal_histogram_unit_hessian", unit_work >= 4) != 0;
    bool cert_i32 = tiled_histograms && learner_.integer("metal_histogram_i32", 1) != 0;
    bool tiled = packed_bins || histogram_schedule || single_owner || unit_hessian || features_per_group_ > 4;
    HistParams histogram_params_value = hp_;
    u32 plan_flags = 0;
    bool first_bin = false;
    bool skip_first_bin = false;
    if (tiled) {
      std::string width = features_per_group_ == 1 ? "_w1" : (features_per_group_ <= 4 ? "_w4" : "_w8");
      std::string scratch = histogram_compact_scratch ? (features_per_group_ == 1 ? "_c1" : "_c2") : width;
      std::string source = packed_bins ? (packed_mask ? "_packed_mask" : "_packed") : "";
      if (unit_hessian) source += "_unit";
      selected_histogram_kernel = std::string(data_.quantized_dense ? "histogram_tiled_dense" :
                                              "histogram_tiled_missing") + scratch + source;
      present_histogram_kernel = std::string("histogram_tiled_present") + width + source;
      // Private bin-0 sums pay off once bin 0 holds about an eighth of the
      // values (MNIST pixels: four fifths); continuous features hold 1/bins.
      first_bin = learner_.integer("metal_histogram_first_bin", data_.first_bin_share() >= 0.125) != 0;
      if (first_bin) { selected_histogram_kernel += "_z"; present_histogram_kernel += "_z"; }
      // Metal shader instrumentation can increase the 24 KiB allocation
      // beyond the device limit. The smaller variant processes two slices.
      if (data_.quantized_dense && unit_hessian && features_per_group_ > 4 &&
          !Runtime::get().fits_threadgroup_memory(selected_histogram_kernel))
        selected_histogram_kernel = "histogram_tiled_dense_w8" + source + "_small" + (first_bin ? "_z" : "");
      skip_first_bin = !has_categories_ && first_bin && data_.quantized_dense && packed_bins && histogram_schedule &&
                       features_per_group_ == 4 && !unit_hessian &&
                       learner_.integer("metal_histogram_skip_first_bin",
                                        data_.cols >= 512 && data_.first_bin_share() >= 0.5) != 0;
      if (skip_first_bin) selected_histogram_kernel = "histogram_tiled_dense_w4_packed_skip_z";
      else if (selected_histogram_kernel == "histogram_tiled_dense_w4_packed" && cert_i32 &&
               !unit_hessian && learner_.objective() != 0 && data_.histogram_bins == 256 &&
               learner_.integer("metal_histogram_i32hi", 0) != 0)
        selected_histogram_kernel = "histogram_tiled_dense_w4_packed_i32hi";
      histogram_params_value.tasks = (histogram_schedule ? u32(kHistogramTileRecords) : 0u) |
          (histogram_schedule == 2 ? u32(kHistogramTileMajor) : 0u) |
          (cert_i32 ? u32(kHistogramCertI32) : 0u) |
          (cert_i32 && learner_.integer("metal_histogram_i32hi", 0) != 0 ? u32(kHistogramI32Hi) : 0u) |
          (packed_bins ? packed_chunk << kHistogramPackedShift : 0u);
      plan_flags = (histogram_schedule ? u32(kHistogramPlanTiles) : 0u) |
                   (single_owner ? u32(kHistogramPlanSingleOwner) : 0u);
    }
    auto const& histogram_bins = packed_bins ? packed_bins : data_.bins;
    auto histogram_threads = learner_.integer("metal_histogram_threads",
        skip_first_bin ? 192 : (features_per_group_ == 8 && unit_hessian && data_.histogram_bins > 128 ? 384 : 256));
    require(histogram_threads >= 32 && histogram_threads <= 512 && histogram_threads % 32 == 0,
            "metal_histogram_threads must be a multiple of 32 in [32, 512].");
    bool dense_skip_empty_bins = fused_subtraction && data_.quantized_dense &&
                                 learner_.integer("metal_skip_empty_bins", 1) != 0;
    bool fused_skip_empty_bins = split_skip_empty_bins_ || dense_skip_empty_bins;
    bool fast_weight = fused_subtraction && learner_.integer("metal_fast_weight", 0) != 0;
    bool fast_gain = fused_subtraction && learner_.integer("metal_fast_gain", 1) != 0;
    bool parallel_split_groups = requested_split_threads == 256 && fast_gain && !fast_weight;
    bool fast_stats = fast_gain && !fast_weight && learner_.integer("metal_fast_stats", 1) != 0;
    constexpr char const* fused_split_kernels[2][2][2] = {
      {{"evaluate_splits_simd_subtracted", "evaluate_splits_simd_subtracted_gain"},
       {"evaluate_splits_simd_subtracted_fast", "evaluate_splits_simd_subtracted_fast_gain"}},
      {{"evaluate_splits_simd_sparse_subtracted", "evaluate_splits_simd_sparse_subtracted_gain"},
       {"evaluate_splits_simd_sparse_subtracted_fast", "evaluate_splits_simd_sparse_subtracted_fast_gain"}}
    };
    char const* fused_split_kernel = fused_split_kernels[fused_skip_empty_bins][fast_weight][fast_gain];
    if (parallel_split_groups)
      fused_split_kernel = fused_skip_empty_bins ? "evaluate_splits_parallel_sparse_subtracted_gain" :
                                                  "evaluate_splits_parallel_subtracted_gain";
    if (fast_stats)
      fused_split_kernel = parallel_split_groups ?
          (fused_skip_empty_bins ? "evaluate_splits_parallel_sparse_subtracted_gain_stats" : "evaluate_splits_parallel_subtracted_gain_stats") :
          (fused_skip_empty_bins ? "evaluate_splits_simd_sparse_subtracted_gain_stats" : "evaluate_splits_simd_subtracted_gain_stats");
    bool compact_splits = fast_gain && !fast_weight && fused_skip_empty_bins &&
                          learner_.integer("metal_compact_splits", !data_.quantized_dense || max_depth_ >= 8) != 0;
    if (compact_splits) {
      parallel_split_groups = true;
      fused_split_kernel = fast_stats ? "evaluate_splits_compact_subtracted_gain_stats" :
                                       "evaluate_splits_compact_subtracted_gain";
    }
    bool parallel_root = fast_gain && !fast_weight && learner_.integer("metal_parallel_root", 1) != 0;
    bool fused_score = compact_splits && fast_stats && learner_.integer("metal_fused_score", 1) != 0;
    if (fused_score) fused_split_kernel = "evaluate_splits_compact_subtracted_gain_stats_score";
    char const* parallel_root_kernel = fused_score ? "evaluate_splits_parallel_root_gain_stats_score" :
        fast_stats ? "evaluate_splits_parallel_root_gain_stats" : "evaluate_splits_parallel_root_gain";
    // A terminal evaluated level only creates leaf children. Its derived
    // histograms have no consumers after split evaluation; earlier levels
    // still materialize complete histograms for the next subtraction.
    bool terminal_histogram_elision = fused_subtraction && parallel_split_groups &&
        learner_.integer("metal_terminal_histogram_elision", 1) != 0;
    char const* terminal_split_kernel = fused_split_kernel;
    if (terminal_histogram_elision) {
      if (compact_splits)
        terminal_split_kernel = fused_score ? "evaluate_splits_compact_terminal_gain_stats_score" :
            fast_stats ? "evaluate_splits_compact_terminal_gain_stats" : "evaluate_splits_compact_terminal_gain";
      else if (fast_stats)
        terminal_split_kernel = fused_skip_empty_bins ? "evaluate_splits_parallel_sparse_terminal_gain_stats" :
                                                       "evaluate_splits_parallel_terminal_gain_stats";
      else
        terminal_split_kernel = fused_skip_empty_bins ? "evaluate_splits_parallel_sparse_terminal_gain" :
                                                       "evaluate_splits_parallel_terminal_gain";
    }
    // Screened twins reproduce the skip-empty sparse/compact kernels' per-feature
    // records and the parallel root's; other splitters remain unscreened.
    bool split_screening = split_screening_eligible() && fused_subtraction && parallel_split_groups &&
                           fused_skip_empty_bins;
    bool root_screening = root_screening_eligible(skip_first_bin && data_.cols >= split_simd_pairs_) && parallel_root;
    // Screened levels pick their kernel per depth (screened_kernel). A level
    // uses the SIMD-group twins once it can hold enough (node, feature)
    // pairs; the level's node capacity bounds its actual frontier.
    auto level_simd = [&](u32 depth) {
      return simd_tier_for(checked_product(std::min<std::size_t>(std::size_t{1} << depth, capacity_nodes()),
                                           data_.cols));
    };
    bool any_simd_level = false;
    // A node-wide cutoff shares certified lower bounds between the feature
    // groups of one node through a per-level 32-bit atomic maximum.
    bool node_cutoff = split_screening && learner_.integer("metal_split_node_cutoff", 1) != 0;
    bool batched_sync = async_round_ && !async_round_->emit_nodes;
    bool batch_in_flight = async_round_ && async_round_->batch_index > 0;
    // Counters are read after the command completes, so committed asynchronous
    // rounds do not collect them. Synchronous multi-tree batches read them back.
    bool screening_stats = (split_screening || root_screening) && (!async_round_ || batched_sync) &&
                           learner_.integer("metal_split_screening_stats", 0) != 0;
    // Fast native FP32 bounds (mode 2 = dense forward-only, mode 1 = missing forward+backward).
    u32 native_bounds = (fast_stats && !screening_stats && learner_.integer("metal_split_native_bounds", 1) != 0) ?
        (data_.quantized_dense ? 2u : 1u) : 0u;
    u32 shallow128_mode = learner_.integer("metal_split_shallow128", 0);
    auto use_shallow128 = [&](u32 depth, bool simd, bool terminal_pair) {
      if (!shallow128_mode || simd || !native_bounds || !fast_stats ||
          data_.histogram_bins > 256 || terminal_pair) return false;
      if (shallow128_mode == 5u) {
        auto pairs = checked_product(std::min<std::size_t>(std::size_t{1} << depth, capacity_nodes()), data_.cols);
        return pairs >= 256u;
      }
      return shallow128_mode >= 4u || depth < shallow128_mode;
    };
    bool root_shallow128 = root_screening && use_shallow128(0, level_simd(0), false);
    bool root_cut = root_screening && node_cutoff && native_bounds && fast_stats && !screening_stats &&
                    learner_.integer("metal_split_root_cut",
                                     (root_shallow128 && data_.cols >= 16) ||
                                     (data_.cols >= 64 && (!data_.quantized_dense || learner_.groups > 1 || data_.cols >= 256))) != 0;
    if (root_screening)
      parallel_root_kernel = screened_kernel(2, fast_stats, fused_score, level_simd(0), native_bounds, root_shallow128, root_cut);
    // Children read their exact weight and cover from the parent's selected
    // split, written by the GPU apply step, instead of dividing again.
    bool inherit_parent = split_screening && learner_.integer("metal_split_inherit_parent", 1) != 0;
    bool has_monotone = std::any_of(monotone_.begin(), monotone_.end(), [](auto value) { return value != 0; });
    float bylevel_frac = learner_.number("colsample_bylevel", 1);
    float bynode_frac = learner_.number("colsample_bynode", 1);
    bool gpu_bylevel = bylevel_frac < 1.0f;
    bool gpu_bynode = bynode_frac < 1.0f;
    bool gpu_colsample = gpu_bylevel || gpu_bynode;
    bool fuse_plan_fill = control_fusion && single_pass && fused_subtraction && histogram_clear_built &&
                          data_.rows >= fusion_min_rows;
    bool fused_eligible_data = data_.quantized_dense ||
                               (packed_mask && unit_hessian && !histogram_present && !first_bin);
    bool wide_fusion = data_.cols >= 128 && data_.rows >= 16384 && data_.quantized_dense;
    bool deep_fusion = data_.rows >= 32768 &&
        (data_.quantized_dense ? max_depth_ >= 10 && data_.rows <= 262144
                               : max_depth_ >= 11 && data_.rows <= 131072);
    // Concurrent 4+4-warp 8 KiB unit-Hessian direct-fused hist+eval
    // (0=off, 1=all dense unit-H, 2=narrow cols<128 only).
    u32 direct_fused_w4_unit_req = learner_.integer("metal_direct_fused_w4_unit", 1);
    bool direct_fused_w4_unit = direct_fused_w4_unit_req != 0u &&
                                (direct_fused_w4_unit_req == 1u || !wide_fusion) &&
                                data_.quantized_dense && unit_hessian && !skip_first_bin &&
                                data_.histogram_bins <= 256;
    bool direct_fused_w8 = !direct_fused_w4_unit && data_.quantized_dense && unit_hessian && !skip_first_bin &&
                           (packed_chunk & 1u) == 0u && data_.histogram_bins <= 256;
    bool direct_fused_w4_mask = !data_.quantized_dense && packed_mask && unit_hessian &&
                                !histogram_present && !first_bin && data_.histogram_bins <= 256;
    bool direct_fused_w4_gen = data_.quantized_dense && !unit_hessian && !skip_first_bin &&
                               data_.histogram_bins <= 256;
    bool direct_fused_data = direct_fused_w4_unit || direct_fused_w8 || direct_fused_w4_mask || direct_fused_w4_gen;
    // Direct single-pass fused hist+eval with Certified FP32-Delta + concurrent
    // 4+4-warp 8 KiB w4_packed_unit / w4_packed_mask_unit wins on:
    //  - non-unit-Hessian (16B histograms: binary, multi, subsample)
    //  - wide (cols>=128) & deep (max_depth>=10) dense unit-H paired with u64
    //  - missing-value packed-mask unit-H terminal levels
    //  - large (rows>=131072, max_depth>=8) dense unit-H terminal levels (capped at 16k rows).
    bool large_term_w4_unit = direct_fused_w4_unit && max_depth_ >= 8 && data_.rows >= 131072u;
    int default_direct_fused = (!unit_hessian || wide_fusion || deep_fusion ||
                                direct_fused_w4_mask || large_term_w4_unit) ? 1 : 0;
    bool direct_fused_eligible = learner_.integer("metal_direct_fused", default_direct_fused) != 0 &&
                                 !has_categories_ && control_fusion && parallel_control &&
                                 parallel_select && direct_fused_data && tiled && packed_bins &&
                                 histogram_schedule > 0 && single_owner && fuse_plan_fill &&
                                 split_screening && native_bounds && fast_stats &&
                                 !screening_stats && !has_monotone;
    int default_fused_terminal = ((!unit_hessian || direct_fused_w4_mask || large_term_w4_unit) &&
                                  data_.rows >= 8192 && max_depth_ >= 4) ? 1 : 0;
    bool terminal_fusion = direct_fused_eligible && data_.rows >= 8192 && max_depth_ >= 4 &&
                           learner_.integer("metal_fused_terminal", default_fused_terminal) != 0;
    bool fused_hist_eval = !has_categories_ && control_fusion && parallel_select &&
                           (direct_fused_eligible ||
                            (fused_eligible_data && tiled && packed_bins &&
                             (features_per_group_ == 4 || features_per_group_ == 8) &&
                             histogram_schedule > 0 && single_owner && fuse_plan_fill &&
                             split_screening && native_bounds && fast_stats &&
                             !screening_stats && !has_monotone)) &&
                           learner_.integer("metal_fused_hist_eval", wide_fusion || deep_fusion || terminal_fusion) != 0;
    bool direct_fused_active = fused_hist_eval && direct_fused_eligible;
    // The fused evaluator requires a partitioned sibling pair.
    u32 default_fused_min = wide_fusion ? (learner_.groups == 1 && unit_hessian ? 6u : 1u) :
                            deep_fusion ? ((direct_fused_w4_unit && data_.quantized_dense) ? 6u :
                                           (data_.quantized_dense ? 8u : 9u)) :
                            (max_depth_ - 1u);
    u32 fused_min_depth = fused_hist_eval ?
        std::max(1u, learner_.integer("metal_fused_min_depth", default_fused_min)) : 0u;
    bool implicit_totals = sparse_pipeline_ && split_screening && root_screening &&
                           !compact_ && learner_.integer("metal_csr_implicit_total", 1) != 0;
    bool csr_masked = sparse_pipeline_ && implicit_totals && fuse_plan_fill && split_screening &&
                      fused_subtraction && fast_stats && fused_score && native_bounds &&
                      !has_categories_ && !vector_ && targets_ == 1 && !precomputed_root_ &&
                      hp_.bins <= 256 && data_.cols >= 128 && level_simd(1) &&
                      std::string_view(csr_histogram_kernel()) == "histogram_csr_rows" &&
                      csr_masked_cache_ != nullptr &&
                      learner_.integer("metal_csr_masked", 1) != 0;
    // The last screened level builds one histogram per sibling pair.
    // The fused evaluator may reuse the parent for an exact rescan. Keep
    // a precomputed root read-only when parallel trees can share it.
    bool fused_terminal = fused_hist_eval && fused_min_depth < max_depth_;
    bool pair_slots = terminal_histogram_elision && fuse_plan_fill && split_screening &&
        (fused_terminal ? (max_depth_ > 2 || !precomputed_root_) :
                          ((tiled || implicit_totals) && level_simd(max_depth_ - 1)));
    auto scratch_bytes = gpu_tree_scratch_bytes(pair_slots);
    if (scratch_bytes > gpu_tree_budget()) return grow_on_host();
    // Only GPU-driven trees can defer dispatches for concurrent replay.
    // Keep the real gradient command for both host fallbacks above because
    // the host reads the root split as soon as that command completes.
    if (gpu_lane) root_command_ = gpu_lane;
    if (!gpu_row_init_ && !compact_) initialize_rows();
    // Select this only after the real GPU-tree eligibility check. Borrowed
    // commands retain their already encoded prediction/gradient boundaries.
    coalesce_ = learner_.integer("metal_coalesce_encoders",
                                data_.quantized_dense && max_depth_ <= 6) != 0;
    if (skip_first_bin) rows_per_tile_ = learner_.integer("metal_histogram_rows", 8192);
    // Reused scratch is written by GPU commands between levels. Never reset
    // the workspace or memcpy over buffers referenced by an unsubmitted level.
    auto capacity = u32{1} << (max_depth_ - 1);
    auto parent_capacity = std::max(1u, capacity / 2);
    auto node_capacity = (u32{1} << (max_depth_ + 1)) - 1;
    auto get = [&](std::size_t count, std::size_t width) { return workspace_.get(checked_product(count, width)); };
    struct Bank { Buffer ids, sums, counts, offsets, histogram, bounds, bin_mask; };
    std::array<u32, 2> bank_slots{
        pair_slots || 0u == (max_depth_ & 1u) ? parent_capacity : capacity,
        pair_slots || 1u == (max_depth_ & 1u) ? parent_capacity : capacity};
    bool csr_cache_needs_zero = false;
    if (csr_masked) {
      auto& cache = *csr_masked_cache_;
      if (cache.cols != data_.cols || cache.bins != data_.histogram_bins ||
          cache.slots != bank_slots || !cache.histogram[0] || !cache.histogram[1]) {
        cache.cols = data_.cols;
        cache.bins = data_.histogram_bins;
        cache.slots = bank_slots;
        for (u32 i = 0; i < 2; ++i) {
          cache.histogram[i] = Buffer::for_overwrite(checked_product(bank_slots[i], histogram_words_ * sizeof(u32)));
          cache.bin_mask[i] = Buffer::for_overwrite(checked_product(checked_product(bank_slots[i], data_.cols), 8 * sizeof(u32)));
        }
        csr_cache_needs_zero = true;
      }
    }
    auto bank = [&](u32 index) {
      // Only the final level's bank can hold the maximum frontier. Its
      // opposite bank never has to store more than half that many nodes.
      auto slots = bank_slots[index];
      return Bank{get(capacity, sizeof(u32)), get(capacity, sizeof(IntPair)),
                  get(capacity, sizeof(u32)), get(capacity, sizeof(u32)),
                  csr_masked ? csr_masked_cache_->histogram[index] : get(slots, histogram_words_ * sizeof(u32)),
                  has_monotone ? get(capacity, sizeof(Pair)) : Buffer{},
                  csr_masked ? csr_masked_cache_->bin_mask[index] : Buffer{}};
    };
    std::array<Bank, 2> banks{bank(0), bank(1)};
    // Asynchronous and batched rounds retain their readback buffers until host replay.
    Buffer state, history, flags;
    if (async_round_) {
      state = learner_.round_output(sizeof(TreeDriverState));
      history = learner_.round_output(checked_product(node_capacity, sizeof(Split)));
      flags = learner_.round_output(checked_product(node_capacity, sizeof(u32)));
    } else {
      state = get(1, sizeof(TreeDriverState));
      history = get(node_capacity, sizeof(Split)); flags = get(node_capacity, sizeof(u32));
    }
    auto selected_splits = get(parent_capacity, sizeof(Split));
    auto selected_counts = get(parent_capacity, sizeof(u32)), selected_offsets = get(parent_capacity, sizeof(u32));
    auto selected_children = get(parent_capacity, 2 * sizeof(i32)), parent_indices = get(parent_capacity, sizeof(u32));
    auto partition_capacity = div_up(data_.rows, 256) + parent_capacity;
    auto histogram_tile_capacity = div_up(data_.rows, rows_per_tile_) + capacity;
    auto histogram_capacity = checked_product(histogram_tile_capacity,
                                              sparse_pipeline_ ? std::size_t{1} : div_up(data_.cols, features_per_group_));
    require(histogram_capacity <= UINT32_MAX && partition_capacity <= UINT32_MAX,
            "GPU tree task count exceeds the indirect dispatch index range.");
    auto partition_tasks = get(partition_capacity, sizeof(PartitionTask));
    auto segments = get(parent_capacity, sizeof(PartitionSegment)), block_counts = get(partition_capacity, sizeof(u32));
    auto histogram_tasks = get(histogram_capacity, sizeof(HistTask));
    auto subtraction = get(parent_capacity, sizeof(HistSubtract));
    auto candidates = get(checked_product(capacity, data_.cols), sizeof(Split)), best = get(capacity, sizeof(Split));
    bool emit_bin_cut = data_.cuts_sorted && data_.histogram_bins <= 65534 &&
                        learner_.integer("metal_split_bin_cut", 1) != 0;
    bool use_compact_gains = split_screening && fused_subtraction && parallel_select &&
                             deferred_statistics && !has_monotone &&
                             (!has_categories_ || (!gpu_colsample && parallel_control)) &&
                             learner_.integer("metal_compact_cand_gains", 1) != 0;
    auto cand_gains = use_compact_gains ? get(checked_product(capacity, data_.cols), sizeof(float)) : Buffer{};
    bool use_control_block = parallel_control;
    Buffer ctrl_block;
    Buffer split_params, histogram_params, partition_params, parent_count, zero_bytes, cat_evaluate_args;
    Buffer hist_16b_grid, hist_u64_grid, fill_16b_grid, fill_u64_grid;
    Buffer split_16b_grid, split_u64_grid, split_u64_from_u16_grid;
    std::array<Buffer, 9> args;
    if (use_control_block) {
      ctrl_block = get(1, sizeof(TreeDriverControlBlock));
      split_params = ctrl_block.subrange(offsetof(TreeDriverControlBlock, split), sizeof(SplitParams));
      histogram_params = ctrl_block.subrange(offsetof(TreeDriverControlBlock, histogram), sizeof(HistogramPlanParams));
      partition_params = ctrl_block.subrange(offsetof(TreeDriverControlBlock, partition), sizeof(PartitionParams));
      parent_count = ctrl_block.subrange(offsetof(TreeDriverControlBlock, parent_count), sizeof(u32));
      zero_bytes = ctrl_block.subrange(offsetof(TreeDriverControlBlock, zero_bytes), sizeof(u64));
      args[0] = ctrl_block.subrange(offsetof(TreeDriverControlBlock, plan_histogram_args), sizeof(TreeDriverDispatch));
      args[1] = ctrl_block.subrange(offsetof(TreeDriverControlBlock, histogram_args), sizeof(TreeDriverDispatch));
      args[2] = ctrl_block.subrange(offsetof(TreeDriverControlBlock, plan_partition_args), sizeof(TreeDriverDispatch));
      args[3] = ctrl_block.subrange(offsetof(TreeDriverControlBlock, partition_args), sizeof(TreeDriverDispatch));
      args[4] = ctrl_block.subrange(offsetof(TreeDriverControlBlock, partition_scan_args), sizeof(TreeDriverDispatch));
      args[5] = ctrl_block.subrange(offsetof(TreeDriverControlBlock, evaluate_args), sizeof(TreeDriverDispatch));
      args[6] = ctrl_block.subrange(offsetof(TreeDriverControlBlock, select_args), sizeof(TreeDriverDispatch));
      args[7] = ctrl_block.subrange(offsetof(TreeDriverControlBlock, subtract_args), sizeof(TreeDriverDispatch));
      args[8] = ctrl_block.subrange(offsetof(TreeDriverControlBlock, zero_args), sizeof(TreeDriverDispatch));
      cat_evaluate_args = ctrl_block.subrange(offsetof(TreeDriverControlBlock, cat_evaluate_args), sizeof(TreeDriverDispatch));
      hist_16b_grid = ctrl_block.subrange(offsetof(TreeDriverControlBlock, hist_16b_grid), sizeof(TreeDriverDispatch));
      hist_u64_grid = ctrl_block.subrange(offsetof(TreeDriverControlBlock, hist_u64_grid), sizeof(TreeDriverDispatch));
      fill_16b_grid = ctrl_block.subrange(offsetof(TreeDriverControlBlock, fill_16b_grid), sizeof(TreeDriverDispatch));
      fill_u64_grid = ctrl_block.subrange(offsetof(TreeDriverControlBlock, fill_u64_grid), sizeof(TreeDriverDispatch));
      split_16b_grid = ctrl_block.subrange(offsetof(TreeDriverControlBlock, split_16b_grid), sizeof(TreeDriverDispatch));
      split_u64_grid = ctrl_block.subrange(offsetof(TreeDriverControlBlock, split_u64_grid), sizeof(TreeDriverDispatch));
      split_u64_from_u16_grid = ctrl_block.subrange(offsetof(TreeDriverControlBlock, split_u64_from_u16_grid), sizeof(TreeDriverDispatch));
    } else {
      split_params = get(1, sizeof(SplitParams));
      histogram_params = get(1, sizeof(HistogramPlanParams));
      partition_params = get(1, sizeof(PartitionParams));
      parent_count = get(1, sizeof(u32));
      zero_bytes = get(1, sizeof(u64));
      for (auto& argument : args) argument = get(1, sizeof(TreeDriverDispatch));
    }
    auto& [plan_hist_args, hist_args, plan_part_args, part_args, scan_args,
           evaluate_args, select_args, subtract_args, zero_args] = args;
    bool shared_inputs = learner_.has_inflight_rounds() || batch_in_flight;
    Buffer allowed, allowed_num, sample_seeds, sample_masks, tree_ranks, rng_cursors;
    Buffer cat_features_buf, cand_categories, history_categories, cat_candidates;
    u32 num_cat_cols = 0;
    bool has_cat_onehot = false, has_cat_part = false;
    TreeSampleParams sample{};
    if (gpu_colsample) {
      sample.cols = data_.cols;
      sample.bylevel = gpu_bylevel;
      sample.bynode = gpu_bynode;
      sample.tree_features = static_cast<u32>(tree_features_.size());
      auto kept = [](u32 n, float fraction) {
        return std::max(1u, static_cast<u32>(n * fraction));
      };
      sample.level_features = kept(sample.tree_features, bylevel_frac);
      sample.node_features = kept(sample.level_features, bynode_frac);
      sample.draws = (gpu_bylevel ? max_depth_ : 0u) + (gpu_bynode ? ((1u << max_depth_) - 1u) : 0u);
      auto peek_rng = rng_;
      std::vector<u32> host_seeds(sample.draws);
      for (auto& seed : host_seeds) seed = peek_rng();
      sample_seeds = upload(host_seeds);
      std::vector<u32> ranks(data_.cols, UINT32_MAX);
      for (u32 i = 0; i < sample.tree_features; ++i) ranks[tree_features_[i]] = i;
      tree_ranks = upload(ranks);
      sample_masks = get(sample.draws * (sample.bylevel + sample.bynode) * div_up(sample.tree_features, 32),
                         sizeof(u32));
      rng_cursors = get(max_depth_, sizeof(u32));
      allowed = get(checked_product(capacity, data_.cols), sizeof(std::uint8_t));
    } else {
      std::vector<std::uint8_t> mask(checked_product(capacity, data_.cols), 0);
      for (u32 n = 0; n < capacity; ++n)
        for (auto feature : tree_features_) mask[std::size_t(n) * data_.cols + feature] = 1;
      allowed = workspace_.copy_input(mask, constant_inputs_, shared_inputs);
      if (has_categories_) {
        auto const* cat = data_.categorical.as<std::uint8_t>();
        auto const* ccounts = data_.cut_counts.as<u32>();
        std::vector<u32> cat_cols;
        for (u32 f = 0; f < data_.cols; ++f) if (cat[f]) {
          cat_cols.push_back(f);
          if (ccounts[f] < sp_.max_cat_to_onehot) has_cat_onehot = true;
          else has_cat_part = true;
        }
        num_cat_cols = static_cast<u32>(cat_cols.size());
        cat_features_buf = workspace_.copy_input(cat_cols, constant_inputs_, shared_inputs);
        for (u32 n = 0; n < capacity; ++n)
          for (auto f : cat_cols) mask[std::size_t(n) * data_.cols + f] = 0;
        allowed_num = workspace_.copy_input(mask, constant_inputs_, shared_inputs);
        auto cand_cat_words = checked_product(checked_product(capacity, num_cat_cols), data_.histogram_bins);
        auto hist_cat_words = checked_product(node_capacity, data_.histogram_bins);
        cand_categories = get(cand_cat_words, sizeof(u32));
        cat_candidates = get(checked_product(capacity, num_cat_cols), sizeof(Split));
        history_categories = async_round_ ? learner_.round_output(hist_cat_words * sizeof(u32)) :
                                            get(hist_cat_words, sizeof(u32));
      }
    }
    auto infinity = std::numeric_limits<float>::infinity();
    Buffer bounds = has_monotone ? Buffer{} :
        workspace_.copy_input(std::vector<Pair>(capacity, Pair{-infinity, infinity}),
                              constant_inputs_, shared_inputs);
    auto unused = get(0, 1);
    auto csr_zero_node = csr_masked ?
        workspace_.copy_input(std::array<u32, 1>{0u}, constant_inputs_, shared_inputs) : unused;
    auto sampled_count = compact_ ? get(1, sizeof(u32)) : state;
    // Level d uses cells [2^d - 1, 2^(d + 1) - 1); one clear per tree suffices.
    auto node_cut = node_cutoff ? get(std::size_t{1} << max_depth_, sizeof(u32)) : unused;
    // Counters are zeroed before encoding; only synchronous rounds collect them.
    // The unit-Hessian flag is cleared on the GPU, so committed asynchronous
    // rounds never see a host store into a slot they may still read.
    auto screen_counters = screening_stats ?
        (batched_sync ? learner_.round_output(6 * sizeof(u32)) :
                        workspace_.copy_input(std::array<u32, 6>{}, false, shared_inputs)) : unused;
    bool partition_plan = fuse_plan_fill && (sparse_pipeline_ || (bin_predicate && histogram_schedule)) &&
                          data_.rows <= kPartitionPlanRows &&
                          learner_.integer("metal_partition_plan_fusion", 1) != 0;
    // Large frontiers expose enough independent tiles for four rows
    // per thread. Small datasets benefit from more active SIMD groups.
    bool four_rows = data_.rows >= 32768;
    u32 default_fused_max = (direct_fused_active && unit_hessian && data_.rows > 131072u)
        ? std::max<u32>(rows_per_tile_, 16384u) :
        (direct_fused_active && (fused_min_depth >= 5u || fused_min_depth + 1u == max_depth_))
        ? std::max<u32>(rows_per_tile_, 65535u) :
        (skip_first_bin ||
         (fused_hist_eval && fused_min_depth + 1u == max_depth_) ||
         (data_.rows <= 65536u && (fused_min_depth >= 4u || data_.cols >= 128u)))
        ? std::max<u32>(rows_per_tile_, 32768u) : rows_per_tile_;
    u32 fused_max_rows = learner_.integer("metal_fused_max_rows", default_fused_max);
    bool fused_need_fallback = (data_.rows / 2) > fused_max_rows;
    auto zero_b64_req = learner_.integer("metal_zero_b64_screen", 0);
    auto zero_b64_min_pairs = learner_.integer("metal_zero_b64_min_pairs", split_simd_pairs_);
    auto zero_b64_post_mode = learner_.integer("metal_zero_b64_post_mode", 2);
    bool zero_b64_eligible = zero_b64_req != 0 && !has_categories_ && control_fusion &&
                             use_control_block && parallel_select && fused_subtraction &&
                             split_screening && native_bounds && fast_stats &&
                             !screening_stats && !has_monotone && data_.histogram_bins <= 256;
    if (zero_b64_eligible && !fused_hist_eval) {
      auto zpairs = checked_product(capacity, data_.cols);
      std::size_t zsurv = std::min<std::size_t>(zpairs * 32u, std::max<std::size_t>(65536u, capacity * 64u));
      std::size_t zscored = zsurv + zpairs;
      std::size_t zbytes = checked_product(zsurv, sizeof(ScreenSurvivor)) +
                           checked_product(zpairs, sizeof(ScreenExactPair)) +
                           checked_product(zscored, sizeof(Split) + 2 * sizeof(u32)) +
                           (8u + checked_product(capacity, 2u)) * sizeof(u32);
      if (scratch_bytes + zbytes > gpu_tree_budget()) zero_b64_eligible = false;
    }
    bool need_legacy_fused = (fused_hist_eval && !direct_fused_active) || zero_b64_eligible;
    bool need_fused_sync = fused_hist_eval || zero_b64_eligible;
    auto fill_nodes = fuse_plan_fill ? get(capacity, sizeof(u32)) : unused;
    // A single-pass partition has no rank array to maintain. Use that
    // space to stream codes in child order and avoid gathering the same
    // gradients again for each four-feature slice of a wide histogram.
    Buffer source_codes;
    if (gradient_codes_ && fused_hist_eval && skip_first_bin && bin_predicate) {
      auto bytes = checked_product(data_.rows, sizeof(u32));
      source_codes = gradient_codes_.subrange(checked_product(hp_.group, bytes), bytes);
    }
    auto fused_tasks = fused_hist_eval ? get(parent_capacity, sizeof(FusedHistTask)) : unused;
    auto eval_nodes = fused_hist_eval ? get(capacity, sizeof(u32)) : unused;
    // Each node-feature pair stages at most 32 survivors and can append
    // at most one exact fallback. Tied gains can keep every score live.
    auto pairs = need_legacy_fused ? capacity * data_.cols : 0u;
    u32 surv_cap = std::min(pairs * 32u, std::max(65536u, capacity * 64u));
    u32 scored_cap = surv_cap + pairs;
    // Contiguous fused_sync (fused_state + node_sync) and scored_buf (scored_splits + scored_meta)
    // keep subranges identical for existing kernels while reducing buffer bindings in
    // score_select_apply_prepare_block.
    auto fused_sync_buf = need_fused_sync ? get(8u + checked_product(capacity, 2u), sizeof(u32)) : unused;
    auto fused_state = need_fused_sync ? fused_sync_buf.subrange(0, 8 * sizeof(u32)) : unused;
    auto exact_args = need_fused_sync ? fused_sync_buf.subrange(2 * sizeof(u32), 3 * sizeof(u32)) : unused;
    auto surv_args = need_fused_sync ? fused_sync_buf.subrange(5 * sizeof(u32), 3 * sizeof(u32)) : unused;
    auto node_sync = need_fused_sync ? fused_sync_buf.subrange(8 * sizeof(u32), checked_product(capacity, 2 * sizeof(u32))) : unused;
    auto node_fused = fused_hist_eval ? get(capacity, sizeof(std::uint8_t)) : unused;
    std::array<Buffer, 2> nz_mask = {
        fused_hist_eval && skip_first_bin ? get(checked_product(capacity, data_.cols), sizeof(std::uint8_t)) : unused,
        fused_hist_eval && skip_first_bin ? get(checked_product(capacity, data_.cols), sizeof(std::uint8_t)) : unused};
    std::array<Buffer, 2> nz_valid = {
        fused_hist_eval ? get(capacity, sizeof(std::uint8_t)) : unused,
        fused_hist_eval ? get(capacity, sizeof(std::uint8_t)) : unused};
    auto survivors = need_legacy_fused ? get(surv_cap, sizeof(ScreenSurvivor)) : unused;
    auto scored_splits_bytes = checked_product(scored_cap, sizeof(Split));
    auto scored_meta_bytes = checked_product(scored_cap, 2 * sizeof(u32));
    auto scored_buf = need_legacy_fused ? get(scored_splits_bytes + scored_meta_bytes, 1) : unused;
    auto scored_splits = need_legacy_fused ? scored_buf.subrange(0, scored_splits_bytes) : unused;
    auto scored_meta = need_legacy_fused ? scored_buf.subrange(scored_splits_bytes, scored_meta_bytes) : unused;
    auto exact_pairs = need_legacy_fused ? get(checked_product(capacity, data_.cols), sizeof(ScreenExactPair)) : unused;
    // The screened kernels know each exact node total (the quantization
    // certificate at the root and the parent's winning split below it).
    auto node_totals = sparse_pipeline_ && !implicit_totals ? get(capacity, sizeof(IntPair)) : unused;
    bool has_root_hist = static_cast<bool>(precomputed_root_) &&
                         precomputed_root_.size() == histogram_words_ * sizeof(u32);
    bool direct_root = !has_root_hist && !compact_ && data_.rows && histogram_schedule &&
                       single_owner && learner_.integer("metal_histogram_direct_root", 1) != 0;
    // The direct root consumes the original row order. Its partition can
    // derive row IDs from tile positions, avoiding an identity-buffer pass.
    bool identity_rows = gpu_row_init_ && single_pass && !compact_ && (direct_root || has_root_hist);
    CsrRootBins root_bins;
    u32 root_width = 0;
    auto root_slots = std::size_t(hp_.cols) * (std::size_t(hp_.bins) + 1);
    if (implicit_totals && !has_root_hist && learner_.integer("metal_csr_root_index", 1)) {
      root_bins = data_.csr_root_bins();
      if (root_bins.offsets) {
        auto mean = data_.sparse_->nnz / root_slots;
        root_width = mean > 128 ? 32 : mean > 32 ? 8 : mean > 6 ? 4 : 1;
      }
    }
    Buffer csr_index;
    if (sparse_pipeline_ && partition_plan && max_depth_ > 1 &&
        learner_.integer("metal_csr_partition_index", 1))
      csr_index = data_.csr_partition_index();
    u32 partition_flags = learner_.integer("metal_partition_aggregation", 1) != 0;
    if (csr_index) partition_flags |= kPartitionCsrIndex;
    if (identity_rows) partition_flags |= kPartitionIdentityRows;
    // Empirical knobs for 1B packed_bins partitioning (0=2B data.bins, 1=packed at d>=2, 2=packed all depths),
    // 512-row partition tiles (4 warps x 4 rows/thr = 128 thr/TG), and ordered_grad ping-pong scatter
    // (0=off, 1=scatter in partition, 2=scatter + bind ordered_grad & kHistogramOrderedGrad for Wave-5).
    u32 part_packed_req = (!sparse_pipeline_ && bin_predicate && packed_bins &&
                           (data_.quantized_dense || packed_mask) &&
                           data_.histogram_bins <= 256)
        ? learner_.integer("metal_partition_packed_bins", 0) : 0u;
    if (part_packed_req) {
      partition_flags |= (packed_chunk << 16);
      if (packed_mask) partition_flags |= kPartitionPackedMask;
      if (part_packed_req >= 2u) partition_flags |= kPartitionPackedBins;
      else partition_flags |= kPartitionPackedDepth2Plus;
    }
    bool part_tile_512 = !sparse_pipeline_ && single_pass && bin_predicate && four_rows &&
                         partition_plan && parallel_plan &&
                         learner_.integer("metal_partition_tile_512", 0) != 0;
    if (part_tile_512) partition_flags |= kPartitionTile512;
    u32 default_ord_grad = (data_.rows >= 16384 &&
                            (!unit_hessian || data_.rows <= 262144 || data_.cols >= 128)) ? 2u : 0u;
    u32 ord_grad_mode = learner_.integer("metal_ordered_grad", default_ord_grad);
    auto base_l2_bytes = checked_product(checked_product(data_.rows, hp_.groups), sizeof(IntPair));
    bool has_r1_plane = unit_hessian && learner_.objective() == 0 && data_.get_info("weight").empty() &&
                        hp_.groups == 1u &&
                        gradient_.size() == base_l2_bytes + checked_product(data_.rows, sizeof(float));
    bool has_r2_plane = !has_r1_plane &&
                        gradient_.size() >= base_l2_bytes + checked_product(checked_product(data_.rows, hp_.groups), sizeof(Pair));
    bool ord_hist_ok = selected_histogram_kernel == "histogram_tiled_dense_w8_packed_unit" ||
                       selected_histogram_kernel == "histogram_tiled_dense_w4_packed_unit" ||
                       selected_histogram_kernel == "histogram_tiled_missing_w4_packed_mask_unit" ||
                       selected_histogram_kernel == "histogram_tiled_dense_w1_packed_unit" ||
                       selected_histogram_kernel == "histogram_tiled_dense_w4_packed" ||
                       selected_histogram_kernel == "histogram_tiled_dense_w4_packed_i32hi" ||
                       selected_histogram_kernel == "histogram_tiled_missing_w4_packed_mask";
    bool use_ordered_grad = ord_grad_mode != 0u && ord_hist_ok && !sparse_pipeline_ && !compact_ &&
                            use_control_block && single_pass && bin_predicate && partition_plan &&
                            tiled && packed_bins && !source_codes && !vector_ && targets_ == 1u &&
                            !skip_first_bin && !first_bin && !histogram_present &&
                            (unit_hessian ? has_r1_plane : has_r2_plane);
    bool ord_grad_is_f32 = use_ordered_grad && has_r1_plane;
    Buffer src_ordered_grad, ordered_grad, scratch_ordered_grad;
    if (use_ordered_grad) {
      std::size_t elem_bytes = ord_grad_is_f32 ? sizeof(float) : sizeof(Pair);
      std::size_t plane_bytes = checked_product(data_.rows, elem_bytes);
      src_ordered_grad = gradient_.subrange(base_l2_bytes + checked_product(hp_.group, plane_bytes), plane_bytes);
      ordered_grad = get(data_.rows, elem_bytes);
      scratch_ordered_grad = get(data_.rows, elem_bytes);
    }
    SplitParams driver_sp = sp_;
    if ((data_.quantized_dense && !compact_) || implicit_totals) driver_sp.padding0 = hp_.groups;
    driver_sp.padding1 = num_cat_cols;
    // Node-major SIMD grids launch every node's first feature before any
    // node's second, so a node's certified cutoff propagates across its
    // features instead of all features of node 0 starting with a zero cutoff.
    // 1: dense <= 32 columns (Phase 2); 2: dense >= 16 columns;
    // 3: also missing-value and CSR SIMD screens.
    auto node_major = learner_.integer("metal_split_node_major", 1);
    bool node_major_shape = node_major == 1 ? (data_.quantized_dense && data_.cols <= 32) :
                            node_major == 2 ? (data_.quantized_dense && data_.cols >= 16) :
                            node_major >= 3 ? data_.cols >= 16 : false;
    bool shallow_node_major = native_bounds && fast_stats &&
                              data_.histogram_bins <= 256 && !has_categories_ &&
                              learner_.integer("metal_split_shallow_node_major", 0) != 0;
    u32 simd_pair_threshold = (control_fusion && fuse_plan_fill && (node_major >= 3 || !sparse_pipeline_) &&
                               split_screening && fused_subtraction && split_simd_tier_ &&
                               (!fused_hist_eval || fused_min_depth > 1) && node_major_shape) ?
        static_cast<u32>(shallow_node_major ? 1u : std::clamp<std::size_t>(split_simd_pairs_, 1u, UINT32_MAX)) : 0u;
    // Elide empty fill_histogram_built_list dispatches once average built rows
    // are safely below rows_per_tile_ so forcing single-owner tiles never
    // introduces straggler nodes while eliminating empty 0-TG indirect launches.
    u32 elide_fill_min_depth = 0u;
    u32 elide_fill_req = learner_.integer("metal_elide_empty_fill", 1);
    if (single_owner && fuse_plan_fill && !csr_masked && !sparse_pipeline_ &&
        !skip_first_bin && data_.rows >= 2u && elide_fill_req != 0u) {
      float sub = compact_ ? std::clamp(learner_.number("subsample", 1.0f), 0.05f, 1.0f) : 1.0f;
      u32 expected_rows = static_cast<u32>(std::max<double>(2.0, std::ceil(double(data_.rows) * double(sub))));
      u32 default_div = expected_rows <= 131072u ? 4u : 8u;
      u32 ef_div = elide_fill_req == 2u ? 2u : (elide_fill_req >= 3u ? 1u : default_div);
      u32 groups_per_node = static_cast<u32>(div_up(data_.cols, features_per_group_));
      for (u32 d = 1u; d < max_depth_; ++d) {
        std::size_t built_tgs = (std::size_t{1} << (d - 1u)) * groups_per_node;
        if ((expected_rows >> d) <= (rows_per_tile_ / ef_div) && built_tgs >= 32u) {
          elide_fill_min_depth = d;
          break;
        }
      }
    }
    bool u64_hist_ok = (selected_histogram_kernel == "histogram_tiled_dense_w8_packed_unit" ||
                        selected_histogram_kernel == "histogram_tiled_dense_w4_packed_unit" ||
                        selected_histogram_kernel == "histogram_tiled_dense_w1_packed_unit" ||
                        selected_histogram_kernel == "histogram_tiled_missing_w4_packed_mask_unit") &&
                       (features_per_group_ != 8u || (packed_chunk & 1u) == 0u);
    bool u64_eligible = use_control_block && unit_hessian && tiled && packed_bins && u64_hist_ok &&
                        !sparse_pipeline_ && !compact_ && !has_categories_ && !skip_first_bin &&
                        !first_bin && !histogram_present && data_.histogram_bins <= 256 &&
                        partition_plan && fuse_plan_fill && split_screening && native_bounds &&
                        fast_stats && !screening_stats && !has_monotone &&
                        (!fused_hist_eval || (direct_fused_active && !fused_need_fallback));
    u32 default_dyn_u64 = (max_depth_ >= 8 && data_.rows <= 65536) ? 2u : 0u;
    u32 dynamic_u64_mode = u64_eligible ? learner_.integer("metal_dynamic_u64", default_dyn_u64) : 0u;
    bool dynamic_u64 = dynamic_u64_mode != 0u;
    bool dynamic_u64_dual_grid = dynamic_u64_mode >= 2u;
    u32 default_u64_min = wide_fusion ? 4u : ((deep_fusion || direct_fused_w4_mask) ? 5u : 6u);
    u32 u64_min_depth = dynamic_u64_dual_grid ?
        std::max(1u, learner_.integer("metal_dynamic_u64_min_depth", default_u64_min)) : 0u;
    if (u64_min_depth >= max_depth_) {
      dynamic_u64 = false;
      dynamic_u64_dual_grid = false;
      u64_min_depth = 0u;
    }
    u32 mw128_min_pairs = learner_.integer("metal_split_mw128_pairs", 0);
    u32 mw128_min_depth = 0u;
    if (mw128_min_pairs && use_control_block && split_screening && fused_subtraction &&
        fast_stats && fused_score && native_bounds && !screening_stats &&
        !csr_masked && !implicit_totals && !has_categories_) {
      for (u32 d = 1u; d < max_depth_; ++d) {
        auto lp = checked_product(std::min<std::size_t>(std::size_t{1} << d, capacity_nodes()), data_.cols);
        if (level_simd(d) && lp >= mw128_min_pairs) {
          mw128_min_depth = d;
          break;
        }
      }
    }
    TreeDriverParams p{driver_sp, {1, data_.cols, sparse_pipeline_ ? data_.cols : features_per_group_, rows_per_tile_, 1, plan_flags},
                       {data_.rows, data_.cols, 0, partition_flags},
                       max_depth_, node_capacity, static_cast<u32>(parallel_splits_),
                       static_cast<u32>(histogram_words_ / 4), min_gain_,
                       (parallel_select ? kTreeDriverParallelSelect : 0u) |
                           (parallel_plan ? kTreeDriverParallelPlan : 0u) |
                           (data_.quantized_dense ? kTreeDriverDenseRoot : 0u) |
                           (compact_ ? kTreeDriverSampledRows : 0u) |
                           (has_monotone ? kTreeDriverMonotone : 0u) |
                           (fuse_plan_fill ? kTreeDriverFillBuiltList : 0u) |
                           (fused_hist_eval ? kTreeDriverFusedEval : 0u) |
                           (has_categories_ ? kTreeDriverCategorical : 0u) |
                           (dynamic_u64 ? kTreeDriverDynamicU64 : 0u),
                       simd_pair_threshold,
                       fused_min_depth | (elide_fill_min_depth << 8) |
                           (mw128_min_depth << 16) | (u64_min_depth << 24)};
    char const* plan_kernel = parallel_plan ?
        (bin_predicate ? (part_tile_512 ? "plan_partitions_parallel_bins_512" : "plan_partitions_parallel_bins") :
         single_pass ? "plan_partitions_parallel_cursors" : "plan_partitions_parallel") :
        (single_pass ? "plan_partitions_cursors" : "plan_partitions");
    std::optional<Command> owned;
    if (!root_command_) owned.emplace("GPU tree construction", coalesce_, compute_fill_);
    auto& command = root_command_ ? *root_command_ : *owned;
    if (batch_in_flight) command.set_coalescing(false);
    auto encoders_before = batch_in_flight && root_command_ ? command.encoder_count() : std::size_t{0};
    if (csr_cache_needs_zero) {
      for (u32 i = 0; i < 2; ++i) {
        command.zero(csr_masked_cache_->histogram[i]);
        command.zero(csr_masked_cache_->bin_mask[i]);
      }
    }
    // Row identities, the unit-Hessian check and the node-cutoff clear share
    // the initialization encoder; serial dispatch makes them visible to the
    // first partition, histogram and split kernels.
    command.set_coalescing(coalesce_ || gpu_row_init_ || compact_ ||
                           node_cutoff || has_monotone || gpu_colsample ||
                           (screening_stats && batched_sync));
    bool fuse_quantize_init = g_pending_quantize && g_pending_quantize->active &&
                              root_command_ != nullptr && use_control_block && !compact_;
    if (g_pending_quantize && g_pending_quantize->active && !fuse_quantize_init)
      flush_pending_quantize(root_command_);
    if (compact_) {
      command.dispatch("fill_zero", {sampled_count}, static_cast<u64>(sampled_count.size()), {1, 1, 1});
      if (data_.rows)
        command.dispatch("tree_rows_compact_sampled", {gradient_, rows_, sampled_count}, hp_,
                         {div_up(data_.rows, 256), 1, 1});
    } else if (gpu_row_init_ && !identity_rows && !fuse_quantize_init) {
      command.dispatch("tree_rows_init", {rows_}, data_.rows, {div_up(data_.rows, 256), 1, 1});
    }
    if (screening_stats && batched_sync)
      command.dispatch("fill_zero", {screen_counters}, static_cast<u64>(screen_counters.size()), {1, 1, 1});
    if (!use_control_block) {
      if (node_cutoff)
        command.dispatch("fill_zero", {node_cut}, static_cast<u64>(node_cut.size()), {1, 1, 1});
      if (need_fused_sync)
        command.dispatch("fill_zero", {fused_sync_buf}, static_cast<u64>(fused_sync_buf.size()), {1, 1, 1});
    }
    if (has_monotone)
      command.dispatch("tree_init_bounds", {banks[0].bounds}, 0u, {1, 1, 1}, {1, 1, 1});
    if (gpu_colsample)
      command.dispatch("tree_sample_masks", {sample_seeds, sample_masks}, sample,
                       {sample.draws, sample.bylevel + sample.bynode, 1}, {32, 1, 1});
    if (fuse_quantize_init) {
      auto& pq = *g_pending_quantize;
      auto init_p = p;
      auto qgp = pq.params;
      if (pq.allow_skip_long2 && tiled && packed_bins && !histogram_present &&
          !first_bin && !skip_first_bin && (!fused_hist_eval || direct_fused_active) && !compact_ && !sparse_pipeline_ &&
          cert_i32 && data_.histogram_bins == 256 && rows_per_tile_ <= 65535u &&
          (data_.cols % features_per_group_ == 0u)) {
        bool unit_ok = (qgp.flags & kGradientRoundedPlane) && unit_hessian &&
                       (features_per_group_ != 8u || (packed_chunk & 1u) == 0u) &&
                       (data_.quantized_dense ? (features_per_group_ == 1u || features_per_group_ == 4u ||
                                                 features_per_group_ == 8u)
                                              : (packed_mask && features_per_group_ == 4u));
        bool pair_ok = (qgp.flags & kGradientRoundedPairPlane) && !unit_hessian &&
                       (data_.quantized_dense ? (features_per_group_ == 1u || features_per_group_ == 4u)
                                              : (packed_mask && features_per_group_ == 4u));
        if (unit_ok || pair_ok) qgp.flags |= kGradientSkipLong2;
      }
      if (node_cutoff) init_p.control_flags |= kTreeDriverClearNodeCut;
      if (need_fused_sync) init_p.control_flags |= kTreeDriverClearFusedState;
      if (gpu_row_init_ && !identity_rows) init_p.control_flags |= kTreeDriverInitRows;
      auto q_tiles = std::min<std::size_t>(div_up(pq.params.rows, 256u), 256u);
      command.dispatch("quantize_gradients_and_tree_init",
                       {pq.source, pq.scales, pq.output, state, banks[0].ids, banks[0].sums,
                        banks[0].counts, banks[0].offsets, flags, ctrl_block, node_cut, fused_sync_buf,
                        rows_},
                       QuantizeTreeInitParams{qgp, init_p}, {q_tiles, 1, 1}, {256, 1, 1});
      pq.active = false;
    } else if (use_control_block) {
      auto init_p = p;
      if (node_cutoff) init_p.control_flags |= kTreeDriverClearNodeCut;
      if (need_fused_sync) init_p.control_flags |= kTreeDriverClearFusedState;
      auto init_threads = std::min<std::size_t>(256u, std::max<std::size_t>(32u,
          (node_cutoff || need_fused_sync) ? (std::size_t{1} << max_depth_) : 32u));
      command.dispatch("tree_driver_init_prepare_block",
                       {state, banks[0].ids, banks[0].sums, banks[0].counts, banks[0].offsets,
                        flags, ctrl_block, sampled_count, node_cut, fused_sync_buf},
                       init_p, {1, 1, 1}, {init_threads, 1, 1});
    } else if (control_fusion)
      command.dispatch("tree_driver_init_prepare",
                       {state, banks[0].ids, banks[0].sums,
                       banks[0].counts, banks[0].offsets, flags, split_params, histogram_params,
                       partition_params, parent_count, plan_hist_args, hist_args, plan_part_args,
                       part_args, scan_args, evaluate_args, select_args, subtract_args,
                       zero_bytes, zero_args, sampled_count}, p, {1, 1, 1}, {1, 1, 1});
    else
      command.dispatch("tree_driver_init", {state, banks[0].ids, banks[0].sums,
                       banks[0].counts, banks[0].offsets, flags, sampled_count}, p, {1, 1, 1}, {1, 1, 1});
    command.set_coalescing(coalesce_);
    // Pre-allocate async round emission outputs so the terminal level can fuse
    // tree_emit_nodes_applied directly into its apply/score-select kernel.
    bool fuse_applied_emit = async_round_ && !batched_sync;
    bool fuse_terminal_emit = fuse_applied_emit && use_control_block &&
                              learner_.integer("metal_fuse_terminal_emit", 1) != 0;
    bool batch_emit = fuse_applied_emit && static_cast<bool>(async_round_->nodes);
    Buffer emit_nodes, emit_meta, emit_bin_nodes, emit_categories;
    TreeEmitAppliedParams emit_params{};
    bool emit_bins = false;
    bool emitted_in_loop = false;
    if (fuse_applied_emit) {
      require(node_capacity <= 4 * kTreeDriverSlots, "GPU tree node emission capacity exceeded.");
      emit_nodes = batch_emit ? async_round_->nodes : learner_.round_output(checked_product(node_capacity, sizeof(Node)));
      emit_meta = batch_emit ? async_round_->meta : learner_.round_output(sizeof(TreeMeta));
      emit_bins = !data_.is_sparse() && data_.bins && data_.cuts && data_.cut_counts &&
                  data_.cuts_sorted && data_.histogram_bins <= 65534 &&
                  !partition_bounds_ && partition_input_.native() == data_.data.native() &&
                  (!batch_emit || static_cast<bool>(async_round_->bin_nodes));
      if (emit_bins) {
        emit_bin_nodes = batch_emit ? async_round_->bin_nodes :
            learner_.round_output(checked_product(node_capacity, sizeof(PredictBinNode)));
      }
      if (has_categories_) {
        auto cat_out_words = checked_product(std::max<std::size_t>(1, node_capacity / 2), data_.histogram_bins);
        emit_categories = learner_.round_output(cat_out_words * sizeof(u32));
      }
      u32 emit_flags = (deferred_statistics ? kTreeEmitAppliedStats : 0u) |
                       (data_.quantized_dense ? kTreeEmitDenseRoot : 0u) |
                       (emit_bins ? kTreeEmitBinNodes : 0u) |
                       (has_categories_ ? kTreeEmitCategorical : 0u) |
                       (batch_emit ? kTreeEmitBatchOffset : 0u);
      emit_params = TreeEmitAppliedParams{{eta_, tree_.group, tree_.round, node_capacity},
                                          sp_.group, emit_flags, data_.histogram_bins, 0u};
    }
    // 0: legacy multi-dispatch fused post-screen;
    // 1: multi-TG score_screened_survivors + fused exact/select/apply/prepare(/emit);
    // 2: single-TG unified score_select_apply_prepare(/emit)_block (1 dispatch total).
    auto fused_post_mode = learner_.integer("metal_fused_score_select_apply", 1);
    auto w8_term_threads = learner_.integer("metal_fused_w8_term_threads", 256);
    bool fuse_dense_root_ctrl = use_control_block && parallel_select &&
                                learner_.integer("metal_fuse_dense_root_select", has_categories_ ? 1 : 0) != 0;
    // Multi-TG split selection threshold (0 disables; 1-TG 1024-thread multi-warp
    // cooperative reduction wins on <=1024 cols while avoiding an extra barrier).
    auto select_multi_tg_pairs = learner_.integer("metal_select_multi_tg_pairs", 0);
    auto select_wide_threads = learner_.integer("metal_select_wide_threads", 128);
    bool concurrent_cat_splits = has_categories_ && !gpu_colsample && num_cat_cols > 0 &&
                                 num_cat_cols < data_.cols && use_control_block &&
                                 parallel_select && deferred_statistics && !has_monotone &&
                                 split_screening && fused_subtraction &&
                                 learner_.integer("metal_concurrent_cat_splits", 1) != 0;
    auto tiled_hist_variant = [](std::string const& base, bool is_u64, bool is_ord) -> std::string {
      if (is_u64) {
        std::string s = base + "_u64";
        return is_ord ? (s + "_ord") : s;
      }
      if (!is_ord) return base;
      if (base == "histogram_tiled_dense_w8_packed_unit" ||
          base == "histogram_tiled_dense_w4_packed_unit" ||
          base == "histogram_tiled_missing_w4_packed_mask_unit" ||
          base == "histogram_tiled_dense_w1_packed_unit" ||
          base == "histogram_tiled_dense_w4_packed" ||
          base == "histogram_tiled_dense_w4_packed_i32hi" ||
          base == "histogram_tiled_missing_w4_packed_mask")
        return base + "_ord";
      return base;
    };
    auto split_u64_kernel = [](bool terminal, bool score, bool dense, bool from_u16, bool mw128) -> char const* {
      if (mw128 && score) {
        constexpr char const* k[2][2][2] = {
          {{"evaluate_splits_screened_subtracted_gain_stats_score_simd_u64_missing_native_mw128",
            "evaluate_splits_screened_subtracted_gain_stats_score_simd_u64_from_u16_missing_native_mw128"},
           {"evaluate_splits_screened_subtracted_gain_stats_score_simd_u64_native_mw128",
            "evaluate_splits_screened_subtracted_gain_stats_score_simd_u64_from_u16_native_mw128"}},
          {{"evaluate_splits_screened_terminal_gain_stats_score_simd_u64_missing_native_mw128",
            "evaluate_splits_screened_terminal_gain_stats_score_simd_u64_from_u16_missing_native_mw128"},
           {"evaluate_splits_screened_terminal_gain_stats_score_simd_u64_native_mw128",
            "evaluate_splits_screened_terminal_gain_stats_score_simd_u64_from_u16_native_mw128"}}};
        return k[terminal][dense][from_u16];
      }
      constexpr char const* k[2][2][2][2] = {
        {{{"evaluate_splits_screened_subtracted_gain_stats_simd_u64_missing_native",
           "evaluate_splits_screened_subtracted_gain_stats_simd_u64_from_u16_missing_native"},
          {"evaluate_splits_screened_subtracted_gain_stats_simd_u64_native",
           "evaluate_splits_screened_subtracted_gain_stats_simd_u64_from_u16_native"}},
         {{"evaluate_splits_screened_subtracted_gain_stats_score_simd_u64_missing_native",
           "evaluate_splits_screened_subtracted_gain_stats_score_simd_u64_from_u16_missing_native"},
          {"evaluate_splits_screened_subtracted_gain_stats_score_simd_u64_native",
           "evaluate_splits_screened_subtracted_gain_stats_score_simd_u64_from_u16_native"}}},
        {{{"evaluate_splits_screened_terminal_gain_stats_simd_u64_missing_native",
           "evaluate_splits_screened_terminal_gain_stats_simd_u64_from_u16_missing_native"},
          {"evaluate_splits_screened_terminal_gain_stats_simd_u64_native",
           "evaluate_splits_screened_terminal_gain_stats_simd_u64_from_u16_native"}},
         {{"evaluate_splits_screened_terminal_gain_stats_score_simd_u64_missing_native",
           "evaluate_splits_screened_terminal_gain_stats_score_simd_u64_from_u16_missing_native"},
          {"evaluate_splits_screened_terminal_gain_stats_score_simd_u64_native",
           "evaluate_splits_screened_terminal_gain_stats_score_simd_u64_from_u16_native"}}}};
      return k[terminal][score][dense][from_u16];
    };
    for (u32 depth = 0; depth < max_depth_; ++depth) {
      bool depth_fused = fused_hist_eval && depth >= fused_min_depth;
      bool depth_direct_fused = depth_fused && direct_fused_active;
      bool depth_legacy_fused = depth_fused && !depth_direct_fused;
      bool terminal_level = pair_slots && depth + 1 == max_depth_;
      bool use_w8_term = depth_legacy_fused && terminal_level && data_.quantized_dense && unit_hessian &&
                         !skip_first_bin && (packed_chunk & 1u) == 0u &&
                         data_.histogram_bins <= 256 &&
                         learner_.integer("metal_fused_w8_term", 1) != 0;
      bool use_w4_mask_clean = depth_legacy_fused && terminal_level && !data_.quantized_dense && packed_mask &&
                               unit_hessian && !histogram_present && !first_bin &&
                               data_.histogram_bins <= 256 &&
                               learner_.integer("metal_fused_w4_mask_clean", 1) != 0;
      bool use_w8_direct = depth_direct_fused && direct_fused_w8;
      bool level_dyn_u64 = !depth_fused && dynamic_u64_dual_grid && depth >= u64_min_depth;
      bool use_fused_dyn_u64 = depth_direct_fused && dynamic_u64_dual_grid && !fused_need_fallback &&
                               (direct_fused_w4_unit || direct_fused_w8 || direct_fused_w4_mask) &&
                               depth > u64_min_depth;
      u32 fused_plan_arg = fused_max_rows |
                           ((use_w8_term || use_w8_direct) ? kFusedPlanW8 : 0u) |
                           (depth_direct_fused ? kFusedPlanDirectEval : 0u) |
                           (use_fused_dyn_u64 ? kFusedPlanDynU64 : 0u);
      bool level_need_fallback = fused_need_fallback;
      bool plan_during_partition = partition_plan && !depth_fused;
      bool plan_fused_during_partition = partition_plan && depth_fused && use_control_block && !source_codes;
      auto& current = banks[depth & 1u];
      auto& other = banks[(depth & 1u) ^ 1u];
      auto const& current_hist = (!depth && has_root_hist) ? precomputed_root_ : current.histogram;
      auto const& other_hist = (depth == 1 && has_root_hist) ? precomputed_root_ : other.histogram;
      auto const& active_bounds = has_monotone ? current.bounds : bounds;
      auto dispatch_unified_post = [&](FusedHistEvalParams const& fp, bool direct_single_tg, bool no_fallback) {
        bool plan_next = controller_plans(depth);
        bool do_emit = fuse_terminal_emit && depth + 1u == max_depth_;
        auto driver = p;
        if (plan_next) driver.control_flags |= kTreeDriverPlanPartitions;
        u32 sflags = (direct_single_tg ? 0u : kScoreSelectPreScored) |
                     (fused_score ? kScoreSelectFusedScore : 0u) |
                     (deferred_statistics ? kScoreSelectDeferred : 0u) |
                     (no_fallback ? kScoreSelectNoFallback : 0u) |
                     (do_emit ? kScoreSelectEmitNodes : 0u);
        ScoreSelectApplyParams sap{driver, fp, emit_params, sflags, 0u, 0u, 0u};
        auto post_threads = do_emit
            ? std::min<std::size_t>(512u, div_up(node_capacity, 32u) * 32u)
            : (direct_single_tg ? std::size_t{256u}
                                : std::clamp<std::size_t>(std::size_t{1} << depth, 64u, 512u));
        if (direct_single_tg) {
          if (do_emit) {
            command.dispatch("score_select_apply_emit_block",
                             {state, current.ids, history, flags, selected_splits,
                              survivors, exact_pairs, fused_sync_buf, scored_buf, node_fused, candidates,
                              scales_, data_.cuts, data_.cut_counts, data_.cut_minima, current.sums,
                              node_cut, current_hist, other_hist, subtraction,
                              emit_nodes, emit_meta, emit_bins ? emit_bin_nodes : unused,
                              has_categories_ ? history_categories : unused,
                              has_categories_ ? emit_categories : unused},
                             sap, {1, 1, 1}, {post_threads, 1, 1});
            emitted_in_loop = true;
          } else {
            command.dispatch("score_select_apply_prepare_block",
                             {state, current.ids, current.counts, current.offsets,
                              history, flags, other.ids, other.sums, selected_splits,
                              plan_next ? other.counts : selected_counts,
                              plan_next ? block_counts : selected_offsets,
                              plan_next ? segments : selected_children,
                              parent_indices, ctrl_block,
                              survivors, exact_pairs, fused_sync_buf, scored_buf, node_fused, candidates,
                              scales_, data_.cuts, data_.cut_counts, data_.cut_minima, current.sums,
                              node_cut, current_hist, other_hist, subtraction},
                             sap, {1, 1, 1}, {post_threads, 1, 1});
          }
        } else if (do_emit) {
          command.dispatch("select_apply_emit_fused_block",
                           {state, current.ids, history, flags, selected_splits,
                            fused_sync_buf, scored_buf, node_fused, candidates,
                            scales_, data_.cuts, data_.cut_counts, current.sums,
                            emit_nodes, emit_meta, emit_bins ? emit_bin_nodes : unused,
                            has_categories_ ? history_categories : unused,
                            has_categories_ ? emit_categories : unused},
                           sap, {1, 1, 1}, {post_threads, 1, 1});
          emitted_in_loop = true;
        } else {
          command.dispatch("select_apply_prepare_fused_block",
                           {state, current.ids, current.counts, current.offsets,
                            history, flags, other.ids, other.sums, selected_splits,
                            plan_next ? other.counts : selected_counts,
                            plan_next ? block_counts : selected_offsets,
                            plan_next ? segments : selected_children,
                            parent_indices, ctrl_block,
                            fused_sync_buf, scored_buf, node_fused, candidates,
                            scales_, data_.cuts, data_.cut_counts, current.sums},
                           sap, {1, 1, 1}, {post_threads, 1, 1});
        }
      };
      if (!control_fusion)
        command.dispatch("tree_driver_prepare", {state, split_params, histogram_params, partition_params,
                       parent_count, plan_hist_args, hist_args, plan_part_args, part_args, scan_args,
                       evaluate_args, select_args, subtract_args, zero_bytes, zero_args}, p,
                       {1, 1, 1}, {1, 1, 1});
      if (gpu_colsample) {
        sample.depth = depth;
        command.dispatch("tree_sample_columns", {state, sample_masks, tree_ranks, rng_cursors, allowed},
                         sample, {1u << depth, 1, 1}, {32, 1, 1});
      }
      if (depth) {
        if (!controller_plans(depth - 1)) {
          if (!parallel_plan && !single_pass)
            command.dispatch_indirect("plan_partitions", {selected_counts, selected_offsets, selected_children,
                                      partition_tasks, segments, part_args, parent_count}, nullptr, 0,
                                      plan_part_args, {64, 1, 1});
          else if (bin_predicate)
            // Single-pass partitioning has no per-tile counts; its planner stores
            // each parent's equal-cut bin index in that slot instead.
            command.dispatch_indirect(plan_kernel, {selected_counts, selected_offsets, selected_children,
                                      partition_tasks, segments, part_args, current.counts, parent_count,
                                      selected_splits, data_.cuts, data_.cut_counts, block_counts, split_params},
                                      nullptr, 0, plan_part_args, {256, 1, 1});
          else
            command.dispatch_indirect(plan_kernel, {selected_counts, selected_offsets, selected_children,
                                      partition_tasks, segments, part_args, current.counts, parent_count},
                                      nullptr, 0, plan_part_args, {parallel_plan ? 256u : 64u, 1, 1});
        }
        if (single_pass) {
          // Children counts are the final atomic cursors; offsets follow from
          // them exactly as in the stable scan's per-segment epilogue.
          if (sparse_pipeline_ && plan_during_partition)
            command.dispatch_indirect("partition_and_plan_csr",
                                      {data_.sparse_->csr_row_ptr, csr_index ? csr_index : data_.sparse_->csr_col_idx,
                                       partition_input_,
                                       rows_, selected_splits, partition_tasks, segments, current.counts,
                                       scratch_rows_, unused, partition_params, current.offsets, parent_indices,
                                       histogram_tasks, subtraction, hist_args, fill_nodes, subtract_args,
                                       histogram_params}, nullptr, 0, part_args);
          else if (data_.is_sparse())
            command.dispatch_indirect("partition_two_ended_csr",
                                      {data_.sparse_->csr_row_ptr, data_.sparse_->csr_col_idx, partition_input_,
                                       rows_, selected_splits, partition_tasks, segments, current.counts,
                                       scratch_rows_, unused, partition_params},
                                      nullptr, 0, part_args);
          else if (plan_during_partition) {
            bool use_pk = part_packed_req >= 2u || (part_packed_req == 1u && depth >= 2u);
            auto const& part_bins = use_pk ? packed_bins : data_.bins;
            u32 part_thr = part_tile_512 ? 128u : (four_rows ? 64u : 256u);
            if (level_dyn_u64 && !use_pk) {
              if (use_ordered_grad && ord_grad_is_f32) {
                char const* pk = part_tile_512 ? "partition_and_plan_bins_4_512_ord_f32_ctrl"
                                               : four_rows ? "partition_and_plan_bins_4_ord_f32_ctrl"
                                                           : "partition_and_plan_bins_ord_f32_ctrl";
                auto const& gin = (depth == 1u) ? src_ordered_grad : ordered_grad;
                command.dispatch_indirect(pk,
                                          {partition_input_, rows_, selected_splits,
                                           partition_tasks, segments, current.counts, scratch_rows_,
                                           has_categories_ ? history_categories : unused,
                                           ctrl_block, part_bins, block_counts, current.offsets, parent_indices,
                                           histogram_tasks, subtraction, fill_nodes, gin, scratch_ordered_grad},
                                          nullptr, 0, part_args, {part_thr, 1, 1});
                std::swap(ordered_grad, scratch_ordered_grad);
              } else {
                char const* pk = part_tile_512 ? "partition_and_plan_bins_4_512_ctrl"
                                               : (four_rows ? "partition_and_plan_bins_4_ctrl"
                                                            : "partition_and_plan_bins_ctrl");
                command.dispatch_indirect(pk,
                                          {partition_input_, rows_, selected_splits,
                                           partition_tasks, segments, current.counts, scratch_rows_,
                                           has_categories_ ? history_categories : unused,
                                           ctrl_block, part_bins, block_counts, current.offsets, parent_indices,
                                           histogram_tasks, subtraction, fill_nodes, unused, unused},
                                          nullptr, 0, part_args, {part_thr, 1, 1});
              }
            } else if (use_ordered_grad) {
              char const* pk = part_tile_512
                  ? (ord_grad_is_f32 ? "partition_and_plan_bins_4_512_ord_f32"
                                     : "partition_and_plan_bins_4_512_ord_f32x2")
                  : four_rows
                  ? (ord_grad_is_f32 ? "partition_and_plan_bins_4_ord_f32"
                                     : "partition_and_plan_bins_4_ord_f32x2")
                  : (ord_grad_is_f32 ? "partition_and_plan_bins_ord_f32"
                                     : "partition_and_plan_bins_ord_f32x2");
              auto const& gin = (depth == 1u) ? src_ordered_grad : ordered_grad;
              command.dispatch_indirect(pk,
                                        {partition_input_, rows_, selected_splits,
                                         partition_tasks, segments, current.counts, scratch_rows_,
                                         has_categories_ ? history_categories : unused,
                                         partition_params, part_bins, block_counts, current.offsets, parent_indices,
                                         histogram_tasks, subtraction, hist_args, fill_nodes, subtract_args,
                                         histogram_params, gin, scratch_ordered_grad},
                                        nullptr, 0, part_args, {part_thr, 1, 1});
              std::swap(ordered_grad, scratch_ordered_grad);
            } else {
              char const* pk = use_pk
                  ? (part_tile_512 ? "partition_and_plan_bins_4_512_packed"
                                   : "partition_and_plan_bins_4_packed")
                  : (part_tile_512 ? "partition_and_plan_bins_4_512"
                                   : (four_rows ? "partition_and_plan_bins_4" : "partition_and_plan_bins"));
              command.dispatch_indirect(pk,
                                        {partition_input_, rows_, selected_splits,
                                        partition_tasks, segments, current.counts, scratch_rows_,
                                        has_categories_ ? history_categories : unused,
                                        partition_params, part_bins, block_counts, current.offsets, parent_indices,
                                        histogram_tasks, subtraction, hist_args, fill_nodes, subtract_args,
                                        histogram_params}, nullptr, 0, part_args, {part_thr, 1, 1});
            }
          } else if (plan_fused_during_partition) {
            bool use_pk = part_packed_req >= 2u || (part_packed_req == 1u && depth >= 2u);
            auto const& part_bins = use_pk ? packed_bins : data_.bins;
            u32 part_thr = part_tile_512 ? 128u : (four_rows ? 64u : 256u);
            if (use_ordered_grad) {
              char const* pk = part_tile_512
                  ? (ord_grad_is_f32 ? "partition_and_plan_bins_fused_4_512_ord_f32"
                                     : "partition_and_plan_bins_fused_4_512_ord_f32x2")
                  : four_rows
                  ? (ord_grad_is_f32 ? "partition_and_plan_bins_fused_4_ord_f32"
                                     : "partition_and_plan_bins_fused_4_ord_f32x2")
                  : (ord_grad_is_f32 ? "partition_and_plan_bins_fused_ord_f32"
                                     : "partition_and_plan_bins_fused_ord_f32x2");
              auto const& gin = (depth == 1u) ? src_ordered_grad : ordered_grad;
              command.dispatch_indirect(pk,
                                        {partition_input_, rows_, selected_splits,
                                         partition_tasks, segments, current.counts, scratch_rows_,
                                         has_categories_ ? history_categories : unused,
                                         ctrl_block, part_bins, block_counts, current.offsets, parent_indices,
                                         histogram_tasks, subtraction, fill_nodes,
                                         fused_tasks, eval_nodes, fused_state, node_sync, node_fused,
                                         nz_valid[depth & 1u], current.sums, scales_, split_params,
                                         gin, scratch_ordered_grad},
                                        fused_plan_arg, part_args, {part_thr, 1, 1});
              std::swap(ordered_grad, scratch_ordered_grad);
            } else {
              char const* pk = use_pk
                  ? (part_tile_512 ? "partition_and_plan_bins_fused_4_512_packed"
                                   : "partition_and_plan_bins_fused_4_packed")
                  : (part_tile_512 ? "partition_and_plan_bins_fused_4_512"
                                   : (four_rows ? "partition_and_plan_bins_fused_4" : "partition_and_plan_bins_fused"));
              command.dispatch_indirect(pk,
                                        {partition_input_, rows_, selected_splits,
                                         partition_tasks, segments, current.counts, scratch_rows_,
                                         has_categories_ ? history_categories : unused,
                                         ctrl_block, part_bins, block_counts, current.offsets, parent_indices,
                                         histogram_tasks, subtraction, fill_nodes,
                                         fused_tasks, eval_nodes, fused_state, node_sync, node_fused,
                                         nz_valid[depth & 1u], current.sums, scales_, split_params},
                                        fused_plan_arg, part_args, {part_thr, 1, 1});
            }
          }
          else if (source_codes && depth_fused)
            command.dispatch_indirect("partition_bins_codes", {partition_input_, rows_, selected_splits,
                                      partition_tasks, segments, current.counts, scratch_rows_,
                                      has_categories_ ? history_categories : unused,
                                      partition_params, data_.bins, block_counts, source_codes, ranks_},
                                      nullptr, 0, part_args);
          else if (bin_predicate)
            command.dispatch_indirect("partition_two_ended_bins", {partition_input_, rows_, selected_splits,
                                      partition_tasks, segments, current.counts, scratch_rows_,
                                      has_categories_ ? history_categories : unused,
                                      partition_params, data_.bins, block_counts}, nullptr, 0, part_args);
          else
            command.dispatch_indirect("partition_two_ended", {partition_input_, rows_, selected_splits,
                                      partition_tasks, segments, current.counts, scratch_rows_,
                                      has_categories_ ? history_categories : unused,
                                      partition_params}, nullptr, 0, part_args);
          if (!fuse_plan_fill)
            command.dispatch_indirect("partition_atomic_offsets", {segments, current.counts, current.offsets,
                                      partition_params}, nullptr, 0, scan_args, {64, 1, 1});
        } else {
          if (data_.is_sparse())
            command.dispatch_indirect("partition_segment_flags_csr",
                                      {data_.sparse_->csr_row_ptr, data_.sparse_->csr_col_idx, partition_input_,
                                       rows_, selected_splits, partition_tasks, ranks_, block_counts, unused,
                                       partition_params},
                                      nullptr, 0, part_args);
          else
            command.dispatch_indirect("partition_segment_flags", {partition_input_, rows_, selected_splits,
                                      partition_tasks, ranks_, block_counts, unused, partition_params},
                                      nullptr, 0, part_args);
          command.dispatch_indirect("partition_segment_scan", {segments, block_counts, current.counts,
                                    current.offsets, partition_params}, nullptr, 0, scan_args, {64, 1, 1});
          command.dispatch_indirect("partition_segment_scatter", {rows_, partition_tasks, segments, ranks_,
                                    block_counts, current.offsets, scratch_rows_, partition_params}, nullptr, 0, part_args);
        }
        // No deferred leaves remain in this bounded depthwise batch. Only the
        // selected segments are needed by the next frontier after this swap.
        std::swap(rows_, scratch_rows_);
      }
      bool fuse_dense_root = !depth && !depth_legacy_fused && data_.quantized_dense && fuse_dense_root_ctrl;
      bool multi_tg_select = !depth_legacy_fused && use_compact_gains && parallel_select &&
                             deferred_statistics && select_multi_tg_pairs != 0u &&
                             !has_categories_ && data_.cols >= 256u &&
                             ((std::size_t{1} << depth) * data_.cols >= select_multi_tg_pairs) &&
                             (depth ? (fused_subtraction && split_screening)
                                    : (root_screening && !data_.quantized_dense));
      bool fuse_select_apply = !depth_legacy_fused && !multi_tg_select && !(!depth && data_.quantized_dense) &&
                               data_.rows >= fusion_min_rows && parallel_control && parallel_select &&
                               deferred_statistics && !has_monotone && (1u << depth) <= kTreeSelectSlots;
      bool level_concurrent_cat = concurrent_cat_splits && (fuse_dense_root || fuse_select_apply) &&
                                  (depth ? (fused_subtraction && split_screening) : root_screening);
      bool level_compact_gains = !depth_legacy_fused && use_compact_gains &&
                                 (!has_categories_ || level_concurrent_cat) &&
                                 ((depth && fused_subtraction && split_screening) ||
                                  (!depth && root_screening && (!data_.quantized_dense || fuse_dense_root))) &&
                                 (!fuse_select_apply || use_control_block);
      if (depth_direct_fused) {
        ScreenParams screen{(1u << depth) - 1, static_cast<u32>(node_cutoff), 0u,
                            static_cast<u32>(inherit_parent)};
        if (terminal_level) screen.inherit |= kScreenPairSlots;
        if (emit_bin_cut) screen.inherit |= kScreenBinCut;
        if (level_compact_gains) screen.inherit |= kScreenCompactGains;
        any_simd_level = any_simd_level || level_simd(depth);
        auto& cur_nz_valid = nz_valid[depth & 1u];
        if (!plan_fused_during_partition)
          command.dispatch_indirect("plan_histograms_fused_eval",
                                    {segments, current.counts, current.offsets, parent_indices,
                                     histogram_tasks, subtraction, hist_args, fill_nodes, subtract_args,
                                     fused_tasks, plan_hist_args, eval_nodes, evaluate_args,
                                     fused_state, node_sync, node_fused, cur_nz_valid,
                                     partition_params, histogram_params, current.sums, scales_, split_params},
                                    fused_plan_arg, scan_args, {64, 1, 1});
        bool hist_use_ord = use_ordered_grad && ord_grad_mode >= 2u && depth >= 1u;
        auto direct_fused_name = [&](bool u64) -> char const* {
          if (direct_fused_w4_unit) {
            constexpr char const* k[2][2][2] = {
              {{"histogram_and_eval_w4_packed_unit_sub", "histogram_and_eval_w4_packed_unit_sub_ord"},
               {"histogram_and_eval_w4_packed_unit_sub_u64", "histogram_and_eval_w4_packed_unit_sub_u64_ord"}},
              {{"histogram_and_eval_w4_packed_unit_term", "histogram_and_eval_w4_packed_unit_term_ord"},
               {"histogram_and_eval_w4_packed_unit_term_u64", "histogram_and_eval_w4_packed_unit_term_u64_ord"}}};
            return k[terminal_level][u64][hist_use_ord];
          }
          if (direct_fused_w8) {
            constexpr char const* k[2][2][2] = {
              {{"histogram_and_eval_w8_packed_unit_sub", "histogram_and_eval_w8_packed_unit_sub_ord"},
               {"histogram_and_eval_w8_packed_unit_sub_u64", "histogram_and_eval_w8_packed_unit_sub_u64_ord"}},
              {{"histogram_and_eval_w8_packed_unit_term", "histogram_and_eval_w8_packed_unit_term_ord"},
               {"histogram_and_eval_w8_packed_unit_term_u64", "histogram_and_eval_w8_packed_unit_term_u64_ord"}}};
            return k[terminal_level][u64][hist_use_ord];
          }
          if (direct_fused_w4_mask) {
            constexpr char const* k[2][2][2] = {
              {{"histogram_and_eval_w4_packed_mask_unit_sub", "histogram_and_eval_w4_packed_mask_unit_sub_ord"},
               {"histogram_and_eval_w4_packed_mask_unit_sub_u64", "histogram_and_eval_w4_packed_mask_unit_sub_u64_ord"}},
              {{"histogram_and_eval_w4_packed_mask_unit_term", "histogram_and_eval_w4_packed_mask_unit_term_ord"},
               {"histogram_and_eval_w4_packed_mask_unit_term_u64", "histogram_and_eval_w4_packed_mask_unit_term_u64_ord"}}};
            return k[terminal_level][u64][hist_use_ord];
          }
          constexpr char const* k[2][2] = {
            {"histogram_and_eval_w4_packed_sub", "histogram_and_eval_w4_packed_sub_ord"},
            {"histogram_and_eval_w4_packed_term", "histogram_and_eval_w4_packed_term_ord"}};
          return k[terminal_level][hist_use_ord];
        };
        FusedHistEvalParams fp{histogram_params_value, screen, 0u, 0u,
                               fused_max_rows, depth == fused_min_depth ? 1u : 0u};
        if (terminal_level) fp.hp.tasks |= kHistogramPairSlots;
        if (hist_use_ord) fp.hp.tasks |= kHistogramOrderedGrad;
        std::initializer_list<Buffer> direct_bufs{
            histogram_bins, rows_, hist_use_ord ? ordered_grad : gradient_, scales_, fused_tasks,
            current_hist, other_hist, data_.cuts, data_.cut_counts, data_.cut_minima,
            monotone_buffer_, active_bounds, allowed, current.sums, node_cut,
            selected_splits, candidates, level_compact_gains ? cand_gains : unused,
            current.counts, split_params};
        if (use_fused_dyn_u64) {
          command.dispatch_indirect(direct_fused_name(false), direct_bufs, fp, hist_16b_grid, {256u, 1, 1});
          command.dispatch_indirect(direct_fused_name(true), direct_bufs, fp, hist_u64_grid, {256u, 1, 1});
        } else {
          command.dispatch_indirect(direct_fused_name(false), direct_bufs, fp, plan_hist_args, {256u, 1, 1});
        }
        if (level_need_fallback) {
          // Multi-tile fallback pairs (0 threadgroups when all pairs fit fused_max_rows).
          auto fallback = histogram_params_value;
          if (terminal_level) fallback.tasks |= kHistogramPairSlots;
          if (hist_use_ord) fallback.tasks |= kHistogramOrderedGrad;
          auto fb_hist_k = tiled_hist_variant(selected_histogram_kernel, false, hist_use_ord);
          command.dispatch_indirect("fill_histogram_built_list",
                                    {current.histogram, fill_nodes}, fallback, subtract_args);
          command.dispatch_indirect(fb_hist_k,
                                    {histogram_bins, rows_, hist_use_ord ? ordered_grad : gradient_, scales_, histogram_tasks,
                                     current.histogram, skip_first_bin ? current.sums : unused},
                                    fallback, hist_args, {histogram_threads, 1, 1});
          char const* list_k = data_.quantized_dense ?
              (terminal_level ?
                  (fused_score ? "evaluate_splits_screened_terminal_gain_stats_score_list_simd_native"
                               : "evaluate_splits_screened_terminal_gain_stats_list_simd_native") :
                  (fused_score ? "evaluate_splits_screened_subtracted_gain_stats_score_list_simd_native"
                               : "evaluate_splits_screened_subtracted_gain_stats_list_simd_native")) :
              (terminal_level ?
                  (fused_score ? "evaluate_splits_screened_terminal_gain_stats_score_list_simd_missing_native"
                               : "evaluate_splits_screened_terminal_gain_stats_list_simd_missing_native") :
                  (fused_score ? "evaluate_splits_screened_subtracted_gain_stats_score_list_simd_missing_native"
                               : "evaluate_splits_screened_subtracted_gain_stats_list_simd_missing_native"));
          command.dispatch_indirect(list_k,
                                    {current_hist, scales_, data_.cuts, data_.cut_counts, data_.cut_minima,
                                     monotone_buffer_, active_bounds, allowed, candidates, data_.categorical,
                                     level_compact_gains ? cand_gains : unused, unused, unused, current.sums, split_params,
                                     other_hist, subtraction, node_cut, screen_counters, selected_splits,
                                     eval_nodes},
                                    screen, evaluate_args, {32, 1, 1});
        }
      } else if (depth_legacy_fused) {
        bool level_unified_post = use_control_block && fused_post_mode != 0;
        bool direct_single_tg = level_unified_post && (fused_post_mode >= 2);
        ScreenParams screen{(1u << depth) - 1, static_cast<u32>(node_cutoff), 0u,
                            static_cast<u32>(inherit_parent)};
        if (emit_bin_cut && (data_.quantized_dense || direct_single_tg)) screen.inherit |= kScreenBinCut;
        any_simd_level = any_simd_level || level_simd(depth);
        command.set_coalescing(true);
        auto& cur_nz_mask = nz_mask[depth & 1u];
        auto& par_nz_mask = nz_mask[(depth & 1u) ^ 1u];
        auto& cur_nz_valid = nz_valid[depth & 1u];
        auto& par_nz_valid = nz_valid[(depth & 1u) ^ 1u];
        if (!plan_fused_during_partition)
          command.dispatch_indirect("plan_histograms_fused_eval",
                                    {segments, current.counts, current.offsets, parent_indices,
                                     histogram_tasks, subtraction, hist_args, fill_nodes, subtract_args,
                                     fused_tasks, plan_hist_args, eval_nodes, evaluate_args,
                                     fused_state, node_sync, node_fused, cur_nz_valid,
                                     partition_params, histogram_params, current.sums, scales_, split_params},
                                    fused_plan_arg, scan_args, {64, 1, 1});
        char const* fused_k = use_w8_term ? "histogram_and_screen_w8_packed_unit_term" :
            use_w4_mask_clean ? "histogram_and_screen_w4_packed_mask_unit_term_clean" :
            !data_.quantized_dense ?
            (terminal_level ? "histogram_and_screen_w4_packed_mask_unit_term"
                            : "histogram_and_screen_w4_packed_mask_unit") :
            skip_first_bin ?
            (terminal_level ? "histogram_and_screen_w4_packed_skip_z_term"
                            : "histogram_and_screen_w4_packed_skip_z") :
            unit_hessian ?
            (terminal_level ? "histogram_and_screen_w4_packed_unit_term"
                            : "histogram_and_screen_w4_packed_unit") :
            (terminal_level ? "histogram_and_screen_w4_packed_term"
                            : "histogram_and_screen_w4_packed");
        FusedHistEvalParams fp{histogram_params_value, screen, surv_cap, scored_cap,
                               fused_max_rows, depth == fused_min_depth ? 1u : 0u};
        if (terminal_level) fp.hp.tasks |= kHistogramPairSlots;
        if (gradient_codes_) fp.hp.tasks |= kHistogramGradientCodes;
        if (source_codes) fp.hp.tasks |= kHistogramOrderedCodes;
        bool hist_use_ord = use_ordered_grad && ord_grad_mode >= 2u && depth >= 1u;
        if (hist_use_ord) fp.hp.tasks |= kHistogramOrderedGrad;
        command.dispatch_indirect(fused_k,
                                  {histogram_bins, rows_, hist_use_ord ? ordered_grad : gradient_, scales_, fused_tasks,
                                   current_hist, other_hist, data_.cut_counts, allowed,
                                   current.sums, node_cut, fused_state, survivors, exact_pairs, split_params,
                                   par_nz_mask, par_nz_valid, cur_nz_mask, current.counts,
                                   source_codes ? ranks_ : gradient_codes_ ? gradient_codes_ : unused},
                                  fp, plan_hist_args, {use_w8_term ? w8_term_threads : 256u, 1, 1});
        if (!direct_single_tg) {
          command.dispatch_indirect(fused_score ? "score_screened_survivors_score" : "score_screened_survivors_stats",
                                    {survivors, fused_state, scales_, data_.cuts, data_.cut_minima,
                                     monotone_buffer_, active_bounds, current.sums, node_cut,
                                     selected_splits, scored_splits, scored_meta, node_sync, split_params},
                                    fp, surv_args, {64, 1, 1});
          command.dispatch_indirect(fused_score ? "evaluate_exact_pairs_score" : "evaluate_exact_pairs_stats",
                                    {current_hist, scales_, data_.cuts, data_.cut_counts, data_.cut_minima,
                                     monotone_buffer_, active_bounds, current.sums, node_cut,
                                     selected_splits, exact_pairs, fused_state, scored_splits, scored_meta,
                                     node_sync, split_params, other_hist, subtraction},
                                    fp, exact_args, {32, 1, 1});
        }
        if (level_need_fallback) {
          // Multi-tile or non-clean-cert fallback pairs (0 threadgroups when all pairs fused).
          auto fallback = histogram_params_value;
          if (terminal_level) fallback.tasks |= kHistogramPairSlots;
          if (hist_use_ord) fallback.tasks |= kHistogramOrderedGrad;
          command.dispatch_indirect("fill_histogram_built_list",
                                    {current.histogram, fill_nodes}, fallback, subtract_args);
          auto fb_legacy_k = tiled_hist_variant(selected_histogram_kernel, false, hist_use_ord);
          command.dispatch_indirect(fb_legacy_k,
                                    {histogram_bins, rows_, hist_use_ord ? ordered_grad : gradient_, scales_, histogram_tasks,
                                     current.histogram, skip_first_bin ? current.sums : unused},
                                    fallback, hist_args, {histogram_threads, 1, 1});
          char const* list_k = data_.quantized_dense ?
              (terminal_level ?
                  (fused_score ? "evaluate_splits_screened_terminal_gain_stats_score_list_simd_native"
                               : "evaluate_splits_screened_terminal_gain_stats_list_simd_native") :
                  (fused_score ? "evaluate_splits_screened_subtracted_gain_stats_score_list_simd_native"
                               : "evaluate_splits_screened_subtracted_gain_stats_list_simd_native")) :
              (terminal_level ?
                  (fused_score ? "evaluate_splits_screened_terminal_gain_stats_score_list_simd_missing_native"
                               : "evaluate_splits_screened_terminal_gain_stats_list_simd_missing_native") :
                  (fused_score ? "evaluate_splits_screened_subtracted_gain_stats_score_list_simd_missing_native"
                               : "evaluate_splits_screened_subtracted_gain_stats_list_simd_missing_native"));
          command.dispatch_indirect(list_k,
                                    {current_hist, scales_, data_.cuts, data_.cut_counts, data_.cut_minima,
                                     monotone_buffer_, active_bounds, allowed, candidates, data_.categorical,
                                     unused, unused, unused, current.sums, split_params,
                                     other_hist, subtraction, node_cut, screen_counters, selected_splits,
                                     eval_nodes},
                                    screen, evaluate_args, {32, 1, 1});
        }
        if (level_unified_post) {
          dispatch_unified_post(fp, direct_single_tg, !level_need_fallback);
          command.set_coalescing(coalesce_);
          continue;
        }
        char const* sel_k = fused_score ?
            (deferred_statistics ? "select_splits_fused_score_deferred" : "select_splits_fused_score") :
            (deferred_statistics ? "select_splits_fused_stats_deferred" : "select_splits_fused_stats");
        command.dispatch_indirect(sel_k,
                                  {candidates, best, scales_, active_bounds, current.sums,
                                   selected_splits, scored_splits, scored_meta, node_sync,
                                   node_fused, split_params},
                                  screen, select_args, {32, 1, 1});
        command.set_coalescing(coalesce_);
      } else {
      auto hp_level = hp_;
      if (terminal_level) hp_level.tasks |= kHistogramPairSlots;
      if (!depth && root_width) {
        // Each lane group owns a complete bin, including empty and
        // missing slots. Only extra chunks need atomic accumulation.
        command.dispatch("histogram_csr_root_" + std::to_string(root_width),
                         {root_bins.offsets, root_bins.rows, gradient_, current.histogram}, hp_level,
                         {div_up(root_slots * root_width, 256), hp_.padding1, 1});
        if (root_bins.chunk_count) {
          auto params = hp_level;
          params.tasks = root_bins.chunk_count;
          command.dispatch("histogram_csr_root_chunks",
                           {root_bins.offsets, root_bins.rows, root_bins.chunks, gradient_, current.histogram},
                           params, {div_up(root_bins.chunk_count, 8), hp_.padding1, 1});
        }
        if (csr_masked)
          command.dispatch("histogram_csr_root_mask",
                           {root_bins.offsets, current.bin_mask}, hp_level,
                           {data_.cols, 1, 1}, {32, 1, 1});
      } else if (depth || !has_root_hist) {
        HistParams hp_csr = hp_level;
        if (implicit_totals) hp_csr.tasks |= kHistogramImplicitTotal;
        if (!depth && direct_root) {
          // The range, tile order and grid size are known before encoding.
          // A single owner overwrites its complete slice, including zeros.
          if (data_.rows > rows_per_tile_) {
            u64 bytes = histogram_words_ * sizeof(u32);
            command.dispatch("fill_zero", {current.histogram}, bytes,
                             {std::min<std::size_t>(div_up(bytes, 4096), 65535), 1, 1});
          }
        } else if (depth && fuse_plan_fill) {
          if (!plan_during_partition)
            command.dispatch_indirect("plan_histograms_from_partition",
                                      {segments, current.counts, current.offsets, parent_indices,
                                       histogram_tasks, subtraction, hist_args, fill_nodes, subtract_args,
                                       partition_params, histogram_params}, nullptr, 0, scan_args, {64, 1, 1});
          if (csr_masked)
            command.dispatch_indirect("histogram_csr_clear_masked",
                                      {current.histogram, fill_nodes, current.bin_mask},
                                      hp_csr, subtract_args, {32, 1, 1});
          else if (!(elide_fill_min_depth && depth >= elide_fill_min_depth)) {
            if (level_dyn_u64) {
              command.dispatch_indirect("fill_histogram_built_list",
                                        {current.histogram, fill_nodes}, hp_level, fill_16b_grid);
              command.dispatch_indirect("fill_histogram_built_list_u64",
                                        {current.histogram, fill_nodes}, hp_level, fill_u64_grid);
            } else {
              command.dispatch_indirect("fill_histogram_built_list",
                                        {current.histogram, fill_nodes}, hp_level, subtract_args);
            }
          }
          if (sparse_pipeline_ && !implicit_totals)
            command.dispatch("fill_zero", {node_totals}, static_cast<u64>(node_totals.size()), {1, 1, 1});
        } else {
          if (csr_masked && !depth)
            command.dispatch("histogram_csr_clear_masked",
                             {current.histogram, csr_zero_node, current.bin_mask},
                             hp_csr, {data_.cols, 1, 1}, {32, 1, 1});
          else if (depth && histogram_clear_built)
            command.dispatch_indirect("fill_histogram_built", {current.histogram, current.counts, histogram_params},
                                      hp_, evaluate_args);
          else
            command.dispatch_indirect("fill_zero", {current.histogram, zero_bytes}, nullptr, 0, zero_args);
          if (sparse_pipeline_ && !implicit_totals)
            command.dispatch("fill_zero", {node_totals}, static_cast<u64>(node_totals.size()), {1, 1, 1});
          command.dispatch_indirect("plan_histograms", {current.counts, current.offsets, parent_indices,
                                    histogram_tasks, subtraction, hist_args, histogram_params}, nullptr, 0,
                                    plan_hist_args, {64, 1, 1});
        }
        auto const& histogram_kernel_name = depth && histogram_present ? present_histogram_kernel : selected_histogram_kernel;
        if (sparse_pipeline_) {
          if (csr_masked)
            command.dispatch_indirect("histogram_csr_rows_masked",
                                      {data_.sparse_->csr_row_ptr, data_.sparse_->csr_col_idx, data_.sparse_->csr_bins,
                                       rows_, gradient_, histogram_tasks, current.histogram, node_totals, current.bin_mask},
                                      hp_csr, hist_args);
          else
            command.dispatch_indirect(csr_histogram_kernel(),
                                      {data_.sparse_->csr_row_ptr, data_.sparse_->csr_col_idx, data_.sparse_->csr_bins,
                                       rows_, gradient_, histogram_tasks, current.histogram, node_totals},
                                      hp_csr, hist_args);
          if (!implicit_totals) {
            SparseParams sp_csr{data_.rows, data_.cols, data_.sparse_->nnz, data_.histogram_bins,
                                kNaN, 0, static_cast<u32>(depth > 0), targets_};
            command.dispatch_indirect("histogram_csr_finalize_missing",
                                      {current.histogram, node_totals, data_.cut_counts, current.counts},
                                      sp_csr, evaluate_args, {32, 1, 1});
          }
        } else if (tiled) {
          HistParams hp_cur = histogram_params_value;
          if (terminal_level) hp_cur.tasks |= kHistogramPairSlots;
          if (!depth && skip_first_bin) hp_cur.tasks |= kHistogramRootDepth;
          bool hist_use_ord = use_ordered_grad && ord_grad_mode >= 2u && depth >= 1u;
          if (hist_use_ord) hp_cur.tasks |= kHistogramOrderedGrad;
          std::initializer_list<Buffer> inputs{histogram_bins, rows_, hist_use_ord ? ordered_grad : gradient_,
                                               scales_, histogram_tasks,
                                               current.histogram, skip_first_bin ? current.sums : unused};
          if (!depth && direct_root) {
            hp_cur.tasks |= kHistogramDirectRoot;
            hp_cur.padding1 = rows_per_tile_;
            auto grid = div_up(data_.rows, rows_per_tile_) * div_up(data_.cols, features_per_group_);
            command.dispatch(histogram_kernel_name, inputs, hp_cur, {grid, 1, 1}, {histogram_threads, 1, 1});
          } else if (level_dyn_u64) {
            auto k16 = tiled_hist_variant(histogram_kernel_name, false, hist_use_ord);
            auto k8 = tiled_hist_variant(histogram_kernel_name, true, hist_use_ord);
            command.dispatch_indirect(k16, inputs, hp_cur, hist_16b_grid, {histogram_threads, 1, 1});
            command.dispatch_indirect(k8, inputs, hp_cur, hist_u64_grid, {histogram_threads, 1, 1});
          } else {
            auto k16 = tiled_hist_variant(histogram_kernel_name, false, hist_use_ord);
            command.dispatch_indirect(k16, inputs, hp_cur, hist_args, {histogram_threads, 1, 1});
          }
        } else
          command.dispatch_indirect(histogram_kernel_name, {data_.bins, rows_, gradient_, scales_, histogram_tasks,
                                    current.histogram}, hp_, hist_args);
      }
      if (depth && !fused_subtraction)
        command.dispatch_indirect("subtract_histograms", {other_hist, subtraction, current_hist},
                                  hp_, subtract_args);
      ScreenParams screen{(1u << depth) - 1, static_cast<u32>(node_cutoff), static_cast<u32>(screening_stats),
                          static_cast<u32>(inherit_parent && depth)};
      if (implicit_totals) screen.inherit |= kScreenCsrMissing;
      if (terminal_level) screen.inherit |= kScreenPairSlots;
      if (emit_bin_cut) screen.inherit |= kScreenBinCut;
      if (level_compact_gains) screen.inherit |= kScreenCompactGains;
      bool simd_level = split_screening && depth && fused_subtraction && level_simd(depth);
      any_simd_level = any_simd_level || simd_level || (!depth && root_screening && level_simd(0));
      auto const& num_allowed = has_categories_ ? allowed_num : allowed;
      bool has_numeric_cols = !has_categories_ || num_cat_cols < data_.cols;
      std::size_t level_pairs = checked_product(std::min<std::size_t>(std::size_t{1} << depth, capacity_nodes()),
                                                data_.cols);
      bool depth_zero_b64 = depth >= 1 && zero_b64_eligible &&
                            (csr_masked || level_pairs >= zero_b64_min_pairs);
      if (depth_zero_b64) {
        bool terminal = terminal_histogram_elision && depth + 1 == max_depth_;
        bool direct_single_tg = zero_b64_post_mode >= 2;
        ScreenParams level_screen{(1u << depth) - 1, static_cast<u32>(node_cutoff), surv_cap,
                                  static_cast<u32>(inherit_parent)};
        if (implicit_totals) level_screen.inherit |= kScreenCsrMissing;
        if (terminal_level) level_screen.inherit |= kScreenPairSlots;
        if (terminal) level_screen.inherit |= kScreenTerminalSub;
        if (simd_level && simd_pair_threshold) level_screen.inherit |= 2u;
        if (emit_bin_cut && (data_.quantized_dense || direct_single_tg))
          level_screen.inherit |= kScreenBinCut;
        if (csr_masked) {
          char const* kernel = terminal ? "screen_splits_terminal_csr_masked"
                                        : "screen_splits_subtracted_csr_masked";
          command.dispatch_indirect(kernel,
                                    {current_hist, scales_, data_.cut_counts, monotone_buffer_,
                                     active_bounds, num_allowed, current.sums, split_params,
                                     other_hist, subtraction, node_cut, fused_state, survivors,
                                     exact_pairs, current.bin_mask, other.bin_mask},
                                    level_screen, evaluate_args, {32u, 1, 1});
        } else {
          char const* kernel = data_.quantized_dense ?
              (terminal ? "screen_splits_terminal_simd_native"
                        : "screen_splits_subtracted_simd_native") :
              (terminal ? "screen_splits_terminal_simd_missing_native"
                        : "screen_splits_subtracted_simd_missing_native");
          command.dispatch_indirect(kernel,
                                    {current_hist, scales_, data_.cut_counts, monotone_buffer_,
                                     active_bounds, num_allowed, current.sums, split_params,
                                     other_hist, subtraction, node_cut, fused_state, survivors,
                                     exact_pairs},
                                    level_screen, evaluate_args, {32u, 1, 1});
        }
        FusedHistEvalParams fp{histogram_params_value, level_screen, surv_cap, scored_cap, 0u, 0u};
        if (terminal_level) fp.hp.tasks |= kHistogramPairSlots;
        if (!direct_single_tg) {
          command.dispatch_indirect(fused_score ? "score_screened_survivors_score" : "score_screened_survivors_stats",
                                    {survivors, fused_state, scales_, data_.cuts, data_.cut_minima,
                                     monotone_buffer_, active_bounds, current.sums, node_cut,
                                     selected_splits, scored_splits, scored_meta, node_sync, split_params},
                                    fp, surv_args, {64, 1, 1});
          command.dispatch_indirect(fused_score ? "evaluate_exact_pairs_score" : "evaluate_exact_pairs_stats",
                                    {current_hist, scales_, data_.cuts, data_.cut_counts, data_.cut_minima,
                                     monotone_buffer_, active_bounds, current.sums, node_cut,
                                     selected_splits, exact_pairs, fused_state, scored_splits, scored_meta,
                                     node_sync, split_params, other_hist, subtraction},
                                    fp, exact_args, {32, 1, 1});
        }
        dispatch_unified_post(fp, direct_single_tg, /*no_fallback=*/true);
        continue;
      }
      if (level_concurrent_cat) command.begin_concurrent("evaluate_splits [concurrent num+cat]");
      if (has_numeric_cols) {
      if (depth && fused_subtraction && split_screening) {
        ScreenParams level_screen = screen;
        bool use_mw128 = !csr_masked && mw128_min_depth != 0u && depth >= mw128_min_depth;
        if ((simd_level && simd_pair_threshold) || use_mw128) level_screen.inherit |= 2u;
        bool terminal = terminal_histogram_elision && depth + 1 == max_depth_;
        if (csr_masked) {
          char const* kernel = terminal ? "evaluate_splits_screened_terminal_csr_masked"
                                        : "evaluate_splits_screened_subtracted_csr_masked";
          command.dispatch_indirect(kernel,
                                    {current_hist, scales_, data_.cuts, data_.cut_counts, data_.cut_minima,
                                     monotone_buffer_, active_bounds, num_allowed, candidates, data_.categorical,
                                     level_compact_gains ? cand_gains : unused, unused, unused, current.sums, split_params,
                                     other_hist, subtraction, node_cut, screen_counters, selected_splits,
                                     current.bin_mask, other.bin_mask},
                                    level_screen, evaluate_args, {32u, 1, 1});
        } else {
          bool shallow128 = !use_mw128 && use_shallow128(depth, simd_level, terminal && pair_slots);
          if (!use_mw128 && shallow_node_major && simd_pair_threshold) level_screen.inherit |= 2u;
          auto kernel = screened_kernel(terminal, fast_stats, fused_score, simd_level, native_bounds, shallow128);
          if (use_mw128) {
            kernel = data_.quantized_dense
                ? (terminal ? "evaluate_splits_screened_terminal_gain_stats_score_simd_native_mw128"
                            : "evaluate_splits_screened_subtracted_gain_stats_score_simd_native_mw128")
                : (terminal ? "evaluate_splits_screened_terminal_gain_stats_score_simd_missing_native_mw128"
                            : "evaluate_splits_screened_subtracted_gain_stats_score_simd_missing_native_mw128");
          } else if (implicit_totals && simd_level && fused_score && native_bounds && hp_.bins > 64) {
            kernel = terminal ? "evaluate_splits_screened_terminal_csr" : "evaluate_splits_screened_subtracted_csr";
          }
          std::initializer_list<Buffer> split_bufs{
              current_hist, scales_, data_.cuts, data_.cut_counts, data_.cut_minima,
              monotone_buffer_, active_bounds, num_allowed, candidates, data_.categorical,
              level_compact_gains ? cand_gains : unused, unused, unused, current.sums, split_params,
              other_hist, subtraction, node_cut, screen_counters, selected_splits};
          u32 thr16 = use_mw128 ? 128u : (simd_level ? 32u : shallow128 ? 128u : 256u);
          if (level_dyn_u64) {
            u32 thr8 = use_mw128 ? 128u : 32u;
            command.dispatch_indirect(kernel, split_bufs, level_screen, split_16b_grid, {thr16, 1, 1});
            if (depth == u64_min_depth)
              command.dispatch_indirect(split_u64_kernel(terminal, fused_score, data_.quantized_dense, true, use_mw128),
                                        split_bufs, level_screen, split_u64_from_u16_grid, {thr8, 1, 1});
            else
              command.dispatch_indirect(split_u64_kernel(terminal, fused_score, data_.quantized_dense, false, use_mw128),
                                        split_bufs, level_screen, split_u64_grid, {thr8, 1, 1});
          } else {
            command.dispatch_indirect(kernel, split_bufs, level_screen, evaluate_args, {thr16, 1, 1});
          }
        }
      }
      else if (depth && fused_subtraction)
        command.dispatch_indirect(terminal_histogram_elision && depth + 1 == max_depth_ ?
                                      terminal_split_kernel : fused_split_kernel,
                                  {current_hist, scales_, data_.cuts, data_.cut_counts, data_.cut_minima,
                                   monotone_buffer_, active_bounds, num_allowed, candidates, data_.categorical,
                                   unused, unused, unused, current.sums, split_params,
                                   other_hist, subtraction}, nullptr, 0, evaluate_args,
                                  {parallel_split_groups ? 256u : 32u, 1, 1});
      else if (!depth && root_screening && root_cut)
        command.dispatch_indirect(parallel_root_kernel,
                                  {current_hist, scales_, data_.cuts, data_.cut_counts, data_.cut_minima,
                                   monotone_buffer_, active_bounds, num_allowed, candidates, data_.categorical,
                                   level_compact_gains ? cand_gains : unused, unused, unused, current.sums, split_params,
                                   screen_counters, node_cut},
                                  screen, evaluate_args, {level_simd(0) ? 32u : root_shallow128 ? 128u : 256u, 1, 1});
      else if (!depth && root_screening)
        command.dispatch_indirect(parallel_root_kernel,
                                  {current_hist, scales_, data_.cuts, data_.cut_counts, data_.cut_minima,
                                   monotone_buffer_, active_bounds, num_allowed, candidates, data_.categorical,
                                   level_compact_gains ? cand_gains : unused, unused, unused, current.sums, split_params, screen_counters},
                                  screen, evaluate_args, {level_simd(0) ? 32u : root_shallow128 ? 128u : 256u, 1, 1});
      else
        command.dispatch_indirect(!depth && parallel_root ?
                                  parallel_root_kernel :
                                  split_kernel(),
                                  {current_hist, scales_, data_.cuts, data_.cut_counts, data_.cut_minima,
                                   monotone_buffer_, active_bounds, num_allowed, candidates, data_.categorical,
                                   unused, unused, unused, current.sums, split_params},
                                  nullptr, 0, evaluate_args, {!depth && parallel_root ? 256u : parallel_splits_ ? 32u : 64u, 1, 1});
      }
      if (has_categories_) {
        bool terminal = terminal_histogram_elision && depth + 1 == max_depth_;
        ScreenParams cat_screen = screen;
        if (level_concurrent_cat) cat_screen.inherit |= kScreenCatConcurrent;
        auto const& cat_out = level_concurrent_cat ? cat_candidates : candidates;
        if (has_cat_onehot) {
          char const* cat_k = !depth ?
              (data_.quantized_dense ? "evaluate_splits_cat_onehot_root_dense" : "evaluate_splits_cat_onehot_root_missing") :
              terminal ?
              (data_.quantized_dense ? "evaluate_splits_cat_onehot_terminal_dense" : "evaluate_splits_cat_onehot_terminal_missing") :
              (data_.quantized_dense ? "evaluate_splits_cat_onehot_subtracted_dense" : "evaluate_splits_cat_onehot_subtracted_missing");
          command.dispatch_indirect(cat_k,
                                    {current_hist, scales_, data_.cuts, data_.cut_counts,
                                     monotone_buffer_, active_bounds, allowed, cat_out, cand_categories,
                                     current.sums, cat_features_buf, split_params, other_hist, subtraction, node_cut,
                                     selected_splits},
                                    cat_screen, cat_evaluate_args, {32, 1, 1});
        }
        if (has_cat_part) {
          char const* cat_k = !depth ?
              (data_.quantized_dense ? "evaluate_splits_cat_part_root_dense" : "evaluate_splits_cat_part_root_missing") :
              terminal ?
              (data_.quantized_dense ? "evaluate_splits_cat_part_terminal_dense" : "evaluate_splits_cat_part_terminal_missing") :
              (data_.quantized_dense ? "evaluate_splits_cat_part_subtracted_dense" : "evaluate_splits_cat_part_subtracted_missing");
          command.dispatch_indirect(cat_k,
                                    {current_hist, scales_, data_.cuts, data_.cut_counts,
                                     monotone_buffer_, active_bounds, allowed, cat_out, cand_categories,
                                     current.sums, cat_features_buf, split_params, other_hist, subtraction, node_cut,
                                     selected_splits},
                                    cat_screen, cat_evaluate_args, {256, 1, 1});
        }
      }
      if (level_concurrent_cat) command.end_concurrent();
      }
      if (!depth_legacy_fused && !fuse_select_apply && !fuse_dense_root) {
      if (!depth && data_.quantized_dense)
        command.dispatch_indirect("select_dense_root_split", {candidates, best, scales_, active_bounds,
                                  current_hist, data_.cut_counts, data_.cuts, data_.cut_minima,
                                  split_params}, nullptr, 0, select_args);
      else if (parallel_select && deferred_statistics && level_compact_gains &&
               (multi_tg_select || data_.cols >= 256u))
        command.dispatch_indirect("select_splits_wide_deferred_compact",
                                  {candidates, best, scales_, active_bounds, cand_gains, split_params},
                                  nullptr, 0, select_args,
                                  {std::clamp<std::size_t>(select_wide_threads, 32u, 512u), 1, 1});
      else if (parallel_select && deferred_statistics && level_compact_gains)
        command.dispatch_indirect("select_splits_simd_deferred_compact",
                                  {candidates, best, scales_, active_bounds, cand_gains, split_params},
                                  nullptr, 0, select_args, {32, 1, 1});
      else if (parallel_select)
        command.dispatch_indirect(deferred_statistics ? "select_splits_simd_deferred" : "select_splits_simd",
                                  {candidates, best, scales_, active_bounds, split_params},
                                  nullptr, 0, select_args, {32, 1, 1});
      else
        command.dispatch_indirect("select_splits", {candidates, best, scales_, active_bounds, split_params},
                                  nullptr, 0, select_args, {64, 1, 1});
      }
      bool plan_next = controller_plans(depth);
      bool plan_next_tasks = plan_next && inline_csr_partitions;
      bool select_block_ok = (1u << depth) <= kTreeSelectSlots;
      bool do_terminal_emit = fuse_terminal_emit && depth + 1u == max_depth_;
      if (fuse_dense_root) {
        auto driver = p;
        if (plan_next) driver.control_flags |= kTreeDriverPlanPartitions;
        if (level_compact_gains) driver.control_flags |= kTreeDriverCompactGains;
        if (level_concurrent_cat) driver.control_flags |= kTreeDriverCatSeparate;
        command.dispatch("tree_driver_select_dense_root_apply_prepare_block",
                         {state, current.ids, candidates, current.counts, current.offsets,
                          history, flags, other.ids, other.sums, selected_splits,
                          plan_next ? other.counts : selected_counts, plan_next ? block_counts : selected_offsets,
                          plan_next ? segments : selected_children, parent_indices, ctrl_block,
                          data_.cuts, data_.cut_counts, level_compact_gains ? cand_gains : unused,
                          has_categories_ ? cand_categories : unused,
                          has_categories_ ? history_categories : unused,
                          scales_, active_bounds, current_hist, data_.cut_minima,
                          level_concurrent_cat ? cat_candidates : candidates,
                          level_concurrent_cat ? cat_features_buf : unused},
                         driver, {1, 1, 1}, {32, 1, 1});
      } else if (do_terminal_emit && fuse_select_apply) {
        auto driver = p;
        if (!fuse_select_apply) driver.control_flags |= kTreeDriverPreselected;
        if (fuse_select_apply && level_compact_gains) driver.control_flags |= kTreeDriverCompactGains;
        bool use_wide = fuse_select_apply && data_.cols >= 128u;
        bool use_cat = fuse_select_apply && level_concurrent_cat;
        if (use_cat) driver.control_flags |= kTreeDriverCatSeparate;
        auto base_emit_thr = std::min<std::size_t>(
            256u, std::max<std::size_t>(div_up(node_capacity, 32u) * 32u,
                                         (std::size_t{1} << depth) * 32u));
        auto wide_sel_thr = use_wide
            ? std::min<std::size_t>(1024u, std::max<std::size_t>(256u, (std::size_t{1} << depth) * 32u))
            : base_emit_thr;
        auto emit_threads = std::max(base_emit_thr, wide_sel_thr);
        if (!use_wide && !use_cat) {
          command.dispatch("tree_driver_select_apply_emit_block",
                           {state, current.ids, fuse_select_apply ? candidates : best,
                            history, flags, emit_nodes, emit_meta, scales_,
                            data_.cuts ? data_.cuts : unused, data_.cut_counts ? data_.cut_counts : unused,
                            emit_bins ? emit_bin_nodes : unused,
                            (fuse_select_apply && level_compact_gains) ? cand_gains : unused,
                            has_categories_ ? cand_categories : unused,
                            has_categories_ ? history_categories : unused,
                            has_categories_ ? emit_categories : unused},
                           TreeDriverEmitParams{driver, emit_params}, {1, 1, 1}, {emit_threads, 1, 1});
        } else {
          char const* ek = (use_wide && use_cat) ? "tree_driver_select_apply_emit_block_wide_cat"
                         : use_wide ? "tree_driver_select_apply_emit_block_wide"
                         : "tree_driver_select_apply_emit_block_cat";
          command.dispatch(ek,
                           {state, current.ids, fuse_select_apply ? candidates : best,
                            history, flags, emit_nodes, emit_meta, scales_,
                            data_.cuts ? data_.cuts : unused, data_.cut_counts ? data_.cut_counts : unused,
                            emit_bins ? emit_bin_nodes : unused,
                            (fuse_select_apply && level_compact_gains) ? cand_gains : unused,
                            has_categories_ ? cand_categories : unused,
                            has_categories_ ? history_categories : unused,
                            has_categories_ ? emit_categories : unused,
                            use_cat ? cat_candidates : candidates,
                            use_cat ? cat_features_buf : unused},
                           TreeDriverEmitParams{driver, emit_params}, {1, 1, 1}, {emit_threads, 1, 1});
        }
        emitted_in_loop = true;
      } else if (do_terminal_emit) {
        auto emit_threads = std::min<std::size_t>(256u, div_up(node_capacity, 32u) * 32u);
        command.dispatch("tree_driver_apply_emit_block",
                         {state, current.ids, best, history, flags, emit_nodes, emit_meta, scales_,
                          data_.cuts ? data_.cuts : unused, data_.cut_counts ? data_.cut_counts : unused,
                          emit_bins ? emit_bin_nodes : unused,
                          has_categories_ ? cand_categories : unused,
                          has_categories_ ? history_categories : unused,
                          has_categories_ ? emit_categories : unused},
                         TreeDriverEmitParams{p, emit_params}, {1, 1, 1}, {emit_threads, 1, 1});
        emitted_in_loop = true;
      } else if (fuse_select_apply || (plan_next && select_block_ok)) {
        bool use_wide = fuse_select_apply && data_.cols >= 128u;
        bool use_cat = fuse_select_apply && level_concurrent_cat;
        auto sel_threads = use_wide
            ? std::min<std::size_t>(1024u, std::max<std::size_t>(256u, (std::size_t{1} << depth) * 64u))
            : std::min<std::size_t>(512u, std::max<std::size_t>(32u, (std::size_t{1} << depth) * 32u));
        auto driver = p;
        if (plan_next) driver.control_flags |= kTreeDriverPlanPartitions;
        if (plan_next_tasks) driver.control_flags |= kTreeDriverPlanPartitionTasks;
        if (!fuse_select_apply) driver.control_flags |= kTreeDriverPreselected;
        if (fuse_select_apply && level_compact_gains) driver.control_flags |= kTreeDriverCompactGains;
        if (use_cat) driver.control_flags |= kTreeDriverCatSeparate;
        auto const& plan_slot11 = plan_next ? (plan_next_tasks ? partition_tasks : block_counts) : selected_offsets;
        if (use_control_block) {
          bool next_dyn_u64 = dynamic_u64 && (depth + 1u >= u64_min_depth);
          if (!use_wide && !use_cat && !next_dyn_u64 && !plan_next_tasks) {
            command.dispatch("tree_driver_select_apply_prepare_block",
                             {state, current.ids, fuse_select_apply ? candidates : best, current.counts, current.offsets,
                             history, flags, other.ids, other.sums, selected_splits,
                             plan_next ? other.counts : selected_counts, plan_slot11,
                             plan_next ? segments : selected_children, parent_indices, ctrl_block,
                             data_.cuts ? data_.cuts : unused, data_.cut_counts ? data_.cut_counts : unused,
                             (fuse_select_apply && level_compact_gains) ? cand_gains : unused,
                             has_categories_ ? cand_categories : unused,
                             has_categories_ ? history_categories : unused},
                             driver, {1, 1, 1}, {sel_threads, 1, 1});
          } else {
            char const* sk = plan_next_tasks
                ? (use_wide ? "tree_driver_select_apply_prepare_block_wide_csr"
                            : "tree_driver_select_apply_prepare_block_csr")
                : next_dyn_u64
                ? (use_wide ? "tree_driver_select_apply_prepare_block_wide_u64"
                            : "tree_driver_select_apply_prepare_block_u64")
                : (use_wide && use_cat) ? "tree_driver_select_apply_prepare_block_wide_cat"
                : use_wide ? "tree_driver_select_apply_prepare_block_wide"
                : "tree_driver_select_apply_prepare_block_cat";
            command.dispatch(sk,
                             {state, current.ids, fuse_select_apply ? candidates : best, current.counts, current.offsets,
                             history, flags, other.ids, other.sums, selected_splits,
                             plan_next ? other.counts : selected_counts, plan_slot11,
                             plan_next ? segments : selected_children, parent_indices, ctrl_block,
                             data_.cuts ? data_.cuts : unused, data_.cut_counts ? data_.cut_counts : unused,
                             (fuse_select_apply && level_compact_gains) ? cand_gains : unused,
                             has_categories_ ? cand_categories : unused,
                             has_categories_ ? history_categories : unused, scales_,
                             use_cat ? cat_candidates : candidates,
                             use_cat ? cat_features_buf : unused},
                             driver, {1, 1, 1}, {sel_threads, 1, 1});
          }
        } else {
          command.dispatch("tree_driver_select_apply_prepare_parallel",
                           {state, current.ids, fuse_select_apply ? candidates : best, current.counts, current.offsets,
                           history, flags, other.ids, other.sums, selected_splits,
                           plan_next ? other.counts : selected_counts, plan_slot11,
                           plan_next ? segments : selected_children, parent_indices, split_params, histogram_params,
                           partition_params, parent_count, plan_hist_args, hist_args, plan_part_args, part_args,
                           scan_args, evaluate_args, select_args, subtract_args, zero_bytes, zero_args,
                           data_.cuts ? data_.cuts : unused, data_.cut_counts ? data_.cut_counts : unused},
                           driver, {1, 1, 1}, {sel_threads, 1, 1});
        }
      } else if (use_control_block) {
        auto driver = p;
        if (plan_next) driver.control_flags |= kTreeDriverPlanPartitions;
        if (plan_next_tasks) driver.control_flags |= kTreeDriverPlanPartitionTasks;
        auto const& plan_slot11 = plan_next ? (plan_next_tasks ? partition_tasks : block_counts) : selected_offsets;
        auto level_ctrl_threads = std::clamp<std::size_t>(
            std::max<std::size_t>(std::size_t{1} << depth, plan_next_tasks ? 256u : 128u), 32u, 512u);
        bool next_dyn_u64 = dynamic_u64 && (depth + 1u >= u64_min_depth);
        if (next_dyn_u64) {
          command.dispatch("tree_driver_apply_prepare_block_u64",
                           {state, current.ids, best, current.counts, current.offsets,
                           history, flags, other.ids, other.sums, selected_splits,
                           plan_next ? other.counts : selected_counts, plan_slot11,
                           plan_next ? segments : selected_children, parent_indices, ctrl_block,
                           has_categories_ ? cand_categories : unused,
                           has_categories_ ? history_categories : unused, scales_,
                           data_.cuts ? data_.cuts : unused, data_.cut_counts ? data_.cut_counts : unused},
                           driver, {1, 1, 1}, {level_ctrl_threads, 1, 1});
        } else {
          command.dispatch("tree_driver_apply_prepare_block",
                           {state, current.ids, best, current.counts, current.offsets,
                           history, flags, other.ids, other.sums, selected_splits,
                           plan_next ? other.counts : selected_counts, plan_slot11,
                           plan_next ? segments : selected_children, parent_indices, ctrl_block,
                           has_categories_ ? cand_categories : unused,
                           has_categories_ ? history_categories : unused,
                           data_.cuts ? data_.cuts : unused, data_.cut_counts ? data_.cut_counts : unused},
                           driver, {1, 1, 1}, {level_ctrl_threads, 1, 1});
        }
      } else if (control_fusion)
        command.dispatch("tree_driver_apply_prepare",
                         {state, current.ids, best, current.counts, current.offsets,
                         history, flags, other.ids, other.sums, selected_splits, selected_counts,
                         selected_offsets, selected_children, parent_indices, split_params, histogram_params,
                         partition_params, parent_count, plan_hist_args, hist_args, plan_part_args, part_args,
                         scan_args, evaluate_args, select_args, subtract_args, zero_bytes, zero_args},
                         p, {1, 1, 1}, {1, 1, 1});
      else
        command.dispatch("tree_driver_apply", {state, current.ids, best, current.counts, current.offsets,
                         history, flags, other.ids, other.sums, selected_splits, selected_counts,
                         selected_offsets, selected_children, parent_indices}, p, {1, 1, 1}, {1, 1, 1});
      if (has_monotone && depth + 1 < max_depth_)
        command.dispatch("tree_propagate_child_bounds",
                         {state, parent_indices, selected_splits, monotone_buffer_, current.bounds, other.bounds},
                         0u, {div_up(parent_capacity, 64), 1, 1}, {64, 1, 1});
    }
    // Deferred applied statistics complete the history that host replay and
    // asynchronous node emission read. Async rounds fuse this pass directly
    // into tree_emit_nodes_applied (or terminal emit), eliminating the barrier.
    if (deferred_statistics && !fuse_applied_emit)
      command.dispatch("tree_driver_applied_statistics",
                       {state, history, flags, scales_}, p,
                       {div_up(node_capacity, 64), 1, 1}, {64, 1, 1});
    // Path selections are known once encoded; only the evaluated depth
    // depends on GPU results.
    learner_.active_tuning["gpu_tree"] = 1;
    learner_.active_tuning["coalesced_encoders"] = coalesce_;
    learner_.active_tuning["tree_control_fusion"] = control_fusion;
    learner_.active_tuning["fused_subtraction"] = fused_subtraction;
    learner_.active_tuning["split_skip_empty_bins"] = fused_skip_empty_bins;
    learner_.active_tuning["fast_weight"] = fast_weight;
    learner_.active_tuning["fast_gain"] = fast_gain;
    learner_.active_tuning["fast_stats"] = fast_stats;
    learner_.active_tuning["compact_splits"] = compact_splits;
    learner_.active_tuning["parallel_root"] = parallel_root;
    learner_.active_tuning["fused_score"] = fused_score;
    learner_.active_tuning["histogram_present"] = histogram_present;
    learner_.active_tuning["histogram_compact_scratch"] = histogram_compact_scratch;
    learner_.active_tuning["histogram_clear_built"] = histogram_clear_built;
    learner_.active_tuning["histogram_schedule"] = histogram_schedule;
    learner_.active_tuning["histogram_single_owner"] = single_owner;
    learner_.active_tuning["histogram_packed_bins"] = packed_bins ? packed_request : 0;
    learner_.active_tuning["histogram_packed_mask"] = packed_mask;
    // Selection; synchronous rounds replace it with the GPU check's result.
    learner_.active_tuning["histogram_unit_hessian"] = unit_hessian;
    learner_.active_tuning["histogram_i32"] = tiled && cert_i32;
    learner_.active_tuning["histogram_first_bin"] = first_bin;
    learner_.active_tuning["histogram_skip_first_bin"] = skip_first_bin;
    learner_.active_tuning["histogram_rows"] = rows_per_tile_;
    learner_.active_tuning["terminal_histogram_elision"] = terminal_histogram_elision;
    learner_.active_tuning["parallel_select"] = parallel_select;
    learner_.active_tuning["deferred_parent_statistics"] = deferred_statistics;
    learner_.active_tuning["parallel_tree_control"] = parallel_control;
    learner_.active_tuning["parallel_partition_plan"] = parallel_plan;
    learner_.active_tuning["partition_single_pass"] = single_pass;
    learner_.active_tuning["partition_bin_predicate"] = bin_predicate;
    learner_.active_tuning["split_screening"] = split_screening;
    learner_.active_tuning["root_screening"] = root_screening;
    learner_.active_tuning["partition_plan_fusion"] = partition_plan;
    learner_.active_tuning["fused_hist_eval"] = fused_hist_eval && fused_min_depth < max_depth_;
    learner_.active_tuning["direct_fused_hist_eval"] = direct_fused_active && fused_min_depth < max_depth_;
    learner_.active_tuning["ordered_grad"] = use_ordered_grad ? ord_grad_mode : 0u;
    learner_.active_tuning["dynamic_u64"] = dynamic_u64 ? dynamic_u64_mode : 0u;
    learner_.active_tuning["split_mw128"] = mw128_min_depth != 0u;
    learner_.active_tuning["csr_implicit_total"] = implicit_totals;
    learner_.active_tuning["csr_root_lanes"] = root_width;
    learner_.active_tuning["csr_root_chunks"] = root_bins.chunk_count;
    learner_.active_tuning["csr_partition_index"] = static_cast<bool>(csr_index);
    learner_.active_tuning["histogram_direct_root"] = direct_root;
    learner_.active_tuning["partition_identity_rows"] = identity_rows;
    learner_.active_tuning["partition_inline"] = inline_partitions || inline_csr_partitions;
    learner_.active_tuning["split_shallow128"] = shallow128_mode;
    learner_.active_tuning["direct_fused_w4_unit"] = direct_fused_active && direct_fused_w4_unit;
    learner_.active_tuning["split_node_cutoff"] = node_cutoff;
    learner_.active_tuning["split_inherit_parent"] = inherit_parent;
    learner_.active_tuning["split_simd_tier"] = any_simd_level;
    learner_.active_tuning["split_threads"] = parallel_split_groups ? 256 : 32;
    learner_.active_tuning["gpu_tree_scratch_bytes"] = scratch_bytes;
    learner_.active_tuning["terminal_histogram_pairs"] = pair_slots;
    learner_.active_tuning["gpu_row_init"] = gpu_row_init_;
    learner_.active_tuning["replay_path_elision"] = path_elision_;
    learner_.active_tuning["tree_buffer_requests"] = workspace_.requests;
    learner_.active_tuning["tree_buffer_allocations"] = workspace_.allocations;
    GpuTreeRound round{state, flags, history, {}, {}, eta_, tree_.group, tree_.round, node_capacity,
                       async_round_ ? async_round_->batch_index : 0u, !path_elision_};
    if (has_categories_) round.history_categories = history_categories;
    if (batched_sync) {
      round.emit_nodes = false;
      round.unit_mismatch = unit_hessian ? scales_ : Buffer{};
      round.unit_groups = learner_.groups;
      round.screen_counters = screening_stats ? screen_counters : Buffer{};
      learner_.active_tuning["tree_encoders"] += static_cast<u32>(command.encoder_count() - encoders_before);
      *async_round_ = std::move(round);
      return {};
    }
    if (async_round_) {
      // The next round's margin update reads this table on the GPU. The
      // learner replays the same history and compares before publishing.
      round.unit_mismatch = unit_hessian ? scales_ : Buffer{};
      round.unit_groups = learner_.groups;
      round.nodes = emit_nodes;
      round.meta = emit_meta;
      if (emit_bins) round.bin_nodes = emit_bin_nodes;
      if (has_categories_) round.categories = emit_categories;
      if (!emitted_in_loop) {
        command.dispatch(batch_emit ? "tree_emit_nodes_batch_applied" : "tree_emit_nodes_applied",
                         {state, flags, history, round.nodes, round.meta, scales_,
                          data_.cuts ? data_.cuts : unused, data_.cut_counts ? data_.cut_counts : unused,
                          emit_bins ? round.bin_nodes : unused,
                          has_categories_ ? history_categories : unused,
                          has_categories_ ? round.categories : unused}, emit_params,
                         {1, 1, 1}, {std::min<std::size_t>(256, div_up(node_capacity, 32) * 32), 1, 1});
      }
      // Test-only fault injection: clear the emitted metadata (1) or the
      // driver state (2) after emission. Node links stay valid for the next
      // margin update; retirement must reject the round and roll back.
      auto fault = learner_.integer("metal_async_fault", 0);
      if (fault && tree_.round == learner_.integer("metal_async_fault_round", 0))
        command.zero(fault == 1 ? round.meta : state);
      learner_.active_tuning["tree_encoders"] += command.encoder_count();
      *async_round_ = std::move(round);
      return {};
    }
    learner_.record(root_command_ ? "gradient_tree" : "gpu_tree", command.wait());
    learner_.active_tuning["tree_encoders"] += command.encoder_count();
    if (gpu_colsample) rng_.discard(rng_cursors.as<u32>()[max_depth_ - 1]);
    if (unit_hessian)
      learner_.active_tuning["histogram_unit_hessian"] =
          !reinterpret_cast<GradCert const*>(scales_.as<Pair>() + learner_.groups)[tree_.group].unit_mismatch;
    if (screening_stats) record_screening(screen_counters);
    u32 evaluated_levels = 0;
    tree_ = replay_gpu_tree(round, evaluated_levels);
    learner_.active_tuning["gpu_tree_levels"] = evaluated_levels;
    return std::move(tree_);
  }

  std::vector<Leaf> pop() {
    std::vector<Leaf> result;
    if (queue_.empty()) return result;
    // Match the reference CPU driver's batch size, including column-sampling
    // order when a level exceeds 256 nodes. CUDA uses the same driver with 1024.
    auto limit = batch_limit();
    do {
      auto depth = queue_.top().node.depth;
      do {
        Leaf leaf = queue_.top(); queue_.pop();
        if (leaf.split.feature >= 0 && leaf.split.gain > 0.0f && leaf.split.gain >= min_gain_ &&
            (!max_depth_ || leaf.node.depth < max_depth_) && (!max_leaves_ || leaves_ < max_leaves_)) {
          ++leaves_;
          result.push_back(std::move(leaf));
        }
        if (lossguide_) break;
      } while (!queue_.empty() && queue_.top().node.depth == depth && result.size() < limit);
    } while (!lossguide_ && result.empty() && !queue_.empty());
    return result;
  }

  std::array<NodePlan, 2> apply(Leaf const& leaf) {
    require(tree_.nodes.size() <= static_cast<std::size_t>(INT32_MAX) - 2, "Tree exceeds the node index range.");
    auto id = leaf.node.id;
    auto const& split = leaf.split;
    auto left = static_cast<u32>(tree_.nodes.size()), right = left + 1;
    auto& node = tree_.nodes[id];
    node.left = left; node.right = right; node.feature = split.feature;
    node.threshold = split.threshold; node.default_left = split.default_left; node.gain = split.gain;
    node.split_type = split.split_type;
    if (!vector_) {
      tree_.base_weights[id] = split.parent_weight;
      node.cover = split.applied_parent_hessian;
    }
    else {
      node.cover = split.total_h;
      for (u32 target = 0; target < targets_; ++target)
        tree_.base_weights[std::size_t(id) * targets_ + target] = leaf.weights[target].parent;
    }
    if (split.split_type) {
      node.threshold = std::numeric_limits<float>::denorm_min();
      node.category_begin = tree_.categories.size(); node.category_count = leaf.categories.size();
      tree_.categories.insert(tree_.categories.end(), leaf.categories.begin(), leaf.categories.end());
    }
    Node l, r; l.parent = id; r.parent = id;
    l.leaf = split.left_weight * eta_; l.cover = split.left_h;
    r.leaf = split.right_weight * eta_; r.cover = split.right_h;
    if (vector_) l.threshold = r.threshold = std::numeric_limits<float>::denorm_min();
    tree_.nodes.push_back(l); tree_.nodes.push_back(r);
    if (!vector_) { tree_.base_weights.push_back(split.left_weight); tree_.base_weights.push_back(split.right_weight); }
    else {
      for (auto const& weight : leaf.weights) tree_.base_weights.push_back(weight.left);
      for (auto const& weight : leaf.weights) tree_.base_weights.push_back(weight.right);
    }
    if (!interactions_.empty()) {
      auto path = paths_[id]; path.insert(split.feature); paths_.push_back(path); paths_.push_back(path);
    }
    Pair lb = leaf.node.bounds, rb = leaf.node.bounds;
    float middle = (split.left_weight + split.right_weight) * 0.5f;
    if (monotone_[split.feature] > 0) { lb.h = std::min(lb.h, middle); rb.g = std::max(rb.g, middle); }
    if (monotone_[split.feature] < 0) { lb.g = std::max(lb.g, middle); rb.h = std::min(rb.h, middle); }
    std::array<NodePlan, 2> children{{{left, leaf.node.depth + 1, lb, {}, {}, {}},
                                     {right, leaf.node.depth + 1, rb, {}, {}, {}}}};
    children[0].sum = split.left_sum; children[1].sum = split.right_sum;
    if (vector_) {
      children[0].vector_bounds = children[1].vector_bounds = leaf.node.vector_bounds;
      for (u32 target = 0; target < targets_; ++target) {
        auto& left_bound = children[0].vector_bounds[target];
        auto& right_bound = children[1].vector_bounds[target];
        auto const& weight = leaf.weights[target];
        children[0].vector_sums.push_back(weight.left_sum);
        children[1].vector_sums.push_back(weight.right_sum);
        float midpoint = weight.left + 0.5f * (weight.right - weight.left);
        if (monotone_[split.feature] > 0) { left_bound.h = midpoint; right_bound.g = midpoint; }
        if (monotone_[split.feature] < 0) { left_bound.g = midpoint; right_bound.h = midpoint; }
      }
    }
    return children;
  }

  RowSegments partition(Command& command, std::vector<Leaf> const& parents) {
    std::vector<u32> counts, offsets, categories;
    std::vector<Split> splits;
    std::vector<std::array<i32, 2>> children;
    std::size_t capacity = 0;
    for (auto const& leaf : parents) {
      auto split = leaf.split;
      if (split.split_type && partition_bounds_) {
        split.split_type = 0;
        split.threshold = partition_bounds_.as<float>()[split.feature];
      }
      split.category_begin = categories.size();
      categories.insert(categories.end(), leaf.categories.begin(), leaf.categories.end());
      splits.push_back(split);
      children.push_back({static_cast<i32>(2 * counts.size()), static_cast<i32>(2 * counts.size() + 1)});
      counts.push_back(leaf.count); offsets.push_back(leaf.begin);
      capacity += div_up(leaf.count, 256);
    }
    require(capacity <= UINT32_MAX, "Partition task count exceeds the dispatch index range.");
    auto nodes = static_cast<u32>(2 * parents.size());
    RowSegments output{workspace_.get(nodes * sizeof(u32)), workspace_.get(nodes * sizeof(u32))};
    Buffer tasks = workspace_.get(capacity * sizeof(PartitionTask));
    Buffer segments = workspace_.get(parents.size() * sizeof(PartitionSegment));
    auto arguments = dispatch_arguments();
    if (fused_) {
      command.dispatch("plan_partitions", {workspace_.copy(counts), workspace_.copy(offsets), workspace_.copy(children), tasks, segments, arguments},
                       static_cast<u32>(parents.size()), {div_up(parents.size(), 64), 1, 1}, {64, 1, 1});
    } else {
      std::vector<PartitionTask> host_tasks;
      std::vector<PartitionSegment> host_segments;
      for (u32 n = 0; n < parents.size(); ++n) {
        auto first = static_cast<u32>(host_tasks.size());
        for (u32 i = 0; i < counts[n]; i += 256)
          host_tasks.push_back({offsets[n] + i, offsets[n] + std::min(i + 256, counts[n]), n, n});
        host_segments.push_back({offsets[n], offsets[n] + counts[n], first,
                                 static_cast<u32>(host_tasks.size()), 2 * n, 2 * n + 1});
      }
      tasks = workspace_.copy(host_tasks); segments = workspace_.copy(host_segments);
    }
    Buffer split_buffer = workspace_.copy(splits), category_buffer = workspace_.copy(categories);
    Buffer block_counts = workspace_.get(capacity * sizeof(u32));
    PartitionParams pp{data_.rows, data_.cols, nodes, learner_.integer("metal_partition_aggregation", 1)};
    if (scan_) {
      if (data_.is_sparse()) {
        if (fused_)
          command.dispatch_indirect("partition_segment_flags_csr",
                                    {data_.sparse_->csr_row_ptr, data_.sparse_->csr_col_idx, partition_input_,
                                     rows_, split_buffer, tasks, ranks_, block_counts, category_buffer},
                                    pp, arguments);
        else
          command.dispatch("partition_segment_flags_csr",
                           {data_.sparse_->csr_row_ptr, data_.sparse_->csr_col_idx, partition_input_,
                            rows_, split_buffer, tasks, ranks_, block_counts, category_buffer},
                           pp, {capacity, 1, 1});
      } else {
        if (fused_) command.dispatch_indirect("partition_segment_flags", {partition_input_, rows_, split_buffer, tasks, ranks_, block_counts, category_buffer}, pp, arguments);
        else command.dispatch("partition_segment_flags", {partition_input_, rows_, split_buffer, tasks, ranks_, block_counts, category_buffer}, pp, {capacity, 1, 1});
      }
      command.dispatch("partition_segment_scan", {segments, block_counts, output.counts, output.offsets},
                       pp, {div_up(parents.size(), 64), 1, 1}, {64, 1, 1});
      if (fused_) command.dispatch_indirect("partition_segment_scatter", {rows_, tasks, segments, ranks_, block_counts, output.offsets, scratch_rows_}, pp, arguments);
      else command.dispatch("partition_segment_scatter", {rows_, tasks, segments, ranks_, block_counts, output.offsets, scratch_rows_}, pp, {capacity, 1, 1});
    } else {
      Buffer cursors = workspace_.get(nodes * sizeof(u32));
      command.zero(output.counts); command.zero(cursors);
      if (data_.is_sparse())
        command.dispatch("partition_atomic_count_csr",
                         {data_.sparse_->csr_row_ptr, data_.sparse_->csr_col_idx, partition_input_,
                          rows_, split_buffer, tasks, ranks_, output.counts, category_buffer},
                         pp, {capacity, 1, 1});
      else
        command.dispatch("partition_atomic_count", {partition_input_, rows_, split_buffer, tasks, ranks_, output.counts, category_buffer}, pp, {capacity, 1, 1});
      command.dispatch("partition_atomic_offsets", {segments, output.counts, output.offsets},
                       pp, {div_up(parents.size(), 64), 1, 1}, {64, 1, 1});
      command.dispatch("partition_atomic_scatter", {rows_, tasks, ranks_, output.offsets, cursors, scratch_rows_}, pp, {capacity, 1, 1});
    }
    if (queue_.empty()) std::swap(rows_, scratch_rows_);
    else {
      // Deferred leaves keep their original, disjoint row ranges. Copy back
      // only the expanded ranges; copying all rows per leaf is unnecessary.
      if (fused_) command.dispatch_indirect("partition_segment_copy", {scratch_rows_, tasks, rows_}, pp, arguments);
      else command.dispatch("partition_segment_copy", {scratch_rows_, tasks, rows_}, pp, {capacity, 1, 1});
    }
    return output;
  }

  void histogram_tasks(std::vector<HistTask>& tasks, u32 begin, u32 count, u32 node) const {
    if (sparse_pipeline_) {
      for (u32 i = 0; i < count; i += rows_per_tile_)
        tasks.push_back({begin + i, begin + std::min(i + rows_per_tile_, count), node, 0});
      return;
    }
    for (u32 feature = 0; feature < data_.cols; feature += features_per_group_)
      for (u32 i = 0; i < count; i += rows_per_tile_)
        tasks.push_back({begin + i, begin + std::min(i + rows_per_tile_, count), node, feature});
  }

  std::pair<Buffer, std::vector<u32>> parent_histograms(Command& command, std::vector<Leaf> const& parents) {
    if (!subtract_ || parents.empty()) return {workspace_.get(0), {}};
    auto const& page = parents.front().page;
    bool shared = page && page->data && std::all_of(parents.begin(), parents.end(), [&](auto const& leaf) { return leaf.page == page; });
    std::vector<u32> indices;
    if (shared) {
      for (auto const& leaf : parents) indices.push_back(leaf.histogram);
      return {page->data, std::move(indices)};
    }
    Buffer combined = workspace_.get(checked_product(parents.size(), histogram_words_) * sizeof(u32));
    command.zero(combined);
    std::map<HistogramPage*, std::vector<std::array<u32, 2>>> copies;
    std::vector<HistTask> rebuild;
    for (u32 i = 0; i < parents.size(); ++i) {
      auto const& leaf = parents[i];
      indices.push_back(i);
      if (leaf.page && leaf.page->data) copies[leaf.page.get()].push_back({leaf.histogram, i});
      else {
        histogram_tasks(rebuild, leaf.begin, leaf.count, i);
        ++learner_.active_tuning["histogram_rebuilds"];
      }
    }
    for (auto const& [source, mapping] : copies)
      command.dispatch("copy_histograms", {source->data, workspace_.copy(mapping), combined}, hp_,
                       {div_up(histogram_words_, 256), mapping.size(), 1});
    if (sparse_pipeline_) {
      if (!rebuild.empty()) {
        Buffer rebuild_totals = workspace_.get(checked_product(checked_product(parents.size(), targets_), sizeof(IntPair)));
        command.zero(rebuild_totals);
        command.dispatch(csr_histogram_kernel(),
                         {data_.sparse_->csr_row_ptr, data_.sparse_->csr_col_idx, data_.sparse_->csr_bins,
                          rows_, gradient_, workspace_.copy(rebuild), combined, rebuild_totals},
                         hp_, {rebuild.size(), targets_, 1});
        // Finalize only rebuilt parent slots (those not copied from existing pages).
        Buffer dummy_counts = workspace_.copy(std::vector<u32>(parents.size(), 0));
        for (u32 i = 0; i < parents.size(); ++i) {
          if (parents[i].page && parents[i].page->data) continue;
          SparseParams sp_csr{data_.rows, data_.cols, data_.sparse_->nnz, data_.histogram_bins, kNaN, i + 1, 0, targets_};
          command.dispatch("histogram_csr_finalize_missing",
                           {combined, rebuild_totals, data_.cut_counts, dummy_counts},
                           sp_csr, {data_.cols, 1, targets_}, {32, 1, 1});
        }
      }
    } else {
      command.dispatch(histogram_kernel(), {data_.bins, rows_, gradient_, scales_, workspace_.copy(rebuild), combined}, hp_, {rebuild.size(), targets_, 1});
    }
    return {std::move(combined), std::move(indices)};
  }

  Buffer allowed_features(std::vector<NodePlan> const& nodes) {
    auto bytes = checked_product(nodes.size(), data_.cols);
    if (interactions_.empty() && colsample_bylevel_ == 1.0f && colsample_bynode_ == 1.0f) {
      Buffer buf = workspace_.get(bytes);
      if (bytes) {
        if (tree_features_.size() == data_.cols) {
          std::memset(buf.data(), 1, bytes);
        } else {
          auto* dst = buf.as<std::uint8_t>();
          std::memset(dst, 0, data_.cols);
          for (auto f : tree_features_) dst[f] = 1;
          for (std::size_t n = 1; n < nodes.size(); ++n)
            std::memcpy(dst + n * data_.cols, dst, data_.cols);
        }
      }
      return buf;
    }
    std::vector<std::uint8_t> allowed(bytes, 0);
    auto feature_weights = data_.get_info("feature_weights");
    for (u32 n = 0; n < nodes.size(); ++n) {
      auto [it, inserted] = level_features_.try_emplace(nodes[n].depth);
      if (inserted) it->second = sample_columns(tree_features_, colsample_bylevel_, rng_, feature_weights);
      auto features = sample_columns(it->second, colsample_bynode_, rng_, feature_weights);
      std::set<u32> valid;
      bool has_path = !interactions_.empty() && !paths_[nodes[n].id].empty();
      if (has_path) {
        auto const& path = paths_[nodes[n].id];
        for (auto const& set : interactions_) {
          bool compatible = true;
          for (auto feature : path) if (std::find(set.begin(), set.end(), feature) == set.end()) compatible = false;
          if (compatible) valid.insert(set.begin(), set.end());
        }
        valid.insert(path.begin(), path.end());
      }
      for (auto feature : features) if (!has_path || valid.contains(feature))
        allowed[n * data_.cols + feature] = 1;
    }
    return workspace_.copy(allowed);
  }

  std::vector<Leaf> evaluate(std::vector<NodePlan> const& nodes, std::vector<Leaf> const& parents,
                             Command* root_command = nullptr) {
    workspace_.reset();
    auto n = static_cast<u32>(nodes.size());
    sp_.nodes = n;
    sp_.use_parent_sums = nodes.front().depth != 0;
    bool large_host = data_.rows >= 4096;
    bool terminal_host = large_host && max_depth_ > 0 && nodes.front().depth + 1 == max_depth_;
    auto subtraction_count = subtract_ ? parents.size() : 0;
    // Every host expansion supplies adjacent child pairs and their inherited
    // integer totals. Reuse the existing numeric fused scorer without changing
    // the host's feature masks, bounds, queue order, or final split selection.
    bool fallback_parallel_splits = !vector_ && targets_ == 1 && !has_categories_ &&
        sp_.use_parent_sums && subtraction_count && n == 2 * subtraction_count &&
        parallel_splits_ && scalar_tiles_ == 1 && data_.histogram_bins <= 256 &&
        learner_.integer("metal_fallback_parallel_splits", fallback_wide_cuts_) != 0 &&
        learner_.integer("metal_fused_subtraction", 1) != 0 &&
        learner_.integer("metal_split_threads", 256) == 256 &&
        learner_.integer("metal_fast_gain", 1) != 0 &&
        learner_.integer("metal_fast_weight", 0) == 0;
    bool fallback_fast_stats = fallback_parallel_splits && learner_.integer("metal_fast_stats", 1) != 0;

    // Recycle finished parent histogram pages so hist_pool reuses Metal buffers.
    for (auto it = cache_.begin(); it != cache_.end(); ) {
      if (it->use_count() == 1) { cached_nodes_ -= (*it)->nodes; it = cache_.erase(it); }
      else ++it;
    }

    u32 packed_req = learner_.integer("metal_histogram_packed_bins", 16);
    bool packed_mask = data_.packed_bins_masked() && learner_.integer("metal_histogram_packed_mask", 1) != 0;
    u32 packed_chunk = packed_req ? std::max<u32>(1, std::min<u32>(packed_req / 4, div_up(data_.cols, 4))) : 0u;
    bool can_pack = large_host && fused_ && !sparse_pipeline_ && features_per_group_ == 4 &&
        (packed_req == 4 || packed_req == 16) && (data_.quantized_dense || histogram_missing_) &&
        data_.histogram_bins <= (data_.quantized_dense || packed_mask ? 256u : 255u);
    bool fast_host_fused = can_pack && !has_categories_ && queue_.empty() &&
        partition_input_.native() == data_.data.native() &&
        (fallback_parallel_splits || (vector_ && subtraction_count && n == 2 * subtraction_count));
    Buffer packed_bins;
    if (fast_host_fused || (can_pack && (vector_ || has_categories_))) {
      packed_bins = data_.packed_bins(packed_chunk);
      if (!packed_bins) fast_host_fused = false;
      else {
        learner_.active_tuning["histogram_packed_bins"] = packed_req;
        learner_.active_tuning["histogram_packed_mask"] = packed_mask;
      }
    }

    RowSegments segments{workspace_.copy(std::array<u32, 1>{data_.rows}), workspace_.copy(std::array<u32, 1>{0})};
    if (!parents.empty() && !fused_) {
      Command command(scan_ ? "segmented row partition" : "atomic row partition", coalesce_, compute_fill_);
      segments = partition(command, parents);
      learner_.record("partition", command.wait());
      learner_.active_tuning["tree_encoders"] += command.encoder_count();
    }
    // The first tree can consume its pending gradients in this same command.
    // All dispatches remain serial; CPU split readback still happens after wait.
    std::optional<Command> owned_command;
    if (!root_command)
      owned_command.emplace(fused_ ? "partition, histogram and split search" : "histogram and split search",
                            large_host || coalesce_, compute_fill_);
    Command& command = root_command ? *root_command : *owned_command;

    auto [parent_hist, parent_indices] = parent_histograms(command, parents);
    auto hist_bytes = checked_product(n, histogram_words_) * sizeof(u32);
    Buffer hist = large_host ? learner_.hist_pool(hist_bytes) : Buffer(hist_bytes);
    Buffer subtraction_buffer = workspace_.get(subtraction_count * sizeof(HistSubtract));
    Buffer node_totals = sparse_pipeline_ ? workspace_.get(checked_product(checked_product(n, targets_), sizeof(IntPair))) : Buffer{};
    if (sparse_pipeline_) command.zero(node_totals);

    // The same packed words serve every output. Grid y selects the
    // gradient, certificate, and destination for a given target.
    auto packed_histogram = [&](const Buffer& hist_tasks, const Buffer& hist_args, bool tiles) {
      bool unit_hess = !compact_ && learner_.objective() == 0 && data_.get_info("weight").empty() &&
                       learner_.integer("metal_histogram_unit_hessian", 1) != 0;
      std::string hk = data_.quantized_dense ? "histogram_tiled_dense_w4_packed" :
          (packed_mask ? "histogram_tiled_missing_w4_packed_mask" : "histogram_tiled_missing_w4_packed");
      if (unit_hess) hk += "_unit";
      HistParams hp_tiled = hp_;
      hp_tiled.tasks = u32(kHistogramCertI32) | (packed_chunk << kHistogramPackedShift);
      if (tiles) hp_tiled.tasks |= u32(kHistogramTileRecords) | u32(kHistogramTileMajor);
      command.dispatch_indirect(hk, {packed_bins, rows_, gradient_, scales_, hist_tasks, hist, workspace_.get(0)},
                                hp_tiled, hist_args, {256, 1, 1});
    };

    if (fast_host_fused) {
      // Single-pass bin partition + fused plan/fill + packed w4 tiled unit/missing histogram.
      std::vector<u32> p_counts, p_offsets;
      std::vector<Split> p_splits;
      std::vector<std::array<i32, 2>> p_children;
      std::size_t part_cap = 0;
      std::size_t total_rows = 0;
      p_counts.reserve(parents.size()); p_offsets.reserve(parents.size());
      p_splits.reserve(parents.size()); p_children.reserve(parents.size());
      for (u32 i = 0; i < parents.size(); ++i) {
        auto const& leaf = parents[i];
        p_splits.push_back(leaf.split);
        p_children.push_back({static_cast<i32>(2 * i), static_cast<i32>(2 * i + 1)});
        p_counts.push_back(leaf.count); p_offsets.push_back(leaf.begin);
        part_cap += div_up(leaf.count, 256);
        total_rows += leaf.count;
      }
      segments = RowSegments{workspace_.get(n * sizeof(u32)), workspace_.get(n * sizeof(u32))};
      auto part_tasks = workspace_.get(part_cap * sizeof(PartitionTask));
      auto part_segments = workspace_.get(parents.size() * sizeof(PartitionSegment));
      auto part_args = dispatch_arguments();
      auto bin_splits = workspace_.get(parents.size() * sizeof(u32));
      auto split_buffer = workspace_.copy(p_splits);
      auto parent_count_buf = workspace_.copy(std::array<u32, 1>{static_cast<u32>(parents.size())});
      auto sp_buf = workspace_.copy(std::array<SplitParams, 1>{sp_});
      PartitionParams pp{data_.rows, data_.cols, n, learner_.integer("metal_partition_aggregation", 1) != 0};
      auto pp_buf = workspace_.copy(std::array<PartitionParams, 1>{pp});
      auto unused = workspace_.get(0);
      command.dispatch("plan_partitions_parallel_bins",
                       {workspace_.copy(p_counts), workspace_.copy(p_offsets), workspace_.copy(p_children),
                        part_tasks, part_segments, part_args, segments.counts, parent_count_buf,
                        split_buffer, data_.cuts, data_.cut_counts, bin_splits, sp_buf},
                       nullptr, 0, {parents.size(), 1, 1}, {256, 1, 1});
      command.dispatch_indirect("partition_two_ended_bins",
                                {partition_input_, rows_, split_buffer, part_tasks, part_segments,
                                 segments.counts, scratch_rows_, unused, pp_buf, data_.bins, bin_splits},
                                nullptr, 0, part_args);
      std::swap(rows_, scratch_rows_);

      auto tile_cap = div_up(total_rows, rows_per_tile_) + n;
      auto hist_tasks = workspace_.get(tile_cap * sizeof(HistTask));
      auto hist_args = dispatch_arguments(targets_);
      auto fill_nodes = workspace_.get(n * sizeof(u32));
      // fill_histogram_built_list launches one group per feature.
      auto fill_args = workspace_.copy(std::array<u32, 3>{data_.cols, 0u, targets_});
      HistogramPlanParams hp_plan{n, data_.cols, features_per_group_, rows_per_tile_, 1u,
                                  u32(kHistogramPlanTiles) | u32(kHistogramPlanSingleOwner)};
      auto hp_plan_buf = workspace_.copy(std::array<HistogramPlanParams, 1>{hp_plan});
      command.dispatch("plan_histograms_from_partition",
                       {part_segments, segments.counts, segments.offsets, workspace_.copy(parent_indices),
                        hist_tasks, subtraction_buffer, hist_args, fill_nodes, fill_args,
                        pp_buf, hp_plan_buf},
                       nullptr, 0, {div_up(parents.size(), 64), 1, 1}, {64, 1, 1});
      command.dispatch_indirect("fill_histogram_built_list", {hist, fill_nodes}, hp_, fill_args);
      packed_histogram(hist_tasks, hist_args, true);
    } else {
    if (!parents.empty() && fused_) segments = partition(command, parents);
    command.zero(hist);
    if (fused_) {
      std::size_t rows = parents.empty() ? data_.rows : 0;
      for (auto const& leaf : parents) rows += leaf.count;
      u32 plan_fpg = sparse_pipeline_ ? std::max(1u, data_.cols) : features_per_group_;
      auto capacity = checked_product(div_up(rows, rows_per_tile_) + n, div_up(data_.cols, plan_fpg));
      require(capacity <= UINT32_MAX, "Histogram task count exceeds the indirect dispatch index range.");
      Buffer tasks = workspace_.get(capacity * sizeof(HistTask));
      auto arguments = dispatch_arguments(targets_);
      HistogramPlanParams plan{n, data_.cols, plan_fpg, rows_per_tile_, static_cast<u32>(subtraction_count != 0), 0};
      command.dispatch("plan_histograms", {segments.counts, segments.offsets, workspace_.copy(parent_indices), tasks, subtraction_buffer, arguments},
                       plan, {div_up(n, 64), 1, 1}, {64, 1, 1});
      if (sparse_pipeline_) {
        command.dispatch_indirect(csr_histogram_kernel(),
                                  {data_.sparse_->csr_row_ptr, data_.sparse_->csr_col_idx, data_.sparse_->csr_bins,
                                   rows_, gradient_, tasks, hist, node_totals},
                                  hp_, arguments);
        SparseParams sp_csr{data_.rows, data_.cols, data_.sparse_->nnz, data_.histogram_bins,
                            kNaN, 0, static_cast<u32>(subtraction_count != 0), targets_};
        command.dispatch("histogram_csr_finalize_missing",
                         {hist, node_totals, data_.cut_counts, segments.counts},
                         sp_csr, {data_.cols, n, targets_}, {32, 1, 1});
      } else if (packed_bins) {
        packed_histogram(tasks, arguments, false);
      } else {
        command.dispatch_indirect(histogram_kernel(), {data_.bins, rows_, gradient_, scales_, tasks, hist}, hp_, arguments);
      }
    } else {
      std::vector<HistTask> tasks;
      std::vector<HistSubtract> subtraction;
      for (u32 i = 0; i < n; ++i) {
        if (subtraction_count) {
          u32 first = i & ~1u;
          u32 small = segments.counts.as<u32>()[first] <= segments.counts.as<u32>()[first + 1] ? first : first + 1;
          if (i == first) subtraction.push_back({parent_indices[first / 2], small, small ^ 1u, 0});
          if (i != small) continue;
        }
        histogram_tasks(tasks, segments.offsets.as<u32>()[i], segments.counts.as<u32>()[i], i);
      }
      subtraction_buffer = workspace_.copy(subtraction);
      if (sparse_pipeline_) {
        command.dispatch(csr_histogram_kernel(),
                         {data_.sparse_->csr_row_ptr, data_.sparse_->csr_col_idx, data_.sparse_->csr_bins,
                          rows_, gradient_, workspace_.copy(tasks), hist, node_totals},
                         hp_, {tasks.size(), targets_, 1});
        SparseParams sp_csr{data_.rows, data_.cols, data_.sparse_->nnz, data_.histogram_bins,
                            kNaN, 0, static_cast<u32>(subtraction_count != 0), targets_};
        command.dispatch("histogram_csr_finalize_missing",
                         {hist, node_totals, data_.cut_counts, segments.counts},
                         sp_csr, {data_.cols, n, targets_}, {32, 1, 1});
      } else {
        command.dispatch(histogram_kernel(), {data_.bins, rows_, gradient_, scales_, workspace_.copy(tasks), hist}, hp_, {tasks.size(), targets_, 1});
      }
    }
    }
    if (subtraction_count && !fallback_parallel_splits)
      command.dispatch("subtract_histograms", {parent_hist, subtraction_buffer, hist}, hp_,
                       {div_up(histogram_words_ / 4, 256), subtraction_count, 1});
    Buffer allowed = allowed_features(nodes);
    Buffer best = workspace_.get(n * sizeof(Split));
    auto category_entries = has_categories_ ? checked_product(checked_product(n, data_.cols), data_.histogram_bins) : 0;
    require(category_entries <= UINT32_MAX, "Categorical split storage exceeds the 32-bit index range.");
    Buffer values = workspace_.get(category_entries * sizeof(u32)), ranks = workspace_.get(category_entries * sizeof(u32));
    Buffer vector_weights, screen_counters;
    bool screening = false, root_screening = false;
    bool screening_stats = learner_.integer("metal_split_screening_stats", 0) != 0;
    if (vector_) vector_weights = evaluate_vector(command, nodes, hist, allowed, best, values, ranks);
    else {
      // Keep the statistics selected by the parent, as the CUDA and CPU
      // evaluators do. Metadata changes can make them differ from the sums
      // of rows subsequently assigned to this node.
      Buffer split_bounds = workspace_.get(n * sizeof(Pair));
      Buffer parent_sums = workspace_.get(n * sizeof(IntPair));
      {
        auto* dst_bounds = split_bounds.as<Pair>();
        auto* dst_sums = parent_sums.as<IntPair>();
        for (u32 i = 0; i < n; ++i) {
          dst_bounds[i] = nodes[i].bounds;
          dst_sums[i] = nodes[i].sum;
        }
      }
      auto feature_nodes = checked_product(n, data_.cols);
      Buffer candidates = workspace_.get(feature_nodes * sizeof(Split));
      auto sorted_size = has_categories_ ? checked_product(checked_product(n, data_.cols), sp_.sort_stride) * sizeof(Pair) : 0;
      Buffer sorted = workspace_.get(sorted_size), scratch = workspace_.get(sorted_size);
      if (has_categories_) {
        command.dispatch("category_sort_blocks", {hist, scales_, data_.cut_counts, data_.categorical, sorted},
                         sp_, {div_up(sp_.sort_stride, 256), static_cast<std::size_t>(n) * data_.cols, 1});
        for (u32 width = 256; width < sp_.sort_stride; width *= 2) {
          SortParams sort{data_.histogram_bins, n * data_.cols, sp_.sort_stride, width};
          command.dispatch("merge_sorted", {sorted, scratch}, sort,
                           {div_up(sp_.sort_stride, 256), static_cast<std::size_t>(n) * data_.cols, 1});
          std::swap(sorted, scratch);
        }
        command.dispatch("category_sort_ranks", {sorted, data_.cut_counts, data_.categorical, ranks},
                         sp_, {div_up(data_.histogram_bins, 256), static_cast<std::size_t>(n) * data_.cols, 1});
      }
      // Unused bindings reuse existing buffers: the (empty) category buffer
      // for counters and cutoff cells, and the Split array for parent splits.
      screen_counters = screening_stats ? screening_statistics() : values;
      if (scalar_tiles_ > 1) {
        ScalarTileParams p{sp_, scalar_tile_, scalar_tiles_, 0, 0};
        auto tile_count = checked_product(feature_nodes, scalar_tiles_);
        auto sums = workspace_.get(checked_product(tile_count, sizeof(IntPair)));
        auto carries = workspace_.get(checked_product(checked_product(feature_nodes, scalar_tiles_ + 1), sizeof(IntPair)));
        auto tiles = workspace_.get(checked_product(tile_count, sizeof(ScalarTileChoice)));
        command.dispatch("scalar_tile_sums", {hist, data_.cut_counts, data_.categorical, sums},
                         p, {data_.cols, n, scalar_tiles_}, {32, 1, 1});
        command.dispatch("scalar_tile_carries", {sums, data_.categorical, carries},
                         p, {data_.cols, n, 1}, {32, 1, 1});
        command.dispatch("evaluate_scalar_tiles", {hist, scales_, data_.cuts, data_.cut_counts, data_.cut_minima,
                         monotone_buffer_, split_bounds, allowed, candidates, data_.categorical, sorted, ranks,
                         values, parent_sums, carries, tiles}, p, {data_.cols, n, scalar_tiles_}, {32, 1, 1});
        command.dispatch("reduce_scalar_tiles", {tiles, data_.categorical, candidates},
                         p, {data_.cols, n, 1}, {32, 1, 1});
      } else if (fallback_parallel_splits) {
        // Inherited totals, feature bounds and masks are fixed throughout a
        // feature's scan. Zero integer pairs therefore duplicate the previous
        // candidate even for dense input; the sparse kernel keeps each scan
        // direction's first candidate and still materializes every histogram.
        bool fallback_skip_empty_bins = learner_.integer("metal_skip_empty_bins", 1) != 0;
        bool fallback_compact_splits = fallback_skip_empty_bins &&
            learner_.integer("metal_compact_splits", !data_.quantized_dense) != 0;
        bool fallback_fused_score = fallback_compact_splits && fallback_fast_stats &&
            learner_.integer("metal_fused_score", 1) != 0;
        char const* kernel = fallback_fast_stats ?
            (fallback_skip_empty_bins ? "evaluate_splits_parallel_sparse_subtracted_gain_stats" :
                                        "evaluate_splits_parallel_subtracted_gain_stats") :
            (fallback_skip_empty_bins ? "evaluate_splits_parallel_sparse_subtracted_gain" :
                                        "evaluate_splits_parallel_subtracted_gain");
        if (fallback_compact_splits)
          kernel = fallback_fused_score ? "evaluate_splits_compact_subtracted_gain_stats_score" :
                   fallback_fast_stats ? "evaluate_splits_compact_subtracted_gain_stats" :
                                         "evaluate_splits_compact_subtracted_gain";
        // These kernels place SplitParams at slot 14, before the two histogram
        // subtraction inputs. Bind a buffer there instead of appended bytes.
        auto split_params = workspace_.copy(std::array<SplitParams, 1>{sp_});
        bool fallback_screening = fallback_skip_empty_bins && split_screening_eligible();
        if (fallback_screening) {
          screening = true;
          bool simd = simd_tier_for(feature_nodes);
          // Children read their weight and cover from the parent's selected
          // split, as GPU-driven trees do (scalar_screen.metal.h), instead of
          // recomputing them in every feature's group. Node pairs are
          // adjacent, so node / 2 indexes `parents`.
          bool inherit = learner_.integer("metal_split_inherit_parent", 1) != 0;
          Buffer inherited_buf = best;
          if (inherit) {
            inherited_buf = workspace_.get(parents.size() * sizeof(Split));
            auto* dst = inherited_buf.as<Split>();
            for (std::size_t i = 0; i < parents.size(); ++i) dst[i] = parents[i].split;
          }
          // The node cutoff shares certified lower bounds between a node's
          // features, as on GPU-driven levels. Its cells are cleared per
          // batch, which costs more than it saves on small (lossguide) batches.
          bool node_cutoff = learner_.integer("metal_split_node_cutoff", 1) != 0 &&
                             feature_nodes >= split_simd_pairs_;
          Buffer node_cut = values;
          if (node_cutoff) {
            node_cut = workspace_.get(std::size_t(n) * sizeof(u32));
            if (large_host)
              command.dispatch("fill_zero", {node_cut}, static_cast<u64>(node_cut.size()), {1, 1, 1});
            else
              command.zero(node_cut);
          }
          ScreenParams screen{0, static_cast<u32>(node_cutoff), static_cast<u32>(screening_stats),
                              static_cast<u32>(inherit)};
          u32 fallback_native = (fallback_fast_stats && !screening_stats &&
                                 learner_.integer("metal_split_native_bounds", 1) != 0) ?
                                (data_.quantized_dense ? 2u : 1u) : 0u;
          ScreenParams host_screen = screen;
          bool swap_host = simd && data_.quantized_dense && data_.cols <= 32;
          if (swap_host) host_screen.inherit |= 2u;
          command.dispatch(screened_kernel(terminal_host ? 1 : 0, fallback_fast_stats, fallback_fused_score, simd, fallback_native),
                           {hist, scales_, data_.cuts, data_.cut_counts, data_.cut_minima,
                            monotone_buffer_, split_bounds, allowed, candidates,
                            data_.categorical, sorted, ranks, values, parent_sums,
                            split_params, parent_hist, subtraction_buffer, node_cut,
                            screen_counters, inherited_buf},
                           host_screen, swap_host ? Extent{n, data_.cols, 1} : Extent{data_.cols, n, 1},
                           {simd ? 32u : 256u, 1, 1});
          learner_.active_tuning["split_simd_tier"] = simd;
          learner_.active_tuning["split_inherit_parent"] = inherit;
          learner_.active_tuning["split_node_cutoff"] = node_cutoff;
        } else
          command.dispatch(kernel,
                           {hist, scales_, data_.cuts, data_.cut_counts, data_.cut_minima,
                            monotone_buffer_, split_bounds, allowed, candidates,
                            data_.categorical, sorted, ranks, values, parent_sums,
                            split_params, parent_hist, subtraction_buffer}, nullptr, 0,
                           {data_.cols, n, 1}, {256, 1, 1});
        learner_.active_tuning["fallback_parallel_splits"] = 1;
        learner_.active_tuning["split_skip_empty_bins"] = fallback_skip_empty_bins;
        learner_.active_tuning["split_threads"] = 256;
        learner_.active_tuning["fast_gain"] = 1;
        learner_.active_tuning["fast_stats"] = fallback_fast_stats;
        learner_.active_tuning["compact_splits"] = fallback_compact_splits;
        learner_.active_tuning["fused_score"] = fallback_fused_score;
      } else {
        // Reuse only the numeric root kernel: it ignores inherited sums and
        // covers at most 256 bins. The host still supplies the exact sampled
        // feature mask and monotone bounds, then selects and applies the split.
        bool parallel_root = n == 1 && nodes.front().id == 0 && nodes.front().depth == 0 &&
            parents.empty() && !sp_.use_parent_sums && parallel_splits_ && !has_categories_ &&
            data_.histogram_bins <= 256 &&
            learner_.integer("metal_fallback_parallel_root", 1) != 0 &&
            learner_.integer("metal_parallel_root", 1) != 0 &&
            learner_.integer("metal_fast_gain", 1) != 0 &&
            learner_.integer("metal_fast_weight", 0) == 0;
        if (parallel_root && root_screening_eligible()) {
          root_screening = true;
          ScreenParams screen{0, 0, static_cast<u32>(screening_stats), 0};
          bool simd = simd_tier_for(data_.cols);
          command.dispatch(screened_kernel(2, false, false, simd),
                           {hist, scales_, data_.cuts, data_.cut_counts, data_.cut_minima,
                            monotone_buffer_, split_bounds, allowed, candidates,
                            data_.categorical, sorted, ranks, values, parent_sums,
                            workspace_.copy(std::array<SplitParams, 1>{sp_}), screen_counters},
                           screen, {data_.cols, n, 1}, {simd ? 32u : 256u, 1, 1});
        } else
          command.dispatch(parallel_root ? "evaluate_splits_parallel_root_gain" : split_kernel(),
                           {hist, scales_, data_.cuts, data_.cut_counts, data_.cut_minima,
                            monotone_buffer_, split_bounds, allowed, candidates,
                            data_.categorical, sorted, ranks, values, parent_sums}, sp_,
                           {parallel_splits_ ? data_.cols : div_up(data_.cols, 64), n, 1},
                           {parallel_root ? 256u : parallel_splits_ ? 32u : 64u, 1, 1});
        if (parallel_root) {
          learner_.active_tuning["parallel_root"] = 1;
          learner_.active_tuning["fallback_parallel_root"] = 1;
        }
      }
      if (!sp_.use_parent_sums && data_.quantized_dense) {
        command.dispatch("select_dense_root_split", {candidates, best, scales_, split_bounds, hist,
                         data_.cut_counts, data_.cuts, data_.cut_minima}, sp_, {1, 1, 1}, {256, 1, 1});
      } else if (parallel_splits_ && n >= 4) {
        command.dispatch("select_splits_simd", {candidates, best, scales_, split_bounds,
                         workspace_.copy(std::array<SplitParams, 1>{sp_})}, nullptr, 0,
                         {n, 1, 1}, {32, 1, 1});
      } else {
        command.dispatch("select_splits", {candidates, best, scales_, split_bounds}, sp_,
                         {div_up(n, 64), 1, 1}, {64, 1, 1});
      }
    }
    learner_.record(root_command ? "gradient_root" : fused_ ? "tree_level" : "histogram_split", command.wait());
    learner_.active_tuning["tree_encoders"] += command.encoder_count();
    if ((screening || root_screening) && screening_stats) record_screening(screen_counters);
    if (screening) learner_.active_tuning["split_screening"] = 1;
    if (root_screening) learner_.active_tuning["root_screening"] = 1;
    auto page = (subtract_ && !terminal_host) ? std::make_shared<HistogramPage>(HistogramPage{hist, n}) : nullptr;
    std::vector<Leaf> result;
    result.reserve(n);
    auto const* best_splits = best.as<Split>();
    auto const* seg_offsets = segments.offsets.as<u32>();
    auto const* seg_counts = segments.counts.as<u32>();
    auto const* cat_values = has_categories_ ? values.as<u32>() : nullptr;
    auto const* vec_weights = vector_ ? vector_weights.as<VectorWeight>() : nullptr;
    for (u32 i = 0; i < n; ++i) {
      auto const& split = best_splits[i];
      std::vector<u32> categories;
      if (split.feature >= 0 && split.split_type)
        categories.assign(cat_values + split.category_begin, cat_values + split.category_begin + split.category_count);
      tree_.nodes[nodes[i].id].cover = split.total_h;
      std::vector<VectorWeight> weights;
      if (vector_) {
        auto begin = vec_weights + std::size_t(i) * targets_;
        weights.assign(begin, begin + targets_);
      }
      result.push_back({nodes[i], split, std::move(categories), page, i, seg_offsets[i], seg_counts[i], std::move(weights)});
    }
    if (page) {
      cache_.push_back(page); cached_nodes_ += page->nodes;
      while (cached_nodes_ > cache_limit_) {
        // A leaf retains the page's identity, so an evicted parent can be
        // rebuilt on the GPU from its persistent row segment when selected.
        cached_nodes_ -= cache_.front()->nodes;
        cache_.front()->data = {};
        cache_.pop_front();
      }
    }
    return result;
  }

  Buffer evaluate_vector(Command& command, std::vector<NodePlan> const& nodes, Buffer const& hist,
                         Buffer const& allowed, Buffer const& best, Buffer const& values, Buffer const& ranks) {
    auto tile = learner_.integer("metal_vector_split_bin_tile", 256);
    require(tile == 0 || (tile >= 32 && tile <= 16384 && tile % 32 == 0),
            "metal_vector_split_bin_tile must be zero or a multiple of 32 in [32, 16384].");
    u32 max_candidates = 0;
    if (tile && data_.histogram_bins > tile) {
      auto counts = data_.cut_counts.as<u32>();
      auto categorical = data_.categorical.as<std::uint8_t>();
      for (u32 feature = 0; feature < data_.cols; ++feature) {
        auto count = counts[feature];
        auto candidates = categorical[feature] && count >= sp_.max_cat_to_onehot ?
            std::min(count, sp_.max_cat_threshold) - static_cast<u32>(count != 0) : count;
        max_candidates = std::max(max_candidates, candidates);
      }
    }
    auto tiles = tile ? std::max(1u, static_cast<u32>(div_up(max_candidates, tile))) : 1u;
    auto has_monotone = std::any_of(monotone_.begin(), monotone_.end(), [](int v) { return v != 0; });
    VectorSplitParams p{sp_, targets_, static_cast<u32>(has_monotone), tiles > 1 ? tile : 0, tiles};
    learner_.active_tuning["vector_split_bin_tile"] = tiles > 1 ? tile : 0;
    learner_.active_tuning["vector_split_bin_tiles"] = tiles;
    auto n = nodes.size();
    auto node_targets = checked_product(n, targets_);
    auto feature_nodes = checked_product(n, data_.cols);
    Buffer totals;
    auto weights = workspace_.get(checked_product(node_targets, sizeof(VectorWeight)));
    auto candidates = workspace_.get(checked_product(feature_nodes, sizeof(VectorSplitChoice)));
    auto tiled_candidates = tiles > 1 ? workspace_.get(checked_product(checked_product(feature_nodes, tiles),
                                                                      sizeof(VectorSplitChoice))) : candidates;
    auto scan_bytes = checked_product(data_.histogram_bins, (1 + sp_.has_categorical) * sizeof(IntPair));
    auto scans = workspace_.get(checked_product(checked_product(feature_nodes, targets_), scan_bytes));
    std::vector<Pair> node_bounds;
    for (auto const& node : nodes) node_bounds.insert(node_bounds.end(), node.vector_bounds.begin(), node.vector_bounds.end());
    auto bounds = workspace_.copy(node_bounds);
    if (sp_.use_parent_sums) {
      std::vector<IntPair> inherited;
      for (auto const& node : nodes) inherited.insert(inherited.end(), node.vector_sums.begin(), node.vector_sums.end());
      totals = workspace_.copy(inherited);
    } else {
      totals = workspace_.get(checked_product(node_targets, sizeof(IntPair)));
      command.dispatch("vector_node_sums", {hist, data_.cut_counts, totals}, p, {targets_, n, 1}, {32, 1, 1});
    }
    auto sorted_size = has_categories_ ? checked_product(checked_product(feature_nodes, sp_.sort_stride), 16) : 0;
    auto sorted = workspace_.get(sorted_size), scratch = workspace_.get(sorted_size);
    if (has_categories_) {
      command.dispatch("vector_category_sort", {hist, scales_, data_.cut_counts, data_.categorical, totals, sorted},
                       p, {div_up(sp_.sort_stride, 256), feature_nodes, 1});
      for (u32 width = 256; width < sp_.sort_stride; width *= 2) {
        SortParams sort{data_.histogram_bins, static_cast<u32>(feature_nodes), sp_.sort_stride, width};
        command.dispatch("vector_category_merge", {sorted, scratch}, sort, {div_up(sp_.sort_stride, 256), feature_nodes, 1});
        std::swap(sorted, scratch);
      }
      command.dispatch("vector_category_ranks", {sorted, data_.cut_counts, data_.categorical, ranks},
                       p, {div_up(data_.histogram_bins, 256), feature_nodes, 1});
    }
    command.dispatch("vector_histogram_scan", {hist, data_.cut_counts, data_.categorical, sorted, scans, totals},
                     p, {data_.cols, n, targets_}, {32, 1, 1});
    bool l2 = !has_monotone && sp_.reg_alpha == 0 && sp_.max_delta_step == 0 &&
              sp_.reg_lambda >= 0 && std::isfinite(sp_.reg_lambda);
    auto width = tiles > 1 ? tile : data_.histogram_bins;
    // Up to four SIMD groups share the bin range without materializing
    // extra tiles or launching a second candidate reduction.
    u32 score_threads = 32u * std::clamp<u32>(div_up(width, 32), 1, 4);
    command.dispatch(l2 ? "evaluate_vector_splits_l2" : "evaluate_vector_splits",
                     {hist, scales_, data_.cut_counts, data_.categorical, monotone_buffer_,
                      bounds, allowed, totals, scans, tiled_candidates},
                     p, {data_.cols, n, tiles}, {score_threads, 1, 1});
    if (tiles > 1)
      command.dispatch("reduce_vector_split_tiles", {tiled_candidates, data_.cut_counts, data_.categorical, candidates},
                       p, {data_.cols, n, 1}, {32, 1, 1});
    command.dispatch("select_vector_splits", {candidates, scales_, data_.cut_counts, data_.categorical, monotone_buffer_,
                                             bounds, totals, scans, data_.cuts, data_.cut_minima, ranks, best, weights, values},
                     p, {div_up(n, 64), 1, 1}, {64, 1, 1});
    if (!sp_.use_parent_sums && data_.quantized_dense)
      command.dispatch("vector_dense_root_weights", {hist, scales_, data_.cut_counts, bounds, weights},
                       p, {targets_, 1, 1}, {32, 1, 1});
    return weights;
  }

  Buffer dispatch_arguments(u32 groups = 1) {
    return workspace_.copy(std::array<u32, 3>{0, groups, 1});
  }
  std::string_view histogram_kernel() const {
    if (histogram_missing_)
      return features_per_group_ > 1 ? "histogram_grouped_missing" : "histogram_missing";
    return features_per_group_ > 1 ? "histogram_grouped" : "histogram";
  }
  std::string_view split_kernel() const {
    if (!parallel_splits_) return "evaluate_splits";
    if (has_categories_ && data_.histogram_bins <= 256 && split_screening_eligible())
      return "evaluate_splits_mixed";
    return split_skip_empty_bins_ ? "evaluate_splits_simd_sparse" : "evaluate_splits_simd";
  }

  Learner& learner_;
  Matrix& data_;
  Buffer const &gradient_, &scales_;
  std::mt19937& rng_;
  Tree tree_;
  float eta_;
  u32 targets_, max_depth_, max_leaves_, leaves_{1};
  float min_gain_, colsample_bylevel_, colsample_bynode_;
  bool vector_, compact_, lossguide_, scan_, fused_, subtract_, coalesce_, compute_fill_, parallel_splits_, fixed_workspace_, histogram_missing_, has_categories_;
  bool gpu_row_init_, constant_inputs_, path_elision_, split_simd_tier_;
  u32 split_simd_pairs_;
  bool split_skip_empty_bins_{false}, fallback_wide_cuts_{false}, sparse_pipeline_{false};
  u32 rows_per_tile_, features_per_group_;
  u32 scalar_tile_{0}, scalar_tiles_{1};
  std::size_t histogram_words_, cache_limit_, cached_nodes_{0};
  SplitParams sp_;
  HistParams hp_;
  Buffer rows_, scratch_rows_, ranks_, monotone_buffer_, partition_input_, partition_bounds_;
  TreeWorkspace workspace_;
  Command* root_command_;
  GpuTreeRound* async_round_;
  Buffer precomputed_root_, gradient_codes_;
  CsrMaskedCache* csr_masked_cache_;
  std::vector<int> monotone_;
  std::vector<std::vector<u32>> interactions_;
  std::vector<std::set<u32>> paths_;
  std::vector<u32> tree_features_;
  std::map<u32, std::vector<u32>> level_features_;
  std::priority_queue<Leaf, std::vector<Leaf>, LeafOrder> queue_;
  std::deque<std::shared_ptr<HistogramPage>> cache_;
};
}  // namespace

Tree Learner::grow(Matrix& data, Buffer const& gradient, Buffer const& scales, u32 group, float eta,
                   bool compact, u32 targets, u32 outputs, Command* root_command, GpuTreeRound* async_round,
                   Buffer const& precomputed_root, int workspace_slot, Buffer const& gradient_codes,
                   Command* gpu_lane) {
  bool persistent = integer("metal_tree_workspace", 1) && integer("metal_tree_persistent_workspace", 1);
  std::vector<Buffer> temporary;
  std::vector<std::vector<std::uint8_t>> temporary_inputs;
  if (!persistent) {
    tree_workspace_.clear(); tree_workspace_inputs_.clear();
    parallel_workspaces_.clear(); parallel_workspace_inputs_.clear();
    csr_masked_caches_.clear();
  }
  auto* ws_ptr = &temporary;
  auto* in_ptr = &temporary_inputs;
  CsrMaskedCache temporary_csr_masked;
  CsrMaskedCache* csr_masked_ptr = &temporary_csr_masked;
  if (persistent) {
    if (workspace_slot >= 0) {
      auto slot = static_cast<std::size_t>(workspace_slot);
      if (parallel_workspaces_.size() <= slot) {
        parallel_workspaces_.resize(slot + 1);
        parallel_workspace_inputs_.resize(slot + 1);
      }
      ws_ptr = &parallel_workspaces_[slot];
      in_ptr = &parallel_workspace_inputs_[slot];
      if (csr_masked_caches_.size() <= slot + 1) csr_masked_caches_.resize(slot + 2);
      csr_masked_ptr = &csr_masked_caches_[slot + 1];
    } else {
      ws_ptr = &tree_workspace_;
      in_ptr = &tree_workspace_inputs_;
      if (csr_masked_caches_.empty()) csr_masked_caches_.resize(1);
      csr_masked_ptr = &csr_masked_caches_[0];
    }
  }
  return TreeBuilder(*this, data, gradient, scales, rng_, group, eta, compact, targets, outputs, *ws_ptr,
                     *in_ptr, root_command, async_round, precomputed_root, gradient_codes, csr_masked_ptr).grow(gpu_lane);
}

Tree replay_gpu_tree(GpuTreeRound const& round, u32& evaluated_levels) {
  auto result = *round.state.as<TreeDriverState>();
  require(!result.error && result.node_count <= round.node_capacity, "GPU tree driver produced an invalid tree.");
  // Replay the original host assignments in compact node-ID order. In
  // particular, eta multiplication must preserve host subnormal rounding.
  // This is TreeBuilder::apply for the GPU driver's scalar, numeric and
  // unconstrained leaves; interaction paths are recorded only as a control.
  Tree tree{{Node{}}, round.group, round.round, {}, {0}, 1, 1, {}};
  auto const* flags = round.flags.as<u32>();
  auto const* history = round.history.as<Split>();
  std::vector<std::set<u32>> paths;
  if (round.record_paths) paths.resize(1);
  else { tree.nodes.reserve(result.node_count); tree.base_weights.reserve(result.node_count); }
  std::vector<u32> depths(result.node_count, 0);
  evaluated_levels = 0;
  for (u32 id = 0; id < result.node_count; ++id) {
    require(id < tree.nodes.size(), "GPU tree driver produced an invalid node order.");
    auto status = flags[id];
    if (!(status & kTreeDriverEvaluated)) continue;
    auto split = history[id];
    tree.nodes[id].cover = split.total_h;
    evaluated_levels = std::max(evaluated_levels, depths[id] + 1);
    if (!id) {
      tree.base_weights[0] = split.parent_weight;
      tree.nodes[0].leaf = split.parent_weight * round.eta;
    }
    if (!(status & kTreeDriverExpanded)) continue;
    require(tree.nodes.size() <= static_cast<std::size_t>(INT32_MAX) - 2, "Tree exceeds the node index range.");
    auto left = static_cast<u32>(tree.nodes.size()), right = left + 1;
    auto& node = tree.nodes[id];
    node.left = left; node.right = right; node.feature = split.feature;
    node.threshold = split.threshold; node.default_left = split.default_left; node.gain = split.gain;
    node.split_type = split.split_type;
    tree.base_weights[id] = split.parent_weight;
    node.cover = split.applied_parent_hessian;
    if (split.split_type) {
      node.threshold = std::numeric_limits<float>::denorm_min();
      node.category_begin = tree.categories.size();
      node.category_count = split.category_count;
      if (round.history_categories && split.category_count) {
        auto const* cats = round.history_categories.as<u32>() + split.category_begin;
        tree.categories.insert(tree.categories.end(), cats, cats + split.category_count);
      }
    }
    Node l, r; l.parent = id; r.parent = id;
    l.leaf = split.left_weight * round.eta; l.cover = split.left_h;
    r.leaf = split.right_weight * round.eta; r.cover = split.right_h;
    tree.nodes.push_back(l); tree.nodes.push_back(r);
    tree.base_weights.push_back(split.left_weight); tree.base_weights.push_back(split.right_weight);
    if (round.record_paths) {
      auto path = paths[id]; path.insert(split.feature); paths.push_back(path); paths.push_back(path);
    }
    for (auto child : {left, right}) {
      require(child < result.node_count, "GPU tree driver produced invalid children.");
      depths[child] = depths[id] + 1;
    }
  }
  require(tree.nodes.size() == result.node_count, "GPU tree driver node count differs from replay.");
  return tree;
}

std::uint64_t validate_leaf_scaling(float eta, std::uint64_t begin, std::uint64_t count, std::uint32_t* first_mismatch) {
  require(count <= (std::uint64_t{1} << 32) && begin <= (std::uint64_t{1} << 32) - count,
          "Leaf-scaling sweep exceeds the binary32 range.");
  constexpr std::uint64_t chunk = std::uint64_t{1} << 24;
  Buffer output(chunk * sizeof(u32));
  std::uint64_t mismatches = 0;
  for (std::uint64_t offset = 0; offset < count; offset += chunk) {
    auto size = static_cast<u32>(std::min(chunk, count - offset));
    auto first = static_cast<u32>(begin + offset);
    Command command("leaf scaling validation");
    command.dispatch("tree_emit_multiply_sweep", {output}, TreeEmitSweepParams{first, size, eta, 0},
                     {div_up(size, 256), 1, 1});
    command.wait();
    auto const* gpu = output.as<u32>();
    for (u32 i = 0; i < size; ++i) {
      // The host model's standalone binary32 product (tree assembly above).
      auto expected = std::bit_cast<u32>(std::bit_cast<float>(first + i) * eta);
      if (gpu[i] != expected && !mismatches++ && first_mismatch) *first_mismatch = first + i;
    }
  }
  return mismatches;
}

void Learner::update_vector_leaves(Tree& tree, Matrix const& data, Buffer const& gradient,
                                    Buffer const& scales, float eta) {
  SplitParams split{};
  split.nodes = tree.nodes.size(); split.cols = data.cols;
  split.reg_lambda = number("reg_lambda", 1); split.reg_alpha = number("reg_alpha", 0);
  split.max_delta_step = number("max_delta_step", 0);
  VectorLeafParams p{split, data.rows, groups, eta, 0};
  auto nodes = upload(tree.nodes), categories = upload(tree.categories);
  Buffer sums(checked_product(checked_product(tree.nodes.size(), groups), 4 * sizeof(u32)));
  Buffer weights(checked_product(tree.leaf_weights.size(), sizeof(float)));
  Command command("vector leaf value gradients", integer("metal_coalesce_encoders", 0), integer("metal_compute_fill", 0));
  command.zero(sums);
  auto bounds = data.partition_category_bounds(); p.padding = static_cast<u32>(static_cast<bool>(bounds));
  if (data.is_sparse())
    command.dispatch("vector_leaf_sums_csr",
                     {data.sparse_->csr_row_ptr, data.sparse_->csr_col_idx, data.partition_data(),
                      nodes, categories, gradient, sums, bounds ? bounds : scales},
                     p, {div_up(data.rows, 256), groups, 1});
  else
    command.dispatch("vector_leaf_sums", {data.partition_data(), nodes, categories, gradient, sums, bounds ? bounds : scales}, p, {div_up(data.rows, 256), groups, 1});
  command.dispatch("vector_leaf_weights", {nodes, sums, scales, weights}, p, {div_up(tree.nodes.size(), 256), groups, 1});
  record("vector_leaf_update", command.wait());
  std::memcpy(tree.leaf_weights.data(), weights.data(), tree.leaf_weights.size() * sizeof(float));
}
}  // namespace metalgb
