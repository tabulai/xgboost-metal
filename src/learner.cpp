#include "metalgb/engine.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>

namespace metalgb {
struct PendingQuantize {
  Buffer source, scales, output;
  GradientParams params{};
  bool active{false};
  bool allow_skip_long2{false};
};
void set_pending_quantize(PendingQuantize* pending) noexcept;
}  // namespace metalgb

namespace metalgb {
namespace {
template<class T> Buffer upload(std::vector<T> const& v) { return Buffer(v.data(), v.size() * sizeof(T)); }

// Adapted from XGBoost's gbm::MakeRandomProjection (XGBoost Contributors,
// Apache-2.0). Draw columns in the same order and orthogonalize them twice.
// All parallel trees in a boosting round share this small basis.
Buffer projection_basis(u32 seed, u32 targets, u32 components) {
  std::mt19937 generator(seed);
  std::normal_distribution<double> normal;
  Buffer basis(checked_product(checked_product(targets, components), sizeof(double)));
  auto q = [&](std::size_t t, u32 j) -> double& { return basis.as<double>()[t * components + j]; };
  for (u32 j = 0; j < components; ++j) {
    for (u32 t = 0; t < targets; ++t) q(t, j) = normal(generator);
    for (int pass = 0; pass < 2; ++pass) {
      for (u32 prev = 0; prev < j; ++prev) {
        double dot = 0;
        for (u32 t = 0; t < targets; ++t) dot += q(t, prev) * q(t, j);
        for (u32 t = 0; t < targets; ++t) q(t, j) -= dot * q(t, prev);
      }
    }
    double norm = 0;
    for (u32 t = 0; t < targets; ++t) norm += q(t, j) * q(t, j);
    norm = std::sqrt(norm);
    require(norm > 0, "Cannot normalize projection basis.");
    for (u32 t = 0; t < targets; ++t) q(t, j) /= norm;
  }
  return basis;
}
}  // namespace

bool Learner::needs_prediction_transform(u32 objective, u32 groups, bool evaluation) {
  switch (objective) {
    case 1: case 3: case 4: case 5: case 7: case 8: case 10: case 16: case kSquaredLog1p: return true;
    case 12: case 13: return groups > 1;
    case 15: return !evaluation;
    default: return false;
  }
}
Learner::Learner() { Runtime::get(); }
Learner::~Learner() { abandon_rounds(); }
Buffer Learner::pooled_buffer(std::vector<Buffer>& pool, std::size_t bytes) {
  // A pooled buffer is free once the pool holds its only host reference:
  // no cache, recipe, caller result or round in flight can still read it.
  Buffer* best = nullptr;
  for (auto& buffer : pool)
    if (buffer.use_count() == 1 && buffer.size() >= bytes && (!best || buffer.size() < best->size())) best = &buffer;
  if (best) return best->prefix(bytes);
  if (pool.size() >= 256) std::erase_if(pool, [](Buffer const& buffer) { return buffer.use_count() == 1; });
  return pool.emplace_back(bytes).prefix(bytes);
}
Buffer Learner::round_output(std::size_t bytes) { return pooled_buffer(round_output_pool_, bytes); }
Buffer Learner::hist_pool(std::size_t bytes) { return pooled_buffer(hist_pool_, bytes); }
void Learner::retire_round() {
  auto round = std::move(inflight_.front());
  inflight_.pop_front();
  auto round_id = round.trees.front().round;
  auto trees_before = trees.size();
  try {
    record("gradient_tree", round.command->wait());
    for (auto const& r : round.trees) {
      u32 levels = 0;
      auto tree = replay_gpu_tree(r, levels);
      // The next round's margins were computed from the emitted table, so it
      // must equal the host model byte for byte before the tree is published.
      auto const& meta = *r.meta.as<TreeMeta>();
      require(meta.count == tree.nodes.size() &&
              !std::memcmp(r.nodes.data(), tree.nodes.data(), tree.nodes.size() * sizeof(Node)),
              "GPU-emitted tree nodes differ from the host replay.");
      trees.push_back(std::move(tree));
      if (r.round == async_tuning_round_) {
        active_tuning["gpu_tree_levels"] = levels;
        if (r.unit_mismatch)
          active_tuning["histogram_unit_hessian"] =
              !reinterpret_cast<GradCert const*>(r.unit_mismatch.as<Pair>() + r.unit_groups)[r.group].unit_mismatch;
      }
    }
  } catch (...) {
    // Every later round derived its gradients from this round's margins.
    // Drop them and recompute training margins from the retained model.
    // Entries stay in place: an update interrupted by this retirement may
    // still reference its cache.
    trees.resize(trees_before);
    abandon_rounds();
    rounds = round_id;
    for (auto& cache : prediction_caches_) { cache.set_margins({}, 0); cache.deferred.reset(); }
    throw;
  }
}
void Learner::abandon_rounds() noexcept {
  for (auto& round : inflight_) {
    try { round.command->wait(); } catch (...) {}
  }
  inflight_.clear();
}
void Learner::drain() { while (!inflight_.empty()) retire_round(); }
std::string Learner::str(std::string_view key, std::string fallback) const {
  auto it = params.find(key); return it == params.end() ? fallback : it->second;
}
float Learner::number(std::string_view key, float fallback) const {
  auto it = params.find(key);
  if (it == params.end()) return fallback;
  std::size_t read;
  float value = std::stof(it->second, &read);
  if (read != it->second.size() || !std::isfinite(value))
    throw std::invalid_argument("Invalid value for " + std::string(key));
  return value;
}
u32 Learner::integer(std::string_view key, u32 fallback) const {
  auto it = params.find(key);
  if (it == params.end()) return fallback;
  std::size_t read;
  double value = std::stod(it->second, &read);
  if (read != it->second.size() || !(value >= 0 && value <= UINT32_MAX && std::floor(value) == value))
    throw std::invalid_argument("Invalid nonnegative integer parameter: " + std::string(key));
  return static_cast<u32>(value);
}
bool Learner::boolean(std::string_view key, bool fallback) const {
  auto it = params.find(key);
  if (it == params.end()) return fallback;
  if (it->second == "1" || it->second == "0") return it->second == "1";
  auto value = it->second;
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return std::tolower(c); });
  if (value != "true" && value != "false")
    throw std::invalid_argument("Invalid boolean parameter: " + std::string(key));
  return value == "true";
}
void Learner::configure_rng() {
  auto seed = str("seed", "0");
  if (seed != rng_seed_) {
    std::size_t read;
    auto value = std::stoll(seed, &read);
    require(read == seed.size(), "Invalid random seed.");
    rng_.seed(static_cast<std::mt19937::result_type>(value));
    rng_seed_ = std::move(seed);
  }
}
u32 Learner::random_seed() const {
  std::size_t read;
  auto seed = str("seed", "0");
  auto value = std::stoll(seed, &read);
  require(read == seed.size(), "Invalid random seed.");
  return static_cast<u32>(value);
}
void Learner::set_param(std::string key, std::string value) {
  linear_configuration_dirty_ = true;
  if (key == "eta") key = "learning_rate";
  if (key == "lambda") key = "reg_lambda";
  if (key == "alpha") key = "reg_alpha";
  if (key == "gamma") key = "min_split_loss";
  if (key == "n_jobs") key = "nthread";
  if (key == "random_state") key = "seed";
  if (key == "eval_metric") {
    if (std::find(metrics.begin(), metrics.end(), value) == metrics.end()) {
      metrics.push_back(value);
      if (value.starts_with("ndcg") || value.starts_with("map") || value.starts_with("pre@") ||
          value == "pre" || value == "pre-")
        ranking_metric_configs_[value] = ranking_metric_config(value).at("lambdarank_param");
    }
    return;
  }
  if (key == "device") require(value == "metal" || value == "metal:0" || value == "gpu" || value == "gpu:0", "This build supports only device='metal' (Apple GPU). No CPU or CUDA backend is present.");
  if (initialized && (key == "base_score" || key == "objective" || key == "num_class" || key == "num_target" || key == "quantile_alpha" || key == "expectile_alpha")) {
    auto current = params.find(key);
    if (current == params.end() || current->second != value) {
      configuration_dirty_ = true;
      if (key == "base_score") base_score_changed_ = true;
    }
  }
  bool metric_gain = key == "ndcg_exp_gain";
  params[std::move(key)] = std::move(value);
  if (metric_gain) for (auto& [name, config] : ranking_metric_configs_)
    if (name.starts_with("ndcg")) config["ndcg_exp_gain"] = boolean("ndcg_exp_gain", true) ? "1" : "0";
}
void Learner::configure() {
  // Booster switches, update mode and output/base-score changes rewrite the
  // model below. Retire committed asynchronous rounds first.
  if (!inflight_.empty() && (str("booster", "gbtree") != "gbtree" || configuration_dirty_ ||
                             str("process_type", "default") != "default")) drain();
  if (str("booster", "gbtree") == "dart") {
    static std::once_flag warned;
    std::call_once(warned, [this] {
      if (integer("verbosity", 1)) warning("`booster=dart` is deprecated. Use the tree booster directly with dropout parameters like `rate_drop`, `skip_drop`, or `one_drop`.");
    });
    params["booster"] = "gbtree";
  }
  configure_rng();
  (void)boolean("seed_per_iteration", false);
  if ((is_linear() && (!trees.empty() || !trees_to_update_.empty())) || (!is_linear() && !linear_weights.empty())) {
    trees.clear(); tree_weights_.clear(); linear_weights.clear(); dropped_trees_.clear();
    trees_to_update_.clear(); update_original_weights_ = false;
    linear_mass_ = {}; linear_previous_ = {}; linear_order_.clear(); linear_converged_ = false;
    rounds = 0; reset(false);
  }
  if (is_linear()) configure_linear();
  else { (void)dropout_parameters(); configure_tree(); }
  if (!params.contains("objective") && integer("num_class", num_class) > 1)
    params["objective"] = "multi:softmax";
  if (ranking_objective_cache_ && ranking_objective_cache_->parameters.at("objective") != objective()) {
    ranking_objective_cache_.reset();
    ranking_bias_plus_ = {}; ranking_bias_minus_ = {}; ranking_bias_work_initialized_ = false;
  }
  if (!initialized || !configuration_dirty_) return;
  auto obj = objective();
  auto classes = integer("num_class", num_class), targets = integer("num_target", num_target);
  if (obj == 12 || obj == 13 || obj == 14) {
    auto count = obj == 14 ? 2u : static_cast<u32>(loss_alphas(obj == 12 ? "quantile" : "expectile").size());
    require(targets == 1 || targets == count, "num_target does not match the objective output count.");
    targets = count;
  }
  auto outputs = std::max({1u, classes, targets});
  require(linear_weights.empty() || groups == outputs, "The output count cannot change for an initialized linear model.");
  require(std::all_of(trees.begin(), trees.end(), [&](auto const& tree) { return tree.group < outputs; }),
          "The output count cannot exclude groups used by existing trees.");
  std::vector<float> scores = base_score;
  if (base_score_changed_) {
    auto value = parse_json(str("base_score"));
    scores = value.is_array() ? value.get<std::vector<float>>() : std::vector<float>{value.get<float>()};
  }
  if (scores.size() == 1) scores.resize(outputs, scores[0]);
  require(scores.size() == outputs, "base_score must have one entry per output group.");
  auto margins = score_margins(scores);
  num_class = classes; num_target = targets; groups = outputs;
  base_score = std::move(scores); base_margin = std::move(margins);
  configuration_dirty_ = false; base_score_changed_ = false;
  reset(false);
}
u32 Learner::objective() const {
  static std::map<std::string, u32, std::less<>> const objectives{
    {"reg:squarederror", 0}, {"reg:linear", 0}, {"binary:logistic", 1}, {"reg:logistic", 1},
    {"binary:logitraw", 2}, {"multi:softprob", 3}, {"multi:softmax", 4}, {"count:poisson", 5},
    {"reg:squaredlogerror", 6}, {"reg:squaredlog1perror", kSquaredLog1p}, {"reg:gamma", 7}, {"reg:tweedie", 8}, {"reg:pseudohubererror", 9},
    {"binary:hinge", 10}, {"reg:absoluteerror", 11}, {"reg:quantileerror", 12},
    {"reg:expectileerror", 13}, {"reg:normal", 14}, {"survival:aft", 15}, {"survival:cox", 16},
    {"rank:ndcg", 17}, {"rank:map", 18}, {"rank:pairwise", 19}};
  auto name = str("objective", "reg:squarederror");
  auto it = objectives.find(name);
  if (it == objectives.end())
    throw std::invalid_argument("Objective is not implemented by the Metal backend: " + name);
  return it->second;
}
void Learner::initialize(Matrix const& data, bool custom) {
  configure();
  auto obj = objective();
  if (is_ranking(obj)) (void)ranking_parameters(data.rows);
  auto levels = obj == 12 || obj == 13 ? loss_alphas(obj == 12 ? "quantile" : "expectile") : std::vector<float>{};
  if (obj == 12) require(data.label_cols == 1, "Multi-target is not yet supported by the quantile loss.");
  if (obj == 13) require(data.label_cols == 1, "Multi-target is not yet supported by the expectile loss.");
  if (obj == 14) require(data.label_cols == 1, "Normal regression requires a single response column.");
  if (obj == 15 || obj == 16)
    require(data.label_cols == 1 && integer("num_class", 0) == 0, "Multioutput survival regression is not supported.");
  if (is_ranking(obj))
    require(data.label_cols == 1 && integer("num_class", 0) == 0, "Multioutput ranking is not supported.");
  if (obj == 15) {
    (void)aft_parameters(data.rows);
    require(custom || (data.get_info("label_lower_bound").size() == data.rows &&
                       data.get_info("label_upper_bound").size() == data.rows),
            "AFT requires one label_lower_bound and label_upper_bound per row.");
  }
  require(data.cols > 0, "Data must contain at least one feature.");
  require(data.rows > 0 || is_tree_update() || obj == 0 || obj == 15 || is_ranking(obj), "Training data must contain at least one row.");
  require(custom || obj == 15 || data.get_info("label").size() == static_cast<std::size_t>(data.rows) * data.label_cols, "Labels must be provided for training.");
  auto expected_weights = is_ranking(obj) ? (data.group_ptr.empty() ? 1 : data.group_ptr.size() - 1) : data.rows;
  require(data.get_info("weight").empty() || data.get_info("weight").size() == expected_weights,
          is_ranking(obj) ? "Ranking weights must have one entry per query group." : "Number of weights must equal the number of rows.");
  // These checks depend only on parameters. While the parameters equal the
  // last fully validated set (metal_parameter_snapshot), skip re-parsing them.
  bool snapshot = integer("metal_parameter_snapshot", 1) != 0;
  bool validate = !snapshot || params != validated_params_;
  if (validate && (obj == 1 || obj == 2)) require(number("scale_pos_weight", 1) >= 0, "scale_pos_weight must be nonnegative.");
  if (validate) require(is_linear() || str("booster", "gbtree") == "gbtree", "Booster is not implemented by the Metal backend: " + str("booster"));
  if (is_linear()) {
    require(!data.is_quantile, "gblinear does not support QuantileDMatrix.");
    require(std::none_of(data.feature_types.begin(), data.feature_types.end(), [](auto const& type) { return type == "c"; }),
            "Categorical features are not supported by gblinear.");
    require(!is_ranking(obj) || data.get_info("weight").empty() || data.get_info("weight").size() == data.rows,
            "gblinear cannot normalize query weights as per-row instance weights.");
  } else if (validate) {
  if (!params.contains("updater"))
    require(str("tree_method", "hist") == "hist" || str("tree_method", "hist") == "auto", "Metal tree training requires tree_method='hist' or 'auto'.");
  else require(str("tree_method", "hist") == "hist" || str("tree_method") == "auto" || str("tree_method") == "exact" || str("tree_method") == "approx", "Invalid tree_method.");
  require(str("grow_policy", "depthwise") == "depthwise" || str("grow_policy") == "lossguide", "grow_policy must be depthwise or lossguide.");
  require(str("multi_strategy", "one_output_per_tree") == "one_output_per_tree" || str("multi_strategy") == "multi_output_tree",
          "multi_strategy must be one_output_per_tree or multi_output_tree.");
  require(str("sampling_method", "uniform") == "uniform" || str("sampling_method") == "gradient_based",
          "sampling_method must be uniform or gradient_based.");
  require(integer("max_cat_to_onehot", UINT32_MAX) >= 1 && integer("max_cat_threshold", 64) >= 1,
          "Categorical split thresholds must be positive.");
  for (auto key : {"reg_lambda", "reg_alpha", "min_child_weight", "min_split_loss", "max_delta_step", "learning_rate", "scale_pos_weight"}) require(number(key, 0) >= 0, "Parameter must be nonnegative: " + std::string(key));
  for (auto key : {"subsample", "colsample_bytree", "colsample_bylevel", "colsample_bynode"}) {
    auto value = number(key, 1); require(value >= 0 && value <= 1, "Sampling fractions must be in [0, 1].");
  }
  require(is_tree_update() || integer("max_depth", 6) <= 30 || integer("max_leaves", 0), "max_depth must not exceed 30 unless max_leaves is constrained.");
  require(integer("max_leaves", 0) <= (static_cast<u32>(INT32_MAX) + 1) / 2, "max_leaves exceeds the tree node index range.");
  require(is_tree_update() || integer("max_depth", 6) || integer("max_leaves", 0), "max_depth and max_leaves cannot both be unconstrained.");
  require(integer("num_parallel_tree", 1) > 0, "num_parallel_tree must be positive.");
  }
  auto classes = integer("num_class", 0);
  if (!custom && (validated_matrix_.lock().get() != &data || validated_generation_ != data.generation ||
                  validated_objective_ != obj || validated_classes_ != classes)) {
    auto const& labels = data.get_info("label");
    if (obj == 1 || obj == 2 || obj == 10)
      require(std::all_of(labels.begin(), labels.end(), [](float y) { return y >= 0 && y <= 1; }), "label must be in [0,1] for logistic or hinge loss.");
    if (obj == 3 || obj == 4)
      require(std::all_of(labels.begin(), labels.end(), [=](float y) { return y >= 0 && y < classes && std::floor(y) == y; }), "Softmax labels must be integers in [0, num_class).");
    if (obj == 5 || obj == 8)
      require(std::all_of(labels.begin(), labels.end(), [](float y) { return y >= 0; }), "Labels must be nonnegative for Poisson and Tweedie losses.");
    if (obj == 7)
      require(std::all_of(labels.begin(), labels.end(), [](float y) { return y > 0; }), "label must be positive for gamma regression.");
    if (obj == 6 || obj == kSquaredLog1p)
      require(std::all_of(labels.begin(), labels.end(), [](float y) { return y > -1; }), "label must be greater than -1 for squared log error.");
    validated_matrix_ = data.weak_from_this(); validated_generation_ = data.generation;
    validated_objective_ = obj; validated_classes_ = classes;
  }
  if (validate) {
    if (obj == 8) require(number("tweedie_variance_power", 1.5f) >= 1 && number("tweedie_variance_power", 1.5f) < 2, "tweedie_variance_power must be in [1, 2).");
    if (obj == 9) require(number("huber_slope", 1) > 0, "huber_slope must be positive.");
    if (snapshot) validated_params_ = params;
  }
  if (initialized) {
    require(num_feature == data.cols, "Number of columns does not match the trained model.");
    require(custom || num_target == (obj == 14 ? 2 : !levels.empty() ? levels.size() : data.label_cols) || num_class > 0,
            "Label shape does not match the model.");
    return;
  }
  num_feature = data.cols; num_class = integer("num_class", 0);
  num_target = obj == 14 ? 2 : !levels.empty() ? levels.size() : custom ? integer("num_target", data.label_cols) : data.label_cols;
  if (obj == 3 || obj == 4) require(num_class >= 2 && data.label_cols == 1, "Multiclass requires num_class >= 2 and one label per row.");
  groups = std::max(num_class, num_target);
  auto requested_targets = integer("num_target", 1);
  require(requested_targets == 1 || requested_targets == num_target, "num_target does not match labels or objective outputs.");
  // The public adapter does not infer model feature metadata from empty data.
  if (data.rows) { feature_names = data.feature_names; feature_types = data.feature_types; }
  categories = data.categories;
  base_score.assign(groups, 0.5f); base_margin.assign(groups, 0.5f);
  bool boost_average = integer("boost_from_average", params.contains("base_score") ? 0 : 1) != 0;
  if (params.contains("base_score") && !boost_average) {
    auto text = str("base_score");
    if (!text.empty() && text[0] == '[') base_score = parse_json(text).get<std::vector<float>>();
    else base_score = {std::stof(text)};
    if (base_score.size() == 1) base_score.resize(groups, base_score[0]);
    require(base_score.size() == groups, "base_score must have one entry per output group.");
  } else if (boost_average && !custom && (obj == 11 || obj == 12)) {
    base_score = estimate_quantiles(data);
  } else if (boost_average && !custom && (obj == 13 || obj == 14)) {
    base_score = estimate_distribution(data);
  } else if (boost_average && !custom && (obj == 15 || obj == 16)) {
    base_score.assign(groups, obj == 16 ? 1.0f : 0.5f);
  } else if (boost_average && !custom && is_ranking(obj)) {
    base_score.assign(groups, 0);
  } else if (boost_average && !custom) {
    GradientParams p{data.rows, groups, data.label_cols, obj, static_cast<u32>(!data.get_info("weight").empty()), 0, 0, 0,
                     number("scale_pos_weight", 1), 1, number("huber_slope", 1), 0};
    Buffer partial(checked_product(checked_product(div_up(data.rows, 256), groups), kSurvivalSumBytes));
    Buffer values(groups * sizeof(float));
    Buffer scores(groups * sizeof(float)), margins(groups * sizeof(float));
    Command command("initialize base score");
    command.dispatch("base_partial", {data.labels, data.weights, partial}, p, {div_up(data.rows, 256), groups, 1});
    command.dispatch("base_reduce", {partial, values}, p, {div_up(groups, 64), 1, 1}, {64, 1, 1});
    command.dispatch("base_finalize", {values, scores, margins}, p, {div_up(groups, 64), 1, 1}, {64, 1, 1});
    record("base_score", command.wait());
    std::copy_n(scores.as<float>(), groups, base_score.begin());
    std::copy_n(margins.as<float>(), groups, base_margin.begin());
    if (obj == 10) for (u32 k = 0; k < groups; ++k) base_margin[k] = base_score[k] = (base_score[k] > 0.5f ? 1 : base_score[k] < 0.5f ? -1 : 0);
  }
  // A saved model contains scores, not margins. Use the same scalar conversion
  // as the model reader so GPU transcendental rounding cannot change a reload.
  base_margin = score_margins(base_score);
  initialized = true;
  forest_size_ = std::numeric_limits<std::size_t>::max();
  invalidate_shap();
}

void Learner::upload_model() {
  // A deferred prediction may retain this forest's buffers. Finish it before
  // any prefix relocation or upload can change shared storage.
  flush_prediction_caches();
  if (forest_size_ == trees.size()) return;
  // Published trees are immutable. Model replacement, reconfiguration and
  // update-mode transitions invalidate this prefix through reset().
  bool rebuild = forest_size_ > trees.size();
  if (rebuild) dropout_cache_ = {};
  auto first = rebuild ? 0 : forest_size_;
  auto nodes = rebuild ? 0 : forest_node_count_;
  auto categories = rebuild ? 0 : forest_category_count_;
  auto leaves = rebuild ? 0 : forest_leaf_count_;
  auto total_nodes = nodes, total_categories = categories, total_leaves = leaves;
  bool regular = rebuild || regular_scalar_forest_;
  bool vector = rebuild || regular_vector_forest_;
  auto add = [](std::size_t& count, std::size_t extra) {
    require(extra <= std::numeric_limits<std::size_t>::max() - count, "Forest size overflow.");
    count += extra;
  };
  for (std::size_t t = first; t < trees.size(); ++t) {
    add(total_nodes, trees[t].nodes.size());
    add(total_categories, trees[t].categories.size());
    add(total_leaves, trees[t].leaf_weights.size());
  }
  require(trees.size() <= UINT32_MAX && total_nodes <= UINT32_MAX && total_categories <= UINT32_MAX,
          "Forest exceeds 32-bit tree, node or category offsets.");
  auto reserve = [&](Buffer& buffer, std::size_t count, std::size_t old_count, std::size_t width) {
    auto used = checked_product(old_count, width);
    if (buffer.reserve(checked_product(count, width), used)) {
      ++forest_uploads.buffer_allocations;
      forest_uploads.bytes_relocated += used;
    }
  };
  reserve(forest_nodes_, total_nodes, nodes, sizeof(Node));
  reserve(forest_trees_, trees.size(), first, sizeof(TreeMeta));
  reserve(forest_categories_, total_categories, categories, sizeof(u32));
  reserve(forest_leaf_weights_, total_leaves, leaves, sizeof(float));
  // Dropout can renormalize old trees. Reuse the allocation but overwrite
  // every weight after the previous prediction has finished reading it.
  if (!tree_weights_.empty()) {
    auto bytes = checked_product(tree_weights_.size(), sizeof(float));
    forest_weights_.reserve(bytes, 0);
    std::memcpy(forest_weights_.data(), tree_weights_.data(), bytes);
  } else if (!forest_weights_) {
    forest_weights_ = upload(tree_weights_);
  }
  if (rebuild || !base_buffer_) base_buffer_ = upload(base_margin);
  auto* uploaded_trees = forest_trees_.as<TreeMeta>();
  auto* uploaded_nodes = forest_nodes_.as<Node>();
  auto* uploaded_categories = forest_categories_.as<u32>();
  auto* uploaded_leaves = forest_leaf_weights_.as<float>();
  for (std::size_t t = first; t < trees.size(); ++t) {
    auto const& tree = trees[t];
    uploaded_trees[t] = {static_cast<u32>(nodes), static_cast<u32>(tree.nodes.size()),
                         tree.group, tree.round, leaves, tree.outputs, 0};
    regular = regular && tree.outputs == 1 && tree.group == t % groups && tree.round == t / groups;
    vector = vector && tree.outputs > 1 && tree.outputs == groups && tree.round == t;
    if (!categories) {
      std::memcpy(uploaded_nodes + nodes, tree.nodes.data(), tree.nodes.size() * sizeof(Node));
      nodes += tree.nodes.size();
    } else {
      for (auto node : tree.nodes) {
        node.category_begin += categories;
        uploaded_nodes[nodes++] = node;
      }
    }
    if (!tree.categories.empty())
      std::memcpy(uploaded_categories + categories, tree.categories.data(), tree.categories.size() * sizeof(u32));
    if (!tree.leaf_weights.empty())
      std::memcpy(uploaded_leaves + leaves, tree.leaf_weights.data(), tree.leaf_weights.size() * sizeof(float));
    categories += tree.categories.size();
    leaves += tree.leaf_weights.size();
  }
  forest_uploads.bytes_uploaded += (trees.size() - first) * sizeof(TreeMeta) +
      (nodes - (rebuild ? 0 : forest_node_count_)) * sizeof(Node) +
      (categories - (rebuild ? 0 : forest_category_count_)) * sizeof(u32) +
      (leaves - (rebuild ? 0 : forest_leaf_count_)) * sizeof(float);
  forest_uploads.trees_uploaded += trees.size() - first;
  if (rebuild) ++forest_uploads.full_uploads;
  else ++forest_uploads.append_uploads;
  // Publish logical lengths last, so allocation failures leave a valid prefix
  // for the next attempt. GPU work is complete before these shared-buffer writes.
  forest_node_count_ = nodes; forest_category_count_ = categories; forest_leaf_count_ = leaves;
  regular_scalar_forest_ = regular && trees.size() == std::size_t(rounds) * groups;
  regular_vector_forest_ = vector && trees.size() == rounds;
  prediction_nodes_ = {};
  forest_size_ = trees.size();
}
Learner::PredictionCache& Learner::prediction_cache(Matrix const& data) {
  std::erase_if(prediction_caches_, [](auto const& entry) { return entry.matrix.expired(); });
  // Match the reference's per-thread, 64-entry FIFO and half-cache eviction.
  if (prediction_caches_.size() >= 64)
    prediction_caches_.erase(prediction_caches_.begin(), prediction_caches_.end() - 31);
  auto thread = std::this_thread::get_id();
  for (auto& entry : prediction_caches_)
    if (entry.thread == thread && entry.matrix.lock().get() == &data) return entry;
  return prediction_caches_.emplace_back(PredictionCache{data.weak_from_this(), thread, {}, 0, {}});
}
Buffer Learner::encode_deferred_prediction(DeferredPrediction& deferred, Command& command) {
  if (!deferred.output)
    deferred.output = Buffer(checked_product(checked_product(deferred.params.rows, deferred.params.groups), sizeof(float)));
  auto const& b = deferred.inputs;
  if (deferred.csr_col_idx)
    command.dispatch("predict_csr", {b[0], deferred.csr_col_idx, deferred.csr_val, b[1], b[2], b[3], b[4],
                                     deferred.output, b[5], b[6], b[7], b[8]},
                     deferred.params, {div_up(deferred.params.rows, 256), deferred.params.groups, 1});
  else if (deferred.bins) {
    u32 cap = std::min<u32>(deferred.tree_node_cap ? deferred.tree_node_cap : 2048u, 2048u);
    u32 bin_mode = deferred.bin_nodes ? (b[5].native() != b[2].native() ? 2u : 1u) : 0u;
    PredictBinsParams bp{deferred.params, deferred.hist_bins, bin_mode, cap};
    std::size_t tg_bytes = std::max<std::size_t>(16u, ((std::size_t(cap) * sizeof(PredictBinNode) + 15u) & ~std::size_t{15u}));
    command.dispatch("predict_bins", {b[0], b[1], b[2], b[3], b[4], deferred.output, b[5], b[6], b[7], b[8],
                                      deferred.bins, deferred.cuts, deferred.cut_counts,
                                      deferred.bin_nodes ? deferred.bin_nodes : b[1]},
                     bp, {div_up(deferred.params.rows, 256), deferred.params.groups, 1}, {256, 1, 1}, tg_bytes);
  }
  else
    command.dispatch("predict", {b[0], b[1], b[2], b[3], b[4], deferred.output, b[5], b[6], b[7], b[8]},
                     deferred.params, {div_up(deferred.params.rows, 256), deferred.params.groups, 1});
  return deferred.output;
}
void Learner::finish_deferred_prediction(PredictionCache& cache) {
  cache.set_margins(cache.deferred->output, cache.deferred->rounds);
  cache.deferred.reset();
}
void Learner::flush_prediction_caches() {
  for (auto& cache : prediction_caches_) {
    if (!cache.deferred) continue;
    if (cache.matrix.expired()) { cache.deferred.reset(); continue; }
    try {
      Command command("update training predictions");
      encode_deferred_prediction(*cache.deferred, command);
      record("prediction_cache", command.wait());
      finish_deferred_prediction(cache);
    } catch (...) {
      // Keep only the known-good inputs. A retry must allocate a fresh output,
      // never publish a partial result from a failed or unsubmitted command.
      cache.deferred->output = {};
      throw;
    }
  }
}
Prediction Learner::predict(Matrix const& data, Json const& config, DenseIngest* pending) {
  drain();
  configure();
  if (config.value("training", false)) initialize(data, true);
  require(initialized, "Model is not yet initialized (not fitted).");
  require(config.value("type", 0u) != 5, "Approximate feature interactions are deprecated and no longer supported.");
  if (is_linear()) return predict_linear(data, config);
  require(num_feature == 0 || data.cols == num_feature, "Feature count does not match the model.");
  if (!num_feature) num_feature = data.cols;
  u32 type = config.value("type", 0u), begin = config.value("iteration_begin", 0u), end = config.value("iteration_end", 0u);
  if (!end) end = rounds;
  require(begin <= end && end <= rounds, "Invalid prediction iteration range.");
  require(type <= 6, "Invalid prediction type.");
  require(type < 2 || begin == 0 || std::none_of(trees.begin(), trees.end(),
              [begin](auto const& tree) { return tree.round < begin; }),
          "Leaf and contribution predictions support only iteration end; use model slicing for a nonzero start.");
  bool strict = config.value("strict_shape", false);
  bool vector_leaves = type == 6 && std::any_of(trees.begin(), trees.end(), [](auto const& tree) { return tree.outputs > 1; });
  require(!vector_leaves || type != 6 || !strict, "strict_shape with predict leaf is not supported when vector leaf trees are used.");
  bool selected_vector = type == 3 &&
      std::any_of(trees.begin(), trees.end(), [end](auto const& tree) { return tree.outputs > 1 && tree.round < end; });
  require(!selected_vector, "Approximate predict contribution support for multi-target trees is not implemented by the reference.");
  auto const& margins = data.get_info("base_margin");
  require(margins.empty() || margins.size() == static_cast<std::size_t>(data.rows) * groups, "base_margin shape must match rows and output groups.");
  upload_model();
  PredictParams p{data.rows, data.cols, groups, static_cast<u32>(trees.size()), begin, end, objective(), type,
                  static_cast<u32>(!margins.empty()), groups, 0, 0};
  auto masked = type < 2 && config.value("training", false) ? drop_trees() : std::vector<float>{};
  auto weights = masked.empty() ? forest_weights_ : upload(masked);
  p.has_tree_weights = !tree_weights_.empty();
  u32 prediction_threads = integer("metal_predict_threads", 64);
  require(prediction_threads == 32 || prediction_threads == 64 || prediction_threads == 128 || prediction_threads == 256,
          "metal_predict_threads must be 32, 64, 128 or 256.");
  auto cache_bytes = checked_product(checked_product(prediction_threads, data.cols | 1u), sizeof(float));
  bool shared_prediction = integer("metal_predict_shared", 0) && data.cols && cache_bytes <= 32 * 1024;
  // A regular scalar forest has exactly one tree per (round, group).
  // With just one output, parallel trees are also in accumulation order.
  // They can use the numeric walker with tree indices in place of rounds.
  // Small batches benefit from parallelism across trees. Publish the
  // packed nodes only after a successful command, never during training.
  bool unweighted_numeric = !forest_category_count_ && !p.has_tree_weights && masked.empty();
  bool parallel_numeric = type < 2 && groups == 1 && trees.size() > rounds && !data.is_sparse() &&
                          !forest_leaf_count_ && unweighted_numeric;
  bool compact = !shared_prediction &&
                 (regular_scalar_forest_ || regular_vector_forest_ || parallel_numeric || type == 6) &&
                 (data.rows >= 512 || type < 2 || type == 6) &&
                 forest_node_count_ && forest_node_count_ <= (1u << 22) &&
                 integer("metal_predict_tree_cached", 1);
  bool numeric = compact && (regular_scalar_forest_ || parallel_numeric) && unweighted_numeric;
  Buffer packed;
  auto pack = [&](Command& command) {
    if (prediction_nodes_) return prediction_nodes_;
    packed = Buffer::for_overwrite(checked_product(forest_node_count_, 4 * sizeof(u32)));
    command.dispatch("pack_prediction_nodes", {forest_nodes_, packed, forest_categories_}, static_cast<u32>(forest_node_count_),
                     {div_up(forest_node_count_, 256), 1, 1});
    return packed;
  };
  auto csr_compact = [&](Command& command, Buffer const& input, Buffer const& tree_meta,
                         Buffer const& margin, Buffer const& output) {
    // Short forests have little traversal to amortize clearing a wide
    // bitmap. Keep the small hash table for very sparse rows in that case.
    auto count = type == 6 ? p.trees : end - p.begin;
    bool bitmap = data.cols >= 256 && data.cols <= 4096 && (data.cols <= 1024 || count >= 16);
    bool sparse_wide = data.cols > 512 && data.sparse_->nnz <= std::uint64_t(data.rows) * 16;
    auto mode = integer("metal_predict_csr_table", bitmap ? 2 : sparse_wide ? 1 : 0);
    bitmap = mode == 2 && data.cols <= 4096;
    auto width = bitmap ? (type == 6 || data.rows < 8192 || data.cols > 2048 ? 16 : 8)
                        : (data.cols <= 128 || mode ? 8 : 16);
    auto lanes = integer("metal_predict_lanes", width);
    if ((lanes != 4 && lanes != 8 && lanes != 16) || !data.cols || (!mode && data.cols > 1024) ||
        data.rows > UINT32_MAX / lanes) return false;
    u32 words = bitmap ? div_up(data.cols, 16) : data.cols;
    auto threads = mode && !bitmap ? 16 * lanes : std::min(256u, kPredictCsrEntries / words * lanes) / 32 * 32;
    if (!threads) return false;
    auto scratch = bitmap ? (threads / lanes) * words * sizeof(u32) : 0;
    auto kernel = bitmap ? "predict_csr_bitmap_" : mode ? "predict_csr_table_" : "predict_csr_numeric_";
    command.dispatch(kernel + std::to_string(lanes),
                     {data.sparse_->csr_row_ptr, data.sparse_->csr_col_idx, input,
                      pack(command), tree_meta, base_buffer_, margin, output},
                     p, {div_up(data.rows, threads / lanes), type == 6 ? div_up(p.trees, lanes) : groups, 1},
                     {threads, 1, 1}, scratch);
    return true;
  };
  Prediction result;
  if (type >= 2 && type <= 4) {
    auto input = data.data_for_categories(categories);
    bool use_csr = data.is_sparse();
    Command command("predict");
    auto columns = static_cast<std::size_t>(data.cols) + 1;
    auto interactions = type == 4;
    auto elements = checked_product(checked_product(data.rows, groups), columns);
    if (interactions) elements = checked_product(elements, columns);
    auto bytes = checked_product(elements, sizeof(float));
    // Every first bucket initializes its output. Chunked interactions
    // explicitly clear the matrix before accumulating into it.
    result.values = Buffer::for_overwrite(bytes);
    if (type == 3) {
      upload_shap_means();
      u32 stride = data.cols <= 256 ? data.cols * (use_csr ? 2u : 1u) : 0;
      u32 threads = stride ? std::min(256u, 8192u / stride) / 32 * 32 : 0;
      if (compact && regular_scalar_forest_ && threads && end >= 2 && integer("metal_shap_fast", 1)) {
        struct PackedContributionParams { PredictParams p; u32 sparse; } args{p, static_cast<u32>(use_csr)};
        command.dispatch("approximate_packed",
                         {input, pack(command), forest_trees_, node_means_,
                          base_buffer_, data.margins, result.values, forest_categories_, weights, forest_nodes_,
                          use_csr ? data.sparse_->csr_row_ptr : base_buffer_,
                          use_csr ? data.sparse_->csr_col_idx : base_buffer_},
                         args, {div_up(data.rows, threads), groups, 1}, {threads, 1, 1},
                         threads * stride * sizeof(float));
      } else if (use_csr)
        command.dispatch("approximate_contributions_csr",
                         {data.sparse_->csr_row_ptr, data.sparse_->csr_col_idx, input,
                          forest_nodes_, forest_trees_, node_means_, base_buffer_, data.margins, result.values, forest_categories_, weights},
                         p, {div_up(data.rows, 64), groups, 1}, {64, 1, 1});
      else
        command.dispatch("approximate_contributions",
                         {input, forest_nodes_, forest_trees_, node_means_, base_buffer_, data.margins, result.values, forest_categories_, weights},
                         p, {div_up(data.rows, 64), groups, 1}, {64, 1, 1});
    } else {
      bool shap_fast_enabled = integer("metal_shap_fast", 1) != 0;
      if (shap_fast_enabled) upload_shap_tree();
      if (shap_fast_enabled && shap_tree_supported_) {
        // Compute selected-range expectations in float64 on host and combine with base_margin/base_score.
        std::vector<double> group_exp(groups, 0.0);
        for (auto const& entry : shap_tree_expectations_) {
          if (entry.round < begin || entry.round >= end) continue;
          double tw = tree_weights_.empty() ? 1.0 : double(tree_weights_[entry.tree_id]);
          group_exp[entry.group] += entry.expectation * tw;
        }
        std::vector<float> group_bias(groups);
        for (u32 g = 0; g < groups; ++g) {
          double base_val = p.has_margin ? 0.0 : double(base_margin[g]);
          group_bias[g] = static_cast<float>(base_val + group_exp[g]);
        }
        Buffer group_bias_buf = upload(group_bias);
        std::vector<Buffer> keepalive_bufs;

        auto align16 = [](std::size_t bytes) { return (bytes + 15u) & ~std::size_t(15u); };
        constexpr std::size_t kMaxTgBytes = 32u * 1024u;
        u32 stride = data.cols | 1u;

        auto pick_sgs = [&](std::size_t per_sg_bytes) -> u32 {
          u32 sgs = (per_sg_bytes <= 8192u) ? 2u : 1u;
          while (sgs > 1u && align16(per_sg_bytes * sgs) > kMaxTgBytes) sgs >>= 1;
          return std::max<u32>(1u, sgs);
        };

        auto ensure_quad = [&](u32 q) -> Buffer {
          if (q == 2u) { ensure_shap_quad2(); return shap_quad2_; }
          if (q == 3u) { ensure_shap_quad3(); return shap_quad3_; }
          if (q == 4u) { ensure_shap_quad4(); return shap_quad4_; }
          if (q == 5u) { ensure_shap_quad5(); return shap_quad5_; }
          ensure_shap_quad8();
          return shap_quad8_;
        };

        // Repeated CSR lookups at every internal node dominate exact
        // explanations even at moderate widths. Unpack once in the layout
        // used by the dense walk, bounded to 64 MiB of query scratch.
        auto xt_size = checked_product(data.rows, data.cols);
        bool unpack_csr = use_csr && xt_size && data.cols <= 1024u &&
                          xt_size <= (64u << 20) / sizeof(float) &&
                          boolean("metal_shap_csr_unpack", true);
        bool xt_transposed = false;
        auto ensure_xt = [&]() {
          if (xt_transposed) return;
          shap_xt_buf_.reserve(checked_product(xt_size, sizeof(float)), 0);
          ShapTreeParams tp{data.rows, data.cols, groups, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
          if (unpack_csr) {
            command.dispatch("sparse_fill_nan", {shap_xt_buf_}, xt_size, {div_up(xt_size, 256), 1, 1});
            if (data.sparse_->nnz) {
              command.dispatch("shap_scatter_xt",
                               {data.sparse_->csr_row_ptr, data.sparse_->csr_col_idx,
                                input, shap_xt_buf_},
                               tp, {div_up(data.rows, 256), 1, 1});
            }
          } else {
            command.dispatch("shap_transpose_x", {input, shap_xt_buf_}, tp,
                             {div_up(data.cols, 32u), div_up(data.rows, 32u), 1}, {32, 8, 1});
          }
          xt_transposed = true;
        };

        if (!interactions) {
          struct Bucket {
            u32 q_order;
            std::vector<ShapTreeMeta> metas;
            u32 max_stack{0}, max_quad{0}, max_distinct{0}, flags{0}, nodes{0};
          };
          std::array<Bucket, 5> raw{{{2u, {}}, {3u, {}}, {4u, {}}, {5u, {}}, {8u, {}}}};
          u32 total_nodes = 0;
          for (auto const& m : shap_tree_metas_host_) {
            if (m.round < begin || m.round >= end) continue;
            u32 tid = m.tree_id;
            u32 md = shap_tree_max_distincts_[tid];
            u32 ms = shap_tree_max_stack_depths_[tid];
            u32 mq = shap_tree_max_quad_depths_[tid];
            u32 fl = shap_tree_flags_[tid];
            u32 nc = shap_tree_node_counts_[tid];
            int b = (md <= 4u ? 0 : (md <= 6u ? 1 : (md <= 8u ? 2 : (md <= 10u ? 3 : 4))));
            raw[b].metas.push_back(m);
            raw[b].max_stack = std::max(raw[b].max_stack, ms);
            raw[b].max_quad = std::max(raw[b].max_quad, mq);
            raw[b].max_distinct = std::max(raw[b].max_distinct, md);
            raw[b].flags |= fl;
            raw[b].nodes += nc;
            total_nodes += nc;
          }

          auto merge_into = [](Bucket& src, Bucket& dst) {
            dst.metas.insert(dst.metas.end(), src.metas.begin(), src.metas.end());
            dst.max_stack = std::max(dst.max_stack, src.max_stack);
            dst.max_quad = std::max(dst.max_quad, src.max_quad);
            dst.max_distinct = std::max(dst.max_distinct, src.max_distinct);
            dst.flags |= src.flags;
            dst.nodes += src.nodes;
            src.metas.clear();
            src.nodes = 0;
          };

          // Single-bucket for Q<=4 (zero 2nd-pass overhead!). For Q>=5 (e.g. d10/d12),
          // split into at most 2 buckets: {all Q<=4 trees in Q4} + {Q>=5 trees} when Q<=4 is >=40% of nodes.
          int hi = -1;
          for (int i = 4; i >= 0; --i) if (!raw[i].metas.empty()) { hi = i; break; }
          if (hi > 0) {
            if (hi <= 2) {
              for (int i = 0; i < hi; ++i) if (!raw[i].metas.empty()) merge_into(raw[i], raw[hi]);
            } else {
              u32 le4_nodes = raw[0].nodes + raw[1].nodes + raw[2].nodes;
              if (le4_nodes >= (total_nodes * 2u) / 5u) {
                // Merge Q=2,3 into Q=4 bucket (single clean <=Q4 pass), and Q=5 into hi if hi==4.
                if (!raw[0].metas.empty()) merge_into(raw[0], raw[2]);
                if (!raw[1].metas.empty()) merge_into(raw[1], raw[2]);
                if (hi == 4 && !raw[3].metas.empty()) merge_into(raw[3], raw[4]);
              } else {
                for (int i = 0; i < hi; ++i) if (!raw[i].metas.empty()) merge_into(raw[i], raw[hi]);
              }
            }
          }

          std::vector<Bucket> buckets;
          for (auto& b : raw) if (!b.metas.empty()) buckets.push_back(std::move(b));
          if (buckets.empty()) buckets.push_back(Bucket{3u, {}, 1u, 1u, 0u, 0u, 0u});

          u32 simds_r64 = div_up(data.rows, 64u) * groups;
          u32 simds_r32 = div_up(data.rows, 32u) * groups;

          std::size_t col_sram32_bytes = std::size_t(data.cols) * 33u * sizeof(float);
          std::size_t csr_x_bytes = std::size_t(32u) * stride * sizeof(float);

          bool global_use_col_out = false;
          if (data.rows > 0 && data.cols > 0) {
            if (use_csr) {
              bool can_csr_sram = data.cols <= 48u && std::all_of(buckets.begin(), buckets.end(), [&](Bucket const& bk) {
                bool reg_ok = (bk.q_order == 2u && bk.max_quad <= 4u) || (bk.q_order == 3u && bk.max_quad <= 5u);
                u32 cap = std::max<u32>(1u, bk.max_stack);
                std::size_t sb = reg_ok ? 0u : std::size_t(cap) * bk.q_order * 32u * sizeof(float);
                return bk.q_order <= 5u && bk.max_stack <= 12u &&
                       align16(sb + col_sram32_bytes + csr_x_bytes) <= kMaxTgBytes;
              });
              global_use_col_out = !can_csr_sram;
            } else {
              global_use_col_out = true;
            }
          }

          // Zero-atomic K-way grid.z tree-chunking for ColMajorOut when base SIMDs < 1024!
          u32 col_chunks = 1u;
          bool prefer_r64 = !use_csr && simds_r64 >= 256u;
          if (global_use_col_out) {
            std::size_t single_outt_bytes = checked_product(checked_product(groups, data.cols),
                                                            checked_product(data.rows, sizeof(float)));
            u32 max_bk_trees = 0u;
            for (auto const& bk : buckets) max_bk_trees = std::max(max_bk_trees, static_cast<u32>(bk.metas.size()));
            u32 ref_simds = prefer_r64 ? simds_r64 : simds_r32;
            if (ref_simds < 1024u && max_bk_trees >= 16u && single_outt_bytes > 0) {
              u32 want = std::min<u32>(max_bk_trees / 8u, std::max<u32>(1u, 2048u / std::max<u32>(1u, ref_simds)));
              want = std::min<u32>(want, 4u);
              while (want > 1u && checked_product(want, single_outt_bytes) > 32u * 1024u * 1024u) want >>= 1;
              col_chunks = std::max<u32>(1u, want);
            }
            if (prefer_r64 && simds_r64 * col_chunks < 512u) prefer_r64 = false;
            shap_outt_buf_.reserve(checked_product(col_chunks, single_outt_bytes), 0);
          }

          for (std::size_t bi = 0; bi < buckets.size(); ++bi) {
            auto const& bk = buckets[bi];
            u32 q_order = bk.q_order;
            Buffer quad_buf = ensure_quad(q_order);
            // The fast walk uses 32-bit element offsets inside each
            // transposed feature plane. Chunk and group bases stay 64-bit.
            bool has_extra = xt_size > UINT32_MAX ||
                             ((bk.flags & (kShapTreeHasCat | kShapTreeHasSubnormal | kShapTreeVectorLeaf)) != 0u) ||
                             (p.has_tree_weights != 0u);
            u32 stack_cap = std::max<u32>(1u, bk.max_stack);
            // Keep the original CSR traversal and rounding order. The
            // register walk combines both sides of the last two levels.
            bool unpack = unpack_csr && global_use_col_out;
            bool reg_q2_ok = !unpack && q_order == 2u && bk.max_quad <= 4u;
            bool reg_q3_ok = !unpack && q_order == 3u && bk.max_quad <= 5u;
            std::size_t stk32_bytes = std::size_t(stack_cap) * q_order * 32u * sizeof(float);
            std::size_t stk64_bytes = stk32_bytes * 2u;

            bool reuse_all_metas = (buckets.size() == 1u) && (bk.metas.size() == shap_tree_metas_host_.size());
            Buffer const* meta_buf_ptr = &shap_tree_metas_;
            u32 meta_count = static_cast<u32>(bk.metas.size());
            if (!reuse_all_metas && !bk.metas.empty()) {
              keepalive_bufs.push_back(upload(bk.metas));
              meta_buf_ptr = &keepalive_bufs.back();
            }
            u32 pass_pad = (bi > 0 ? 1u : 0u) | (global_use_col_out ? (col_chunks << 8) : 0u);
            ShapTreeParams sp{data.rows, data.cols, groups, meta_count,
                              begin, end, p.has_margin, p.has_tree_weights,
                              stride, has_extra ? 1u : 0u, stack_cap, pass_pad};

            if (use_csr && !unpack) {
              bool use_col = global_use_col_out;
              bool use_sram = !use_col && data.cols > 0 && data.cols <= 48u && q_order <= 5u && bk.max_stack <= 12u;
              bool use_reg_stk = false;
              char const* kname = nullptr;
              if (q_order == 2u) {
                if (use_sram && reg_q2_ok) { kname = "shap_r32_csr_q2_reg_sram"; use_reg_stk = true; }
                else if (use_col) kname = "shap_r32_csr_q2_stk_col";
                else kname = "shap_r32_csr_q2_deep_glob";
              } else if (q_order == 3u) {
                if (use_sram && reg_q3_ok) { kname = "shap_r32_csr_q3_reg_sram"; use_reg_stk = true; }
                else if (use_col) kname = "shap_r32_csr_q3_stk_col";
                else kname = "shap_r32_csr_q3_deep_glob";
              } else if (q_order == 4u) {
                if (use_sram) kname = "shap_r32_csr_q4_sram";
                else if (use_col) kname = "shap_r32_csr_q4_stk_col";
                else kname = "shap_r32_csr_q4_deep_glob";
              } else if (q_order == 5u) {
                if (use_sram) kname = "shap_r32_csr_q5_sram";
                else if (use_col) kname = "shap_r32_csr_q5_stk_col";
                else kname = "shap_r32_csr_q5_deep_glob";
              } else {
                kname = use_col ? "shap_r32_csr_q8_col" : "shap_r32_csr_q8_glob";
              }
              std::size_t sb = use_reg_stk ? 0u : stk32_bytes;
              std::size_t per_sg_bytes = use_sram ? (sb + col_sram32_bytes + csr_x_bytes) : sb;
              u32 sgs = pick_sgs(per_sg_bytes);
              std::size_t tg_bytes = align16(per_sg_bytes * sgs);
              u32 tg_threads = sgs * 32u;
              Buffer const& dst_buf = use_col ? shap_outt_buf_ : result.values;
              u32 grid_z = use_col ? col_chunks : 1u;
              command.dispatch(kname,
                               {data.sparse_->csr_row_ptr, data.sparse_->csr_col_idx, input,
                                shap_tree_nodes_, *meta_buf_ptr, quad_buf, shap_cat_nodes_,
                                shap_tree_categories_, shap_tree_leaf_values_, group_bias_buf,
                                data.margins, weights, dst_buf},
                               sp, {div_up(data.rows, tg_threads), groups, grid_z}, {tg_threads, 1, 1}, tg_bytes);
            } else {
              bool use_col = global_use_col_out;
              bool want_xt = use_col && data.rows > 0 && data.cols > 0;
              // Two rows per thread need twice the scratch for the value stack.
              bool can_r64 = want_xt && prefer_r64 && q_order <= 5u &&
                             bk.max_stack <= (q_order <= 3u ? 8u : 12u) &&
                             align16(stk64_bytes) <= kMaxTgBytes;
              bool kernel_uses_xt = false;
              bool kernel_is_r64 = false;
              bool use_reg_stk = false;
              char const* kname = nullptr;
              if (can_r64) {
                kernel_uses_xt = true;
                kernel_is_r64 = true;
                if (q_order == 2u) kname = has_extra ? "shap_r64_q2_col_full" : "shap_r64_q2_col_fast";
                else if (q_order == 3u) kname = has_extra ? "shap_r64_q3_col_full" : "shap_r64_q3_col_fast";
                else if (q_order == 4u) kname = has_extra ? "shap_r64_q4_col_full" : "shap_r64_q4_col_fast";
                else kname = has_extra ? "shap_r64_q5_col_full" : "shap_r64_q5_col_fast";
              } else if (want_xt) {
                kernel_uses_xt = true;
                if (reg_q2_ok) { kname = has_extra ? "shap_r32_q2_reg_col_full" : "shap_r32_q2_reg_col_fast"; use_reg_stk = true; }
                else if (reg_q3_ok) { kname = has_extra ? "shap_r32_q3_reg_col_full" : "shap_r32_q3_reg_col_fast"; use_reg_stk = true; }
                else if (q_order == 2u) kname = "shap_r32_q2_deep_col";
                else if (q_order == 3u) kname = has_extra ? "shap_r32_q3_stk_col_full" : "shap_r32_q3_stk_col_fast";
                else if (q_order == 4u) kname = has_extra ? "shap_r32_q4_stk_col_full" : "shap_r32_q4_stk_col_fast";
                else if (q_order == 5u) kname = has_extra ? "shap_r32_q5_stk_col_full" : "shap_r32_q5_stk_col_fast";
                else kname = "shap_r32_q8_xt_col";
              } else {
                if (q_order == 2u) kname = "shap_r32_q2_deep_glob";
                else if (q_order == 3u) kname = "shap_r32_q3_deep_glob";
                else if (q_order == 4u) kname = "shap_r32_q4_deep_glob";
                else if (q_order == 5u) kname = "shap_r32_q5_deep_glob";
                else kname = "shap_r32_q8_glob";
              }
              if (kernel_uses_xt) ensure_xt();
              std::size_t per_sg_bytes = kernel_is_r64 ? stk64_bytes : (use_reg_stk ? 0u : stk32_bytes);
              u32 sgs = pick_sgs(per_sg_bytes);
              std::size_t tg_bytes = align16(per_sg_bytes * sgs);
              u32 tg_threads = sgs * 32u;
              u32 rows_per_tg = sgs * (kernel_is_r64 ? 64u : 32u);
              u32 grid_z = use_col ? col_chunks : 1u;
              Buffer const& feat_buf = kernel_uses_xt ? shap_xt_buf_ : input;
              Buffer const& dst_buf = use_col ? shap_outt_buf_ : result.values;
              command.dispatch(kname,
                               {feat_buf, shap_tree_nodes_, *meta_buf_ptr, quad_buf, shap_cat_nodes_,
                                shap_tree_categories_, shap_tree_leaf_values_, group_bias_buf,
                                data.margins, weights, dst_buf},
                               sp, {div_up(data.rows, rows_per_tg), groups, grid_z}, {tg_threads, 1, 1}, tg_bytes);
            }
          }
          if (global_use_col_out) {
            ShapTreeParams tp{data.rows, data.cols, groups, 0u, begin, end, p.has_margin, 0u, 0u, 0u, 0u, col_chunks << 8};
            command.dispatch("shap_transpose_out_bias",
                             {shap_outt_buf_, group_bias_buf, data.margins, result.values},
                             tp, {div_up(data.cols, 32u), div_up(data.rows, 32u), groups}, {32, 8, 1});
          }
        } else {
          // Pairwise SHAP interactions (pure-register RegStackInter for GL-2/3/4 depth<=8, GL-8 r4 fallback)!
          struct IBucket {
            u32 q_order;
            std::vector<ShapTreeMeta> metas;
            u32 max_stack{0}, nodes{0};
          };
          std::array<IBucket, 4> iraw{{{2u, {}}, {3u, {}}, {4u, {}}, {8u, {}}}};
          for (auto const& m : shap_tree_metas_host_) {
            if (m.round < begin || m.round >= end) continue;
            u32 tid = m.tree_id;
            u32 md = shap_tree_max_distincts_[tid];
            u32 ms = shap_tree_max_stack_depths_[tid];
            u32 nc = shap_tree_node_counts_[tid];
            int b = 3;
            if (md <= 4u && ms <= 4u) b = 0;
            else if (md <= 6u && ms <= 5u) b = 1;
            else if (md <= 8u && ms <= 7u) b = 2;
            iraw[b].metas.push_back(m);
            iraw[b].max_stack = std::max(iraw[b].max_stack, ms);
            iraw[b].nodes += nc;
          }
          auto imerge = [](IBucket& src, IBucket& dst) {
            dst.metas.insert(dst.metas.end(), src.metas.begin(), src.metas.end());
            dst.max_stack = std::max(dst.max_stack, src.max_stack);
            dst.nodes += src.nodes;
            src.metas.clear();
            src.nodes = 0;
          };
          // Single-bucket across r32 tiers (avoids extra chunked launch overhead on d6/d8).
          int hi_r32 = -1;
          for (int i = 2; i >= 0; --i) if (!iraw[i].metas.empty()) { hi_r32 = i; break; }
          for (int i = 0; i < hi_r32; ++i) if (!iraw[i].metas.empty()) imerge(iraw[i], iraw[hi_r32]);

          std::vector<IBucket> r32_buckets;
          for (int i = 0; i < 3; ++i) if (!iraw[i].metas.empty()) r32_buckets.push_back(std::move(iraw[i]));
          bool has_q8 = !iraw[3].metas.empty();
          if (r32_buckets.empty() && !has_q8) r32_buckets.push_back(IBucket{3u, {}, 1u, 0u});

          std::size_t diag_bytes = align16(std::size_t(data.cols) * 33u * sizeof(float));
          bool diag_fits = data.cols > 0 && data.cols <= 256u && diag_bytes <= kMaxTgBytes;
          u32 row_simds = div_up(data.rows, 32u) * groups;
          u32 total_r32_trees = 0;
          for (auto const& b : r32_buckets) total_r32_trees += static_cast<u32>(b.metas.size());
          bool dense_can_xt = (!use_csr || unpack_csr) && data.rows > 0 && data.cols > 0;
          bool use_chunked = !r32_buckets.empty() && (use_csr || dense_can_xt) && diag_fits &&
                             total_r32_trees >= 8u && row_simds < 512u;

          bool output_initialized = false;
          if (!r32_buckets.empty()) {
            if (dense_can_xt) ensure_xt();
            if (use_chunked) {
              command.zero(result.values);
              for (auto const& bk : r32_buckets) {
                Buffer quad_buf = ensure_quad(bk.q_order);
                u32 t_cnt = static_cast<u32>(bk.metas.size());
                u32 chunks = std::min<u32>(std::max<u32>(1u, t_cnt / 4u),
                                           std::max<u32>(1u, 512u / std::max<u32>(1u, row_simds)));
                chunks = std::min<u32>(chunks, 16u);
                bool reuse_all = (r32_buckets.size() == 1u) && !has_q8 && (bk.metas.size() == shap_tree_metas_host_.size());
                Buffer const* meta_ptr = &shap_tree_metas_;
                if (!reuse_all) {
                  keepalive_bufs.push_back(upload(bk.metas));
                  meta_ptr = &keepalive_bufs.back();
                }
                ShapTreeParams sp{data.rows, data.cols, groups, t_cnt,
                                  begin, end, p.has_margin, p.has_tree_weights,
                                  stride, 1u, std::max<u32>(1u, bk.max_stack), chunks};
                if (use_csr && !unpack_csr) {
                  char const* kname = bk.q_order == 2u ? "shap_inter_chunked_csr_q2"
                                                       : (bk.q_order == 3u ? "shap_inter_chunked_csr_q3"
                                                                           : "shap_inter_chunked_csr_q4");
                  command.dispatch(kname,
                                   {data.sparse_->csr_row_ptr, data.sparse_->csr_col_idx, input,
                                    shap_tree_nodes_, *meta_ptr, quad_buf, shap_cat_nodes_,
                                    shap_tree_categories_, shap_tree_leaf_values_, weights, result.values},
                                   sp, {div_up(data.rows, 32u), groups, chunks}, {32, 1, 1}, diag_bytes);
                } else {
                  char const* kname = bk.q_order == 2u ? "shap_inter_chunked_q2"
                                                       : (bk.q_order == 3u ? "shap_inter_chunked_q3"
                                                                           : "shap_inter_chunked_q4");
                  command.dispatch(kname,
                                   {shap_xt_buf_, shap_tree_nodes_, *meta_ptr, quad_buf, shap_cat_nodes_,
                                    shap_tree_categories_, shap_tree_leaf_values_, weights, result.values},
                                   sp, {div_up(data.rows, 32u), groups, chunks}, {32, 1, 1}, diag_bytes);
                }
              }
              ShapTreeParams mp{data.rows, data.cols, groups, 0u, begin, end, p.has_margin, 0u, 0u, 0u, 0u, 0u};
              command.dispatch("shap_inter_mirror_bias",
                               {result.values, group_bias_buf, data.margins},
                               mp, {data.rows, groups, 1}, {32, 1, 1});
              output_initialized = true;
            } else {
              for (std::size_t bi = 0; bi < r32_buckets.size(); ++bi) {
                auto const& bk = r32_buckets[bi];
                Buffer quad_buf = ensure_quad(bk.q_order);
                bool reuse_all = (r32_buckets.size() == 1u) && !has_q8 && (bk.metas.size() == shap_tree_metas_host_.size());
                Buffer const* meta_ptr = &shap_tree_metas_;
                if (!reuse_all && !bk.metas.empty()) {
                  keepalive_bufs.push_back(upload(bk.metas));
                  meta_ptr = &keepalive_bufs.back();
                }
                u32 pad = (bi > 0 ? 1u : 0u) | (bi + 1u < r32_buckets.size() ? 2u : 0u);
                ShapTreeParams sp{data.rows, data.cols, groups, static_cast<u32>(bk.metas.size()),
                                  begin, end, p.has_margin, p.has_tree_weights,
                                  stride, 1u, std::max<u32>(1u, bk.max_stack), pad};
                if (use_csr && !unpack_csr) {
                  char const* kname = bk.q_order == 2u ? "shap_inter_csr_r32_q2_glob"
                                                       : (bk.q_order == 3u ? "shap_inter_csr_r32_q3_glob"
                                                                           : "shap_inter_csr_r32_q4_glob");
                  command.dispatch(kname,
                                   {data.sparse_->csr_row_ptr, data.sparse_->csr_col_idx, input,
                                    shap_tree_nodes_, *meta_ptr, quad_buf, shap_cat_nodes_,
                                    shap_tree_categories_, shap_tree_leaf_values_, group_bias_buf,
                                    data.margins, weights, result.values},
                                   sp, {div_up(data.rows, 32u), groups, 1}, {32, 1, 1}, 0u);
                } else {
                  bool use_hybrid = dense_can_xt && diag_fits;
                  char const* kname = bk.q_order == 2u
                                          ? (use_hybrid ? "shap_inter_r32_q2_hybrid" : "shap_inter_r32_q2_glob")
                                          : (bk.q_order == 3u
                                                 ? (use_hybrid ? "shap_inter_r32_q3_hybrid" : "shap_inter_r32_q3_glob")
                                                 : (use_hybrid ? "shap_inter_r32_q4_hybrid" : "shap_inter_r32_q4_glob"));
                  command.dispatch(kname,
                                   {dense_can_xt ? shap_xt_buf_ : input, shap_tree_nodes_, *meta_ptr, quad_buf,
                                    shap_cat_nodes_, shap_tree_categories_, shap_tree_leaf_values_, group_bias_buf,
                                    data.margins, weights, result.values},
                                   sp, {div_up(data.rows, 32u), groups, 1}, {32, 1, 1}, use_hybrid ? diag_bytes : 0u);
                }
              }
              output_initialized = true;
            }
          }

          if (has_q8) {
            auto const& bk = iraw[3];
            ensure_shap_quad8();
            u32 stack_cap = std::max<u32>(1u, bk.max_stack);
            std::size_t tg_bytes = align16(std::size_t(stack_cap) * 64u * sizeof(float));
            bool reuse_all = !output_initialized && (bk.metas.size() == shap_tree_metas_host_.size());
            Buffer const* meta_ptr = &shap_tree_metas_;
            if (!reuse_all) {
              keepalive_bufs.push_back(upload(bk.metas));
              meta_ptr = &keepalive_bufs.back();
            }
            ShapTreeParams sp{data.rows, data.cols, groups, static_cast<u32>(bk.metas.size()),
                              begin, end, p.has_margin, p.has_tree_weights,
                              stride, 1u, stack_cap, output_initialized ? 1u : 0u};
            if (use_csr)
              command.dispatch("shap_inter_q8_r4_csr",
                               {data.sparse_->csr_row_ptr, data.sparse_->csr_col_idx, input,
                                shap_tree_nodes_, *meta_ptr, shap_quad8_, shap_cat_nodes_,
                                shap_tree_categories_, shap_tree_leaf_values_, group_bias_buf,
                                data.margins, weights, result.values},
                               sp, {div_up(data.rows, 4u), groups, 1}, {32, 1, 1}, tg_bytes);
            else
              command.dispatch("shap_inter_q8_r4_dense",
                               {input, shap_tree_nodes_, *meta_ptr, shap_quad8_, shap_cat_nodes_,
                                shap_tree_categories_, shap_tree_leaf_values_, group_bias_buf,
                                data.margins, weights, result.values},
                               sp, {div_up(data.rows, 4u), groups, 1}, {32, 1, 1}, tg_bytes);
          }
        }
      } else {
        upload_shap();
        p.trees = shap_leaf_count_;
        p.bin_partition = shap_fast_enabled ? 1u : 0u;
        bool fast_sram = use_csr && type == 2 && data.cols <= 32 && shap_fast_enabled;
        u32 shap_threads = fast_sram ? 32 : 64;
        if (use_csr)
          command.dispatch(fast_sram ? "shap_contributions_csr_fast" : "shap_contributions_csr",
                           {data.sparse_->csr_row_ptr, data.sparse_->csr_col_idx, input,
                            shap_paths_, shap_leaves_, base_buffer_, data.margins, result.values, shap_categories_, weights},
                           p, {div_up(data.rows, shap_threads), groups, 1}, {shap_threads, 1, 1});
        else
          command.dispatch(fast_sram ? "shap_contributions_fast" : "shap_contributions",
                           {input, shap_paths_, shap_leaves_, base_buffer_, data.margins, result.values, shap_categories_, weights},
                           p, {div_up(data.rows, shap_threads), groups, 1}, {shap_threads, 1, 1});
      }
    }
    result.shape = {data.rows};
    if (strict || groups > 1) result.shape.push_back(groups);
    result.shape.push_back(columns);
    if (interactions) result.shape.push_back(columns);
    record("shap", command.wait());
  } else if (type == 6) {
    auto input = data.data_for_categories(categories);
    bool use_csr = data.is_sparse();
    Command command("predict");
    // A prefix of a regular forest is already contiguous in the
    // uploaded metadata. Full requests can always use that table.
    Buffer tree_buffer = forest_trees_;
    if (begin || end < rounds) {
      if (!begin && (regular_scalar_forest_ || regular_vector_forest_)) {
        p.trees = end * (regular_scalar_forest_ ? groups : 1u);
      } else {
        std::vector<TreeMeta> selected;
        for (u32 t = 0; t < trees.size(); ++t)
          if (trees[t].round >= begin && trees[t].round < end) selected.push_back(forest_trees_.as<TreeMeta>()[t]);
        p.trees = selected.size();
        tree_buffer = upload(selected);
      }
    }
    result.values = Buffer::for_overwrite(checked_product(checked_product(data.rows, p.trees), sizeof(float)));
    if (use_csr) {
      if (!compact || forest_category_count_ || p.trees < 4 ||
          !csr_compact(command, input, tree_buffer, data.margins, result.values))
        command.dispatch("predict_leaf_csr",
                         {data.sparse_->csr_row_ptr, data.sparse_->csr_col_idx, input,
                          forest_nodes_, tree_buffer, result.values, forest_categories_},
                         p, {div_up(data.rows, 256), p.trees, 1});
    } else if (compact && p.trees >= 2) {
      constexpr u32 width = 8;
      command.dispatch("predict_leaf_packed",
                       {input, pack(command), tree_buffer, result.values, forest_nodes_, forest_categories_},
                       p, {div_up(p.trees, width), div_up(data.rows, 256 / width), 1}, {width, 256 / width, 1});
    } else if (shared_prediction)
      command.dispatch("predict_leaf_cached", {input, forest_nodes_, tree_buffer, result.values, forest_categories_},
                       p, {div_up(data.rows, prediction_threads), 1, 1}, {prediction_threads, 1, 1}, cache_bytes);
    else command.dispatch("predict_leaf", {input, forest_nodes_, tree_buffer, result.values, forest_categories_},
                          p, {div_up(data.rows, 256), p.trees, 1});
    if (strict) result.shape = {data.rows, end - begin, groups, integer("num_parallel_tree", 1)};
    else if (p.trees == 1) result.shape = {data.rows};
    else result.shape = {data.rows, p.trees};
    record("predict", command.wait());
  } else {
    auto& cached = prediction_cache(data);
    // DART recomputes the whole margin. Appending a tree changes old
    // weights, and changing feature types can re-decode a quantile matrix.
    // Standard trees retain the reference's prefix cache across edits.
    std::optional<std::uint64_t> generation;
    if (p.has_tree_weights) generation = data.generation;
    // Each pending input belongs to a single in-place call. Always run
    // the conversion and avoid retaining its temporary matrix's margins.
    bool preserve = !pending && !begin && margins.empty() && masked.empty() &&
                    (!p.has_tree_weights || (!config.value("training", false) && end == rounds));
    bool reuse = preserve && cached.rounds && cached.rounds <= end && cached.margins &&
                 cached.weighted_generation == generation && (!p.has_tree_weights || cached.rounds == rounds);
    auto input_margins = data.margins;
    if (reuse) {
      p.begin = cached.rounds; p.has_margin = 1; input_margins = cached.margins;
    }
    // Direct walkers iterate tree indices. Skip the excluded prefix and
    // suffix too, particularly when adding one round to cached margins.
    // The upload checked the group and round of every regular tree.
    if (regular_scalar_forest_ || regular_vector_forest_) {
      auto width = regular_scalar_forest_ ? groups : 1u;
      p.tree_begin = p.begin * width;
      p.trees = end * width;
    }
    bool complete = reuse && cached.rounds == end;
    bool proba = type == 0 && config.value("metal_proba", false);
    bool binary_proba = proba && groups == 1;
    bool logitraw_multilabel_proba = proba && p.objective == 2 && groups > 1;
    bool transform = type == 0 &&
                     (needs_prediction_transform(p.objective, groups, config.value("eval", false)) || logitraw_multilabel_proba) &&
                     !binary_proba;
    result.values = complete ? cached.margins : Buffer::for_overwrite(static_cast<std::size_t>(data.rows) * groups * sizeof(float));
    auto raw_prediction = result.values;
    bool classes = type == 0 && p.objective == 4 && !config.value("eval", false) && !proba;
    // Keep at most one transformed view per margin version. A margin-only
    // query can still reuse the original buffer without discarding this view.
    u32 kind = (p.objective << 3) | (u32(logitraw_multilabel_proba) << 2) |
               (u32(binary_proba) << 1) | u32(classes);
    bool needs_output = transform || binary_proba || classes;
    bool hit = complete && needs_output && cached.transformed && cached.transform_kind == kind;
    if (hit) {
      result.values = cached.transformed;
    } else if (!complete || needs_output) {
      std::optional<Command> owned;
      auto& command = pending ? pending->command : owned.emplace("predict");
      if (!complete) {
        auto input = data.data_for_categories(categories);
        bool tree_cached = !shared_prediction && integer("metal_predict_tree_cached", 1) &&
                           (data.rows >= 512 || compact) && (end - p.begin) >= 2;
        if (data.is_sparse()) {
          if (!numeric || end - p.begin < 4 || !csr_compact(command, input, forest_trees_, input_margins, result.values)) {
            command.dispatch(tree_cached ? "predict_csr_tree_cached" : "predict_csr",
                             {data.sparse_->csr_row_ptr, data.sparse_->csr_col_idx, input,
                              forest_nodes_, forest_trees_, base_buffer_, input_margins, result.values,
                              forest_categories_, weights, forest_leaf_weights_, base_buffer_},
                             p, {div_up(data.rows, 256), groups, 1});
          }
        } else if (compact && tree_cached && data.rows <= UINT32_MAX / 32) {
          // Larger forests on small batches need more lanes per row.
          auto outputs = std::uint64_t(data.rows) * groups;
          auto lanes = integer("metal_predict_lanes", outputs <= 2048 ? 32 : data.rows < 32768 ? 8 : 4);
          require(lanes == 1 || lanes == 4 || lanes == 8 || lanes == 16 || lanes == 32,
                  "metal_predict_lanes must be 1, 4, 8, 16 or 32.");
          if (numeric) {
            auto traversal = p;
            if (parallel_numeric) {
              // Use the actual round boundaries, including any cached prefix.
              // Slices and loaded models can have empty or unequal rounds.
              auto offset = [&](u32 round) -> u32 {
                if (!round) return 0;
                if (round == rounds) return p.trees;
                auto it = std::lower_bound(trees.begin(), trees.end(), round,
                                           [](Tree const& tree, u32 r) { return tree.round < r; });
                return static_cast<u32>(it - trees.begin());
              };
              traversal.begin = offset(p.begin);
              traversal.end = offset(p.end);
            }
            command.dispatch("predict_numeric_" + std::to_string(lanes),
                             {input, pack(command), forest_trees_, base_buffer_, input_margins, result.values}, traversal,
                             {div_up(data.rows * lanes, 256), groups, 1});
          } else {
            auto width = regular_vector_forest_ ? 4u : 1u;
            command.dispatch((regular_vector_forest_ ? "predict_vector_" : "predict_scalar_") + std::to_string(lanes),
                             {input, pack(command), forest_trees_, base_buffer_, input_margins, result.values,
                              forest_categories_, weights, forest_leaf_weights_, forest_nodes_}, p,
                             {div_up(data.rows * lanes, 256), div_up(groups, width), 1});
          }
        } else {
          command.dispatch(shared_prediction ? "predict_cached" : (tree_cached ? "predict_tree_cached" : "predict"),
                           {input, forest_nodes_, forest_trees_, base_buffer_, input_margins, result.values, forest_categories_, weights, forest_leaf_weights_, base_buffer_}, p,
                           {div_up(data.rows, shared_prediction ? prediction_threads : 256), groups, 1},
                           {shared_prediction ? prediction_threads : 256, 1, 1}, shared_prediction ? cache_bytes : 0);
        }
      }
      if (binary_proba) {
        result.values = Buffer::for_overwrite(checked_product(data.rows, 2 * sizeof(float)));
        if (data.rows) command.dispatch("expand_binary_proba", {raw_prediction, result.values}, p, {div_up(data.rows, 256), 1, 1});
      } else if (transform) {
        PredictParams p_tx = p;
        if (logitraw_multilabel_proba) p_tx.objective = 1;
        if (preserve) {
          // Objective transforms must not overwrite the reusable raw margins.
          result.values = Buffer::for_overwrite(static_cast<std::size_t>(data.rows) * groups * sizeof(float));
          command.dispatch("transform_copy", {raw_prediction, result.values}, p_tx, {div_up(data.rows, 256), 1, 1});
        } else command.dispatch("transform", {result.values}, p_tx, {div_up(data.rows, 256), 1, 1});
      }
      if (classes) {
        Buffer output(data.rows * sizeof(float));
        command.dispatch("argmax", {result.values, output}, p, {div_up(data.rows, 256), 1, 1});
        result.values = output;
      }
      record("predict", pending ? pending->wait() : command.wait());
    }
    if (!preserve) cached.set_margins({}, 0);
    else {
      if (!complete) cached.set_margins(raw_prediction, end, generation);
      if (needs_output && !hit && !config.value("eval", false) && result.values.size() <= (8u << 20)) {
        cached.transformed = result.values;
        cached.transform_kind = kind;
      }
    }
    if (binary_proba) {
      result.shape = {data.rows, 2};
    } else if (classes) {
      result.shape = strict ? std::vector<std::uint64_t>{data.rows, 1} : std::vector<std::uint64_t>{data.rows};
    } else result.shape = (strict || groups > 1 || proba) ? std::vector<std::uint64_t>{data.rows, groups} : std::vector<std::uint64_t>{data.rows};
  }
  if (packed) prediction_nodes_ = std::move(packed);
  if (type < 2 || type == 6) {
    active_tuning["prediction_shared"] = shared_prediction;
    active_tuning["prediction_threads"] = shared_prediction ? prediction_threads : 256;
  }
  return result;
}
void Learner::update(Matrix& data, int iteration, Array const* custom_gradient, Array const* custom_hessian,
                     Array const* custom_value_gradient, Array const* custom_value_hessian) {
  initialize(data, custom_gradient != nullptr);
  bool vector = !is_linear() && groups > 1 && str("multi_strategy", "one_output_per_tree") == "multi_output_tree";
  auto gradient_groups = groups;
  float ratio = number("multi_projection_ratio", 1);
  require(ratio >= 0 && ratio <= 1, "multi_projection_ratio must be in [0, 1].");
  u32 components = groups;
  if (ratio < 1) {
    require(vector, "multi_projection_ratio requires multi_strategy=multi_output_tree.");
    require(!is_tree_update() && !has_refresh(), "multi_projection_ratio requires the hist tree method.");
    require(!custom_value_gradient, "Cannot combine multi_projection_ratio with a custom split gradient.");
    if (custom_gradient)
      require(custom_gradient->size() == checked_product(data.rows, groups),
              "The number of columns in gradient must match the number of targets before projection.");
    components = static_cast<u32>(ratio * groups);
    require(components > 0, "multi_projection_ratio must retain at least one target.");
  }
  if (custom_value_gradient) {
    require(!is_linear(), "Multi-target with reduced gradient is not implemented for the current booster.");
    require(str("multi_strategy", "one_output_per_tree") == "multi_output_tree",
            "Reduced gradient must be used with vector leaf trees.");
    require(custom_gradient && custom_hessian && custom_value_hessian,
            "Split and value gradients require matching Hessians.");
    auto valid_shape = [&](Array const& array) {
      return (array.shape.size() == 1 || array.shape.size() == 2) && array.shape[0] == data.rows;
    };
    require(valid_shape(*custom_gradient) && valid_shape(*custom_value_gradient) &&
            custom_gradient->shape == custom_hessian->shape && custom_value_gradient->shape == custom_value_hessian->shape,
            "Gradient and Hessian shapes must match and contain one row per training sample.");
    auto columns = custom_gradient->shape.size() == 1 ? 1 : custom_gradient->shape[1];
    require(columns > 0 && columns <= groups, "The split gradient must have between one and num_target output columns.");
    auto value_columns = custom_value_gradient->shape.size() == 1 ? 1 : custom_value_gradient->shape[1];
    require(value_columns == groups, "Value gradient should have the same number of targets as the overall model.");
    gradient_groups = columns;
  }
  if (custom_value_gradient || components < groups) {
    auto constraint_text = str("monotone_constraints", "()");
    if (!constraint_text.empty() && constraint_text != "()") {
      std::replace(constraint_text.begin(), constraint_text.end(), '(', '[');
      std::replace(constraint_text.begin(), constraint_text.end(), ')', ']');
      auto constraints = parse_json(constraint_text).get<std::vector<int>>();
      require(std::all_of(constraints.begin(), constraints.end(), [](int v) { return v == 0; }),
              "Monotonic constraints are not supported with reduced gradients.");
    }
  }
  if (!is_linear()) {
    validate_tree_updaters();
    require(!data.is_quantile || (!is_tree_update() && !has_refresh()),
            "Refreshing or updating existing trees is not implemented for QuantileDMatrix.");
  }
  if (boolean("seed_per_iteration", false)) rng_.seed(random_seed() * 127u + rounds);
  if (!is_linear() && !is_tree_update()) {
    auto quantize_time = data.quantize_seconds;
    auto quantize_count = data.quantize_commands;
    data.quantize(integer("max_bin", 256));
    gpu_seconds["quantiles"] += data.quantize_seconds - quantize_time;
    command_count += data.quantize_commands - quantize_count;
  }
  Buffer prediction;
  bool weighted = !is_linear() && (!tree_weights_.empty() || dropout_parameters().active());
  auto budget = is_linear() ? static_cast<std::uint64_t>(data.rows)
                            : static_cast<std::uint64_t>(static_cast<float>(data.rows) * number("subsample", 1));
  bool sampling = !is_tree_update() && budget < data.rows;
  auto async_depth = integer("metal_async_rounds",
                             (data.rows >= 8192 && !integer("metal_split_screening_stats", 0)) ? 2 : 0);
  require(async_depth <= 4, "metal_async_rounds must be in [0, 4].");
  // A new Cox label order must finish before a tree constructor can throw.
  // Unbiased ranking also mutates persistent bias estimates. All other
  // single-output objectives write only per-round scratch once initialized.
  auto obj = objective();
  bool pipeline_objective = obj <= 10 ||
      (async_depth && data.rows >= 8192 && groups == 1 && !vector &&
       integer("num_parallel_tree", 1) == 1 && tree_updaters_.size() == 1 &&
       (obj != 16 || cached_survival_order(data)) &&
       (!is_ranking(obj) || !boolean("lambdarank_unbiased", false)));
  // One sampled scalar tree uses a single GPU-only sample workspace. All
  // consumers finish on the same queue before the following round reuses it.
  // Keep multi-tree, replay and refresh sampling on their existing boundary.
  bool sample_in_round = sampling && async_depth && !vector && groups == 1 && pipeline_objective &&
                         integer("num_parallel_tree", 1) == 1 && tree_updaters_.size() == 1;
  bool fuse_gradient_root = !is_linear() && !custom_gradient && !is_tree_update() &&
                            !has_refresh() && (!sampling || sample_in_round) && (obj < 16 || pipeline_objective) &&
                            integer("metal_gradient_root_fusion", 1);
  // The first refresh or prune can share the gradient command. It waits
  // before reading the modified tree, so the remaining updaters and trees
  // see all gradient writes without a separate synchronization point.
  bool fuse_update = !is_linear() && is_tree_update() && !custom_gradient && !vector && !weighted &&
                     obj <= 10 && integer("metal_gradient_root_fusion", 1);
  bool fused_prologue = fuse_gradient_root || fuse_update;
  // A dense vector tree can apply its leaf weights in the next gradient
  // command. It still builds on the host and must not enter scalar replay.
  bool defer_vector = vector && obj == 0 && components == groups && data.rows >= 8192 &&
                      data.quantized_dense && !data.is_sparse();
  // Update-mode prediction uses the unpartitioned DMatrix. QuantileDMatrix
  // is excluded from refresh and prune by validation above.
  bool defer_prediction = fused_prologue && (!data.is_quantile || data.rows >= 16384) && (!vector || defer_vector) &&
                          integer("num_parallel_tree", 1) == 1 && pipeline_objective &&
                          !weighted && data.get_info("base_margin").empty() &&
                          (fuse_update ? groups == 1 : tree_updaters_.size() == 1) &&
                          integer("metal_defer_prediction", 1);
  // Asynchronous rounds extend deferred updates: the next margin update reads
  // a GPU-emitted Node table, so an eligible GPU-driven round returns before
  // its command completes. Other updates first retire committed rounds.
  auto req_depth = integer("max_depth", 6);
  auto ct_param = integer("metal_concurrent_trees", 1);
  bool async = defer_prediction && !fuse_update && async_depth && groups == 1 &&
               number("colsample_bylevel", 1) == 1 && number("colsample_bynode", 1) == 1;
  u32 multi_depth_cap = data.cols <= 64 ? 12u : data.cols <= 128 ? 10u : 8u;
  bool async_multi = defer_prediction && !vector && async_depth && groups > 1 &&
                     number("colsample_bylevel", 1) == 1 && number("colsample_bynode", 1) == 1 &&
                     integer("metal_batch_trees", 1) != 0 && ct_param != 0 &&
                     data.rows >= 16384 && integer("metal_gpu_tree", 1) != 0 &&
                     str("grow_policy", "depthwise") != "lossguide" &&
                     integer("max_leaves", 0) == 0 &&
                     req_depth >= 2 && req_depth <= multi_depth_cap &&
                     data.histogram_bins <= 256 &&
                     integer("metal_partition_scan", 1) != 0 &&
                     integer("metal_fused_partition", 1) != 0 &&
                     integer("metal_histogram_subtraction", 1) != 0 &&
                     str("interaction_constraints").empty() &&
                     std::none_of(data.categorical.as<std::uint8_t>(),
                                  data.categorical.as<std::uint8_t>() + data.cols,
                                  [](auto t) { return t != 0; });
  if (!async && !async_multi) drain();
  // Retirement during this call must not report an older tree's depth.
  async_tuning_round_ = UINT32_MAX;
  if (!defer_prediction) flush_prediction_caches();
  active_tuning["prediction_cache_deferred"] = 0;
  active_tuning["prediction_cache_consumed"] = 0;
  bool consumed_prediction = false;
  struct PendingUse {
    PredictionCache* cache{};
    ~PendingUse() { if (cache && cache->deferred) cache->deferred->output = {}; }
    void publish() {
      if (!cache) return;
      cache->set_margins(cache->deferred->output, cache->deferred->rounds);
      cache->deferred.reset();
      cache = nullptr;
    }
  } pending;
  // Custom objectives obtain their masked training margins through predict().
  // Do not draw another dropout mask while accepting their supplied gradients.
  bool linear_round = is_linear() && !custom_gradient && objective() <= 10 &&
                      number("tolerance", 0) == 0 && integer("metal_linear_fused", 1);
  bool dropout_round = weighted && !custom_gradient && !is_tree_update() && !has_refresh() &&
                       !vector && data.rows >= 512 && !tree_weights_.empty() &&
                       integer("metal_predict_tree_cached", 1) && !integer("metal_predict_shared", 0);
  if (dropout_round) {
    upload_model();
    dropout_round = regular_scalar_forest_ && forest_size_ && forest_size_ < UINT32_MAX - groups;
  }
  if (dropout_round) {
    prediction_cache(data).set_margins({}, 0);
    prediction = pooled_buffer(margin_pool_, checked_product(checked_product(data.rows, groups), sizeof(float)));
  } else if (linear_round) {
    auto const& margins = data.get_info("base_margin");
    require(margins.empty() || margins.size() == checked_product(data.rows, groups),
            "base_margin shape must match rows and output groups.");
    upload_linear();
    prediction = linear_buffer("prediction", checked_product(checked_product(data.rows, groups), sizeof(float)));
  } else if (!custom_gradient || !weighted) {
    auto& cached = prediction_cache(data);
    if (defer_prediction && cached.deferred && cached.deferred->rounds == rounds) {
      pending.cache = &cached;
    } else if (!weighted && data.get_info("base_margin").empty() && cached.rounds == rounds && cached.rounds && cached.margins)
      prediction = cached.margins;
    else prediction = predict(data, {{"type", 1}, {"training", custom_gradient == nullptr}}).values;
  }
  GradientParams p{data.rows, gradient_groups, data.label_cols, objective(), static_cast<u32>(!data.get_info("weight").empty()),
                   random_seed(), rounds, static_cast<u32>(custom_gradient != nullptr), number("scale_pos_weight", 1), 1, 0, 0};
  p.parameter = objective() == 8 ? number("tweedie_variance_power", 1.5f) : number("huber_slope", 1);
  auto custom_pairs = [&](Array const& input, Array const* hessian, u32 columns) {
    auto count = checked_product(data.rows, columns);
    require(hessian && hessian->size() == input.size() && input.size() == count,
            "Gradient and Hessian must have shape (n_samples, n_targets). ");
    Buffer pairs(checked_product(count, sizeof(Pair)));
    auto g = input.floats(), h = hessian->floats();
    bool signed_hessian = !is_linear();
    for (std::size_t i = 0; i < g.size(); ++i) {
      require(std::isfinite(g[i]) && std::isfinite(h[i]), "Custom gradients and Hessians must be finite.");
      pairs.as<Pair>()[i] = h[i] >= 0 || signed_hessian ? Pair{g[i], h[i]} : Pair{0, 0};
    }
    return pairs;
  };
  // Round scratch is fully overwritten by its producing kernels before any
  // read, and the host never touches it, so it can persist across rounds.
  bool round_buffers = integer("metal_round_buffers", 1) != 0;
  auto scratch = [&](Buffer& slot, std::size_t bytes) {
    if (!round_buffers) return Buffer(bytes);
    if (!slot || slot.size() < bytes) slot = Buffer(bytes);
    return slot.prefix(bytes);
  };
  auto gradient_bytes = checked_product(checked_product(data.rows, groups), sizeof(Pair));
  Buffer gradient = custom_gradient ? custom_pairs(*custom_gradient, custom_hessian, gradient_groups) :
                    linear_round || !is_linear() ? scratch(round_buffers_.gradient, gradient_bytes) :
                    Buffer(gradient_bytes);
  Buffer value_gradient;
  if (custom_value_gradient) value_gradient = custom_pairs(*custom_value_gradient, custom_value_hessian, groups);
  // The first root can consume scratch gradients before one shared wait.
  bool default_coalesce_prologue = data.rows >= 8192 && data.quantized_dense && req_depth <= 6 && !data.is_sparse();
  bool coalesce_prologue = linear_round ||
                           (fused_prologue && integer("metal_coalesce_encoders", default_coalesce_prologue ? 1 : 0));
  auto label = fuse_update ? "gradients and update" : fuse_gradient_root ? "gradients and root split" : "gradients";
  auto owned_command = std::make_unique<Command>(label, coalesce_prologue,
                                                 fused_prologue && integer("metal_compute_fill", 0));
  auto& command = *owned_command;
  if (linear_round) {
    PredictParams pp{data.rows, data.cols, groups, num_feature, 0, 0, objective(), 1,
                     static_cast<u32>(!data.get_info("base_margin").empty()), groups, 0, 0};
    encode_linear_prediction(command, data, pp, prediction);
  }
  // Draw the mask before sampling rows, as in the separate prediction.
  u32 dropout_trees = dropout_round ? encode_dropout_prediction(command, data, prediction) : 0;
  bool fused_grad_partial = !custom_gradient && !is_linear() && !is_tree_update() && !sampling &&
                            objective() <= 10 && groups == 1 && gradient_groups == 1 && data.rows >= 4096;
  bool fused_softmax_partial = !custom_gradient && !is_linear() && !is_tree_update() && !sampling &&
                               (objective() == 3 || objective() == 4) && groups > 1 && groups <= 32 &&
                               gradient_groups == groups && data.rows >= 4096;
  bool fuse_pred_grad_single = pending.cache && pending.cache->deferred->bins && fused_grad_partial;
  bool fuse_pred_grad_softmax = pending.cache && pending.cache->deferred->bins && fused_softmax_partial &&
                                groups <= 16 && pending.cache->deferred->tree_node_cap > 0 &&
                                static_cast<std::size_t>(groups) * pending.cache->deferred->tree_node_cap <= 2048u &&
                                integer("metal_fuse_predict_softmax", 1) != 0;
  // Determine rounded-plane mode and Last-TG-Out gradient_scales fusion up front
  // so partial-sum kernels can compute scales & reset their accumulators directly.
  auto scale_buffer_bytes = [&](u32 cols, bool with_acc, bool with_fp32) {
    auto prefix = checked_product(cols, sizeof(Pair) + sizeof(GradCert));
    if (!with_acc) return prefix;
    auto acc_u32 = ((std::size_t(cols) * 18u + 3u) & ~std::size_t{3u});
    auto w = checked_product(cols, kGradientPartialWords);
    if (!with_fp32) return checked_product(acc_u32 + w + 4u, sizeof(u32));
    auto b = ((std::size_t(cols) * 2u + 3u) & ~std::size_t{3u});
    auto fb_args_off = acc_u32 + 2u * w + b + 4u;
    auto total_u32 = ((fb_args_off + 4u + w + cols + 3u) & ~std::size_t{3u});
    return checked_product(total_u32, sizeof(u32));
  };
  auto scale_fb_args_offset = [&](u32 cols) -> std::size_t {
    auto acc_u32 = ((std::size_t(cols) * 18u + 3u) & ~std::size_t{3u});
    auto w = checked_product(cols, kGradientPartialWords);
    auto b = ((std::size_t(cols) * 2u + 3u) & ~std::size_t{3u});
    return (acc_u32 + 2u * w + b + 4u) * sizeof(u32);
  };
  bool main_plane = gradient_groups == 1 && !vector && !custom_gradient && !p.has_weight && p.objective == 0 &&
                    !data.is_sparse() && !sampling && !is_tree_update() &&
                    data.rows >= 32768 && data.rows <= (1u << 24) && data.cols >= 16 &&
                    data.histogram_bins == 256 && req_depth >= 2 && req_depth <= 12 &&
                    integer("metal_gpu_tree", 1) && integer("metal_histogram_packed_bins", 16) &&
                    integer("metal_histogram_i32", 1) && integer("metal_histogram_unit_hessian", 1) &&
                    integer("metal_histogram_gradient_plane", 1);
  bool main_pair_plane = !main_plane && !vector && !data.is_sparse() && !sampling && !is_tree_update() &&
                         data.rows >= 32768 && data.rows <= (1u << 24) && data.cols >= 16 &&
                         data.histogram_bins == 256 && req_depth >= 2 && req_depth <= 12 &&
                         integer("metal_gpu_tree", 1) && integer("metal_histogram_packed_bins", 16) &&
                         integer("metal_histogram_gradient_pair_plane", 1);
  bool fuse_grad_scales = (fused_grad_partial || fused_softmax_partial) && !vector &&
                          !(components < groups) && integer("metal_fuse_gradient_scales", 1) != 0;
  bool use_fp32_scales = fuse_grad_scales && integer("metal_fp32_gradient_scales", 1) != 0;
  Buffer fused_partial, fused_scale;
  auto grad_p = p;
  if (fuse_grad_scales) {
    if (main_pair_plane) grad_p.flags |= kGradientRoundedPairPlane;
    else if (main_plane) grad_p.flags |= kGradientRoundedPlane;
    grad_p.flags |= kGradientFusedScales;
    if (use_fp32_scales) grad_p.flags |= kGradientFp32Scales;
    fused_scale = scratch(round_buffers_.scale, scale_buffer_bytes(gradient_groups, true, use_fp32_scales));
  }
  auto dispatch_fp32_fallback = [&]() {
    if (!use_fp32_scales) return;
    auto fb_args = fused_scale.subrange(scale_fb_args_offset(gradient_groups), sizeof(TreeDriverDispatch));
    auto fbp = grad_p;
    fbp.groups = gradient_groups;
    command.dispatch_indirect("gradient_exact_scales_fallback", {gradient, fused_scale},
                              fbp, fb_args, {256, 1, 1});
  };
  if (fuse_pred_grad_single) {
    auto& def = *pending.cache->deferred;
    if (!def.output)
      def.output = Buffer(checked_product(checked_product(def.params.rows, def.params.groups), sizeof(float)));
    prediction = def.output;
    consumed_prediction = true;
    fused_partial = fuse_grad_scales ? fused_scale :
        scratch(round_buffers_.partial,
                checked_product(div_up(data.rows, kGradientRowsPerTile),
                                kGradientPartialWords * sizeof(u32)));
    auto const& b = def.inputs;
    u32 cap = std::min<u32>(def.tree_node_cap ? def.tree_node_cap : 2048u, 2048u);
    bool has_cat = std::any_of(data.categorical.as<std::uint8_t>(),
                               data.categorical.as<std::uint8_t>() + data.cols,
                               [](auto t) { return t != 0; });
    u32 bin_mode = def.bin_nodes ? (has_cat ? 2u : 1u) : 0u;
    PredictGradParams pg{def.params, grad_p, def.hist_bins, bin_mode, cap, 0};
    std::size_t tg_bytes = std::max<std::size_t>(16u, ((std::size_t(cap) * sizeof(PredictBinNode) + 15u) & ~std::size_t{15u}));
    auto grad_fp32_tiles = [&](u32 rows) -> std::size_t {
      // Cap tiles around 256 (max 4096 rows/TG) to eliminate L2 atomic contention
      // while preserving full 40-core GPU saturation and <=53-add FP32 enclosure.
      return std::max<std::size_t>(div_up(rows, 4096u),
                                   std::min<std::size_t>(div_up(rows, kGradientRowsPerTile), 256u));
    };
    if (use_fp32_scales) command.set_coalescing(true);
    command.dispatch(use_fp32_scales ? "predict_bins_and_gradients_partial_sums_fp32"
                                     : "predict_bins_and_gradients_partial_sums",
                     {b[0], b[1], b[2], b[3], b[4], def.output, def.bins, def.cuts, def.cut_counts,
                      def.bin_nodes ? def.bin_nodes : b[1], data.labels, data.weights, gradient, fused_partial,
                      b[5]},
                     pg, {use_fp32_scales ? grad_fp32_tiles(data.rows) : div_up(data.rows, kGradientRowsPerTile), 1, 1},
                     {256, 1, 1}, tg_bytes);
    dispatch_fp32_fallback();
    if (use_fp32_scales) command.set_coalescing(coalesce_prologue);
  } else if (fuse_pred_grad_softmax) {
    auto& def = *pending.cache->deferred;
    if (!def.output)
      def.output = Buffer(checked_product(checked_product(def.params.rows, def.params.groups), sizeof(float)));
    prediction = def.output;
    consumed_prediction = true;
    fused_partial = fuse_grad_scales ? fused_scale :
        scratch(round_buffers_.partial,
                checked_product(checked_product(div_up(data.rows, kGradientRowsPerTile), groups),
                                kGradientPartialWords * sizeof(u32)));
    auto const& b = def.inputs;
    u32 cap = def.tree_node_cap;
    PredictGradParams pg{def.params, grad_p, def.hist_bins, static_cast<u32>(static_cast<bool>(def.bin_nodes)), cap, 0};
    std::size_t tg_bytes = std::max<std::size_t>(16u, ((std::size_t(groups) * cap * sizeof(PredictBinNode) + 15u) & ~std::size_t{15u}));
    if (use_fp32_scales) command.set_coalescing(true);
    command.dispatch(use_fp32_scales
                         ? (groups <= 8 ? "predict_bins_and_gradients_softmax_partial_sums_8_fp32"
                                        : "predict_bins_and_gradients_softmax_partial_sums_fp32")
                         : (groups <= 8 ? "predict_bins_and_gradients_softmax_partial_sums_8"
                                        : "predict_bins_and_gradients_softmax_partial_sums"),
                     {b[0], b[1], b[2], b[3], b[4], def.output, def.bins, def.cuts, def.cut_counts,
                      def.bin_nodes ? def.bin_nodes : b[1], data.labels, data.weights, gradient, fused_partial},
                     pg, {div_up(data.rows, kGradientRowsPerTile), 1, 1}, {256, 1, 1}, tg_bytes);
    dispatch_fp32_fallback();
    if (use_fp32_scales) command.set_coalescing(coalesce_prologue);
    fused_grad_partial = true;
  } else {
    if (pending.cache) {
      prediction = encode_deferred_prediction(*pending.cache->deferred, command);
      consumed_prediction = true;
    }
    if (fused_grad_partial) {
      fused_partial = fuse_grad_scales ? fused_scale :
          scratch(round_buffers_.partial,
                  checked_product(div_up(data.rows, kGradientRowsPerTile),
                                  kGradientPartialWords * sizeof(u32)));
      auto gtiles = use_fp32_scales
          ? std::max<std::size_t>(div_up(data.rows, 4096u),
                                  std::min<std::size_t>(div_up(data.rows, kGradientRowsPerTile), 256u))
          : div_up(data.rows, kGradientRowsPerTile);
      if (use_fp32_scales) command.set_coalescing(true);
      command.dispatch(use_fp32_scales ? "gradients_and_partial_sums_fp32" : "gradients_and_partial_sums",
                       {prediction, data.labels, data.weights, gradient, fused_partial}, grad_p,
                       {gtiles, 1, 1}, {256, 1, 1});
      dispatch_fp32_fallback();
      if (use_fp32_scales) command.set_coalescing(coalesce_prologue);
    } else if (fused_softmax_partial) {
      fused_partial = fuse_grad_scales ? fused_scale :
          scratch(round_buffers_.partial,
                  checked_product(checked_product(div_up(data.rows, kGradientRowsPerTile), groups),
                                  kGradientPartialWords * sizeof(u32)));
      if (use_fp32_scales) command.set_coalescing(true);
      command.dispatch(use_fp32_scales
                           ? (groups <= 8 ? "gradients_softmax_and_partial_sums_8_fp32"
                              : groups <= 16 ? "gradients_softmax_and_partial_sums_16_fp32"
                                             : "gradients_softmax_and_partial_sums_fp32")
                           : (groups <= 8 ? "gradients_softmax_and_partial_sums_8"
                              : groups <= 16 ? "gradients_softmax_and_partial_sums_16"
                                             : "gradients_softmax_and_partial_sums"),
                       {prediction, data.labels, data.weights, gradient, fused_partial}, grad_p,
                       {div_up(data.rows, kGradientRowsPerTile), 1, 1}, {256, 1, 1});
      dispatch_fp32_fallback();
      if (use_fp32_scales) command.set_coalescing(coalesce_prologue);
      fused_grad_partial = true;
    } else if (!custom_gradient) {
      if (objective() == 11 || objective() == 12) smooth_gradients(command, data, prediction, gradient, p);
      else if (objective() == 13 || objective() == 14) distribution_gradients(command, data, prediction, gradient, p);
      else if (objective() == 15 || objective() == 16) survival_gradients(command, data, prediction, gradient, p);
      else if (is_ranking(objective())) ranking_gradients(command, data, prediction, gradient, p, iteration);
      else if ((objective() == 3 || objective() == 4) && groups > 1 && groups <= 32)
        command.dispatch("gradients_softmax", {prediction, data.labels, data.weights, gradient}, p, {div_up(data.rows, 256), 1, 1});
      else command.dispatch("gradients", {prediction, data.labels, data.weights, gradient}, p, {div_up(data.rows, 256), groups, 1});
    }
  }
  if (is_linear()) {
    if (!linear_round) record("gradients", command.wait());
    update_linear(data, gradient, linear_round ? std::move(owned_command) : nullptr);
    ++rounds;
    return;
  }
  if (components < groups) {
    auto basis = projection_basis(rng_(), groups, components);
    value_gradient = std::move(gradient);
    gradient_groups = components;
    gradient = Buffer(checked_product(checked_product(data.rows, components), sizeof(Pair)));
    command.dispatch("project_gradients", {value_gradient, basis, gradient},
                     ProjectionParams{data.rows, groups, components}, {div_up(data.rows, 256), components, 1});
  }
  bool commit_early = fuse_gradient_root && !coalesce_prologue && !async && !async_multi &&
                      integer("metal_commit_early", 1) != 0;
  auto parallel = integer("num_parallel_tree", 1);
  auto eta = number("learning_rate", 0.3f) / parallel;
  auto tree_groups = vector ? 1u : groups;
  auto total_trees = static_cast<std::size_t>(tree_groups) * parallel;
  bool batch_trees = total_trees > 1 && !sampling && !is_tree_update() &&
                     !(value_gradient && vector) && tree_updaters_.size() == 1 && !async &&
                     number("colsample_bylevel", 1) == 1 && number("colsample_bynode", 1) == 1 &&
                     integer("metal_batch_trees", 1) != 0;
  bool defer_quantize_init = fuse_gradient_root && !batch_trees && !sampling && !is_tree_update() &&
                             !vector && groups == 1 && gradient_groups == 1 && parallel == 1 &&
                             !(value_gradient && vector) && data.rows > 0 &&
                             (coalesce_prologue || async || async_multi) &&
                             integer("metal_fuse_quantize_tree_init", 1) != 0;
  PendingQuantize pending_quantize{};
  struct PendingQuantizeGuard {
    explicit PendingQuantizeGuard(PendingQuantize* ptr) { set_pending_quantize(ptr); }
    ~PendingQuantizeGuard() { set_pending_quantize(nullptr); }
  };
  Buffer scales, quantized, value_scales, quantized_values;
  if (!is_tree_update() && !sampling) {
    auto quantize = [&](Buffer const& source, u32 columns, Buffer& scale, Buffer& output, bool values) {
      bool use_fused_scales = !values && fuse_grad_scales;
      Buffer partial = (!values && fused_grad_partial) ? fused_partial :
          scratch(values ? round_buffers_.value_partial : round_buffers_.partial,
                  checked_product(checked_product(div_up(data.rows, kGradientRowsPerTile), columns),
                                  kGradientPartialWords * sizeof(u32)));
      scale = use_fused_scales ? fused_scale :
          scratch(values ? round_buffers_.value_scale : round_buffers_.scale,
                  scale_buffer_bytes(columns, !values, false));
      // Counted histograms need only the gradient. A contiguous plane
      // of the already rounded binary32 values costs four bytes per row
      // and avoids gathering the full 16-byte integer pairs each level.
      bool plane = !values && main_plane;
      bool pair_plane = !values && main_pair_plane;
      auto width = 2 * sizeof(std::int64_t) + (pair_plane ? sizeof(Pair) : plane ? sizeof(float) : 0);
      output = scratch(values ? round_buffers_.value_quantized : round_buffers_.quantized,
                       checked_product(checked_product(data.rows, columns), width));
      auto qp = p; qp.groups = columns;
      if (pair_plane) qp.flags |= kGradientRoundedPairPlane;
      else if (plane) qp.flags |= kGradientRoundedPlane;
      if (values || !fused_grad_partial)
        command.dispatch("gradient_partial_sums", {source, partial}, qp, {div_up(data.rows, kGradientRowsPerTile), columns, 1});
      if (!use_fused_scales)
        command.dispatch("gradient_scales", {partial, scale}, qp, {2, columns, 1});
      bool allow_skip = !values && !custom_gradient && (plane || pair_plane) &&
                        tree_updaters_.size() == 1 && integer("metal_skip_quantized_long2", 1) != 0;
      if (!values && defer_quantize_init) {
        pending_quantize = PendingQuantize{source, scale, output, qp, true, allow_skip};
      } else {
        if (allow_skip && pair_plane && batch_trees && tree_groups > 1 && parallel == 1 && !vector &&
            data.quantized_dense && data.rows >= 32768 && data.rows <= (1u << 24) &&
            data.cols >= 16 && data.cols < 128 && (data.cols % 4u == 0u) &&
            data.histogram_bins == 256 && req_depth >= 2 && req_depth <= 9 &&
            str("grow_policy", "depthwise") != "lossguide" && integer("max_leaves", 0) == 0 &&
            str("interaction_constraints").empty() && str("monotone_constraints").empty() &&
            str("max_cached_hist_node", "18446744073709551615") == "18446744073709551615" &&
            number("colsample_bylevel", 1) == 1 && number("colsample_bynode", 1) == 1 &&
            integer("metal_gpu_tree", 1) != 0 && integer("metal_partition_scan", 1) != 0 &&
            integer("metal_fused_partition", 1) != 0 && integer("metal_histogram_subtraction", 1) != 0 &&
            integer("metal_tree_control_fusion", 1) != 0 && integer("metal_histogram_i32", 1) != 0 &&
            integer("metal_histogram_packed_bins", 16) != 0 &&
            integer("metal_histogram_multiclass_root", 1) != 0 &&
            integer("metal_features_per_group", 4) == 4 &&
            integer("metal_fused_hist_eval", 0) == 0 &&
            integer("metal_histogram_first_bin", data.first_bin_share() >= 0.125) == 0 &&
            std::none_of(data.categorical.as<std::uint8_t>(), data.categorical.as<std::uint8_t>() + data.cols,
                         [](auto t) { return t != 0; }) &&
            data.packed_bins(std::max<u32>(1u, std::min<u32>(integer("metal_histogram_packed_bins", 16) / 4u,
                                                             div_up(data.cols, 4u))))) {
          qp.flags |= kGradientSkipLong2;
        }
        auto q_target = std::max<std::size_t>(64u, 256u / std::max<u32>(columns, 1u));
        auto q_tiles = std::min<std::size_t>(div_up(data.rows, 256u), q_target);
        command.dispatch("quantize_gradients", {source, scale, output}, qp, {q_tiles, columns, 1});
      }
    };
    quantize(gradient, gradient_groups, scales, quantized, false);
    if (value_gradient && vector) quantize(value_gradient, groups, value_scales, quantized_values, true);
  }
  PendingQuantizeGuard pq_guard(pending_quantize.active ? &pending_quantize : nullptr);
  if (!fused_prologue) record("gradients", command.wait());
  // Start the prologue while the host builds and encodes the tree. One wait
  // still covers both command buffers. Explicitly coalesced prologues keep
  // their single encoder; asynchronous rounds already overlap host work with
  // the previous round, so a second command buffer would only add overhead.
  std::optional<Command> batch_owned;
  if (batch_trees && !fuse_gradient_root)
    batch_owned.emplace("GPU tree batch", integer("metal_coalesce_encoders", 0), integer("metal_compute_fill", 0));
  Command* batch_cmd = batch_trees ? (fuse_gradient_root ? &command : &*batch_owned) : nullptr;
  Buffer precomputed_roots, gradient_codes;
  std::size_t root_hist_bytes = 0;
  if (batch_trees && !vector && tree_groups > 1 && data.quantized_dense && data.rows > 0 &&
      data.rows <= (1u << 24) && data.cols >= 64 && data.histogram_bins <= 256 &&
      integer("metal_gpu_tree", 1) != 0 && str("grow_policy", "depthwise") != "lossguide" &&
      integer("max_leaves", 0) == 0 && integer("max_depth", 6) >= 2 && integer("max_depth", 6) <= 10 &&
      integer("metal_partition_scan", 1) != 0 && integer("metal_fused_partition", 1) != 0 &&
      integer("metal_histogram_subtraction", 1) != 0 && integer("metal_histogram_first_bin", 1) != 0 &&
      integer("metal_histogram_skip_first_bin", 1) != 0 && integer("metal_histogram_packed_bins", 16) != 0 &&
      integer("metal_histogram_schedule", 2) != 0 && integer("metal_histogram_single_owner", 1) != 0 &&
      str("interaction_constraints").empty() &&
      std::none_of(data.categorical.as<std::uint8_t>(), data.categorical.as<std::uint8_t>() + data.cols,
                   [](auto t) { return t != 0; }) &&
      data.first_bin_share() >= 0.5) {
    if (auto csc = data.nonzero_csc()) {
      root_hist_bytes = checked_product(checked_product(data.cols, std::size_t(data.histogram_bins) + 1),
                                        4 * sizeof(u32));
      precomputed_roots = scratch(round_buffers_.root_hist, checked_product(tree_groups, root_hist_bytes));
      HistParams rp{data.rows, data.cols, data.histogram_bins, tree_groups, 0, 0,
                    std::bit_cast<u32>(number("min_child_weight", 1)), 1};
      Buffer codes = quantized;
      auto count = checked_product(data.rows, tree_groups);
      if (count <= (1u << 24) && integer("metal_root_gradient_codes", 1)) {
        rp.tasks = kHistogramGradientCodes;
        codes = scratch(round_buffers_.root_codes, count * sizeof(u32));
        if (integer("metal_fused_gradient_codes", 1)) gradient_codes = codes;
        batch_cmd->dispatch("pack_root_gradients", {quantized, scales, codes}, rp,
                            {div_up(data.rows, 256), tree_groups, 1});
      }
      batch_cmd->dispatch("histogram_root_csc_multiclass",
                          {csc.col_ptr, csc.entries, quantized, scales, data.cut_counts, precomputed_roots, codes},
                          rp, {data.cols, tree_groups, 1}, {256, 1, 1});
    }
  } else if (batch_trees && !vector && tree_groups > 1 && data.quantized_dense && data.rows >= 16384 &&
             data.rows <= (1u << 24) && data.cols >= 16 && data.histogram_bins <= 256 &&
             integer("metal_gpu_tree", 1) != 0 && str("grow_policy", "depthwise") != "lossguide" &&
             integer("max_leaves", 0) == 0 && req_depth >= 2 && req_depth <= multi_depth_cap &&
             integer("metal_partition_scan", 1) != 0 && integer("metal_fused_partition", 1) != 0 &&
             integer("metal_histogram_subtraction", 1) != 0 &&
             integer("metal_histogram_packed_bins", 16) != 0 &&
             integer("metal_histogram_multiclass_root", 1) != 0 &&
             str("interaction_constraints").empty() &&
             std::none_of(data.categorical.as<std::uint8_t>(), data.categorical.as<std::uint8_t>() + data.cols,
                          [](auto t) { return t != 0; })) {
    auto packed_request = integer("metal_histogram_packed_bins", 16);
    if (packed_request == 4 || packed_request == 16) {
      auto packed_chunk = std::max<u32>(1u, std::min<u32>(packed_request / 4u, div_up(data.cols, 4u)));
      auto packed = data.packed_bins(packed_chunk);
      if (packed) {
        u32 base_tgs = div_up(data.cols, 4u) * tree_groups;
        u32 default_root_rows = (base_tgs >= 160u && data.rows <= 65536u) ? data.rows : 16384u;
        u32 root_rows = integer("metal_histogram_multiclass_root_rows",
                                integer("metal_histogram_rows", default_root_rows));
        root_rows = std::clamp<u32>(root_rows, 256u, 65536u);
        root_hist_bytes = checked_product(checked_product(data.cols, std::size_t(data.histogram_bins) + 1),
                                          4 * sizeof(u32));
        auto total_bytes = checked_product(tree_groups, root_hist_bytes);
        precomputed_roots = scratch(round_buffers_.root_hist, total_bytes);
        if (data.rows > root_rows) {
          u64 bytes = total_bytes;
          batch_cmd->dispatch("fill_zero", {precomputed_roots}, bytes,
                              {std::min<std::size_t>(div_up(bytes, 4096), 65535), 1, 1});
        }
        u32 tasks = (packed_chunk << kHistogramPackedShift) |
                    (integer("metal_histogram_i32", 1) ? u32(kHistogramCertI32) : 0u) |
                    (integer("metal_histogram_multiclass_i32hi", 0) ? u32(kHistogramI32Hi) : 0u);
        HistParams rp{data.rows, data.cols, data.histogram_bins, tree_groups, 0u, tasks, root_rows, tree_groups};
        auto grid = div_up(data.rows, root_rows) * div_up(data.cols, 4u) * tree_groups;
        batch_cmd->dispatch("histogram_root_dense_w4_packed_multiclass",
                            {packed, quantized, scales, precomputed_roots}, rp, {grid, 1, 1}, {256, 1, 1});
      }
    }
  }
  std::uint64_t est_per_tree =
      (std::uint64_t{1} << std::min<u32>(req_depth, 12u)) * std::uint64_t(data.cols) *
          (std::uint64_t(data.histogram_bins) + 1u) * 16u +
      std::uint64_t(data.rows) * 16u + (4ULL << 20);
  std::uint64_t mem_budget = std::min<std::uint64_t>(3ULL << 30, Runtime::get().recommended_working_set() / 16u);
  u32 auto_lanes = static_cast<u32>(std::clamp<std::uint64_t>(mem_budget / std::max<std::uint64_t>(est_per_tree, 1u), 1u, 10u));
  u32 max_lanes = ct_param > 1 ? std::min<u32>(ct_param, 10u) : auto_lanes;
  bool concurrent_trees = batch_trees && ct_param != 0 && total_trees >= 2 && data.rows >= 16384 &&
                          !vector && integer("metal_gpu_tree", 1) != 0 &&
                          str("grow_policy", "depthwise") != "lossguide" &&
                          integer("max_leaves", 0) == 0 &&
                          req_depth >= 2 && req_depth <= multi_depth_cap &&
                          data.histogram_bins <= 256 &&
                          integer("metal_partition_scan", 1) != 0 &&
                          integer("metal_fused_partition", 1) != 0 &&
                          integer("metal_histogram_subtraction", 1) != 0 &&
                          str("interaction_constraints").empty() &&
                          std::none_of(data.categorical.as<std::uint8_t>(),
                                       data.categorical.as<std::uint8_t>() + data.cols,
                                       [](auto t) { return t != 0; });
  async_multi = async_multi && concurrent_trees && parallel == 1 && fuse_gradient_root &&
                !integer("metal_split_screening_stats", 0);
  u32 num_lanes = concurrent_trees ? std::min<u32>(static_cast<u32>(total_trees), max_lanes) : 0u;
  if (commit_early) command.flush();
  std::vector<GpuTreeRound> batch_rounds(batch_trees ? total_trees : 0);
  Buffer batch_nodes, batch_metas, batch_bin_nodes;
  u32 async_multi_node_cap = 0;
  bool async_multi_bins = false;
  if (async_multi) {
    async_multi_node_cap = (u32{1} << (req_depth + 1u)) - 1u;
    batch_nodes = round_output(checked_product(checked_product(total_trees, async_multi_node_cap), sizeof(Node)));
    batch_metas = round_output(checked_product(total_trees, sizeof(TreeMeta)));
    auto input = data.is_sparse() ? Buffer{} : data.partition_data();
    auto bounds = data.partition_category_bounds();
    async_multi_bins = !data.is_sparse() && data.bins && data.cuts && data.cut_counts &&
                       data.cuts_sorted && data.histogram_bins <= 65534 && !bounds &&
                       input.native() == data.data.native();
    if (async_multi_bins)
      batch_bin_nodes = round_output(checked_product(checked_product(total_trees, async_multi_node_cap),
                                                     sizeof(PredictBinNode)));
  }
  GpuTreeRound async_tree;
  std::size_t k = 0;
  if (concurrent_trees) {
    // Process trees in concurrent lockstep waves of up to `num_lanes` inside
    // a single MTLDispatchTypeConcurrent compute encoder on `batch_cmd`.
    std::vector<std::unique_ptr<Command>> wave_cmds;
    std::vector<Command const*> wave_ptrs;
    wave_cmds.reserve(num_lanes);
    wave_ptrs.reserve(num_lanes);
    u32 wave_index = 0;
    for (u32 group = 0; group < tree_groups; ++group) for (u32 t = 0; t < parallel; ++t, ++k) {
      if (!concurrent_trees) {
        // Fell back to host driver on an earlier tree in this round.
        auto tree = grow(data, quantized, scales, group, eta, false,
                         vector ? gradient_groups : 1, vector ? groups : 1, nullptr, nullptr);
        tree.group = group; tree.round = rounds;
        trees.push_back(std::move(tree));
        continue;
      }
      u32 lane = static_cast<u32>(wave_cmds.size());
      auto rec = std::make_unique<Command>("GPU tree lane", false, true, /*record_only=*/true);
      batch_rounds[k].emit_nodes = async_multi;
      batch_rounds[k].batch_index = wave_index;
      batch_rounds[k].root_is_batch_only = !fuse_gradient_root;
      if (async_multi) {
        auto node_bytes = std::size_t(async_multi_node_cap) * sizeof(Node);
        batch_rounds[k].nodes = batch_nodes.subrange(std::size_t(group) * node_bytes, node_bytes);
        batch_rounds[k].meta = batch_metas.subrange(std::size_t(group) * sizeof(TreeMeta), sizeof(TreeMeta));
        if (async_multi_bins) {
          auto bin_bytes = std::size_t(async_multi_node_cap) * sizeof(PredictBinNode);
          batch_rounds[k].bin_nodes = batch_bin_nodes.subrange(std::size_t(group) * bin_bytes, bin_bytes);
        }
      }
      Buffer root_slice = precomputed_roots ?
          precomputed_roots.subrange(std::size_t(group) * root_hist_bytes, root_hist_bytes) : Buffer{};
      auto tree = grow(data, quantized, scales, group, eta, false,
                       vector ? gradient_groups : 1, vector ? groups : 1,
                       batch_cmd, &batch_rounds[k], root_slice, static_cast<int>(lane), gradient_codes, rec.get());
      if (batch_rounds[k]) {
        wave_ptrs.push_back(rec.get());
        wave_cmds.push_back(std::move(rec));
        if (wave_cmds.size() == num_lanes || k + 1 == total_trees) {
          batch_cmd->replay_concurrent(wave_ptrs);
          if (commit_early && k + 1 < total_trees) batch_cmd->flush();
          wave_cmds.clear();
          wave_ptrs.clear();
          ++wave_index;
        }
        continue;
      }
      // Eligibility is shared by the whole batch. Never discard earlier lanes.
      require(k == 0, "GPU tree eligibility changed within a concurrent batch.");
      concurrent_trees = false;
      batch_trees = false;
      async_multi = false;
      pending.publish();
      tree.group = group; tree.round = rounds;
      trees.push_back(std::move(tree));
    }
  } else for (u32 group = 0; group < tree_groups; ++group) for (u32 t = 0; t < parallel; ++t, ++k) {
    if (batch_trees) {
      batch_rounds[k].emit_nodes = false;
      batch_rounds[k].batch_index = static_cast<u32>(k);
      batch_rounds[k].root_is_batch_only = !fuse_gradient_root;
      if (k > 0 && commit_early) batch_cmd->flush();
      Buffer root_slice = precomputed_roots ?
          precomputed_roots.subrange(std::size_t(group) * root_hist_bytes, root_hist_bytes) : Buffer{};
      auto tree = grow(data, quantized, scales, group, eta, false,
                       vector ? gradient_groups : 1, vector ? groups : 1,
                       batch_cmd, &batch_rounds[k], root_slice, -1, gradient_codes);
      if (batch_rounds[k]) continue;
      batch_trees = false;
      pending.publish();
      tree.group = group; tree.round = rounds;
      trees.push_back(std::move(tree));
      continue;
    }
    SampledGradients sampled;
    bool root = fuse_gradient_root && group == 0 && t == 0;
    if (sampling) sampled = sample_gradients(gradient, data.rows, group, static_cast<u32>(budget), t == 0,
                                             vector ? gradient_groups : 1, gradient_groups, root ? &command : nullptr);
    auto tree = is_tree_update() ? std::move(trees_to_update_[trees.size()])
                                : grow(data, sampling ? sampled.quantized : quantized,
                                       sampling ? sampled.scales : scales, group, eta, sampling,
                                       vector ? gradient_groups : 1, vector ? groups : 1,
                                       root ? &command : nullptr, root && async ? &async_tree : nullptr);
    // An asynchronous GPU tree is still being built; eligibility implies a
    // single tree per round. Its cache version is published after commit.
    if (async_tree) break;
    // grow() has completed both the GPU wait and exact host materialization.
    // No cache version was advanced if either stage threw.
    tree.group = group; tree.round = rounds;
    if (value_gradient && vector) {
      if (sampling) {
        auto replay = sampled.params; replay.groups = replay.padding = groups; replay.group = 0;
        auto values = sample_gradients(value_gradient, replay, false, true);
        update_vector_leaves(tree, data, values.quantized, values.scales, eta);
      } else update_vector_leaves(tree, data, quantized_values, value_scales, eta);
    }
    // The pinned scalar hist updater samples in place only when it receives
    // one tree. Parallel forests copy their gradients before each sampling pass.
    bool sampled_refresh = sampling && parallel == 1;
    for (std::size_t i = 0; i < tree_updaters_.size(); ++i) {
      auto const& updater = tree_updaters_[i];
      if (updater == "grow_metal_hist") continue;
      bool prune_after = updater == "refresh" && i + 1 < tree_updaters_.size() && tree_updaters_[i + 1] == "prune";
      modify_tree(tree, data, sampled_refresh ? sampled.values : gradient, eta, updater,
                  sampled_refresh, fuse_update && k == 0 && i == 0 ? &command : nullptr, prune_after);
      if (prune_after) ++i;
    }
    pending.publish();
    trees.push_back(std::move(tree));
  }
  if (sampling) {
    active_tuning["sampling_method"] = str("sampling_method", "uniform") == "gradient_based" ? 2 : 1;
    active_tuning["sampling_budget"] = static_cast<u32>(budget);
    active_tuning["sampling_fused"] = fuse_gradient_root;
  }
  if (async_multi && batch_trees) {
    auto margin_bytes = static_cast<std::size_t>(data.rows) * groups * sizeof(float);
    auto next_prediction = round_buffers ? pooled_buffer(margin_pool_, margin_bytes) : Buffer(margin_bytes);
    command.commit();
    auto round_id = batch_rounds.front().round;
    inflight_.push_back(InFlightRound{std::move(owned_command), std::move(batch_rounds), batch_nodes, batch_metas, batch_bin_nodes});
    pending.publish();
    ++rounds;
    active_tuning["prediction_cache_deferred"] = 1;
    active_tuning["prediction_cache_consumed"] = consumed_prediction;
    active_tuning["async_rounds"] = async_depth;
    active_tuning["batch_trees"] = 1;
    active_tuning["round_buffers"] = round_buffers;
    active_tuning["commit_early"] = commit_early;
    PredictParams pp{data.rows, data.cols, groups, static_cast<u32>(total_trees), rounds - 1, rounds, objective(), 1, 1, groups, 0, 0};
    auto input = data.is_sparse() ? data.sparse_->csr_row_ptr : data.partition_data();
    auto bounds = data.partition_category_bounds();
    pp.bin_partition = static_cast<u32>(static_cast<bool>(bounds));
    auto const& unused = batch_metas;
    bool use_bins_pred = !data.is_sparse() && data.bins && data.cuts && data.cut_counts &&
                         data.cuts_sorted && data.histogram_bins <= 65534 && !bounds &&
                         input.native() == data.data.native();
    prediction_cache(data).deferred = DeferredPrediction{{input, batch_nodes, batch_metas, unused, prediction,
                                                          unused, unused, unused, bounds ? bounds : unused},
                                                         next_prediction, pp, rounds,
                                                         data.is_sparse() ? data.sparse_->csr_col_idx : Buffer{},
                                                         data.is_sparse() ? data.partition_data() : Buffer{},
                                                         use_bins_pred ? data.bins : Buffer{},
                                                         use_bins_pred ? data.cuts : Buffer{},
                                                         use_bins_pred ? data.cut_counts : Buffer{},
                                                         use_bins_pred ? data.histogram_bins : 0u,
                                                         use_bins_pred && async_multi_bins ? batch_bin_nodes : Buffer{},
                                                         async_multi_node_cap};
    async_tuning_round_ = round_id;
    while (!inflight_.empty() && (inflight_.size() > async_depth || inflight_.front().command->completed()))
      retire_round();
    return;
  }
  if (batch_trees) {
    record(fuse_gradient_root ? "gradient_tree" : "gpu_tree", batch_cmd->wait());
    pending.publish();
    for (std::size_t idx = 0; idx < total_trees; ++idx) {
      auto const& round = batch_rounds[idx];
      if (round.unit_mismatch)
        active_tuning["histogram_unit_hessian"] =
            !reinterpret_cast<GradCert const*>(round.unit_mismatch.as<Pair>() + round.unit_groups)[round.group].unit_mismatch;
      if (round.screen_counters) {
        auto const* values = round.screen_counters.as<u32>();
        split_screening.candidates += values[0]; split_screening.certified += values[1];
        split_screening.uncertain += values[2]; split_screening.exact += values[3];
        split_screening.groups += values[4]; split_screening.exact_groups += values[5];
      }
      u32 evaluated_levels = 0;
      auto tree = replay_gpu_tree(round, evaluated_levels);
      active_tuning["gpu_tree_levels"] = evaluated_levels;
      trees.push_back(std::move(tree));
    }
  }
  auto margin_bytes = static_cast<std::size_t>(data.rows) * groups * sizeof(float);
  if (is_ranking(obj)) {
    active_tuning["ranking_cache"] = integer("metal_ranking_cache", 1);
    active_tuning["ranking_aggregation"] = integer("metal_ranking_aggregation", 1);
  }
  if (async_tree) {
    auto next_prediction = round_buffers ? pooled_buffer(margin_pool_, margin_bytes) : Buffer(margin_bytes);
    command.commit();
    std::vector<GpuTreeRound> single_tree;
    single_tree.push_back(async_tree);
    inflight_.push_back(InFlightRound{std::move(owned_command), std::move(single_tree), {}, {}, {}});
    // The committed command now produces this cache version.
    pending.publish();
    ++rounds;
    active_tuning["prediction_cache_deferred"] = 1;
    active_tuning["prediction_cache_consumed"] = consumed_prediction;
    active_tuning["async_rounds"] = async_depth;
    active_tuning["batch_trees"] = 0;
    active_tuning["round_buffers"] = round_buffers;
    active_tuning["commit_early"] = commit_early;
    // Same tree range and floating-point additions as the forest recipe
    // below, reading the emitted single-tree table instead. Unused inputs
    // (base scores, categories, tree and leaf weights) bind a valid buffer.
    PredictParams pp{data.rows, data.cols, groups, 1, rounds - 1, rounds, objective(), 1, 1, groups, 0, 0};
    auto input = data.is_sparse() ? data.sparse_->csr_row_ptr : data.partition_data();
    auto bounds = data.partition_category_bounds();
    pp.bin_partition = static_cast<u32>(static_cast<bool>(bounds));
    auto const& unused = async_tree.meta;
    bool use_bins_pred = !data.is_sparse() && data.bins && data.cuts && data.cut_counts &&
                         data.cuts_sorted && data.histogram_bins <= 65534 && !bounds &&
                         input.native() == data.data.native();
    prediction_cache(data).deferred = DeferredPrediction{{input, async_tree.nodes, async_tree.meta, unused, prediction,
                                                          async_tree.categories ? async_tree.categories : unused,
                                                          unused, unused, bounds ? bounds : unused},
                                                         next_prediction, pp, rounds,
                                                         data.is_sparse() ? data.sparse_->csr_col_idx : Buffer{},
                                                         data.is_sparse() ? data.partition_data() : Buffer{},
                                                         use_bins_pred ? data.bins : Buffer{},
                                                         use_bins_pred ? data.cuts : Buffer{},
                                                         use_bins_pred ? data.cut_counts : Buffer{},
                                                         use_bins_pred ? data.histogram_bins : 0u,
                                                         use_bins_pred ? async_tree.bin_nodes : Buffer{},
                                                         async_tree.node_capacity};
    async_tuning_round_ = async_tree.round;
    // Retire completed rounds in order, then bound the rounds in flight.
    while (!inflight_.empty() && (inflight_.size() > async_depth || inflight_.front().command->completed()))
      retire_round();
    return;
  }
  // Retirement of committed asynchronous rounds may precede this round's
  // trees; they occupy earlier rounds, so scan the same-round suffix now.
  if (dropout_round) dropout_cache_.trees = dropout_trees;
  auto first_new_tree = trees.size();
  while (first_new_tree && trees[first_new_tree - 1].round == rounds) --first_new_tree;
  normalize_trees(static_cast<std::size_t>(tree_groups) * parallel);
  ++rounds;
  // TreeBuilder replaces the tuning map. Publish these per-update selections
  // after tree construction so its workspace/profile reset cannot erase them.
  active_tuning["prediction_cache_deferred"] = 0;
  active_tuning["prediction_cache_consumed"] = consumed_prediction;
  active_tuning["async_rounds"] = 0;
  active_tuning["batch_trees"] = batch_trees;
  active_tuning["round_buffers"] = round_buffers;
  active_tuning["commit_early"] = commit_early;
  if (is_tree_update()) active_tuning["update_fused"] = fuse_update;
  upload_model();
  if (tree_weights_.empty()) {
    Buffer next_prediction = round_buffers ? pooled_buffer(margin_pool_, margin_bytes) : Buffer(margin_bytes);
    PredictParams pp{data.rows, data.cols, groups, static_cast<u32>(trees.size()), rounds - 1, rounds, objective(), 1, 1, groups, 0, 0};
    pp.tree_begin = static_cast<u32>(first_new_tree);
    bool unpartitioned = is_tree_update() || has_refresh();
    auto bounds = unpartitioned ? Buffer{} : data.partition_category_bounds();
    pp.bin_partition = static_cast<u32>(static_cast<bool>(bounds));
    auto& cached = prediction_cache(data);
    // Prediction with a base margin resets the prefix version before growing.
    auto version = data.get_info("base_margin").empty() ? rounds : 1;
    if (data.is_sparse()) {
      auto csr_vals = unpartitioned ? data.sparse_->csr_val : data.partition_data();
      if (defer_prediction && (fuse_update || active_tuning["gpu_tree"])) {
        cached.deferred = DeferredPrediction{{data.sparse_->csr_row_ptr, forest_nodes_, forest_trees_, base_buffer_, prediction,
                                              forest_categories_, forest_weights_, forest_leaf_weights_,
                                              bounds ? bounds : base_buffer_}, next_prediction, pp, version,
                                             data.sparse_->csr_col_idx, csr_vals};
        active_tuning["prediction_cache_deferred"] = 1;
      } else {
        Command cache("update training predictions");
        cache.dispatch("predict_csr", {data.sparse_->csr_row_ptr, data.sparse_->csr_col_idx, csr_vals,
                                       forest_nodes_, forest_trees_, base_buffer_, prediction, next_prediction,
                                       forest_categories_, forest_weights_, forest_leaf_weights_, bounds ? bounds : base_buffer_},
                       pp, {div_up(data.rows, 256), groups, 1});
        record("prediction_cache", cache.wait());
        cached.set_margins(next_prediction, version);
      }
    } else {
      auto input = unpartitioned ? data.data : data.partition_data();
      if (defer_prediction && (defer_vector || fuse_update || active_tuning["gpu_tree"])) {
        // Only the general predictor reads the separate vector leaf weights.
        bool use_bins_pred = !vector && !unpartitioned && data.bins && data.cuts && data.cut_counts &&
                             data.cuts_sorted && data.histogram_bins <= 65534 && !bounds &&
                             input.native() == data.data.native() &&
                             std::none_of(data.categorical.as<std::uint8_t>(),
                                          data.categorical.as<std::uint8_t>() + data.cols,
                                          [](auto t) { return t != 0; });
        u32 max_tree_nodes = 0;
        for (std::size_t t = first_new_tree; t < trees.size(); ++t)
          max_tree_nodes = std::max(max_tree_nodes, static_cast<u32>(trees[t].nodes.size()));
        cached.deferred = DeferredPrediction{{input, forest_nodes_, forest_trees_, base_buffer_, prediction,
                                              forest_categories_, forest_weights_, forest_leaf_weights_,
                                              bounds ? bounds : base_buffer_}, next_prediction, pp, version,
                                             {}, {},
                                             use_bins_pred ? data.bins : Buffer{},
                                             use_bins_pred ? data.cuts : Buffer{},
                                             use_bins_pred ? data.cut_counts : Buffer{},
                                             use_bins_pred ? data.histogram_bins : 0u,
                                             Buffer{}, max_tree_nodes};
        active_tuning["prediction_cache_deferred"] = 1;
      } else {
        Command cache("update training predictions");
        cache.dispatch("predict", {input, forest_nodes_, forest_trees_, base_buffer_, prediction, next_prediction, forest_categories_, forest_weights_, forest_leaf_weights_, bounds ? bounds : base_buffer_}, pp, {div_up(data.rows, 256), groups, 1});
        record("prediction_cache", cache.wait());
        cached.set_margins(next_prediction, version);
      }
    }
  }
}
void Learner::reset(bool clear_dropout) {
  drain();
  if (clear_dropout) {
    dropped_trees_.clear();
    trees_to_update_.clear(); update_original_weights_ = false;
    linear_mass_ = {}; linear_previous_ = {}; linear_order_.clear();
    linear_converged_ = false; linear_configuration_dirty_ = true;
    if (is_linear()) clear_linear_parameters();
    else { clear_tree_updater(); params["process_type"] = "default"; }
    ranking_objective_cache_.reset(); ranking_metric_caches_.clear();
    ranking_bias_work_initialized_ = false;
  }
  feature_scores_ = {};
  scored_trees_ = 0;
  tree_workspace_.clear(); tree_workspace_inputs_.clear();
  parallel_workspaces_.clear(); parallel_workspace_inputs_.clear();
  csr_masked_caches_.clear();
  hist_pool_.clear();
  round_buffers_ = {}; margin_pool_.clear(); round_output_pool_.clear();
  refresh_workspace_.clear();
  sampling_workspace_.clear();
  refresh_source_ = {}; refresh_matrix_.reset();
  linear_model_ = {}; linear_workspace_.clear(); linear_matrix_.reset(); base_buffer_ = {};
  prediction_caches_.clear();
  validated_matrix_.reset();
  metric_validations_.clear();
  survival_orders_.clear();
  dropout_cache_ = {};
  prediction_nodes_ = {}; regular_scalar_forest_ = regular_vector_forest_ = false;
  forest_nodes_ = {}; forest_trees_ = {}; forest_categories_ = {}; forest_weights_ = {}; forest_leaf_weights_ = {}; forest_size_ = std::numeric_limits<std::size_t>::max();
  forest_node_count_ = 0; forest_category_count_ = 0; forest_leaf_count_ = 0;
  invalidate_shap();
}
std::string Learner::default_metric() const {
  auto obj = objective();
  if (is_ranking(obj)) {
    auto p = ranking_parameters(0);
    return std::string(obj == 18 ? "map" : "ndcg") + (p.mean ? "" : "@" + std::to_string(p.num_pairs));
  }
  return (obj == 1 && str("objective") != "reg:logistic") || obj == 2 ? "logloss" :
         obj == 3 || obj == 4 ? "mlogloss" : (obj == 6 || obj == kSquaredLog1p) ? "rmsle" : obj == 9 ? "mphe" :
         obj == 5 ? "poisson-nloglik" : obj == 7 ? "gamma-deviance" : obj == 10 ? "error" :
         obj == 8 ? "tweedie-nloglik@" + str("tweedie_variance_power", "1.5") :
         obj == 11 ? "mae" : obj == 12 ? "quantile" : obj == 13 ? "expectile" :
         obj == 14 ? "normal-nloglik" : obj == 15 ? "aft-nloglik" : obj == 16 ? "cox-nloglik" : "rmse";
}
std::string Learner::evaluate(int iteration, std::span<std::shared_ptr<Matrix> const> datasets,
                              std::span<std::string const> names) {
  // Evaluation without data neither reads the model nor waits for rounds.
  if (!datasets.empty()) drain();
  configure();
  require(initialized, "Model is not yet initialized (not fitted).");
  if (metrics.empty() && !integer("disable_default_eval_metric", 0)) {
    auto name = default_metric();
    if (is_ranking(objective())) ranking_metric_configs_[name] = ranking_metric_config(name)["lambdarank_param"];
    metrics.push_back(std::move(name));
  }
  std::ostringstream output; output << '[' << iteration << ']' << std::setprecision(10);
  bool batch = boolean("metal_eval_batch", true);
  // Retain the latest round's trees before a training-set evaluation
  // consumes its deferred prediction. Held-out matrices can traverse
  // that same suffix, with their own feature values and raw margins.
  std::optional<DeferredPrediction> tail;
  if (batch && !metrics.empty() && !is_linear() && tree_weights_.empty() && rounds) {
    for (auto const& cache : prediction_caches_) {
      if (!cache.deferred || cache.thread != std::this_thread::get_id()) continue;
      auto const& d = *cache.deferred;
      if (d.rounds != rounds || d.params.begin != rounds - 1 || d.params.end != rounds ||
          d.params.groups != groups || d.params.has_tree_weights) continue;
      tail.emplace(DeferredPrediction{d.inputs, {}, d.params, rounds});
      break;
    }
  }
  for (std::size_t i = 0; i < datasets.size(); ++i) {
    auto const& data = *datasets[i];
    // A training matrix may already have an exact recipe for this version
    // of its margins. Consume it in the metrics command, without first
    // uploading the forest or waiting for a separate prediction command.
    PredictionCache* pending = nullptr;
    std::optional<DeferredPrediction> validation;
    if (batch && !metrics.empty() && !is_linear() && data.cols == num_feature &&
        data.get_info("base_margin").empty() && tree_weights_.empty()) {
      for (auto& cache : prediction_caches_) {
        if (cache.deferred && cache.deferred->rounds == rounds &&
            cache.thread == std::this_thread::get_id() && cache.matrix.lock().get() == &data) {
          pending = &cache;
          break;
        }
      }
      if (!pending && tail && data.rows) {
        auto& cache = prediction_cache(data);
        if (!cache.deferred && cache.rounds == rounds - 1 && (cache.margins || rounds == 1)) {
          auto& next = validation.emplace(*tail);
          auto input = data.data_for_categories(categories);
          if (data.is_sparse()) {
            next.csr_col_idx = data.sparse_->csr_col_idx;
            next.csr_val = input;
            input = data.sparse_->csr_row_ptr;
          }
          next.params.rows = data.rows;
          next.params.bin_partition = 0;
          next.params.has_margin = rounds > 1;
          next.inputs[0] = input;
          if (rounds == 1) next.inputs[3] = upload(base_margin);
          next.inputs[4] = rounds == 1 ? data.margins : cache.margins;
          next.output = pooled_buffer(margin_pool_, checked_product(checked_product(data.rows, groups), sizeof(float)));
          pending = &cache;
        }
      }
    }
    Buffer prediction;
    if (!pending) prediction = predict(data, {{"type", 0}, {"eval", true}}).values;
    for (std::size_t first = 0; first < metrics.size();) {
      auto last = batch ? metrics.size() : first + 1;
      Command command("evaluation metrics", boolean("metal_coalesce_encoders", true));
      AucOrder order;
      std::vector<MetricResult> results;
      try {
        if (pending) {
          auto& deferred = validation ? *validation : *pending->deferred;
          auto margins = encode_deferred_prediction(deferred, command);
          prediction = margins;
          if (needs_prediction_transform(objective(), groups, true)) {
            auto params = deferred.params;
            params.objective = objective();
            params.type = 0;
            prediction = pooled_buffer(metric_pool_, margins.size());
            command.dispatch("transform_copy", {margins, prediction}, params, {div_up(data.rows, 256), 1, 1});
          }
        }
        for (auto j = first; j < last; ++j) {
          auto const& name = metrics[j];
          if (name != "aft-nloglik" && name != "interval-regression-accuracy")
            require(data.get_info("label").size() == static_cast<std::size_t>(data.rows) * data.label_cols,
                    "Evaluation data requires labels.");
          results.push_back(encode_metric(command, data, prediction, name, order));
        }
        if (command.encoder_count()) record("metrics", command.wait());
      } catch (...) {
        if (pending && !validation) pending->deferred->output = {};
        throw;
      }
      if (pending) {
        if (validation) pending->set_margins(validation->output, rounds);
        else finish_deferred_prediction(*pending);
        pending = nullptr;
      }
      for (auto j = first; j < last; ++j)
        output << '\t' << names[i] << '-' << metrics[j] << ':' << results[j - first]();
      first = last;
    }
  }
  return output.str();
}
}  // namespace metalgb
