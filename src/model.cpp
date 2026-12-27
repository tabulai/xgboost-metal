#include "metalgb/engine.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <cstring>
#include <functional>
#include <numeric>
#include <sstream>
#include <type_traits>

namespace metalgb {
namespace {
u32 string_uint(Json const& value) { return value.is_string() ? static_cast<u32>(std::stoul(value.get<std::string>())) : value.get<u32>(); }
std::string json_string(Json const& value) { return value.is_string() ? value.get<std::string>() : value.dump(); }
// Both the saved model and the configuration carry this small object.
// Asking for a configuration must not materialize the forest's node arrays.
Json model_parameters(Learner const& learner) {
  return {{"base_score", Json(learner.base_score).dump()},
          {"boost_from_average", learner.str("boost_from_average",
                                             learner.params.contains("base_score") ? "0" : "1")},
          {"num_class", std::to_string(learner.num_class)},
          {"num_feature", std::to_string(learner.num_feature)},
          {"num_target", std::to_string(learner.num_target)}};
}
Json objective_config(Learner const& learner) {
  Json out{{"name", learner.str("objective", "reg:squarederror")}};
  auto objective = learner.objective();
  if (Learner::is_ranking(objective)) return learner.ranking_config();
  if (objective == 1 || objective == 2) out["reg_loss_param"] = {{"scale_pos_weight", learner.str("scale_pos_weight", "1")}};
  if (objective == 3 || objective == 4) out["softmax_multiclass_param"] = {{"num_class", std::to_string(learner.num_class)}};
  if (objective == 8) out["tweedie_regression_param"] = {{"tweedie_variance_power", learner.str("tweedie_variance_power", "1.5")}};
  if (objective == 9) out["pseudo_huber_param"] = {{"huber_slope", learner.str("huber_slope", "1")}};
  if (objective == 12) out["quantile_loss_param"] = {{"quantile_alpha", Json(learner.loss_alphas("quantile")).dump()}};
  if (objective == 13) out["expectile_loss_param"] = {{"expectile_alpha", Json(learner.loss_alphas("expectile")).dump()}};
  if (objective == 15) out["aft_loss_param"] = {
      {"aft_loss_distribution", learner.str("aft_loss_distribution", "normal")},
      {"aft_loss_distribution_scale", learner.str("aft_loss_distribution_scale", "1")}};
  return out;
}

// Build each array in its final object. Reserving once also lets the node
// loop append to the columns without looking their field names up again.
Json& model_array(Json& object, char const* name, std::size_t count = 0) {
  auto& array = object[name];
  array = Json::array();
  array.get_ref<Json::array_t&>().reserve(count);
  return array;
}

// Keep the tree schema in one place. JSON uses ordered object keys. Visit
// them in the same order for the binary writer so previously saved models
// and checkpoints keep exactly the same byte representation.
template <class Writer>
void write_tree(Writer& out, Tree const& tree, u32 index, u32 features) {
  std::size_t deleted = 0;
  std::vector<u32> categories, nodes, sizes;
  std::vector<std::size_t> segments;
  categories.reserve(tree.categories.size());
  for (std::size_t i = 0; i < tree.nodes.size(); ++i) {
    auto const& n = tree.nodes[i];
    deleted += n.feature == INT32_MAX && n.default_left;
    if (!n.split_type) continue;
    nodes.push_back(static_cast<u32>(i));
    segments.push_back(categories.size());
    sizes.push_back(n.category_count);
    for (u32 j = 0; j < n.category_count; ++j)
      categories.push_back(tree.categories.at(std::size_t(n.category_begin) + j));
  }
  auto column = [&](char const* name, auto get) { out.column(name, tree.nodes, get); };
  out.column("base_weights", tree.base_weights);
  out.column("categories", categories);
  out.column("categories_nodes", nodes);
  out.column("categories_segments", segments);
  out.column("categories_sizes", sizes);
  column("default_left", [](Node const& n) { return n.default_left; });
  out.field("id", index);
  if (tree.outputs > 1) out.column("leaf_weights", tree.leaf_weights);
  column("left_children", [](Node const& n) { return n.left; });
  column("loss_changes", [](Node const& n) { return n.gain; });
  column("parents", [&](Node const& n) { return n.parent < 0 && tree.outputs == 1 ? INT32_MAX : n.parent; });
  column("right_children", [](Node const& n) { return n.right; });
  column("split_conditions", [&](Node const& n) { return n.left < 0 && tree.outputs == 1 ? n.leaf : n.threshold; });
  column("split_indices", [](Node const& n) { return n.feature < 0 ? 0 : n.feature; });
  column("split_type", [](Node const& n) { return n.split_type; });
  column("sum_hessian", [](Node const& n) { return n.cover; });
  out.field("tree_param", {{"num_deleted", std::to_string(deleted)}, {"num_feature", std::to_string(features)},
                           {"num_nodes", std::to_string(tree.nodes.size())}, {"size_leaf_vector", std::to_string(tree.outputs)}});
}

struct JsonTree {
  Json value;
  void field(char const* name, Json item) { value[name] = std::move(item); }
  template <class T, class Get = std::identity>
  void column(char const* name, std::vector<T> const& source, Get get = {}) {
    auto& array = model_array(value, name, source.size());
    for (auto const& item : source) array.emplace_back(get(item));
  }
};

// Stream the large numeric arrays in both formats. XGBoost UBJSON uses
// big-endian int64 lengths and integers, and float32 model values. For
// text use the bundled JSON formatter, including its float promotion.
template <bool Binary>
struct ModelWriter {
  std::vector<std::uint8_t>& out;
  Learner const& model;
  Json const& payload;

  template <class T>
  static void put(std::uint8_t* dst, char tag, T value) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8);
    if constexpr (std::endian::native == std::endian::little) {
      if constexpr (sizeof(T) == 4) value = __builtin_bswap32(value);
      else value = __builtin_bswap64(value);
    }
    dst[0] = tag;
    std::memcpy(dst + 1, &value, sizeof(T));
  }
  template <class T>
  void number(char tag, T value) {
    std::array<std::uint8_t, 1 + sizeof(T)> bytes;
    put(bytes.data(), tag, value);
    out.insert(out.end(), bytes.begin(), bytes.end());
  }
  void string(std::string_view value) {
    number('L', std::uint64_t(value.size()));
    out.insert(out.end(), value.begin(), value.end());
  }
  void array(std::size_t count) {
    out.push_back('[');
    if constexpr (Binary) {
      out.push_back('#');
      number('L', std::uint64_t(count));
    }
  }
  void append(std::string_view text) {
    out.insert(out.end(), text.begin(), text.end());
  }
  void key(std::string_view name, bool literal) {
    if constexpr (Binary) string(name);
    else {
      if (out.back() != '{') out.push_back(',');
      // Tree keys are ASCII literals. Metadata may contain arbitrary
      // user keys, including quotes, control bytes and UTF-8.
      if (literal || std::all_of(name.begin(), name.end(), [](unsigned char c) {
            return c >= 0x20 && c < 0x7f && c != '"' && c != '\\';
          })) {
        out.push_back('"');
        append(name);
        out.push_back('"');
      } else append(Json(name).dump());
      out.push_back(':');
    }
  }
  void field(char const* name, Json const& value) {
    key(name, true);
    if constexpr (Binary) write(value);
    else append(dump_json(value));
  }
  template <class T, class Get = std::identity>
  void column(char const* name, std::vector<T> const& source, Get get = {}) {
    key(name, true);
    values(source, get);
  }
  template <class T, class Get = std::identity>
  void values(std::vector<T> const& source, Get get = {}) {
    array(source.size());
    using Value = std::remove_cvref_t<decltype(get(source.front()))>;
    static_assert(std::is_integral_v<Value> || std::is_same_v<Value, float>);
    constexpr bool floating = std::is_same_v<Value, float>;
    if constexpr (Binary) {
      if (source.empty()) return;
      constexpr std::size_t stride = floating ? 5 : 9;
      auto begin = out.size();
      require(source.size() <= (out.max_size() - begin) / stride, "Model buffer is too large.");
      out.resize(begin + stride * source.size());
      auto dst = out.data() + begin;
      for (auto const& item : source) {
        if constexpr (floating) put(dst, 'd', std::bit_cast<std::uint32_t>(get(item)));
        else put(dst, 'L', static_cast<std::uint64_t>(get(item)));
        dst += stride;
      }
    } else {
      // Flush a bounded piece at a time, avoiding both reallocation
      // per number and a worst-case reservation for the whole column.
      char text[4096];
      auto pos = text;
      auto flush = [&] {
        out.insert(out.end(), text, pos);
        pos = text;
      };
      bool first = true;
      for (auto const& item : source) {
        if (!first) *pos++ = ',';
        first = false;
        auto value = get(item);
        if constexpr (floating) {
          if (std::isfinite(value)) {
            pos = nlohmann::detail::to_chars(pos, pos + 64, Json::number_float_t(value));
          } else {
            flush();
            append(dump_json(value));
          }
        } else pos = std::to_chars(pos, pos + 64, value).ptr;
        if (pos >= text + sizeof(text) - 65) flush();
      }
      flush();
      out.push_back(']');
    }
  }
  void write(Json const& value) {
    if (&value == &payload) {
      if (model.is_linear()) {
        values(model.linear_weights);
        return;
      }
      array(model.trees.size());
      for (std::size_t i = 0; i < model.trees.size(); ++i) {
        if (!Binary && i) out.push_back(',');
        out.push_back('{');
        write_tree(*this, model.trees[i], static_cast<u32>(i), model.num_feature);
        out.push_back('}');
      }
      if constexpr (!Binary) out.push_back(']');
    } else if (value.is_object()) {
      out.push_back('{');
      for (auto const& [name, child] : value.get_ref<Json::object_t const&>()) {
        key(name, false);
        write(child);
      }
      out.push_back('}');
    } else if constexpr (!Binary) {
      append(dump_json(value));
    } else if (value.is_array()) {
      array(value.size());
      for (auto const& child : value.get_ref<Json::array_t const&>()) write(child);
    } else if (value.is_string()) {
      out.push_back('S');
      string(value.get_ref<std::string const&>());
    } else if (value.is_boolean()) out.push_back(value.get<bool>() ? 'T' : 'F');
    else if (value.is_null()) out.push_back('Z');
    else if (value.is_number_float()) number('d', std::bit_cast<std::uint32_t>(value.get<float>()));
    else number('L', std::uint64_t(value.get<std::int64_t>()));
  }
};
}  // namespace

Json Learner::model() {
  auto document = model_metadata(true);
  if (is_linear()) {
    document.at("learner").at("gradient_booster").at("model").at("weights") = linear_weights;
    return document;
  }
  auto& forest = document.at("learner").at("gradient_booster").at("model").at("trees");
  forest.get_ref<Json::array_t&>().reserve(trees.size());
  for (std::size_t i = 0; i < trees.size(); ++i) {
    JsonTree tree;
    write_tree(tree, trees[i], static_cast<u32>(i), num_feature);
    forest.push_back(std::move(tree.value));
  }
  return document;
}

void Learner::save_model(std::vector<std::uint8_t>& out, std::string_view format, bool with_config) {
  require(format == "json" || format == "ubj", "Model format must be json or ubj.");
  Json state;
  auto& document = with_config ? state["Model"] : state;
  document = model_metadata(true);
  if (with_config) state["Config"] = config();
  // Select the deferred array by identity. User attributes can also
  // be named "trees" or "weights".
  auto& booster = document.at("learner").at("gradient_booster").at("model");
  auto& payload = booster.at(is_linear() ? "weights" : "trees");
  out.clear();
  if (format == "json") ModelWriter<false>{out, *this, payload}.write(state);
  else ModelWriter<true>{out, *this, payload}.write(state);
}

Json Learner::model_metadata(bool include_trees) {
  drain();
  configure();
  require(tree_weights_.size() <= trees.size(), "Tree weights cannot exceed the number of active trees.");
  // Assemble the envelope first. Nested JSON initializer lists would
  // otherwise copy all of the node arrays at each enclosing level.
  Json document;
  document["version"] = {3, 6, 0};
  auto& learner = document["learner"];
  learner["attributes"] = attributes;
  learner["feature_names"] = feature_names;
  learner["feature_types"] = feature_types;
  learner["learner_model_param"] = model_parameters(*this);
  learner["objective"] = objective_config(*this);
  auto& booster = learner["gradient_booster"];
  booster["name"] = is_linear() ? "gblinear" : "gbtree";
  auto& model = booster["model"];
  if (is_linear()) {
    // Copies need the values here. Writers read the native array.
    if (include_trees) model["weights"] = Json::array();
    else model["weights"] = linear_weights;
    model["boosted_rounds"] = rounds;
    return document;
  }
  // Copies and slices use the ordinary metadata loader but already
  // have validated native trees. Give it an empty forest in that case.
  auto count = include_trees ? trees.size() : 0;
  auto iterations = include_trees ? rounds : 0u;
  model["trees"] = Json::array();
  auto& info = model_array(model, "tree_info", count);
  auto& ptr = model_array(model, "iteration_indptr", std::size_t(iterations) + 1);
  for (std::size_t t = 0; t < count; ++t) info.emplace_back(trees[t].group);
  std::size_t cursor = 0;
  for (u32 round = 0; round <= iterations; ++round) {
    while (cursor < count && trees[cursor].round < round) ++cursor;
    ptr.emplace_back(cursor);
  }
  model["gbtree_model_param"] = {{"num_parallel_tree", str("num_parallel_tree", "1")},
                                 {"num_trees", std::to_string(count)}};
  model["cats"] = serialize_categories(categories);
  if (include_trees && !tree_weights_.empty()) model["weight_drop"] = tree_weights_;
  return document;
}
void Learner::load_model(Json const& input) {
  drain();
  auto const& learner = input.at("learner");
  auto const& booster = learner.at("gradient_booster");
  auto name = booster.at("name").get<std::string>();
  require(name == "gbtree" || name == "dart" || name == "gblinear", "Model booster is not supported: " + name);
  auto const& mp = learner.at("learner_model_param");
  auto new_features = string_uint(mp.at("num_feature"));
  auto new_classes = string_uint(mp.at("num_class"));
  auto new_targets = mp.contains("num_target") ? string_uint(mp.at("num_target")) : 1;
  auto new_groups = std::max({1u, new_classes, new_targets});
  auto score_text = json_string(mp.at("base_score"));
  std::vector<float> scores = score_text.starts_with('[') ? parse_json(score_text).get<std::vector<float>>() : std::vector<float>{std::stof(score_text)};
  if (scores.size() == 1) scores.resize(new_groups, scores[0]);
  require(scores.size() == new_groups, "Invalid model base score shape.");
  auto const& tree_booster = name == "dart" ? booster.at("gbtree") : booster;
  auto const& source = tree_booster.at("model");
  auto loaded_categories = source.contains("cats") ? deserialize_categories(source["cats"]) : Json::array();
  require(loaded_categories.empty() || loaded_categories.size() == new_features, "Invalid category feature count in model.");
  std::vector<Tree> loaded;
  std::vector<float> loaded_linear, weights;
  u32 parallel = 1, new_rounds = 0;
  if (name == "gblinear") {
    loaded_linear = source.at("weights").get<std::vector<float>>();
    require(loaded_linear.empty() || loaded_linear.size() == checked_product(static_cast<std::size_t>(new_features) + 1, new_groups),
            "Invalid linear model weight shape.");
    auto count = source.value("boosted_rounds", std::int64_t{0});
    require(count >= 0 && count <= INT32_MAX, "Invalid linear model boosted_rounds.");
    new_rounds = count;
  } else {
  auto const& source_trees = source.at("trees");
  weights = source.value("weight_drop", std::vector<float>{});
  // Legacy DART stored weights beside its nested gbtree model. Early gbtree
  // versions also accepted them beside the model object.
  if (booster.contains("weight_drop")) weights = booster["weight_drop"].get<std::vector<float>>();
  require(weights.empty() || weights.size() == source_trees.size(), "Tree weights must have one entry per tree.");
  require(std::all_of(weights.begin(), weights.end(), [](float w) { return std::isfinite(w); }), "Tree weights must be finite.");
  auto const& info = source.at("tree_info");
  require(info.size() == source_trees.size(), "Invalid tree_info length.");
  std::vector<u32> round_ptr;
  if (source.contains("iteration_indptr")) round_ptr = source["iteration_indptr"].get<std::vector<u32>>();
  parallel = string_uint(source.at("gbtree_model_param").at("num_parallel_tree"));
  require(parallel > 0, "Invalid num_parallel_tree in model.");
  if (round_ptr.empty()) {
    bool vector = !source_trees.empty() && string_uint(source_trees[0].at("tree_param").at("size_leaf_vector")) > 1;
    auto per_round = (vector ? 1u : new_groups) * parallel;
    require(source_trees.size() % per_round == 0, "Invalid model tree count.");
    for (u32 i = 0; i <= source_trees.size(); i += per_round) round_ptr.push_back(i);
  }
  require(!round_ptr.empty() && round_ptr.front() == 0 && round_ptr.back() == source_trees.size() && std::is_sorted(round_ptr.begin(), round_ptr.end()), "Invalid iteration pointers.");
  loaded.reserve(source_trees.size());
  for (u32 t = 0; t < source_trees.size(); ++t) {
    auto const& value = source_trees[t];
    auto count = string_uint(value.at("tree_param").at("num_nodes"));
    require(count > 0, "A tree must have a root node.");
    auto column = [&](char const* name) -> Json const& {
      auto const& field = value.at(name);
      require(field.is_array() && field.size() == count, "Inconsistent node-array length.");
      return field;
    };
    auto const& left = column("left_children");
    auto const& right = column("right_children");
    auto const& parents = column("parents");
    auto const& thresholds = column("split_conditions");
    auto const& indices = column("split_indices");
    auto const& defaults = column("default_left");
    auto const& covers = column("sum_hessian");
    auto const& gains = column("loss_changes");
    auto const* types = value.contains("split_type") ? &value["split_type"] : nullptr;
    if (types) require(types->is_array() && types->size() == count, "Invalid model split-type array.");
    bool has_weights = value.contains("base_weights");
    Tree tree; tree.group = info[t].get<u32>();
    tree.outputs = std::max(1u, string_uint(value.at("tree_param").at("size_leaf_vector")));
    require(tree.outputs == 1 || tree.outputs == new_groups, "Vector leaf width must match model output groups.");
    bool legacy_vector = tree.outputs > 1 && !value.contains("leaf_weights");
    if (tree.outputs > 1 && !legacy_vector) {
      tree.leaf_weights = value["leaf_weights"].get<std::vector<float>>();
      require(!tree.leaf_weights.empty() && tree.leaf_weights.size() % tree.outputs == 0,
              "Invalid vector leaf-weight array.");
    }
    if (has_weights) {
      tree.base_weights = value["base_weights"].get<std::vector<float>>();
      require(tree.base_weights.size() % count == 0, "Invalid model base-weight array.");
      tree.split_outputs = tree.base_weights.size() / count;
      require(tree.split_outputs > 0 && tree.split_outputs <= tree.outputs, "Invalid model split-output width.");
      require(!legacy_vector || tree.split_outputs == tree.outputs, "Legacy vector model requires full-width node weights.");
    } else {
      require(tree.outputs == 1, "Vector models require base weights.");
      tree.base_weights.resize(count);
    }
    require(tree.group < new_groups, "Tree output group is out of range.");
    tree.round = std::upper_bound(round_ptr.begin(), round_ptr.end(), t) - round_ptr.begin() - 1;
    tree.nodes.resize(count);
    for (u32 i = 0; i < count; ++i) {
      Node& n = tree.nodes[i];
      n.left = left[i].get<i32>(); n.right = right[i].get<i32>();
      n.parent = parents[i].get<i32>(); if (i == 0) n.parent = -1;
      n.feature = indices[i].get<i32>();
      n.default_left = defaults[i].is_boolean() ? defaults[i].get<bool>() : defaults[i].get<u32>();
      n.cover = covers[i].get<float>(); n.gain = gains[i].get<float>();
      n.threshold = thresholds[i].get<float>();
      n.split_type = types ? (*types)[i].get<u32>() : 0;
      require(n.split_type <= 1, "Invalid model split type.");
      if (n.left < 0) {
        if (tree.outputs > 1) {
          if (legacy_vector) {
            n.right = tree.leaf_weights.size() / tree.outputs;
            auto begin = tree.base_weights.begin() + std::size_t(i) * tree.outputs;
            tree.leaf_weights.insert(tree.leaf_weights.end(), begin, begin + tree.outputs);
          }
          require(n.right >= 0 && std::size_t(n.right) < tree.leaf_weights.size() / tree.outputs,
                  "Vector leaf-weight index is out of bounds.");
        } else { require(n.right < 0, "Invalid leaf child."); n.leaf = n.threshold; }
      }
      else require(n.right >= 0 && static_cast<u32>(n.left) < count && static_cast<u32>(n.right) < count && n.feature >= 0 && static_cast<u32>(n.feature) < new_features, "Model contains an out-of-range tree index.");
      if (!has_weights) tree.base_weights[i] = n.leaf;
    }
    std::vector<std::uint8_t> categorical_seen(count, 0);
    if (value.contains("categories_nodes")) {
      auto const& nodes = value["categories_nodes"];
      auto const& segments = value.at("categories_segments");
      auto const& sizes = value.at("categories_sizes");
      auto const& categories = value.at("categories");
      require(nodes.size() == segments.size() && nodes.size() == sizes.size(), "Invalid model categorical segments.");
      for (u32 i = 0; i < nodes.size(); ++i) {
        auto id = nodes[i].get<u32>(), begin = segments[i].get<u32>(), size = sizes[i].get<u32>();
        require(id < count && !categorical_seen[id] && tree.nodes[id].split_type == 1,
                "Invalid categorical node in model.");
        require(std::uint64_t(begin) + size <= categories.size(), "Categorical model segment is out of bounds.");
        categorical_seen[id] = 1;
        std::vector<u32> selected;
        for (u32 j = 0; j < size; ++j) {
          auto category = categories[begin + j].get<u32>();
          require(category < 16777216, "Invalid category value in model.");
          selected.push_back(category);
        }
        std::sort(selected.begin(), selected.end());
        selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
        tree.nodes[id].category_begin = tree.categories.size();
        tree.nodes[id].category_count = selected.size();
        tree.categories.insert(tree.categories.end(), selected.begin(), selected.end());
      }
    }
    for (u32 i = 0; i < count; ++i) require(!tree.nodes[i].split_type || categorical_seen[i], "Categorical model node is missing its category set.");
    std::vector<std::uint8_t> seen(count, 0);
    std::function<void(u32, u32)> visit = [&](u32 n, u32 depth) {
      require(depth <= 1024 && !seen[n], "Model contains a cyclic or excessively deep tree.");
      seen[n] = 1;
      if (tree.nodes[n].left >= 0) { visit(tree.nodes[n].left, depth + 1); visit(tree.nodes[n].right, depth + 1); }
    };
    visit(0, 0);
    auto deleted = std::count_if(tree.nodes.begin(), tree.nodes.end(), [](auto const& node) {
      return node.feature == INT32_MAX && node.default_left;
    });
    require(deleted == string_uint(value.at("tree_param").value("num_deleted", Json("0"))),
            "Model deleted-node count does not match its node records.");
    for (u32 i = 0; i < count; ++i)
      require(!seen[i] || tree.nodes[i].feature != INT32_MAX || !tree.nodes[i].default_left,
              "A deleted model node must not be reachable from the root.");
    loaded.push_back(std::move(tree));
  }
  new_rounds = round_ptr.size() - 1;
  }
  params.clear(); metrics.clear(); ranking_metric_configs_.clear();
  rng_.seed(0); rng_seed_ = "0";
  params["booster"] = name == "gblinear" ? "gblinear" : "gbtree";
  params["objective"] = learner.at("objective").at("name").get<std::string>();
  params["num_parallel_tree"] = std::to_string(parallel);
  params["num_class"] = std::to_string(new_classes);
  params["num_target"] = std::to_string(new_targets);
  params["boost_from_average"] = mp.contains("boost_from_average") ? json_string(mp["boost_from_average"]) : "1";
  for (auto const& [key, val] : learner.at("objective").items()) if (val.is_object()) for (auto const& [name, v] : val.items()) params[name] = json_string(v);
  load_ranking_state(learner.at("objective"));
  num_feature = new_features; num_class = new_classes; num_target = new_targets; groups = new_groups;
  base_score = std::move(scores); base_margin = score_margins(base_score);
  attributes = learner.value("attributes", std::map<std::string, std::string, std::less<>>{});
  feature_names = learner.value("feature_names", std::vector<std::string>{});
  feature_types = learner.value("feature_types", std::vector<std::string>{});
  categories = std::move(loaded_categories);
  configuration_dirty_ = false; base_score_changed_ = false;
  trees = std::move(loaded); tree_weights_ = std::move(weights);
  linear_weights = std::move(loaded_linear);
  rounds = new_rounds; initialized = true; reset();
}
Json Learner::config(bool include_rng) {
  drain();
  configure();
  require(tree_weights_.size() <= trees.size(), "Tree weights cannot exceed the number of active trees.");
  Json metric = Json::array();
  for (auto const& m : metrics) {
    Json value{{"name", m}};
    if (m.starts_with("ndcg") || m.starts_with("map") || m.starts_with("pre@") || m == "pre" || m == "pre-")
      value = ranking_metric_config(m);
    if (m == "quantile" || m == "expectile") value[m + "_loss_param"] = {{m + "_alpha", Json(loss_alphas(m)).dump()}};
    if (m == "aft-nloglik") value["aft_loss_param"] = {
        {"aft_loss_distribution", str("aft_loss_distribution", "normal")},
        {"aft_loss_distribution_scale", str("aft_loss_distribution_scale", "1")}};
    metric.push_back(std::move(value));
  }
  Json document;
  document["version"] = {3, 6, 0};
  auto& learner = document["learner"];
  auto& generic = learner["generic_param"];
  generic = {{"device", "metal:0"}, {"nthread", str("nthread", "0")}, {"n_jobs", str("nthread", "0")},
             {"seed", str("seed", "0")}, {"random_state", str("seed", "0")},
             {"seed_per_iteration", boolean("seed_per_iteration", false) ? "1" : "0"},
             {"validate_parameters", "1"}};
  if (include_rng) {
    std::ostringstream state;
    state << std::hex << rng_;
    generic["rng_state"] = state.str();
  }
  learner["learner_model_param"] = model_parameters(*this);
  learner["learner_train_param"] = {
      {"booster", is_linear() ? "gblinear" : "gbtree"},
      {"objective", str("objective", "reg:squarederror")},
      {"multi_strategy", str("multi_strategy", "one_output_per_tree")},
      {"disable_default_eval_metric", str("disable_default_eval_metric", "0")},
      {"base_score", str("base_score", "[]")},
      {"boost_from_average", str("boost_from_average", params.contains("base_score") ? "0" : "1")},
      {"num_class", std::to_string(num_class)}, {"num_target", std::to_string(num_target)}};
  auto& booster = learner["gradient_booster"];
  if (is_linear()) {
    booster = linear_config();
  } else {
    static constexpr std::pair<char const*, char const*> defaults[] = {
        {"learning_rate", "0.300000012"}, {"reg_lambda", "1"}, {"reg_alpha", "0"},
        {"min_child_weight", "1"}, {"min_split_loss", "0"}, {"multi_projection_ratio", "1"},
        {"max_depth", "6"}, {"max_leaves", "0"}, {"max_bin", "256"}, {"subsample", "1"},
        {"colsample_bytree", "1"}, {"colsample_bylevel", "1"}, {"colsample_bynode", "1"},
        {"max_delta_step", "0"}, {"grow_policy", "depthwise"}, {"sampling_method", "uniform"},
        {"monotone_constraints", "()"}, {"interaction_constraints", ""},
        {"max_cat_to_onehot", "4294967295"}, {"max_cat_threshold", "64"}, {"refresh_leaf", "1"},
        {"sparse_threshold", "0.2"}};
    auto& train = booster["tree_train_param"];
    for (auto const& [key, value] : defaults) train[key] = str(key, value);
    train["eta"] = train["learning_rate"];
    train["lambda"] = train["reg_lambda"];
    train["alpha"] = train["reg_alpha"];
    train["gamma"] = train["min_split_loss"];
    Json updater_configs = Json::array();
    std::string updater_sequence;
    for (auto const& name : tree_updaters_) {
      if (!updater_sequence.empty()) updater_sequence += ',';
      updater_sequence += name;
      Json value{{"name", name}};
      if (name == "grow_metal_hist") value["hist_train_param"] = {
        {"max_cached_hist_node", str("max_cached_hist_node", "18446744073709551615")},
        {"debug_synchronize", boolean("debug_synchronize", false) ? "1" : "0"}};
      updater_configs.push_back(std::move(value));
    }
    booster["name"] = "gbtree";
    booster["gbtree_model_param"] = {{"num_trees", std::to_string(trees.size())},
                                     {"num_parallel_tree", str("num_parallel_tree", "1")}};
    booster["gbtree_train_param"] = {{"process_type", "default"}, {"tree_method", str("tree_method", "hist")},
                                     {"updater", updater_sequence}, {"updater_seq", updater_sequence}};
    booster["dart_train_param"] = dropout_config();
    booster["specified_updater"] = params.contains("updater");
    booster["updater"] = std::move(updater_configs);
  }
  learner["metrics"] = std::move(metric);
  learner["objective"] = objective_config(*this);
  return document;
}
void Learner::load_config(Json const& document) {
  drain();
  auto const& learner = document.at("learner");
  auto const& objective = learner.at("objective");
  set_param("objective", objective.at("name").get<std::string>());
  for (auto const& [key, val] : objective.items())
    if (val.is_object()) for (auto const& [name, v] : val.items()) set_param(name, json_string(v));
  load_ranking_state(objective, false);
  for (auto const& [key, val] : learner.at("generic_param").items()) if (key != "device" && key != "rng_state") params[key] = json_string(val);
  auto const& booster = learner.at("gradient_booster");
  auto const& tree_booster = booster.value("name", "gbtree") == "dart" ? booster.at("gbtree") : booster;
  if (booster.value("name", "gbtree") == "gblinear") {
    clear_linear_parameters();
    for (auto const& [key, val] : booster.at("gblinear_train_param").items()) params[key] = json_string(val);
  }
  else {
    clear_tree_updater();
    params["process_type"] = "default";
    if (tree_booster.contains("gbtree_train_param"))
      params["tree_method"] = json_string(tree_booster["gbtree_train_param"]["tree_method"]);
  }
  if (tree_booster.contains("tree_train_param")) for (auto const& [key, val] : tree_booster["tree_train_param"].items()) params[key] = json_string(val);
  for (auto key : {"max_cached_hist_node", "debug_synchronize"}) params.erase(key);
  if (tree_booster.contains("updater")) for (auto const& updater : tree_booster["updater"])
    if (updater.contains("hist_train_param")) for (auto const& [key, val] : updater["hist_train_param"].items()) params[key] = json_string(val);
  if (tree_booster.contains("gbtree_model_param")) params["num_parallel_tree"] = json_string(tree_booster["gbtree_model_param"]["num_parallel_tree"]);
  for (auto key : {"sample_type", "normalize_type", "rate_drop", "skip_drop", "one_drop"}) params.erase(key);
  auto const& dropout = tree_booster.contains("dart_train_param") ? tree_booster : booster;
  if (dropout.contains("dart_train_param"))
    for (auto const& [key, value] : dropout["dart_train_param"].items()) params[key] = json_string(value);
  for (auto const& [key, val] : learner.at("learner_train_param").items()) if (key != "base_score" || val != "[]") params[key] = json_string(val);
  configure_rng();
  if (learner.at("generic_param").contains("rng_state")) {
    std::istringstream state(learner["generic_param"]["rng_state"].get<std::string>());
    state >> std::hex >> rng_;
    require(!state.fail(), "Invalid saved random generator state.");
  }
  metrics.clear(); ranking_metric_configs_.clear();
  ranking_metric_caches_.clear();
  for (auto const& m : learner.at("metrics")) {
    metrics.push_back(m.at("name").get<std::string>());
    if (m.contains("lambdarank_param")) ranking_metric_configs_[metrics.back()] = m["lambdarank_param"];
    for (auto const& [key, val] : m.items())
      if (val.is_object() && key != "lambdarank_param") for (auto const& [name, v] : val.items()) set_param(name, json_string(v));
  }
  reset(false);
}
std::vector<std::string> Learner::dump(std::string_view format, bool stats) {
  drain();
  configure();
  if (is_linear()) return dump_linear(format);
  require(format == "text" || format == "json" || format == "dot", "Unknown dump format.");
  std::vector<std::string> result;
  result.reserve(trees.size());
  auto feature_name = [&](Node const& n) {
    auto name = feature_names.empty() ? "f" + std::to_string(n.feature) : feature_names.at(n.feature);
    if (static_cast<std::size_t>(n.feature) < feature_types.size()) {
      bool categorical = feature_types[n.feature] == "c";
      if (categorical != static_cast<bool>(n.split_type))
        throw std::invalid_argument(name +
              (categorical ? " in feature map is categorical but the tree node is numerical."
                           : " in feature map is numerical but the tree node is categorical."));
    }
    return name;
  };
  std::map<u32, std::string> quoted_names;
  for (auto const& tree : trees) {
    if (format == "json") {
      // A tree is already ordered. Emit the same lexicographic keys,
      // indentation and scalar JSON as the object serializer without
      // allocating a map and a child array for every split.
      auto& out = result.emplace_back();
      out.reserve(tree.nodes.size() * (stats ? 256 : 192));
      auto number = [&](float value) {
        if (!std::isfinite(value)) {
          out += dump_json(value);
          return;
        }
        // The bundled JSON writer promotes to number_float_t and uses
        // Grisu2. Reuse its formatter to retain the same decimal digits,
        // signed zero and exponent notation without a writer per scalar.
        char text[64];
        auto end = nlohmann::detail::to_chars(text, text + sizeof(text), Json::number_float_t(value));
        out.append(text, end);
      };
      auto line = [&](u32 level) {
        out += '\n';
        out.append(level * 2, ' ');
      };
      auto array = [&](u32 level, u32 count, auto append) {
        out += '[';
        for (u32 i = 0; i < count; ++i) {
          if (i) out += ',';
          line(level + 1);
          append(i);
        }
        if (count) line(level);
        out += ']';
      };
      auto node = [&](auto const& visit, u32 id, u32 depth) -> void {
        auto const& n = tree.nodes.at(id);
        u32 level = 2 * depth;
        auto field = [&](std::string_view name) {
          if (out.back() != '{') out += ',';
          line(level + 1);
          out += '"';
          out += name;
          out += "\": ";
        };
        out += '{';
        if (n.left < 0) {
          if (stats) { field("cover"); number(n.cover); }
          field("leaf");
          if (tree.outputs == 1) number(n.leaf);
          else array(level + 1, tree.outputs, [&](u32 i) {
            number(tree.leaf_weights.at(std::size_t(n.right) * tree.outputs + i));
          });
          field("nodeid"); out += std::to_string(id);
        } else {
          auto name = feature_name(n);
          field("children");
          array(level + 1, 2, [&](u32 i) { visit(visit, i ? n.right : n.left, depth + 1); });
          if (stats) { field("cover"); number(n.cover); }
          field("depth"); out += std::to_string(depth);
          if (stats) { field("gain"); number(n.gain); }
          field("missing"); out += std::to_string(n.default_left ? n.left : n.right);
          field("no"); out += std::to_string(n.split_type ? n.left : n.right);
          field("nodeid"); out += std::to_string(id);
          field("split");
          if (feature_names.empty()) {
            out += '"';
            out += name;
            out += '"';
          } else {
            auto [it, inserted] = quoted_names.try_emplace(n.feature);
            if (inserted) it->second = Json(name).dump();
            out += it->second;
          }
          field("split_condition");
          if (n.split_type) array(level + 1, n.category_count, [&](u32 i) {
            out += std::to_string(tree.categories[n.category_begin + i]);
          });
          else number(n.threshold);
          field("yes"); out += std::to_string(n.split_type ? n.right : n.left);
        }
        line(level);
        out += '}';
      };
      node(node, 0, 0);
    } else {
      // Write the same nine significant digits directly into one
      // string per tree. Text and DOT share the node labels.
      bool dot = format == "dot";
      auto& out = result.emplace_back();
      out.reserve(tree.nodes.size() * (dot ? 96 : 40));
      if (dot) out += "digraph {\n    graph [ rankdir=TB ]\n";
      auto number = [&](float value) {
        char text[32];
        auto [end, error] = std::to_chars(text, text + sizeof(text), value, std::chars_format::general, 9);
        if (error != std::errc{}) throw std::runtime_error("Cannot format tree value.");
        out.append(text, end);
      };
      std::function<void(u32, u32)> node = [&](u32 id, u32 depth) {
        auto const& n = tree.nodes.at(id);
        bool leaf = n.left < 0;
        auto name = std::to_string(id);
        out.append(dot ? 4 : depth, dot ? ' ' : '\t');
        out += name;
        out += dot ? " [ label=\"" : ":";
        if (leaf) {
          out += "leaf=";
          if (tree.outputs == 1) number(n.leaf);
          else {
            out += '[';
            for (u32 target = 0; target < tree.outputs; ++target) {
              if (target) out += ", ";
              number(tree.leaf_weights.at(std::size_t(n.right) * tree.outputs + target));
            }
            out += ']';
          }
        } else {
          if (!dot) out += '[';
          out += feature_name(n);
          if (n.split_type) {
            out += ":{";
            for (u32 i = 0; i < n.category_count; ++i) {
              if (i) out += ',';
              out += std::to_string(tree.categories[n.category_begin + i]);
            }
            out += '}';
          } else { out += '<'; number(n.threshold); }
          if (!dot) {
            out += "] yes=";
            out += std::to_string(n.split_type ? n.right : n.left);
            out += ",no=";
            out += std::to_string(n.split_type ? n.left : n.right);
            out += ",missing=";
            out += std::to_string(n.default_left ? n.left : n.right);
            if (stats) { out += ",gain="; number(n.gain); }
          }
        }
        if (stats) { out += dot ? "\\ncover=" : ",cover="; number(n.cover); }
        out += dot ? "\" ]\n" : "\n";
        if (leaf) return;
        if (dot) {
          auto edge = [&](i32 child, bool yes, bool missing) {
            out += "    "; out += name; out += " -> "; out += std::to_string(child);
            out += yes ? " [ label=\"yes" : " [ label=\"no";
            out += missing ? ", missing\" ]\n" : "\" ]\n";
          };
          edge(n.left, !n.split_type, n.default_left);
          edge(n.right, n.split_type, !n.default_left);
        }
        node(n.left, depth + 1);
        node(n.right, depth + 1);
      };
      node(0, 0);
      if (dot) out += "}\n";
    }
  }
  return result;
}
// Match a model + configuration snapshot, including the RNG and
// objective state. Copy the trees directly without serializing node
// arrays or sharing the source's GPU caches and training workspace.
void Learner::copy_from(Learner& source) {
  load_model(source.model_metadata(false));
  require(source.tree_weights_.empty() || source.tree_weights_.size() == source.trees.size(),
          "Tree weights must have one entry per tree.");
  trees = source.trees;
  tree_weights_ = source.tree_weights_;
  rounds = source.rounds;
  // Preserve the exact state without formatting and parsing 624 integers.
  load_config(source.config(false));
  rng_ = source.rng_;
}

std::unique_ptr<Learner> Learner::slice(int begin, int end, int step) {
  drain();
  configure();
  require(!is_linear(), "Slice is not supported by the current booster.");
  require(trees_to_update_.empty() || trees_to_update_.size() == trees.size(),
          "Not all trees are updated. Slice the model before updating only a portion of its trees.");
  require(step > 0 && begin >= 0, "Invalid model slice.");
  if (!end) end = rounds;
  require(end <= static_cast<int>(rounds) && begin < end, "Model slice index out of range.");
  require(tree_weights_.empty() || tree_weights_.size() == trees.size(), "Tree weights must have one entry per tree.");
  auto result = std::make_unique<Learner>();
  result->load_model(model_metadata(false));
  result->params = params; result->metrics = metrics;
  result->rng_ = rng_; result->rng_seed_ = rng_seed_;
  result->ranking_metric_configs_ = ranking_metric_configs_;
  result->attributes.erase("best_iteration"); result->attributes.erase("best_score");
  // Tree order is already round-major. Renumber once, preserving
  // empty rounds and the order of output groups within each round.
  result->rounds = 1 + (end - 1 - begin) / step;
  auto first = std::lower_bound(trees.begin(), trees.end(), static_cast<u32>(begin),
                                [](Tree const& tree, u32 round) { return tree.round < round; });
  for (std::size_t t = first - trees.begin(); t < trees.size() && trees[t].round < static_cast<u32>(end); ++t) {
    auto offset = trees[t].round - static_cast<u32>(begin);
    if (offset % step) continue;
    result->trees.push_back(trees[t]);
    result->trees.back().round = offset / step;
    if (!tree_weights_.empty()) result->tree_weights_.push_back(tree_weights_[t]);
  }
  result->reset(); return result;
}
}  // namespace metalgb
