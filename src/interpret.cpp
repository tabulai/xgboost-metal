#include "metalgb/engine.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <iterator>
#include <limits>

namespace metalgb {
namespace {
constexpr double kPi = 3.141592653589793238462643383279502884;

template <std::size_t N>
struct GaussLegendreRule {
  std::array<double, N> nodes{};
  std::array<double, N> weights{};
};

template <std::size_t N>
GaussLegendreRule<N> make_gauss_legendre() {
  GaussLegendreRule<N> rule;
  auto legendre = [](std::size_t n, double x) {
    double p0 = 1.0;
    if (n == 0) return p0;
    double p1 = x;
    for (std::size_t k = 2; k <= n; ++k) {
      double pk = ((2.0 * double(k) - 1.0) * x * p1 - (double(k) - 1.0) * p0) / double(k);
      p0 = p1;
      p1 = pk;
    }
    return p1;
  };
  for (std::size_t i = 0; i < N; ++i) {
    double theta = kPi * (double(i) + 0.75) / (double(N) + 0.5);
    double x = std::cos(theta);
    for (int iter = 0; iter < 64; ++iter) {
      double pn = legendre(N, x);
      double dpn = double(N) * (x * pn - legendre(N - 1, x)) / (x * x - 1.0);
      double dx = pn / dpn;
      x -= dx;
      if (std::abs(dx) < 1e-15) break;
    }
    double pn = legendre(N, x);
    double dpn = double(N) * (x * pn - legendre(N - 1, x)) / (x * x - 1.0);
    double w = 2.0 / ((1.0 - x * x) * dpn * dpn);
    std::size_t idx = N - 1 - i;
    rule.nodes[idx] = 0.5 * (x + 1.0);
    rule.weights[idx] = 0.5 * w;
  }
  return rule;
}

template <std::size_t N>
GaussLegendreRule<N> const& gauss_legendre_rule() {
  static GaussLegendreRule<N> const rule = make_gauss_legendre<N>();
  return rule;
}

// Fill padded Stride-float vectors (Stride = 4 for N=3,4; Stride = 8 for N=5,8)
// so every GPU load is 16-byte aligned (float4 / float4[2]).
template <std::size_t N, std::size_t Stride, class Spec>
void fill_quad_vectors(Buffer& out, std::vector<Spec> const& specs, std::size_t& filled) {
  if (out && filled == specs.size()) return;
  auto const& rule = gauss_legendre_rule<N>();
  // A float4 load may read a final pair of two-point vectors. Keep its
  // padding initialized, and preserve only complete entries on growth.
  auto floats = checked_product(specs.size(), Stride);
  auto padded = (floats + 3u) / 4u * 4u;
  out.reserve(checked_product(padded, sizeof(float)), filled * Stride * sizeof(float));
  auto data = out.as<float>();
  for (std::size_t s = filled; s < specs.size(); ++s) {
    auto const& spec = specs[s];
    float* dst = data + s * Stride;
    std::fill(dst + N, dst + Stride, 0.0f);
    if (spec.kind == 0) {
      double num = spec.z_prev * (1.0 - spec.w_c);
      for (std::size_t k = 0; k < N; ++k) {
        double t = rule.nodes[k];
        double d_prev = spec.z_prev + (1.0 - spec.z_prev) * t;
        double d_c = spec.z_c + (1.0 - spec.z_c) * t;
        dst[k] = static_cast<float>(rule.weights[k] * num / (d_c * d_prev));
      }
    } else {
      for (std::size_t k = 0; k < N; ++k) {
        double t = rule.nodes[k];
        double d_prev = spec.z_prev + (1.0 - spec.z_prev) * t;
        dst[k] = static_cast<float>(1.0 / d_prev);
      }
    }
  }
  std::fill(data + floats, data + padded, 0.0f);
  filled = specs.size();
}

template <class T>
void append_buffer(Buffer& dst, std::size_t base_count, std::vector<T> const& src) {
  std::size_t total = base_count + src.size();
  dst.reserve(checked_product(total, sizeof(T)), checked_product(base_count, sizeof(T)));
  if (!src.empty()) std::memcpy(dst.as<T>() + base_count, src.data(), src.size() * sizeof(T));
}
}  // namespace

// Score each immutable tree once, in the same node order for both totals.
// Model replacement and transitions to update mode clear the prefix in reset().
std::span<Learner::FeatureScore const> Learner::feature_scores() {
  if (feature_scores_.size() != num_feature || scored_trees_ > trees.size()) {
    feature_scores_.assign(num_feature, {});
    scored_trees_ = 0;
  }
  for (; scored_trees_ < trees.size(); ++scored_trees_) {
    for (auto const& node : trees[scored_trees_].nodes) {
      if (node.left < 0) continue;
      auto& score = feature_scores_[node.feature];
      ++score.count;
      score.gain += node.gain;
      score.cover += node.cover;
    }
  }
  return feature_scores_;
}

void Learner::invalidate_shap() {
  shap_paths_ = {}; shap_leaves_ = {}; shap_categories_ = {}; node_means_ = {};
  shap_size_ = std::numeric_limits<std::size_t>::max();
  shap_mean_size_ = std::numeric_limits<std::size_t>::max();
  shap_path_count_ = 0; shap_category_count_ = 0; shap_mean_count_ = 0; shap_leaf_count_ = 0;

  shap_tree_nodes_ = {}; shap_tree_metas_ = {}; shap_cat_nodes_ = {}; shap_tree_categories_ = {};
  shap_tree_leaf_values_ = {}; shap_quad2_ = {}; shap_quad3_ = {}; shap_quad4_ = {}; shap_quad5_ = {}; shap_quad8_ = {};
  shap_xt_buf_ = {}; shap_outt_buf_ = {};
  shap_tree_size_ = std::numeric_limits<std::size_t>::max();
  shap_tree_node_count_ = 0; shap_tree_meta_count_ = 0;
  shap_cat_node_count_ = 0; shap_tree_cat_count_ = 0;
  shap_tree_leaf_val_count_ = 0; shap_quad_vec_count_ = 0;
  shap_quad2_vec_count_ = 0; shap_quad3_vec_count_ = 0; shap_quad4_vec_count_ = 0;
  shap_quad5_vec_count_ = 0; shap_quad8_vec_count_ = 0;
  shap_max_stack_depth_ = 0; shap_max_distinct_ = 0; shap_model_flags_ = 0;
  shap_tree_supported_ = true;
  shap_quad_specs_.clear();
  shap_tree_expectations_.clear();
  shap_tree_metas_host_.clear();
  shap_tree_max_stack_depths_.clear();
  shap_tree_max_quad_depths_.clear();
  shap_tree_max_distincts_.clear();
  shap_tree_flags_.clear();
  shap_tree_node_counts_.clear();
}

void Learner::upload_shap_means() {
  if (shap_mean_size_ == trees.size()) return;
  bool rebuild = shap_mean_size_ > trees.size();
  u32 first = rebuild ? 0u : static_cast<u32>(shap_mean_size_);
  std::size_t mean_base = rebuild ? 0 : shap_mean_count_;
  auto count = mean_base;
  for (std::size_t i = first; i < trees.size(); ++i) count += trees[i].nodes.size();
  node_means_.reserve(checked_product(count, sizeof(float)), mean_base * sizeof(float));
  auto means = node_means_.as<float>() + mean_base;
  for (u32 tree_id = first; tree_id < trees.size(); ++tree_id) {
    auto const& tree = trees[tree_id];
    auto fill_means = [&](auto const& visit, u32 index) -> double {
      auto const& node = tree.nodes[index];
      require(node.cover >= 0, "SHAP requires nonnegative node cover.");
      double mean = tree.outputs > 1 && node.left < 0
                        ? tree.leaf_weights.at(std::size_t(node.right) * tree.outputs)
                        : node.leaf;
      if (node.left >= 0) {
        auto left = visit(visit, node.left), right = visit(visit, node.right);
        mean = node.cover > 0
                   ? (left * tree.nodes[node.left].cover + right * tree.nodes[node.right].cover) / node.cover
                   : 0.5 * (left + right);
      }
      means[index] = static_cast<float>(mean);
      return mean;
    };
    fill_means(fill_means, 0);
    means += tree.nodes.size();
  }
  shap_mean_count_ = count;
  shap_mean_size_ = trees.size();
}

void Learner::upload_shap_tree() {
  if (shap_tree_size_ == trees.size()) return;
  bool rebuild = shap_tree_size_ > trees.size();
  u32 first = rebuild ? 0u : static_cast<u32>(shap_tree_size_);
  if (rebuild) {
    shap_tree_node_count_ = 0;
    shap_tree_meta_count_ = 0;
    shap_cat_node_count_ = 0;
    shap_tree_cat_count_ = 0;
    shap_tree_leaf_val_count_ = 0;
    shap_quad_vec_count_ = 0;
    shap_quad2_vec_count_ = 0;
    shap_quad3_vec_count_ = 0;
    shap_quad4_vec_count_ = 0;
    shap_quad5_vec_count_ = 0;
    shap_quad8_vec_count_ = 0;
    shap_max_stack_depth_ = 0;
    shap_max_distinct_ = 0;
    shap_model_flags_ = 0;
    shap_tree_supported_ = true;
    shap_quad_specs_.clear();
    shap_tree_expectations_.clear();
    shap_tree_metas_host_.clear();
    shap_tree_max_stack_depths_.clear();
    shap_tree_max_quad_depths_.clear();
    shap_tree_max_distincts_.clear();
    shap_tree_flags_.clear();
    shap_tree_node_counts_.clear();
  }
  std::size_t node_base = shap_tree_node_count_;
  std::size_t meta_base = shap_tree_meta_count_;
  std::size_t cat_node_base = shap_cat_node_count_;
  std::size_t cat_base = shap_tree_cat_count_;
  std::size_t leaf_val_base = shap_tree_leaf_val_count_;

  // A binary tree has at most floor(nodes / 2) reachable branches.
  // Emit the compact traversal straight into shared Metal storage,
  // retaining the existing prefix when training appends new trees.
  auto capacity = node_base;
  for (std::size_t i = first; i < trees.size(); ++i) capacity += trees[i].nodes.size() / 2;
  shap_tree_nodes_.reserve(checked_product(capacity, sizeof(ShapTreeNode)),
                           node_base * sizeof(ShapTreeNode));
  auto nodes = shap_tree_nodes_.as<ShapTreeNode>();
  auto next_node = node_base;
  if (!node_base) shap_quad_specs_.reserve(capacity + capacity / 2);
  std::vector<ShapTreeMeta> new_metas;
  new_metas.reserve(trees.size() - first);
  std::vector<double> root_means;
  std::vector<ShapCatNode> new_cat_nodes;
  std::vector<u32> new_cats;
  std::vector<float> new_leaf_vals;

  std::vector<u32> path_feats;
  std::vector<double> path_z;
  path_feats.reserve(64);
  path_z.reserve(64);

  for (u32 tree_id = first; tree_id < trees.size(); ++tree_id) {
    auto const& tree = trees[tree_id];
    root_means.assign(tree.outputs, 0.0);
    std::size_t tree_node_begin = next_node;
    std::size_t tree_leaf_begin = leaf_val_base + new_leaf_vals.size();
    u32 tree_flags = tree.outputs > 1 ? kShapTreeVectorLeaf : 0u;
    u32 tree_max_stack = 0;
    u32 tree_max_quad_stack = 0;
    u32 tree_max_distinct = 0;
    bool tree_ok = true;

    if (tree.outputs > 1) {
      if (tree.leaf_weights.size() / tree.outputs >= 65536u) tree_ok = false;
      new_leaf_vals.insert(new_leaf_vals.end(), tree.leaf_weights.begin(), tree.leaf_weights.end());
    }

    auto is_leaf_raw = [&](u32 idx) { return tree.nodes[idx].left < 0; };
    auto is_twig_raw = [&](u32 idx) {
      if (is_leaf_raw(idx)) return false;
      return is_leaf_raw(static_cast<u32>(tree.nodes[idx].left)) &&
             is_leaf_raw(static_cast<u32>(tree.nodes[idx].right));
    };

    auto accumulate_leaf = [&](u32 leaf_idx, double prob) {
      auto const& leaf_node = tree.nodes[leaf_idx];
      require(leaf_node.cover >= 0, "SHAP requires nonnegative node cover.");
      if (tree.outputs > 1) {
        std::size_t off = std::size_t(leaf_node.right) * tree.outputs;
        for (u32 target = 0; target < tree.outputs; ++target) {
          root_means[target] += prob * double(tree.leaf_weights.at(off + target));
        }
      } else {
        root_means[0] += prob * double(leaf_node.leaf);
      }
    };

    // Preorder makes the next internal node contiguous, even after a
    // right turn. A parent link and the side of the incoming edge replace
    // both the node stack and the traversal stage mask on the GPU.
    auto emit = [&](auto const& visit, u32 raw_idx, u32 depth, u32 distinct, double prob,
                    u32 edge) -> void {
      auto const& node = tree.nodes[raw_idx];
      require(node.cover >= 0, "SHAP requires nonnegative node cover.");
      if (node.left < 0) {
        accumulate_leaf(raw_idx, prob);
        return;
      }
      u32 left_raw = static_cast<u32>(node.left);
      u32 right_raw = static_cast<u32>(node.right);
      require(tree.nodes[left_raw].cover >= 0 && tree.nodes[right_raw].cover >= 0,
              "SHAP requires nonnegative node cover.");

      double p_left = node.cover > 0 ? double(tree.nodes[left_raw].cover) / double(node.cover) : 0.5;
      double p_right = node.cover > 0 ? double(tree.nodes[right_raw].cover) / double(node.cover) : 0.5;
      double w_left = std::max(double(static_cast<float>(p_left)), 1.0e-12);
      double w_right = std::max(double(static_cast<float>(p_right)), 1.0e-12);

      u32 feat = static_cast<u32>(node.feature);
      u32 prev_same_plus1 = 0;
      double z_prev = 1.0;
      for (u32 d = depth; d > 0; --d) {
        if (path_feats[d - 1] == feat) {
          prev_same_plus1 = d;
          z_prev = path_z[d - 1];
          break;
        }
      }
      bool has_repeat = prev_same_plus1 != 0;
      u32 next_distinct = has_repeat ? distinct : (distinct + 1u);
      tree_max_distinct = std::max(tree_max_distinct, next_distinct);
      if (has_repeat) tree_flags |= kShapTreeHasRepeat;

      bool left_leaf = is_leaf_raw(left_raw);
      bool right_leaf = is_leaf_raw(right_raw);
      bool is_twig = left_leaf && right_leaf;
      bool is_quad = !left_leaf && !right_leaf && is_twig_raw(left_raw) && is_twig_raw(right_raw);
      if (!is_twig) {
        tree_max_stack = std::max(tree_max_stack, depth + 1u);
        if (!is_quad) tree_max_quad_stack = std::max(tree_max_quad_stack, depth + 1u);
        if (depth >= 31u) tree_ok = false;
      }

      std::size_t local_idx_sz = next_node - tree_node_begin;
      if (local_idx_sz >= 65536u) tree_ok = false;
      u32 local_idx = static_cast<u32>(local_idx_sz);

      // Distance to the previous occurrence in the rolling path bits,
      // or to the sentinel if this is the first use of the feature.
      u32 flags = (depth - prev_same_plus1) & 0x3fu;
      if (node.default_left) flags |= kShapFlagDefaultLeft;
      if (left_leaf) flags |= kShapFlagLeftLeaf;
      if (right_leaf) flags |= kShapFlagRightLeaf;
      if (has_repeat) flags |= kShapFlagRepeat;
      if (is_quad) flags |= kShapFlagQuad;

      float thr_field = node.threshold;
      if (node.split_type) {
        flags |= kShapFlagCategorical;
        tree_flags |= kShapTreeHasCat;
        auto begin = tree.categories.begin() + node.category_begin;
        auto end = begin + node.category_count;
        bool fits_mask = true;
        u64 mask = 0;
        for (auto it = begin; it != end; ++it) {
          if (*it >= 64u) { fits_mask = false; break; }
          mask |= (u64(1) << *it);
        }
        u32 cat_node_idx = static_cast<u32>(cat_node_base + new_cat_nodes.size());
        if (fits_mask) {
          flags |= kShapFlagCatMask;
          new_cat_nodes.push_back({static_cast<u32>(mask), static_cast<u32>(mask >> 32)});
        } else {
          u32 c_beg = static_cast<u32>(cat_base + new_cats.size());
          new_cats.insert(new_cats.end(), begin, end);
          new_cat_nodes.push_back({c_beg, node.category_count});
        }
        thr_field = std::bit_cast<float>(cat_node_idx);
      } else {
        u32 thr_mag = std::bit_cast<u32>(node.threshold) & 0x7fffffffu;
        if (thr_mag < 0x00800000u) {
          flags |= kShapFlagSubnormalCmp;
          tree_flags |= kShapTreeHasSubnormal;
        }
      }

      u32 table_idx = static_cast<u32>(shap_quad_specs_.size());
      if (!left_leaf) shap_quad_specs_.push_back({z_prev, z_prev * w_left, w_left, 0u});
      if (!right_leaf) shap_quad_specs_.push_back({z_prev, z_prev * w_right, w_right, 0u});
      if (has_repeat) shap_quad_specs_.push_back({z_prev, 0.0, 0.0, 1u});

      ShapTreeNode out{};
      out.feature = feat;
      out.threshold = thr_field;
      out.flags_parent = flags | edge;
      out.table_idx = table_idx;
      out.d = static_cast<float>(z_prev);
      if (tree.outputs == 1) {
        if (is_twig) {
          double vL = tree.nodes[left_raw].leaf;
          double vR = tree.nodes[right_raw].leaf;
          out.a = static_cast<float>(vL * w_left + vR * w_right);
          out.b = static_cast<float>(vL * (1.0 - w_left) - vR * w_right);
          out.c = static_cast<float>(vR * (1.0 - w_right) - vL * w_left);
        } else {
          out.a = static_cast<float>(w_left);
          out.b = static_cast<float>(w_right);
          out.c = left_leaf ? tree.nodes[left_raw].leaf
                            : (right_leaf ? tree.nodes[right_raw].leaf : 0.0f);
        }
      } else {
        out.a = static_cast<float>(w_left);
        out.b = static_cast<float>(w_right);
        u32 l_idx = left_leaf ? static_cast<u32>(tree.nodes[left_raw].right) : 0u;
        u32 r_idx = right_leaf ? static_cast<u32>(tree.nodes[right_raw].right) : 0u;
        out.c = std::bit_cast<float>((l_idx & 0xffffu) | ((r_idx & 0xffffu) << 16));
      }

      nodes[next_node++] = out;

      if (path_feats.size() <= depth) {
        path_feats.resize(depth + 1);
        path_z.resize(depth + 1);
      }
      path_feats[depth] = feat;

      if (left_leaf) {
        accumulate_leaf(left_raw, prob * p_left);
      } else {
        path_z[depth] = z_prev * w_left;
        visit(visit, left_raw, depth + 1u, next_distinct, prob * p_left, local_idx << 16);
      }
      if (right_leaf) {
        accumulate_leaf(right_raw, prob * p_right);
      } else {
        path_z[depth] = z_prev * w_right;
        visit(visit, right_raw, depth + 1u, next_distinct, prob * p_right,
              (local_idx << 16) | kShapFlagRightChild);
      }
    };

    emit(emit, 0u, 0u, 0u, 1.0, 0u);

    u32 node_count = static_cast<u32>(next_node - tree_node_begin);
    if (!tree_ok) shap_tree_supported_ = false;
    shap_max_stack_depth_ = std::max(shap_max_stack_depth_, tree_max_stack);
    shap_max_distinct_ = std::max(shap_max_distinct_, tree_max_distinct);
    shap_model_flags_ |= tree_flags;
    shap_tree_max_stack_depths_.push_back(tree_max_stack);
    shap_tree_max_quad_depths_.push_back(tree_max_quad_stack);
    shap_tree_max_distincts_.push_back(tree_max_distinct);
    shap_tree_flags_.push_back(tree_flags);
    shap_tree_node_counts_.push_back(node_count);

    if (tree.outputs > 1) {
      for (u32 target = 0; target < tree.outputs; ++target) {
        shap_tree_expectations_.push_back({target, tree.round, tree_id, root_means[target]});
      }
    } else {
      shap_tree_expectations_.push_back({tree.group, tree.round, tree_id, root_means[0]});
    }

    if (node_count > 0) {
      ShapTreeMeta m{static_cast<u32>(tree_node_begin), node_count,
                     tree.outputs > 1 ? 0u : tree.group, tree.round, tree_id,
                     static_cast<u32>(tree_leaf_begin), tree.outputs,
                     (tree_flags & 0xffffu) | (tree_max_stack << 16)};
      new_metas.push_back(m);
      shap_tree_metas_host_.push_back(m);
    }
  }

  append_buffer(shap_tree_metas_, meta_base, new_metas);
  append_buffer(shap_cat_nodes_, cat_node_base, new_cat_nodes);
  append_buffer(shap_tree_categories_, cat_base, new_cats);
  append_buffer(shap_tree_leaf_values_, leaf_val_base, new_leaf_vals);

  shap_tree_node_count_ = next_node;
  shap_tree_meta_count_ = meta_base + new_metas.size();
  shap_cat_node_count_ = cat_node_base + new_cat_nodes.size();
  shap_tree_cat_count_ = cat_base + new_cats.size();
  shap_tree_leaf_val_count_ = leaf_val_base + new_leaf_vals.size();
  shap_quad_vec_count_ = shap_quad_specs_.size();
  shap_tree_size_ = trees.size();
}

void Learner::ensure_shap_quad2() {
  fill_quad_vectors<2, 2>(shap_quad2_, shap_quad_specs_, shap_quad2_vec_count_);
}

void Learner::ensure_shap_quad3() {
  fill_quad_vectors<3, 4>(shap_quad3_, shap_quad_specs_, shap_quad3_vec_count_);
}

void Learner::ensure_shap_quad4() {
  fill_quad_vectors<4, 4>(shap_quad4_, shap_quad_specs_, shap_quad4_vec_count_);
}

void Learner::ensure_shap_quad5() {
  fill_quad_vectors<5, 8>(shap_quad5_, shap_quad_specs_, shap_quad5_vec_count_);
}

void Learner::ensure_shap_quad8() {
  fill_quad_vectors<8, 8>(shap_quad8_, shap_quad_specs_, shap_quad8_vec_count_);
}

void Learner::upload_shap() {
  if (shap_size_ == trees.size()) return;
  bool rebuild = shap_size_ > trees.size();
  u32 first = rebuild ? 0u : static_cast<u32>(shap_size_);
  std::size_t path_base = rebuild ? 0 : shap_path_count_;
  std::size_t leaf_base = rebuild ? 0 : static_cast<std::size_t>(shap_leaf_count_);
  std::size_t cat_base = rebuild ? 0 : shap_category_count_;
  std::vector<ShapPath> paths;
  std::vector<ShapLeaf> leaves;
  std::vector<u32> categories;
  struct Term { ShapPath path; std::vector<u32> categories; };
  for (u32 tree_id = first; tree_id < trees.size(); ++tree_id) {
    auto const& tree = trees[tree_id];
    std::function<void(u32, std::vector<Term>, double)> visit =
        [&](u32 index, std::vector<Term> path, double probability) {
      auto const& node = tree.nodes[index];
      require(node.cover >= 0, "SHAP requires nonnegative node cover.");
      if (node.left < 0) {
        for (u32 target = 0; target < tree.outputs; ++target) {
          float value = tree.outputs > 1 ? tree.leaf_weights.at(std::size_t(node.right) * tree.outputs + target) : node.leaf;
          leaves.push_back({static_cast<u32>(path_base + paths.size()), static_cast<u32>(path.size()),
                            tree.outputs > 1 ? target : tree.group, tree.round, value,
                            static_cast<float>(value * probability), tree_id, 0});
        }
        for (auto& term : path) {
          term.path.category_begin = static_cast<u32>(cat_base + categories.size());
          term.path.category_count = static_cast<u32>(term.categories.size());
          paths.push_back(term.path);
          categories.insert(categories.end(), term.categories.begin(), term.categories.end());
        }
        return;
      }
      for (bool left : {true, false}) {
        auto child = left ? node.left : node.right;
        require(tree.nodes[child].cover >= 0, "SHAP requires nonnegative node cover.");
        auto child_path = path;
        auto it = std::find_if(child_path.begin(), child_path.end(),
                               [&](Term const& term) { return term.path.feature == static_cast<u32>(node.feature); });
        if (it == child_path.end()) {
          child_path.push_back({{static_cast<u32>(node.feature), 1, 1,
                                -std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::infinity(), 0, 0, node.split_type ? 2u : 0u}, {}});
          it = child_path.end() - 1;
        }
        float weight = node.cover > 0 ? tree.nodes[child].cover / node.cover : 0.5f;
        it->path.zero *= std::max(weight, 1.0e-12f);
        it->path.missing &= static_cast<u32>(left == static_cast<bool>(node.default_left));
        if (node.split_type) {
          auto begin = tree.categories.begin() + node.category_begin, end = begin + node.category_count;
          auto const& current = it->categories;
          std::vector<u32> merged;
          if (it->path.category_mode == 1) {
            if (left) std::set_difference(current.begin(), current.end(), begin, end, std::back_inserter(merged));
            else std::set_intersection(current.begin(), current.end(), begin, end, std::back_inserter(merged));
          } else if (left) std::set_union(current.begin(), current.end(), begin, end, std::back_inserter(merged));
          else {
            std::set_difference(begin, end, current.begin(), current.end(), std::back_inserter(merged));
            it->path.category_mode = 1;
          }
          it->categories = std::move(merged);
        } else if (left) it->path.upper = std::min(it->path.upper, node.threshold);
        else it->path.lower = std::max(it->path.lower, node.threshold);
        visit(child, std::move(child_path), probability * weight);
      }
    };
    visit(0, {}, 1);
  }
  append_buffer(shap_paths_, path_base, paths);
  append_buffer(shap_leaves_, leaf_base, leaves);
  append_buffer(shap_categories_, cat_base, categories);
  shap_path_count_ = path_base + paths.size();
  shap_category_count_ = cat_base + categories.size();
  shap_leaf_count_ = static_cast<u32>(leaf_base + leaves.size());
  shap_size_ = trees.size();
}
}  // namespace metalgb
