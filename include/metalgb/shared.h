#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
using u32 = uint;
using i32 = int;
using u64 = ulong;
using i64 = long;
#else
#include <cstdint>
namespace metalgb {
using u32 = std::uint32_t;
using i32 = std::int32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;
#endif

enum : u32 { kSquaredLog1p = 20 };

struct Pair { float g, h; };
struct IntPair { i64 g, h; };
struct LinearParams {
  u32 rows, cols, groups, group;
  u32 feature, all_features, tiles, has_weight;
  float learning_rate, reg_alpha, reg_lambda, tolerance;
};
struct LinearUpdate { float value; u32 feature; };
enum : u32 { kLinearRowsPerTile = 4096, kLinearRealBytes = 16 };
struct Node {
  i32 left{-1}, right{-1}, feature{-1}, parent{-1};
  float threshold{0}, leaf{0}, cover{0}, gain{0};
  u32 default_left{0}, split_type{0}, category_begin{0}, category_count{0};
};
struct TreeMeta { u32 begin, count, group, round; u64 leaf_begin{0}; u32 outputs{1}, padding{0}; };
struct ShapPath {
  u32 feature, missing; float zero, lower, upper;
  u32 category_begin{0}, category_count{0}, category_mode{0};
};
struct ShapLeaf { u32 begin, count, group, round; float value, expectation; u32 tree, padding; };
enum : u32 {
  kShapFlagRightChild   = 1u << 6,
  kShapFlagDefaultLeft  = 1u << 8,
  kShapFlagCategorical  = 1u << 9,
  kShapFlagCatMask      = 1u << 10,
  kShapFlagSubnormalCmp = 1u << 11,
  kShapFlagLeftLeaf     = 1u << 12,
  kShapFlagRightLeaf    = 1u << 13,
  kShapFlagRepeat       = 1u << 14,
  kShapFlagQuad         = 1u << 15,
  kShapFlagTwigMask     = kShapFlagLeftLeaf | kShapFlagRightLeaf
};
enum : u32 {
  kShapTreeHasCat       = 1u << 0,
  kShapTreeHasRepeat    = 1u << 1,
  kShapTreeHasSubnormal = 1u << 2,
  kShapTreeVectorLeaf   = 1u << 3
};
struct ShapTreeNode {
  u32 feature;
  float threshold;
  // Bits 0..5 select the last test of this feature in the rolling path
  // (or its sentinel). Bits 6..15 are flags, 16..31 hold the parent index.
  u32 flags_parent;
  u32 table_idx;
  float a, b, c, d;
};
struct ShapTreeMeta {
  u32 node_begin, node_count, group, round;
  u32 tree_id, leaf_begin, outputs, flags_depth;
};
struct ShapCatNode { u32 lo, hi; };
struct ShapTreeParams {
  u32 rows, cols, groups, trees;
  u32 begin, end, has_margin, has_tree_weights;
  u32 stride, flags, active_cols, padding;
};
struct MatrixParams { u32 rows, cols, stride, bins, numeric_bins; };
struct CategoryRecodeParams { u32 rows, cols, normalize; float missing; };
struct QuantileValueParams { u32 rows, cols, bins, representative, numeric_only; };
struct PackBinsParams { u32 rows, cols, bins, chunk, mask; };
struct NormalizeParams { u32 rows, cols; float missing; u32 block_stride; };
struct SortParams { u32 rows, cols, stride, width; };
struct DistinctCutParams { u32 rows, cols, bins, weighted; };
struct SketchStats { u32 nonmissing, elements, runs, summary; };
struct SketchInputParams { u32 rows, cols, stride, unit_weights; };
struct SketchInputBlock {
  u32 elements, nonmissing, runs, offset;
  float first, last;
  u32 run_offset, continued;
};
struct CscSortTile { u32 begin, len, scratch, offset; };
enum : u32 { kSketchMergeItems = 4, kDirectCutSlots = 512 };
struct SketchBatch { u64 input, offset; u32 size, stride, limit, reserved; };
struct SketchFeature {
  u64 level_offset, work_offset;
  u32 limit, budget, batch_begin, batches, levels, reserved;
};
struct SketchParams { u32 tasks, width, features, reserved; };
struct SketchCutParams { MatrixParams matrix; u32 tiles, capacity, padding; };
enum : u32 {
  kGradientRoundedPlane = 2,
  kGradientRoundedPairPlane = 4,
  kGradientFusedScales = 8,
  kGradientSkipLong2 = 16,
  kGradientFp32Scales = 32
};
struct GradientParams {
  u32 rows, groups, label_cols, objective;
  u32 has_weight, seed, iteration, flags;
  float scale_pos_weight, subsample, parameter, padding;
};
struct SamplingParams {
  u32 rows, groups, group, sample_rows;
  u32 seed, method, stride, padding;
  float subsample, padding1, padding2, padding3;
};
enum : u32 { kObjectiveMassWords = 10, kObjectiveRowsPerTile = 4096 };
enum : u32 { kGradientPartialWords = 2 * kObjectiveMassWords, kGradientRowsPerTile = 512 };
enum : u32 { kProductMassWords = 20, kVarianceMassWords = 28 };
struct InitialMean { float value; u32 valid; };
struct SurvivalParams {
  u32 rows, distribution, mode, seed;
  float scale, subsample;
  u32 iteration, reserved;
};
enum : u32 { kSurvivalSumBytes = 32 };
struct CoxScanParams { u32 rows, blocks, segmented, reserved; };
enum : u32 { kCoxScanRows = 256, kCoxEstimateBytes = 48, kCoxTransformBytes = 48 };
struct RankingParams {
  u32 rows, queries, objective, num_pairs;
  u32 mean, normalization, score_normalization, exp_gain;
  u32 unbiased, positions, seed, iteration;
  u32 mode, width, tiles, max_size;
  float subsample, regularizer_high, regularizer_low;
  u32 minus;
  i32 regularizer_exponent;
  u32 padding0, padding1, padding2;
};
struct RankingTile { u64 begin; u32 size, query; };
struct RankingStats { float norm; i32 grad_shift, hess_shift, cost_shift; };
enum : u32 { kRankingPartialBytes = 48, kRankingRealBytes = 16 };
struct QuantileParams { u32 rows, label_cols, outputs, alphas, pass, padding; };
struct QuantileState { u32 prefix, valid; u32 rank[kObjectiveMassWords]; };
enum : u32 { kCsrRootChunk = 256 };
struct HistTask { u32 begin, end, node, feature; };
struct HistSubtract { u32 parent, built, other, padding; };
struct HistParams { u32 rows, cols, bins, groups, group, tasks, padding0, padding1; };
struct HistogramPlanParams { u32 nodes, cols, features, rows_per_tile, subtract, padding; };
// GPU-tree histogram dataflow flags. HistParams.tasks is otherwise unused by
// histogram kernels: its low bits select row-tile records and their decode
// order, and its high half holds the packed-bin words per row chunk.
// HistogramPlanParams.padding selects tile records and single-owner tags.
// A tagged HistTask.node is the only task building that histogram slice.
enum : u32 {
  kHistogramTileRecords = 1, kHistogramTileMajor = 2, kHistogramCertI32 = 4,
  kHistogramRootDepth = 8, kHistogramDirectRoot = 16, kHistogramImplicitTotal = 32,
  kHistogramGradientCodes = 64, kHistogramOrderedCodes = 128,
  kHistogramPairSlots = 256, kHistogramI32Hi = 512, kHistogramOrderedGrad = 1024,
  kHistogramPackedShift = 16,
  kHistogramPlanTiles = 1, kHistogramPlanSingleOwner = 2, kHistogramPlanNoFill = 4,
  kHistogramSingleOwnerTag = 0x80000000u,
  kHistogramFirstTileTag = 0x40000000u,
  kHistogramNodeMask = 0x3fffffffu
};
struct GradCert {
  u32 max_g_lo, max_g_hi, or_g_lo, or_g_hi;
  u32 max_h_lo, max_h_hi, or_h_lo, or_h_hi;
  // 0 if H == |G|, 1 if every mismatch satisfies |G| < H <= 511,
  // and 3 for unrestricted pairs.
  u32 abs_mismatch, unit_mismatch, has_rounded_plane, pad1;
  u32 root_g_lo, root_g_hi, root_h_lo, root_h_hi;
};
struct SplitParams {
  u32 nodes, cols, bins, group;
  float reg_lambda, reg_alpha, min_child_weight, max_delta_step;
  u32 max_cat_to_onehot, max_cat_threshold, sort_stride, has_categorical;
  u32 use_parent_sums{0}, padding0{0}, padding1{0}, padding2{0};
};
// Certified split screening: cut_offset selects this level's node-cutoff
// cells, node_cut enables them, statistics enables candidate counters and
// inherit bit 0 takes statistics from the parent's selected split, bit 1
// transposes the dispatch, bit 2 derives CSR missing sums during screening,
// bit 3 uses pair slots, bit 4 tags Split::reserved with sorted bin_cut,
// bit 5 writes 4-byte gains into cand_gains (buffer 10).
enum : u32 {
  kScreenCsrMissing = 4, kScreenPairSlots = 8,
  kScreenBinCut = 16, kScreenCompactGains = 32,
  kScreenTerminalSub = 64, kScreenCatConcurrent = 128
};
enum : u32 {
  kFusedPlanW8 = 0x80000000u,
  kFusedPlanDirectEval = 0x40000000u,
  kFusedPlanDynU64 = 0x20000000u,
  kFusedPlanMaxRowsMask = 0x1fffffffu
};
struct ScreenParams { u32 cut_offset{0}, node_cut{0}, statistics{0}, inherit{0}; };
struct ScreenInterval { float lo, hi; };
struct FusedHistTask {
  u32 begin, end, parent, built;
  ScreenInterval gain[2];  // Parent gain for the built and derived split searches.
};
struct FusedHistEvalParams { HistParams hp; ScreenParams scr; u32 surv_cap, scored_cap, fused_max_rows, pad1; };
struct ScreenSurvivor { u32 node, feature, bin; float hi; IntPair left; };
struct ScreenExactPair { u32 node, feature; };
// Split::reserved (word 2) optionally carries a normal-float-tagged bin cut
// index to avoid cuts searches in control/partition/predict_bins:
//   0x00000000u                 -> unpopulated (search cuts)
//   kSplitBinCutTag | bin_cut   -> sorted cut index bin_cut in [0, 65534]
//   kSplitBinCutNone            -> certified non-bin-cut (e.g. minima / last bin)
enum : u32 {
  kSplitBinCutTag = 0x3f800000u,
  kSplitBinCutMask = 0xffff0000u,
  kSplitBinCutNone = 0x3f810000u
};
struct Split {
  // Applied cover is filled only for the winning feature. Keep the word
  // offsets used by tree_emit_nodes, including the reserved third word.
  float gain, threshold, reserved, left_h, applied_parent_hessian, right_h;
  i32 feature;
  u32 default_left;
  float left_weight, right_weight, total_g, total_h;
  u32 split_type{0}, category_begin{0}, category_count{0};
  float parent_weight{0};
  IntPair left_sum{}, right_sum{};
};
struct ScalarTileParams { SplitParams split; u32 bin_tile, bin_tiles, padding0, padding1; };
struct ScalarTileChoice { Split split; u32 order, padding0, padding1, padding2; };
struct ProjectionParams { u32 rows, targets, components; };
struct VectorSplitParams { SplitParams split; u32 targets, has_monotone, bin_tile, bin_tiles; };
struct VectorSplitChoice { float gain; u32 bin, reverse, valid; };
struct VectorWeight { float parent, left, right, hessian; IntPair left_sum{}, right_sum{}; };
struct VectorLeafParams { SplitParams split; u32 rows, targets; float eta; u32 padding; };
struct PartitionParams { u32 rows, cols, nodes, padding; };
enum : u32 {
  kPartitionIdentityRows = 2,
  kPartitionImplicitTiles = 4,
  kPartitionCsrIndex = 8,
  kPartitionOrderedGradIn = 16,
  kPartitionPackedBins = 32,
  kPartitionPackedMask = 64,
  kPartitionTile512 = 128,
  kPartitionPackedDepth2Plus = 256
};
struct PartitionTask { u32 begin, end, node, segment; };
struct PartitionSegment { u32 begin, end, task_begin, task_end, left, right; };
// In the fused partition planner the left cursor also counts reservations.
// At most 4095 tiles of 256 rows fit in its two fields without a carry.
enum : u32 { kPartitionTileStep = 1u << 20, kPartitionPlanRows = kPartitionTileStep - 256u };
// GPU depthwise control records tree history without materializing model
// floating-point values. The host replays the existing ApplyTreeSplit path
// after the single tree completion wait.
struct TreeDriverState { u32 node_count, frontier_count, depth, error; };
struct TreeDriverParams {
  SplitParams split;
  HistogramPlanParams histogram;
  PartitionParams partition;
  u32 max_depth, node_capacity, parallel_splits, histogram_entries;
  float min_gain;
  u32 control_flags, padding1, padding2;
};
struct QuantizeTreeInitParams {
  GradientParams grad;
  TreeDriverParams tree;
};
struct TreeDriverDispatch { u32 x, y, z; };
// Contiguous 16-byte-aligned control/indirect argument block so tree driver
// kernels bind one buffer and write all parameters/dispatch args in parallel.
struct TreeDriverControlBlock {
  SplitParams split;
  HistogramPlanParams histogram;
  u32 pad_hist0, pad_hist1;
  PartitionParams partition;
  u32 parent_count, pad_pc0, pad_pc1, pad_pc2;
  u64 zero_bytes, pad_zb;
  TreeDriverDispatch plan_histogram_args; u32 pad_d0;
  TreeDriverDispatch histogram_args;      u32 pad_d1;
  TreeDriverDispatch plan_partition_args; u32 pad_d2;
  TreeDriverDispatch partition_args;      u32 pad_d3;
  TreeDriverDispatch partition_scan_args; u32 pad_d4;
  TreeDriverDispatch evaluate_args;       u32 pad_d5;
  TreeDriverDispatch select_args;         u32 pad_d6;
  TreeDriverDispatch subtract_args;       u32 pad_d7;
  TreeDriverDispatch zero_args;           u32 pad_d8;
  TreeDriverDispatch cat_evaluate_args;   u32 pad_d9;
  // Phase-4 GPU-dynamic 8B packed ulong dispatch state (appended cleanly).
  u32 level_u64, parent_u64, u64_count_bits, pad_u64;
  TreeDriverDispatch hist_16b_grid;           u32 pad_u0;
  TreeDriverDispatch hist_u64_grid;           u32 pad_u1;
  TreeDriverDispatch fill_16b_grid;           u32 pad_u2;
  TreeDriverDispatch fill_u64_grid;           u32 pad_u3;
  TreeDriverDispatch split_16b_grid;          u32 pad_u4;
  TreeDriverDispatch split_u64_grid;          u32 pad_u5;
  TreeDriverDispatch split_u64_from_u16_grid; u32 pad_u6;
};
enum : u32 { kTreeDriverEvaluated = 1, kTreeDriverExpanded = 2 };
enum : u32 { kTreeDriverCapacityError = 1, kTreeDriverNodeError = 2 };
// control_flags select the grid shape that prepare writes for parallel
// control kernels: one SIMD group per selected node, one threadgroup per
// partition parent. kTreeDriverDenseRoot marks a root whose applied
// statistics come from select_dense_root_split, not deferred selection.
// Parallel expansion handles at most kTreeDriverSlots.
enum : u32 {
  kTreeDriverParallelSelect = 1, kTreeDriverParallelPlan = 2, kTreeDriverDenseRoot = 4,
  kTreeDriverSampledRows = 8, kTreeDriverMonotone = 16, kTreeDriverFillBuiltList = 32,
  kTreeDriverFusedEval = 64, kTreeDriverPlanPartitions = 128, kTreeDriverPreselected = 256,
  kTreeDriverHasBinCut = 512, kTreeDriverCompactGains = 1024, kTreeDriverCategorical = 2048,
  kTreeDriverClearNodeCut = 4096, kTreeDriverClearFusedState = 8192, kTreeDriverInitRows = 16384,
  kTreeDriverDynamicU64 = 32768, kTreeDriverCatSeparate = 65536,
  kTreeDriverPlanPartitionTasks = 131072
};
enum : u32 { kTreeDriverSlots = 2048, kTreeSelectSlots = 32 };
struct TreeSampleParams {
  u32 cols, tree_features, level_features, node_features;
  u32 bylevel, bynode, draws, depth;
};
// Node-table emission for asynchronous GPU-driven rounds.
struct TreeEmitParams { float eta; u32 group, round, node_capacity; };
enum : u32 {
  kTreeEmitAppliedStats = 1,
  kTreeEmitDenseRoot = 2,
  kTreeEmitBinNodes = 4,
  kTreeEmitCategorical = 8,
  kTreeEmitBatchOffset = 16
};
struct TreeEmitAppliedParams {
  TreeEmitParams emit;
  u32 scale_group, flags, hist_bins, pad;
};
struct TreeDriverEmitParams {
  TreeDriverParams driver;
  TreeEmitAppliedParams emit;
};
enum : u32 {
  kScoreSelectPreScored  = 1,
  kScoreSelectHist8B     = 2,
  kScoreSelectDenseRoot  = 4,
  kScoreSelectFusedScore = 8,
  kScoreSelectDeferred   = 16,
  kScoreSelectEmitNodes  = 32,
  kScoreSelectNoFallback = 64
};
struct ScoreSelectApplyParams {
  TreeDriverParams driver;
  FusedHistEvalParams fused;
  TreeEmitAppliedParams emit;
  u32 score_flags, hist8_count_mask, hist8_count_shift, hist8_unit_hi;
};
// Compact 8-byte prediction node for coalesced bin-based margin updates
// (2048 nodes = 16 KiB TG SRAM, eliminating the 512-node cliff at depth 10).
// Encoding of `meta`:
//   bit 31 == 0: internal bin-cut node; bit 30 = default_left,
//                bits 29..16 = left (right = left + 1), bits 15..0 = bin_cut,
//                `data` = feature index.
//   bits 31..30 == 2 (0x80000000): internal float-fallback node;
//                bit 29 = default_left, bits 28..15 = left, bits 14..0 = feature,
//                `data` = as_type<u32>(threshold).
//   meta == 0xc0000000: leaf node; `data` = as_type<u32>(leaf).
//   meta == 0xe0000000: fallback sentinel (use full Node traversal).
struct PredictBinNode { u32 meta, data; };
struct TreeEmitSweepParams { u32 begin, count; float eta; u32 padding; };
struct RefreshParams {
  u32 rows, cols, groups, group;
  u32 count, nodes, begin, depth;
  float learning_rate, reg_alpha, reg_lambda, max_delta_step;
  float min_split_loss;
  u32 max_depth, refresh_leaf, column_major, tiles{0};
};
enum : u32 { kRefreshRowsPerTile = 4096 };
enum : u32 { kPredictCsrEntries = 4096 };
struct PredictParams {
  u32 rows, cols, groups, trees;
  u32 begin, end, objective, type;
  u32 has_margin, margin_groups, has_tree_weights, bin_partition;
  u32 tree_begin{0};
};
struct DropoutPrediction {
  PredictParams p;
  u32 cached, capacity, sparse;
};
struct PredictBinsParams {
  PredictParams p;
  u32 hist_bins, use_bin_nodes, tree_node_cap;
};
struct PredictGradParams {
  PredictParams pred;
  GradientParams grad;
  u32 hist_bins, use_bin_nodes, tree_node_cap, pad;
};
struct MetricParams {
  u32 rows, groups, label_cols, type;
  u32 stride, multiclass, padding0, padding1;
  float parameter, padding2, padding3, padding4;
};
struct MetricRatio { float high, low; i32 exponent; u32 valid; };
enum : u32 { kRadixTileRows = 2048, kAucTileRows = 2048 };
struct RadixParams { u32 rows, groups, tiles, shift; };
struct AucTileSummary {
  u64 total_tp, total_fp;
  u64 prefix_tp, prefix_fp;
  u64 suffix_tp, suffix_fp;
  u32 first_key, last_key, single_run, valid_rows;
};
struct AucTilePrefix {
  u64 excl_tp, excl_fp;
  u64 carry_tp, carry_fp;
};
struct SliceParams { u32 slice_rows, parent_rows, cols, bins; };
enum : u32 { kSparseParallelRows = 2, kSparseTranspose = 4, kSparseCoordinate = 8 };
struct SparseParams {
  u32 rows, cols, nnz, bins;
  float missing;
  u32 flags, subtract, targets;
};
struct SketchCscParams {
  u32 rows, cols, nnz, total_tiles;
  u32 unit_weights, padding0, padding1, padding2;
};
enum : u32 {
  kIngestF32 = 1, kIngestF64 = 2, kIngestF16 = 3, kIngestBF16 = 4,
  kIngestI8 = 5, kIngestI16 = 6, kIngestI32 = 7, kIngestI64 = 8,
  kIngestU8 = 9, kIngestU16 = 10, kIngestU32 = 11, kIngestU64 = 12,
  kIngestBool = 13, kIngestBoolBits = 14
};
enum : u32 {
  kIngestMaskNone = 0, kIngestMaskValidBits = 1, kIngestMaskValidBytes = 2, kIngestMaskInvalidBytes = 3
};
struct IngestParams {
  u32 rows, cols, dtype_code, mask_mode;
  i64 stride_r, stride_c;
  i64 data_offset, mask_bit_offset;
  float missing;
  u32 block_stride, dst_col_offset, dst_cols;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(Node) == 48);
static_assert(sizeof(TreeMeta) == 32);
static_assert(sizeof(PredictParams) == 52);
static_assert(sizeof(IntPair) == 16);
static_assert(sizeof(SplitParams) == 64);
static_assert(sizeof(Split) == 96);
static_assert(sizeof(ScreenParams) == 16);
static_assert(sizeof(FusedHistTask) == 32);
static_assert(sizeof(FusedHistEvalParams) == 64);
static_assert(sizeof(ScreenSurvivor) == 32);
static_assert(sizeof(ScreenExactPair) == 8);
static_assert(sizeof(ScalarTileParams) == 80);
static_assert(sizeof(ScalarTileChoice) == 112);
static_assert(sizeof(VectorSplitParams) == 80);
static_assert(sizeof(VectorSplitChoice) == 16);
static_assert(sizeof(VectorWeight) == 48);
static_assert(sizeof(VectorLeafParams) == 80);
static_assert(sizeof(ShapPath) == 32);
static_assert(sizeof(ShapLeaf) == 32);
static_assert(sizeof(ShapTreeNode) == 32);
static_assert(sizeof(ShapTreeMeta) == 32);
static_assert(sizeof(ShapCatNode) == 8);
static_assert(sizeof(ShapTreeParams) == 48);
static_assert(sizeof(QuantileState) == 48);
static_assert(sizeof(QuantileValueParams) == 20);
static_assert(sizeof(SketchCutParams) == 32);
static_assert(sizeof(MetricRatio) == 16);
static_assert(sizeof(RadixParams) == 16);
static_assert(sizeof(AucTileSummary) == 64);
static_assert(sizeof(AucTilePrefix) == 32);
static_assert(sizeof(SliceParams) == 16);
static_assert(sizeof(SparseParams) == 32);
static_assert(sizeof(SketchCscParams) == 32);
static_assert(sizeof(InitialMean) == 8);
static_assert(sizeof(SurvivalParams) == 32);
static_assert(sizeof(CoxScanParams) == 16);
static_assert(sizeof(RankingParams) == 96);
static_assert(sizeof(RankingTile) == 16);
static_assert(sizeof(RankingStats) == 16);
static_assert(sizeof(RefreshParams) == 68);
static_assert(sizeof(SamplingParams) == 48);
static_assert(sizeof(TreeDriverState) == 16);
static_assert(sizeof(TreeDriverParams) == 136);
static_assert(sizeof(QuantizeTreeInitParams) == 184);
static_assert(sizeof(TreeDriverDispatch) == 12);
static_assert(sizeof(TreeDriverControlBlock) == 432);
static_assert(sizeof(TreeEmitParams) == 16);
static_assert(sizeof(TreeEmitAppliedParams) == 32);
static_assert(sizeof(TreeDriverEmitParams) == 168);
static_assert(sizeof(ScoreSelectApplyParams) == 248);
static_assert(sizeof(PredictBinNode) == 8);
static_assert(sizeof(PredictBinsParams) == 64);
static_assert(sizeof(PredictGradParams) == 116);
static_assert(sizeof(TreeEmitSweepParams) == 16);
static_assert(sizeof(GradCert) == 64);
static_assert(sizeof(TreeSampleParams) == 32);
static_assert(sizeof(IngestParams) == 64);
}  // namespace metalgb
#endif
