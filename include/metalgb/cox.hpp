#pragma once
#include "metalgb/runtime.hpp"
#include "metalgb/shared.h"

namespace metalgb {
// A copy of the cursor starts a new scan at the same scratch slot. Each
// scan finishes consuming the previous result before any slot is rewritten.
struct CoxScratch {
  std::vector<Buffer>* slots{};
  std::size_t next{};

  Buffer take(std::size_t bytes) {
    if (!slots) return Buffer(bytes);
    if (next == slots->size()) slots->emplace_back();
    auto& slot = (*slots)[next++];
    if (!slot || slot.size() < bytes) slot = Buffer(bytes);
    return slot.prefix(bytes);
  }
};

inline Buffer cox_scan_estimates(Command& command, Buffer const& input, u32 rows, CoxScratch scratch) {
  auto blocks = static_cast<u32>(div_up(rows, kCoxScanRows));
  auto output = scratch.take(std::size_t(rows) * kCoxEstimateBytes);
  auto totals = scratch.take(std::size_t(blocks) * kCoxEstimateBytes);
  CoxScanParams p{rows, blocks, 0, 0};
  command.dispatch("cox_estimate_scan_tiles", {input, output, totals}, p, {blocks, 1, 1});
  if (blocks > 1) {
    auto scanned = cox_scan_estimates(command, totals, blocks, scratch);
    command.dispatch("cox_estimate_scan_offsets", {output, scanned}, p, {blocks, 1, 1});
  }
  return output;
}

inline Buffer cox_ordered_scan(Command& command, Buffer const& input, Buffer const& labels,
                               Buffer const& order, Buffer const& seed, u32 rows, bool segmented,
                               CoxScratch scratch = {}) {
  auto blocks = static_cast<u32>(div_up(rows, kCoxScanRows));
  CoxScanParams p{rows, blocks, static_cast<u32>(segmented), 0};
  auto output = scratch.take(std::size_t(rows) * 2 * sizeof(u64));
  if (!rows) return output;
  if (blocks == 1) {
    command.dispatch("cox_scan_replay", {input, labels, order, seed, output}, p,
                     {1, 2, 1}, {32, 1, 1});
    return output;
  }
  auto totals = scratch.take(std::size_t(blocks) * kCoxEstimateBytes);
  auto transforms = scratch.take(std::size_t(blocks) * 2 * kCoxTransformBytes);
  auto starts = scratch.take((std::size_t(blocks) + 1) * 2 * sizeof(u64));
  command.dispatch("cox_scan_estimates", {input, labels, order, totals}, p, {blocks, 1, 1});
  auto estimates = cox_scan_estimates(command, totals, blocks, scratch);
  command.dispatch("cox_scan_transforms", {input, labels, order, seed, estimates, transforms}, p,
                   {blocks, 2, 1}, {32, 1, 1});
  command.dispatch("cox_scan_carries", {input, seed, transforms, starts}, p,
                   {segmented ? blocks + 1 : 2u, 1, 1}, {32, 1, 1});
  command.dispatch("cox_scan_replay", {input, labels, order, starts, output}, p,
                   {blocks, 2, 1}, {32, 1, 1});
  return output;
}
}  // namespace metalgb
