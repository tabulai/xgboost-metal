// Compare every binary64 prefix, including tile carries, with ordered CPU addition.
#include "metalgb/cox.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace metalgb;
using Values = std::array<double, 2>;

void check_scan(u32 rows, u32 segment, u32 mode, std::mt19937_64& rng, CoxScratch scratch) {
  Buffer input(rows * sizeof(Values)), labels(rows * sizeof(float)), order(rows * sizeof(u32));
  Values initial{0, 0};
  if (mode == 1) initial = {1.5, -1.5};
  if (mode == 2) initial = {double(rows), 0};
  if (mode == 3) initial = {-0., -0.};
  if (mode == 5) initial = {1.125, -1.875};
  Buffer seed(&initial, sizeof(initial));
  auto values = input.as<Values>();
  for (u32 i = 0; i < rows; ++i) {
    u32 j = rows - 1 - i;
    order.as<u32>()[i] = j;
    // A sign change denotes censoring and does not restart a tied time.
    float time = segment ? float(1 + i / segment) : 1.f;
    labels.as<float>()[j] = i % 3 ? time : -time;
    if (mode == 0) {
      values[i] = {std::ldexp(double(rng() & 0xffff), int(rng() % 32) - 32),
                   std::ldexp(double(rng() & 0xffff), int(rng() % 32) - 32)};
    } else if (mode == 1) {
      // Halfway additions expose both possible incoming parities.
      values[i] = {(int(rng() % 11) - 5) * 0x1p-53, (int(rng() % 13) - 6) * 0x1p-53};
    } else if (mode == 2) {
      values[i] = {-1., i % 7 ? 1. / (i + 1) : 0.};
    } else if (mode == 3) {
      values[i] = {i % 1027 ? -0. : 0., i < 4097 ? -0. : std::numeric_limits<double>::denorm_min()};
    } else if (mode == 5) {
      // Mix identity tiles with nontrivial translations in both directions,
      // then cross an exponent boundary in the middle of a group of tiles.
      values[i] = {(i / 256) % 4 ? 0x1.8p-17 : 0., (i / 256) % 5 ? 0x1.8p-16 : -0.};
    } else {
      values[i] = {std::ldexp(double(int(rng() % 4097) - 2048), int(rng() % 2053) - 1040),
                   i % 13 ? 0.75 : -9.};
      if (i == 1301) values[i][0] = std::numeric_limits<double>::infinity();
    }
  }
  Command cmd("ordered Cox scan");
  auto result = cox_ordered_scan(cmd, input, labels, order, seed, rows, segment != 0, scratch);
  cmd.wait();
  auto sum = initial;
  for (u32 i = 0; i < rows; ++i) {
    for (u32 c = 0; c < 2; ++c) {
      sum[c] = (!c && segment && i % segment == 0) ? values[i][c] : sum[c] + values[i][c];
      double gpu = result.as<Values>()[i][c];
      if (std::bit_cast<u64>(gpu) != std::bit_cast<u64>(sum[c]) &&
          !(std::isnan(gpu) && std::isnan(sum[c]))) {
        throw std::runtime_error("Cox prefix mismatch for rows=" + std::to_string(rows) +
                                 " segment=" + std::to_string(segment) + " mode=" + std::to_string(mode) +
                                 " at row=" + std::to_string(i) + " channel=" + std::to_string(c));
      }
    }
  }
}
}  // namespace

int main() {
  try {
    std::mt19937_64 rng(653428);
    std::vector<Buffer> buffers;
    for (auto n : {1, 31, 32, 33, 255, 256, 257, 511, 513, 8193, 65537})
      for (auto segment : {0, 1, 31, 257, 1051}) check_scan(n, segment, 0, rng, {});
    for (unsigned mode = 1; mode <= 5; ++mode)
      for (auto segment : {0, 3, 256, 8231}) check_scan(65539, segment, mode, rng, {&buffers});
    for (auto n : {131078, 8191, 8192, 8193, 511, 32, 27137}) check_scan(n, 0, 5, rng, {&buffers});
    std::cout << "OK\n";
    return 0;
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
