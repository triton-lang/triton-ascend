// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef ASCENDMODEL_SIMT_SEGMENTS_F2_STORE_H
#define ASCENDMODEL_SIMT_SEGMENTS_F2_STORE_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace mlir::ascend::simt_segments {

struct F2StoreShape {
  int64_t rows;
  int64_t columns;
  int64_t activeRows;
  int64_t activeColumns;
  int64_t elementBytes;
  bool unsignedBytePayload;
};

inline bool supportsF2StoreWarps(unsigned warps) {
  return warps == 1 || warps == 2 || warps == 4 || warps == 8 || warps == 16 ||
         warps == 32;
}

namespace f2_store_detail {

inline int64_t ceilDiv(int64_t value, int64_t divisor) {
  return (value + divisor - 1) / divisor;
}

struct WarpGeometry {
  int64_t nominalWarps = 0;
  int64_t liveWarps = 0;
  int64_t issueGroups = 0;
  int64_t touchedGroups = 0;
  int64_t trailingGroups = 0;
  int64_t largestGroupLanes = 0;
  int64_t missingRowWarps = 0;
  int64_t columnPartialWarps = 0;
  int64_t rowFragments = 0;
  int64_t weightedPartialLanes = 0;
  int64_t crossingWarps = 0;
  int64_t activeCrossingWarps = 0;
  int64_t lastGroupCrossingWarps = 0;
  int64_t lastGroupActiveCrossingWarps = 0;
};

// Logical row-major 32-lane groups. Both logical programs have the same
// statically proven mask. Per-program counts are doubled only where the
// frozen fit uses the sum across the full F2 group.
inline WarpGeometry geometry(const F2StoreShape &s, int64_t warps) {
  constexpr int64_t lanes = 32;
  WarpGeometry g;
  const int64_t elements = s.rows * s.columns;
  const int64_t rowEnd = s.activeRows * s.columns;
  const int64_t lastActive = (s.activeRows - 1) * s.columns + s.activeColumns;
  g.nominalWarps = ceilDiv(elements, lanes);
  g.issueGroups = ceilDiv(g.nominalWarps, warps);
  const int64_t lastGroup = (lastActive - 1) / (lanes * warps);
  g.trailingGroups = g.issueGroups - lastGroup - 1;
  const int64_t lastRowGroupEnd =
      std::min(g.nominalWarps, warps * ceilDiv(ceilDiv(rowEnd, lanes), warps));
  g.missingRowWarps = lastRowGroupEnd - ceilDiv(rowEnd, lanes);

  int64_t groupLanes = 0;
  for (int64_t i = 0; i < g.nominalWarps; ++i) {
    const int64_t begin = i * lanes;
    const int64_t end = std::min(elements, begin + lanes);
    const int64_t maskedEnd = std::min(rowEnd, end);
    const bool crosses = begin / s.columns != (end - 1) / s.columns;
    const bool inLastGroup = i / warps == lastGroup;
    g.crossingWarps += crosses;
    g.lastGroupCrossingWarps += crosses && inLastGroup;
    int64_t active = 0;
    for (int64_t row = begin / s.columns;
         row < s.activeRows && row * s.columns < maskedEnd; ++row) {
      const int64_t left = std::max(begin, row * s.columns);
      const int64_t right =
          std::min(maskedEnd, row * s.columns + s.activeColumns);
      if (right > left) {
        active += right - left;
        ++g.rowFragments;
      }
    }
    g.liveWarps += active > 0;
    g.columnPartialWarps += active > 0 && active < maskedEnd - begin;
    g.weightedPartialLanes += active * (lanes - active);
    g.activeCrossingWarps += crosses && active > 0;
    g.lastGroupActiveCrossingWarps += crosses && inLastGroup && active > 0;
    groupLanes += active;
    if ((i + 1) % warps == 0 || i + 1 == g.nominalWarps) {
      g.touchedGroups += groupLanes > 0;
      g.largestGroupLanes = std::max(g.largestGroupLanes, groupLanes);
      groupLanes = 0;
    }
  }
  return g;
}

// Frozen from 762 TRAIN inputs and evaluated over the complete 288-input DEV
// matrix. The output is ns for one full group, numerically SYS1000 cycles.
inline constexpr std::array<double, 37> Coefficients = {
    -0.49013600177666233,  0.2049478856831689,    0.1715314844409331,
    -0.12361312505631217,  0.24879685814237815,   -0.05506567351391852,
    0.47415505656296586,   0.15310545314946866,   0.41835204936909537,
    -0.11804838655654554,  -0.07751258502681382,  0.003580771808690757,
    -0.04472514171602704,  0.014323087234763084,  -0.00032311664832190574,
    0.06481391836421502,   0.20733071511864737,   0.027745130823839052,
    0.25580258766021274,   0.2491895050739633,    0.1175613334157885,
    -0.21885471746399823,  -0.1388647308801285,   0.1926850053740856,
    0.09043385233729287,   0.27121422894209785,   0.0987008852203445,
    -2.6860578375618718,   0.22600610671172683,   0.9175648427380679,
    0.15216402993766567,   -0.061364287035934835, -0.025666583755965408,
    -0.010018223348927699, 0.009231714468046394,  -0.027232336419681487,
    0.02015393759426295};
inline constexpr std::array<double, 2> Extent = {1.6404137623901855,
                                                 1.701439270914414};
inline constexpr std::array<double, 7> Drain = {
    -0.7294248760814311, -0.9031702923793287, 0.33292163321780543,
    -0.4142699539562334, 1.048101117949353,   -0.15420081025477342,
    0.151052435015411};

inline double smoothPositiveFloor(double flow, double floor) {
  constexpr double temperature = 0.02;
  const double delta = (flow - floor) / temperature;
  if (delta >= 35)
    return flow;
  if (delta <= -35)
    return floor;
  return floor + temperature * std::log1p(std::exp(delta));
}

inline double direct(const F2StoreShape &s, int64_t w, const WarpGeometry &g) {
  const double r = s.rows, c = s.columns, h = s.activeRows, k = s.activeColumns;
  const double b = s.elementBytes;
  const double wNorm = std::log2(w) / 5.0;
  const double activeBytes = 2.0 * b * h * k;
  const double rr = (r - h) / r, cc = (c - k) / c;
  const double partial = g.columnPartialWarps / double(g.nominalWarps);
  const double warpScale = std::min(1.0, w / 16.0);
  const double rowShare = std::log2(std::max(1.0, c / (32 * w))) / 3.0;
  const double addressOps = s.unsignedBytePayload || c > 32 * w
                                ? 0
                                : (g.issueGroups == 1 ? 6 : 2 * g.issueGroups);
  const double low = w <= 4 ? 1.0 : 0.0;
  const double fragmentsPerWarp = g.rowFragments / double(g.liveWarps);
  const double overlapWeight = std::sqrt(2.0 / (w + 1));
  const double shortRow = std::log2(1.0 + 32.0 / c);
  const std::array<double, 27> x = {
      1.0,
      std::log2(1.0 + activeBytes / 64.0) / 8.0,
      wNorm,
      std::log2(b) / 3.0,
      std::log2(1.0 + g.touchedGroups) / 5.0,
      g.missingRowWarps /
          double(std::min(w, g.nominalWarps) + g.missingRowWarps),
      partial,
      std::min(w, g.nominalWarps) / double(w),
      b <= 2 ? 1.0 - partial : 0.0,
      low,
      low * rr,
      low * cc,
      rr > 0 ? low : 0.0,
      cc > 0 ? low : 0.0,
      rr > 0 && cc > 0 ? low : 0.0,
      std::log2(1.0 + g.issueGroups) / 6.0,
      std::log2(1.0 + g.touchedGroups) / 6.0,
      std::log2(1.0 + g.largestGroupLanes * b / 32.0) / 8.0,
      std::log2(1.0 + addressOps * g.touchedGroups / g.issueGroups) / 6.0,
      g.trailingGroups == 0 && c < 32 * w ? rr : 0.0,
      g.weightedPartialLanes / (256.0 * g.nominalWarps) * warpScale,
      (g.nominalWarps - g.liveWarps) / double(g.nominalWarps) * warpScale,
      fragmentsPerWarp - 1.0,
      overlapWeight * std::log2(std::max(1.0, fragmentsPerWarp)),
      overlapWeight * std::log2(std::max(1.0, fragmentsPerWarp)) *
          std::log2(b) / 3.0,
      overlapWeight * shortRow * std::log2(1.0 + r) / 7.0,
      overlapWeight * shortRow * cc,
  };
  double linear = 0;
  for (std::size_t i = 0; i < x.size(); ++i)
    linear += x[i] * Coefficients[i];
  const bool crosses = g.crossingWarps != 0;
  const double lastActive = g.lastGroupActiveCrossingWarps / double(w);
  const double lastAll = g.lastGroupCrossingWarps / double(w);
  const double gain =
      Coefficients[32] * crosses +
      Coefficients[33] * (crosses ? lastActive : 0) +
      Coefficients[34] * (lastActive - 0.75 * lastAll) +
      Coefficients[35] * g.activeCrossingWarps / double(g.nominalWarps) +
      Coefficients[36] * (k == c ? lastActive : 0);
  const double floor = std::exp(Coefficients[27]) +
                       0.03 * std::exp(Coefficients[28]) * activeBytes / 4096.0;
  const double hidden =
      0.08 *
      std::exp(Coefficients[29] + Coefficients[30] * (wNorm - 0.5) +
               Coefficients[31] * rowShare) *
      g.trailingGroups;
  return 200.0 *
         smoothPositiveFloor(std::exp(linear) + 0.12 * gain - hidden, floor);
}

} // namespace f2_store_detail

inline double fittedF2StoreSystemCycles(const F2StoreShape &s, unsigned warps) {
  if (!supportsF2StoreWarps(warps))
    return std::numeric_limits<double>::quiet_NaN();
  using namespace f2_store_detail;
  const auto g = geometry(s, warps);
  if (warps != 1 || (s.activeRows == s.rows && s.activeColumns == s.columns))
    return direct(s, warps, g);

  const bool drainApplies =
      s.columns >= 32 && g.trailingGroups > 0 && s.activeRows < s.rows;
  const bool extentApplies = s.columns >= 128 && s.rows * s.columns >= 1024;
  if (!drainApplies && !extentApplies)
    return direct(s, warps, g);

  auto full = s;
  full.activeRows = s.rows;
  full.activeColumns = s.columns;
  const double fullPrice = direct(full, warps, geometry(full, warps));
  const double rows = double(s.activeRows) / s.rows;
  const double columns = double(s.activeColumns) / s.columns;
  if (!drainApplies)
    return fullPrice *
           std::exp(Extent[0] * std::log(rows) + Extent[1] * std::log(columns));

  // W1 has log2(W) = 0, so that fitted term contributes zero here.
  const double mix =
      1.0 /
      (1.0 + std::exp(-(Drain[0] + Drain[2] * std::log2(s.elementBytes) / 3.0 +
                        Drain[3] * std::log2(s.columns / 32.0) / 5.0 +
                        Drain[4] * std::log2(s.rows) / 6.0)));
  const double work = std::exp(std::exp(Drain[6]) * std::log(rows * columns));
  const double exposed = std::exp(-std::exp(Drain[5]) * g.trailingGroups);
  return fullPrice * (mix * work + (1.0 - mix) * exposed);
}

} // namespace mlir::ascend::simt_segments
#endif
