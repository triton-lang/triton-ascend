// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef ASCENDMODEL_SIMT_SEGMENTS_F1_F2_LOAD_H
#define ASCENDMODEL_SIMT_SEGMENTS_F1_F2_LOAD_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace mlir::ascend::simt_segments {

struct F1F2LoadShape {
  int64_t rows;
  int64_t columns;
  int64_t activeRows;
  int64_t activeColumns;
  int64_t rowPitch;
  int64_t elementBytes;
};

inline bool supportsF1LoadWarps(unsigned warps) {
  return warps == 1 || warps == 2 || warps == 4 || warps == 8 || warps == 16 ||
         warps == 32 || warps == 64;
}

inline bool supportsF2LoadWarps(unsigned warps) {
  return warps == 1 || warps == 2 || warps == 4 || warps == 8 || warps == 16 ||
         warps == 32;
}

namespace f1f2_load_detail {

inline int64_t ceilDiv(int64_t value, int64_t divisor) {
  return (value + divisor - 1) / divisor;
}

inline bool isLegalLoadShape(const F1F2LoadShape &s, unsigned warps,
                             int64_t factor) {
  if (factor == 1 && !supportsF1LoadWarps(warps))
    return false;
  if (factor == 2 && !supportsF2LoadWarps(warps))
    return false;
  if (factor != 1 && factor != 2)
    return false;
  // Calibrated and blind-validated on b in {2, 4, 8} (f16, bf16, f32, i32,
  // i64). u8 (b = 1) high-W vectorized LDG falls back to upstream pricing.
  if (s.elementBytes != 2 && s.elementBytes != 4 && s.elementBytes != 8)
    return false;
  if (s.rows <= 0 || s.columns <= 0 || s.activeRows <= 0 ||
      s.activeRows > s.rows || s.activeColumns <= 0 ||
      s.activeColumns > s.columns || s.rowPitch < s.columns)
    return false;
  const int64_t elems = s.rows * s.columns;
  return elems >= 32 && elems * s.elementBytes <= 16384;
}

struct LoadFeatures {
  double igMiss;
  double igHit;
  double rowCl128;
  double bytesKb;
  double colDiv;
  double sb2k;
  double igTail;
  double isI64;
};

inline LoadFeatures extractFeatures(const F1F2LoadShape &s, unsigned warps,
                                    int64_t factor) {
  const int64_t eb = s.elementBytes;
  const int64_t W = static_cast<int64_t>(warps);
  const int64_t R = s.rows;
  const int64_t C = s.columns;
  const int64_t H = s.activeRows;
  const int64_t K = s.activeColumns;
  const int64_t nThr = 32 * W;
  const double rpi = static_cast<double>(nThr) / static_cast<double>(C);
  const int64_t clPerRow = ceilDiv(K * eb, 128);
  const double rowCl128 = static_cast<double>(H * clPerRow);
  const double bytesKb = static_cast<double>(factor * H * K * eb) / 1024.0;
  const double colDiv = (K < C && (K % 32) != 0) ? 1.0 : 0.0;

  double igMiss = 0.0;
  double igHit = 0.0;
  if (rpi < 1.0) {
    const int64_t igTot = H * ceilDiv(K, nThr);
    const int64_t missInt = std::min(igTot, H * clPerRow);
    igMiss = static_cast<double>(missInt);
    igHit = static_cast<double>(std::max<int64_t>(0, igTot - missInt));
  } else {
    igMiss = std::ceil(static_cast<double>(H) / rpi);
    igHit = 0.0;
  }
  const double igFull =
      std::ceil(static_cast<double>(R * C) / static_cast<double>(nThr));
  const double igTail = std::max(0.0, igFull - (igMiss + igHit));
  const double sb2k = (s.rowPitch * eb == 2048) ? 1.0 : 0.0;
  const double isI64 = (eb == 8) ? 1.0 : 0.0;
  return LoadFeatures{igMiss, igHit, rowCl128, bytesKb,
                      colDiv, sb2k,  igTail,   isI64};
}

} // namespace f1f2_load_detail

// Frozen F1 full-group Rank-2 Segments Load formula (v4; trained on 220 rows:
// 140 C>=32 + 56 C<32 + 24 C=16 multi-wave; independent blind DEV MAPE = 9.65%
// across 188/188 inputs: 140/140 C>=32 [9.76%] + 48/48 C<32 [9.32%] on b in
// {2, 4, 8}, i32/i64 index, unseen pitches {24..6144} @ 1650 MHz). Returns
// SYS1000 profile cycles.
inline double fittedF1LoadSystemCycles(const F1F2LoadShape &s, unsigned warps) {
  if (!f1f2_load_detail::isLegalLoadShape(s, warps, 1))
    return std::numeric_limits<double>::quiet_NaN();
  const auto f = f1f2_load_detail::extractFeatures(s, warps, 1);
  double cMiss = 0.0;
  switch (warps) {
  case 1:
    cMiss = 116.63002178958814;
    break;
  case 2:
    cMiss = 119.37662507184487;
    break;
  case 4:
    cMiss = 115.02525776117456;
    break;
  case 8:
    cMiss = 114.18043150065719;
    break;
  case 16:
    cMiss = 107.95362371744466;
    break;
  case 32:
    cMiss = 106.24985480604582;
    break;
  case 64:
    cMiss = 66.96058054232452;
    break;
  default:
    return std::numeric_limits<double>::quiet_NaN();
  }
  double igMissEff = f.igMiss;
  double igHitEff = f.igHit;
  const int64_t rowStrideBytes = s.rowPitch * s.elementBytes;
  if (rowStrideBytes < 128 && s.activeRows >= 32) {
    const double rowsPerCl = 128.0 / static_cast<double>(rowStrideBytes);
    const double clDomain = 64.0 / rowsPerCl;
    const double uniqFrac =
        (clDomain * (1.0 - std::pow(1.0 - 1.0 / clDomain,
                                    static_cast<double>(s.activeRows)))) /
        static_cast<double>(s.activeRows);
    igMissEff = f.igMiss * uniqFrac;
    igHitEff = f.igHit + (f.igMiss - igMissEff);
  }
  const double subClStep =
      (s.columns < 32 && s.columns * s.elementBytes < 128 && warps >= 4 &&
       igMissEff >= 1.5)
          ? 1.0
          : 0.0;
  const double subClC16m =
      (s.columns == 16 && s.columns * s.elementBytes < 128 && warps >= 4)
          ? std::max(0.0, igMissEff - 1.0)
          : 0.0;
  const double subClC8 = (s.columns == 8 && warps >= 4) ? 1.0 : 0.0;
  const double subClW64 = (s.columns < 32 && warps == 64) ? 1.0 : 0.0;
  const double pred =
      14.503627310206728 +
      (cMiss + 10.06833903274904 * subClC8 + 14.812980958340416 * subClW64) *
          igMissEff +
      16.236736054969242 * igHitEff + 1.205331726776733 * f.rowCl128 +
      3.370118346274019 * f.bytesKb + 10.458264251654269 * f.colDiv +
      0.2983075369504807 * (f.rowCl128 * f.isI64) +
      3.891900263574239 * (igMissEff * f.isI64) +
      22.484674703937138 * subClStep + 0.17726032887032656 * subClC16m;
  return std::max(1.0, pred);
}

// Frozen F2 full-group Rank-2 Segments Load formula (v1; independent blind DEV
// MAPE = 10.44% across 120/120 inputs on b in {2, 4, 8} with unseen pitches
// {384, 1536, 6144} @ 1650 MHz). Returns SYS1000 profile cycles per full F2
// group.
inline double fittedF2LoadSystemCycles(const F1F2LoadShape &s, unsigned warps) {
  if (!f1f2_load_detail::isLegalLoadShape(s, warps, 2))
    return std::numeric_limits<double>::quiet_NaN();
  const auto f = f1f2_load_detail::extractFeatures(s, warps, 2);
  double cMiss = 0.0;
  switch (warps) {
  case 1:
    cMiss = 113.2538780920658;
    break;
  case 2:
    cMiss = 114.321627066503;
    break;
  case 4:
    cMiss = 112.55570897147831;
    break;
  case 8:
    cMiss = 108.98945469966081;
    break;
  case 16:
    cMiss = 83.00662047241975;
    break;
  case 32:
    cMiss = 80.95637911446073;
    break;
  default:
    return std::numeric_limits<double>::quiet_NaN();
  }
  const double pred =
      24.07119565181179 + (cMiss + 2.6178134328351064) * f.igMiss +
      14.747077923692963 * f.igHit + 1.1950946662190436 * f.rowCl128 +
      6.160908809643727 * f.bytesKb + 4.73490979790419 * f.colDiv +
      0.500967675811993 * f.sb2k + 0.00018221307058738964 * f.igTail +
      0.05160301405773275 * (f.rowCl128 * f.isI64) +
      13.881019433410465 * (f.igMiss * f.isI64);
  return std::max(1.0, pred);
}

} // namespace mlir::ascend::simt_segments

#endif
