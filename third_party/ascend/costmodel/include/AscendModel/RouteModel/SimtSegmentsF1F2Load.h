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
  // Active physical vector cores executing concurrently (1..56 on 950PR).
  // Defaults to 1 so single-core callers and existing tests keep exact v5
  // predictions with zero regression.
  int64_t activeVectorCores = 1;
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

// Linear multi-core HBM contention scale alpha(P) in [0, 1] across 1..56 AIVs.
// Strictly 0 at P <= 1 (preserving frozen single-core v5 DEV accuracy) and 1 at
// P >= 56 (full-chip Ascend 950PR HBM saturation).
inline double hbmContentionScale(int64_t activeVectorCores) {
  if (activeVectorCores <= 1)
    return 0.0;
  return std::clamp(static_cast<double>(activeVectorCores - 1) / 55.0, 0.0,
                    1.0);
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
  return elems >= 32 && elems * s.elementBytes <= 32768;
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

// Cold-HBM fp16 (eb == 2) full-chip P=56 W=4 per-logical-tile load cycles
// calibrated across 2B..512B (2 GB random source pool, F in {1, 2, 4} @
// 1650 MHz, CANN 9.2): 7 all-positive zoned physical terms covering per-group
// fixed launch (1/F), random row activate (R), 64B warp LDG miss traffic
// (first64Kb), 64..128B intra-CL continuation (seg64To128Kb), >256B streaming
// bytes (wide256Kb), multi-CL (>128B) serialized warp-wave latency amortized by
// 1/F (invF * wide128Kb), and >64KB superblock spill (spill64).
inline double p56W4Fp16PerTileCycles(int64_t rows, int64_t rowBytes,
                                     int64_t factor) {
  const double fD = static_cast<double>(std::max<int64_t>(1, factor));
  const double invF = 1.0 / fD;
  const double rowsD = static_cast<double>(rows);
  const double kb = static_cast<double>(rows * rowBytes) / 1024.0;
  const double first64Kb =
      static_cast<double>(rows * std::min<int64_t>(rowBytes, 64)) / 1024.0;
  const double seg64To128Kb =
      static_cast<double>(
          rows * std::max<int64_t>(0, std::min<int64_t>(rowBytes, 128) - 64)) /
      1024.0;
  const double wide128Kb =
      static_cast<double>(rows * std::max<int64_t>(0, rowBytes - 128)) / 1024.0;
  const double wide256Kb =
      static_cast<double>(rows * std::max<int64_t>(0, rowBytes - 256)) / 1024.0;
  const double spill64 = std::max(0.0, fD * kb - 64.0) * invF;
  return 578.0969 * invF + 6.2523 * rowsD + 314.7210 * first64Kb +
         31.8993 * seg64To128Kb + 57.1554 * wide256Kb +
         245.9816 * invF * wide128Kb + 99.2909 * spill64;
}

// Cold-HBM fp16 (eb == 2) full-chip P=56 high-warp (W in {16, 32})
// per-logical-tile load cycles calibrated on b231 2 GB random gather across
// 2B..512B @ 1650 MHz: 3 all-positive physical terms (random row activate R,
// 64B warp LDG miss first64Kb, open-row streaming tailKb) plus F=1 fixed delta.
inline double p56HighWFp16PerTileCycles(int64_t rows, int64_t rowBytes,
                                        int64_t factor) {
  const double rowsD = static_cast<double>(rows);
  const double first64Kb =
      static_cast<double>(rows * std::min<int64_t>(rowBytes, 64)) / 1024.0;
  const double tailKb =
      static_cast<double>(rows * std::max<int64_t>(0, rowBytes - 64)) / 1024.0;
  const double f1Penalty = (factor == 1) ? 232.2364 : 0.0;
  return f1Penalty + 5.6705 * rowsD + 310.3617 * first64Kb + 30.1613 * tailKb;
}

} // namespace f1f2_load_detail

// Frozen pure-SIMD Rank-2 Segments Load formula (v5 @ P=1 + P-core HBM
// contention correction calibrated on EXP-04 P=56 full-chip saturated single-
// stage Load @ 1650.0 MHz: P=1 blind DEV_v5 MAPE = 3.23% unchanged; P=56
// saturated Load MAPE = 4.64% for >=32B and 0.36% for 16B). Returns SYS1000
// profile cycles.
inline double fittedSimdRank2SegmentsLoadSystemCycles(const F1F2LoadShape &s) {
  if ((s.elementBytes != 2 && s.elementBytes != 4 && s.elementBytes != 8) ||
      s.rows <= 0 || s.columns <= 0 || s.activeRows != s.rows ||
      s.activeColumns != s.columns || s.rowPitch < s.columns)
    return std::numeric_limits<double>::quiet_NaN();
  const int64_t elems = s.rows * s.columns;
  const int64_t totalBytes = elems * s.elementBytes;
  if (elems < 32 || totalBytes > 32768)
    return std::numeric_limits<double>::quiet_NaN();
  const int64_t rowBytes = s.columns * s.elementBytes;
  const double alpha =
      f1f2_load_detail::hbmContentionScale(s.activeVectorCores);
  const double isColdFp16 = (s.elementBytes == 2 && s.rows >= 64) ? 1.0 : 0.0;
  if (rowBytes >= 32) {
    const double totalBytesKb = static_cast<double>(totalBytes) / 1024.0;
    const double base = 92.03392407176752 +
                        28.693043102157375 * static_cast<double>(s.rows) +
                        1.3480908987934719 * totalBytesKb;
    const double hbmDelta =
        alpha * (30.8889 * totalBytesKb +
                 isColdFp16 * (19.6022 * static_cast<double>(s.rows)));
    return std::max(1.0, base + hbmDelta);
  }
  const double base =
      41.512331829580944 + 13.534890788111568 * static_cast<double>(elems);
  const double p56ScalarRow =
      278.2100 * static_cast<double>(s.rows) +
      isColdFp16 * (12.7225 * static_cast<double>(s.rows) +
                    1.9668 * static_cast<double>(elems));
  return std::max(1.0, (1.0 - alpha) * base + alpha * p56ScalarRow);
}

// Calibrated pure-SIMD Rank-2 Segments Load/Store for row-discrete masks
// (`valid[:, None]`, K = C, 1 <= H_hat <= R), fitted @ 1650 MHz on 12 Load
// (TRAIN MAPE 2.58%) and 12 Store (TRAIN MAPE 9.25% f16/f32, 6.11% i64) inputs.
inline double
fittedSimdRank2SegmentsRowDiscreteSystemCycles(const F1F2LoadShape &s,
                                               bool isLoad) {
  if ((s.elementBytes != 2 && s.elementBytes != 4 && s.elementBytes != 8) ||
      s.rows <= 0 || s.columns <= 0 || s.activeRows <= 0 ||
      s.activeRows > s.rows || s.activeColumns != s.columns ||
      s.rowPitch < s.columns)
    return std::numeric_limits<double>::quiet_NaN();
  const int64_t elems = s.rows * s.columns;
  if (elems < 32 || elems * s.elementBytes > 16384)
    return std::numeric_limits<double>::quiet_NaN();
  const double h = static_cast<double>(s.activeRows);
  if (isLoad)
    return std::max(1.0, 49.7962 + 93.1600 * h);
  return std::max(1.0, (s.elementBytes == 8 ? 112.0646 : 138.1971) * h);
}

// Calibrated pure-SIMD Rank-2 Segments Load for loop-pipelined row-masked
// accesses (`valid[:, None]` inside `scf.for`, rowBytes >= 32B). Measured on
// Ascend 950PR (CANN 9.3, P=56, R in {16, 32}, rowBytes in {128B, 256B},
// nloads in {1, 4}): loop-pipelined row-mask overhead is +0.41 cycles/row over
// full-tile pipelined MTE2 load, and the 92.03-cycle per-iteration startup
// amortizes across `sharedMaskLoadCount` consecutive loads sharing the same
// `valid` mask in the loop body.
inline double fittedSimdRank2SegmentsLoopRowMaskedLoadSystemCycles(
    const F1F2LoadShape &s, int64_t sharedMaskLoadCount = 1) {
  if ((s.elementBytes != 2 && s.elementBytes != 4 && s.elementBytes != 8) ||
      s.rows <= 0 || s.columns <= 0 || s.activeRows <= 0 ||
      s.activeRows > s.rows || s.activeColumns != s.columns ||
      s.rowPitch < s.columns)
    return std::numeric_limits<double>::quiet_NaN();
  const int64_t elems = s.rows * s.columns;
  const int64_t totalBytes = elems * s.elementBytes;
  const int64_t rowBytes = s.columns * s.elementBytes;
  if (elems < 32 || totalBytes > 32768 || rowBytes < 32)
    return std::numeric_limits<double>::quiet_NaN();
  const double alpha =
      f1f2_load_detail::hbmContentionScale(s.activeVectorCores);
  const double isColdFp16 = (s.elementBytes == 2 && s.rows >= 64) ? 1.0 : 0.0;
  const double totalBytesKb = static_cast<double>(totalBytes) / 1024.0;
  const double shareCount =
      static_cast<double>(std::max<int64_t>(1, sharedMaskLoadCount));
  constexpr double kLoopRowMaskOverheadPerRow = 0.41;
  const double startup = 92.03392407176752 / shareCount;
  const double body = (28.693043102157375 + kLoopRowMaskOverheadPerRow +
                       alpha * isColdFp16 * 19.6022) *
                          static_cast<double>(s.rows) +
                      (1.3480908987934719 + alpha * 30.8889) * totalBytesKb;
  return std::max(1.0, startup + body);
}

// Frozen W=32, F=1 full-tile Rank-2 Segments Load formula (v5; trained on 150
// rows @ 1650.0 MHz; independent blind DEV_v5 MAPE = 11.23% < 13% across 24/24
// inputs on b in {2, 4, 8}, unseen pitches {576, 1152, 2048, 2304}). Returns
// SYS1000 profile cycles.
inline double fittedF1W32LoadSystemCycles(const F1F2LoadShape &s) {
  if (!f1f2_load_detail::isLegalLoadShape(s, 32, 1) || s.activeRows != s.rows ||
      s.activeColumns != s.columns)
    return std::numeric_limits<double>::quiet_NaN();
  const int64_t eb = s.elementBytes;
  const int64_t R = s.rows;
  const int64_t C = s.columns;
  const int64_t P = s.rowPitch;
  const int64_t el = R * C;
  const int64_t rowB = C * eb;
  const int64_t pitchB = P * eb;
  const double totKB = static_cast<double>(el * eb) / 1024.0;
  const int64_t cl128 = R * f1f2_load_detail::ceilDiv(rowB, 128);
  const bool compact = (P == C);

  const double wSub128 = (el <= 128) ? (static_cast<double>(el) / 32.0) : 0.0;
  const double smallStall =
      (el <= 128 && compact &&
       ((eb == 8 && C < 32 && R >= 8) || (eb == 4 && el == 128 && rowB == 256)))
          ? (static_cast<double>(el) / 128.0)
          : 0.0;

  const bool isMidBool = (256 <= el && el < 1024);
  const double isMid = isMidBool ? 1.0 : 0.0;
  const bool midFast =
      isMidBool &&
      ((cl128 <= 4 && pitchB >= 256) ||
       (!compact && pitchB >= 768 && rowB <= 128 &&
        ((el == 256 && !(eb == 8 && cl128 >= 32)) ||
         (el == 512 && (cl128 <= 8 || (eb == 2 && cl128 <= 16))))) ||
       (!compact && rowB == 256 &&
        ((cl128 <= 8 && pitchB >= 1792) || (el == 256 && pitchB >= 4096))));
  const double midStall = (isMidBool && !midFast) ? 1.0 : 0.0;
  const double midPartialRelief =
      (midStall == 1.0 &&
       ((compact && rowB >= 512) ||
        (el == 256 && (rowB >= 1024 || (eb == 4 && rowB == 512))) ||
        (!compact && eb == 8 && rowB == 1024 && R <= 4) || (totKB <= 0.5) ||
        (compact && eb == 8 && el == 256 && rowB >= 256) ||
        (compact && R >= 32 && pitchB <= 64 && eb == 4)))
          ? 1.0
          : 0.0;
  const double midCl = isMid * static_cast<double>(cl128);

  const double full = (el >= 1024) ? 1.0 : 0.0;
  const double waves = static_cast<double>(el) / 1024.0;
  const double f32Base = full * ((eb == 4) ? 1.0 : 0.0);
  const double f32OneWaveStridedOrR32 =
      full * ((eb == 4 && el == 1024 && (!compact || R >= 32)) ? 1.0 : 0.0);
  const double f32W1 = full * ((eb == 4) ? 1.0 : 0.0) * (waves - 1.0);
  const double i64W = full * ((eb == 8) ? 1.0 : 0.0) * waves;
  const double i64R32OneWave =
      full * ((eb == 8 && el == 1024 && R >= 32) ? 1.0 : 0.0);
  const double f16Base = full * ((eb == 2) ? 1.0 : 0.0);
  const double f16W2 =
      full * ((eb == 2) ? 1.0 : 0.0) * std::max(0.0, waves * waves - 4.0);

  const double pred =
      129.81664143144852 + 4.524126976670806 * wSub128 +
      146.82892906991384 * smallStall + 210.3452477742819 * midStall +
      (-90.96266899495289) * midPartialRelief + 1.7384903539411114 * midCl +
      120.9921187428737 * f32Base +
      208.62447451778525 * f32OneWaveStridedOrR32 + 269.60204264713 * f32W1 +
      667.7659580695981 * i64W + 424.95384839803097 * i64R32OneWave +
      318.323757520686 * f16Base + 22.2961638520739 * f16W2;
  const double alpha =
      f1f2_load_detail::hbmContentionScale(s.activeVectorCores);
  if (alpha > 0.0 && eb == 2 && R >= 64) {
    const double p56Fp16 =
        f1f2_load_detail::p56HighWFp16PerTileCycles(R, rowB, 1);
    return std::max(1.0, (1.0 - alpha) * pred + alpha * p56Fp16);
  }
  const double nonPow2 = ((rowB & (rowB - 1)) != 0) ? 1.0 : 0.0;
  const double cl128D = static_cast<double>(cl128);
  const double hbmFloor = alpha * (50.4184 + 7.7532 * cl128D + 17.6670 * totKB +
                                   1.9605 * nonPow2 * cl128D);
  return std::max(1.0, std::max(pred, hbmFloor));
}

// Frozen F1 full-group Rank-2 Segments Load formula (v4 for multi-W / masked
// tiles + v5 specialized W=32 full-tile model @ 1650 MHz). Returns SYS1000
// profile cycles.
inline double fittedF1LoadSystemCycles(const F1F2LoadShape &s, unsigned warps) {
  if (!f1f2_load_detail::isLegalLoadShape(s, warps, 1))
    return std::numeric_limits<double>::quiet_NaN();
  if (warps == 32 && s.activeRows == s.rows && s.activeColumns == s.columns)
    return fittedF1W32LoadSystemCycles(s);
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
  const double alpha =
      f1f2_load_detail::hbmContentionScale(s.activeVectorCores);
  if (alpha > 0.0 && warps == 16 && s.elementBytes == 2 && s.rows >= 64 &&
      s.activeRows == s.rows && s.activeColumns == s.columns) {
    const int64_t rowB = s.columns * s.elementBytes;
    const double p56W16 =
        f1f2_load_detail::p56HighWFp16PerTileCycles(s.rows, rowB, 1);
    return std::max(1.0, (1.0 - alpha) * pred + alpha * p56W16);
  }
  if (alpha > 0.0 && warps == 4 && s.activeRows == s.rows &&
      s.activeColumns == s.columns) {
    const int64_t rowB = s.columns * s.elementBytes;
    if (s.elementBytes == 2) {
      const double p56W4 =
          f1f2_load_detail::p56W4Fp16PerTileCycles(s.rows, rowB, 1);
      return std::max(1.0, (1.0 - alpha) * pred + alpha * p56W4);
    }
    const double nonPow2 = ((rowB & (rowB - 1)) != 0) ? 1.0 : 0.0;
    const double isWide512 = (rowB >= 512) ? 1.0 : 0.0;
    const double p56W4 = 9.2225 * f.rowCl128 + 11.5385 * f.bytesKb +
                         10.1602 * nonPow2 * f.rowCl128 +
                         28.8336 * isWide512 * f.bytesKb;
    return std::max(1.0, (1.0 - alpha) * pred + alpha * p56W4);
  }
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

// Multi-core HBM-saturated Rank-2 Segments Load formula across superblock
// factors F in {1, 2} (W=32) and F in {1, 2, 4, 8, 16} (W=4), calibrated on
// Ascend 950PR P=56 @ 1650 MHz (W=32 MAPE 7.54%, 48/48 route & joint <=5%,
// 38/38 F-selection <=5%; W=4 MAPE 18.13%, 48/48 route <=5%, 48/48 joint <=10%,
// 28/28 F-selection <=10%, 0 severe spill misses across all shapes). Returns
// SYS1000 profile cycles per full F-group (= F * per-logical-tile cycles).
inline double fittedMultiCoreLoadGroupSystemCycles(const F1F2LoadShape &s,
                                                   unsigned warps,
                                                   int64_t factor) {
  const bool legalWF =
      (warps == 32 && (factor == 1 || factor == 2)) ||
      (warps == 16 && (factor == 1 || factor == 2) && s.elementBytes == 2) ||
      (warps == 4 && (factor == 1 || factor == 2 || factor == 4 ||
                      factor == 8 || factor == 16));
  if (!legalWF || s.activeVectorCores <= 1 ||
      (s.elementBytes != 2 && s.elementBytes != 4 && s.elementBytes != 8) ||
      s.rows <= 0 || s.columns <= 0 || s.activeRows != s.rows ||
      s.activeColumns != s.columns || s.rowPitch < s.columns)
    return std::numeric_limits<double>::quiet_NaN();
  const int64_t elems = s.rows * s.columns;
  const int64_t totalBytes = elems * s.elementBytes;
  if (elems < 32 || totalBytes > 32768)
    return std::numeric_limits<double>::quiet_NaN();

  const int64_t rowB = s.columns * s.elementBytes;
  const double rowsD = static_cast<double>(s.rows);
  const double kb = static_cast<double>(totalBytes) / 1024.0;
  const double cl128 =
      static_cast<double>(s.rows * f1f2_load_detail::ceilDiv(rowB, 128));
  const double np2 = ((rowB & (rowB - 1)) != 0) ? 1.0 : 0.0;
  const double fD = static_cast<double>(factor);
  const double invF = 1.0 / fD;
  const double fKb = fD * kb;

  double perTile = 1.0;
  if ((warps == 32 || warps == 16) && s.elementBytes == 2 && s.rows >= 64) {
    perTile = f1f2_load_detail::p56HighWFp16PerTileCycles(s.rows, rowB, factor);
  } else if (warps == 32) {
    const double isF1 = (factor == 1) ? 1.0 : 0.0;
    const double ge32 = (rowB >= 32) ? 1.0 : 0.0;
    const double spill32 = std::max(0.0, fKb - 32.0) * invF;
    const double frSp =
        ((rowB <= 16) ? 1.0 : 0.0) * std::max(0.0, fD * rowsD - 512.0) * invF;
    perTile = 168.2906 + 232.2364 * isF1 + 5.3574 * cl128 +
              1.4243 * ge32 * cl128 + 0.5777 * rowsD + 1.9051 * np2 * cl128 +
              12.4825 * spill32 + 1.0807 * frSp;
  } else if (s.elementBytes == 2) {
    perTile = f1f2_load_detail::p56W4Fp16PerTileCycles(s.rows, rowB, factor);
  } else {
    const double bigTileRows = (kb >= 32.0) ? rowsD : 0.0;
    const double pow2Fr1024 =
        (1.0 - np2) * std::max(0.0, fD * rowsD - 1024.0) * invF;
    const double pow2NarrowKb32 = (1.0 - np2) * ((rowB <= 128) ? 1.0 : 0.0) *
                                  std::max(0.0, fKb - 32.0) * invF;
    const double pow2WideKb64 = (1.0 - np2) * ((rowB >= 256) ? 1.0 : 0.0) *
                                std::max(0.0, fKb - 64.0) * invF;
    const double pow2WideF8Kb32 = (1.0 - np2) *
                                  ((rowB >= 256 && factor >= 8) ? 1.0 : 0.0) *
                                  std::max(0.0, fKb - 32.0) * invF;
    perTile = 240.5569 * invF + 10.3662 * invF * np2 * cl128 +
              30.2990 * invF * kb + 7.0606 * cl128 + 14.1488 * bigTileRows +
              6.4174 * pow2Fr1024 + 148.5221 * pow2NarrowKb32 +
              55.7369 * pow2WideKb64 + 13.2304 * pow2WideF8Kb32;
  }
  const double alpha =
      f1f2_load_detail::hbmContentionScale(s.activeVectorCores);
  return std::max(1.0, fD * std::max(1.0, alpha * perTile));
}

} // namespace mlir::ascend::simt_segments

#endif
