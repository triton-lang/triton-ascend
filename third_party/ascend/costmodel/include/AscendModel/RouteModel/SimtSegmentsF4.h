// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef ASCENDMODEL_SIMT_SEGMENTS_F4_H
#define ASCENDMODEL_SIMT_SEGMENTS_F4_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>

namespace mlir::ascend::simt_segments {

struct F4SegmentsShape {
  int64_t rows;
  int64_t columns;
  int64_t activeRows;
  int64_t activeColumns;
  int64_t rowPitch;
  int64_t elementBytes;
};

inline bool supportsF4Warps(unsigned warps) {
  return warps >= 1 && warps <= 16 && (warps & (warps - 1)) == 0;
}

namespace f4_detail {

inline int64_t ceilDiv(int64_t value, int64_t divisor) {
  return (value + divisor - 1) / divisor;
}

inline bool isLegalShape(const F4SegmentsShape &s, unsigned warps) {
  if (!supportsF4Warps(warps) ||
      (s.elementBytes != 1 && s.elementBytes != 2 && s.elementBytes != 4 &&
       s.elementBytes != 8) ||
      s.rows <= 0 || s.columns <= 0 || s.activeRows <= 0 ||
      s.activeRows > s.rows || s.activeColumns <= 0 ||
      s.activeColumns > s.columns || s.rowPitch < s.columns)
    return false;
  const int64_t elems = s.rows * s.columns;
  return elems >= 32 && elems * s.elementBytes <= 16384;
}

} // namespace f4_detail

// Frozen F4 full-group Rank-2 Segments Load formula (v7; independent blind
// DEV_v7 MAPE = 9.26%, Median = 6.94% across 240/240 inputs @ 1650 MHz).
// Returns SYS1000 profile cycles per full F4 group target Stage.
inline double fittedF4LoadSystemCycles(const F4SegmentsShape &s,
                                       unsigned warps) {
  if (!f4_detail::isLegalShape(s, warps))
    return std::numeric_limits<double>::quiet_NaN();

  const int64_t eb = s.elementBytes, W = warps, C = s.columns, H = s.activeRows,
                K = s.activeColumns, nThr = W * 32;
  const double rpi = double(nThr) / C;
  const int64_t clPerRow = f4_detail::ceilDiv(K * eb, 128);
  const double rowCl128 = double(H * clPerRow);
  const double bytesKb = double(4 * H * K * eb) / 1024.0;
  const double colDiv = (K < C && (K % 32) != 0) ? 1.0 : 0.0;

  double igMiss = 0.0, igHit = 0.0;
  if (rpi < 1.0) {
    const int64_t igTot = H * f4_detail::ceilDiv(K, nThr);
    const int64_t missInt = std::min(igTot, H * clPerRow);
    igMiss = double(missInt);
    igHit = double(std::max<int64_t>(0, igTot - missInt));
  } else {
    igMiss = std::ceil(double(H) / rpi);
  }

  double cycles = 0.0;
  if (W <= 4) {
    static constexpr double kLowW[3][6] = {
        {0.0, 114.97002663821779, 11.230634314166435, 6.808805386477646,
         8.590347340653636, 14.393391644266263},
        {7.439155213387854, 103.129907378534, 15.344228460261842,
         5.217637784703568, 18.76528396966687, 17.39575691161132},
        {10.66700545917832, 101.92345328236448, 0.0, 7.015936159093849,
         1.1351628914707812, 11.464428623268894}};
    const double *w = kLowW[W == 1 ? 0 : (W == 2 ? 1 : 2)];
    cycles = w[0] + w[1] * igMiss + w[2] * igHit + w[3] * rowCl128 +
             w[4] * bytesKb + w[5] * colDiv;
  } else if (W == 8) {
    const double isU8 = eb == 1 ? 1.0 : 0.0, isGe2 = eb >= 2 ? 1.0 : 0.0;
    cycles = (107.95644865295071 + 30.377053925781105 * igMiss) * isU8 +
             (66.3067703891165 + 65.29662073629903 * igMiss) * isGe2 +
             2.4248451918109786 * rowCl128 + 8.322592432810229 * bytesKb;
  } else {
    const double isU8 = eb == 1 ? 1.0 : 0.0, isGe2 = eb >= 2 ? 1.0 : 0.0;
    const double ex = std::max(0.0, rowCl128 - 32.0);
    const double conf2k =
        (s.rowPitch * eb == 2048 && rpi >= 2.0) ? double(H) : 0.0;
    cycles = 46.828062492430334 * isU8 + 103.44491779727225 * isGe2 +
             2.857483705057923 * rowCl128 + 4.748175978134238 * ex +
             5.634994612452033 * bytesKb +
             5.740430945416872 * (double(H) * ex / 64.0) +
             20.463300648490293 * (C < 32 ? colDiv : 0.0) +
             9.564406350942866 * conf2k;
  }
  return std::max(1.0, cycles);
}

// Frozen F4 full-group Rank-2 Segments Store formula (v6 / v10.4; 10-fold LBO
// = 13.32%, independent blind DEV_v6 MAPE = 13.16%, Median = 8.95% across
// 240/240 inputs @ 1650 MHz). Returns SYS1000 profile cycles per full F4 group
// target Stage. When disableConf2kMultiBlock is true and physicalBlocks >= 2,
// routes sb==2048 to the normal waf_fullcl/write_alloc_partial branch per
// B=1,2,4,8 hardware calibration.
inline double fittedF4StoreSystemCycles(const F4SegmentsShape &s,
                                        unsigned warps,
                                        int64_t physicalBlocks = 1,
                                        bool disableConf2kMultiBlock = false) {
  if (!f4_detail::isLegalShape(s, warps) || physicalBlocks <= 0)
    return std::numeric_limits<double>::quiet_NaN();

  const int64_t eb = s.elementBytes, W = warps, R = s.rows, C = s.columns,
                H = s.activeRows, K = s.activeColumns, sb = s.rowPitch * eb,
                nThr = W * 32,
                ign = std::max<int64_t>(1, f4_detail::ceilDiv(R * C, nThr));
  const double rpi = double(nThr) / C, ipr = double(C) / nThr;

  int64_t iga = 1, tgap = 0, mgap = 0;
  if (rpi < 1.0) {
    const int64_t iprI = std::llround(ipr), kIgs = f4_detail::ceilDiv(K, nThr);
    iga = H * kIgs;
    tgap = std::max<int64_t>(0, ign - ((H - 1) * iprI + kIgs));
    mgap = std::max<int64_t>(0, (H - 1) * (iprI - kIgs));
  } else {
    iga = std::max<int64_t>(1, int64_t(std::ceil(double(H) / rpi)));
    tgap = std::max<int64_t>(0, ign - iga);
  }
  const double extraFrac =
      (rpi < 1.0 && K < C && (K % 32) == 0 && (K % nThr) != 0)
          ? (1.0 - double(K % nThr) / nThr)
          : 0.0;
  const double tgapF = double(tgap) + extraFrac;

  const int64_t wEff =
      std::min<int64_t>(W, std::max<int64_t>(1, (R * C + 31) / 32));
  const double wea = std::min(double(W), std::max(1.0, double(H * K) / 32.0));
  const double hpw = double(H) / wEff, actF = double(H * K) / (R * C),
               rowF = double(H) / R;
  const int64_t cprCl = f4_detail::ceilDiv(C * eb, 64),
                acpr = f4_detail::ceilDiv(K * eb, 64);
  const double actCl = double(H * acpr), totCl = double(R * cprCl),
               nWs = double(R * C) / 32.0;
  const double colMasked = K < C ? 1.0 : 0.0;
  const double colD = (K < C && (K % 32) != 0) ? 1.0 : 0.0;
  const double ptcl = (K < C && (K * eb) % 64 != 0) ? 1.0 : 0.0;
  const double ptcl128 =
      (K < C && (K * eb) % 64 == 0 && (K * eb) % 128 != 0) ? 1.0 : 0.0;

  const bool conf2kRaw =
      (sb == 2048) && ((rpi >= 2.0 && R >= 16) || (rpi >= 8.0 && R >= 8) ||
                       (rpi >= 1.0 && R >= 32));
  if (conf2kRaw && !(disableConf2kMultiBlock && physicalBlocks >= 2)) {
    const double egC = (R <= 32 && rpi <= 2.0)
                           ? std::exp(-0.30 * std::pow(double(W), 0.35) * tgap)
                       : (R <= 32 && rpi <= 8.0) ? std::exp(-0.05 * tgap)
                                                 : 1.0;
    const double den = std::pow(double(acpr), 0.25);
    constexpr double bC2k[4] = {203.7655065054816, 67.26657467036898,
                                84.81087513110778, 8.03324641607103};
    return std::max(
        1.0, bC2k[0] + bC2k[1] * (std::max(0.0, double(H) - 2.0) * egC / den) +
                 bC2k[2] * (std::max(0.0, double(H) - 10.0) *
                            (rpi >= 8.0 ? 1.0 : 0.0) * egC / den) +
                 bC2k[3] *
                     (double(H) * colMasked * ptcl * (cprCl >= 2 ? 1.0 : 0.0)));
  }

  const bool wafBool = (eb >= 4 && C * eb >= 128);
  const double isWaf = wafBool ? 1.0 : 0.0, isWa = 1.0 - isWaf;
  const double sat = std::max(0.0, actCl - 64.0) / 64.0;
  const double drop = W == 16
                          ? (colD < 0.5 ? (1.0 - actF) : (0.50 * (1.0 - rowF)))
                      : W == 8 ? (colD < 0.5 ? (0.55 * (1.0 - actF)) : 0.0)
                               : ((K < C && colD < 0.5 && ptcl < 0.5)
                                      ? (0.35 * (1.0 - double(K) / C))
                                      : 0.0);

  const int64_t g2k = std::gcd(sb, int64_t(2048));
  const double c2kMild =
      (sb == 2048 && rpi >= 0.5)
          ? (std::max(0.0, double(H) - 2.0) / std::sqrt(acpr))
          : 0.0;
  const double c2set =
      (sb < 4096 && g2k == 1024 && rpi >= 0.5)
          ? (std::max(0.0, double(H) - 2.0) *
             std::pow(std::min(rpi, 16.0), 0.45) / std::sqrt(acpr))
          : 0.0;
  double cSub4k = 0.0;
  if (sb >= 512 && sb < 4096 && sb != 2048 && (sb % 256) == 0 && rpi >= 0.5) {
    const double tri2k = std::min(double(sb) / 2048.0, 2048.0 / sb);
    cSub4k = std::max(0.0, double(H) - 4.0) * (tri2k * tri2k) *
             std::pow(std::min(rpi, 16.0), 0.35);
  }

  const double weaHi = std::max(0.0, wea - 4.0) / 12.0;
  const double weaMr = weaHi * (rpi >= 2.0 ? 1.0 : 0.0);
  const double wafBwLin = isWaf * std::max(0.0, actCl - 64.0) / 64.0;
  double wafBwR16 = 0.0;
  if (wafBool && (actCl > 64.0 || (ign >= 16 && R >= 16))) {
    const double exEff =
        (ign >= 16 && R >= 16)
            ? ((std::max(0.0, totCl - 64.0) / 64.0) * (0.60 + 0.40 * actF))
            : (std::max(0.0, actCl - 64.0) / 64.0);
    const double rFrac = std::min(double(R), 16.0) / 16.0;
    wafBwR16 =
        exEff * (rFrac * rFrac) * (nWs / 64.0) * std::pow(wEff / 4.0, 0.20);
  }
  const double fWideSpill = isWaf * (std::max(0.0, totCl - 64.0) / 64.0) *
                            ((C >= 256 && ign >= 16) ? 1.0 : 0.0) * actF;
  const double subword = eb <= 2 ? 1.0 : 0.0;
  const double unaligned4 = ((K * eb) % 4 != 0) ? 1.0 : 0.0;
  const double isWideCl = (C * eb >= 128 && rpi < 1.0) ? 1.0 : 0.0;
  const double hiWAcl =
      (std::max(0.0, double(W) - 4.0) / 12.0) * (std::min(actCl, 64.0) / 64.0);
  const double waBwNws = isWa * (std::max(0.0, nWs - 64.0) / 32.0) *
                         (ign >= 32 ? 1.0 : 0.15) * (0.70 + 0.30 * actF) *
                         std::min(1.0, actCl / 64.0) * std::exp(-0.10 * mgap);
  const double waBwH32 =
      isWa * (std::max(0.0, double(H) - 32.0) / 32.0) * (0.4 + 0.6 * weaHi);

  const double tFloor =
      3.7866316750626314 * (double(iga) * (eb >= 2 ? 1.0 : 0.0)) +
      2.946816936732635 * (double(iga) * (eb == 1 ? 1.0 : 0.0)) +
      5.058898921331176 * (double(iga) * ((eb >= 4 && !wafBool) ? 1.0 : 0.0)) +
      6.623232653490014 * (hpw * colD * isWaf) +
      4.130397036860774 * (hpw * colD * isWa);
  const double tdRaw =
      162.47866872733834 * isWaf + 50.81846851823698 * (isWaf * weaMr) +
      127.15978594238379 *
          (isWaf * (eb == 8 ? 1.0 : 0.0) * weaHi * (0.25 + 0.75 * rowF)) +
      51.52083667904996 * (isWaf * (rpi >= 1.0 ? 1.0 : 0.0)) +
      101.41685205194297 * (isWaf * ptcl) +
      2.1993715709086126 * (isWaf * ptcl * H) +
      20.727927859736386 * (isWaf * (H >= 12 ? 1.0 : 0.0)) +
      70.659019340828 * hiWAcl + 275.238578802748 * isWa +
      40.802819783241844 * (isWa * (1.0 - isWideCl)) +
      31.046437744233607 * (isWa * ((W >= 4 && isWideCl > 0.5) ? 1.0 : 0.0)) +
      44.289726705599875 *
          (isWa * ((rpi >= 1.0 && eb >= 2 && W >= 2) ? 1.0 : 0.0)) +
      2.3208750440827757 * (isWa * colD * subword * H) +
      11.91203726684577 *
          (isWa * colD * unaligned4 * H * std::pow(wea, 0.4) / 4.0) +
      31.663653379705902 * (isWaf * ptcl128) +
      9.787450959813043 * (isWaf * ptcl128 * H) +
      36.082064285242076 * (isWa * (std::min(actCl, 64.0) / 64.0)) +
      21.863055771480894 * (isWa * ((rpi >= 1.0 && eb >= 2) ? 1.0 : 0.0) *
                            (std::min(double(R), 16.0) / 16.0)) +
      38.464283629841376 * (isWaf * ((eb == 8 && rpi >= 1.0) ? 1.0 : 0.0) *
                            (std::min(actCl, 64.0) / 64.0));
  const double tBw = 41.74724617950659 * wafBwLin +
                     195.59648159794224 * wafBwR16 +
                     253.08183658678286 * fWideSpill +
                     216.73061386943627 * waBwNws + 64.87764242005525 * waBwH32;
  const double tCf = 2.245890141726508 * c2set + 7.224443532937527 * c2kMild +
                     13.35318436162617 * cSub4k;
  const double td = tdRaw * (1.0 - 0.21672984501795886 * drop);
  const double th = std::max(
      10.0, 36.099126952038304 +
                20.17635068758748 * (std::max(0.0, double(W) - 4.0) / 4.0) +
                13.061840721610142 * (rpi >= 0.5 ? 1.0 : 0.0) +
                5.690509050873879 * std::log2(std::max(1.0, rpi)));
  const double tgpEff = W >= 16 ? std::sqrt(std::max(0.0, tgapF)) : tgapF;
  const double diff = td - th / (1.0 + 3.4313710314945345 * sat) *
                               (tgpEff + 0.059805072136109694 * mgap);
  const double rem =
      diff * 2.0 > 40.0
          ? diff
          : 0.5 * std::log1p(std::exp(std::clamp(diff * 2.0, -40.0, 40.0)));
  const double cSer = (wafBool || W == 1) ? 1.0 : 0.0;
  return std::max(1.0, cSer * (tFloor + rem) +
                           (1.0 - cSer) * std::max(tFloor, rem) + tBw + tCf);
}

} // namespace mlir::ascend::simt_segments

#endif // ASCENDMODEL_SIMT_SEGMENTS_F4_H
