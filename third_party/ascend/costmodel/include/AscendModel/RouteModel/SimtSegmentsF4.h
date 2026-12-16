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

// Legal F4 warp domain: W in {1, 2, 4, 8, 16}. W=32 and W=64 exceed the
// hardware 2048-thread launch bound (4*32*W = 4096/8192 > 2048).
inline bool supportsF4Warps(unsigned warps) {
  return warps == 1 || warps == 2 || warps == 4 || warps == 8 || warps == 16;
}

namespace f4_detail {

inline int64_t ceilDiv(int64_t value, int64_t divisor) {
  return (value + divisor - 1) / divisor;
}

inline bool isLegalShape(const F4SegmentsShape &s, unsigned warps) {
  if (!supportsF4Warps(warps))
    return false;
  if (s.elementBytes != 1 && s.elementBytes != 2 && s.elementBytes != 4 &&
      s.elementBytes != 8)
    return false;
  if (s.rows <= 0 || s.columns <= 0 || s.activeRows <= 0 ||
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

  const int64_t eb = s.elementBytes;
  const int64_t W = static_cast<int64_t>(warps);
  const int64_t C = s.columns;
  const int64_t H = s.activeRows;
  const int64_t K = s.activeColumns;
  const int64_t nThr = W * 32;
  const double rpi = static_cast<double>(nThr) / static_cast<double>(C);
  const int64_t clPerRow = f4_detail::ceilDiv(K * eb, 128);
  const double rowCl128 = static_cast<double>(H * clPerRow);
  const double bytesKb = static_cast<double>(4 * H * K * eb) / 1024.0;
  const double colDiv = (K < C && (K % 32) != 0) ? 1.0 : 0.0;
  const int64_t sb = s.rowPitch * eb;

  double igMiss = 0.0;
  double igHit = 0.0;
  if (rpi < 1.0) {
    const int64_t igTot = H * f4_detail::ceilDiv(K, nThr);
    const int64_t missInt = std::min(igTot, H * clPerRow);
    igMiss = static_cast<double>(missInt);
    igHit = static_cast<double>(std::max<int64_t>(0, igTot - missInt));
  } else {
    igMiss = std::ceil(static_cast<double>(H) / rpi);
    igHit = 0.0;
  }

  double cycles = 0.0;
  if (W == 1) {
    constexpr double w[6] = {0.0,
                             114.97002663821779,
                             11.230634314166435,
                             6.808805386477646,
                             8.590347340653636,
                             14.393391644266263};
    cycles = w[0] + w[1] * igMiss + w[2] * igHit + w[3] * rowCl128 +
             w[4] * bytesKb + w[5] * colDiv;
  } else if (W == 2) {
    constexpr double w[6] = {7.439155213387854,  103.129907378534,
                             15.344228460261842, 5.217637784703568,
                             18.76528396966687,  17.39575691161132};
    cycles = w[0] + w[1] * igMiss + w[2] * igHit + w[3] * rowCl128 +
             w[4] * bytesKb + w[5] * colDiv;
  } else if (W == 4) {
    constexpr double w[6] = {
        10.66700545917832, 101.92345328236448, 0.0,
        7.015936159093849, 1.1351628914707812, 11.464428623268894};
    cycles = w[0] + w[1] * igMiss + w[2] * igHit + w[3] * rowCl128 +
             w[4] * bytesKb + w[5] * colDiv;
  } else if (W == 8) {
    constexpr double w[7] = {107.95644865295071,
                             66.3067703891165,
                             30.377053925781105,
                             65.29662073629903,
                             2.4248451918109786,
                             8.322592432810229,
                             0.0};
    const double isU8 = (eb == 1) ? 1.0 : 0.0;
    const double isGe2 = (eb >= 2) ? 1.0 : 0.0;
    cycles = w[0] * isU8 + w[1] * isGe2 + w[2] * isU8 * igMiss +
             w[3] * isGe2 * igMiss + w[4] * rowCl128 + w[5] * bytesKb +
             w[6] * colDiv;
  } else {
    constexpr double w[8] = {46.828062492430334, 103.44491779727225,
                             2.857483705057923,  4.748175978134238,
                             5.634994612452033,  5.740430945416872,
                             20.463300648490293, 9.564406350942866};
    const double isU8 = (eb == 1) ? 1.0 : 0.0;
    const double isGe2 = (eb >= 2) ? 1.0 : 0.0;
    const double ex = std::max(0.0, rowCl128 - 32.0);
    const double wDivNarrow = (C < 32) ? colDiv : 0.0;
    const double conf2k =
        (sb == 2048 && rpi >= 2.0) ? static_cast<double>(H) : 0.0;
    cycles = w[0] * isU8 + w[1] * isGe2 + w[2] * rowCl128 + w[3] * ex +
             w[4] * bytesKb + w[5] * (static_cast<double>(H) * ex / 64.0) +
             w[6] * wDivNarrow + w[7] * conf2k;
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

  const int64_t eb = s.elementBytes;
  const int64_t W = static_cast<int64_t>(warps);
  const int64_t R = s.rows;
  const int64_t C = s.columns;
  const int64_t H = s.activeRows;
  const int64_t K = s.activeColumns;
  const int64_t sb = s.rowPitch * eb;
  const int64_t nThr = W * 32;
  const int64_t ign = std::max<int64_t>(1, f4_detail::ceilDiv(R * C, nThr));
  const double rpi = static_cast<double>(nThr) / static_cast<double>(C);
  const double ipr = static_cast<double>(C) / static_cast<double>(nThr);

  int64_t iga = 1;
  int64_t tgap = 0;
  int64_t mgap = 0;
  if (rpi < 1.0) {
    const int64_t iprI = static_cast<int64_t>(std::llround(ipr));
    const int64_t kIgs = f4_detail::ceilDiv(K, nThr);
    iga = H * kIgs;
    const int64_t lastAct = (H - 1) * iprI + kIgs;
    tgap = std::max<int64_t>(0, ign - lastAct);
    mgap = std::max<int64_t>(0, (H - 1) * (iprI - kIgs));
  } else {
    iga = std::max<int64_t>(
        1, static_cast<int64_t>(std::ceil(static_cast<double>(H) / rpi)));
    tgap = std::max<int64_t>(0, ign - iga);
    mgap = 0;
  }

  double extraFrac = 0.0;
  if (rpi < 1.0 && K < C && (K % 32) == 0 && (K % nThr) != 0)
    extraFrac = 1.0 - static_cast<double>(K % nThr) / static_cast<double>(nThr);
  const double tgapF = static_cast<double>(tgap) + extraFrac;

  const int64_t wEff =
      std::min<int64_t>(W, std::max<int64_t>(1, (R * C + 31) / 32));
  const double wea = std::min(static_cast<double>(W),
                              std::max(1.0, static_cast<double>(H * K) / 32.0));
  const double hpw = static_cast<double>(H) / static_cast<double>(wEff);
  const double actF = static_cast<double>(H * K) / static_cast<double>(R * C);
  const double rowF = static_cast<double>(H) / static_cast<double>(R);
  const int64_t cprCl = f4_detail::ceilDiv(C * eb, 64);
  const int64_t acpr = f4_detail::ceilDiv(K * eb, 64);
  const double actCl = static_cast<double>(H * acpr);
  const double totCl = static_cast<double>(R * cprCl);
  const double nWs = static_cast<double>(R * C) / 32.0;
  const double colMasked = (K < C) ? 1.0 : 0.0;
  const double colD = (K < C && (K % 32) != 0) ? 1.0 : 0.0;
  const double ptcl = (K < C && (K * eb) % 64 != 0) ? 1.0 : 0.0;
  const double ptcl128 =
      (K < C && (K * eb) % 64 == 0 && (K * eb) % 128 != 0) ? 1.0 : 0.0;

  const bool conf2kRaw =
      (sb == 2048) && ((rpi >= 2.0 && R >= 16) || (rpi >= 8.0 && R >= 8) ||
                       (rpi >= 1.0 && R >= 32));
  const bool isConf2k =
      conf2kRaw && !(disableConf2kMultiBlock && physicalBlocks >= 2);

  if (isConf2k) {
    double egC = 1.0;
    if (R <= 32 && rpi <= 2.0)
      egC = std::exp(-0.30 * std::pow(static_cast<double>(W), 0.35) *
                     static_cast<double>(tgap));
    else if (R <= 32 && rpi <= 8.0)
      egC = std::exp(-0.05 * static_cast<double>(tgap));
    const double den = std::pow(static_cast<double>(acpr), 0.25);
    constexpr double bC2k[4] = {203.7655065054816, 67.26657467036898,
                                84.81087513110778, 8.03324641607103};
    const double cycles =
        bC2k[0] +
        bC2k[1] * (std::max(0.0, static_cast<double>(H) - 2.0) * egC / den) +
        bC2k[2] * (std::max(0.0, static_cast<double>(H) - 10.0) *
                   (rpi >= 8.0 ? 1.0 : 0.0) * egC / den) +
        bC2k[3] * (static_cast<double>(H) * colMasked * ptcl *
                   (cprCl >= 2 ? 1.0 : 0.0));
    return std::max(1.0, cycles);
  }

  const bool wafBool = (eb >= 4 && C * eb >= 128);
  const double isWaf = wafBool ? 1.0 : 0.0;
  const double isWa = 1.0 - isWaf;
  const double sat = std::max(0.0, actCl - 64.0) / 64.0;

  double drop = 0.0;
  if (W == 16)
    drop = (colD < 0.5) ? (1.0 - actF) : (0.50 * (1.0 - rowF));
  else if (W == 8)
    drop = (colD < 0.5) ? (0.55 * (1.0 - actF)) : 0.0;
  else
    drop =
        (K < C && colD < 0.5 && ptcl < 0.5)
            ? (0.35 * (1.0 - static_cast<double>(K) / static_cast<double>(C)))
            : 0.0;

  const int64_t g2k = std::gcd(sb, static_cast<int64_t>(2048));
  const double c2kMild = (sb == 2048 && rpi >= 0.5)
                             ? (std::max(0.0, static_cast<double>(H) - 2.0) /
                                std::sqrt(static_cast<double>(acpr)))
                             : 0.0;
  const double c2set = (sb < 4096 && g2k == 1024 && rpi >= 0.5)
                           ? (std::max(0.0, static_cast<double>(H) - 2.0) *
                              std::pow(std::min(rpi, 16.0), 0.45) /
                              std::sqrt(static_cast<double>(acpr)))
                           : 0.0;
  double cSub4k = 0.0;
  if (sb >= 512 && sb < 4096 && sb != 2048 && (sb % 256) == 0 && rpi >= 0.5) {
    const double tri2k = std::min(static_cast<double>(sb) / 2048.0,
                                  2048.0 / static_cast<double>(sb));
    cSub4k = std::max(0.0, static_cast<double>(H) - 4.0) * (tri2k * tri2k) *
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
    const double rFrac = std::min(static_cast<double>(R), 16.0) / 16.0;
    wafBwR16 = exEff * (rFrac * rFrac) * (nWs / 64.0) *
               std::pow(static_cast<double>(wEff) / 4.0, 0.20);
  }
  const double fWideSpill = isWaf * (std::max(0.0, totCl - 64.0) / 64.0) *
                            ((C >= 256 && ign >= 16) ? 1.0 : 0.0) * actF;

  const double subword = (eb <= 2) ? 1.0 : 0.0;
  const double unaligned4 = ((K * eb) % 4 != 0) ? 1.0 : 0.0;
  const double isWideCl = (C * eb >= 128 && rpi < 1.0) ? 1.0 : 0.0;
  const double hiWAcl = (std::max(0.0, static_cast<double>(W) - 4.0) / 12.0) *
                        (std::min(actCl, 64.0) / 64.0);

  const double mgRel = std::exp(-0.10 * static_cast<double>(mgap));
  const double waBwNws = isWa * (std::max(0.0, nWs - 64.0) / 32.0) *
                         (ign >= 32 ? 1.0 : 0.15) * (0.70 + 0.30 * actF) *
                         std::min(1.0, actCl / 64.0) * mgRel;
  const double waBwH32 = isWa *
                         (std::max(0.0, static_cast<double>(H) - 32.0) / 32.0) *
                         (0.4 + 0.6 * weaHi);

  constexpr double bf[5] = {3.7866316750626314, 2.946816936732635,
                            5.058898921331176, 6.623232653490014,
                            4.130397036860774};
  const double tFloor =
      bf[0] * (static_cast<double>(iga) * (eb >= 2 ? 1.0 : 0.0)) +
      bf[1] * (static_cast<double>(iga) * (eb == 1 ? 1.0 : 0.0)) +
      bf[2] * (static_cast<double>(iga) * ((eb >= 4 && !wafBool) ? 1.0 : 0.0)) +
      bf[3] * (hpw * colD * isWaf) + bf[4] * (hpw * colD * isWa);

  constexpr double bd[19] = {
      162.47866872733834, 50.81846851823698,  127.15978594238379,
      51.52083667904996,  101.41685205194297, 2.1993715709086126,
      20.727927859736386, 70.659019340828,    275.238578802748,
      40.802819783241844, 31.046437744233607, 44.289726705599875,
      2.3208750440827757, 11.91203726684577,  31.663653379705902,
      9.787450959813043,  36.082064285242076, 21.863055771480894,
      38.464283629841376};
  const double tdRaw =
      bd[0] * isWaf + bd[1] * (isWaf * weaMr) +
      bd[2] * (isWaf * (eb == 8 ? 1.0 : 0.0) * weaHi * (0.25 + 0.75 * rowF)) +
      bd[3] * (isWaf * (rpi >= 1.0 ? 1.0 : 0.0)) + bd[4] * (isWaf * ptcl) +
      bd[5] * (isWaf * ptcl * static_cast<double>(H)) +
      bd[6] * (isWaf * (H >= 12 ? 1.0 : 0.0)) + bd[7] * hiWAcl + bd[8] * isWa +
      bd[9] * (isWa * (1.0 - isWideCl)) +
      bd[10] * (isWa * ((W >= 4 && isWideCl > 0.5) ? 1.0 : 0.0)) +
      bd[11] * (isWa * ((rpi >= 1.0 && eb >= 2 && W >= 2) ? 1.0 : 0.0)) +
      bd[12] * (isWa * colD * subword * static_cast<double>(H)) +
      bd[13] * (isWa * colD * unaligned4 * static_cast<double>(H) *
                std::pow(wea, 0.4) / 4.0) +
      bd[14] * (isWaf * ptcl128) +
      bd[15] * (isWaf * ptcl128 * static_cast<double>(H)) +
      bd[16] * (isWa * (std::min(actCl, 64.0) / 64.0)) +
      bd[17] * (isWa * ((rpi >= 1.0 && eb >= 2) ? 1.0 : 0.0) *
                (std::min(static_cast<double>(R), 16.0) / 16.0)) +
      bd[18] * (isWaf * ((eb == 8 && rpi >= 1.0) ? 1.0 : 0.0) *
                (std::min(actCl, 64.0) / 64.0));

  constexpr double bbw[5] = {41.74724617950659, 195.59648159794224,
                             253.08183658678286, 216.73061386943627,
                             64.87764242005525};
  const double tBw = bbw[0] * wafBwLin + bbw[1] * wafBwR16 +
                     bbw[2] * fWideSpill + bbw[3] * waBwNws + bbw[4] * waBwH32;

  constexpr double bcf[3] = {2.245890141726508, 7.224443532937527,
                             13.35318436162617};
  const double tCf = bcf[0] * c2set + bcf[1] * c2kMild + bcf[2] * cSub4k;

  constexpr double t0 = 36.099126952038304;
  constexpr double tWhi = 20.17635068758748;
  constexpr double tR05 = 13.061840721610142;
  constexpr double tRhi = 5.690509050873879;
  constexpr double kSat = 3.4313710314945345;
  constexpr double sm = 0.5;
  constexpr double cMg = 0.059805072136109694;
  constexpr double alphaHw = 0.21672984501795886;

  const double td = tdRaw * (1.0 - alphaHw * drop);
  const double wHi = std::max(0.0, static_cast<double>(W) - 4.0) / 4.0;
  const double lRhi = std::log2(std::max(1.0, rpi));
  const double th = std::max(
      10.0, t0 + tWhi * wHi + tR05 * (rpi >= 0.5 ? 1.0 : 0.0) + tRhi * lRhi);
  const double damp = 1.0 / (1.0 + kSat * sat);
  const double tgpEff = (W >= 16) ? std::sqrt(std::max(0.0, tgapF)) : tgapF;
  const double diff =
      td - th * damp * (tgpEff + cMg * static_cast<double>(mgap));
  const double u = std::clamp(diff / sm, -40.0, 40.0);
  const double rem = (diff / sm > 40.0) ? diff : (sm * std::log1p(std::exp(u)));

  const double cSer = (wafBool || W == 1) ? 1.0 : 0.0;
  const double cycles =
      cSer * (tFloor + rem) + (1.0 - cSer) * std::max(tFloor, rem) + tBw + tCf;
  return std::max(1.0, cycles);
}

} // namespace mlir::ascend::simt_segments

#endif // ASCENDMODEL_SIMT_SEGMENTS_F4_H
