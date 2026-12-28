//===- StridedMemoryCostModel.cpp - Unified strided load/store model ------===//

#include "AscendModel/RouteModel/Models/StridedMemoryCostModel.h"
#include "AscendModel/RouteModel/StageCostModels.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace mlir::ascend {

namespace {

static double readNumberOr(const llvm::json::Object &obj, llvm::StringRef key,
                           double fallback) {
  if (auto v = obj.getNumber(key))
    return *v;
  return fallback;
}

static int64_t readIntOr(const llvm::json::Object &obj, llvm::StringRef key,
                         int64_t fallback) {
  if (auto v = obj.getInteger(key))
    return *v;
  if (auto v = obj.getNumber(key))
    return static_cast<int64_t>(std::llround(*v));
  return fallback;
}

static void readArray3(const llvm::json::Object &obj, llvm::StringRef key,
                       std::array<double, 3> &dst) {
  const auto *arr = obj.getArray(key);
  if (!arr || arr->size() < 3)
    return;
  for (size_t i = 0; i < 3; ++i) {
    if (auto v = (*arr)[i].getAsNumber())
      dst[i] = *v;
  }
}

static int vecIdxFromBytes(int64_t vBytes) {
  if (vBytes <= 1)
    return 0;
  if (vBytes <= 2)
    return 1;
  return 2;
}

struct SingleOpEval {
  double tIterUs = 0.0;
  double l128 = 0.0;
  double simd1DIsb = 0.0;
  double runBytes = 0.0;
  double hotCrossbarLatUs = 0.0;
  double hotCongAt56 = 0.0;
  bool isSimdScalar = false;
  bool isMode1StoreSerial = false;
  double simtLoadPipeUs = 0.0;
};

static double
evalSimdScalar2DColdUs(const StridedMemoryParameters::SimdParams &sd, bool isSt,
                       int64_t gmRows, int64_t gmCols) {
  const auto &p = isSt ? sd.scalar2DStore : sd.scalar2DLoad;
  if (!isSt) {
    return p.tIterUs +
           (p.cRowNs * gmRows + p.cElLoNs * gmRows * gmCols +
            p.cElHiNs * gmRows * std::max<int64_t>(0, gmCols - 16)) *
               1e-3;
  }
  return p.tIterUs +
         (p.cRowNs * gmRows +
          p.cElLoNs * gmRows * std::min<int64_t>(gmCols, 2) +
          p.cElMidNs * gmRows *
              std::min<int64_t>(std::max<int64_t>(0, gmCols - 2), 10) +
          p.cElHiNs * gmRows * std::max<int64_t>(0, gmCols - 12)) *
             1e-3;
}

static SingleOpEval
evalSimd1DMicroDmaUs(const StridedMemoryParameters::SimdParams &sd, bool isSt,
                     bool isDiscreteMask, int64_t numElems, int64_t eb,
                     int64_t isb, double l128, bool isCold) {
  SingleOpEval out;
  const auto &p = isSt ? sd.elem1DStore : sd.elem1DLoad;
  const auto &dr = sd.discreteRmwStore;
  const double knee = std::max(1.0, p.confKneeB);
  const double isbD = std::max(1.0, static_cast<double>(isb));
  double t = 0.0;
  if (!isSt && p.cScL128Ns > 0.0) {
    // Sub-32B UB buffer falls back to PIPE_S scalar load; >=32B uses micro-DMA
    // roofline max(c_iter, c_lat2 + N*(c_burst + c_conf/min(isb, knee))).
    if (numElems * eb < 32) {
      t = (p.cScLatUs + p.cScL128Ns * 1e-3 * l128) *
          (isCold ? 1.0 : p.hotScale);
    } else {
      const double dmaBody = static_cast<double>(numElems) *
                             (p.cBurstNs + p.cConfNsB / std::min(isbD, knee)) *
                             1e-3;
      const double bodyHotScale = (isb < 32) ? 0.93 : p.hotScale;
      const double latScale = isCold ? 1.0 : 0.27;
      t = std::max(p.cIterUs * latScale,
                   p.cLat2Us * latScale +
                       dmaBody * (isCold ? 1.0 : bodyHotScale));
    }
  } else {
    const double dHead = std::min(static_cast<double>(numElems), knee / isbD);
    const double remN = std::max(0.0, static_cast<double>(numElems) - dHead);
    const double confTerm = p.cConfNsB * 1e-3 * (remN / std::min(isbD, knee));
    const double dmaBody = p.cHeadNs * 1e-3 * dHead + p.cBurstNs * 1e-3 * remN +
                           p.cL128Ns * 1e-3 * l128;
    const double bodyHotScale =
        (!isSt && isb < 32) ? 1.0 : ((isSt && isb >= 32) ? 0.65 : p.hotScale);
    const double latScale = isCold ? 1.0 : (isSt ? bodyHotScale : 0.27);
    t = p.cIterUs * latScale +
        (dmaBody + confTerm) * (isCold ? 1.0 : bodyHotScale);
  }
  double outL128 = l128;
  if (isDiscreteMask) {
    if (isSt) {
      t = dr.elem1DStoreMult * t +
          (isCold ? dr.elem1DStoreColdLockUs : dr.elem1DStoreHotLockUs);
      outL128 = 2.0 * l128;
    } else {
      t += dr.loadVselUsPer1kElem * (static_cast<double>(numElems) / 1024.0);
    }
  }
  out.tIterUs = t;
  out.l128 = outL128;
  out.simd1DIsb = isbD;
  return out;
}

static SingleOpEval
evalSimdRow2DBodyUs(const StridedMemoryParameters::SimdParams &sd,
                    const StridedOpDesc &op, int64_t eb, bool isCold) {
  SingleOpEval out;
  const bool isSt = op.isStore;
  const auto &dr = sd.discreteRmwStore;
  const int64_t R = std::max<int64_t>(1, op.R);
  const int64_t cEff = std::max<int64_t>(1, op.cEff);
  const int64_t BN = std::max<int64_t>(cEff, op.BN);
  const int64_t RS = std::max<int64_t>(1, op.RS);
  const int64_t gmRows = op.colMajor ? cEff : R;
  const int64_t gmCols = op.colMajor ? R : cEff;
  const int64_t ubCols = op.colMajor ? R : BN;
  const int64_t runB = gmCols * eb;
  const int64_t pitchB = RS * eb;
  const int64_t gapB = std::max<int64_t>(0, pitchB - runB);
  const int64_t ubStrideB = ubCols * eb;
  const double l128 =
      StridedMemoryCostModel::exactLines2D(gmRows, runB, pitchB);
  out.runBytes = static_cast<double>(runB);

  // 3D+ non-innermost unit-stride SIMD Load lowers to ND_DMA_OUT_TO_UB with
  // UB-padded scattered inner elements (cal_s8: 7.50 ns * (D0*D1), cold==hot).
  if (!isSt && op.ndDmaNonInnerLoadOuterCount > 0) {
    out.tIterUs = sd.ndDmaNonInnerLoadUsPerSlice *
                  static_cast<double>(op.ndDmaNonInnerLoadOuterCount);
    out.l128 = l128;
    return out;
  }

  if (ubCols == 1) {
    out = evalSimd1DMicroDmaUs(sd, isSt, op.isDiscreteMask, gmRows, eb,
                               std::max<int64_t>(1, pitchB), l128, isCold);
    out.runBytes = static_cast<double>(runB);
    return out;
  }

  if (ubStrideB % 32 != 0) {
    if (isSt && op.isDiscreteMask) {
      // UB-unaligned 2D discrete-mask store falls back to scalar-loop RMW
      // (cal_s10 P3_2d_un_st_disc: ~50 ns/elem <=8 cols, ~73 ns/elem >8 cols).
      double t = 0.0;
      if (!isCold) {
        t = dr.scalar2DHotLockUs +
            static_cast<double>(gmRows) *
                (dr.scalar2DHotLoNs * std::min<int64_t>(gmCols, 8) +
                 dr.scalar2DHotHiNs * std::max<int64_t>(0, gmCols - 8)) *
                1e-3;
      } else {
        t = dr.scalar2DColdLockUs +
            evalSimdScalar2DColdUs(sd, /*isSt=*/false, gmRows, gmCols) +
            evalSimdScalar2DColdUs(sd, /*isSt=*/true, gmRows, gmCols);
      }
      out.tIterUs = t;
      out.l128 = 2.0 * l128;
      out.isSimdScalar = true;
      return out;
    }
    double t = 0.0;
    if (!isCold) {
      if (!isSt) {
        const auto &ph = sd.scalar2DLoadHot;
        t = static_cast<double>(gmRows) *
            (ph.cRowNs + ph.cElNs * static_cast<double>(gmCols) +
             ph.cRunBNs * static_cast<double>(runB)) *
            1e-3;
      } else {
        const auto &ph = sd.scalar2DStoreHot;
        const int64_t c1 = std::min<int64_t>(gmCols, 2);
        const int64_t c2 =
            std::max<int64_t>(0, std::min<int64_t>(gmCols, 4) - 2);
        const int64_t c3 = std::max<int64_t>(0, gmCols - 4);
        t = static_cast<double>(gmRows) *
            (ph.cElLe2Ns * c1 + ph.cEl3To4Ns * c2 + ph.cElGt4Ns * c3) * 1e-3;
      }
    } else {
      t = evalSimdScalar2DColdUs(sd, isSt, gmRows, gmCols);
    }
    if (!isSt && op.isDiscreteMask)
      t += dr.loadVselUsPer1kElem *
           (static_cast<double>(gmRows * gmCols) / 1024.0);
    out.tIterUs = t;
    out.l128 = l128;
    out.isSimdScalar = true;
    return out;
  }

  // UB-32B aligned 2D DMA fast path
  if (isSt && op.isDiscreteMask) {
    const double sc = isCold ? 1.0 : dr.hotScale;
    out.tIterUs =
        (dr.tLatUs +
         dr.cUsPerKB * (static_cast<double>(gmRows * runB) / 1024.0)) *
        sc;
    out.l128 = 2.0 * l128;
    return out;
  }
  const double payKB = static_cast<double>(gmRows * runB) / 1024.0;
  const double isMaskedLd = (!isSt && op.masked && !op.isDiscreteMask &&
                             (op.cEff < op.BN || (op.hasScalarMaskOther &&
                                                  op.maskDependsOnInnerAxis)))
                                ? 1.0
                                : 0.0;
  const double discLoadVselUs =
      (!isSt && op.isDiscreteMask)
          ? (dr.loadVselUsPer1kElem * (static_cast<double>(R * BN) / 1024.0) +
             dr.loadVselUsPerKB * payKB)
          : 0.0;
  double transposeUs = 0.0;
  if (op.colMajor) {
    const double minLines = static_cast<double>(gmRows) *
                            std::ceil(static_cast<double>(runB) / 128.0);
    const double extraL128 = std::max(0.0, l128 - minLines);
    const double stMult = isSt ? 1.5 : 1.0;
    transposeUs = (sd.colMajorTranspose.c0Us +
                   sd.colMajorTranspose.cNsPerElem * 1e-3 *
                       static_cast<double>(R * cEff) +
                   sd.colMajorTranspose.cPayUsPerKB * payKB +
                   sd.colMajorTranspose.cXlineExtraL128Ns * 1e-3 * extraL128) *
                  stMult;
  }

  if (!isCold && !isSt) {
    // Dedicated L2-hot SIMD 2D DMA Load model (cal_s9 P3a + P2c):
    // Cross-line penalty fires on non-32B-aligned GM pitches (e.g. RS=129,
    // RS=200) or small sub-128B non-128B-aligned gaps, NOT on 32B-aligned
    // wide gaps (>= 128B).
    const auto &ph = sd.dma2DLoadHot;
    const double xlineHot =
        (!op.colMajor && gapB > 0 &&
         ((pitchB % 32) != 0 || (gapB < 128 && (pitchB % 128) != 0)))
            ? 1.0
            : 0.0;
    const double shortBurstXline =
        (!op.colMajor && !isMaskedLd && xlineHot == 0.0 && gapB > 0 &&
         runB <= 32 && (pitchB % 128) != 0)
            ? 0.035
            : 0.0;
    double t = ph.tLatUs + ph.cRowNs * 1e-3 * gmRows + ph.cPayUsPerKB * payKB +
               ph.cXlineUs * xlineHot + shortBurstXline +
               (ph.cMaskBaseUs + ph.cMaskRowNs * 1e-3 * gmRows +
                ph.cMaskPayUsPerKB * payKB) *
                   isMaskedLd;
    if (op.outerDescriptors > 1)
      t += static_cast<double>(op.outerDescriptors - 1) * 0.005;
    t += transposeUs + discLoadVselUs;
    out.tIterUs = t;
    out.hotCrossbarLatUs = ph.latG56Us;
    out.l128 = l128;
    return out;
  }

  const auto &p = isSt ? sd.dma2DStore : sd.dma2DLoad;
  const bool isContig2D = (gapB == 0);
  const double rEff = isContig2D ? 1.0 : static_cast<double>(gmRows);
  const double sub128Row = (isCold && !isContig2D && runB < 128) ? 1.0 : 0.0;
  const double isRfo =
      (isSt && !isContig2D)
          ? (isCold ? (runB < 128 ? 1.0 : 0.0) : (runB <= 32 ? 0.45 : 0.0))
          : 0.0;
  const double xlineFlag =
      (gapB > 0 && gapB < 128 && (pitchB % 128) != 0) ? 1.0 : 0.0;
  const double xlineInv = (xlineFlag > 0.0)
                              ? (1.0 / std::max(4.0, static_cast<double>(gapB)))
                              : 0.0;
  double body = (p.cRowNs + p.cRowSub128Ns * sub128Row) * 1e-3 * rEff +
                p.cPayUsPerKB * payKB + p.cRfoUs * isRfo +
                p.cXlineUs * xlineFlag + p.cXlineInvUsB * xlineInv +
                p.cMaskOtherUs * isMaskedLd +
                p.cMaskRowNs * 1e-3 * gmRows * isMaskedLd;
  if (isSt && !op.colMajor && gapB >= 128 && (pitchB % 32) != 0)
    body += sd.dma2DLoadHot.cXlineUs;
  if (op.outerDescriptors > 1)
    body += static_cast<double>(op.outerDescriptors - 1) * 0.005;
  const double sc = isCold ? 1.0 : p.hotScale;
  const double latSc = (isCold || !isSt) ? sc : 0.52;
  out.tIterUs = p.tLatUs * latSc + body * sc + transposeUs + discLoadVselUs;
  out.l128 = l128;
  return out;
}

static SingleOpEval
evalSimdSingleOpBodyUs(const StridedMemoryParameters &params,
                       const StridedOpDesc &op, int64_t eb, bool isCold) {
  SingleOpEval out;
  const bool isSt = op.isStore;
  const auto &sd = params.simd;
  const auto &dr = sd.discreteRmwStore;

  if (op.kind == StridedOpKind::Contig) {
    const double payKB = static_cast<double>(op.N * eb) / 1024.0;
    const double baseL128 = std::ceil(static_cast<double>(op.N * eb) / 128.0);
    if (isSt && op.isDiscreteMask) {
      out.tIterUs = isCold ? (dr.tLatUs + dr.cUsPerKB * payKB)
                           : (dr.hotContigLatUs + dr.hotContigUsPerKB * payKB);
      out.l128 = 2.0 * baseL128;
      out.runBytes = static_cast<double>(op.N * eb);
      return out;
    }
    if (!isCold && !isSt) {
      const auto &ph = sd.dma2DLoadHot;
      out.tIterUs = ph.tLatUs + ph.cPayUsPerKB * payKB;
      out.hotCrossbarLatUs = ph.latG56Us;
    } else {
      const auto &p = isSt ? sd.dma2DStore : sd.dma2DLoad;
      const double sc = isCold ? 1.0 : p.hotScale;
      const double latSc = (isCold || !isSt) ? sc : 0.52;
      out.tIterUs = p.tLatUs * latSc + p.cPayUsPerKB * payKB * sc;
    }
    if (!isSt && op.isDiscreteMask)
      out.tIterUs +=
          dr.loadVselUsPer1kElem * (static_cast<double>(op.N) / 1024.0) +
          dr.loadVselUsPerKB * payKB;
    out.l128 = baseL128;
    out.runBytes = static_cast<double>(op.N * eb);
    return out;
  }

  if (op.kind == StridedOpKind::ElemStrided1D) {
    const int64_t N = std::max<int64_t>(1, op.N);
    const int64_t S = std::max<int64_t>(1, op.S);
    const int64_t isb = S * eb;
    const double l128 = (op.l128Override > 0.0)
                            ? op.l128Override
                            : StridedMemoryCostModel::exactLines1D(N, isb);
    if (!isSt && S == 2 && op.staticInnerStride) {
      const auto &p = sd.s2DeinterleaveLoad;
      const double rowDescUs =
          (op.l128Override > 0.0)
              ? (sd.dma2DLoad.cRowNs * 1e-3 *
                 std::max(1.0, op.l128Override /
                                   std::max(1.0, std::ceil(2.0 * eb / 128.0))))
              : 0.0;
      double t = (isCold ? p.tLatUs : sd.dma2DLoadHot.tLatUs) +
                 (p.cUsPer2NKB * (2.0 * N * eb / 1024.0) +
                  std::min(rowDescUs, sd.dma2DLoad.cRowNs * 1e-3 *
                                          static_cast<double>(N))) *
                     (isCold ? 1.0 : p.hotScale);
      if (op.isDiscreteMask)
        t += dr.loadVselUsPer1kElem * (static_cast<double>(N) / 1024.0);
      if (!isCold)
        out.hotCrossbarLatUs = sd.dma2DLoadHot.latG56Us;
      out.tIterUs = t;
      out.l128 = l128;
      out.runBytes = static_cast<double>(2 * N * eb);
      return out;
    }
    if (isSt && op.pairedS2Interleave) {
      const auto &p = sd.s2InterleaveStore;
      const double pairKB = 2.0 * N * eb / 1024.0;
      double t = 0.0;
      if (isCold) {
        const double step = (2 * N * eb >= 1024) ? p.tGe1kStepUs : 0.0;
        t = p.tLatUs + step + p.cUsPer2NKB * pairKB;
      } else {
        // Proven on cal_s1 P3_inter_st hot rows: L2-hot interleaved store has
        // no cold HBM 1 KB write-allocate cliff; scales smoothly in pairKB.
        t = 0.86 * p.tLatUs + 1.50 * p.cUsPer2NKB * pairKB;
      }
      out.tIterUs = t;
      out.l128 = StridedMemoryCostModel::exactLines1D(2 * N, eb);
      out.runBytes = static_cast<double>(2 * N * eb);
      return out;
    }
    return evalSimd1DMicroDmaUs(sd, isSt, op.isDiscreteMask, N, eb, isb, l128,
                                isCold);
  }

  return evalSimdRow2DBodyUs(sd, op, eb, isCold);
}

static SingleOpEval
evalSimt1DBodyUs(const StridedMemoryParameters::SimtParams &st,
                 const StridedOpDesc &op, int64_t eb, double W, bool isCold) {
  SingleOpEval out;
  const int64_t N = std::max<int64_t>(1, op.N);
  const int64_t S = std::max<int64_t>(1, op.S);
  const int64_t isb = S * eb;
  const double l128 = (op.l128Override > 0.0)
                          ? op.l128Override
                          : StridedMemoryCostModel::exactLines1D(N, isb);
  if (op.isStore) {
    // Calibrated discrete-mask 1D store scaling: narrow (eb<=2B) incurs extra
    // masked STG overhead (1.18x), while wide (eb>=4B) drops inactive lines
    // faster (0.72x).
    const double discScale =
        op.isDiscreteMask ? ((eb <= 2) ? 1.18 : 0.72) : 1.0;
    if (!isCold) {
      const auto &ph = st.storeHot;
      const double cL = (eb <= 2) ? ph.c1DL128EbLe2Ns : ph.c1DL128EbGe4Ns;
      out.tIterUs = std::max(0.025, cL * 1e-3 * l128 * discScale);
      out.hotCongAt56 = ph.congAt56;
    } else {
      const auto &p = (eb <= 2) ? st.store1DEbLe2 : st.store1DEbGe4;
      out.tIterUs = std::max(p.cIterUs + p.cIssueNs * 1e-3 * N / W,
                             p.cL128Ns * 1e-3 * l128) *
                    discScale;
    }
    out.l128 = l128;
    return out;
  }
  const auto &p = st.load1D;
  double mwl = std::min(32.0, std::ceil(32.0 * isb / 128.0));
  if (op.dual2dMwl > mwl)
    mwl = op.dual2dMwl;
  // Exact cache lines per warp from total l128 / warps-of-elements (handles
  // both 1D and dual-axis 2D/3D where outer pitch splits warp lines).
  const double exactMwl =
      std::min(32.0, l128 / std::max(1.0, static_cast<double>(N) / 32.0));
  mwl = std::max(mwl, exactMwl);
  const double ept = static_cast<double>(N) / (32.0 * W);
  const double bpt = ept * eb;
  const double ex = p.spillBpt128 * std::max(0.0, bpt / 128.0 - 1.0) +
                    p.spillEpt32 * std::max(0.0, ept / 32.0 - 1.0);
  double t = 0.0;
  if (isCold) {
    const double wi = static_cast<double>(N) / 32.0;
    const double sat = std::min(1.0, std::max(0.0, ept - 1.0) / 2.0);
    const double cWi = (mwl <= 1.0 || mwl >= 32.0)
                           ? 0.0
                           : ((eb <= 2) ? p.cWiLe2Ns : p.cWiGe4Ns);
    const double tPipe = p.cL128Ns * 1e-3 * l128 + cWi * 1e-3 * wi * sat;
    const double tLatW =
        p.cBaseUs + p.cEptNs * 1e-3 * ept + p.cL128PerWNs * 1e-3 * (l128 / W);
    t = std::max(tPipe, tLatW) * (1.0 + ex);
    out.simtLoadPipeUs = tPipe;
  } else {
    const auto &ph = st.load1DHot;
    const double tPipe =
        ph.cL128Ns * 1e-3 * l128 + ph.cElemNs * 1e-3 * static_cast<double>(N) *
                                       (1.0 - 1.0 / (1.0 + mwl / 2.0));
    const double tLatW = ph.cBaseUs + ph.cMwlWUs * ept * std::log2(1.0 + mwl);
    t = std::max(tPipe, tLatW) * (1.0 + ex);
    out.hotCongAt56 = ph.congAt56;
    out.simtLoadPipeUs = tPipe;
  }
  out.tIterUs = t;
  out.l128 = l128;
  return out;
}

static SingleOpEval evalSimtRow2DBodyUs(const StridedMemoryParameters &params,
                                        const StridedOpDesc &op, int64_t eb,
                                        double W, int64_t fCompile, bool isCold,
                                        bool hasLoopAccum) {
  SingleOpEval out;
  const auto &st = params.simt;
  const bool isSt = op.isStore;
  const int64_t R = std::max<int64_t>(1, op.R);
  const int64_t cEff = std::max<int64_t>(1, op.cEff);
  const int64_t BN = std::max<int64_t>(cEff, op.BN);
  const int64_t RS = std::max<int64_t>(1, op.RS);
  const int64_t gmRows = op.colMajor ? cEff : R;
  const int64_t gmCols = op.colMajor ? R : cEff;
  const int64_t runB = gmCols * eb;
  const int64_t pitchB = RS * eb;
  const double l128 =
      StridedMemoryCostModel::exactLines2D(gmRows, runB, pitchB);
  const int64_t nTile = R * BN;
  const double ept = static_cast<double>(nTile) / (32.0 * W);
  const double bpt = ept * eb;
  const double payKB = static_cast<double>(nTile * eb) / 1024.0;
  const double activeRatio = std::clamp(op.activeElementRatio, 0.0, 1.0);
  const bool hasSubTileMask = op.masked && (activeRatio < 1.0 - 1e-9);
  const double regScale = hasLoopAccum ? 1.0 : 0.55;
  const double eptReg = ept * regScale;
  const double bptReg = bpt * regScale;

  double t = 0.0;
  if (isSt) {
    const double activeBpt = hasSubTileMask ? (bpt * activeRatio) : bpt;
    const double activePayKB = hasSubTileMask ? (payKB * activeRatio) : payKB;
    const bool useBptLe8 =
        (eb <= 2) && !op.isDiscreteMask &&
        (hasSubTileMask ? (activeBpt <= 8.0 && runB <= 8) : (bpt <= 8.0));
    const double discNarrowF32Scale =
        (op.isDiscreteMask && eb >= 4 && runB <= 16) ? 0.40 : 1.0;
    const double cmMult = op.colMajor ? 2.0 : 1.0;
    if (!isCold) {
      const auto &ph = st.storeHot;
      const double scale =
          (useBptLe8 ? ph.bptLe8Scale : 1.0) * discNarrowF32Scale;
      t = std::max(
          0.025, (ph.c2DL128Ns * 1e-3 * l128 + ph.c2DPayUsPerKB * activePayKB) *
                     scale * cmMult);
      out.hotCongAt56 = ph.congAt56;
    } else {
      const auto &p = st.store2D;
      const double cL = (eb <= 2) ? p.cL128EbLe2Ns : p.cL128EbGe4Ns;
      const double scale =
          (useBptLe8 ? p.bptLe8Scale : 1.0) * discNarrowF32Scale;
      t = std::max(p.cIterUs, (cL * 1e-3 * l128 + p.cPayUsPerKB * activePayKB) *
                                  scale * cmMult);
    }
  } else {
    if (isCold) {
      const auto &p = st.load2D;
      const double tBase =
          p.cLatUs + p.cEptLe16Ns * 1e-3 * std::min(eptReg, 16.0) +
          p.cEptGt16Ns * 1e-3 * std::max(0.0, eptReg - 16.0) +
          p.cBptGt32Ns * 1e-3 * std::max(0.0, bptReg - 32.0) +
          p.cL128Ns * 1e-3 * l128 + p.cL128PerWNs * 1e-3 * (l128 / W);
      const double spMult = 1.0 +
                            p.spillTile16k * std::max(0.0, payKB / 16.0 - 1.0) *
                                std::max(0.0, eptReg / 16.0 - 1.0) +
                            p.spillBpt128 * std::max(0.0, bptReg / 128.0 - 1.0);
      t = tBase * spMult;
    } else {
      const auto &ph = st.load2DHot;
      if (op.isDiscreteMask) {
        const auto &dh = st.discreteLoadHot;
        const double effAct =
            (activeRatio > 0.99) ? 0.5 : std::max(1.0 / 32.0, activeRatio);
        const double actE = ept * effAct;
        const double l128Eff =
            l128 * (0.50 + 0.50 * std::min(1.0, 2.0 * effAct));
        t = std::max(dh.floorUs,
                     dh.baseUs + dh.cActELoUs * actE +
                         dh.cActEHiUs * std::max(0.0, actE - 16.0) +
                         dh.cL128OverSqrtWUs * l128Eff / std::sqrt(W));
        out.hotCongAt56 = ph.congAt56;
      } else {
        const double maskFrac =
            hasSubTileMask ? std::min(1.0, activeRatio * 2.0) : 1.0;
        const double eptEff =
            hasSubTileMask ? (ept * (0.25 + 0.75 * maskFrac)) : ept;
        const double l128Eff =
            hasSubTileMask ? (l128 * (0.40 + 0.60 * maskFrac)) : l128;
        const int64_t tileRowB = (op.colMajor ? R : BN) * eb;
        const double secRatio =
            std::min(1.0, static_cast<double>(tileRowB) / 32.0);
        const double l128Sec = l128Eff * secRatio * secRatio;
        const double eptUse = eptEff * regScale;
        const double i8Scale = (eb == 1) ? ph.i8Mult : 1.0;
        t = (ph.cLatUs + ph.cEptLe16Ns * 1e-3 * std::min(eptUse, 16.0) +
             ph.cEptGt16Ns * 1e-3 * std::max(0.0, eptUse - 16.0) +
             ph.cL128OverSqrtWNs * 1e-3 * l128Sec / std::sqrt(W)) *
            i8Scale;
        if (op.masked && op.hasScalarMaskOther && activeRatio > 0.25)
          t += 0.0028 * ept;
        out.hotCongAt56 = ph.congAt56;
      }
    }
    const int64_t pipeTileRowB = (op.colMajor ? R : BN) * eb;
    const double narrowPipeScale =
        isCold ? std::min(1.0, static_cast<double>(pipeTileRowB + 16) / 48.0)
               : 1.0;
    out.simtLoadPipeUs = params.system.simtSbLoadL1282DNs * 1e-3 * l128 *
                         std::sqrt(4.0 / W) * narrowPipeScale;
  }

  // SIMT Layer 2: Mode 1 (maskVb < 8) & Mode 2 (ptrVb/pitchVb < 8) alignment.
  const int64_t ptrVb = std::clamp<int64_t>(op.simtPtrVecBytes, 1, 16);
  const int64_t maskVb = std::clamp<int64_t>(op.simtMaskVecBytes, 1, 16);
  const int64_t pitchVb = std::gcd<int64_t>(pitchB, 16);
  const int64_t effPtrVb =
      (op.colMajor && (runB % 16 == 0)) ? pitchVb : std::min(ptrVb, pitchVb);
  const int64_t vEff = std::min(effPtrVb, maskVb);

  // SIMT Compile-Time W * F Register-Cap Spill (cal_s9 P5):
  if (!isSt && fCompile > 1) {
    const double capRegs = 1024.0 / (W * static_cast<double>(fCompile));
    const bool packedVecLoad = (W >= 8.0 && eb <= 2 && effPtrVb >= 8);
    const double effActReg =
        (activeRatio > 0.99) ? 0.5 : std::max(1.0 / 32.0, activeRatio);
    const double regsPerTile =
        (op.isDiscreteMask && eb <= 2)
            ? (bpt / 4.0 + ept * effActReg)
            : (packedVecLoad ? (bpt / 4.0) : std::max(ept, bpt / 4.0));
    const double liveCoeff =
        (op.colMajor && op.ndDmaNonInnerLoadOuterCount == 0)
            ? 3.5
            : (op.colMajor ? 2.5 : 2.0);
    const double maskRegs =
        (op.masked && op.hasScalarMaskOther && activeRatio > 0.25) ? 2.0 : 0.0;
    const double estRegs = (hasLoopAccum ? (32.0 + liveCoeff * regsPerTile)
                                         : (16.0 + 0.5 * regsPerTile)) +
                           maskRegs;
    if (estRegs > capRegs) {
      const double over = (estRegs - capRegs) / capRegs;
      const double slope =
          (op.isDiscreteMask && eb <= 2) ? 1.95 : st.wfRegSpillSlope;
      if (!isCold ||
          (W * static_cast<double>(fCompile) >= 32.0 && over > 0.5)) {
        t *= (1.0 + slope * over);
        if (isCold && W * static_cast<double>(fCompile) >= 32.0 && over > 0.5)
          out.simtLoadPipeUs *= (1.0 + 0.85 * slope * over);
      }
    }
  }

  if (vEff < 8 && eb <= 4) {
    const auto &al = st.alignment;
    const int vi = vecIdxFromBytes(std::max(eb, vEff));
    const double wi = static_cast<double>(nTile) / 32.0;
    const double effActive =
        (op.isDiscreteMask && activeRatio > 0.99) ? 0.5 : activeRatio;
    if (maskVb < effPtrVb) {
      if (isSt) {
        if (!(op.isDiscreteMask && eb >= 4 && runB <= 16)) {
          const double bptEff =
              (hasSubTileMask && !op.isDiscreteMask && runB <= 8)
                  ? (bpt * effActive)
                  : bpt;
          t += l128 * effActive * std::min(bptEff, 16.0) *
               al.mode1StoreCNs[vi] * 1e-3;
          out.isMode1StoreSerial = true;
        }
      } else if (!op.isDiscreteMask || isCold) {
        const double actNorm = std::min(1.0, effActive / 0.734375);
        const double m1Scale = isCold ? 1.0 : al.hotMode1LoadScale;
        const double m1Roof =
            ept * actNorm * al.mode1LoadRoofNs[vi] * 1e-3 * m1Scale;
        t = std::max(t, m1Roof);
      }
    } else {
      if (isSt) {
        const double m2Roof =
            (wi * al.mode2StoreWiNs[vi] + ept * al.mode2StoreEptNs[vi]) * 1e-3;
        t = std::max(t, m2Roof);
      } else {
        const double m2Scale = isCold ? 1.0 : al.hotMode2LoadScale;
        const double wPortScale = (W > 4.0) ? std::sqrt(W / 4.0) : 1.0;
        t += ept * wPortScale * al.mode2LoadCNsPerEpt[vi] * 1e-3 * m2Scale;
      }
    }
  }

  out.tIterUs = t;
  out.l128 = l128;
  return out;
}

static SingleOpEval
evalSimtSingleOpBodyUs(const StridedMemoryParameters &params,
                       const StridedOpDesc &op, int64_t eb, double wEff,
                       int64_t fCompile, bool isCold, bool hasLoopAccum) {
  const double W = std::max(1.0, wEff);
  if (op.kind == StridedOpKind::Contig) {
    StridedOpDesc op2 = op;
    op2.kind = StridedOpKind::Row2D;
    op2.R = 1;
    op2.cEff = std::max<int64_t>(1, op.N);
    op2.BN = op2.cEff;
    op2.RS = op2.cEff;
    op2.colMajor = false;
    return evalSimtRow2DBodyUs(params, op2, eb, W, fCompile, isCold,
                               hasLoopAccum);
  }
  if (op.kind == StridedOpKind::ElemStrided1D)
    return evalSimt1DBodyUs(params.simt, op, eb, W, isCold);
  return evalSimtRow2DBodyUs(params, op, eb, W, fCompile, isCold, hasLoopAccum);
}

static SingleOpEval evalSingleOpBodyUs(const StridedMemoryParameters &params,
                                       StageMode mode, const StridedOpDesc &op,
                                       double wEff, int64_t fCompile,
                                       bool isCold, bool hasLoopAccum) {
  const int64_t eb = std::max<int64_t>(1, (op.elementBits + 7) / 8);
  if (mode == StageMode::SIMD)
    return evalSimdSingleOpBodyUs(params, op, eb, isCold);
  return evalSimtSingleOpBodyUs(params, op, eb, wEff, fCompile, isCold,
                                hasLoopAccum);
}

} // namespace

llvm::Expected<std::shared_ptr<const StridedMemoryParameters>>
StridedMemoryParameters::load(llvm::StringRef path) {
  auto bufferOrErr = llvm::MemoryBuffer::getFile(path);
  if (!bufferOrErr)
    return llvm::createStringError(bufferOrErr.getError(),
                                   "failed to open strided memory profile: %s",
                                   path.str().c_str());
  auto parsed = llvm::json::parse((*bufferOrErr)->getBuffer());
  if (!parsed)
    return parsed.takeError();
  const auto *root = parsed->getAsObject();
  if (!root)
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        "strided memory profile root must be object");

  auto res = std::make_shared<StridedMemoryParameters>();
  if (const auto *simd = root->getObject("simd")) {
    if (const auto *o = simd->getObject("s2_deinterleave_load")) {
      res->simd.s2DeinterleaveLoad.tLatUs =
          readNumberOr(*o, "t_lat_us", res->simd.s2DeinterleaveLoad.tLatUs);
      res->simd.s2DeinterleaveLoad.cUsPer2NKB = readNumberOr(
          *o, "c_us_per_2N_KB", res->simd.s2DeinterleaveLoad.cUsPer2NKB);
      res->simd.s2DeinterleaveLoad.hotScale =
          readNumberOr(*o, "hot_scale", res->simd.s2DeinterleaveLoad.hotScale);
    }
    if (const auto *o = simd->getObject("s2_interleave_store")) {
      res->simd.s2InterleaveStore.tLatUs =
          readNumberOr(*o, "t_lat_us", res->simd.s2InterleaveStore.tLatUs);
      res->simd.s2InterleaveStore.tGe1kStepUs = readNumberOr(
          *o, "t_ge1k_step_us", res->simd.s2InterleaveStore.tGe1kStepUs);
      res->simd.s2InterleaveStore.cUsPer2NKB = readNumberOr(
          *o, "c_us_per_2N_KB", res->simd.s2InterleaveStore.cUsPer2NKB);
      res->simd.s2InterleaveStore.hotScale =
          readNumberOr(*o, "hot_scale", res->simd.s2InterleaveStore.hotScale);
    }
    auto read1D = [](const llvm::json::Object *o, Simd1DParams &dst) {
      if (!o)
        return;
      dst.cIterUs = readNumberOr(*o, "c_iter_us", dst.cIterUs);
      dst.cLat2Us = readNumberOr(*o, "c_lat2_us", dst.cLat2Us);
      dst.cHeadNs = readNumberOr(*o, "c_head_ns", dst.cHeadNs);
      dst.cBurstNs = readNumberOr(*o, "c_burst_ns", dst.cBurstNs);
      dst.cConfNsB = readNumberOr(*o, "c_conf_ns_B", dst.cConfNsB);
      dst.cL128Ns = readNumberOr(*o, "c_l128_ns", dst.cL128Ns);
      dst.cScLatUs = readNumberOr(*o, "c_sc_lat_us", dst.cScLatUs);
      dst.cScL128Ns = readNumberOr(*o, "c_sc_l128_ns", dst.cScL128Ns);
      dst.confKneeB = readNumberOr(*o, "conf_knee_B", dst.confKneeB);
      dst.hotScale = readNumberOr(*o, "hot_scale", dst.hotScale);
    };
    read1D(simd->getObject("1d_load"), res->simd.elem1DLoad);
    read1D(simd->getObject("1d_store"), res->simd.elem1DStore);

    auto read2DDma = [](const llvm::json::Object *o, Simd2DDmaParams &dst) {
      if (!o)
        return;
      dst.tLatUs = readNumberOr(*o, "t_lat_us", dst.tLatUs);
      dst.cRowNs = readNumberOr(*o, "c_row_ns", dst.cRowNs);
      dst.cRowSub128Ns = readNumberOr(*o, "c_row_sub128_ns", dst.cRowSub128Ns);
      dst.cPayUsPerKB = readNumberOr(*o, "c_pay_us_per_KB", dst.cPayUsPerKB);
      dst.cRfoUs = readNumberOr(*o, "c_rfo_us", dst.cRfoUs);
      dst.cXlineUs = readNumberOr(*o, "c_xline_us", dst.cXlineUs);
      dst.cXlineInvUsB = readNumberOr(*o, "c_xline_inv_us_B", dst.cXlineInvUsB);
      dst.cMaskOtherUs = readNumberOr(*o, "c_mask_other_us", dst.cMaskOtherUs);
      dst.cMaskRowNs = readNumberOr(*o, "c_mask_row_ns", dst.cMaskRowNs);
      dst.hotScale = readNumberOr(*o, "hot_scale", dst.hotScale);
    };
    read2DDma(simd->getObject("2d_dma_load"), res->simd.dma2DLoad);
    read2DDma(simd->getObject("2d_dma_store"), res->simd.dma2DStore);
    if (const auto *o = simd->getObject("2d_dma_load_hot")) {
      auto &d = res->simd.dma2DLoadHot;
      d.tLatUs = readNumberOr(*o, "t_lat_us", d.tLatUs);
      d.latG56Us = readNumberOr(*o, "lat_g56_us", d.latG56Us);
      d.cRowNs = readNumberOr(*o, "c_row_ns", d.cRowNs);
      d.cPayUsPerKB = readNumberOr(*o, "c_pay_us_per_KB", d.cPayUsPerKB);
      d.cXlineUs = readNumberOr(*o, "c_xline_us", d.cXlineUs);
      d.cMaskBaseUs = readNumberOr(*o, "c_mask_base_us", d.cMaskBaseUs);
      d.cMaskRowNs = readNumberOr(*o, "c_mask_row_ns", d.cMaskRowNs);
      d.cMaskPayUsPerKB =
          readNumberOr(*o, "c_mask_pay_us_per_KB", d.cMaskPayUsPerKB);
    }

    auto read2DScalar = [](const llvm::json::Object *o,
                           Simd2DScalarParams &dst) {
      if (!o)
        return;
      dst.tIterUs = readNumberOr(*o, "t_iter_us", dst.tIterUs);
      dst.cRowNs = readNumberOr(*o, "c_row_ns", dst.cRowNs);
      dst.cElLoNs = readNumberOr(*o, "c_el_lo_ns", dst.cElLoNs);
      dst.cElMidNs = readNumberOr(*o, "c_el_mid_ns", dst.cElMidNs);
      dst.cElHiNs = readNumberOr(*o, "c_el_hi_ns", dst.cElHiNs);
      dst.hotScale = readNumberOr(*o, "hot_scale", dst.hotScale);
    };
    read2DScalar(simd->getObject("2d_scalar_load"), res->simd.scalar2DLoad);
    read2DScalar(simd->getObject("2d_scalar_store"), res->simd.scalar2DStore);
    if (const auto *o = simd->getObject("2d_scalar_load_hot")) {
      auto &d = res->simd.scalar2DLoadHot;
      d.cRowNs = readNumberOr(*o, "c_row_ns", d.cRowNs);
      d.cElNs = readNumberOr(*o, "c_el_ns", d.cElNs);
      d.cRunBNs = readNumberOr(*o, "c_run_B_ns", d.cRunBNs);
    }
    if (const auto *o = simd->getObject("2d_scalar_store_hot")) {
      auto &d = res->simd.scalar2DStoreHot;
      d.cElLe2Ns = readNumberOr(*o, "c_el_le2_ns", d.cElLe2Ns);
      d.cEl3To4Ns = readNumberOr(*o, "c_el_3_4_ns", d.cEl3To4Ns);
      d.cElGt4Ns = readNumberOr(*o, "c_el_gt4_ns", d.cElGt4Ns);
    }

    if (const auto *o = simd->getObject("col_major_load_transpose")) {
      res->simd.colMajorTranspose.c0Us =
          readNumberOr(*o, "c0_us", res->simd.colMajorTranspose.c0Us);
      res->simd.colMajorTranspose.cNsPerElem = readNumberOr(
          *o, "c_ns_per_elem", res->simd.colMajorTranspose.cNsPerElem);
      res->simd.colMajorTranspose.cPayUsPerKB = readNumberOr(
          *o, "c_pay_us_per_KB", res->simd.colMajorTranspose.cPayUsPerKB);
      res->simd.colMajorTranspose.cXlineExtraL128Ns =
          readNumberOr(*o, "c_xline_extra_l128_ns",
                       res->simd.colMajorTranspose.cXlineExtraL128Ns);
    }
    if (const auto *o = simd->getObject("mask_other_delta_us")) {
      res->simd.maskOtherDelta.scalarOtherUs = readNumberOr(
          *o, "scalar_other", res->simd.maskOtherDelta.scalarOtherUs);
      res->simd.maskOtherDelta.tensorOtherUs = readNumberOr(
          *o, "tensor_other", res->simd.maskOtherDelta.tensorOtherUs);
    }
    if (const auto *o = simd->getObject("discrete_rmw_store")) {
      auto &d = res->simd.discreteRmwStore;
      d.tLatUs = readNumberOr(*o, "t_lat_us", d.tLatUs);
      d.cUsPerKB = readNumberOr(*o, "c_us_per_KB", d.cUsPerKB);
      d.hotScale = readNumberOr(*o, "hot_scale", d.hotScale);
      d.hotContigLatUs =
          readNumberOr(*o, "hot_contig_lat_us", d.hotContigLatUs);
      d.hotContigUsPerKB =
          readNumberOr(*o, "hot_contig_us_per_KB", d.hotContigUsPerKB);
      d.loadVselUsPer1kElem =
          readNumberOr(*o, "load_vsel_us_per_1k_elem", d.loadVselUsPer1kElem);
      d.loadVselUsPerKB =
          readNumberOr(*o, "load_vsel_us_per_KB", d.loadVselUsPerKB);
      d.elem1DStoreMult =
          readNumberOr(*o, "elem_1d_store_mult", d.elem1DStoreMult);
      d.elem1DStoreHotLockUs =
          readNumberOr(*o, "elem_1d_store_hot_lock_us", d.elem1DStoreHotLockUs);
      d.elem1DStoreColdLockUs = readNumberOr(*o, "elem_1d_store_cold_lock_us",
                                             d.elem1DStoreColdLockUs);
      d.scalar2DHotLockUs =
          readNumberOr(*o, "scalar_2d_hot_lock_us", d.scalar2DHotLockUs);
      d.scalar2DHotLoNs =
          readNumberOr(*o, "scalar_2d_hot_lo_ns", d.scalar2DHotLoNs);
      d.scalar2DHotHiNs =
          readNumberOr(*o, "scalar_2d_hot_hi_ns", d.scalar2DHotHiNs);
      d.scalar2DColdLockUs =
          readNumberOr(*o, "scalar_2d_cold_lock_us", d.scalar2DColdLockUs);
    }
    res->simd.ndDmaNonInnerLoadUsPerSlice =
        readNumberOr(*simd, "nd_dma_non_inner_load_us_per_slice",
                     res->simd.ndDmaNonInnerLoadUsPerSlice);
  }

  if (const auto *simt = root->getObject("simt")) {
    auto readSt1D = [](const llvm::json::Object *o, SimtStore1DParams &dst) {
      if (!o)
        return;
      dst.cIterUs = readNumberOr(*o, "c_iter_us", dst.cIterUs);
      dst.cL128Ns = readNumberOr(*o, "c_l128_ns", dst.cL128Ns);
      dst.cIssueNs = readNumberOr(*o, "c_issue_ns", dst.cIssueNs);
    };
    readSt1D(simt->getObject("store_1d_cold_eb_le2"), res->simt.store1DEbLe2);
    readSt1D(simt->getObject("store_1d_cold_eb_ge4"), res->simt.store1DEbGe4);

    if (const auto *o = simt->getObject("store_2d_cold")) {
      auto &d = res->simt.store2D;
      d.cIterUs = readNumberOr(*o, "c_iter_us", d.cIterUs);
      d.cL128EbLe2Ns = readNumberOr(*o, "c_l128_eble2_ns", d.cL128EbLe2Ns);
      d.cL128EbGe4Ns = readNumberOr(*o, "c_l128_ebge4_ns", d.cL128EbGe4Ns);
      d.cPayUsPerKB = readNumberOr(*o, "c_pay_us_per_KB", d.cPayUsPerKB);
      d.bptLe8Scale = readNumberOr(*o, "bpt_le8_scale", d.bptLe8Scale);
    }
    if (const auto *o = simt->getObject("load_1d_cold")) {
      auto &d = res->simt.load1D;
      d.cBaseUs = readNumberOr(*o, "c_base_us", d.cBaseUs);
      d.cL128Ns = readNumberOr(*o, "c_l128_ns", d.cL128Ns);
      d.cWiLe2Ns = readNumberOr(*o, "c_wi_le2_ns", d.cWiLe2Ns);
      d.cWiGe4Ns = readNumberOr(*o, "c_wi_ge4_ns", d.cWiGe4Ns);
      d.cEptNs = readNumberOr(*o, "c_ept_ns", d.cEptNs);
      d.cL128PerWNs = readNumberOr(*o, "c_l128_per_w_ns", d.cL128PerWNs);
      d.spillBpt128 = readNumberOr(*o, "spill_bpt128", d.spillBpt128);
      d.spillEpt32 = readNumberOr(*o, "spill_ept32", d.spillEpt32);
    }
    if (const auto *o = simt->getObject("load_2d_cold")) {
      auto &d = res->simt.load2D;
      d.cLatUs = readNumberOr(*o, "c_lat_us", d.cLatUs);
      d.cEptLe16Ns = readNumberOr(*o, "c_ept_le16_ns", d.cEptLe16Ns);
      d.cEptGt16Ns = readNumberOr(*o, "c_ept_gt16_ns", d.cEptGt16Ns);
      d.cBptGt32Ns = readNumberOr(*o, "c_bpt_gt32_ns", d.cBptGt32Ns);
      d.cL128Ns = readNumberOr(*o, "c_l128_ns", d.cL128Ns);
      d.cL128PerWNs = readNumberOr(*o, "c_l128_per_w_ns", d.cL128PerWNs);
      d.spillTile16k = readNumberOr(*o, "spill_tile16k", d.spillTile16k);
      d.spillBpt128 = readNumberOr(*o, "spill_bpt128", d.spillBpt128);
    }
    if (const auto *o = simt->getObject("load_1d_hot")) {
      auto &d = res->simt.load1DHot;
      d.cBaseUs = readNumberOr(*o, "c_base_us", d.cBaseUs);
      d.cL128Ns = readNumberOr(*o, "c_l128_ns", d.cL128Ns);
      d.cElemNs = readNumberOr(*o, "c_elem_ns", d.cElemNs);
      d.cMwlWUs = readNumberOr(*o, "c_mwl_w_us", d.cMwlWUs);
      d.congAt56 = readNumberOr(*o, "cong_at56", d.congAt56);
    }
    if (const auto *o = simt->getObject("load_2d_hot")) {
      auto &d = res->simt.load2DHot;
      d.cLatUs = readNumberOr(*o, "c_lat_us", d.cLatUs);
      d.cEptLe16Ns = readNumberOr(*o, "c_ept_le16_ns", d.cEptLe16Ns);
      d.cEptGt16Ns = readNumberOr(*o, "c_ept_gt16_ns", d.cEptGt16Ns);
      d.cL128OverSqrtWNs =
          readNumberOr(*o, "c_l128_over_sqrtw_ns", d.cL128OverSqrtWNs);
      d.i8Mult = readNumberOr(*o, "i8_mult", d.i8Mult);
      d.congAt56 = readNumberOr(*o, "cong_at56", d.congAt56);
    }
    if (const auto *o = simt->getObject("store_hot")) {
      auto &d = res->simt.storeHot;
      d.c1DL128EbLe2Ns =
          readNumberOr(*o, "c_1d_l128_eble2_ns", d.c1DL128EbLe2Ns);
      d.c1DL128EbGe4Ns =
          readNumberOr(*o, "c_1d_l128_ebge4_ns", d.c1DL128EbGe4Ns);
      d.c2DL128Ns = readNumberOr(*o, "c_2d_l128_ns", d.c2DL128Ns);
      d.c2DPayUsPerKB = readNumberOr(*o, "c_2d_pay_us_per_KB", d.c2DPayUsPerKB);
      d.bptLe8Scale = readNumberOr(*o, "bpt_le8_scale", d.bptLe8Scale);
      d.congAt56 = readNumberOr(*o, "cong_at56", d.congAt56);
    }
    if (const auto *o = simt->getObject("discrete_mask_load_hot")) {
      auto &d = res->simt.discreteLoadHot;
      d.floorUs = readNumberOr(*o, "floor_us", d.floorUs);
      d.baseUs = readNumberOr(*o, "base_us", d.baseUs);
      d.cActELoUs = readNumberOr(*o, "c_act_e_lo_us", d.cActELoUs);
      d.cActEHiUs = readNumberOr(*o, "c_act_e_hi_us", d.cActEHiUs);
      d.cL128OverSqrtWUs =
          readNumberOr(*o, "c_l128_over_sqrtw_us", d.cL128OverSqrtWUs);
    }
    res->simt.wfRegSpillSlope =
        readNumberOr(*simt, "wf_reg_spill_slope", res->simt.wfRegSpillSlope);
    if (const auto *o = simt->getObject("hot_scale")) {
      res->simt.hotScaleLoad = readNumberOr(*o, "load", res->simt.hotScaleLoad);
      res->simt.hotScaleStore =
          readNumberOr(*o, "store", res->simt.hotScaleStore);
    }
    if (const auto *o = simt->getObject("alignment")) {
      readArray3(*o, "mode1_store_c_ns", res->simt.alignment.mode1StoreCNs);
      readArray3(*o, "mode2_store_wi_ns", res->simt.alignment.mode2StoreWiNs);
      readArray3(*o, "mode2_store_ept_ns", res->simt.alignment.mode2StoreEptNs);
      readArray3(*o, "mode1_load_roof_ns", res->simt.alignment.mode1LoadRoofNs);
      readArray3(*o, "mode2_load_c_ns_per_ept",
                 res->simt.alignment.mode2LoadCNsPerEpt);
      res->simt.alignment.hotMode1LoadScale = readNumberOr(
          *o, "hot_mode1_load_scale", res->simt.alignment.hotMode1LoadScale);
      res->simt.alignment.hotMode2LoadScale = readNumberOr(
          *o, "hot_mode2_load_scale", res->simt.alignment.hotMode2LoadScale);
    }
  }

  if (const auto *ov = root->getObject("stage_overlap")) {
    auto &d = res->stageOverlap;
    d.simdRwMinWeight =
        readNumberOr(*ov, "simd_rw_min_weight", d.simdRwMinWeight);
    d.simdRwDepMinWeight =
        readNumberOr(*ov, "simd_rw_dep_min_weight", d.simdRwDepMinWeight);
    d.simdMultiLoadExtraWeight = readNumberOr(
        *ov, "simd_multi_load_extra_weight", d.simdMultiLoadExtraWeight);
    d.simdMultiStoreExtraWeight = readNumberOr(
        *ov, "simd_multi_store_extra_weight", d.simdMultiStoreExtraWeight);
    d.simtRwMinWeight =
        readNumberOr(*ov, "simt_rw_min_weight", d.simtRwMinWeight);
    d.simtMultiLoadExtraWeight = readNumberOr(
        *ov, "simt_multi_load_extra_weight", d.simtMultiLoadExtraWeight);
    d.simtMultiStoreExtraWeight = readNumberOr(
        *ov, "simt_multi_store_extra_weight", d.simtMultiStoreExtraWeight);
  }

  if (const auto *sys = root->getObject("system")) {
    auto &d = res->system;
    d.physicalCores = readIntOr(*sys, "physical_cores", d.physicalCores);
    d.l2ResidentLimitBytes =
        readIntOr(*sys, "l2_resident_limit_bytes", d.l2ResidentLimitBytes);
    d.simd1DMulticoreLoadCmax = readNumberOr(
        *sys, "simd_1d_multicore_load_cmax", d.simd1DMulticoreLoadCmax);
    d.simd1DMulticoreLoadGknee = readNumberOr(
        *sys, "simd_1d_multicore_load_gknee", d.simd1DMulticoreLoadGknee);
    d.simd1DMulticoreStoreCmax = readNumberOr(
        *sys, "simd_1d_multicore_store_cmax", d.simd1DMulticoreStoreCmax);
    d.simd1DMulticoreStoreGknee = readNumberOr(
        *sys, "simd_1d_multicore_store_gknee", d.simd1DMulticoreStoreGknee);
    d.simd1DMulticoreIsbCutoffB = readNumberOr(
        *sys, "simd_1d_multicore_isb_cutoff_B", d.simd1DMulticoreIsbCutoffB);
    d.simd1DMulticoreIsbFloor = readNumberOr(
        *sys, "simd_1d_multicore_isb_floor", d.simd1DMulticoreIsbFloor);
    d.simd1DMulticoreLoadIsb128Floor =
        readNumberOr(*sys, "simd_1d_multicore_load_isb128_floor",
                     d.simd1DMulticoreLoadIsb128Floor);
    d.simd2DMulticoreCongestionAt56 =
        readNumberOr(*sys, "simd_2d_multicore_congestion_at56",
                     d.simd2DMulticoreCongestionAt56);
    d.simtMulticoreCongestionAt56 = readNumberOr(
        *sys, "simt_multicore_congestion_at56", d.simtMulticoreCongestionAt56);
    d.hbmBwSimdLoadGbs =
        readNumberOr(*sys, "hbm_bw_simd_load_gbs", d.hbmBwSimdLoadGbs);
    d.hbmBwSimdLoadKneeB =
        readNumberOr(*sys, "hbm_bw_simd_load_knee_B", d.hbmBwSimdLoadKneeB);
    d.hbmBwSimdStoreGbs =
        readNumberOr(*sys, "hbm_bw_simd_store_gbs", d.hbmBwSimdStoreGbs);
    d.hbmBwSimd1DStoreRfoGbs = readNumberOr(
        *sys, "hbm_bw_simd_1d_store_rfo_gbs", d.hbmBwSimd1DStoreRfoGbs);
    d.hbmBwSimtLoadGbs =
        readNumberOr(*sys, "hbm_bw_simt_load_gbs", d.hbmBwSimtLoadGbs);
    d.hbmBwSimtStoreGbs =
        readNumberOr(*sys, "hbm_bw_simt_store_gbs", d.hbmBwSimtStoreGbs);
    d.hbmBwSimtSparseStoreGbs = readNumberOr(
        *sys, "hbm_bw_simt_sparse_store_gbs", d.hbmBwSimtSparseStoreGbs);
    d.hbmBwSimtSparseStoreIsb128Gbs =
        readNumberOr(*sys, "hbm_bw_simt_sparse_store_isb128_gbs",
                     d.hbmBwSimtSparseStoreIsb128Gbs);
    d.hbmRwDuplexFactor =
        readNumberOr(*sys, "hbm_rw_duplex_factor", d.hbmRwDuplexFactor);
    d.simtSbLoadLatKeep =
        readNumberOr(*sys, "simt_sb_load_lat_keep", d.simtSbLoadLatKeep);
    d.simtSbLoadL1282DNs =
        readNumberOr(*sys, "simt_sb_load_l128_2d_ns", d.simtSbLoadL1282DNs);
    d.simtSbLoadL1281DNs =
        readNumberOr(*sys, "simt_sb_load_l128_1d_ns", d.simtSbLoadL1281DNs);
    d.simtSbStoreCongestionPerLog2F =
        readNumberOr(*sys, "simt_sb_store_congestion_per_log2F",
                     d.simtSbStoreCongestionPerLog2F);
    d.simtCold1DRwWf32BasePenalty =
        readNumberOr(*sys, "simt_cold_1d_rw_wf32_base_penalty",
                     d.simtCold1DRwWf32BasePenalty);
    d.simtCold1DRwWf32SlopePerLog2Isb =
        readNumberOr(*sys, "simt_cold_1d_rw_wf32_slope_per_log2_isb",
                     d.simtCold1DRwWf32SlopePerLog2Isb);
    d.firstIterFillSimdUs =
        readNumberOr(*sys, "first_iter_fill_simd_us", d.firstIterFillSimdUs);
    d.firstIterFillSimtUs =
        readNumberOr(*sys, "first_iter_fill_simt_us", d.firstIterFillSimtUs);
    d.waveDispatchUs = readNumberOr(*sys, "wave_dispatch_us", d.waveDispatchUs);
  }

  if (!res->isValid())
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        "strided memory profile contains invalid non-finite or out-of-range "
        "parameters: %s",
        path.str().c_str());

  return res;
}

bool StridedMemoryParameters::isValid() const {
  auto isPos = [](double v) { return std::isfinite(v) && v > 0.0; };
  auto isNonNeg = [](double v) { return std::isfinite(v) && v >= 0.0; };
  if (system.physicalCores <= 0 || system.l2ResidentLimitBytes <= 0)
    return false;
  const std::array positiveFields = {
      simd.elem1DLoad.confKneeB,        simd.elem1DStore.confKneeB,
      system.simd1DMulticoreLoadGknee,  system.simd1DMulticoreStoreGknee,
      system.simd1DMulticoreIsbCutoffB, system.hbmBwSimdLoadGbs,
      system.hbmBwSimdStoreGbs,         system.hbmBwSimd1DStoreRfoGbs,
      system.hbmBwSimtLoadGbs,          system.hbmBwSimtStoreGbs,
      system.hbmBwSimtSparseStoreGbs,   system.hbmBwSimtSparseStoreIsb128Gbs,
      system.hbmRwDuplexFactor,
  };
  if (!llvm::all_of(positiveFields, isPos))
    return false;
  if (system.simd1DMulticoreIsbCutoffB <= 16.0)
    return false;
  const std::array nonNegFields = {
      simd.s2DeinterleaveLoad.tLatUs,
      simd.s2InterleaveStore.tLatUs,
      simd.dma2DLoad.tLatUs,
      simd.dma2DLoadHot.tLatUs,
      simd.dma2DStore.tLatUs,
      simd.scalar2DLoad.tIterUs,
      simd.scalar2DStore.tIterUs,
      simd.discreteRmwStore.tLatUs,
      simd.discreteRmwStore.hotContigLatUs,
      simd.ndDmaNonInnerLoadUsPerSlice,
      simt.wfRegSpillSlope,
      simt.discreteLoadHot.floorUs,
      simt.discreteLoadHot.baseUs,
      simt.discreteLoadHot.cActELoUs,
      simt.discreteLoadHot.cActEHiUs,
      simt.discreteLoadHot.cL128OverSqrtWUs,
      stageOverlap.simdRwMinWeight,
      stageOverlap.simdRwDepMinWeight,
      stageOverlap.simdMultiLoadExtraWeight,
      stageOverlap.simdMultiStoreExtraWeight,
      stageOverlap.simtRwMinWeight,
      stageOverlap.simtMultiLoadExtraWeight,
      stageOverlap.simtMultiStoreExtraWeight,
      system.simd1DMulticoreIsbFloor,
      system.simd1DMulticoreLoadIsb128Floor,
      system.simd2DMulticoreCongestionAt56,
      system.simtMulticoreCongestionAt56,
      system.simtCold1DRwWf32BasePenalty,
      system.simtCold1DRwWf32SlopePerLog2Isb,
      system.firstIterFillSimdUs,
      system.firstIterFillSimtUs,
      system.waveDispatchUs,
  };
  return llvm::all_of(nonNegFields, isNonNeg);
}

double StridedMemoryCostModel::exactLines1D(int64_t N, int64_t innerStrideBytes,
                                            int64_t lineBytes) {
  if (N <= 0 || innerStrideBytes <= 0 || lineBytes <= 0)
    return 0.0;
  const double bySpan =
      std::ceil(static_cast<double>(N) * static_cast<double>(innerStrideBytes) /
                static_cast<double>(lineBytes));
  return std::min(static_cast<double>(N), bySpan);
}

double StridedMemoryCostModel::exactLines2D(int64_t R, int64_t runBytes,
                                            int64_t pitchBytes,
                                            int64_t lineBytes) {
  if (R <= 0 || runBytes <= 0 || lineBytes <= 0)
    return 0.0;
  if (pitchBytes <= runBytes) {
    return std::ceil(static_cast<double>(R) * static_cast<double>(runBytes) /
                     static_cast<double>(lineBytes));
  }
  const int64_t g = std::gcd(pitchBytes, lineBytes);
  const double avgPerRow =
      (std::ceil(static_cast<double>(runBytes) / static_cast<double>(g)) *
           static_cast<double>(g) +
       static_cast<double>(lineBytes - g)) /
      static_cast<double>(lineBytes);
  // Cap by total bounding cache-line span ONLY when pitchBytes < lineBytes so
  // multiple short rows sharing one 128B line are never double-counted.
  if (pitchBytes < lineBytes) {
    const double spanLines = std::ceil(
        (static_cast<double>(R - 1) * static_cast<double>(pitchBytes) +
         static_cast<double>(runBytes)) /
        static_cast<double>(lineBytes));
    return std::min(static_cast<double>(R) * avgPerRow, spanLines);
  }
  return static_cast<double>(R) * avgPerRow;
}

bool StridedMemoryCostModel::isStageEligible(
    const LogicalStage &stage, const StageResourceCycles &existingResources) {
  if (stage.workload.memoryAccesses.empty())
    return false;
  if (stage.features.synchronizationCount != 0 ||
      stage.features.hasIndirectMemory || stage.features.hasAtomicMemory ||
      stage.features.hasDot || stage.features.hasPrefixScan ||
      existingResources.sort > 0.0)
    return false;
  if (stage.costModelKind == StageCostModelKind::PrefixScan ||
      stage.costModelKind == StageCostModelKind::ScalarStore)
    return false;
  if (stage.costModelKind == StageCostModelKind::LoopCarriedRecurrence &&
      (stage.features.loopBackedgeCount > 1 ||
       stage.workload.loopBackedges > 1.0))
    return false;
  if (existingResources.rowwiseReductionGroupBody > 0.0 ||
      existingResources.multiResultReductionGroupBody > 0.0 ||
      existingResources.gridStridePrefixScanBody > 0.0 ||
      existingResources.recurrenceGroupCriticalPath > 0.0)
    return false;
  if (stage.costModelKind == StageCostModelKind::RowwiseReduction &&
      stage.features.hasLoop)
    return false;
  if (existingResources.indirectLoadGroup > 0.0)
    return false;
  // Require at least one affine strided access (StridedShort/StridedWide, or
  // straight-line rank-2 dynamic-stride block-pointer load) so pure-contiguous
  // Stages remain 100% owned by ContiguousMemoryCostModel.
  bool hasEligibleStrided = false;
  for (const StageMemoryAccess &a : stage.workload.memoryAccesses) {
    if (!isAccessEligible(a))
      continue;
    const auto lc = a.layoutClass();
    if (lc == StageMemoryAccess::LayoutClass::StridedShort ||
        lc == StageMemoryAccess::LayoutClass::StridedWide) {
      hasEligibleStrided = true;
      break;
    }
    if (!stage.features.hasLoop &&
        stage.costModelKind == StageCostModelKind::ContinuousTileMemory &&
        !a.hasStaticLayout() && !a.store && a.shape.size() == 2 &&
        a.provenContiguousElements() == 1) {
      hasEligibleStrided = true;
      break;
    }
  }
  return hasEligibleStrided;
}

bool StridedMemoryCostModel::isAccessEligible(const StageMemoryAccess &access) {
  if (access.count <= 0.0 || access.shape.empty() || access.elementBits <= 0 ||
      access.elementBits % 8 != 0)
    return false;
  if (access.addressDependsOnLoadedIndex ||
      access.addressHasNonAffineTensorComputation ||
      access.addressHasTensorControlFlowSelection || access.fromDotAccumulator)
    return false;
  if (!access.hasStaticLayout()) {
    // Allow rank-2 dynamic-stride block-pointer loads (provenContiguous==1,
    // unknown runtime strides) to be modeled as dynamic-stride 1D accesses.
    return !access.store && access.shape.size() == 2 &&
           access.provenContiguousElements() == 1;
  }
  // Require strictly positive strides on non-trivial axes.
  for (size_t i = 0; i < access.shape.size(); ++i) {
    if (access.shape[i] > 1 && (!access.strides[i] || *access.strides[i] <= 0))
      return false;
  }
  return true;
}

StridedOpDesc
StridedMemoryCostModel::describeOp(const StageMemoryAccess &access) {
  StridedOpDesc desc;
  desc.isStore = access.store;
  desc.elementBits = access.elementBits;
  desc.masked = access.masked;
  desc.hasScalarMaskOther = access.hasScalarMaskOther;
  desc.isDiscreteMask = access.isDiscreteMask;
  desc.maskDependsOnInnerAxis = access.maskDependsOnInnerAxis;
  desc.activeElementRatio = std::clamp(access.activeElementRatio, 0.0, 1.0);
  desc.simtPtrVecBytes = std::clamp<int64_t>(access.simtPtrVecBytes, 1, 16);
  desc.simtMaskVecBytes = std::clamp<int64_t>(access.simtMaskVecBytes, 1, 16);
  desc.basePointerId = access.basePointerId;
  desc.baseOffsetMod2 = access.constantBaseOffsetMod2;
  desc.depOnLoad = access.store ? access.storeDependsOnLoad : false;
  desc.staticInnerStride = access.innerStrideIsCompileTimeConst;
  desc.count = access.count;

  const int64_t eb = std::max<int64_t>(1, (access.elementBits + 7) / 8);
  int64_t totalElems = 1;
  llvm::SmallVector<std::pair<int64_t, int64_t>, 4> dims; // (extent, stride)
  for (size_t i = 0; i < access.shape.size(); ++i) {
    totalElems *= std::max<int64_t>(1, access.shape[i]);
    if (access.shape[i] > 1 && access.strides[i])
      dims.emplace_back(access.shape[i], *access.strides[i]);
  }
  desc.N = totalElems;

  // Dynamic-stride rank-2 block-pointer load (unknown runtime strides,
  // provenContiguousElements == 1): model as dynamic-stride 1D load (S=4).
  if (!access.hasStaticLayout()) {
    desc.kind = StridedOpKind::ElemStrided1D;
    desc.N = totalElems;
    desc.S = 4;
    desc.staticInnerStride = false;
    return desc;
  }

  // Flat contiguous access inside a mixed Stage
  if (access.isFlatContiguous() || dims.empty()) {
    desc.kind = StridedOpKind::Contig;
    desc.S = 1;
    return desc;
  }

  // If the access has only one non-trivial dimension (e.g. shape [64, 1],
  // strides [2, 0]) and is masked, the mask necessarily predicates that active
  // S>1 axis (not an outer batch axis), blocking Interleave-with-Mask fusion.
  if (dims.size() == 1 && desc.masked)
    desc.maskDependsOnInnerAxis = true;

  // Fold adjacent packed axes (matching hivm-flatten-ops collapse_shape):
  // if dims[i].stride == dims[i+1].extent * dims[i+1].stride, merge them.
  {
    llvm::SmallVector<std::pair<int64_t, int64_t>, 4> folded;
    folded.push_back(dims.back());
    for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
      auto &inner = folded.back();
      if (dims[i].second == inner.first * inner.second) {
        inner.first *= dims[i].first;
      } else {
        folded.push_back(dims[i]);
      }
    }
    std::reverse(folded.begin(), folded.end());
    dims = std::move(folded);
  }

  // Rank-1 element-strided (including folded packed 2D/3D like [R, C] [2*C, 2])
  if (dims.size() == 1) {
    desc.kind = StridedOpKind::ElemStrided1D;
    desc.N = dims[0].first;
    desc.S = dims[0].second;
    return desc;
  }

  // Rank >= 2: check innermost unit-stride (row-major, including folded 3D)
  if (dims.back().second == 1) {
    desc.kind = StridedOpKind::Row2D;
    desc.colMajor = false;
    int64_t outerRows = 1;
    int64_t maxOuterExtent = 1;
    for (size_t i = 0; i + 1 < dims.size(); ++i) {
      outerRows *= dims[i].first;
      maxOuterExtent = std::max(maxOuterExtent, dims[i].first);
    }
    // For 3D+ multi-gap (dims.size() >= 3 after packed folding), hivmc puts
    // the largest outer axis into 2D DMA nBurst and emits min-axis descriptors
    // (outerRows / maxOuterExtent).
    desc.R = outerRows;
    desc.outerDescriptors =
        (dims.size() >= 3) ? std::max<int64_t>(1, outerRows / maxOuterExtent)
                           : 1;
    desc.BN = dims.back().first;
    desc.RS = dims[dims.size() - 2].second;
    if (desc.masked && !desc.isDiscreteMask &&
        desc.activeElementRatio < 1.0 - 1e-9) {
      desc.cEff = std::max<int64_t>(
          1, static_cast<int64_t>(std::llround(static_cast<double>(desc.BN) *
                                               desc.activeElementRatio)));
    } else {
      desc.cEff = desc.BN;
    }
    return desc;
  }

  // Non-innermost unit-stride (2D column-major [1, pitch] or 3D+ middle/outer
  // contiguous axis lowered via ND_DMA_OUT_TO_UB / transpose DMA).
  int unitAxis = -1;
  for (int i = 0; i + 1 < static_cast<int>(dims.size()); ++i) {
    if (dims[i].second == 1) {
      unitAxis = i;
      break;
    }
  }
  if (unitAxis >= 0) {
    desc.kind = StridedOpKind::Row2D;
    desc.colMajor = true;
    const int64_t contExtent = dims[unitAxis].first;
    int64_t otherRows = 1;
    int64_t minOtherStride = std::numeric_limits<int64_t>::max();
    for (int i = 0; i < static_cast<int>(dims.size()); ++i) {
      if (i == unitAxis)
        continue;
      otherRows *= dims[i].first;
      minOtherStride = std::min(minOtherStride, dims[i].second);
    }
    desc.R = contExtent;
    desc.BN = otherRows;
    desc.cEff = desc.BN;
    desc.RS = (minOtherStride < std::numeric_limits<int64_t>::max())
                  ? minOtherStride
                  : contExtent;
    if (dims.size() >= 3 && !desc.isStore) {
      desc.ndDmaNonInnerLoadOuterCount = std::max<int64_t>(
          1, totalElems / std::max<int64_t>(1, dims.back().first));
    }
    return desc;
  }

  // Dual-axis non-unit inner stride (e.g. R x C with strides [S0, S1], S1 > 1)
  desc.kind = StridedOpKind::ElemStrided1D;
  desc.N = totalElems;
  const int64_t innerExtent = dims.back().first;
  const int64_t innerStride = dims.back().second;
  const int64_t outerRows = std::max<int64_t>(1, totalElems / innerExtent);
  desc.S = innerStride;
  // Exact 2D dual-axis cache lines: outerRows * exactLines1D(innerExtent,
  // S1*eb)
  desc.l128Override = static_cast<double>(outerRows) *
                      exactLines1D(innerExtent, innerStride * eb);
  // Exact warp coalescing line fan-out: for innerStride >= 4 dual-axis 2D/3D
  // gathers (e.g. R x C with [S0, S1], S1>=4), multi-axis address divergence
  // widens effective warp line fan-out to >= 12; for S1 == 2, keep exact row
  // geometry so strided_loop_load_r2_s2 stays sharp.
  const double rowsPerWarp =
      std::ceil(32.0 / static_cast<double>(std::max<int64_t>(1, innerExtent)));
  const double linesPerRow =
      std::ceil(static_cast<double>(std::min<int64_t>(32, innerExtent) *
                                    innerStride * eb) /
                128.0);
  desc.dual2dMwl = std::min(32.0, std::max(rowsPerWarp * linesPerRow,
                                           (innerStride >= 4) ? 14.0 : 0.0));
  return desc;
}

double
StridedMemoryCostModel::estimateOpFootprintBytes(const StridedOpDesc &op) {
  const int64_t eb = std::max<int64_t>(1, (op.elementBits + 7) / 8);
  const double mult = std::max(1.0, op.count);
  double l128 = 0.0;
  double payload = 0.0;
  if (op.kind == StridedOpKind::Contig) {
    payload = static_cast<double>(std::max<int64_t>(1, op.N) * eb);
    l128 = std::ceil(payload / 128.0);
  } else if (op.kind == StridedOpKind::ElemStrided1D) {
    const int64_t N = std::max<int64_t>(1, op.N);
    const int64_t S = std::max<int64_t>(1, op.S);
    // Include total address span N * S * eb so large-isb (256B/512B) cold
    // buffers whose touched 128B lines dip just under 64 MiB (e.g. 63.9 MiB
    // inside a 256 MiB allocation) still classify as cold HBM.
    const double span = static_cast<double>(N) * static_cast<double>(S * eb);
    payload = std::max(static_cast<double>(N * eb), span);
    l128 = (op.l128Override > 0.0) ? op.l128Override : exactLines1D(N, S * eb);
  } else {
    const int64_t R = std::max<int64_t>(1, op.R);
    const int64_t cEff = std::max<int64_t>(1, op.cEff);
    const int64_t RS = std::max<int64_t>(1, op.RS);
    const int64_t gmRows = op.colMajor ? cEff : R;
    const int64_t gmCols = op.colMajor ? R : cEff;
    const int64_t runB = gmCols * eb;
    const int64_t pitchB = RS * eb;
    payload = static_cast<double>(gmRows * runB);
    l128 = exactLines2D(gmRows, runB, pitchB);
  }
  return mult * std::max(payload, l128 * 128.0);
}

bool StridedMemoryCostModel::inferIsCold(const StridedMemoryParameters &params,
                                         int64_t workingSetBytes) {
  return workingSetBytes > params.system.l2ResidentLimitBytes;
}

StridedMemoryCostModel::EvalResult StridedMemoryCostModel::evaluateStageOps(
    const StridedMemoryParameters &params, StageMode mode,
    llvm::ArrayRef<StridedOpDesc> rawOps, int64_t logicalPrograms,
    int64_t physicalCores, int64_t baseWarps, int64_t superblockFactor,
    int64_t iterations, bool /*isLoop*/, bool isCold, bool hasLoopAccum) {
  EvalResult result;
  if (rawOps.empty())
    return result;

  // Expand small integer multiplicities into concrete op instances (needed for
  // S==2 EVEN+ODD pairing and multi-op overlap). Cap explicit instance
  // expansion at kMaxExpandedInstances=64 to keep pairing O(N^2) bounded, while
  // preserving any excess multiplicity (> 64) via `extraWeight` so large
  // unrolled stages are never silently truncated.
  constexpr int64_t kMaxExpandedInstances = 64;
  struct WeightedOp {
    StridedOpDesc desc;
    double extraWeight = 1.0; // > 1.0 only when raw count exceeds 64
  };
  llvm::SmallVector<WeightedOp, 16> expanded;
  for (const auto &op : rawOps) {
    const double rawCount = std::max(1.0, op.count);
    const int64_t rounded = static_cast<int64_t>(std::llround(rawCount));
    if (rounded <= kMaxExpandedInstances) {
      const int64_t mult = std::max<int64_t>(1, rounded);
      for (int64_t i = 0; i < mult; ++i)
        expanded.push_back({op, 1.0});
    } else {
      const double perSlot =
          rawCount / static_cast<double>(kMaxExpandedInstances);
      for (int64_t i = 0; i < kMaxExpandedInstances; ++i)
        expanded.push_back({op, perSlot});
    }
  }
  if (expanded.empty())
    return result;

  // SIMD Stage-level pairing: unmasked or outer-dim-only-masked static S==2
  // EVEN+ODD stores to the same base pointer fuse into one Interleave DMA store
  // (InterleaveStatusOptimization & InterleaveStatusWithMaskOptimization).
  llvm::SmallVector<WeightedOp, 16> ops;
  if (mode == StageMode::SIMD) {
    llvm::SmallVector<bool, 16> consumed(expanded.size(), false);
    for (size_t i = 0; i < expanded.size(); ++i) {
      if (consumed[i])
        continue;
      const auto &a = expanded[i].desc;
      const bool aMaskOk = !a.masked || !a.maskDependsOnInnerAxis;
      if (a.isStore && a.kind == StridedOpKind::ElemStrided1D && aMaskOk &&
          !a.isDiscreteMask && a.S == 2 && a.staticInnerStride &&
          a.basePointerId != 0 && a.l128Override <= 0.0) {
        size_t matchIdx = expanded.size();
        for (size_t j = i + 1; j < expanded.size(); ++j) {
          if (consumed[j])
            continue;
          const auto &b = expanded[j].desc;
          const bool bMaskOk = !b.masked || !b.maskDependsOnInnerAxis;
          if (b.isStore && b.kind == StridedOpKind::ElemStrided1D && bMaskOk &&
              !b.isDiscreteMask && b.masked == a.masked && b.S == 2 &&
              b.staticInnerStride && b.basePointerId == a.basePointerId &&
              b.N == a.N && b.elementBits == a.elementBits &&
              b.l128Override <= 0.0) {
            if (!a.baseOffsetMod2 || !b.baseOffsetMod2 ||
                *a.baseOffsetMod2 != *b.baseOffsetMod2) {
              matchIdx = j;
              break;
            }
          }
        }
        if (matchIdx < expanded.size()) {
          consumed[i] = true;
          consumed[matchIdx] = true;
          StridedOpDesc fused = a;
          fused.pairedS2Interleave = true;
          ops.push_back({fused, std::max(expanded[i].extraWeight,
                                         expanded[matchIdx].extraWeight)});
          continue;
        }
      }
      ops.push_back(expanded[i]);
    }
  } else {
    ops.assign(expanded.begin(), expanded.end());
  }

  const auto &sys = params.system;
  const auto &ov = params.stageOverlap;
  const int64_t pCores = std::max<int64_t>(
      1, physicalCores > 0 ? physicalCores : sys.physicalCores);
  const int64_t gLogical = std::max<int64_t>(1, logicalPrograms);
  const int64_t kIters = std::max<int64_t>(1, iterations);
  const int64_t maxUsefulF =
      std::max<int64_t>(1, (gLogical + pCores - 1) / pCores);
  const int64_t fCompile =
      (mode == StageMode::SIMT) ? std::max<int64_t>(1, superblockFactor) : 1;
  const int64_t fEff =
      (mode == StageMode::SIMT) ? std::min<int64_t>(fCompile, maxUsefulF) : 1;
  const int64_t gPhys = (gLogical + fEff - 1) / fEff;
  const int64_t fullWaves = gPhys / pCores;
  const int64_t remCores = gPhys % pCores;
  const double wBase = static_cast<double>(std::max<int64_t>(1, baseWarps));

  // Evaluate single logical program body at wBase (with compile-time fCompile
  // for per-thread register cap 1024 / (W * fCompile))
  llvm::SmallVector<double, 8> ldTimes, stTimes;
  double l128Ld1 = 0.0, l128St1 = 0.0, tLdPipe1 = 0.0;
  double minIsb1D = 0.0, maxSimt1DStIsb = 0.0, maxRunB = 0.0;
  double hotCrossbarLatUs = 0.0, maxSimtHotCong = 0.0;
  bool has1DLd = false, has1DSt = false;
  bool anySimdScalar = false, hasM1StSerial = false, hasDepCopy = false;
  bool hasSparseColdSt = false, hasNarrowColdSt = false;
  llvm::SmallVector<uint64_t, 8> seenStPtrs;
  bool hasSamePtrMultiStore = false;

  for (size_t idx = 0; idx < ops.size(); ++idx) {
    const auto &op = ops[idx].desc;
    const double opWeight = ops[idx].extraWeight;
    const auto ev = evalSingleOpBodyUs(params, mode, op, wBase, fCompile,
                                       isCold, hasLoopAccum);
    anySimdScalar |= ev.isSimdScalar;
    hotCrossbarLatUs = std::max(hotCrossbarLatUs, ev.hotCrossbarLatUs);
    maxSimtHotCong = std::max(maxSimtHotCong, ev.hotCongAt56);
    if (ev.runBytes > maxRunB)
      maxRunB = ev.runBytes;
    if (op.isStore) {
      stTimes.push_back(ev.tIterUs * opWeight);
      hasM1StSerial |= ev.isMode1StoreSerial;
      hasDepCopy |= op.depOnLoad;
      if (isCold) {
        const int64_t eb = std::max<int64_t>(1, (op.elementBits + 7) / 8);
        if (op.kind == StridedOpKind::ElemStrided1D) {
          if (op.S * eb >= 64)
            hasSparseColdSt = true;
          const double bptSt =
              static_cast<double>(std::max<int64_t>(1, op.N) * eb) /
              (32.0 * wBase);
          if (eb <= 2 && bptSt <= 8.0)
            hasNarrowColdSt = true;
        } else if (op.kind == StridedOpKind::Row2D) {
          const int64_t gmCols = op.colMajor ? op.R : op.cEff;
          const int64_t gapB = std::max<int64_t>(0, op.RS * eb - gmCols * eb);
          if (gapB >= 64)
            hasSparseColdSt = true;
          const double bptSt =
              static_cast<double>(std::max<int64_t>(1, op.R * op.BN) * eb) /
              (32.0 * wBase);
          if (eb <= 2 && bptSt <= 8.0)
            hasNarrowColdSt = true;
        }
      }
      if (mode == StageMode::SIMT && op.kind == StridedOpKind::ElemStrided1D) {
        has1DSt = true;
        const int64_t ebSt = std::max<int64_t>(1, (op.elementBits + 7) / 8);
        maxSimt1DStIsb =
            std::max(maxSimt1DStIsb, static_cast<double>(op.S * ebSt));
      }
      if (ev.simd1DIsb > 0.0) {
        has1DSt = true;
        minIsb1D =
            (minIsb1D <= 0.0) ? ev.simd1DIsb : std::min(minIsb1D, ev.simd1DIsb);
      }
      if (op.basePointerId != 0 &&
          llvm::is_contained(seenStPtrs, op.basePointerId)) {
        hasSamePtrMultiStore = true;
      } else {
        if (op.basePointerId != 0)
          seenStPtrs.push_back(op.basePointerId);
        l128St1 += ev.l128 * opWeight;
      }
    } else {
      ldTimes.push_back(ev.tIterUs * opWeight);
      tLdPipe1 += ev.simtLoadPipeUs * opWeight;
      l128Ld1 += ev.l128 * opWeight;
      if (ev.simd1DIsb > 0.0) {
        has1DLd = true;
        minIsb1D =
            (minIsb1D <= 0.0) ? ev.simd1DIsb : std::min(minIsb1D, ev.simd1DIsb);
      }
    }
  }

  auto combineGroup = [](llvm::ArrayRef<double> vals, double extraW) {
    if (vals.empty())
      return 0.0;
    double mx = 0.0, sm = 0.0;
    for (double v : vals) {
      mx = std::max(mx, v);
      sm += v;
    }
    return mx + extraW * (sm - mx);
  };

  // Dependent load->store copies serialize STG behind LDG completion
  // (mirroring ContiguousMemoryCostModel depStoreWeight).
  const double simtRwW = hasM1StSerial ? 0.85
                                       : (hasDepCopy ? (has1DSt ? 1.00 : 0.80)
                                                     : ov.simtRwMinWeight);
  double tLd1 = 0.0, tSt1 = 0.0, tRw1 = 0.0;
  if (mode == StageMode::SIMD) {
    tLd1 = combineGroup(ldTimes, ov.simdMultiLoadExtraWeight);
    // Unfused 1D micro-DMA stores to the same base pointer serialize on shared
    // cache lines more strongly than independent stores to distinct buffers.
    const double simdStExtraW =
        (hasSamePtrMultiStore && has1DSt) ? 0.65 : ov.simdMultiStoreExtraWeight;
    tSt1 = combineGroup(stTimes, simdStExtraW);
    // In pipelined L2-hot loops where either the companion store or load is a
    // small flat contiguous burst (<= 0.25 us), double-buffered UB hides it
    // behind the slower strided DMA.
    const bool allStoresContig =
        !stTimes.empty() && llvm::all_of(ops, [](const WeightedOp &w) {
          return !w.desc.isStore || w.desc.kind == StridedOpKind::Contig;
        });
    const bool allLoadsContig =
        !ldTimes.empty() && llvm::all_of(ops, [](const WeightedOp &w) {
          return w.desc.isStore || w.desc.kind == StridedOpKind::Contig;
        });
    const bool smallHotPipelined = !isCold && kIters > 1 &&
                                   (((allStoresContig || allLoadsContig) &&
                                     std::min(tLd1, tSt1) <= 0.25) ||
                                    std::min(tLd1, tSt1) <= 0.10);
    const double rwW = (hasDepCopy && !smallHotPipelined)
                           ? ov.simdRwDepMinWeight
                           : ov.simdRwMinWeight;
    tRw1 = std::max(tLd1, tSt1) + rwW * std::min(tLd1, tSt1);
  } else {
    tLd1 = combineGroup(ldTimes, ov.simtMultiLoadExtraWeight);
    const double stW =
        hasSamePtrMultiStore ? 0.65 : ov.simtMultiStoreExtraWeight;
    tSt1 = combineGroup(stTimes, stW);
    tRw1 = std::max(tLd1, tSt1) + simtRwW * std::min(tLd1, tSt1);
  }

  double tCore1Iter = tRw1;
  double l128LdCore = l128Ld1;
  double l128StCore = l128St1;
  bool usedSbLoadPipe = false;

  if (mode == StageMode::SIMT && fEff > 1) {
    const double fD = static_cast<double>(fEff);
    double tLdCore = 0.0;
    if (tLd1 > 0.0) {
      const double tLdLat = tLd1 * (1.0 + 0.03 * (fD - 1.0));
      const double tLdPipe = sys.simtSbLoadLatKeep * tLd1 + fD * tLdPipe1;
      tLdCore = std::max(tLdLat, tLdPipe);
      usedSbLoadPipe = (tLdPipe >= tLdLat);
    }
    double tStCore = 0.0;
    if (tSt1 > 0.0) {
      const double tStLat = (l128St1 <= 8.0) ? std::min(tSt1, 0.04) : 0.0;
      const double tStQ = std::max(0.0, tSt1 - tStLat);
      tStCore =
          tStLat +
          fD * tStQ * (1.0 + sys.simtSbStoreCongestionPerLog2F * std::log2(fD));
    }
    tCore1Iter =
        std::max(tLdCore, tStCore) + simtRwW * std::min(tLdCore, tStCore);
    l128LdCore = fD * l128Ld1;
    l128StCore = fD * l128St1;
  }

  const double rawFillUs = (mode == StageMode::SIMD) ? sys.firstIterFillSimdUs
                                                     : sys.firstIterFillSimtUs;
  // At g = 56 (coreFrac = 1), StageRouteCostModel::routeFixedSystemCycles
  // already includes full-chip launch overhead; at small grids (g << 56),
  // retain L2-hot SIMT first-iteration pipeline fill scaled by (1 - coreFrac).
  const double lowGridCoreFrac =
      (std::min<double>(static_cast<double>(logicalPrograms),
                        static_cast<double>(pCores)) -
       1.0) /
      std::max(1.0, static_cast<double>(pCores - 1));
  const double unpipelinedSimd1DFillUs =
      (!isCold && mode == StageMode::SIMD && kIters == 1 &&
       (has1DLd || has1DSt))
          ? (rawFillUs + 0.73 * (has1DLd ? params.simd.elem1DLoad.cIterUs
                                         : params.simd.elem1DStore.cIterUs))
          : 0.0;
  const double fillUs =
      isCold ? rawFillUs
             : ((mode == StageMode::SIMT)
                    ? (rawFillUs * 0.40 * (1.0 - lowGridCoreFrac))
                    : unpipelinedSimd1DFillUs);
  const double duplex = std::max(1.0, sys.hbmRwDuplexFactor);

  auto waveBodyUs = [&](int64_t activeCores) -> double {
    if (activeCores <= 0)
      return 0.0;
    const double ac = static_cast<double>(activeCores);
    const double coreFrac =
        (ac - 1.0) / std::max(1.0, static_cast<double>(pCores - 1));
    double tC = tCore1Iter;
    if (mode == StageMode::SIMD) {
      if (!anySimdScalar) {
        if (has1DLd || has1DSt) {
          // 1D element-strided MTE micro-descriptor crossbar contention applies
          // in both cold HBM and L2-hot residency (tiny at g=2, ~2.4x at g=56).
          const bool isStDom = has1DSt && (tSt1 >= tLd1);
          const double coldLdFloor =
              (minIsb1D >= 128.0) ? sys.simd1DMulticoreLoadIsb128Floor : 1.0;
          const double wIsbFloor = isStDom ? sys.simd1DMulticoreIsbFloor
                                           : (isCold ? coldLdFloor : 0.72);
          const double isbProgress =
              isStDom
                  ? (minIsb1D / std::max(1.0, sys.simd1DMulticoreIsbCutoffB))
                  : (std::max(0.0, minIsb1D - 16.0) /
                     std::max(1.0, sys.simd1DMulticoreIsbCutoffB - 16.0));
          const double wIsb =
              wIsbFloor + (1.0 - wIsbFloor) * std::max(0.0, 1.0 - isbProgress);
          const double cmax = isStDom ? sys.simd1DMulticoreStoreCmax
                                      : sys.simd1DMulticoreLoadCmax;
          const double gk = isStDom ? sys.simd1DMulticoreStoreGknee
                                    : sys.simd1DMulticoreLoadGknee;
          const double hotDamp = isCold ? 1.0 : (isStDom ? 0.55 : 0.925);
          const double acEff = isCold ? (ac - 1.0) : std::max(0.0, ac - 2.0);
          tC *= (1.0 + hotDamp * wIsb * cmax * acEff / (acEff + gk));
        } else if (!isCold && hotCrossbarLatUs > 0.0) {
          // Dedicated L2-hot SIMD 2D DMA Load crossbar latency (cal_s9 P3a):
          tC += hotCrossbarLatUs * coreFrac;
        } else {
          const double cong2D =
              isCold ? sys.simd2DMulticoreCongestionAt56 : 0.07;
          tC *= (1.0 + cong2D * coreFrac);
        }
      }
    } else if (!usedSbLoadPipe) {
      // Cold SIMT 56-core contention is captured by HBM Roofline tRoof below;
      // L2-hot SIMT uses the dedicated L2 crossbar factor fitted on cal_s9.
      const double congSimt =
          isCold ? sys.simtMulticoreCongestionAt56
                 : (maxSimtHotCong > 0.0 ? maxSimtHotCong : 0.22);
      tC *= (1.0 + congSimt * coreFrac);
    }
    if (isCold) {
      const double effRunB = (maxRunB > 0.0) ? maxRunB : 256.0;
      const double burstScale =
          1.0 / (1.0 + sys.hbmBwSimdLoadKneeB / std::max(32.0, effRunB));
      const double simdLdBw = sys.hbmBwSimdLoadGbs * burstScale;
      const double bwLd =
          (mode == StageMode::SIMD) ? simdLdBw : sys.hbmBwSimtLoadGbs;
      const double simtSparseStBw = (has1DSt && maxSimt1DStIsb >= 128.0)
                                        ? sys.hbmBwSimtSparseStoreIsb128Gbs
                                        : sys.hbmBwSimtSparseStoreGbs;
      const double bwSt =
          (mode == StageMode::SIMD)
              ? (has1DSt ? sys.hbmBwSimd1DStoreRfoGbs : sys.hbmBwSimdStoreGbs)
              : (hasSparseColdSt ? simtSparseStBw : sys.hbmBwSimtStoreGbs);
      const double tRoofLd = (ac * l128LdCore * 128.0) / (bwLd * 1e3);
      double tRoofSt = (ac * l128StCore * 128.0) / (bwSt * 1e3);
      if (mode == StageMode::SIMT && hasSparseColdSt && hasNarrowColdSt &&
          fEff > 1) {
        tRoofSt *= (1.0 + sys.simtSbStoreCongestionPerLog2F *
                              std::log2(static_cast<double>(fEff)));
      }
      const double tRoof =
          std::max({tRoofLd, tRoofSt, (tRoofLd + tRoofSt) / duplex});
      tC = std::max(tC, tRoof);
    }
    const bool pureColdSimtStore = (isCold && mode == StageMode::SIMT &&
                                    ldTimes.empty() && !stTimes.empty());
    const double waveFill =
        (kIters == 1 || mode == StageMode::SIMT)
            ? (pureColdSimtStore
                   ? 0.0
                   : (kIters > 1 ? fillUs * static_cast<double>(fEff) : fillUs))
            : 0.0;
    return static_cast<double>(kIters) * tC + waveFill;
  };

  const int64_t gAct = std::min(gPhys, pCores);
  const double oneWaveUs = waveBodyUs(gAct);
  const int64_t nWaves = fullWaves + (remCores > 0 ? 1 : 0);
  double totalUs = static_cast<double>(fullWaves) * waveBodyUs(pCores) +
                   (remCores > 0 ? waveBodyUs(remCores) : 0.0);
  if (isCold && nWaves > 1) {
    // Straight-line auto_blockify multi-wave loops execute back-to-back inside
    // an on-core loop without paying full host wave-launch latency per wave.
    const double dispPerWave = (kIters == 1 && nWaves > 8)
                                   ? (sys.waveDispatchUs * 0.20)
                                   : sys.waveDispatchUs;
    totalUs += static_cast<double>(nWaves - 1) * dispPerWave;
  }

  // Convert us -> 1 GHz system counter cycles (1 us = 1000 ns = 1000 cycles)
  result.waveWindowCycles = oneWaveUs * 1000.0;
  result.totalCycles = totalUs * 1000.0;
  return result;
}

} // namespace mlir::ascend
