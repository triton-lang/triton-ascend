//===- SemiStructuredMemoryCostModel.cpp - Unified semi-structured model --===//
//
// Unified, JSON-parameterized physical cost model for Ascend 950PR
// semi-structured (mixed structured + indirect axis) load/store accesses.
//
//===----------------------------------------------------------------------===//

#include "AscendModel/RouteModel/Models/SemiStructuredMemoryCostModel.h"
#include "AscendModel/RouteModel/StageCostModels.h"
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

static int64_t ceilDivPos(int64_t a, int64_t b) {
  if (a <= 0 || b <= 0)
    return 0;
  return (a + b - 1) / b;
}

static double evalSimdOpUs(const SemiStructuredMemoryParameters &params,
                           const SemiStructuredOpDesc &op, int64_t activeCores,
                           double coldRatio) {
  const auto &sd = params.simd;
  const auto &sys = params.system;
  const int64_t eb = std::max<int64_t>(1, (op.elementBits + 7) / 8);
  const double alpha =
      activeCores <= 1
          ? 0.0
          : std::min(1.0, static_cast<double>(activeCores - 1) / 55.0);

  if (op.isCompanionContiguous) {
    const double kb =
        static_cast<double>(std::max<int64_t>(1, op.contiguousBytes)) / 1024.0;
    const double rate = (1.0 - coldRatio) * sys.companionContigHotUsPerKb +
                        coldRatio * sys.simtCompanionContigColdUsPerKb;
    return sys.companionContigBaseUs + rate * kb;
  }

  // Case 1: Col-Indirect Form A (NoUnitStride) or Form B (OuterTransposed)
  // On SIMD, both collapse to per-element scalar loops (SIMD-C / SIMD-D).
  if (op.layout == SemiStructuredAxisLayout::NoUnitStride ||
      op.layout == SemiStructuredAxisLayout::OuterTransposed) {
    const double elems =
        static_cast<double>(std::max<int64_t>(1, op.activeSegments)) *
        static_cast<double>(std::max<int64_t>(1, op.activeCols));
    if (!op.isStore) {
      const auto &p = sd.scalarLoad;
      const double cEl = (op.layout == SemiStructuredAxisLayout::NoUnitStride)
                             ? ((1.0 - coldRatio) * p.colAElemHotUs +
                                coldRatio * p.colAElemColdUs)
                             : ((1.0 - coldRatio) * p.colBElemHotUs +
                                coldRatio * p.colBElemColdUs);
      return elems * cEl;
    }
    const auto &p = sd.scalarStore;
    const double cEl =
        (op.layout == SemiStructuredAxisLayout::NoUnitStride)
            ? ((1.0 - coldRatio) * p.colAElemHotUs +
               coldRatio * p.colAElemColdUs)
            : ((1.0 - coldRatio) * p.cElemHotUs + coldRatio * p.cElemColdUs);
    return elems * cEl;
  }

  // Case 2: InnermostContig (2D row-indirect, 3D Ax0/Ax1/dual-indirect).
  const int64_t ubRowB = std::max<int64_t>(1, op.simdInnerBytes);
  const int64_t actRowB = std::max<int64_t>(1, op.activeCols * eb);
  const bool is32BAligned = (ubRowB >= 32) && (ubRowB % 32 == 0);

  if (!op.isStore) {
    if (is32BAligned) {
      // SIMD-A: 32B-aligned segmented DMA load.
      // For 3D Ax0/Ax1 gapped accesses, HIVM coalesces the structured middle
      // dimension into a single 2D-DMA (nBurst = d1Slices), issuing only
      // `simdLoopSegments` DMA instructions rather than `totalSegments`.
      const auto &p = sd.dmaLoad;
      const int64_t slices = std::max<int64_t>(1, op.d1Slices);
      const double hLoop =
          static_cast<double>(std::max<int64_t>(1, op.simdLoopSegments));
      const double hAct =
          (slices > 1)
              ? hLoop
              : static_cast<double>(std::max<int64_t>(1, op.activeSegments));
      const double hSkip = std::max(0.0, hLoop - hAct);
      const double hEff = hAct + p.rowSkipFrac * hSkip;
      const double cRowHot =
          p.cRowHotP1Us + alpha * (p.cRowHotP56Us - p.cRowHotP1Us);
      const double cRowCold =
          p.cRowHotP1Us + alpha * (p.cRowColdP56Us - p.cRowHotP1Us);
      const double cRow = (1.0 - coldRatio) * cRowHot + coldRatio * cRowCold;
      const double cKb =
          (1.0 - coldRatio) * p.cKbHotUs + coldRatio * p.cKbColdUs;
      const double tIter =
          (1.0 - coldRatio) * p.tIterHotUs + coldRatio * p.tIterColdUs;
      const double kb =
          (hAct * static_cast<double>(slices) * static_cast<double>(actRowB)) /
          1024.0;
      double t = tIter + cRow * hEff + cKb * kb;
      const int64_t pitchBytes = op.pitchElements * eb;
      if (pitchBytes > 0 && (pitchBytes % 128 != 0) &&
          std::gcd(pitchBytes, int64_t(128)) <
              std::min<int64_t>(actRowB, 128)) {
        t += coldRatio * p.cRowUnalignClUs * hAct * static_cast<double>(slices);
      }
      if (op.is3DGapped && slices > 1) {
        t += p.gapped3DSliceUs * hAct * static_cast<double>(slices - 1);
        if (op.is3DCrossChannel)
          t *= p.crossChannel3DScale;
      }
      if (op.maskKind == SemiStructuredMaskKind::RowDiscrete) {
        const double ratio = std::clamp(op.activeMaskRatio, 0.05, 1.0);
        // Invalid rows clamped to idx=0 cause L2 hotspot bank contention when
        // Hot.
        t *= (1.0 + (1.0 - coldRatio) * p.rowDiscHotBankSlope *
                        std::max(0.0, 1.0 - ratio));
      } else if (op.maskKind == SemiStructuredMaskKind::ColDiscrete) {
        t += p.colDiscVselUsPerKb * kb;
      }
      return t;
    }
    // SIMD-C: Unaligned (<32B, 48B, 80B, 3D-16B) scalarized load.
    const auto &p = sd.scalarLoad;
    const double R =
        static_cast<double>(std::max<int64_t>(1, op.activeSegments));
    const double C = static_cast<double>(std::max<int64_t>(1, op.activeCols));
    const double cRow =
        (1.0 - coldRatio) * p.cRowHotUs + coldRatio * p.cRowColdUs;
    const double extraC = std::max(0.0, C - 1.0);
    const double elCost = p.cElLoUs * std::min(extraC, p.elKnee) +
                          p.cElHiUs * std::max(0.0, extraC - p.elKnee);
    const double clExtra =
        p.cCl32StepUs *
        static_cast<double>(std::max<int64_t>(0, (actRowB - 1) / 32));
    return R * (cRow + elCost + clExtra);
  }

  // Store path:
  // SIMD-D if unaligned OR RowDiscrete mask (HIVM cannot predicate DMA store on
  // non-contiguous row mask).
  if (is32BAligned && op.maskKind != SemiStructuredMaskKind::RowDiscrete &&
      op.maskKind != SemiStructuredMaskKind::ColDiscrete) {
    // SIMD-B: 32B-aligned segmented DMA store with exact partial-CL RFO
    // geometry (0 / 1 / 1+L/128 / 2 partial 128B cachelines per row).
    const auto &p = sd.dmaStore;
    const int64_t slices = std::max<int64_t>(1, op.d1Slices);
    const double H =
        static_cast<double>(std::max<int64_t>(1, op.simdLoopSegments));
    const double cRowHot =
        p.cRowHotP1Us + alpha * (p.cRowHotP56Us - p.cRowHotP1Us);
    const int64_t pitchBytes = op.pitchElements * eb;
    double partialCLs = 0.0;
    if (pitchBytes > 0 && (pitchBytes % 128 != 0) &&
        std::gcd(pitchBytes, int64_t(128)) < std::min<int64_t>(actRowB, 128)) {
      partialCLs =
          (actRowB < 128) ? (1.0 + static_cast<double>(actRowB) / 128.0) : 2.0;
    } else if (actRowB % 128 != 0) {
      partialCLs = 1.0;
    }
    const double rfoDelta =
        std::max(0.0, p.cRowColdLt128Us - p.cRowColdGe128Us);
    const double cRowCold56 = p.cRowColdGe128Us + partialCLs * rfoDelta;
    const double cRowCold =
        p.cRowHotP1Us + alpha * (cRowCold56 - p.cRowHotP1Us);
    const double cRow = (1.0 - coldRatio) * cRowHot + coldRatio * cRowCold;
    const double cKb = (1.0 - coldRatio) * p.cKbHotUs + coldRatio * p.cKbColdUs;
    const double kb =
        (H * static_cast<double>(slices) * static_cast<double>(actRowB)) /
        1024.0;
    double t = p.tIterUs + cRow * H + cKb * kb;
    if (op.is3DGapped && slices > 1) {
      t += p.gapped3DSliceUs * H * static_cast<double>(slices - 1);
    }
    return t;
  }

  // SIMD-D: Scalarized store (unaligned / row-discrete / col-discrete).
  const auto &p = sd.scalarStore;
  const double elems =
      static_cast<double>(std::max<int64_t>(1, op.activeSegments)) *
      static_cast<double>(std::max<int64_t>(1, op.activeCols));
  const double cEl =
      (1.0 - coldRatio) * p.cElemHotUs + coldRatio * p.cElemColdUs;
  const double scale = (op.maskKind == SemiStructuredMaskKind::RowDiscrete)
                           ? p.rowDiscScale
                           : 1.0;
  return elems * cEl * scale;
}

static double evalSimtOpUs(const SemiStructuredMemoryParameters &params,
                           const SemiStructuredOpDesc &op, int64_t baseWarps,
                           int64_t factor, int64_t activeCores,
                           double coldRatio) {
  const auto &st = params.simt;
  const auto &sys = params.system;
  const int64_t eb = std::max<int64_t>(1, (op.elementBits + 7) / 8);
  const double weff = std::max(1.0, static_cast<double>(baseWarps * factor));
  const double alpha =
      activeCores <= 1
          ? 0.0
          : std::min(1.0, static_cast<double>(activeCores - 1) / 55.0);

  if (op.isCompanionContiguous) {
    const double kb =
        static_cast<double>(std::max<int64_t>(1, op.contiguousBytes)) / 1024.0;
    const double rate = (1.0 - coldRatio) * sys.companionContigHotUsPerKb +
                        coldRatio * sys.simtCompanionContigColdUsPerKb;
    return sys.companionContigBaseUs + rate * kb;
  }

  // SIMT-E: Col-Indirect Form A (NoUnitStride, P > 1).
  if (op.layout == SemiStructuredAxisLayout::NoUnitStride) {
    const auto &p = st.formA;
    const double elems =
        static_cast<double>(std::max<int64_t>(1, op.activeSegments)) *
        static_cast<double>(std::max<int64_t>(1, op.activeCols));
    if (!op.isStore) {
      const double cEl =
          ((1.0 - coldRatio) * p.loadElemHotUs + coldRatio * p.loadElemColdUs) *
          (p.loadP1Scale + (1.0 - p.loadP1Scale) * alpha);
      const double f4Mult = (factor >= 4) ? (1.0 + p.loadF4Penalty) : 1.0;
      return elems * cEl * (1.0 + p.loadInvWeff / weff) * f4Mult;
    }
    double cElBase = p.storeElemEb2Us;
    if (eb <= 1)
      cElBase = p.storeElemEb1Us;
    else if (eb == 4)
      cElBase = p.storeElemEb4Us;
    else if (eb >= 8)
      cElBase = p.storeElemEb8Us;
    const double cEl =
        cElBase * (p.storeP1Scale + (1.0 - p.storeP1Scale) * alpha);
    return elems * cEl;
  }

  // Aligned base cost (SIMT-A for load, SIMT-B for store).
  const double totalSeg =
      static_cast<double>(std::max<int64_t>(1, op.totalSegments));
  double hEff = static_cast<double>(std::max<int64_t>(1, op.activeSegments));
  if (op.maskKind == SemiStructuredMaskKind::RowDiscrete) {
    const double ratio = std::clamp(op.activeMaskRatio, 0.05, 1.0);
    hEff = std::max(1.0, totalSeg * ratio);
  } else if (!op.isStore && op.maskKind == SemiStructuredMaskKind::Interval &&
             op.activeSegments < op.totalSegments) {
    hEff = static_cast<double>(op.activeSegments) +
           st.alignedLoad.rowSkipFrac *
               static_cast<double>(op.totalSegments - op.activeSegments);
  }
  const int64_t actRowB = std::max<int64_t>(1, op.activeCols * eb);
  const int64_t fullRowB = std::max<int64_t>(1, op.segmentCols * eb);
  const double kb = (hEff * static_cast<double>(actRowB)) / 1024.0;
  const double kbF64 =
      (hEff * static_cast<double>(std::min<int64_t>(actRowB, 64))) / 1024.0;
  const double kbTail =
      (hEff * static_cast<double>(std::max<int64_t>(0, actRowB - 64))) / 1024.0;
  const double tileKbFull = (totalSeg * static_cast<double>(fullRowB)) / 1024.0;

  double tCore = 0.0;
  if (!op.isStore) {
    const auto &p = st.alignedLoad;
    const double invWExcess = std::max(0.0, 1.0 / weff - 1.0 / 16.0);
    const double invW1 = std::max(0.0, 1.0 / weff - 0.5);
    const double isI8 = (eb == 1) ? 1.0 : 0.0;
    const double isGe8 = (actRowB >= 8) ? 1.0 : 0.0;
    const double isGe32 = (actRowB >= 32) ? 1.0 : 0.0;
    const double actElemsK =
        (hEff * static_cast<double>(std::max<int64_t>(1, op.activeCols))) /
        1024.0;
    const double fullTileElems =
        totalSeg * static_cast<double>(std::max<int64_t>(1, op.segmentCols));

    const double tHot = p.cIterHotUs + p.cInvWeffHotUs * invWExcess +
                        p.cRowHotUs * hEff +
                        (p.cKbHotUs + p.cI8KbHotUs * isI8) * kb;
    double tLat =
        (p.cRowColdUs + p.cRowGe8ColdUs * isGe8 + p.cRowGe32ColdUs * isGe32) *
            hEff +
        p.cKbFirst64ColdUs * kbF64;
    if (op.layout == SemiStructuredAxisLayout::OuterTransposed &&
        op.needsSmemTranspose) {
      const double smemScale = (factor >= 4) ? p.smemTransF4Scale : 1.0;
      tLat += smemScale * (p.smemTransBaseUs + p.smemTransUsPerKb * tileKbFull);
    }
    if (p.wMlpCold > 0.0) {
      // MSHR latency hiding saturates at W_eff = 8 warps (256 threads/core).
      const double wCap = std::min(weff, 8.0);
      tLat *= (1.0 + p.wMlpCold * std::max(0.0, 1.0 / wCap - 1.0 / 8.0));
    }
    double tCold56 = p.cIterColdUs + p.cInvWeffColdUs * invWExcess +
                     p.cInvW1ColdUs * invW1 + tLat + p.cKbTailColdUs * kbTail +
                     p.cElemColdUs * actElemsK + p.cI8KbColdUs * isI8 * kb;
    if (factor >= 4)
      tCold56 *= (1.0 + p.f4Penalty);
    if (op.is3DGapped && op.d1Slices > 1) {
      tCold56 *= p.gapped3DRowScale;
      if (op.is3DCrossChannel)
        tCold56 *= p.crossChannel3DScale;
    }
    const double tColdP =
        tCold56 * (p.p1ColdFrac + (1.0 - p.p1ColdFrac) * alpha);
    tCore = (1.0 - coldRatio) * tHot + coldRatio * tColdP;

    // Register-file pressure spill: loaded operand (eb bytes) + fp32 accum
    // live simultaneously in VGPRs (fp32 load avoids an extra cast temporary).
    const double accumExtra = (eb == 4) ? 3.0 : 4.0;
    const double liveBytesPerElem =
        static_cast<double>(eb) + (op.hasLoopAccum ? accumExtra : 2.0);
    const double liveRegEquiv = fullTileElems * (liveBytesPerElem / 4.0);
    const double totalThreads =
        32.0 * std::max(1.0, static_cast<double>(baseWarps));
    const double regsPerThread = liveRegEquiv / totalThreads;
    double tThreadSpill = 0.0;
    if (p.threadSpillUsPerKReg > 0.0 && regsPerThread > p.threadSpillKneeRegs) {
      tThreadSpill = p.threadSpillUsPerKReg *
                     (regsPerThread - p.threadSpillKneeRegs) * totalThreads /
                     1024.0;
    }
    const double coreKRegs =
        static_cast<double>(factor) * (liveRegEquiv / 1024.0);
    double tCoreSpill = 0.0;
    if (op.hasLoopAccum && factor > 1 && p.coreSpillUsPerKReg > 0.0 &&
        coreKRegs > p.coreSpillKneeKRegs) {
      const double actFrac =
          (op.maskKind == SemiStructuredMaskKind::Interval &&
           op.activeSegments < op.totalSegments)
              ? (static_cast<double>(op.activeSegments) / totalSeg)
              : 1.0;
      tCoreSpill = actFrac * p.coreSpillUsPerKReg *
                   (coreKRegs - p.coreSpillKneeKRegs) /
                   static_cast<double>(factor);
    }
    // Core-level VGPR stack spill runs concurrently with LSU HBM loads on
    // parallel pipelines, plus a linear contention overlap term.
    tCore = std::max(tCore, tCoreSpill) +
            p.coreSpillOverlapAlpha * std::min(tCore, tCoreSpill) +
            tThreadSpill;
    if (factor > 1 && p.fSpillUsPerKb > 0.0) {
      const double excessKb = std::max(
          0.0, static_cast<double>(factor) * tileKbFull - p.fSpillKneeKb);
      tCore += p.fSpillUsPerKb * (excessKb / static_cast<double>(factor));
    }
    // Piecewise-linear warp-scheduler contention above the 16-warp plateau:
    // 0 at W_eff <= 16, 0.5*w64Penalty at W_eff = 32, w64Penalty at W_eff
    // >= 64.
    if (weff > 16.0) {
      const double tier =
          (weff <= 32.0) ? (0.5 * (weff - 16.0) / 16.0)
                         : (0.5 + 0.5 * std::min(1.0, (weff - 32.0) / 32.0));
      tCore *= (1.0 + p.w64Penalty * tier);
    }
  } else {
    const auto &p = st.alignedStore;
    const double invW8 = std::max(0.0, 1.0 / std::min(weff, 8.0) - 1.0 / 8.0);
    const double isGe32 = (actRowB >= 32) ? 1.0 : 0.0;
    double clsPerRow = static_cast<double>(ceilDivPos(actRowB, 128));
    const int64_t pitchBytes = op.pitchElements * eb;
    if (pitchBytes > 0 && (pitchBytes % 128 != 0) &&
        std::gcd(pitchBytes, int64_t(128)) < std::min<int64_t>(actRowB, 128)) {
      const double extraCl =
          (actRowB < 128) ? (static_cast<double>(actRowB) / 128.0) : 1.0;
      clsPerRow += 0.75 * extraCl;
    }
    const double cls = hEff * clsPerRow;
    const double tileKElems =
        (totalSeg * static_cast<double>(std::max<int64_t>(1, op.segmentCols))) /
        1024.0;
    const double tHot = p.cIterHotUs + p.cRowHotUs * hEff + p.cKbHotUs * kb;
    double tCold56 = p.cIterColdUs + p.cInvWeffColdUs * invW8 +
                     p.cClColdUs * cls +
                     (p.cRowColdUs + p.cRowGe32ColdUs * isGe32) * hEff +
                     p.cKbFirst64ColdUs * kbF64 + p.cKbTailColdUs * kbTail;
    if (op.is3DGapped && op.d1Slices > 1)
      tCold56 *= p.gapped3DRowScale;
    if (baseWarps >= 32)
      tCold56 *= p.w32Discount;
    if (eb >= 8)
      tCold56 *= p.eb8Scale;
    if (op.layout == SemiStructuredAxisLayout::OuterTransposed) {
      tCold56 *= p.colBScale;
      const double smemScale = (factor >= 4) ? p.smemTransF4Scale : 1.0;
      tCold56 +=
          smemScale * (p.smemTransBaseUs + p.smemTransUsPerKb * tileKbFull);
    }
    const double tColdP =
        tCold56 * (p.p1ColdFrac + (1.0 - p.p1ColdFrac) * alpha);
    tCore = (1.0 - coldRatio) * tHot + coldRatio * tColdP;
    if (factor >= 4) {
      tCore *= (1.0 + p.f4Penalty);
      if (p.f4SpillUsPerKb > 0.0)
        tCore += p.f4SpillUsPerKb * tileKbFull;
      if (p.f4SpillUsPerKElem > 0.0)
        tCore += p.f4SpillUsPerKElem * tileKElems;
    }
  }

  // SIMT-C / SIMT-D: Add unaligned scalarization delta (Mode 1 or Mode 2).
  const int64_t idealVecB = std::min<int64_t>(16, fullRowB);
  const bool mode2Unaligned = (op.simtPtrVecBytes < idealVecB);
  const bool mode1Unaligned =
      (op.maskKind == SemiStructuredMaskKind::ColDiscrete) ||
      (op.simtMaskVecBytes < std::min(idealVecB, op.simtPtrVecBytes));

  if (mode1Unaligned || mode2Unaligned) {
    const auto &up = op.isStore ? st.unalignStore : st.unalignLoad;
    const double elemsK =
        (hEff * static_cast<double>(std::max<int64_t>(1, op.activeCols))) /
        1024.0;
    const double vLoss = std::max(0.0, 1.0 - static_cast<double>(eb) / 16.0);
    double dt = 0.0;
    if (mode2Unaligned) {
      double d2 = (up.mode2CElUs * elemsK * vLoss + up.mode2CKbUs * kb) *
                  (1.0 + up.mode2CInvWeff / weff);
      if (factor >= 4 && up.mode2F4Scale > 1.0)
        d2 *= up.mode2F4Scale;
      else if (factor >= 2 && up.mode2F2Scale > 1.0)
        d2 *= up.mode2F2Scale;
      dt = std::max(dt, d2);
    }
    if (mode1Unaligned) {
      dt = std::max(dt, (up.mode1CElUs * elemsK * vLoss + up.mode1CKbUs * kb) *
                            (1.0 + up.mode1CInvWeff / weff));
    }
    tCore += dt;
  }

  return tCore;
}

} // namespace

llvm::Expected<std::shared_ptr<const SemiStructuredMemoryParameters>>
SemiStructuredMemoryParameters::load(llvm::StringRef path) {
  auto bufferOrErr = llvm::MemoryBuffer::getFile(path);
  if (!bufferOrErr)
    return llvm::createStringError(
        bufferOrErr.getError(),
        "failed to open semistructured_memory profile: %s", path.str().c_str());
  auto parsed = llvm::json::parse((*bufferOrErr)->getBuffer());
  if (!parsed)
    return parsed.takeError();
  const auto *root = parsed->getAsObject();
  if (!root)
    return llvm::createStringError(
        std::errc::invalid_argument,
        "semistructured_memory profile root must be a JSON object");

  auto params = std::make_shared<SemiStructuredMemoryParameters>();
  if (const auto *lb = root->getObject("launch_boundary_us")) {
    params->launch.simdHotUs =
        readNumberOr(*lb, "simd_hot", params->launch.simdHotUs);
    params->launch.simdColdUs =
        readNumberOr(*lb, "simd_cold", params->launch.simdColdUs);
    params->launch.simtHotUs =
        readNumberOr(*lb, "simt_hot", params->launch.simtHotUs);
    params->launch.simtColdUs =
        readNumberOr(*lb, "simt_cold", params->launch.simtColdUs);
  }
  if (const auto *sd = root->getObject("simd")) {
    if (const auto *p = sd->getObject("dma_load")) {
      auto &d = params->simd.dmaLoad;
      d.tIterHotUs = readNumberOr(*p, "t_iter_hot_us", d.tIterHotUs);
      d.tIterColdUs = readNumberOr(*p, "t_iter_cold_us", d.tIterColdUs);
      d.cRowHotP1Us = readNumberOr(*p, "c_row_hot_p1_us", d.cRowHotP1Us);
      d.cRowHotP56Us = readNumberOr(*p, "c_row_hot_p56_us", d.cRowHotP56Us);
      d.cRowColdP56Us = readNumberOr(*p, "c_row_cold_p56_us", d.cRowColdP56Us);
      d.cKbHotUs = readNumberOr(*p, "c_kb_hot_us", d.cKbHotUs);
      d.cKbColdUs = readNumberOr(*p, "c_kb_cold_us", d.cKbColdUs);
      d.gapped3DSliceUs =
          readNumberOr(*p, "gapped_3d_slice_us", d.gapped3DSliceUs);
      d.crossChannel3DScale =
          readNumberOr(*p, "cross_channel_3d_scale", d.crossChannel3DScale);
      d.rowSkipFrac = readNumberOr(*p, "row_skip_frac", d.rowSkipFrac);
      d.cRowUnalignClUs =
          readNumberOr(*p, "c_row_unalign_cl_us", d.cRowUnalignClUs);
      d.rowDiscHotBankSlope =
          readNumberOr(*p, "row_disc_hot_bank_slope", d.rowDiscHotBankSlope);
      d.colDiscVselUsPerKb =
          readNumberOr(*p, "col_disc_vsel_us_per_kb", d.colDiscVselUsPerKb);
      d.coldBurstMaxUs =
          readNumberOr(*p, "cold_burst_max_us", d.coldBurstMaxUs);
      d.coldBurstHalfMiB =
          readNumberOr(*p, "cold_burst_half_mib", d.coldBurstHalfMiB);
    }
    if (const auto *p = sd->getObject("dma_store")) {
      auto &d = params->simd.dmaStore;
      d.tIterUs = readNumberOr(*p, "t_iter_us", d.tIterUs);
      d.cRowHotP1Us = readNumberOr(*p, "c_row_hot_p1_us", d.cRowHotP1Us);
      d.cRowHotP56Us = readNumberOr(*p, "c_row_hot_p56_us", d.cRowHotP56Us);
      d.cRowColdGe128Us =
          readNumberOr(*p, "c_row_cold_ge128_us", d.cRowColdGe128Us);
      d.cRowColdLt128Us =
          readNumberOr(*p, "c_row_cold_lt128_us", d.cRowColdLt128Us);
      d.cKbHotUs = readNumberOr(*p, "c_kb_hot_us", d.cKbHotUs);
      d.cKbColdUs = readNumberOr(*p, "c_kb_cold_us", d.cKbColdUs);
      d.gapped3DSliceUs =
          readNumberOr(*p, "gapped_3d_slice_us", d.gapped3DSliceUs);
    }
    if (const auto *p = sd->getObject("scalar_load")) {
      auto &d = params->simd.scalarLoad;
      d.cRowHotUs = readNumberOr(*p, "c_row_hot_us", d.cRowHotUs);
      d.cRowColdUs = readNumberOr(*p, "c_row_cold_us", d.cRowColdUs);
      d.cElLoUs = readNumberOr(*p, "c_el_lo_us", d.cElLoUs);
      d.cElHiUs = readNumberOr(*p, "c_el_hi_us", d.cElHiUs);
      d.elKnee = readNumberOr(*p, "el_knee", d.elKnee);
      d.cCl32StepUs = readNumberOr(*p, "c_cl32_step_us", d.cCl32StepUs);
      d.colAElemHotUs = readNumberOr(*p, "colA_elem_hot_us", d.colAElemHotUs);
      d.colAElemColdUs =
          readNumberOr(*p, "colA_elem_cold_us", d.colAElemColdUs);
      d.colBElemHotUs = readNumberOr(*p, "colB_elem_hot_us", d.colBElemHotUs);
      d.colBElemColdUs =
          readNumberOr(*p, "colB_elem_cold_us", d.colBElemColdUs);
    }
    if (const auto *p = sd->getObject("scalar_store")) {
      auto &d = params->simd.scalarStore;
      d.cElemHotUs = readNumberOr(*p, "c_elem_hot_us", d.cElemHotUs);
      d.cElemColdUs = readNumberOr(*p, "c_elem_cold_us", d.cElemColdUs);
      d.rowDiscScale = readNumberOr(*p, "row_disc_scale", d.rowDiscScale);
      d.colAElemHotUs = readNumberOr(*p, "colA_elem_hot_us", d.colAElemHotUs);
      d.colAElemColdUs =
          readNumberOr(*p, "colA_elem_cold_us", d.colAElemColdUs);
    }
  }
  if (const auto *st = root->getObject("simt")) {
    if (const auto *p = st->getObject("aligned_load")) {
      auto &d = params->simt.alignedLoad;
      d.cIterHotUs = readNumberOr(*p, "c_iter_hot_us", d.cIterHotUs);
      d.cInvWeffHotUs = readNumberOr(*p, "c_inv_weff_hot_us", d.cInvWeffHotUs);
      d.cRowHotUs = readNumberOr(*p, "c_row_hot_us", d.cRowHotUs);
      d.cKbHotUs = readNumberOr(*p, "c_kb_hot_us", d.cKbHotUs);
      d.cI8KbHotUs = readNumberOr(*p, "c_i8_kb_hot_us", d.cI8KbHotUs);
      d.cIterColdUs = readNumberOr(*p, "c_iter_cold_us", d.cIterColdUs);
      d.cInvWeffColdUs =
          readNumberOr(*p, "c_inv_weff_cold_us", d.cInvWeffColdUs);
      d.cInvW1ColdUs = readNumberOr(*p, "c_inv_w1_cold_us", d.cInvW1ColdUs);
      d.cRowColdUs = readNumberOr(*p, "c_row_cold_us", d.cRowColdUs);
      d.cRowGe8ColdUs = readNumberOr(*p, "c_row_ge8_cold_us", d.cRowGe8ColdUs);
      d.cRowGe32ColdUs =
          readNumberOr(*p, "c_row_ge32_cold_us", d.cRowGe32ColdUs);
      d.cKbFirst64ColdUs =
          readNumberOr(*p, "c_kb_first64_cold_us", d.cKbFirst64ColdUs);
      d.cKbTailColdUs = readNumberOr(*p, "c_kb_tail_cold_us", d.cKbTailColdUs);
      d.cElemColdUs = readNumberOr(*p, "c_elem_cold_us", d.cElemColdUs);
      d.cI8KbColdUs = readNumberOr(*p, "c_i8_kb_cold_us", d.cI8KbColdUs);
      d.wMlpCold = readNumberOr(*p, "w_mlp_cold", d.wMlpCold);
      d.gapped3DRowScale =
          readNumberOr(*p, "gapped_3d_row_scale", d.gapped3DRowScale);
      d.crossChannel3DScale =
          readNumberOr(*p, "cross_channel_3d_scale", d.crossChannel3DScale);
      d.rowSkipFrac = readNumberOr(*p, "row_skip_frac", d.rowSkipFrac);
      d.p1ColdFrac = readNumberOr(*p, "p1_cold_frac", d.p1ColdFrac);
      d.threadSpillKneeRegs =
          readNumberOr(*p, "thread_spill_knee_regs", d.threadSpillKneeRegs);
      d.threadSpillUsPerKReg =
          readNumberOr(*p, "thread_spill_us_per_kreg", d.threadSpillUsPerKReg);
      d.coreSpillKneeKRegs =
          readNumberOr(*p, "core_spill_knee_kregs", d.coreSpillKneeKRegs);
      d.coreSpillUsPerKReg =
          readNumberOr(*p, "core_spill_us_per_kreg", d.coreSpillUsPerKReg);
      d.coreSpillOverlapAlpha =
          readNumberOr(*p, "core_spill_overlap_alpha", d.coreSpillOverlapAlpha);
      d.fSpillUsPerKb = readNumberOr(*p, "f_spill_us_per_kb", d.fSpillUsPerKb);
      d.fSpillKneeKb = readNumberOr(*p, "f_spill_knee_kb", d.fSpillKneeKb);
      d.f4Penalty = readNumberOr(*p, "f4_penalty", d.f4Penalty);
      d.w64Penalty = readNumberOr(*p, "w64_penalty", d.w64Penalty);
      d.smemTransBaseUs =
          readNumberOr(*p, "smem_trans_base_us", d.smemTransBaseUs);
      d.smemTransUsPerKb =
          readNumberOr(*p, "smem_trans_us_per_kb", d.smemTransUsPerKb);
      d.smemTransF4Scale =
          readNumberOr(*p, "smem_trans_f4_scale", d.smemTransF4Scale);
      d.coldBurstMaxUs =
          readNumberOr(*p, "cold_burst_max_us", d.coldBurstMaxUs);
      d.coldBurstHalfMiB =
          readNumberOr(*p, "cold_burst_half_mib", d.coldBurstHalfMiB);
    }
    if (const auto *p = st->getObject("aligned_store")) {
      auto &d = params->simt.alignedStore;
      d.cIterHotUs = readNumberOr(*p, "c_iter_hot_us", d.cIterHotUs);
      d.cRowHotUs = readNumberOr(*p, "c_row_hot_us", d.cRowHotUs);
      d.cKbHotUs = readNumberOr(*p, "c_kb_hot_us", d.cKbHotUs);
      d.cIterColdUs = readNumberOr(*p, "c_iter_cold_us", d.cIterColdUs);
      d.cInvWeffColdUs =
          readNumberOr(*p, "c_inv_weff_cold_us", d.cInvWeffColdUs);
      d.cClColdUs = readNumberOr(*p, "c_cl_cold_us", d.cClColdUs);
      d.cRowColdUs = readNumberOr(*p, "c_row_cold_us", d.cRowColdUs);
      d.cRowGe32ColdUs =
          readNumberOr(*p, "c_row_ge32_cold_us", d.cRowGe32ColdUs);
      d.cKbFirst64ColdUs =
          readNumberOr(*p, "c_kb_first64_cold_us", d.cKbFirst64ColdUs);
      d.cKbTailColdUs = readNumberOr(*p, "c_kb_tail_cold_us", d.cKbTailColdUs);
      d.gapped3DRowScale =
          readNumberOr(*p, "gapped_3d_row_scale", d.gapped3DRowScale);
      d.p1ColdFrac = readNumberOr(*p, "p1_cold_frac", d.p1ColdFrac);
      d.w32Discount = readNumberOr(*p, "w32_discount", d.w32Discount);
      d.f4Penalty = readNumberOr(*p, "f4_penalty", d.f4Penalty);
      d.f4SpillUsPerKb =
          readNumberOr(*p, "f4_spill_us_per_kb", d.f4SpillUsPerKb);
      d.f4SpillUsPerKElem =
          readNumberOr(*p, "f4_spill_us_per_kelem", d.f4SpillUsPerKElem);
      d.eb8Scale = readNumberOr(*p, "eb8_scale", d.eb8Scale);
      d.coldBurstMaxUs =
          readNumberOr(*p, "cold_burst_max_us", d.coldBurstMaxUs);
      d.coldBurstHalfMiB =
          readNumberOr(*p, "cold_burst_half_mib", d.coldBurstHalfMiB);
      d.colBScale = readNumberOr(*p, "colB_scale", d.colBScale);
      d.smemTransBaseUs =
          readNumberOr(*p, "smem_trans_base_us", d.smemTransBaseUs);
      d.smemTransUsPerKb =
          readNumberOr(*p, "smem_trans_us_per_kb", d.smemTransUsPerKb);
      d.smemTransF4Scale =
          readNumberOr(*p, "smem_trans_f4_scale", d.smemTransF4Scale);
    }
    auto loadUnalign = [](const llvm::json::Object *p,
                          SimtUnalignDeltaParams &d) {
      if (!p)
        return;
      d.mode1CElUs = readNumberOr(*p, "mode1_c_el_us", d.mode1CElUs);
      d.mode1CInvWeff = readNumberOr(*p, "mode1_c_inv_weff", d.mode1CInvWeff);
      d.mode1CKbUs = readNumberOr(*p, "mode1_c_kb_us", d.mode1CKbUs);
      d.mode2CElUs = readNumberOr(*p, "mode2_c_el_us", d.mode2CElUs);
      d.mode2CInvWeff = readNumberOr(*p, "mode2_c_inv_weff", d.mode2CInvWeff);
      d.mode2CKbUs = readNumberOr(*p, "mode2_c_kb_us", d.mode2CKbUs);
      d.mode2F2Scale = readNumberOr(*p, "mode2_f2_scale", d.mode2F2Scale);
      d.mode2F4Scale = readNumberOr(*p, "mode2_f4_scale", d.mode2F4Scale);
    };
    loadUnalign(st->getObject("unalign_load"), params->simt.unalignLoad);
    loadUnalign(st->getObject("unalign_store"), params->simt.unalignStore);
    if (const auto *p = st->getObject("form_a")) {
      auto &d = params->simt.formA;
      d.loadElemHotUs = readNumberOr(*p, "load_elem_hot_us", d.loadElemHotUs);
      d.loadElemColdUs =
          readNumberOr(*p, "load_elem_cold_us", d.loadElemColdUs);
      d.loadInvWeff = readNumberOr(*p, "load_inv_weff", d.loadInvWeff);
      d.loadF4Penalty = readNumberOr(*p, "load_f4_penalty", d.loadF4Penalty);
      d.loadP1Scale = readNumberOr(*p, "load_p1_scale", d.loadP1Scale);
      d.storeElemEb1Us =
          readNumberOr(*p, "store_elem_eb1_us", d.storeElemEb1Us);
      d.storeElemEb2Us =
          readNumberOr(*p, "store_elem_eb2_us", d.storeElemEb2Us);
      d.storeElemEb4Us =
          readNumberOr(*p, "store_elem_eb4_us", d.storeElemEb4Us);
      d.storeElemEb8Us =
          readNumberOr(*p, "store_elem_eb8_us", d.storeElemEb8Us);
      d.storeP1Scale = readNumberOr(*p, "store_p1_scale", d.storeP1Scale);
    }
  }
  if (const auto *sys = root->getObject("system")) {
    auto &d = params->system;
    d.wsHalfMiB = readNumberOr(*sys, "ws_half_mib", d.wsHalfMiB);
    d.defaultColdHbmRatio =
        readNumberOr(*sys, "default_cold_hbm_ratio", d.defaultColdHbmRatio);
    d.defaultRowDiscActiveRatio = readNumberOr(
        *sys, "default_row_disc_active_ratio", d.defaultRowDiscActiveRatio);
    d.hbmBwRoofGBs = readNumberOr(*sys, "hbm_bw_roof_gbs", d.hbmBwRoofGBs);
    d.l2BwRoofGBs = readNumberOr(*sys, "l2_bw_roof_gbs", d.l2BwRoofGBs);
    d.multiOpOverlapFactor =
        readNumberOr(*sys, "multi_op_overlap_factor", d.multiOpOverlapFactor);
    d.companionContigBaseUs =
        readNumberOr(*sys, "companion_contig_base_us", d.companionContigBaseUs);
    d.companionContigHotUsPerKb = readNumberOr(
        *sys, "companion_contig_hot_us_per_kb", d.companionContigHotUsPerKb);
    d.companionContigColdUsPerKb = readNumberOr(
        *sys, "companion_contig_cold_us_per_kb", d.companionContigColdUsPerKb);
    d.simtCompanionContigColdUsPerKb =
        readNumberOr(*sys, "simt_companion_contig_cold_us_per_kb",
                     d.companionContigColdUsPerKb);
    d.simtScopeFixedUs =
        readNumberOr(*sys, "simt_scope_fixed_us", d.simtScopeFixedUs);
    d.simtScopeBridgeUsPerKb = readNumberOr(*sys, "simt_scope_bridge_us_per_kb",
                                            d.simtScopeBridgeUsPerKb);
    d.simtScopeWideCutBytes = readNumberOr(*sys, "simt_scope_wide_cut_bytes",
                                           d.simtScopeWideCutBytes);
    d.simtScopeWideBridgeUsPerKb = readNumberOr(
        *sys, "simt_scope_wide_bridge_us_per_kb", d.simtScopeWideBridgeUsPerKb);
  }
  return params;
}

std::optional<SemiStructuredOpDesc>
SemiStructuredMemoryCostModel::classifyAccess(const StageMemoryAccess &access,
                                              bool stageHasRowMajorConsumer) {
  if (access.count <= 0.0 || access.elementBits <= 0 || access.shape.size() < 2)
    return std::nullopt;
  if (!access.addressDependsOnLoadedIndex)
    return std::nullopt;

  const size_t rank = access.shape.size();
  const int64_t eb = std::max<int64_t>(1, (access.elementBits + 7) / 8);
  int64_t totalElems = 1;
  for (int64_t d : access.shape) {
    if (d <= 0)
      return std::nullopt;
    totalElems *= d;
  }

  const uint32_t umask = access.unstructuredAxisMask;
  const int64_t provContig = access.provenContiguousElements();
  const bool lastUnstruct = (umask & (uint32_t(1) << (rank - 1))) != 0;

  // Reject purely unstructured multi-D (every axis with dim > 1 is
  // unstructured).
  if (umask != 0) {
    bool anyStructAxis = false;
    for (size_t ax = 0; ax < rank; ++ax) {
      if (access.shape[ax] > 1 && (umask & (uint32_t(1) << ax)) == 0)
        anyStructAxis = true;
    }
    // Special case: (R, 1) with dim 0 unstructured and dim 1 == 1 is valid
    // 2B/4B row-indirect gather (e.g. b231 width=2B shape=[1024, 1]).
    if (!anyStructAxis && !(rank == 2 && access.shape[1] == 1 && !lastUnstruct))
      return std::nullopt;
  }

  SemiStructuredOpDesc desc;
  desc.isStore = access.store;
  desc.elementBits = access.elementBits;
  desc.count = access.count;
  desc.basePointerId = access.basePointerId;
  desc.pitchElements = access.indirectAxisPitchElements.value_or(0);
  desc.simtPtrVecBytes =
      access.simtPtrVecBytes > 0 ? access.simtPtrVecBytes : 16;
  desc.simtMaskVecBytes =
      access.simtMaskVecBytes > 0 ? access.simtMaskVecBytes : 16;

  auto axisStride = [&](size_t ax) -> std::optional<int64_t> {
    if (ax < access.strides.size())
      return access.strides[ax];
    return std::nullopt;
  };

  if (rank == 2) {
    const int64_t R = access.shape[0];
    const int64_t C = access.shape[1];
    const bool dim0Unstruct = (umask & 1u) != 0;
    const bool dim1Unstruct = (umask & 2u) != 0;
    const auto s0 = axisStride(0);
    const auto s1 = axisStride(1);

    if (dim1Unstruct && !dim0Unstruct) {
      // Column-indirect (dim 1 indirect, dim 0 structured).
      if ((s0 && *s0 == 1) ||
          (!access.hasUnitInnerStride() && provContig >= R && R > 1)) {
        // Form B: column-major `r[:, None] * 1 + idx[None, :] * P`.
        desc.layout = SemiStructuredAxisLayout::OuterTransposed;
        desc.totalSegments = C;
        desc.segmentCols = R;
        desc.needsSmemTranspose = !access.store && stageHasRowMajorConsumer;
      } else {
        // Form A: row-major `r[:, None] * P + idx[None, :]` (P > 1).
        desc.layout = SemiStructuredAxisLayout::NoUnitStride;
        desc.totalSegments = R;
        desc.segmentCols = C;
      }
    } else if (umask == 0 && (s0 && *s0 == 1) && !access.hasUnitInnerStride() &&
               R > 1) {
      // Fallback Form B detection when umask == 0 (OffsetAnalysis absent).
      desc.layout = SemiStructuredAxisLayout::OuterTransposed;
      desc.totalSegments = C;
      desc.segmentCols = R;
      desc.needsSmemTranspose = !access.store && stageHasRowMajorConsumer;
    } else {
      // Standard 2D row-indirect: InnermostContig when col stride == 1 (or
      // C==1), or NoUnitStride when col stride > 1 (no contiguous axis,
      // identical to Form A).
      if (s1 && *s1 > 1 && C > 1) {
        desc.layout = SemiStructuredAxisLayout::NoUnitStride;
        desc.totalSegments = R;
        desc.segmentCols = C;
      } else {
        desc.layout = SemiStructuredAxisLayout::InnermostContig;
        desc.totalSegments = R;
        desc.segmentCols = C;
      }
    }
  } else {
    // Rank >= 3: unify onto InnermostContig segments (3D Ax0 Packed/Gapped,
    // 3D Ax1, 3D Dual-Indirect [D0_ind, D1_ind, D2]), or NoUnitStride when the
    // innermost structured axis has stride > 1.
    if (lastUnstruct)
      return std::nullopt;
    const int64_t Dlast = access.shape.back();
    const auto sLast = axisStride(rank - 1);
    if (sLast && *sLast > 1 && Dlast > 1) {
      desc.layout = SemiStructuredAxisLayout::NoUnitStride;
      desc.totalSegments = totalElems / Dlast;
      desc.segmentCols = Dlast;
      desc.d1Slices = 1;
      desc.is3DGapped = false;
    } else if (sLast && *sLast != 1 && Dlast > 1) {
      return std::nullopt;
    } else {
      // Check if 3D Ax0 Packed (all inner structured dims are contiguous).
      const int64_t outer0 = access.shape[0];
      const int64_t innerRest = totalElems / outer0;
      const bool onlyDim0Unstruct = (umask == 1u);
      const bool onlyDim1Unstruct = (rank == 3 && umask == 2u);
      if (onlyDim0Unstruct && provContig >= innerRest) {
        desc.layout = SemiStructuredAxisLayout::InnermostContig;
        desc.totalSegments = outer0;
        desc.segmentCols = innerRest;
        desc.is3DGapped = false;
        desc.d1Slices = 1;
      } else if ((onlyDim0Unstruct || onlyDim1Unstruct) && rank == 3) {
        // 3D Ax0 Gapped or 3D Ax1 Indirect:
        // SIMT visits all D0*D1 segments; SIMD coalesces the structured middle
        // dimension into nBurst = d1Slices, issuing only D_ind 2D-DMAs.
        desc.layout = SemiStructuredAxisLayout::InnermostContig;
        desc.totalSegments = totalElems / Dlast;
        desc.segmentCols = Dlast;
        const int64_t dInd =
            onlyDim0Unstruct ? access.shape[0] : access.shape[1];
        const int64_t dStruct =
            onlyDim0Unstruct ? access.shape[1] : access.shape[0];
        desc.d1Slices = std::max<int64_t>(1, dStruct);
        desc.is3DGapped = desc.d1Slices > 1;
        desc.is3DCrossChannel = onlyDim1Unstruct;
        desc.simdLoopSegments = std::max<int64_t>(1, dInd);
      } else {
        desc.layout = SemiStructuredAxisLayout::InnermostContig;
        desc.totalSegments = totalElems / Dlast;
        desc.segmentCols = Dlast;
        desc.d1Slices = 1;
        desc.is3DGapped = false;
      }
    }
  }

  desc.activeSegments = desc.totalSegments;
  if (!desc.is3DGapped)
    desc.simdLoopSegments = desc.totalSegments;
  desc.activeCols = desc.segmentCols;
  desc.simdInnerBytes = desc.segmentCols * eb;

  // Mask classification & active segment/col bounds.
  if (access.masked) {
    if (access.isDiscreteMask || access.isLoadedDiscreteMask) {
      desc.maskKind = access.maskDependsOnInnerAxis
                          ? SemiStructuredMaskKind::ColDiscrete
                          : SemiStructuredMaskKind::RowDiscrete;
      desc.activeMaskRatio =
          (access.activeElementRatio > 0.0 && access.activeElementRatio < 0.999)
              ? access.activeElementRatio
              : 0.75;
    } else {
      desc.maskKind = SemiStructuredMaskKind::Interval;
      if (access.staticMaskRowBound &&
          desc.layout == SemiStructuredAxisLayout::InnermostContig) {
        const int64_t bound = std::clamp(*access.staticMaskRowBound, int64_t(1),
                                         desc.totalSegments);
        desc.activeSegments = bound;
      }
      if (access.staticMaskColBound &&
          desc.layout == SemiStructuredAxisLayout::InnermostContig) {
        const int64_t bound = std::clamp(*access.staticMaskColBound, int64_t(1),
                                         desc.segmentCols);
        desc.activeCols = bound;
      }
      if (access.activeElementRatio > 0.0 &&
          access.activeElementRatio < 0.999) {
        desc.activeMaskRatio = access.activeElementRatio;
        if (!access.staticMaskRowBound && !access.staticMaskColBound &&
            !access.maskDependsOnInnerAxis) {
          const int64_t estRows =
              std::max<int64_t>(1, static_cast<int64_t>(std::llround(
                                       static_cast<double>(desc.totalSegments) *
                                       access.activeElementRatio)));
          desc.activeSegments = estRows;
        }
      }
    }
  }
  if (!desc.is3DGapped && desc.isStore)
    desc.simdLoopSegments = desc.activeSegments;

  // Re-verify SIMT Mode-2 alignment if static pitchElements is known.
  if (desc.layout == SemiStructuredAxisLayout::InnermostContig &&
      desc.pitchElements > 0) {
    const int64_t pitchBytes = desc.pitchElements * eb;
    int64_t pitchAlign = 16;
    while (pitchAlign > eb && (pitchBytes % pitchAlign != 0))
      pitchAlign /= 2;
    desc.simtPtrVecBytes = std::min(desc.simtPtrVecBytes, pitchAlign);
  } else if (desc.layout == SemiStructuredAxisLayout::OuterTransposed) {
    // Form B is contiguous along dim 0 (stride[0] == 1), so vector width is
    // governed by pitchElements along the indirect dim 1 rather than the
    // non-contiguous innermost dim 1 reported by StageMemoryAccess.
    int64_t pitchAlign = 16;
    if (desc.pitchElements > 0) {
      const int64_t pitchBytes = desc.pitchElements * eb;
      while (pitchAlign > eb && (pitchBytes % pitchAlign != 0))
        pitchAlign /= 2;
    }
    desc.simtPtrVecBytes = pitchAlign;
  }

  return desc;
}

bool SemiStructuredMemoryCostModel::tryClaimStage(
    const LogicalStage &stage, std::vector<SemiStructuredOpDesc> &outOps,
    bool &outHasLoopAccum) {
  outOps.clear();
  outHasLoopAccum = true;
  if (stage.features.hasDot || stage.features.hasAtomicMemory ||
      stage.features.hasPrefixScan)
    return false;
  if (stage.workload.memoryAccesses.empty())
    return false;

  const bool hasRowMajorConsumer =
      stage.features.hasReduction || !stage.workload.operationCounts.empty() ||
      llvm::any_of(stage.workload.memoryAccesses,
                   [](const StageMemoryAccess &a) { return a.store; });

  std::vector<SemiStructuredOpDesc> claimed;
  int semiCount = 0;
  bool anyLoad = false;
  bool anyStore = false;

  for (const StageMemoryAccess &access : stage.workload.memoryAccesses) {
    if (access.count <= 0.0 || access.elementBits <= 0 || access.shape.empty())
      continue;
    if (access.addressDependsOnLoadedIndex) {
      auto desc = classifyAccess(access, hasRowMajorConsumer);
      if (!desc)
        return false; // Pure 1D or unsupported indirect op in same stage.
      anyLoad |= !desc->isStore;
      anyStore |= desc->isStore;
      claimed.push_back(*desc);
      ++semiCount;
    } else {
      // Companion contiguous op (e.g. idx load or contiguous dst store) in the
      // same stage: only claim if it's straightforward contiguous/1D.
      if (!access.isFlatContiguous() && !access.isRuntimeRowContiguous() &&
          access.effectiveRank() > 1)
        return false;
      int64_t elems = 1;
      for (int64_t d : access.shape)
        elems *= std::max<int64_t>(1, d);
      const int64_t eb = std::max<int64_t>(1, (access.elementBits + 7) / 8);
      SemiStructuredOpDesc comp;
      comp.isStore = access.store;
      comp.isCompanionContiguous = true;
      comp.elementBits = access.elementBits;
      comp.contiguousBytes = elems * eb;
      comp.count = access.count;
      anyLoad |= !comp.isStore;
      anyStore |= comp.isStore;
      claimed.push_back(comp);
    }
  }

  if (semiCount == 0)
    return false;

  // A live fp32 accumulator register exists alongside the loaded operand only
  // when there is an accumulation loop, a reduction, or in-stage elementwise
  // compute without a streaming store. Pure single-shot gathers (e.g. b231
  // random_plain) hold only the loaded operand (`eb` bytes/elem).
  outHasLoopAccum = (stage.features.hasLoop && stage.iterationCount > 1) ||
                    stage.features.hasReduction ||
                    (!stage.workload.operationCounts.empty() && !anyStore);
  for (SemiStructuredOpDesc &op : claimed)
    op.hasLoopAccum = outHasLoopAccum;
  outOps = std::move(claimed);
  return true;
}

double SemiStructuredMemoryCostModel::estimateOpFootprintBytes(
    const SemiStructuredOpDesc &op) {
  if (op.isCompanionContiguous)
    return static_cast<double>(op.contiguousBytes) * op.count;
  // Indirect table size is generally unknown at compile time unless pitch &
  // total segments imply a large footprint; returning 0 causes
  // computeColdHbmRatio to use default_cold_hbm_ratio (1.0 = Cold HBM).
  return 0.0;
}

double SemiStructuredMemoryCostModel::computeColdHbmRatio(
    const SemiStructuredMemoryParameters &params, int64_t workingSetBytes,
    bool /*isStore*/) {
  if (workingSetBytes <= 0)
    return std::clamp(params.system.defaultColdHbmRatio, 0.0, 1.0);
  const double wsMiB = static_cast<double>(workingSetBytes) / (1024.0 * 1024.0);
  const double half = std::max(0.1, params.system.wsHalfMiB);
  return std::clamp(wsMiB / (wsMiB + half), 0.0, 1.0);
}

SemiStructuredMemoryCostModel::EvalResult
SemiStructuredMemoryCostModel::evaluateStageOps(
    const SemiStructuredMemoryParameters &params, StageMode mode,
    bool localScope, llvm::ArrayRef<SemiStructuredOpDesc> ops,
    int64_t logicalPrograms, int64_t physicalCores, int64_t baseWarps,
    int64_t superblockFactor, int64_t iterations, double coldHbmRatio) {
  EvalResult res;
  if (ops.empty())
    return res;

  const int64_t gLogical = std::max<int64_t>(1, logicalPrograms);
  const int64_t pCores = std::max<int64_t>(1, physicalCores);
  const int64_t activeCores = std::min(gLogical, pCores);
  const int64_t factor =
      (mode == StageMode::SIMT) ? std::max<int64_t>(1, superblockFactor) : 1;
  const int64_t wBase = std::max<int64_t>(1, baseWarps);
  const int64_t kIters = std::max<int64_t>(1, iterations);
  const double cold = std::clamp(coldHbmRatio, 0.0, 1.0);

  // Programs per most-loaded physical core: Q = ceil(g / min(g, P)).
  const int64_t progPerCore = ceilDivPos(gLogical, activeCores);
  const int64_t fullGroups = progPerCore / factor;
  const int64_t tailProgs = progPerCore % factor;
  // Whole-kernel SIMT executes `fullGroups` F-wide groups + optional tail;
  // localScope SIMT executes per-tile bridge across all `progPerCore` tiles.
  const double tileMultiplicity = static_cast<double>(progPerCore);
  const double groupMultiplicity =
      static_cast<double>(fullGroups + (tailProgs > 0 ? 1 : 0));

  double perIterOpSumUs = 0.0;
  double totalBytesPerTile = 0.0;
  int64_t maxRowBytes = 0;
  int semiOpCount = 0;

  for (const SemiStructuredOpDesc &op : ops) {
    const double opCount = std::max(0.0, op.count);
    if (opCount <= 0.0)
      continue;
    double tUs = 0.0;
    if (mode == StageMode::SIMD) {
      tUs = evalSimdOpUs(params, op, activeCores, cold);
    } else {
      tUs = evalSimtOpUs(params, op, wBase, factor, activeCores, cold);
    }
    perIterOpSumUs += opCount * tUs;
    if (!op.isCompanionContiguous) {
      ++semiOpCount;
      const int64_t eb = std::max<int64_t>(1, (op.elementBits + 7) / 8);
      const int64_t rowB = op.activeCols * eb;
      maxRowBytes = std::max(maxRowBytes, rowB);
      totalBytesPerTile += opCount * static_cast<double>(op.activeSegments) *
                           static_cast<double>(std::max<int64_t>(
                               128, ((rowB + 127) / 128) * 128));
    } else {
      totalBytesPerTile += opCount * static_cast<double>(op.contiguousBytes);
    }
  }

  // Layer 2: Multi-op pipeline overlap when >= 2 semi-structured ops share a
  // stage.
  if (semiOpCount >= 2)
    perIterOpSumUs *= params.system.multiOpOverlapFactor;

  // Layer 5: Local SIMT scope (`mixed_simd_simt`) SMEM bridge tax.
  if (mode == StageMode::SIMT && localScope) {
    const auto &sys = params.system;
    const double tileKb = totalBytesPerTile / 1024.0;
    double bridgeUs =
        sys.simtScopeFixedUs + sys.simtScopeBridgeUsPerKb * tileKb;
    if (maxRowBytes > static_cast<int64_t>(sys.simtScopeWideCutBytes)) {
      bridgeUs += sys.simtScopeWideBridgeUsPerKb * tileKb;
    }
    perIterOpSumUs += bridgeUs;
  }

  // Total per-core execution time across all waves and K loop iterations.
  // On Cold HBM, touching a large random table incurs a once-per-kernel cold
  // L2/TLB miss burst bounded by cold_burst_max_us (both SIMD DMA load and
  // SIMT aligned load/store).
  double coldBurstUs = 0.0;
  if (cold > 0.0 && activeCores > 1) {
    const double alpha =
        std::min(1.0, static_cast<double>(activeCores - 1) / 55.0);
    double loadDataMiB = 0.0;
    double simdDmaLoadClMiB = 0.0;
    double storeClMiB = 0.0;
    for (const SemiStructuredOpDesc &op : ops) {
      if (op.isCompanionContiguous ||
          op.layout == SemiStructuredAxisLayout::NoUnitStride)
        continue;
      const int64_t eb = std::max<int64_t>(1, (op.elementBits + 7) / 8);
      const int64_t rowB = std::max<int64_t>(1, op.activeCols * eb);
      const int64_t ubRowB = std::max<int64_t>(1, op.simdInnerBytes);
      const double clPerRow = static_cast<double>(ceilDivPos(rowB, 128));
      double randRows =
          (op.is3DGapped && op.d1Slices > 1)
              ? static_cast<double>(std::max<int64_t>(1, op.simdLoopSegments))
              : static_cast<double>(std::max<int64_t>(1, op.activeSegments));
      // On SIMT, 3D Ax0 Gapped touches all D0*D1 segments, whereas 3D Ax1
      // Cross-Channel reuses the same `simdLoopSegments` random indices across
      // structured outer channels.
      double simtRandRows =
          op.is3DCrossChannel
              ? static_cast<double>(std::max<int64_t>(1, op.simdLoopSegments))
              : static_cast<double>(std::max<int64_t>(1, op.activeSegments));
      if (op.maskKind == SemiStructuredMaskKind::RowDiscrete) {
        const double actRows =
            std::max(1.0, static_cast<double>(op.totalSegments) *
                              std::clamp(op.activeMaskRatio, 0.05, 1.0));
        randRows = actRows;
        simtRandRows = actRows;
      }
      double clMiB = static_cast<double>(gLogical) *
                     static_cast<double>(kIters) * op.count * randRows *
                     clPerRow * 128.0 / 1.0e6;
      const double dataMiB = static_cast<double>(gLogical) *
                             static_cast<double>(kIters) * op.count *
                             simtRandRows * static_cast<double>(rowB) / 1.0e6;
      if (op.is3DCrossChannel) {
        const double cc = (mode == StageMode::SIMD)
                              ? params.simd.dmaLoad.crossChannel3DScale
                              : params.simt.alignedLoad.crossChannel3DScale;
        clMiB *= cc * cc;
      }
      if (op.isStore) {
        storeClMiB += clMiB;
      } else {
        loadDataMiB += dataMiB;
        if (op.layout == SemiStructuredAxisLayout::InnermostContig &&
            ubRowB >= 32 && (ubRowB % 32 == 0))
          simdDmaLoadClMiB += clMiB;
      }
    }
    if (mode == StageMode::SIMD) {
      if (simdDmaLoadClMiB > 0.0 && params.simd.dmaLoad.coldBurstMaxUs > 0.0) {
        const auto &dp = params.simd.dmaLoad;
        coldBurstUs +=
            cold * alpha * dp.coldBurstMaxUs *
            (simdDmaLoadClMiB /
             (simdDmaLoadClMiB + std::max(0.1, dp.coldBurstHalfMiB)));
      }
    } else {
      if (loadDataMiB > 0.0 && params.simt.alignedLoad.coldBurstMaxUs > 0.0) {
        const auto &lp = params.simt.alignedLoad;
        // Cold multi-core random load pays a ~260 ns HBM pipeline-fill floor
        // plus a piecewise-linear L2-capacity ramp centered at coldBurstHalfMiB
        // (0 below 0.375*h ~= 0.15 MiB, full burst above 1.625*h ~= 0.65 MiB).
        const double h = std::max(0.1, lp.coldBurstHalfMiB);
        const double loMiB = 0.375 * h;
        const double hiMiB = 1.625 * h;
        const double sat =
            std::clamp((loadDataMiB - loMiB) / (hiMiB - loMiB), 0.0, 1.0);
        const double fillFloorUs = std::min(0.26, lp.coldBurstMaxUs);
        const double burstSpanUs = lp.coldBurstMaxUs - fillFloorUs;
        coldBurstUs += cold * alpha * (fillFloorUs + burstSpanUs * sat);
      }
      if (storeClMiB > 0.0 && params.simt.alignedStore.coldBurstMaxUs > 0.0) {
        const auto &sp = params.simt.alignedStore;
        coldBurstUs +=
            cold * alpha * sp.coldBurstMaxUs *
            (storeClMiB / (storeClMiB + std::max(0.1, sp.coldBurstHalfMiB)));
      }
    }
  }

  const double totalCoreUs = coldBurstUs + tileMultiplicity *
                                               static_cast<double>(kIters) *
                                               perIterOpSumUs;
  const double oneWaveUs =
      (mode == StageMode::SIMT ? static_cast<double>(factor) : 1.0) *
      static_cast<double>(kIters) * perIterOpSumUs;

  // System-level HBM/L2 aggregate bandwidth roofline floor.
  const double totalChipBytes = static_cast<double>(gLogical) *
                                static_cast<double>(kIters) * totalBytesPerTile;
  const double effBwGBs = (1.0 - cold) * params.system.l2BwRoofGBs +
                          cold * params.system.hbmBwRoofGBs;
  const double bwRoofUs =
      (effBwGBs > 0.0) ? (totalChipBytes / (effBwGBs * 1e3)) : 0.0;

  const double finalUs = std::max(totalCoreUs, bwRoofUs);
  (void)groupMultiplicity;

  res.totalCycles = finalUs * 1000.0;
  res.singleWaveCycles = oneWaveUs * 1000.0;
  res.hbmRoofCycles = bwRoofUs * 1000.0;
  res.coldHbmRatio = cold;
  res.applied = true;
  return res;
}

} // namespace mlir::ascend
