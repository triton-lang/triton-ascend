//===- SemiStructuredMemoryCostModel.h - Unified semi-structured model ----===//
//
// Unified, JSON-parameterized physical cost model for Ascend 950PR
// semi-structured (mixed structured + indirect axis) load/store accesses.
// Covers 9 orthogonal sub-scenarios:
//   - SIMD-A: 32B-aligned segmented DMA load (2D/3D)
//   - SIMD-B: 32B-aligned segmented DMA store (2D/3D, incl. 128B RFO cliff)
//   - SIMD-C: Unaligned (<32B, 48B, 3D-16B) / Col-Indirect scalarized load
//   - SIMD-D: Unaligned / Row-Discrete Store / Col-Indirect scalarized store
//   - SIMT-A: Aligned wide segmented load (2D/3D, Form B + SMEM transpose)
//   - SIMT-B: Aligned wide segmented store (2D/3D, Row-Discrete, Form B)
//   - SIMT-C: Unaligned Mode-1 (col mask) / Mode-2 (pitch) scalarized load
//   - SIMT-D: Unaligned Mode-1 / Mode-2 scalarized store
//   - SIMT-E: No-unit-stride (Col-Indirect Form A, P > 1) uncoalesced
//   load/store
//
//===----------------------------------------------------------------------===//
#ifndef ASCENDMODEL_ROUTEMODEL_MODELS_SEMISTRUCTUREDMEMORYCOSTMODEL_H
#define ASCENDMODEL_ROUTEMODEL_MODELS_SEMISTRUCTUREDMEMORYCOSTMODEL_H

#include "AscendModel/RouteModel/StageRouteCostModel.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace mlir::ascend {

struct LogicalStage;

/// Immutable calibrated parameter table loaded from
/// profiles/semistructured_memory/ascend_950pr_v1.json.
/// All fitted times in JSON are microseconds (1 us = 1000 SYS_CNT cycles @ 1
/// GHz).
class SemiStructuredMemoryParameters {
public:
  struct LaunchBoundaryParams {
    double simdHotUs = 0.78;
    double simdColdUs = 1.05;
    double simtHotUs = 0.85;
    double simtColdUs = 1.05;
  };

  struct SimdDmaLoadParams {
    double tIterHotUs = 0.11;
    double tIterColdUs = 0.17;
    double cRowHotP1Us = 0.0175;
    double cRowHotP56Us = 0.0165;
    double cRowColdP56Us = 0.0492;
    double cKbHotUs = 0.0005;
    double cKbColdUs = 0.0298;
    double gapped3DSliceUs = 0.015;
    double crossChannel3DScale = 1.0;
    double rowSkipFrac = 0.30;
    double cRowUnalignClUs = 0.006;
    double rowDiscHotBankSlope = 5.5;
    double colDiscVselUsPerKb = 0.005;
    double coldBurstMaxUs = 0.0;
    double coldBurstHalfMiB = 0.5;
  };

  struct SimdDmaStoreParams {
    double tIterUs = 0.02;
    double cRowHotP1Us = 0.083;
    double cRowHotP56Us = 0.092;
    double cRowColdGe128Us = 0.144;
    double cRowColdLt128Us = 0.192;
    double cKbHotUs = 0.0;
    double cKbColdUs = 0.002;
    double gapped3DSliceUs = 0.010;
  };

  struct SimdScalarLoadParams {
    double cRowHotUs = 0.102;
    double cRowColdUs = 0.314;
    double cElLoUs = 0.0027;
    double cElHiUs = 0.0101;
    double elKnee = 15.0;
    double cCl32StepUs = 0.0178;
    double colAElemHotUs = 0.0188;
    double colAElemColdUs = 0.0254;
    double colBElemHotUs = 0.0725;
    double colBElemColdUs = 0.0907;
  };

  struct SimdScalarStoreParams {
    double cElemHotUs = 0.0957;
    double cElemColdUs = 0.1146;
    double rowDiscScale = 0.778;
    double colAElemHotUs = 0.2930;
    double colAElemColdUs = 0.3370;
  };

  struct SimdParams {
    SimdDmaLoadParams dmaLoad;
    SimdDmaStoreParams dmaStore;
    SimdScalarLoadParams scalarLoad;
    SimdScalarStoreParams scalarStore;
  };

  struct SimtAlignedLoadParams {
    double cIterHotUs = 0.05;
    double cInvWeffHotUs = 0.80;
    double cRowHotUs = 0.0018;
    double cKbHotUs = 0.030;
    double cI8KbHotUs = 0.020;
    double cIterColdUs = 0.10;
    double cInvWeffColdUs = 3.00;
    double cInvW1ColdUs = 12.0;
    double cRowColdUs = 0.0095;
    double cRowGe8ColdUs = 0.0;
    double cRowGe32ColdUs = 0.0;
    double cKbFirst64ColdUs = 0.110;
    double cKbTailColdUs = 0.110;
    double cElemColdUs = 0.080;
    double cI8KbColdUs = 0.0;
    double wMlpCold = 0.0;
    double gapped3DRowScale = 1.0;
    double crossChannel3DScale = 1.0;
    double rowSkipFrac = 0.0;
    double p1ColdFrac = 0.28;
    double threadSpillKneeRegs = 32.0;
    double threadSpillUsPerKReg = 0.0;
    double coreSpillKneeKRegs = 12.0;
    double coreSpillUsPerKReg = 0.0;
    double coreSpillOverlapAlpha = 0.32;
    double fSpillUsPerKb = 0.0;
    double fSpillKneeKb = 12.0;
    double f4Penalty = 0.0;
    double w64Penalty = 0.12;
    double smemTransBaseUs = 0.05;
    double smemTransUsPerKb = 0.035;
    double smemTransF4Scale = 1.0;
    double coldBurstMaxUs = 0.0;
    double coldBurstHalfMiB = 0.5;
  };

  struct SimtAlignedStoreParams {
    double cIterHotUs = 0.05;
    double cRowHotUs = 0.0022;
    double cKbHotUs = 0.025;
    double cIterColdUs = 0.0;
    double cInvWeffColdUs = 0.0;
    double cClColdUs = 0.0128;
    double cRowColdUs = 0.0036;
    double cRowGe32ColdUs = 0.0;
    double cKbFirst64ColdUs = 0.0;
    double cKbTailColdUs = 0.0;
    double gapped3DRowScale = 1.0;
    double p1ColdFrac = 0.30;
    double w32Discount = 0.85;
    double f4Penalty = 0.0;
    double f4SpillUsPerKb = 0.0;
    double f4SpillUsPerKElem = 0.0;
    double eb8Scale = 1.0;
    double coldBurstMaxUs = 0.0;
    double coldBurstHalfMiB = 15.0;
    double colBScale = 1.0;
    double smemTransBaseUs = 0.05;
    double smemTransUsPerKb = 0.05;
    double smemTransF4Scale = 1.0;
  };

  struct SimtUnalignDeltaParams {
    double mode1CElUs = 0.08;
    double mode1CInvWeff = 4.0;
    double mode1CKbUs = 0.04;
    double mode2CElUs = 0.08;
    double mode2CInvWeff = 4.0;
    double mode2CKbUs = 0.04;
    double mode2F2Scale = 1.0;
    double mode2F4Scale = 1.0;
  };

  struct SimtFormAParams {
    double loadElemHotUs = 0.00078;
    double loadElemColdUs = 0.00088;
    double loadInvWeff = 1.0;
    double loadF4Penalty = 0.70;
    double loadP1Scale = 0.90;
    double storeElemEb1Us = 0.0080;
    double storeElemEb2Us = 0.0052;
    double storeElemEb4Us = 0.0038;
    double storeElemEb8Us = 0.0038;
    double storeP1Scale = 0.95;
  };

  struct SimtParams {
    SimtAlignedLoadParams alignedLoad;
    SimtAlignedStoreParams alignedStore;
    SimtUnalignDeltaParams unalignLoad;
    SimtUnalignDeltaParams unalignStore;
    SimtFormAParams formA;
  };

  struct SystemParams {
    double wsHalfMiB = 8.67;
    double defaultColdHbmRatio = 1.0;
    double defaultRowDiscActiveRatio = 0.75;
    double hbmBwRoofGBs = 1250.0;
    double l2BwRoofGBs = 4000.0;
    double multiOpOverlapFactor = 0.98;
    double companionContigBaseUs = 0.03;
    double companionContigHotUsPerKb = 0.012;
    double companionContigColdUsPerKb = 0.042;
    double simtCompanionContigColdUsPerKb = 0.056;
    double simtScopeFixedUs = 0.04;
    double simtScopeBridgeUsPerKb = 0.001;
    double simtScopeWideCutBytes = 256.0;
    double simtScopeWideBridgeUsPerKb = 0.008;
  };

  LaunchBoundaryParams launch;
  SimdParams simd;
  SimtParams simt;
  SystemParams system;

  static llvm::Expected<std::shared_ptr<const SemiStructuredMemoryParameters>>
  load(llvm::StringRef path);
};

class SemiStructuredMemoryCostModel {
public:
  struct EvalResult {
    double totalCycles = 0.0;
    double singleWaveCycles = 0.0;
    double hbmRoofCycles = 0.0;
    double coldHbmRatio = 1.0;
    bool applied = false;
  };

  /// Layer 0: Classify a single memory access into a normalized
  /// SemiStructuredOpDesc if it has both structured and unstructured axes.
  /// Returns std::nullopt if the access is purely contiguous/strided or
  /// purely 1D/all-axis unstructured.
  static std::optional<SemiStructuredOpDesc>
  classifyAccess(const StageMemoryAccess &access,
                 bool stageHasRowMajorConsumer = true);

  /// Try to claim all memory accesses of a LogicalStage under the unified
  /// semi-structured model. Returns true if the stage contains at least one
  /// semi-structured op and all ops in the stage can be accounted for cleanly.
  static bool tryClaimStage(const LogicalStage &stage,
                            std::vector<SemiStructuredOpDesc> &outOps,
                            bool &outHasLoopAccum);

  /// Estimate working-set bytes contributed by a single op across all logical
  /// programs (returns 0 when the indirect table size is unknown, so
  /// computeColdHbmRatio falls back to defaultColdHbmRatio = 1.0).
  static double estimateOpFootprintBytes(const SemiStructuredOpDesc &op);

  /// Estimate effective cold-HBM ratio in [0, 1] from working set bytes.
  /// When workingSetBytes <= 0 (unknown table size), returns
  /// params.system.defaultColdHbmRatio (default 1.0).
  static double
  computeColdHbmRatio(const SemiStructuredMemoryParameters &params,
                      int64_t workingSetBytes, bool isStore = false);

  /// Evaluate a claimed stage's semi-structured ops across Layers 1-5 for the
  /// given execution mode (SIMD, whole-kernel SIMT, or localScope SIMT).
  static EvalResult
  evaluateStageOps(const SemiStructuredMemoryParameters &params, StageMode mode,
                   bool localScope, llvm::ArrayRef<SemiStructuredOpDesc> ops,
                   int64_t logicalPrograms, int64_t physicalCores,
                   int64_t baseWarps, int64_t superblockFactor,
                   int64_t iterations, double coldHbmRatio);
};

} // namespace mlir::ascend

#endif // ASCENDMODEL_ROUTEMODEL_MODELS_SEMISTRUCTUREDMEMORYCOSTMODEL_H
