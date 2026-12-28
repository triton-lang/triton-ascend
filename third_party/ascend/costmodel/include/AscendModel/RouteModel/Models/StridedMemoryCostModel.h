//===- StridedMemoryCostModel.h - Unified strided load/store model --------===//
#ifndef ASCENDMODEL_ROUTEMODEL_MODELS_STRIDEDMEMORYCOSTMODEL_H
#define ASCENDMODEL_ROUTEMODEL_MODELS_STRIDEDMEMORYCOSTMODEL_H

#include "AscendModel/RouteModel/StageRouteCostModel.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <array>
#include <cstdint>
#include <memory>

namespace mlir::ascend {

struct LogicalStage;
struct StageModeProfile;

/// Immutable calibrated parameter table loaded from
/// profiles/strided_memory/ascend_950pr_v1.json.
/// All fitted times in JSON are microseconds (1 us = 1000 SYS_CNT cycles @ 1
/// GHz).
class StridedMemoryParameters {
public:
  struct S2DeinterleaveLoadParams {
    double tLatUs = 0.088;
    double cUsPer2NKB = 0.017;
    double hotScale = 0.385;
  };

  struct S2InterleaveStoreParams {
    double tLatUs = 0.090;
    double tGe1kStepUs = 0.115;
    double cUsPer2NKB = 0.005;
    double hotScale = 0.612;
  };

  struct Simd1DParams {
    double cIterUs = 0.0;
    double cLat2Us = 0.0;
    double cHeadNs = 0.0;
    double cBurstNs = 0.0;
    double cConfNsB = 0.0;
    double cL128Ns = 0.0;
    double cScLatUs = 0.0;
    double cScL128Ns = 0.0;
    double confKneeB = 32.0;
    double hotScale = 0.65;
  };

  struct Simd2DDmaParams {
    double tLatUs = 0.16;
    double cRowNs = 1.7;
    double cRowSub128Ns = 0.0;
    double cPayUsPerKB = 0.009;
    double cRfoUs = 0.0;
    double cXlineUs = 0.0;
    double cXlineInvUsB = 0.0;
    double cMaskOtherUs = 0.0;
    double cMaskRowNs = 0.0;
    double hotScale = 0.70;
  };

  struct Simd2DDmaHotParams {
    double tLatUs = 0.07195;
    double latG56Us = 0.0;
    double cRowNs = 1.097;
    double cPayUsPerKB = 0.00058;
    double cXlineUs = 0.0653;
    double cMaskBaseUs = 0.055;
    double cMaskRowNs = 1.65;
    double cMaskPayUsPerKB = 0.012;
  };

  struct Simd2DScalarParams {
    double tIterUs = 0.18;
    double cRowNs = 235.0;
    double cElLoNs = 20.0;
    double cElMidNs = 57.0;
    double cElHiNs = 10.0;
    double hotScale = 0.12;
  };

  struct Simd2DScalarLoadHotParams {
    double cRowNs = 45.53;
    double cElNs = 1.75;
    double cRunBNs = 2.63;
  };

  struct Simd2DScalarStoreHotParams {
    double cElLe2Ns = 17.9;
    double cEl3To4Ns = 34.4;
    double cElGt4Ns = 61.5;
  };

  struct ColMajorTransposeParams {
    double c0Us = 0.040;
    double cNsPerElem = 0.052;
    double cPayUsPerKB = 0.023;
    double cXlineExtraL128Ns = 8.1;
  };

  struct MaskOtherDeltaParams {
    double scalarOtherUs = 0.30;
    double tensorOtherUs = 0.06;
  };

  struct DiscreteRmwStoreParams {
    double tLatUs = 0.63576;
    double cUsPerKB = 0.0197;
    double hotScale = 0.52;
    double hotContigLatUs = 0.205;
    double hotContigUsPerKB = 0.0238;
    double loadVselUsPer1kElem = 0.025;
    double loadVselUsPerKB = 0.005;
    double elem1DStoreMult = 1.42;
    double elem1DStoreHotLockUs = 0.30;
    double elem1DStoreColdLockUs = 0.635;
    double scalar2DHotLockUs = 0.33;
    double scalar2DHotLoNs = 50.0;
    double scalar2DHotHiNs = 73.0;
    double scalar2DColdLockUs = 0.635;
  };

  struct SimdParams {
    S2DeinterleaveLoadParams s2DeinterleaveLoad;
    S2InterleaveStoreParams s2InterleaveStore;
    Simd1DParams elem1DLoad;
    Simd1DParams elem1DStore;
    Simd2DDmaParams dma2DLoad;
    Simd2DDmaHotParams dma2DLoadHot;
    Simd2DDmaParams dma2DStore;
    Simd2DScalarParams scalar2DLoad;
    Simd2DScalarLoadHotParams scalar2DLoadHot;
    Simd2DScalarParams scalar2DStore;
    Simd2DScalarStoreHotParams scalar2DStoreHot;
    ColMajorTransposeParams colMajorTranspose;
    MaskOtherDeltaParams maskOtherDelta;
    DiscreteRmwStoreParams discreteRmwStore;
    double ndDmaNonInnerLoadUsPerSlice = 0.0075;
  };

  struct SimtStore1DParams {
    double cIterUs = 0.03;
    double cL128Ns = 4.6;
    double cIssueNs = 0.0;
  };

  struct SimtStore2DParams {
    double cIterUs = 0.03;
    double cL128EbLe2Ns = 3.8;
    double cL128EbGe4Ns = 3.8;
    double cPayUsPerKB = 0.005;
    double bptLe8Scale = 0.58;
  };

  struct SimtLoad1DParams {
    double cBaseUs = 0.36;
    double cL128Ns = 2.28;
    double cWiLe2Ns = 17.83;
    double cWiGe4Ns = 13.60;
    double cEptNs = 29.41;
    double cL128PerWNs = 4.03;
    double spillBpt128 = 0.57;
    double spillEpt32 = 0.76;
  };

  struct SimtLoad2DParams {
    double cLatUs = 0.32;
    double cEptLe16Ns = 8.97;
    double cEptGt16Ns = 22.06;
    double cBptGt32Ns = 5.78;
    double cL128Ns = 2.04;
    double cL128PerWNs = 5.46;
    double spillTile16k = 0.19;
    double spillBpt128 = 0.40;
  };

  struct SimtLoad2DHotParams {
    double cLatUs = 0.1279;
    double cEptLe16Ns = 4.387;
    double cEptGt16Ns = 8.741;
    double cL128OverSqrtWNs = 3.62;
    double i8Mult = 1.50;
    double congAt56 = 0.2235;
  };

  struct SimtLoad1DHotParams {
    double cBaseUs = 0.120;
    double cL128Ns = 1.135;
    double cElemNs = 0.714;
    double cMwlWUs = 0.0095;
    double congAt56 = 0.25;
  };

  struct SimtStoreHotParams {
    double c1DL128EbLe2Ns = 3.875;
    double c1DL128EbGe4Ns = 1.406;
    double c2DL128Ns = 3.257;
    double c2DPayUsPerKB = 0.0008;
    double bptLe8Scale = 0.50;
    double congAt56 = 0.2933;
  };

  struct SimtAlignParams {
    // Index 0 -> 1B, 1 -> 2B, 2 -> 4B.
    std::array<double, 3> mode1StoreCNs = {4.324, 2.019, 0.268};
    std::array<double, 3> mode2StoreWiNs = {4.029, 4.543, 3.876};
    std::array<double, 3> mode2StoreEptNs = {0.631, 3.649, 1.173};
    std::array<double, 3> mode1LoadRoofNs = {51.0, 69.5, 111.0};
    std::array<double, 3> mode2LoadCNsPerEpt = {0.0, 23.135, 19.043};
    double hotMode1LoadScale = 0.42;
    double hotMode2LoadScale = 0.85;
  };

  struct SimtDiscreteLoadHotParams {
    double floorUs = 0.205;
    double baseUs = 0.095;
    double cActELoUs = 0.020;
    double cActEHiUs = 0.017;
    double cL128OverSqrtWUs = 0.0045;
  };

  struct SimtParams {
    SimtStore1DParams store1DEbLe2;
    SimtStore1DParams store1DEbGe4;
    SimtStore2DParams store2D;
    SimtLoad1DParams load1D;
    SimtLoad2DParams load2D;
    SimtLoad1DHotParams load1DHot;
    SimtLoad2DHotParams load2DHot;
    SimtStoreHotParams storeHot;
    SimtDiscreteLoadHotParams discreteLoadHot;
    double wfRegSpillSlope = 1.15;
    double hotScaleLoad = 0.50;
    double hotScaleStore = 1.00;
    SimtAlignParams alignment;
  };

  struct StageOverlapParams {
    double simdRwMinWeight = 0.258;
    double simdRwDepMinWeight = 0.78;
    double simdMultiLoadExtraWeight = 0.21;
    double simdMultiStoreExtraWeight = 0.45;
    double simtRwMinWeight = 0.0;
    double simtMultiLoadExtraWeight = 1.0;
    double simtMultiStoreExtraWeight = 0.85;
  };

  struct SystemParams {
    int64_t physicalCores = 56;
    int64_t l2ResidentLimitBytes = 64LL * 1024 * 1024;
    double simd1DMulticoreLoadCmax = 1.7257;
    double simd1DMulticoreLoadGknee = 12.043;
    double simd1DMulticoreStoreCmax = 0.996;
    double simd1DMulticoreStoreGknee = 8.722;
    double simd1DMulticoreIsbCutoffB = 64.0;
    double simd1DMulticoreIsbFloor = 0.60;
    double simd1DMulticoreLoadIsb128Floor = 0.30;
    double simd2DMulticoreCongestionAt56 = 0.18;
    double simtMulticoreCongestionAt56 = 0.12;
    double hbmBwSimdLoadGbs = 1600.0;
    double hbmBwSimdLoadKneeB = 44.0;
    double hbmBwSimdStoreGbs = 1500.0;
    double hbmBwSimd1DStoreRfoGbs = 510.0;
    double hbmBwSimtLoadGbs = 1350.0;
    double hbmBwSimtStoreGbs = 800.0;
    double hbmBwSimtSparseStoreGbs = 710.0;
    double hbmBwSimtSparseStoreIsb128Gbs = 610.0;
    double hbmRwDuplexFactor = 1.00;
    double simtSbLoadLatKeep = 0.495;
    double simtSbLoadL1282DNs = 6.025;
    double simtSbLoadL1281DNs = 2.2;
    double simtSbStoreCongestionPerLog2F = 0.04;
    double simtCold1DRwWf32BasePenalty = 0.30;
    double simtCold1DRwWf32SlopePerLog2Isb = 1.05;
    double firstIterFillSimdUs = 0.10;
    double firstIterFillSimtUs = 0.35;
    double waveDispatchUs = 0.22;
  };

  SimdParams simd;
  SimtParams simt;
  StageOverlapParams stageOverlap;
  SystemParams system;

  bool isValid() const;

  static llvm::Expected<std::shared_ptr<const StridedMemoryParameters>>
  load(llvm::StringRef path);
};

class StridedMemoryCostModel {
public:
  struct EvalResult {
    /// Body system cycles (1 GHz = ns) for ONE wave across all K iterations
    /// (excluding kernel launch boundary t0).
    double waveWindowCycles = 0.0;
    /// Total body system cycles across all fullWaves + tailWave for all K
    /// iterations (excluding kernel launch boundary t0).
    double totalCycles = 0.0;
  };

  /// Returns true when the Stage has at least one static-layout affine strided
  /// access (StridedShort or StridedWide) and no unsupported features.
  static bool isStageEligible(const LogicalStage &stage,
                              const StageResourceCycles &existingResources);

  /// Returns true when a memory access inside an eligible strided Stage can be
  /// claimed by StridedMemoryCostModel (both strided and companion contiguous
  /// affine ops in mixed stages).
  static bool isAccessEligible(const StageMemoryAccess &access);

  /// Convert a StageMemoryAccess into a closed-form StridedOpDesc.
  static StridedOpDesc describeOp(const StageMemoryAccess &access);

  /// Physical L2/HBM cache-line footprint (bytes) touched by one execution of
  /// `op` (max of payload bytes and exact 128B cache-line count * 128B).
  static double estimateOpFootprintBytes(const StridedOpDesc &op);

  /// Infer L2 cold vs hot from kernel working-set bytes.
  static bool inferIsCold(const StridedMemoryParameters &params,
                          int64_t workingSetBytes);

  /// Exact O(1) 128B cache-line count for 1D element-strided access.
  static double exactLines1D(int64_t N, int64_t innerStrideBytes,
                             int64_t lineBytes = 128);

  /// Exact O(1) number-theory average 128B cache-line count for 2D access.
  static double exactLines2D(int64_t R, int64_t runBytes, int64_t pitchBytes,
                             int64_t lineBytes = 128);

  /// Evaluate a set of memory ops in one Stage across all K iterations and
  /// logical programs. Returns pure body cycles (1 GHz = ns, excluding t0).
  static EvalResult evaluateStageOps(
      const StridedMemoryParameters &params, StageMode mode,
      llvm::ArrayRef<StridedOpDesc> rawOps, int64_t logicalPrograms,
      int64_t physicalCores, int64_t baseWarps, int64_t superblockFactor,
      int64_t iterations, bool isLoop, bool isCold, bool hasLoopAccum = true);
};

} // namespace mlir::ascend

#endif // ASCENDMODEL_ROUTEMODEL_MODELS_STRIDEDMEMORYCOSTMODEL_H
