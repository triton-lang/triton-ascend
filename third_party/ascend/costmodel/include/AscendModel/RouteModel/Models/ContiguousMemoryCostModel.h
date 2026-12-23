//===- ContiguousMemoryCostModel.h - Unified contiguous load/store model --===//
#ifndef ASCENDMODEL_ROUTEMODEL_MODELS_CONTIGUOUSMEMORYCOSTMODEL_H
#define ASCENDMODEL_ROUTEMODEL_MODELS_CONTIGUOUSMEMORYCOSTMODEL_H

#include "AscendModel/RouteModel/StageRouteCostModel.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace mlir::ascend {

struct LogicalStage;
struct StageModeProfile;

/// Immutable calibrated parameter table loaded from
/// profiles/contiguous_memory/ascend_950pr_v1.json.
class ContiguousMemoryParameters {
public:
  struct Curve1D {
    std::vector<double> xs;
    std::vector<double> ys;
  };

  struct Grid2D {
    std::vector<double> ws;
    std::vector<double> is;
    // values[wIdx][iIdx]
    std::vector<std::vector<double>> values;
  };

  struct DtypeMultEntry {
    int64_t w = 1;
    int64_t i = 1;
    double mult = 1.0;
  };

  struct Stride2DMult {
    double i2 = 1.02;
    double w4I8 = 1.75;
    double w16I8 = 1.42;
    double w64I4 = 1.27;
  };

  struct SimdSingleParam {
    double tSmallNs = 254.0;
    double t0Ns = 397.06;
    double bwGbs = 161.3;
  };

  struct LinearCurveParam {
    double b0Ns = 0.0;
    double bwGbs = 100.0;
  };

  struct SimtSingleParam {
    // [cold=0, hot=1]
    // loadNone: [c0, c_lw, c_li, c_wilo, c_wihi, c_spillN]
    std::array<double, 6> loadNone[2] = {
        {278.4648, 42.7167, 58.1576, 2.4311, 4.3273, 42.1524},
        {152.119, 12.907, 10.3316, 2.965, 5.3867, -12.5074}};
    // loadDynDelta: [d_loww_i8, d_w32_i2, d_spillD, d_spillD2]
    std::array<double, 4> loadDynDelta[2] = {
        {85.5344, 196.6291, -4.2829, 102.3815},
        {29.7234, 143.9356, 3.1137, 100.7361}};
    // storeSusNone (shared cold+hot): [base, rate_lo, rate_hi]
    std::array<double, 3> storeSusNone = {27.18, 1.776, 3.689};
    // storeSusDyn[cold/hot]: [b0, b_im1, rate_i1, rate_i2, rate_i4]
    std::array<double, 5> storeSusDyn[2] = {
        {28.617, 5.289, 1.952, 3.177, 7.008},
        {28.818, 5.129, 1.787, 2.434, 4.995}};
    // storeCompNone[cold/hot]: [c0, c_lw, c_li, c_wilo, c_wihi, c_i4step]
    std::array<double, 6> storeCompNone[2] = {
        {94.7469, 56.3897, 29.4913, 1.4055, 4.8385, 101.3179},
        {114.6114, 31.8888, -7.4443, 1.6842, 4.9279, 20.2718}};
    // storeCompDyn[cold/hot]: [c0, c_lw, c_li, c_wilo, c_wihi, c_i2step]
    std::array<double, 6> storeCompDyn[2] = {
        {103.2132, 44.7654, 26.9856, 2.6082, 6.0335, 174.6964},
        {119.136, 23.3529, -35.2351, 2.1087, 6.4315, 145.4865}};
  };

  struct SimtDtypeParam {
    double fp16Load = 0.92;
    double f16StoreB0 = 0.92;
    double f16StoreSlopeW = 0.0125;
    double bf16Mult = 1.55;
    double int64Mult = 1.50;
  };

  struct SimtStride2DParam {
    double loadI2 = 1.40;
    double loadB0 = 2.05;
    double loadSlopeLog2W = -0.10;
    double storeMult = 1.40;
    double hbmBwEff = 0.58;
  };

  struct SimtAlignParam {
    // Mode 1 (mask-restricted: maskVecBytes < ptrVecBytes):
    //   dNs = warpInsts * clamp(bpt, 4, 16) * maskC[vecIdx]
    // Mode 2 (ptr-restricted: ptrVecBytes < 8 && ptrVecBytes <= maskVecBytes):
    //   Store: dNs = warpInsts * ptrStoreC[vecIdx]
    //   Load : dNs = warpInsts * (max(0, L_ldg(hot/cold) / R_eff -
    //   ptrLoadHideC[vecIdx]) + ptrLoadC[vecIdx])
    // vecIdx: 0 -> 1B, 1 -> 2B, 2 -> 4B.
    std::array<double, 3> maskStoreC = {0.985, 1.084, 0.086};
    double maskStore1BDynC = 1.15;
    std::array<double, 3> maskLoadC = {0.185, 0.063, 0.062};
    std::array<double, 3> ptrStoreC = {5.25, 5.95, 0.00};
    std::array<double, 3> ptrLoadC = {0.00, 0.00, 0.00};
    double ptrLoadLatencyHotNs = 108.0;
    double ptrLoadLatencyColdNs = 350.0;
    std::array<double, 3> ptrLoadHideC = {5.20, 6.00, 2.50};
    double ptrLoadCl32Scale = 0.50;
    double ptrLoadCl64Scale = 0.66;
    double loopSbLog2fSlope = 0.0;
    // Low-warp (W < 8; Triton num_warps is always a power of 2: 1, 2, 4, ...)
    // shared contention scaling (Mode 1 store + Mode 2 store/hot-load), Mode 1
    // low-warp load coefficients, and small-block store-loop floor overlap:
    double lowWarpW1Scale = 0.77;
    double lowWarpW2Scale = 0.84;
    std::array<double, 3> maskLoadW1C = {1.20, 1.25, 0.50};
    std::array<double, 3> maskLoadW2C = {0.40, 0.25, 0.25};
    double maskLoadW4_4BC = 0.14;
    double storeLoopFloorOverlapNs = 32.0;
    double storeLoopFloorMaxBytes = 1024.0;
  };

  struct SimtRedDeltaParam {
    double floorNs = 142.0;
    double slopeWNs = 11.7;
  };

  struct SimdParams {
    Curve1D loadCold, loadHot;
    Curve1D storeCold, storeHot;
    Curve1D maskFillOverhead;
    SimdSingleParam loadParamCold, loadParamHot;
    SimdSingleParam storeParamCold, storeParamHot;
    LinearCurveParam maskFillParam{37.78, 454.5};

    double deltaLoadNs = 30.5;
    double deltaStoreDiffNs = 12.0;
    double samePtrScale = 0.965;
    double depStoreWeight = 0.843;
    double indepOverlapLeak = 0.10;

    int64_t ubDoubleBufferCutoffBytes = 32768;
    double carryB0Cold = 211.35, carryBwCold = 189.7;
    double carryB0Hot = 53.33, carryBwHot = 140.1;
    double prod64kCarryCold = 1159.8, prod64kCarryHot = 831.0;
    double prod64kStoreDepCold = 967.6;
    Curve1D storeOnlyCurveCold, storeOnlyCurveHot;
    LinearCurveParam storeOnlyParamCold{185.46, 178.6};
    LinearCurveParam storeOnlyParamHot{79.87, 181.8};
    double storeOnlyACold = 179.2, storeOnlyAHot = 179.2;
    double storeDep64kAddWeightCold = 0.97, storeDep64kAddWeightHot = 0.37;
    Curve1D redOverheadCold, redOverheadHot;
    LinearCurveParam redOverheadParam{109.5, 73.0};
    double redACold = 106.3, redAHot = 84.2;
    double redStoreScale = 0.88;
  };

  struct SimtParams {
    std::vector<double> wGrid;
    std::vector<double> iGrid;
    // [cold=0, hot=1][none=0, dyn=1]
    Grid2D load[2][2];
    Grid2D storeComp[2][2];
    Grid2D storeSus[2][2];
    SimtSingleParam singleParam;

    std::map<std::string, std::vector<DtypeMultEntry>> dtypeMultLoad;
    std::map<std::string, std::vector<DtypeMultEntry>> dtypeMultStore;
    SimtDtypeParam dtypeParam;
    Stride2DMult stride2dLoad;
    Stride2DMult stride2dStore;
    SimtStride2DParam stride2dParam;
    SimtAlignParam alignParam;

    double loadAlphaLowI = 0.13;
    double loadAlphaHighI = 0.39;
    double loadAlphaHighINl4 = 0.50;
    double loadAlphaW64Spill = 1.03;
    double storeSusScale = 1.0;
    double w64MultiStoreSpillPerOp = 0.14;
    double w64IndepSpillMult = 0.90;
    double depStoreWeight = 0.92;
    double indepOverlapLeak = 0.35;

    std::vector<double> etaW;
    std::vector<double> etaI;
    Grid2D etaCarry[2];
    Grid2D redDelta[2];
    // [cold=0, hot=1]: [c0, c_lw, c_li, c_spill]
    std::array<double, 4> etaCarryParam[2] = {
        {1.1552, -0.0998, -0.0701, 0.0763}, {0.895, -0.0732, -0.0324, 0.1295}};
    SimtRedDeltaParam redDeltaParam;
    double aCarryScale = 1.15;
    double redANs = 120.0;
    double dynMaskBBoost = 1.12;
    double loop2dMultByW[3] = {1.927, 1.867, 2.297};
    double multiLd2MultLowW = 1.112;
    double multiLd4MultLowW = 3.842;
    double multiLd2MultMidW = 1.631;
    double multiLd4MultMidW = 4.053;
    double multiLdSlopeW64 = 1.051;
    double multiLd4MultW64 = 8.854;
    double spillSlopeMidW = 1.35;
    double spillSlopeHiW = 0.55;
    // Small-block (I_raw < 1, W <= 4) & low-warp high-I (W <= 4, I > 8) hot
    // copy:
    double smallCopySub4BBase = 0.35;
    double smallCopySub4BSlope = 0.52;
    double lowWHighICopyFp32NsPerI = 44.5;
    double lowWHighICopyFp16NsPerI = 54.0;
  };

  struct RooflineModeParams {
    double bwReadGbs = 1411.5;
    double bwWriteGbs = 1565.6;
    double bwRwGbs = 1506.3;
    double bwL2WriteGbs = 3400.0;
    double bwL2HotAggGbs = 5500.0;
    double bwLargeReadGbs = 1280.0;
    double bwEff4k = 0.42;
    double bwEff4kMultiWave = 0.48;
    double bwEff16k = 0.88;
    double singleShotBwEff = 1.0;
    double topoStepG4Large = 1.352;
    double smoothP = 6.0;
  };

  struct SuperblockParams {
    double loopLog2fSlope4k = -0.075;
    double loopLog2fSlope4kProd = 0.12;
    double loopLog2fSlope16k = 0.11;
    double loopLog2fSlope16kProd = 0.025;
    double loopLog2fSlope32k = 0.015;
    double straightLineLog2fSlope = 0.18;
  };

  struct DiscreteMaskParams {
    double simdLoadVselNsPer1kElem = 24.0;
    double simdStoreRmwColdLatNs = 635.76;
    double simdStoreRmwColdNsPerKB = 19.70;
    double simdStoreRmwHotLatNs = 205.0;
    double simdStoreRmwHotNsPerKB = 23.8;
    // Index 0 -> 1B, 1 -> 2B, 2 -> 4B.
    std::array<double, 3> simtLoadColdNsPerActEpt = {6.0, 25.0, 42.0};
    double simtLoadHotFloorNs = 205.0;
    double simtLoadHotBaseNs = 95.0;
    double simtLoadHotActELoNs = 20.0;
    double simtLoadHotActEHiNs = 17.0;
    double simtLoadHotL128OverSqrtWNs = 4.5;
    double simtLoadHotCongAt56 = 0.0933;
  };

  std::string version;
  std::string hardware;
  std::string contentSha256;
  bool useWParametric = false;
  SimdParams simd;
  SimtParams simt;
  RooflineModeParams rooflineSimd;
  RooflineModeParams rooflineSimt;
  SuperblockParams sb;
  DiscreteMaskParams discreteMask;
  double redFirstWaveRampNs = 1800.0;

  static llvm::Expected<std::shared_ptr<const ContiguousMemoryParameters>>
  load(llvm::StringRef path);
};

/// Unified 6-layer contiguous load/store cost model (Ascend 950PR).
/// Mirrors the calibrated Python ContigF1CostModel v3 (Layers 1..6).
class ContiguousMemoryCostModel {
public:
  struct EvalResult {
    /// One physical wave on one core (all loop iterations included).
    double waveWindowCycles = 0.0;
    /// Total across all waves (including partial tail wave if any).
    double totalCycles = 0.0;
  };

  /// Returns true when a Stage's contiguous ops can be priced by this model
  /// without conflicting with specialized Dot/Atomic/Scan/Reduction envelopes.
  static bool isStageEligible(const LogicalStage &stage,
                              const StageResourceCycles &existingResources);

  /// Returns true when an individual StageMemoryAccess is an eligible
  /// contiguous (c1 flat or c2 2D runtime-stride) access not owned by
  /// strided/indirect/dot/FP16-RMW models.
  static bool isAccessEligible(const StageMemoryAccess &access,
                               const StageModeProfile &profile);

  /// Convert a claimed StageMemoryAccess into a lightweight ContiguousOpDesc.
  static ContiguousOpDesc describeOp(const StageMemoryAccess &access);

  /// Infer L2 cold/hot residency from working-set size (<= 64 MiB resident in
  /// L2 hot, > 64 MiB cold HBM), aligned with upstream resident_direct_memory.
  static bool inferIsCold(int64_t workingSetBytes);

  /// Evaluate an arbitrary heterogeneous list of contiguous ops (Layers 1..6).
  static EvalResult evaluateStageOps(
      const ContiguousMemoryParameters &params, StageMode mode,
      llvm::ArrayRef<ContiguousOpDesc> ops, int64_t logicalPrograms,
      int64_t physicalCores, int64_t baseWarps, int64_t superblockFactor,
      int64_t iterations, bool isLoop, bool hasReduction, bool isCold,
      bool productionAutoBlockify = true, bool multiWaveHint = false);
};

} // namespace mlir::ascend

#endif // ASCENDMODEL_ROUTEMODEL_MODELS_CONTIGUOUSMEMORYCOSTMODEL_H
