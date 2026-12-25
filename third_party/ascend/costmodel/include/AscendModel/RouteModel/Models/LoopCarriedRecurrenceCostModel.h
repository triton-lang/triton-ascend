//===- LoopCarriedRecurrenceCostModel.h - LoopCarriedRecurrence model -----===//
//
// Self-contained analytical cost model for LoopCarriedRecurrence stages:
//   1. Stage resource mapping (16-bit packed LDG & <8-warp LSU knee MLP,
//      warp-indexed private-stack spill floor, wide SIMD O(N) linear reduction,
//      bounded recurrenceReductionGroup lookup + out-of-range SIMT analytical
//      reduction with cross-warp BAR+SMEM sync).
//   2. Stage-level execution envelopes (estimateRecurrenceStageBaseCycles with
//      SIMD MTE2/V overlap, estimateRecurrenceSuperBlockCycles with shared
//      uniform load and fitted reduction latency).
//   3. Route-level adjustments (predicated tail-wave credit floored at F=1,
//      active-wave >LLC cold-HBM miss penalty).
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_ASCEND_MODEL_ROUTEMODEL_LOOPCARRIEDRECURRENCECOSTMODEL_H
#define MLIR_ASCEND_MODEL_ROUTEMODEL_LOOPCARRIEDRECURRENCECOSTMODEL_H

#include "AscendModel/RouteModel/StageCostModels.h"
#include "AscendModel/RouteModel/StageRouteCostModel.h"

#include <cstdint>
#include <optional>

namespace mlir::ascend {

struct SimtRecurrencePackedLoadAdjustment {
  double packed16BitLoadSavings = 0.0;
  double mlpAccountedUnpackedWarps = 0.0;
  double mlpLoadCycles = 0.0;
};

/// Compute SIMT 16-bit LDG.b32 packing savings and <8-warp intra-warp MLP load
/// cycles for contiguous global loads in a LoopCarriedRecurrence stage.
SimtRecurrencePackedLoadAdjustment
computeSimtRecurrencePackedLoadAdjustment(const StageWorkload &work,
                                          const StageModeProfile &profile);

/// Compute the private-stack spill floor for a whole-SIMT LoopCarriedRecurrence
/// stage using warp-indexed spill throughput and nested loop backedge scaling.
double computeSimtRecurrenceSpillFloor(const StageWorkload &work,
                                       const StageModeProfile &profile,
                                       double peakExcess, double alreadyOwned);

/// Return total linear vector reduction elements when all reductions in a SIMD
/// LoopCarriedRecurrence stage are 1D (rows == 1), matching hardware VLOOP +
/// O(1) VCMAX/VCADD lowering across all extents with no O(N log2 N) term, or
/// std::nullopt for 2D (rows > 1) reductions.
std::optional<double>
computeSimdLinear1DReductionElements(const StageWorkload &work);

/// Apply bounded recurrenceReductionGroup curve lookup and (when SIMT is above
/// the calibrated domain) analytical SIMT recurrence reduction. Returns the
/// per-program shuffle dependency latency (not multiplied by SuperBlock F).
double applyLoopCarriedRecurrenceReduction(const LogicalStage &stage,
                                           const StageWorkload &work,
                                           const StageModeProfile &profile,
                                           bool simd, int64_t superblockFactor,
                                           StageResourceCycles &resources);

/// Estimate single-program base cycles for a LoopCarriedRecurrence stage,
/// modeling SIMD MTE2/V dual-buffer overlap when the stage has a reduction.
double estimateRecurrenceStageBaseCycles(const LogicalStage &stage,
                                         const StageResourceCycles &resources,
                                         StageMode mode,
                                         const HardwareProfile &profile,
                                         double iterationCount,
                                         double serialBodyCycles);

/// Estimate SuperBlock group cycles for a SIMT LoopCarriedRecurrence stage,
/// charging uniform load and fitted reduction latencies once per group
/// while scaling remaining execution work by F.
double estimateRecurrenceSuperBlockCycles(const LogicalStage &stage,
                                          const StageResourceCycles &resources,
                                          double fixedCycles, double factor,
                                          double controlBodyCycles,
                                          double uniformLoadCycles,
                                          double prefixScanDependencyFactor);

/// Copy recurrence LLC/cold-HBM parameters from HardwareProfile into
/// StageCostTable.
void populateRecurrenceCostTableFields(StageCostTable &table,
                                       const HardwareProfile &profile);

/// Record shared per-group uniform scalar load latency on SIMT recurrence
/// resources for downstream route tail-wave pricing.
void populateRecurrenceUniformLoadLatency(
    const LogicalStage &stage, StageResourceCycles &resources,
    const StageImplementation &implementation, double uniformLoadCycles);

/// Analytical predicated tail-wave credit for SIMT LoopCarriedRecurrence
/// SuperBlock groups, floored at the F=1 single-program iteration latency.
double
computePredicatedRecurrenceTailCredit(const LogicalStageCost &stage,
                                      const StageImplementationCost &selected,
                                      int64_t tailPrograms);

/// Cold-HBM miss penalty when the active-wave concurrent read working set of a
/// LoopCarriedRecurrence stage exceeds usable shared L2/LLC capacity.
double computeRecurrenceLlcMissPenalty(const StageCostTable &costTable,
                                       const LogicalStageCost &stage,
                                       const StageImplementationCost &selected,
                                       int64_t schedulingSlots,
                                       int64_t repetitions);

} // namespace mlir::ascend

#endif // MLIR_ASCEND_MODEL_ROUTEMODEL_LOOPCARRIEDRECURRENCECOSTMODEL_H
