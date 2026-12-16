//===- LoopCarriedRecurrenceCostModel.cpp - LoopCarriedRecurrence model ---===//
//
// Self-contained analytical cost model implementation for
// LoopCarriedRecurrence stages.
//
//===----------------------------------------------------------------------===//

#include "AscendModel/RouteModel/Models/LoopCarriedRecurrenceCostModel.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <map>

namespace mlir::ascend {
namespace {

double selectWarpCurveValue(const std::map<int64_t, double> &curve,
                            double fallback, int64_t warpCount) {
  if (curve.empty())
    return fallback;
  auto selected = curve.lower_bound(warpCount);
  if (selected == curve.end())
    return std::prev(selected)->second;
  return selected->second;
}

double interpolateCurve(const std::map<int64_t, double> &curve,
                        int64_t workSize) {
  if (curve.empty() || workSize <= 0)
    return 0.0;
  auto upper = curve.lower_bound(workSize);
  if (upper == curve.begin())
    return upper->second * static_cast<double>(workSize) / upper->first;
  if (upper == curve.end()) {
    auto last = std::prev(curve.end());
    if (last == curve.begin())
      return last->second * static_cast<double>(workSize) / last->first;
    auto previous = std::prev(last);
    const double slope = (last->second - previous->second) /
                         static_cast<double>(last->first - previous->first);
    return std::max(0.0, last->second + (workSize - last->first) * slope);
  }
  auto lower = std::prev(upper);
  const double fraction = static_cast<double>(workSize - lower->first) /
                          static_cast<double>(upper->first - lower->first);
  return lower->second + fraction * (upper->second - lower->second);
}

std::optional<int64_t> accessElements(const StageMemoryAccess &access) {
  if (access.shape.empty())
    return std::nullopt;
  int64_t elements = 1;
  for (int64_t extent : access.shape) {
    if (extent <= 0 || elements > std::numeric_limits<int64_t>::max() / extent)
      return std::nullopt;
    elements *= extent;
  }
  return elements;
}

} // namespace

SimtRecurrencePackedLoadAdjustment
computeSimtRecurrencePackedLoadAdjustment(const StageWorkload &work,
                                          const StageModeProfile &profile) {
  SimtRecurrencePackedLoadAdjustment adj;
  const double baseWarps =
      static_cast<double>(std::max<int64_t>(1, profile.prefixScanWarpCount));
  for (const StageMemoryAccess &access : work.memoryAccesses) {
    if (access.store || access.count <= 0.0 ||
        access.addressDependsOnLoadedIndex ||
        access.provenContiguousElements() < 2)
      continue;
    const auto elems = accessElements(access);
    if (!elems || *elems <= 0)
      continue;
    const double unpackedWarps = std::ceil(static_cast<double>(*elems) / 32.0);
    const double packedWarps =
        access.elementBits == 16 ? std::ceil(static_cast<double>(*elems) / 64.0)
                                 : unpackedWarps;
    const double loadsPerWarp = packedWarps / baseWarps;
    if (loadsPerWarp > 1.0 && profile.activeWarpCount < 8) {
      // Below the 8-warp LSU knee, a wide contiguous tt.load pipelines
      // multiple independent LDGs per warp up to the 8-warp throughput.
      const double intraWarpMlp = std::min(2.0, loadsPerWarp);
      const int64_t effectiveLoadWarps = std::min<int64_t>(
          8,
          std::max<int64_t>(profile.activeWarpCount,
                            static_cast<int64_t>(std::round(
                                static_cast<double>(profile.activeWarpCount) *
                                intraWarpMlp))));
      const double mlpLoadRate = selectWarpCurveValue(
          profile.loadWarpInstructionsPerCycleByWarpCount,
          profile.loadWarpInstructionsPerCycle, effectiveLoadWarps);
      if (mlpLoadRate > 0.0) {
        adj.mlpLoadCycles += access.count * packedWarps / mlpLoadRate;
        adj.mlpAccountedUnpackedWarps += access.count * unpackedWarps;
        continue;
      }
    }
    if (access.elementBits == 16)
      adj.packed16BitLoadSavings +=
          access.count * (unpackedWarps - packedWarps);
  }
  return adj;
}

double computeSimtRecurrenceSpillFloor(const StageWorkload &work,
                                       const StageModeProfile &profile,
                                       double peakExcess, double alreadyOwned) {
  if (profile.spillTransactionsPerCycle <= 0.0)
    return 0.0;
  const double spillRate =
      !profile.spillTransactionsPerCycleByWarps.empty()
          ? selectWarpCurveValue(profile.spillTransactionsPerCycleByWarps,
                                 profile.spillTransactionsPerCycle,
                                 std::max<int64_t>(1, profile.activeWarpCount))
          : profile.spillTransactionsPerCycle;
  const double nestedMultiplier =
      std::max(1.0, std::floor(work.loopBackedges - 1.0e-6));
  const double pressureFloor = nestedMultiplier * peakExcess / spillRate *
                               profile.spillTransactionCoverage;
  return std::max(0.0, pressureFloor - alreadyOwned);
}

std::optional<double>
computeSimdLinear1DReductionElements(const StageWorkload &work) {
  if (work.reductionGeometryCounts.empty())
    return std::nullopt;
  double totalElements = 0.0;
  for (const auto &[geom, count] : work.reductionGeometryCounts) {
    if (count <= 0.0)
      continue;
    // Hardware disassembly on Ascend 950PR confirms that 1D (rows == 1) SIMD
    // reductions lower to a linear VLOOP fold + O(1) VCMAX/VCADD tail across
    // all extents (32..16384), with no O(N log2 N) tree reduction. 2D
    // (rows > 1) reductions remain on the rowwise / scalarized path.
    if (std::get<0>(geom) != 1)
      return std::nullopt;
    totalElements += count * static_cast<double>(std::get<0>(geom)) *
                     static_cast<double>(std::get<1>(geom));
  }
  if (totalElements <= 0.0)
    return std::nullopt;
  for (const auto &[mshape, mcount] : work.scalarizedMultiResultReductionCounts)
    if (mcount > 0.0 && std::get<0>(mshape) == 1 && std::get<2>(mshape) > 1)
      totalElements += mcount * static_cast<double>(std::get<0>(mshape)) *
                       static_cast<double>(std::get<1>(mshape)) *
                       static_cast<double>(std::get<2>(mshape) - 1);
  return totalElements;
}

double applyLoopCarriedRecurrenceReduction(const LogicalStage &stage,
                                           const StageWorkload &work,
                                           const StageModeProfile &profile,
                                           bool simd, int64_t superblockFactor,
                                           StageResourceCycles &resources) {
  // 1. Bounded lookup on calibrated recurrenceReductionGroup curves (<= 4096).
  if (stage.features.hasReduction && work.shuffleLaneSteps > 0.0) {
    const int64_t laneSteps =
        static_cast<int64_t>(std::ceil(work.shuffleLaneSteps));
    auto findBoundedFactorCurve =
        [&](const std::map<int64_t, std::map<int64_t, double>> &curves)
        -> const std::map<int64_t, double> * {
      auto it = curves.find(superblockFactor);
      if (it == curves.end() && !curves.empty() &&
          superblockFactor > curves.rbegin()->first)
        it = std::prev(curves.end());
      if (it == curves.end() || it->second.empty() ||
          laneSteps > it->second.rbegin()->first)
        return nullptr;
      return &it->second;
    };
    if (const auto *curve = findBoundedFactorCurve(
            profile.recurrenceReductionGroupCyclesByFactorAndLaneSteps))
      resources.recurrenceGroupCriticalPath =
          interpolateCurve(*curve, laneSteps);
    if (const auto *curve = findBoundedFactorCurve(
            profile.recurrenceReductionGroupStartupCyclesByFactorAndLaneSteps))
      resources.recurrenceGroupStartup = interpolateCurve(*curve, laneSteps);
  }

  // 2. Above the calibrated domain, price SIMT recurrence reduction
  // analytically with throughput-scaled shuffleIssue and per-program
  // shuffleDependency (paired multi-result tie-break + cross-warp BAR+SMEM).
  if (simd || resources.recurrenceGroupCriticalPath > 0.0 ||
      work.reductionGeometryCounts.size() != 1)
    return 0.0;

  int64_t maxRecurrenceGroupLaneSteps = 0;
  for (const auto &[f, curve] :
       profile.recurrenceReductionGroupCyclesByFactorAndLaneSteps)
    if (!curve.empty())
      maxRecurrenceGroupLaneSteps =
          std::max(maxRecurrenceGroupLaneSteps, curve.rbegin()->first);
  if (static_cast<int64_t>(std::ceil(work.shuffleLaneSteps)) <=
      maxRecurrenceGroupLaneSteps)
    return 0.0;

  const auto &[shape, count] = *work.reductionGeometryCounts.begin();
  const int64_t rows = std::get<0>(shape);
  const int64_t extent = std::get<1>(shape);
  if (std::get<2>(shape) != 32 || rows <= 0 || extent <= 1 || count <= 0.0)
    return 0.0;

  constexpr int64_t warpWidth = 32;
  auto add = profile.operationRates.find("f32.add");
  if (add == profile.operationRates.end() || add->second.throughput <= 0.0 ||
      profile.shuffleLanesPerCycle <= 0.0)
    return 0.0;

  const double scalarReductionOps = work.reductionOperations *
                                    static_cast<double>(rows) *
                                    static_cast<double>(extent - 1);
  resources.reduction =
      scalarReductionOps / add->second.throughput * add->second.factor;

  const int64_t participatingLanes = std::min(extent, warpWidth);
  int64_t shuffleDepth = 0;
  for (int64_t lanes = participatingLanes; lanes > 1;
       lanes = llvm::divideCeil(lanes, int64_t(2)))
    ++shuffleDepth;

  bool crossWarpReduction = false;
  int64_t participatingWarps = 1;
  if (extent > warpWidth && profile.prefixScanWarpCount > 1) {
    participatingWarps = std::min<int64_t>(profile.prefixScanWarpCount,
                                           llvm::divideCeil(extent, warpWidth));
    if (participatingWarps > 1) {
      crossWarpReduction = true;
      for (int64_t warps = participatingWarps; warps > 1;
           warps = llvm::divideCeil(warps, int64_t(2)))
        ++shuffleDepth;
    }
  }

  double shuffleResultStreams = work.reductionOperations;
  for (const auto &[mshape, mcount] : work.scalarizedMultiResultReductionCounts)
    if (mcount > 0.0 && std::get<2>(mshape) > 1)
      shuffleResultStreams +=
          mcount * static_cast<double>(std::get<2>(mshape) - 1);

  resources.shuffle = shuffleResultStreams * static_cast<double>(rows) *
                      static_cast<double>(participatingLanes - 1) /
                      profile.shuffleLanesPerCycle;

  double barrierCyclesPerReduction = 3.0 * profile.prefixScanStepLatencyCycles;
  if (crossWarpReduction &&
      !profile.crossWarpReductionBarrierCyclesByWarps.empty()) {
    barrierCyclesPerReduction = interpolateCurve(
        profile.crossWarpReductionBarrierCyclesByWarps, participatingWarps);
  }
  const double crossWarpSyncCycles =
      crossWarpReduction ? work.reductionOperations * barrierCyclesPerReduction
                         : 0.0;
  const double extraResultStreams =
      std::max(0.0, shuffleResultStreams - work.reductionOperations);

  return (!profile.crossWarpReductionBarrierCyclesByWarps.empty()
              ? (work.reductionOperations * static_cast<double>(shuffleDepth) *
                     profile.prefixScanStepLatencyCycles +
                 extraResultStreams * static_cast<double>(shuffleDepth) * 4.5)
              : shuffleResultStreams * static_cast<double>(shuffleDepth) *
                    profile.prefixScanStepLatencyCycles) +
         crossWarpSyncCycles;
}

double estimateRecurrenceStageBaseCycles(const LogicalStage &stage,
                                         const StageResourceCycles &r,
                                         StageMode mode,
                                         const HardwareProfile &profile,
                                         double iterationCount,
                                         double serialBodyCycles) {
  // Loads, stores and layout conversion feed the next recurrence value.
  const double recurrenceMemoryService =
      r.load + r.store + r.continuousLoadGroup + r.continuousStoreGroup +
      r.indirectLoadGroup + r.sharedLayout;
  const double dependencyFactor = mode == StageMode::SIMD
                                      ? profile.simd.prefixScanDependencyFactor
                                      : profile.simt.prefixScanDependencyFactor;
  const double scanDependency =
      std::max(r.prefixScanCriticalPath,
               r.scanShuffle * std::max(1.0, dependencyFactor));
  const double dependencyBody = std::max(r.criticalPath, scanDependency);
  bool canOverlapSimdLoad =
      mode == StageMode::SIMD && stage.features.hasReduction &&
      !stage.features.hasIndirectMemory && r.indirectLoadGroup == 0.0;
  if (canOverlapSimdLoad) {
    for (const StageMemoryAccess &access : stage.workload.memoryAccesses) {
      if (access.store)
        continue;
      if (access.addressDependsOnLoadedIndex ||
          access.addressDependsOnLoopCarriedData ||
          access.addressHasNonAffineTensorComputation ||
          access.addressHasTensorControlFlowSelection) {
        canOverlapSimdLoad = false;
        break;
      }
    }
  }
  const double analyticalCritical =
      dependencyBody > 0.0
          ? (canOverlapSimdLoad
                 ? std::max({dependencyBody + r.atomic,
                             recurrenceMemoryService + r.atomic, r.issue})
                 : std::max(dependencyBody + recurrenceMemoryService + r.atomic,
                            r.issue))
          : serialBodyCycles;
  const double critical =
      std::max(analyticalCritical, r.recurrenceGroupCriticalPath);
  return r.setup + r.recurrenceGroupStartup + iterationCount * critical;
}

double estimateRecurrenceSuperBlockCycles(const LogicalStage &stage,
                                          const StageResourceCycles &resources,
                                          double fixedCycles, double factor,
                                          double controlBodyCycles,
                                          double uniformLoadCycles,
                                          double prefixScanDependencyFactor) {
  const double iters =
      static_cast<double>(std::max<int64_t>(1, stage.iterationCount));
  // The fitted loads already cover all F programs and all iterations.
  const double groupLoad = resources.contiguousMemoryTotal / iters;
  const double oneProgramExecution =
      resources.scalar + resources.load + resources.store + resources.atomic +
      resources.sharedLayout + resources.compute + resources.predicate +
      resources.reduction + resources.shuffle + resources.dot +
      controlBodyCycles + resources.spill;
  const double recurrenceMemoryService =
      resources.load + resources.store + resources.atomic +
      resources.continuousLoadGroup + resources.continuousStoreGroup +
      resources.indirectLoadGroup + resources.sharedLayout;
  const double dependency =
      resources.scanFormulaCounts.empty()
          ? resources.criticalPath
          : std::max({resources.criticalPath, resources.prefixScanCriticalPath,
                      resources.scanShuffle *
                          std::max(1.0, prefixScanDependencyFactor)});
  const double oneProgramDependency =
      dependency > 0.0
          ? std::max(dependency + recurrenceMemoryService + groupLoad,
                     resources.issue)
          : std::max(oneProgramExecution + groupLoad, resources.issue);
  // Uniform loads and fitted reductions overlap across programs. Fallback
  // reduction work still uses the group's throughput and scales with F.
  const double uniformLoadLatency =
      uniformLoadCycles > 0.0 ? std::min(resources.load, uniformLoadCycles)
                              : 0.0;
  const double sharedLatency =
      uniformLoadLatency + resources.fittedReductionLatency;
  const double scaledProgramExecution =
      groupLoad + sharedLatency +
      factor * std::max(0.0, oneProgramExecution - sharedLatency);
  const double groupBody = std::max(
      {oneProgramDependency, scaledProgramExecution, factor * resources.issue,
       resources.recurrenceGroupCriticalPath});
  return fixedCycles + resources.recurrenceGroupStartup +
         iters * (groupBody + factor * resources.privateStackCombinedFloor);
}

void populateRecurrenceCostTableFields(StageCostTable &table,
                                       const HardwareProfile &profile) {
  table.simdRecurrenceLlcCapacityBytes =
      profile.simd.recurrenceLlcCapacityBytes;
  table.simdRecurrenceColdHbmMissLatencyCycles =
      profile.simd.recurrenceColdHbmMissLatencyCycles;
  table.simdRecurrenceColdHbmLatencyAmortizationBytes =
      profile.simd.recurrenceColdHbmLatencyAmortizationBytes;
  table.simtRecurrenceLlcCapacityBytes =
      profile.simt.recurrenceLlcCapacityBytes;
  table.simtRecurrenceColdHbmReadBytesPerCycle =
      profile.simt.recurrenceColdHbmReadBytesPerCycle;
  table.simtRecurrenceColdHbmMissLatencyCycles =
      profile.simt.recurrenceColdHbmMissLatencyCycles;
}

void populateRecurrenceUniformLoadLatency(
    const LogicalStage &stage, StageResourceCycles &resources,
    const StageImplementation &implementation, double uniformLoadCycles) {
  if (implementation.mode == StageMode::SIMT &&
      stage.costModelKind == StageCostModelKind::LoopCarriedRecurrence &&
      uniformLoadCycles > 0.0) {
    resources.uniformLoadLatency = std::min(resources.load, uniformLoadCycles);
  }
}

double
computePredicatedRecurrenceTailCredit(const LogicalStageCost &stage,
                                      const StageImplementationCost &selected,
                                      int64_t tailPrograms) {
  if (selected.implementation.mode != StageMode::SIMT ||
      selected.implementation.localScope ||
      selected.implementation.superblockFactor <= 1 || tailPrograms <= 0 ||
      stage.model != "loop_carried_recurrence" ||
      selected.resources.recurrenceGroupCriticalPath > 0.0)
    return 0.0;
  const int64_t factor = selected.implementation.superblockFactor;
  const int64_t active = std::min<int64_t>(tailPrograms, factor);
  if (active >= factor)
    return 0.0;
  const int64_t iters = std::max<int64_t>(1, stage.iterationCount);
  const double fullGroupIter =
      std::max(0.0, selected.totalCycles - selected.resources.setup -
                        selected.resources.recurrenceGroupStartup) /
      static_cast<double>(iters);
  const double recurrenceMemoryService =
      selected.resources.load + selected.resources.store +
      selected.resources.spill + selected.resources.atomic +
      selected.resources.continuousLoadGroup +
      selected.resources.continuousStoreGroup +
      selected.resources.indirectLoadGroup + selected.resources.sharedLayout;
  double oneProgramDependency =
      selected.resources.criticalPath > 0.0
          ? std::max(selected.resources.criticalPath + recurrenceMemoryService,
                     selected.resources.issue)
          : selected.resources.issue;
  for (const StageImplementationCost &impl : stage.implementations) {
    if (impl.implementation.mode == StageMode::SIMT &&
        !impl.implementation.localScope &&
        impl.implementation.superblockFactor == 1) {
      const double f1Iter =
          std::max(0.0, impl.totalCycles - impl.resources.setup -
                            impl.resources.recurrenceGroupStartup) /
          static_cast<double>(iters);
      oneProgramDependency = std::max(oneProgramDependency, f1Iter);
      break;
    }
  }
  const double activeFraction =
      static_cast<double>(active) / static_cast<double>(factor);
  const double sharedLatency =
      std::min(fullGroupIter, selected.resources.uniformLoadLatency +
                                  selected.resources.fittedReductionLatency);
  const double scaledTailIter =
      sharedLatency +
      activeFraction * std::max(0.0, fullGroupIter - sharedLatency);
  const double tailGroupIter =
      std::min(fullGroupIter, std::max(oneProgramDependency, scaledTailIter));
  return static_cast<double>(iters) *
         std::max(0.0, fullGroupIter - tailGroupIter);
}

double computeRecurrenceLlcMissPenalty(const StageCostTable &costTable,
                                       const LogicalStageCost &stage,
                                       const StageImplementationCost &selected,
                                       int64_t schedulingSlots,
                                       int64_t repetitions) {
  if (stage.model != "loop_carried_recurrence" || stage.features.hasDot ||
      selected.resources.recurrenceGroupCriticalPath > 0.0 ||
      stage.workload.loadBytes <= 0.0 || stage.workload.loadOperations <= 0.0 ||
      repetitions <= 0)
    return 0.0;
  const bool isSimd = selected.implementation.mode == StageMode::SIMD;
  const int64_t llcBytes = isSimd ? costTable.simdRecurrenceLlcCapacityBytes
                                  : costTable.simtRecurrenceLlcCapacityBytes;
  if (llcBytes <= 0)
    return 0.0;
  const int64_t concurrentPrograms =
      std::min<int64_t>(std::max<int64_t>(1, costTable.logicalProgramCountHint),
                        std::max<int64_t>(1, schedulingSlots));
  const int64_t iters = std::max<int64_t>(1, stage.iterationCount);
  // Estimate the actual distinct address footprint per program: loads whose
  // address advances across iterations span `iters * bytes`, whereas
  // loop-invariant loads re-reading the same buffer occupy only one copy in
  // LLC regardless of iteration count.
  double perProgramFootprintBytes = 0.0;
  if (!stage.workload.memoryAccesses.empty()) {
    llvm::SmallDenseMap<uint64_t, double, 8> invariantFootprintByBase;
    for (const StageMemoryAccess &access : stage.workload.memoryAccesses) {
      if (access.store || access.count <= 0.0 || access.elementBits <= 0)
        continue;
      const auto elems = accessElements(access);
      if (!elems || *elems <= 0)
        continue;
      const double singleAccessBytes =
          static_cast<double>(*elems) *
          (static_cast<double>(access.elementBits) / 8.0);
      if (access.addressVariesAcrossLoop) {
        perProgramFootprintBytes +=
            static_cast<double>(iters) * access.count * singleAccessBytes;
      } else {
        double &slot = invariantFootprintByBase[access.basePointerId];
        slot = std::max(slot, singleAccessBytes);
      }
    }
    for (const auto &entry : invariantFootprintByBase)
      perProgramFootprintBytes += entry.second;
  } else {
    perProgramFootprintBytes =
        stage.features.hasPointerInduction
            ? static_cast<double>(iters) * stage.workload.loadBytes
            : stage.workload.loadBytes;
  }
  const double activeWaveFootprintBytes =
      static_cast<double>(concurrentPrograms) * perProgramFootprintBytes;
  if (activeWaveFootprintBytes <= static_cast<double>(llcBytes))
    return 0.0;
  const double ratio = static_cast<double>(llcBytes) / activeWaveFootprintBytes;
  const double missFraction = std::max(0.0, 1.0 - ratio * ratio);
  if (missFraction <= 0.0)
    return 0.0;
  double extraPerIter = 0.0;
  if (isSimd) {
    if (costTable.simdRecurrenceColdHbmMissLatencyCycles <= 0.0)
      return 0.0;
    const double bytesPerLoad =
        stage.workload.loadBytes / stage.workload.loadOperations;
    const double amortBytes =
        costTable.simdRecurrenceColdHbmLatencyAmortizationBytes > 0.0
            ? costTable.simdRecurrenceColdHbmLatencyAmortizationBytes
            : 4096.0;
    const double unhiddenFactor =
        bytesPerLoad > 0.0 ? std::min(1.0, amortBytes / bytesPerLoad) : 1.0;
    extraPerIter = missFraction * stage.workload.loadOperations *
                   costTable.simdRecurrenceColdHbmMissLatencyCycles *
                   unhiddenFactor;
  } else {
    if (costTable.simtRecurrenceColdHbmReadBytesPerCycle <= 0.0)
      return 0.0;
    const double coldLoadCycles =
        stage.workload.loadOperations *
            costTable.simtRecurrenceColdHbmMissLatencyCycles +
        stage.workload.loadBytes /
            costTable.simtRecurrenceColdHbmReadBytesPerCycle;
    const double l2LoadCycles =
        selected.resources.load + selected.resources.continuousLoadGroup;
    extraPerIter = missFraction * std::max(0.0, coldLoadCycles - l2LoadCycles);
  }
  return static_cast<double>(repetitions) * static_cast<double>(iters) *
         extraPerIter;
}

} // namespace mlir::ascend
