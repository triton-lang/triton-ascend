//===- StageRouteCostModel.cpp - Logical-stage route solver ---------------===//

#include "AscendModel/RouteModel/StageRouteCostModel.h"
#include "AscendModel/RouteModel/Models/ContiguousMemoryCostModel.h"
#include "AscendModel/RouteModel/Models/LoopCarriedRecurrenceCostModel.h"
#include "AscendModel/RouteModel/Models/StridedMemoryCostModel.h"
#include "llvm/Support/MathExtras.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <optional>
#include <queue>
#include <system_error>
#include <tuple>

using namespace mlir;
using namespace mlir::ascend;

bool KernelLaunchCost::isValid() const {
  const std::array costs{firstDispatch,
                         multiParentFirstDispatch,
                         parentStartInterval,
                         scalarPrologue,
                         scalarEpilogue,
                         taskResponse,
                         parentBodyPressure,
                         pipelinedParentBodyPressure,
                         scalarStoreParentPressure,
                         scalarStorePressureCap};
  return !evidence.empty() && llvm::all_of(costs, [](double value) {
    return std::isfinite(value) && value >= 0.0;
  });
}

double KernelLaunchCost::dispatchStart(int64_t physicalProgramCount) const {
  return physicalProgramCount > 1 ? multiParentFirstDispatch : firstDispatch;
}

double KernelLaunchCost::lastParentOffset(int64_t physicalProgramCount) const {
  return static_cast<double>(std::max<int64_t>(0, physicalProgramCount - 1)) *
         parentStartInterval;
}

double KernelLaunchCost::estimate(int64_t physicalProgramCount) const {
  return dispatchStart(physicalProgramCount) +
         lastParentOffset(physicalProgramCount) + scalarPrologue +
         scalarEpilogue + taskResponse;
}

namespace {

static constexpr double StageWorkload::*workloadScalarFields[] = {
    &StageWorkload::scalarOperations,
    &StageWorkload::loadBytes,
    &StageWorkload::storeBytes,
    &StageWorkload::loadOperations,
    &StageWorkload::storeOperations,
    &StageWorkload::loadWarpInstructions,
    &StageWorkload::complementaryLoadBytesCredit,
    &StageWorkload::complementaryLoadWarpServiceCredit,
    &StageWorkload::inactiveRowLoadWarpServiceCredit,
    &StageWorkload::storeWarpInstructions,
    &StageWorkload::indirectLoadBytes,
    &StageWorkload::indirectStoreBytes,
    &StageWorkload::indirectLoadTransactions,
    &StageWorkload::indirectStoreTransactions,
    &StageWorkload::partialContinuousLoadRows,
    &StageWorkload::partialContinuousStoreRows,
    &StageWorkload::partialContinuousLoadBytes,
    &StageWorkload::partialContinuousStoreBytes,
    &StageWorkload::partialContinuousLoadWarpInstructions,
    &StageWorkload::partialContinuousStoreWarpInstructions,
    &StageWorkload::sharedLocalLoadInstructions,
    &StageWorkload::sharedLocalStoreInstructions,
    &StageWorkload::privateStackLoadInstructions,
    &StageWorkload::privateStackStoreInstructions,
    &StageWorkload::reductionOperations,
    &StageWorkload::shuffleLaneSteps,
    &StageWorkload::dotOperations,
    &StageWorkload::dotFlops,
    &StageWorkload::loopBackedges,
    &StageWorkload::conditionalBranches,
    &StageWorkload::divergentBranches,
    &StageWorkload::synchronizations,
    &StageWorkload::scalarLoadCount,
    &StageWorkload::scalarStoreCount,
};

template <typename Map> static void scaleCounts(Map &counts, double scale) {
  for (auto &entry : counts)
    entry.second *= scale;
}

template <typename Map> static void mergeCounts(Map &into, const Map &from) {
  for (const auto &[key, count] : from)
    into[key] += count;
}

static double mixedLocalScopeLoopMultiplicity(const LogicalStageCost &stage) {
  return !stage.enclosingLoopStages.empty() && stage.iterationCount > 1
             ? static_cast<double>(stage.iterationCount)
             : 1.0;
}

static double mixedEquivalentStageCost(const LogicalStageCost &stage,
                                       const StageImplementationCost &selected,
                                       const ScopeHandoffCost &scopeHandoff) {
  if (selected.implementation.mode != StageMode::SIMT ||
      !selected.implementation.localScope || !stage.localSimtMaterializable)
    return selected.totalCycles;
  // All anchors owned by a Stage are merged into one compound scope before this
  // candidate becomes legal. When the Stage sits inside an enclosing split
  // loop, each iteration enters and exits the local SIMT scope.
  const double loopMultiplicity = mixedLocalScopeLoopMultiplicity(stage);
  const double boundaryData =
      loopMultiplicity *
      scopeHandoff.estimateScopeBoundaryData(
          llvm::divideCeil(stage.scopeInputTensorBytes,
                           selected.implementation.aivSubblocks),
          llvm::divideCeil(stage.scopeOutputTensorBytes,
                           selected.implementation.aivSubblocks),
          selected.implementation.superblockFactor);
  return selected.totalCycles + boundaryData +
         (selected.localScopeCompletionInclusive
              ? 0.0
              : loopMultiplicity * scopeHandoff.fixedCyclesForAivSubblocks(
                                       selected.implementation.aivSubblocks));
}

static double mixedExecutionMultiplicity(const LogicalStageCost &stage,
                                         const StageImplementationCost &cost,
                                         int64_t factor) {
  if (factor <= 1 || cost.implementation.mode != StageMode::SIMD ||
      !stage.features.insideAutoBlockifyV1Loop)
    return 1.0;
  // MaterializeSIMTScopeSuperBlock groups F logical programs in one physical
  // V1-loop iteration.
  return static_cast<double>(factor);
}

static double mixedBaseStageCost(const LogicalStageCost &stage,
                                 const StageImplementationCost &cost,
                                 int64_t factor) {
  const double multiplicity = mixedExecutionMultiplicity(stage, cost, factor);
  const double setup = cost.resources.setup;
  return setup + multiplicity * std::max(0.0, cost.totalCycles - setup);
}

static double mixedBodyStageCost(const LogicalStageCost &stage,
                                 const StageImplementationCost &cost,
                                 int64_t factor,
                                 const ScopeHandoffCost &scopeHandoff) {
  double body = mixedBaseStageCost(stage, cost, factor);
  if (cost.implementation.mode == StageMode::SIMT &&
      cost.implementation.localScope && stage.localSimtMaterializable)
    body += mixedLocalScopeLoopMultiplicity(stage) *
            scopeHandoff.estimateScopeBoundaryData(
                llvm::divideCeil(stage.scopeInputTensorBytes,
                                 cost.implementation.aivSubblocks),
                llvm::divideCeil(stage.scopeOutputTensorBytes,
                                 cost.implementation.aivSubblocks),
                factor);
  return body;
}

/// Runtime schedule generated by AutoBlockify V1 for one scheduling slot.
///
struct RuntimeSchedule {
  int64_t slots = 1;
  int64_t programsPerSlot = 0; // Q = ceil(P / C)
  int64_t fullGroups = 0;      // floor(Q / F)
  int64_t tailPrograms = 0;    // Q % F
  int64_t wholeIterations = 0; // ceil(Q / F), pure-SIMT VF loop
  int64_t mixedIterations = 0; // fullGroups + tailPrograms, local scope
};

static int64_t ceilDivNonNegative(int64_t numerator, int64_t denominator) {
  if (denominator <= 0 || numerator <= 0)
    return 0;
  return numerator / denominator + (numerator % denominator != 0 ? 1 : 0);
}

static RuntimeSchedule makeRuntimeSchedule(int64_t logicalPrograms,
                                           int64_t physicalSlots,
                                           int64_t factor) {
  RuntimeSchedule schedule;
  schedule.slots = std::max<int64_t>(1, physicalSlots);
  const int64_t safeFactor = std::max<int64_t>(1, factor);
  schedule.programsPerSlot =
      ceilDivNonNegative(logicalPrograms, schedule.slots);
  schedule.fullGroups = schedule.programsPerSlot / safeFactor;
  schedule.tailPrograms = schedule.programsPerSlot % safeFactor;
  schedule.wholeIterations =
      schedule.fullGroups + (schedule.tailPrograms != 0 ? 1 : 0);
  schedule.mixedIterations = schedule.fullGroups + schedule.tailPrograms;
  return schedule;
}

/// Look up a bounded two-dimensional completion surface.
static std::optional<double> interpolateBoundedCompositionSurface(
    const std::map<int64_t, std::map<int64_t, double>> &surface,
    int64_t indirectWarpInstructions, int64_t dotFlops) {
  if (surface.empty() || indirectWarpInstructions < surface.begin()->first ||
      indirectWarpInstructions > surface.rbegin()->first)
    return std::nullopt;

  auto interpolateInner =
      [dotFlops](
          const std::map<int64_t, double> &curve) -> std::optional<double> {
    if (curve.empty() || dotFlops < curve.begin()->first ||
        dotFlops > curve.rbegin()->first)
      return std::nullopt;
    auto upper = curve.lower_bound(dotFlops);
    if (upper == curve.end())
      return std::nullopt;
    if (upper->first == dotFlops)
      return upper->second;
    if (upper == curve.begin())
      return std::nullopt;
    auto lower = std::prev(upper);
    const double ratio = static_cast<double>(dotFlops - lower->first) /
                         static_cast<double>(upper->first - lower->first);
    return lower->second + ratio * (upper->second - lower->second);
  };

  auto upper = surface.lower_bound(indirectWarpInstructions);
  if (upper == surface.end())
    return std::nullopt;
  auto upperValue = interpolateInner(upper->second);
  if (!upperValue)
    return std::nullopt;
  if (upper->first == indirectWarpInstructions)
    return upperValue;
  if (upper == surface.begin())
    return std::nullopt;
  auto lower = std::prev(upper);
  auto lowerValue = interpolateInner(lower->second);
  if (!lowerValue)
    return std::nullopt;
  const double ratio =
      static_cast<double>(indirectWarpInstructions - lower->first) /
      static_cast<double>(upper->first - lower->first);
  return *lowerValue + ratio * (*upperValue - *lowerValue);
}

static std::optional<int64_t> exactNonNegativeWorkCount(double value) {
  if (!std::isfinite(value) || value < 0.0 ||
      value > static_cast<double>(std::numeric_limits<int64_t>::max()))
    return std::nullopt;
  const double rounded = std::round(value);
  if (std::abs(value - rounded) > 1.0e-9)
    return std::nullopt;
  return static_cast<int64_t>(rounded);
}

struct SingleReductionFacts {
  int64_t rows;
  int64_t extent;
  int64_t elementBits;
};

static std::optional<SingleReductionFacts>
singleReductionFacts(const LogicalStageCost &stage, bool requireSingleAdd,
                     bool allowRepeated = false) {
  if (stage.model != "rowwise_reduction" ||
      (!allowRepeated && stage.iterationCount != 1) ||
      stage.workload.reductionGeometryCounts.size() != 1)
    return std::nullopt;
  if (requireSingleAdd &&
      (stage.workload.reductionCombineClassCounts.size() != 1 ||
       stage.workload.reductionCombineClassCounts.count("add") != 1 ||
       exactNonNegativeWorkCount(
           stage.workload.reductionCombineClassCounts.at("add"))
               .value_or(-1) != 1))
    return std::nullopt;
  const auto &[geometry, count] =
      *stage.workload.reductionGeometryCounts.begin();
  if (exactNonNegativeWorkCount(count).value_or(-1) != 1)
    return std::nullopt;
  const auto [rows, extent, elementBits] = geometry;
  return SingleReductionFacts{rows, extent, elementBits};
}

static bool
hasUnsupportedStraightLineCompletion(const LogicalStageCost &stage) {
  const bool scheduleShell = stage.model == "auto_blockify_dispatch" ||
                             stage.model == "auto_blockify_loop";
  return stage.features.hasDot || stage.features.hasAtomicMemory ||
         stage.features.hasPrefixScan || stage.features.hasIndirectMemory ||
         stage.features.hasLoopCarriedDataDependency ||
         (stage.features.hasLoop && !scheduleShell);
}

static double
retargetRoute(StageRoutePlan &plan, double target,
              std::optional<size_t> preservedStage = std::nullopt) {
  target = std::max(0.0, target);
  const double original = plan.totalCycles;
  if (original > 0.0) {
    const double scale = target / original;
    for (size_t i = 0; i < plan.logicalStageCycles.size(); ++i) {
      if (i == preservedStage) {
        target += plan.logicalStageCycles[i] * (1.0 - scale);
        continue;
      }
      plan.logicalStageCycles[i] *= scale;
      plan.scopeHandoffCycles[i] *= scale;
    }
  }
  plan.totalCycles = target;
  return target - original;
}

static void
setDiagnostics(StageRoutePlan &plan,
               std::initializer_list<
                   std::pair<llvm::StringRef, StageRouteDiagnostics::Value>>
                   values) {
  for (const auto &entry : values) {
    llvm::StringRef key = entry.first;
    std::visit(
        [&](const auto &typedValue) {
          plan.diagnostic<std::decay_t<decltype(typedValue)>>(key) = typedValue;
        },
        entry.second);
  }
}

struct MinmaxScanFacts {
  size_t stageIndex = 0;
  bool exact = true;
  int64_t count = 0;
  int64_t sequences = 0;
  int64_t extent = 0;
  int64_t stride = 0;
  bool fp32 = false;
  bool directContiguousMemory = true;
  double contiguousLoads = 0.0;
  double contiguousStores = 0.0;
};

static MinmaxScanFacts minmaxScanFacts(const StageCostTable &table) {
  MinmaxScanFacts facts;
  for (const LogicalStageCost &stage : table.stages) {
    const bool scheduleShell = stage.model == "auto_blockify_dispatch" ||
                               stage.model == "auto_blockify_loop";
    facts.exact &= !stage.features.hasDot && !stage.features.hasAtomicMemory &&
                   !stage.features.hasIndirectMemory &&
                   !stage.features.hasLoopCarriedDataDependency &&
                   (!stage.features.hasLoop || scheduleShell);
    if (stage.features.hasContiguousMemory) {
      facts.contiguousLoads += stage.workload.loadOperations;
      facts.contiguousStores += stage.workload.storeOperations;
    } else if (stage.workload.loadOperations > 0.0 ||
               stage.workload.storeOperations > 0.0) {
      facts.directContiguousMemory = false;
    }
    if (!stage.features.hasPrefixScan)
      continue;
    if (stage.model != "prefix_scan" || stage.iterationCount != 1 ||
        stage.workload.prefixScanCounts.size() != 1) {
      facts.exact = false;
      continue;
    }
    const auto &[geometry, count] = *stage.workload.prefixScanCounts.begin();
    const auto exactCount = exactNonNegativeWorkCount(count);
    const auto &[extent, sequences, stride, results, reverse, combine, dataType,
                 rank, dimension, elementBits, fullShape, exactCombine,
                 simpleBinary] = geometry;
    if (!exactCount || *exactCount != 1 || extent <= 1 || sequences <= 1 ||
        stride <= 0 || results != 1 || reverse || combine != "minmax") {
      facts.exact = false;
      continue;
    }
    ++facts.count;
    facts.stageIndex = static_cast<size_t>(&stage - table.stages.data());
    facts.sequences = sequences;
    facts.extent = extent;
    facts.stride = stride;
    facts.fp32 = dataType == "f32";
  }
  facts.exact &= facts.count == 1;
  return facts;
}

static const StageImplementationCost *
findImplementationCost(const LogicalStageCost &stage,
                       const StageImplementation &implementation) {
  for (const StageImplementationCost &cost : stage.implementations)
    if (cost.implementation.mode == implementation.mode &&
        cost.implementation.superblockFactor ==
            implementation.superblockFactor &&
        cost.implementation.localScope == implementation.localScope &&
        cost.implementation.aivSubblocks == implementation.aivSubblocks)
      return &cost;
  return nullptr;
}

static bool fittedScanOwnsCompletion(size_t stageIndex,
                                     const StageCostTable &table,
                                     const StageRoutePlan &plan) {
  if (stageIndex >= plan.implementations.size())
    return false;
  const LogicalStageCost &stage = table.stages[stageIndex];
  const auto *selected =
      findImplementationCost(stage, plan.implementations[stageIndex]);
  if (!selected || selected->resources.scanCompletionCycles <= 0.0)
    return false;
  // A partial fit still needs the kernel helper for the uncovered scans.
  const auto sumCount = [](double count, const auto &entry) {
    return count + entry.second;
  };
  const auto &fitted = selected->resources.scanFormulaCounts;
  const auto &scans = stage.workload.prefixScanCounts;
  return std::accumulate(fitted.begin(), fitted.end(), 0.0, sumCount) >=
         std::accumulate(scans.begin(), scans.end(), 0.0, sumCount);
}

/// AutoBlockify V1 is a route-conditional execution schedule.
static void removeAutoBlockifyCostFromAllSIMD(StageRoutePlan &plan,
                                              const StageCostTable &costTable) {
  if (!plan.legal || plan.logicalStageCycles.size() != costTable.stages.size())
    return;
  for (size_t index = 0; index < costTable.stages.size(); ++index) {
    const llvm::StringRef model = costTable.stages[index].model;
    if (model != "auto_blockify_dispatch" && model != "auto_blockify_loop")
      continue;
    // Kernel setup is attached to the first Stage for accounting, but is not an
    // AutoBlockify instruction.
    double setup = 0.0;
    if (const StageImplementationCost *selected = findImplementationCost(
            costTable.stages[index], plan.implementations[index]))
      setup = selected->resources.setup;
    plan.totalCycles += setup - plan.logicalStageCycles[index];
    plan.logicalStageCycles[index] = setup;
    plan.scopeHandoffCycles[index] = 0.0;
  }
  plan.totalCycles = std::max(0.0, plan.totalCycles);
}

static double
genericPredicatedDotTailCredit(const LogicalStageCost &stage,
                               const StageImplementationCost &selected,
                               int64_t tailPrograms) {
  if (selected.implementation.mode != StageMode::SIMT ||
      selected.implementation.localScope ||
      selected.implementation.superblockFactor <= 1 || tailPrograms <= 0 ||
      !stage.features.hasDot || selected.resources.dot <= 0.0 ||
      selected.resources.dotOperandGroup > 0.0)
    return 0.0;
  const int64_t factor = selected.implementation.superblockFactor;
  const int64_t active = std::min<int64_t>(tailPrograms, factor);
  const double inactiveFraction =
      static_cast<double>(factor - active) / static_cast<double>(factor);
  const double fullGroupDot =
      static_cast<double>(factor) *
      static_cast<double>(std::max<int64_t>(1, stage.iterationCount)) *
      selected.resources.dot;
  return inactiveFraction * fullGroupDot;
}

} // namespace

llvm::StringRef mlir::ascend::stringifyStageMode(StageMode mode) {
  return mode == StageMode::SIMD ? "simd" : "simt";
}

llvm::StringRef
mlir::ascend::stringifyStageDependencyKind(StageDependencyKind kind) {
  switch (kind) {
  case StageDependencyKind::IntraIterationData:
    return "intra_iteration_data";
  case StageDependencyKind::LoopCarriedData:
    return "loop_carried_data";
  }
  llvm_unreachable("unknown Stage dependency kind");
}

bool StageDependency::isValid() const {
  if (sourceStage.empty() || targetStage.empty() || carriedValueIndex < 0 ||
      carriedValueName.empty() || carriedValueBytes < 0)
    return false;
  if (kind == StageDependencyKind::IntraIterationData)
    return iterationDistance == 0;
  return !loopStage.empty() && iterationDistance > 0;
}

llvm::json::Object StageDependency::toJSON() const {
  return llvm::json::Object{{"kind", stringifyStageDependencyKind(kind)},
                            {"loop_stage", loopStage},
                            {"source_stage", sourceStage},
                            {"target_stage", targetStage},
                            {"iteration_distance", iterationDistance},
                            {"carried_value_index", carriedValueIndex},
                            {"carried_value_name", carriedValueName},
                            {"carried_value_bytes", carriedValueBytes},
                            {"source_location", sourceLocation}};
}

static llvm::StringRef stringifyStageKernelRoute(StageKernelRouteKind kind) {
  switch (kind) {
  case StageKernelRouteKind::AllSIMD:
    return "all_simd";
  case StageKernelRouteKind::AllSIMT:
    return "all_simt_only";
  case StageKernelRouteKind::Mixed:
    return "mixed_simd_simt";
  }
  llvm_unreachable("unknown stage kernel route kind");
}

static llvm::StringRef stringifyStageSchedule(StageScheduleKind kind) {
  switch (kind) {
  case StageScheduleKind::StraightLine:
    return "straight_line";
  case StageScheduleKind::IndependentPipelined:
    return "independent_pipelined";
  case StageScheduleKind::LoopCarriedSerial:
    return "loop_carried_serial";
  case StageScheduleKind::PartiallyDependent:
    return "partially_dependent";
  }
  llvm_unreachable("unknown stage schedule kind");
}

bool StageImplementation::isValid() const {
  if ((aivSubblocks != 1 && aivSubblocks != 2) ||
      (aivSubblocks != 1 && (!localScope || mode != StageMode::SIMT)))
    return false;
  if (superblockFactor <= 0 || (superblockFactor & (superblockFactor - 1)) != 0)
    return false;
  if (mode == StageMode::SIMD)
    return superblockFactor == 1 && !localScope;
  return true;
}

llvm::json::Object StageImplementation::toJSON() const {
  llvm::json::Object result{
      {"mode", stringifyStageMode(mode)},
      {"superblock_factor", superblockFactor},
      {"materialization",
       localScope ? "local_simt_scope_with_kernel_v1" : "whole_kernel"}};
  if (mode == StageMode::SIMT)
    result["simt_workload_aiv_partitions"] = aivSubblocks;
  return result;
}

bool StageModelFeatures::isValid() const {
  return conditionalBranchCount >= 0 && divergentBranchCount >= 0 &&
         loopBackedgeCount >= 0 && upperBoundLoopCount >= 0 &&
         unknownTripCountLoopCount >= 0 && synchronizationCount >= 0 &&
         parallelRecurrenceGroupCount > 0 && std::isfinite(activeLaneRatio) &&
         activeLaneRatio >= 0.0 && activeLaneRatio <= 1.0 &&
         (!hasLoopCarriedDataDependency || hasLoop);
}

bool StageModelFeatures::permitsSimdRoofline() const {
  return !hasLoopCarriedDataDependency;
}

int64_t StageMemoryAccess::effectiveRank() const {
  int64_t rank = 0;
  for (int64_t extent : shape)
    if (extent > 1)
      ++rank;
  return rank;
}

bool StageMemoryAccess::hasStaticLayout() const {
  if (shape.empty() || strides.size() != shape.size() || elementBits <= 0 ||
      elementBits % 8 != 0)
    return false;
  if (!llvm::all_of(shape, [](int64_t extent) { return extent > 0; }))
    return false;
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    if (!strides[axis])
      return false;
    if (shape[axis] > 1 && *strides[axis] <= 0)
      return false;
    if (shape[axis] == 1 && *strides[axis] < 0)
      return false;
  }
  return true;
}

int64_t StageMemoryAccess::contiguousAxisBytes() const {
  if (!hasStaticLayout())
    return 0;
  const int64_t elementBytes = elementBits / 8;
  for (size_t axis = 0; axis < shape.size(); ++axis)
    if (shape[axis] > 1 && *strides[axis] == 1) {
      if (shape[axis] > std::numeric_limits<int64_t>::max() / elementBytes)
        return 0;
      return shape[axis] * elementBytes;
    }
  // Stride > 1 creates holes, not a longer contiguous run. Singleton axes
  // do not establish continuity of the varying dimensions.
  return elementBytes;
}

int64_t StageMemoryAccess::rowBytes() const { return contiguousAxisBytes(); }

int64_t StageMemoryAccess::rowStrideBytes() const {
  if (!hasStaticLayout())
    return 0;
  const int64_t elementBytes = elementBits / 8;
  llvm::SmallVector<std::pair<int64_t, int64_t>, 5> dimensions;
  for (size_t index = 0; index < shape.size(); ++index)
    if (shape[index] > 1 && strides[index])
      dimensions.emplace_back(*strides[index], shape[index]);
  llvm::sort(dimensions);
  if (dimensions.empty())
    return rowBytes();
  const size_t rowAxis = dimensions.front().first == 1 ? 1 : 0;
  if (rowAxis == dimensions.size())
    return rowBytes();
  if (dimensions[rowAxis].first >
      std::numeric_limits<int64_t>::max() / elementBytes)
    return 0;
  return dimensions[rowAxis].first * elementBytes;
}

int64_t StageMemoryAccess::rowCount() const {
  if (!hasStaticLayout())
    return 0;
  const int64_t contiguousBytes = contiguousAxisBytes();
  const int64_t elementBytes = elementBits / 8;
  if (contiguousBytes <= 0 || elementBytes <= 0)
    return 0;
  int64_t elements = 1;
  for (int64_t extent : shape) {
    if (extent > 0 && elements > std::numeric_limits<int64_t>::max() / extent)
      return 0;
    elements *= extent;
  }
  const int64_t contiguousElements = contiguousBytes / elementBytes;
  return contiguousElements > 0 ? llvm::divideCeil(elements, contiguousElements)
                                : 0;
}

int64_t StageMemoryAccess::provenContiguousElements() const {
  if (shape.empty() || shape.size() != strides.size())
    return 1;
  llvm::SmallVector<std::pair<int64_t, int64_t>, 5> dimensions;
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    if (shape[axis] <= 1 || !strides[axis] || *strides[axis] <= 0)
      continue;
    dimensions.emplace_back(*strides[axis], shape[axis]);
  }
  llvm::sort(dimensions);
  int64_t elements = 1;
  int64_t expectedStride = 1;
  for (const auto &[stride, extent] : dimensions) {
    if (stride != expectedStride)
      break;
    if (elements > std::numeric_limits<int64_t>::max() / extent)
      return 1;
    elements *= extent;
    expectedStride = elements;
  }
  return std::max<int64_t>(1, elements);
}

int64_t StageMemoryAccess::descriptorCount(unsigned maxRank) const {
  if (!hasStaticLayout() || maxRank == 0)
    return 0;
  const int64_t rank = effectiveRank();
  if (rank <= static_cast<int64_t>(maxRank))
    return 1;
  int64_t count = 1;
  // Conditional geometry only: number of pieces if an uncollapsed maxRank-D
  // lowering is selected.
  llvm::SmallVector<std::pair<int64_t, int64_t>, 5> dimensions;
  for (size_t index = 0; index < shape.size(); ++index)
    if (shape[index] > 1 && strides[index])
      dimensions.emplace_back(*strides[index], shape[index]);
  llvm::sort(dimensions);
  for (size_t index = maxRank; index < dimensions.size(); ++index) {
    if (count > std::numeric_limits<int64_t>::max() / dimensions[index].second)
      return 0;
    count *= dimensions[index].second;
  }
  return count;
}

StageMemoryAccess::LayoutClass StageMemoryAccess::layoutClass() const {
  if (!hasStaticLayout() || contiguousAxisBytes() <= 0 || rowStrideBytes() <= 0)
    return LayoutClass::Unknown;
  const int64_t bytes = rowBytes();
  bool packed = true;
  llvm::SmallVector<std::pair<int64_t, int64_t>, 5> dimensions;
  for (size_t index = 0; index < shape.size(); ++index)
    if (shape[index] > 1 && strides[index])
      dimensions.emplace_back(*strides[index], shape[index]);
  llvm::sort(dimensions);
  int64_t expected = 1;
  for (auto [stride, extent] : dimensions) {
    if (stride != expected) {
      packed = false;
      break;
    }
    if (expected > std::numeric_limits<int64_t>::max() / extent)
      return LayoutClass::Unknown;
    expected *= extent;
  }
  const bool wide = bytes >= 32;
  if (packed)
    return wide ? LayoutClass::ContiguousWide : LayoutClass::ContiguousShort;
  return wide ? LayoutClass::StridedWide : LayoutClass::StridedShort;
}

bool StageMemoryAccess::hasUnitInnerStride() const {
  if (!hasStaticLayout())
    return false;
  for (size_t axis = 0; axis < shape.size(); ++axis)
    if (shape[axis] > 1 && *strides[axis] == 1)
      return true;
  return effectiveRank() == 0;
}

bool StageMemoryAccess::hasNonUnitInnerStride() const {
  return hasStaticLayout() && !hasUnitInnerStride();
}

bool StageMemoryAccess::isFlatContiguous() const {
  const LayoutClass layout = layoutClass();
  return layout == LayoutClass::ContiguousShort ||
         layout == LayoutClass::ContiguousWide;
}

bool StageMemoryAccess::isRuntimeRowContiguous() const {
  if (effectiveRank() < 2 || hasStaticLayout() || shape.empty() ||
      strides.size() != shape.size() || elementBits <= 0 ||
      elementBits % 8 != 0)
    return false;
  const int64_t elemBytes = elementBits / 8;
  bool foundUnitRow = false;
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    if (shape[axis] <= 0)
      return false;
    if (shape[axis] > 1 && strides[axis]) {
      if (*strides[axis] <= 0)
        return false;
      if (*strides[axis] == 1 && shape[axis] * elemBytes >= 32)
        foundUnitRow = true;
    }
  }
  return foundUnitRow;
}

bool StageMemoryAccess::isValid() const {
  if (elementBits <= 0 || !std::isfinite(count) || count < 0.0 ||
      !std::isfinite(activeElementRatio) || activeElementRatio < 0.0 ||
      activeElementRatio > 1.0 || shape.size() != strides.size())
    return false;
  // Broadcast/reversed/unknown strides are legal workloads even when this
  // calibration only covers positive, non-broadcast descriptors.
  return llvm::all_of(shape, [](int64_t extent) { return extent > 0; });
}

llvm::StringRef mlir::ascend::stringifyStageMemoryLayout(
    StageMemoryAccess::LayoutClass layout) {
  switch (layout) {
  case StageMemoryAccess::LayoutClass::Unknown:
    return "unknown";
  case StageMemoryAccess::LayoutClass::ContiguousShort:
    return "contiguous_short";
  case StageMemoryAccess::LayoutClass::ContiguousWide:
    return "contiguous_wide";
  case StageMemoryAccess::LayoutClass::StridedShort:
    return "strided_short";
  case StageMemoryAccess::LayoutClass::StridedWide:
    return "strided_wide";
  }
  llvm_unreachable("unknown memory layout class");
}

std::string StageMemoryAccess::layoutKey() const {
  std::string key;
  llvm::raw_string_ostream stream(key);
  stream << stringifyStageMemoryLayout(layoutClass())
         << ":r=" << effectiveRank() << ":row=" << rowBytes()
         << ":stride=" << rowStrideBytes() << ":rows=" << rowCount()
         << ":bits=" << elementBits << ":masked=" << masked << ":shape=";
  for (int64_t extent : shape)
    stream << extent << ',';
  stream << ":strides=";
  for (const auto &stride : strides) {
    if (stride)
      stream << *stride;
    else
      stream << '?';
    stream << ',';
  }
  stream.flush();
  return key;
}

llvm::json::Object StageResourceCycles::HostService::toJSON() const {
  llvm::json::Array ids;
  for (auto id : ordinals)
    ids.push_back(id);
  return llvm::json::Object{{"owner", owner},
                            {"load_ordinals", std::move(ids)},
                            {"service_ns", serviceNs}};
}

llvm::json::Object StageMemoryAccess::toJSON() const {
  llvm::json::Array consumers;
  for (const auto &path : dotConsumerPaths)
    consumers.push_back(path);
  llvm::json::Array shapeJSON;
  for (int64_t extent : shape)
    shapeJSON.push_back(extent);
  llvm::json::Array strideJSON;
  for (const auto &stride : strides)
    strideJSON.push_back(stride ? llvm::json::Value(*stride)
                                : llvm::json::Value(nullptr));
  llvm::json::Object result{
      {"shape", std::move(shapeJSON)},
      {"strides", std::move(strideJSON)},
      {"element_bits", elementBits},
      {"count_per_iteration", count},
      {"store", store},
      {"masked", masked},
      {"address_depends_on_loaded_index", addressDependsOnLoadedIndex},
      {"address_varies_across_loop", addressVariesAcrossLoop},
      {"address_depends_on_loop_carried_data", addressDependsOnLoopCarriedData},
      {"address_has_non_affine_tensor_computation",
       addressHasNonAffineTensorComputation},
      {"address_has_tensor_control_flow_selection",
       addressHasTensorControlFlowSelection},
      {"masked_store_has_matching_load_dependency",
       maskedStoreHasMatchingLoadDependency},
      {"active_element_ratio", activeElementRatio},
      {"from_dot_accumulator", fromDotAccumulator},
      {"dot_consumer_paths", std::move(consumers)},
      {"effective_rank", effectiveRank()},
      {"contiguous_axis_bytes", contiguousAxisBytes()},
      {"row_bytes", rowBytes()},
      {"row_stride_bytes", rowStrideBytes()},
      {"row_count", rowCount()},
      {"proven_contiguous_elements", provenContiguousElements()},
      {"unfolded_pieces_if_5d", descriptorCount(5)},
      {"unfolded_pieces_if_2d", descriptorCount(2)},
      {"layout_key", layoutKey()},
      {"layout_class", stringifyStageMemoryLayout(layoutClass())},
  };
  if (transposeSourceOrdinal >= 0)
    result["transpose_source_ordinal"] = transposeSourceOrdinal;
  return result;
}

std::string AtomicWorkload::profileKey() const { return kind + "." + dataType; }

bool AtomicWorkload::isFiniteAndNonNegative() const {
  const std::array<double, 3> values = {
      logicalElements, logicalOperationInstances, provenContiguousRunWidth};
  return !kind.empty() && !dataType.empty() && !memorySemantic.empty() &&
         !memoryScope.empty() &&
         std::all_of(values.begin(), values.end(), [](double value) {
           return std::isfinite(value) && value >= 0.0;
         });
}

llvm::json::Object AtomicWorkload::toJSON() const {
  llvm::json::Object result;
  result["kind"] = kind;
  result["data_type"] = dataType;
  result["memory_semantic"] = memorySemantic;
  result["memory_scope"] = memoryScope;
  result["logical_elements_per_iteration"] = logicalElements;
  result["logical_operation_instances_per_iteration"] =
      logicalOperationInstances;
  if (provenContiguousRunWidth > 0.0)
    result["proven_contiguous_run_width"] = provenContiguousRunWidth;
  else
    result["proven_contiguous_run_width"] = nullptr;
  result["result_used"] = resultUsed;
  result["address_depends_on_loaded_index"] = addressDependsOnLoadedIndex;
  result["contention"] = contentionUnknown ? "runtime_unknown" : "proven";
  return result;
}

bool TensorOperationWorkload::isFiniteAndNonNegative() const {
  const std::array<double, 2> values = {logicalElements, segmentCount};
  return !operation.empty() && elementBitWidth > 0 &&
         contiguousElementsPerSegment > 0 &&
         std::all_of(values.begin(), values.end(), [](double value) {
           return std::isfinite(value) && value >= 0.0;
         });
}

llvm::json::Object TensorOperationWorkload::toJSON() const {
  return llvm::json::Object{
      {"operation", operation},
      {"element_bit_width", elementBitWidth},
      {"logical_elements_per_iteration", logicalElements},
      {"segment_count_per_iteration", segmentCount},
      {"contiguous_elements_per_segment", contiguousElementsPerSegment},
      {"simd_lowering", "segmented_vector"}};
}

llvm::json::Object AddressAxisSummary::toJSON() const {
  llvm::json::Object result;
  result["extent"] = extent;
  result["offset_axis_info"] = offsetAxisInfo;
  result["regularity"] = regularity;
  result["provenance"] = provenance;
  result["known_stride_elements"] = knownStride
                                        ? llvm::json::Value(*knownStride)
                                        : llvm::json::Value(nullptr);
  result["has_unknown_component"] = hasUnknownComponent;
  result["alignment_bytes"] = alignmentBytes
                                  ? llvm::json::Value(*alignmentBytes)
                                  : llvm::json::Value(nullptr);
  result["reason"] = reason;
  return result;
}

llvm::json::Object AddressPatternSummary::toJSON() const {
  llvm::json::Object result;
  result["ttir_load_ordinal"] = ttirLoadOrdinal;
  result["stage_id"] = stageId;
  result["source_location"] = sourceLocation;
  result["memory_op"] = memoryOp;
  result["pattern_class"] = patternClass;
  result["depends_on_loaded_value"] = dependsOnLoadedValue;
  llvm::json::Array axisValues;
  for (const AddressAxisSummary &axis : axes)
    axisValues.push_back(axis.toJSON());
  result["axes"] = std::move(axisValues);
  return result;
}

void StageWorkload::recomputeIssueElements() {
  // Route-independent logical element count summary; mode-specific issue
  // instruction counts (including legacy fallback weights or absorbed
  // transposes) are computed later during stage cost mapping.
  double elements = scalarOperations + scalarLoadCount + scalarStoreCount;
  for (const auto &[size, count] : predicateCounts)
    elements += static_cast<double>(size) * count;
  for (const auto &entry : operationCounts)
    for (const auto &[size, count] : entry.second)
      elements += static_cast<double>(size) * count;
  elements +=
      32.0 * (loadWarpInstructions + storeWarpInstructions +
              sharedLocalLoadInstructions + sharedLocalStoreInstructions +
              privateStackLoadInstructions + privateStackStoreInstructions);
  for (const AtomicWorkload &atomic : atomicWorkloads)
    elements += atomic.logicalElements;
  issueElements = elements;
}

void StageWorkload::scale(double factor) {
  for (auto &reduction : reductionWorkloads)
    reduction.instances *= factor;
  for (auto field : workloadScalarFields)
    this->*field *= factor;
  for (auto &access : memoryAccesses)
    access.count *= factor;
  for (AtomicWorkload &atomic : atomicWorkloads) {
    atomic.logicalElements *= factor;
    atomic.logicalOperationInstances *= factor;
  }
  scaleCounts(indirectLoadCounts, factor);
  scaleCounts(segmentedIndirectLoadCounts, factor);
  scaleCounts(transposedSegmentedIndirectLoadCounts, factor);
  scaleCounts(indirectStoreCounts, factor);
  scaleCounts(segmentedIndirectStoreCounts, factor);
  scaleCounts(continuousLoadCounts, factor);
  scaleCounts(continuousStoreCounts, factor);
  scaleCounts(predicateCounts, factor);
  scaleCounts(prefixScanCounts, factor);
  scaleCounts(reductionGeometryCounts, factor);
  scaleCounts(reductionCombineClassCounts, factor);
  scaleCounts(scalarizedMultiResultReductionCounts, factor);
  scaleCounts(sortCounts, factor);
  scaleCounts(oneTripMaskedAccumulatorReductionExtents, factor);
  scaleCounts(dotFlopCounts, factor);
  scaleCounts(dotShapeCounts, factor);
  for (auto &[key, entry] : dotOperandPaths)
    entry.second *= factor;
  for (auto &entry : operationCounts)
    for (auto &[size, count] : entry.second)
      count *= factor;
  for (TensorOperationWorkload &tensor : tensorOperationWorkloads) {
    tensor.logicalElements *= factor;
    tensor.segmentCount *= factor;
  }
  for (TransposeWorkload &transpose : transposeWorkloads)
    transpose.count *= factor;
  recomputeIssueElements();
}

void StageWorkload::merge(StageWorkload from) {
  llvm::append_range(reductionWorkloads, std::move(from.reductionWorkloads));
  for (auto field : workloadScalarFields)
    this->*field += from.*field;
  memoryAccesses.insert(memoryAccesses.end(), from.memoryAccesses.begin(),
                        from.memoryAccesses.end());
  llvm::append_range(atomicWorkloads, std::move(from.atomicWorkloads));
  mergeCounts(indirectLoadCounts, from.indirectLoadCounts);
  mergeCounts(segmentedIndirectLoadCounts, from.segmentedIndirectLoadCounts);
  mergeCounts(transposedSegmentedIndirectLoadCounts,
              from.transposedSegmentedIndirectLoadCounts);
  mergeCounts(indirectStoreCounts, from.indirectStoreCounts);
  mergeCounts(segmentedIndirectStoreCounts, from.segmentedIndirectStoreCounts);
  mergeCounts(continuousLoadCounts, from.continuousLoadCounts);
  mergeCounts(continuousStoreCounts, from.continuousStoreCounts);
  mergeCounts(predicateCounts, from.predicateCounts);
  for (auto &[key, region] : from.prefixScanCombineWorkloads) {
    auto found = prefixScanCombineWorkloads.find(key);
    if (found == prefixScanCombineWorkloads.end()) {
      prefixScanCombineWorkloads.emplace(key, std::move(region));
      continue;
    }
    const double previous = prefixScanCounts.at(key);
    const double added = from.prefixScanCounts.at(key);
    const double total = previous + added;
    if (total > 0) {
      found->second.scale(previous / total);
      region.scale(added / total);
      found->second.merge(std::move(region));
    }
  }
  mergeCounts(prefixScanCounts, from.prefixScanCounts);
  mergeCounts(reductionGeometryCounts, from.reductionGeometryCounts);
  mergeCounts(reductionCombineClassCounts, from.reductionCombineClassCounts);
  mergeCounts(scalarizedMultiResultReductionCounts,
              from.scalarizedMultiResultReductionCounts);
  mergeCounts(sortCounts, from.sortCounts);
  mergeCounts(oneTripMaskedAccumulatorReductionExtents,
              from.oneTripMaskedAccumulatorReductionExtents);
  mergeCounts(dotFlopCounts, from.dotFlopCounts);
  mergeCounts(dotShapeCounts, from.dotShapeCounts);
  for (const auto &[key, entry] : from.dotOperandPaths) {
    dotOperandPaths[key].first = entry.first;
    dotOperandPaths[key].second += entry.second;
  }
  for (const auto &[name, counts] : from.operationCounts)
    for (const auto &[size, count] : counts)
      operationCounts[name][size] += count;
  for (TensorOperationWorkload &source : from.tensorOperationWorkloads) {
    auto destination = llvm::find_if(
        tensorOperationWorkloads, [&](const TensorOperationWorkload &item) {
          return item.operation == source.operation &&
                 item.elementBitWidth == source.elementBitWidth &&
                 item.contiguousElementsPerSegment ==
                     source.contiguousElementsPerSegment;
        });
    if (destination == tensorOperationWorkloads.end()) {
      tensorOperationWorkloads.push_back(std::move(source));
      continue;
    }
    destination->logicalElements += source.logicalElements;
    destination->segmentCount += source.segmentCount;
  }
  for (TransposeWorkload &source : from.transposeWorkloads) {
    auto destination =
        llvm::find_if(transposeWorkloads, [&](const TransposeWorkload &item) {
          return item.canMergeWith(source);
        });
    if (destination == transposeWorkloads.end()) {
      transposeWorkloads.push_back(std::move(source));
      continue;
    }
    destination->count += source.count;
  }
  recomputeIssueElements();
}

bool StageWorkload::isFiniteAndNonNegative() const {
  const double values[] = {complementaryLoadBytesCredit,
                           complementaryLoadWarpServiceCredit,
                           inactiveRowLoadWarpServiceCredit,
                           scalarOperations,
                           loadBytes,
                           storeBytes,
                           loadOperations,
                           storeOperations,
                           loadWarpInstructions,
                           storeWarpInstructions,
                           indirectLoadBytes,
                           indirectStoreBytes,
                           indirectLoadTransactions,
                           indirectStoreTransactions,
                           partialContinuousLoadRows,
                           partialContinuousStoreRows,
                           partialContinuousLoadBytes,
                           partialContinuousStoreBytes,
                           partialContinuousLoadWarpInstructions,
                           partialContinuousStoreWarpInstructions,
                           sharedLocalLoadInstructions,
                           sharedLocalStoreInstructions,
                           privateStackLoadInstructions,
                           privateStackStoreInstructions,
                           reductionOperations,
                           shuffleLaneSteps,
                           dotOperations,
                           dotFlops,
                           issueElements,
                           loopBackedges,
                           conditionalBranches,
                           divergentBranches,
                           synchronizations,
                           scalarLoadCount,
                           scalarStoreCount};
  if (!std::all_of(
          std::begin(values), std::end(values),
          [](double value) { return std::isfinite(value) && value >= 0.0; }) ||
      complementaryLoadBytesCredit > loadBytes + 1.0e-8 ||
      complementaryLoadWarpServiceCredit + inactiveRowLoadWarpServiceCredit >
          loadWarpInstructions + 1.0e-8 ||
      indirectLoadBytes > loadBytes || indirectStoreBytes > storeBytes ||
      indirectLoadTransactions > loadWarpInstructions ||
      indirectStoreTransactions > storeWarpInstructions ||
      partialContinuousLoadBytes > loadBytes - indirectLoadBytes ||
      partialContinuousStoreBytes > storeBytes - indirectStoreBytes ||
      partialContinuousLoadWarpInstructions >
          loadWarpInstructions - indirectLoadTransactions ||
      partialContinuousStoreWarpInstructions >
          storeWarpInstructions - indirectStoreTransactions)
    return false;
  auto validCounts = [](const auto &counts) {
    return llvm::all_of(counts, [](const auto &shapeCount) {
      return shapeCount.first > 0 && std::isfinite(shapeCount.second) &&
             shapeCount.second >= 0.0;
    });
  };
  auto validNamedCounts = [](const auto &counts) {
    return llvm::all_of(counts, [](const auto &namedCount) {
      return !namedCount.first.empty() && std::isfinite(namedCount.second) &&
             namedCount.second >= 0.0;
    });
  };
  auto validMemoryCounts = [](const auto &counts) {
    return llvm::all_of(counts, [](const auto &shapeCount) {
      return shapeCount.first.first > 0 && shapeCount.first.second > 0 &&
             std::isfinite(shapeCount.second) && shapeCount.second >= 0.0;
    });
  };
  auto validSegmentedIndirect = [](const auto &counts) {
    return llvm::all_of(counts, [](const auto &shapeCount) {
      return std::get<0>(shapeCount.first) > 0 &&
             std::get<1>(shapeCount.first) > 0 &&
             std::get<2>(shapeCount.first) > 1 &&
             std::get<2>(shapeCount.first) <= std::get<1>(shapeCount.first) &&
             std::isfinite(shapeCount.second) && shapeCount.second >= 0.0;
    });
  };
  const bool validPrefixScans =
      llvm::all_of(prefixScanCounts, [](const auto &shapeCount) {
        return std::get<0>(shapeCount.first) > 1 &&
               std::get<1>(shapeCount.first) > 0 &&
               std::get<2>(shapeCount.first) > 0 &&
               std::get<3>(shapeCount.first) > 0 &&
               !std::get<5>(shapeCount.first).empty() &&
               std::isfinite(shapeCount.second) && shapeCount.second >= 0.0;
      });
  const bool validAccesses = llvm::all_of(
      memoryAccesses, [](const auto &access) { return access.isValid(); });
  const bool validDotPaths =
      llvm::all_of(dotOperandPaths, [](const auto &entry) {
        return !entry.first.empty() && entry.second.first > 0 &&
               std::isfinite(entry.second.second) && entry.second.second >= 0.0;
      });
  const bool validDotShapes =
      llvm::all_of(dotShapeCounts, [](const auto &entry) {
        const auto &shape = entry.first;
        return std::get<0>(shape) > 0 && std::get<1>(shape) > 0 &&
               std::get<2>(shape) > 0 && std::get<3>(shape) > 0 &&
               !std::get<4>(shape).empty() && !std::get<5>(shape).empty() &&
               !std::get<6>(shape).empty() && !std::get<7>(shape).empty() &&
               std::isfinite(entry.second) && entry.second >= 0.0;
      });
  const bool validTensorOperations = llvm::all_of(
      tensorOperationWorkloads, [](const TensorOperationWorkload &tensor) {
        return tensor.isFiniteAndNonNegative();
      });
  const bool validAtomicWorkloads =
      llvm::all_of(atomicWorkloads, [](const AtomicWorkload &atomic) {
        return atomic.isFiniteAndNonNegative();
      });
  const bool validTransposeWorkloads =
      llvm::all_of(transposeWorkloads, [](const TransposeWorkload &transpose) {
        return transpose.isValid();
      });
  return validAccesses && validDotPaths && validDotShapes &&
         validTensorOperations && validAtomicWorkloads &&
         validTransposeWorkloads && validCounts(predicateCounts) &&
         validCounts(dotFlopCounts) && validPrefixScans &&
         validMemoryCounts(indirectLoadCounts) &&
         validSegmentedIndirect(segmentedIndirectLoadCounts) &&
         validSegmentedIndirect(transposedSegmentedIndirectLoadCounts) &&
         validMemoryCounts(indirectStoreCounts) &&
         validSegmentedIndirect(segmentedIndirectStoreCounts) &&
         validNamedCounts(reductionCombineClassCounts) &&
         llvm::all_of(reductionGeometryCounts,
                      [](const auto &shapeCount) {
                        return std::get<0>(shapeCount.first) > 0 &&
                               std::get<1>(shapeCount.first) > 1 &&
                               std::get<2>(shapeCount.first) > 0 &&
                               std::isfinite(shapeCount.second) &&
                               shapeCount.second >= 0.0;
                      }) &&
         llvm::all_of(scalarizedMultiResultReductionCounts,
                      [](const auto &shapeCount) {
                        return std::get<0>(shapeCount.first) > 0 &&
                               std::get<1>(shapeCount.first) > 1 &&
                               std::get<2>(shapeCount.first) > 1 &&
                               std::get<3>(shapeCount.first) > 0 &&
                               std::isfinite(shapeCount.second) &&
                               shapeCount.second >= 0.0;
                      }) &&
         llvm::all_of(sortCounts,
                      [](const auto &shapeCount) {
                        return std::get<0>(shapeCount.first) > 0 &&
                               std::get<1>(shapeCount.first) > 1 &&
                               std::get<2>(shapeCount.first) > 0 &&
                               std::isfinite(shapeCount.second) &&
                               shapeCount.second >= 0.0;
                      }) &&
         llvm::all_of(oneTripMaskedAccumulatorReductionExtents,
                      [](const auto &shapeCount) {
                        return shapeCount.first.first > 1 &&
                               shapeCount.first.second > 0 &&
                               shapeCount.first.second <=
                                   shapeCount.first.first &&
                               std::isfinite(shapeCount.second) &&
                               shapeCount.second >= 0.0;
                      }) &&
         validMemoryCounts(continuousLoadCounts) &&
         validMemoryCounts(continuousStoreCounts) &&
         llvm::all_of(prefixScanCombineWorkloads,
                      [&](const auto &entry) {
                        return prefixScanCounts.count(entry.first) &&
                               entry.second.isFiniteAndNonNegative();
                      }) &&
         llvm::all_of(operationCounts, [&](const auto &entry) {
           return validCounts(entry.second);
         });
}

template <typename Range>
static llvm::json::Array objectsToJSON(const Range &values) {
  llvm::json::Array result;
  for (const auto &value : values)
    result.push_back(value.toJSON());
  return result;
}

static llvm::json::Array
memoryShapesToJSON(const std::map<std::pair<int64_t, int64_t>, double> &counts,
                   llvm::StringRef serviceKey) {
  llvm::json::Array result;
  for (const auto &[shape, count] : counts)
    result.push_back(llvm::json::Object{
        {"bytes_per_operation", shape.first},
        {"elements_per_operation", shape.second},
        {serviceKey, serviceKey == "segments_per_operation"
                         ? shape.second
                         : llvm::divideCeil(shape.second, int64_t(32))},
        {"operations_per_iteration", count}});
  return result;
}

static llvm::json::Array segmentedMemoryShapesToJSON(
    const std::map<std::tuple<int64_t, int64_t, int64_t>, double> &counts) {
  llvm::json::Array result;
  for (const auto &[shape, count] : counts)
    result.push_back(llvm::json::Object{
        {"bytes_per_operation", std::get<0>(shape)},
        {"elements_per_operation", std::get<1>(shape)},
        {"contiguous_elements_per_segment", std::get<2>(shape)},
        {"segments_per_operation",
         llvm::divideCeil(std::get<1>(shape), std::get<2>(shape))},
        {"operations_per_iteration", count}});
  return result;
}

static llvm::json::Array reductionShapesToJSON(
    const std::map<std::tuple<int64_t, int64_t, int64_t>, double> &counts) {
  llvm::json::Array result;
  for (const auto &[shape, count] : counts)
    result.push_back(
        llvm::json::Object{{"independent_rows", std::get<0>(shape)},
                           {"axis_extent", std::get<1>(shape)},
                           {"element_bit_width", std::get<2>(shape)},
                           {"count_per_iteration", count}});
  return result;
}

llvm::json::Object StageWorkload::toJSON() const {
  llvm::json::Object result;
  llvm::json::Array addressValues;
  for (const AddressPatternSummary &pattern : addressPatterns)
    addressValues.push_back(pattern.toJSON());
  result["address_patterns"] = std::move(addressValues);
  llvm::json::Object operations;
  llvm::json::Object instances;
  for (const auto &[name, counts] : operationCounts) {
    double elements = 0.0;
    llvm::json::Array shapes;
    for (const auto &[size, count] : counts) {
      elements += static_cast<double>(size) * count;
      shapes.push_back(llvm::json::Object{{"elements_per_operation", size},
                                          {"count_per_iteration", count}});
    }
    operations[name] = elements;
    instances[name] = std::move(shapes);
  }
  result["operation_elements_per_iteration"] = std::move(operations);
  result["operation_instances_per_iteration"] = std::move(instances);
  result["tensor_operation_workloads"] =
      objectsToJSON(tensorOperationWorkloads);
  result["transpose_workloads"] = objectsToJSON(transposeWorkloads);
  result["scalar_operations_per_iteration"] = scalarOperations;
  result["load_bytes_per_iteration"] = loadBytes;
  result["complementary_load_bytes_credit_per_iteration"] =
      complementaryLoadBytesCredit;
  result["complementary_load_warp_service_credit_per_iteration"] =
      complementaryLoadWarpServiceCredit;
  result["inactive_row_load_warp_service_credit_per_iteration"] =
      inactiveRowLoadWarpServiceCredit;
  result["store_bytes_per_iteration"] = storeBytes;
  result["load_operations_per_iteration"] = loadOperations;
  result["store_operations_per_iteration"] = storeOperations;
  result["load_warp_instructions_per_iteration"] = loadWarpInstructions;
  result["store_warp_instructions_per_iteration"] = storeWarpInstructions;
  result["direct_load_bytes_per_iteration"] = loadBytes - indirectLoadBytes;
  result["direct_store_bytes_per_iteration"] = storeBytes - indirectStoreBytes;
  result["direct_load_warp_instructions_per_iteration"] =
      loadWarpInstructions - indirectLoadTransactions;
  result["direct_store_warp_instructions_per_iteration"] =
      storeWarpInstructions - indirectStoreTransactions;
  result["indirect_load_bytes_per_iteration"] = indirectLoadBytes;
  result["indirect_store_bytes_per_iteration"] = indirectStoreBytes;
  result["has_proven_indirect_store_reuse"] = hasProvenIndirectStoreReuse;
  result["indirect_load_transactions_per_iteration"] = indirectLoadTransactions;
  result["indirect_store_transactions_per_iteration"] =
      indirectStoreTransactions;
  result["partial_continuous_load_rows_per_iteration"] =
      partialContinuousLoadRows;
  result["partial_continuous_store_rows_per_iteration"] =
      partialContinuousStoreRows;
  result["partial_continuous_load_bytes_per_iteration"] =
      partialContinuousLoadBytes;
  result["partial_continuous_store_bytes_per_iteration"] =
      partialContinuousStoreBytes;
  result["partial_continuous_load_warp_instructions_per_iteration"] =
      partialContinuousLoadWarpInstructions;
  result["partial_continuous_store_warp_instructions_per_iteration"] =
      partialContinuousStoreWarpInstructions;
  result["shared_local_load_instructions_per_iteration"] =
      sharedLocalLoadInstructions;
  result["shared_local_store_instructions_per_iteration"] =
      sharedLocalStoreInstructions;
  result["private_stack_load_instructions_per_iteration"] =
      privateStackLoadInstructions;
  result["private_stack_store_instructions_per_iteration"] =
      privateStackStoreInstructions;
  result["memory_accesses_per_iteration"] = objectsToJSON(memoryAccesses);
  result["atomic_workloads"] = objectsToJSON(atomicWorkloads);
  result["continuous_load_shapes"] = memoryShapesToJSON(
      continuousLoadCounts, "warp_instructions_per_operation");
  result["continuous_store_shapes"] = memoryShapesToJSON(
      continuousStoreCounts, "warp_instructions_per_operation");
  result["indirect_load_shapes"] =
      memoryShapesToJSON(indirectLoadCounts, "warp_instructions_per_operation");
  result["segmented_indirect_load_shapes"] =
      segmentedMemoryShapesToJSON(segmentedIndirectLoadCounts);
  result["transposed_segmented_indirect_load_shapes"] =
      segmentedMemoryShapesToJSON(transposedSegmentedIndirectLoadCounts);
  result["indirect_store_shapes"] =
      memoryShapesToJSON(indirectStoreCounts, "segments_per_operation");
  result["segmented_indirect_store_shapes"] =
      segmentedMemoryShapesToJSON(segmentedIndirectStoreCounts);
  double predicateElements = 0.0;
  llvm::json::Array predicates;
  for (const auto &[size, count] : predicateCounts) {
    predicateElements += static_cast<double>(size) * count;
    predicates.push_back(llvm::json::Object{{"elements_per_operation", size},
                                            {"count_per_iteration", count}});
  }
  result["predicate_elements_per_iteration"] = predicateElements;
  result["predicate_instances_per_iteration"] = std::move(predicates);
  llvm::json::Array prefixScans;
  for (const auto &[shape, count] : prefixScanCounts)
    prefixScans.push_back(
        llvm::json::Object{{"axis_extent", std::get<0>(shape)},
                           {"independent_sequence_count", std::get<1>(shape)},
                           {"axis_stride_elements", std::get<2>(shape)},
                           {"result_count", std::get<3>(shape)},
                           {"reverse", std::get<4>(shape)},
                           {"combine_class", std::get<5>(shape)},
                           {"data_type", std::get<6>(shape)},
                           {"rank", std::get<7>(shape)},
                           {"axis", std::get<8>(shape)},
                           {"element_bit_width", std::get<9>(shape)},
                           {"combine_operation", std::get<11>(shape)},
                           {"simple_binary_combine", std::get<12>(shape)},
                           {"shape", llvm::json::Array(std::get<10>(shape))},
                           {"count_per_iteration", count}});
  result["prefix_scan_instances_per_iteration"] = std::move(prefixScans);
  llvm::json::Array scanRegions;
  for (const auto &[key, region] : prefixScanCombineWorkloads)
    scanRegions.push_back(
        llvm::json::Object{{"extent", std::get<0>(key)},
                           {"independent_sequences", std::get<1>(key)},
                           {"combine_operation", std::get<11>(key)},
                           {"workload_per_occurrence", region.toJSON()}});
  result["prefix_scan_combine_workloads"] = std::move(scanRegions);
  result["reduction_operations_per_iteration"] = reductionOperations;
  result["shuffle_lane_steps_per_iteration"] = shuffleLaneSteps;
  result["reduction_instances_per_iteration"] =
      reductionShapesToJSON(reductionGeometryCounts);
  llvm::json::Array reductionCombines;
  for (const auto &[combineClass, count] : reductionCombineClassCounts)
    reductionCombines.push_back(llvm::json::Object{
        {"combine_class", combineClass}, {"count_per_iteration", count}});
  result["reduction_combine_classes_per_iteration"] =
      std::move(reductionCombines);
  llvm::json::Array scalarizedReductions;
  for (const auto &[shape, count] : scalarizedMultiResultReductionCounts)
    scalarizedReductions.push_back(
        llvm::json::Object{{"independent_rows", std::get<0>(shape)},
                           {"axis_extent", std::get<1>(shape)},
                           {"result_count", std::get<2>(shape)},
                           {"element_bit_width", std::get<3>(shape)},
                           {"count_per_iteration", count}});
  result["scalarized_multi_result_reductions_per_iteration"] =
      std::move(scalarizedReductions);
  result["sort_instances_per_iteration"] = reductionShapesToJSON(sortCounts);
  llvm::json::Array maskedAccumulatorReductions;
  for (const auto &[shape, count] : oneTripMaskedAccumulatorReductionExtents)
    maskedAccumulatorReductions.push_back(
        llvm::json::Object{{"physical_axis_extent", shape.first},
                           {"active_axis_extent", shape.second},
                           {"count_per_iteration", count}});
  result["one_trip_masked_accumulator_reductions_per_iteration"] =
      std::move(maskedAccumulatorReductions);
  result["dot_operations_per_iteration"] = dotOperations;
  llvm::json::Array dotInstances;
  for (const auto &[flops, count] : dotFlopCounts)
    dotInstances.push_back(llvm::json::Object{{"flops_per_matrix", flops},
                                              {"matrix_instances", count}});
  result["dot_instances_per_iteration"] = std::move(dotInstances);
  llvm::json::Array dotWorkloads;
  for (const auto &[shape, count] : dotShapeCounts)
    dotWorkloads.push_back(llvm::json::Object{
        {"m", std::get<0>(shape)},
        {"n", std::get<1>(shape)},
        {"k", std::get<2>(shape)},
        {"batch", std::get<3>(shape)},
        {"lhs_type", std::get<4>(shape)},
        {"rhs_type", std::get<5>(shape)},
        {"accumulator_type", std::get<6>(shape)},
        {"input_precision", std::get<7>(shape)},
        {"logical_operation_instances_per_iteration", count},
        {"matrix_instances_per_iteration", count * std::get<3>(shape)},
    });
  result["dot_workloads"] = std::move(dotWorkloads);
  llvm::json::Array dotPaths;
  for (const auto &[key, entry] : dotOperandPaths)
    dotPaths.push_back(
        llvm::json::Object{{"path", key},
                           {"flops_per_matrix", entry.first},
                           {"count_per_iteration", entry.second}});
  result["dot_operand_paths"] = std::move(dotPaths);
  result["dot_flops_per_iteration"] = dotFlops;
  result["issue_elements_per_iteration"] = issueElements;
  result["loop_backedges_per_iteration"] = loopBackedges;
  result["conditional_branches_per_iteration"] = conditionalBranches;
  result["divergent_branches_per_iteration"] = divergentBranches;
  result["synchronizations_per_iteration"] = synchronizations;
  result["scalar_load_count_per_iteration"] = scalarLoadCount;
  result["scalar_store_count_per_iteration"] = scalarStoreCount;
  result["pays_kernel_setup"] = paysKernelSetup;
  return result;
}

llvm::json::Object StageModelFeatures::toJSON() const {
  llvm::json::Object result;
  result["has_loop"] = hasLoop;
  result["has_loop_carried_data_dependency"] = hasLoopCarriedDataDependency;
  result["has_pointer_induction"] = hasPointerInduction;
  result["has_contiguous_memory"] = hasContiguousMemory;
  result["has_indirect_memory"] = hasIndirectMemory;
  result["has_partial_continuous_memory"] = hasPartialContinuousMemory;
  result["has_atomic_memory"] = hasAtomicMemory;
  result["has_reduction"] = hasReduction;
  result["has_prefix_scan"] = hasPrefixScan;
  result["has_dot"] = hasDot;
  result["has_conversion_pack"] = hasConversionPack;
  result["inside_auto_blockify_v1_loop"] = insideAutoBlockifyV1Loop;
  result["is_grid_stride_loop_shell"] = isGridStrideLoopShell;
  result["inside_grid_stride_loop_body"] = insideGridStrideLoopBody;
  result["conditional_branch_count"] = conditionalBranchCount;
  result["divergent_branch_count"] = divergentBranchCount;
  result["loop_backedge_count"] = loopBackedgeCount;
  result["upper_bound_loop_count"] = upperBoundLoopCount;
  result["unknown_trip_count_loop_count"] = unknownTripCountLoopCount;
  result["synchronization_count"] = synchronizationCount;
  result["parallel_recurrence_group_count"] = parallelRecurrenceGroupCount;
  result["active_lane_ratio"] = activeLaneRatio;
  result["simd_roofline_permitted"] = permitsSimdRoofline();
  return result;
}

std::array<std::pair<llvm::StringRef, double>, 62>
StageResourceCycles::keyedValues() const {
  return {
      {{"setup", setup},
       {"scalar_per_iteration", scalar},
       {"load_per_iteration", load},
       {"store_per_iteration", store},
       {"generic_gm_load_warp_instructions_per_iteration",
        genericGmLoadWarpInstructions},
       {"uniform_scalar_load_per_iteration", uniformScalarLoad},
       {"uniform_scalar_store_per_iteration", uniformScalarStore},
       {"shared_local_load_per_iteration", sharedLocalLoad},
       {"shared_local_store_per_iteration", sharedLocalStore},
       {"private_stack_load_per_iteration", privateStackLoad},
       {"private_stack_store_per_iteration", privateStackStore},
       {"private_stack_combined_floor_per_iteration",
        privateStackCombinedFloor},
       {"computed_address_scalarized_load_per_iteration",
        computedAddressScalarizedLoad},
       {"control_flow_address_scalarized_load_per_iteration",
        controlFlowAddressScalarizedLoad},
       {"masked_load_store_read_modify_write_per_iteration",
        maskedLoadStoreReadModifyWrite},
       {"shared_layout_per_iteration", sharedLayout},
       {"atomic_per_iteration", atomic},
       {"single_physical_program_atomic_per_iteration",
        singlePhysicalProgramAtomic},
       {"compute_per_iteration", compute},
       {"t_transpose_per_iteration", transpose},
       {"operation_completion_per_iteration", operationCompletion},
       {"predicate_per_iteration", predicate},
       {"reduction_per_iteration", reduction},
       {"fitted_reduction_latency_per_iteration", fittedReductionLatency},
       {"scalarized_multi_result_reduction_per_iteration",
        scalarizedMultiResultReduction},
       {"sort_per_iteration", sort},
       {"masked_accumulator_reduction_completion_setup_system_cycles",
        maskedAccumulatorReductionCompletionSetup},
       {"rowwise_reduction_group_body_per_iteration",
        rowwiseReductionGroupBody},
       {"multi_result_reduction_group_body_per_iteration",
        multiResultReductionGroupBody},
       {"shuffle_per_iteration", shuffle},
       {"rowwise_shuffle_service_per_iteration", rowwiseShuffleService},
       {"rowwise_shuffle_dependency_per_iteration", rowwiseShuffleDependency},
       {"scan_shuffle_per_iteration", scanShuffle},
       {"dot_per_iteration", dot},
       {"dot_operand_group_included_in_dot", dotOperandGroup},
       {"dot_input_loads_owned_by_composite", dotInputLoadsCovered},
       {"loop_control_per_iteration", loopControl},
       {"branch_control_per_iteration", branchControl},
       {"divergence_per_iteration", divergence},
       {"synchronization_per_iteration", synchronization},
       {"spill_per_iteration", spill},
       {"issue_per_iteration", issue},
       {"irregular_masked_tile_floor_per_iteration", irregularMaskedTileFloor},
       {"irregular_physical_materialization_per_iteration",
        irregularPhysicalMaterialization},
       {"irregular_full_physical_materialization_per_iteration",
        irregularFullPhysicalMaterialization},
       {"irregular_tail_materialization_per_iteration",
        irregularTailMaterialization},
       {"prefix_scan_issue_per_iteration", prefixScanIssue},
       {"prefix_scan_critical_path_per_iteration", prefixScanCriticalPath},
       {"scan_completion_per_iteration", scanCompletionCycles},
       {"grid_stride_prefix_scan_body_per_iteration", gridStridePrefixScanBody},
       {"recurrence_group_critical_path_per_iteration",
        recurrenceGroupCriticalPath},
       {"recurrence_group_startup_system_cycles", recurrenceGroupStartup},
       {"continuous_load_group_per_iteration", continuousLoadGroup},
       {"continuous_store_group_per_iteration", continuousStoreGroup},
       {"indirect_load_group_per_iteration", indirectLoadGroup},
       {"grid_stride_indirect_load_per_program_per_iteration",
        gridStrideIndirectLoadPerProgram},
       {"indirect_load_group_startup_system_cycles", indirectLoadGroupStartup},
       {"grid_stride_startup_system_cycles", gridStrideStartup},
       {"store_layout_service_per_iteration", storeLayoutService},
       {"contiguous_memory_total_cycles", contiguousMemoryTotal},
       {"strided_memory_total_cycles", stridedMemoryTotal},
       {"critical_path_per_iteration", criticalPath}}};
}

bool StageResourceCycles::isFiniteAndNonNegative() const {
  return gridStrideIndirectLoadPerProgram <= indirectLoadGroup &&
         llvm::all_of(keyedValues(), [](const auto &entry) {
           return std::isfinite(entry.second) && entry.second >= 0.0;
         });
}

llvm::json::Object StageResourceCycles::toJSON() const {
  llvm::json::Object result;
  if (!transposeHosts.empty())
    result["transpose_hosts"] = objectsToJSON(transposeHosts);
  for (const auto &[key, value] : keyedValues())
    result[key] = value;
  llvm::json::Object scanFormulas;
  for (const auto &[id, count] : scanFormulaCounts)
    scanFormulas[id] = count;
  result["scan_formula_instances_per_iteration"] = std::move(scanFormulas);
  result["rowwise_additional_load_setups_owned_once"] =
      rowwiseAdditionalLoadSetupsOwnedOnce;
  result["dot_component_private_stack_floor_applied"] =
      dotComponentPrivateStackFloorApplied;
  result["dot_physical_resource_formula_applied"] =
      dotPhysicalResourceFormulaApplied;
  result["has_single_physical_program_atomic_rate"] =
      hasSinglePhysicalProgramAtomicRate;
  result["grid_stride_factor_specific_resource_body"] =
      gridStrideFactorSpecificResourceBody;
  result["indirect_memory_analytical_fallback"] =
      indirectMemoryAnalyticalFallback;
  return result;
}

llvm::json::Object StageResourceCycles::toCompactJSON() const {
  llvm::json::Object result;
  if (!transposeHosts.empty())
    result["transpose_hosts"] = objectsToJSON(transposeHosts);
  if (!scanFormulaCounts.empty()) {
    llvm::json::Object scanFormulas;
    for (const auto &[id, count] : scanFormulaCounts)
      scanFormulas[id] = count;
    result["scan_formula_instances_per_iteration"] = std::move(scanFormulas);
  }
  for (const auto &[key, value] : keyedValues())
    if (value > 0.0)
      result[key] = value;
  const std::array<std::pair<llvm::StringRef, bool>, 5> flags = {{
      {"rowwise_additional_load_setups_owned_once",
       rowwiseAdditionalLoadSetupsOwnedOnce},
      {"dot_component_private_stack_floor_applied",
       dotComponentPrivateStackFloorApplied},
      {"has_single_physical_program_atomic_rate",
       hasSinglePhysicalProgramAtomicRate},
      {"grid_stride_factor_specific_resource_body",
       gridStrideFactorSpecificResourceBody},
      {"indirect_memory_analytical_fallback", indirectMemoryAnalyticalFallback},
  }};
  for (const auto &[key, value] : flags)
    if (value)
      result[key] = true;
  return result;
}

bool StageImplementationCost::isValid() const {
  return implementation.isValid() && std::isfinite(totalCycles) &&
         totalCycles >= 0.0 && std::isfinite(cvPartitionIdealTotalCycles) &&
         cvPartitionIdealTotalCycles >= 0.0 &&
         std::isfinite(cvPartitionPayloadEfficiency) &&
         cvPartitionPayloadEfficiency >= 0.0 &&
         cvPartitionPayloadEfficiency <= 1.0 &&
         std::isfinite(cvPartitionInefficiencyCorrectionCycles) &&
         cvPartitionInefficiencyCorrectionCycles >= 0.0 &&
         resources.isFiniteAndNonNegative() &&
         llvm::all_of(predicatedTailBodyCycles,
                      [](double cycles) {
                        return std::isfinite(cycles) && cycles >= 0.0;
                      }) &&
         (!perAivWorkload || perAivWorkload->isFiniteAndNonNegative());
}

llvm::json::Object StageImplementationCost::toJSON() const {
  llvm::json::Object result{
      {"implementation", implementation.toJSON()},
      {"indirect_load_pricing", indirectLoadPricing},
      {"indirect_store_pricing", indirectStorePricing},
      {"total_system_cycles", totalCycles},
      {"local_scope_completion_inclusive", localScopeCompletionInclusive},
      {"formula_evidence", formulaEvidence},
      {"calibrated_tail_reduction", calibratedTailReduction},
      {"calibrated_first_reduction", calibratedFirstReduction},
      {"calibrated_middle_reduction", calibratedMiddleReduction},
      {"reduction_fallback_instances", reductionFallbackInstances},
      {"fitted_reduction_instances",
       [&] {
         llvm::json::Object entries;
         for (const auto &[name, count] : fittedReductionInstances)
           entries[name] = count;
         return entries;
       }()},
      {"resource_system_cycles", resources.toJSON()}};
  if (perAivWorkload)
    result["per_aiv_workload_before_superblock"] = perAivWorkload->toJSON();
  if (implementation.aivSubblocks > 1) {
    result["cv_partition_ideal_total_system_cycles"] =
        cvPartitionIdealTotalCycles;
    result["cv_partition_payload_efficiency"] = cvPartitionPayloadEfficiency;
    result["cv_partition_inefficiency_correction_system_cycles"] =
        cvPartitionInefficiencyCorrectionCycles;
  }
  return result;
}

llvm::json::Object StageImplementationCost::toCompactJSON() const {
  llvm::json::Object result{
      {"implementation", implementation.toJSON()},
      {"indirect_load_pricing", indirectLoadPricing},
      {"indirect_store_pricing", indirectStorePricing},
      {"total_system_cycles", totalCycles},
      {"formula_evidence", formulaEvidence},
      {"resource_system_cycles", resources.toCompactJSON()}};
  if (localScopeCompletionInclusive)
    result["local_scope_completion_inclusive"] = true;
  if (implementation.aivSubblocks > 1) {
    result["cv_partition_ideal_total_system_cycles"] =
        cvPartitionIdealTotalCycles;
    result["cv_partition_payload_efficiency"] = cvPartitionPayloadEfficiency;
    result["cv_partition_inefficiency_correction_system_cycles"] =
        cvPartitionInefficiencyCorrectionCycles;
  }
  return result;
}

llvm::json::Object SimtDotPressureSite::toJSON() const {
  return llvm::json::Object{
      {"m", m},
      {"n", n},
      {"k", k},
      {"element_bits", elementBits},
      {"operand_32bit_units_per_thread", operandUnitsPerThread},
      {"retained_tensor_32bit_units_per_thread", retainedTensorUnitsPerThread},
      {"retained_scalar_32bit_units_per_thread", retainedScalarUnitsPerThread}};
}

llvm::json::Object SimtDotDependencySite::toJSON() const {
  llvm::json::Array predecessors;
  for (int64_t predecessor : predecessorOrdinals)
    predecessors.push_back(predecessor);
  return llvm::json::Object{
      {"ordinal", ordinal},
      {"operation_ordinal", operationOrdinal},
      {"predecessor_ordinals", std::move(predecessors)},
      {"depth", depth},
      {"successor_count", successorCount},
      {"non_dot_pure_consumer_count", nonDotPureConsumerCount},
      {"side_effect_frontier_count", sideEffectFrontierCount},
      {"max_non_dot_pure_use_span", maxNonDotPureUseSpan},
      {"max_side_effect_use_span", maxSideEffectUseSpan}};
}

llvm::json::Object SimtRegisterPressure::toJSON() const {
  llvm::StringRef chargeRegion = "none";
  switch (dotComponentPrivateStackChargeRegion) {
  case SimtPrivateStackChargeRegion::None:
    break;
  case SimtPrivateStackChargeRegion::WholeFunction:
    chargeRegion = "whole_function";
    break;
  case SimtPrivateStackChargeRegion::BeforeRecurrence:
    chargeRegion = "before_recurrence";
    break;
  case SimtPrivateStackChargeRegion::DotRegion:
    chargeRegion = "dot_region";
    break;
  case SimtPrivateStackChargeRegion::AfterDot:
    chargeRegion = "after_dot";
    break;
  }
  llvm::json::Array dots;
  for (const auto &site : dotSites)
    dots.push_back(site.toJSON());
  llvm::json::Array dotDependencies;
  for (const auto &site : dotDependencySites)
    dotDependencies.push_back(site.toJSON());
  return llvm::json::Object{
      {"scope", "whole_simt_vf"},
      {"status", "uncalibrated_ttir_pressure_proxy"},
      {"base_warp_count", baseWarpCount},
      {"peak_live_32bit_units_per_thread", peakLiveUnitsPerThread},
      {"peak_tensor_32bit_units_per_thread", peakTensorUnitsPerThread},
      {"peak_scalar_32bit_units_per_thread", peakScalarUnitsPerThread},
      {"peak_cross_stage_32bit_units_per_thread", peakCrossStageUnitsPerThread},
      {"peak_loop_carried_32bit_units_per_thread",
       peakLoopCarriedUnitsPerThread},
      {"peak_rematerializable_32bit_units_per_thread",
       peakRematerializableUnitsPerThread},
      {"peak_live_predicate_units_per_thread", peakLivePredicateUnitsPerThread},
      {"predicate_definition_units_per_thread",
       predicateDefinitionUnitsPerThread},
      {"predicate_use_units_per_thread", predicateUseUnitsPerThread},
      {"max_predicate_fanout", maxPredicateFanout},
      {"ttir_integer_equality_predicate_definition_units_per_thread",
       ttirIntegerEqualityPredicateDefinitionUnitsPerThread},
      {"ttir_integer_ordered_predicate_definition_units_per_thread",
       ttirIntegerOrderedPredicateDefinitionUnitsPerThread},
      {"ttir_predicate_shape_definition_units_per_thread",
       ttirPredicateShapeDefinitionUnitsPerThread},
      {"ttir_other_predicate_definition_units_per_thread",
       ttirOtherPredicateDefinitionUnitsPerThread},
      {"ttir_predicate_dag_edge_units_per_thread",
       ttirPredicateDagEdgeUnitsPerThread},
      {"ttir_max_predicate_dag_depth", ttirMaxPredicateDagDepth},
      {"ttir_select_predicate_use_units_per_thread",
       ttirSelectPredicateUseUnitsPerThread},
      {"ttir_boolean_predicate_use_units_per_thread",
       ttirBooleanPredicateUseUnitsPerThread},
      {"loop_invariant_predicate_units_per_thread",
       loopInvariantPredicateUnitsPerThread},
      {"loop_invariant_predicate_use_units_per_thread",
       loopInvariantPredicateUseUnitsPerThread},
      {"peak_pointer_32bit_units_per_thread", peakPointerUnitsPerThread},
      {"peak_block_pointer_count", peakBlockPointerCount},
      {"peak_block_pointer_rank_sum", peakBlockPointerRankSum},
      {"unknown_value_count", unknownValueCount},
      {"lowered_peak_live_32bit_units_per_thread",
       loweredPeakLiveUnitsPerThread},
      {"backend_unroll_factor", backendUnrollFactor},
      {"ttir_dot_definition_count", ttirDotDefinitionCount},
      {"ttir_dot_dependency_edge_count", ttirDotDependencyEdgeCount},
      {"ttir_dot_dependency_source_count", ttirDotDependencySourceCount},
      {"ttir_dot_dependency_sink_count", ttirDotDependencySinkCount},
      {"ttir_max_dot_dependency_depth", ttirMaxDotDependencyDepth},
      {"ttir_maximum_weak_dot_component_nodes",
       ttirMaximumWeakDotComponentNodes},
      {"ttir_maximum_weak_dot_component_geometry_known",
       ttirMaximumWeakDotComponentGeometryKnown},
      {"ttir_maximum_weak_dot_component_m", ttirMaximumWeakDotComponentM},
      {"ttir_maximum_weak_dot_component_n", ttirMaximumWeakDotComponentN},
      {"ttir_maximum_weak_dot_component_k", ttirMaximumWeakDotComponentK},
      {"ttir_maximum_weak_dot_component_element_bits",
       ttirMaximumWeakDotComponentElementBits},
      {"ttir_function_dot_use_signature", ttirFunctionDotUseSignature},
      {"dot_component_private_stack_charge_owner",
       dotComponentPrivateStackChargeRegion !=
           SimtPrivateStackChargeRegion::None},
      {"dot_component_private_stack_charge_region", chargeRegion},
      {"ttir_dot_dependency_sites", std::move(dotDependencies)},
      {"dot_live_contexts", std::move(dots)},
      {"layout_mapping", "balanced_elements_unpacked_not_lowering_proof"},
      {"spill_cost_included", false}};
}

llvm::json::Object
LogicalStageCost::toJSON(bool includeDiagnosticImplementations) const {
  llvm::json::Object result;
  result["id"] = id;
  result["model"] = model;
  llvm::json::Array loopStages;
  for (const std::string &loopStage : enclosingLoopStages)
    loopStages.push_back(loopStage);
  result["enclosing_loop_stages"] = std::move(loopStages);
  result["schedule_kind"] = stringifyStageSchedule(schedule);
  result["iteration_count"] = iterationCount;
  result["features"] = features.toJSON();
  result["workload"] = workload.toJSON();
  result["owned_operation_count"] = ownedOperationCount;
  llvm::json::Array locations;
  for (const std::string &location : sourceLocations)
    locations.push_back(location);
  result["source_locations"] = std::move(locations);
  result["live_in_count"] = liveInCount;
  result["live_out_count"] = liveOutCount;
  result["live_in_bytes"] = liveInBytes;
  result["live_out_bytes"] = liveOutBytes;
  if (wholeSimtRegisterPressure)
    result["whole_simt_register_pressure"] =
        wholeSimtRegisterPressure->toJSON();
  result["simt_ub_working_set_bytes_per_program"] =
      simtUbWorkingSetBytesPerProgram;
  result["simt_usable_ub_bytes"] = simtUsableUbBytes;
  llvm::json::Array rejectedUbFactors;
  for (int64_t factor : simtFactorsRejectedByUb)
    rejectedUbFactors.push_back(factor);
  result["simt_factors_rejected_by_ub"] = std::move(rejectedUbFactors);
  result["scope_input_tensor_bytes"] = scopeInputTensorBytes;
  result["scope_output_tensor_bytes"] = scopeOutputTensorBytes;
  llvm::json::Array anchorIndices;
  for (unsigned index : simtAnchorIndices)
    anchorIndices.push_back(static_cast<int64_t>(index));
  result["simt_anchor_indices"] = std::move(anchorIndices);
  result["local_simt_materializable"] = localSimtMaterializable;
  result["local_superblock_materializable"] = localSuperblockMaterializable;
  llvm::json::Array legalFactors;
  for (int64_t factor : legalSimtFactors)
    legalFactors.push_back(factor);
  result["legal_simt_factors"] = std::move(legalFactors);
  llvm::json::Array localFactors;
  for (int64_t factor : localSimtFactors)
    localFactors.push_back(factor);
  result["local_simt_factors"] = std::move(localFactors);
  if (includeDiagnosticImplementations) {
    llvm::json::Array estimates;
    for (const StageImplementationCost &cost : simtCalibrationEstimates) {
      llvm::json::Object estimate = cost.toJSON();
      estimate["estimate_only"] = true;
      estimate["includes_scope_boundary_costs"] = false;
      // This is Stage-local availability, not proof that several such Stages
      // can be combined into one executable Mixed/SuperBlock route.
      estimate["local_implementation_available"] =
          findImplementationCost(*this, cost.implementation) != nullptr;
      estimates.push_back(std::move(estimate));
    }
    result["simt_calibration_estimates"] = std::move(estimates);
  }
  llvm::json::Array costs;
  for (const StageImplementationCost &implementation : implementations)
    costs.push_back(includeDiagnosticImplementations
                        ? implementation.toJSON()
                        : implementation.toCompactJSON());
  result["implementations"] = std::move(costs);
  return result;
}

bool ScopeHandoffCost::isValid() const {
  return std::isfinite(fixedScopeCycles) && fixedScopeCycles >= 0.0 &&
         std::isfinite(cvCrossCoreSynchronizationCycles) &&
         cvCrossCoreSynchronizationCycles >= 0.0 &&
         std::isfinite(cvPartitionPayloadEfficiency) &&
         cvPartitionPayloadEfficiency >= 0.0 &&
         cvPartitionPayloadEfficiency <= 1.0 &&
         std::isfinite(inputHandoffBytesPerCycle) &&
         inputHandoffBytesPerCycle > 0.0 &&
         std::isfinite(outputHandoffBytesPerCycle) &&
         outputHandoffBytesPerCycle > 0.0;
}

double
ScopeHandoffCost::fixedCyclesForAivSubblocks(int64_t aivSubblocks) const {
  return fixedScopeCycles +
         (aivSubblocks > 1 ? cvCrossCoreSynchronizationCycles : 0.0);
}

double ScopeHandoffCost::estimateScopeBoundaryData(
    int64_t inputBytes, int64_t outputBytes, int64_t superblockFactor) const {
  const double factor =
      static_cast<double>(std::max<int64_t>(1, superblockFactor));
  const double groupInputBytes =
      factor * static_cast<double>(std::max<int64_t>(0, inputBytes));
  const double groupOutputBytes =
      factor * static_cast<double>(std::max<int64_t>(0, outputBytes));
  return groupInputBytes / inputHandoffBytesPerCycle +
         groupOutputBytes / outputHandoffBytesPerCycle;
}

double ScopeHandoffCost::estimateScopeHandoff(int64_t inputBytes,
                                              int64_t outputBytes,
                                              int64_t superblockFactor) const {
  return fixedScopeCycles +
         estimateScopeBoundaryData(inputBytes, outputBytes, superblockFactor);
}

llvm::json::Object ScopeHandoffCost::toJSON() const {
  llvm::json::Object result;
  result["fixed_scope_system_cycles"] = fixedScopeCycles;
  result["cv_cross_core_synchronization_system_cycles"] =
      cvCrossCoreSynchronizationCycles;
  result["cv_partition_payload_efficiency"] = cvPartitionPayloadEfficiency;
  result["input_handoff_bytes_per_system_cycle"] = inputHandoffBytesPerCycle;
  result["output_handoff_bytes_per_system_cycle"] = outputHandoffBytesPerCycle;
  result["boundary_data_is_stage_body"] = true;
  result["handoff_formula"] =
      "C_fixed_scope + [aiv_subblocks>1]*C_cv_cross_core_sync per "
      "physical scope group";
  return result;
}

void StageRouteDiagnostics::appendTo(llvm::json::Object &result) const {
  static constexpr llvm::StringLiteral booleanKeys[] = {
      "single_physical_program_atomic_rate_applied",
      "whole_simd_completion_applied",
      "whole_simd_row_stride_power_of_two",
      "whole_simt_completion_applied",
      "mixed_parent_memory_completion_applied",
      "grid_stride_first_indirect_service_owned_by_boundary",
      "grid_stride_factor1_body_applied",
      "grid_stride_factor1_direct_memory_applied",
      "grid_stride_indirect_dot_composition_residual_applied",
      "grid_stride_simd_scan_memory_ownership_applied",
      "straight_line_simd_load_startup_ownership_applied",
      "short_simd_multi_memory_startup_applied",
      "low_occupancy_simd_load_group_startup_ownership_applied",
      "straight_line_simt_scan_index_ownership_applied",
      "grid_stride_resident_memory_applied",
      "large_simd_irregular_tile_working_set_applied",
      "two_pass_rowwise_completion_applied",
      "simd_single_result_row_reduction_recurrence_completion_applied",
      "simt_single_result_row_reduction_recurrence_completion_applied",
      "simd_multi_result_prefix_scan_completion_applied",
      "simt_pairwise_selection_network_completion_applied",
      "simd_large_sequence_minmax_scan_completion_applied",
      "rank2_interleaved_prefix_scan_completion_applied",
      "simt_static_loop_direct_memory_completion_applied",
      "simt_multi_sequence_minmax_scan_completion_applied",
      "simd_straight_line_add_reduction_completion_applied",
      "simd_two_loop_single_reduction_completion_applied"};
  for (llvm::StringRef key : booleanKeys)
    result[key] = value<bool>(key);
  static constexpr llvm::StringLiteral zeroCycleKeys[] = {
      "indirect_load_group_startup_system_cycles",
      "grid_stride_startup_system_cycles"};
  for (llvm::StringRef key : zeroCycleKeys)
    result[key] = value<double>(key);
  for (const auto &entry : values)
    std::visit([&](const auto &value) { result[entry.first] = value; },
               entry.second);
}

// Keep the runtime schedule and both scores used by backend F reselection.
static llvm::json::Object routeSummary(const StageRoutePlan &plan) {
  llvm::json::Object result;
  result["candidate"] = stringifyStageKernelRoute(plan.candidate);
  result["legal"] = plan.legal;
  result["diagnostic_cost_available"] = plan.diagnosticCostAvailable;
  if (!plan.ineligibilityReason.empty())
    result["ineligibility_reason"] = plan.ineligibilityReason;
  result["total_system_cycles"] = plan.totalCycles;
  result["route_superblock_factor"] = plan.routeSuperblockFactor;
  result["runtime_physical_program_count"] = plan.runtimePhysicalProgramCount;
  result["runtime_scheduling_slot_count"] = plan.runtimeSchedulingSlotCount;
  result["runtime_logical_programs_per_scheduling_slot"] =
      plan.runtimeLogicalProgramsPerSchedulingSlot;
  result["runtime_full_group_count"] = plan.runtimeFullGroupCount;
  result["runtime_tail_program_count"] = plan.runtimeTailProgramCount;
  result["runtime_loop_iteration_count"] = plan.runtimeLoopIterationCount;
  if (plan.routeDiagnostics.values.count("complete_kernel_system_cycles"))
    result["complete_kernel_system_cycles"] =
        plan.diagnostic<double>("complete_kernel_system_cycles");
  return result;
}

llvm::json::Object StageRoutePlan::toJSON() const {
  auto result = routeSummary(*this);
  routeDiagnostics.appendTo(result);
  if (!parentClassCosts.empty()) {
    llvm::json::Array classes;
    for (const StageParentClassCost &parent : parentClassCosts) {
      classes.push_back(llvm::json::Object{
          {"parent_count", parent.parentCount},
          {"logical_programs_per_parent", parent.logicalPrograms},
          {"last_dispatch_ordinal", parent.lastDispatchOrdinal},
          {"body_system_cycles", parent.bodySystemCycles}});
    }
    result["parent_class_costs"] = std::move(classes);
  }
  result["runtime_schedule_formula"] =
      "Q=ceil(P/C); full_groups=floor(Q/F); tail=Q%F; "
      "pure_simt_iters=ceil(Q/F); mixed_local_iters=full_groups+tail";
  llvm::json::Array stages;
  for (size_t i = 0; i < implementations.size(); ++i) {
    llvm::json::Object stage;
    stage["implementation"] = implementations[i].toJSON();
    if (i < runtimeStages.size()) {
      const StageRuntimeSchedule &runtime = runtimeStages[i];
      stage["runtime_scheduling_slot_count"] = runtime.schedulingSlotCount;
      stage["runtime_logical_programs_per_scheduling_slot"] =
          runtime.logicalProgramsPerSchedulingSlot;
      stage["runtime_full_group_count"] = runtime.fullGroupCount;
      stage["runtime_tail_program_count"] = runtime.tailProgramCount;
      stage["runtime_loop_iteration_count"] = runtime.loopIterationCount;
      stage["runtime_execution_domain"] = runtime.executionDomain;
      stage["runtime_tail_mode"] = runtime.tailMode;
    }
    stage["scope_handoff_system_cycles"] = scopeHandoffCycles[i];
    stage["logical_stage_system_cycles"] = logicalStageCycles[i];
    stages.push_back(std::move(stage));
  }
  result["stages"] = std::move(stages);
  return result;
}

static llvm::json::Object
simtCalibrationToJSON(const StageCostModelSummary &summary) {
  llvm::json::Object result{
      {"estimate_only", true},
      {"context", "fixed_parent_stage_comparison"},
      {"scheduling_slots", summary.calibrationSchedulingSlots},
      {"logical_program_count", summary.calibrationLogicalPrograms},
      {"aiv_partitions", summary.calibrationAivPartitions}};
  if (summary.calibrationLogicalPrograms <= 0 ||
      summary.calibrationSchedulingSlots <= 0) {
    result["available"] = false;
    return result;
  }
  result["available"] = true;
  llvm::json::Array factors;
  for (int64_t factor : {1, 2, 4}) {
    const auto schedule =
        makeRuntimeSchedule(summary.calibrationLogicalPrograms,
                            summary.calibrationSchedulingSlots, factor);
    llvm::json::Array stages;
    bool complete = true;
    double bodyTotal = 0;
    for (const auto &stage : summary.stages) {
      auto find = [&](int64_t f) -> const StageImplementationCost * {
        for (const auto &cost : stage.simtCalibrationEstimates)
          if (cost.implementation.superblockFactor == f &&
              cost.implementation.aivSubblocks ==
                  summary.calibrationAivPartitions)
            return &cost;
        return nullptr;
      };
      const auto *main = find(factor);
      const auto *tail = find(1);
      llvm::json::Object entry{{"id", stage.id}};
      if (!main || !tail) {
        entry["body_system_cycles"] = nullptr;
        entry["reason"] = "no_estimate_for_factor_or_profile";
        complete = false;
      } else {
        const bool repeated = stage.features.insideAutoBlockifyV1Loop ||
                              stage.model == "auto_blockify_loop";
        // Analytical Stage bodies use the same parent LB count. Fixed setup
        // is paid once; factor-F body and factor-1 tail use distinct profiles.
        double body = main->totalCycles;
        if (repeated)
          body = main->resources.setup +
                 schedule.fullGroups *
                     std::max(0.0, main->totalCycles - main->resources.setup) +
                 schedule.tailPrograms *
                     std::max(0.0, tail->totalCycles - tail->resources.setup);
        entry["body_system_cycles"] = body;
        bodyTotal += body;
        const bool available =
            findImplementationCost(stage, main->implementation) &&
            findImplementationCost(stage, tail->implementation);
        entry["local_implementation_available"] = available;
        // Without an anchor there is no proven scope boundary.
        entry["boundary_data_system_cycles"] = nullptr;
        entry["fixed_scope_system_cycles"] = nullptr;
        entry["cv_cross_core_synchronization_system_cycles"] = nullptr;
        if (available) {
          const int64_t programs = repeated ? schedule.programsPerSlot : factor;
          entry["boundary_data_system_cycles"] =
              summary.scopeHandoff.estimateScopeBoundaryData(
                  llvm::divideCeil(stage.scopeInputTensorBytes,
                                   summary.calibrationAivPartitions),
                  llvm::divideCeil(stage.scopeOutputTensorBytes,
                                   summary.calibrationAivPartitions),
                  programs);
          entry["fixed_scope_system_cycles"] =
              (repeated ? schedule.mixedIterations : 1) *
              summary.scopeHandoff.fixedScopeCycles;
          entry["cv_cross_core_synchronization_system_cycles"] =
              (repeated ? schedule.mixedIterations : 1) *
              (summary.calibrationAivPartitions > 1
                   ? summary.scopeHandoff.cvCrossCoreSynchronizationCycles
                   : 0.0);
        }
      }
      stages.push_back(std::move(entry));
    }
    llvm::json::Object item{
        {"superblock_factor", factor},
        {"logical_programs_per_parent", schedule.programsPerSlot},
        {"full_group_count", schedule.fullGroups},
        {"tail_program_count", schedule.tailPrograms},
        {"complete", complete},
        {"stages", std::move(stages)}};
    item["body_total_system_cycles"] =
        complete ? llvm::json::Value(bodyTotal) : llvm::json::Value(nullptr);
    factors.push_back(std::move(item));
  }
  result["factors"] = std::move(factors);
  return result;
}

llvm::json::Object
StageCostModelSummary::toJSON(bool includeDiagnosticImplementations) const {
  llvm::json::Object result;
  result["applied"] = applied;
  result["boundary_source"] = "operation_graph";
  result["operation_ownership_complete"] = operationOwnershipComplete;
  result["modeled_operation_count"] = modeledOperationCount;
  result["profile_version"] = profileVersion;
  llvm::json::Object simtFactors;
  for (const auto &[factor, plan] : allSimtFactorPlans)
    simtFactors[std::to_string(factor)] =
        includeDiagnosticImplementations ? plan.toJSON() : routeSummary(plan);
  result["all_simt_factor_routes"] = std::move(simtFactors);
  if (!includeDiagnosticImplementations)
    return result;
  llvm::json::Array stageArray;
  for (const LogicalStageCost &stage : stages)
    stageArray.push_back(stage.toJSON(includeDiagnosticImplementations));
  result["logical_stages"] = std::move(stageArray);
  result["scope_handoff_cost"] = scopeHandoff.toJSON();
  result["simt_cost_calibration"] = simtCalibrationToJSON(*this);
  llvm::json::Array dependencyArray;
  for (const StageDependency &dependency : dependencies)
    dependencyArray.push_back(dependency.toJSON());
  result["stage_dependencies"] = std::move(dependencyArray);
  llvm::json::Object routes;
  routes["all_simd"] = allSimd.toJSON();
  routes["all_simt_only"] = allSimt.toJSON();
  routes["mixed_simd_simt"] = mixed.toJSON();
  result["routes"] = std::move(routes);
  llvm::json::Array mixedFactors;
  for (const StageRoutePlan &plan : mixedFactorPlans)
    mixedFactors.push_back(plan.toJSON());
  result["mixed_factor_routes"] = std::move(mixedFactors);
  return result;
}

static const WholeSimtCompletionCurve *
matchingWholeSimtCompletionCurve(const StageCostTable &costTable,
                                 const StageRoutePlan &plan,
                                 const SimtRegisterPressure &pressure) {
  const int64_t activeWarps =
      costTable.baseSimtWarpCount * plan.routeSuperblockFactor;
  for (const WholeSimtCompletionCurve &curve :
       costTable.wholeSimtCompletionCurves) {
    if (!curve.enabled || !curve.isValid() ||
        curve.activeWarpCount != activeWarps ||
        curve.superblockFactor != plan.routeSuperblockFactor ||
        !pressure.ttirMaximumWeakDotComponentGeometryKnown ||
        pressure.ttirMaximumWeakDotComponentNodes <
            curve.minimumComponentNodes ||
        pressure.ttirMaximumWeakDotComponentNodes >
            curve.maximumComponentNodes ||
        pressure.ttirMaximumWeakDotComponentM != curve.m ||
        pressure.ttirMaximumWeakDotComponentN != curve.n ||
        pressure.ttirMaximumWeakDotComponentK != curve.k ||
        pressure.ttirMaximumWeakDotComponentElementBits != curve.elementBits ||
        pressure.ttirFunctionDotUseSignature != curve.dotUseSignature)
      continue;
    return &curve;
  }
  return nullptr;
}

static const WholeSimdCompletionCurve *matchingWholeSimdCompletionCurve(
    const StageCostTable &costTable, const StageRoutePlan &plan,
    const SimtRegisterPressure &pressure, int64_t rowStrideBytes) {
  for (const WholeSimdCompletionCurve &curve :
       costTable.wholeSimdCompletionCurves) {
    if (!curve.enabled || !curve.isValid() ||
        !pressure.ttirMaximumWeakDotComponentGeometryKnown ||
        pressure.ttirMaximumWeakDotComponentNodes <
            curve.minimumComponentNodes ||
        pressure.ttirMaximumWeakDotComponentNodes >
            curve.maximumComponentNodes ||
        pressure.ttirMaximumWeakDotComponentM != curve.m ||
        pressure.ttirMaximumWeakDotComponentN != curve.n ||
        pressure.ttirMaximumWeakDotComponentK != curve.k ||
        pressure.ttirMaximumWeakDotComponentElementBits != curve.elementBits ||
        pressure.ttirFunctionDotUseSignature != curve.dotUseSignature ||
        rowStrideBytes < curve.minimumRowStrideBytes ||
        rowStrideBytes > curve.maximumRowStrideBytes ||
        plan.runtimeLoopIterationCount < curve.minimumGroupCount ||
        plan.runtimeLoopIterationCount > curve.maximumGroupCount)
      continue;
    return &curve;
  }
  return nullptr;
}

struct DotCompletionRegion {
  size_t entryOwner;
  size_t recurrence;
  size_t finalDrain;
  size_t finalStore;
  int64_t rowStrideBytes;
  double lastWaveActiveSlotFraction;
  const SimtRegisterPressure &pressure;
};

static std::optional<DotCompletionRegion>
findDotCompletionRegion(const StageRoutePlan &plan, const StageCostTable &table,
                        StageMode mode) {
  const size_t count = table.stages.size();
  size_t recurrence = count;
  size_t entryOwner = count;
  for (size_t index = 0; index < count; ++index) {
    const LogicalStageCost &stage = table.stages[index];
    if (stage.model == "loop_carried_recurrence" && recurrence == count)
      recurrence = index;
    if (recurrence == count && stage.wholeSimtRegisterPressure &&
        stage.wholeSimtRegisterPressure->dotComponentPrivateStackChargeRegion ==
            SimtPrivateStackChargeRegion::BeforeRecurrence)
      entryOwner = index;
  }
  if (recurrence == count || entryOwner == count || entryOwner >= recurrence)
    return std::nullopt;

  size_t finalStore = count;
  for (size_t index = count; index > recurrence; --index)
    if (table.stages[index - 1].model == "continuous_tile_store") {
      finalStore = index - 1;
      break;
    }
  if (finalStore <= recurrence || finalStore == 0)
    return std::nullopt;
  const size_t finalDrain = finalStore - 1;
  if (mode == StageMode::SIMD) {
    for (size_t index = 0; index <= finalStore; ++index)
      if (plan.implementations[index].mode != mode)
        return std::nullopt;
  } else if (plan.implementations[entryOwner].mode != mode ||
             plan.implementations[finalDrain].mode != mode ||
             plan.implementations[finalStore].mode != mode) {
    return std::nullopt;
  }

  int64_t rowStrideBytes = 0;
  for (const StageMemoryAccess &access :
       table.stages[entryOwner].workload.memoryAccesses) {
    const int64_t stride = access.store ? 0 : access.rowStrideBytes();
    if (stride <= 0)
      continue;
    if (rowStrideBytes && rowStrideBytes != stride)
      return std::nullopt;
    rowStrideBytes = stride;
  }
  if (rowStrideBytes <= 0)
    return std::nullopt;

  const int64_t programsPerWave =
      plan.runtimeSchedulingSlotCount *
      (mode == StageMode::SIMT ? plan.routeSuperblockFactor : 1);
  double lastWaveFraction = 1.0;
  if (table.logicalProgramCountHint > 0 && programsPerWave > 0) {
    const int64_t programsBeforeLastWave =
        (plan.runtimeLoopIterationCount - 1) * programsPerWave;
    lastWaveFraction =
        std::clamp(static_cast<double>(table.logicalProgramCountHint -
                                       programsBeforeLastWave) /
                       static_cast<double>(programsPerWave),
                   1.0 / static_cast<double>(programsPerWave), 1.0);
  }
  return DotCompletionRegion{
      entryOwner,
      recurrence,
      finalDrain,
      finalStore,
      rowStrideBytes,
      lastWaveFraction,
      *table.stages[entryOwner].wholeSimtRegisterPressure};
}

static double hill(double value, double midpoint, double power) {
  const double valuePower = std::pow(value, power);
  return valuePower / (valuePower + std::pow(midpoint, power));
}

static void rescaleStage(StageRoutePlan &plan, size_t index, double scale) {
  const double before = plan.logicalStageCycles[index];
  plan.logicalStageCycles[index] *= scale;
  plan.totalCycles += plan.logicalStageCycles[index] - before;
}

static double sumStages(const StageRoutePlan &plan, size_t begin, size_t end) {
  return std::accumulate(plan.logicalStageCycles.begin() + begin,
                         plan.logicalStageCycles.begin() + end, 0.0);
}

/// Estimate the bytes touched by one Stage iteration from its affine access
/// geometry. Logical tensor bytes overcount overlapping rows, for example a
/// 256-wide tile with a 150-element row stride.
static double workingSetBytesPerIteration(const StageWorkload &workload) {
  double bytes = 0.0;
  for (const StageMemoryAccess &access : workload.memoryAccesses) {
    const int64_t rows = access.rowCount();
    const int64_t rowBytes = access.rowBytes();
    if (rows <= 0 || rowBytes <= 0 || access.elementBits <= 0 ||
        access.elementBits % 8 != 0 || !std::isfinite(access.count) ||
        access.count < 0.0)
      return workload.loadBytes + workload.storeBytes;

    const int64_t elementBytes = access.elementBits / 8;
    const double activeRatio =
        access.masked ? std::clamp(access.activeElementRatio, 0.0, 1.0) : 1.0;
    const int64_t activeElements = static_cast<int64_t>(
        std::ceil(static_cast<double>(rowBytes / elementBytes) * activeRatio));
    const int64_t activeRowBytes = activeElements * elementBytes;
    if (activeRowBytes == 0)
      continue;

    const int64_t strideBytes = std::abs(access.rowStrideBytes());
    const int64_t additionalRowBytes = std::min(strideBytes, activeRowBytes);
    const double accessBytes =
        static_cast<double>(activeRowBytes) +
        static_cast<double>(rows - 1) * additionalRowBytes;
    bytes += access.count * accessBytes;
  }
  return bytes > 0.0 ? bytes : workload.loadBytes + workload.storeBytes;
}

/// Apply a bounded whole-SIMD completion curve after runtime replay.
static void applyWholeSimdCompletionCurve(StageRoutePlan &plan,
                                          const StageCostTable &costTable) {
  if (plan.candidate != StageKernelRouteKind::AllSIMD ||
      plan.runtimeLoopIterationCount <= 0 ||
      plan.logicalStageCycles.size() != costTable.stages.size())
    return;
  const auto region = findDotCompletionRegion(plan, costTable, StageMode::SIMD);
  if (!region)
    return;
  const WholeSimdCompletionCurve *curve = matchingWholeSimdCompletionCurve(
      costTable, plan, region->pressure, region->rowStrideBytes);
  if (!curve)
    return;

  const double groups = static_cast<double>(plan.runtimeLoopIterationCount);
  const bool rowStridePowerOfTwo =
      (region->rowStrideBytes & (region->rowStrideBytes - 1)) == 0;
  const double entryGroupMidpoint = rowStridePowerOfTwo
                                        ? curve->entryGroupMidpoint
                                        : curve->entryUnalignedGroupMidpoint;
  const double exitGroupMidpoint = rowStridePowerOfTwo
                                       ? curve->exitGroupMidpoint
                                       : curve->exitUnalignedGroupMidpoint;
  const double entryRamp =
      hill(groups, entryGroupMidpoint, curve->entryGroupPower);
  const double entryScale =
      curve->entryBaseScale +
      (curve->entrySaturatedScale - curve->entryBaseScale) * entryRamp;
  const double exitRamp =
      hill(groups, exitGroupMidpoint, curve->exitGroupPower);
  const double exitScale =
      curve->exitBaseScale +
      (curve->exitSaturatedScale - curve->exitBaseScale) * exitRamp;

  const double activeSlots = static_cast<double>(
      std::max<int64_t>(1, plan.runtimeSchedulingSlotCount));
  for (size_t index = 0; index <= region->entryOwner; ++index)
    rescaleStage(plan, index, entryScale);

  double entryTarget = 0.0;
  if (plan.runtimeLoopIterationCount == 1) {
    const double ramp = hill(activeSlots, curve->singleWaveEntrySlotMidpoint,
                             curve->singleWaveEntrySlotPower);
    entryTarget = curve->singleWaveEntryBaseSystemCycles +
                  (curve->singleWaveEntrySaturatedSystemCycles -
                   curve->singleWaveEntryBaseSystemCycles) *
                      ramp;
  } else if (plan.runtimeLoopIterationCount == 2) {
    const double centered =
        (region->lastWaveActiveSlotFraction - curve->twoWaveEntryTailCenter) /
        curve->twoWaveEntryTailWidth;
    const double highTail = hill(region->lastWaveActiveSlotFraction,
                                 curve->twoWaveEntryHighTailMidpoint,
                                 curve->twoWaveEntryHighTailPower);
    entryTarget = curve->twoWaveEntryBaseSystemCycles +
                  curve->twoWaveEntryGaussianSystemCycles *
                      std::exp(-(centered * centered)) -
                  curve->twoWaveEntryHighTailPenaltySystemCycles * highTail;
    if (region->lastWaveActiveSlotFraction >= 1.0 - 1.0e-9)
      entryTarget += curve->twoWaveEntryFullTailSystemCycles;
  }
  const double currentEntry = sumStages(plan, 0, region->entryOwner + 1);
  const double entryCompletion = std::max(0.0, entryTarget - currentEntry);
  plan.logicalStageCycles[region->entryOwner] += entryCompletion;
  plan.totalCycles += entryCompletion;

  const double recurrenceSetup =
      groups * curve->recurrenceSetupSystemCyclesPerGroup;
  plan.logicalStageCycles[region->recurrence] += recurrenceSetup;
  plan.totalCycles += recurrenceSetup;

  for (size_t index = region->recurrence + 1; index < region->finalDrain;
       ++index)
    rescaleStage(plan, index, curve->dotRegionScale);

  double dotTarget = 0.0;
  if (plan.runtimeLoopIterationCount == 1) {
    const double ramp = hill(activeSlots, curve->singleWaveDotSlotMidpoint,
                             curve->singleWaveDotSlotPower);
    dotTarget = curve->singleWaveDotBaseSystemCycles +
                (curve->singleWaveDotSaturatedSystemCycles -
                 curve->singleWaveDotBaseSystemCycles) *
                    ramp;
  } else if (plan.runtimeLoopIterationCount == 2) {
    dotTarget = curve->twoWaveDotTargetSystemCycles;
  }
  const double currentDot =
      sumStages(plan, region->recurrence + 1, region->finalDrain);
  const double dotCompletion = std::max(0.0, dotTarget - currentDot);
  if (region->finalDrain > region->recurrence + 1) {
    plan.logicalStageCycles[region->finalDrain - 1] += dotCompletion;
    plan.totalCycles += dotCompletion;
  }

  for (size_t index = region->finalDrain; index <= region->finalStore; ++index)
    rescaleStage(plan, index, exitScale);
  double exitTarget = 0.0;
  if (plan.runtimeLoopIterationCount == 1) {
    const double ramp = hill(activeSlots, curve->singleWaveExitSlotMidpoint,
                             curve->singleWaveExitSlotPower);
    exitTarget = curve->singleWaveExitBaseSystemCycles +
                 (curve->singleWaveExitSaturatedSystemCycles -
                  curve->singleWaveExitBaseSystemCycles) *
                     ramp;
  } else if (plan.runtimeLoopIterationCount == 2) {
    const double centered =
        (region->lastWaveActiveSlotFraction - curve->twoWaveExitTailCenter) /
        curve->twoWaveExitTailWidth;
    exitTarget = curve->twoWaveExitBaseSystemCycles +
                 curve->twoWaveExitGaussianSystemCycles *
                     std::exp(-(centered * centered));
  }
  const double currentExit =
      sumStages(plan, region->finalDrain, region->finalStore + 1);
  const double exitCompletion = std::max(0.0, exitTarget - currentExit);
  plan.logicalStageCycles[region->finalStore] += exitCompletion;
  plan.totalCycles += exitCompletion;

  plan.totalCycles += curve->kernelBoundarySystemCycles;
  setDiagnostics(
      plan,
      {{"whole_simd_completion_applied", true},
       {"whole_simd_completion_row_stride_bytes", region->rowStrideBytes},
       {"whole_simd_completion_group_count", plan.runtimeLoopIterationCount},
       {"whole_simd_row_stride_power_of_two", rowStridePowerOfTwo},
       {"whole_simd_last_wave_active_slot_fraction",
        region->lastWaveActiveSlotFraction},
       {"whole_simd_entry_scale", entryScale},
       {"whole_simd_entry_completion_added_system_cycles", entryCompletion},
       {"whole_simd_entry_completion_target_system_cycles", entryTarget},
       {"whole_simd_recurrence_setup_added_system_cycles", recurrenceSetup},
       {"whole_simd_dot_region_scale", curve->dotRegionScale},
       {"whole_simd_dot_completion_added_system_cycles", dotCompletion},
       {"whole_simd_dot_completion_target_system_cycles", dotTarget},
       {"whole_simd_exit_scale", exitScale},
       {"whole_simd_exit_completion_added_system_cycles", exitCompletion},
       {"whole_simd_exit_completion_target_system_cycles", exitTarget},
       {"whole_simd_kernel_boundary_system_cycles",
        curve->kernelBoundarySystemCycles},
       {"whole_simd_completion_evidence", curve->evidence}});
}

/// Add the completion service that cannot be represented as an independent
/// one-Stage opcode rate.
static void applyWholeSimtCompletionCurve(StageRoutePlan &plan,
                                          const StageCostTable &costTable) {
  if (plan.candidate != StageKernelRouteKind::AllSIMT ||
      plan.runtimeLoopIterationCount <= 0 ||
      plan.logicalStageCycles.size() != costTable.stages.size())
    return;
  const auto region = findDotCompletionRegion(plan, costTable, StageMode::SIMT);
  if (!region)
    return;
  const WholeSimtCompletionCurve *curve =
      matchingWholeSimtCompletionCurve(costTable, plan, region->pressure);
  if (!curve)
    return;

  const double groupCount = static_cast<double>(plan.runtimeLoopIterationCount);
  const double logStride =
      std::log2(static_cast<double>(region->rowStrideBytes) /
                static_cast<double>(curve->referenceRowStrideBytes));
  if (!std::isfinite(logStride))
    return;

  double preRecurrenceScalarOperations = 0.0;
  for (size_t index = 0; index < region->recurrence; ++index)
    preRecurrenceScalarOperations +=
        costTable.stages[index].workload.scalarOperations;
  const double scalarExcess = preRecurrenceScalarOperations -
                              curve->referencePreRecurrenceScalarOperations;

  const auto evaluateCurve = [&](const std::array<double, 8> &coefficients,
                                 double ramp) {
    return groupCount *
               (coefficients[0] + coefficients[1] * logStride +
                coefficients[2] * ramp + coefficients[3] * logStride * ramp +
                coefficients[4] * scalarExcess +
                coefficients[5] * logStride * scalarExcess) +
           coefficients[6] + coefficients[7] * logStride;
  };

  rescaleStage(plan, region->recurrence, curve->recurrenceScale);
  for (size_t index = region->recurrence + 1; index < region->finalDrain;
       ++index)
    rescaleStage(plan, index, curve->dotRegionScale);

  const double groupPower = std::pow(groupCount, curve->entryGroupPower);
  const double midpointPower =
      std::pow(curve->entryGroupMidpoint, curve->entryGroupPower);
  const double entryRamp = groupPower / (groupPower + midpointPower);
  const double entryAdded =
      std::max(0.0, evaluateCurve(curve->entryAdditiveCoefficients, entryRamp));

  double exitRamp = 0.0;
  if (curve->exitRampExponential) {
    exitRamp = 1.0 - std::exp(-std::max(0.0, groupCount - 1.0) /
                              curve->exitGroupTimeConstant);
  } else {
    const double exitGroupPower = std::pow(groupCount, curve->exitGroupPower);
    const double exitMidpointPower =
        std::pow(curve->exitGroupMidpoint, curve->exitGroupPower);
    exitRamp = exitGroupPower / (exitGroupPower + exitMidpointPower);
  }
  const double tailLog2Penalty = -std::log2(region->lastWaveActiveSlotFraction);
  const double exitTarget = std::max(
      0.0, evaluateCurve(curve->exitAbsoluteCoefficients, exitRamp) +
               curve->exitTailLog2ActiveFractionCoefficient * tailLog2Penalty);
  const double currentExit = plan.logicalStageCycles[region->finalDrain] +
                             plan.logicalStageCycles[region->finalStore];
  const double exitAdded = std::max(0.0, exitTarget - currentExit);

  plan.logicalStageCycles[region->entryOwner] += entryAdded;
  plan.logicalStageCycles[region->finalStore] += exitAdded;
  plan.totalCycles +=
      entryAdded + exitAdded + curve->kernelBoundarySystemCycles;
  setDiagnostics(
      plan,
      {{"whole_simt_completion_applied", true},
       {"whole_simt_completion_row_stride_bytes", region->rowStrideBytes},
       {"whole_simt_completion_group_count", plan.runtimeLoopIterationCount},
       {"whole_simt_entry_completion_added_system_cycles", entryAdded},
       {"whole_simt_exit_completion_added_system_cycles", exitAdded},
       {"whole_simt_exit_completion_target_system_cycles", exitTarget},
       {"whole_simt_pre_recurrence_scalar_operations",
        preRecurrenceScalarOperations},
       {"whole_simt_last_wave_active_slot_fraction",
        region->lastWaveActiveSlotFraction},
       {"whole_simt_recurrence_scale", curve->recurrenceScale},
       {"whole_simt_dot_region_scale", curve->dotRegionScale},
       {"whole_simt_kernel_boundary_system_cycles",
        curve->kernelBoundarySystemCycles},
       {"whole_simt_completion_evidence", curve->evidence}});
}

/// Price the high-wave completion service of a memory-heavy SIMD parent in a
/// Mixed CV route.
static void
applyMixedParentMemoryCompletionCurve(StageRoutePlan &plan,
                                      const StageCostTable &costTable) {
  if (plan.candidate != StageKernelRouteKind::Mixed ||
      !costTable.mixedParentMemoryCompletionEnabled ||
      costTable.mixedParentMemoryReferenceBytesPerProgram <= 0 ||
      costTable.mixedParentMemoryCyclesPerExcessIteration <= 0.0 ||
      plan.logicalStageCycles.size() != costTable.stages.size() ||
      plan.runtimeStages.size() != costTable.stages.size())
    return;

  bool hasLocalSimtScope = false;
  bool hasParentDot = false;
  int64_t parentIterations = 0;
  double parentBytesPerProgram = 0.0;
  size_t ownerIndex = costTable.stages.size();
  for (size_t index = 0; index < costTable.stages.size(); ++index) {
    const StageImplementation &implementation = plan.implementations[index];
    if (implementation.mode == StageMode::SIMT && implementation.localScope)
      hasLocalSimtScope = true;
    if (implementation.mode != StageMode::SIMD ||
        plan.runtimeStages[index].executionDomain != "aic_parent")
      continue;
    parentIterations = std::max(parentIterations,
                                plan.runtimeStages[index].loopIterationCount);
    hasParentDot |= costTable.stages[index].features.hasDot;
    const bool tileMemory =
        costTable.stages[index].model == "continuous_tile_memory" ||
        costTable.stages[index].model == "continuous_tile_store";
    if (!tileMemory)
      continue;
    const double iterations = static_cast<double>(
        std::max<int64_t>(1, costTable.stages[index].iterationCount));
    parentBytesPerProgram +=
        iterations * (costTable.stages[index].workload.loadBytes +
                      costTable.stages[index].workload.storeBytes);
    ownerIndex = index;
  }
  if (!hasLocalSimtScope || !hasParentDot ||
      parentIterations <= costTable.mixedParentMemoryMinimumIterations ||
      parentBytesPerProgram <= 0.0 || ownerIndex == costTable.stages.size())
    return;

  const double byteScale =
      std::clamp(parentBytesPerProgram /
                     static_cast<double>(
                         costTable.mixedParentMemoryReferenceBytesPerProgram),
                 0.0, 1.0);
  const double addedCycles =
      static_cast<double>(parentIterations -
                          costTable.mixedParentMemoryMinimumIterations) *
      costTable.mixedParentMemoryCyclesPerExcessIteration * byteScale;
  if (!std::isfinite(addedCycles) || addedCycles <= 0.0)
    return;

  plan.logicalStageCycles[ownerIndex] += addedCycles;
  plan.totalCycles += addedCycles;
  setDiagnostics(
      plan, {{"mixed_parent_memory_completion_applied", true},
             {"mixed_parent_memory_parent_iterations", parentIterations},
             {"mixed_parent_memory_bytes_per_program", parentBytesPerProgram},
             {"mixed_parent_memory_scale", byteScale},
             {"mixed_parent_memory_added_system_cycles", addedCycles},
             {"mixed_parent_memory_completion_evidence",
              costTable.mixedParentMemoryCompletionEvidence}});
}

static void applySingleResultReductionCompletion(
    StageRoutePlan &plan, const StageCostTable &table, StageMode mode,
    const StageCostTable::SingleResultReductionCompletion &fit,
    llvm::StringRef prefix) {
  const int64_t programs = table.sourceLogicalProgramCountHint > 0
                               ? table.sourceLogicalProgramCountHint
                               : table.logicalProgramCountHint;
  if (programs < fit.minimumPrograms || programs > fit.maximumPrograms)
    return;

  std::optional<size_t> matchingStage;
  int64_t reductionExtent = 0;
  for (size_t index = 0; index < table.stages.size(); ++index) {
    const LogicalStageCost &stage = table.stages[index];
    if (!stage.features.hasLoopCarriedDataDependency ||
        !stage.features.hasReduction)
      continue;
    const StageWorkload &work = stage.workload;
    const bool validShape = work.reductionGeometryCounts.size() == 1;
    if (stage.iterationCount < fit.minimumIterations ||
        stage.iterationCount > fit.maximumIterations ||
        stage.features.parallelRecurrenceGroupCount != 1 ||
        stage.features.hasDot || stage.features.hasPrefixScan || !validShape ||
        !work.scalarizedMultiResultReductionCounts.empty() ||
        !work.prefixScanCounts.empty()) {
      matchingStage.reset();
      return;
    }
    const auto &[geometry, count] = *work.reductionGeometryCounts.begin();
    const auto exactCount = exactNonNegativeWorkCount(count);
    const auto [rows, extent, elementBits] = geometry;
    if (!exactCount || *exactCount != 1 || rows != 1 || elementBits != 32 ||
        extent < fit.minimumExtent || extent > fit.maximumExtent ||
        matchingStage)
      return;
    matchingStage = index;
    reductionExtent = extent;
  }
  if (!matchingStage || plan.implementations[*matchingStage].mode != mode)
    return;

  const size_t index = *matchingStage;
  const int64_t iterations = table.stages[index].iterationCount;
  const double startup =
      fit.startupInterceptCycles +
      fit.startupSqrtProgramCycles * std::sqrt(static_cast<double>(programs));
  const double target = std::max(0.0, startup) +
                        static_cast<double>(iterations) * fit.iterationCycles;
  const double adjustment = target - plan.logicalStageCycles[index];
  plan.logicalStageCycles[index] = target;
  plan.totalCycles = std::max(0.0, plan.totalCycles + adjustment);

  const std::string base =
      (prefix + "_single_result_row_reduction_recurrence_").str();
  plan.diagnostic<bool>(base + "completion_applied") = true;
  plan.diagnostic<int64_t>(base + "extent") = reductionExtent;
  plan.diagnostic<int64_t>(base + "iterations") = iterations;
  plan.diagnostic<int64_t>(base + "programs") = programs;
  plan.diagnostic<double>(base + "target_system_cycles") = target;
  plan.diagnostic<double>(base + "adjustment_system_cycles") = adjustment;
  plan.diagnostic<std::string>(base + "evidence") = fit.evidence;
}

// The SIMD grid-stride scan curve measures a complete load/scan/store trip.
static bool simdScanOwnsDirectMemoryStage(const StageCostTable &table,
                                          const StageRoutePlan &plan,
                                          size_t index) {
  const LogicalStageCost &memory = table.stages[index];
  const bool isStore = memory.model == "continuous_tile_store";
  if (!memory.features.insideGridStrideLoopBody ||
      (!isStore && memory.model != "continuous_tile_memory"))
    return false;
  if (isStore ? index < 2 : table.stages.size() - index < 3)
    return false;

  const size_t scanIndex = isStore ? index - 1 : index + 1;
  const LogicalStageCost &load = table.stages[scanIndex - 1];
  const LogicalStageCost &scan = table.stages[scanIndex];
  const LogicalStageCost &store = table.stages[scanIndex + 1];
  if (scan.model != "prefix_scan" || !scan.features.insideGridStrideLoopBody ||
      scan.enclosingLoopStages.empty() ||
      scan.workload.prefixScanCounts.size() != 1 ||
      plan.implementations[scanIndex].mode != StageMode::SIMD)
    return false;
  const auto *scanCost =
      findImplementationCost(scan, plan.implementations[scanIndex]);
  if (!scanCost || scanCost->resources.gridStridePrefixScanBody <= 0.0)
    return false;

  const auto &[geometry, count] = *scan.workload.prefixScanCounts.begin();
  const auto &shape = std::get<10>(geometry);
  if (count != 1.0 || shape.size() != 1 || std::get<3>(geometry) != 1 ||
      std::get<6>(geometry) != "i32" ||
      std::get<11>(geometry) != "arith.addi" || !std::get<12>(geometry))
    return false;

  const auto matchesMemory = [&](size_t memoryIndex, bool storeAccess) {
    const auto &stage = table.stages[memoryIndex];
    const auto &work = stage.workload;
    // Only the transfer and its folded addressing are covered by the curve.
    if (stage.model != (storeAccess ? "continuous_tile_store"
                                    : "continuous_tile_memory") ||
        !stage.features.insideGridStrideLoopBody ||
        stage.enclosingLoopStages != scan.enclosingLoopStages ||
        stage.iterationCount != scan.iterationCount ||
        plan.implementations[memoryIndex].mode != StageMode::SIMD ||
        work.memoryAccesses.size() != 1 ||
        !llvm::all_of(work.operationCounts, [](const auto &op) {
          return op.getKey() == "simd.folded_flat_address";
        }))
      return false;
    const auto &access = work.memoryAccesses.front();
    return access.count == 1.0 && access.store == storeAccess &&
           !access.masked && !access.addressDependsOnLoadedIndex &&
           access.elementBits == 32 && access.shape == shape &&
           access.isFlatContiguous();
  };
  if (!matchesMemory(scanIndex - 1, false) ||
      !matchesMemory(scanIndex + 1, true))
    return false;

  const int64_t tensorBytes = load.workload.memoryAccesses.front().rowBytes();
  const auto hasDataEdge = [&](const LogicalStageCost &source,
                               const LogicalStageCost &target) {
    return llvm::any_of(table.dependencies, [&](const StageDependency &edge) {
      return edge.kind == StageDependencyKind::IntraIterationData &&
             edge.loopStage == scan.enclosingLoopStages.back() &&
             edge.sourceStage == source.id && edge.targetStage == target.id &&
             edge.carriedValueBytes == tensorBytes;
    });
  };
  return tensorBytes > 0 && hasDataEdge(load, scan) && hasDataEdge(scan, store);
}

/// Remove dispatch setup, zero-compute address-only stages, and pre-load
/// predicate/mask preparation stages whose cost is already subsumed by
/// ContiguousMemoryCostModel.
static void
deductOverlappingContiguousSetupStages(StageRoutePlan &plan,
                                       const StageCostTable &costTable,
                                       double contigTotalCycles) {
  bool seenGlobalMemoryStage = false;
  for (size_t idx = 0; idx < costTable.stages.size(); ++idx) {
    const LogicalStageCost &st = costTable.stages[idx];
    const StageImplementationCost *sel =
        findImplementationCost(st, plan.implementations[idx]);
    if (!sel)
      continue;
    const bool isMemoryStage =
        sel->resources.contiguousMemoryClaimed || st.workload.loadBytes > 0.0 ||
        st.workload.storeBytes > 0.0 || sel->resources.load > 1.0e-12 ||
        sel->resources.store > 1.0e-12;
    if (plan.logicalStageCycles[idx] <= 1.0e-12) {
      if (isMemoryStage)
        seenGlobalMemoryStage = true;
      continue;
    }
    if (st.model == "auto_blockify_dispatch" && sel->resources.setup > 0.0 &&
        sel->resources.compute <= 20.0 && sel->resources.load <= 1.0e-12 &&
        sel->resources.store <= 1.0e-12) {
      const double deduct =
          std::min(plan.logicalStageCycles[idx],
                   sel->resources.setup + sel->resources.issue);
      plan.logicalStageCycles[idx] =
          std::max(0.0, plan.logicalStageCycles[idx] - deduct);
      plan.totalCycles = std::max(0.0, plan.totalCycles - deduct);
    } else if (st.model == "auto_blockify_loop" &&
               plan.logicalStageCycles[idx] <= 10.0 &&
               sel->resources.load <= 1.0e-12 &&
               sel->resources.store <= 1.0e-12) {
      const double deduct = plan.logicalStageCycles[idx];
      plan.logicalStageCycles[idx] = 0.0;
      plan.totalCycles = std::max(0.0, plan.totalCycles - deduct);
    } else if ((st.model == "vector_issue" || st.model == "index_generation" ||
                (!seenGlobalMemoryStage && st.model == "predicate_mask")) &&
               !st.features.hasLoop && !st.features.hasDot &&
               !st.features.hasReduction && !st.features.hasPrefixScan &&
               !st.features.hasAtomicMemory && !st.features.hasIndirectMemory &&
               (sel->resources.compute <= 1.0e-12 ||
                (!seenGlobalMemoryStage &&
                 (sel->resources.compute <= 200.0 ||
                  (sel->resources.predicate > 1.0e-12 &&
                   plan.logicalStageCycles[idx] <= contigTotalCycles)))) &&
               (sel->resources.predicate <= 1.0e-12 ||
                !seenGlobalMemoryStage) &&
               sel->resources.reduction <= 1.0e-12 &&
               sel->resources.shuffle <= 1.0e-12 &&
               sel->resources.dot <= 1.0e-12 &&
               sel->resources.scanCompletionCycles <= 1.0e-12 &&
               sel->resources.load <= 1.0e-12 &&
               sel->resources.store <= 1.0e-12) {
      const double deduct = plan.logicalStageCycles[idx];
      plan.logicalStageCycles[idx] = 0.0;
      plan.totalCycles = std::max(0.0, plan.totalCycles - deduct);
    }
    if (isMemoryStage)
      seenGlobalMemoryStage = true;
  }
}

/// Apply route-level contiguous memory pricing: exact wave/tail HBM roofline
/// for looped contiguous stages, cross-stage run coalescing for straight-line
/// contiguous stages in the same execution domain, and setup deduplication.
static void applyContiguousMemorySchedule(StageRoutePlan &plan,
                                          const StageCostTable &costTable,
                                          int64_t logicalPrograms,
                                          int64_t schedulingSlots) {
  if (!costTable.contiguousMemoryParameters)
    return;

  const auto &cParams = *costTable.contiguousMemoryParameters;
  const int64_t gLogical = std::max<int64_t>(1, logicalPrograms);
  const int64_t pCores = std::max<int64_t>(1, schedulingSlots);
  const int64_t baseWarps = std::max<int64_t>(1, costTable.baseSimtWarpCount);

  double kernelWsBytes = 0.0;
  for (const LogicalStageCost &st : costTable.stages) {
    kernelWsBytes +=
        (st.workload.loadBytes + st.workload.storeBytes) *
        static_cast<double>(std::max<int64_t>(1, st.iterationCount)) *
        static_cast<double>(gLogical);
  }
  const int64_t kernelWsInt =
      static_cast<int64_t>(std::min(1e15, kernelWsBytes));

  int64_t contigRuns = 0;
  double contigTotalCycles = 0.0;
  bool anyColdRun = false;

  // 1) Looped contiguous stages: exact wave-by-wave (fullWaves + tailWave)
  //    HBM roofline and kernel-wide L2 residency.
  for (size_t idx = 0; idx < costTable.stages.size(); ++idx) {
    const LogicalStageCost &st = costTable.stages[idx];
    const StageImplementationCost *sel =
        findImplementationCost(st, plan.implementations[idx]);
    if (!sel || !sel->resources.contiguousMemoryClaimed ||
        sel->contiguousOps.empty())
      continue;
    if (!(st.features.hasLoop && st.iterationCount > 1))
      continue;
    if (plan.logicalStageCycles[idx] <= 1.0e-12)
      continue;

    const StageImplementation &impl = plan.implementations[idx];
    const int64_t stFactor = (impl.mode == StageMode::SIMT)
                                 ? std::max<int64_t>(1, impl.superblockFactor)
                                 : 1;
    const bool isCold = ContiguousMemoryCostModel::inferIsCold(kernelWsInt);
    anyColdRun = anyColdRun || isCold;
    auto eval = ContiguousMemoryCostModel::evaluateStageOps(
        cParams, impl.mode, sel->contiguousOps, gLogical, pCores, baseWarps,
        stFactor, st.iterationCount, /*isLoop=*/true, st.features.hasReduction,
        isCold, /*productionAutoBlockify=*/true);

    const double oldStage = plan.logicalStageCycles[idx];
    const double handoff = plan.scopeHandoffCycles[idx];
    const double reps = static_cast<double>(
        std::max<int64_t>(1, plan.runtimeStages[idx].loopIterationCount));
    const double fullBody =
        std::max(0.0, sel->totalCycles - sel->resources.setup);
    double newStage = 0.0;
    if (st.model != "rowwise_reduction" && st.model != "prefix_scan" &&
        !st.features.hasDot) {
      // totalCycles for contiguous stages already takes max(contiguous,
      // non-contiguous compute); preserve fullBody when compute dominates.
      const double nonContigWave =
          (fullBody > sel->contiguousMemoryStageCycles + 1.0e-6) ? fullBody
                                                                 : 0.0;
      newStage = handoff + std::max(eval.totalCycles, reps * nonContigWave);
    } else {
      const double nonContigWave =
          std::max(0.0, fullBody - sel->contiguousMemoryStageCycles);
      newStage = handoff + eval.totalCycles + reps * nonContigWave;
    }
    plan.logicalStageCycles[idx] = newStage;
    plan.totalCycles = std::max(0.0, plan.totalCycles - oldStage + newStage);
    ++contigRuns;
    contigTotalCycles += eval.totalCycles;
  }

  // 2) Straight-line contiguous runs: coalesce adjacent straight-line
  //    contiguous stages in the same execution domain so multi-load,
  //    same-ptr store, load+store overlap, and joint RW roofline match
  //    Layer 2 + Layer 4 + Layer 6 without per-stage startup duplication.
  const bool hasMixedModeAutoBlockify = [&]() {
    bool sawSimd = false, sawSimt = false;
    for (size_t i = 0; i < costTable.stages.size(); ++i) {
      if (costTable.stages[i].features.insideAutoBlockifyV1Loop &&
          plan.logicalStageCycles[i] > 1.0e-12) {
        if (plan.implementations[i].mode == StageMode::SIMD)
          sawSimd = true;
        else
          sawSimt = true;
      }
    }
    return sawSimd && sawSimt;
  }();

  llvm::SmallVector<size_t, 16> runIndices;
  auto isTransparentBridge = [&](size_t idx) {
    const LogicalStageCost &st = costTable.stages[idx];
    const StageImplementationCost *sel =
        findImplementationCost(st, plan.implementations[idx]);
    if (!sel || sel->resources.contiguousMemoryClaimed)
      return false;
    if (!runIndices.empty() && plan.implementations[idx].mode !=
                                   plan.implementations[runIndices.back()].mode)
      return false;
    if (st.features.hasLoop || st.features.hasDot || st.features.hasReduction ||
        st.features.hasPrefixScan || st.features.hasAtomicMemory ||
        st.features.hasIndirectMemory || st.features.synchronizationCount > 0)
      return false;
    return st.model == "vector_issue" || st.model == "index_generation" ||
           st.model == "predicate_mask" || st.model == "scalar_issue" ||
           st.model == "auto_blockify_dispatch";
  };

  const bool hasSpecializedNonContigStage =
      llvm::any_of(costTable.stages, [](const LogicalStageCost &st) {
        return st.features.hasIndirectMemory || st.features.hasDot ||
               st.features.hasPrefixScan || st.features.hasAtomicMemory ||
               (st.model == "rowwise_reduction" && !st.features.hasLoop);
      });

  auto isStraightLineContig = [&](size_t idx) {
    const LogicalStageCost &st = costTable.stages[idx];
    const StageImplementationCost *sel =
        findImplementationCost(st, plan.implementations[idx]);
    return sel && sel->resources.contiguousMemoryClaimed &&
           !sel->contiguousOps.empty() && st.iterationCount == 1 &&
           plan.logicalStageCycles[idx] > 1.0e-12;
  };

  auto flushStraightLineRun = [&]() {
    if (runIndices.empty())
      return;
    const size_t firstIdx = runIndices.front();
    const LogicalStageCost &firstStage = costTable.stages[firstIdx];
    const StageImplementation &impl = plan.implementations[firstIdx];
    const int64_t stFactor = (impl.mode == StageMode::SIMT)
                                 ? std::max<int64_t>(1, impl.superblockFactor)
                                 : 1;
    const int64_t reps =
        std::max<int64_t>(1, plan.runtimeStages[firstIdx].loopIterationCount);

    llvm::SmallVector<ContiguousOpDesc, 16> runOps;
    double oldTotal = 0.0;
    double keptNonContigTotal = 0.0;
    for (size_t idx : runIndices) {
      const StageImplementationCost *sel = findImplementationCost(
          costTable.stages[idx], plan.implementations[idx]);
      for (const auto &op : sel->contiguousOps)
        runOps.push_back(op);
      const double oldStage = plan.logicalStageCycles[idx];
      const double handoff = plan.scopeHandoffCycles[idx];
      const double stReps = static_cast<double>(
          std::max<int64_t>(1, plan.runtimeStages[idx].loopIterationCount));
      const double nonContig =
          std::max(0.0, oldStage - handoff - sel->resources.setup -
                            stReps * sel->contiguousMemoryStageCycles);
      oldTotal += oldStage;
      plan.logicalStageCycles[idx] = handoff + nonContig;
      keptNonContigTotal += plan.logicalStageCycles[idx];
    }

    const bool gridStrideBody =
        firstStage.features.insideGridStrideLoopBody && reps > 1;
    const bool autoBlockifyMultiWaveLoop =
        !gridStrideBody && !hasMixedModeAutoBlockify &&
        firstStage.features.insideAutoBlockifyV1Loop &&
        ((impl.mode == StageMode::SIMD && reps >= 4) ||
         (impl.mode == StageMode::SIMT && reps >= 2));
    const bool treatAsWaveLoop = gridStrideBody || autoBlockifyMultiWaveLoop;
    const int64_t evalPrograms =
        treatAsWaveLoop
            ? std::max<int64_t>(1, plan.runtimePhysicalProgramCount * stFactor)
            : gLogical;
    const int64_t evalIters = treatAsWaveLoop ? reps : 1;
    const bool evalIsLoop = treatAsWaveLoop;
    int64_t runTotalBytes = 0;
    for (const auto &op : runOps)
      runTotalBytes += op.bytes;
    const bool tinyHelperInSpecializedKernel =
        hasSpecializedNonContigStage && !evalIsLoop && runTotalBytes <= 4096;
    const bool isCold =
        tinyHelperInSpecializedKernel
            ? false
            : ContiguousMemoryCostModel::inferIsCold(kernelWsInt);
    anyColdRun = anyColdRun || isCold;

    auto eval = ContiguousMemoryCostModel::evaluateStageOps(
        cParams, impl.mode, runOps, evalPrograms, pCores, baseWarps, stFactor,
        evalIters, evalIsLoop, /*hasReduction=*/false, isCold,
        /*productionAutoBlockify=*/true,
        /*multiWaveHint=*/(gLogical >= 2 * pCores));

    plan.logicalStageCycles[firstIdx] += eval.totalCycles;
    plan.totalCycles = std::max(0.0, plan.totalCycles - oldTotal +
                                         keptNonContigTotal + eval.totalCycles);
    ++contigRuns;
    contigTotalCycles += eval.totalCycles;
    runIndices.clear();
  };

  for (size_t idx = 0; idx < costTable.stages.size(); ++idx) {
    if (isStraightLineContig(idx)) {
      if (!runIndices.empty()) {
        const size_t prev = runIndices.back();
        const auto &pImpl = plan.implementations[prev];
        const auto &cImpl = plan.implementations[idx];
        const auto &pStage = costTable.stages[prev];
        const auto &cStage = costTable.stages[idx];
        const bool sameDomain =
            pImpl.mode == cImpl.mode &&
            pImpl.superblockFactor == cImpl.superblockFactor &&
            pImpl.localScope == cImpl.localScope &&
            pStage.features.insideAutoBlockifyV1Loop ==
                cStage.features.insideAutoBlockifyV1Loop &&
            pStage.features.insideGridStrideLoopBody ==
                cStage.features.insideGridStrideLoopBody &&
            plan.runtimeStages[prev].loopIterationCount ==
                plan.runtimeStages[idx].loopIterationCount;
        if (!sameDomain)
          flushStraightLineRun();
      }
      runIndices.push_back(idx);
    } else if (!runIndices.empty() && isTransparentBridge(idx)) {
      continue;
    } else {
      flushStraightLineRun();
    }
  }
  flushStraightLineRun();

  if (contigRuns <= 0)
    return;

  deductOverlappingContiguousSetupStages(plan, costTable, contigTotalCycles);

  bool hasUnclaimedGlobalMemoryStage = false;
  for (size_t idx = 0; idx < costTable.stages.size(); ++idx) {
    const LogicalStageCost &st = costTable.stages[idx];
    const StageImplementationCost *sel =
        findImplementationCost(st, plan.implementations[idx]);
    if (!sel || plan.logicalStageCycles[idx] <= 1.0e-12)
      continue;
    if (!sel->resources.contiguousMemoryClaimed &&
        (st.workload.loadBytes > 0.0 || st.workload.storeBytes > 0.0 ||
         st.model == "scalar_store" || st.model == "scalar_load")) {
      hasUnclaimedGlobalMemoryStage = true;
      break;
    }
  }
  setDiagnostics(
      plan, {{"contiguous_memory_v2_applied", true},
             {"contiguous_memory_v2_owns_boundary",
              !hasSpecializedNonContigStage && !hasUnclaimedGlobalMemoryStage},
             {"contiguous_memory_v2_is_cold", anyColdRun},
             {"contiguous_memory_v2_runs", contigRuns},
             {"contiguous_memory_v2_total_system_cycles", contigTotalCycles}});
}

/// Apply route-level strided memory pricing: exact wave/tail HBM L128*128B
/// roofline, SIMD 1D multi-core contention, SuperBlock F packing, and kernel-
/// wide L2 cold/hot classification for all claimed strided stages.
static void applyStridedMemorySchedule(StageRoutePlan &plan,
                                       const StageCostTable &costTable,
                                       int64_t logicalPrograms,
                                       int64_t schedulingSlots) {
  if (!costTable.stridedMemoryParameters)
    return;

  const auto &sParams = *costTable.stridedMemoryParameters;
  const int64_t gLogical = std::max<int64_t>(1, logicalPrograms);
  const int64_t pCores = std::max<int64_t>(1, schedulingSlots);
  const int64_t baseWarps = std::max<int64_t>(1, costTable.baseSimtWarpCount);

  double kernelWsBytes = 0.0;
  bool hasCold1DLd = false;
  bool hasCold1DSt = false;
  double maxCold1DIsb = 0.0;
  for (size_t idx = 0; idx < costTable.stages.size(); ++idx) {
    const LogicalStageCost &st = costTable.stages[idx];
    double stageFootprint = st.workload.loadBytes + st.workload.storeBytes;
    const StageImplementationCost *sel =
        findImplementationCost(st, plan.implementations[idx]);
    if (sel && sel->resources.stridedMemoryClaimed &&
        !sel->stridedOps.empty()) {
      double stridedFootprint = 0.0;
      for (const auto &op : sel->stridedOps) {
        stridedFootprint +=
            StridedMemoryCostModel::estimateOpFootprintBytes(op);
        if (op.kind == StridedOpKind::ElemStrided1D) {
          const int64_t eb = std::max<int64_t>(1, (op.elementBits + 7) / 8);
          const double isb =
              static_cast<double>(std::max<int64_t>(1, op.S) * eb);
          if (op.isStore)
            hasCold1DSt = true;
          else
            hasCold1DLd = true;
          maxCold1DIsb = std::max(maxCold1DIsb, isb);
        }
      }
      stageFootprint = std::max(stageFootprint, stridedFootprint);
    }
    kernelWsBytes +=
        stageFootprint *
        static_cast<double>(std::max<int64_t>(1, st.iterationCount)) *
        static_cast<double>(gLogical);
  }
  const int64_t kernelWsInt =
      static_cast<int64_t>(std::min(1e15, kernelWsBytes));
  const bool isCold = StridedMemoryCostModel::inferIsCold(sParams, kernelWsInt);

  const bool kernelHasUserLoop =
      llvm::any_of(costTable.stages, [](const LogicalStageCost &st) {
        return st.model != "auto_blockify_loop" &&
               (st.features.hasLoop || st.iterationCount > 1);
      });

  // Calibrated 1650 MHz hardware cliff: multi-op cold 1D strided Read+Write
  // kernels with isb >= 128B hit L2/MSHR RW contention when active warps per
  // core reach >= 32 (W * F >= 32, e.g. GDN_7/8/9 at W=4, F=8 or W=8, F=4).
  auto applyCold1DRwCliff = [&](double evalCycles, StageMode mode,
                                int64_t stFactor) {
    if (isCold && mode == StageMode::SIMT && hasCold1DLd && hasCold1DSt &&
        maxCold1DIsb >= 128.0) {
      const int64_t totalWarps = baseWarps * stFactor;
      if (totalWarps >= 32) {
        const double warpScale = static_cast<double>(totalWarps) / 32.0;
        const double isbLog2 = std::log2(maxCold1DIsb / 128.0);
        const double cliffMult =
            1.0 + (sParams.system.simtCold1DRwWf32BasePenalty +
                   sParams.system.simtCold1DRwWf32SlopePerLog2Isb * isbLog2) *
                      warpScale;
        evalCycles *= cliffMult;
      }
    }
    return evalCycles;
  };

  auto computeNonStridedWave = [](const LogicalStageCost &st,
                                  const StageImplementationCost *sel) {
    const double fullBody =
        std::max(0.0, sel->totalCycles - sel->resources.setup);
    // Only let non-memory compute override stridedMemory when genuine ALU/dot/
    // reduction compute dominates (never uncalibrated SIMT F>1 address issue).
    const double computePerWave =
        static_cast<double>(std::max<int64_t>(1, st.iterationCount)) *
        (sel->resources.compute + sel->resources.dot +
         sel->resources.reduction + sel->resources.shuffle);
    return (fullBody > sel->stridedMemoryStageCycles + 1.0e-6 &&
            computePerWave > sel->stridedMemoryStageCycles * 0.5)
               ? fullBody
               : 0.0;
  };

  int64_t stridedStages = 0;
  double stridedTotalCycles = 0.0;

  if (!kernelHasUserLoop) {
    // Pure straight-line kernel: coalesce same-domain strided stages into a
    // single evaluateStageOps(mergedOps) call so waveFill, waveDispatch, and
    // joint R+W roofline/overlap are not duplicated across split stages.
    struct StraightLineGroup {
      StageMode mode;
      int64_t stFactor;
      bool localScope;
      llvm::SmallVector<size_t, 4> indices;
    };
    llvm::SmallVector<StraightLineGroup, 4> groups;
    for (size_t idx = 0; idx < costTable.stages.size(); ++idx) {
      const LogicalStageCost &st = costTable.stages[idx];
      const StageImplementationCost *sel =
          findImplementationCost(st, plan.implementations[idx]);
      if (!sel || !sel->resources.stridedMemoryClaimed ||
          sel->stridedOps.empty())
        continue;
      if (plan.logicalStageCycles[idx] <= 1.0e-12)
        continue;
      const StageImplementation &impl = plan.implementations[idx];
      const int64_t stFactor = (impl.mode == StageMode::SIMT)
                                   ? std::max<int64_t>(1, impl.superblockFactor)
                                   : 1;
      auto *existing = llvm::find_if(groups, [&](const StraightLineGroup &g) {
        return g.mode == impl.mode && g.stFactor == stFactor &&
               g.localScope == impl.localScope;
      });
      if (existing != groups.end()) {
        existing->indices.push_back(idx);
      } else {
        StraightLineGroup g{impl.mode, stFactor, impl.localScope, {idx}};
        groups.push_back(std::move(g));
      }
    }

    for (const StraightLineGroup &group : groups) {
      llvm::SmallVector<StridedOpDesc, 16> mergedOps;
      bool hasLoopAccum = false;
      double oldTotal = 0.0;
      double nonStridedTotal = 0.0;
      for (size_t idx : group.indices) {
        const LogicalStageCost &st = costTable.stages[idx];
        const StageImplementationCost *sel =
            findImplementationCost(st, plan.implementations[idx]);
        for (const auto &op : sel->stridedOps)
          mergedOps.push_back(op);
        hasLoopAccum = hasLoopAccum || sel->stridedHasLoopAccum;
        oldTotal += plan.logicalStageCycles[idx];
        const double reps = static_cast<double>(
            std::max<int64_t>(1, plan.runtimeStages[idx].loopIterationCount));
        nonStridedTotal += reps * computeNonStridedWave(st, sel);
      }

      auto eval = StridedMemoryCostModel::evaluateStageOps(
          sParams, group.mode, mergedOps, gLogical, pCores, baseWarps,
          group.stFactor, /*kIters=*/1, /*isLoop=*/false, isCold, hasLoopAccum);
      const double evalTotalCycles =
          applyCold1DRwCliff(eval.totalCycles, group.mode, group.stFactor);
      const double bodyCycles = std::max(evalTotalCycles, nonStridedTotal);

      double newTotal = 0.0;
      for (size_t gi = 0; gi < group.indices.size(); ++gi) {
        const size_t idx = group.indices[gi];
        const double handoff = plan.scopeHandoffCycles[idx];
        const double stNew = handoff + (gi == 0 ? bodyCycles : 0.0);
        plan.logicalStageCycles[idx] = stNew;
        newTotal += stNew;
      }
      plan.totalCycles = std::max(0.0, plan.totalCycles - oldTotal + newTotal);
      stridedStages += static_cast<int64_t>(group.indices.size());
      stridedTotalCycles += evalTotalCycles;
    }
  } else {
    for (size_t idx = 0; idx < costTable.stages.size(); ++idx) {
      const LogicalStageCost &st = costTable.stages[idx];
      const StageImplementationCost *sel =
          findImplementationCost(st, plan.implementations[idx]);
      if (!sel || !sel->resources.stridedMemoryClaimed ||
          sel->stridedOps.empty())
        continue;
      if (plan.logicalStageCycles[idx] <= 1.0e-12)
        continue;

      const StageImplementation &impl = plan.implementations[idx];
      const int64_t stFactor = (impl.mode == StageMode::SIMT)
                                   ? std::max<int64_t>(1, impl.superblockFactor)
                                   : 1;
      const bool isLoop = st.features.hasLoop && st.iterationCount > 1;
      auto eval = StridedMemoryCostModel::evaluateStageOps(
          sParams, impl.mode, sel->stridedOps, gLogical, pCores, baseWarps,
          stFactor, std::max<int64_t>(1, st.iterationCount), isLoop, isCold,
          sel->stridedHasLoopAccum);
      const double evalTotalCycles =
          applyCold1DRwCliff(eval.totalCycles, impl.mode, stFactor);

      const double oldStage = plan.logicalStageCycles[idx];
      const double handoff = plan.scopeHandoffCycles[idx];
      const double reps = static_cast<double>(
          std::max<int64_t>(1, plan.runtimeStages[idx].loopIterationCount));
      const double nonStridedWave = computeNonStridedWave(st, sel);
      const double newStage =
          handoff + std::max(evalTotalCycles, reps * nonStridedWave);
      plan.logicalStageCycles[idx] = newStage;
      plan.totalCycles = std::max(0.0, plan.totalCycles - oldStage + newStage);
      ++stridedStages;
      stridedTotalCycles += evalTotalCycles;
    }
  }

  if (stridedStages == 0)
    return;

  // Deduct overlapping pure-setup stages (e.g. index generation) already
  // absorbed inside strided stage body, identical to contiguous scheduling.
  deductOverlappingContiguousSetupStages(plan, costTable, stridedTotalCycles);

  // In pure straight-line multi-wave strided kernels (e.g. GDN), tiny (<=16B)
  // cached scalar loads (LDG.C / scalar-core LD) and posted scalar stores
  // (STG.C / ST_DEV) execute in parallel with the strided MTE/LDG pipeline.
  if (!kernelHasUserLoop && gLogical > pCores && stridedTotalCycles > 0.0) {
    double scalarOverlapBudget = stridedTotalCycles;
    for (size_t idx = 0; idx < costTable.stages.size(); ++idx) {
      if (scalarOverlapBudget <= 1.0e-12)
        break;
      const LogicalStageCost &st = costTable.stages[idx];
      const StageImplementationCost *sel =
          findImplementationCost(st, plan.implementations[idx]);
      if (!sel || plan.logicalStageCycles[idx] <= 1.0e-12)
        continue;
      if (sel->resources.stridedMemoryClaimed ||
          sel->resources.contiguousMemoryClaimed)
        continue;
      if (st.model != "scalar_load" && st.model != "scalar_store")
        continue;
      if (st.features.hasLoop || st.iterationCount > 1 || st.features.hasDot ||
          st.features.hasReduction || st.features.hasPrefixScan ||
          st.features.hasAtomicMemory || st.features.hasIndirectMemory)
        continue;
      if ((st.workload.loadBytes + st.workload.storeBytes) > 16.0)
        continue;
      if (plan.scopeHandoffCycles[idx] > 1.0e-12)
        continue;
      const double body = plan.logicalStageCycles[idx];
      const double deduct = std::min(body, scalarOverlapBudget);
      plan.logicalStageCycles[idx] = std::max(0.0, body - deduct);
      plan.totalCycles = std::max(0.0, plan.totalCycles - deduct);
      scalarOverlapBudget = std::max(0.0, scalarOverlapBudget - deduct);
    }
  }

  bool hasUnclaimedGlobalMemoryStage = false;
  for (size_t idx = 0; idx < costTable.stages.size(); ++idx) {
    const LogicalStageCost &st = costTable.stages[idx];
    const StageImplementationCost *sel =
        findImplementationCost(st, plan.implementations[idx]);
    if (!sel || plan.logicalStageCycles[idx] <= 1.0e-12)
      continue;
    if (!sel->resources.stridedMemoryClaimed &&
        !sel->resources.contiguousMemoryClaimed &&
        (st.workload.loadBytes > 0.0 || st.workload.storeBytes > 0.0 ||
         st.model == "scalar_store" || st.model == "scalar_load")) {
      hasUnclaimedGlobalMemoryStage = true;
      break;
    }
  }
  setDiagnostics(
      plan,
      {{"strided_memory_v1_applied", true},
       {"strided_memory_v1_owns_boundary", !hasUnclaimedGlobalMemoryStage},
       {"strided_memory_v1_is_cold", isCold},
       {"strided_memory_v1_stages", stridedStages},
       {"strided_memory_v1_total_system_cycles", stridedTotalCycles}});
}

/// Compose one-group Stage costs according to the schedule that the backend
/// actually materializes on the most-loaded scheduling slot.
///
/// AutoBlockify first assigns Q=ceil(P/C) logical programs to that slot.
// One FP32 add between two flat loads and one flat store can overlap the
// following AutoBlockify iteration with the current iteration's store.
static std::optional<double>
directSimdAddIterationCycles(const StageCostTable &table) {
  if (table.simdIndependentLoadGroupBytesPerCycle <= 0.0)
    return std::nullopt;
  int64_t elements = 0;
  int64_t loads = 0;
  int64_t stores = 0;
  double adds = 0.0;
  for (const LogicalStageCost &stage : table.stages) {
    if (stage.features.hasPrefixScan || stage.features.hasReduction ||
        stage.features.hasIndirectMemory || stage.features.hasAtomicMemory ||
        stage.model == "independent_pipelined_loop" ||
        stage.workload.scalarLoadCount > 0.0 ||
        stage.workload.scalarStoreCount > 0.0)
      return std::nullopt;
    for (const auto &entry : stage.workload.operationCounts) {
      const llvm::StringRef op = entry.getKey();
      if (op != "f32.add" && op != "generic.issue" &&
          op != "simd.folded_flat_address" && op != "urem" &&
          op != "fp32.saturated.arith.addi" &&
          op != "fp32.saturated.arith.muli" &&
          op != "fp32.saturated.arith.ceildivui" &&
          op != "fp32.saturated.arith.minui" &&
          op != "fp32.saturated.arith.divui")
        return std::nullopt;
    }
    for (const StageMemoryAccess &access : stage.workload.memoryAccesses) {
      const int64_t width = access.provenContiguousElements();
      if (!stage.features.insideAutoBlockifyV1Loop ||
          access.elementBits != 32 || access.effectiveRank() != 1 ||
          access.count != 1.0 || !access.isFlatContiguous() || width <= 0 ||
          (elements > 0 && elements != width))
        return std::nullopt;
      elements = width;
      if (access.store) {
        ++stores;
        if (auto it = stage.workload.operationCounts.find("f32.add");
            it != stage.workload.operationCounts.end())
          for (const auto &[extent, count] : it->second)
            if (extent == width)
              adds += count;
      } else {
        ++loads;
      }
    }
  }
  if (loads != 2 || stores != 1 || adds != 1.0)
    return std::nullopt;
  const double loadBytes = static_cast<double>(elements) * loads * 4.0;
  return table.simdIndependentLoadGroupIterationStartupCycles +
         loadBytes / table.simdIndependentLoadGroupBytesPerCycle;
}

static bool applyRuntimeSchedule(StageRoutePlan &plan,
                                 const StageCostTable &costTable,
                                 const ScopeHandoffCost &scopeHandoff) {
  bool usesCubeExecution = false;
  for (size_t index = 0;
       index < costTable.stages.size() && index < plan.implementations.size();
       ++index)
    usesCubeExecution |= costTable.stages[index].features.hasDot &&
                         plan.implementations[index].mode == StageMode::SIMD;
  const int64_t vectorCores = costTable.physicalCoreCountHint;
  const int64_t aiCores = costTable.physicalAiCoreCountHint > 0
                              ? costTable.physicalAiCoreCountHint
                              : vectorCores;
  const bool usesAiSchedule = usesCubeExecution;
  const int64_t schedulingSlots = usesAiSchedule ? aiCores : vectorCores;
  const int64_t launchCores = usesCubeExecution ? aiCores : vectorCores;
  if (costTable.logicalProgramCountHint <= 0 || schedulingSlots <= 0 ||
      launchCores <= 0)
    return true;
  if (plan.logicalStageCycles.size() != costTable.stages.size() ||
      plan.scopeHandoffCycles.size() != costTable.stages.size() ||
      plan.implementations.size() != costTable.stages.size())
    return false;

  plan.runtimeStages.assign(costTable.stages.size(), {});

  const int64_t logicalPrograms = costTable.logicalProgramCountHint;
  const int64_t factor = std::max<int64_t>(1, plan.routeSuperblockFactor);
  const RuntimeSchedule parentSchedule =
      makeRuntimeSchedule(logicalPrograms, schedulingSlots, factor);
  const int64_t programsPerSchedulingSlot = parentSchedule.programsPerSlot;
  const int64_t fullGroups = parentSchedule.fullGroups;
  const int64_t tailPrograms = parentSchedule.tailPrograms;
  const int64_t wholeKernelGroupIterations = parentSchedule.wholeIterations;
  const int64_t mixedLoopIterations = parentSchedule.mixedIterations;

  // A pure-SIMT SuperBlock requires at least one complete F-wide group on the
  // most-loaded parent slot.  A masked tail with Q<F executes no aggregated
  // logical-program work; admitting it lets an uncalibrated wide-tail body win
  // even though the backend reports an effective runtime factor of one.
  // Keep ContiguousMemoryCostModel / StridedMemoryCostModel factor plans
  // exported for explicit F>1 evaluation (auto selection still excludes
  // runtimeFullGroupCount == 0).
  bool hasClaimedDirectMemory = false;
  for (size_t idx = 0;
       idx < costTable.stages.size() && idx < plan.implementations.size();
       ++idx) {
    const StageImplementationCost *sel = findImplementationCost(
        costTable.stages[idx], plan.implementations[idx]);
    if (sel && (sel->resources.stridedMemoryClaimed ||
                sel->resources.contiguousMemoryClaimed)) {
      hasClaimedDirectMemory = true;
      break;
    }
  }
  if (plan.candidate == StageKernelRouteKind::AllSIMT && factor > 1 &&
      fullGroups == 0 && !hasClaimedDirectMemory)
    return false;

  // SuperBlock changes the number of logical programs executed by each
  // parent block; it does not divide the NPUIR V1 launch block count.  The
  // runtime launches one parent block per active scheduling slot and advances
  // that block through any remaining groups.
  plan.runtimePhysicalProgramCount = std::min(logicalPrograms, launchCores);
  plan.runtimeSchedulingSlotCount = std::min(logicalPrograms, schedulingSlots);
  plan.runtimeLogicalProgramsPerSchedulingSlot = programsPerSchedulingSlot;
  plan.runtimeFullGroupCount = fullGroups;
  plan.runtimeTailProgramCount = tailPrograms;
  switch (plan.candidate) {
  case StageKernelRouteKind::AllSIMD:
    plan.runtimeLoopIterationCount = programsPerSchedulingSlot;
    break;
  case StageKernelRouteKind::AllSIMT:
    plan.runtimeLoopIterationCount = wholeKernelGroupIterations;
    break;
  case StageKernelRouteKind::Mixed:
    plan.runtimeLoopIterationCount = mixedLoopIterations;
    break;
  }

  const bool hasV1Schedule =
      llvm::any_of(costTable.stages, [](const LogicalStageCost &stage) {
        return stage.model == "auto_blockify_dispatch" ||
               stage.model == "auto_blockify_loop";
      });

  const bool hasGridStrideLoop =
      llvm::any_of(costTable.stages, [](const LogicalStageCost &stage) {
        return stage.features.isGridStrideLoopShell;
      });
  const bool priceParentClasses =
      hasV1Schedule && !hasGridStrideLoop && !usesCubeExecution &&
      plan.candidate == StageKernelRouteKind::AllSIMD && factor == 1 &&
      programsPerSchedulingSlot > 1 &&
      llvm::none_of(costTable.stages, [](const LogicalStageCost &stage) {
        const auto &f = stage.features;
        return f.hasPrefixScan || f.hasReduction || f.hasIndirectMemory ||
               f.hasAtomicMemory || stage.model == "independent_pipelined_loop";
      });
  if (priceParentClasses) {
    plan.fullPhysicalParentCount = logicalPrograms / programsPerSchedulingSlot;
    plan.partialPhysicalParentPrograms =
        logicalPrograms % programsPerSchedulingSlot;
  }
  std::vector<double> unscaledStageCycles = plan.logicalStageCycles;
  std::vector<double> unscaledHandoffCycles = plan.scopeHandoffCycles;
  plan.totalCycles = 0.0;

  // A Mixed CV executable has one shared logical-program owner: the AIC MIX
  // parent loop.
  const RuntimeSchedule perStageSchedule = makeRuntimeSchedule(
      logicalPrograms, usesCubeExecution ? aiCores : vectorCores, factor);

  for (size_t index = 0; index < costTable.stages.size(); ++index) {
    const LogicalStageCost &stage = costTable.stages[index];
    const StageImplementationCost *selected =
        findImplementationCost(stage, plan.implementations[index]);
    if (!selected)
      return false;
    plan.diagnostic<double>("indirect_load_group_startup_system_cycles") =
        std::max(plan.diagnostic<double>(
                     "indirect_load_group_startup_system_cycles"),
                 selected->resources.indirectLoadGroupStartup);
    plan.diagnostic<double>("grid_stride_startup_system_cycles") =
        std::max(plan.diagnostic<double>("grid_stride_startup_system_cycles"),
                 selected->resources.gridStrideStartup);
    const double setup = selected->resources.setup;
    double fullBody = std::max(0.0, unscaledStageCycles[index] - setup -
                                        unscaledHandoffCycles[index]);
    if (plan.candidate == StageKernelRouteKind::AllSIMD &&
        plan.runtimePhysicalProgramCount == 1 &&
        stage.model == "atomic_memory" &&
        selected->resources.hasSinglePhysicalProgramAtomicRate) {
      const double adjustment =
          static_cast<double>(std::max<int64_t>(1, stage.iterationCount)) *
          (selected->resources.singlePhysicalProgramAtomic -
           selected->resources.atomic);
      fullBody = std::max(0.0, fullBody + adjustment);
      plan.diagnostic<bool>("single_physical_program_atomic_rate_applied") =
          true;
      plan.diagnostic<double>(
          "single_physical_program_atomic_adjustment_system_cycles") +=
          adjustment;
    }
    double scaledStageCycles = unscaledStageCycles[index];
    double scaledHandoffCycles = unscaledHandoffCycles[index];

    const bool isScheduleShell = stage.model == "auto_blockify_dispatch" ||
                                 stage.model == "auto_blockify_loop";
    const RuntimeSchedule &schedule =
        isScheduleShell ? parentSchedule : perStageSchedule;
    if (plan.candidate == StageKernelRouteKind::AllSIMD && hasV1Schedule &&
        stage.features.insideAutoBlockifyV1Loop &&
        stage.model == "rowwise_reduction" &&
        selected->resources.irregularFullPhysicalMaterialization >
            selected->resources.irregularPhysicalMaterialization + 1.0e-9 &&
        costTable.simdIrregularTileLargeWorkingSetFullPhysicalMinimumBytes >
            0 &&
        costTable.logicalProgramCountHint > 0) {
      const double bytesPerIteration =
          workingSetBytesPerIteration(stage.workload);
      const double workingSetBytes =
          bytesPerIteration *
          static_cast<double>(std::max<int64_t>(1, stage.iterationCount)) *
          static_cast<double>(costTable.logicalProgramCountHint);
      if (workingSetBytes >=
          static_cast<double>(
              costTable
                  .simdIrregularTileLargeWorkingSetFullPhysicalMinimumBytes)) {
        const double count =
            static_cast<double>(std::max<int64_t>(1, stage.iterationCount));
        const double currentBodyPerIteration = fullBody / count;
        const auto &r = selected->resources;
        const double fullPhysicalVectorCandidate =
            r.load + r.continuousLoadGroup + r.predicate +
            std::max(r.compute + r.dot, r.reduction + r.shuffle) +
            r.irregularFullPhysicalMaterialization +
            r.irregularTailMaterialization;
        const double fullPhysicalBodyPerIteration =
            std::max(currentBodyPerIteration, fullPhysicalVectorCandidate);
        const double bodyAdjustment =
            count * (fullPhysicalBodyPerIteration - currentBodyPerIteration);
        if (bodyAdjustment > 1.0e-9) {
          fullBody += bodyAdjustment;
          plan.diagnostic<bool>(
              "large_simd_irregular_tile_working_set_applied") = true;
          plan.diagnostic<double>(
              "large_simd_irregular_tile_working_set_bytes") =
              std::max(plan.diagnostic<double>(
                           "large_simd_irregular_tile_working_set_bytes"),
                       workingSetBytes);
          plan.diagnostic<double>(
              "large_simd_irregular_tile_adjustment_system_cycles") +=
              static_cast<double>(schedule.programsPerSlot) * bodyAdjustment;
          plan.diagnostic<std::string>("large_simd_irregular_tile_evidence") =
              costTable.simdIrregularTileCompletionEvidence;
        }
      }
    }
    // A factor-F main iteration and an F1 tail use different implementation
    // records.
    auto getTailCosts =
        [&]() -> std::optional<std::tuple<double, double, double>> {
      if (schedule.tailPrograms == 0 || factor == 1)
        return std::nullopt;
      StageImplementation tailImplementation = plan.implementations[index];
      tailImplementation.superblockFactor = 1;
      const StageImplementationCost *tail =
          findImplementationCost(stage, tailImplementation);
      if (!tail)
        return std::nullopt;
      double tailUnitCycles = 0.0;
      if (tailImplementation.mode == StageMode::SIMT &&
          tailImplementation.localScope)
        tailUnitCycles = mixedEquivalentStageCost(stage, *tail, scopeHandoff);
      else
        tailUnitCycles = mixedBaseStageCost(stage, *tail, 1);
      const double tailUnitHandoff =
          tailUnitCycles - mixedBodyStageCost(stage, *tail, 1, scopeHandoff);
      return std::make_tuple(tailUnitCycles, tailUnitHandoff,
                             tail->resources.setup);
    };
    const bool localSimtScope =
        plan.candidate == StageKernelRouteKind::Mixed &&
        plan.implementations[index].mode == StageMode::SIMT &&
        plan.implementations[index].localScope && stage.localSimtMaterializable;
    const bool stageUsesAiSchedule = usesCubeExecution;
    StageRuntimeSchedule &runtime = plan.runtimeStages[index];
    runtime.schedulingSlotCount = schedule.slots;
    runtime.logicalProgramsPerSchedulingSlot = schedule.programsPerSlot;
    runtime.fullGroupCount = schedule.fullGroups;
    runtime.tailProgramCount = schedule.tailPrograms;
    if (localSimtScope)
      runtime.executionDomain = "aiv_local_scope";
    else if (stageUsesAiSchedule)
      runtime.executionDomain = "aic_parent";
    else if (plan.candidate == StageKernelRouteKind::AllSIMT)
      runtime.executionDomain = "aiv_whole_kernel";
    else
      runtime.executionDomain = "aiv_vector";
    if (factor == 1 || schedule.tailPrograms == 0)
      runtime.tailMode = factor == 1 ? "factor1" : "factorF_only";
    else if (localSimtScope)
      runtime.tailMode = "factorF_plus_factor1_tail";
    else if (plan.candidate == StageKernelRouteKind::AllSIMT)
      runtime.tailMode = "factorF_predicated_tail";
    else
      runtime.tailMode = "factorF_body_plus_factor1_tail";
    if (plan.candidate == StageKernelRouteKind::AllSIMD)
      runtime.loopIterationCount = schedule.programsPerSlot;
    else if (plan.candidate == StageKernelRouteKind::AllSIMT)
      runtime.loopIterationCount = schedule.wholeIterations;
    else
      runtime.loopIterationCount =
          (plan.implementations[index].mode == StageMode::SIMT &&
           plan.implementations[index].localScope)
              ? schedule.mixedIterations
              : schedule.programsPerSlot;

    if (!hasV1Schedule) {
      if (plan.candidate == StageKernelRouteKind::Mixed &&
          plan.implementations[index].mode == StageMode::SIMT &&
          plan.implementations[index].localScope) {
        double tailUnitCycles = selected->totalCycles;
        double tailUnitHandoff = 0.0;
        double tailSetup = selected->resources.setup;
        if (auto tail = getTailCosts()) {
          tailUnitCycles = std::get<0>(*tail);
          tailUnitHandoff = std::get<1>(*tail);
          tailSetup = std::get<2>(*tail);
        } else if (schedule.tailPrograms > 0) {
          return false;
        }
        const double tailBody =
            std::max(0.0, tailUnitCycles - tailSetup - tailUnitHandoff);
        scaledStageCycles = setup + schedule.fullGroups * fullBody +
                            schedule.tailPrograms * tailBody;
        scaledHandoffCycles =
            schedule.fullGroups * unscaledHandoffCycles[index] +
            schedule.tailPrograms * tailUnitHandoff;
      } else {
        // With no V1 scheduling shell there is no factor-F cloning to model.
        const int64_t repetitions =
            plan.candidate == StageKernelRouteKind::AllSIMT
                ? schedule.wholeIterations
                : schedule.programsPerSlot;
        scaledStageCycles = setup + repetitions * fullBody;
        if (plan.candidate == StageKernelRouteKind::AllSIMT)
          scaledStageCycles =
              std::max(setup, scaledStageCycles -
                                  genericPredicatedDotTailCredit(
                                      stage, *selected, schedule.tailPrograms) -
                                  computePredicatedRecurrenceTailCredit(
                                      stage, *selected, schedule.tailPrograms));
        scaledHandoffCycles *= repetitions;
      }
    } else if (stage.model == "auto_blockify_loop") {
      const int64_t repetitions =
          plan.candidate == StageKernelRouteKind::AllSIMD
              ? programsPerSchedulingSlot
          : plan.candidate == StageKernelRouteKind::AllSIMT
              ? wholeKernelGroupIterations
              : mixedLoopIterations;
      scaledStageCycles = setup + repetitions * fullBody;
      scaledHandoffCycles *= repetitions;
    } else if (stage.features.insideAutoBlockifyV1Loop) {
      if (plan.candidate == StageKernelRouteKind::AllSIMD) {
        scaledStageCycles = setup + schedule.programsPerSlot * fullBody;
        scaledHandoffCycles *= schedule.programsPerSlot;
      } else if (plan.candidate == StageKernelRouteKind::AllSIMT) {
        const auto &tailBodies = selected->predicatedTailBodyCycles;
        if (schedule.tailPrograms > 0 &&
            static_cast<size_t>(schedule.tailPrograms) <= tailBodies.size()) {
          scaledStageCycles = setup + schedule.fullGroups * fullBody +
                              tailBodies[schedule.tailPrograms - 1];
        } else {
          scaledStageCycles = setup + schedule.wholeIterations * fullBody;
          scaledStageCycles =
              std::max(setup, scaledStageCycles -
                                  genericPredicatedDotTailCredit(
                                      stage, *selected, schedule.tailPrograms) -
                                  computePredicatedRecurrenceTailCredit(
                                      stage, *selected, schedule.tailPrograms));
        }
        scaledHandoffCycles *= schedule.wholeIterations;
      } else {
        double tailUnitCycles = selected->totalCycles;
        double tailUnitHandoff = 0.0;
        double tailSetup = selected->resources.setup;
        if (auto tail = getTailCosts()) {
          tailUnitCycles = std::get<0>(*tail);
          tailUnitHandoff = std::get<1>(*tail);
          tailSetup = std::get<2>(*tail);
        } else if (tailPrograms > 0) {
          return false;
        }
        const double tailBody =
            std::max(0.0, tailUnitCycles - tailSetup - tailUnitHandoff);
        scaledStageCycles = setup + schedule.fullGroups * fullBody +
                            schedule.tailPrograms * tailBody;
        scaledHandoffCycles =
            schedule.fullGroups * unscaledHandoffCycles[index] +
            schedule.tailPrograms * tailUnitHandoff;
      }
    }

    if (hasGridStrideLoop &&
        simdScanOwnsDirectMemoryStage(costTable, plan, index)) {
      plan.diagnostic<bool>("grid_stride_simd_scan_memory_ownership_applied") =
          true;
      plan.diagnostic<double>(
          "grid_stride_simd_scan_memory_ownership_system_cycles") +=
          std::max(0.0, scaledStageCycles - setup);
      scaledStageCycles = setup;
    }
    if (priceParentClasses && (stage.features.insideAutoBlockifyV1Loop ||
                               stage.model == "auto_blockify_loop"))
      plan.cyclesPerLogicalProgram += fullBody + unscaledHandoffCycles[index];
    if (stage.model == "loop_carried_recurrence" &&
        (plan.candidate == StageKernelRouteKind::AllSIMD ||
         plan.candidate == StageKernelRouteKind::AllSIMT)) {
      const int64_t llcReps = plan.candidate == StageKernelRouteKind::AllSIMD
                                  ? schedule.programsPerSlot
                                  : schedule.wholeIterations;
      scaledStageCycles += computeRecurrenceLlcMissPenalty(
          costTable, stage, *selected, schedule.slots, llcReps);
    }
    scaledStageCycles += scaledHandoffCycles;
    plan.logicalStageCycles[index] = scaledStageCycles;
    plan.scopeHandoffCycles[index] = scaledHandoffCycles;
    plan.totalCycles += scaledStageCycles;
  }
  if (hasV1Schedule && !hasGridStrideLoop && !usesCubeExecution &&
      plan.candidate == StageKernelRouteKind::AllSIMD && factor == 1 &&
      plan.runtimePhysicalProgramCount == vectorCores &&
      programsPerSchedulingSlot <= 2) {
    if (auto iterationCycles = directSimdAddIterationCycles(costTable)) {
      plan.diagnostic<bool>("direct_simd_add_pipeline_applied") = true;
      if (priceParentClasses &&
          plan.cyclesPerLogicalProgram > *iterationCycles) {
        const double creditRatio =
            1.0 - *iterationCycles / plan.cyclesPerLogicalProgram;
        for (size_t index = 0; index < costTable.stages.size(); ++index) {
          if (!costTable.stages[index].features.insideAutoBlockifyV1Loop)
            continue;
          const double repeatedCycles = std::max(
              0.0, plan.logicalStageCycles[index] - unscaledStageCycles[index]);
          const double credit = creditRatio * repeatedCycles;
          plan.logicalStageCycles[index] -= credit;
          plan.totalCycles -= credit;
        }
        plan.diagnostic<double>("direct_simd_add_additional_iteration_cycles") =
            *iterationCycles;
      }
    }
  }
  if (plan.candidate == StageKernelRouteKind::AllSIMD &&
      (costTable.simdIndependentLoopExpDivPairCyclesPerElement > 0.0 ||
       costTable.simdIndependentLoopPredicateSelectCyclesPerElement > 0.0)) {
    const auto operationElements = [](const StageWorkload &work,
                                      llvm::StringRef operation) {
      const auto found = work.operationCounts.find(operation);
      if (found == work.operationCounts.end())
        return 0.0;
      double elements = 0.0;
      for (const auto &[width, count] : found->second)
        elements += static_cast<double>(width) * count;
      return elements;
    };
    for (size_t index = 0; index < costTable.stages.size(); ++index) {
      const LogicalStageCost &stage = costTable.stages[index];
      if (stage.model != "independent_pipelined_loop")
        continue;
      const double expDivElements =
          std::min(operationElements(stage.workload, "f32.exp"),
                   operationElements(stage.workload, "f32.div"));
      const double selectElements =
          operationElements(stage.workload, "predicate.select");
      const double perIteration =
          expDivElements *
              costTable.simdIndependentLoopExpDivPairCyclesPerElement +
          selectElements *
              costTable.simdIndependentLoopPredicateSelectCyclesPerElement;
      const double completion =
          static_cast<double>(std::max<int64_t>(1, stage.iterationCount)) *
          perIteration;
      if (completion <= 0.0)
        continue;
      plan.logicalStageCycles[index] += completion;
      plan.totalCycles += completion;
      plan.diagnostic<double>(
          "independent_loop_composition_completion_system_cycles") +=
          completion;
    }
  }
  // The P=1 straight-line SIMT scan lowers to one external helper.
  if (plan.candidate == StageKernelRouteKind::AllSIMT &&
      plan.runtimePhysicalProgramCount == 1 &&
      costTable.simtStraightLinePrefixScanElementsPerCycle > 0.0) {
    bool hasStraightLineScan = false;
    for (size_t index = 0; index < costTable.stages.size(); ++index) {
      const LogicalStageCost &stage = costTable.stages[index];
      const bool matches =
          plan.implementations[index].mode == StageMode::SIMT &&
          stage.model == "prefix_scan" && !stage.features.hasLoop &&
          !stage.features.isGridStrideLoopShell &&
          !stage.features.insideGridStrideLoopBody;
      hasStraightLineScan |= matches;
    }
    if (hasStraightLineScan) {
      for (size_t index = 0; index < costTable.stages.size(); ++index) {
        const LogicalStageCost &stage = costTable.stages[index];
        const bool genericIssueOnly =
            !stage.workload.operationCounts.empty() &&
            llvm::all_of(stage.workload.operationCounts, [](const auto &entry) {
              return entry.getKey() == "generic.issue";
            });
        const bool pureIndexPrologue =
            plan.implementations[index].mode == StageMode::SIMT &&
            (stage.model == "index_generation" ||
             stage.model == "vector_issue") &&
            genericIssueOnly && !stage.features.hasLoop &&
            !stage.features.hasContiguousMemory &&
            !stage.features.hasIndirectMemory &&
            !stage.features.hasAtomicMemory && !stage.features.hasReduction &&
            !stage.features.hasPrefixScan && !stage.features.hasDot &&
            stage.workload.loadOperations == 0.0 &&
            stage.workload.storeOperations == 0.0 &&
            stage.workload.dotOperations == 0.0 &&
            stage.workload.reductionOperations == 0.0;
        if (!pureIndexPrologue)
          continue;
        const double adjustment = plan.logicalStageCycles[index];
        if (adjustment <= 0.0)
          continue;
        plan.logicalStageCycles[index] = 0.0;
        plan.totalCycles = std::max(0.0, plan.totalCycles - adjustment);
        plan.diagnostic<bool>(
            "straight_line_simt_scan_index_ownership_applied") = true;
        plan.diagnostic<double>(
            "straight_line_simt_scan_index_ownership_system_cycles") -=
            adjustment;
        plan.diagnostic<std::string>(
            "straight_line_simt_scan_completion_evidence") =
            costTable.simtStraightLinePrefixScanCompletionEvidence;
      }
    }
  }
  if (plan.candidate == StageKernelRouteKind::AllSIMT &&
      costTable.simtStraightLinePrefixScanKernelCompletionCycles > 0.0) {
    std::optional<size_t> scanOwner;
    for (size_t index = 0; index < costTable.stages.size(); ++index) {
      const LogicalStageCost &stage = costTable.stages[index];
      if (plan.implementations[index].mode == StageMode::SIMT &&
          stage.model == "prefix_scan" && !stage.features.hasLoop &&
          !stage.features.isGridStrideLoopShell &&
          !stage.features.insideGridStrideLoopBody) {
        if (scanOwner) {
          scanOwner.reset();
          break;
        }
        scanOwner = index;
      }
    }
    if (scanOwner && !fittedScanOwnsCompletion(*scanOwner, costTable, plan)) {
      // Helper completion is serialized within a parent. Concurrent parents
      // contribute through the critical finish time.
      const double completion =
          static_cast<double>(
              std::max<int64_t>(1, plan.runtimeLoopIterationCount)) *
          costTable.simtStraightLinePrefixScanKernelCompletionCycles;
      plan.logicalStageCycles[*scanOwner] += completion;
      plan.totalCycles += completion;
      plan.diagnostic<double>(
          "straight_line_simt_scan_kernel_completion_system_cycles") =
          completion;
    }
  }
  if (plan.candidate == StageKernelRouteKind::AllSIMD &&
      costTable.simdNonUnitPrefixScanKernelCompletionCycles > 0.0) {
    std::optional<size_t> scanOwner;
    bool coveredByStrideFit = false;
    for (size_t index = 0; index < costTable.stages.size(); ++index) {
      const LogicalStageCost &stage = costTable.stages[index];
      double nonUnitScans = 0.0;
      for (const auto &[key, count] : stage.workload.prefixScanCounts)
        if (std::get<2>(key) > 1 && std::get<3>(key) == 1)
          nonUnitScans += count;
      if (nonUnitScans <= 0.0)
        continue;
      if (scanOwner) {
        scanOwner.reset();
        break;
      }
      const auto *selected =
          findImplementationCost(stage, plan.implementations[index]);
      coveredByStrideFit =
          selected &&
          selected->resources.nonUnitStrideScanCompletionCount >= nonUnitScans;
      scanOwner = index;
    }
    if (scanOwner && !coveredByStrideFit &&
        !fittedScanOwnsCompletion(*scanOwner, costTable, plan)) {
      const double completion =
          costTable.simdNonUnitPrefixScanKernelCompletionCycles;
      plan.logicalStageCycles[*scanOwner] += completion;
      plan.totalCycles += completion;
      plan.diagnostic<double>(
          "non_unit_simd_scan_kernel_completion_system_cycles") = completion;
    }
  }
  if (plan.candidate == StageKernelRouteKind::AllSIMD &&
      costTable.simdLoadOperationStartupCycles > 0.0) {
    const bool hasIndirectAddressDependency =
        llvm::any_of(costTable.stages, [](const LogicalStageCost &stage) {
          return stage.features.hasIndirectMemory;
        });
    int64_t runOperations = 0;
    int64_t runRepetitions = 0;
    size_t lastLoadStage = 0;
    bool tiny16BitLoadRun = true;
    std::string runDomain;
    auto flushLoadRun = [&]() {
      const bool tinyPair =
          tiny16BitLoadRun && runOperations == 2 && runRepetitions == 1 &&
          plan.runtimePhysicalProgramCount == 1 &&
          costTable.simdTiny16BitSecondLoadStartupCycles > 0.0;
      if (!hasIndirectAddressDependency && tinyPair) {
        const double credit =
            std::clamp(costTable.simdLoadOperationStartupCycles -
                           costTable.simdTiny16BitSecondLoadStartupCycles,
                       0.0, plan.logicalStageCycles[lastLoadStage]);
        plan.logicalStageCycles[lastLoadStage] -= credit;
        plan.totalCycles -= credit;
        plan.diagnostic<double>(
            "tiny_16bit_second_load_startup_credit_cycles") = credit;
      } else if (!hasIndirectAddressDependency && runOperations >= 3 &&
                 runRepetitions > 0) {
        const double adjustment = static_cast<double>(runOperations - 1) *
                                  costTable.simdLoadOperationStartupCycles *
                                  static_cast<double>(runRepetitions);
        plan.totalCycles = std::max(0.0, plan.totalCycles - adjustment);
        plan.diagnostic<bool>(
            "straight_line_simd_load_startup_ownership_applied") = true;
        plan.diagnostic<int64_t>(
            "straight_line_simd_load_startup_owned_operation_count") +=
            runOperations;
        plan.diagnostic<double>(
            "straight_line_simd_load_startup_adjustment_system_cycles") -=
            adjustment;
        plan.diagnostic<std::string>(
            "straight_line_simd_load_startup_evidence") =
            "adjacent pure direct-load Stages share one SIMD MTE2 program "
            "startup per runtime wave; all bytes remain serialized";
      }
      runOperations = 0;
      runRepetitions = 0;
      tiny16BitLoadRun = true;
      runDomain.clear();
    };
    for (size_t index = 0; index <= costTable.stages.size(); ++index) {
      bool eligible = index < costTable.stages.size();
      bool transparentSeparator = false;
      int64_t operations = 0;
      int64_t repetitions = 0;
      std::string domain;
      if (eligible) {
        const LogicalStageCost &stage = costTable.stages[index];
        const StageImplementationCost *selected =
            findImplementationCost(stage, plan.implementations[index]);
        const auto exactLoads =
            exactNonNegativeWorkCount(stage.workload.loadOperations);
        eligible =
            selected && plan.implementations[index].mode == StageMode::SIMD &&
            !selected->resources.contiguousMemoryClaimed &&
            stage.model == "continuous_tile_memory" && exactLoads &&
            *exactLoads > 0 && stage.workload.storeOperations == 0.0 &&
            stage.features.hasContiguousMemory && !stage.features.hasLoop &&
            !stage.features.hasIndirectMemory &&
            !stage.features.hasAtomicMemory && !stage.features.hasReduction &&
            !stage.features.hasPrefixScan && !stage.features.hasDot &&
            selected->resources.load > 0.0 &&
            selected->resources.continuousLoadGroup == 0.0 &&
            selected->resources.indirectLoadGroup == 0.0;
        if (eligible) {
          operations = *exactLoads;
          repetitions = plan.runtimeStages[index].loopIterationCount;
          domain = plan.runtimeStages[index].executionDomain;
          eligible = repetitions > 0;
        }
        transparentSeparator =
            !eligible && selected &&
            std::abs(selected->totalCycles) <= 1.0e-12 &&
            stage.workload.loadOperations == 0.0 &&
            stage.workload.storeOperations == 0.0 &&
            stage.workload.dotOperations == 0.0 &&
            stage.workload.reductionOperations == 0.0 &&
            !stage.features.hasLoop && !stage.features.hasIndirectMemory &&
            !stage.features.hasAtomicMemory && !stage.features.hasReduction &&
            !stage.features.hasPrefixScan && !stage.features.hasDot;
      }
      if (transparentSeparator && runOperations > 0)
        continue;
      if (!eligible || (runOperations > 0 && (repetitions != runRepetitions ||
                                              domain != runDomain))) {
        flushLoadRun();
      }
      if (eligible) {
        const auto &loads = costTable.stages[index].workload.memoryAccesses;
        tiny16BitLoadRun &= operations == 1 && loads.size() == 1 &&
                            loads.front().elementBits == 16 &&
                            loads.front().isFlatContiguous() &&
                            loads.front().provenContiguousElements() > 0 &&
                            loads.front().provenContiguousElements() <= 16;
        lastLoadStage = index;
        if (runOperations == 0) {
          runRepetitions = repetitions;
          runDomain = domain;
        }
        runOperations += operations;
      }
    }
  }
  // The independent-loop load-group startup was fitted with all vector cores
  // resident.
  if (plan.candidate == StageKernelRouteKind::AllSIMD &&
      plan.runtimePhysicalProgramCount > 0 &&
      plan.runtimePhysicalProgramCount < costTable.physicalCoreCountHint &&
      costTable.simdIndependentLoadGroupKernelStartupCycles > 0.0) {
    for (size_t index = 0; index < costTable.stages.size(); ++index) {
      const LogicalStageCost &stage = costTable.stages[index];
      const StageImplementationCost *selected =
          findImplementationCost(stage, plan.implementations[index]);
      if (!selected || stage.model != "independent_pipelined_loop" ||
          !stage.features.insideAutoBlockifyV1Loop ||
          selected->resources.continuousLoadGroup <= 0.0 ||
          selected->resources.load > 0.0)
        continue;
      const double adjustment =
          std::min(selected->resources.setup,
                   costTable.simdIndependentLoadGroupKernelStartupCycles);
      if (adjustment <= 0.0)
        continue;
      plan.logicalStageCycles[index] =
          std::max(0.0, plan.logicalStageCycles[index] - adjustment);
      plan.totalCycles = std::max(0.0, plan.totalCycles - adjustment);
      plan.diagnostic<bool>(
          "low_occupancy_simd_load_group_startup_ownership_applied") = true;
      plan.diagnostic<double>(
          "low_occupancy_simd_load_group_startup_adjustment_system_cycles") -=
          adjustment;
      plan.diagnostic<std::string>(
          "low_occupancy_simd_load_group_startup_evidence") =
          "sub-grid AutoBlockify launch transfers one full-grid load-group "
          "startup to the generic kernel-boundary envelope; iteration bytes "
          "and service remain serialized";
    }
  }
  if (plan.candidate == StageKernelRouteKind::AllSIMD &&
      plan.runtimeLoopIterationCount > 1 &&
      costTable.simdIndependentLoadGroupKernelStartupCycles > 0.0) {
    int64_t directLoadStages = 0;
    int64_t directStoreStages = 0;
    bool hasIndependentLoop = false;
    bool allMemoryStagesDirect = true;
    for (size_t index = 0; index < costTable.stages.size(); ++index) {
      const LogicalStageCost &stage = costTable.stages[index];
      const StageImplementationCost *selected =
          findImplementationCost(stage, plan.implementations[index]);
      if (!selected)
        continue;
      if (stage.model == "independent_pipelined_loop")
        hasIndependentLoop = true;
      const bool hasLoads = stage.workload.loadOperations > 0.0;
      const bool hasStores = stage.workload.storeOperations > 0.0;
      if (!hasLoads && !hasStores)
        continue;
      const bool direct = stage.features.hasContiguousMemory &&
                          !selected->resources.contiguousMemoryClaimed &&
                          !stage.features.hasIndirectMemory &&
                          !stage.features.hasAtomicMemory &&
                          selected->resources.continuousLoadGroup == 0.0 &&
                          selected->resources.continuousStoreGroup == 0.0 &&
                          selected->resources.indirectLoadGroup == 0.0;
      allMemoryStagesDirect &= direct;
      if (direct && hasLoads && !hasStores)
        ++directLoadStages;
      if (direct && hasStores && !hasLoads)
        ++directStoreStages;
    }
    if (!hasIndependentLoop && allMemoryStagesDirect && directLoadStages >= 3 &&
        directStoreStages >= 1) {
      const double startup =
          costTable.simdIndependentLoadGroupKernelStartupCycles;
      setDiagnostics(
          plan,
          {{"short_simd_multi_memory_startup_applied", true},
           {"short_simd_multi_memory_load_stage_count", directLoadStages},
           {"short_simd_multi_memory_store_stage_count", directStoreStages},
           {"short_simd_multi_memory_startup_system_cycles", startup},
           {"short_simd_multi_memory_startup_evidence",
            std::string("independent SIMD direct-load group kernel startup "
                        "charged once; all memory bytes and Stage bodies "
                        "remain serialized")}});
      plan.totalCycles += startup;
    }
  }
  if (plan.candidate == StageKernelRouteKind::AllSIMT &&
      plan.routeSuperblockFactor == 1 && hasGridStrideLoop) {
    for (size_t index = 0; index < costTable.stages.size(); ++index) {
      const LogicalStageCost &stage = costTable.stages[index];
      const StageImplementationCost *selected =
          findImplementationCost(stage, plan.implementations[index]);
      if (!selected || !stage.features.insideGridStrideLoopBody ||
          stage.features.hasDot ||
          selected->resources.gridStrideStartup <= 0.0 ||
          selected->resources.indirectLoadGroup <= 0.0)
        continue;
      const double adjustment = selected->resources.indirectLoadGroup;
      plan.totalCycles = std::max(0.0, plan.totalCycles - adjustment);
      plan.diagnostic<bool>(
          "grid_stride_first_indirect_service_owned_by_boundary") = true;
      plan.diagnostic<double>(
          "grid_stride_first_indirect_service_adjustment_system_cycles") -=
          adjustment;
      plan.diagnostic<std::string>(
          "grid_stride_first_indirect_service_evidence") =
          "factor-one pure dynamic grid-stride gather boundary owns the "
          "first indirect service; only Q-1 later services are charged";
      break;
    }
  }
  // The intercept of a loaded-index count sweep is a kernel execution envelope.
  if ((plan.candidate == StageKernelRouteKind::AllSIMT ||
       plan.candidate == StageKernelRouteKind::AllSIMD) &&
      hasGridStrideLoop) {
    double indirectWarpInstructions = 0.0;
    double dotFlops = 0.0;
    for (const LogicalStageCost &stage : costTable.stages) {
      if (!stage.features.insideGridStrideLoopBody)
        continue;
      for (const auto &[shape, count] : stage.workload.indirectLoadCounts) {
        if (!std::isfinite(count) || count < 0.0 || shape.second <= 0)
          continue;
        indirectWarpInstructions +=
            count * static_cast<double>(ceilDivNonNegative(shape.second, 32));
      }
      dotFlops += stage.workload.dotFlops;
    }
    const auto indirectCount =
        exactNonNegativeWorkCount(indirectWarpInstructions);
    const auto dotFlopCount = exactNonNegativeWorkCount(dotFlops);
    const int64_t compositionFactor =
        plan.runtimeFullGroupCount == 0 && plan.runtimeTailProgramCount > 0
            ? 1
            : factor;
    const auto &bodySurfaces =
        plan.candidate == StageKernelRouteKind::AllSIMD
            ? costTable
                  .simdGridStrideIndirectDotCompositionBodyResidualByFactorAndGeometry
            : costTable
                  .simtGridStrideIndirectDotCompositionBodyResidualByFactorAndGeometry;
    const auto &startupSurfaces =
        plan.candidate == StageKernelRouteKind::AllSIMD
            ? costTable
                  .simdGridStrideIndirectDotCompositionStartupResidualByFactorAndGeometry
            : costTable
                  .simtGridStrideIndirectDotCompositionStartupResidualByFactorAndGeometry;
    const std::string &compositionEvidence =
        plan.candidate == StageKernelRouteKind::AllSIMD
            ? costTable.simdGridStrideIndirectDotCompositionEvidence
            : costTable.simtGridStrideIndirectDotCompositionEvidence;
    const auto bodyFactor = bodySurfaces.find(compositionFactor);
    const auto startupFactor = startupSurfaces.find(compositionFactor);
    std::optional<double> bodyResidual;
    std::optional<double> startupResidual;
    if (indirectCount && dotFlopCount && *indirectCount > 0 &&
        *dotFlopCount > 0) {
      if (bodyFactor != bodySurfaces.end())
        bodyResidual = interpolateBoundedCompositionSurface(
            bodyFactor->second, *indirectCount, *dotFlopCount);
      if (startupFactor != startupSurfaces.end())
        startupResidual = interpolateBoundedCompositionSurface(
            startupFactor->second, *indirectCount, *dotFlopCount);
    }
    const double body = bodyResidual.value_or(0.0);
    const double startup = startupResidual.value_or(0.0);
    if (std::abs(body) > 1.0e-12 || std::abs(startup) > 1.0e-12) {
      const double totalResidual =
          startup + static_cast<double>(programsPerSchedulingSlot) * body;
      setDiagnostics(
          plan,
          {{"grid_stride_indirect_dot_composition_residual_applied", true},
           {"grid_stride_composition_indirect_warp_instructions",
            *indirectCount},
           {"grid_stride_composition_dot_flops", *dotFlopCount},
           {"grid_stride_composition_body_residual_system_cycles", body},
           {"grid_stride_composition_startup_residual_system_cycles", startup},
           {"grid_stride_composition_total_residual_system_cycles",
            totalResidual},
           {"grid_stride_composition_evidence", compositionEvidence}});
      plan.totalCycles += totalResidual;
    }
  }
  if (plan.candidate == StageKernelRouteKind::AllSIMT ||
      plan.candidate == StageKernelRouteKind::AllSIMD) {
    int64_t rowwiseStageCount = 0;
    int64_t segmentedStageCount = 0;
    int64_t commonContiguousExtent = 0;
    bool exactStructure = true;
    for (const LogicalStageCost &stage : costTable.stages) {
      const StageWorkload &work = stage.workload;
      if (work.dotFlops > 0.0)
        exactStructure = false;
      if (work.reductionOperations > 0.0) {
        ++rowwiseStageCount;
      }
      if (work.segmentedIndirectLoadCounts.empty())
        continue;
      if (work.segmentedIndirectLoadCounts.size() != 1) {
        exactStructure = false;
        continue;
      }
      const auto &[shape, count] = *work.segmentedIndirectLoadCounts.begin();
      const auto exactCount = exactNonNegativeWorkCount(count);
      const auto [bytes, elements, contiguous] = shape;
      if (!exactCount || *exactCount != 1 || bytes <= 0 || elements <= 0 ||
          contiguous <= 0 || elements % contiguous != 0 ||
          elements / contiguous != 2 || bytes * 8 / elements != 16 ||
          bytes * 8 % elements != 0) {
        exactStructure = false;
        continue;
      }
      if (commonContiguousExtent != 0 && commonContiguousExtent != contiguous)
        exactStructure = false;
      commonContiguousExtent = contiguous;
      ++segmentedStageCount;
    }
    exactStructure &= rowwiseStageCount == 1 && segmentedStageCount == 2 &&
                      commonContiguousExtent > 0;
    const auto &surfaces =
        plan.candidate == StageKernelRouteKind::AllSIMD
            ? costTable
                  .simdTwoPassRowwiseCompletionResidualByFactorExtentAndProgramsPerSlot
            : costTable
                  .simtTwoPassRowwiseCompletionResidualByFactorExtentAndProgramsPerSlot;
    const std::string &evidence =
        plan.candidate == StageKernelRouteKind::AllSIMD
            ? costTable.simdTwoPassRowwiseCompletionEvidence
            : costTable.simtTwoPassRowwiseCompletionEvidence;
    const auto factorSurface = surfaces.find(factor);
    std::optional<double> residual;
    if (exactStructure && factorSurface != surfaces.end())
      residual = interpolateBoundedCompositionSurface(
          factorSurface->second, commonContiguousExtent,
          programsPerSchedulingSlot);
    if (residual && std::abs(*residual) > 1.0e-12) {
      setDiagnostics(
          plan, {{"two_pass_rowwise_completion_applied", true},
                 {"two_pass_rowwise_contiguous_extent", commonContiguousExtent},
                 {"two_pass_rowwise_residual_system_cycles", *residual},
                 {"two_pass_rowwise_completion_evidence", evidence}});
      plan.totalCycles = std::max(0.0, plan.totalCycles + *residual);
    }
  }
  if ((plan.candidate == StageKernelRouteKind::AllSIMD ||
       plan.candidate == StageKernelRouteKind::Mixed) &&
      costTable.simdSingleResultReduction.enabled)
    applySingleResultReductionCompletion(plan, costTable, StageMode::SIMD,
                                         costTable.simdSingleResultReduction,
                                         "simd");
  if (plan.candidate == StageKernelRouteKind::AllSIMT && factor == 1 &&
      costTable.simtSingleResultReduction.enabled)
    applySingleResultReductionCompletion(plan, costTable, StageMode::SIMT,
                                         costTable.simtSingleResultReduction,
                                         "simt");
  if (plan.candidate == StageKernelRouteKind::AllSIMD && factor == 1 &&
      costTable.routeCompletions.multiResultPrefixScan.enabled) {
    const int64_t sourcePrograms = costTable.sourceLogicalProgramCountHint > 0
                                       ? costTable.sourceLogicalProgramCountHint
                                       : costTable.logicalProgramCountHint;
    bool exactStructure =
        sourcePrograms >=
            costTable.routeCompletions.multiResultPrefixScan.minimumPrograms &&
        sourcePrograms <=
            costTable.routeCompletions.multiResultPrefixScan.maximumPrograms;
    std::optional<size_t> scanStageIndex;
    int64_t paddedAxis = 0;
    int64_t independentSequences = 0;
    int64_t resultCount = 0;
    for (size_t index = 0; index < costTable.stages.size(); ++index) {
      const LogicalStageCost &stage = costTable.stages[index];
      if (stage.features.hasDot || stage.features.hasAtomicMemory ||
          stage.features.hasLoopCarriedDataDependency)
        exactStructure = false;
      if (stage.workload.prefixScanCounts.empty())
        continue;
      if (scanStageIndex || stage.workload.prefixScanCounts.size() != 1 ||
          stage.iterationCount != 1) {
        exactStructure = false;
        continue;
      }
      const auto &[shape, count] = *stage.workload.prefixScanCounts.begin();
      const auto exactCount = exactNonNegativeWorkCount(count);
      const auto &[axis, sequences, stride, results, reverse, combine, dataType,
                   rank, dimension, elementBits, fullShape, exactCombine,
                   simpleBinary] = shape;
      if (!exactCount || *exactCount != 1 || reverse || stride != 1 ||
          combine != "add" ||
          axis < costTable.routeCompletions.multiResultPrefixScan
                     .minimumPaddedAxis ||
          axis > costTable.routeCompletions.multiResultPrefixScan
                     .maximumPaddedAxis ||
          results != costTable.routeCompletions.multiResultPrefixScan
                         .requiredResultCount ||
          sequences != costTable.routeCompletions.multiResultPrefixScan
                           .requiredIndependentSequences) {
        exactStructure = false;
        continue;
      }
      scanStageIndex = index;
      paddedAxis = axis;
      independentSequences = sequences;
      resultCount = results;
    }

    int64_t activeAxis = 0;
    int64_t matchingLoads = 0;
    int64_t matchingStores = 0;
    int64_t totalTensorMemoryAccesses = 0;
    for (const LogicalStageCost &stage : costTable.stages) {
      for (const StageMemoryAccess &access : stage.workload.memoryAccesses) {
        ++totalTensorMemoryAccesses;
        if (!scanStageIndex || !access.masked ||
            access.addressDependsOnLoadedIndex || access.effectiveRank() != 2 ||
            access.elementBits != 32 ||
            access.rowCount() != independentSequences ||
            access.rowBytes() != paddedAxis * 4 ||
            access.rowStrideBytes() <= 0 || access.rowStrideBytes() % 4 != 0) {
          exactStructure = false;
          continue;
        }
        const int64_t candidateActiveAxis = access.rowStrideBytes() / 4;
        if (candidateActiveAxis <= 0 || candidateActiveAxis > paddedAxis ||
            (activeAxis != 0 && activeAxis != candidateActiveAxis)) {
          exactStructure = false;
          continue;
        }
        activeAxis = candidateActiveAxis;
        if (access.store)
          ++matchingStores;
        else
          ++matchingLoads;
      }
    }
    exactStructure &= scanStageIndex.has_value() && activeAxis > 0 &&
                      matchingLoads == resultCount &&
                      matchingStores == resultCount &&
                      totalTensorMemoryAccesses == 2 * resultCount;
    const double activeRatio =
        paddedAxis > 0
            ? static_cast<double>(activeAxis) / static_cast<double>(paddedAxis)
            : 0.0;
    exactStructure &=
        activeRatio >= costTable.routeCompletions.multiResultPrefixScan
                               .minimumActiveRatio -
                           1.0e-12 &&
        activeRatio <= costTable.routeCompletions.multiResultPrefixScan
                               .maximumActiveRatio +
                           1.0e-12;
    if (exactStructure) {
      const double absoluteTarget =
          costTable.routeCompletions.multiResultPrefixScan
              .elapsedInterceptCycles +
          costTable.routeCompletions.multiResultPrefixScan
                  .elapsedSqrtProgramCycles *
              std::sqrt(static_cast<double>(sourcePrograms)) +
          costTable.routeCompletions.multiResultPrefixScan
                  .elapsedInactiveRatioCycles *
              (1.0 - activeRatio) +
          costTable.routeCompletions.multiResultPrefixScan
                  .elapsedPaddedAxisCycles *
              static_cast<double>(paddedAxis);
      const double routeTarget = std::max(
          0.0, absoluteTarget - costTable.routeCompletions.multiResultPrefixScan
                                    .fixedBoundaryCycles);
      const double adjustment = routeTarget - plan.totalCycles;
      plan.totalCycles = routeTarget;
      plan.logicalStageCycles[*scanStageIndex] =
          std::max(0.0, plan.logicalStageCycles[*scanStageIndex] + adjustment);
      setDiagnostics(
          plan,
          {{"simd_multi_result_prefix_scan_completion_applied", true},
           {"simd_multi_result_prefix_scan_source_programs", sourcePrograms},
           {"simd_multi_result_prefix_scan_padded_axis", paddedAxis},
           {"simd_multi_result_prefix_scan_active_axis", activeAxis},
           {"simd_multi_result_prefix_scan_result_count", resultCount},
           {"simd_multi_result_prefix_scan_independent_sequences",
            independentSequences},
           {"simd_multi_result_prefix_scan_active_ratio", activeRatio},
           {"simd_multi_result_prefix_scan_absolute_target_system_cycles",
            absoluteTarget},
           {"simd_multi_result_prefix_scan_route_target_system_cycles",
            routeTarget},
           {"simd_multi_result_prefix_scan_adjustment_system_cycles",
            adjustment},
           {"simd_multi_result_prefix_scan_evidence",
            costTable.routeCompletions.multiResultPrefixScan.evidence}});
    }
  }
  plan.totalCycles +=
      plan.diagnostic<double>("grid_stride_startup_system_cycles") > 0.0
          ? plan.diagnostic<double>("grid_stride_startup_system_cycles")
          : plan.diagnostic<double>(
                "indirect_load_group_startup_system_cycles");
  applyMixedParentMemoryCompletionCurve(plan, costTable);
  applyWholeSimdCompletionCurve(plan, costTable);
  applyWholeSimtCompletionCurve(plan, costTable);
  // A straight-line pairwise selection network lowers as one compound SIMT
  // helper.
  if (plan.candidate == StageKernelRouteKind::AllSIMT && factor == 1 &&
      plan.runtimePhysicalProgramCount == 1 &&
      costTable.logicalProgramCountHint == 1 &&
      costTable.routeCompletions.pairwiseSelectionNetwork.enabled) {
    bool exactStructure = true;
    int64_t totalTensorMemoryAccesses = 0;
    int64_t matchingLoads = 0;
    int64_t matchingStores = 0;
    int64_t inputRows = 0;
    int64_t inputColumns = 0;
    int64_t outputRows = 0;
    int64_t outputColumns = 0;
    int64_t reductionStages = 0;
    for (const LogicalStageCost &stage : costTable.stages) {
      if (hasUnsupportedStraightLineCompletion(stage))
        exactStructure = false;

      if (stage.features.hasReduction) {
        const auto reduction = singleReductionFacts(stage, false);
        if (!reduction || reduction->rows <= 0 || reduction->extent != 2 ||
            reduction->elementBits != 32) {
          exactStructure = false;
        } else
          ++reductionStages;
      }

      for (const StageMemoryAccess &access : stage.workload.memoryAccesses) {
        ++totalTensorMemoryAccesses;
        if (access.masked || access.addressDependsOnLoadedIndex ||
            access.elementBits != 32 || access.effectiveRank() != 2 ||
            !access.hasStaticLayout() || access.shape.size() != 2 ||
            access.strides.size() != 2 || !access.strides[1] ||
            *access.strides[1] != 1 ||
            access.rowStrideBytes() != access.rowBytes()) {
          exactStructure = false;
          continue;
        }
        if (access.store) {
          ++matchingStores;
          outputRows = access.shape[0];
          outputColumns = access.shape[1];
        } else {
          ++matchingLoads;
          inputRows = access.shape[0];
          inputColumns = access.shape[1];
        }
      }
    }
    int64_t inputElements = 0;
    if (inputRows > 0 && inputColumns > 0 &&
        inputRows <= std::numeric_limits<int64_t>::max() / inputColumns)
      inputElements = inputRows * inputColumns;
    else
      exactStructure = false;
    exactStructure &=
        totalTensorMemoryAccesses == 2 && matchingLoads == 1 &&
        matchingStores == 1 && inputRows == outputRows && inputRows > 0 &&
        inputColumns > outputColumns &&
        llvm::isPowerOf2_64(static_cast<uint64_t>(outputColumns)) &&
        inputElements >= costTable.routeCompletions.pairwiseSelectionNetwork
                             .minimumInputElements &&
        inputElements <= costTable.routeCompletions.pairwiseSelectionNetwork
                             .maximumInputElements &&
        outputColumns >= costTable.routeCompletions.pairwiseSelectionNetwork
                             .minimumOutputColumns &&
        outputColumns <= costTable.routeCompletions.pairwiseSelectionNetwork
                             .maximumOutputColumns &&
        reductionStages >= costTable.routeCompletions.pairwiseSelectionNetwork
                               .minimumReductionStages;
    if (exactStructure) {
      const double target = std::max(
          0.0,
          costTable.routeCompletions.pairwiseSelectionNetwork.interceptCycles +
              costTable.routeCompletions.pairwiseSelectionNetwork
                      .inputElementCycles *
                  static_cast<double>(inputElements) +
              costTable.routeCompletions.pairwiseSelectionNetwork
                      .log2OutputColumnCycles *
                  std::log2(static_cast<double>(outputColumns)));
      const double adjustment = retargetRoute(plan, target);
      setDiagnostics(
          plan,
          {{"simt_pairwise_selection_network_completion_applied", true},
           {"simt_pairwise_selection_network_input_rows", inputRows},
           {"simt_pairwise_selection_network_input_columns", inputColumns},
           {"simt_pairwise_selection_network_output_columns", outputColumns},
           {"simt_pairwise_selection_network_reduction_stages",
            reductionStages},
           {"simt_pairwise_selection_network_target_system_cycles", target},
           {"simt_pairwise_selection_network_adjustment_system_cycles",
            adjustment},
           {"simt_pairwise_selection_network_evidence",
            costTable.routeCompletions.pairwiseSelectionNetwork.evidence}});
    }
  }
  if (plan.candidate == StageKernelRouteKind::AllSIMD && factor == 1 &&
      plan.runtimePhysicalProgramCount == 1 &&
      costTable.logicalProgramCountHint == 1 &&
      costTable.routeCompletions.largeSequenceMinmaxScan.enabled) {
    const auto facts = minmaxScanFacts(costTable);
    const auto &fit = costTable.routeCompletions.largeSequenceMinmaxScan;
    if (facts.exact &&
        !fittedScanOwnsCompletion(facts.stageIndex, costTable, plan) &&
        facts.sequences >= fit.minimumIndependentSequences &&
        facts.sequences <= fit.maximumIndependentSequences &&
        facts.extent >= fit.minimumExtent &&
        facts.extent <= fit.maximumExtent) {
      const double adjustment = fit.perIndependentSequenceSystemCycles *
                                static_cast<double>(facts.sequences);
      const double target = plan.totalCycles + adjustment;
      retargetRoute(plan, target);
      setDiagnostics(
          plan, {{"simd_large_sequence_minmax_scan_completion_applied", true},
                 {"simd_large_sequence_minmax_scan_independent_sequences",
                  facts.sequences},
                 {"simd_large_sequence_minmax_scan_extent", facts.extent},
                 {"simd_large_sequence_minmax_scan_adjustment_system_cycles",
                  adjustment},
                 {"simd_large_sequence_minmax_scan_evidence", fit.evidence}});
    }
  }
  // A straight-line SIMT min/max scan lowers all independent sequences into one
  // helper.
  if (plan.candidate == StageKernelRouteKind::AllSIMT && factor == 1 &&
      plan.runtimePhysicalProgramCount == 1 &&
      costTable.logicalProgramCountHint == 1 &&
      costTable.routeCompletions.multiSequenceMinmaxScan.enabled) {
    const auto facts = minmaxScanFacts(costTable);
    const auto &fit = costTable.routeCompletions.multiSequenceMinmaxScan;
    const bool baseDomain =
        facts.sequences >= fit.minimumIndependentSequences &&
        facts.sequences <= fit.maximumIndependentSequences &&
        facts.extent >= fit.minimumExtent && facts.extent <= fit.maximumExtent;
    const bool largeDomain =
        facts.sequences >= fit.largeMinimumIndependentSequences &&
        facts.sequences <= fit.largeMaximumIndependentSequences &&
        facts.extent >= fit.largeMinimumExtent &&
        facts.extent <= fit.largeMaximumExtent;
    const bool scanAlreadyFitted =
        facts.exact &&
        fittedScanOwnsCompletion(facts.stageIndex, costTable, plan);
    const bool contiguousFp32 =
        facts.fp32 && facts.stride == 1 && facts.directContiguousMemory &&
        facts.contiguousLoads == 1 && facts.contiguousStores == 1;
    // The wide contiguous sweep calibrated the whole helper envelope. With a
    // fitted scan, retain the correction only on the surrounding stages.
    const bool preserveFittedScan =
        scanAlreadyFitted && largeDomain && contiguousFp32;
    if (facts.exact && (!scanAlreadyFitted || preserveFittedScan) &&
        (baseDomain || largeDomain)) {
      const double reduction =
          largeDomain
              ? std::min(
                    fit.largeMaximumReductionSystemCycles,
                    fit.largeBaseReductionSystemCycles +
                        fit.largePerIndependentSequenceReductionSystemCycles *
                            static_cast<double>(facts.sequences))
              : std::min(fit.maximumReductionSystemCycles,
                         fit.baseReductionSystemCycles +
                             fit.perIndependentSequenceReductionSystemCycles *
                                 static_cast<double>(facts.sequences));
      double target = std::max(0.0, plan.totalCycles - reduction);
      if (baseDomain && contiguousFp32) {
        const auto &curve = fit.smallContiguousBodyByElements;
        const int64_t elements = facts.sequences * facts.extent;
        auto upper = curve.lower_bound(elements);
        if (upper != curve.end() &&
            (upper->first == elements || upper != curve.begin())) {
          target = upper->second;
          if (upper->first != elements) {
            auto lower = std::prev(upper);
            const double fraction =
                static_cast<double>(elements - lower->first) /
                (upper->first - lower->first);
            target = lower->second + fraction * (upper->second - lower->second);
          }
          plan.diagnostic<double>("simt_contiguous_minmax_body_system_cycles") =
              target;
        }
      }
      const double adjustment = retargetRoute(
          plan, target,
          preserveFittedScan ? std::optional<size_t>(facts.stageIndex)
                             : std::nullopt);
      setDiagnostics(
          plan, {{"simt_multi_sequence_minmax_scan_completion_applied", true},
                 {"simt_multi_sequence_minmax_scan_independent_sequences",
                  facts.sequences},
                 {"simt_multi_sequence_minmax_scan_extent", facts.extent},
                 {"simt_multi_sequence_minmax_scan_reduction_system_cycles",
                  reduction},
                 {"simt_multi_sequence_minmax_scan_adjustment_system_cycles",
                  adjustment},
                 {"simt_multi_sequence_minmax_scan_evidence", fit.evidence}});
    }
  }
  if (plan.candidate == StageKernelRouteKind::AllSIMD && factor == 1 &&
      costTable.routeCompletions.straightLineAddReduction.enabled) {
    bool exactStructure = true;
    int64_t matchingReductions = 0;
    int64_t rows = 0;
    int64_t extent = 0;
    int64_t loads = 0;
    int64_t stores = 0;
    for (const LogicalStageCost &stage : costTable.stages) {
      const bool independentReductionLoop =
          stage.features.hasReduction && stage.features.hasLoop &&
          !stage.features.hasLoopCarriedDataDependency;
      if (hasUnsupportedStraightLineCompletion(stage) &&
          !independentReductionLoop)
        exactStructure = false;
      for (const StageMemoryAccess &access : stage.workload.memoryAccesses) {
        if (access.store)
          ++stores;
        else
          ++loads;
      }
      if (!stage.features.hasReduction)
        continue;
      const auto reduction = singleReductionFacts(stage, true, true);
      if (!reduction || reduction->elementBits != 32) {
        exactStructure = false;
        continue;
      }
      ++matchingReductions;
      rows = reduction->rows;
      extent = reduction->extent;
    }
    const auto &fit = costTable.routeCompletions.straightLineAddReduction;
    exactStructure &= matchingReductions == 1 && stores == 1;
    const bool baseDomain =
        plan.runtimePhysicalProgramCount == 1 &&
        costTable.logicalProgramCountHint == 1 && loads == 1 &&
        rows >= fit.minimumRows && rows <= fit.maximumRows &&
        extent >= fit.minimumExtent && extent <= fit.maximumExtent;
    const bool largeDomain =
        fit.largeMinimumRows > 0 && loads == 2 &&
        rows >= fit.largeMinimumRows && rows <= fit.largeMaximumRows &&
        extent >= fit.largeMinimumExtent && extent <= fit.largeMaximumExtent;
    if (exactStructure && (baseDomain || largeDomain)) {
      const double target = std::max(
          0.0, plan.totalCycles +
                   (largeDomain ? fit.largeAdditionalCompletionSystemCycles
                                : -fit.sharedCompletionSystemCycles));
      const double adjustment = retargetRoute(plan, target);
      setDiagnostics(
          plan,
          {{"simd_straight_line_add_reduction_completion_applied", true},
           {"simd_straight_line_add_reduction_rows", rows},
           {"simd_straight_line_add_reduction_extent", extent},
           {"simd_straight_line_add_reduction_large_domain", largeDomain},
           {"simd_straight_line_add_reduction_adjustment_system_cycles",
            adjustment},
           {"simd_straight_line_add_reduction_evidence",
            costTable.routeCompletions.straightLineAddReduction.evidence}});
    }
  }
  if (plan.candidate == StageKernelRouteKind::AllSIMD && factor == 1 &&
      costTable.routeCompletions.twoLoopSingleReduction.enabled &&
      costTable.sourceLogicalProgramCountHint >=
          costTable.routeCompletions.twoLoopSingleReduction
              .minimumSourcePrograms &&
      costTable.sourceLogicalProgramCountHint <=
          costTable.routeCompletions.twoLoopSingleReduction
              .maximumSourcePrograms &&
      plan.runtimeLoopIterationCount >=
          costTable.routeCompletions.twoLoopSingleReduction
              .minimumRuntimeIterations &&
      plan.runtimeLoopIterationCount <=
          costTable.routeCompletions.twoLoopSingleReduction
              .maximumRuntimeIterations) {
    int64_t independentLoops = 0;
    int64_t matchingReductions = 0;
    bool exactStructure = true;
    for (const LogicalStageCost &stage : costTable.stages) {
      if (stage.model == "independent_pipelined_loop")
        ++independentLoops;
      if (stage.features.hasDot || stage.features.hasAtomicMemory ||
          stage.features.hasPrefixScan || stage.features.hasIndirectMemory ||
          stage.features.hasLoopCarriedDataDependency)
        exactStructure = false;
      if (!stage.features.hasReduction)
        continue;
      const auto reduction = singleReductionFacts(stage, true);
      if (!reduction || reduction->rows != 1 || reduction->elementBits != 32 ||
          reduction->extent != costTable.routeCompletions.twoLoopSingleReduction
                                   .requiredReductionExtent) {
        exactStructure = false;
        continue;
      }
      ++matchingReductions;
    }
    exactStructure &= independentLoops == 2 && matchingReductions == 1;
    if (exactStructure) {
      const double adjustment =
          costTable.routeCompletions.twoLoopSingleReduction
              .firstIterationSystemCycles +
          static_cast<double>(plan.runtimeLoopIterationCount - 1) *
              costTable.routeCompletions.twoLoopSingleReduction
                  .additionalIterationSystemCycles;
      plan.totalCycles += adjustment;
      setDiagnostics(
          plan, {{"simd_two_loop_single_reduction_completion_applied", true},
                 {"simd_two_loop_single_reduction_runtime_iterations",
                  plan.runtimeLoopIterationCount},
                 {"simd_two_loop_single_reduction_adjustment_system_cycles",
                  adjustment},
                 {"simd_two_loop_single_reduction_evidence",
                  costTable.routeCompletions.twoLoopSingleReduction.evidence}});
    }
  }
  applyContiguousMemorySchedule(plan, costTable, logicalPrograms,
                                schedulingSlots);
  applyStridedMemorySchedule(plan, costTable, logicalPrograms, schedulingSlots);
  return true;
}

struct DependencyScheduleEstimate {
  std::string loopStage;
  int64_t iterations = 0;
  int64_t stageCount = 0;
  int64_t dependencyCount = 0;
  double fixedSetupCycles = 0.0;
  double fillCycles = 0.0;
  double initiationIntervalCycles = 0.0;
  double scheduledLoopCycles = 0.0;
  double originalLoopCycles = 0.0;
  bool symbolicallySolved = false;
};

static std::string
dependencyResourceDomain(const LogicalStageCost &stage,
                         const StageImplementation &implementation) {
  return implementation.mode == StageMode::SIMD && stage.features.hasDot
             ? "aic"
             : "aiv";
}

static std::optional<DependencyScheduleEstimate>
estimateDependencySchedule(const StageRoutePlan &plan,
                           const StageCostTable &costTable, size_t shellIndex) {
  if (plan.runtimePhysicalProgramCount != 1 ||
      plan.runtimeStages.size() != costTable.stages.size() ||
      plan.logicalStageCycles.size() != costTable.stages.size() ||
      plan.implementations.size() != costTable.stages.size())
    return std::nullopt;
  const LogicalStageCost &shell = costTable.stages[shellIndex];
  if (shell.model != "loop_carried_recurrence" || shell.iterationCount <= 0 ||
      shell.iterationCount > 64)
    return std::nullopt;

  llvm::SmallVector<size_t> members{shellIndex};
  for (size_t index = 0; index < costTable.stages.size(); ++index) {
    const LogicalStageCost &stage = costTable.stages[index];
    if (!llvm::is_contained(stage.enclosingLoopStages, shell.id))
      continue;
    if (stage.enclosingLoopStages.size() != 1 ||
        stage.iterationCount != shell.iterationCount)
      return std::nullopt;
    members.push_back(index);
  }
  if (members.size() == 1)
    return std::nullopt;
  llvm::sort(members);

  llvm::DenseMap<size_t, size_t> localIndex;
  std::vector<double> duration;
  std::vector<std::string> resource;
  duration.reserve(members.size());
  resource.reserve(members.size());
  DependencyScheduleEstimate estimate;
  estimate.loopStage = shell.id;
  estimate.iterations = shell.iterationCount;
  estimate.stageCount = static_cast<int64_t>(members.size());
  for (auto [position, index] : llvm::enumerate(members)) {
    localIndex.try_emplace(index, position);
    const StageImplementationCost *implementation = findImplementationCost(
        costTable.stages[index], plan.implementations[index]);
    if (!implementation)
      return std::nullopt;
    const double setup = implementation->resources.setup;
    const double cycles = plan.logicalStageCycles[index];
    if (!std::isfinite(cycles) || cycles < setup)
      return std::nullopt;
    estimate.fixedSetupCycles += setup;
    estimate.originalLoopCycles += cycles;
    duration.push_back((cycles - setup) /
                       static_cast<double>(estimate.iterations));
    resource.push_back(dependencyResourceDomain(costTable.stages[index],
                                                plan.implementations[index]));
  }

  std::map<std::string, size_t> stageIndex;
  for (auto [index, stage] : llvm::enumerate(costTable.stages))
    stageIndex.try_emplace(stage.id, index);
  struct Edge {
    size_t source;
    size_t target;
    int64_t distance;
  };
  std::vector<Edge> dependencies;
  for (const StageDependency &edge : costTable.dependencies) {
    if (edge.loopStage != shell.id)
      continue;
    auto source = stageIndex.find(edge.sourceStage);
    auto target = stageIndex.find(edge.targetStage);
    if (source == stageIndex.end() || target == stageIndex.end())
      return std::nullopt;
    auto localSource = localIndex.find(source->second);
    auto localTarget = localIndex.find(target->second);
    if (localSource == localIndex.end() || localTarget == localIndex.end())
      return std::nullopt;
    dependencies.push_back(
        {localSource->second, localTarget->second, edge.iterationDistance});
  }
  estimate.dependencyCount = static_cast<int64_t>(dependencies.size());
  if (dependencies.empty())
    return std::nullopt;

  const size_t stageCount = members.size();
  std::vector<Edge> scheduleEdges = dependencies;
  std::vector<std::vector<size_t>> successors(stageCount);
  std::vector<int64_t> indegree(stageCount, 0);
  const auto addSameIterationEdge = [&](size_t source, size_t target) {
    if (source == target)
      return;
    successors[source].push_back(target);
    ++indegree[target];
  };
  for (const Edge &edge : dependencies) {
    if (edge.distance < 0 || edge.distance > 1)
      return std::nullopt;
    if (edge.distance == 0)
      addSameIterationEdge(edge.source, edge.target);
  }

  std::map<std::string, size_t> firstResourceStage;
  std::map<std::string, size_t> lastResourceStage;
  for (size_t stage = 0; stage < stageCount; ++stage) {
    auto previous = lastResourceStage.find(resource[stage]);
    if (previous == lastResourceStage.end())
      firstResourceStage.try_emplace(resource[stage], stage);
    else {
      addSameIterationEdge(previous->second, stage);
      scheduleEdges.push_back({previous->second, stage, 0});
    }
    lastResourceStage[resource[stage]] = stage;
  }
  for (const auto &[domain, last] : lastResourceStage)
    scheduleEdges.push_back({last, firstResourceStage.at(domain), 1});

  std::queue<size_t> ready;
  for (size_t stage = 0; stage < stageCount; ++stage)
    if (indegree[stage] == 0)
      ready.push(stage);
  std::vector<double> phase(stageCount, 0.0);
  size_t scheduled = 0;
  while (!ready.empty()) {
    const size_t stage = ready.front();
    ready.pop();
    ++scheduled;
    const double end = phase[stage] + duration[stage];
    estimate.fillCycles = std::max(estimate.fillCycles, end);
    for (size_t successor : successors[stage]) {
      phase[successor] = std::max(phase[successor], end);
      if (--indegree[successor] == 0)
        ready.push(successor);
    }
  }
  if (scheduled != stageCount)
    return std::nullopt;

  const double firstIterationFill = estimate.fillCycles;
  // A periodic schedule has phase(v, t) = phase(v) + t * II. Every edge
  // therefore imposes phase(v) >= phase(u) + duration(u) - distance * II.
  // Solve the resulting maximum-cycle-ratio problem on the Stage graph; no
  // concrete trip count is sampled.
  const auto hasPositiveCycle = [&](double interval) {
    std::vector<double> distance(stageCount, 0.0);
    for (size_t iteration = 0; iteration < stageCount; ++iteration) {
      bool changed = false;
      for (const Edge &edge : scheduleEdges) {
        const double candidate = distance[edge.source] + duration[edge.source] -
                                 static_cast<double>(edge.distance) * interval;
        if (candidate <= distance[edge.target])
          continue;
        distance[edge.target] = candidate;
        changed = true;
      }
      if (!changed)
        return false;
      if (iteration + 1 == stageCount)
        return true;
    }
    return false;
  };

  double lower = 0.0;
  double upper = std::accumulate(duration.begin(), duration.end(), 0.0);
  if (!std::isfinite(upper) || hasPositiveCycle(upper))
    return std::nullopt;
  for (unsigned iteration = 0; iteration < 80; ++iteration) {
    const double middle = (lower + upper) / 2.0;
    if (hasPositiveCycle(middle))
      lower = middle;
    else
      upper = middle;
  }
  const double initiationInterval = upper;

  // Recover one feasible periodic phase vector at the solved II. Requiring its
  // first fill to match the acyclic first iteration keeps the production
  // formula exact from q=1; otherwise the existing route cost is retained.
  std::fill(phase.begin(), phase.end(), 0.0);
  for (size_t iteration = 1; iteration < stageCount; ++iteration)
    for (const Edge &edge : scheduleEdges)
      phase[edge.target] =
          std::max(phase[edge.target],
                   phase[edge.source] + duration[edge.source] -
                       static_cast<double>(edge.distance) * initiationInterval);
  double periodicFill = 0.0;
  for (size_t stage = 0; stage < stageCount; ++stage)
    periodicFill = std::max(periodicFill, phase[stage] + duration[stage]);
  const double tolerance =
      1.0e-8 * std::max({1.0, firstIterationFill, periodicFill});
  if (std::abs(periodicFill - firstIterationFill) > tolerance)
    return std::nullopt;
  estimate.fillCycles = periodicFill;
  if (!std::isfinite(estimate.fillCycles) ||
      !std::isfinite(initiationInterval) || initiationInterval < 0.0)
    return std::nullopt;
  estimate.initiationIntervalCycles = initiationInterval;
  estimate.scheduledLoopCycles =
      estimate.fixedSetupCycles + estimate.fillCycles +
      static_cast<double>(estimate.iterations - 1) * initiationInterval;
  estimate.symbolicallySolved = true;
  return estimate;
}

static void analyzeStageDependencySchedules(StageRoutePlan &plan,
                                            const StageCostTable &costTable) {
  std::optional<DependencyScheduleEstimate> result;
  int64_t recurrenceCount = 0;
  bool unsupported = false;
  for (size_t index = 0; index < costTable.stages.size(); ++index) {
    if (costTable.stages[index].model != "loop_carried_recurrence")
      continue;
    ++recurrenceCount;
    auto estimate = estimateDependencySchedule(plan, costTable, index);
    if (!estimate) {
      unsupported = true;
      continue;
    }
    result = std::move(estimate);
  }
  if (recurrenceCount > 1) {
    plan.diagnostic<std::string>("stage_dependency_schedule_status") =
        "multiple_or_nested_recurrences_unsupported";
    plan.diagnostic<std::string>("stage_dependency_schedule_fallback") =
        "existing_route_cost";
    return;
  }
  if (unsupported) {
    plan.diagnostic<std::string>("stage_dependency_schedule_status") =
        "symbolic_solve_failed";
    plan.diagnostic<std::string>("stage_dependency_schedule_fallback") =
        "existing_route_cost";
    return;
  }
  if (!result) {
    plan.diagnostic<std::string>("stage_dependency_schedule_status") =
        "unavailable";
    plan.diagnostic<std::string>("stage_dependency_schedule_fallback") =
        "existing_route_cost";
    return;
  }
  const double scheduledTotal = plan.totalCycles - result->originalLoopCycles +
                                result->scheduledLoopCycles;
  plan.diagnostic<std::string>("stage_dependency_schedule_status") =
      result->symbolicallySolved ? "symbolic_affine" : "unavailable";
  plan.diagnostic<std::string>("stage_dependency_schedule_solver") =
      "periodic_difference_constraints_v1";
  plan.diagnostic<std::string>("stage_dependency_schedule_loop_stage") =
      result->loopStage;
  plan.diagnostic<int64_t>("stage_dependency_schedule_iterations") =
      result->iterations;
  plan.diagnostic<int64_t>("stage_dependency_schedule_stage_count") =
      result->stageCount;
  plan.diagnostic<int64_t>("stage_dependency_schedule_edge_count") =
      result->dependencyCount;
  plan.diagnostic<double>("stage_dependency_schedule_fill_system_cycles") =
      result->fillCycles;
  plan.diagnostic<double>(
      "stage_dependency_schedule_fixed_setup_system_cycles") =
      result->fixedSetupCycles;
  plan.diagnostic<double>(
      "stage_dependency_schedule_initiation_interval_system_cycles") =
      result->initiationIntervalCycles;
  plan.diagnostic<double>("stage_dependency_schedule_loop_system_cycles") =
      result->scheduledLoopCycles;
  plan.diagnostic<double>("stage_dependency_schedule_total_system_cycles") =
      scheduledTotal;
  plan.diagnostic<double>(
      "stage_dependency_schedule_adjustment_system_cycles") =
      scheduledTotal - plan.totalCycles;
  const bool apply =
      costTable.stageDependencyScheduleEnabled && result->symbolicallySolved;
  plan.diagnostic<bool>("stage_dependency_schedule_applied") = apply;
  if (apply) {
    plan.totalCycles = scheduledTotal;
  } else {
    plan.diagnostic<std::string>("stage_dependency_schedule_fallback") =
        "existing_route_cost";
  }
}

llvm::Expected<StageCostModelSummary>
mlir::ascend::solveStageRoutes(const StageCostTable &costTable,
                               const ScopeHandoffCost &scopeHandoff) {
  if (costTable.stages.empty())
    return llvm::createStringError(std::errc::invalid_argument,
                                   "stage route model requires at least one "
                                   "logical stage");
  if (!scopeHandoff.isValid())
    return llvm::createStringError(std::errc::invalid_argument,
                                   "scope/CV fixed costs and partition "
                                   "efficiency must be finite and in range, "
                                   "and handoff rates must be finite and "
                                   "positive");

  auto implementationFactors = [](const LogicalStageCost &stage,
                                  bool localScope) {
    llvm::SmallVector<int64_t> factors;
    for (const StageImplementationCost &cost : stage.implementations)
      if (cost.implementation.mode == StageMode::SIMT &&
          cost.implementation.localScope == localScope &&
          (localScope || cost.implementation.aivSubblocks == 1) &&
          !llvm::is_contained(factors, cost.implementation.superblockFactor))
        factors.push_back(cost.implementation.superblockFactor);
    llvm::sort(factors);
    return factors;
  };

  // A whole-kernel SIMT route uses one factor for every Stage, so only
  // factors with a measured implementation in every Stage are candidates.
  llvm::SmallVector<int64_t> allSimtFactors =
      implementationFactors(costTable.stages.front(), false);
  for (const LogicalStageCost &stage : llvm::drop_begin(costTable.stages)) {
    const llvm::SmallVector<int64_t> stageFactors =
        implementationFactors(stage, false);
    llvm::erase_if(allSimtFactors, [&](int64_t factor) {
      return !llvm::is_contained(stageFactors, factor);
    });
  }

  // A Mixed route materializes only one local SIMT Stage. Try every factor
  // offered by any local implementation; buildPlan performs the final route
  // legality checks.
  llvm::SmallVector<int64_t> mixedFactors;
  for (const LogicalStageCost &stage : costTable.stages) {
    const llvm::SmallVector<int64_t> stageFactors =
        implementationFactors(stage, true);
    for (int64_t factor : stageFactors)
      if (!llvm::is_contained(mixedFactors, factor))
        mixedFactors.push_back(factor);
  }
  llvm::sort(mixedFactors);

  llvm::StringSet<> stageIds;
  for (const LogicalStageCost &stage : costTable.stages)
    stageIds.insert(stage.id);
  for (const StageDependency &dependency : costTable.dependencies)
    if (!dependency.isValid() ||
        (!dependency.loopStage.empty() &&
         !stageIds.contains(dependency.loopStage)) ||
        !stageIds.contains(dependency.sourceStage) ||
        !stageIds.contains(dependency.targetStage))
      return llvm::createStringError(
          std::errc::invalid_argument,
          "stage route model received an invalid Stage dependency");

  auto findImplementation = [](const LogicalStageCost &stage, StageMode mode,
                               int64_t factor, bool localScope,
                               int64_t subblocks =
                                   1) -> const StageImplementationCost * {
    for (const StageImplementationCost &cost : stage.implementations)
      if (cost.implementation.mode == mode &&
          cost.implementation.superblockFactor == factor &&
          cost.implementation.localScope == localScope &&
          cost.implementation.aivSubblocks == subblocks)
        return &cost;
    return nullptr;
  };

  auto hasCube = [&](const StageRoutePlan &plan) {
    for (size_t i = 0; i < plan.implementations.size(); ++i)
      if (costTable.stages[i].features.hasDot &&
          plan.implementations[i].mode == StageMode::SIMD)
        return true;
    return false;
  };
  const bool hasUnlowerableSimdMaskedLoadedIndexVector =
      llvm::any_of(costTable.stages, [](const LogicalStageCost &stage) {
        // All-D GM stages support masked scalar-loop SIMD lowering, and
        // partial-continuous tile stages lower via contiguous row DMA loops.
        // Keep the historical row-coalescing protection for other stage kinds:
        // model applicability (and density knowledge) is not backend legality.
        if (stage.model == "indirect_gather_memory" ||
            stage.model == "partial_continuous_tile_memory")
          return false;
        return llvm::any_of(
            stage.workload.memoryAccesses, [](const StageMemoryAccess &access) {
              if (!access.addressDependsOnLoadedIndex || !access.masked ||
                  access.provenContiguousElements() != 1)
                return false;
              int64_t elements = 1;
              for (int64_t extent : access.shape) {
                if (extent <= 0 || elements > 1)
                  break;
                elements *= extent;
              }
              return elements > 1;
            });
      });
  auto buildPlan = [&](StageKernelRouteKind kind, int64_t factor,
                       int64_t subblocks = 1) -> StageRoutePlan {
    StageRoutePlan plan;
    plan.candidate = kind;
    plan.routeSuperblockFactor = factor;
    // Row coalescing can turn a scalar, loaded-index access into a masked
    // vector gather.
    if (kind == StageKernelRouteKind::Mixed &&
        hasUnlowerableSimdMaskedLoadedIndexVector) {
      plan.ineligibilityReason = "masked_loaded_index_vector_gather_not_"
                                 "materializable_in_simd_backend";
      return plan;
    }
    struct MixedChoice {
      const StageImplementationCost *simd = nullptr;
      const StageImplementationCost *simt = nullptr;
      double simdCycles = std::numeric_limits<double>::infinity();
      double simtCycles = std::numeric_limits<double>::infinity();
    };
    std::vector<MixedChoice> mixedChoices;
    mixedChoices.reserve(costTable.stages.size());
    for (const LogicalStageCost &stage : costTable.stages) {
      for (const StageImplementationCost &cost : stage.implementations)
        if (!cost.isValid())
          return plan;

      const StageImplementationCost *selected = nullptr;
      double stageCycles = 0.0;
      if (kind == StageKernelRouteKind::AllSIMD) {
        selected = findImplementation(stage, StageMode::SIMD, 1, false);
      } else if (kind == StageKernelRouteKind::AllSIMT) {
        selected = findImplementation(stage, StageMode::SIMT, factor, false);
      } else {
        const StageImplementationCost *simd =
            findImplementation(stage, StageMode::SIMD, 1, false);
        // Enumerate CV and vector-only Mixed contexts separately. A candidate
        // cannot borrow a half-LB price after removing its last Cube stage.
        if (costTable.cvAivSubblocks > 1 && subblocks == 1 &&
            stage.features.hasDot)
          simd = nullptr;
        const StageImplementationCost *simt =
            findImplementation(stage, StageMode::SIMT, factor, true, subblocks);
        const double simdCycles = simd
                                      ? mixedBaseStageCost(stage, *simd, factor)
                                      : std::numeric_limits<double>::infinity();
        const double simtCycles =
            simt ? mixedEquivalentStageCost(stage, *simt, scopeHandoff)
                 : std::numeric_limits<double>::infinity();
        selected = simtCycles < simdCycles ? simt : simd;
        stageCycles = std::min(simdCycles, simtCycles);
        mixedChoices.push_back({simd, simt, simdCycles, simtCycles});
      }
      if (!selected)
        return plan;
      if (kind != StageKernelRouteKind::Mixed)
        stageCycles = selected->totalCycles;

      const double scopeHandoffCycles =
          stageCycles -
          mixedBodyStageCost(stage, *selected, factor, scopeHandoff);
      plan.implementations.push_back(selected->implementation);
      plan.scopeHandoffCycles.push_back(scopeHandoffCycles);
      plan.logicalStageCycles.push_back(stageCycles);
      plan.totalCycles += stageCycles;
    }
    if (kind == StageKernelRouteKind::Mixed) {
      {
        // A Mixed route currently materializes exactly one local SIMT scope.
        size_t bestSimtIndex = mixedChoices.size();
        double bestTotal = std::numeric_limits<double>::infinity();
        for (size_t simtIndex = 0; simtIndex < mixedChoices.size();
             ++simtIndex) {
          const MixedChoice &simtChoice = mixedChoices[simtIndex];
          if (!simtChoice.simt)
            continue;
          double candidateTotal = simtChoice.simtCycles;
          bool candidateLegal = mixedChoices.size() > 1;
          StageRoutePlan trial;
          trial.candidate = kind;
          trial.routeSuperblockFactor = factor;
          for (size_t index = 0; index < mixedChoices.size(); ++index) {
            const MixedChoice &choice = mixedChoices[index];
            const StageImplementationCost *selected =
                index == simtIndex ? choice.simt : choice.simd;
            if (!selected) {
              candidateLegal = false;
              break;
            }
            const double selectedCycles =
                index == simtIndex ? choice.simtCycles : choice.simdCycles;
            candidateTotal += index == simtIndex ? 0.0 : choice.simdCycles;
            trial.implementations.push_back(selected->implementation);
            trial.scopeHandoffCycles.push_back(
                selectedCycles - mixedBodyStageCost(costTable.stages[index],
                                                    *selected, factor,
                                                    scopeHandoff));
            trial.logicalStageCycles.push_back(selectedCycles);
          }
          candidateLegal &=
              subblocks == (hasCube(trial) ? costTable.cvAivSubblocks : 1);
          // Rank with the SAME parent Q for SIMD and local SIMT. CV1:2 has
          // already partitioned the SIMT payload; it must not divide Q again.
          const bool haveRuntimeSchedule =
              costTable.logicalProgramCountHint > 0 &&
              costTable.physicalCoreCountHint > 0;
          if (haveRuntimeSchedule && candidateLegal)
            candidateTotal =
                applyRuntimeSchedule(trial, costTable, scopeHandoff)
                    ? trial.totalCycles
                    : std::numeric_limits<double>::infinity();
          if (candidateLegal && candidateTotal < bestTotal) {
            bestTotal = candidateTotal;
            bestSimtIndex = simtIndex;
          }
        }
        if (bestSimtIndex == mixedChoices.size()) {
          StageRoutePlan invalid;
          invalid.candidate = kind;
          return invalid;
        }

        plan.implementations.clear();
        plan.scopeHandoffCycles.clear();
        plan.logicalStageCycles.clear();
        plan.totalCycles = 0.0;
        for (size_t index = 0; index < mixedChoices.size(); ++index) {
          const MixedChoice &choice = mixedChoices[index];
          const StageImplementationCost *selected =
              index == bestSimtIndex ? choice.simt : choice.simd;
          const double selectedCycles =
              index == bestSimtIndex ? choice.simtCycles : choice.simdCycles;
          plan.implementations.push_back(selected->implementation);
          plan.scopeHandoffCycles.push_back(
              selectedCycles - mixedBodyStageCost(costTable.stages[index],
                                                  *selected, factor,
                                                  scopeHandoff));
          plan.logicalStageCycles.push_back(selectedCycles);
          plan.totalCycles += selectedCycles;
        }
      }

      auto countMode = [&](StageMode mode) {
        return llvm::count_if(plan.implementations, [&](const auto &selected) {
          return selected.mode == mode;
        });
      };
      auto forceOneMode = [&](StageMode required, bool requireCube = false) {
        size_t bestIndex = plan.implementations.size();
        double bestPenalty = std::numeric_limits<double>::infinity();
        for (size_t index = 0; index < mixedChoices.size(); ++index) {
          if (requireCube && !costTable.stages[index].features.hasDot)
            continue;
          const MixedChoice &choice = mixedChoices[index];
          const StageImplementationCost *replacement =
              required == StageMode::SIMD ? choice.simd : choice.simt;
          if (!replacement)
            continue;
          const double replacementCycles = required == StageMode::SIMD
                                               ? choice.simdCycles
                                               : choice.simtCycles;
          const double penalty =
              replacementCycles - plan.logicalStageCycles[index];
          if (penalty < bestPenalty) {
            bestPenalty = penalty;
            bestIndex = index;
          }
        }
        if (bestIndex == plan.implementations.size())
          return false;
        const MixedChoice &choice = mixedChoices[bestIndex];
        const StageImplementationCost *replacement =
            required == StageMode::SIMD ? choice.simd : choice.simt;
        const double replacementCycles =
            required == StageMode::SIMD ? choice.simdCycles : choice.simtCycles;
        plan.totalCycles +=
            replacementCycles - plan.logicalStageCycles[bestIndex];
        plan.implementations[bestIndex] = replacement->implementation;
        plan.logicalStageCycles[bestIndex] = replacementCycles;
        plan.scopeHandoffCycles[bestIndex] =
            replacementCycles - mixedBodyStageCost(costTable.stages[bestIndex],
                                                   *replacement, factor,
                                                   scopeHandoff);
        return true;
      };

      // Mixed is a constrained candidate, not the unconstrained per-Stage
      // minimum.
      if ((subblocks > 1 && !hasCube(plan) &&
           !forceOneMode(StageMode::SIMD, true)) ||
          (countMode(StageMode::SIMT) == 0 && !forceOneMode(StageMode::SIMT)) ||
          (countMode(StageMode::SIMD) == 0 && !forceOneMode(StageMode::SIMD)) ||
          countMode(StageMode::SIMD) == 0 || countMode(StageMode::SIMT) == 0 ||
          subblocks != (hasCube(plan) ? costTable.cvAivSubblocks : 1)) {
        StageRoutePlan invalid;
        invalid.candidate = kind;
        return invalid;
      }
    }
    if (!applyRuntimeSchedule(plan, costTable, scopeHandoff)) {
      StageRoutePlan invalid;
      invalid.candidate = kind;
      return invalid;
    }
    analyzeStageDependencySchedules(plan, costTable);
    plan.legal = true;
    return plan;
  };

  auto bestFactoredPlan = [&](StageKernelRouteKind kind,
                              std::vector<StageRoutePlan> *candidates) {
    StageRoutePlan best;
    best.candidate = kind;
    for (int64_t factor : mixedFactors) {
      const int64_t maximumSubblocks =
          kind == StageKernelRouteKind::Mixed ? costTable.cvAivSubblocks : 1;
      for (int64_t subblocks = 1; subblocks <= maximumSubblocks; ++subblocks) {
        StageRoutePlan candidate = buildPlan(kind, factor, subblocks);
        if (candidate.legal && candidates)
          candidates->push_back(candidate);
        if (candidate.legal &&
            (!best.legal || candidate.totalCycles < best.totalCycles))
          best = std::move(candidate);
        else if (!best.legal && best.ineligibilityReason.empty() &&
                 !candidate.ineligibilityReason.empty())
          best.ineligibilityReason = candidate.ineligibilityReason;
      }
    }
    return best;
  };

  StageCostModelSummary result;
  result.applied = true;
  result.operationOwnershipComplete = costTable.operationOwnershipComplete;
  result.modeledOperationCount = costTable.modeledOperationCount;
  result.profileVersion = costTable.profileVersion;
  result.stages = costTable.stages;
  result.scopeHandoff = scopeHandoff;
  result.dependencies = costTable.dependencies;
  result.allSimd = buildPlan(StageKernelRouteKind::AllSIMD, 1);
  for (int64_t factor : allSimtFactors) {
    StageRoutePlan plan = buildPlan(StageKernelRouteKind::AllSIMT, factor);
    if (plan.legal)
      result.allSimtFactorPlans.emplace(factor, std::move(plan));
  }
  for (const auto &[factor, plan] : result.allSimtFactorPlans) {
    if (factor > 1 && plan.runtimeFullGroupCount == 0)
      continue;
    if (!result.allSimt.legal || plan.totalCycles < result.allSimt.totalCycles)
      result.allSimt = plan;
  }
  result.mixed =
      bestFactoredPlan(StageKernelRouteKind::Mixed, &result.mixedFactorPlans);
  const bool cubeContext =
      llvm::any_of(costTable.stages,
                   [](const auto &stage) { return stage.features.hasDot; });
  result.calibrationLogicalPrograms = costTable.logicalProgramCountHint;
  result.calibrationSchedulingSlots =
      cubeContext && costTable.physicalAiCoreCountHint > 0
          ? costTable.physicalAiCoreCountHint
          : costTable.physicalCoreCountHint;
  result.calibrationAivPartitions = cubeContext ? costTable.cvAivSubblocks : 1;
  removeAutoBlockifyCostFromAllSIMD(result.allSimd, costTable);
  if (result.allSimd.diagnostic<bool>(
          "simd_multi_result_prefix_scan_completion_applied")) {
    const double adjustment =
        result.allSimd.diagnostic<double>(
            "simd_multi_result_prefix_scan_route_target_system_cycles") -
        result.allSimd.totalCycles;
    result.allSimd.totalCycles = result.allSimd.diagnostic<double>(
        "simd_multi_result_prefix_scan_route_target_system_cycles");
    for (size_t index = 0; index < costTable.stages.size(); ++index) {
      if (costTable.stages[index].workload.prefixScanCounts.empty())
        continue;
      result.allSimd.logicalStageCycles[index] =
          std::max(0.0, result.allSimd.logicalStageCycles[index] + adjustment);
      break;
    }
    result.allSimd.diagnostic<double>(
        "simd_multi_result_prefix_scan_adjustment_system_cycles") += adjustment;
  }
  if (hasUnlowerableSimdMaskedLoadedIndexVector && result.allSimd.legal) {
    result.allSimd.legal = false;
    result.allSimd.diagnosticCostAvailable = true;
    result.allSimd.ineligibilityReason =
        "masked_loaded_index_vector_gather_not_materializable_in_simd_backend";
  }

  return result;
}
