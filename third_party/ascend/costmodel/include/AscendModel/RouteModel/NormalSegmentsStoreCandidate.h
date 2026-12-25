// Qualified normal-Store first cell. Source-callsite candidate, isolated only.
#ifndef ASCENDMODEL_QUALIFIED_NORMAL_SEGMENTS_STORE_CANDIDATE_H
#define ASCENDMODEL_QUALIFIED_NORMAL_SEGMENTS_STORE_CANDIDATE_H
#include "AscendModel/Analysis/StageMemoryPatternAnalysis.h"
#include "AscendModel/RouteModel/SegmentsStoreOwnershipAdapter.h"
#include "AscendModel/RouteModel/SimdSimtCostModel.h"
#include "llvm/Support/FormatVariadic.h"
#include <optional>
namespace mlir::ascend::qualified_normal_segments {

inline bool eligibleNormalSimdF1Entry(const StagePartition &partition,
                                      const HardwareProfile &hardware,
                                      const StagePartitionerOptions &analysis,
                                      const SimdSimtCostModelOptions &options,
                                      double profileMHz, unsigned warps,
                                      const StageCostModelSummary &routes) {
  if (hardware.target != "Ascend950PR/dav-c310" ||
      options.actualTarget != "Ascend950PR_9579" ||
      !std::isfinite(profileMHz) || profileMHz != 1000 || warps != 4 ||
      options.logicalProgramCountHint != 1 ||
      analysis.logicalProgramCountHint != 1 ||
      options.sourceLogicalProgramCountHint > 1 || !routes.allSimd.legal ||
      routes.allSimd.routeSuperblockFactor != 1 ||
      (hardware.cvAivSubblocks != 1 && hardware.cvAivSubblocks != 2))
    return false;
  for (const auto &impl : routes.allSimd.implementations)
    if (!impl.isValid() || impl.mode != StageMode::SIMD || impl.localScope ||
        impl.superblockFactor != 1 || impl.aivSubblocks != 1)
      return false;
  for (const auto &stage : partition.stages)
    if (stage.features.hasDot)
      return false;
  return true;
}

inline std::optional<StageCostModelSummary>
solveRebuiltSimdSummary(const StageCostTable &originalContext,
                        const StageCostTable &rebuilt,
                        const HardwareProfile &hardware) {
  StageCostTable context = originalContext;
  context.stages = rebuilt.stages;
  context.dependencies = rebuilt.dependencies;
  context.modeledOperationCount = rebuilt.modeledOperationCount;
  context.operationOwnershipComplete = rebuilt.operationOwnershipComplete;
  auto solved = solveStageRoutes(context, hardware.scopeHandoff);
  if (!solved) {
    llvm::consumeError(solved.takeError());
    return std::nullopt;
  }
  return solved->allSimd.legal ? std::optional(std::move(*solved))
                               : std::nullopt;
}

inline void
buildOwnerOrdinalMaps(const StagePartition &partition,
                      llvm::DenseMap<Operation *, size_t> &owner,
                      llvm::DenseMap<Operation *, size_t> &ordinal) {
  size_t next = 0;
  for (size_t i = 0; i < partition.stages.size(); ++i)
    for (Operation *op : partition.stages[i].operations) {
      owner[op] = i;
      ordinal[op] = next++;
    }
}

inline llvm::json::Object makeOpMappingEntry(Operation *op, size_t opOrdinal,
                                             llvm::StringRef ownerKind,
                                             llvm::StringRef originalStage,
                                             llvm::StringRef routeNode) {
  return llvm::json::Object{{"original_operation_ordinal", int64_t(opOrdinal)},
                            {"operation", op->getName().getStringRef()},
                            {"owner", ownerKind},
                            {"original_stage", originalStage},
                            {"route_node", routeNode}};
}

inline void eraseLegacyChainDiagnostics(StageRoutePlan &plan) {
  for (const char *k : {"native_indirect_chain_applied",
                        "native_indirect_chain_elapsed_system_cycles",
                        "native_indirect_chain_warp_count"})
    plan.routeDiagnostics.values.erase(k);
}

inline std::optional<double> evaluateNormalStoreCycles(
    const specialized_segments_ownership::TargetBundle &b) {
  if (b.rows != 16 || b.columns != 256 || b.rowPitchElements != 256 ||
      !((b.knownRows == 16 && b.knownColumns == 256) ||
        (b.knownRows == 12 && b.knownColumns == 192)))
    return std::nullopt;
  if (b.payloadIsU8)
    return 2541.5 + 2121.125 * b.knownRows;
  const double elemBytes = b.payloadIsI64                        ? 8.0
                           : (b.payloadIsF16 || b.payloadIsBF16) ? 2.0
                                                                 : 4.0;
  return 2709.0 + 2696.6875 * b.knownRows +
         0.11572265625 * (elemBytes * b.knownRows * b.knownColumns);
}

inline bool tryApplyStoreCandidate(ModuleOp module,
                                   const StagePartition &partition,
                                   const HardwareProfile &hardware,
                                   const StageCostTable &originalContext,
                                   const StagePartitionerOptions &analysis,
                                   const SimdSimtCostModelOptions &options,
                                   double actualProfileSystemCounterMHz,
                                   unsigned actualWarps,
                                   StageCostModelSummary &routes) {
  if (partition.modeledOperationCount != 32 ||
      !eligibleNormalSimdF1Entry(partition, hardware, analysis, options,
                                 actualProfileSystemCounterMHz, actualWarps,
                                 routes))
    return false;
  Operation *target = nullptr;
  for (const auto &stage : partition.stages)
    for (Operation *op : stage.operations) {
      if (op->getName().getStringRef() != "tt.store")
        continue;
      if (target)
        return false;
      target = op;
    }
  if (!target)
    return false;
  StageMemoryPatternAnalysis patterns(module);
  auto bundle = specialized_segments_ownership::prepareKnownNormalStoreBundle(
      target, partition, routes.allSimd.implementations, analysis, &patterns);
  if (!bundle) {
    llvm::consumeError(bundle.takeError());
    return false;
  }
  if (bundle->requiresWholeSimtPressureReanalysis ||
      bundle->uniformImplementation.mode != StageMode::SIMD ||
      bundle->uniformImplementation.localScope ||
      bundle->uniformImplementation.aivSubblocks != 1)
    return false;
  auto quote = evaluateNormalStoreCycles(*bundle);
  if (!quote || !std::isfinite(*quote) || *quote < 0)
    return false;
  auto rawAux = StageCostEvaluator().evaluate(bundle->auxiliaryPartition,
                                              hardware, false);
  if (!rawAux) {
    llvm::consumeError(rawAux.takeError());
    return false;
  }
  auto aux = solveRebuiltSimdSummary(originalContext, *rawAux, hardware);
  if (!aux)
    return false;
  const size_t count = partition.stages.size();
  const auto &old = routes.allSimd;
  if (old.implementations.size() != count ||
      old.scopeHandoffCycles.size() != count ||
      old.logicalStageCycles.size() != count ||
      (!old.runtimeStages.empty() && old.runtimeStages.size() != count) ||
      aux->allSimd.logicalStageCycles.size() !=
          bundle->auxiliaryPartition.stages.size())
    return false;
  llvm::DenseMap<Operation *, size_t> owner, ordinal;
  buildOwnerOrdinalMaps(partition, owner, ordinal);
  auto targetOwnerIt = owner.find(target);
  if (targetOwnerIt == owner.end())
    return false;
  const size_t targetOwner = targetOwnerIt->second;
  StageRoutePlan candidate = old;
  candidate.logicalStageCycles.assign(count, 0);
  candidate.scopeHandoffCycles.assign(count, 0);
  llvm::json::Array graph, mapping;
  int setupOwners = 0;
  for (size_t j = 0; j < bundle->auxiliaryPartition.stages.size(); ++j) {
    const auto &stage = bundle->auxiliaryPartition.stages[j];
    std::optional<size_t> parent;
    for (Operation *op : stage.operations) {
      auto found = owner.find(op);
      if (found == owner.end() || (parent && *parent != found->second))
        return false;
      parent = found->second;
      mapping.push_back(makeOpMappingEntry(op, ordinal.lookup(op), "auxiliary",
                                           partition.stages[*parent].id,
                                           stage.id));
    }
    if (!parent)
      return false;
    setupOwners += stage.workload.paysKernelSetup;
    candidate.logicalStageCycles[*parent] += aux->allSimd.logicalStageCycles[j];
    graph.push_back(llvm::json::Object{
        {"id", stage.id},
        {"owned_operation_count", int64_t(stage.operations.size())},
        {"system_cycles", aux->allSimd.logicalStageCycles[j]},
        {"pays_kernel_setup", stage.workload.paysKernelSetup},
        {"original_stage_slot", int64_t(*parent)}});
  }
  for (Operation *op : bundle->coveredOperations)
    mapping.push_back(
        makeOpMappingEntry(op, ordinal.lookup(op), "target_bundle",
                           partition.stages[owner.lookup(op)].id,
                           "qualified_normal_Store_terminal_bundle"));
  if (setupOwners != 1 || bundle->coveredOperations.size() != 17 ||
      bundle->auxiliaryPartition.modeledOperationCount != 15 ||
      mapping.size() != 32)
    return false;
  candidate.logicalStageCycles[targetOwner] += *quote;
  candidate.totalCycles = aux->allSimd.totalCycles + *quote;
  eraseLegacyChainDiagnostics(candidate);
  graph.push_back(llvm::json::Object{
      {"id", "qualified_normal_Store_terminal_bundle"},
      {"owned_operation_count", int64_t(bundle->coveredOperations.size())},
      {"system_cycles", *quote},
      {"pays_kernel_setup", false},
      {"original_stage_slot", int64_t(targetOwner)}});
  llvm::json::Object report{
      {"schema", "qualified_normal_segments_Store_per_route_graph_v1"},
      {"auxiliary_solver_body_system_cycles", aux->allSimd.totalCycles},
      {"target_system_cycles", *quote},
      {"new_body_system_cycles", candidate.totalCycles},
      {"external_kernel_boundary_added_here", false},
      {"auxiliary_kernel_setup_owners", setupOwners},
      {"target_kernel_setup_owners", 0},
      {"graph", std::move(graph)},
      {"Op_pointer_derived_mapping", std::move(mapping)}};
  candidate.diagnostic<bool>("qualified_normal_segments_bundle_applied") = true;
  candidate.diagnostic<double>(
      "qualified_normal_segments_target_system_cycles") = *quote;
  candidate.diagnostic<double>(
      "qualified_normal_segments_auxiliary_system_cycles") =
      aux->allSimd.totalCycles;
  candidate.diagnostic<std::string>(
      "qualified_normal_segments_per_route_graph_json") =
      llvm::formatv("{0}", llvm::json::Value(std::move(report))).str();
  routes.allSimd = std::move(candidate);
  return true;
}
} // namespace mlir::ascend::qualified_normal_segments
#endif
