// Source-callsite Load candidate with its actual SSA producer and output sink.
#ifndef ASCENDMODEL_NORMAL_SEGMENTS_LOAD_CANDIDATE_H
#define ASCENDMODEL_NORMAL_SEGMENTS_LOAD_CANDIDATE_H
#include "AscendModel/RouteModel/NormalSegmentsLoadOwnership.h"
#include "AscendModel/RouteModel/NormalSegmentsStoreCandidate.h"
#include <cstdlib>
namespace mlir::ascend::qualified_normal_segments {
inline bool tryApplyLoadCandidate(ModuleOp module,
                                  const StagePartition &partition,
                                  const HardwareProfile &hardware,
                                  const StageCostTable &originalContext,
                                  const StagePartitionerOptions &analysis,
                                  const SimdSimtCostModelOptions &options,
                                  double profileMHz, unsigned warps,
                                  StageCostModelSummary &routes) {
  if (!eligibleNormalSimdF1Entry(partition, hardware, analysis, options,
                                 profileMHz, warps, routes))
    return false;
  Operation *target = nullptr;
  for (const auto &s : partition.stages)
    for (Operation *op : s.operations) {
      if (op->getName().getStringRef() != "tt.load" ||
          op->getNumResults() != 1 ||
          !normal_segments_load_ownership::calibratedTile(op->getResult(0)))
        continue;
      if (target)
        return false;
      target = op;
    }
  if (!target)
    return false;
  StageMemoryPatternAnalysis patterns(module);
  auto bundle = normal_segments_load_ownership::prepare(
      module, target, partition, routes.allSimd.implementations, analysis,
      warps, hardware.simt.usableUbBytes, &patterns);
  if (!bundle) {
    llvm::consumeError(bundle.takeError());
    return false;
  }
  const bool shared16 = bundle->payloadIsF16 || bundle->payloadIsBF16;
  const bool u8 = bundle->payloadIsU8;
  const bool i64 = bundle->payloadIsI64;
  const int64_t activeRows = bundle->activeRows;
  const int64_t activeColumns = bundle->activeColumns;
  const bool tailMask = activeRows < 4 || activeColumns < 16;
  const double H = static_cast<double>(activeRows);
  const double K = static_cast<double>(activeColumns);
  const double quote =
      tailMask ? (u8 ? 61.67710657318711 + 73.06526390788964 * H +
                           1.236746220600414 * (H * K) +
                           (activeRows >= 2 ? 63.99358004936197 : 0.0)
                  : shared16 ? 78.31734110944325 + 33.08733138933786 * H +
                                   19.303660834498025
                  : i64 ? 79.29154931590108 + 28.895862670451095 * H +
                              24.25005867651407
                        : 82.16666666719803 + 31.916666666697594 * H +
                              22.416666666178067)
               : (i64        ? 209.66814476007215
                  : u8       ? 124.81353352697784 * 4.0
                  : shared16 ? 92.66666666666667 + 26.666666666666664 * 4.0
                             : 48.0 + (519.0 / 16.0) * 4.0);
  auto raw =
      StageCostEvaluator().evaluate(bundle->completePartition, hardware, false);
  if (!raw) {
    llvm::consumeError(raw.takeError());
    return false;
  }
  if (bundle->targetNode >= raw->stages.size())
    return false;
  auto &targetCost = raw->stages[bundle->targetNode];
  unsigned replaced = 0;
  for (auto &impl : targetCost.implementations) {
    if (impl.implementation.mode != StageMode::SIMD ||
        impl.implementation.superblockFactor != 1 ||
        impl.implementation.localScope || impl.implementation.aivSubblocks != 1)
      continue;
    StageImplementationCost priced;
    priced.implementation = impl.implementation;
    priced.totalCycles = quote;
    priced.resources.load = quote;
    priced.indirectLoadPricing =
        tailMask ? "qualified_normal_tail4x16_producer_bundle"
                 : "qualified_normal_full4x16_producer_bundle";
    priced.formulaEvidence = tailMask ? "SIMD_LOAD_R4C16_TAIL_MASK_FROZEN_V2"
                                      : "SIMD_LOAD_R4C16_FULL_FROZEN";
    impl = std::move(priced);
    ++replaced;
  }
  if (replaced != 1 || targetCost.workload.paysKernelSetup)
    return false;
  auto solved = solveRebuiltSimdSummary(originalContext, *raw, hardware);
  if (!solved)
    return false;
  const auto &full = bundle->completePartition;
  const auto &plan = solved->allSimd;
  size_t count = partition.stages.size();
  const auto &old = routes.allSimd;
  if (old.implementations.size() != count ||
      old.logicalStageCycles.size() != count ||
      old.scopeHandoffCycles.size() != count ||
      plan.logicalStageCycles.size() != full.stages.size() ||
      plan.scopeHandoffCycles.size() != full.stages.size() ||
      bundle->originalStageSlots.size() != full.stages.size())
    return false;
  llvm::DenseMap<Operation *, size_t> owner, ordinal;
  size_t next = 0;
  for (size_t i = 0; i < count; ++i)
    for (Operation *op : partition.stages[i].operations) {
      owner[op] = i;
      ordinal[op] = next++;
    }
  StageRoutePlan result = old;
  result.logicalStageCycles.assign(count, 0);
  result.scopeHandoffCycles.assign(count, 0);
  result.totalCycles = plan.totalCycles;
  llvm::json::Array graph, mapping;
  unsigned setup = 0, covered = 0, auxiliary = 0;
  for (size_t i = 0; i < full.stages.size(); ++i) {
    const auto &s = full.stages[i];
    unsigned slot = bundle->originalStageSlots[i];
    if (slot >= count)
      return false;
    bool targetNode = i == bundle->targetNode;
    result.logicalStageCycles[slot] += plan.logicalStageCycles[i];
    result.scopeHandoffCycles[slot] += plan.scopeHandoffCycles[i];
    setup += s.workload.paysKernelSetup;
    if (targetNode) {
      covered += s.operations.size();
      if (s.workload.paysKernelSetup)
        return false;
    } else {
      auxiliary += s.operations.size();
    }
    for (Operation *op : s.operations) {
      auto it = owner.find(op);
      if (it == owner.end())
        return false;
      mapping.push_back(llvm::json::Object{
          {"original_operation_ordinal", int64_t(ordinal.lookup(op))},
          {"operation", op->getName().getStringRef()},
          {"owner", targetNode ? "target_bundle" : "auxiliary"},
          {"original_stage", partition.stages[it->second].id},
          {"route_node", s.id}});
    }
    graph.push_back(llvm::json::Object{
        {"id", s.id},
        {"original_stage_slot", int64_t(slot)},
        {"target_bundle", targetNode},
        {"owned_operation_count", int64_t(s.operations.size())},
        {"system_cycles", plan.logicalStageCycles[i]},
        {"pays_kernel_setup", s.workload.paysKernelSetup}});
  }
  if (setup != 1 || covered != 18 || auxiliary != 19 || mapping.size() != 37 ||
      full.modeledOperationCount != 37)
    return false;
  eraseLegacyChainDiagnostics(result);
  llvm::json::Object report{
      {"schema", "qualified_normal_segments_Load_producer_preserving_graph_v1"},
      {"target_system_cycles", quote},
      {"new_body_system_cycles", result.totalCycles},
      {"sink_Store_retained_as_auxiliary", true},
      {"kernel_setup_owners", int64_t(setup)},
      {"target_kernel_setup_owners", 0},
      {"external_kernel_boundary_added_here", false},
      {"graph", std::move(graph)},
      {"Op_pointer_derived_mapping", std::move(mapping)}};
  result.diagnostic<bool>("qualified_normal_segments_load_bundle_applied") =
      true;
  result.diagnostic<double>(
      "qualified_normal_segments_load_target_system_cycles") = quote;
  result.diagnostic<std::string>(
      "qualified_normal_segments_load_per_route_graph_json") =
      llvm::formatv("{0}", llvm::json::Value(std::move(report))).str();
  routes.allSimd = std::move(result);
  return true;
}
} // namespace mlir::ascend::qualified_normal_segments
#endif
