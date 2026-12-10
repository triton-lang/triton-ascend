// Normal full4x16 Segments Load: complete producer-preserving ownership graph.
#ifndef ASCENDMODEL_NORMAL_SEGMENTS_LOAD_OWNERSHIP_H
#define ASCENDMODEL_NORMAL_SEGMENTS_LOAD_OWNERSHIP_H
#include "AscendModel/Analysis/SimtRegisterPressureAnalysis.h"
#include "AscendModel/RouteModel/SegmentsStoreOwnershipAdapter.h"
namespace mlir::ascend::normal_segments_load_ownership {
using namespace specialized_segments_ownership;
struct LoadBundle {
  Operation *target = nullptr;
  Operation *sink = nullptr;
  StagePartition completePartition;
  std::vector<Operation *> coveredOperations;
  std::vector<unsigned> originalStageSlots;
  unsigned targetNode = 0;
  unsigned payloadBytes = 0;
  bool payloadIsF16 = false;
  bool payloadIsBF16 = false;
  bool payloadIsI32 = false;
  bool payloadIsU8 = false;
  bool payloadIsI64 = false;
  int64_t activeRows = 4;
  int64_t activeColumns = 16;
};
inline bool calibratedTile(Value v) {
  auto t = dyn_cast<RankedTensorType>(v.getType());
  return t && !t.getEncoding() && admittedCalibratedPayloadTile(v, 4, 16);
}
inline bool calibratedZero(Value v) {
  auto op = dyn_cast_or_null<arith::ConstantOp>(def(v));
  if (!op)
    return false;
  if (auto a = dyn_cast<DenseFPElementsAttr>(op.getValue()))
    return a.isSplat() && a.getSplatValue<llvm::APFloat>().isZero();
  auto t = dyn_cast<RankedTensorType>(v.getType());
  auto a = dyn_cast<DenseIntElementsAttr>(op.getValue());
  return t && a && a.isSplat() && a.getSplatValue<llvm::APInt>().isZero() &&
         (t.getElementType().isSignlessInteger(32) ||
          t.getElementType().isSignlessInteger(8) ||
          t.getElementType().isSignlessInteger(64));
}
inline bool defaultLoad(Operation *op) {
  auto x = dyn_cast_or_null<triton::LoadOp>(op);
  return x && x.getCache() == triton::CacheModifier::NONE &&
         x.getEvict() == triton::EvictionPolicy::NORMAL &&
         x.getBoundaryCheck().empty() && !x.getIsVolatile();
}
inline llvm::Expected<LoadBundle>
prepare(ModuleOp module, Operation *target, const StagePartition &original,
        llvm::ArrayRef<StageImplementation> implementations,
        const StagePartitionerOptions &options, int64_t actualWarps,
        int64_t actualUsableSimtUB,
        const StageMemoryPatternAnalysis *patterns) {
  if (!named(target, "tt.load") || target->getNumOperands() != 3 ||
      target->getNumResults() != 1 || !calibratedTile(target->getResult(0)) ||
      !defaultLoad(target) || !calibratedZero(target->getOperand(2)) ||
      !original.operationOwnershipComplete || original.stages.empty() ||
      implementations.size() != original.stages.size())
    return reject("Load_target_or_partition_outside_calibrated_normal_full");
  llvm::DenseMap<Operation *, unsigned> oldOwner;
  auto blockOrErr = validateThreePointerEntryAndOwners(
      target, original, implementations, /*requireSimdF1=*/true, oldOwner);
  if (!blockOrErr)
    return blockOrErr.takeError();
  Block *block = *blockOrErr;
  auto xType = dyn_cast<triton::PointerType>(block->getArgument(0).getType());
  auto iType = dyn_cast<triton::PointerType>(block->getArgument(1).getType());
  auto oType = dyn_cast<triton::PointerType>(block->getArgument(2).getType());
  Type payloadType =
      cast<RankedTensorType>(target->getResult(0).getType()).getElementType();
  if (xType.getPointeeType() != payloadType ||
      !iType.getPointeeType().isSignlessInteger(32) ||
      oType.getPointeeType() != payloadType)
    return reject("Load_exact_admitted_payload_IndexI32_entry_required");
  Operation *sink = nullptr;
  SmallVector<Operation *> loads;
  for (Operation &op : *block) {
    if (named(&op, "tt.return")) {
      if (op.getNumOperands())
        return reject("Load_return_values_unsupported");
      continue;
    }
    if (!oldOwner.count(&op))
      return reject("Load_unowned_entry_operation");
    if (named(&op, "tt.load")) {
      if (!defaultLoad(&op))
        return reject("Load_nondefault_load_policy");
      loads.push_back(&op);
    } else if (named(&op, "tt.store")) {
      if (sink)
        return reject("Load_multiple_output_sinks");
      sink = &op;
    } else if (!pure(&op))
      return reject("Load_unknown_effect_or_operation");
  }
  if (loads.size() != 2 || !sink || sink->getNumOperands() != 2 ||
      sink->getOperand(1) != target->getResult(0) ||
      !target->getResult(0).hasOneUse())
    return reject("Load_requires_unique_direct_unmasked_copy_consumer");
  auto ts = dyn_cast<triton::StoreOp>(sink);
  if (!ts || ts.getCache() != triton::CacheModifier::NONE ||
      ts.getEvict() != triton::EvictionPolicy::NORMAL ||
      !ts.getBoundaryCheck().empty())
    return reject("Load_sink_policy_differs_from_matched_consumer");
  // Match the complete target address DAG:
  // broadcast(X+expand(Index)*32768)+column.
  Operation *targetPtr = def(target->getOperand(0));
  if (!named(targetPtr, "tt.addptr") || targetPtr->getNumOperands() != 2)
    return reject("Load_target_address_not_addptr");
  Operation *rowBroadcast = def(targetPtr->getOperand(0));
  if (!named(rowBroadcast, "tt.broadcast") ||
      rowBroadcast->getNumOperands() != 1)
    return reject("Load_target_row_pointer_broadcast_missing");
  Operation *rowPtr = def(rowBroadcast->getOperand(0));
  if (!named(rowPtr, "tt.addptr") || rowPtr->getNumOperands() != 2 ||
      peelViews(rowPtr->getOperand(0)) != block->getArgument(0))
    return reject("Load_target_source_base_not_original_X");
  Operation *mul = def(rowPtr->getOperand(1));
  if (!named(mul, "arith.muli") || mul->getNumOperands() != 2 ||
      uniformInteger(mul->getOperand(1)) != std::optional<int64_t>(32768))
    return reject("Load_rowpitch_must_be_32768");
  Operation *indexExpanded = def(mul->getOperand(0));
  if (!named(indexExpanded, "tt.expand_dims") || !axis(indexExpanded, 1) ||
      indexExpanded->getNumOperands() != 1)
    return reject("Load_Index_axis_projection_not_original");
  Operation *indexLoad = def(indexExpanded->getOperand(0));
  if (!named(indexLoad, "tt.load") || indexLoad == target ||
      indexLoad->getNumOperands() != 3 || indexLoad->getNumResults() != 1 ||
      !defaultLoad(indexLoad) ||
      !baseIs(indexLoad->getOperand(0), block->getArgument(1)) ||
      uniformInteger(indexLoad->getOperand(2)) != std::optional<int64_t>(0))
    return reject("Load_original_masked_Index_preload_missing");
  auto idxTy = dyn_cast<RankedTensorType>(indexLoad->getResult(0).getType());
  Operation *indexPtr = def(indexLoad->getOperand(0));
  Value rowRange = indexPtr->getOperand(1);
  auto indexMask =
      dyn_cast_or_null<arith::CmpIOp>(def(indexLoad->getOperand(1)));
  if (!idxTy || idxTy.getRank() != 1 || idxTy.getDimSize(0) != 4 ||
      !idxTy.getElementType().isSignlessInteger(32) || !range(rowRange, 4) ||
      !indexMask || indexMask.getPredicate() != arith::CmpIPredicate::slt ||
      indexMask.getLhs() != rowRange ||
      uniformInteger(peelViews(indexMask.getRhs())) !=
          std::optional<int64_t>(4))
    return reject("Load_Index_preload_contiguity_or_fullrow_mask_unknown");
  auto colRange = rectangularAxisRange(targetPtr->getOperand(1), 4, 16, 0);
  if (!colRange)
    return reject("Load_column_stride_not_original_unit_ramp");
  Operation *mask = def(target->getOperand(1));
  if (!named(mask, "arith.andi") || mask->getNumOperands() != 2)
    return reject("Load_target_requires_calibrated_literal_rectangle");
  auto activeRows = bound(mask->getOperand(0), 4, 1);
  auto activeColumns = bound(mask->getOperand(1), 16, 0);
  if (!activeRows || !activeColumns || *activeRows < 1 || *activeRows > 4 ||
      *activeColumns < 1 || *activeColumns > 16)
    return reject("Load_target_requires_calibrated_literal_rectangle");
  // Dense output with the same row/column axes is part of the matched consumer.
  if (!baseIs(sink->getOperand(0), block->getArgument(2)))
    return reject("Load_output_base_not_original_Output");
  Operation *outPtr = def(sink->getOperand(0));
  Operation *outSum = def(outPtr->getOperand(1));
  if (!named(outSum, "arith.addi") || outSum->getNumOperands() != 2 ||
      outSum->getOperand(1) != targetPtr->getOperand(1))
    return reject("Load_output_column_axis_differs");
  Operation *outBroadcast = def(outSum->getOperand(0));
  if (!named(outBroadcast, "tt.broadcast") ||
      outBroadcast->getNumOperands() != 1)
    return reject("Load_output_row_broadcast_missing");
  Operation *outMul = def(outBroadcast->getOperand(0));
  if (!named(outMul, "arith.muli") || outMul->getNumOperands() != 2 ||
      uniformInteger(outMul->getOperand(1)) != std::optional<int64_t>(16))
    return reject("Load_output_must_be_dense_pitch16");
  Operation *outExpanded = def(outMul->getOperand(0));
  if (!named(outExpanded, "tt.expand_dims") || !axis(outExpanded, 1) ||
      outExpanded->getNumOperands() != 1 ||
      outExpanded->getOperand(0) != rowRange)
    return reject("Load_output_must_share_original_row_range");
  SmallVector<Value> roots(target->getOperands().begin(),
                           target->getOperands().end());
  auto coveredOrErr = collectExclusiveCoveredOps(
      block, target, roots, [&](Operation *op) { return op == indexLoad; },
      [&](Operation *u) { return u == indexLoad || u == sink; });
  if (!coveredOrErr)
    return coveredOrErr.takeError();
  llvm::DenseSet<Operation *> covered = std::move(*coveredOrErr);
  for (Operation *op :
       {targetPtr, rowBroadcast, rowPtr, def(rowPtr->getOperand(0)), mul,
        def(mul->getOperand(1)), indexExpanded, def(target->getOperand(2))})
    if (!covered.contains(op))
      return reject("Load_dedicated_address_or_zero_shared");
  std::function<bool(Value)> dedicatedMask = [&](Value v) {
    Operation *op = def(v);
    if (!op || named(op, "tt.make_range") ||
        (named(op, "tt.expand_dims") && op->getNumOperands() == 1 &&
         (range(op->getOperand(0), 4) || range(op->getOperand(0), 16))))
      return true;
    if (!covered.contains(op))
      return false;
    for (Value a : op->getOperands())
      if (!dedicatedMask(a))
        return false;
    return true;
  };
  if (!dedicatedMask(target->getOperand(1)))
    return reject("Load_dedicated_mask_shared");
  LoadBundle result;
  result.target = target;
  result.sink = sink;
  result.payloadIsF16 = payloadType.isF16();
  result.payloadIsBF16 = payloadType.isBF16();
  result.payloadIsI32 = payloadType.isSignlessInteger(32);
  result.payloadIsU8 = payloadType.isSignlessInteger(8);
  result.payloadIsI64 = payloadType.isSignlessInteger(64);
  result.activeRows = *activeRows;
  result.activeColumns = *activeColumns;
  result.payloadBytes = result.payloadIsI64                             ? 8
                        : result.payloadIsU8                            ? 1
                        : (result.payloadIsF16 || result.payloadIsBF16) ? 2
                                                                        : 4;
  const int64_t targetTensorBytes = 4 * 16 * result.payloadBytes;
  unsigned targetOwner = oldOwner.lookup(target);
  LogicalStage bundled = original.stages[targetOwner];
  bundled.id = "qualified_normal_Load_producer_bundle";
  bundled.operations.clear();
  bundled.wholeSimtRegisterPressure.reset();
  for (Operation &op : *block)
    if (covered.contains(&op)) {
      result.coveredOperations.push_back(&op);
      bundled.operations.push_back(&op);
    }
  for (unsigned i = 0; i < original.stages.size(); ++i) {
    LogicalStage s = original.stages[i];
    s.operations.clear();
    for (Operation *op : original.stages[i].operations)
      if (!covered.contains(op))
        s.operations.push_back(op);
    if (!s.operations.empty()) {
      s.wholeSimtRegisterPressure.reset();
      s.simtUbWorkingSetBytesPerProgram = 0;
      s.simtFactorsRejectedByUb.clear();
      result.completePartition.stages.push_back(std::move(s));
      result.originalStageSlots.push_back(i);
    }
    if (i == targetOwner) {
      result.targetNode = result.completePartition.stages.size();
      result.completePartition.stages.push_back(std::move(bundled));
      result.originalStageSlots.push_back(targetOwner);
    }
  }
  StagePartition &p = result.completePartition;
  p.operationOwnershipComplete = true;
  p.modeledOperationCount = 0;
  llvm::DenseMap<Operation *, unsigned> owner;
  for (unsigned i = 0; i < p.stages.size(); ++i)
    for (Operation *op : p.stages[i].operations) {
      if (owner.count(op))
        return reject("Load_compressed_duplicate_owner");
      owner[op] = i;
      ++p.modeledOperationCount;
    }
  if (p.modeledOperationCount != original.modeledOperationCount ||
      owner.size() != oldOwner.size())
    return reject("Load_compressed_union_not_exact");
  if (auto e = rebuildSsaBoundaries(p))
    return std::move(e);
  if (auto e = analyzeFilteredPartition(p, options, patterns))
    return std::move(e);
  if (auto e = SimtRegisterPressureAnalysis().analyze(module, p, actualWarps))
    return std::move(e);
  if (actualUsableSimtUB <= 0)
    return reject("Load_actual_profile_UB_missing");
  if (auto e = StageResourceLegalityAnalysis().applySimtUbCapacity(
          p, actualUsableSimtUB))
    return std::move(e);
  if (auto e = rebuildInterStageDependencies(p, owner))
    return std::move(e);
  if (auto e = StagePartitionVerifier().verify(p))
    return std::move(e);
  if (p.stages[result.targetNode].workload.paysKernelSetup)
    return reject("Load_target_cannot_own_kernel_setup");
  // The actual loaded SSA tensor must be produced here and consumed by the
  // sink.
  auto sinkOwner = owner.lookup(sink);
  if (owner.lookup(target) != result.targetNode ||
      sinkOwner == result.targetNode ||
      p.stages[result.targetNode].liveOutBytes < targetTensorBytes)
    return reject("Load_producer_output_boundary_missing");
  bool resultEdge = false;
  for (const auto &e : p.dependencies)
    if (e.sourceStage == p.stages[result.targetNode].id &&
        e.targetStage == p.stages[sinkOwner].id &&
        e.carriedValueBytes >= targetTensorBytes)
      resultEdge = true;
  if (!resultEdge)
    return reject("Load_target_to_output_sink_dependency_missing");
  return result;
}
} // namespace mlir::ascend::normal_segments_load_ownership
#endif
