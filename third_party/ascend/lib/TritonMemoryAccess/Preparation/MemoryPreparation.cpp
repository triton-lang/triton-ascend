/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Copyright (c) Microsoft Corporation.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#include "MemoryPreparation.h"
#include "../MemoryStages.h"
#include "../PointerBoundary.h"
#include "SCFAddressRewrite.h"
#include "TritonControlFlowOpt/BlockPtrDecompose.h"
#include "TritonControlFlowOpt/ControlFlowRewrite.h"
#include "TritonMemoryAccess/Utils/OpFoldResultUtils.h"
#include "TritonMemoryAccess/Utils/PointerAddress.h"
#include "TritonMemoryAccess/Utils/PtrAnalysisUtils.h"
#include "TritonToGraph/LayoutMemoryOptimization.h"
#include "ascend/include/Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "ascend/include/TritonToLinalg/DevicePrintRewrite.h"
#include "ascend/include/TritonToLinalg/FunctionConverter.h"
#include "ascend/include/TritonToLinalg/MarkTensorKindPass.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"

#include <cassert>
#include <cstdint>
#include <optional>

#include "mlir/Dialect/Arith/Utils/Utils.h"

namespace mlir::triton::memory_access {

// Validates every structural value represented by one dynamic descriptor slot.
// The result type is the slot contract; init values, region arguments and
// terminator operands must all agree with it exactly.
static LogicalResult validatePointerDescriptorBoundarySlot(Operation *loop,
                                                           int32_t slot) {
  if (!isa<scf::ForOp, scf::WhileOp>(loop) || slot < 0 ||
      static_cast<unsigned>(slot) >= loop->getNumResults())
    return failure();

  Type expectedType = loop->getResult(slot).getType();
  if (containsTritonPointer(expectedType))
    return failure();

  auto validateSlot = [&](auto values) {
    return static_cast<unsigned>(slot) < values.size() &&
           values[slot].getType() == expectedType;
  };

  if (auto forOp = dyn_cast<scf::ForOp>(loop)) {
    return success(validateSlot(forOp.getInitArgs()) &&
                   validateSlot(forOp.getRegionIterArgs()) &&
                   validateSlot(forOp.getYieldedValues()));
  }

  auto whileOp = cast<scf::WhileOp>(loop);
  return success(validateSlot(whileOp.getInits()) &&
                 validateSlot(whileOp.getBeforeArguments()) &&
                 validateSlot(whileOp.getConditionOp().getArgs()) &&
                 validateSlot(whileOp.getAfterArguments()) &&
                 validateSlot(whileOp.getYieldOp().getOperands()));
}

// Validates one CFO-owned loop boundary without changing the IR. An empty
// DenseI32ArrayAttr is valid and means every descriptor component is invariant
// and therefore absent from the loop signature.
static LogicalResult
validatePointerDescriptorBoundary(Operation *loop, bool requirePointerFree) {
  if (!isa<scf::ForOp, scf::WhileOp>(loop))
    return failure();

  Attribute marker = loop->getAttr(controlflow::kPointerDescriptorBoundaryAttr);
  if (!marker)
    return failure();
  auto descriptorSlots = dyn_cast<DenseI32ArrayAttr>(marker);
  if (!descriptorSlots ||
      (requirePointerFree &&
       !hasPointerFreeControlFlowBoundary(cast<LoopLikeOpInterface>(loop))))
    return failure();

  llvm::SmallDenseSet<int32_t> seenSlots;
  for (int32_t slot : descriptorSlots.asArrayRef()) {
    if (!seenSlots.insert(slot).second ||
        failed(validatePointerDescriptorBoundarySlot(loop, slot)))
      return failure();
  }
  return success();
}

// Validates a complete descriptor reconstruction root without changing the
// IR. Rebuild roots need operands even when the corresponding loop marker is
// empty because those operands preserve the invariant descriptor components.
static LogicalResult validatePointerDescriptorRebuild(Operation *op) {
  Attribute marker = op->getAttr(controlflow::kPointerDescriptorRebuildAttr);
  if (!marker || !isa<UnitAttr>(marker) || op->getNumOperands() == 0 ||
      !llvm::any_of(op->getResultTypes(), containsTritonPointer))
    return failure();

  Attribute offsetForm =
      op->getAttr(controlflow::kPointerDescriptorOffsetFormAttr);
  if (!offsetForm)
    return success();
  auto form = dyn_cast<StringAttr>(offsetForm);
  auto addPtr = dyn_cast<triton::AddPtrOp>(op);
  if (!form || form.getValue() != controlflow::kStrided1DOffsetForm || !addPtr)
    return failure();

  auto resultType = dyn_cast<RankedTensorType>(addPtr.getType());
  auto offsetType = dyn_cast<RankedTensorType>(addPtr.getOffset().getType());
  auto offsetElementType =
      offsetType ? dyn_cast<IntegerType>(offsetType.getElementType())
                 : IntegerType();
  auto baseSplat = addPtr.getPtr().getDefiningOp<triton::SplatOp>();
  return success(resultType && resultType.getRank() == 1 && offsetType &&
                 isa<triton::PointerType>(resultType.getElementType()) &&
                 offsetElementType && offsetElementType.getWidth() <= 64 &&
                 resultType.getShape() == offsetType.getShape() &&
                 resultType.getEncoding() == offsetType.getEncoding() &&
                 baseSplat &&
                 isa<triton::PointerType>(baseSplat.getSrc().getType()));
}

// Checks the complete CFO-to-memory-conversion handoff before any rewrite can
// fold away a malformed marker. This function is deliberately read-only so it
// can run at pass entry, before memory conversion consumes the handoff.
static LogicalResult
validatePointerDescriptorHandoffMetadata(ModuleOp moduleOp,
                                         bool requirePointerFree = true) {
  bool valid = true;
  moduleOp.walk([&](Operation *op) {
    if (op->hasAttr(controlflow::kPointerDescriptorBoundaryAttr) &&
        failed(validatePointerDescriptorBoundary(op, requirePointerFree)))
      valid = false;
    if (op->hasAttr(controlflow::kPointerDescriptorRebuildAttr) &&
        failed(validatePointerDescriptorRebuild(op)))
      valid = false;
    if (op->hasAttr(controlflow::kPointerDescriptorOffsetFormAttr) &&
        !op->hasAttr(controlflow::kPointerDescriptorRebuildAttr))
      valid = false;
  });
  return success(valid);
}

// The generic canonicalizer may remove forwarded scf.for/scf.while iter-args,
// which changes a marker loop's positional signature without updating its
// external descriptor-slot metadata. Marker-bearing modules therefore use this
// narrow pre-clean: CSE remains enabled, and only constant scf.if regions are
// inlined so memory conversion does not visit unreachable branches.
namespace {
class FoldConstantIfBeforeMemoryConversion final
    : public OpRewritePattern<scf::IfOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::IfOp ifOp,
                                PatternRewriter &rewriter) const override {
    auto condition = ifOp.getCondition().getDefiningOp<arith::ConstantOp>();
    if (!condition)
      return failure();
    auto conditionValue = dyn_cast<IntegerAttr>(condition.getValue());
    if (!conditionValue || !conditionValue.getType().isInteger(1))
      return failure();

    Block *selectedBlock =
        conditionValue.getValue().isOne() ? ifOp.thenBlock() : ifOp.elseBlock();
    if (!selectedBlock) {
      if (ifOp.getNumResults() != 0)
        return failure();
      rewriter.eraseOp(ifOp);
      return success();
    }

    auto yield = cast<scf::YieldOp>(selectedBlock->getTerminator());
    SmallVector<Value> replacements(yield.getOperands());
    rewriter.inlineBlockBefore(selectedBlock, ifOp->getBlock(),
                               ifOp->getIterator());
    rewriter.eraseOp(yield);
    rewriter.replaceOp(ifOp, replacements);
    return success();
  }
};

// Inspect Operation directly so discovery cannot silently miss an SCF marker
// or an if-only rebuild root. Any surviving handoff attribute disables generic
// pre-clean canonicalization because its validated slot positions and rebuild
// operands must remain stable until memory conversion.
static bool containsPointerDescriptorHandoff(Operation *root) {
  bool found = false;
  root->walk([&](Operation *op) {
    if (op->hasAttr(controlflow::kPointerDescriptorBoundaryAttr) ||
        op->hasAttr(controlflow::kPointerDescriptorRebuildAttr) ||
        op->hasAttr(controlflow::kPointerDescriptorOffsetFormAttr))
      found = true;
  });
  return found;
}

static LogicalResult preCleanBeforeMemoryConversion(ModuleOp moduleOp,
                                                    RunPipeline run) {
  bool hasPointerDescriptorHandoff = containsPointerDescriptorHandoff(moduleOp);

  OpPassManager csePipeline(moduleOp.getOperationName());
  csePipeline.addPass(createCSEPass());
  if (!hasPointerDescriptorHandoff)
    csePipeline.addPass(createCanonicalizerPass());
  if (failed(run(csePipeline, moduleOp)))
    return failure();

  if (!hasPointerDescriptorHandoff)
    return success();
  RewritePatternSet patterns(moduleOp.getContext());
  patterns.add<FoldConstantIfBeforeMemoryConversion>(moduleOp.getContext());
  return applyPatternsGreedily(moduleOp, std::move(patterns));
}

static LogicalResult processStridedLoadStoreRewriteOperations(ModuleOp moduleOp,
                                                              RunPipeline run) {
  auto runLayoutMemoryPhase =
      [&](cfg::LayoutMemoryCompatibilityPhase phase) -> LogicalResult {
    OpPassManager phasePm(moduleOp.getOperationName());
    phasePm.addPass(cfg::createLayoutMemoryCompatibilityPass(phase));
    return run(phasePm, moduleOp);
  };

  // Keep the original insertion point after ImplicitPermute.  Axis remains in
  // the pre-Diagonal slot; the current target has no Diagonal migration, so
  // the two compatibility phases run adjacently.
  if (failed(runLayoutMemoryPhase(
          cfg::LayoutMemoryCompatibilityPhase::BeforeDiagonal))) {
    return failure();
  }

  if (failed(runLayoutMemoryPhase(
          cfg::LayoutMemoryCompatibilityPhase::AfterDiagonal))) {
    return failure();
  }

  // Mirror processImplicitPermuteOperations: clean up dead IR left behind by
  // PtrAnalysis when the pattern decided not to rewrite (e.g. stride==1 case
  // returns failure() but PtrAnalysis has already inserted helper ExtSI ops).
  // Without this, downstream passes may trip on stale uses.
  OpPassManager pm(moduleOp.getOperationName());
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());
  return run(pm, moduleOp);
}

static FailureOr<Value> physicalPointerSlots(Value ptr,
                                             PointerAddressBuilder &addresses,
                                             OpBuilder &builder) {
  auto scalar = cast<triton::PointerType>(getElementTypeOrSelf(ptr.getType()));
  Location loc = ptr.getLoc();
  if (auto block = dyn_cast<RankedTensorType>(scalar.getPointeeType())) {
    auto type = triton::PointerType::get(block.clone(builder.getI64Type()),
                                         scalar.getAddressSpace());
    if (auto advance = ptr.getDefiningOp<triton::AdvanceOp>()) {
      auto base = physicalPointerSlots(advance.getPtr(), addresses, builder);
      if (failed(base))
        return failure();
      return builder
          .create<triton::AdvanceOp>(loc, type, *base, advance.getOffsets())
          .getResult();
    }
    auto make = ptr.getDefiningOp<triton::MakeTensorPtrOp>();
    if (!make)
      return failure();
    auto base = physicalPointerSlots(make.getBase(), addresses, builder);
    if (failed(base))
      return failure();
    return builder
        .create<triton::MakeTensorPtrOp>(loc, type, *base, make.getShape(),
                                         make.getStrides(), make.getOffsets(),
                                         make.getOrder())
        .getResult();
  }
  auto address = addresses.get(ptr);
  if (failed(address))
    return failure();
  Type type =
      triton::PointerType::get(builder.getI64Type(), scalar.getAddressSpace());
  if (auto lanes = dyn_cast<RankedTensorType>(ptr.getType()))
    type = lanes.clone(type);
  return builder.create<triton::IntToPtrOp>(loc, type, *address).getResult();
}

// GM stores pointer values as 64-bit byte addresses. Keep that physical
// representation at the access, with the ordinary pointer SSA on either side.
static LogicalResult preparePointerValuedMemory(ModuleOp module) {
  SmallVector<Operation *> accesses;
  module.walk([&](Operation *op) {
    if (auto load = dyn_cast<triton::LoadOp>(op);
        load && containsTritonPointer(load.getType()))
      accesses.push_back(load);
    if (auto store = dyn_cast<triton::StoreOp>(op);
        store && containsTritonPointer(store.getValue().getType()))
      accesses.push_back(store);
  });
  for (Operation *op : accesses) {
    IRRewriter builder(op);
    auto load = dyn_cast<triton::LoadOp>(op);
    Value ptr = load ? load.getPtr() : cast<triton::StoreOp>(op).getPtr();
    PointerAddressBuilder addresses(builder);
    auto slots = physicalPointerSlots(ptr, addresses, builder);
    if (failed(slots))
      return op->emitError("cannot materialize pointer slots");
    Value physical = *slots;
    if (load) {
      Value other;
      if (load.getOther()) {
        auto addr = addresses.get(load.getOther());
        if (failed(addr))
          return load.emitError("cannot materialize pointer-valued other");
        other = *addr;
      }
      auto bytes = builder.create<triton::LoadOp>(
          op->getLoc(), physical, load.getMask(), other,
          load.getBoundaryCheck(), load.getPadding(), load.getCache(),
          load.getEvict(), load.getIsVolatile());
      bytes->setDiscardableAttrs(load->getDiscardableAttrDictionary());
      builder.replaceOpWithNewOp<triton::IntToPtrOp>(load, load.getType(),
                                                     bytes);
    } else {
      auto store = cast<triton::StoreOp>(op);
      auto value = addresses.get(store.getValue());
      if (failed(value))
        return store.emitError("cannot materialize stored pointer addresses");
      auto attrs = store->getDiscardableAttrDictionary();
      auto replacement = builder.replaceOpWithNewOp<triton::StoreOp>(
          store, physical, *value, store.getMask(), store.getBoundaryCheck(),
          store.getCache(), store.getEvict());
      replacement->setDiscardableAttrs(attrs);
    }
  }
  return success();
}

static LogicalResult preparePointerOperands(ModuleOp module) {
  SmallVector<Operation *> consumers;
  module.walk([&](Operation *op) {
    if (isa<triton::PtrToIntOp, triton::ElementwiseInlineAsmOp>(op))
      consumers.push_back(op);
  });
  for (Operation *op : consumers) {
    IRRewriter builder(op);
    PointerAddressBuilder addresses(builder);
    if (auto cast = dyn_cast<triton::PtrToIntOp>(op)) {
      if (!isa<RankedTensorType>(cast.getSrc().getType()))
        continue;
      if (auto bytes = addresses.get(cast.getSrc()); succeeded(bytes))
        builder.replaceOp(cast, *bytes);
      continue;
    }
    for (OpOperand &operand : op->getOpOperands()) {
      if (!containsTritonPointer(operand.get().getType()))
        continue;
      auto bytes = addresses.get(operand.get());
      if (failed(bytes))
        return op->emitError("cannot materialize inline asm pointer operand");
      operand.set(*bytes);
    }
    builder.setInsertionPointAfter(op);
    for (OpResult result : op->getResults()) {
      Type original = result.getType();
      if (!containsTritonPointer(original))
        continue;
      auto tensor = dyn_cast<RankedTensorType>(original);
      result.setType(tensor ? Type(tensor.clone(builder.getI64Type()))
                            : Type(builder.getI64Type()));
      auto ptr =
          builder.create<triton::IntToPtrOp>(op->getLoc(), original, result);
      result.replaceAllUsesExcept(ptr, ptr);
    }
  }
  return success();
}

} // namespace

LogicalResult prepareAccesses(ModuleOp moduleOp,
                              const TritonMemoryAccessOptions &options,
                              triton::ascend::CompileMode mode,
                              RunPipeline run) {
  if (failed(validatePointerDescriptorHandoffMetadata(
          moduleOp, /*requirePointerFree=*/false)))
    return moduleOp.emitError("invalid pointer descriptor handoff metadata");
  if (failed(FunctionConverter::inlineDeviceCalls(moduleOp)))
    return failure();
  // Forwarded loop slots already have an exact descriptor at the init SSA.
  // Remove them before decomposing raw block pointers: rebuilding an invariant
  // chain of tt.advance as one i32 make_tensor_ptr offset can truncate it.
  // CFO-owned signatures must remain intact until their metadata is consumed.
  for (auto func : moduleOp.getOps<triton::FuncOp>()) {
    if (containsPointerDescriptorHandoff(func))
      continue;
    RewritePatternSet loops(moduleOp.getContext());
    scf::ForOp::getCanonicalizationPatterns(loops, moduleOp.getContext());
    if (failed(applyPatternsGreedily(func, std::move(loops))))
      return failure();
  }
  // The default pipeline already decomposed these boundaries. Standalone
  // callers with raw block pointers use the same descriptor rewrite.
  bool hasBlockBoundary =
      moduleOp
          .walk([](Operation *op) {
            auto isBlock = [](Type type) {
              auto ptr = dyn_cast<PointerType>(type);
              return ptr && isa<RankedTensorType>(ptr.getPointeeType());
            };
            return isa<scf::ForOp, scf::WhileOp, scf::IfOp>(op) &&
                           (llvm::any_of(op->getOperandTypes(), isBlock) ||
                            llvm::any_of(op->getResultTypes(), isBlock))
                       ? WalkResult::interrupt()
                       : WalkResult::advance();
          })
          .wasInterrupted();
  if (hasBlockBoundary && failed(controlflow::runBlockPtrDecompose(moduleOp)))
    return failure();
  moduleOp.walk([](annotation::MarkOp mark) {
    auto producer = mark.getSrc().getDefiningOp();
    if (producer && isDistributedTypeCustomOp(producer) &&
        mark->hasAttr(ConverterUtils::continuousAttrName))
      mark.erase();
  });
  // Pointers and their numerical offsets must use the same permitted lane
  // order.
  moduleOp.walk([](ReshapeOp op) {
    if (isa<PointerType>(op.getType().getElementType()) &&
        !op.getType().getEncoding())
      op->removeAttr("allow_reorder");
  });
  RewritePatternSet atomicForms(moduleOp.getContext());
  populateAtomicMaxMinPatterns(atomicForms);
  // Recover the frontend expansion without folding CFO loop signatures.
  GreedyRewriteConfig atomicConfig;
  atomicConfig.enableFolding(false).setRegionSimplificationLevel(
      GreedySimplifyRegionLevel::Disabled);
  if (failed(applyPatternsGreedily(moduleOp, std::move(atomicForms),
                                   atomicConfig)))
    return moduleOp.emitError(
        "failed to normalize floating-point atomic min/max");

  if (failed(preparePointerValuedMemory(moduleOp)) ||
      failed(triton::prepareDevicePrintOperands(moduleOp)) ||
      failed(preparePointerOperands(moduleOp)) ||
      failed(expandMemoryDescriptors(moduleOp)))
    return failure();

  existDotFlag = FunctionConverter::requiresCube(moduleOp);
  bool hasDot = moduleOp
                    .walk([](Operation *op) {
                      return isa<DotOp, DotScaledOp>(op)
                                 ? WalkResult::interrupt()
                                 : WalkResult::advance();
                    })
                    .wasInterrupted();
  // A CFO loop's slot metadata belongs to that precise region signature.
  // Keep its structural rewrites in rewriteSCFOffsetTensors, which consumes it.
  for (auto func : moduleOp.getOps<triton::FuncOp>()) {
    if (containsPointerDescriptorHandoff(func))
      continue;
    RewritePatternSet layouts(moduleOp.getContext());
    populateMemoryShapePatterns(layouts);
    populateMemoryCanonicalizationPatterns(layouts);
    if (failed(applyPatternsGreedily(func, std::move(layouts))))
      return failure();
    RewritePatternSet permute(moduleOp.getContext());
    populateImplicitPermutePatterns(permute, options.compileOn91095, hasDot,
                                    options.forceExplicitLoadTranspose);
    // Visit each source access once. Layout queries may emit numeric helpers;
    // a rewritten access is already in its selected memory order.
    walkAndApplyPatterns(func, std::move(permute));
  }
  // CFO owns the marked descriptor slots. Scalar pointer slots in the same
  // loop still need their normal address conversion.
  for (auto func : moduleOp.getOps<triton::FuncOp>())
    if (failed(rewriteSCFPointerValues(func)))
      return failure();
  if (options.compileOn91095 && triton::ascend::isSimtTemplateMode(mode) &&
      failed(processStridedLoadStoreRewriteOperations(moduleOp, run)))
    return failure();
  // Annotate Memory-Related Triton FuncOps with tensor_kind (used by
  // profiling).
  {
    OpPassManager pm(moduleOp.getOperationName());
    pm.addPass(triton::createMarkTensorKindPass());
    if (failed(run(pm, moduleOp))) {
      moduleOp->emitError("failed to mark tensor kinds");
      return failure();
    }
  }

  RewritePatternSet canonicalizerPatterns(moduleOp.getContext());
  // Canonicalize load/store related patterns.
  // The currently registered patterns rewrite pointer consumers but do not
  // replace tt.make_tensor_ptr/tt.addptr descriptor rebuild roots. A future
  // pattern that rewrites those producers must atomically transfer
  // PointerDescriptorRebuild to its replacement; entry validation alone
  // cannot preserve metadata across a producer rewrite.
  populateMemoryOpPreparationPatterns(canonicalizerPatterns);
  if (failed(
          applyPatternsGreedily(moduleOp, std::move(canonicalizerPatterns)))) {
    moduleOp->emitError("failed to apply Canonicalizer Patterns");
    return failure();
  }

  // Canonicalization may legitimately delete an unused, already validated
  // boundary. Revalidate every surviving handoff so later phases never consume
  // a marker whose structural edges changed without updating its slot contract.
  if (failed(validatePointerDescriptorHandoffMetadata(moduleOp))) {
    moduleOp->emitError("invalid pointer descriptor handoff metadata");
    return failure();
  }

  // Pre-clean genuinely dead TTIR. Descriptor handoff attributes require
  // stable loop positions and rebuild operands, so marked modules use a
  // restricted cleanup until the memory stage has consumed that contract.
  // This remains ordinary side-effect-aware DCE; it does not infer liveness
  // backwards from stores or discard memory reads on its own.
  if (failed(preCleanBeforeMemoryConversion(moduleOp, run))) {
    moduleOp->emitError(
        "failed to pre-clean dead control-flow before memory conversion");
    return failure();
  }

  return rewriteSCFOffsetTensors(moduleOp);
}

} // namespace mlir::triton::memory_access
