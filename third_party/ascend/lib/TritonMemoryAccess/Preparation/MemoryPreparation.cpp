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
#include "BlockPtrDecompose.h"
#include "SCFAddressRewrite.h"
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

namespace {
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
    auto rebuild = [&](auto make) -> FailureOr<Value> {
      auto base = physicalPointerSlots(make.getBase(), addresses, builder);
      if (failed(base))
        return failure();
      return builder
          .create<decltype(make)>(loc, type, *base, make.getShape(),
                                  make.getStrides(), make.getOffsets(),
                                  make.getOrderAttr())
          .getResult();
    };
    if (auto make = ptr.getDefiningOp<triton::MakeTensorPtrOp>())
      return rebuild(make);
    if (auto make = ptr.getDefiningOp<ascend::MakeBlockPtrOp>())
      return rebuild(make);
    return failure();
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
  if (failed(FunctionConverter::inlineDeviceCalls(moduleOp)))
    return failure();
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
  // Recover the frontend expansion before folding loop signatures.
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
  for (auto func : moduleOp.getOps<triton::FuncOp>()) {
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
  populateMemoryOpPreparationPatterns(canonicalizerPatterns);
  if (failed(
          applyPatternsGreedily(moduleOp, std::move(canonicalizerPatterns)))) {
    moduleOp->emitError("failed to apply Canonicalizer Patterns");
    return failure();
  }

  // Numeric SCF fields are ordinary SSA. Let canonicalization remove
  // forwarded and dead components before analyzing the remaining recurrences.
  OpPassManager cleanup(moduleOp.getOperationName());
  cleanup.addPass(createCSEPass());
  cleanup.addPass(createCanonicalizerPass());
  if (failed(run(cleanup, moduleOp)))
    return failure();

  return rewriteSCFOffsetTensors(moduleOp);
}

} // namespace mlir::triton::memory_access
