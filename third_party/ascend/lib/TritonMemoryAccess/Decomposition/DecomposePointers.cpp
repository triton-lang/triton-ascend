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

#include "../MemoryStages.h"
#include "../PointerBoundary.h"
#include "BlockPtrDecompose.h"
#include "Decomposition.h"
#include "SCFAddressRewrite.h"
#include "TensorPtrDecompose.h"
#include "TritonMemoryAccess/Analysis/PtrAnalysisInfo.h"
#include "TritonMemoryAccess/Utils/PointerAddress.h"
#include "ascend/include/Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "ascend/include/TritonToLinalg/DevicePrintRewrite.h"
#include "ascend/include/TritonToLinalg/FunctionConverter.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"

namespace mlir::triton::memory_access {

namespace {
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
                                         make.getOrderAttr())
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

} // namespace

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

namespace {
// An asm result may feed a pointer-valued store or a print. Expose its
// physical value first. The inputs may themselves be pointer-valued loads
// and are materialized only after those loads have been rewritten.
static void prepareInlineAsmResults(triton::ElementwiseInlineAsmOp op) {
  OpBuilder builder(op);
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
      // Function arguments are already in the only source representation
      // of their addresses. Rebuilding this cast would just recreate it.
      if (!isa<RankedTensorType>(cast.getSrc().getType()) ||
          isa<BlockArgument>(cast.getSrc()))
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
  }
  return success();
}

} // namespace

static LogicalResult preparePointers(ModuleOp module) {
  // Inline first so pointer results and the caller's control-flow boundaries
  // share the same bases. CFG structuring may also expose new SCF slots.
  if (failed(FunctionConverter::inlineDeviceCalls(module)) ||
      failed(expandMemoryDescriptors(module)))
    return failure();

  bool hasBlock = false, hasTensor = false, hasScalar = false;
  bool hasPointerMemory = false, hasPointerPrint = false;
  bool hasPointerOperands = false;
  auto visitType = [&](Type type) {
    if (ptr::detail::isBlockPtrType(type))
      hasBlock = true;
    else if (ptr::detail::isOrdinaryPtrType(type)) {
      if (isa<RankedTensorType>(type))
        hasTensor = true;
      else
        hasScalar = true;
    }
  };
  module.walk([&](Operation *op) {
    if (auto load = dyn_cast<LoadOp>(op))
      hasPointerMemory |= containsTritonPointer(load.getType());
    else if (auto store = dyn_cast<StoreOp>(op))
      hasPointerMemory |= containsTritonPointer(store.getValue().getType());
    else if (auto print = dyn_cast<PrintOp>(op))
      hasPointerPrint |=
          llvm::any_of(print->getOperandTypes(), containsTritonPointer);
    else if (auto asmOp = dyn_cast<ElementwiseInlineAsmOp>(op)) {
      prepareInlineAsmResults(asmOp);
      hasPointerOperands |=
          llvm::any_of(asmOp->getOperandTypes(), containsTritonPointer);
    } else if (auto cast = dyn_cast<PtrToIntOp>(op)) {
      hasPointerOperands |= isa<RankedTensorType>(cast.getSrc().getType()) &&
                            !isa<BlockArgument>(cast.getSrc());
    }
    // Keep a single lane order for the pointers and their numerical offsets.
    if (auto reshape = dyn_cast<ReshapeOp>(op);
        reshape && isa<PointerType>(reshape.getType().getElementType()) &&
        !reshape.getType().getEncoding())
      reshape->removeAttr("allow_reorder");
    if (op->getNumSuccessors() ||
        isa<scf::ForOp, scf::WhileOp, scf::IfOp, scope::ScopeOp>(op)) {
      llvm::for_each(op->getOperandTypes(), visitType);
      llvm::for_each(op->getResultTypes(), visitType);
    }
  });

  // Replaying the stage must not re-analyze already numerical loop slots.
  // In particular, the tensor policy probes a clone of the module.
  if (hasBlock && failed(controlflow::runBlockPtrDecompose(module)))
    return failure();
  if (hasTensor && failed(controlflow::runTensorPtrDecompose(module)))
    return failure();
  if (hasScalar || hasTensor)
    for (auto func : module.getOps<triton::FuncOp>())
      if (failed(rewriteSCFPointerValues(func)))
        return failure();

  // The reconstructed pointers retain their pointee types. Only physical
  // slots, inline assembly and printed addresses use i64 byte addresses.
  if ((hasPointerMemory && failed(preparePointerValuedMemory(module))) ||
      (hasPointerPrint && failed(triton::prepareDevicePrintOperands(module))))
    return failure();
  // Decomposition can introduce new tensor-to-address casts at region exits.
  return hasTensor || hasPointerOperands ? preparePointerOperands(module)
                                         : success();
}

// A replayed stage can accept an already simple TTIR function. Check its
// actual boundaries rather than requiring a marker from a previous pass.
LogicalResult verifyDecomposedPointers(ModuleOp module) {
  auto result = module.walk([](Operation *op) {
    bool pending =
        isa<CallOp, DescriptorLoadOp, DescriptorStoreOp, DescriptorScatterOp,
            DescriptorGatherOp, DescriptorReduceOp>(op);
    if (auto load = dyn_cast<LoadOp>(op))
      pending = containsTritonPointer(load.getType());
    else if (auto store = dyn_cast<StoreOp>(op))
      pending = containsTritonPointer(store.getValue().getType());
    else if (isa<PrintOp, ElementwiseInlineAsmOp, scf::ForOp, scf::WhileOp,
                 scf::IfOp, scope::ScopeOp>(op))
      pending = !hasPointerFreeTypes(op->getOperandTypes()) ||
                !hasPointerFreeTypes(op->getResultTypes());
    if (!pending)
      return WalkResult::advance();
    op->emitOpError(
        "requires triton-decompose-pointers before memory access processing");
    return WalkResult::interrupt();
  });
  return failure(result.wasInterrupted());
}

// Descriptor expansion and pointer splitting can expose tensor offsets.
// Keep recurrence simplification local to the function that carries them.
static bool hasTensorRecurrence(triton::FuncOp func) {
  return func
      .walk([](LoopLikeOpInterface loop) {
        for (Value init : loop.getInits()) {
          auto type = dyn_cast<RankedTensorType>(init.getType());
          if (type && isa<IntegerType>(type.getElementType()))
            return WalkResult::interrupt();
        }
        return WalkResult::advance();
      })
      .wasInterrupted();
}

LogicalResult decomposePointers(ModuleOp module, RunPipeline run) {
  if (failed(preparePointers(module)))
    return failure();

  for (auto func : module.getOps<triton::FuncOp>()) {
    if (!hasTensorRecurrence(func))
      continue;

    RewritePatternSet patterns(func.getContext());
    populateSimplifyTensorIterArgsPatterns(patterns);
    populateLoopMaskPatterns(patterns);
    populateSharedAddressPatterns(patterns);
    if (failed(applyPatternsGreedily(func, std::move(patterns))))
      return failure();

    // Fold forwarded slots before matching the initial, condition and
    // backedge values. Keep reconstructed arithmetic out of this fixed point.
    OpPassManager cleanup(func.getOperationName());
    cleanup.addPass(createCSEPass());
    cleanup.addPass(createCanonicalizerPass());
    if (failed(run(cleanup, func)) || failed(rewriteSCFOffsetTensors(func)))
      return failure();
  }

  // Publish one canonical address form for the next memory-access stage.
  // OptimizeMemoryAccess may compare pointer producers from different source
  // accesses, so this CSE must run after all decomposition rewrites finish.
  OpPassManager cleanup(module.getOperationName());
  cleanup.addPass(createCSEPass());
  if (failed(run(cleanup, module)))
    return failure();
  return success();
}
} // namespace mlir::triton::memory_access
