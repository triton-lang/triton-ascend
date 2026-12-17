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
#include "AccessLowering.h"
#include "PointerConversion.h"
#include "TritonControlFlowOpt/ControlFlowRewrite.h"
#include "ascend/include/Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "ascend/include/TritonToLinalg/FunctionConverter.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::triton::memory_access {

namespace {
static bool isCustomOpOperandTypesLegal(TypeRange types) {
  return llvm::all_of(types, [](Type t) {
    if (isa<triton::PointerType>(t)) {
      return false;
    }
    if (auto shapedType = dyn_cast<ShapedType>(t)) {
      return !isa<triton::PointerType>(shapedType.getElementType());
    }
    return true;
  });
}

static Type normalizeMemoryElementType(Type elementType, MLIRContext *context) {
  if (isa<triton::PointerType>(elementType))
    return IntegerType::get(context, 64);
  if (auto intType = dyn_cast<IntegerType>(elementType);
      intType && intType.getWidth() == 1)
    return IntegerType::get(context, 8);
  return elementType;
}

static MemRefType convertPointerType(triton::PointerType pointerType) {
  if (auto tile = dyn_cast<RankedTensorType>(pointerType.getPointeeType())) {
    // A block pointer crossing a function boundary retains its physical
    // strides and displacement, including noncontiguous views.
    SmallVector<int64_t> strides(tile.getRank(), ShapedType::kDynamic);
    return MemRefType::get(
        tile.getShape(),
        normalizeMemoryElementType(tile.getElementType(), tile.getContext()),
        StridedLayoutAttr::get(tile.getContext(), ShapedType::kDynamic,
                               strides));
  }
  Type elementType = normalizeMemoryElementType(pointerType.getPointeeType(),
                                                pointerType.getContext());
  return MemRefType::get({ShapedType::kDynamic}, elementType);
}

// The first conversion stage changes only pointer-bearing types. Numerical
// tensors intentionally remain tensors so operations that are used both for
// address calculation and for stored data stay shared until memory operations
// have consumed their address use.
class MemoryTypeConverter final : public TypeConverter {
public:
  MemoryTypeConverter() {
    addConversion([](Type type) { return type; });

    addConversion([](triton::PointerType pointerType) {
      return convertPointerType(pointerType);
    });

    addConversion([](TensorType tensorType) -> Type {
      auto pointerType =
          dyn_cast<triton::PointerType>(tensorType.getElementType());
      if (!pointerType)
        return tensorType;
      return tensorType.clone(IntegerType::get(tensorType.getContext(), 64));
    });
  }
};

static void addMemoryConversionLegalities(ConversionTarget &target,
                                          MemoryTypeConverter &typeConverter) {
  target.addLegalOp<ModuleOp>();

  // Partial conversion is intentionally opt-in. Supporting operations such as
  // tensor.empty may temporarily carry a pointer element type but are owned by
  // the converter of their consuming structured custom op, not by a standalone
  // pointer conversion pattern.
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });

  // Check whether pointer conversion is needed without running the type
  // converter: isLegal() would try to form memref<?xtensor<...>> for a block
  // pointer. The block-pointer patterns materialize its memref using the
  // pointer's shape, offsets and strides instead.
  target.addDynamicallyLegalDialect<triton::TritonDialect,
                                    triton::ascend::TritonAscendDialect>(
      [](Operation *op) {
        return hasPointerFreeTypes(op->getOperandTypes()) &&
               hasPointerFreeTypes(op->getResultTypes());
      });

  // These operations are the semantic boundary of the first stage. Most of
  // them also carry a Triton pointer and would be selected by the generic type
  // rule above; listing them explicitly makes the invariant robust if an
  // earlier pass has already adapted the pointer operand to a memref.
  target.addIllegalOp<triton::DescriptorLoadOp, triton::DescriptorStoreOp,
                      triton::DescriptorScatterOp, triton::DescriptorGatherOp,
                      triton::DescriptorReduceOp>();
  target.addIllegalOp<
      triton::LoadOp, triton::StoreOp, triton::AtomicRMWOp, triton::AtomicCASOp,
      triton::ascend::IndirectLoadOp, triton::ascend::IndirectStoreOp,
      triton::ascend::StrideLoadOp, triton::ascend::StrideStoreOp,
      triton::ascend::GatherOutToUbOp, triton::ascend::ScatterUbToOutOp,
      triton::ascend::IndexSelectSimdOp, triton::ascend::IndexPutOp>();

  target.addDynamicallyLegalOp<triton::FuncOp>([&](triton::FuncOp op) {
    return !op.isExternal() &&
           typeConverter.isSignatureLegal(op.getFunctionType());
  });
  target.addDynamicallyLegalOp<hivm::CustomOp>([](hivm::CustomOp op) {
    return isCustomOpOperandTypesLegal(op->getOperandTypes()) &&
           hasPointerFreeTypes(op->getResultTypes());
  });
  target.addDynamicallyLegalOp<hivm::CustomMacroOp>([](hivm::CustomMacroOp op) {
    return isCustomOpOperandTypesLegal(op->getOperandTypes()) &&
           hasPointerFreeTypes(op->getResultTypes());
  });
  target.addDynamicallyLegalOp<annotation::MarkOp>([](annotation::MarkOp op) {
    return hasPointerFreeTypes(op->getOperandTypes());
  });
  target.addDynamicallyLegalOp<arith::SelectOp>(
      [](arith::SelectOp op) { return !isScalarPointerSelect(op); });
  target.addDynamicallyLegalOp<scf::IfOp>(
      [](scf::IfOp op) { return !hasScalarPointerResult(op); });

  auto controlFlowTerminatorLegal = [](Operation *op) {
    Operation *parent = op->getParentOp();
    if (parent && parent->hasAttr(kScalarPointerCarrierBoundaryAttr)) {
      if (auto parentIf = dyn_cast<scf::IfOp>(parent))
        return llvm::equal(op->getOperandTypes(), parentIf.getResultTypes());
    }
    if (parent && parent->hasAttr(controlflow::kPointerDescriptorBoundaryAttr))
      return hasPointerFreeControlFlowBoundary(
          cast<LoopLikeOpInterface>(parent));
    return hasPointerFreeTypes(op->getOperandTypes());
  };
  target.addDynamicallyLegalOp<scf::YieldOp, scf::ConditionOp>(
      controlFlowTerminatorLegal);

  target.addDynamicallyLegalOp<scf::ForOp, scf::WhileOp>([](Operation *op) {
    return hasPointerFreeControlFlowBoundary(cast<LoopLikeOpInterface>(op));
  });
  target.addLegalOp<triton::AddPtrOp, triton::SplatOp, triton::BroadcastOp,
                    triton::ExpandDimsOp, triton::MakeTensorPtrOp,
                    triton::AdvanceOp, triton::ReshapeOp, triton::TransOp>();
  target.addDynamicallyLegalOp<triton::BitcastOp>([](triton::BitcastOp op) {
    return !isa<triton::PointerType>(op.getType());
  });

  // Numerical TTIR is legal under the dialect rule above. Keeping it intact is
  // what lets ordinary DCE decide whether an address producer is dead after
  // the memory operations have disappeared.
}

} // namespace

static void removePointerConversionHandoffAttrs(ModuleOp moduleOp) {
  moduleOp.walk([](LoopLikeOpInterface loopOp) {
    loopOp->removeAttr(controlflow::kPointerDescriptorBoundaryAttr);
  });
  moduleOp.walk([](Operation *op) {
    op->removeAttr(controlflow::kPointerDescriptorRebuildAttr);
    op->removeAttr(controlflow::kPointerDescriptorOffsetFormAttr);
    op->removeAttr(controlflow::kPointerDescriptorStructuredAxesAttr);
    op->removeAttr(kScalarPointerCarrierBoundaryAttr);
  });
}

// Establish the structural boundary required by numerical conversion.
// Include signatures and region arguments, not just operation results.
static LogicalResult verifyMemoryBoundary(ModuleOp moduleOp) {
  bool valid = true;
  moduleOp.walk([&](Operation *op) {
    if (isa<triton::LoadOp, triton::StoreOp, triton::AtomicRMWOp,
            triton::AtomicCASOp, triton::DescriptorLoadOp,
            triton::DescriptorStoreOp, triton::DescriptorScatterOp,
            triton::DescriptorGatherOp, triton::DescriptorReduceOp,
            triton::ascend::IndirectLoadOp, triton::ascend::IndirectStoreOp,
            triton::ascend::StrideLoadOp, triton::ascend::StrideStoreOp,
            triton::ascend::GatherOutToUbOp, triton::ascend::ScatterUbToOutOp,
            triton::ascend::IndexSelectSimdOp, triton::ascend::IndexPutOp>(
            op)) {
      op->emitError("source memory operation survived memory conversion");
      valid = false;
    }
    if (!hasPointerFreeTypes(op->getOperandTypes()) ||
        !hasPointerFreeTypes(op->getResultTypes())) {
      op->emitError("pointer-bearing operation survived memory conversion");
      valid = false;
    }
    if (auto func = dyn_cast<triton::FuncOp>(op);
        func && (!hasPointerFreeTypes(func.getFunctionType().getInputs()) ||
                 !hasPointerFreeTypes(func.getFunctionType().getResults()))) {
      func.emitError("pointer-bearing signature survived memory conversion");
      valid = false;
    }
    for (Region &region : op->getRegions()) {
      for (Block &block : region) {
        if (!hasPointerFreeTypes(block.getArgumentTypes())) {
          op->emitError(
              "pointer-bearing region argument survived memory conversion");
          valid = false;
        }
      }
    }
  });
  return success(valid);
}

static void normalizeSingletonStrides(ModuleOp moduleOp) {
  // Folding can expose a constant stride. A singleton axis only uses index
  // zero, so a unit stride addresses the same element. Keep the dynamic slot
  // and result type for consumers that already use this view.
  moduleOp.walk([](memref::ReinterpretCastOp view) {
    if (!view.getSizes().empty() || view.getStrides().empty())
      return;
    Value one;
    for (auto [axis, size] : llvm::enumerate(view.getStaticSizes())) {
      if (size != 1 || !view.isDynamicStride(axis))
        continue;
      OpOperand &stride =
          view->getOpOperand(view.getIndexOfDynamicStride(axis));
      if (!mlir::isZero(stride.get()))
        continue;
      if (!one)
        one = OpBuilder(view).create<arith::ConstantIndexOp>(view.getLoc(), 1);
      stride.set(one);
    }
  });
}

LogicalResult finishMemoryConversion(ModuleOp moduleOp, RunPipeline run) {
  // Pointer/control-flow handoff metadata has no consumers after the memory
  // stage. Drop it before canonicalization so SCF can safely remove dead
  // iter_args and results in addition to ordinary trivially-dead operations.
  removePointerConversionHandoffAttrs(moduleOp);

  OpPassManager cleanupPipeline(moduleOp.getOperationName());
  cleanupPipeline.addPass(createCSEPass());
  cleanupPipeline.addPass(createCanonicalizerPass());
  if (failed(run(cleanupPipeline, moduleOp)))
    return failure();

  normalizeSingletonStrides(moduleOp);
  return verifyMemoryBoundary(moduleOp);
}

LogicalResult applyMemoryConversion(ModuleOp module, const AccessFacts &facts,
                                    bool compileOn91095,
                                    ascend::CompileMode mode) {
  MLIRContext *ctx = module.getContext();
  MemoryTypeConverter converter;
  ConversionTarget target(*ctx);
  addMemoryConversionLegalities(target, converter);
  RewritePatternSet patterns(ctx);
  FunctionConverter::populateSignaturePatterns(converter, patterns);
  populatePointerBoundaryPatterns(patterns, converter, facts);
  populateAccessPatterns(patterns, converter, facts, compileOn91095, mode,
                         !FunctionConverter::requiresCube(module));
  populateAscendMemoryOpPatterns(patterns, facts.pointers);
  populatePointerConversionPatterns(patterns, converter, facts.pointers);
  ConversionConfig config;
  config.buildMaterializations = false;
  config.foldingMode = DialectConversionFoldingMode::Never;
  if (failed(
          applyPartialConversion(module, target, std::move(patterns), config)))
    return module.emitError("failed to convert memory operations");

  return success();
}

} // namespace mlir::triton::memory_access
