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

#include "../Analysis/AnalysisHelpers.h"
#include "../MemoryStages.h"
#include "../PointerBoundary.h"
#include "AccessLowering.h"
#include "AscendMemoryOpConversion.h"
#include "PointerConversion.h"
#include "Utils/Utils.h"
#include "ascend/include/Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "ascend/include/TritonToLinalg/FunctionConverter.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::triton::memory_access {

namespace {
// Finish changing the entry block before creating any pointer analysis. The
// signature conversion invalidates old arguments, including numerical ones.
static LogicalResult prepareSignatures(ModuleOp module,
                                       MemoryTypeConverter &typeConverter) {
  ConversionTarget target(*module.getContext());
  target.addDynamicallyLegalOp<triton::FuncOp>([&](triton::FuncOp op) {
    return !op.isExternal() &&
           typeConverter.isSignatureLegal(op.getFunctionType());
  });
  RewritePatternSet patterns(module.getContext());
  FunctionConverter::populateSignaturePatterns(typeConverter, patterns);
  ConversionConfig config;
  config.foldingMode = DialectConversionFoldingMode::Never;
  return applyPartialConversion(module, target, std::move(patterns), config);
}

static void addMemoryConversionLegalities(ConversionTarget &target) {
  target.addLegalOp<ModuleOp>();

  // Partial conversion is intentionally opt-in. Supporting operations such as
  // tensor.empty may temporarily carry a pointer element type but are owned by
  // the converter of their consuming structured custom op, not by a standalone
  // pointer conversion pattern.
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });

  // Legality is based on the source types. Conversion patterns resolve
  // actual pointer offsets and strides when materializing views.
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

  target.addDynamicallyLegalOp<hivm::CustomOp, hivm::CustomMacroOp>(
      [](Operation *op) {
        return hasPointerFreeTypes(op->getOperandTypes()) &&
               hasPointerFreeTypes(op->getResultTypes());
      });
  target.addDynamicallyLegalOp<annotation::MarkOp>([](annotation::MarkOp op) {
    return hasPointerFreeTypes(op->getOperandTypes());
  });
  target.addDynamicallyLegalOp<arith::SelectOp>(
      [](arith::SelectOp op) { return !isScalarPointerSelect(op); });
  // Preparation rewrites scalar SCF pointers to i64 addresses or offsets.
  // Reject unprepared boundaries even when Convert runs on its own.
  target.addDynamicallyLegalOp<scf::IfOp>(
      [](scf::IfOp op) { return hasPointerFreeTypes(op.getResultTypes()); });
  target.addDynamicallyLegalOp<scf::YieldOp, scf::ConditionOp>(
      [](Operation *op) { return hasPointerFreeTypes(op->getOperandTypes()); });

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

static LogicalResult finishMemoryConversion(ModuleOp moduleOp,
                                            RunPipeline run) {
  OpPassManager cleanupPipeline(moduleOp.getOperationName());
  cleanupPipeline.addPass(createCSEPass());
  cleanupPipeline.addPass(createCanonicalizerPass());
  if (failed(run(cleanupPipeline, moduleOp)))
    return failure();

  normalizeSingletonStrides(moduleOp);
  return verifyMemoryBoundary(moduleOp);
}

static LogicalResult applyMemoryConversion(ModuleOp module,
                                           AccessTarget accessTarget) {
  MLIRContext *ctx = module.getContext();
  MemoryTypeConverter converter;
  if (failed(prepareSignatures(module, converter)))
    return failure();

  // Materializing a returned pointer tensor uses its byte address and may
  // drop the only use of a widening cast. Keep those casts for validation.
  SmallVector<triton::BitcastOp> pointerCasts;
  module.walk([&](triton::BitcastOp cast) {
    if (!cast->use_empty() && containsTritonPointer(cast.getType()))
      pointerCasts.push_back(cast);
  });
  if (failed(preparePointerReturns(module)))
    return failure();

  // Only dependencies between operations require the original use graph.
  DenseSet<Operation *> volatileLoads;
  module.walk([&](LoadOp load) {
    if (load.getIsVolatile() ||
        ConverterUtils::requiresVolatileIndirectLoad(load.getPtr(), load))
      volatileLoads.insert(load);
  });
  AtomicGroups groups;
  if (failed(prepareAtomicGroups(module, accessTarget, groups)))
    return failure();

  // Replacements are deferred until the driver commits. With the signature
  // fixed and folding disabled the source operands remain valid throughout
  // this session. Numeric helpers are inserted at their source definitions.
  AnalysisHelpers helpers;
  OpBuilder builder(ctx, &helpers);
  ptr::PtrAnalysis analysis(builder);
  if (failed(bindCustomPointerSources(module, analysis)))
    return failure();
  // Retyping a displaced tensor base can create a *scalar* tt.bitcast. Make
  // these visible to the driver before it builds its legalization worklist.
  // This also checks widening once, even when several loads use the cast.
  for (auto cast : pointerCasts) {
    ptr::PtrAnalysis::FailureKind reason;
    if (failed(analysis.analyzeForAccess(cast.getResult(), reason)) &&
        reason == ptr::PtrAnalysis::FailureKind::Invalid)
      return failure();
  }

  ConversionTarget target(*ctx);
  addMemoryConversionLegalities(target);
  RewritePatternSet patterns(ctx);
  populateAccessPatterns(patterns, analysis, volatileLoads, groups,
                         accessTarget);
  populateAscendMemoryOpPatterns(patterns, analysis);
  populatePointerConversionPatterns(patterns, converter, analysis);
  ConversionConfig config;
  config.allowPatternRollback = true;
  config.buildMaterializations = false;
  config.foldingMode = DialectConversionFoldingMode::Never;
  if (failed(
          applyPartialConversion(module, target, std::move(patterns), config)))
    return module.emitError("failed to convert memory operations");
  helpers.release();
  return success();
}

LogicalResult convertMemoryAccesses(ModuleOp module,
                                    const TritonMemoryAccessOptions &options,
                                    ascend::CompileMode mode, RunPipeline run) {
  if (failed(verifyDecomposedPointers(module)) ||
      failed(verifyCanonicalMemoryOps(module)))
    return failure();
  const auto target = AccessTarget::get(module, options, mode);
  if (failed(applyMemoryConversion(module, target)))
    return failure();
  return finishMemoryConversion(module, run);
}
} // namespace mlir::triton::memory_access
