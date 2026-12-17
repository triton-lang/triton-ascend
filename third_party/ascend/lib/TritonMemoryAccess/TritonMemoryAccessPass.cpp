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

#include "Conversion/AccessFacts.h"
#include "MemoryStages.h"
#include "ascend/include/Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::memory_access {

static LogicalResult convertMemory(ModuleOp module,
                                   const TritonMemoryAccessOptions &options,
                                   RunPipeline run) {
  auto mode = triton::ascend::parseCompileMode(options.compileMode);
  if (!mode)
    return module.emitError()
           << "unknown memory compile-mode: " << options.compileMode;
  compileOn91095Flag = options.compileOn91095;
  if (failed(prepareAccesses(module, options, *mode, run)))
    return failure();

  AccessFacts facts;
  if (failed(analyzeMemoryAccesses(module, facts)) ||
      failed(
          applyMemoryConversion(module, facts, options.compileOn91095, *mode)))
    return failure();
  return finishMemoryConversion(module, run);
}

} // namespace mlir::triton::memory_access

namespace mlir::triton {
#define GEN_PASS_DEF_TRITONMEMORYACCESS
#include "ascend/include/TritonMemoryAccess/Passes.h.inc"

namespace {
class TritonMemoryAccessPass final
    : public impl::TritonMemoryAccessBase<TritonMemoryAccessPass> {
public:
  using Base::Base;
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<func::FuncDialect, arith::ArithDialect, math::MathDialect,
                    linalg::LinalgDialect, affine::AffineDialect,
                    cf::ControlFlowDialect, scf::SCFDialect, ub::UBDialect,
                    tensor::TensorDialect, bufferization::BufferizationDialect,
                    memref::MemRefDialect, hfusion::HFusionDialect,
                    hivm::HIVMDialect, annotation::AnnotationDialect,
                    LLVM::LLVMDialect, triton::ascend::TritonAscendDialect,
                    scope::ScopeDialect>();
  }
  void runOnOperation() override {
    TritonMemoryAccessOptions options;
    options.forceExplicitLoadTranspose = forceExplicitLoadTranspose;
    options.compileOn91095 = compileOn91095;
    options.compileMode = compileMode;
    auto run = [&](OpPassManager &pipeline, Operation *root) {
      return runPipeline(pipeline, root);
    };
    if (failed(memory_access::convertMemory(getOperation(), options, run)))
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
createTritonMemoryAccessPass(const TritonMemoryAccessOptions &options) {
  return std::make_unique<TritonMemoryAccessPass>(options);
}
} // namespace mlir::triton
