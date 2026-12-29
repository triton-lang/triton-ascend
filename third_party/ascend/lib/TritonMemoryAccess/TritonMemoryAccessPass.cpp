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

#include "MemoryStages.h"
#include "ascend/include/Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "ascend/include/TritonToLinalg/FunctionConverter.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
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

namespace mlir::triton {
#define GEN_PASS_DEF_TRITONDECOMPOSEPOINTERS
#define GEN_PASS_DEF_TRITONOPTIMIZEMEMORYACCESS
#define GEN_PASS_DEF_TRITONCANONICALIZEMEMORYACCESS
#define GEN_PASS_DEF_TRITONCONVERTMEMORYACCESS
#define GEN_PASS_DEF_TRITONMEMORYACCESS
#include "ascend/include/TritonMemoryAccess/Passes.h.inc"

namespace memory_access {
AccessTarget AccessTarget::get(ModuleOp module,
                               const TritonMemoryAccessOptions &options,
                               ascend::CompileMode mode) {
  return {options.compileOn91095, mode, FunctionConverter::requiresCube(module),
          hacc::utils::isAscend910_95(module)};
}
} // namespace memory_access

namespace {
class DecomposePointers final
    : public impl::TritonDecomposePointersBase<DecomposePointers> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry
        .insert<arith::ArithDialect, scf::SCFDialect, tensor::TensorDialect,
                annotation::AnnotationDialect, cf::ControlFlowDialect,
                ub::UBDialect, LLVM::LLVMDialect, scope::ScopeDialect,
                triton::TritonDialect, triton::ascend::TritonAscendDialect>();
  }
  void runOnOperation() override {
    auto run = [&](OpPassManager &pipeline, Operation *root) {
      return runPipeline(pipeline, root);
    };
    if (failed(memory_access::decomposePointers(getOperation(), run)))
      signalPassFailure();
  }
};

template <typename Base> class MemoryPass : public Base {
public:
  MemoryPass() = default;
  explicit MemoryPass(const TritonMemoryAccessOptions &options) {
    this->compileOn91095 = options.compileOn91095;
    this->forceExplicitLoadTranspose = options.forceExplicitLoadTranspose;
    this->compileMode = options.compileMode;
  }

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

  void runOnOperation() final {
    TritonMemoryAccessOptions options;
    options.forceExplicitLoadTranspose = this->forceExplicitLoadTranspose;
    options.compileOn91095 = this->compileOn91095;
    options.compileMode = this->compileMode;
    auto mode = ascend::parseCompileMode(options.compileMode);
    if (!mode) {
      this->getOperation().emitError()
          << "unknown memory compile-mode: " << options.compileMode;
      return this->signalPassFailure();
    }
    auto run = [&](OpPassManager &pipeline, Operation *root) {
      return this->runPipeline(pipeline, root);
    };
    if (failed(runStage(this->getOperation(), options, *mode, run)))
      this->signalPassFailure();
  }

  virtual LogicalResult runStage(ModuleOp, const TritonMemoryAccessOptions &,
                                 ascend::CompileMode,
                                 memory_access::RunPipeline) = 0;
};

class OptimizeMemoryAccess final
    : public MemoryPass<
          impl::TritonOptimizeMemoryAccessBase<OptimizeMemoryAccess>> {
public:
  using MemoryPass::MemoryPass;

  LogicalResult runStage(ModuleOp module,
                         const TritonMemoryAccessOptions &options,
                         ascend::CompileMode mode,
                         memory_access::RunPipeline run) override {
    return memory_access::optimizeMemoryAccesses(module, options, mode, run);
  }
};

class CanonicalizeMemoryAccess final
    : public impl::TritonCanonicalizeMemoryAccessBase<
          CanonicalizeMemoryAccess> {
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, scf::SCFDialect, tensor::TensorDialect,
                    triton::TritonDialect, LLVM::LLVMDialect>();
  }

  void runOnOperation() override {
    auto run = [&](OpPassManager &pipeline, Operation *root) {
      return runPipeline(pipeline, root);
    };
    if (failed(memory_access::canonicalizeMemoryAccesses(getOperation(), run)))
      signalPassFailure();
  }
};

class ConvertMemoryAccess final
    : public MemoryPass<
          impl::TritonConvertMemoryAccessBase<ConvertMemoryAccess>> {
public:
  using MemoryPass::MemoryPass;

  LogicalResult runStage(ModuleOp module,
                         const TritonMemoryAccessOptions &options,
                         ascend::CompileMode mode,
                         memory_access::RunPipeline run) override {
    return memory_access::convertMemoryAccesses(module, options, mode, run);
  }
};

// Keep the standalone entry point for callers that already supply TTIR.
class TritonMemoryAccessPass final
    : public MemoryPass<impl::TritonMemoryAccessBase<TritonMemoryAccessPass>> {
public:
  using MemoryPass::MemoryPass;

  LogicalResult runStage(ModuleOp module,
                         const TritonMemoryAccessOptions &options,
                         ascend::CompileMode,
                         memory_access::RunPipeline run) override {
    OpPassManager pipeline(module.getOperationName());
    addTritonMemoryAccessPasses(pipeline, options);
    return run(pipeline, module);
  }
};
} // namespace

std::unique_ptr<OperationPass<ModuleOp>> createTritonDecomposePointersPass() {
  return std::make_unique<DecomposePointers>();
}

std::unique_ptr<OperationPass<ModuleOp>>
createTritonOptimizeMemoryAccessPass(const TritonMemoryAccessOptions &options) {
  return std::make_unique<OptimizeMemoryAccess>(options);
}

std::unique_ptr<OperationPass<ModuleOp>>
createTritonCanonicalizeMemoryAccessPass() {
  return std::make_unique<CanonicalizeMemoryAccess>();
}

std::unique_ptr<OperationPass<ModuleOp>>
createTritonConvertMemoryAccessPass(const TritonMemoryAccessOptions &options) {
  return std::make_unique<ConvertMemoryAccess>(options);
}

void addTritonMemoryAccessPasses(OpPassManager &pipeline,
                                 const TritonMemoryAccessOptions &options) {
  pipeline.addPass(createTritonDecomposePointersPass());
  pipeline.addPass(createTritonOptimizeMemoryAccessPass(options));
  pipeline.addPass(createTritonCanonicalizeMemoryAccessPass());
  pipeline.addPass(createTritonConvertMemoryAccessPass(options));
}

std::unique_ptr<OperationPass<ModuleOp>>
createTritonMemoryAccessPass(const TritonMemoryAccessOptions &options) {
  return std::make_unique<TritonMemoryAccessPass>(options);
}
} // namespace mlir::triton
