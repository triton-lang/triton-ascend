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

#ifndef TRITON_MEMORY_ACCESS_STAGES_H
#define TRITON_MEMORY_ACCESS_STAGES_H

#include "TritonMemoryAccess/Passes.h"
#include "Utils/Utils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/PassManager.h"

namespace mlir::triton::memory_access {

/// Templates are preferred for indirect transfers up to this width.
inline constexpr uint64_t indirectThresholdBytes = 128;

inline bool supportsIndirectElement(Type el) {
  return el.isF16() || el.isBF16() || el.isF32() || el.isInteger(8) ||
         el.isInteger(16) || el.isInteger(32) || el.isInteger(64) ||
         isa<Float8E4M3FNType, Float8E5M2Type>(el);
}

/// Recompute at stage boundaries after rewrites can change CUBE reachability.
struct AccessTarget {
  static AccessTarget get(ModuleOp module,
                          const TritonMemoryAccessOptions &options,
                          ascend::CompileMode mode);

  // The backend option selects the register-based architecture family.
  // Checked descriptor coordinates depend on the specific module target.
  bool regBase;
  ascend::CompileMode mode;
  bool requiresCube;
  bool isAscend950;

  bool singleAiv() const { return !requiresCube; }
  bool useTemplates() const {
    return regBase && ascend::isSimtTemplateMode(mode);
  }
};

using RunPipeline =
    llvm::function_ref<LogicalResult(OpPassManager &, Operation *)>;

/// Shared by loop decomposition and memory layout optimization.
void populateSharedAddressPatterns(RewritePatternSet &patterns);

/// Validate atomic semantics before pruning inactive updates that can
/// affect both the kernel type and memory operand normalization.
LogicalResult validateAndPruneAtomicAccesses(ModuleOp module);

/// Check the input contracts of the stages that consume prepared TTIR.
LogicalResult verifyDecomposedPointers(ModuleOp module);
LogicalResult verifyCanonicalMemoryOps(ModuleOp module);

/// Expand calls and descriptors and replace pointer-bearing region edges.
LogicalResult decomposePointers(ModuleOp module, RunPipeline run);
LogicalResult optimizeMemoryAccesses(ModuleOp module,
                                     const TritonMemoryAccessOptions &options,
                                     ascend::CompileMode mode, RunPipeline run);
LogicalResult canonicalizeMemoryAccesses(ModuleOp module, RunPipeline run);
LogicalResult convertMemoryAccesses(ModuleOp module,
                                    const TritonMemoryAccessOptions &options,
                                    ascend::CompileMode mode, RunPipeline run);

} // namespace mlir::triton::memory_access
#endif
