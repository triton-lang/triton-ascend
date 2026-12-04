/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Debug.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"

#include "ascend/include/DynamicCVPipeline/Common/Utils.h"
#include "ascend/include/DynamicCVPipeline/PreCheckAvailable.h"

using namespace mlir;
using namespace triton;

static constexpr const char *DEBUG_TYPE = "tcb-buffer-reuse-blacklist";
#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define LDBG(...)                                                              \
  LLVM_DEBUG({                                                                 \
    DBGS();                                                                    \
    llvm::dbgs() << __VA_ARGS__ << "\n";                                       \
  })

namespace {

/// Predicate describing a module-level pattern that makes TCB buffer reuse
/// unsafe.
using ModulePatternMatcher = bool (*)(ModuleOp module);

static constexpr int64_t kPreProcessBwdBS128 = 128;
static constexpr const char *kPreProcessBwdKernelMerged =
    "pre_process_bwd_kernel_merged";

// Matches the `pre_process_bwd_kernel_merged` kernel when every `linalg.matmul`
// in the module produces an output whose second dimension (N) is 128. This is
// the head/BS dimension that distinguishes the BS=128 configuration from BS=64.
static bool matchesPreProcessBwdKernelMerged(ModuleOp module) {
  bool foundTargetFunc = false;
  module.walk([&](func::FuncOp funcOp) -> WalkResult {
    if (funcOp.getSymName() == kPreProcessBwdKernelMerged) {
      foundTargetFunc = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (!foundTargetFunc) {
    return false;
  }

  bool hasMatmul = false;
  WalkResult result = module.walk([&](linalg::MatmulOp matmulOp) -> WalkResult {
    hasMatmul = true;
    ValueRange outs = matmulOp.getDpsInits();
    if (outs.empty()) {
      return WalkResult::interrupt();
    }
    auto outType = dyn_cast<RankedTensorType>(outs.front().getType());
    if (!outType || outType.getRank() < 2 ||
        outType.getShape()[1] != kPreProcessBwdBS128) {
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });

  return hasMatmul && !result.wasInterrupted();
}

// Add new module patterns here. Each matcher should be a small static helper
// function above this table.
static const llvm::SmallVector<ModulePatternMatcher> kRules = {
    matchesPreProcessBwdKernelMerged,
};

} // namespace

void TcbBufferReuseBlacklistPass::runOnOperation() {
  ModuleOp module = getOperation();

  if (CVPipeline::hasFallbackAttr(module)) {
    return;
  }

  LDBG("Enter TcbBufferReuseBlacklist pass.");

  for (ModulePatternMatcher matchesModule : kRules) {
    if (!matchesModule(module)) {
      continue;
    }

    LDBG("Fallback because the module matched a blacklist pattern, which may "
         "cause TCB buffer to be reused.");
    CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_IGNORED);
    return;
  }

  LDBG("No TCB buffer reuse blacklist op matched, passed.");
}

namespace mlir {
namespace triton {

std::unique_ptr<OperationPass<ModuleOp>> createTcbBufferReuseBlacklistPass() {
  return std::make_unique<TcbBufferReuseBlacklistPass>();
}

} // namespace triton
} // namespace mlir
