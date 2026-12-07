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
#include "mlir/Dialect/MemRef/IR/MemRef.h"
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

static bool hasPreProcessBwdKernelMergedFunc(ModuleOp module) {
  bool found = false;
  module.walk([&](func::FuncOp funcOp) -> WalkResult {
    if (funcOp.getSymName() == kPreProcessBwdKernelMerged) {
      found = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return found;
}

static bool matchesPreProcessBwdKernelMerged(ModuleOp module) {
  if (!hasPreProcessBwdKernelMergedFunc(module)) {
    return false;
  }

  bool hasMatmul = false;
  bool allN128 = true;
  bool has128x128 = false;
  module.walk([&](linalg::MatmulOp matmulOp) -> WalkResult {
    hasMatmul = true;
    ValueRange outs = matmulOp.getDpsInits();
    if (outs.empty()) {
      allN128 = false;
      return WalkResult::advance();
    }
    auto outType = dyn_cast<RankedTensorType>(outs.front().getType());
    if (!outType || outType.getRank() < 2) {
      allN128 = false;
      return WalkResult::advance();
    }
    if (outType.getShape()[1] != kPreProcessBwdBS128) {
      allN128 = false;
      return WalkResult::advance();
    }
    if (outType.getRank() == 2 &&
        outType.getShape()[0] == kPreProcessBwdBS128) {
      has128x128 = true;
    }
    return WalkResult::advance();
  });

  return (hasMatmul && allN128) || has128x128;
}

// Padded KDA (H == HV, K, dtype): shape2 (4, 64, f16),
// shape4 (32, 128, bf16) and shape5 (96, 128, bf16).
// B and T are runtime values. Match the Q/K and dA tile strides together;
// varlen kernels have the same tiles but also take integer index buffers.
static bool matchesPaddedKdaBwdIntra(ModuleOp module) {
  auto func = module.lookupSymbol<func::FuncOp>("chunk_kda_bwd_kernel_intra");
  if (!func)
    return false;

  for (Type type : func.getArgumentTypes()) {
    auto memref = dyn_cast<MemRefType>(type);
    if (memref && (memref.getElementType().isInteger(32) ||
                   memref.getElementType().isInteger(64)))
      return false;
  }

  constexpr int64_t kBlockSize = 32;
  constexpr int64_t kChunkSize = 64;
  auto matchesLayout = [&](int64_t heads, int64_t headDim, Type qkType) {
    bool hasQK = false;
    bool hasDA = false;
    func.walk([&](memref::ReinterpretCastOp castOp) {
      auto sizes = castOp.getStaticSizes();
      auto strides = castOp.getStaticStrides();
      if (sizes.size() != 2 || sizes[0] != kBlockSize || strides[1] != 1)
        return;
      Type element = castOp.getType().getElementType();
      hasQK |= element == qkType && sizes[1] == headDim &&
               strides[0] == heads * headDim;
      hasDA |= element.isF32() && sizes[1] == kBlockSize &&
               strides[0] == heads * kChunkSize;
    });
    return hasQK && hasDA;
  };

  auto *ctx = module.getContext();
  return matchesLayout(4, 64, Float16Type::get(ctx)) ||
         matchesLayout(32, 128, BFloat16Type::get(ctx)) ||
         matchesLayout(96, 128, BFloat16Type::get(ctx));
}

// Add new module patterns here. Each matcher should be a small static helper
// function above this table.
static const llvm::SmallVector<ModulePatternMatcher> kRules = {
    matchesPreProcessBwdKernelMerged,
    matchesPaddedKdaBwdIntra,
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
