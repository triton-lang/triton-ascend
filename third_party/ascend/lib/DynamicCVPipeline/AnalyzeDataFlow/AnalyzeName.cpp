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

#include "ascend/include/DynamicCVPipeline/AnalyzeDataFlow.h"
#include "ascend/include/DynamicCVPipeline/Common/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Debug.h"

static constexpr const char *DEBUG_TYPE = "analyze-name";
#define DBGS() (llvm::dbgs() << '[' << DEBUG_TYPE << "] ")
#define LDBG(...)                                                              \
  LLVM_DEBUG({                                                                 \
    DBGS();                                                                    \
    llvm::dbgs() << __VA_ARGS__;                                               \
    llvm::dbgs() << "\n";                                                      \
  })

using namespace mlir;
using namespace triton;

namespace {

static constexpr llvm::StringLiteral interceptrFunc[]{
    "_sparse_decode_kernel",
    "fused_chunk_fwd_kernel",
    "parallel_nsa_fwd_kernel",
    "fused_chunk_bwd_kernel",
    "parallel_nsa_bwd_kernel_dkv",
    "triton_flex_attention_bwd_dkdv_mask_out",
    "chunk_dv_local_bwd_kernel_full",
    "chunk_dqkwg_bwd_kernel_full",
    "chunk_gdn2_bwd_kernel_wy_dA_finalize_npu",
    "chunk_gdn2_bwd_kernel_intra",
    "parallel_deltaformer_bwd_kernel_qk",
    "chunk_kda_bwd_kernel_wy_dA_finalize_npu",
    "chunk_kda_bwd_kernel_wy_k_part_npu",
    "chunk_kda_bwd_kernel_dAv_npu",
    "chunk_gated_delta_rule_fwd_kernel_wy_npu",
    "parallel_parallax_fwd_kernel_npu",
    "parallel_parallax_fwd_accum_kernel_npu",
    "parallel_parallax_bwd_kernel_dkv_npu",
    "parallel_wall_attn_bwd_kernel_dkv",
    "chunk_kda_bwd_kernel_wy_dw_part_npu",
    "chunk_kda_bwd_kernel_intra_npu"};

static constexpr llvm::StringLiteral interceptrFuncPrefixes[] = {
    "triton_tem_fused_flex_attention_backward_bwd_dkdv_"};

static bool isInterceptedFunc(llvm::StringRef funcName) {
  return llvm::is_contained(interceptrFunc, funcName) ||
         llvm::any_of(interceptrFuncPrefixes, [&](llvm::StringRef prefix) {
           return funcName.starts_with(prefix);
         });
}

static LogicalResult verifyFuncNames(ModuleOp module) {
  WalkResult result = module.walk([&](func::FuncOp funcOp) -> WalkResult {
    auto funcName = funcOp.getSymName();
    if (!isInterceptedFunc(funcName)) {
      return WalkResult::advance();
    }

    LDBG("[INFO]: DynamicCVPipeline is interrupted by function name: "
         << funcName);
    return WalkResult::interrupt();
  });

  return result.wasInterrupted() ? failure() : success();
}

} // namespace

void AnalyzeNamePass::runOnOperation() {
  ModuleOp module = getOperation();

  if (CVPipeline::hasFallbackAttr(module)) {
    return;
  }

  LDBG("Before AnalyzeName:\n" << module << "\n");

  if (failed(verifyFuncNames(module))) {
    CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_IGNORED);
    return;
  }

  LDBG("After AnalyzeName:\n" << module << "\n");
}

namespace mlir {
namespace triton {

std::unique_ptr<OperationPass<ModuleOp>> createAnalyzeNamePass() {
  return std::make_unique<AnalyzeNamePass>();
}

} // namespace triton
} // namespace mlir
