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
#include "Optimization.h"
#include "OptimizeMaskedLoads.h"
#include "TritonToGraph/LayoutMemoryOptimization.h"
#include "ascend/include/Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "ascend/include/TritonToLinalg/MarkTensorKindPass.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"

namespace mlir::triton::memory_access {

LogicalResult optimizeMemoryAccesses(ModuleOp moduleOp,
                                     const TritonMemoryAccessOptions &options,
                                     ascend::CompileMode mode,
                                     RunPipeline run) {
  // Prune before the first core-dependent decision. An inactive write can
  // be the only remaining consumer of a dot.
  if (failed(verifyDecomposedPointers(moduleOp)) ||
      failed(validateAndPruneAtomicAccesses(moduleOp)))
    return failure();
  moduleOp.walk([](annotation::MarkOp mark) {
    auto producer = mark.getSrc().getDefiningOp();
    if (producer && isDistributedTypeCustomOp(producer) &&
        mark->hasAttr(ConverterUtils::continuousAttrName))
      mark.erase();
  });

  // Implicit permute only considers TT dot operations. Conversion also
  // accounts for custom CUBE operations and convolutions.
  bool hasDot = moduleOp
                    .walk([](Operation *op) {
                      return isa<DotOp, DotScaledOp>(op)
                                 ? WalkResult::interrupt()
                                 : WalkResult::advance();
                    })
                    .wasInterrupted();
  const auto target = AccessTarget::get(moduleOp, options, mode);
  bool mayNeedMixedExtrema =
      target.requiresCube && moduleOp
                                 .walk([](triton::AtomicRMWOp op) {
                                   auto k = op.getAtomicRmwOp();
                                   return k == RMWOp::UMIN || k == RMWOp::UMAX
                                              ? WalkResult::interrupt()
                                              : WalkResult::advance();
                                 })
                                 .wasInterrupted();
  for (auto func : moduleOp.getOps<triton::FuncOp>()) {
    RewritePatternSet splitCat(moduleOp.getContext());
    populateSplitCatPatterns(splitCat);
    if (failed(applyPatternsGreedily(func, std::move(splitCat))))
      return failure();

    RewritePatternSet layouts(moduleOp.getContext());
    // After inlining, a statically inactive write can be the last user of
    // a dot. Remove it before choosing the MIX core ratio.
    if (mayNeedMixedExtrema)
      triton::StoreOp::getCanonicalizationPatterns(layouts,
                                                   moduleOp.getContext());
    populateMemoryShapePatterns(layouts);
    populateSharedAddressPatterns(layouts);
    if (failed(applyPatternsGreedily(func, std::move(layouts))))
      return failure();
  }

  // Combine accesses while their original pointer producers and sub-axis
  // relationships are still visible. Implicit permutation below may rebuild
  // those producers and would otherwise make the pair proof depend on an
  // optimization history detail.
  if (failed(optimizeMaskedLoads(moduleOp)))
    return failure();
  const auto combineTarget = AccessTarget::get(moduleOp, options, mode);
  combineInterleavedAccesses(moduleOp, combineTarget);

  for (auto func : moduleOp.getOps<triton::FuncOp>()) {
    RewritePatternSet permute(moduleOp.getContext());
    populateImplicitPermutePatterns(permute, target, hasDot,
                                    options.forceExplicitLoadTranspose);
    // Visit each source access once. Layout queries may emit numeric helpers;
    // a rewritten access is already in its selected memory order.
    walkAndApplyPatterns(func, std::move(permute));
  }

  if (target.useTemplates()) {
    OpPassManager layout(moduleOp.getOperationName());
    layout.addPass(cfg::createLayoutMemoryCompatibilityPass(
        cfg::LayoutMemoryCompatibilityPhase::BeforeDiagonal));
    layout.addPass(cfg::createLayoutMemoryCompatibilityPass(
        cfg::LayoutMemoryCompatibilityPhase::AfterDiagonal));
    if (failed(run(layout, moduleOp)))
      return failure();
  }
  // Record tensor kinds for profiling before changing scalar memory operands.
  OpPassManager pm(moduleOp.getOperationName());
  pm.addPass(triton::createMarkTensorKindPass());
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());
  if (failed(run(pm, moduleOp)))
    return failure();

  return success();
}

} // namespace mlir::triton::memory_access
