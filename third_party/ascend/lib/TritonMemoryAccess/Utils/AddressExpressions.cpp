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

#include "../MemoryStages.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::memory_access {
namespace {
// Expose a scalar condition for loop recurrences and broadcasted addresses.
struct CompareSplatOperands : OpRewritePattern<arith::CmpIOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::CmpIOp cmp,
                                PatternRewriter &rewriter) const override {
    auto lhs = cmp.getLhs().getDefiningOp<triton::SplatOp>();
    auto rhs = cmp.getRhs().getDefiningOp<triton::SplatOp>();
    auto type = dyn_cast<RankedTensorType>(cmp.getType());
    if (!lhs || !rhs || !type)
      return failure();
    auto scalar = rewriter.create<arith::CmpIOp>(
        cmp.getLoc(), cmp.getPredicate(), lhs.getSrc(), rhs.getSrc());
    rewriter.replaceOpWithNewOp<triton::SplatOp>(cmp, type, scalar);
    return success();
  }
};

// Turn "if c then base else base + step" into "base + (if c then
// 0 else step)". A floating-point add would change the sign of -0 on
// the bypass path. Integer addition by zero preserves even flagged sums.
struct IfYieldAddHoistConverter : OpRewritePattern<scf::IfOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::IfOp branch,
                                PatternRewriter &rewriter) const override {
    if (!branch.getNumResults())
      return failure();

    auto thenYield = branch.thenYield();
    auto elseYield = branch.elseYield();
    bool changed = false;
    for (OpResult result : branch.getResults()) {
      unsigned index = result.getResultNumber();
      auto type = dyn_cast<RankedTensorType>(result.getType());
      if (!type || !type.hasStaticShape() ||
          !type.getElementType().isIntOrIndex())
        continue;

      auto hoist = [&](scf::YieldOp bypass, scf::YieldOp update) {
        Value base = bypass.getOperand(index);
        auto add = update.getOperand(index).getDefiningOp<arith::AddIOp>();
        if (!add || (add.getLhs() != base && add.getRhs() != base))
          return false;
        if (!changed)
          rewriter.startOpModification(branch);
        // A value used in both regions necessarily dominates the if.
        Value step = add.getLhs() == base ? add.getRhs() : add.getLhs();
        rewriter.setInsertionPoint(branch);
        auto zero = rewriter.create<arith::ConstantOp>(
            branch.getLoc(), type, rewriter.getZeroAttr(type));
        rewriter.modifyOpInPlace(bypass,
                                 [&] { bypass.setOperand(index, zero); });
        rewriter.modifyOpInPlace(update,
                                 [&] { update.setOperand(index, step); });
        rewriter.setInsertionPointAfter(branch);
        auto sum = rewriter.create<arith::AddIOp>(add.getLoc(), base, result,
                                                  add.getOverflowFlags());
        rewriter.replaceAllUsesExcept(result, sum.getResult(), sum);
        return true;
      };
      changed |= hoist(thenYield, elseYield) || hoist(elseYield, thenYield);
    }
    if (changed)
      rewriter.finalizeOpModification(branch);
    return success(changed);
  }
};

} // namespace

void populateSharedAddressPatterns(RewritePatternSet &patterns) {
  patterns.add<CompareSplatOperands, IfYieldAddHoistConverter>(
      patterns.getContext());
}
} // namespace mlir::triton::memory_access
