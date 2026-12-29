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

#include "Decomposition.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/IRMapping.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include <optional>

namespace mlir::triton::memory_access {
namespace {
// Only signed comparisons against the same fixed, zero-based range are
// accepted. Preserve the original bound's integer semantics, including
// negative values; MaskState clamps the eventual access extent.
static OpFoldResult getPrefixBound(Value mask, Value range) {
  auto cmp = mask.getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
      cmp.getLhs() != range)
    return {};
  if (auto splat = cmp.getRhs().getDefiningOp<triton::SplatOp>())
    return splat.getSrc();
  if (auto constant = cmp.getRhs().getDefiningOp<arith::ConstantOp>()) {
    auto dense = dyn_cast<DenseIntElementsAttr>(constant.getValue());
    if (dense && dense.isSplat())
      return IntegerAttr::get(dense.getElementType(),
                              dense.getSplatValue<APInt>());
  }
  return {};
}

// (lane < bound) & (lane < limit) == lane < min(bound, limit).
// Carry the exact scalar boundary instead of a tensor<i1>. This retains the
// history even when limits grow again, and lets the existing range lowering
// keep using subview/copy.
struct CanonicalizeLoopPrefixMask : OpRewritePattern<scf::ForOp> {
  using OpRewritePattern<scf::ForOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(scf::ForOp loop,
                                PatternRewriter &rewriter) const override {
    std::optional<unsigned> maskSlot;
    for (auto [slot, init] : llvm::enumerate(loop.getInitArgs())) {
      auto type = dyn_cast<RankedTensorType>(init.getType());
      if (!type || !type.getElementType().isInteger(1))
        continue;
      if (maskSlot || type.getRank() != 1 || !type.hasStaticShape())
        return failure();
      maskSlot = slot;
    }
    if (!maskSlot)
      return failure();

    unsigned slot = *maskSlot;
    auto iterMask = loop.getRegionIterArgs()[slot];
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    auto update = yield.getOperand(slot).getDefiningOp<arith::AndIOp>();
    if (!update || update->getBlock() != loop.getBody())
      return failure();
    Value condition;
    if (update.getLhs() == iterMask)
      condition = update.getRhs();
    else if (update.getRhs() == iterMask)
      condition = update.getLhs();
    else
      return failure();

    auto cmp = condition.getDefiningOp<arith::CmpIOp>();
    if (!cmp)
      return failure();
    auto range = cmp.getLhs().getDefiningOp<triton::MakeRangeOp>();
    auto maskType = cast<RankedTensorType>(iterMask.getType());
    if (!range || range.getStart() != 0 || range.getEnd() <= 0 ||
        range.getEnd() != maskType.getDimSize(0) ||
        !loop.isDefinedOutsideOfLoop(range.getResult()))
      return failure();
    OpFoldResult limit = getPrefixBound(condition, range);
    if (!limit)
      return failure();

    Value init = loop.getInitArgs()[slot];
    OpFoldResult initialBound = getPrefixBound(init, range);
    if (!initialBound) {
      auto constant = init.getDefiningOp<arith::ConstantOp>();
      auto dense = constant
                       ? dyn_cast<DenseIntElementsAttr>(constant.getValue())
                       : DenseIntElementsAttr();
      if (!dense || !dense.isSplat())
        return failure();
      initialBound = rewriter.getI32IntegerAttr(
          dense.getSplatValue<APInt>().isZero() ? 0 : range.getEnd());
    }

    IRMapping mapping;
    auto materializeBound = [&](OpFoldResult bound) -> Value {
      if (auto value = dyn_cast<Value>(bound))
        return mapping.lookupOrDefault(value);
      return rewriter.create<arith::ConstantOp>(
          loop.getLoc(), cast<IntegerAttr>(cast<Attribute>(bound)));
    };
    auto makeMask = [&](Value bound) -> Value {
      auto splat = rewriter.create<triton::SplatOp>(loop.getLoc(),
                                                    range.getType(), bound);
      return rewriter.create<arith::CmpIOp>(
          loop.getLoc(), arith::CmpIPredicate::slt, range.getResult(), splat);
    };

    SmallVector<Value> inits(loop.getInitArgs());
    inits[slot] = materializeBound(initialBound);
    auto newLoop = rewriter.create<scf::ForOp>(
        loop.getLoc(), loop.getLowerBound(), loop.getUpperBound(),
        loop.getStep(), inits);
    newLoop->setAttrs(loop->getAttrs());
    if (!newLoop.getBody()->empty())
      rewriter.eraseOp(newLoop.getBody()->getTerminator());
    rewriter.setInsertionPointToStart(newLoop.getBody());
    mapping.map(loop.getInductionVar(), newLoop.getInductionVar());
    for (auto [index, argument] : llvm::enumerate(loop.getRegionIterArgs())) {
      Value replacement = newLoop.getRegionIterArgs()[index];
      if (index == slot)
        replacement = makeMask(replacement);
      mapping.map(argument, replacement);
    }

    Value nextBound;
    for (Operation &op : loop.getBody()->without_terminator()) {
      if (&op == update.getOperation()) {
        nextBound = rewriter.create<arith::MinSIOp>(
            update.getLoc(), newLoop.getRegionIterArgs()[slot],
            materializeBound(limit));
        mapping.map(update.getResult(), makeMask(nextBound));
      } else {
        rewriter.clone(op, mapping);
      }
    }
    SmallVector<Value> yielded;
    for (auto [index, value] : llvm::enumerate(yield.getOperands()))
      yielded.push_back(index == slot ? nextBound
                                      : mapping.lookupOrDefault(value));
    rewriter.create<scf::YieldOp>(yield.getLoc(), yielded);

    rewriter.setInsertionPointAfter(newLoop);
    SmallVector<Value> results(newLoop.getResults());
    // Reconstruct the initial mask too when the loop executes zero times.
    results[slot] = makeMask(results[slot]);
    rewriter.replaceOp(loop, results);
    return success();
  }
};

} // namespace

void populateLoopMaskPatterns(RewritePatternSet &patterns) {
  patterns.add<CanonicalizeLoopPrefixMask>(patterns.getContext());
}
} // namespace mlir::triton::memory_access
