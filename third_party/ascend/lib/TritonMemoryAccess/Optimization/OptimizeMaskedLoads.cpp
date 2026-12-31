/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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

#include "OptimizeMaskedLoads.h"
#include "TritonMemoryAccess/Analysis/MaskAnalysis.h"
#include "Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::memory_access {
namespace {

bool areComplementary(Value a, Value b) {
  auto isNot = [](Value x, Value y) {
    auto op = x.getDefiningOp<arith::XOrIOp>();
    return op && ((op.getLhs() == y && matchPattern(op.getRhs(), m_One())) ||
                  (op.getRhs() == y && matchPattern(op.getLhs(), m_One())));
  };
  return isNot(a, b) || isNot(b, a);
}

// A regular address alone says nothing about the validity of inactive lanes.
// Use only a union witnessed by the two loads. An empty mask means all lanes.
FailureOr<Value> getUnionMask(Value a, Value b) {
  if ((!a || isExactAccessMask(a)) && (!b || isExactAccessMask(b)))
    return failure();
  if (!a || !b || areComplementary(a, b))
    return Value{};

  // (bounds & p) | (bounds & !p) == bounds, including an empty rectangle.
  auto lhs = a.getDefiningOp<arith::AndIOp>();
  auto rhs = b.getDefiningOp<arith::AndIOp>();
  if (!lhs || !rhs)
    return failure();
  for (unsigned i : {0u, 1u})
    for (unsigned j : {0u, 1u}) {
      Value bounds = lhs->getOperand(i);
      if (bounds == rhs->getOperand(j) &&
          areComplementary(lhs->getOperand(1 - i), rhs->getOperand(1 - j)) &&
          isExactAccessMask(bounds))
        return bounds;
    }
  return failure();
}

bool canShare(LoadOp load) {
  // Result annotations on a masked load need not hold on the extra lanes.
  return !load.getIsVolatile() && load.getCache() != CacheModifier::CV &&
         load.getBoundaryCheck().empty() && !load.getPadding() &&
         load->getDiscardableAttrs().empty() &&
         !ConverterUtils::requiresVolatileIndirectLoad(load.getPtr(), load);
}

void restoreResult(LoadOp load, Value shared, IRRewriter &rw) {
  Value mask = load.getMask();
  if (!mask)
    return rw.replaceOp(load, shared);
  rw.setInsertionPoint(load);
  Value other = load.getOther();
  if (!other)
    other = rw.create<arith::ConstantOp>(load.getLoc(),
                                         rw.getZeroAttr(load.getType()));
  rw.replaceOpWithNewOp<arith::SelectOp>(load, mask, shared, other);
}

} // namespace

LogicalResult optimizeMaskedLoads(ModuleOp module) {
  module.walk([](LoadOp second) {
    auto tile = dyn_cast<RankedTensorType>(second.getType());
    if (!tile || !tile.hasStaticShape() || tile.getEncoding() ||
        tile.getNumElements() <= 1 || !tile.getElementType().isIntOrFloat() ||
        !isa<RankedTensorType>(second.getPtr().getType()))
      return;

    // Even a memory-free loop between reads need not return.
    Operation *prev = second->getPrevNode();
    while (prev && !prev->getNumRegions() && isPure(prev))
      prev = prev->getPrevNode();
    auto first = dyn_cast_if_present<LoadOp>(prev);
    if (!first || first.getPtr() != second.getPtr() ||
        first.getCache() != second.getCache() ||
        first.getEvict() != second.getEvict())
      return;
    auto mask = getUnionMask(first.getMask(), second.getMask());
    if (failed(mask) || !canShare(first) || !canShare(second))
      return;

    // Only the pointer and common mask must dominate the first read.
    // The second fallback can even depend on the first result.
    IRRewriter rw(first);
    Value shared = first;
    if (first.getMask()) {
      shared = rw.create<LoadOp>(first.getLoc(), first.getPtr(), *mask,
                                 first.getCache(), first.getEvict(), false);
      restoreResult(first, shared, rw);
    }
    restoreResult(second, shared, rw);
  });
  return success();
}

} // namespace mlir::triton::memory_access
