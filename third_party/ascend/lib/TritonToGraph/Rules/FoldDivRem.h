// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#ifndef TRITON_ASCEND_GRAPH_FOLD_DIV_REM_H
#define TRITON_ASCEND_GRAPH_FOLD_DIV_REM_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::triton::cfg {

// With positive d, signed division is defined even for INT_MIN and rounds
// toward zero, so (x / d) * d + x % d == x for every lane.
inline void foldDivRemRecompositions(triton::FuncOp function) {
  SmallVector<arith::AddIOp> candidates;
  function.walk([&](arith::AddIOp add) {
    auto type = dyn_cast<RankedTensorType>(add.getType());
    if (type && type.getElementType().isInteger(32) &&
        add.getOverflowFlags() == arith::IntegerOverflowFlags::none &&
        (add.getLhs().getDefiningOp<arith::RemSIOp>() ||
         add.getRhs().getDefiningOp<arith::RemSIOp>()))
      candidates.push_back(add);
  });

  IRRewriter rewriter(function.getContext());
  for (arith::AddIOp add : candidates) {
    auto rem = add.getLhs().getDefiningOp<arith::RemSIOp>();
    Value product = add.getRhs();
    if (!rem) {
      rem = add.getRhs().getDefiningOp<arith::RemSIOp>();
      product = add.getLhs();
    }
    auto mul = product.getDefiningOp<arith::MulIOp>();
    if (!mul || mul.getOverflowFlags() != arith::IntegerOverflowFlags::none)
      continue;

    Value divisor = rem.getRhs();
    APInt d;
    if (!matchPattern(divisor, m_ConstantInt(&d)) || !d.isStrictlyPositive())
      continue;

    Value quotient;
    if (mul.getLhs() == divisor)
      quotient = mul.getRhs();
    else if (mul.getRhs() == divisor)
      quotient = mul.getLhs();
    else
      continue;

    auto div = quotient.getDefiningOp<arith::DivSIOp>();
    if (!div || div.getLhs() != rem.getLhs() || div.getRhs() != divisor)
      continue;

    rewriter.replaceOp(add, rem.getLhs());
    // Drop the product before checking whether the quotient is still shared.
    for (Operation *op :
         {rem.getOperation(), mul.getOperation(), div.getOperation()})
      if (op->use_empty())
        rewriter.eraseOp(op);
  }
}

} // namespace mlir::triton::cfg

#endif
