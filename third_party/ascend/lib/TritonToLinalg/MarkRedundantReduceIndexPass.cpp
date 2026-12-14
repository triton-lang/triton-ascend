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

#include "TritonToLinalg/MarkRedundantReduceIndexPass.h"
#include "Utils/Utils.h"

#include "mlir/IR/BuiltinOps.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton {

#define GEN_PASS_DEF_MARKREDUNDANTREDUCEINDEX
#include "ascend/include/TritonToLinalg/Passes.h.inc"

namespace {

static bool hasRedundantIndex(ReduceOp op) {
  if (op.getNumOperands() != 2 || op.getNumResults() != 2 || op.getAxis() != 0)
    return false;

  Value index = op.getOperand(1);
  auto indexType = dyn_cast<RankedTensorType>(index.getType());
  if (!indexType || indexType.getRank() != 1 || indexType.getShape()[0] <= 1 ||
      !indexType.getElementType().isInteger(32))
    return false;

  // Match the full, zero-based sequence directly. An offset, slice or
  // transformed index is not necessarily equal to the reduction position.
  auto range = index.getDefiningOp<MakeRangeOp>();
  if (!range || range.getStart() != 0 ||
      range.getEnd() != indexType.getShape()[0])
    return false;

  // A second integer operand alone does not make this an indexed reduction;
  // only mark reductions that actually lower through backend reduce_with_index.
  auto params = getReduceWithIndexParams(op);
  return succeeded(params) && canUseBackendIndexedReduce(
                                  op, op.getAxis(), op.getOperands(), *params);
}

struct MarkRedundantReduceIndexPass
    : impl::MarkRedundantReduceIndexBase<MarkRedundantReduceIndexPass> {
  void runOnOperation() override {
    getOperation().walk([](ReduceOp op) {
      if (hasRedundantIndex(op))
        op->setAttr(kRedundantReduceIndexAttr, UnitAttr::get(op.getContext()));
    });
  }
};

} // namespace

std::unique_ptr<Pass> createMarkRedundantReduceIndexPass() {
  return std::make_unique<MarkRedundantReduceIndexPass>();
}

} // namespace mlir::triton
