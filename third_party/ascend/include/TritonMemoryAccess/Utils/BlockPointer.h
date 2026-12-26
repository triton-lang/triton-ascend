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

#ifndef TRITON_MEMORY_ACCESS_BLOCK_POINTER_H
#define TRITON_MEMORY_ACCESS_BLOCK_POINTER_H

#include "ascend/include/Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include <optional>

namespace mlir::triton::ptr {

// Borrow the original SSA operands. Both forms have identical semantics,
// except that a reconstructed block carries effective index coordinates.
struct BlockPointerOperands {
  Operation *make;
  Value base;
  ValueRange shape;
  ValueRange strides;
  ValueRange offsets;
  DenseI32ArrayAttr order;

  static std::optional<BlockPointerOperands> get(Value pointer) {
    auto operands = [](auto op) {
      return BlockPointerOperands{op,
                                  op.getBase(),
                                  op.getShape(),
                                  op.getStrides(),
                                  op.getOffsets(),
                                  op.getOrderAttr()};
    };
    if (auto make = pointer.getDefiningOp<MakeTensorPtrOp>())
      return operands(make);
    if (auto make = pointer.getDefiningOp<ascend::MakeBlockPtrOp>())
      return operands(make);
    return std::nullopt;
  }
};

} // namespace mlir::triton::ptr
#endif
