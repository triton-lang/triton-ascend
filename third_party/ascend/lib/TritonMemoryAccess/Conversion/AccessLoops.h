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

#ifndef TRITON_MEMORY_ACCESS_ACCESS_LOOPS_H
#define TRITON_MEMORY_ACCESS_ACCESS_LOOPS_H

#include "AccessFacts.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::triton::memory_access {
struct Access;
struct LaneAddress {
  Value base;
  Value index;
};

enum class SliceKind { Vector, Matrix, ParallelRows };

Value remapField(OpFoldResult field, Location loc,
                 ConversionPatternRewriter &rewriter);

Value indexValue(Value value, Location loc, OpBuilder &builder);

FailureOr<LaneAddress> getLaneAddress(const ptr::PtrInfo &info,
                                      const AccessFacts &facts,
                                      ValueRange indices, Location loc,
                                      ConversionPatternRewriter &rewriter);

Value accessView(LaneAddress addr, ArrayRef<OpFoldResult> sizes,
                 ArrayRef<int64_t> strides, Location loc,
                 ConversionPatternRewriter &rewriter);

// Drop only the unit dimensions outside the logical transfer shape.
Value makeTransferSubview(Value buffer, ArrayRef<int64_t> shape,
                          ArrayRef<OpFoldResult> offsets,
                          ArrayRef<OpFoldResult> sizes, Location loc,
                          ConversionPatternRewriter &rewriter);

OpFoldResult remapBound(OpFoldResult bound,
                        ConversionPatternRewriter &rewriter);

Value enterAccessLoop(Operation *op, Value lower, Value upper, Value step,
                      ConversionPatternRewriter &rw, bool onVectorCore = true,
                      bool parallelRows = false);

template <typename Op>
FailureOr<Value> emitLane(Op op, typename Op::Adaptor adaptor, LaneAddress addr,
                          ValueRange indices, Value storeBuffer, bool templates,
                          ConversionPatternRewriter &rewriter);

template <typename Op>
FailureOr<Value>
emitSlices(Op op, typename Op::Adaptor adaptor, const AccessFacts &facts,
           const Access &access, unsigned copyAxis, int64_t run, int64_t stride,
           SliceKind kind, ConversionPatternRewriter &rewriter);

template <typename Op>
LogicalResult emitUnstructured(Op op, typename Op::Adaptor adaptor,
                               const AccessFacts &facts, const Access &access,
                               bool templates,
                               ConversionPatternRewriter &rewriter);

} // namespace mlir::triton::memory_access
#endif
