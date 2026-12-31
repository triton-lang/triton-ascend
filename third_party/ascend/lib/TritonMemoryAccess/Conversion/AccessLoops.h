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

#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include <utility>

namespace mlir::triton::memory_access {
struct AccessInfo;
enum class SliceKind { Vector, FullRankVector, Matrix };

std::optional<int64_t> getRowPitch(const AccessInfo &access, unsigned axis,
                                   int64_t run, bool allowMaskedRows = false);

/// Materialize [start, end) at the current nesting depth of a lane loop.
std::pair<Value, Value> materializeLaneRange(const AccessInfo &access,
                                             unsigned axis, Value zero,
                                             Location loc,
                                             ConversionPatternRewriter &rw);

/// Copy a rectangle per iteration, retaining the rank required by the consumer.
template <typename Op>
FailureOr<Value> emitSlices(Op op, typename Op::Adaptor adaptor,
                            const AccessInfo &access,
                            ArrayRef<unsigned> copyAxes, int64_t run,
                            int64_t stride, SliceKind kind, bool parallelRows,
                            ConversionPatternRewriter &rewriter);

/// Visit individual lanes with their own predicates and optional results.
template <typename Op>
LogicalResult emitLanes(Op op, typename Op::Adaptor adaptor,
                        const AccessInfo &access, bool templates,
                        ConversionPatternRewriter &rewriter,
                        bool vectorAtomic = false, bool forceCas = false);

} // namespace mlir::triton::memory_access
#endif
