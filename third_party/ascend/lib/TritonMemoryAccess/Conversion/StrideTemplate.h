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

#ifndef TRITON_MEMORY_ACCESS_STRIDE_TEMPLATE_H
#define TRITON_MEMORY_ACCESS_STRIDE_TEMPLATE_H

#include "AccessLowering.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include <optional>

namespace mlir::triton::memory_access {

/// Return the magnitude of an eligible static inner stride greater than one.
/// The signed value in AccessInfo is used for address calculation.
std::optional<uint64_t> getStaticTemplateStride(Operation *op, Value pointer,
                                                const AccessInfo &access);
bool isMaskedSingleTile(Value mask, RankedTensorType tile);

/// Check the signed i32 loop domain of the rank 1-3 Stride implementation.
bool fitsStrideTemplate(const AccessInfo &access);

/// A prefix cannot skip leading lanes. Reject incompatible masks and origins,
/// or return the checked axes whose effective origin needs a sign guard.
std::optional<SmallVector<int32_t>>
getStrideGuardAxes(Operation *op, Value pointer, ArrayRef<int32_t> checks,
                   const AccessInfo &access);

template <typename Op>
LogicalResult emitStrideTemplate(Op op, typename Op::Adaptor adaptor,
                                 const AccessInfo &access,
                                 ArrayRef<int32_t> guardAxes,
                                 llvm::function_ref<LogicalResult(Op)> fallback,
                                 ConversionPatternRewriter &rw);

template <typename Op>
LogicalResult emitStridedIndirect(Op op, typename Op::Adaptor adaptor,
                                  const AccessInfo &access, bool isVolatile,
                                  ConversionPatternRewriter &rw);

} // namespace mlir::triton::memory_access
#endif
