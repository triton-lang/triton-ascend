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

#ifndef TRITON_MEMORY_ACCESS_INDIRECT_ACCESS_H
#define TRITON_MEMORY_ACCESS_INDIRECT_ACCESS_H

#include "TritonMemoryAccess/Analysis/PtrAnalysisInfo.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include <optional>

namespace mlir::triton::memory_access {

/// Declare a private template at the caller's insertion point and replace
/// the source operation with its call. Only loads have a volatile attribute.
void emitIndirectCall(Operation *op, StringRef symbol, ValueRange arguments,
                      std::optional<bool> isVolatile,
                      ConversionPatternRewriter &rewriter);

template <typename Op>
LogicalResult emitIndirectTemplate(Op op, typename Op::Adaptor adaptor,
                                   const ptr::PtrInfo &info, bool isVolatile,
                                   ConversionPatternRewriter &rewriter);

} // namespace mlir::triton::memory_access
#endif
