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

#ifndef TRITON_MEMORY_ACCESS_CONVERSION_MEMORY_OP_CONVERSION_H
#define TRITON_MEMORY_ACCESS_CONVERSION_MEMORY_OP_CONVERSION_H

#include "TritonMemoryAccess/Analysis/MaskAnalysis.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::memory_access {

struct MemoryBoundary {
  SmallVector<OpFoldResult> gmStarts;
  SmallVector<OpFoldResult> tileStarts;
  SmallVector<OpFoldResult> sizes;
};

/// Preserve the canonical byte-backed scalar bool-pointer materialization.
Value unwrapCanonicalI8ScalarPointerMaterialization(Value originalPointer,
                                                    Value convertedPointer);

/// Emit a load after its caller has materialized the pointer and normalized
/// optional mask and boundary facts.
LogicalResult emitLoadFromView(triton::LoadOp op,
                               triton::LoadOp::Adaptor adaptor, Value pointer,
                               const MaskState *rectangle,
                               const MemoryBoundary *boundary,
                               bool tryDeinterleave,
                               ConversionPatternRewriter &rewriter);

} // namespace mlir::triton::memory_access
#endif
