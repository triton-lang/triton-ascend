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

#ifndef TRITON_MEMORY_ACCESS_ASCEND_MEMORY_OP_CONVERSION_H
#define TRITON_MEMORY_ACCESS_ASCEND_MEMORY_OP_CONVERSION_H

#include "TritonMemoryAccess/Analysis/PtrAnalysis.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::triton::memory_access {

/// Lower Ascend indirect, strided, gather/scatter and indexed memory helpers.
void populateAscendMemoryOpPatterns(RewritePatternSet &patterns,
                                    ptr::PtrAnalysis &analysis);

/// Indirect indexes the aligned GM pointer. Include the view offset once
/// in each lane. Stride already reads the offset from its descriptor.
Value addIndirectBaseOffset(Value base, Value offset, Location loc,
                            ConversionPatternRewriter &rw);

/// Shared call ABIs for explicit Ascend operations and static-stride accesses.
/// A load supplies its padding value, a store supplies the value to write.
Operation *createStrideCall(Operation *op, Value base, Value offset, Value data,
                            ValueRange strides, ValueRange numels,
                            ConversionPatternRewriter &rw);
void emitIndirectCall(Operation *op, Value base, Value offsets, Value mask,
                      Value data, bool isVolatile,
                      ConversionPatternRewriter &rw);

/// Emit the template selected for an ordinary Triton load or store.
template <typename Op>
LogicalResult emitIndirectTemplate(Op op, typename Op::Adaptor adaptor,
                                   const ptr::PtrInfo &info, bool isVolatile,
                                   ConversionPatternRewriter &rewriter);

} // namespace mlir::triton::memory_access
#endif
