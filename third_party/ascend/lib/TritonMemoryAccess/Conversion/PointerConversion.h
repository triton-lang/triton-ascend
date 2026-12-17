/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Copyright (c) Microsoft Corporation.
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

#ifndef TRITON_MEMORY_ACCESS_POINTER_CONVERSION_H
#define TRITON_MEMORY_ACCESS_POINTER_CONVERSION_H

#include "AccessFacts.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::triton::memory_access {

// These predicates select only scalar !tt.ptr<T> transports. A
// tensor<...x!tt.ptr<T>> follows the separate tensor-pointer lowering.
bool hasScalarPointerResult(scf::IfOp op);
bool isScalarPointerSelect(arith::SelectOp op);

// Marks an scf.if temporarily rebuilt by IfConverter. Its scalar-pointer
// results are represented as complete i64 addresses, so only its own yields
// require the matching pointer-to-address conversion.
inline constexpr llvm::StringLiteral kScalarPointerCarrierBoundaryAttr =
    "ScalarPointerCarrierBoundary";

void populatePointerBoundaryPatterns(RewritePatternSet &patterns,
                                     const TypeConverter &converter,
                                     const AccessFacts &facts);
void populatePointerConversionPatterns(RewritePatternSet &patterns,
                                       const TypeConverter &converter,
                                       const MemoryPointerInfos &pointerInfos);

} // namespace mlir::triton::memory_access
#endif
