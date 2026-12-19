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

#ifndef TRITON_MEMORY_ACCESS_POINTER_ADDRESS_H
#define TRITON_MEMORY_ACCESS_POINTER_ADDRESS_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseMap.h"

namespace mlir::hivm {
class PointerCastOp;
}

namespace mlir::triton {
inline constexpr llvm::StringLiteral kScalarPointerCarrierAttr =
    "ScalarPointerCarrier";
hivm::PointerCastOp createScalarPointerCast(OpBuilder &builder, Location loc,
                                            MemRefType resultType,
                                            Value address);

/// Reconstruct source-TTIR byte addresses before dialect conversion. The
/// conversion consumes the recorded numerical SSA via getRemappedValue.
class PointerAddressBuilder {
public:
  explicit PointerAddressBuilder(OpBuilder &builder) : builder(builder) {}
  FailureOr<Value> get(Value pointer);

private:
  Type addressType(Value value) const;
  Value splatLike(Value value, Type type, Location loc);
  FailureOr<Value> addOffset(Value base, Value offset, Type pointee,
                             Type resultType, Location loc);
  FailureOr<Value> mapLanes(OpResult result);
  FailureOr<Value> build(Value pointer, Type pointee);
  OpBuilder &builder;
  llvm::DenseMap<Value, Value> addresses;
};

FailureOr<Value> materializePointerAddress(Value memref, Location loc,
                                           ConversionPatternRewriter &rewriter);
} // namespace mlir::triton
#endif
