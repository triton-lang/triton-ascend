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

#ifndef TRITON_MEMORY_ACCESS_POINTER_BOUNDARY_H
#define TRITON_MEMORY_ACCESS_POINTER_BOUNDARY_H

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::memory_access {
inline bool containsTritonPointer(Type type) {
  if (isa<triton::PointerType>(type))
    return true;
  auto shapedType = dyn_cast<ShapedType>(type);
  return shapedType && isa<triton::PointerType>(shapedType.getElementType());
}

template <typename RangeT> bool hasPointerFreeTypes(RangeT types) {
  return llvm::none_of(types, containsTritonPointer);
}

template <typename RangeT> bool hasPointerFreeValues(RangeT values) {
  return llvm::none_of(values, [](auto value) {
    return containsTritonPointer(value.getType());
  });
}

// Checks every structural edge of a marker loop. Looking only at the loop
// operation's operands/results misses region arguments and terminator operands,
// which can otherwise leave a half-converted pointer boundary.
inline bool hasPointerFreeControlFlowBoundary(LoopLikeOpInterface loopOp) {
  Operation *loop = loopOp.getOperation();
  if (auto forOp = dyn_cast<scf::ForOp>(loop)) {
    return hasPointerFreeValues(forOp.getInitArgs()) &&
           hasPointerFreeValues(forOp.getRegionIterArgs()) &&
           hasPointerFreeValues(forOp.getYieldedValues()) &&
           hasPointerFreeTypes(forOp.getResultTypes());
  }
  if (auto whileOp = dyn_cast<scf::WhileOp>(loop)) {
    return hasPointerFreeValues(whileOp.getInits()) &&
           hasPointerFreeValues(whileOp.getBeforeArguments()) &&
           hasPointerFreeValues(whileOp.getConditionOp().getArgs()) &&
           hasPointerFreeValues(whileOp.getAfterArguments()) &&
           hasPointerFreeTypes(whileOp.getYieldOp().getOperandTypes()) &&
           hasPointerFreeTypes(whileOp.getResultTypes());
  }
  return false;
}

} // namespace mlir::triton::memory_access
#endif
