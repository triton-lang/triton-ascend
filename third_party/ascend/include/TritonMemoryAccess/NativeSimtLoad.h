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

#ifndef TRITON_MEMORY_ACCESS_NATIVE_SIMT_LOAD_H
#define TRITON_MEMORY_ACCESS_NATIVE_SIMT_LOAD_H

#include "AscendModel/Transforms/SimtSelection.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::memory_access {

// Keep a tensor load in TTIR only when the SIMT region owns the address
// calculation. A pointer tensor captured from the outer SIMD program cannot
// be passed to the outlined function as a raw base pointer.
inline bool isNativeSimtLoad(Operation *op) {
  auto load = dyn_cast<LoadOp>(op);
  if (!load || !isa<RankedTensorType>(load.getPtr().getType()))
    return false;

  // The nearest vector annotation wins, including an explicit SIMD override.
  Operation *scope = op->getParentOp();
  while (scope) {
    if (auto mode = mlir::ascend::simt_selection::getVectorMode(scope)) {
      if (mode.getValue() != "simt")
        return false;
      break;
    }
    scope = scope->getParentOp();
  }
  if (!scope)
    return false;

  Value ptr = load.getPtr();
  while (Operation *def = ptr.getDefiningOp()) {
    if (!scope->isProperAncestor(def) ||
        !isa<AddPtrOp, SplatOp, BroadcastOp, ExpandDimsOp>(def))
      return false;
    ptr = def->getOperand(0);
  }
  // Only the kernel signature is converted from a base pointer to a memref.
  return isa<PointerType>(ptr.getType()) &&
         isa<FuncOp>(ptr.getParentBlock()->getParentOp());
}

} // namespace mlir::triton::memory_access

#endif // TRITON_MEMORY_ACCESS_NATIVE_SIMT_LOAD_H
