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

#ifndef TRITON_MEMORY_ACCESS_MEMORY_VIEW_H
#define TRITON_MEMORY_ACCESS_MEMORY_VIEW_H

#include "AccessFacts.h"
#include "TritonMemoryAccess/Conversion/MemoryOpConversion.h"

namespace mlir::triton::memory_access {

/// Remap bounds proven on the source IR without restarting mask analysis.
LogicalResult getAccessRectangle(const MaskState *rectangle,
                                 ConversionPatternRewriter &rewriter,
                                 MaskState &result);

FailureOr<Value> materializeMemoryPointer(Value pointer, Value converted,
                                          const MemoryPointerInfos &infos,
                                          ConversionPatternRewriter &rewriter);
// Checked coordinates can be clamped in the GM view while padding remains
// relative to the original tile. Keep that choice local to this access.
struct ClampedPointerAxis {
  int32_t axis;
  // max(source i32 coordinate, 0), kept constant or signed-cast to index.
  OpFoldResult coordinate;
};
struct BoundaryCheckedPointer {
  Value view;
  SmallVector<ClampedPointerAxis> clampedAxes;
};
FailureOr<BoundaryCheckedPointer> materializeBoundaryCheckedMemoryPointer(
    Value pointer, Value converted, ArrayRef<int32_t> checks,
    const MemoryPointerInfos &infos, ConversionPatternRewriter &rewriter);

FailureOr<MemoryBoundary>
getMemoryBoundary(Value pointer, ArrayRef<int32_t> checks,
                  ArrayRef<ClampedPointerAxis> clampedAxes,
                  const MemoryPointerInfos &infos,
                  ConversionPatternRewriter &rewriter);

} // namespace mlir::triton::memory_access
#endif
