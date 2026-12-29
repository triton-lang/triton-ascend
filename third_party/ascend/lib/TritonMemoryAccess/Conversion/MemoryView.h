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

#include "TritonMemoryAccess/Analysis/MaskAnalysis.h"
#include "TritonMemoryAccess/Analysis/PtrAnalysis.h"
#include "TritonMemoryAccess/Conversion/MemoryOpConversion.h"

namespace mlir::triton::memory_access {

/// Query a live pointer. An unsupported layout still has a precise address.
FailureOr<ptr::PtrInfo> analyzePointer(Value pointer,
                                       ptr::PtrAnalysis &analysis);

/// Recover only an exact one-to-one entry materialization.
Value getEntryMemRef(Value pointer);

struct LaneAddress {
  Value base;
  Value index;
};

/// Adapt the logical i1 value to byte storage, or undo that adaptation.
Value castMemoryElement(Value value, Type target, Location loc,
                        OpBuilder &builder);
Value extractLane(Value value, ValueRange indices, Location loc,
                  ConversionPatternRewriter &rewriter);
FailureOr<Value> nativeAddress(LaneAddress addr, Location loc,
                               ConversionPatternRewriter &rewriter);

Value remapField(OpFoldResult field, Location loc,
                 ConversionPatternRewriter &rewriter);

Value indexValue(Value value, Location loc, OpBuilder &builder);

/// All access paths must use the allocation returned by a distributed
/// custom operation. Its input supplies the layout only.
FailureOr<Value> resolveMemoryPointerBase(const ptr::PtrInfo &info,
                                          ConversionPatternRewriter &rewriter);

/// Indirect and atomic templates take a linear base plus per-lane offsets.
FailureOr<Value> resolveTemplateBase(const ptr::PtrInfo &info, Location loc,
                                     ConversionPatternRewriter &rewriter);

FailureOr<LaneAddress> getLaneAddress(const ptr::PtrInfo &info,
                                      ValueRange indices, Location loc,
                                      ConversionPatternRewriter &rewriter);

Value accessView(LaneAddress addr, ArrayRef<OpFoldResult> sizes,
                 ArrayRef<int64_t> strides, Location loc,
                 ConversionPatternRewriter &rewriter);

// Drop only the unit dimensions outside the logical transfer shape.
Value makeTransferSubview(Value buffer, ArrayRef<int64_t> shape,
                          ArrayRef<OpFoldResult> offsets,
                          ArrayRef<OpFoldResult> sizes, Location loc,
                          ConversionPatternRewriter &rewriter);

OpFoldResult remapBound(OpFoldResult bound,
                        ConversionPatternRewriter &rewriter);

/// Remap bounds proven on the source IR without restarting mask analysis.
LogicalResult getAccessRectangle(const MaskState *rectangle,
                                 ConversionPatternRewriter &rewriter,
                                 MaskState &result);

/// Offset relative to the allocation, as required by memref.reinterpret_cast.
OpFoldResult getMemoryViewOffset(Value view, Location loc, OpBuilder &builder);

FailureOr<Value> materializeMemoryPointer(Value pointer, Value converted,
                                          ptr::PtrAnalysis &analysis,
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
    Value pointer, Value converted, ArrayRef<int32_t> checks, bool isAscend950,
    ptr::PtrAnalysis &analysis, ConversionPatternRewriter &rewriter);

FailureOr<MemoryBoundary>
getMemoryBoundary(Value pointer, ArrayRef<int32_t> checks,
                  ArrayRef<ClampedPointerAxis> clampedAxes,
                  const ptr::PtrInfo &info,
                  ConversionPatternRewriter &rewriter);

} // namespace mlir::triton::memory_access
#endif
