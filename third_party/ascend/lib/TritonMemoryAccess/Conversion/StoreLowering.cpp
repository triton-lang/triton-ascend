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

#include "AccessLoops.h"
#include "AccessLowering.h"
#include "MemoryView.h"
#include "Utils/DebugUtils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

#include "Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"

#define DEBUG_TYPE "triton-memory-store"

namespace mlir::triton::memory_access {

static void setStoreCache(StoreOp op, Operation *transfer) {
  auto cache = op.getCache();
  if (cache == CacheModifier::WB || cache == CacheModifier::CG ||
      cache == CacheModifier::CS || cache == CacheModifier::WT)
    transfer->setAttr(
        "cache_modifier",
        StringAttr::get(op.getContext(), stringifyCacheModifier(cache)));
}

void copyToView(StoreOp op, Value buffer, Value destination,
                ConversionPatternRewriter &rw) {
  auto copy = rw.create<memref::CopyOp>(op.getLoc(), buffer, destination);
  setStoreCache(op, copy);
}

void storeToView(StoreOp op, Value value, Value destination,
                 ConversionPatternRewriter &rw) {
  auto store = rw.create<bufferization::MaterializeInDestinationOp>(
      op.getLoc(), value, destination);
  store.setWritable(true);
  setStoreCache(op, store);
}

// A lane can share its GM cache line with other programs. Write only its
// bytes via DMA from the aligned, reusable single-element UB buffer.
LogicalResult emitStoreLane(StoreOp op, Value value, LaneAddress addr,
                            Value buffer, ConversionPatternRewriter &rw) {
  Location loc = op.getLoc();
  Type physical = cast<MemRefType>(addr.base.getType()).getElementType();
  value = castMemoryElement(value, physical, loc, rw);
  if (!value)
    return failure();
  Value view = accessView(addr, {rw.getIndexAttr(1)}, {1}, loc, rw);
  Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
  rw.create<memref::StoreOp>(loc, value, buffer, ValueRange{zero});
  copyToView(op, buffer, view, rw);
  return success();
}

// getMemoryBoundary clips each checked axis to the tile. A unit axis thus
// contains either no element or its complete element at offset zero. Guard the
// store itself so the backend sees static storage, rather than deriving a
// buffer capacity from a dynamic 0/1 slice on Ascend950.
static LogicalResult
storeWithUnitBoundaryGuard(triton::StoreOp op, Value value, Value pointer,
                           ArrayRef<OpFoldResult> offsets,
                           ArrayRef<OpFoldResult> sizes,
                           ConversionPatternRewriter &rewriter) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || !type.hasStaticShape())
    return failure();

  SmallVector<OpFoldResult> guardedSizes;
  for (auto [dim, extent] : llvm::enumerate(type.getShape())) {
    if (isConstantIntValue(offsets[dim], 0) &&
        isConstantIntValue(sizes[dim], extent))
      continue;
    if (extent != 1)
      return failure();
    guardedSizes.push_back(sizes[dim]);
  }
  if (guardedSizes.empty())
    return failure();

  Location loc = op.getLoc();
  Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  Value active;
  for (OpFoldResult size : guardedSizes) {
    Value length = getValueOrCreateConstantIndexOp(rewriter, loc, size);
    Value full = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                length, one);
    if (active)
      full = rewriter.create<arith::AndIOp>(loc, active, full);
    active = full;
  }
  auto guard = rewriter.create<scf::IfOp>(loc, active);
  {
    OpBuilder::InsertionGuard insertionGuard(rewriter);
    rewriter.setInsertionPointToStart(guard.thenBlock());
    storeToView(op, value, pointer, rewriter);
  }
  rewriter.eraseOp(op);
  return success();
}

LogicalResult emitBlockStore(triton::StoreOp op,
                             triton::StoreOp::Adaptor adaptor,
                             ptr::PtrAnalysis &analysis,
                             const AccessInfo &access, AccessTarget target,
                             ConversionPatternRewriter &rewriter) {

  auto mask = op.getMask();
  auto loc = op.getLoc();
  // An empty interval can start at the dimension's exclusive end,
  // which is not a valid static slice offset even for a zero-size view.
  if (auto *bounds = access.bounds();
      bounds && llvm::any_of(bounds->dims, [](OpFoldResult size) {
        return isConstantIntValue(size, 0);
      })) {
    rewriter.eraseOp(op);
    return success();
  }
  insertDebugNopForMask(mask, rewriter);
  auto ptr = adaptor.getPtr();
  auto val = adaptor.getValue();

  auto boundaryCheck = op.getBoundaryCheck();
  auto resolved = materializeBoundaryCheckedMemoryPointer(
      op.getPtr(), ptr, boundaryCheck, target.isAscend950, analysis, rewriter);
  if (failed(resolved))
    return rewriter.notifyMatchFailure(
        op, "unable to materialize the store pointer as a memref");
  ptr = resolved->view;
  if (!boundaryCheck.empty()) {
    auto boundary =
        getMemoryBoundary(op.getPtr(), boundaryCheck, resolved->clampedAxes,
                          access.info, rewriter);
    if (failed(boundary))
      return rewriter.notifyMatchFailure(op, "missing block boundary facts");
    if (target.isAscend950 &&
        succeeded(storeWithUnitBoundaryGuard(op, val, ptr, boundary->tileStarts,
                                             boundary->sizes, rewriter)))
      return success();
    val = ConverterUtils::makeExtractSliceOp(val, boundary->tileStarts,
                                             boundary->sizes, loc, rewriter);
    ptr = ConverterUtils::makeSubViewOp(ptr, boundary->gmStarts,
                                        boundary->sizes, loc, rewriter);
  } else if (mask) {
    MaskState bounds;
    if (failed(getAccessRectangle(access.bounds(), rewriter, bounds)))
      return failure();
    LLVM_DEBUG({ llvm::dbgs() << *getModuleOpFromOperation(op) << "\n"; });
    val = bounds.getExtractSlice(val, loc, rewriter);
    ptr = bounds.getSubview(ptr, loc, rewriter);
  }
  storeToView(op, val, ptr, rewriter);
  rewriter.eraseOp(op);
  return success();
}

// On buffer-based targets a short row may start between UB transfer
// units. Keep the two-dimensional store when its rows are disjoint so
// the backend sees the full layout instead of separate unaligned rows.
LogicalResult emitPitchedStore(StoreOp op, StoreOp::Adaptor adaptor,
                               ptr::PtrAnalysis &analysis,
                               const AccessInfo &access, AccessTarget target,
                               ConversionPatternRewriter &rw) {
  Location loc = op.getLoc();
  int64_t width = access.tile.getDimSize(1);
  Value stride = getValueOrCreateConstantIndexOp(
      rw, loc, remapBound(access.info.offsets.axes[0].stride, rw));
  Value limit = rw.create<arith::ConstantIndexOp>(loc, width);
  Value disjoint =
      rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, stride, limit);
  auto choice = rw.create<scf::IfOp>(loc, disjoint, true);
  OpBuilder::InsertionGuard guard(rw);
  rw.setInsertionPointToStart(choice.elseBlock());
  if (failed(emitSlices(op, adaptor, access, {1}, width, 1, SliceKind::Vector,
                        /*parallelRows=*/false, rw)))
    return failure();
  rw.setInsertionPointToStart(choice.thenBlock());
  return emitBlockStore(op, adaptor, analysis, access, target, rw);
}

} // namespace mlir::triton::memory_access
