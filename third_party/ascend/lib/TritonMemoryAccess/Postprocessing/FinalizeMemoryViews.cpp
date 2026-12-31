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

#include "TritonMemoryAccess/Postprocessing/MemoryPostprocess.h"
#include "TritonMemoryAccess/Utils/OpFoldResultUtils.h"
#include "TritonMemoryAccess/Utils/PointerAddress.h"
#include "Utils/Utils.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace mlir::triton::memory_access {

// Recomputes the result layouts of subviews whose source descriptor has been
// rebased. A memref.subview result layout is derived from both its mixed
// offsets/strides and its source layout. For example, changing the source from
// `memref<32xf32, strided<[1], offset: ?>>` to the equivalent rebased
// `memref<32xf32, strided<[1]>>` changes a zero-offset subview result from a
// dynamic offset to offset zero. Merely changing the source SSA value leaves
// the old result type behind and makes SubViewOp verification fail.
//
// Subviews may be chained, so every updated result becomes a new worklist
// source. Rank-reduced subviews retain their existing result shape while their
// layout is inferred again from the rebased source.
static LogicalResult propagateRebasedSubviewTypes(Value rebasedSource,
                                                  IRRewriter &rewriter) {
  SmallVector<Value> sources{rebasedSource};
  llvm::SmallPtrSet<Operation *, 8> visited;

  while (!sources.empty()) {
    Value source = sources.pop_back_val();
    for (Operation *user : source.getUsers()) {
      auto subview = dyn_cast<memref::SubViewOp>(user);
      if (!subview || !visited.insert(user).second)
        continue;

      auto sourceType = dyn_cast<MemRefType>(subview.getSource().getType());
      auto oldResultType = dyn_cast<MemRefType>(subview.getResult().getType());
      if (!sourceType || !oldResultType)
        return failure();

      Type inferredType;
      if (sourceType.getRank() == oldResultType.getRank()) {
        inferredType = memref::SubViewOp::inferResultType(
            sourceType, subview.getMixedOffsets(), subview.getMixedSizes(),
            subview.getMixedStrides());
      } else {
        inferredType = memref::SubViewOp::inferRankReducedResultType(
            oldResultType.getShape(), sourceType, subview.getMixedOffsets(),
            subview.getMixedSizes(), subview.getMixedStrides());
      }

      auto inferredMemRefType = dyn_cast<MemRefType>(inferredType);
      if (!inferredMemRefType)
        return failure();
      if (inferredMemRefType != oldResultType) {
        rewriter.modifyOpInPlace(
            subview, [&] { subview.getResult().setType(inferredMemRefType); });
      }
      sources.push_back(subview.getResult());
    }
  }
  return success();
}

// Returns true when rebasing a descriptor would change a type owned by a
// different operation. A subview chain ending in direct memref loads/stores is
// local to this rewrite. Calls, returns, SCF/CFG boundaries, and every other
// user retain their existing descriptor layout and therefore stop rebasing.
static bool reachesLayoutSensitiveBoundary(Value root) {
  SmallVector<Value> worklist{root};
  llvm::DenseSet<Value> visited;
  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    if (!visited.insert(value).second)
      continue;
    for (Operation *user : value.getUsers()) {
      if (auto subview = dyn_cast<memref::SubViewOp>(user)) {
        if (subview.getSource() == value) {
          worklist.push_back(subview.getResult());
          continue;
        }
      }
      if (auto load = dyn_cast<memref::LoadOp>(user)) {
        if (load.getMemRef() == value)
          continue;
      }
      if (auto store = dyn_cast<memref::StoreOp>(user)) {
        if (store.getMemRef() == value)
          continue;
      }
      return true;
    }
  }
  return false;
}

// Rebase pointer-cast views and propagate layout changes through subviews.
// ScalarPointerCarrier must survive until this step, unlike the descriptor
// handoff retired at the memory-conversion boundary.
LogicalResult finalizeMemoryViews(ModuleOp moduleOp) {
  // Calculate size of PointerCastOp precisely
  SmallVector<hivm::PointerCastOp> castOps;

  moduleOp.walk([&](hivm::PointerCastOp op) { castOps.push_back(op); });

  for (auto op : castOps) {
    SmallVector<memref::ReinterpretCastOp> reinterpretCastOps;
    for (Operation *user : op->getUsers()) {
      if (auto reinterpretCast = dyn_cast<memref::ReinterpretCastOp>(user))
        reinterpretCastOps.push_back(reinterpretCast);
    }
    if (reinterpretCastOps.empty())
      continue;

    bool isScalarPointerCarrier = op->hasAttr(kScalarPointerCarrierAttr);
    IRRewriter rewriter(moduleOp.getContext());
    rewriter.setInsertionPointAfter(op);
    Value addr = op.getAddrs()[0];
    auto castType = cast<MemRefType>(op.getResult().getType());
    auto elementType = castType.getElementType();

    for (memref::ReinterpretCastOp reinterpretCastOp : reinterpretCastOps) {
      auto sizes = reinterpretCastOp.getStaticSizes();
      auto staticStrides = reinterpretCastOp.getStaticStrides();
      auto strides = reinterpretCastOp.getStrides();
      if (reinterpretCastOp.getStaticOffsets().size() != 1) {
        reinterpretCastOp->emitError(
            "IntToPtrOp must converted to PointerCastOp of "
            "memref<?xdtype> type");
        return failure();
      }
      rewriter.setInsertionPoint(reinterpretCastOp);
      Location loc = reinterpretCastOp.getLoc();
      OpFoldResult zero = rewriter.getIndexAttr(0);
      OpFoldResult one = rewriter.getIndexAttr(1);
      OpFoldResult minimumReach = zero, maximumReach = zero;
      bool keepLayout =
          isScalarPointerCarrier &&
          reachesLayoutSensitiveBoundary(reinterpretCastOp.getResult());
      Value dynamicSize;
      if (isScalarPointerCarrier) {
        // A view reaches sum(min(0, (size - 1) * stride)) through
        // sum(max(0, (size - 1) * stride)), inclusive. Summing each axis
        // preserves multidimensional, zero and negative stride layouts.
        // Custom memory operations can keep source dimensions dynamic.
        for (auto [size, stride] :
             llvm::zip_equal(reinterpretCastOp.getConstifiedMixedSizes(),
                             reinterpretCastOp.getMixedStrides())) {
          OpFoldResult lastIndex = subOpFoldResult(size, one, loc, rewriter);
          OpFoldResult extent = mulOpFoldResult(
              lastIndex, stride, loc, rewriter, rewriter.getIndexType());
          if (!keepLayout)
            minimumReach = addOpFoldResult(
                minimumReach, minOpFoldResult(zero, extent, loc, rewriter), loc,
                rewriter);
          maximumReach = addOpFoldResult(
              maximumReach, maxOpFoldResult(zero, extent, loc, rewriter), loc,
              rewriter);
        }
        if (!keepLayout) {
          OpFoldResult span = addOpFoldResult(
              subOpFoldResult(maximumReach, minimumReach, loc, rewriter), one,
              loc, rewriter);
          dynamicSize = getValueOrCreateConstantIndexOp(rewriter, loc, span);
        }
      } else {
        int64_t castOpSize = 0;
        SmallVector<int64_t> dynamicSizes;
        for (const auto &[size, stride] :
             llvm::zip_equal(sizes, staticStrides)) {
          assert(!ShapedType::isDynamic(size));
          if (ShapedType::isDynamic(stride))
            dynamicSizes.push_back(size);
          else
            castOpSize = size * stride;
        }
        dynamicSize = rewriter.create<arith::ConstantIndexOp>(loc, castOpSize);
        for (const auto &[size, stride] :
             llvm::zip_equal(dynamicSizes, strides)) {
          Value axisSize = rewriter.create<arith::ConstantIndexOp>(loc, size);
          axisSize = rewriter.create<arith::MulIOp>(loc, stride, axisSize);
          dynamicSize =
              rewriter.create<arith::AddIOp>(loc, dynamicSize, axisSize);
        }
      }
      auto staticOffset = reinterpretCastOp.getStaticOffsets()[0];
      auto materializeOffset = [&](Type targetType) -> Value {
        if (ShapedType::isDynamic(staticOffset)) {
          Value offset = reinterpretCastOp.getOffsets()[0];
          if (offset.getType() != targetType)
            offset = rewriter.create<arith::IndexCastOp>(op.getLoc(),
                                                         targetType, offset);
          return offset;
        }
        if (targetType.isIndex())
          return rewriter.create<arith::ConstantIndexOp>(op.getLoc(),
                                                         staticOffset);
        return rewriter.create<arith::ConstantOp>(
            op.getLoc(), rewriter.getIntegerAttr(targetType, staticOffset));
      };

      auto memrefType = MemRefType::get({ShapedType::kDynamic}, elementType,
                                        MemRefLayoutAttrInterface{},
                                        castType.getMemorySpace());
      auto createPointerCast = [&](Value address, Value capacity) {
        auto cast = rewriter.create<hivm::PointerCastOp>(
            op.getLoc(), memrefType, address, capacity);
        auto mark =
            rewriter.create<annotation::MarkOp>(op.getLoc(), cast.getResult());
        mark->setAttr(hivm::AddressSpaceAttr::getMnemonic(),
                      {hivm::AddressSpaceAttr::get(rewriter.getContext(),
                                                   hivm::AddressSpace::GM)});
        return cast;
      };

      if (!isScalarPointerCarrier) {
        // Preserve main-dev behavior for ordinary PointerCast operations. The
        // provenance-gated branches below exist specifically for scalar
        // pointer carriers introduced by this conversion pipeline.
        Value offsetValue = materializeOffset(addr.getType());
        Value elementTypeSize;
        if (auto intType = dyn_cast<IntegerType>(elementType)) {
          elementTypeSize = rewriter.create<arith::ConstantOp>(
              op.getLoc(),
              rewriter.getIntegerAttr(addr.getType(), intType.getWidth() / 8));
        } else if (auto floatType = dyn_cast<FloatType>(elementType)) {
          elementTypeSize = rewriter.create<arith::ConstantOp>(
              op.getLoc(), rewriter.getIntegerAttr(addr.getType(),
                                                   floatType.getWidth() / 8));
        } else {
          llvm_unreachable("Cannot get memory size");
        }
        offsetValue = rewriter.create<arith::MulIOp>(op.getLoc(), offsetValue,
                                                     elementTypeSize);
        Value realAddr =
            rewriter.create<arith::AddIOp>(op.getLoc(), addr, offsetValue);
        auto newCastOp = createPointerCast(realAddr, dynamicSize);

        auto oldResultType =
            cast<MemRefType>(reinterpretCastOp.getResult().getType());
        MemRefType newResultType = oldResultType;
        if (auto stridedLayout =
                dyn_cast<StridedLayoutAttr>(oldResultType.getLayout())) {
          if (!ShapedType::isDynamic(stridedLayout.getOffset())) {
            auto newLayout =
                StridedLayoutAttr::get(rewriter.getContext(), /*offset=*/0,
                                       stridedLayout.getStrides());
            newResultType = MemRefType::get(
                oldResultType.getShape(), oldResultType.getElementType(),
                newLayout, oldResultType.getMemorySpace());
          }
        }
        rewriter.replaceOpWithNewOp<memref::ReinterpretCastOp>(
            reinterpretCastOp, newResultType, newCastOp, ValueRange({}),
            reinterpretCastOp.getSizes(), reinterpretCastOp.getStrides(),
            SmallVector<int64_t>({0}), reinterpretCastOp.getStaticSizes(),
            reinterpretCastOp.getStaticStrides());
        continue;
      }

      if (keepLayout) {
        // Keep the original offset and result type at externally typed
        // boundaries. The replacement PointerCast still starts at the old
        // address, so its capacity must include the leading view displacement.
        OpFoldResult end = addOpFoldResult(
            reinterpretCastOp.getConstifiedMixedOffset(), maximumReach, loc,
            rewriter, rewriter.getIndexType());
        end = addOpFoldResult(end, one, loc, rewriter);
        Value pointerCapacity = getValueOrCreateConstantIndexOp(
            rewriter, loc, maxOpFoldResult(zero, end, loc, rewriter));
        auto newCastOp = createPointerCast(addr, pointerCapacity);
        rewriter.modifyOpInPlace(reinterpretCastOp, [&] {
          reinterpretCastOp.getSourceMutable().assign(newCastOp.getResult());
        });
        continue;
      }

      OpFoldResult firstElement =
          addOpFoldResult(reinterpretCastOp.getConstifiedMixedOffset(),
                          minimumReach, loc, rewriter, rewriter.getIndexType());
      Value offsetValue =
          getValueOrCreateConstantIndexOp(rewriter, loc, firstElement);
      if (offsetValue.getType() != addr.getType())
        offsetValue = rewriter.create<arith::IndexCastOp>(loc, addr.getType(),
                                                          offsetValue);
      OpFoldResult rebasedOffset =
          subOpFoldResult(zero, minimumReach, loc, rewriter);
      Value elementTypeSize;
      if (auto intType = dyn_cast<IntegerType>(elementType)) {
        elementTypeSize = rewriter.create<arith::ConstantOp>(
            op.getLoc(),
            rewriter.getIntegerAttr(addr.getType(), intType.getWidth() / 8));
      } else if (auto floatType = dyn_cast<FloatType>(elementType)) {
        elementTypeSize = rewriter.create<arith::ConstantOp>(
            op.getLoc(),
            rewriter.getIntegerAttr(addr.getType(), floatType.getWidth() / 8));
      } else {
        llvm_unreachable("Cannot get memory size");
      }
      offsetValue = rewriter.create<arith::MulIOp>(op.getLoc(), offsetValue,
                                                   elementTypeSize);
      Value realAddr =
          rewriter.create<arith::AddIOp>(op.getLoc(), addr, offsetValue);
      auto newCastOp = createPointerCast(realAddr, dynamicSize);
      // The new allocation starts at the lowest addressed element. A
      // reverse view retains a positive origin within that allocation.
      auto oldResultType =
          cast<MemRefType>(reinterpretCastOp.getResult().getType());
      SmallVector<int64_t> rebasedStrides(
          oldResultType.getStridesAndOffset().first);
      auto rebasedResultType = MemRefType::get(
          oldResultType.getShape(), oldResultType.getElementType(),
          StridedLayoutAttr::get(
              oldResultType.getContext(),
              getConstantIntValue(rebasedOffset).value_or(ShapedType::kDynamic),
              rebasedStrides),
          oldResultType.getMemorySpace());

      // Keep the old result and replacement types equal while RAUW updates all
      // users to the rebased descriptor type.
      rewriter.modifyOpInPlace(reinterpretCastOp, [&] {
        reinterpretCastOp.getResult().setType(rebasedResultType);
      });
      auto rebasedReinterpretCast =
          rewriter.replaceOpWithNewOp<memref::ReinterpretCastOp>(
              reinterpretCastOp, rebasedResultType, newCastOp, rebasedOffset,
              reinterpretCastOp.getMixedSizes(),
              reinterpretCastOp.getMixedStrides());
      if (failed(propagateRebasedSubviewTypes(
              rebasedReinterpretCast.getResult(), rewriter))) {
        rebasedReinterpretCast.emitError(
            "failed to propagate rebased layout through subview users");
        return failure();
      }
    }
    if (op->use_empty())
      rewriter.eraseOp(op);
  }

  // ScalarPointerCarrier is a pass-local provenance marker. Keep it through
  // PointerCast post-processing so only known scalar-address carriers use the
  // new layout path. A carrier that is consumed directly (without an
  // intermediate reinterpret_cast) is not rebuilt by the loop above, so give
  // that remaining GM pointer the same address-space annotation before the
  // provenance marker is removed.
  moduleOp.walk([](hivm::PointerCastOp pointerCast) {
    if (!pointerCast->hasAttr(kScalarPointerCarrierAttr))
      return;
    OpBuilder builder(pointerCast);
    builder.setInsertionPointAfter(pointerCast);
    auto mark = builder.create<annotation::MarkOp>(pointerCast.getLoc(),
                                                   pointerCast.getResult());
    mark->setAttr(hivm::AddressSpaceAttr::getMnemonic(),
                  {hivm::AddressSpaceAttr::get(pointerCast.getContext(),
                                               hivm::AddressSpace::GM)});
    pointerCast->removeAttr(kScalarPointerCarrierAttr);
  });
  return success();
}

} // namespace mlir::triton::memory_access
