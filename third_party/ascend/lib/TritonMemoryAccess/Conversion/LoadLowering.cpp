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
#include "TritonMemoryAccess/Conversion/MemoryOpConversion.h"
#include "Utils/Utils.h"
#include "ascend/include/Utils/DebugUtils.h"
#include "ascend/include/Utils/InterleaveOptimization.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/STLExtras.h"
#include <cassert>

#include "TritonMemoryAccess/Utils/MemoryAccessTags.h"
#include "TritonMemoryAccess/Utils/OpFoldResultUtils.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
namespace mlir::triton::memory_access {
LogicalResult emitBlockLoad(triton::LoadOp op, triton::LoadOp::Adaptor adaptor,
                            const MemoryPointerInfos &pointerInfos,
                            const MaskState *rectangle, bool tryDeinterleave,
                            ConversionPatternRewriter &rewriter) {
  auto ptr = adaptor.getPtr();
  insertDebugNopForMask(op.getMask(), rewriter);

  bool isScalarLoad = !isa<ShapedType>(op.getResult().getType());
  Value normalizedScalarMemref;
  if (isScalarLoad && op.getResult().getType().isInteger(8))
    normalizedScalarMemref =
        unwrapCanonicalI8ScalarPointerMaterialization(op.getPtr(), ptr);

  SmallVector<ClampedPointerAxis> clampedAxes;
  if (normalizedScalarMemref) {
    ptr = normalizedScalarMemref;
  } else {
    auto resolved = materializeBoundaryCheckedMemoryPointer(
        op.getPtr(), ptr, op.getBoundaryCheck(), pointerInfos, rewriter);
    if (failed(resolved))
      return rewriter.notifyMatchFailure(
          op, "unable to materialize the load pointer as a memref");
    ptr = resolved->view;
    clampedAxes = std::move(resolved->clampedAxes);
  }

  std::optional<MemoryBoundary> boundary;
  if (!isScalarLoad && !op.getBoundaryCheck().empty()) {
    auto resolved = getMemoryBoundary(op.getPtr(), op.getBoundaryCheck(),
                                      clampedAxes, pointerInfos, rewriter);
    if (failed(resolved))
      return rewriter.notifyMatchFailure(op, "missing block boundary facts");
    boundary = std::move(*resolved);
  }

  MaskState mappedMask;
  const MaskState *mask = nullptr;
  if (op.getMask() && !isScalarLoad && op.getBoundaryCheck().empty()) {
    if (failed(getAccessRectangle(rectangle, rewriter, mappedMask)))
      return rewriter.notifyMatchFailure(op,
                                         "expected a rectangular load mask");
    mask = &mappedMask;
  }
  return emitLoadFromView(op, adaptor, ptr, mask,
                          boundary ? &*boundary : nullptr, tryDeinterleave,
                          rewriter);
}

// During dialect conversion the adaptor may expose the converted memref
// directly, while a failed rewrite later leaves a one-input, one-output UCC in
// the diagnostic IR. Accept both representations, but only for the canonical
// i1-to-i8 scalar pointer normalization.
Value unwrapCanonicalI8ScalarPointerMaterialization(Value originalPointer,
                                                    Value convertedPointer) {
  auto bitcastOp = originalPointer.getDefiningOp<triton::BitcastOp>();
  if (!bitcastOp)
    return nullptr;

  auto sourceType = dyn_cast<triton::PointerType>(bitcastOp.getSrc().getType());
  auto resultType = dyn_cast<triton::PointerType>(originalPointer.getType());
  if (!sourceType || !resultType || !sourceType.getPointeeType().isInteger(1) ||
      !resultType.getPointeeType().isInteger(8))
    return nullptr;

  Value memref = convertedPointer;
  if (auto castOp = memref.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (castOp.getInputs().size() != 1 || castOp.getOutputs().size() != 1 ||
        castOp.getOutputs().front() != memref)
      return nullptr;
    memref = castOp.getInputs().front();
  }

  auto memrefType = dyn_cast<MemRefType>(memref.getType());
  if (!memrefType || memrefType.getRank() != 1 ||
      !memrefType.getElementType().isInteger(8) ||
      !memrefType.getLayout().isIdentity() || memrefType.getMemorySpace() ||
      memrefType.getDimSize(0) != ShapedType::kDynamic)
    return nullptr;

  return memref;
}

const std::string MayImplicitTransposeWithLastAxisTAG =
    "MayImplicitTransposeWithLastAxis";

static bool hasDisjointLoopSlices(scf::ForOp innerLoop, scf::ForOp outerLoop,
                                  tensor::InsertSliceOp insertSlice) {
  auto offsets = insertSlice.getMixedOffsets();
  auto sizes = insertSlice.getMixedSizes();
  auto strides = insertSlice.getMixedStrides();
  for (scf::ForOp loop = innerLoop; loop;
       loop = dyn_cast<scf::ForOp>(loop->getParentOp())) {
    if (!isConstantIntValue(loop.getStep(), 1))
      return false;
    bool advancesSlice = llvm::any_of(
        llvm::zip_equal(offsets, sizes, strides), [&](auto dimension) {
          auto [offset, size, stride] = dimension;
          return dyn_cast<Value>(offset) == loop.getInductionVar() &&
                 isConstantIntValue(size, 1) && isConstantIntValue(stride, 1);
        });
    if (!advancesSlice)
      return false;
    if (loop == outerLoop)
      return true;
  }
  return false;
}

static bool samePaddingValue(Value left, Value right) {
  if (!left || !right)
    return false;
  if (left == right)
    return true;
  Attribute leftAttr, rightAttr;
  return matchPattern(left, m_Constant(&leftAttr)) &&
         matchPattern(right, m_Constant(&rightAttr)) && leftAttr == rightAttr;
}

static void propagateWasBoolToInt8Attr(Operation *srcLoadOp, Operation *dstOp,
                                       PatternRewriter &rewriter);
static void
fillTensorWithOtherForMaskScenario(Value other, Value localMem,
                                   ArrayRef<OpFoldResult> maskDim,
                                   ConversionPatternRewriter &rewriter);
static LogicalResult
toTensorAndReplace(triton::LoadOp &op, RankedTensorType &tensorType,
                   Value localMem, bool mayImplicitTransposeWithLastAxis,
                   const Location &loc, ConversionPatternRewriter &rewriter);
static LogicalResult
replaceMaskedLoadWithTensorOther(triton::LoadOp op, Value alloc,
                                 bool mayImplicitTransposeWithLastAxis,
                                 ConversionPatternRewriter &rewriter);

static LogicalResult
toTensorAndReplace(triton::LoadOp &op, RankedTensorType &tensorType,
                   Value localMem, bool mayImplicitTransposeWithLastAxis,
                   const Location &loc, ConversionPatternRewriter &rewriter) {
  Value loadedTensor = rewriter.create<bufferization::ToTensorOp>(
      loc, tensorType, localMem, true, true);
  propagateWasBoolToInt8Attr(op.getOperation(), loadedTensor.getDefiningOp(),
                             rewriter);

  if (mayImplicitTransposeWithLastAxis) {
    auto markOp = rewriter.create<annotation::MarkOp>(loc, loadedTensor);
    markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                    UnitAttr::get(rewriter.getContext()));
  }
  rewriter.replaceOp(op, loadedTensor);
  return success();
}

static void propagateWasBoolToInt8Attr(Operation *srcLoadOp, Operation *dstOp,
                                       PatternRewriter &rewriter) {
  const std::string WasBoolToInt8TAG = "was_bool_to_int8";
  if (!srcLoadOp || !dstOp)
    return;
  if (srcLoadOp->hasAttr(WasBoolToInt8TAG)) {
    dstOp->setAttr(WasBoolToInt8TAG, rewriter.getBoolAttr(true));
  }
}

static void
fillTensorWithOtherForMaskScenario(Value other, Value localMem,
                                   ArrayRef<OpFoldResult> maskDim,
                                   ConversionPatternRewriter &rewriter) {
  auto loc = localMem.getLoc();
  MemRefType originalType = cast<MemRefType>(localMem.getType());
  assert(originalType.hasStaticShape() && "only support static shape");
  assert(originalType.getRank() == maskDim.size() &&
         "shape and mask must have same rank");

  auto fillFlag =
      rewriter.create<arith::ConstantOp>(loc, rewriter.getBoolAttr(false))
          .getResult();

  for (size_t i = 0; i < originalType.getShape().size(); ++i) {
    // Use dynamic value to judge whether overstep boundary
    auto shapeVal = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getIndexAttr(originalType.getDimSize(i)));

    Value maskDimVal;
    if (isa<Attribute>(maskDim[i]))
      maskDimVal = rewriter.create<arith::ConstantOp>(
          loc, cast<IntegerAttr>(cast<Attribute>(maskDim[i])));
    else
      maskDimVal = cast<Value>(maskDim[i]);

    auto curCmp = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                                 maskDimVal, shapeVal);

    fillFlag = rewriter.create<arith::OrIOp>(loc, fillFlag, curCmp.getResult())
                   .getResult();
  }
  auto ifOp = rewriter.create<scf::IfOp>(loc, fillFlag);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
    rewriter.create<linalg::FillOp>(loc, ValueRange{other},
                                    ValueRange{localMem});
  }
  ifOp->setAttr(rewriter.getStringAttr("hivm.unlikely_condition"),
                UnitAttr::get(rewriter.getContext()));
}

// Masked load whose `other` is a non-scalar tensor.
// ---------------------------------------------------------------------------
// Case 1: other = mask   (Python: tl.load(ptr, mask=mask, other=mask))
//
// DSL:
//   mask = offs < N
//   x = tl.load(in_ptr + offs, mask=mask, other=mask)
//   tl.store(out_ptr + offs, x, mask=mask)
//
// TTIR (fp — uitofp; int — extui/extsi):
//   %mask  = arith.cmpi slt, %offs, %N : tensor<Nx i1>
//   %other = arith.uitofp %mask …            // or arith.extui for i8
//   %x     = tt.load %ptr, %mask, %other
//
// Lowering (linalg):
//   %alloc = memref.alloc()
//   memref.copy %src_view, %dst_view         // active SRC only
//   %loaded = bufferization.to_tensor %alloc
//   %zeros  = linalg.fill 0                  // [OTHER] cast(mask)→0 on pad
//   %x = arith.select %mask, %loaded, %zeros
// ---------------------------------------------------------------------------
// Case 2: other = prior tensor
//   (Python: other = tl.load(fill_ptr+offs); x = tl.load(ptr, mask=mask,
//   other=other); tl.store(out, x)  # full store — pad must stay OTHER)
//
// TTIR:
//   %other = tt.load %fill_ptr
//   %x     = tt.load %ptr, %mask, %other
//
// Lowering:
//   %other_t = bufferization.to_tensor …    // prior load
//   %alloc = memref.alloc()
//   memref.copy …                           // active SRC
//   %loaded = bufferization.to_tensor %alloc
//   %x = arith.select %mask, %loaded, %other_t
// ---------------------------------------------------------------------------
static LogicalResult
replaceMaskedLoadWithTensorOther(triton::LoadOp op, Value alloc,
                                 bool mayImplicitTransposeWithLastAxis,
                                 ConversionPatternRewriter &rewriter) {
  auto loc = op.getLoc();
  auto tensorType = cast<RankedTensorType>(op.getResult().getType());
  Value mask = op.getMask();
  Value tensorOther = op.getOther();
  if (!mask || !tensorOther) {
    return rewriter.notifyMatchFailure(
        op,
        "replaceMaskedLoadWithTensorOther requires non-null mask and other");
  }

  Value loadedTensor = rewriter.create<bufferization::ToTensorOp>(
      loc, tensorType, alloc, true, true);
  propagateWasBoolToInt8Attr(op.getOperation(), loadedTensor.getDefiningOp(),
                             rewriter);
  if (mayImplicitTransposeWithLastAxis) {
    auto markOp = rewriter.create<annotation::MarkOp>(loc, loadedTensor);
    markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                    UnitAttr::get(rewriter.getContext()));
  }

  // Case 1: cast(mask) → inactive is 0. Cover fp (uitofp/sitofp) and int
  // (extui/extsi). Case 2: keep prior tensor as-is.
  Value otherVal = tensorOther;
  if (Value remappedOther = rewriter.getRemappedValue(tensorOther))
    otherVal = remappedOther;

  bool otherIsZeroOnInactive = false;
  if (auto uitofp = tensorOther.getDefiningOp<arith::UIToFPOp>())
    otherIsZeroOnInactive = (uitofp.getIn() == mask);
  else if (auto sitofp = tensorOther.getDefiningOp<arith::SIToFPOp>())
    otherIsZeroOnInactive = (sitofp.getIn() == mask);
  else if (auto extui = tensorOther.getDefiningOp<arith::ExtUIOp>())
    otherIsZeroOnInactive = (extui.getIn() == mask);
  else if (auto extsi = tensorOther.getDefiningOp<arith::ExtSIOp>())
    otherIsZeroOnInactive = (extsi.getIn() == mask);

  if (otherIsZeroOnInactive) {
    auto empty = rewriter.create<tensor::EmptyOp>(loc, tensorType.getShape(),
                                                  tensorType.getElementType());
    Value zero = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getZeroAttr(tensorType.getElementType()));
    otherVal =
        rewriter
            .create<linalg::FillOp>(loc, ValueRange{zero}, ValueRange{empty})
            .getResult(0);
  }

  if (Value remappedMask = rewriter.getRemappedValue(mask))
    mask = remappedMask;

  Value result =
      rewriter.create<arith::SelectOp>(loc, mask, loadedTensor, otherVal);
  rewriter.replaceOp(op, result);
  return success();
}

static Value copyTileToTensor(Value source, RankedTensorType tile, Location loc,
                              ConversionPatternRewriter &rw) {
  Value buffer = rw.create<memref::AllocOp>(
      loc, MemRefType::get(tile.getShape(), tile.getElementType()));
  rw.create<memref::CopyOp>(loc, source, buffer);
  return rw.create<bufferization::ToTensorOp>(loc, tile, buffer, true, true);
}

static Value extractInterleavedSlice(Value wide, IndexMode mode, Location loc,
                                     ConversionPatternRewriter &rw,
                                     RankedTensorType resultType = {}) {
  auto type = cast<RankedTensorType>(wide.getType());
  SmallVector<OpFoldResult> offsets(type.getRank(), rw.getIndexAttr(0));
  SmallVector<OpFoldResult> strides(type.getRank(), rw.getIndexAttr(1));
  auto sizes = getAsIndexOpFoldResult(rw.getContext(), type.getShape());
  offsets.back() = rw.getIndexAttr(static_cast<int64_t>(mode));
  strides.back() = rw.getIndexAttr(2);
  sizes.back() = rw.getIndexAttr(type.getShape().back() / 2);
  if (!resultType)
    return rw.create<tensor::ExtractSliceOp>(loc, wide, offsets, sizes,
                                             strides);
  return rw.create<tensor::ExtractSliceOp>(loc, resultType, wide, offsets,
                                           sizes, strides);
}

// The expanded buffer inherits the original scalar fill. Keep the fill in
// its existing conditional and copy only the active rows of the wide tile.
static Value copyMaskedInterleavedTile(memref::ReinterpretCastOp view,
                                       Value local, const MaskState &mask,
                                       linalg::FillOp fill,
                                       RankedTensorType tile, Location loc,
                                       ConversionPatternRewriter &rw) {
  auto type = view.getType();
  auto saved = rw.saveInsertionPoint();
  rw.setInsertionPointAfterValue(local);
  auto buffer = rw.create<memref::AllocOp>(
      loc, MemRefType::get(type.getShape(), type.getElementType()));
  rw.restoreInsertionPoint(saved);
  if (fill) {
    auto ifOp = cast<scf::IfOp>(fill->getParentOp());
    auto replacement = ifOp.getThenBodyBuilder().create<linalg::FillOp>(
        fill.getLoc(), fill.getInputs(), ValueRange{buffer});
    rw.replaceOp(fill, replacement);
  }

  SmallVector<OpFoldResult> strides(type.getRank(), rw.getIndexAttr(1));
  auto offsets = mask.offsets;
  auto sizes = mask.dims;
  sizes.back() = rw.getIndexAttr(*getConstantIntValue(sizes.back()) * 2);
  auto srcType =
      memref::SubViewOp::inferResultType(type, offsets, sizes, strides);
  auto dstType = memref::SubViewOp::inferResultType(buffer.getType(), offsets,
                                                    sizes, strides);
  auto src = rw.create<memref::SubViewOp>(loc, cast<MemRefType>(srcType), view,
                                          offsets, sizes, strides);
  auto dst = rw.create<memref::SubViewOp>(loc, cast<MemRefType>(dstType),
                                          buffer, offsets, sizes, strides);
  rw.create<memref::CopyOp>(loc, src, dst);
  return rw.create<bufferization::ToTensorOp>(loc, tile, buffer, true, true);
}

// Check the destination and fill before emitting the expanded view. A failed
// optimization must leave the ordinary copy path available.
static LogicalResult tryDeinterleaveLoad(LoadOp op, Value ptr, Value local,
                                         Value writebackDest,
                                         const MaskState *mask,
                                         ConversionPatternRewriter &rw) {
  if (writebackDest) {
    auto dest = dyn_cast<MemRefType>(writebackDest.getType());
    auto result = dyn_cast<RankedTensorType>(op.getType());
    if (!dest || !result || !dest.hasStaticShape() ||
        !result.hasStaticShape() || dest.getShape() != result.getShape() ||
        dest.getElementType() != result.getElementType())
      return failure();
  }
  linalg::FillOp fill;
  if (mask) {
    if (op.getOther()) {
      if (!local.hasOneUse())
        return failure();
      fill = dyn_cast<linalg::FillOp>(*local.getUsers().begin());
      if (!fill || !isa<scf::IfOp>(fill->getParentOp()))
        return failure();
    }
    if (mask->dims.empty() || !getConstantIntValue(mask->dims.back()))
      return failure();
  }

  Location loc = op.getLoc();
  auto expanded = expandInterleavedLoadView(ptr, loc, rw);
  if (failed(expanded))
    return failure();

  auto type = expanded->view.getType();
  auto tile = RankedTensorType::get(type.getShape(), type.getElementType());
  Value wide = mask ? copyMaskedInterleavedTile(expanded->view, local, *mask,
                                                fill, tile, loc, rw)
                    : copyTileToTensor(expanded->view, tile, loc, rw);
  Value slice = extractInterleavedSlice(wide, expanded->indexMode, loc, rw);
  if (writebackDest) {
    auto write = rw.create<bufferization::MaterializeInDestinationOp>(
        loc, slice, writebackDest);
    write.setWritable(true);
    if (!op.getIsVolatile())
      write->setAttr("triton.discrete_deinterleave", rw.getUnitAttr());
    // Reusing the wide temporary requires a backward V-to-MTE2 dependency.
    // The parallel hint would suppress that synchronization.
    for (Operation *loop = op->getParentOp();
         loop && loop->hasAttr("ExtractedLoadOrStore");
         loop = loop->getParentOp()) {
      rw.modifyOpInPlace(loop, [&] { loop->removeAttr("hivm.parallel_loop"); });
    }
  }
  rw.replaceOp(op, slice);
  return success();
}

LogicalResult
emitLoadFromView(triton::LoadOp op, triton::LoadOp::Adaptor adaptor, Value ptr,
                 const MaskState *rectangle, const MemoryBoundary *boundary,
                 bool tryDeinterleave, ConversionPatternRewriter &rewriter) {
  auto mask = op.getMask();
  auto other = adaptor.getOther();
  auto loc = op.getLoc();
  bool isScalarLoad = !isa<ShapedType>(op.getResult().getType());
  // handling scalar
  if (isScalarLoad) {
    Value scalarMemref = ptr;

    auto resTy = op.getResult().getType();
    auto idxZero =
        rewriter.create<arith::ConstantOp>(loc, rewriter.getIndexAttr(0));
    auto createScalarLoad = [&]() -> Value {
      auto load = rewriter.create<memref::LoadOp>(loc, resTy, scalarMemref,
                                                  idxZero.getResult());
      propagateWasBoolToInt8Attr(op.getOperation(), load.getOperation(),
                                 rewriter);
      return load.getResult();
    };
    if (!mask) {
      rewriter.replaceOp(op, createScalarLoad());
      return success();
    }

    // Keep scalar results scalar, and guard the access itself: a select after
    // an unconditional load would still read a masked-off, possibly invalid
    // address.
    auto ifOp = rewriter.create<scf::IfOp>(loc, TypeRange{resTy},
                                           adaptor.getMask(), true);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
      rewriter.create<scf::YieldOp>(loc, createScalarLoad());

      rewriter.setInsertionPointToStart(&ifOp.getElseRegion().front());
      Value inactiveValue = adaptor.getOther();
      if (!inactiveValue) {
        // Without `other`, the inactive value is undefined. Choose zero
        // without accessing memory or introducing a tensor temporary.
        inactiveValue = rewriter.create<arith::ConstantOp>(
            loc, resTy, rewriter.getZeroAttr(resTy));
      }
      rewriter.create<scf::YieldOp>(loc, inactiveValue);
    }
    rewriter.replaceOp(op, ifOp.getResults());
    return success();
  }

  int64_t lastStride = -1;
  if (isa<BlockArgument>(ptr)) {
    auto u = ptr;
    while (auto blkArg = dyn_cast<BlockArgument>(u)) {
      if (auto forOp = dyn_cast<scf::ForOp>(blkArg.getOwner()->getParentOp())) {
        auto prt = forOp->getOperand(3 + blkArg.getArgNumber() - 1);
        u = prt;
      } else {
        u = nullptr;
        break;
      }
    }
    if (u && isa<memref::ReinterpretCastOp>(u.getDefiningOp())) {
      auto ret = mlir::ConverterUtils::getLastStrideOfReinterpretCastOp(
          dyn_cast<memref::ReinterpretCastOp>(u.getDefiningOp()));
      if (ret.has_value())
        lastStride = *ret;
    }
  }

  // handling no mask
  auto memRefType = dyn_cast<MemRefType>(ptr.getType());
  if (!memRefType) {
    return rewriter.notifyMatchFailure(
        op, "LoadOp expects a memref, not a memref of pointers");
  }
  if (!op->hasAttr(ConverterUtils::GeneratedByMakeTensorPtrTAG)) {
    auto memrefOp = dyn_cast<memref::ReinterpretCastOp>(ptr.getDefiningOp());
    auto ret = mlir::ConverterUtils::getLastStrideOfReinterpretCastOp(memrefOp);
    if (ret.has_value())
      lastStride = *ret;
  }
  bool mayImplicitTransposeWithLastAxis =
      (existDotFlag) &&
      (!op->hasAttr(ConverterUtils::GeneratedByMakeTensorPtrTAG)) &&
      (lastStride != 1 &&
       mlir::ConverterUtils::isaPermutedMemRefType(memRefType));
  auto memRefShape = memRefType.getShape();
  auto memRefElementType = memRefType.getElementType();

  Value allocOp;
  Value allocOpTmp;
  Value reusablePadding;
  auto parentLoop = dyn_cast<scf::ForOp>(op->getParentOp());
  bool hasValidDiscreteLoop = op->hasAttr(ConverterUtils::discreteAttrName) &&
                              parentLoop &&
                              parentLoop->hasAttr("ExtractedLoadOrStore");
  tensor::InsertSliceOp insertSliceOp;
  if (hasValidDiscreteLoop) {
    if (op->hasOneUse())
      insertSliceOp = dyn_cast<tensor::InsertSliceOp>(*op->getUsers().begin());
    // Only replace the loop accumulator when its row insertion is known.
    // Otherwise retain the tensor result and the original insert_slice.
    hasValidDiscreteLoop =
        insertSliceOp && parentLoop.getNumRegionIterArgs() == 1 &&
        insertSliceOp.getSource() == op.getResult() &&
        insertSliceOp.getDest() == parentLoop.getRegionIterArgs()[0];
  }
  if (hasValidDiscreteLoop) {
    Operation *loop = op->getParentOp();
    int extractedLoopCount = 1;
    for (auto parentOp = loop->getParentOp();
         parentOp->hasAttr("ExtractedLoadOrStore");
         parentOp = parentOp->getParentOp()) {
      loop = parentOp;
      extractedLoopCount++;
    }
    rewriter.setInsertionPoint(loop);
    auto loopOp = cast<scf::ForOp>(loop);
    auto fullMemRefShape =
        cast<RankedTensorType>(loopOp.getInitArgs()[0].getType()).getShape();
    auto fullMemRefType = MemRefType::get(fullMemRefShape, memRefElementType);
    bool isIndexSelectScenario =
        (extractedLoopCount == 1) && (fullMemRefShape.size() > 1u);
    if (isIndexSelectScenario)
      loopOp->setAttr("hivm.parallel_loop", rewriter.getUnitAttr());
    allocOp = rewriter.create<memref::AllocOp>(loc, fullMemRefType);
    // Preserve a filled loop accumulator on the DMA allocation that replaces
    // the loop result, including zero-iteration loops. Do not copy the initial
    // tensor: for dot inputs that could become L1->L1.
    if (auto fill = loopOp.getInitArgs()[0].getDefiningOp<linalg::FillOp>()) {
      if (fill.getOutputs()[0].getDefiningOp<tensor::EmptyOp>()) {
        rewriter.create<linalg::FillOp>(loc, fill.getInputs(),
                                        ValueRange{allocOp});
        if (hasDisjointLoopSlices(parentLoop, loopOp, insertSliceOp))
          reusablePadding = fill.getInputs()[0];
      }
    }
    allocOpTmp = allocOp;
    rewriter.setInsertionPointAfter(loop);
    auto toTensorOp = rewriter.create<bufferization::ToTensorOp>(
        loc, RankedTensorType::get(fullMemRefShape, memRefElementType), allocOp,
        true, true);
    rewriter.replaceAllUsesWith(loopOp->getResult(0), toTensorOp->getResult(0));
    auto offsets = insertSliceOp.getMixedOffsets();
    auto sizes = insertSliceOp.getMixedSizes();
    auto strides = insertSliceOp.getMixedStrides();
    auto allocType = memref::SubViewOp::inferResultType(fullMemRefType, offsets,
                                                        sizes, strides);
    rewriter.setInsertionPoint(op);
    allocOp = rewriter.create<memref::SubViewOp>(
        loc, cast<MemRefType>(allocType), allocOp, offsets, sizes, strides);
    rewriter.replaceAllUsesExcept(insertSliceOp.getResult(),
                                  insertSliceOp.getDest(), insertSliceOp);
    rewriter.eraseOp(insertSliceOp);
  } else {
    allocOp = rewriter.create<memref::AllocOp>(
        loc, MemRefType::get(memRefShape, memRefElementType));
  }

  // Deinterleaving must preserve the write that replaced the discrete loop's
  // insert_slice. Ordinary loads only need their tensor result.
  Value writebackDest = hasValidDiscreteLoop ? allocOp : Value{};
  auto tensorType = RankedTensorType::get(memRefShape, memRefElementType);
  // The caller has already resolved checked GM and tile coordinates.
  if (boundary) {
    const auto &srcOffsets = boundary->gmStarts;
    const auto &dstOffsets = boundary->tileStarts;
    const auto &boundarySizes = boundary->sizes;
    auto padding = op.getPadding();
    if (padding.has_value()) {
      TypedAttr padAttr = rewriter.getZeroAttr(memRefElementType);
      // triton already ensure only NAN and ZERO are passed in
      if (padding.value() == triton::PaddingOption::PAD_NAN) {
        // FIXME: Why NaN requires elemTy to be non-int or non-index?
        assert(!memRefElementType.isIntOrIndex());
        auto apNaN = llvm::APFloat::getNaN(
            cast<FloatAttr>(padAttr).getValue().getSemantics());
        padAttr = rewriter.getFloatAttr(memRefElementType, apNaN);
      }
      auto padVal = rewriter.create<arith::ConstantOp>(loc, padAttr);

      fillTensorWithOtherForMaskScenario(padVal, allocOp, boundarySizes,
                                         rewriter);
    }
    auto srcSubView = mlir::ConverterUtils::makeSubViewOp(
        ptr, srcOffsets, boundarySizes, loc, rewriter);
    auto dstSubview = mlir::ConverterUtils::makeSubViewOp(
        allocOp, dstOffsets, boundarySizes, loc, rewriter);
    auto copyOp = rewriter.create<memref::CopyOp>(loc, srcSubView, dstSubview);
    propagateWasBoolToInt8Attr(op.getOperation(), copyOp.getOperation(),
                               rewriter);
    if (mayImplicitTransposeWithLastAxis) {
      auto markOp = rewriter.create<annotation::MarkOp>(loc, dstSubview);
      markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                      UnitAttr::get(rewriter.getContext()));
    }
    return toTensorAndReplace(op, tensorType, allocOp,
                              mayImplicitTransposeWithLastAxis, loc, rewriter);
  }

  if (!mask) {
    assert(!other && "can not input 'other' when 'mask' is not set");
    if (auto unrealizedCastOp =
            ptr.getDefiningOp<UnrealizedConversionCastOp>()) {
      // TODO : not support handle  associate with "module"
      // hint : can be handled in Linearize
      op->emitError("meeting unexpected UCC in LoadConverter!");
      return failure();
    } else {
      // If last dimension stride equals 2, try deinterleave optimization.
      auto [ptrStrides, ptrOffsets] = memRefType.getStridesAndOffset();
      if (ptrStrides.back() == 2 && memRefShape.back() % 2 == 0 &&
          tryDeinterleave &&
          succeeded(tryDeinterleaveLoad(op, ptr, allocOp, writebackDest,
                                        nullptr, rewriter))) {
        return success();
      }
      auto copyOp = rewriter.create<memref::CopyOp>(loc, ptr, allocOp);
      propagateWasBoolToInt8Attr(op.getOperation(), copyOp.getOperation(),
                                 rewriter);
      if (mayImplicitTransposeWithLastAxis &&
          allocOp.getDefiningOp<memref::AllocOp>()) {
        auto markOp = rewriter.create<annotation::MarkOp>(loc, allocOp);
        markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                        UnitAttr::get(rewriter.getContext()));
      } else if (mayImplicitTransposeWithLastAxis &&
                 allocOp.getDefiningOp<memref::SubViewOp>()) {
        auto markOp = rewriter.create<annotation::MarkOp>(loc, allocOpTmp);
        markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                        UnitAttr::get(rewriter.getContext()));
      }
    }

    return toTensorAndReplace(op, tensorType, allocOp,
                              mayImplicitTransposeWithLastAxis, loc, rewriter);
  }

  if (!rectangle) {
    return rewriter.notifyMatchFailure(
        op, "can not lower uncontinuout masked loads");
  }
  MaskState mstate = *rectangle;

  bool mayDeinterleave = tryDeinterleave;

  Value tensorOtherBase;
  if (other) {
    auto scalarOther =
        mlir::ConverterUtils::getScalarValue(other, loc, rewriter);
    if (scalarOther) {
      // The full allocation already supplies these inactive elements. Keep
      // per-row fills for overlapping/fallback slices and for deinterleave,
      // whose current consumer explicitly checks for the row initialization.
      if (mayDeinterleave || !samePaddingValue(reusablePadding, scalarOther))
        fillTensorWithOtherForMaskScenario(scalarOther, allocOp, mstate.dims,
                                           rewriter);
    } else if (isa<RankedTensorType>(other.getType())) {
      tensorOtherBase = other;
    } else {
      return rewriter.notifyMatchFailure(
          op, "other value used in masked load produced by unsupported "
              "instruction");
    }
  }

  // To enable deinterleave optimization with mask load, mask state along last
  // dimension couldn't be split, which means `dims.back()` must be equal to
  // origin type last dimension constant size and `offsets.back()` must be 0.
  //
  // The basis is that last dimension range comparison would generate
  // unaccepted discontinuous mask.
  if (!tensorOtherBase && mayDeinterleave &&
      succeeded(tryDeinterleaveLoad(op, ptr, allocOp, writebackDest, &mstate,
                                    rewriter)))
    return success();

  if (auto unrealizedCastOp = ptr.getDefiningOp<UnrealizedConversionCastOp>()) {
    // TODO : not support handle  associate with "module"
    // hint : can be handled in Linearize
    op->emitError("meeting unexpected UCC in LoadConverter!");
    return failure();
  } else {
    if (mstate.isMemrefSubviewValid(ptr, rewriter)) {
      memref::SubViewOp srcSubView = mstate.getSubview(ptr, loc, rewriter);
      memref::SubViewOp dstSubView = mstate.getSubview(allocOp, loc, rewriter);
      MemRefType dstSubViewType = mlir::cast<MemRefType>(dstSubView.getType());

      auto [srcStrides, srcOffset] = dstSubViewType.getStridesAndOffset();
      MemRefType castType = MemRefType::get(
          dstSubViewType.getShape(), dstSubViewType.getElementType(),
          makeStridedLinearLayoutMap(srcStrides, srcOffset,
                                     rewriter.getContext()));
      auto castOp = rewriter.create<memref::CastOp>(loc, castType, dstSubView);
      auto copyOp = rewriter.create<memref::CopyOp>(loc, srcSubView, castOp);
      propagateWasBoolToInt8Attr(op.getOperation(), copyOp.getOperation(),
                                 rewriter);
    }

    if (mayImplicitTransposeWithLastAxis &&
        allocOp.getDefiningOp<memref::AllocOp>()) {
      auto markOp = rewriter.create<annotation::MarkOp>(loc, allocOp);
      markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                      UnitAttr::get(rewriter.getContext()));
    } else if (mayImplicitTransposeWithLastAxis &&
               allocOp.getDefiningOp<memref::SubViewOp>()) {
      auto markOp = rewriter.create<annotation::MarkOp>(loc, allocOpTmp);
      markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                      UnitAttr::get(rewriter.getContext()));
    }
  }

  if (!tensorOtherBase) {
    return toTensorAndReplace(op, tensorType, allocOp,
                              mayImplicitTransposeWithLastAxis, loc, rewriter);
  }

  return replaceMaskedLoadWithTensorOther(
      op, allocOp, mayImplicitTransposeWithLastAxis, rewriter);
}

// A partial DMA may pad its final transfer unit. Preserve per-lane padding
// across such copies by selecting it afterwards. Scalar fills can stay in
// the destination without keeping a second tile live.
Value initializeLoadBuffer(Value buffer, Value other, Location loc,
                           ConversionPatternRewriter &rewriter,
                           bool partialCopy) {
  if (Value scalar = ConverterUtils::getScalarValue(other, loc, rewriter)) {
    auto fill = rewriter.create<linalg::FillOp>(loc, ValueRange{scalar},
                                                ValueRange{buffer});
    // The generated named-op builder gives its implicit yield an unknown loc.
    fill->getRegion(0).front().getTerminator()->setLoc(loc);
    return {};
  }
  if (partialCopy)
    return other;
  auto fill = rewriter.create<bufferization::MaterializeInDestinationOp>(
      loc, other, buffer);
  fill.setWritable(true);
  return {};
}

// The two loads cover each interleaved row exactly. A dynamic outer
// stride may alias rows, so form a contiguous view of just one row.
LogicalResult emitAdjacentLoads(LoadOp first, LoadOp second,
                                const AccessFacts &facts, const Access &access,
                                bool parallelRows,
                                ConversionPatternRewriter &rw) {
  Location loc = first.getLoc();
  auto tile = access.tile;
  SmallVector<int64_t> shape(tile.getShape());
  shape.back() *= 2;
  auto bufferType = MemRefType::get(shape, tile.getElementType());
  Value buffer = rw.create<memref::AllocOp>(loc, bufferType);
  {
    OpBuilder::InsertionGuard guard(rw);
    Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
    SmallVector<Value> indices(tile.getRank(), zero);
    Value dest = buffer;
    auto width = rw.getIndexAttr(shape.back());
    if (tile.getRank() == 2) {
      Value one = rw.create<arith::ConstantIndexOp>(loc, 1);
      Value end = rw.create<arith::ConstantIndexOp>(loc, shape.front());
      indices.front() = enterAccessLoop(first, zero, end, one, rw,
                                        /*onVectorCore=*/true, parallelRows);
      auto unit = rw.getIndexAttr(1);
      SmallVector<OpFoldResult> offsets{indices.front(), rw.getIndexAttr(0)};
      dest = makeTransferSubview(buffer, {shape.back()}, offsets, {unit, width},
                                 loc, rw);
    }
    auto addr = getLaneAddress(access.info, facts, indices, loc, rw);
    if (failed(addr))
      return failure();
    Value gm = accessView(*addr, {width}, {1}, loc, rw);
    rw.create<memref::CopyOp>(loc, gm, dest);
  }
  Value both = rw.create<bufferization::ToTensorOp>(loc, tile.clone(shape),
                                                    buffer, true, true);
  rw.replaceOp(first, extractInterleavedSlice(both, IndexMode::EVEN_MODE,
                                              first.getLoc(), rw, tile));
  rw.replaceOp(second, extractInterleavedSlice(both, IndexMode::ODD_MODE,
                                               second.getLoc(), rw, tile));
  return success();
}

// A non-unit or unknown column stride cannot use a row transfer on
// buffer-based targets. Assemble the active rectangle in a tensor so that
// layout conversion never sees scalar stores into an NZ allocation.
static FailureOr<Value> gatherMatrix(LoadOp op, LoadOp::Adaptor adaptor,
                                     const AccessFacts &facts,
                                     const Access &access,
                                     ConversionPatternRewriter &rw) {
  Location loc = op.getLoc();
  auto tile = access.tile;
  auto index = [&](OpFoldResult v) {
    return getValueOrCreateConstantIndexOp(rw, loc, remapBound(v, rw));
  };
  Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
  Value one = rw.create<arith::ConstantIndexOp>(loc, 1);
  Value tensor = adaptor.getOther();
  if (!tensor)
    tensor =
        rw.create<tensor::EmptyOp>(loc, tile.getShape(), tile.getElementType());

  OpBuilder::InsertionGuard insertion(rw);
  SmallVector<Value> indices;
  SmallVector<scf::ForOp> loops;
  for (auto [i, size] : llvm::enumerate(tile.getShape())) {
    Value start = zero, end;
    if (auto *bounds = access.bounds) {
      start = index(bounds->offsets[i]);
      end = rw.create<arith::AddIOp>(loc, start, index(bounds->dims[i]));
    } else {
      end = rw.create<arith::ConstantIndexOp>(loc, size);
    }
    auto loop = rw.create<scf::ForOp>(loc, start, end, one, ValueRange{tensor});
    loop->setAttr(hivm::ExtractLoadStoreAttr, rw.getUnitAttr());
    loops.push_back(loop);
    rw.setInsertionPointToStart(loop.getBody());
    indices.push_back(loop.getInductionVar());
    tensor = loop.getRegionIterArgs().front();
  }
  auto addr = getLaneAddress(access.info, facts, indices, loc, rw);
  if (failed(addr))
    return failure();
  auto value = emitLane(op, adaptor, *addr, indices, {}, false, rw);
  if (failed(value))
    return failure();
  Value result = rw.create<tensor::InsertOp>(loc, *value, tensor, indices);
  for (auto loop : llvm::reverse(loops)) {
    rw.create<scf::YieldOp>(loc, result);
    rw.setInsertionPointAfter(loop);
    result = loop.getResult(0);
  }
  return result;
}

static FailureOr<Value> copyTile(LoadOp op, LoadOp::Adaptor adaptor,
                                 const AccessFacts &facts,
                                 RankedTensorType tile,
                                 ConversionPatternRewriter &rw) {
  auto view = materializeMemoryPointer(op.getPtr(), adaptor.getPtr(),
                                       facts.pointers, rw);
  if (failed(view))
    return failure();
  return copyTileToTensor(*view, tile, op.getLoc(), rw);
}

// On buffer-based targets a direct matrix operand can be transferred on
// Cube. Elementwise consumers and scaled operands read the tile on AIV
// first. Only the latter should split independent rows between sub-blocks.
static bool hasVectorConsumers(LoadOp load) {
  return llvm::all_of(load->getUses(), [](OpOperand &use) {
    Operation *user = use.getOwner();
    if (auto dot = dyn_cast<DotScaledOp>(user)) {
      if (use.getOperandNumber() == 0)
        return static_cast<bool>(dot.getAScale());
      if (use.getOperandNumber() == 1)
        return static_cast<bool>(dot.getBScale());
    }
    return user->hasTrait<OpTrait::Elementwise>();
  });
}

FailureOr<Value> emitMatrixLoad(LoadOp op, LoadOp::Adaptor adaptor,
                                const AccessFacts &facts, const Access &access,
                                MatrixLoad plan, int64_t run, bool regBase,
                                ConversionPatternRewriter &rw) {
  auto rows = [&](int64_t width) {
    bool parallel =
        plan == MatrixLoad::DynamicPitch && (regBase || hasVectorConsumers(op));
    auto kind = parallel ? SliceKind::ParallelRows : SliceKind::Matrix;
    return emitSlices(op, adaptor, facts, access, 1, width, 1, kind, rw);
  };
  if (plan == MatrixLoad::Rows)
    return rows(run);
  auto gather = [&] { return gatherMatrix(op, adaptor, facts, access, rw); };
  if (plan == MatrixLoad::Gather)
    return gather();

  Location loc = op.getLoc();
  auto tile = access.tile;
  bool pitched = plan == MatrixLoad::DynamicPitch;
  int64_t width = tile.getDimSize(1);
  const auto &axis = access.info.offsets.axes[pitched ? 0 : 1];
  Value stride =
      getValueOrCreateConstantIndexOp(rw, loc, remapBound(axis.stride, rw));
  Value limit = rw.create<arith::ConstantIndexOp>(loc, pitched ? width : 1);
  auto cmp = pitched ? arith::CmpIPredicate::sge : arith::CmpIPredicate::eq;
  Value legal = rw.create<arith::CmpIOp>(loc, cmp, stride, limit);
  auto choice = rw.create<scf::IfOp>(loc, TypeRange{tile}, legal, true);
  OpBuilder::InsertionGuard guard(rw);
  rw.setInsertionPointToStart(choice.thenBlock());
  auto fast = pitched ? copyTile(op, adaptor, facts, tile, rw) : rows(width);
  if (failed(fast))
    return failure();
  rw.create<scf::YieldOp>(loc, *fast);
  rw.setInsertionPointToStart(choice.elseBlock());
  auto fallback = pitched ? rows(width) : gather();
  if (failed(fallback))
    return failure();
  rw.create<scf::YieldOp>(loc, *fallback);
  return choice.getResult(0);
}

// Only positive strides use a DMA view. A zero stride reads one address
// once, and negative strides use the original lane addresses.
// A uniform load and the zero/negative arm of a dynamic stride both start
// with an exact one-element read. Only a negative stride needs more lanes.
static FailureOr<Value> loadAndSplat(LoadOp op, LoadOp::Adaptor adaptor,
                                     const AccessFacts &facts,
                                     const Access &access, Value zero,
                                     bool templates,
                                     ConversionPatternRewriter &rw) {
  SmallVector<Value> origin(access.tile.getRank(), zero);
  auto addr = getLaneAddress(access.info, facts, origin, op.getLoc(), rw);
  if (failed(addr))
    return failure();
  auto scalar = emitLane(op, adaptor, *addr, origin, {}, templates, rw);
  if (failed(scalar))
    return failure();
  return rw.create<triton::SplatOp>(op.getLoc(), access.tile, *scalar)
      .getResult();
}

LogicalResult emitUniformLoad(LoadOp op, LoadOp::Adaptor adaptor,
                              const AccessFacts &facts, const Access &access,
                              bool templates, ConversionPatternRewriter &rw) {
  Value zero = rw.create<arith::ConstantIndexOp>(op.getLoc(), 0);
  auto result = loadAndSplat(op, adaptor, facts, access, zero, templates, rw);
  if (failed(result))
    return failure();
  rw.replaceOp(op, *result);
  return success();
}

LogicalResult emitDynamicStrideLoad(LoadOp op, LoadOp::Adaptor adaptor,
                                    const AccessFacts &facts,
                                    const Access &access,
                                    ConversionPatternRewriter &rw) {
  auto tile = access.tile;
  const auto &offsets = access.info.offsets;
  Location loc = op.getLoc();
  Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
  Value one = rw.create<arith::ConstantIndexOp>(loc, 1);
  Value size = rw.create<arith::ConstantIndexOp>(loc, tile.getDimSize(0));
  Value stride = remapField(offsets.axes.front().stride, loc, rw);
  if (!stride)
    return failure();
  stride = indexValue(stride, loc, rw);
  Value positive =
      rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, stride, zero);
  auto choice = rw.create<scf::IfOp>(loc, TypeRange{tile}, positive, true);
  {
    OpBuilder::InsertionGuard guard(rw);
    rw.setInsertionPointToStart(choice.thenBlock());
    auto copied = copyTile(op, adaptor, facts, tile, rw);
    if (failed(copied))
      return failure();
    rw.create<scf::YieldOp>(loc, *copied);

    rw.setInsertionPointToStart(choice.elseBlock());
    auto initial = loadAndSplat(op, adaptor, facts, access, zero, false, rw);
    if (failed(initial))
      return failure();
    Value uniform =
        rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, stride, zero);
    Value end = rw.create<arith::SelectOp>(loc, uniform, one, size);
    auto loop = rw.create<scf::ForOp>(loc, one, end, one, ValueRange{*initial});
    rw.setInsertionPointToStart(loop.getBody());
    Value iv = loop.getInductionVar();
    auto addr = getLaneAddress(access.info, facts, iv, loc, rw);
    if (failed(addr))
      return failure();
    auto value = emitLane(op, adaptor, *addr, iv, {}, false, rw);
    if (failed(value))
      return failure();
    Value updated = rw.create<tensor::InsertOp>(
        loc, *value, loop.getRegionIterArgs().front(), ValueRange{iv});
    rw.create<scf::YieldOp>(loc, updated);
    rw.setInsertionPointAfter(loop);
    rw.create<scf::YieldOp>(loc, loop.getResults());
  }
  rw.replaceOp(op, choice.getResults());
  return success();
}

} // namespace mlir::triton::memory_access
