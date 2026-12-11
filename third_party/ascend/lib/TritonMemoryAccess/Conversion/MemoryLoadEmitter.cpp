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

#include "TritonMemoryAccess/Conversion/MemoryOpConversion.h"
#include "Utils/Utils.h"
#include "ascend/include/Utils/DebugUtils.h"
#include "ascend/include/Utils/InterleaveOptimization.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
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

#define DEBUG_TYPE "triton-memory-load-emitter"

namespace MemoryOpConverter {
using namespace mlir;
using namespace triton;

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

LogicalResult emitLoad(triton::LoadOp op, triton::LoadOp::Adaptor adaptor,
                       Value ptr, const MaskState *rectangle,
                       const MemoryBoundary *boundary, bool tryDeinterleave,
                       ConversionPatternRewriter &rewriter) {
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
          mlir::triton::DeinterleaveStatusOptimization(op, ptr, rewriter,
                                                       writebackDest)
              .succeeded()) {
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
      succeeded(DeinterleaveStatusWithMaskOptimization(
          op, ptr, rewriter, mstate, allocOp, writebackDest)))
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

} // namespace MemoryOpConverter
