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

#include "TritonToStructured/MemOpConverter.h"

#include <cassert>
#include <numeric>
#include <type_traits>

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Value.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MathExtras.h"

#include "llvm/Support/Debug.h"

#include "TritonToStructured/CannonicalizerConverter.h"
#include "TritonToStructured/MaskAnalysis.h"
#include "TritonToStructured/PtrAnalysis.h"
#include "TritonToStructured/TritonToStructuredPass.h"
#include "Utils/InterleaveOptimization.h"
#include "Utils/Utils.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"

#define DEBUG_TYPE "triton-mem-op-converter"

namespace MemOpConverter {
using namespace mlir;
using namespace triton;
using namespace TritonToStructured;

namespace {

struct CatPointerShape {
  int64_t lhsSize;
  int64_t rhsSize;

  int64_t totalSize() const { return lhsSize + rhsSize; }
};

struct SplitValues {
  Value lhs;
  Value rhs;
};

FailureOr<CatPointerShape> getCatPointerShape(triton::CatOp catOp) {
  auto lhsType = dyn_cast<RankedTensorType>(catOp.getLhs().getType());
  auto rhsType = dyn_cast<RankedTensorType>(catOp.getRhs().getType());
  auto resultType = dyn_cast<RankedTensorType>(catOp.getType());
  if (!lhsType || !rhsType || !resultType || lhsType.getRank() != 1 ||
      rhsType.getRank() != 1 || resultType.getRank() != 1 ||
      !lhsType.hasStaticShape() || !rhsType.hasStaticShape() ||
      !resultType.hasStaticShape() ||
      !isa<triton::PointerType>(lhsType.getElementType()) ||
      lhsType.getElementType() != rhsType.getElementType() ||
      lhsType.getElementType() != resultType.getElementType()) {
    return failure();
  }

  CatPointerShape shape{lhsType.getDimSize(0), rhsType.getDimSize(0)};
  if (shape.lhsSize != shape.rhsSize ||
      resultType.getDimSize(0) != shape.totalSize())
    return failure();
  return shape;
}

bool isCatAlignedValue(Value value, int64_t totalSize) {
  if (!value)
    return true;
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.getRank() == 1 && type.hasStaticShape() &&
         type.getDimSize(0) == totalSize;
}

SplitValues splitCatAlignedValue(Value value, const CatPointerShape &shape,
                                 Location loc, PatternRewriter &rewriter) {
  if (!value)
    return {};

  auto valueType = cast<RankedTensorType>(value.getType());
  Type elementType = valueType.getElementType();
  // Ascend's downstream tensor layout requires byte-aligned mask slices.
  // Convert back to i1 only after selecting the contiguous halves.
  if (elementType.isInteger(1)) {
    auto byteType = valueType.clone(rewriter.getI8Type());
    Value byteValue = rewriter.create<arith::ExtUIOp>(loc, byteType, value);
    auto byteHalfType =
        RankedTensorType::get({shape.lhsSize}, rewriter.getI8Type());
    SmallVector<OpFoldResult> offsets{rewriter.getIndexAttr(0)};
    SmallVector<OpFoldResult> sizes{rewriter.getIndexAttr(shape.lhsSize)};
    SmallVector<OpFoldResult> strides{rewriter.getIndexAttr(1)};
    Value lhsByte = rewriter.create<tensor::ExtractSliceOp>(
        loc, byteHalfType, byteValue, offsets, sizes, strides);
    offsets[0] = rewriter.getIndexAttr(shape.lhsSize);
    Value rhsByte = rewriter.create<tensor::ExtractSliceOp>(
        loc, byteHalfType, byteValue, offsets, sizes, strides);
    auto maskHalfType =
        RankedTensorType::get({shape.lhsSize}, rewriter.getI1Type());
    Value lhs = rewriter.create<arith::TruncIOp>(loc, maskHalfType, lhsByte);
    Value rhs = rewriter.create<arith::TruncIOp>(loc, maskHalfType, rhsByte);
    return {lhs, rhs};
  }
  auto reshapedType = RankedTensorType::get({2, shape.lhsSize}, elementType);
  auto transposedType = RankedTensorType::get({shape.lhsSize, 2}, elementType);
  auto halfType = RankedTensorType::get({shape.lhsSize}, elementType);

  Value reshaped = rewriter.create<triton::ReshapeOp>(loc, reshapedType, value);
  SmallVector<int32_t> order{1, 0};
  Value transposed =
      rewriter.create<triton::TransOp>(loc, transposedType, reshaped, order);
  auto split =
      rewriter.create<triton::SplitOp>(loc, halfType, halfType, transposed);
  return {split.getOutLHS(), split.getOutRHS()};
}

void copyMissingAttrs(Operation *source, Operation *target) {
  for (NamedAttribute attr : source->getAttrs()) {
    if (!target->hasAttr(attr.getName()))
      target->setAttr(attr.getName(), attr.getValue());
  }
}

LogicalResult rewriteCatPointerLoad(triton::LoadOp op, triton::CatOp catOp,
                                    PatternRewriter &rewriter) {
  FailureOr<CatPointerShape> shape = getCatPointerShape(catOp);
  if (failed(shape) || !isCatAlignedValue(op.getMask(), shape->totalSize()) ||
      !isCatAlignedValue(op.getOther(), shape->totalSize())) {
    return failure();
  }

  Location loc = op.getLoc();
  SplitValues masks = splitCatAlignedValue(op.getMask(), *shape, loc, rewriter);
  SplitValues others =
      splitCatAlignedValue(op.getOther(), *shape, loc, rewriter);
  auto lhsLoad = rewriter.create<triton::LoadOp>(
      loc, catOp.getLhs(), masks.lhs, others.lhs, op.getBoundaryCheck(),
      op.getPadding(), op.getCache(), op.getEvict(), op.getIsVolatile());
  auto rhsLoad = rewriter.create<triton::LoadOp>(
      loc, catOp.getRhs(), masks.rhs, others.rhs, op.getBoundaryCheck(),
      op.getPadding(), op.getCache(), op.getEvict(), op.getIsVolatile());
  copyMissingAttrs(op.getOperation(), lhsLoad.getOperation());
  copyMissingAttrs(op.getOperation(), rhsLoad.getOperation());

  auto result = rewriter.create<triton::CatOp>(
      loc, op.getType(), ValueRange{lhsLoad.getResult(), rhsLoad.getResult()});
  copyMissingAttrs(catOp.getOperation(), result.getOperation());
  rewriter.replaceOp(op, result.getResult());
  if (catOp.getResult().use_empty())
    rewriter.eraseOp(catOp);
  return success();
}

LogicalResult rewriteCatPointerStore(triton::StoreOp op, triton::CatOp catOp,
                                     PatternRewriter &rewriter) {
  FailureOr<CatPointerShape> shape = getCatPointerShape(catOp);
  if (failed(shape) || !isCatAlignedValue(op.getValue(), shape->totalSize()) ||
      !isCatAlignedValue(op.getMask(), shape->totalSize())) {
    return failure();
  }

  Location loc = op.getLoc();
  SplitValues values =
      splitCatAlignedValue(op.getValue(), *shape, loc, rewriter);
  SplitValues masks = splitCatAlignedValue(op.getMask(), *shape, loc, rewriter);
  auto lhsStore = rewriter.create<triton::StoreOp>(
      loc, catOp.getLhs(), values.lhs, masks.lhs, op.getBoundaryCheck(),
      op.getCache(), op.getEvict());
  auto rhsStore = rewriter.create<triton::StoreOp>(
      loc, catOp.getRhs(), values.rhs, masks.rhs, op.getBoundaryCheck(),
      op.getCache(), op.getEvict());
  copyMissingAttrs(op.getOperation(), lhsStore.getOperation());
  copyMissingAttrs(op.getOperation(), rhsStore.getOperation());

  rewriter.eraseOp(op);
  if (catOp.getResult().use_empty())
    rewriter.eraseOp(catOp);
  return success();
}

// TTIR requires a store value to have the same shape as its pointer. A DSL
// scalar is consequently represented either by tt.splat of a scalar or by a
// folded dense splat constant.
bool isUniformScalarStoreValue(Value value) {
  if (auto splat = value.getDefiningOp<triton::SplatOp>())
    return !isa<ShapedType>(splat.getSrc().getType());

  if (auto constant = value.getDefiningOp<arith::ConstantOp>()) {
    if (auto dense = dyn_cast<DenseElementsAttr>(constant.getValue()))
      return dense.isSplat();
  }
  return false;
}

// Return true only for the store form that must be left to the later pointer
// broadcast lowering. A non-singleton zero-stride pointer dimension aliases
// lanes, so deferring is sound only when the DSL supplied one scalar value.
bool shouldDeferScalarPointerBroadcastStore(Value ptr, Value value) {
  if (!isUniformScalarStoreValue(value))
    return false;

  auto broadcast = ptr.getDefiningOp<triton::BroadcastOp>();
  if (!broadcast)
    return false;

  auto resultType = dyn_cast<RankedTensorType>(broadcast.getType());
  auto sourceType = dyn_cast<RankedTensorType>(broadcast.getSrc().getType());
  if (!resultType || !sourceType ||
      !isa<triton::PointerType>(resultType.getElementType()) ||
      resultType.getRank() != sourceType.getRank()) {
    return false;
  }

  int broadcastedDims = 0;
  for (size_t i = 0; i < resultType.getShape().size(); ++i) {
    const int64_t srcDim = sourceType.getShape()[i];
    const int64_t resultDim = resultType.getShape()[i];
    if (srcDim == 1 && resultDim != 1) {
      ++broadcastedDims;
      continue;
    }
    if (srcDim != resultDim)
      return false;
  }
  if (broadcastedDims != 1)
    return false;

  Value source = broadcast.getSrc();
  while (auto addPtr = source.getDefiningOp<triton::AddPtrOp>())
    source = addPtr.getPtr();
  auto splat = source.getDefiningOp<triton::SplatOp>();
  return splat && isa<triton::PointerType>(splat.getSrc().getType());
}

} // namespace

LogicalResult LoadConverter::matchAndRewrite(triton::LoadOp op,
                                             PatternRewriter &rewriter) const {
  auto loc = op.getLoc();
  auto oldPtr = op.getPtr();
  auto oldMask = op.getMask();
  auto oldOther = op.getOther();

  if (auto catOp = oldPtr.getDefiningOp<triton::CatOp>()) {
    if (succeeded(rewriteCatPointerLoad(op, catOp, rewriter)))
      return success();
  }

  MemOpTransformer tf(MemOpTransformer::MemType::load, optimizeDynamicOffset);

  // A repeated remainder is loaded once and broadcast to the original lanes.
  bool allowBroadcast = !op.getIsVolatile() && !oldMask && !oldOther &&
                        op.getBoundaryCheck().empty();
  auto newPtr = tf.createNewPtr(oldPtr, loc, rewriter, allowBroadcast);
  auto newMask = tf.createNewMask(oldMask, loc, rewriter);
  auto newOther = tf.createNewOther(oldOther, loc, rewriter);

  if (!tf.ptrState.shouldLinearize) {
    // no need to rewrite
    return failure();
  }

  if (!newPtr) {
    LLVM_DEBUG({
      InFlightDiagnostic diag =
          emitWarning(loc) << "PtrAnalysis: failed to analyze load pointer.";
    });
    return failure();
  }

  if (!enableMaskFallbackConversion && oldMask && !newMask) {
    LLVM_DEBUG({
      InFlightDiagnostic diag = emitWarning(loc)
                                << "MaskAnalysis: failed to analyze load mask.";
    });
    return failure();
  }

  auto loadOp = rewriter.create<triton::LoadOp>(loc, newPtr, newMask, newOther,
                                                op.getCache(), op.getEvict(),
                                                op.getIsVolatile());

  // insert implicit ops
  auto broadCastResult =
      tf.materializeImplicitBroadcast(loadOp.getResult(), loc, rewriter);
  auto permuteResult =
      tf.materializeImplicitPermute(broadCastResult, loc, rewriter);
  auto reshapeResult =
      tf.materializeImplicitReshape(permuteResult, loc, rewriter);
  auto selectResult = tf.materializeImplicitSelect(reshapeResult, oldMask,
                                                   oldOther, loc, rewriter);

  rewriter.replaceOp(op, selectResult);
  return success();
}

LogicalResult StoreConverter::matchAndRewrite(triton::StoreOp op,
                                              PatternRewriter &rewriter) const {
  auto loc = op.getLoc();
  auto oldPtr = op.getPtr();
  auto oldMask = op.getMask();
  auto oldValue = op.getValue();

  if (auto catOp = oldPtr.getDefiningOp<triton::CatOp>()) {
    if (succeeded(rewriteCatPointerStore(op, catOp, rewriter)))
      return success();
  }

  // AddPtrSplatConverter can preserve a non-singleton zero-stride dimension
  // as a pointer broadcast. Rebuilding the scalar store here drops that
  // dimension from the pointer and mask while the store value stays full-rank.
  if (shouldDeferScalarPointerBroadcastStore(oldPtr, oldValue)) {
    return rewriter.notifyMatchFailure(
        op, "defer scalar pointer broadcast store to TritonToLinalg");
  }

  MemOpTransformer tf(MemOpTransformer::MemType::store, optimizeDynamicOffset);

  auto newPtr = tf.createNewPtr(oldPtr, loc, rewriter);
  auto newMask = tf.createNewMask(oldMask, loc, rewriter);

  if (!tf.ptrState.shouldLinearize) {
    // no need to rewrite
    return failure();
  }

  if (!newPtr) {
    LLVM_DEBUG({
      InFlightDiagnostic diag =
          emitWarning(loc) << "PtrAnalysis: failed to analyze store pointer.";
    });
    return failure();
  }

  if (!enableMaskFallbackConversion && oldMask && !newMask) {
    LLVM_DEBUG({
      InFlightDiagnostic diag =
          emitWarning(loc) << "MaskAnalysis: failed to analyze store mask.";
    });
    return failure();
  }

  // insert sync_block_lock
  auto lockVar = createSyncBlockLockVar(rewriter, loc);
  if (oldMask && !newMask) {
    rewriter.create<hivm::SyncBlockLockOp>(loc, lockVar);
  }

  auto selectResult =
      tf.materializeImplicitSelect(oldValue, oldMask, oldPtr, loc, rewriter);
  auto reshapeResult =
      tf.materializeImplicitReshape(selectResult, loc, rewriter);
  auto permuteResult =
      tf.materializeImplicitPermute(reshapeResult, loc, rewriter);

  auto storeOp = rewriter.create<triton::StoreOp>(
      loc, newPtr, permuteResult, newMask, op.getBoundaryCheck(), op.getCache(),
      op.getEvict());

  // insert sync_block_unlock
  if (oldMask && !newMask) {
    rewriter.create<hivm::SyncBlockUnlockOp>(loc, lockVar);
  }
  rewriter.eraseOp(op);
  return success();
}

Value MemOpTransformer::materializeImplicitBroadcast(
    Value srcTensor, const Location loc, PatternRewriter &rewriter) {
  SmallVector<int64_t> broadCastIndex;
  SmallVector<int64_t> broadCastShape;
  // The addptr load is already in permuted order; restore broadcast axes
  // in that same order before materializeImplicitPermute applies the inverse.
  for (size_t i = 0; i < ptrState.stateInfo.size(); ++i) {
    size_t id = ptrState.isPermuted && !ptrState.isBlockPtr()
                    ? ptrState.permuteIds[i]
                    : i;
    auto info = ptrState.stateInfo[id];
    if (isZero(info.stride)) {
      broadCastIndex.emplace_back(i);
    }
    auto staticShape = getIntAttr(info.shape);
    if (!staticShape.has_value()) {
      LLVM_DEBUG({
        InFlightDiagnostic diag =
            emitWarning(loc)
            << "PtrAnalysis: dynamic shape is not supported in broadcast\n";
      });
      return srcTensor;
    }
    broadCastShape.emplace_back(staticShape.value());
  }

  if (broadCastIndex.empty())
    return srcTensor;

  // when load is a scalar, we need to use splat to broadcast
  auto srcType = srcTensor.getType();
  if (srcType.isIntOrFloat()) {
    auto broadCastType = RankedTensorType::get(broadCastShape, srcType);
    auto splatOp =
        rewriter.create<triton::SplatOp>(loc, broadCastType, srcTensor);
    return splatOp.getResult();
  }

  auto init = rewriter.create<tensor::EmptyOp>(
      loc, broadCastShape,
      cast<ShapedType>(srcTensor.getType()).getElementType());

  auto broadCastOp = rewriter.create<linalg::BroadcastOp>(loc, srcTensor, init,
                                                          broadCastIndex);

  return broadCastOp->getResult(0);
}

Value MemOpTransformer::materializeImplicitReshape(Value srcTensor,
                                                   const Location loc,
                                                   PatternRewriter &rewriter) {
  if (ptrState.sizes.size() == ptrState.stateInfo.size())
    return srcTensor;
  SmallVector<int64_t> targetShape;
  if (currentType == MemType::load) {
    for (auto size : ptrState.sizes) {
      auto staticShape = getIntAttr(size);
      if (!staticShape.has_value()) {
        LLVM_DEBUG({
          InFlightDiagnostic diag =
              emitWarning(loc)
              << "PtrAnalysis: dynamic shape is not supported in reshape\n";
        });
        return srcTensor;
      }
      targetShape.emplace_back(staticShape.value());
    }
  } else {
    for (auto info : ptrState.stateInfo) {
      auto staticShape = getIntAttr(info.shape);
      if (!staticShape.has_value()) {
        LLVM_DEBUG({
          InFlightDiagnostic diag =
              emitWarning(loc)
              << "PtrAnalysis: dynamic shape is not supported in reshape\n";
        });
        return srcTensor;
      }
      targetShape.emplace_back(staticShape.value());
    }
  }

  auto targetShapeAttr = DenseIntElementsAttr::get(
      RankedTensorType::get({static_cast<int64_t>(targetShape.size())},
                            rewriter.getI64Type()),
      targetShape);
  auto targetShapeType = RankedTensorType::get(
      targetShape, cast<ShapedType>(srcTensor.getType()).getElementType());
  auto targetShapeValue =
      rewriter.create<arith::ConstantOp>(loc, targetShapeAttr);
  auto reshapeOp = rewriter.create<tensor::ReshapeOp>(
      loc, targetShapeType, srcTensor, targetShapeValue);
  return reshapeOp.getResult();
}

Value MemOpTransformer::materializeImplicitSelect(Value srcTensor, Value mask,
                                                  Value other,
                                                  const Location loc,
                                                  PatternRewriter &rewriter) {
  if (!mask || maskState.newMask)
    return srcTensor;
  auto TensorType = cast<RankedTensorType>(srcTensor.getType());
  if (cast<ShapedType>(mask.getType()).getShape() != TensorType.getShape()) {
    LLVM_DEBUG({
      InFlightDiagnostic diag =
          emitWarning(loc) << "MaskAnalysis: mask shape is not same as Value";
    });
    return srcTensor;
  }

  if (currentType == MemType::store) {
    auto loadOp = rewriter.create<triton::LoadOp>(loc, other, nullptr, nullptr,
                                                  ArrayRef<int32_t>(), nullptr);
    other = loadOp.getResult();
  }

  if (!other) {
    auto elementType = TensorType.getElementType();
    auto emptyOp = rewriter.create<tensor::EmptyOp>(loc, TensorType.getShape(),
                                                    elementType);
    other = emptyOp.getResult();
  }
  auto selectOp = rewriter.create<arith::SelectOp>(loc, mask, srcTensor, other);
  return selectOp->getResult(0);
}

Value MemOpTransformer::materializeImplicitPermute(Value srcTensor,
                                                   const Location loc,
                                                   PatternRewriter &rewriter) {
  auto inTy = dyn_cast<RankedTensorType>(srcTensor.getType());
  if (!inTy || !ptrState.isPermuted)
    return srcTensor;

  auto inShape = inTy.getShape();
  auto orderSize = ptrState.sizes.size();
  SmallVector<int32_t> permuteOrder(orderSize);
  for (size_t i = 0; i < orderSize; ++i) {
    if (currentType == MemType::load) {
      if (ptrState.isBlockPtr()) {
        permuteOrder[i] = orderSize - 1 - ptrState.order[i];
      } else {
        permuteOrder[ptrState.permuteIds[i]] = i;
      }
    } else {
      if (ptrState.isBlockPtr()) {
        permuteOrder[i] = ptrState.order[orderSize - 1 - i];
      } else {
        permuteOrder[i] = ptrState.permuteIds[i];
      }
    }
  }
  SmallVector<int64_t> outShape(permuteOrder.size());
  if (inShape.size() != outShape.size()) {
    LLVM_DEBUG({
      InFlightDiagnostic diag =
          emitWarning(loc) << "PtrAnalysis: incompatible shape for permute";
    });
    return srcTensor;
  }

  for (size_t i = 0; i < outShape.size(); ++i) {
    outShape[i] = inShape[permuteOrder[i]];
  }

  auto outTy = RankedTensorType::get(outShape, inTy.getElementType());
  auto transOp =
      rewriter.create<triton::TransOp>(loc, outTy, srcTensor, permuteOrder);
  return transOp.getResult();
}

Value MemOpTransformer::createNewPtr(Value oldPtr, const Location loc,
                                     PatternRewriter &rewriter,
                                     bool enableExpandedRemainder) {
  TritonToStructured::PtrAnalysis ptrAnalysis(optimizeDynamicOffset);
  if (enableExpandedRemainder)
    ptrAnalysis.seedExpandedRemainder(oldPtr, loc, rewriter);

  LLVM_DEBUG({
    llvm::dbgs() << "----------------------------------------------\n";
    llvm::dbgs() << "PtrAnalysis: analyzing load/store's ptr.\n";
  });

  if (ptrAnalysis.visitOperand(oldPtr, ptrState, loc, rewriter).failed()) {
    ptrState.shouldLinearize = false;
    LLVM_DEBUG({
      InFlightDiagnostic diag =
          emitWarning(loc) << "PtranAlysis: failed to analyze load/store ptr.";
    });
    return oldPtr;
  }

  // compute missing strides
  // if stateinfo.shape is 1 and sizes[dimIndex] is 1,
  // then the stride is the accumulated size of all dimensions on the right side
  // ie. for shape [1, 128], sizes [1, 128], originally stride is [0, 1],
  // after normalization, stride is [128, 1]
  OpFoldResult maxStride = rewriter.getIndexAttr(1);
  for (auto it = ptrState.stateInfo.rbegin(); it != ptrState.stateInfo.rend();
       ++it) {
    if (TritonToStructured::isOne(it->shape) && isZero(it->stride)) {
      it->stride = maxStride;
    }
    maxStride = maxOpFoldResult(maxStride, it->stride, loc, rewriter);
  }

  for (auto it = ptrState.stateInfo.rbegin(); it != ptrState.stateInfo.rend();
       ++it) {
    if (isZero(it->stride)) {
      ptrState.shouldLinearize = true;
    }
  }

  ptrState.generateOriginPermuteIds();

  return ptrState.createAddPtrOp(rewriter, loc);
}

Value MemOpTransformer::createNewAddPtr(Value oldPtr, const Location loc,
                                        PatternRewriter &rewriter) {
  TritonToStructured::PtrAnalysis ptrAnalysis(optimizeDynamicOffset,
                                              enableDataTensorOffset);

  LLVM_DEBUG({
    llvm::dbgs() << "----------------------------------------------\n";
    llvm::dbgs() << "PtrAnalysis: analyzing load/store's ptr (implicit "
                    "permute).\n";
  });

  if (ptrAnalysis.visitOperand(oldPtr, ptrState, loc, rewriter).failed()) {
    ptrState.shouldLinearize = false;
    InFlightDiagnostic diag =
        emitWarning(loc) << "PtrAnalysis: failed to analyze load/store ptr.";
    return oldPtr;
  }

  // compute missing strides
  // if stateinfo.shape is 1 and sizes[dimIndex] is 1,
  // then the stride is the accumulated size of all dimensions on the right side
  // ie. for shape [1, 128], sizes [1, 128], originally stride is [0, 1],
  // after normalization, stride is [128, 1]
  OpFoldResult maxStride = rewriter.getIndexAttr(1);
  for (auto it = ptrState.stateInfo.rbegin(); it != ptrState.stateInfo.rend();
       ++it) {
    if (auto strideVal = dyn_cast<Value>(it->stride);
        strideVal && isa<RankedTensorType>(strideVal.getType()))
      continue; // data axis: dynamic stride, not part of the affine layout
    if (TritonToStructured::isOne(it->shape) && isZero(it->stride)) {
      it->stride = maxStride;
    }
    maxStride = maxOpFoldResult(maxStride, it->stride, loc, rewriter);
  }

  ptrState.analyzePermute();
  auto op = ptrState.createAddPtrOp(rewriter, loc);
  if (!op)
    return nullptr;
  return op.getResult();
}

Value MemOpTransformer::createNewTensorPtr(Value oldPtr, const Location loc,
                                           PatternRewriter &rewriter) {
  TritonToStructured::PtrAnalysis ptrAnalysis(optimizeDynamicOffset);
  auto makeTPtrOp = oldPtr.getDefiningOp<triton::MakeTensorPtrOp>();
  if (!makeTPtrOp) {
    InFlightDiagnostic diag = emitWarning(loc)
                              << "PtrAnalysis: load pointer must originate "
                                 "from 'make_tensor_ptr' operation";
    return oldPtr;
  }
  if (ptrAnalysis.visitOperandMakeTensorPtr(makeTPtrOp, ptrState, loc, rewriter)
          .failed()) {
    ptrState.isPermuted = false;
    return oldPtr;
  }
  ptrState.analyzePermute();
  LLVM_DEBUG({
    llvm::dbgs() << "----------------------------------------------\n";
    llvm::dbgs() << "After ptrState.analyzePermute:\n";
    ptrState.dump();
    llvm::dbgs() << "----------------------------------------------\n";
  });
  return ptrState.createMakeTensorPtrOp(rewriter, loc);
}

Value MemOpTransformer::createNewAdvancePtr(Value oldPtr, const Location loc,
                                            PatternRewriter &rewriter) {
  auto advOp = oldPtr.getDefiningOp<triton::AdvanceOp>();
  if (!advOp) {
    emitWarning(loc)
        << "PtrAnalysis: pointer must originate from 'advance' operation";
    return oldPtr;
  }

  Value basePtr = advOp.getPtr();
  if (!basePtr || !basePtr.getDefiningOp<triton::MakeTensorPtrOp>()) {
    emitWarning(loc) << "PtrAnalysis: advance base ptr must originate from "
                        "'make_tensor_ptr' operation";
    return oldPtr;
  }
  auto newBasePtr = createNewTensorPtr(basePtr, loc, rewriter);
  if (!newBasePtr)
    return oldPtr;

  if (!ptrState.isPermuted)
    return oldPtr;
  // Rewrite advance offsets according to the new make_tensor_ptr layout.
  auto oldOffsets = advOp.getOffsets();
  SmallVector<Value> newOffsets;
  size_t rank = ptrState.order.size();
  // iterate reversed safely: i = rank-1, ..., 0
  for (size_t i = rank; i-- > 0;) {
    newOffsets.push_back(oldOffsets[ptrState.order[i]]);
  }
  return rewriter.create<triton::AdvanceOp>(loc, newBasePtr.getType(),
                                            newBasePtr, newOffsets);
}

// Move broadcast axes without reordering the underlying mask data. In sparse
// attention this changes broadcast(valid[None, :]) to broadcast(valid[:,
// None]).
static Value remapBroadcastMask(Value mask, const PtrState &state, Location loc,
                                PatternRewriter &rewriter) {
  auto broadcast = mask.getDefiningOp<triton::BroadcastOp>();
  if (!broadcast || !state.isPermuted || state.dynamicOffsets.empty() ||
      state.isBlockPtr())
    return nullptr;

  auto maskType = cast<RankedTensorType>(mask.getType());
  auto rank = maskType.getRank();
  if (state.sizes.size() != rank || state.stateInfo.size() != rank ||
      state.permuteIds.size() != rank)
    return nullptr;

  // Match createAddPtrOp's shape without splitting or dropping any mask axes.
  for (auto [i, info] : llvm::enumerate(state.stateInfo)) {
    auto extent = getIntAttr(info.shape);
    if (info.dimIndex != i || isZero(info.stride) || !extent ||
        *extent != maskType.getDimSize(i))
      return nullptr;
  }

  Value source = broadcast.getSrc();
  auto sourceType = cast<RankedTensorType>(source.getType());
  SmallVector<int64_t> shape, targetShape;
  size_t nextDataAxis = 0;
  for (size_t id : state.permuteIds) {
    int64_t extent = sourceType.getDimSize(id);
    // Comparing extents alone is insufficient when two data axes have the
    // same size. Their original axis order must be preserved as well.
    if (extent != 1) {
      if (id < nextDataAxis)
        return nullptr;
      nextDataAxis = id + 1;
    }
    shape.push_back(extent);
    targetShape.push_back(maskType.getDimSize(id));
  }

  // Strip explicit singleton insertions so the common vector mask can be
  // expanded directly at its new axis, without even a reshape of the mask.
  Value unexpanded = source;
  while (auto expand = unexpanded.getDefiningOp<triton::ExpandDimsOp>())
    unexpanded = expand.getSrc();
  auto unexpandedType = cast<RankedTensorType>(unexpanded.getType());
  if (llvm::none_of(unexpandedType.getShape(),
                    [](int64_t extent) { return extent == 1; })) {
    source = unexpanded;
    for (auto [i, extent] : llvm::enumerate(shape))
      if (extent == 1)
        source = rewriter.create<triton::ExpandDimsOp>(loc, source, i);
  } else if (sourceType.getShape() != ArrayRef<int64_t>(shape)) {
    // Only singleton axes move; allow_reorder=false preserves element order.
    source = rewriter.create<triton::ReshapeOp>(loc, shape, source,
                                                /*allowReorder=*/false);
  }
  auto targetType =
      RankedTensorType::get(targetShape, maskType.getElementType());
  return rewriter.create<triton::BroadcastOp>(loc, targetType, source);
}

Value MemOpTransformer::createNewMask(Value oldMask, const Location loc,
                                      PatternRewriter &rewriter) {
  if (!oldMask)
    return nullptr;

  LLVM_DEBUG({
    llvm::dbgs() << "----------------------------------------------\n";
    llvm::dbgs() << "MaskAnalysis: analyzing load/store mask.\n";
  });

  if (maskState.analysisMask(oldMask).failed()) {
    if (enableDataTensorOffset) {
      if (auto newMask = remapBroadcastMask(oldMask, ptrState, loc, rewriter)) {
        // This mask is opaque: discard incomplete affine analysis, but record
        // that it has been rebuilt. The implicit-permute load remaps other.
        maskState = {};
        maskState.newMask = newMask;
        return newMask;
      }
      // FIXME: Handle unanalyzable masks that are not broadcasts, or whose data
      // axes would need reordering. Keep the original load until these cases
      // can be supported without inserting a mask transpose.
    }
    LLVM_DEBUG({
      llvm::dbgs() << "----------------------------------------------\n";
      llvm::dbgs() << "MaskAnalysis: no mask or failed to analyze mask.\n";
      llvm::dbgs() << "oldMask:" << oldMask << "\n";
      maskState.dump();
      llvm::dbgs() << "----------------------------------------------\n";
    });
    LLVM_DEBUG(
        {
          InFlightDiagnostic diag =
              emitWarning(loc)
              << "MaskAnalysis: failed to analyze load/store mask.";
        });
    return nullptr;
  }

  SmallVector<TritonToStructured::dimInfo> newMaskInfo;
  auto itPtr = ptrState.stateInfo.begin();
  auto itMask = maskState.stateInfo.begin();

  // match and create new mask info
  while (itPtr != ptrState.stateInfo.end() &&
         itMask != maskState.stateInfo.end()) {
    // ptr'shape must be multiple of mask'shape or vice versa
    if (!isMultiple(itMask->shape, itPtr->shape)) {
      LLVM_DEBUG({
        InFlightDiagnostic diag =
            emitWarning(loc)
            << "MaskAnalysis: incompatible shapes between ptr and mask.";
        llvm::dbgs() << "----------------------------------------------\n";
        ptrState.dump();
        llvm::dbgs() << "oldMask:" << oldMask << "\n";
        maskState.dump();
        llvm::dbgs() << "----------------------------------------------\n";
      });
      return nullptr;
    }

    auto newShape = minOpFoldResult(itMask->shape, itPtr->shape, loc, rewriter);
    if (isLess(newShape, itMask->shape) && !itMask->hasBroadCast) {
      LLVM_DEBUG({
        InFlightDiagnostic diag =
            emitWarning(loc)
            << "MaskAnalysis: the mask shape is incompatible with ptr shape.";
      });
      return nullptr;
    }

    TritonToStructured::dimInfo newInfo(itMask->offset, newShape,
                                        itMask->dimIndex, itMask->hasBroadCast,
                                        itMask->currentType, itMask->rhs);

    // Keep the full axis list until permuteIds has been applied.
    if (ptrState.isPermuted || !isZero(itPtr->stride)) {
      newMaskInfo.emplace_back(newInfo);
    }

    ++itPtr;
    if (isEqual(itMask->shape, newShape)) {
      ++itMask;
    }
  }

  if (itPtr != ptrState.stateInfo.end() ||
      itMask != maskState.stateInfo.end()) {
    LLVM_DEBUG({
      llvm::dbgs() << "----------------------------------------------\n";
      llvm::dbgs() << "MaskAnalysis: failed to apply permute on mask.\n";
      ptrState.dump();
      llvm::dbgs() << "oldMask:" << oldMask << "\n";
      maskState.dump();
      llvm::dbgs() << "----------------------------------------------\n";
    });
    LLVM_DEBUG({
      InFlightDiagnostic diag = emitWarning(loc)
                                << "MaskAnalysis: incompatible number of "
                                   "dimensions between ptr and mask.";
    });
    return nullptr;
  }

  maskState.stateInfo = newMaskInfo;

  if (ptrState.isPermuted && !canApplyPermuteOnMask()) {
    LLVM_DEBUG({
      llvm::dbgs() << "----------------------------------------------\n";
      llvm::dbgs() << "MaskAnalysis: failed to apply permute on mask.\n";
      ptrState.dump();
      llvm::dbgs() << "oldMask:" << oldMask << "\n";
      maskState.dump();
      llvm::dbgs() << "----------------------------------------------\n";
      InFlightDiagnostic diag =
          emitWarning(loc) << "MaskAnalysis: failed to apply permute on mask.";
    });
    return nullptr;
  }

  LLVM_DEBUG({
    llvm::dbgs() << "After matching MaskState: \n";
    for (auto info : newMaskInfo) {
      info.dump();
    }
    llvm::dbgs() << "----------------------------------------------\n";
  });

  auto newMask = maskState.createNewMask(loc, rewriter);
  return newMask;
}

static Value remapSplatOther(Value other, RankedTensorType targetType,
                             Location loc, PatternRewriter &rewriter) {
  if (auto splat = other.getDefiningOp<triton::SplatOp>())
    return rewriter.create<triton::SplatOp>(loc, targetType, splat.getSrc());
  if (auto constant = other.getDefiningOp<arith::ConstantOp>()) {
    auto value = dyn_cast<DenseElementsAttr>(constant.getValue());
    if (value && value.isSplat()) {
      return rewriter.create<arith::ConstantOp>(loc,
                                                value.resizeSplat(targetType));
    }
  }
  return nullptr;
}

Value MemOpTransformer::createNewOther(Value oldOther, const Location loc,
                                       PatternRewriter &rewriter) {
  if (!oldOther || !maskState.newMask)
    return nullptr;

  if (ptrState.isPermuted) {
    auto maskType = dyn_cast<RankedTensorType>(maskState.newMask.getType());
    if (!maskType || !canApplyPermuteOnOther(oldOther))
      return nullptr;
    auto targetType = maskType.clone(getElementTypeOrSelf(oldOther.getType()));
    return remapSplatOther(oldOther, targetType, loc, rewriter);
  }

  auto ptrType = dyn_cast<triton::PointerType>(ptrState.source.getType());
  if (!ptrType) {
    LLVM_DEBUG(
        {
          InFlightDiagnostic diag =
              emitWarning(loc)
              << "PtrAnalysis: source of ptrState is not a pointer type.";
        });
    return nullptr;
  }
  Type elementType = ptrType.getPointeeType();

  SmallVector<int64_t> targetShape;
  for (auto info : maskState.stateInfo) {
    auto staticShape = getIntAttr(info.shape);
    if (!staticShape.has_value()) {
      LLVM_DEBUG({
        InFlightDiagnostic diag =
            emitWarning(loc)
            << "MaskAnalysis: dynamic shape is not supported in reshape\n";
      });
      return oldOther;
    }
    targetShape.emplace_back(staticShape.value());
  }
  auto targetShapeAttr = DenseIntElementsAttr::get(
      RankedTensorType::get({static_cast<int64_t>(targetShape.size())},
                            rewriter.getI64Type()),
      targetShape);
  auto targetShapeType = RankedTensorType::get(targetShape, elementType);
  auto targetShapeValue =
      rewriter.create<arith::ConstantOp>(loc, targetShapeAttr);

  auto reshapeOp = rewriter.create<tensor::ReshapeOp>(
      loc, targetShapeType, oldOther, targetShapeValue);

  return reshapeOp.getResult();
}

// Remap boundary_check for block ptr implicit permute.
// Formula
// - newAxis = rank - 1 - position(oldAxis in ptrState.order)
// Rules implemented
// - ptrState.order records original axes in memory-priority order.
// - createMakeTensorPtrOp rebuilds the new block ptr from
// reverse(ptrState.order),
//   so the rebuilt ptr is canonicalized to descending order [rank-1, ..., 0].
// - So each old boundary_check axis must be translated into the axis index
//   of the rewritten block ptr before creating the new load/store.
// Examples
// - order=[1,0], boundary_check=[0] => [0]
// - order=[0,1], boundary_check=[0,1] => [1,0]
// - order=[2,0,1], boundary_check=[0,2] => [1,2]
SmallVector<int32_t>
MemOpTransformer::getBoundaryCheck(ArrayRef<int32_t> oldBoundaryCheck) const {
  SmallVector<int32_t> newBoundaryCheck(oldBoundaryCheck.begin(),
                                        oldBoundaryCheck.end());
  if (!ptrState.isPermuted || !ptrState.isBlockPtr() ||
      newBoundaryCheck.empty()) {
    return newBoundaryCheck;
  }

  int32_t rank = static_cast<int32_t>(ptrState.order.size());
  for (auto &boundaryAxis : newBoundaryCheck) {
    auto pos = llvm::find(ptrState.order, static_cast<size_t>(boundaryAxis));
    if (pos == ptrState.order.end()) {
      continue;
    }
    boundaryAxis =
        rank - 1 -
        static_cast<int32_t>(std::distance(ptrState.order.begin(), pos));
  }
  return newBoundaryCheck;
}

bool MemOpTransformer::canApplyPermuteOnMask() {
  if (!ptrState.isPermuted || maskState.isEmpty()) {
    return true;
  }
  if (ptrState.permuteIds.size() != maskState.stateInfo.size()) {
    return false;
  }
  SmallVector<TritonToStructured::dimInfo> newMaskInfo;
  for (auto id : ptrState.permuteIds) {
    if (isZero(ptrState.stateInfo[id].stride)) {
      // Repeated addresses alone do not imply a broadcast mask.
      if (!maskState.stateInfo[id].hasBroadCast)
        return false;
      continue;
    }
    newMaskInfo.push_back(maskState.stateInfo[id]);
  }
  maskState.stateInfo = newMaskInfo;
  return true;
}

bool MemOpTransformer::canApplyPermuteOnOther(Value other) {
  if (!ptrState.isPermuted) {
    return true;
  }
  if (other.getDefiningOp<triton::SplatOp>())
    return true;
  if (auto constant = other.getDefiningOp<arith::ConstantOp>()) {
    auto value = dyn_cast<DenseElementsAttr>(constant.getValue());
    return value && value.isSplat();
  }
  return false;
}

hivm::CreateSyncBlockLockOp createSyncBlockLockVar(OpBuilder &builder,
                                                   Location loc) {
  SmallVector<int64_t> shape = {1};
  auto elementType = builder.getI64Type();
  Type memrefType = MemRefType::get(shape, elementType);

  auto createSyncBlockLockOp =
      builder.create<hivm::CreateSyncBlockLockOp>(loc, memrefType, Value());
  return createSyncBlockLockOp;
}
} // namespace MemOpConverter
