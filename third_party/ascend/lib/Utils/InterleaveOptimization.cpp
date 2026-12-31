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

#include "ascend/include/Utils/InterleaveOptimization.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"
#include <cassert>
#include <functional>
#include <limits>
#include <optional>
#include <utility>

namespace mlir {
namespace triton {
namespace {
enum class IndexMode { Even, Odd };

// Both lanes use the same allocation. Keep its memory space and the outer
// pitches, and use the normalized offset of the first element in the pair.
static MemRefType expandInterleaveMemRefType(MemRefType originType,
                                             OpFoldResult castOffset) {
  SmallVector<int64_t> shape(originType.getShape());
  shape.back() *= 2;
  auto strides = originType.getStridesAndOffset().first;
  strides.back() = 1;
  // An SSA offset stays dynamic in the type, including a negative constant.
  int64_t offset = isa<Attribute>(castOffset) ? *getConstantIntValue(castOffset)
                                              : ShapedType::kDynamic;
  auto layout =
      StridedLayoutAttr::get(originType.getContext(), offset, strides);
  return MemRefType::get(shape, originType.getElementType(), layout,
                         originType.getMemorySpace());
}

// The last dimension of an interleaved view has stride 2.  The address can be
// expressed as an arbitrary base plus a lane selector (0 for even, 1 for odd):
//
//   base + 2 * lane + {0, 1}
//
// The base is allowed to contain static and dynamic offsets.  In particular,
// a constant such as the RoPE region offset (+64) is part of the base, not an
// odd-lane marker.  Keep the analysis side-effect free so callers can safely
// return failure and use the normal lowering path.
struct InterleaveOffsetInfo {
  SmallVector<Value> baseTerms;
  int64_t baseConstant = 0;
  IndexMode indexMode = IndexMode::Even;
  // Reuse the original SSA base whenever the outermost +1 unambiguously
  // selects the odd lane. This preserves the existing offset def-use chain
  // instead of recreating an equivalent arithmetic expression during type
  // conversion.
  std::optional<OpFoldResult> materializedBaseOffset;
};

static bool addStaticOffset(int64_t offset, int64_t &sum) {
  if ((offset > 0 && sum > std::numeric_limits<int64_t>::max() - offset) ||
      (offset < 0 && sum < std::numeric_limits<int64_t>::min() - offset))
    return false;
  sum += offset;
  return true;
}

static bool collectInterleaveOffsetTerms(OpFoldResult offset,
                                         SmallVectorImpl<Value> &baseTerms,
                                         int64_t &staticOffset) {
  if (auto constant = getConstantIntValue(offset))
    return addStaticOffset(constant.value(), staticOffset);

  auto value = llvm::dyn_cast<Value>(offset);
  if (!value)
    return false;

  if (auto addOp = value.getDefiningOp<arith::AddIOp>()) {
    return collectInterleaveOffsetTerms(addOp.getLhs(), baseTerms,
                                        staticOffset) &&
           collectInterleaveOffsetTerms(addOp.getRhs(), baseTerms,
                                        staticOffset);
  }

  // The expression below this value is an opaque base term.  Do not recurse
  // into it: a constant in a multiply/addptr/base-address subgraph is not a
  // lane selector.
  baseTerms.push_back(value);
  return true;
}

static FailureOr<InterleaveOffsetInfo>
normalizeInterleaveOffset(OpFoldResult originOffset) {
  InterleaveOffsetInfo result;
  int64_t staticOffset = 0;
  if (!collectInterleaveOffsetTerms(originOffset, result.baseTerms,
                                    staticOffset))
    return failure();

  for (Value term : result.baseTerms) {
    if (!isa<IndexType>(term.getType()))
      return failure();
  }

  // Keep the base pair-aligned relative to the original view.  This also
  // handles folded offsets such as +65 (base +64, odd lane).
  int64_t laneOffset = staticOffset % 2;
  if (laneOffset < 0)
    laneOffset += 2;
  result.baseConstant = staticOffset - laneOffset;
  result.indexMode = laneOffset == 0 ? IndexMode::Even : IndexMode::Odd;

  if (auto value = llvm::dyn_cast<Value>(originOffset)) {
    Value base = value;
    if (result.indexMode == IndexMode::Odd) {
      auto addOp = value.getDefiningOp<arith::AddIOp>();
      if (addOp) {
        if (auto lhsConstant = getConstantIntValue(addOp.getLhs());
            lhsConstant && lhsConstant.value() == 1) {
          base = addOp.getRhs();
          result.materializedBaseOffset = base;
        } else if (auto rhsConstant = getConstantIntValue(addOp.getRhs());
                   rhsConstant && rhsConstant.value() == 1) {
          base = addOp.getLhs();
          result.materializedBaseOffset = base;
        }
      }
    } else {
      result.materializedBaseOffset = base;
    }
  }
  return result;
}

static bool hasEquivalentInterleaveBase(const InterleaveOffsetInfo &lhs,
                                        const InterleaveOffsetInfo &rhs) {
  if (lhs.baseConstant != rhs.baseConstant ||
      lhs.baseTerms.size() != rhs.baseTerms.size())
    return false;

  // Addition is commutative.  Compare the opaque terms as a multiset so that
  // equivalent add trees with a different operand order remain optimizable.
  SmallVector<bool> matched(rhs.baseTerms.size(), false);
  for (Value lhsTerm : lhs.baseTerms) {
    bool found = false;
    for (auto [index, rhsTerm] : llvm::enumerate(rhs.baseTerms)) {
      if (!matched[index] && lhsTerm == rhsTerm) {
        matched[index] = true;
        found = true;
        break;
      }
    }
    if (!found)
      return false;
  }
  return true;
}

static OpFoldResult
materializeInterleaveBaseOffset(const InterleaveOffsetInfo &offsetInfo,
                                OpBuilder &builder, Location loc) {
  if (offsetInfo.materializedBaseOffset)
    return *offsetInfo.materializedBaseOffset;
  if (offsetInfo.baseTerms.empty()) {
    // Match MemoryView: a pointer into an allocation may reach earlier
    // elements, but reinterpret_cast rejects a negative static offset.
    if (offsetInfo.baseConstant < 0)
      return builder
          .create<arith::ConstantIndexOp>(loc, offsetInfo.baseConstant)
          .getResult();
    return builder.getIndexAttr(offsetInfo.baseConstant);
  }

  Value base = offsetInfo.baseTerms.front();
  for (Value term : llvm::drop_begin(offsetInfo.baseTerms))
    base = builder.create<arith::AddIOp>(loc, base, term);

  if (offsetInfo.baseConstant != 0) {
    Value constant = builder.create<arith::ConstantOp>(
        loc, builder.getIndexAttr(offsetInfo.baseConstant));
    base = builder.create<arith::AddIOp>(loc, base, constant);
  }
  return base;
}

} // namespace

LogicalResult
InterleaveStatusOptimization(SmallVector<Operation *> materializeVec) {
  OpBuilder builder(materializeVec[1]);
  auto loc = materializeVec[1]->getLoc();

  auto firstReinterpretCastOp =
      llvm::dyn_cast<bufferization::MaterializeInDestinationOp>(
          materializeVec[0])
          .getDest()
          .getDefiningOp<memref::ReinterpretCastOp>();
  auto secondReinterpretCastOp =
      llvm::dyn_cast<bufferization::MaterializeInDestinationOp>(
          materializeVec[1])
          .getDest()
          .getDefiningOp<memref::ReinterpretCastOp>();

  assert(firstReinterpretCastOp && secondReinterpretCastOp);
  // Judge whether two `ReinterpretCastOp` shape satisfy interleave state
  // a. both size are equal
  if (!isEqualConstantIntOrValueArray(
          firstReinterpretCastOp.getConstifiedMixedSizes(),
          secondReinterpretCastOp.getConstifiedMixedSizes())) {
    return failure();
  }
  // b. both strides are equal
  if (!isEqualConstantIntOrValueArray(
          firstReinterpretCastOp.getConstifiedMixedStrides(),
          secondReinterpretCastOp.getConstifiedMixedStrides())) {
    return failure();
  }
  // c. both offsets should satisfy tricky rule
  auto firstOriginCastOffset =
      firstReinterpretCastOp.getConstifiedMixedOffset();
  auto secondOriginCastOffset =
      secondReinterpretCastOp.getConstifiedMixedOffset();
  auto firstOffsetInfo = normalizeInterleaveOffset(firstOriginCastOffset);
  auto secondOffsetInfo = normalizeInterleaveOffset(secondOriginCastOffset);
  if (failed(firstOffsetInfo) || failed(secondOffsetInfo) ||
      !hasEquivalentInterleaveBase(*firstOffsetInfo, *secondOffsetInfo) ||
      firstOffsetInfo->indexMode == secondOffsetInfo->indexMode)
    return failure();

  std::pair<IndexMode, IndexMode> indexModeRecord = {
      firstOffsetInfo->indexMode, secondOffsetInfo->indexMode};
  OpFoldResult newCastOffset =
      materializeInterleaveBaseOffset(*firstOffsetInfo, builder, loc);

  // Create new op
  // 1. Get new destination memref type
  auto dstType = expandInterleaveMemRefType(firstReinterpretCastOp.getType(),
                                            newCastOffset);

  // 2. New tensor::EmptyOp
  auto emptyTensor = builder.create<tensor::EmptyOp>(loc, dstType.getShape(),
                                                     dstType.getElementType());

  // 3. New insert_slice from materialization source into new empty tensor
  SmallVector<OpFoldResult> insertOffsets(dstType.getRank(),
                                          builder.getIndexAttr(0));
  SmallVector<OpFoldResult> insertStrides(dstType.getRank(),
                                          builder.getIndexAttr(1));
  SmallVector<OpFoldResult> insertSizes = llvm::to_vector(
      llvm::map_range(dstType.getShape(), [&](int64_t dim) -> OpFoldResult {
        return builder.getIndexAttr(dim);
      }));
  insertStrides.back() = builder.getIndexAttr(2);
  insertSizes.back() = builder.getIndexAttr(dstType.getShape().back() / 2);
  if (indexModeRecord.first == IndexMode::Odd) {
    insertOffsets.back() = builder.getIndexAttr(1);
  } else {
    insertOffsets.back() = builder.getIndexAttr(0);
  }
  auto insertFirst = builder.create<tensor::InsertSliceOp>(
      loc,
      llvm::dyn_cast<bufferization::MaterializeInDestinationOp>(
          materializeVec[0])
          .getSource(),
      emptyTensor.getResult(), insertOffsets, insertSizes, insertStrides);

  if (indexModeRecord.second == IndexMode::Odd) {
    insertOffsets.back() = builder.getIndexAttr(1);
  } else {
    insertOffsets.back() = builder.getIndexAttr(0);
  }
  auto insertSecond = builder.create<tensor::InsertSliceOp>(
      loc,
      llvm::dyn_cast<bufferization::MaterializeInDestinationOp>(
          materializeVec[1])
          .getSource(),
      insertFirst.getResult(), insertOffsets, insertSizes, insertStrides);

  // 4. Reinterpret_cast block arg
  auto newCastSize = firstReinterpretCastOp.getConstifiedMixedSizes();
  auto newCastStride = firstReinterpretCastOp.getConstifiedMixedStrides();
  newCastSize.back() = builder.getIndexAttr(dstType.getShape().back());
  newCastStride.back() = builder.getIndexAttr(1);
  auto newCastOp = builder.create<memref::ReinterpretCastOp>(
      loc, dstType, firstReinterpretCastOp.getViewSource(), newCastOffset,
      newCastSize, newCastStride);

  // 5. Create new bufferization::MaterializeInDestinationOp
  auto newStoreOp = builder.create<bufferization::MaterializeInDestinationOp>(
      loc, insertSecond.getResult(), newCastOp.getResult());
  // Setting writable is necessary as dst is memref type
  newStoreOp.setWritable(true);
  newStoreOp->setDiscardableAttrs(
      materializeVec[0]->getDiscardableAttrDictionary());

  // 6. Erase origin materialization
  materializeVec[0]->erase();
  materializeVec[1]->erase();

  return success();
}

LogicalResult
InterleaveStatusWithMaskOptimization(SmallVector<Operation *> materializeVec) {
  OpBuilder builder(materializeVec[1]);

  auto firstSubviewOpOfReCast =
      llvm::dyn_cast<bufferization::MaterializeInDestinationOp>(
          materializeVec[0])
          .getDest()
          .getDefiningOp<memref::SubViewOp>();
  auto firstSrcExtractSlice =
      llvm::dyn_cast<bufferization::MaterializeInDestinationOp>(
          materializeVec[0])
          .getSource()
          .getDefiningOp<tensor::ExtractSliceOp>();
  auto firstReinterpretCastOp = firstSubviewOpOfReCast.getSource()
                                    .getDefiningOp<memref::ReinterpretCastOp>();

  auto secondSubviewOpOfReCast =
      llvm::dyn_cast<bufferization::MaterializeInDestinationOp>(
          materializeVec[1])
          .getDest()
          .getDefiningOp<memref::SubViewOp>();
  auto secondSrcExtractSlice =
      llvm::dyn_cast<bufferization::MaterializeInDestinationOp>(
          materializeVec[1])
          .getSource()
          .getDefiningOp<tensor::ExtractSliceOp>();
  auto secondReinterpretCastOp =
      secondSubviewOpOfReCast.getSource()
          .getDefiningOp<memref::ReinterpretCastOp>();

  // 1. Both source shapes of subview and extract_slice are equal
  if (firstSubviewOpOfReCast.getSourceType().getShape() !=
      firstSrcExtractSlice.getSourceType().getShape())
    return failure();
  if (secondSubviewOpOfReCast.getSourceType().getShape() !=
      secondSrcExtractSlice.getSourceType().getShape())
    return failure();
  if (firstSubviewOpOfReCast.getSourceType().getShape() !=
      secondSubviewOpOfReCast.getSourceType().getShape())
    return failure();

  // 2. both mask state are equal
  std::function<bool(OpFoldResult, OpFoldResult)> cmpFunc =
      mlir::isEqualConstantIntOrValue;
  if (!mlir::detail::sameOffsetsSizesAndStrides(firstSubviewOpOfReCast,
                                                firstSrcExtractSlice, cmpFunc))
    return failure();
  if (!mlir::detail::sameOffsetsSizesAndStrides(secondSubviewOpOfReCast,
                                                secondSrcExtractSlice, cmpFunc))
    return failure();
  if (!mlir::detail::sameOffsetsSizesAndStrides(
          firstSubviewOpOfReCast, secondSubviewOpOfReCast, cmpFunc))
    return failure();

  // Lane i occupies [2*i, 2*i+2) in the interleaved tensor and view.
  // Only consecutive pairs form one interval. Reject dynamic intervals
  // before creating any IR and leave the outer mask dimensions unchanged.
  auto extractOffsets = firstSrcExtractSlice.getMixedOffsets();
  auto extractSizes = firstSrcExtractSlice.getMixedSizes();
  auto extractStrides = firstSrcExtractSlice.getMixedStrides();
  auto start = getConstantIntValue(extractOffsets.back());
  auto length = getConstantIntValue(extractSizes.back());
  if (!start || !length || !isConstantIntValue(extractStrides.back(), 1))
    return failure();
  extractOffsets.back() = builder.getIndexAttr(2 * *start);
  extractSizes.back() = builder.getIndexAttr(2 * *length);

  // 3. Still judge whether two `ReinterpretCastOp` shape satisfy request
  // a. both size are equal
  if (!isEqualConstantIntOrValueArray(
          firstReinterpretCastOp.getConstifiedMixedSizes(),
          secondReinterpretCastOp.getConstifiedMixedSizes()))
    return failure();
  // b. both strides are equal
  if (!isEqualConstantIntOrValueArray(
          firstReinterpretCastOp.getConstifiedMixedStrides(),
          secondReinterpretCastOp.getConstifiedMixedStrides()))
    return failure();
  // c. both offsets should satisfy tricky rule
  auto firstOriginCastOffset =
      firstReinterpretCastOp.getConstifiedMixedOffset();
  auto secondOriginCastOffset =
      secondReinterpretCastOp.getConstifiedMixedOffset();
  auto firstOffsetInfo = normalizeInterleaveOffset(firstOriginCastOffset);
  auto secondOffsetInfo = normalizeInterleaveOffset(secondOriginCastOffset);
  if (failed(firstOffsetInfo) || failed(secondOffsetInfo) ||
      !hasEquivalentInterleaveBase(*firstOffsetInfo, *secondOffsetInfo) ||
      firstOffsetInfo->indexMode == secondOffsetInfo->indexMode)
    return failure();

  std::pair<IndexMode, IndexMode> indexModeRecord = {
      firstOffsetInfo->indexMode, secondOffsetInfo->indexMode};
  auto loc = materializeVec[1]->getLoc();
  OpFoldResult newCastOffset =
      materializeInterleaveBaseOffset(*firstOffsetInfo, builder, loc);

  // Create new op
  // 1. Get new destination memref type
  auto dstType = expandInterleaveMemRefType(firstReinterpretCastOp.getType(),
                                            newCastOffset);

  // 2. New tensor::EmptyOp
  auto emptyTensor = builder.create<tensor::EmptyOp>(loc, dstType.getShape(),
                                                     dstType.getElementType());

  // 3. New insert_slice from extract_slice source into new empty tensor
  SmallVector<OpFoldResult> insertOffsets(dstType.getRank(),
                                          builder.getIndexAttr(0));
  SmallVector<OpFoldResult> insertStrides(dstType.getRank(),
                                          builder.getIndexAttr(1));
  SmallVector<OpFoldResult> insertSizes = llvm::to_vector(
      llvm::map_range(dstType.getShape(), [&](int64_t dim) -> OpFoldResult {
        return builder.getIndexAttr(dim);
      }));
  insertStrides.back() = builder.getIndexAttr(2);
  insertSizes.back() = builder.getIndexAttr(dstType.getShape().back() / 2);
  if (indexModeRecord.first == IndexMode::Odd) {
    insertOffsets.back() = builder.getIndexAttr(1);
  } else {
    insertOffsets.back() = builder.getIndexAttr(0);
  }
  auto insertFirst = builder.create<tensor::InsertSliceOp>(
      loc, firstSrcExtractSlice.getSource(), emptyTensor.getResult(),
      insertOffsets, insertSizes, insertStrides);

  if (indexModeRecord.second == IndexMode::Odd) {
    insertOffsets.back() = builder.getIndexAttr(1);
  } else {
    insertOffsets.back() = builder.getIndexAttr(0);
  }
  auto insertSecond = builder.create<tensor::InsertSliceOp>(
      loc, secondSrcExtractSlice.getSource(), insertFirst.getResult(),
      insertOffsets, insertSizes, insertStrides);

  // 4. To enable store with mask, create new extract_slice
  auto newSrcExtractSlice = builder.create<tensor::ExtractSliceOp>(
      loc, insertSecond.getResult(), extractOffsets, extractSizes,
      extractStrides);

  // 5. Reinterpret_cast block arg
  auto newCastSize = firstReinterpretCastOp.getConstifiedMixedSizes();
  auto newCastStride = firstReinterpretCastOp.getConstifiedMixedStrides();
  newCastSize.back() = builder.getIndexAttr(dstType.getShape().back());
  newCastStride.back() = builder.getIndexAttr(1);
  auto newCastOp = builder.create<memref::ReinterpretCastOp>(
      loc, dstType, firstReinterpretCastOp.getViewSource(), newCastOffset,
      newCastSize, newCastStride);

  // 6. Create new memref::SubViewOp of above new reinterpret_cast
  // Here could reuse shape info of new extract_slice
  auto dstSubviewType = memref::SubViewOp::inferResultType(
      dstType, extractOffsets, extractSizes, extractStrides);
  auto newSubviewOpOfReCast = builder.create<memref::SubViewOp>(
      loc, llvm::cast<MemRefType>(dstSubviewType), newCastOp, extractOffsets,
      extractSizes, extractStrides);

  // 7. Create new bufferization::MaterializeInDestinationOp
  auto newStoreOp = builder.create<bufferization::MaterializeInDestinationOp>(
      loc, newSrcExtractSlice.getResult(), newSubviewOpOfReCast.getResult());
  // Setting writable is necessary as dst is memref type
  newStoreOp.setWritable(true);
  newStoreOp->setDiscardableAttrs(
      materializeVec[0]->getDiscardableAttrDictionary());

  // 8. Erase origin operation
  materializeVec[0]->erase();
  materializeVec[1]->erase();
  if (firstSubviewOpOfReCast->use_empty()) {
    firstSubviewOpOfReCast->erase();
  }
  // CSE can share the source slice when both lanes store the same value.
  if (firstSrcExtractSlice != secondSrcExtractSlice &&
      firstSrcExtractSlice->use_empty()) {
    firstSrcExtractSlice->erase();
  }
  if (secondSubviewOpOfReCast->use_empty()) {
    secondSubviewOpOfReCast->erase();
  }
  if (secondSrcExtractSlice->use_empty()) {
    secondSrcExtractSlice->erase();
  }

  return success();
}

} // namespace triton
} // namespace mlir
