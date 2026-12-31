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

#include "TritonToUnstructure/BubbleUpOperation.h"
#include "Utils/Utils.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include <limits>

#define DEBUG_TYPE "triton-bubble-up-operation"

namespace {

// Flattening uses the last dimension as the row stride. The input index is
// row / width for a trailing broadcast and row % width for a leading broadcast.
struct FoldExtractOfReshapedBroadcast : OpRewritePattern<tensor::ExtractOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor::ExtractOp op,
                                PatternRewriter &rewriter) const override {
    auto reshape = op.getTensor().getDefiningOp<tensor::ReshapeOp>();
    if (!reshape || op.getIndices().size() != 1)
      return failure();
    auto broadcast = reshape.getSource().getDefiningOp<linalg::BroadcastOp>();
    if (!broadcast)
      return failure();
    auto dimensions = broadcast.getDimensions();
    bool leadingBroadcast = dimensions == ArrayRef<int64_t>{0};
    if (!leadingBroadcast && dimensions != ArrayRef<int64_t>{1})
      return failure();
    Value input = broadcast.getInput();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!inputType || inputType.getRank() != 1)
      return failure();

    auto matrixType = cast<RankedTensorType>(reshape.getSource().getType());
    if (matrixType.getDimSize(1) == 0)
      return failure();
    Location loc = op.getLoc();
    Value width =
        rewriter.createOrFold<tensor::DimOp>(loc, broadcast.getInit(), 1);
    if (matrixType.isDynamicDim(1)) {
      // An empty broadcast has no valid row. Keep the index arithmetic defined
      // even if an extract from a dynamically empty tensor is speculated.
      Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
      width = rewriter.createOrFold<arith::MaxUIOp>(loc, width, one);
    }
    Value row = op.getIndices().front();
    Value slot = leadingBroadcast
                     ? rewriter.createOrFold<arith::RemUIOp>(loc, row, width)
                     : rewriter.createOrFold<arith::DivUIOp>(loc, row, width);
    auto extract =
        rewriter.create<tensor::ExtractOp>(loc, input, ValueRange{slot});
    extract->setAttrs(op->getAttrs());
    rewriter.replaceOp(op, extract);
    return success();
  }
};

// An index load can feed both scalar lookups and a full-vector mask.
// Propagating a short, trailing broadcast through the latter splits the
// consumers' UB buffers into rows that cannot be padded across the collapse.
// Keep the compact load, including its padding, and expand directly in 1-D.
static void flattenUnalignedIndexBroadcast(tensor::ReshapeOp op) {
  auto result = dyn_cast<RankedTensorType>(op.getResult().getType());
  if (!result || result.getRank() != 1 || !result.hasStaticShape() ||
      !isa<IntegerType>(result.getElementType()))
    return;

  auto broadcast = op.getSource().getDefiningOp<linalg::BroadcastOp>();
  if (!broadcast || broadcast.getDimensions() != ArrayRef<int64_t>{1})
    return;
  Value input = broadcast.getInput();
  auto load = input.getDefiningOp<triton::LoadOp>();
  auto matrix = cast<RankedTensorType>(op.getSource().getType());
  if (!load || matrix.getRank() != 2 || !matrix.hasStaticShape())
    return;

  constexpr int64_t ubAlignBits = 32 * 8;
  int64_t width = matrix.getDimSize(1);
  if (width <= 1 ||
      (width * result.getElementTypeBitWidth()) % ubAlignBits == 0)
    return;

  IRRewriter rewriter(op);
  Location loc = op.getLoc();
  Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  Value size =
      rewriter.create<arith::ConstantIndexOp>(loc, result.getDimSize(0));
  Value group = rewriter.create<arith::ConstantIndexOp>(loc, width);
  Value init = rewriter.create<tensor::EmptyOp>(loc, result.getShape(),
                                                result.getElementType());
  auto loop = rewriter.create<scf::ForOp>(
      loc, zero, size, one, ValueRange{init},
      [&](OpBuilder &b, Location loc, Value i, ValueRange args) {
        Value slot = b.create<arith::DivUIOp>(loc, i, group);
        Value key = b.create<tensor::ExtractOp>(loc, input, ValueRange{slot});
        Value next =
            b.create<tensor::InsertOp>(loc, key, args.front(), ValueRange{i});
        b.create<scf::YieldOp>(loc, next);
      });
  // Treat this expansion like the other scalarized loads so the backend
  // can keep the loop-carried tensor in local memory.
  loop->setAttr("ExtractedLoadOrStore", rewriter.getUnitAttr());
  rewriter.replaceOp(op, loop.getResults());
}

// After scalar lookups have been folded, the vector mask can still use the
// original range quotient and remainder. Signed division truncates toward
// zero, so only reduce these operations when every lane is nonnegative.
static void simplifyRangeMask(arith::DivSIOp op) {
  auto range = op.getLhs().getDefiningOp<triton::MakeRangeOp>();
  if (!range || range.getStartAttr().getInt() < 0)
    return;
  // A paged loop may add its tile offset before the bounds check. Leave
  // address and print expressions for their own scalarization passes.
  auto isComparison = [](Operation *user) { return isa<arith::CmpIOp>(user); };
  for (Operation *user : op->getUsers())
    if (!isComparison(user) && !(isa<arith::AddIOp>(user) &&
                                 llvm::all_of(user->getUsers(), isComparison)))
      return;

  DenseIntElementsAttr divisor;
  if (!matchPattern(op.getRhs(), m_Constant(&divisor)) || !divisor.isSplat())
    return;
  APInt value = divisor.getSplatValue<APInt>();
  if (value.isNegative() || !value.isPowerOf2())
    return;

  IRRewriter rewriter(op);
  auto constant = [&](Location loc, APInt v) {
    return rewriter.create<arith::ConstantOp>(
        loc, DenseIntElementsAttr::get(divisor.getType(), v));
  };
  // Select analysis needs divsi to recognize continuous masks such as
  // base + arange(0, N) / N < bound. Only reduce a paired div/rem.
  bool matchedRemainder = false;
  for (Operation *user : llvm::make_early_inc_range(range->getUsers())) {
    auto rem = dyn_cast<arith::RemSIOp>(user);
    if (!rem || rem.getLhs() != op.getLhs() || rem.getRhs() != op.getRhs())
      continue;
    rewriter.setInsertionPoint(rem);
    rewriter.replaceOpWithNewOp<arith::AndIOp>(
        rem, rem.getLhs(), constant(rem.getLoc(), value - 1));
    matchedRemainder = true;
  }
  if (!matchedRemainder)
    return;

  rewriter.setInsertionPoint(op);
  rewriter.replaceOpWithNewOp<arith::ShRUIOp>(
      op, op.getLhs(), constant(op.getLoc(), APInt(32, value.logBase2())));
}

} // namespace

template <typename ExtractOpTy>
BubbleUpExtract<ExtractOpTy>::BubbleUpExtract(MLIRContext *context,
                                              bool enableAggressiveMode,
                                              bool compileOn91095)
    : OpRewritePattern<ExtractOpTy>(context),
      enableAggressiveMode(enableAggressiveMode),
      compileOn91095(compileOn91095) {}

template <typename ExtractOpTy>
LogicalResult
BubbleUpExtract<ExtractOpTy>::matchAndRewrite(ExtractOpTy op,
                                              PatternRewriter &rewriter) const {
  Value tensorValue;
  if constexpr (std::is_same_v<ExtractOpTy, tensor::ExtractOp>) {
    tensorValue = op.getTensor();
  } else if constexpr (std::is_same_v<ExtractOpTy, tensor::ExtractSliceOp>) {
    tensorValue = op.getSource();
    if (tensorValue.getType() == op.getResult().getType()) {
      rewriter.replaceAllUsesWith(op.getResult(), tensorValue);
      rewriter.eraseOp(op);
      return success();
    }
  } else {
    llvm_unreachable("Unhandled case");
  }
  auto funcOp = op->template getParentOfType<triton::FuncOp>();
  auto parentOp = tensorValue.getDefiningOp();
  auto loc = op.getLoc();

  if (!parentOp || (!enableAggressiveMode && !parentOp->hasOneUse())) {
    return failure();
  }

  // Keep the vector mask attached to discrete memory accesses. Depending on
  // which mask conversion produced the select, the marker is either on the
  // select itself or on the generated load loop that supplies its value.
  if (auto selectOp = dyn_cast<arith::SelectOp>(parentOp);
      selectOp && isa<ShapedType>(selectOp.getCondition().getType())) {
    auto isDiscreteLoadResult = [](Value value) {
      auto forOp = value.getDefiningOp<scf::ForOp>();
      return forOp && forOp->hasAttr("ExtractedLoadOrStore");
    };
    if (selectOp->hasAttr(ConverterUtils::discreteAttrName) ||
        isDiscreteLoadResult(selectOp.getTrueValue()) ||
        isDiscreteLoadResult(selectOp.getFalseValue()))
      return failure();
  }

  LLVM_DEBUG({
    auto &os = llvm::dbgs();
    os << "Before bubble up\n" << op << '\n' << funcOp << "\n";
  });

  if (auto extsiOp = dyn_cast<arith::ExtSIOp>(parentOp)) {
    bubbleUpOperation(op, extsiOp, loc, rewriter);
  } else if (auto addIOp = dyn_cast<arith::AddIOp>(parentOp)) {
    bubbleUpIntBinaryOp(op, addIOp, loc, rewriter);
  } else if (auto subIOp = dyn_cast<arith::SubIOp>(parentOp)) {
    bubbleUpIntBinaryOp(op, subIOp, loc, rewriter);
  } else if (auto mulIOp = dyn_cast<arith::MulIOp>(parentOp)) {
    bubbleUpIntBinaryOp(op, mulIOp, loc, rewriter);
  } else if (auto divSIOp = dyn_cast<arith::DivSIOp>(parentOp)) {
    bubbleUpIntBinaryOp(op, divSIOp, loc, rewriter);
  } else if (auto remSIOp = dyn_cast<arith::RemSIOp>(parentOp)) {
    bubbleUpIntBinaryOp(op, remSIOp, loc, rewriter);
  } else if (auto maxSIOp = dyn_cast<arith::MaxSIOp>(parentOp)) {
    bubbleUpIntBinaryOp(op, maxSIOp, loc, rewriter);
  } else if (auto minSIOp = dyn_cast<arith::MinSIOp>(parentOp)) {
    bubbleUpIntBinaryOp(op, minSIOp, loc, rewriter);
  } else if (auto andIOp = dyn_cast<arith::AndIOp>(parentOp)) {
    bubbleUpIntBinaryOp(op, andIOp, loc, rewriter);
  } else if (auto orIOp = dyn_cast<arith::OrIOp>(parentOp)) {
    bubbleUpIntBinaryOp(op, orIOp, loc, rewriter);
  } else if (auto cmpIOp = dyn_cast<arith::CmpIOp>(parentOp)) {
    bubbleUpOperation(op, cmpIOp, loc, rewriter);
  } else if (auto selectOp = dyn_cast<arith::SelectOp>(parentOp)) {
    bubbleUpOperation(op, selectOp, loc, rewriter);
  } else if (auto truncFOp = dyn_cast<arith::TruncFOp>(parentOp)) {
    bubbleUpOperation(op, truncFOp, loc, rewriter);
  } else if (auto extFOp = dyn_cast<arith::ExtFOp>(parentOp)) {
    // In misaligned scenarios, the vector cast (vcast) that arith.extf
    // lowers to is unsupported and falls back to a scalar cast, which does
    // not support the bf16 data type on non-A5 targets. Bubbling the slice
    // above the extf on a bf16 source (2 bytes/element) can turn an aligned
    // f32 slice into a misaligned bf16 slice, so keep the cast first in that
    // case.
    if (!compileOn91095 && isBf16ExtSliceMisaligned(op, extFOp))
      return failure();
    bubbleUpOperation(op, extFOp, loc, rewriter);
  } else if (auto fpTosiOp = dyn_cast<arith::FPToSIOp>(parentOp)) {
    bubbleUpOperation(op, fpTosiOp, loc, rewriter);
  } else if (auto siTofpOp = dyn_cast<arith::SIToFPOp>(parentOp)) {
    bubbleUpOperation(op, siTofpOp, loc, rewriter);
  } else if (auto clampFOp = dyn_cast<triton::ClampFOp>(parentOp)) {
    bubbleUpOperation(op, clampFOp, loc, rewriter);
  } else if (auto addFOp = dyn_cast<arith::AddFOp>(parentOp)) {
    bubbleUpFloatBinaryOp<arith::AddFOp>(op, addFOp, loc, rewriter);
  } else if (auto subFOp = dyn_cast<arith::SubFOp>(parentOp)) {
    bubbleUpFloatBinaryOp<arith::SubFOp>(op, subFOp, loc, rewriter);
  } else if (auto mulFOp = dyn_cast<arith::MulFOp>(parentOp)) {
    bubbleUpFloatBinaryOp<arith::MulFOp>(op, mulFOp, loc, rewriter);
  } else if (auto divFOp = dyn_cast<arith::DivFOp>(parentOp)) {
    bubbleUpFloatBinaryOp(op, divFOp, loc, rewriter);
  } else if (auto minNumFOp = dyn_cast<arith::MinNumFOp>(parentOp)) {
    bubbleUpFloatBinaryOp<arith::MinNumFOp>(op, minNumFOp, loc, rewriter);
  } else if (auto maxNumFOp = dyn_cast<arith::MaxNumFOp>(parentOp)) {
    bubbleUpFloatBinaryOp<arith::MaxNumFOp>(op, maxNumFOp, loc, rewriter);
  } else if (auto cmpFOp = dyn_cast<arith::CmpFOp>(parentOp)) {
    bubbleUpOperation(op, cmpFOp, loc, rewriter);
  } else if (auto broadCastOp = dyn_cast<triton::BroadcastOp>(parentOp)) {
    bubbleUpOperation(op, broadCastOp, loc, rewriter);
  } else if (auto expandDimsOp = dyn_cast<triton::ExpandDimsOp>(parentOp)) {
    bubbleUpOperation(op, expandDimsOp, loc, rewriter);
  } else if (auto splatOp = dyn_cast<triton::SplatOp>(parentOp)) {
    bubbleUpOperation(op, splatOp, loc, rewriter);
  } else if (auto makeRangeOp = dyn_cast<triton::MakeRangeOp>(parentOp)) {
    if constexpr (std::is_same_v<ExtractOpTy, tensor::ExtractSliceOp>) {
      auto size = getConstantIntValue(op.getMixedSizes()[0]);
      // A new tt.make_range needs a static extent representable by its i32
      // endpoints. Other slices must keep their original extraction.
      if (!size || *size <= 0 || *size > std::numeric_limits<int32_t>::max())
        return failure();
    }
    bubbleUpOperation(op, makeRangeOp, loc, rewriter);
  } else if (auto addPtrOp = dyn_cast<triton::AddPtrOp>(parentOp)) {
    bubbleUpOperation(op, addPtrOp, loc, rewriter);
  } else if (auto floorOp = dyn_cast<math::FloorOp>(parentOp)) {
    bubbleUpOperation(op, floorOp, loc, rewriter);
  } else if (auto ceilOp = dyn_cast<math::CeilOp>(parentOp)) {
    bubbleUpOperation(op, ceilOp, loc, rewriter);
  } else if (auto extractSliceOp = dyn_cast<tensor::ExtractSliceOp>(parentOp)) {
    if constexpr (std::is_same_v<ExtractOpTy, tensor::ExtractOp>) {
      bubbleUpOperation(op, extractSliceOp, loc, rewriter);
    } else {
      return failure();
    }
  } else {
    return failure();
  }
  if (parentOp->use_empty())
    rewriter.eraseOp(parentOp);

  LLVM_DEBUG({
    auto &os = llvm::dbgs();
    os << "After bubble up\n" << funcOp << '\n';
  });

  return success();
}

template <typename ExtractOpTy>
Value BubbleUpExtract<ExtractOpTy>::createExtractOp(
    ExtractOpTy op, Value value, Location loc,
    PatternRewriter &rewriter) const {
  llvm_unreachable("Unhandled extract operation");
}

template <>
Value BubbleUpExtract<tensor::ExtractOp>::createExtractOp(
    tensor::ExtractOp op, Value value, Location loc,
    PatternRewriter &rewriter) const {
  auto extractedOp =
      rewriter.create<tensor::ExtractOp>(loc, value, op.getIndices());
  extractedOp->setAttr(ConverterUtils::discreteAttrName,
                       UnitAttr::get(rewriter.getContext()));
  return extractedOp;
}

template <>
Value BubbleUpExtract<tensor::ExtractSliceOp>::createExtractOp(
    tensor::ExtractSliceOp op, Value value, Location loc,
    PatternRewriter &rewriter) const {
  auto extractedType = getExtractSlicedType(
      op.getMixedSizes(), op.getDroppedDims(), getElementTypeOrSelf(value));
  auto extractedOp = rewriter.create<tensor::ExtractSliceOp>(
      loc, extractedType, value, op.getMixedOffsets(), op.getMixedSizes(),
      op.getMixedStrides());
  extractedOp->setAttr(ConverterUtils::discreteAttrName,
                       UnitAttr::get(rewriter.getContext()));
  return extractedOp;
}

template <typename ExtractOpTy>
bool BubbleUpExtract<ExtractOpTy>::isBf16ExtSliceMisaligned(
    ExtractOpTy op, arith::ExtFOp parentOp) const {
  if constexpr (!std::is_same_v<ExtractOpTy, tensor::ExtractSliceOp>) {
    return false;
  } else {
    auto srcType = dyn_cast<RankedTensorType>(parentOp.getIn().getType());
    if (!srcType || !srcType.getElementType().isBF16())
      return false;
    auto shape = srcType.getShape();
    auto offsets = op.getMixedOffsets();
    if (shape.size() != offsets.size())
      return true;
    // Row-major linear element offset of the slice start within the source.
    int64_t linearOffset = 0;
    int64_t stride = 1;
    for (int64_t i = shape.size() - 1; i >= 0; --i) {
      auto offset = getConstantIntValue(offsets[i]);
      // Skip dynamic offset
      if (!offset)
        return true;
      linearOffset += *offset * stride;
      stride *= shape[i];
    }
    // bf16 is 2 bytes/element: 32-byte aligned if linearOffset % 16 == 0.
    return linearOffset % 16 != 0;
  }
}

template <typename ExtractOpTy>
template <typename BinOpTy>
void BubbleUpExtract<ExtractOpTy>::bubbleUpIntBinaryOp(
    ExtractOpTy op, BinOpTy binOp, Location loc,
    PatternRewriter &rewriter) const {
  auto lhs = createExtractOp(op, binOp.getLhs(), loc, rewriter);
  auto rhs = createExtractOp(op, binOp.getRhs(), loc, rewriter);
  LLVM_DEBUG({
    auto &os = llvm::dbgs();
    os << "Binary\n" << *op << '\n' << binOp << '\n';
  });
  rewriter.replaceOpWithNewOp<BinOpTy>(op, lhs, rhs);
}

template <typename ExtractOpTy>
template <typename BinOpTy>
void BubbleUpExtract<ExtractOpTy>::bubbleUpFloatBinaryOp(
    ExtractOpTy op, BinOpTy binOp, Location loc,
    PatternRewriter &rewriter) const {
  auto lhs = createExtractOp(op, binOp.getLhs(), loc, rewriter);
  auto rhs = createExtractOp(op, binOp.getRhs(), loc, rewriter);
  rewriter.replaceOpWithNewOp<BinOpTy>(op, lhs, rhs);
}

template <typename ExtractOpTy>
void BubbleUpExtract<ExtractOpTy>::bubbleUpOperation(
    ExtractOpTy op, arith::ExtSIOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto in = createExtractOp(op, parentOp.getIn(), loc, rewriter);
  rewriter.replaceOpWithNewOp<arith::ExtSIOp>(op, op.getResult().getType(), in);
}

template <typename ExtractOpTy>
void BubbleUpExtract<ExtractOpTy>::bubbleUpOperation(
    ExtractOpTy op, arith::CmpIOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto lhs = createExtractOp(op, parentOp.getLhs(), loc, rewriter);
  auto rhs = createExtractOp(op, parentOp.getRhs(), loc, rewriter);
  rewriter.replaceOpWithNewOp<arith::CmpIOp>(op, parentOp.getPredicateAttr(),
                                             lhs, rhs);
}

template <typename ExtractOpTy>
void BubbleUpExtract<ExtractOpTy>::bubbleUpOperation(
    ExtractOpTy op, arith::SelectOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  Value condition = parentOp.getCondition();
  if (isa<ShapedType>(condition.getType()))
    condition = createExtractOp(op, condition, loc, rewriter);
  Value trueValue = createExtractOp(op, parentOp.getTrueValue(), loc, rewriter);
  Value falseValue =
      createExtractOp(op, parentOp.getFalseValue(), loc, rewriter);
  rewriter.replaceOpWithNewOp<arith::SelectOp>(op, condition, trueValue,
                                               falseValue);
}

template <>
void BubbleUpExtract<tensor::ExtractOp>::bubbleUpOperation(
    tensor::ExtractOp op, triton::BroadcastOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto src = parentOp.getSrc();
  auto srcShape = cast<RankedTensorType>(src.getType()).getShape();
  SmallVector<Value> newIndices;
  for (const auto &[index, shape] :
       llvm::zip_equal(op.getIndices(), srcShape)) {
    if (shape == 1) {
      newIndices.push_back(
          rewriter.create<arith::ConstantOp>(loc, rewriter.getIndexAttr(0)));
    } else {
      newIndices.push_back(index);
    }
  }
  auto extractedOp = rewriter.create<tensor::ExtractOp>(loc, src, newIndices);
  extractedOp->setAttr(ConverterUtils::discreteAttrName,
                       UnitAttr::get(rewriter.getContext()));
  rewriter.replaceOp(op, extractedOp);
}

template <>
void BubbleUpExtract<tensor::ExtractSliceOp>::bubbleUpOperation(
    tensor::ExtractSliceOp op, triton::BroadcastOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto src = parentOp.getSrc();
  auto srcShape = cast<RankedTensorType>(src.getType()).getShape();
  SmallVector<OpFoldResult> newOffsets;
  SmallVector<OpFoldResult> newSizes;
  bool isScalarLikeSrc = true;
  for (const auto &[offset, size, shape] :
       llvm::zip_equal(op.getMixedOffsets(), op.getMixedSizes(), srcShape)) {
    if (shape == 1) {
      newOffsets.push_back(rewriter.getIndexAttr(0));
      newSizes.push_back(rewriter.getIndexAttr(1));
    } else {
      newOffsets.push_back(offset);
      newSizes.push_back(size);
    }
    if (getConstantIntValue(newSizes.back()).value_or(-1) != 1)
      isScalarLikeSrc = false;
  }
  auto extractedType = getExtractSlicedType(newSizes, op.getDroppedDims(),
                                            getElementTypeOrSelf(src));
  auto extractedOp = rewriter.create<tensor::ExtractSliceOp>(
      loc, extractedType, src, newOffsets, newSizes, op.getMixedStrides());
  extractedOp->setAttr(ConverterUtils::discreteAttrName,
                       UnitAttr::get(rewriter.getContext()));
  if (isScalarLikeSrc) {
    SmallVector<Value> indices(
        extractedType.getRank(),
        rewriter.create<arith::ConstantOp>(loc, rewriter.getIndexAttr(0)));
    auto extractedValue =
        rewriter.create<tensor::ExtractOp>(loc, extractedOp, indices);
    rewriter.replaceOpWithNewOp<triton::SplatOp>(op, op.getResult().getType(),
                                                 extractedValue);
  } else {
    rewriter.replaceOpWithNewOp<triton::BroadcastOp>(
        op, op.getResult().getType(), extractedOp);
  }
}

template <>
void BubbleUpExtract<tensor::ExtractOp>::bubbleUpOperation(
    tensor::ExtractOp op, triton::ExpandDimsOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto src = parentOp.getSrc();
  SmallVector<Value> newIndices;
  for (const auto index : llvm::enumerate(op.getIndices())) {
    if (index.index() != parentOp.getAxis())
      newIndices.push_back(index.value());
  }
  auto extractedOp = rewriter.create<tensor::ExtractOp>(loc, src, newIndices);
  extractedOp->setAttr(ConverterUtils::discreteAttrName,
                       UnitAttr::get(rewriter.getContext()));
  rewriter.replaceOp(op, extractedOp);
}

template <>
void BubbleUpExtract<tensor::ExtractSliceOp>::bubbleUpOperation(
    tensor::ExtractSliceOp op, triton::ExpandDimsOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto src = parentOp.getSrc();
  auto srcShape = cast<RankedTensorType>(src.getType()).getShape();
  auto offsets = op.getMixedOffsets();
  auto sizes = op.getMixedSizes();
  auto strides = op.getMixedStrides();
  auto axis = parentOp.getAxis();
  int64_t axisOffset = 0;
  SmallVector<OpFoldResult> newOffsets;
  SmallVector<OpFoldResult> newSizes;
  SmallVector<OpFoldResult> newStrides;
  auto droppedDim = op.getDroppedDims();
  llvm::SmallBitVector srcDroppedDims;
  for (size_t i = 0; i <= srcShape.size(); i++) {
    if (i != axis) {
      newOffsets.push_back(offsets[i]);
      newSizes.push_back(sizes[i]);
      newStrides.push_back(strides[i]);
      srcDroppedDims.push_back(droppedDim[i]);
      if (i < axis && droppedDim[i])
        axisOffset++;
    }
  }
  auto extractedType =
      getExtractSlicedType(newSizes, srcDroppedDims, getElementTypeOrSelf(src));
  if (extractedType == src.getType()) {
    rewriter.replaceOp(op, src);
  } else {
    auto extractedOp = rewriter.create<tensor::ExtractSliceOp>(
        loc, extractedType, src, newOffsets, newSizes, newStrides);
    extractedOp->setAttr(ConverterUtils::discreteAttrName,
                         UnitAttr::get(rewriter.getContext()));
    rewriter.replaceOpWithNewOp<triton::ExpandDimsOp>(op, extractedOp,
                                                      axis - axisOffset);
  }
}

template <>
void BubbleUpExtract<tensor::ExtractOp>::bubbleUpOperation(
    tensor::ExtractOp op, triton::SplatOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto src = parentOp.getSrc();
  rewriter.replaceOp(op, src);
}

template <>
void BubbleUpExtract<tensor::ExtractSliceOp>::bubbleUpOperation(
    tensor::ExtractSliceOp op, triton::SplatOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto src = parentOp.getSrc();
  rewriter.replaceOpWithNewOp<triton::SplatOp>(
      op, cast<RankedTensorType>(op.getResult().getType()), src);
}

template <>
void BubbleUpExtract<tensor::ExtractOp>::bubbleUpOperation(
    tensor::ExtractOp op, triton::MakeRangeOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto resultType = cast<RankedTensorType>(parentOp.getResult().getType());
  int32_t start = parentOp.getStart();
  Value idx = op.getIndices()[0];
  Value result = rewriter.create<arith::IndexCastOp>(
      op.getLoc(), resultType.getElementType(), idx);
  if (start != 0) {
    Value startVal = rewriter.create<arith::ConstantOp>(
        op.getLoc(),
        rewriter.getIntegerAttr(resultType.getElementType(), start));
    result = rewriter.create<arith::AddIOp>(op.getLoc(), result, startVal);
  }
  rewriter.replaceOp(op, result);
}

template <>
void BubbleUpExtract<tensor::ExtractSliceOp>::bubbleUpOperation(
    tensor::ExtractSliceOp op, triton::MakeRangeOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto resultType = cast<RankedTensorType>(op.getResult().getType());
  auto idxOfr = op.getMixedOffsets()[0];
  Value idx = getValueOrCreateConstantIndexOp(rewriter, op.getLoc(), idxOfr);
  idx = rewriter.create<arith::IndexCastOp>(op.getLoc(),
                                            resultType.getElementType(), idx);
  if (parentOp.getStart() != 0) {
    Value start = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getIntegerAttr(resultType.getElementType(),
                                     parentOp.getStart()));
    idx = rewriter.create<arith::AddIOp>(loc, idx, start);
  }
  Value base = rewriter.create<triton::SplatOp>(loc, resultType, idx);
  int64_t size = *getConstantIntValue(op.getMixedSizes()[0]);
  if (size == 1) {
    rewriter.replaceOp(op, base);
    return;
  }

  Value range = rewriter.create<triton::MakeRangeOp>(loc, resultType, 0, size);
  auto strideOfr = op.getMixedStrides()[0];
  if (getConstantIntValue(strideOfr) != 1) {
    Value stride = getValueOrCreateConstantIndexOp(rewriter, loc, strideOfr);
    stride = rewriter.create<arith::IndexCastOp>(
        loc, resultType.getElementType(), stride);
    stride = rewriter.create<triton::SplatOp>(loc, resultType, stride);
    range = rewriter.create<arith::MulIOp>(loc, range, stride);
  }
  rewriter.replaceOpWithNewOp<arith::AddIOp>(op, base, range);
}

template <typename ExtractOpTy>
void BubbleUpExtract<ExtractOpTy>::bubbleUpOperation(
    ExtractOpTy op, triton::AddPtrOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto ptr = createExtractOp(op, parentOp.getPtr(), loc, rewriter);
  auto offset = createExtractOp(op, parentOp.getOffset(), loc, rewriter);
  rewriter.replaceOpWithNewOp<triton::AddPtrOp>(op, ptr.getType(), ptr, offset);
}

template <typename ExtractOpTy>
void BubbleUpExtract<ExtractOpTy>::bubbleUpOperation(
    ExtractOpTy op, arith::TruncFOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto in = createExtractOp(op, parentOp.getIn(), loc, rewriter);
  rewriter.replaceOpWithNewOp<arith::TruncFOp>(op, op.getResult().getType(),
                                               in);
}

template <typename ExtractOpTy>
void BubbleUpExtract<ExtractOpTy>::bubbleUpOperation(
    ExtractOpTy op, arith::ExtFOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto in = createExtractOp(op, parentOp.getIn(), loc, rewriter);
  rewriter.replaceOpWithNewOp<arith::ExtFOp>(op, op.getResult().getType(), in);
}

template <typename ExtractOpTy>
void BubbleUpExtract<ExtractOpTy>::bubbleUpOperation(
    ExtractOpTy op, arith::FPToSIOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto in = createExtractOp(op, parentOp.getIn(), loc, rewriter);
  rewriter.replaceOpWithNewOp<arith::FPToSIOp>(op, op.getResult().getType(),
                                               in);
}

template <typename ExtractOpTy>
void BubbleUpExtract<ExtractOpTy>::bubbleUpOperation(
    ExtractOpTy op, arith::SIToFPOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto in = createExtractOp(op, parentOp.getIn(), loc, rewriter);
  rewriter.replaceOpWithNewOp<arith::SIToFPOp>(op, op.getResult().getType(),
                                               in);
}

template <typename ExtractOpTy>
void BubbleUpExtract<ExtractOpTy>::bubbleUpOperation(
    ExtractOpTy op, triton::ClampFOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto x = createExtractOp(op, parentOp.getX(), loc, rewriter);
  auto min = createExtractOp(op, parentOp.getMin(), loc, rewriter);
  auto max = createExtractOp(op, parentOp.getMax(), loc, rewriter);
  rewriter.replaceOpWithNewOp<triton::ClampFOp>(op, x, min, max,
                                                parentOp.getPropagateNan());
}

template <typename ExtractOpTy>
void BubbleUpExtract<ExtractOpTy>::bubbleUpOperation(
    ExtractOpTy op, arith::CmpFOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto lhs = createExtractOp(op, parentOp.getLhs(), loc, rewriter);
  auto rhs = createExtractOp(op, parentOp.getRhs(), loc, rewriter);
  rewriter.replaceOpWithNewOp<arith::CmpFOp>(op, parentOp.getPredicateAttr(),
                                             lhs, rhs);
}

template <typename ExtractOpTy>
void BubbleUpExtract<ExtractOpTy>::bubbleUpOperation(
    ExtractOpTy op, math::FloorOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto operand = createExtractOp(op, parentOp.getOperand(), loc, rewriter);
  rewriter.replaceOpWithNewOp<math::FloorOp>(op, operand,
                                             parentOp.getFastmath());
}

template <typename ExtractOpTy>
void BubbleUpExtract<ExtractOpTy>::bubbleUpOperation(
    ExtractOpTy op, math::CeilOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  auto operand = createExtractOp(op, parentOp.getOperand(), loc, rewriter);
  rewriter.replaceOpWithNewOp<math::CeilOp>(op, operand,
                                            parentOp.getFastmath());
}

template <>
void BubbleUpExtract<tensor::ExtractOp>::bubbleUpOperation(
    tensor::ExtractOp op, tensor::ExtractSliceOp parentOp, Location loc,
    PatternRewriter &rewriter) const {
  SmallVector<Value> indices;
  SmallVector<Value> newIndices;
  auto indiceIter = op.getIndices().begin();
  auto droppedDims = parentOp.getDroppedDims();
  for (auto [idx, offset] : llvm::enumerate(parentOp.getMixedOffsets())) {
    if (droppedDims[idx]) {
      auto zeroIdx = rewriter.create<arith::ConstantOp>(
          op.getLoc(), rewriter.getIndexAttr(0));
      indices.push_back(zeroIdx);
    } else {
      indices.push_back(*indiceIter);
      ++indiceIter;
    }
  }
  for (const auto &[offset, index] :
       llvm::zip_equal(parentOp.getMixedOffsets(), indices)) {
    Value offsetVal =
        getValueOrCreateConstantIndexOp(rewriter, op.getLoc(), offset);
    newIndices.push_back(
        rewriter.create<arith::AddIOp>(op.getLoc(), offsetVal, index));
  }
  rewriter
      .replaceOpWithNewOp<tensor::ExtractOp>(op, parentOp.getSource(),
                                             newIndices)
      ->setAttr(ConverterUtils::discreteAttrName,
                UnitAttr::get(rewriter.getContext()));
}

BubbleUpOperationPass::BubbleUpOperationPass(
    const BubbleUpOperationOptions &options)
    : BubbleUpOperationBase(options) {}

void BubbleUpOperationPass::runOnOperation() {
  ModuleOp moduleOp = getOperation();
  MLIRContext *ctx = &getContext();

  RewritePatternSet patterns(ctx);
  patterns.add<BubbleUpExtract<tensor::ExtractOp>,
               BubbleUpExtract<tensor::ExtractSliceOp>>(
      ctx, enableAggressiveMode, compileOn91095);

  patterns.add<FoldExtractOfReshapedBroadcast>(ctx);

  if (failed(applyPatternsGreedily(moduleOp, std::move(patterns)))) {
    moduleOp->emitError("failed to apply Patterns");
    signalPassFailure();
    return;
  }

  // Let FoldExtractOfReshapedBroadcast eliminate scalar-only uses first.
  if (!compileOn91095) {
    moduleOp.walk(flattenUnalignedIndexBroadcast);
    // A matching remainder may be the next operation in the same block.
    SmallVector<arith::DivSIOp> quotients;
    moduleOp.walk([&](arith::DivSIOp op) { quotients.push_back(op); });
    for (auto op : quotients)
      simplifyRangeMask(op);
  }

  PassManager pm(&getContext(), moduleOp.getOperationName());
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());
  if (failed(runPipeline(pm, getOperation()))) {
    signalPassFailure();
  }
}

std::unique_ptr<OperationPass<ModuleOp>>
triton::createBubbleUpOperationPass(const BubbleUpOperationOptions &options) {
  return std::make_unique<BubbleUpOperationPass>(options);
}
