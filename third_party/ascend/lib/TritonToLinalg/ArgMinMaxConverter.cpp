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

#include "ascend/include/TritonToLinalg/ArgMinMaxConverter.h"
#include <cstdint>

namespace TTOpConverters {
using namespace mlir;
using namespace triton;

// ArgMinConverter functions
LogicalResult ArgMinConverter::matchComparisonResult(
    Value currValue, Value currIndex, Value reduceValue, Value reduceIndex,
    mlir::Block::iterator &it, Value &comparisonResult) {
  LLVM_DEBUG(llvm::dbgs() << "Matching: " << *it << "\n");

  auto cmpOp = dyn_cast<arith::CmpFOp>(*it);
  auto cmpIOp = dyn_cast<arith::CmpIOp>(*it++);
  if (!cmpOp && !cmpIOp)
    return failure();

  if (cmpOp) {
    if (cmpOp.getPredicate() != arith::CmpFPredicate::OLT ||
        currValue != cmpOp.getLhs() || reduceValue != cmpOp.getRhs()) {
      return failure();
    }
    comparisonResult = cmpOp;
  }

  if (cmpIOp) {
    if ((cmpIOp.getPredicate() != arith::CmpIPredicate::slt &&
         cmpIOp.getPredicate() != arith::CmpIPredicate::ult) ||
        currValue != cmpIOp.getLhs() || reduceValue != cmpIOp.getRhs()) {
      return failure();
    }
    comparisonResult = cmpIOp;
  }

  return success();
}

// ArgMaxConverter functions
LogicalResult ArgMaxConverter::matchComparisonResult(
    Value currValue, Value currIndex, Value reduceValue, Value reduceIndex,
    mlir::Block::iterator &it, Value &comparisonResult) {
  auto cmpOp = dyn_cast<arith::CmpFOp>(*it);
  auto cmpIOp = dyn_cast<arith::CmpIOp>(*it++);
  if (!cmpOp && !cmpIOp)
    return failure();

  if (cmpOp) {
    if (cmpOp.getPredicate() != arith::CmpFPredicate::OGT ||
        currValue != cmpOp.getLhs() || reduceValue != cmpOp.getRhs()) {
      return failure();
    }
    comparisonResult = cmpOp;
  }

  if (cmpIOp) {
    if ((cmpIOp.getPredicate() != arith::CmpIPredicate::sgt &&
         cmpIOp.getPredicate() != arith::CmpIPredicate::ugt) ||
        currValue != cmpIOp.getLhs() || reduceValue != cmpIOp.getRhs()) {
      return failure();
    }
    comparisonResult = cmpIOp;
  }

  return success();
}

} // namespace TTOpConverters

namespace {
struct FoldOneHotGatherAfterReduceWithIndex
    : public OpRewritePattern<linalg::ReduceOp> {
  using OpRewritePattern<linalg::ReduceOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::ReduceOp op,
                                PatternRewriter &rewriter) const final {
    if (op->getAttrOfType<StringAttr>("reduce_mode"))
      return failure();
    if (op.getNumResults() != 1 || op.getInputs().size() != 1 ||
        op.getDimensions().size() != 1)
      return failure();
    if (!isFastMathZeroInitAddFReduction(op))
      return failure();

    auto mulOp = op.getInputs()[0].getDefiningOp<arith::MulFOp>();
    if (!mulOp || !hasRequiredFastMathFlags(mulOp.getFastmath()))
      return failure();

    Value logits;
    Value maskAsFloat;
    if (mulOp.getRhs().getDefiningOp<arith::UIToFPOp>()) {
      logits = mulOp.getLhs();
      maskAsFloat = mulOp.getRhs();
    } else if (mulOp.getLhs().getDefiningOp<arith::UIToFPOp>()) {
      logits = mulOp.getRhs();
      maskAsFloat = mulOp.getLhs();
    } else {
      return failure();
    }

    auto castOp = maskAsFloat.getDefiningOp<arith::UIToFPOp>();
    if (!castOp)
      return failure();

    auto cmpOp = castOp.getIn().getDefiningOp<arith::CmpIOp>();
    if (!cmpOp || cmpOp.getPredicate() != arith::CmpIPredicate::eq)
      return failure();

    Value lhsBase = stripShapeAndBroadcast(cmpOp.getLhs());
    Value rhsBase = stripShapeAndBroadcast(cmpOp.getRhs());

    linalg::ReduceOp reduceWithIndex = getMaxWithIndexFromIndexValue(lhsBase);
    Value winnerOperand = cmpOp.getLhs();
    Value arangeOperand = cmpOp.getRhs();
    Value arangeBase = rhsBase;
    if (!reduceWithIndex) {
      reduceWithIndex = getMaxWithIndexFromIndexValue(rhsBase);
      winnerOperand = cmpOp.getRhs();
      arangeOperand = cmpOp.getLhs();
      arangeBase = lhsBase;
    }
    if (!reduceWithIndex)
      return failure();

    if (reduceWithIndex.getNumResults() != 2 ||
        reduceWithIndex.getInputs().size() < 2)
      return failure();

    Value reduceIndexBase =
        stripShapeAndBroadcast(reduceWithIndex.getInputs()[1]);
    if (arangeBase != reduceIndexBase)
      return failure();
    if (op.getDimensionsAttr() != reduceWithIndex.getDimensionsAttr())
      return failure();

    const int64_t reduceDim = op.getDimensions()[0];
    const int64_t extent = getReducedExtent(op, reduceWithIndex);
    if (extent <= 0)
      return failure();

    // Fold is valid only when fast-math guarantees finite logits and signed-
    // zero insensitivity (otherwise nonfinite lanes yield NaN via x * 0.0 or
    // signed zeros differ), AND either logits are unmasked or a static -inf
    // mask has at least one unmasked lane in every slice (preventing all-masked
    // rows from returning -inf instead of the tie-break lane's original logit).
    if (!matchMaxReplacesGather(reduceWithIndex.getInputs()[0], logits,
                                reduceDim))
      return failure();

    // ... and only if both the reduced and compared indices vary 1-to-1 along
    // the reduced dimension without duplication, and the winning-index operand
    // broadcasts reduceWithIndex#1 strictly along `reduceDim` while preserving
    // every retained coordinate in place.
    if (!matchUniqueIndexAlongReduceDim(reduceWithIndex.getInputs()[1],
                                        arangeBase, reduceDim, extent) ||
        !matchUniqueIndexAlongReduceDim(arangeOperand, arangeBase, reduceDim,
                                        extent) ||
        !matchWinningIndexBroadcast(winnerOperand, reduceWithIndex.getResult(1),
                                    reduceDim))
      return failure();

    if (op.getResult(0).getType() != reduceWithIndex.getResult(0).getType())
      return failure();

    rewriter.replaceOp(op, reduceWithIndex.getResult(0));
    return success();
  }

private:
  static bool hasRequiredFastMathFlags(arith::FastMathFlags flags) {
    return arith::bitEnumContainsAll(flags, arith::FastMathFlags::nnan |
                                                arith::FastMathFlags::ninf |
                                                arith::FastMathFlags::nsz);
  }

  /// True if `cond` is a static constant boolean tensor (or constant fill)
  /// selecting `logitsIsTrueArm` in at least one lane of every slice along
  /// `reduceDim`.
  static bool hasStaticUnmaskedLaneInEverySlice(Value cond,
                                                bool logitsIsTrueArm,
                                                int64_t reduceDim) {
    if (auto fill = cond.getDefiningOp<linalg::FillOp>()) {
      if (fill.getInputs().empty())
        return false;
      auto cst = fill.getInputs()[0].getDefiningOp<arith::ConstantOp>();
      auto boolAttr = cst ? dyn_cast<BoolAttr>(cst.getValue()) : BoolAttr();
      return boolAttr && boolAttr.getValue() == logitsIsTrueArm;
    }
    auto cst = cond.getDefiningOp<arith::ConstantOp>();
    if (!cst)
      return false;
    auto dense = dyn_cast<DenseElementsAttr>(cst.getValue());
    if (!dense || !dense.getElementType().isInteger(1))
      return false;
    if (dense.isSplat())
      return dense.getSplatValue<bool>() == logitsIsTrueArm;

    auto tensorType = dyn_cast<RankedTensorType>(dense.getType());
    if (!tensorType || !tensorType.hasStaticShape() || reduceDim < 0 ||
        reduceDim >= tensorType.getRank())
      return false;

    ArrayRef<int64_t> shape = tensorType.getShape();
    const int64_t axisSize = shape[reduceDim];
    if (axisSize <= 0)
      return false;

    int64_t outerCount = 1;
    for (int64_t d = 0; d < reduceDim; ++d)
      outerCount *= shape[d];
    int64_t innerStride = 1;
    for (int64_t d = reduceDim + 1; d < tensorType.getRank(); ++d)
      innerStride *= shape[d];

    SmallVector<bool> vals;
    vals.reserve(dense.getNumElements());
    for (bool v : dense.getValues<bool>())
      vals.push_back(v);

    for (int64_t o = 0; o < outerCount; ++o) {
      for (int64_t in = 0; in < innerStride; ++in) {
        bool hasUnmasked = false;
        const int64_t baseIdx = o * axisSize * innerStride + in;
        for (int64_t k = 0; k < axisSize; ++k) {
          if (vals[baseIdx + k * innerStride] == logitsIsTrueArm) {
            hasUnmasked = true;
            break;
          }
        }
        if (!hasUnmasked)
          return false;
      }
    }
    return true;
  }

  /// True if `max` is also the logit selected by the one-hot gather.
  static bool matchMaxReplacesGather(Value maxInput, Value logits,
                                     int64_t reduceDim) {
    if (maxInput == logits)
      return true;
    auto select = maxInput.getDefiningOp<arith::SelectOp>();
    if (!select)
      return false;
    Value lhs = select.getTrueValue();
    Value rhs = select.getFalseValue();
    if (lhs != logits && rhs != logits)
      return false;
    const bool logitsIsTrueArm = (lhs == logits);
    Value fillVal = logitsIsTrueArm ? rhs : lhs;
    if (!isNegativeInfSplat(fillVal))
      return false;
    return hasStaticUnmaskedLaneInEverySlice(select.getCondition(),
                                             logitsIsTrueArm, reduceDim);
  }

  /// True if `index` is a 1D tt.make_range of exact size `extent`.
  static bool matchUniqueIndexSource(Value index, int64_t extent) {
    if (extent <= 0)
      return false;
    auto indexType = dyn_cast<RankedTensorType>(index.getType());
    if (!indexType || !indexType.hasStaticShape() || indexType.getRank() != 1 ||
        indexType.getDimSize(0) != extent)
      return false;
    auto generic = index.getDefiningOp<linalg::GenericOp>();
    if (!generic || !generic->hasAttr("tt.from_make_range"))
      return false;
    auto size = generic->getAttrOfType<IntegerAttr>("tt.make_range_size");
    return size && size.getInt() == extent;
  }

  /// Verify that `winnerOperand` evaluates to `reduceIdxResult` indexed by the
  /// exact retained coordinates (i.e. broadcast strictly along `reduceDim`
  /// without permuting or shifting outer coordinates, such as axis-0 vs axis-1
  /// expansion on square tensors).
  static bool matchWinningIndexBroadcast(Value winnerOperand,
                                         Value reduceIdxResult,
                                         int64_t reduceDim) {
    auto winnerType = dyn_cast<RankedTensorType>(winnerOperand.getType());
    auto reduceIdxType = dyn_cast<RankedTensorType>(reduceIdxResult.getType());
    if (!winnerType || !winnerType.hasStaticShape() || !reduceIdxType ||
        !reduceIdxType.hasStaticShape())
      return false;
    const int64_t winnerRank = winnerType.getRank();
    if (reduceDim < 0 || reduceDim >= winnerRank ||
        reduceIdxType.getRank() != winnerRank - 1)
      return false;
    for (int64_t r = 0; r < reduceIdxType.getRank(); ++r) {
      const int64_t expectedDim = (r < reduceDim) ? r : (r + 1);
      if (reduceIdxType.getDimSize(r) != winnerType.getDimSize(expectedDim))
        return false;
    }

    // Track backward which output coordinate of `winnerOperand` each dimension
    // of `cur` depends on (-1 denotes a constant 0 coordinate for unit dims).
    SmallVector<int64_t> coords(winnerRank, -1);
    for (int64_t d = 0; d < winnerRank; ++d) {
      if (winnerType.getDimSize(d) != 1)
        coords[d] = d;
    }

    Value cur = winnerOperand;
    while (cur != reduceIdxResult) {
      Operation *def = cur.getDefiningOp();
      if (!def)
        return false;
      auto curType = dyn_cast<RankedTensorType>(cur.getType());
      if (!curType || !curType.hasStaticShape() ||
          coords.size() != static_cast<size_t>(curType.getRank()))
        return false;

      if (auto brc = dyn_cast<linalg::BroadcastOp>(def)) {
        auto srcType = dyn_cast<RankedTensorType>(brc.getInput().getType());
        if (!srcType || !srcType.hasStaticShape())
          return false;
        ArrayRef<int64_t> dims = brc.getDimensions();
        SmallVector<int64_t> prevCoords;
        prevCoords.reserve(srcType.getRank());
        for (int64_t d = 0; d < curType.getRank(); ++d) {
          if (!llvm::is_contained(dims, d))
            prevCoords.push_back(coords[d]);
        }
        if (prevCoords.size() != static_cast<size_t>(srcType.getRank()))
          return false;
        coords = std::move(prevCoords);
        cur = brc.getInput();
        continue;
      }

      if (auto expand = dyn_cast<tensor::ExpandShapeOp>(def)) {
        auto srcType = dyn_cast<RankedTensorType>(expand.getSrc().getType());
        if (!srcType || !srcType.hasStaticShape())
          return false;
        auto reassoc = expand.getReassociationIndices();
        if (reassoc.size() != static_cast<size_t>(srcType.getRank()))
          return false;
        SmallVector<int64_t> prevCoords(srcType.getRank(), -1);
        for (auto [srcDim, group] : llvm::enumerate(reassoc)) {
          const int64_t srcSize = srcType.getDimSize(srcDim);
          if (srcSize == 1)
            continue;
          int64_t nonUnitOutDim = -1;
          for (int64_t outDim : group) {
            if (outDim < 0 || outDim >= curType.getRank())
              return false;
            if (curType.getDimSize(outDim) == 1)
              continue;
            if (nonUnitOutDim >= 0)
              return false;
            nonUnitOutDim = outDim;
          }
          if (nonUnitOutDim < 0 || curType.getDimSize(nonUnitOutDim) != srcSize)
            return false;
          prevCoords[srcDim] = coords[nonUnitOutDim];
        }
        coords = std::move(prevCoords);
        cur = expand.getSrc();
        continue;
      }

      if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(def)) {
        auto srcType = dyn_cast<RankedTensorType>(collapse.getSrc().getType());
        if (!srcType || !srcType.hasStaticShape())
          return false;
        auto reassoc = collapse.getReassociationIndices();
        if (reassoc.size() != static_cast<size_t>(curType.getRank()))
          return false;
        SmallVector<int64_t> prevCoords(srcType.getRank(), -1);
        for (auto [outDim, group] : llvm::enumerate(reassoc)) {
          const int64_t outSize = curType.getDimSize(outDim);
          if (outSize == 1)
            continue;
          int64_t nonUnitInDim = -1;
          for (int64_t inDim : group) {
            if (inDim < 0 || inDim >= srcType.getRank())
              return false;
            if (srcType.getDimSize(inDim) == 1)
              continue;
            if (nonUnitInDim >= 0)
              return false;
            nonUnitInDim = inDim;
          }
          if (nonUnitInDim < 0 || srcType.getDimSize(nonUnitInDim) != outSize)
            return false;
          prevCoords[nonUnitInDim] = coords[outDim];
        }
        coords = std::move(prevCoords);
        cur = collapse.getSrc();
        continue;
      }

      return false;
    }

    if (coords.size() != static_cast<size_t>(reduceIdxType.getRank()))
      return false;
    for (int64_t r = 0; r < reduceIdxType.getRank(); ++r) {
      if (reduceIdxType.getDimSize(r) == 1) {
        if (coords[r] != -1)
          return false;
        continue;
      }
      const int64_t expectedDim = (r < reduceDim) ? r : (r + 1);
      if (coords[r] != expectedDim)
        return false;
    }
    return true;
  }

  /// Verify that `indexTensor` traces back to `arangeBase` with `reduceDim`
  /// preserved 1-to-1 (never broadcast or duplicated along `reduceDim`).
  static bool matchUniqueIndexAlongReduceDim(Value indexTensor,
                                             Value arangeBase,
                                             int64_t reduceDim,
                                             int64_t extent) {
    Value cur = indexTensor;
    int64_t curDim = reduceDim;
    while (Operation *def = cur.getDefiningOp()) {
      auto curType = dyn_cast<RankedTensorType>(cur.getType());
      if (!curType || curDim < 0 || curDim >= curType.getRank())
        return false;
      if (auto brc = dyn_cast<linalg::BroadcastOp>(def)) {
        ArrayRef<int64_t> dims = brc.getDimensions();
        if (llvm::is_contained(dims, curDim))
          return false;
        int64_t shift = 0;
        for (int64_t d : dims) {
          if (d < curDim)
            ++shift;
        }
        curDim -= shift;
        cur = brc.getInput();
        continue;
      }
      if (auto expand = dyn_cast<tensor::ExpandShapeOp>(def)) {
        auto reassoc = expand.getReassociationIndices();
        int64_t mappedDim = -1;
        for (auto [groupIdx, group] : llvm::enumerate(reassoc)) {
          if (!llvm::is_contained(group, curDim))
            continue;
          for (int64_t outDim : group) {
            if (outDim != curDim && curType.getDimSize(outDim) != 1)
              return false;
          }
          mappedDim = static_cast<int64_t>(groupIdx);
          break;
        }
        if (mappedDim < 0)
          return false;
        curDim = mappedDim;
        cur = expand.getSrc();
        continue;
      }
      if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(def)) {
        auto srcType = dyn_cast<RankedTensorType>(collapse.getSrc().getType());
        if (!srcType)
          return false;
        auto group = collapse.getReassociationIndices()[curDim];
        int64_t mappedDim = -1;
        for (int64_t inDim : group) {
          if (srcType.getDimSize(inDim) == 1)
            continue;
          if (mappedDim >= 0)
            return false;
          mappedDim = inDim;
        }
        if (mappedDim < 0) {
          if (extent != 1 || group.empty())
            return false;
          mappedDim = group.front();
        }
        curDim = mappedDim;
        cur = collapse.getSrc();
        continue;
      }
      break;
    }
    return cur == arangeBase && curDim == 0 &&
           matchUniqueIndexSource(arangeBase, extent);
  }

  /// Size of the reduced dimension, or -1 if unknown.
  static int64_t getReducedExtent(linalg::ReduceOp sumOp,
                                  linalg::ReduceOp reduceWithIndex) {
    if (sumOp.getDimensions().size() != 1)
      return -1;
    auto inputType =
        dyn_cast<RankedTensorType>(reduceWithIndex.getInputs()[0].getType());
    if (!inputType || !inputType.hasStaticShape())
      return -1;
    return inputType.getDimSize(sumOp.getDimensions()[0]);
  }

  /// True for a +/-0.0 float splat, directly or through a linalg.fill.
  static bool isZeroFloatSplat(Value value) {
    if (auto fill = value.getDefiningOp<linalg::FillOp>()) {
      if (fill.getInputs().empty())
        return false;
      value = fill.getInputs()[0];
    }
    auto constant = value.getDefiningOp<arith::ConstantOp>();
    if (!constant)
      return false;
    Attribute attr = constant.getValue();
    if (auto dense = dyn_cast<DenseElementsAttr>(attr)) {
      if (!dense.isSplat())
        return false;
      attr = dense.getSplatValue<Attribute>();
    }
    auto floatAttr = dyn_cast<FloatAttr>(attr);
    return floatAttr && floatAttr.getValue().isZero();
  }

  /// True for a -inf splat, directly or through a linalg.fill.
  static bool isNegativeInfSplat(Value value) {
    if (auto fill = value.getDefiningOp<linalg::FillOp>()) {
      if (fill.getInputs().empty())
        return false;
      value = fill.getInputs()[0];
    }
    auto constant = value.getDefiningOp<arith::ConstantOp>();
    if (!constant)
      return false;
    Attribute attr = constant.getValue();
    if (auto dense = dyn_cast<DenseElementsAttr>(attr)) {
      if (!dense.isSplat())
        return false;
      attr = dense.getSplatValue<Attribute>();
    }
    auto floatAttr = dyn_cast<FloatAttr>(attr);
    return floatAttr && floatAttr.getValue().isNegInfinity();
  }

  static bool isFastMathZeroInitAddFReduction(linalg::ReduceOp op) {
    if (op.getInits().size() != 1 || !isZeroFloatSplat(op.getInits()[0]))
      return false;
    Region &region = op.getRegion();
    if (!region.hasOneBlock())
      return false;
    Block &block = region.front();
    if (block.getNumArguments() != 2)
      return false;
    auto bodyOps = block.without_terminator();
    if (std::distance(bodyOps.begin(), bodyOps.end()) != 1)
      return false;
    auto yieldOp = dyn_cast<linalg::YieldOp>(block.getTerminator());
    if (!yieldOp || yieldOp.getNumOperands() != 1)
      return false;
    auto addOp = yieldOp.getOperand(0).getDefiningOp<arith::AddFOp>();
    if (!addOp || !hasRequiredFastMathFlags(addOp.getFastmath()))
      return false;
    Value a0 = block.getArgument(0);
    Value a1 = block.getArgument(1);
    return (addOp.getLhs() == a0 && addOp.getRhs() == a1) ||
           (addOp.getLhs() == a1 && addOp.getRhs() == a0);
  }

  static Value stripShapeAndBroadcast(Value value) {
    while (Operation *def = value.getDefiningOp()) {
      if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(def) ||
          def->getName().getStringRef() == "linalg.broadcast") {
        if (def->getNumOperands() == 0)
          break;
        value = def->getOperand(0);
        continue;
      }
      break;
    }
    return value;
  }

  static linalg::ReduceOp getMaxWithIndexFromIndexValue(Value value) {
    auto result = dyn_cast<OpResult>(value);
    if (!result || result.getResultNumber() != 1)
      return nullptr;

    auto reduceOp = dyn_cast<linalg::ReduceOp>(result.getOwner());
    if (!reduceOp)
      return nullptr;

    auto reduceMode = reduceOp->getAttrOfType<StringAttr>("reduce_mode");
    if (!reduceMode || reduceMode != "max_with_index")
      return nullptr;
    return reduceOp;
  }
};
} // namespace

void TTOpConverters::populatePostConversionCanonicalizationPatterns(
    RewritePatternSet &patterns) {
  patterns.add<FoldOneHotGatherAfterReduceWithIndex>(patterns.getContext());
}
