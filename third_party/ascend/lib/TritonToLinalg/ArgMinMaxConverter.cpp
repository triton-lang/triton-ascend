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
#include <limits>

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

float ArgMinConverter::getBaseReductionValue() {
  return std::numeric_limits<float>::infinity();
}

APInt ArgMinConverter::getBaseReductionIntValue(unsigned bitWidth) {
  return APInt::getSignedMaxValue(bitWidth);
}
APInt ArgMinConverter::getBaseReductionUIntValue(unsigned bitWidth) {
  return APInt::getMaxValue(bitWidth);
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

float ArgMaxConverter::getBaseReductionValue() {
  return -std::numeric_limits<float>::infinity();
}

APInt ArgMaxConverter::getBaseReductionIntValue(unsigned bitWidth) {
  return APInt::getSignedMinValue(bitWidth);
}
APInt ArgMaxConverter::getBaseReductionUIntValue(unsigned bitWidth) {
  return APInt::getMinValue(bitWidth);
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
    if (op.getNumResults() != 1 || op.getInputs().size() != 1)
      return failure();
    if (!isAddFReduction(op))
      return failure();

    auto mulOp = op.getInputs()[0].getDefiningOp<arith::MulFOp>();
    if (!mulOp)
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
    Value arangeBase = rhsBase;
    if (!reduceWithIndex) {
      reduceWithIndex = getMaxWithIndexFromIndexValue(rhsBase);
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

    // Fold is valid only if `max` is the logit the one-hot gather selects:
    // no mask, or a -inf fill that argmax can never select (issue #2585).
    if (!matchMaxReplacesGather(reduceWithIndex.getInputs()[0], logits))
      return failure();

    // ... and only if the one-hot row has exactly one set bit.
    if (!matchUniqueIndexSource(arangeBase,
                                getReducedExtent(op, reduceWithIndex)))
      return failure();

    if (op.getResult(0).getType() != reduceWithIndex.getResult(0).getType())
      return failure();

    rewriter.replaceOp(op, reduceWithIndex.getResult(0));
    return success();
  }

private:
  /// True if `max` is also the logit selected by the one-hot gather.
  static bool matchMaxReplacesGather(Value maxInput, Value logits) {
    if (maxInput == logits)
      return true;
    auto select = maxInput.getDefiningOp<arith::SelectOp>();
    if (!select)
      return false;
    Value lhs = select.getTrueValue();
    Value rhs = select.getFalseValue();
    if (lhs != logits && rhs != logits)
      return false;
    return isNegativeInfSplat(lhs == logits ? rhs : lhs);
  }

  /// True if `index` is a tt.make_range not replicated along the reduced
  /// dimension. A dynamic extent (-1) is accepted.
  static bool matchUniqueIndexSource(Value index, int64_t extent) {
    auto generic = index.getDefiningOp<linalg::GenericOp>();
    if (!generic || !generic->hasAttr("tt.from_make_range"))
      return false;
    auto size = generic->getAttrOfType<IntegerAttr>("tt.make_range_size");
    if (!size)
      return false;
    return extent < 0 || size.getInt() == extent;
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

  static bool isAddFReduction(linalg::ReduceOp op) {
    Region &region = op.getRegion();
    if (!region.hasOneBlock())
      return false;
    Block &block = region.front();
    auto yieldOp = dyn_cast<linalg::YieldOp>(block.getTerminator());
    if (!yieldOp || yieldOp.getNumOperands() != 1)
      return false;
    return yieldOp.getOperand(0).getDefiningOp<arith::AddFOp>() != nullptr;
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
