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

#ifndef TRITON_ADAPTER_ARGMINMAXCONVERTER_H
#define TRITON_ADAPTER_ARGMINMAXCONVERTER_H

#include "ConversionPatterns.h"
#include "MarkRedundantReduceIndexPass.h"
#include "ascend/include/Utils/Utils.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/DialectConversion.h"

#define DEBUG_TYPE "triton-to-linalg"

#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"

namespace TTOpConverters {
using namespace mlir;
using namespace triton;

template <typename T>
class ArgMinMaxBaseConverter : public OpConversionPattern<triton::ReduceOp> {
  using OpConversionPattern<triton::ReduceOp>::OpConversionPattern;

  LogicalResult matchTieBreakResult(Value currValue, Value currIndex,
                                    Value reduceValue, Value reduceIndex,
                                    mlir::Block::iterator &it,
                                    Value &tileBreakValue) const {
    LLVM_DEBUG(llvm::dbgs() << "Matching: " << *it << "\n");
    auto eqCmpOp = dyn_cast<arith::CmpFOp>(*it);
    if (eqCmpOp) {
      if (eqCmpOp.getPredicate() != arith::CmpFPredicate::OEQ ||
          currValue != eqCmpOp.getLhs() || reduceValue != eqCmpOp.getRhs()) {
        return failure();
      }
    }

    auto eqCmpIOp = dyn_cast<arith::CmpIOp>(*it++);
    if (eqCmpIOp) {
      if (eqCmpIOp.getPredicate() != arith::CmpIPredicate::eq ||
          currValue != eqCmpIOp.getLhs() || reduceValue != eqCmpIOp.getRhs()) {
        return failure();
      }
    }

    LLVM_DEBUG(llvm::dbgs() << "Matching: " << *it << "\n");
    auto sltCmpOp = dyn_cast<arith::CmpIOp>(*it++);
    if (!sltCmpOp || sltCmpOp.getPredicate() != arith::CmpIPredicate::slt ||
        currIndex != sltCmpOp.getLhs() || reduceIndex != sltCmpOp.getRhs()) {
      return failure();
    }

    // matching: %13 = arith.andi %11, %12 : i1
    LLVM_DEBUG(llvm::dbgs() << "Matching: " << *it << "\n");
    auto andOp = dyn_cast<arith::AndIOp>(*it++);

    Value cmpOp;
    if (eqCmpOp)
      cmpOp = eqCmpOp;
    else
      cmpOp = eqCmpIOp;

    if (!andOp || andOp.getLhs() != cmpOp || andOp.getRhs() != sltCmpOp) {
      return failure();
    }

    tileBreakValue = andOp;
    return success();
  }

  LogicalResult matchShouldUpdateValue(Value currValue, Value currIndex,
                                       Value reduceValue, Value reduceIndex,
                                       mlir::Block::iterator &it,
                                       Value &shouldUpdate) const {
    Value tieResult;
    if (failed(matchTieBreakResult(currValue, currIndex, reduceValue,
                                   reduceIndex, it, tieResult))) {
      LLVM_DEBUG(llvm::dbgs() << "Tie break result match failed\n");
      return failure();
    }

    Value comparisonResult;
    if (failed(T::matchComparisonResult(currValue, currIndex, reduceValue,
                                        reduceIndex, it, comparisonResult))) {
      LLVM_DEBUG(llvm::dbgs() << "Comparison result match failed\n");
      return failure();
    }

    LLVM_DEBUG(llvm::dbgs() << "Matching: " << *it << "\n");
    auto orOp = dyn_cast<arith::OrIOp>(*it++);
    if (!orOp || orOp.getLhs() != comparisonResult ||
        orOp.getRhs() != tieResult) {
      return failure();
    }

    shouldUpdate = orOp;
    return success();
  }

public:
  // Prefer initialized argmin/argmax outputs over the generic ReduceConverter,
  // independently of pattern registration and legalization graph traversal.
  ArgMinMaxBaseConverter(MLIRContext *context)
      : OpConversionPattern(context, PatternBenefit(2)) {}

  LogicalResult
  matchAndRewrite(triton::ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Let ReduceConverter extract rank-1 singletons (including encoded inputs)
    // directly, and leave encoded rank>1 reductions to layout conversion paths.
    if (isVerifiedRank1SingletonReduce(op, adaptor.getOperands()) ||
        hasEncodedReduceType(op, adaptor.getOperands())) {
      return failure();
    }
    if (op.getBody()->getNumArguments() != 4) {
      return failure();
    }
    auto reduceWithIndexParams = getReduceWithIndexParams(op);
    if (failed(reduceWithIndexParams) ||
        reduceWithIndexParams->withIndexType == ReduceWithIndexType::None) {
      return failure();
    }

    auto block = op.getBody();
    auto ops = block->without_terminator();

    Value currValue = block->getArgument(0);
    Value currIndex = block->getArgument(1);
    Value reduceValue = block->getArgument(2);
    Value reduceIndex = block->getArgument(3);

    auto opsIt = ops.begin();
    Value shouldUpdate;
    if (failed(matchShouldUpdateValue(currValue, currIndex, reduceValue,
                                      reduceIndex, opsIt, shouldUpdate))) {
      return failure();
    }

    LLVM_DEBUG(llvm::dbgs() << "Matching: " << *opsIt << "\n");
    auto valueSelectOp = dyn_cast<arith::SelectOp>(*opsIt++);
    if (!valueSelectOp || valueSelectOp.getCondition() != shouldUpdate ||
        currValue != valueSelectOp.getTrueValue() ||
        reduceValue != valueSelectOp.getFalseValue()) {
      return failure();
    }

    LLVM_DEBUG(llvm::dbgs() << "Matching: " << *opsIt << "\n");
    auto indexSelectOp = dyn_cast<arith::SelectOp>(*opsIt++);
    if (!indexSelectOp || indexSelectOp.getCondition() != shouldUpdate ||
        currIndex != indexSelectOp.getTrueValue() ||
        reduceIndex != indexSelectOp.getFalseValue()) {
      return failure();
    }

    LLVM_DEBUG(llvm::dbgs() << "Matching: " << *opsIt << "\n");
    auto termOp = dyn_cast<triton::ReduceReturnOp>(*opsIt++);
    if (!(termOp && termOp == block->getTerminator() &&
          termOp.getOperands() ==
              ArrayRef<Value>{valueSelectOp, indexSelectOp})) {
      return failure();
    }

    // Validate geometry and compute accumulators before reordering any body ops
    // so returning failure leaves the source region completely untouched.
    auto valueResultType = dyn_cast<RankedTensorType>(op.getType(0));
    const auto isScalarReduce = valueResultType == nullptr;
    SmallVector<int64_t> reductionResultShape{
        isScalarReduce ? SmallVector<int64_t>{}
                       : SmallVector<int64_t>(valueResultType.getShape())};
    if (failed(validateIndexedReduceGeometry(op, adaptor.getOperands(),
                                             adaptor.getAxis(),
                                             reductionResultShape))) {
      return rewriter.notifyMatchFailure(
          op, "unsupported operand or result geometry for indexed reduction");
    }

    auto srcType = cast<RankedTensorType>(adaptor.getOperands()[0].getType());
    const auto loc = op.getLoc();
    if (!srcType.isDynamicDim(adaptor.getAxis()) &&
        srcType.getDimSize(adaptor.getAxis()) == 1) {
      auto directResults =
          extractUnitAxisReduceResults(rewriter, loc, adaptor.getOperands(),
                                       adaptor.getAxis(), reductionResultShape);
      if (failed(directResults)) {
        return rewriter.notifyMatchFailure(
            op, "failed to extract unit-axis indexed reduction output");
      }
      rewriter.replaceOp(op, *directResults);
      return success();
    }

    if (!canUseBackendIndexedReduce(op, adaptor.getAxis(),
                                    adaptor.getOperands(),
                                    *reduceWithIndexParams)) {
      return rewriter.notifyMatchFailure(
          op, "indexed reduction requires pair-preserving ordered loop "
              "lowering");
    }

    auto initOutputs = initIndexedReduceAccumulators(
        rewriter, loc, op, adaptor.getOperands(), adaptor.getAxis(),
        reductionResultShape, *reduceWithIndexParams);
    if (failed(initOutputs)) {
      return rewriter.notifyMatchFailure(
          op, "unsupported value or index type for indexed reduction");
    }

    // Rewrite phase: perform the actual conversion after all checks succeed.
    auto elemTypes = op.getElementTypes();
    auto valueType = elemTypes[0];
    // tl.argmin reorder
    if (isa<mlir::FloatType>(valueType)) {
      arith::CmpFOp cmpFOp;
      block->walk([&](arith::CmpFOp cmpOp) {
        auto pred = cmpOp.getPredicate();
        if (pred == arith::CmpFPredicate::OEQ ||
            pred == arith::CmpFPredicate::ONE ||
            pred == arith::CmpFPredicate::UEQ ||
            pred == arith::CmpFPredicate::UNE) {
          return WalkResult::advance();
        } else if (pred == arith::CmpFPredicate::OGT ||
                   pred == arith::CmpFPredicate::OLT ||
                   pred == arith::CmpFPredicate::UGT ||
                   pred == arith::CmpFPredicate::ULT) {
          cmpFOp = cmpOp;
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
      if (cmpFOp)
        cmpFOp->moveBefore(block, block->getOperations().begin());
    } else if (isa<mlir::IntegerType>(valueType)) {
      arith::CmpIOp cmpIOp;
      block->walk([&](arith::CmpIOp cmpOp) {
        auto pred = cmpOp.getPredicate();
        if (pred == arith::CmpIPredicate::eq ||
            pred == arith::CmpIPredicate::ne) {
          return WalkResult::advance();
        } else if (pred == arith::CmpIPredicate::sgt ||
                   pred == arith::CmpIPredicate::slt ||
                   pred == arith::CmpIPredicate::ugt ||
                   pred == arith::CmpIPredicate::ult) {
          if (cmpOp.getLhs() == block->getArgument(0) &&
              cmpOp.getRhs() == block->getArgument(2)) {
            cmpIOp = cmpOp;
            return WalkResult::interrupt();
          }
        }
        return WalkResult::advance();
      });
      if (cmpIOp)
        cmpIOp->moveBefore(block, block->getOperations().begin());
    }

    auto linalgOp = rewriter.create<linalg::ReduceOp>(
        loc, adaptor.getOperands(), *initOutputs,
        SmallVector<int64_t>{adaptor.getAxis()},
        [&](OpBuilder &b, Location loc, ValueRange inputs) {
          assert(inputs.size() == 4);
          auto results = cloneTritonReduceBodyToLinalg(
              op.getBody(), inputs, adaptor.getOperands().size(), b);
          b.create<linalg::YieldOp>(loc, results);
        });

    // Preserve tie-break attributes on the lowered indexed linalg.reduce op.
    if (reduceWithIndexParams->tieBreakType != TieBreakType::None) {
      addReduceWithIndexAttr(*reduceWithIndexParams, rewriter, linalgOp);
    }

    if (auto attr = op->getAttr(kRedundantReduceIndexAttr))
      linalgOp->setAttr(kRedundantReduceIndexAttr, attr);

    if (isScalarReduce) {
      SmallVector<Value> reduceResults{
          rewriter.create<tensor::ExtractOp>(
              loc, valueType, linalgOp.getResults()[0], ValueRange{}),
          rewriter.create<tensor::ExtractOp>(
              loc, elemTypes[1], linalgOp.getResults()[1], ValueRange{})};
      rewriter.replaceOp(op, reduceResults);
    } else {
      rewriter.replaceOp(op, linalgOp);
    }

    return success();
  }
};

class ArgMinConverter : public ArgMinMaxBaseConverter<ArgMinConverter> {
public:
  static LogicalResult matchComparisonResult(Value currValue, Value currIndex,
                                             Value reduceValue,
                                             Value reduceIndex,
                                             mlir::Block::iterator &it,
                                             Value &comparisonResult);

  ArgMinConverter(MLIRContext *context) : ArgMinMaxBaseConverter(context) {}
};

class ArgMaxConverter : public ArgMinMaxBaseConverter<ArgMaxConverter> {
public:
  static LogicalResult matchComparisonResult(Value currValue, Value currIndex,
                                             Value reduceValue,
                                             Value reduceIndex,
                                             mlir::Block::iterator &it,
                                             Value &comparisonResult);

  ArgMaxConverter(MLIRContext *context) : ArgMinMaxBaseConverter(context) {}
};

void populatePostConversionCanonicalizationPatterns(
    RewritePatternSet &patterns);

} // namespace TTOpConverters

#endif
