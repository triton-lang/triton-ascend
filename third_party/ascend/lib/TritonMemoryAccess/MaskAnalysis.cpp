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

#include "TritonMemoryAccess/LoadStoreMaskAnalysis.h"
#include "TritonMemoryAccess/MemoryAccessTags.h"
#include "TritonMemoryAccess/OpFoldResultUtils.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <cassert>
#include <cstdint>

#define DEBUG_TYPE "mask-analysis"

namespace mlir {

namespace triton {

namespace {

template <typename MemAccOpTy>
std::optional<MaskState> runMaskAnalysisImpl(MemAccOpTy op,
                                             OpBuilder &builder) {
  auto mask = op.getMask();
  if (!mask) {
    return std::nullopt;
  }

  PatternRewriter::InsertionGuard insertGuard(builder);
  builder.setInsertionPoint(op);

  MaskState mstate;
  if (mstate.parse(mask, op.getLoc(), builder).failed()) {
    return std::nullopt;
  }
  return mstate;
}

bool isZeroMaskConstant(const OpFoldResult &value) {
  // Keep the actual mlir::isZeroInteger implementation used by the source
  // baseline: a zero IntegerAttr or a Value matched as a constant integer.
  if (auto constant = getConstantIntValue(value))
    return *constant == 0;
  return false;
}

Value materializeIndexValue(const OpFoldResult &value, const Location &loc,
                            OpBuilder &builder) {
  if (auto val = dyn_cast<Value>(value)) {
    if (val.getType().isIndex())
      return val;
    return builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), val);
  }
  auto attr = dyn_cast<IntegerAttr>(cast<Attribute>(value));
  if (!attr)
    return Value();
  return builder.create<arith::ConstantIndexOp>(loc, attr.getInt());
}

// A constant can appear as a dense splat or as tt.splat of a scalar.
Value unwrapSplat(Value value) {
  if (auto splat = value.getDefiningOp<triton::SplatOp>())
    return splat.getSrc();
  return value;
}

// Recognize an unchanged iter_arg or an addition by a uniform constant.
std::optional<int64_t> getLoopIncrement(scf::ForOp loop, BlockArgument arg) {
  if (arg.getArgNumber() == 0)
    return std::nullopt;
  unsigned slot = arg.getArgNumber() - 1;
  if (slot >= loop.getYieldedValues().size())
    return std::nullopt;
  Value yielded = loop.getYieldedValues()[slot];
  if (yielded == arg)
    return 0;
  auto add = yielded.getDefiningOp<arith::AddIOp>();
  if (!add || (add.getLhs() != arg && add.getRhs() != arg))
    return std::nullopt;
  Value step = add.getLhs() == arg ? add.getRhs() : add.getLhs();
  APInt increment;
  if (!matchPattern(unwrapSplat(step), m_ConstantInt(&increment)) ||
      !increment.isSignedIntN(64))
    return std::nullopt;
  return increment.getSExtValue();
}

enum class ProductBoundary { Lower, UpperExclusive };

// For K > 1, the first x with K*x >= T is ceil(T/K). The first x with
// K*x > T is floor(T/K)+1. Both fit even when T is INT64_MIN or INT64_MAX.
OpFoldResult productBoundToRangeBound(OpFoldResult bound, int64_t factor,
                                      ProductBoundary boundary,
                                      const Location &loc, OpBuilder &builder) {
  assert(factor > 1);
  if (auto c = getConstantIntValue(bound)) {
    int64_t edge = boundary == ProductBoundary::Lower
                       ? llvm::divideCeilSigned(*c, factor)
                       : llvm::divideFloorSigned(*c, factor) + 1;
    return builder.getIndexAttr(edge);
  }
  Value t = materializeIndexValue(bound, loc, builder);
  Value k = builder.create<arith::ConstantIndexOp>(loc, factor);
  if (boundary == ProductBoundary::Lower)
    return builder.create<arith::CeilDivSIOp>(loc, t, k).getResult();
  Value floor = builder.create<arith::FloorDivSIOp>(loc, t, k);
  return addOpFoldResult(floor, builder.getIndexAttr(1), loc, builder,
                         builder.getIndexType());
}

// Invert a product before the ordinary sle/sgt normalization, which would
// overflow for B == INT_MAX. The output is in lane coordinates.
LogicalResult parseProductComparison(arith::CmpIOp cmp, const MaskState &lhs,
                                     OpFoldResult bound, unsigned axis,
                                     MaskState &mask, const Location &loc,
                                     OpBuilder &builder) {
  using Pred = arith::CmpIPredicate;
  auto pred = cmp.getPredicate();
  bool prefix = pred == Pred::slt || pred == Pred::sle;
  bool suffix = pred == Pred::sge || pred == Pred::sgt;
  if (!prefix && !suffix && pred != Pred::eq)
    return failure();

  // Scalar boundary arithmetic uses index. Avoid narrowing the comparison
  // operands or the combined factor when materializing that arithmetic.
  unsigned width = getElementTypeOrSelf(cmp.getLhs()).getIntOrFloatBitWidth();
  unsigned indexWidth = DataLayout::closest(cmp)
                            .getTypeSizeInBits(builder.getIndexType())
                            .getFixedValue();
  if (width > indexWidth || !llvm::isIntN(indexWidth, lhs.transform.factor))
    return failure();

  auto clipped = [&](ProductBoundary boundary) {
    auto edge = productBoundToRangeBound(bound, lhs.transform.factor, boundary,
                                         loc, builder);
    auto lower = maxOpFoldResult(lhs.start, edge, loc, builder);
    return minOpFoldResult(lhs.end, lower, loc, builder);
  };
  OpFoldResult start = lhs.start, end = lhs.end;
  if (!prefix)
    start = clipped(pred == Pred::sgt ? ProductBoundary::UpperExclusive
                                      : ProductBoundary::Lower);
  if (!suffix)
    end = clipped(pred == Pred::slt ? ProductBoundary::Lower
                                    : ProductBoundary::UpperExclusive);

  auto size = subOpFoldResult(end, start, loc, builder);
  auto offset = prefix ? builder.getIndexAttr(0)
                       : subOpFoldResult(start, lhs.start, loc, builder);
  if (!size || !offset)
    return failure();
  // A cut at the exclusive end must not become a one-past-end slice.
  if (isConstantIntValue(size, 0)) {
    offset = builder.getIndexAttr(0);
  } else if (!prefix && !getConstantIntValue(offset)) {
    auto zero = builder.create<arith::ConstantIndexOp>(loc, 0);
    Value empty = builder.create<arith::CmpIOp>(
        loc, Pred::eq, materializeIndexValue(size, loc, builder), zero);
    offset =
        builder
            .create<arith::SelectOp>(
                loc, empty, zero, materializeIndexValue(offset, loc, builder))
            .getResult();
  }
  mask.offsets = lhs.offsets;
  mask.dims = lhs.dims;
  mask.offsets[axis] = offset;
  mask.dims[axis] = size;
  return success();
}

enum class QuotientBoundary { Lower, Upper };

// Convert a bound on the truncating quotient back to a numerator bound.
// quotientBound is K on q = trunc(v / d), where d is the positive constant
// divisor. The numerator values that produce quotient K form these intervals:
//   K > 0: [d*K, d*K + d - 1]
//   K = 0: [-(d - 1), d - 1]
//   K < 0: [d*K - (d - 1), d*K]
// Lower returns the first numerator in the interval, so q < K is equivalent
// to v < Lower(K), and q >= K is equivalent to v >= Lower(K).
// Upper returns the last numerator in the interval, so q <= K is equivalent
// to v <= Upper(K). For Lower, select d*K when K >= 1 and d*K-(d-1)
// otherwise. For Upper, select d*K+(d-1) when K >= 0 and d*K otherwise.
// An empty OpFoldResult means the conversion failed.
OpFoldResult quotientBoundToNumeratorBound(const OpFoldResult &quotientBound,
                                           int64_t divisor,
                                           QuotientBoundary boundary,
                                           const Location &loc,
                                           OpBuilder &builder) {
  auto scaled = mulOpFoldResult(quotientBound, builder.getIndexAttr(divisor),
                                loc, builder, builder.getIndexType());
  if (!scaled)
    return OpFoldResult();

  if (boundary == QuotientBoundary::Lower) {
    auto shifted = subOpFoldResult(scaled, builder.getIndexAttr(divisor - 1),
                                   loc, builder);
    if (!shifted)
      return OpFoldResult();

    if (auto constant = getConstantIntValue(quotientBound)) {
      if (*constant >= 1)
        return scaled;
      return shifted;
    }

    Value quotientBoundValue =
        materializeIndexValue(quotientBound, loc, builder);
    Value scaledValue = materializeIndexValue(scaled, loc, builder);
    Value shiftedValue = materializeIndexValue(shifted, loc, builder);
    if (!quotientBoundValue || !scaledValue || !shiftedValue)
      return OpFoldResult();

    Value useScaled = builder.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::sge, quotientBoundValue,
        builder.create<arith::ConstantIndexOp>(loc, 1));
    return builder
        .create<arith::SelectOp>(loc, useScaled, scaledValue, shiftedValue)
        .getResult();
  } else { // boundary == QuotientBoundary::Upper
    auto shifted = addOpFoldResult(scaled, builder.getIndexAttr(divisor - 1),
                                   loc, builder, builder.getIndexType());
    if (!shifted)
      return OpFoldResult();

    if (auto constant = getConstantIntValue(quotientBound)) {
      if (*constant >= 0)
        return shifted;
      return scaled;
    }

    Value quotientBoundValue =
        materializeIndexValue(quotientBound, loc, builder);
    Value shiftedValue = materializeIndexValue(shifted, loc, builder);
    Value scaledValue = materializeIndexValue(scaled, loc, builder);
    if (!quotientBoundValue || !shiftedValue || !scaledValue)
      return OpFoldResult();

    Value useShifted = builder.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::sge, quotientBoundValue,
        builder.create<arith::ConstantIndexOp>(loc, 0));
    return builder
        .create<arith::SelectOp>(loc, useShifted, shiftedValue, scaledValue)
        .getResult();
  }
}

static Value unwrapRuntimeExtentUnsignedOperand(Value operand,
                                                const Location &loc,
                                                OpBuilder &builder) {
  if (auto extend = operand.getDefiningOp<arith::ExtUIOp>())
    return extend.getIn();

  auto splat = operand.getDefiningOp<triton::SplatOp>();
  if (!splat)
    return Value();
  auto extend = splat.getSrc().getDefiningOp<arith::ExtUIOp>();
  if (!extend)
    return Value();

  auto resultType = dyn_cast<RankedTensorType>(splat.getType());
  if (!resultType || !isa<IntegerType>(extend.getIn().getType()))
    return Value();
  auto narrowedType =
      RankedTensorType::get(resultType.getShape(), extend.getIn().getType(),
                            resultType.getEncoding());
  return builder.create<triton::SplatOp>(loc, narrowedType, extend.getIn());
}

// Follow an i1 tensor to its init only when all corresponding loop edges
// forward the same value. A while may permute condition/result slots, so do
// not assume its before and after argument numbers are interchangeable.
Value getInvariantLoopMaskInit(BlockArgument argument) {
  Operation *parent = argument.getOwner()->getParentOp();
  if (auto loop = dyn_cast<scf::ForOp>(parent)) {
    if (argument == loop.getInductionVar())
      return {};
    unsigned slot = argument.getArgNumber() - 1;
    auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
    return yield.getOperand(slot) == argument ? loop.getInitArgs()[slot]
                                              : Value();
  }
  if (auto loop = dyn_cast<scf::WhileOp>(parent)) {
    auto condition = loop.getConditionOp();
    auto yield = loop.getYieldOp();
    BlockArgument before, after;
    if (argument.getOwner() == &loop.getBefore().front()) {
      before = argument;
      after = dyn_cast<BlockArgument>(yield.getOperand(before.getArgNumber()));
      if (!after || after.getOwner() != &loop.getAfter().front() ||
          condition.getArgs()[after.getArgNumber()] != before)
        return {};
    } else {
      after = argument;
      before =
          dyn_cast<BlockArgument>(condition.getArgs()[after.getArgNumber()]);
      if (!before || before.getOwner() != &loop.getBefore().front() ||
          yield.getOperand(before.getArgNumber()) != after)
        return {};
    }
    return loop.getInits()[before.getArgNumber()];
  }
  return {};
}

} // namespace

OpFoldResult MaskState::clampToNonNegativeIndex(const OpFoldResult value,
                                                const Location &loc,
                                                OpBuilder &builder,
                                                bool clampDynamic) const {
  if (auto cst = getConstantIntValue(value)) {
    return builder.getIndexAttr(std::max<int64_t>(0, *cst));
  }

  // Only minStates needs the dynamic clamp (disjoint intersection -> negative
  // extent); the cmp paths are already non-negative, and clamping them
  // regressed the atomic max/min UT.
  if (clampDynamic) {
    return maxOpFoldResult(value, builder.getIndexAttr(0), loc, builder);
  }
  return value;
}

LogicalResult MaskState::parse(Value operand, const Location &loc,
                               OpBuilder &builder) {
  Type operandType = operand.getType();
  if (isa<IntegerType>(operandType) || operandType.isIndex()) {
    return parseIntScalar(operand, loc, builder);
  }

  if (auto blockArgument = dyn_cast<BlockArgument>(operand)) {
    auto parentOp = blockArgument.getOwner()->getParentOp();
    if (auto loopOp = dyn_cast<LoopLikeOpInterface>(parentOp)) {
      auto type = dyn_cast<RankedTensorType>(operand.getType());
      if (type && type.getElementType().isInteger(1)) {
        Value init = getInvariantLoopMaskInit(blockArgument);
        return init ? parse(init, loc, builder) : failure();
      }
      OpOperand *initArgOperand = loopOp.getTiedLoopInit(blockArgument);
      if (initArgOperand) {
        if (!isa<ShapedType>(operand.getType()))
          return failure();

        // Parse the init value to get the base range structure
        if (failed(parse(initArgOperand->get(), loc, builder)))
          return failure();

        // Only scf.for loops are handled
        auto forOp = dyn_cast<scf::ForOp>(parentOp);
        if (!forOp)
          return failure();

        auto increment = getLoopIncrement(forOp, blockArgument);
        if (!increment)
          return failure();
        if (*increment == 0)
          return success();

        // The iteration count n = (iv - lb) / step relates the induction
        // variable to the per-iteration increment: current = init + n*delta.
        // lb/step may be dynamic; cast to index and compute at runtime.
        FailureOr<Value> ivIndex = castIntegerLike(
            builder, loc, forOp.getInductionVar(), builder.getIndexType());
        if (failed(ivIndex))
          return failure();

        Value iterCount = *ivIndex;

        // iterCount = iv - lb  (handle dynamic or constant lb)
        auto lb = getConstantIntValue(forOp.getLowerBound());
        if (!lb || *lb != 0) {
          FailureOr<Value> lbIndex = castIntegerLike(
              builder, loc, forOp.getLowerBound(), builder.getIndexType());
          if (failed(lbIndex))
            return failure();
          iterCount = builder.create<arith::SubIOp>(loc, iterCount, *lbIndex);
        }

        // iterCount = (iv - lb) / step  (handle dynamic or constant step)
        auto stepCst = getConstantIntValue(forOp.getStep());
        if (stepCst && *stepCst == 0)
          return failure();
        if (!stepCst || *stepCst != 1) {
          FailureOr<Value> stepIndex = castIntegerLike(
              builder, loc, forOp.getStep(), builder.getIndexType());
          if (failed(stepIndex))
            return failure();
          iterCount =
              builder.create<arith::DivSIOp>(loc, iterCount, *stepIndex);
        }

        OpFoldResult offset =
            mulOpFoldResult(iterCount, builder.getIndexAttr(*increment), loc,
                            builder, builder.getIndexType());
        if (!offset)
          return failure();
        if (this->transform.hasTransform()) {
          // The loop shifts the transformed value by increment each iteration.
          return accumulatePostScalar(offset, /*isSubtract=*/false, loc,
                                      builder);
        }

        if (this->start && this->end) {
          this->start = addOpFoldResult(this->start, offset, loc, builder,
                                        builder.getIndexType());
          this->end = addOpFoldResult(this->end, offset, loc, builder,
                                      builder.getIndexType());
          if (!this->start || !this->end)
            return failure();
        } else if (this->scalar) {
          this->scalar = addOpFoldResult(this->scalar, offset, loc, builder,
                                         builder.getIndexType());
          if (!this->scalar)
            return failure();
        } else {
          return failure();
        }
        return success();
      }
    }
  }

  auto definingOp = operand.getDefiningOp();
  if (!definingOp)
    return failure();

  LLVM_DEBUG({
    llvm::dbgs() << "[MaskState]==> parse op\n"
                 << *definingOp << "\n[MaskState]<==\n";
  });
  return TypeSwitch<Operation *, LogicalResult>(definingOp)
      .Case<arith::ConstantOp>(
          [&](auto op) { return this->parseConstant(op, loc, builder); })
      .Case<arith::AddIOp>(
          [&](auto op) { return this->parseAdd(op, loc, builder); })
      .Case<arith::SubIOp>(
          [&](auto op) { return this->parseSub(op, loc, builder); })
      .Case<arith::AndIOp>(
          [&](auto op) { return this->parseAnd(op, loc, builder); })
      .Case<arith::CmpIOp>(
          [&](auto op) { return this->parseCmp(op, loc, builder); })
      .Case<triton::MakeRangeOp>(
          [&](auto op) { return this->parseMakeRange(op, loc, builder); })
      .Case<triton::BroadcastOp>(
          [&](auto op) { return this->parseBroadcast(op, loc, builder); })
      .Case<triton::SplatOp>(
          [&](auto op) { return this->parseSplat(op, loc, builder); })
      .Case<triton::ExpandDimsOp>(
          [&](auto op) { return this->parseExpandDims(op, loc, builder); })
      .Case<arith::ExtSIOp>(
          [&](auto op) { return this->parse(op.getIn(), loc, builder); })
      .Case<arith::MulIOp>(
          [&](auto op) { return this->parseMul(op, loc, builder); })
      .Case<arith::DivSIOp>(
          [&](auto op) { return this->parseDiv(op, loc, builder); })
      .Case<arith::SelectOp>(
          [&](auto op) { return this->parseSel(op, loc, builder); })
      .Case<tensor::InsertOp>(
          [&](auto op) { return this->parseInsert(op, loc, builder); })
      .Default([&](Operation *op) { return failure(); });
}

// extractSlice
tensor::ExtractSliceOp MaskState::getExtractSlice(Value source,
                                                  const Location &loc,
                                                  OpBuilder &builder) const {
  auto sourceRType = cast<RankedTensorType>(source.getType());
  SmallVector<OpFoldResult> strides(getRank(), builder.getIndexAttr(1));

  auto dstRType = tensor::ExtractSliceOp::inferResultType(sourceRType, offsets,
                                                          dims, strides);
  return builder.create<tensor::ExtractSliceOp>(loc, dstRType, source, offsets,
                                                dims, strides);
}

tensor::ExtractSliceOp MaskState::getExtractSlice(
    Value source, const Location &loc, OpBuilder &builder,
    SmallVector<OpFoldResult> offsets, SmallVector<OpFoldResult> dims) const {
  auto sourceRType = cast<RankedTensorType>(source.getType());
  SmallVector<OpFoldResult> strides(getRank(), builder.getIndexAttr(1));

  auto dstRType = tensor::ExtractSliceOp::inferResultType(sourceRType, offsets,
                                                          dims, strides);
  return builder.create<tensor::ExtractSliceOp>(loc, dstRType, source, offsets,
                                                dims, strides);
}

// insertSlice
tensor::InsertSliceOp MaskState::getInsertSlice(Value source, Value dest,
                                                const Location &loc,
                                                OpBuilder &builder) const {
  SmallVector<OpFoldResult> strides(getRank(), builder.getIndexAttr(1));
  return builder.create<tensor::InsertSliceOp>(loc, source, dest, offsets, dims,
                                               strides);
}

tensor::InsertSliceOp
MaskState::getInsertSlice(Value source, Value dest, const Location &loc,
                          OpBuilder &builder, SmallVector<OpFoldResult> offsets,
                          SmallVector<OpFoldResult> dims) const {
  SmallVector<OpFoldResult> strides(getRank(), builder.getIndexAttr(1));
  return builder.create<tensor::InsertSliceOp>(loc, source, dest, offsets, dims,
                                               strides);
}

memref::SubViewOp MaskState::getSubview(Value source, const Location &loc,
                                        OpBuilder &builder) const {
  auto sourceType = cast<MemRefType>(source.getType());
  int64_t rank = sourceType.getRank();
  SmallVector<OpFoldResult> strides(rank, builder.getIndexAttr(1));

  SmallVector<OpFoldResult> fixedOffsets(offsets.begin(), offsets.end());
  SmallVector<OpFoldResult> fixedDims(dims.begin(), dims.end());
  fixedOffsets.resize(rank, builder.getIndexAttr(0));
  fixedDims.resize(rank, builder.getIndexAttr(1));

  auto dstType = memref::SubViewOp::inferResultType(sourceType, fixedOffsets,
                                                    fixedDims, strides);
  return builder.create<memref::SubViewOp>(
      loc, cast<MemRefType>(dstType), source, fixedOffsets, fixedDims, strides);
}

// In llvm later version, for each dimension, assert that:
// 0 <= offset < dim_size
// 0 <= offset + (size - 1) *stride < dim_size
// To adatpt to this change, add this verification to avoid llvm assert error
// And currently, in the function calling scenario, the stride coefficient is
// always 1
bool MaskState::isMemrefSubviewValid(Value source, OpBuilder &builder) const {
  auto sourceType = cast<MemRefType>(source.getType());
  int64_t rank = sourceType.getRank();

  SmallVector<OpFoldResult> fixedOffsets(offsets.begin(), offsets.end());
  SmallVector<OpFoldResult> fixedDims(dims.begin(), dims.end());
  fixedOffsets.resize(rank, builder.getIndexAttr(0));
  fixedDims.resize(rank, builder.getIndexAttr(1));

  for (int64_t i = 0; i < rank; ++i) {
    int64_t sourceSize = sourceType.getDimSize(i);
    if (ShapedType::isDynamic(sourceSize))
      continue;
    std::optional<int64_t> offsetVal =
        mlir::getConstantIntValue(fixedOffsets[i]);
    std::optional<int64_t> dimVal = mlir::getConstantIntValue(fixedDims[i]);
    if (offsetVal.has_value() && dimVal.has_value()) {
      if (offsetVal.value() >= sourceSize || offsetVal.value() < 0) {
        LLVM_DEBUG({
          llvm::dbgs() << "MemrefSubview offset check faied at dim " << i
                       << "sourceSize :" << sourceSize
                       << "offsetVal :" << offsetVal << "\n";
        });
        return false;
      }

      int64_t computedEnd = offsetVal.value() + dimVal.value();
      if (computedEnd > sourceSize) {
        LLVM_DEBUG({
          llvm::dbgs() << "MemrefSubview offset end check faied at dim " << i
                       << "dimVal :" << dimVal << "offsetVal :" << offsetVal
                       << "\n";
        });
        return false;
      }
    }
  }
  return true;
}

static memref::SubViewOp createSubview(Value src, const Location &loc,
                                       OpBuilder &builder,
                                       ArrayRef<OpFoldResult> offsets,
                                       ArrayRef<OpFoldResult> sizes,
                                       ArrayRef<OpFoldResult> strides) {
  auto srcType = cast<MemRefType>(src.getType());
  auto dstType =
      memref::SubViewOp::inferResultType(srcType, offsets, sizes, strides);
  return builder.create<memref::SubViewOp>(loc, cast<MemRefType>(dstType), src,
                                           offsets, sizes, strides);
}

LogicalResult MaskState::addStateScalar(const MaskState &state,
                                        const OpFoldResult scalar,
                                        const Location &loc,
                                        OpBuilder &builder) {
  this->transform = state.transform;
  if (state.transform.hasTransform()) {
    if (!state.start || !state.end)
      return failure();
    start = state.start;
    end = state.end;
    if (failed(
            accumulatePostScalar(scalar, /*isSubtract=*/false, loc, builder)))
      return failure();
  } else {
    start = addOpFoldResult(state.start, scalar, loc, builder,
                            builder.getIndexType());
    end = addOpFoldResult(state.end, scalar, loc, builder,
                          builder.getIndexType());
    if (!start || !end)
      return failure();
  }
  dims = state.dims;
  offsets = state.offsets;

  bool allDimsOne = llvm::all_of(state.dims, [](OpFoldResult dim) {
    return getConstantIntValue(dim).value() == std::optional<int64_t>(1);
  });
  if (allDimsOne) {
    if (state.transform.hasTransform())
      return failure();
    this->scalar = this->start;
  }

  return success();
}

LogicalResult MaskState::addStates(const MaskState &lhsState,
                                   const MaskState &rhsState,
                                   const Location &loc, OpBuilder &builder) {
  if (lhsState.scalar && rhsState.scalar) {
    InFlightDiagnostic diag =
        emitWarning(loc)
        << "Unexpected case where both lhs and rhs are scalars";
    return failure();
  }
  if (!lhsState.scalar && !rhsState.scalar) {
    InFlightDiagnostic diag =
        emitWarning(loc)
        << "Unsupported scenario where neither lhs nor rhs is a scalar";
    return failure();
  }

  if (lhsState.scalar) {
    return addStateScalar(rhsState, lhsState.scalar, loc, builder);
  } else {
    return addStateScalar(lhsState, rhsState.scalar, loc, builder);
  }
}

LogicalResult MaskState::subStateScalar(const MaskState &state,
                                        const OpFoldResult scalar,
                                        const Location &loc,
                                        OpBuilder &builder) {
  this->transform = state.transform;
  if (state.transform.hasTransform()) {
    if (!state.start || !state.end)
      return failure();
    start = state.start;
    end = state.end;
    if (failed(accumulatePostScalar(scalar, /*isSubtract=*/true, loc, builder)))
      return failure();
  } else {
    start = subOpFoldResult(state.start, scalar, loc, builder);
    end = subOpFoldResult(state.end, scalar, loc, builder);
    if (!start || !end)
      return failure();
  }
  dims = state.dims;
  offsets = state.offsets;

  bool allDimsOne = llvm::all_of(state.dims, [](OpFoldResult dim) {
    return getConstantIntValue(dim).value() == std::optional<int64_t>(1);
  });
  if (allDimsOne) {
    if (state.transform.hasTransform())
      return failure();
    this->scalar = this->start;
  }

  return success();
}

LogicalResult MaskState::subStates(const MaskState &lhsState,
                                   const MaskState &rhsState,
                                   const Location &loc, OpBuilder &builder) {
  // Contiguous mask indices only keep a monotonic range when subtracting a
  // scalar from a range: (arange - C). scalar - range is rejected.
  if (!lhsState.scalar && rhsState.scalar)
    return subStateScalar(lhsState, rhsState.scalar, loc, builder);

  InFlightDiagnostic diag =
      emitWarning(loc)
      << "Unsupported subi for continuous mask: only (range - scalar) is "
         "supported";
  return failure();
}

// parseCmp subtracts this shift before inverting the product or quotient.
LogicalResult MaskState::accumulatePostScalar(const OpFoldResult &scalar,
                                              bool isSubtract,
                                              const Location &loc,
                                              OpBuilder &builder) {
  if (!this->transform.hasTransform() || !this->start || !this->end)
    return failure();
  auto current = this->transform.postScalar ? this->transform.postScalar
                                            : builder.getIndexAttr(0);
  OpFoldResult updated = isSubtract
                             ? subOpFoldResult(current, scalar, loc, builder)
                             : addOpFoldResult(current, scalar, loc, builder,
                                               builder.getIndexType());
  if (!updated)
    return failure();
  this->transform.postScalar = updated;
  return success();
}

LogicalResult MaskState::mulStateScalar(const MaskState &state,
                                        const OpFoldResult scalar,
                                        const Location &loc,
                                        OpBuilder &builder) {
  auto multiplier = getIntAttr(scalar);
  if (!multiplier || *multiplier <= 0)
    return failure();
  if (!state.start || !state.end)
    return failure();
  if (*multiplier == 1) {
    *this = state;
    return success();
  }
  auto product = state.transform;
  if (state.transform.hasDivision() ||
      llvm::MulOverflow(product.factor, *multiplier, product.factor))
    return failure();

  // (x * k + c) * m = x * (k * m) + c * m.
  product.kind = RangeTransformInfo::Kind::Mul;
  if (product.postScalar) {
    if (auto shift = getConstantIntValue(product.postScalar)) {
      int64_t scaled;
      if (llvm::MulOverflow(*shift, *multiplier, scaled))
        return failure();
      product.postScalar = builder.getIndexAttr(scaled);
    } else {
      product.postScalar =
          mulOpFoldResult(product.postScalar, builder.getIndexAttr(*multiplier),
                          loc, builder, builder.getIndexType());
      if (!product.postScalar)
        return failure();
    }
  }
  *this = state;
  transform = product;
  return success();
}

LogicalResult MaskState::mulStates(const MaskState &lhsState,
                                   const MaskState &rhsState,
                                   const Location &loc, OpBuilder &builder) {
  if (lhsState.scalar && rhsState.scalar) {
    InFlightDiagnostic diag =
        emitWarning(loc)
        << "Unsupported case where both lhs and rhs are scalars";
    return failure();
  }
  if (!lhsState.scalar && !rhsState.scalar) {
    InFlightDiagnostic diag =
        emitWarning(loc)
        << "Unsupported scenario where neither lhs nor rhs is a scalar";
    return failure();
  }

  if (lhsState.scalar) {
    return mulStateScalar(rhsState, lhsState.scalar, loc, builder);
  } else {
    return mulStateScalar(lhsState, rhsState.scalar, loc, builder);
  }
}

LogicalResult MaskState::divStateScalar(const MaskState &state,
                                        const OpFoldResult scalar,
                                        const Location &loc,
                                        OpBuilder &builder) {
  auto quotient = getIntAttr(scalar);
  if (!quotient || *quotient <= 0)
    return failure();
  if (!state.start || !state.end)
    return failure();
  if (*quotient == 1) {
    *this = state;
    return success();
  }
  if (state.transform.hasMultiplication())
    return failure();

  // Re-dividing a quotient that was shifted by a scalar would need
  // `trunc((q + C) / d) == trunc(q / d) + something`, which does not hold
  // when `q + C` crosses zero. Only a provably zero shift is accepted.
  if (state.transform.hasDivision() && state.transform.postScalar) {
    auto shift = getConstantIntValue(state.transform.postScalar);
    if (!shift || *shift != 0)
      return failure();
  }

  // start/end keep the bounds of the value being divided; parseCmp converts
  // a bound on the division result back to numerator bounds.
  int64_t divisor;
  if (llvm::MulOverflow(state.transform.factor, *quotient, divisor))
    return failure();
  start = state.start;
  end = state.end;
  dims = state.dims;
  offsets = state.offsets;
  transform.kind = RangeTransformInfo::Kind::Div;
  transform.factor = divisor;
  transform.postScalar = OpFoldResult();
  return success();
}

LogicalResult MaskState::divStates(const MaskState &lhsState,
                                   const MaskState &rhsState,
                                   const Location &loc, OpBuilder &builder) {
  if (!lhsState.scalar && rhsState.scalar) {
    if (isZeroMaskConstant(rhsState.scalar)) {
      InFlightDiagnostic diag =
          emitError(loc)
          << "Unsupported scenario where rhs is zero constant in divide!";
      return failure();
    }

    return divStateScalar(lhsState, rhsState.scalar, loc, builder);
  }

  InFlightDiagnostic diag = emitWarning(loc)
                            << "Supported scenario where only rhs is a scalar";
  return failure();
}

LogicalResult MaskState::minStates(const MaskState &lhsState,
                                   const MaskState &rhsState,
                                   const Location &loc, OpBuilder &builder) {
  if (lhsState.getRank() != rhsState.getRank()) {
    InFlightDiagnostic diag =
        emitError(loc)
        << "Unexpected case where lhs and rhs have different ranks";
    return failure();
  }

  for (uint32_t i = 0; i < lhsState.getRank(); i++) {
    auto lhsOffset = lhsState.offsets[i];
    auto rhsOffset = rhsState.offsets[i];
    auto newOffset = maxOpFoldResult(lhsOffset, rhsOffset, loc, builder);
    auto lhsDim = lhsState.dims[i];
    auto rhsDim = rhsState.dims[i];
    if (getConstantIntValue(lhsDim) == std::optional<int64_t>(0) ||
        getConstantIntValue(rhsDim) == std::optional<int64_t>(0)) {
      offsets.push_back(newOffset);
      dims.push_back(builder.getIndexAttr(0));
      continue;
    }
    auto lhsEnd = addOpFoldResult(lhsOffset, lhsDim, loc, builder,
                                  builder.getIndexType());
    auto rhsEnd = addOpFoldResult(rhsOffset, rhsDim, loc, builder,
                                  builder.getIndexType());
    auto newEnd = minOpFoldResult(lhsEnd, rhsEnd, loc, builder);
    auto newDim = subOpFoldResult(newEnd, newOffset, loc, builder);
    auto clampedNewDim =
        clampToNonNegativeIndex(newDim, loc, builder, /*clampDynamic=*/true);

    offsets.push_back(newOffset);
    dims.push_back(clampedNewDim);
  }
  return success();
}

// Helper func for MaskState::parse()
LogicalResult MaskState::parseConstant(arith::ConstantOp constOp,
                                       const Location &loc,
                                       OpBuilder &builder) {
  assert(this->isEmpty());

  if (auto attr = dyn_cast<DenseElementsAttr>(constOp.getValue())) {
    auto elementType = attr.getElementType();
    if (!attr.isSplat() || !isa<IntegerType>(elementType))
      return failure();

    // Like tt.splat, a uniform multiplier can pass through expand_dims or
    // broadcast before reaching the multiply. Keep its original rank.
    for (auto dim : attr.getType().getShape()) {
      dims.push_back(builder.getIndexAttr(dim));
      offsets.push_back(builder.getIndexAttr(0));
    }
    if (!elementType.isInteger(1)) {
      this->scalar = builder.getIndexAttr(
          attr.getSplatValue<IntegerAttr>().getValue().getSExtValue());
    }
    return success();
  }
  auto integer = dyn_cast<IntegerAttr>(constOp.getValue());
  if (!integer || !integer.getValue().isSignedIntN(64))
    return failure();
  scalar = builder.getIndexAttr(integer.getInt());
  return success();
}

// parseIntScalar
LogicalResult MaskState::parseIntScalar(Value scalar, const Location &loc,
                                        OpBuilder &builder) {
  assert(this->isEmpty());

  this->scalar = getOpFoldResultOfLayoutInfo(scalar, builder);
  return success();
}

LogicalResult MaskState::parseAdd(arith::AddIOp addOp, const Location &loc,
                                  OpBuilder &builder) {
  assert(this->isEmpty());
  MaskState lhsState;
  if (failed(lhsState.parse(addOp.getLhs(), loc, builder))) {
    return failure();
  }

  MaskState rhsState;
  if (failed(rhsState.parse(addOp.getRhs(), loc, builder))) {
    return failure();
  }
  return this->addStates(lhsState, rhsState, loc, builder);
}

LogicalResult MaskState::parseSub(arith::SubIOp subOp, const Location &loc,
                                  OpBuilder &builder) {
  assert(this->isEmpty());
  MaskState lhsState;
  if (failed(lhsState.parse(subOp.getLhs(), loc, builder))) {
    return failure();
  }

  MaskState rhsState;
  if (failed(rhsState.parse(subOp.getRhs(), loc, builder))) {
    return failure();
  }
  return this->subStates(lhsState, rhsState, loc, builder);
}

LogicalResult MaskState::parseMul(arith::MulIOp mulOp, const Location &loc,
                                  OpBuilder &builder) {
  assert(this->isEmpty());
  MaskState lhsState;
  if (failed(lhsState.parse(mulOp.getLhs(), loc, builder))) {
    return failure();
  }

  MaskState rhsState;
  if (failed(rhsState.parse(mulOp.getRhs(), loc, builder))) {
    return failure();
  }
  return this->mulStates(lhsState, rhsState, loc, builder);
}

LogicalResult MaskState::parseDiv(arith::DivSIOp divOp, const Location &loc,
                                  OpBuilder &builder) {
  assert(this->isEmpty());
  MaskState lhsState;
  if (failed(lhsState.parse(divOp.getLhs(), loc, builder))) {
    return failure();
  }

  MaskState rhsState;
  if (failed(rhsState.parse(divOp.getRhs(), loc, builder))) {
    return failure();
  }
  return this->divStates(lhsState, rhsState, loc, builder);
}

LogicalResult MaskState::parseAnd(arith::AndIOp andOp, const Location &loc,
                                  OpBuilder &builder) {
  assert(this->isEmpty());
  MaskState lhsState;
  if (failed(lhsState.parse(andOp.getLhs(), loc, builder)) ||
      !lhsState.isMask()) {
    return failure();
  }

  MaskState rhsState;
  if (failed(rhsState.parse(andOp.getRhs(), loc, builder)) ||
      !rhsState.isMask()) {
    return failure();
  }

  if (!lhsState.isMask() && !rhsState.isMask()) {
    return failure();
  }

  // Only support both lhs and rhs satisfy `isMask` condition
  return this->minStates(lhsState, rhsState, loc, builder);
}

LogicalResult MaskState::parseSel(arith::SelectOp selOp, const Location &loc,
                                  OpBuilder &builder) {
  assert(this->isEmpty());
  auto trueValue = selOp.getTrueValue();
  auto falseValue = selOp.getFalseValue();

  MaskState condState;
  auto condition = selOp.getCondition();
  auto cmpOp = condition.getDefiningOp<arith::CmpIOp>();
  if (!cmpOp || failed(condState.parse(condition, loc, builder))) {
    return failure();
  }

  MaskState trueState;
  if (failed(trueState.parse(trueValue, loc, builder)) || !trueState.scalar) {
    return failure();
  }

  MaskState falseState;
  if (failed(falseState.parse(falseValue, loc, builder)) ||
      !falseState.scalar) {
    return failure();
  }

  auto trueScalar =
      dyn_cast_if_present<IntegerAttr>(dyn_cast<Attribute>(trueState.scalar));
  auto falseScalar =
      dyn_cast_if_present<IntegerAttr>(dyn_cast<Attribute>(falseState.scalar));

  if (trueScalar && falseScalar) {
    if (trueScalar.getInt() == 1 && falseScalar.getInt() == 0) {
      start = condState.start;
      end = condState.end;
      dims = condState.dims;
      offsets = condState.offsets;
      return success();
    }
  }

  return failure();
}

LogicalResult MaskState::parseCmp(arith::CmpIOp cmpOp, const Location &loc,
                                  OpBuilder &builder) {
  assert(this->isEmpty());
  auto predicate = cmpOp.getPredicate();
  bool isProvenRuntimeExtentUnsignedMask =
      cmpOp->hasAttr(
          mlir::triton::memory_access::IATRuntimeExtentUnsignedMaskTAG) ||
      cmpOp->hasAttr(
          mlir::triton::memory_access::PTSMRuntimeExtentUnsignedMaskTAG);
  bool isTaggedUnsignedUpperBound = isProvenRuntimeExtentUnsignedMask &&
                                    (predicate == arith::CmpIPredicate::ult ||
                                     predicate == arith::CmpIPredicate::ule);
  if (predicate != arith::CmpIPredicate::slt &&
      predicate != arith::CmpIPredicate::sle &&
      predicate != arith::CmpIPredicate::sge &&
      predicate != arith::CmpIPredicate::sgt &&
      predicate != arith::CmpIPredicate::eq &&
      predicate != arith::CmpIPredicate::ne && !isTaggedUnsignedUpperBound) {
    LLVM_DEBUG({ llvm::dbgs() << "Unsupported cmpi predicate\n"; });
    return failure();
  }

  MaskState lhsState;
  MaskState rhsState;
  auto lhs = cmpOp.getLhs();
  auto rhs = cmpOp.getRhs();

  if (isTaggedUnsignedUpperBound) {
    lhs = unwrapRuntimeExtentUnsignedOperand(lhs, loc, builder);
    rhs = unwrapRuntimeExtentUnsignedOperand(rhs, loc, builder);
    if (!lhs || !rhs)
      return failure();
    predicate = predicate == arith::CmpIPredicate::ult
                    ? arith::CmpIPredicate::slt
                    : arith::CmpIPredicate::sle;
  }

  if (predicate == arith::CmpIPredicate::ne) {
    auto selOp = lhs.getDefiningOp<arith::SelectOp>();
    auto constantOp = rhs.getDefiningOp<arith::ConstantOp>();
    if (!selOp || !constantOp) {
      return failure();
    }
  }

  if (failed(lhsState.parse(lhs, loc, builder))) {
    return failure();
  }

  if (failed(rhsState.parse(rhs, loc, builder))) {
    return failure();
  }

  if (!(!lhsState.scalar && rhsState.scalar)) {
    InFlightDiagnostic diag = emitWarning(loc)
                              << "[MaskState] Unsupported cmpi scenario";
    return failure();
  }

  int32_t cmpDim = -1;
  for (int32_t i = 0; i < lhsState.getRank(); i++) {
    auto constDimLength = getConstantIntValue(lhsState.dims[i]);
    if (!constDimLength || constDimLength.value() != 1) {
      if (cmpDim != -1) {
        InFlightDiagnostic diag = emitWarning(loc)
                                  << "Unsupported cmpi with more than one  "
                                     "dimension with size larger than 1";
        return failure();
      }
      cmpDim = i;
    }
  }

  if (cmpDim == -1)
    return failure();

  // Products handle sle/sgt directly with floor division on the original bound.
  const bool hasMultiplication = lhsState.transform.hasMultiplication();
  if (!hasMultiplication && (predicate == arith::CmpIPredicate::sle ||
                             predicate == arith::CmpIPredicate::sgt)) {
    auto rhsPlusOne = addOpFoldResult(rhsState.scalar, builder.getIndexAttr(1),
                                      loc, builder, builder.getIndexType());
    if (!rhsPlusOne)
      return failure();
    rhsState.scalar = rhsPlusOne;
    predicate = predicate == arith::CmpIPredicate::sle
                    ? arith::CmpIPredicate::slt
                    : arith::CmpIPredicate::sge;
  }

  // Both products and quotients compare f(x) + C against B. Remove C
  // before inverting f, assuming B - C is representable in index.
  if (auto shift = lhsState.transform.postScalar) {
    rhsState.scalar = subOpFoldResult(rhsState.scalar, shift, loc, builder);
    if (!rhsState.scalar)
      return failure();
  }
  if (hasMultiplication)
    return parseProductComparison(cmpOp, lhsState, rhsState.scalar, cmpDim,
                                  *this, loc, builder);

  this->offsets = lhsState.offsets;
  this->dims = lhsState.dims;
  const int64_t divisor = lhsState.transform.factor;
  const bool hasDivision = lhsState.transform.hasDivision();
  switch (predicate) {
  case arith::CmpIPredicate::slt:
  case arith::CmpIPredicate::sge: {
    OpFoldResult bound = rhsState.scalar;
    if (hasDivision) {
      // for q = trunc(v / d), q < K <=> v < Lower(K) and q >= K <=> v >=
      // Lower(K).
      bound = quotientBoundToNumeratorBound(
          bound, divisor, QuotientBoundary::Lower, loc, builder);
    }
    if (!bound)
      return failure();

    auto realBound = maxOpFoldResult(lhsState.start, bound, loc, builder);
    realBound = minOpFoldResult(lhsState.end, realBound, loc, builder);
    if (!realBound)
      return failure();
    if (predicate == arith::CmpIPredicate::slt) {
      auto newDim = subOpFoldResult(realBound, lhsState.start, loc, builder);
      auto clampedNewDim = clampToNonNegativeIndex(newDim, loc, builder);
      this->dims[cmpDim] = clampedNewDim;
    } else { // predicate == arith::CmpIPredicate::sge
      auto newOffset = subOpFoldResult(realBound, lhsState.start, loc, builder);
      auto newDim = subOpFoldResult(lhsState.end, realBound, loc, builder);
      auto clampedNewDim = clampToNonNegativeIndex(newDim, loc, builder);
      this->offsets[cmpDim] = newOffset;
      this->dims[cmpDim] = clampedNewDim;
    }
    break;
  }
  case arith::CmpIPredicate::eq: {
    if (!hasDivision) {
      auto newOffset =
          subOpFoldResult(rhsState.scalar, lhsState.start, loc, builder);
      this->offsets[cmpDim] = newOffset;
      this->dims[cmpDim] = builder.getIndexAttr(1);
      break;
    }
    // `numerator // divisor == rhs` covers the whole quotient block. Intersect
    // the block with the numerator bounds so the resulting interval stays
    // inside [start, end) even when the block lies outside the range.
    // for q = trunc(v / d), q == K <=> Lower(K) <= v <= Upper(K)
    auto lowerBound = quotientBoundToNumeratorBound(
        rhsState.scalar, divisor, QuotientBoundary::Lower, loc, builder);
    auto upperInclusive = quotientBoundToNumeratorBound(
        rhsState.scalar, divisor, QuotientBoundary::Upper, loc, builder);
    if (!lowerBound || !upperInclusive)
      return failure();
    auto upperExclusive =
        addOpFoldResult(upperInclusive, builder.getIndexAttr(1), loc, builder,
                        builder.getIndexType());
    if (!upperExclusive)
      return failure();

    auto lowerClamped =
        maxOpFoldResult(lhsState.start, lowerBound, loc, builder);
    auto realStart = minOpFoldResult(lhsState.end, lowerClamped, loc, builder);
    auto upperClamped =
        maxOpFoldResult(lhsState.start, upperExclusive, loc, builder);
    auto realEnd = minOpFoldResult(lhsState.end, upperClamped, loc, builder);
    if (!realStart || !realEnd)
      return failure();
    auto newOffset = subOpFoldResult(realStart, lhsState.start, loc, builder);
    auto newDim = subOpFoldResult(realEnd, realStart, loc, builder);
    auto clampedNewDim = clampToNonNegativeIndex(newDim, loc, builder);
    if (!newOffset)
      return failure();

    this->offsets[cmpDim] = newOffset;
    this->dims[cmpDim] = clampedNewDim;
    break;
  }
  case arith::CmpIPredicate::ne: {
    // only support lhs != 0
    if (hasDivision)
      return failure();
    auto rhsScalar = dyn_cast<IntegerAttr>(cast<Attribute>(rhsState.scalar));
    if (!rhsScalar || rhsScalar.getInt() != 0) {
      return failure();
    }

    start = lhsState.start;
    end = lhsState.end;
    break;
  }
  default:
    return failure();
  }
  // The resulting mask state is expressed on the numerator directly again.
  this->transform = RangeTransformInfo();
  return success();
}

LogicalResult MaskState::parseMakeRange(triton::MakeRangeOp rangeOp,
                                        const Location &loc,
                                        OpBuilder &builder) {
  assert(this->isEmpty());
  auto shape = cast<ShapedType>(rangeOp.getType()).getShape();
  int64_t start = rangeOp.getStartAttr().getInt();
  int64_t end = rangeOp.getEndAttr().getInt();
  auto stride = (end - start + shape[0] - 1) / shape[0];

  if (stride != 1) {
    InFlightDiagnostic diag =
        emitWarning(loc)
        << "stride must be 1 for make_range whose result is used "
           "as load or store masks";
    return failure();
  }

  this->start = builder.getIndexAttr(start);
  this->end = builder.getIndexAttr(end);
  this->dims.push_back(builder.getIndexAttr(shape[0]));
  this->offsets.push_back(builder.getIndexAttr(0));
  return success();
}

LogicalResult MaskState::parseBroadcast(triton::BroadcastOp broadcastOp,
                                        const Location &loc,
                                        OpBuilder &builder) {
  assert(this->isEmpty());
  auto src = broadcastOp.getSrc();
  auto dst = broadcastOp.getResult();
  assert(isa<ShapedType>(src.getType()) &&
         "input to tt.broadcast should be a tensor");

  auto srcShape = cast<ShapedType>(src.getType()).getShape();
  auto dstShape = cast<ShapedType>(dst.getType()).getShape();
  assert(srcShape.size() == dstShape.size() &&
         "rank of source and destination should match");

  if (failed(parse(src, loc, builder))) {
    return failure();
  }
  // Expanding a one-element range repeats its value. It cannot serve as
  // the unit-stride axis of a product comparison.
  if (start && !scalar &&
      cast<ShapedType>(src.getType()).getNumElements() == 1 &&
      srcShape != dstShape)
    return failure();
  for (size_t i = 0; i < srcShape.size(); i++) {
    if (srcShape[i] == dstShape[i])
      continue;
    else if (srcShape[i] < dstShape[i])
      this->dims[i] = builder.getIndexAttr(dstShape[i]);
    else
      llvm_unreachable("unexpected dimensions used in broadcast");
  }
  return success();
}

LogicalResult MaskState::parseSplat(triton::SplatOp splatOp,
                                    const Location &loc, OpBuilder &builder) {
  assert(this->isEmpty());

  auto src = splatOp.getSrc();
  auto dst = splatOp.getResult();
  auto dstShape = cast<ShapedType>(dst.getType()).getShape();

  if (!isa<IntegerType>(src.getType())) {
    InFlightDiagnostic diag =
        emitWarning(loc)
        << "splat source must be an integer scalar for load/store masks";
    return failure();
  }

  if (failed(this->parse(src, loc, builder)))
    return failure();

  // A uniform boolean mask covers either the whole tensor or no elements.
  // Its other uses (including numerical and indirect-memory consumers) must
  // not change the active extent of the memory access being analyzed.
  if (src.getType().isInteger(1)) {
    for (auto s : dstShape) {
      auto currentDim = mulOpFoldResult(builder.getIndexAttr(s), this->scalar,
                                        loc, builder, builder.getIndexType());
      this->dims.push_back(currentDim);
      this->offsets.push_back(builder.getIndexAttr(0));
    }

    this->scalar = nullptr;
    return success();
  }

  for (auto s : dstShape) {
    this->dims.push_back(builder.getIndexAttr(s));
    this->offsets.push_back(builder.getIndexAttr(0));
  }
  return success();
}

LogicalResult MaskState::parseExpandDims(triton::ExpandDimsOp expandDimsOp,
                                         const Location &loc,
                                         OpBuilder &builder) {
  assert(this->isEmpty());

  if (failed(this->parse(expandDimsOp.getSrc(), loc, builder))) {
    return failure();
  }

  auto dstShape =
      cast<ShapedType>(expandDimsOp.getResult().getType()).getShape();
  auto axis = expandDimsOp.getAxis();
  assert(dstShape[axis] == 1 &&
         "Expect changed dimention to be 1 in expand_dims");
  this->dims.insert(this->dims.begin() + axis, builder.getIndexAttr(1));
  this->offsets.insert(this->offsets.begin() + axis, builder.getIndexAttr(0));

  return success();
}

LogicalResult MaskState::parseInsert(tensor::InsertOp insertOp,
                                     const Location &loc, OpBuilder &builder) {
  if (auto tensorType = dyn_cast<RankedTensorType>(insertOp.getType())) {
    if (llvm::all_of(tensorType.getShape(),
                     [](int64_t dim) { return dim == 1; })) {
      SmallVector<Value> indices(
          tensorType.getRank(), builder.create<arith::ConstantIndexOp>(loc, 0));
      auto scalarlizeTensor =
          builder.create<tensor::ExtractOp>(loc, insertOp, indices).getResult();
      this->offsets = SmallVector<OpFoldResult>(tensorType.getRank(),
                                                builder.getIndexAttr(0));
      this->dims = SmallVector<OpFoldResult>(tensorType.getRank(),
                                             builder.getIndexAttr(1));
      this->scalar = getOpFoldResultOfLayoutInfo(scalarlizeTensor, builder);
      return success();
    }
  }
  return failure();
}

void MaskState::eraseInsertedOps(Operation *rawOp, PatternRewriter &rewriter) {
  auto moduleOp = rawOp->getParentOfType<ModuleOp>();
  SmallVector<Operation *> worklist;
  moduleOp->walk([&](Operation *op) {
    if (isOpTriviallyDead(op) && op->use_empty()) {
      worklist.push_back(op);
    }
  });
  while (!worklist.empty()) {
    Operation *op = worklist.pop_back_val();
    if (!isOpTriviallyDead(op) || !op->use_empty()) {
      continue;
    }
    if (!op->getBlock()) {
      continue;
    }
    SmallVector<Operation *> operandDefOps;
    for (Value value : op->getOperands()) {
      if (auto defOp = value.getDefiningOp()) {
        if (defOp->getBlock()) {
          operandDefOps.push_back(defOp);
        }
      }
    }
    LLVM_DEBUG({
      llvm::dbgs() << "[MaskState]==> inserted op: \n"
                   << *op << "\n[MaskState]<== is removed\n";
    });

    rewriter.eraseOp(op);
    for (auto defOp : operandDefOps) {
      worklist.push_back(defOp);
    }
  }
}

// Recursively collect all leaf operands of a nested arith::AndIOp tree.
// This function also normalizes masks by distributing broadcast over andi
//   broadcast(andi(a, b)) = andi(broadcast(a), broadcast(b))
// so that inner AND operands nested inside a broadcast are still reachable.
static void collectAndLeaves(Value mask, SmallVectorImpl<Value> &leaves,
                             Location loc, PatternRewriter &rewriter) {
  if (auto andOp = mask.getDefiningOp<arith::AndIOp>()) {
    collectAndLeaves(andOp.getLhs(), leaves, loc, rewriter);
    collectAndLeaves(andOp.getRhs(), leaves, loc, rewriter);
  } else if (auto broadcastOp = mask.getDefiningOp<triton::BroadcastOp>()) {
    // Distribute broadcast over andi so we can inspect each factor separately.
    if (auto innerAnd = broadcastOp.getSrc().getDefiningOp<arith::AndIOp>()) {
      Type dstType = mask.getType();
      Value broadcastA =
          rewriter.create<triton::BroadcastOp>(loc, dstType, innerAnd.getLhs())
              .getResult();
      Value broadcastB =
          rewriter.create<triton::BroadcastOp>(loc, dstType, innerAnd.getRhs())
              .getResult();
      collectAndLeaves(broadcastA, leaves, loc, rewriter);
      collectAndLeaves(broadcastB, leaves, loc, rewriter);
    } else {
      leaves.push_back(mask);
    }
  } else {
    leaves.push_back(mask);
  }
}

// Decompose an AND-tree mask into its continuous and discrete leaf components
// so that we can use contMask to bound GM accesses while discMask still drives
// the per-element selection.
MaskDecomposition decomposeAndMask(Operation *op, Value mask,
                                   const Location &loc,
                                   PatternRewriter &rewriter) {
  SmallVector<Value> leaves;
  collectAndLeaves(mask, leaves, loc, rewriter);

  SmallVector<Value> contLeaves;
  SmallVector<Value> discLeaves;

  for (Value leaf : leaves) {
    MaskState st;
    if (st.parse(leaf, loc, rewriter).succeeded()) {
      if (st.isMask())
        contLeaves.push_back(leaf);
      else
        discLeaves.push_back(leaf);
    } else {
      discLeaves.push_back(leaf);
    }
  }

  Value contMask = nullptr;
  for (Value v : contLeaves)
    contMask =
        contMask ? rewriter.create<arith::AndIOp>(loc, contMask, v).getResult()
                 : v;

  Value discMask = nullptr;
  for (Value v : discLeaves)
    discMask =
        discMask ? rewriter.create<arith::AndIOp>(loc, discMask, v).getResult()
                 : v;

  return {contMask, discMask};
}

std::optional<MaskState> runMaskAnalysis(Operation *op, OpBuilder &builder) {
  if (auto loadOp = dyn_cast<triton::LoadOp>(op)) {
    return runMaskAnalysisImpl(loadOp, builder);
  }
  if (auto storeOp = dyn_cast<triton::StoreOp>(op)) {
    return runMaskAnalysisImpl(storeOp, builder);
  }
  if (auto atomicRMWOp = dyn_cast<triton::AtomicRMWOp>(op)) {
    return runMaskAnalysisImpl(atomicRMWOp, builder);
  }
  return std::nullopt;
}

} // namespace triton

} // namespace mlir
