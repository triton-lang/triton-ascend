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

#include "TritonMemoryAccess/Analysis/MaskAnalysis.h"
#include "TritonMemoryAccess/Analysis/PtrAnalysis.h"
#include "TritonMemoryAccess/Utils/MemoryAccessTags.h"
#include "TritonMemoryAccess/Utils/OpFoldResultUtils.h"
#include "TritonMemoryAccess/Utils/PtrAnalysisUtils.h"
#include "mlir/IR/IRMapping.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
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

  OpBuilder::InsertionGuard insertGuard(builder);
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

        unsigned slot = blockArgument.getArgNumber() - 1;
        if (slot >= forOp.getYieldedValues().size())
          return failure();
        Value yielded = forOp.getYieldedValues()[slot];
        if (yielded == operand) {
          // iter_arg is unchanged across iterations: the init value is the
          // current value, so the parsed state needs no adjustment.
          return success();
        }

        // Detect yield == iter_arg + const_tensor (or const_tensor + iter_arg).
        auto addOp = yielded.getDefiningOp<arith::AddIOp>();
        if (!addOp)
          return failure();
        Value incrementValue;
        if (addOp.getLhs() == operand)
          incrementValue = addOp.getRhs();
        else if (addOp.getRhs() == operand)
          incrementValue = addOp.getLhs();
        else
          return failure();

        // The increment must be a splat integer constant tensor or a scalar
        // integer constant (i.e. iteration-independent).
        auto constOp = incrementValue.getDefiningOp<arith::ConstantOp>();
        if (!constOp)
          return failure();
        int64_t increment = 0;
        if (auto denseAttr = dyn_cast<DenseElementsAttr>(constOp.getValue())) {
          if (!denseAttr.isSplat() ||
              !isa<IntegerType>(denseAttr.getElementType()))
            return failure();
          increment = denseAttr.getSplatValue<IntegerAttr>().getInt();
        } else if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue())) {
          increment = intAttr.getInt();
        } else {
          return failure();
        }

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
            mulOpFoldResult(iterCount, builder.getIndexAttr(increment), loc,
                            builder, builder.getIndexType());
        if (!offset)
          return failure();
        if (this->division.hasDivision()) {
          // The carried value is the result of a division, so the loop shifts
          // its quotient by `increment` each iteration. Keep the numerator
          // bounds and accumulate the shift on the quotient side.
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
      .Case<triton::TransOp>([&](triton::TransOp trans) {
        MaskState input;
        if (failed(input.parse(trans.getSrc(), loc, builder)) ||
            !input.isMask())
          return failure();
        for (int32_t axis : trans.getOrder()) {
          offsets.push_back(input.offsets[axis]);
          dims.push_back(input.dims[axis]);
        }
        return success();
      })
      .Case<triton::BroadcastOp>(
          [&](auto op) { return this->parseBroadcast(op, loc, builder); })
      .Case<triton::SplatOp>(
          [&](auto op) { return this->parseSplat(op, loc, builder); })
      .Case<triton::ExpandDimsOp>(
          [&](auto op) { return this->parseExpandDims(op, loc, builder); })
      .Case<arith::ExtSIOp>(
          [&](auto op) { return this->parse(op.getIn(), loc, builder); })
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
  this->division = state.division;
  if (state.division.hasDivision()) {
    // The scalar applies to the division result, not to the numerator.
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
    if (state.division.hasDivision())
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
  this->division = state.division;
  if (state.division.hasDivision()) {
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
    if (state.division.hasDivision())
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

// A scalar applied to the division result cannot be folded into the numerator
// bounds: `arith.divsi` truncates towards zero, so shifting the numerator does
// not shift the quotient by the same amount once the result crosses zero.
// Accumulate it on the quotient side instead; parseCmp subtracts it from the
// comparison bound.
LogicalResult MaskState::accumulatePostScalar(const OpFoldResult &scalar,
                                              bool isSubtract,
                                              const Location &loc,
                                              OpBuilder &builder) {
  if (!this->division.hasDivision() || !this->start || !this->end)
    return failure();
  auto current = this->division.postScalar ? this->division.postScalar
                                           : builder.getIndexAttr(0);
  OpFoldResult updated = isSubtract
                             ? subOpFoldResult(current, scalar, loc, builder)
                             : addOpFoldResult(current, scalar, loc, builder,
                                               builder.getIndexType());
  if (!updated)
    return failure();
  this->division.postScalar = updated;
  return success();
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

  // Re-dividing a quotient that was shifted by a scalar would need
  // `trunc((q + C) / d) == trunc(q / d) + something`, which does not hold
  // when `q + C` crosses zero. Only a provably zero shift is accepted.
  if (state.division.hasDivision() && state.division.postScalar) {
    auto shift = getConstantIntValue(state.division.postScalar);
    if (!shift || *shift != 0)
      return failure();
  }

  // start/end keep the bounds of the value being divided; parseCmp converts
  // a bound on the division result back to numerator bounds.
  start = state.start;
  end = state.end;
  dims = state.dims;
  offsets = state.offsets;
  if (llvm::MulOverflow(state.division.divisor, *quotient, division.divisor))
    return failure();
  division.postScalar = OpFoldResult();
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

  if (isa<DenseElementsAttr>(constOp.getValue())) {
    auto attr = cast<DenseElementsAttr>(constOp.getValue());
    auto elementType = attr.getElementType();
    if (!attr.isSplat() || !isa<IntegerType>(elementType))
      return failure();

    if (elementType.isInteger(1) &&
        isa<ShapedType>(constOp.getValue().getType())) {
      auto shapedType = cast<ShapedType>(constOp.getValue().getType());
      bool active = attr.getSplatValue<bool>();
      for (int64_t size : shapedType.getShape()) {
        dims.push_back(builder.getIndexAttr(active ? size : 0));
        offsets.push_back(builder.getIndexAttr(0));
      }
    } else {
      this->scalar = builder.getIndexAttr(
          attr.getSplatValue<IntegerAttr>().getValue().getSExtValue());
    }
  } else {
    auto value = cast<IntegerAttr>(constOp.getValue()).getInt();
    this->scalar = builder.getIndexAttr(value);
  }
  return success();
}

// parseIntScalar
LogicalResult MaskState::parseIntScalar(Value scalar, const Location &loc,
                                        OpBuilder &builder) {
  assert(this->isEmpty());

  BoolAttr flag;
  if (scalar.getType().isInteger(1) && matchPattern(scalar, m_Constant(&flag)))
    this->scalar = builder.getIndexAttr(flag.getValue() ? 1 : 0);
  else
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

  // Select canonicalization can call parse directly. A range ending at
  // INT64_MAX has valid lanes but no representable exclusive end. Only
  // strict upper bounds can use the distance calculation below instead.
  if ((predicate == arith::CmpIPredicate::sle ||
       predicate == arith::CmpIPredicate::sge ||
       predicate == arith::CmpIPredicate::sgt) &&
      getElementTypeOrSelf(lhs.getType()).isInteger(64) &&
      !ptr::detail::isNonWrappingUnitRange(lhs))
    return failure();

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

  // A bound compared against `numerator // divisor` is on the division
  // result. Convert it back to numerator bounds: the truncating quotient is
  // not shift-invariant (`trunc(q + C) != trunc(q) + C` when q crosses zero),
  // so the scalar added after the division is subtracted from the bound first,
  // and the quotient-block edge is rebuilt by quotientBoundToNumeratorBound.
  this->offsets = lhsState.offsets;
  this->dims = lhsState.dims;
  const int64_t divisor = lhsState.division.divisor;
  const bool hasDivision = lhsState.division.hasDivision();
  auto toQuotientBound = [&](const OpFoldResult &bound) -> OpFoldResult {
    if (!lhsState.division.postScalar)
      return bound;
    return subOpFoldResult(bound, lhsState.division.postScalar, loc, builder);
  };
  if (predicate == arith::CmpIPredicate::sle ||
      predicate == arith::CmpIPredicate::sgt) {
    // The exclusive end of the lane range fits in index. Saturate the
    // inclusive i64 limit before adding one, including for INT64_MAX.
    if (getElementTypeOrSelf(rhs.getType()).isInteger(64))
      rhsState.scalar = minOpFoldResult(
          rhsState.scalar, builder.getIndexAttr(INT64_MAX - 1), loc, builder);
    auto rhsPlusOne = addOpFoldResult(rhsState.scalar, builder.getIndexAttr(1),
                                      loc, builder, builder.getIndexType());
    if (!rhsPlusOne)
      return failure();
    rhsState.scalar = rhsPlusOne;
    predicate = predicate == arith::CmpIPredicate::sle
                    ? arith::CmpIPredicate::slt
                    : arith::CmpIPredicate::sge;
  }
  switch (predicate) {
  case arith::CmpIPredicate::slt:
  case arith::CmpIPredicate::sge: {
    OpFoldResult bound;
    if (!hasDivision) {
      bound = rhsState.scalar;
    } else {
      auto quotientBound = toQuotientBound(rhsState.scalar);
      if (!quotientBound)
        return failure();
      // for q = trunc(v / d), q < K <=> v < Lower(K) and q >= K <=> v >=
      // Lower(K).
      bound = quotientBoundToNumeratorBound(
          quotientBound, divisor, QuotientBoundary::Lower, loc, builder);
    }
    if (!bound)
      return failure();

    auto realBound = maxOpFoldResult(lhsState.start, bound, loc, builder);
    // For aligned i64 tiles the last lane may be INT64_MAX. A strict
    // upper bound needs only the distance from the start. After maxsi
    // this distance fits in unsigned index even across the sign bit.
    if (!hasDivision && cmpOp.getPredicate() == arith::CmpIPredicate::slt &&
        getElementTypeOrSelf(lhs.getType()).isInteger(64) &&
        !ptr::detail::isNonWrappingUnitRange(lhs)) {
      auto index = [&](OpFoldResult x) {
        return getValueOrCreateConstantIndexOp(builder, loc, x);
      };
      Value distance = builder.create<arith::SubIOp>(loc, index(realBound),
                                                     index(lhsState.start));
      dims[cmpDim] =
          builder.create<arith::MinUIOp>(loc, distance, index(dims[cmpDim]))
              .getResult();
      break;
    }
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
    auto quotientBound = toQuotientBound(rhsState.scalar);
    if (!quotientBound)
      return failure();
    // for q = trunc(v / d), q == K <=> Lower(K) <= v <= Upper(K)
    auto lowerBound = quotientBoundToNumeratorBound(
        quotientBound, divisor, QuotientBoundary::Lower, loc, builder);
    auto upperInclusive = quotientBoundToNumeratorBound(
        quotientBound, divisor, QuotientBoundary::Upper, loc, builder);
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
  this->division = DivisionInfo();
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
  for (size_t i = 0; i < srcShape.size(); i++) {
    if (srcShape[i] == dstShape[i])
      continue;
    if (srcShape[i] != 1 || dstShape[i] < 1)
      return failure();
    // The source axis has extent zero or one. Broadcasting an inactive
    // singleton must leave the whole destination axis inactive.
    dims[i] = mulOpFoldResult(dims[i], builder.getIndexAttr(dstShape[i]), loc,
                              builder, builder.getIndexType());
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

namespace {
struct MaskFactors {
  Value rectangle;
  Value residual;
};

// Split in source coordinates. Shape operations distribute over conjunction,
// so their factors must be mapped through the same operation before use.
MaskFactors splitMask(Value mask, Location loc, OpBuilder &builder) {
  if (auto both = mask.getDefiningOp<arith::AndIOp>()) {
    auto lhs = splitMask(both.getLhs(), loc, builder);
    auto rhs = splitMask(both.getRhs(), loc, builder);
    if (!lhs.residual && !rhs.residual)
      return {mask, {}};
    if (!lhs.rectangle && !rhs.rectangle)
      return {{}, mask};
    auto join = [&](Value a, Value b) -> Value {
      if (!a || !b)
        return a ? a : b;
      return builder.create<arith::AndIOp>(loc, a, b);
    };
    return {join(lhs.rectangle, rhs.rectangle),
            join(lhs.residual, rhs.residual)};
  }
  Operation *op = mask.getDefiningOp();
  if (op && isa<BroadcastOp, ExpandDimsOp, TransOp>(op)) {
    Value source = op->getOperand(0);
    auto factors = splitMask(source, loc, builder);
    if (!factors.residual)
      return {mask, {}};
    if (!factors.rectangle)
      return {{}, mask};
    auto reshape = [&](Value factor) -> Value {
      IRMapping mapping;
      mapping.map(source, factor);
      return builder.clone(*op, mapping)->getResult(0);
    };
    return {reshape(factors.rectangle), reshape(factors.residual)};
  }
  return isExactAccessMask(mask) ? MaskFactors{mask, {}}
                                 : MaskFactors{{}, mask};
}
} // namespace

MaskDecomposition decomposeMask(Value mask, Location loc,
                                ptr::PtrAnalysis &analysis) {
  if (!mask)
    return {};
  OpBuilder &builder = analysis.getBuilder();
  auto factors = splitMask(mask, loc, builder);
  MaskDecomposition result{std::nullopt, mask, {}};
  if (factors.rectangle) {
    MaskState bounds;
    if (succeeded(bounds.parse(factors.rectangle, loc, builder)) &&
        bounds.isMask())
      result = {std::move(bounds), factors.residual, {}};
  }
  // Without a proven rectangle, retain the complete original predicate.
  // Reuse public numerical analysis for residual-axis invariance. The copier
  // may then guard an entire row with one predicate without reading inactive
  // addresses or materializing a full indirect-offset tensor.
  if (result.residual) {
    if (auto info = analysis.analyze(result.residual); succeeded(info))
      for (const auto &axis : info->offsets.axes)
        result.residualInvariantAxes.push_back(axis.kind ==
                                               ptr::AxisKind::Invariant);
  }
  return result;
}

namespace {
struct CappedRowsMatch {
  Value base;
  Value upper;
  int64_t size;
  int64_t lastSafe;
};

std::optional<CappedRowsMatch>
matchCappedRows(const MaskDecomposition &decomposition) {
  auto tile = decomposition.residual
                  ? dyn_cast<RankedTensorType>(decomposition.residual.getType())
                  : RankedTensorType();
  if (!tile || !tile.hasStaticShape() || tile.getRank() == 0)
    return std::nullopt;
  int64_t n = tile.getDimSize(0);
  if (n < 2 || n > INT32_MAX ||
      (decomposition.bounds &&
       (!isConstantIntValue(decomposition.bounds->offsets[0], 0) ||
        !isConstantIntValue(decomposition.bounds->dims[0], n))))
    return std::nullopt;
  Value pred = decomposition.residual;
  // An expansion at axis zero would move the compared range off the row axis.
  while (auto *op = pred.getDefiningOp()) {
    if (auto expand = dyn_cast<ExpandDimsOp>(op); expand && !expand.getAxis())
      return std::nullopt;
    if (!isa<BroadcastOp, ExpandDimsOp>(op))
      break;
    pred = op->getOperand(0);
  }
  auto cmp = pred.getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
      !isa<RankedTensorType>(pred.getType()) ||
      cast<RankedTensorType>(pred.getType()).getRank() != 1)
    return std::nullopt;
  auto upper = cmp.getRhs().getDefiningOp<SplatOp>();
  if (!upper || !upper.getSrc().getType().isInteger(32))
    return std::nullopt;
  Value base;
  auto range = ptr::detail::matchShiftedUnitRange(cmp.getLhs(), base);
  if (!range || range.getStartAttr().getInt() != 0 ||
      range.getEndAttr().getInt() != n)
    return std::nullopt;
  auto baseSplat = base.getDefiningOp<SplatOp>();
  auto limit = upper.getSrc().getDefiningOp<arith::MinSIOp>();
  if (!baseSplat || !limit)
    return std::nullopt;
  int64_t lastSafe = INT32_MAX - (n - 1);
  if (llvm::none_of(limit->getOperands(), [&](Value operand) {
        auto cap = getConstantIntValue(operand);
        return cap && *cap <= lastSafe;
      }))
    return std::nullopt;
  return CappedRowsMatch{baseSplat.getSrc(), upper.getSrc(), n, lastSafe};
}
} // namespace

bool MaskDecomposition::canFoldCappedRows() const {
  return matchCappedRows(*this).has_value();
}

// A dynamic tile origin need not be aligned to the length of the range.
// For (base + [0, n)) < min(limit, cap), a low enough cap excludes every
// pre-wrap lane of a wrapping tile. The active lanes then form one interval
// even when the addition crosses INT32_MAX. Keep this local to memory
// bounds: treating the comparison as an ordinary prefix would lose its start.
bool MaskDecomposition::foldCappedRows(Location loc, OpBuilder &builder) {
  auto match = matchCappedRows(*this);
  if (!match)
    return false;
  auto tile = residual ? dyn_cast<RankedTensorType>(residual.getType())
                       : RankedTensorType();
  auto constant = [&](int64_t value) -> Value {
    return builder.create<arith::ConstantIntOp>(loc, value, 32);
  };
  Value first = match->base;
  Value wraps = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt,
                                              first, constant(match->lastSafe));
  Value skip = builder.create<arith::SubIOp>(loc, constant(INT32_MIN), first);
  Value start = builder.create<arith::SelectOp>(loc, wraps, skip, constant(0));
  first = builder.create<arith::AddIOp>(loc, first, start);
  Value end = builder.create<arith::MaxSIOp>(loc, first, match->upper);
  // The distance from INT32_MIN can exceed INT32_MAX. Clip it as unsigned
  // before the index cast. Only start and count are used for addressing.
  Value distance = builder.create<arith::SubIOp>(loc, end, first);
  Value remaining =
      builder.create<arith::SubIOp>(loc, constant(match->size), start);
  Value count = builder.create<arith::MinUIOp>(loc, distance, remaining);
  if (!bounds) {
    bounds.emplace();
    for (int64_t dim : tile.getShape()) {
      bounds->offsets.push_back(builder.getIndexAttr(0));
      bounds->dims.push_back(builder.getIndexAttr(dim));
    }
  }
  auto index = [&](Value v) -> Value {
    return builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), v);
  };
  bounds->offsets[0] = index(start);
  bounds->dims[0] = index(count);
  residual = {};
  residualInvariantAxes.clear();
  return true;
}

bool isExactAccessMask(Value mask) {
  // A rank-zero tensor has one predicate but no extent on which to
  // encode it. Expanding an empty list of bounds would lose that bit.
  auto type = dyn_cast<RankedTensorType>(mask.getType());
  if (type && type.getRank() == 0)
    return false;
  if (auto splat = mask.getDefiningOp<SplatOp>())
    return splat.getSrc().getType().isInteger(1);
  DenseIntElementsAttr lanes;
  if (matchPattern(mask, m_Constant(&lanes)))
    return lanes.isSplat() && lanes.getElementType().isInteger(1);
  if (auto cmp = mask.getDefiningOp<arith::CmpIOp>()) {
    // tl.where(pred, 1, 0).to(tl.int1) preserves the active rectangle.
    // Match the same integer round trip that parseSel and parseCmp accept.
    if (cmp.getPredicate() == arith::CmpIPredicate::ne) {
      auto select = cmp.getLhs().getDefiningOp<arith::SelectOp>();
      return select && matchPattern(cmp.getRhs(), m_Zero()) &&
             matchPattern(select.getTrueValue(), m_One()) &&
             matchPattern(select.getFalseValue(), m_Zero()) &&
             isExactAccessMask(select.getCondition());
    }
    auto pred = cmp.getPredicate();
    bool needsEnd = pred != arith::CmpIPredicate::slt;
    if (!ptr::detail::isNonWrappingUnitRange(cmp.getLhs(), needsEnd) ||
        !ptr::detail::isUniformInteger(cmp.getRhs()))
      return false;
    return pred == arith::CmpIPredicate::slt ||
           pred == arith::CmpIPredicate::sle ||
           pred == arith::CmpIPredicate::sge;
  }
  if (auto trans = mask.getDefiningOp<TransOp>())
    return isExactAccessMask(trans.getSrc());
  if (auto expand = mask.getDefiningOp<ExpandDimsOp>())
    return isExactAccessMask(expand.getSrc());
  if (auto broadcast = mask.getDefiningOp<BroadcastOp>())
    return isExactAccessMask(broadcast.getSrc());
  if (auto both = mask.getDefiningOp<arith::AndIOp>())
    return isExactAccessMask(both.getLhs()) && isExactAccessMask(both.getRhs());
  return false;
}

// base + range(0, 16) / 4 occupies four consecutive coordinates.
// A multiple of four cannot wrap when adding 0..3, even when the
// computation of base itself wrapped. Keep the same argument for other
// widths. Subtracting two i32 values and scaling by a positive i32
// divisor, including the boundary adjustment, fits in a signed index.
static bool isNonWrappingQuotientRange(Value value) {
  auto add = value.getDefiningOp<arith::AddIOp>();
  if (!add || !getElementTypeOrSelf(value.getType()).isInteger(32))
    return false;
  Value base = add.getLhs();
  auto div = add.getRhs().getDefiningOp<arith::DivSIOp>();
  if (!div) {
    div = add.getLhs().getDefiningOp<arith::DivSIOp>();
    base = add.getRhs();
  }
  if (!div || !ptr::detail::isUniformInteger(base))
    return false;
  auto lanes = div.getLhs().getDefiningOp<MakeRangeOp>();
  auto divisor = ptr::detail::getIntegerConstant(div.getRhs(), 64);
  if (!lanes || lanes.getStartAttr().getInt() != 0 ||
      lanes.getEndAttr().getInt() != lanes.getType().getNumElements() ||
      failed(divisor) || !divisor->isStrictlyPositive())
    return false;
  uint64_t span = llvm::divideCeil(uint64_t(lanes.getType().getNumElements()),
                                   divisor->getZExtValue());
  return span && ptr::detail::isKnownMultiple(base, llvm::PowerOf2Ceil(span));
}

// A chain of positive truncating divisions is a single division by the
// product. Reject shifts between divisions and keep the inverse image of
// any i32 comparison (including an exclusive upper edge) within index.
static bool isUnitRangeQuotient(Value value) {
  if (!getElementTypeOrSelf(value.getType()).isInteger(32))
    return false;
  int64_t product = 1;
  while (auto div = value.getDefiningOp<arith::DivSIOp>()) {
    auto d = ptr::detail::getIntegerConstant(div.getRhs(), 64);
    if (failed(d) || !d->isStrictlyPositive() ||
        d->getSExtValue() > INT32_MAX / product)
      return false;
    product *= d->getSExtValue();
    value = div.getLhs();
  }
  if (product == 1)
    return false;
  if (ptr::detail::isNonWrappingUnitRange(value))
    return true;
  auto sub = value.getDefiningOp<arith::SubIOp>();
  if (!sub)
    return false;
  auto range = sub.getLhs().getDefiningOp<MakeRangeOp>();
  auto bias = ptr::detail::getIntegerConstant(sub.getRhs(), 64);
  return range && succeeded(bias) &&
         ptr::detail::isNonWrappingUnitRange(range.getResult()) &&
         llvm::isInt<32>(range.getStartAttr().getInt() -
                         bias->getSExtValue()) &&
         llvm::isInt<32>(range.getEndAttr().getInt() - 1 -
                         bias->getSExtValue());
}

bool isSliceableSelectMask(Value mask) {
  if (isExactAccessMask(mask))
    return true;
  // A point may be out of bounds. SelectCanonicalizer guards the offset
  // before slicing; ordinary memory operations cannot assume this guard.
  while (auto *op = mask.getDefiningOp()) {
    if (!isa<ExpandDimsOp, BroadcastOp, TransOp>(op))
      break;
    mask = op->getOperand(0);
  }
  auto cmp = mask.getDefiningOp<arith::CmpIOp>();
  if (!cmp || !ptr::detail::isUniformInteger(cmp.getRhs()))
    return false;
  switch (cmp.getPredicate()) {
  case arith::CmpIPredicate::eq:
    if (ptr::detail::isNonWrappingUnitRange(cmp.getLhs()))
      return true;
    [[fallthrough]];
  case arith::CmpIPredicate::slt:
  case arith::CmpIPredicate::sle:
  case arith::CmpIPredicate::sge:
  case arith::CmpIPredicate::sgt:
    return isUnitRangeQuotient(cmp.getLhs()) ||
           isNonWrappingQuotientRange(cmp.getLhs());
  default:
    return false;
  }
}

// Check the numerator separately from the shift. MaskState::parse checks
// the loop backedge and computes the shift at the current iteration.
static bool hasShiftedQuotient(Value lhs) {
  Value quotient;
  if (auto add = lhs.getDefiningOp<arith::AddIOp>()) {
    if (ptr::detail::isUniformInteger(add.getLhs()))
      quotient = add.getRhs();
    else if (ptr::detail::isUniformInteger(add.getRhs()))
      quotient = add.getLhs();
    else
      return false;
  } else if (auto sub = lhs.getDefiningOp<arith::SubIOp>()) {
    Value rhs = sub.getRhs();
    if (!ptr::detail::isUniformInteger(rhs))
      return false;
    if (auto splat = rhs.getDefiningOp<SplatOp>())
      rhs = splat.getSrc();
    // Constant folding -INT64_MIN as an index is undefined.
    auto bias = ptr::detail::getIntegerConstant(getAsOpFoldResult(rhs), 64);
    if (succeeded(bias) && bias->isMinSignedValue())
      return false;
    quotient = sub.getLhs();
  } else if (auto arg = dyn_cast<BlockArgument>(lhs)) {
    auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
    if (!loop || loop.getUnsignedCmp() ||
        !loop.getInductionVar().getType().isInteger(32))
      return false;
    quotient = loop.getInitArgs()[arg.getArgNumber() - 1];
  } else {
    return false;
  }
  if (auto ext = quotient.getDefiningOp<arith::ExtSIOp>())
    quotient = ext.getIn();
  return isUnitRangeQuotient(quotient);
}

// For (q + shift) < limit, the predicate changes at limit and at the
// signed minimum. Consecutive quotients differ by at most one. If both
// the true and false ranges are at least as long as the tile, at most
// one transition is possible, even for an arbitrary runtime shift.
LogicalResult MaskState::parseSelectMask(Value mask, const Location &loc,
                                         OpBuilder &builder) {
  if (isSliceableSelectMask(mask))
    return parse(mask, loc, builder);

  auto cmp = mask.getDefiningOp<arith::CmpIOp>();
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt)
    return failure();
  Value lhs = cmp.getLhs();
  auto tile = dyn_cast<RankedTensorType>(lhs.getType());
  if (!tile || tile.getRank() != 1 || !tile.hasStaticShape() ||
      tile.getDimSize(0) <= 1 || !llvm::isInt<32>(tile.getDimSize(0)))
    return failure();
  Type type = tile.getElementType();
  if (!type.isInteger(32) && !type.isInteger(64))
    return failure();
  int64_t size = tile.getDimSize(0);
  unsigned width = type.getIntOrFloatBitWidth();
  auto limit = ptr::detail::getIntegerConstant(cmp.getRhs(), width);
  auto min = llvm::APInt::getSignedMinValue(width);
  if (failed(limit) || (*limit - min).ult(size) || (min - *limit).ult(size) ||
      !hasShiftedQuotient(lhs))
    return failure();

  MaskState input;
  if (failed(input.parse(lhs, loc, builder)) || !input.division.postScalar)
    return failure();
  auto start = getConstantIntValue(input.start);
  auto end = getConstantIntValue(input.end);
  if (!start || !end || *end - *start != size)
    return failure();
  int64_t divisor = input.division.divisor;
  int64_t firstQ = *start / divisor;
  int64_t span = (*end - 1) / divisor - firstQ + 1;
  auto constant = [&](int64_t n) -> Value {
    return builder.create<arith::ConstantIntOp>(loc, n, width);
  };
  Value shift = materializeIndexValue(input.division.postScalar, loc, builder);
  Value base = builder.create<arith::IndexCastOp>(loc, type, shift);
  Value first = builder.create<arith::AddIOp>(loc, base, constant(firstQ));
  Value upper = constant(limit->getSExtValue());
  Value active = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                               first, upper);
  Value edge = builder.create<arith::SelectOp>(loc, active, upper,
                                               constant(min.getSExtValue()));
  // Compute the forward distance at source width, then clip to the
  // quotient span before scaling back to a numerator coordinate.
  Value distance = builder.create<arith::SubIOp>(loc, edge, first);
  distance = builder.create<arith::MinUIOp>(loc, distance, constant(span));
  Value delta =
      builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), distance);
  Value bound = builder.create<arith::AddIOp>(
      loc, delta, builder.create<arith::ConstantIndexOp>(loc, firstQ));
  auto boundary = quotientBoundToNumeratorBound(
      bound, divisor, QuotientBoundary::Lower, loc, builder);
  if (!boundary)
    return failure();
  auto clipped = minOpFoldResult(input.end, boundary, loc, builder);
  Value cut = materializeIndexValue(
      subOpFoldResult(clipped, input.start, loc, builder), loc, builder);
  Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value extent = builder.create<arith::ConstantIndexOp>(loc, size);
  Value tail = builder.create<arith::SubIOp>(loc, extent, cut);
  offsets.push_back(
      builder.create<arith::SelectOp>(loc, active, zero, cut).getResult());
  dims.push_back(
      builder.create<arith::SelectOp>(loc, active, cut, tail).getResult());
  return success();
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
