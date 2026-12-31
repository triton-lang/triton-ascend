/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Copyright (c) Microsoft Corporation, Meta Platforms.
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

#ifndef TRITON_MEMORY_ACCESS_MASK_ANALYSIS_H
#define TRITON_MEMORY_ACCESS_MASK_ANALYSIS_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/ArrayRef.h"

#include <optional>
#include <utility>

namespace mlir {

// this class helps build Operations
class OpBuilder;
class RewritePatternSet;

namespace triton {
namespace ptr {
class PtrAnalysis;
} // namespace ptr

// use to decode the pattern in a mask used for load and store

enum class MaskPosition { Head, Tail, Middle, Unknown };

class MaskState {
public:
  OpFoldResult start;
  OpFoldResult end;
  SmallVector<OpFoldResult> dims;
  SmallVector<OpFoldResult> offsets;
  OpFoldResult scalar;
  // Records the quotient relation `trunc(numerator / divisor) + postScalar`.
  // `divisor == 1` means the state has not gone through division, and
  // `start`/`end` are the bounds of the value itself. Otherwise `start`/`end`
  // are the bounds of the numerator, so parseCmp converts a bound on the
  // quotient back to numerator bounds. The conversion is piecewise because
  // `arith.divsi` truncates towards zero.
  struct DivisionInfo {
    // Divisor d in `trunc(numerator / d) + postScalar`.
    int64_t divisor = 1;
    // Scalar C added to the quotient after `numerator // divisor` is computed:
    // the state represents `q + postScalar`, so this is an offset on the
    // quotient q, not on the numerator v. It cannot be folded into
    // `start`/`end` because truncation is not shift-invariant across zero.
    // parseCmp subtracts it from the comparison bound (`q + postScalar < B` is
    // `q < B - postScalar`) before converting that bound back to numerator
    // bounds. Empty means zero.
    OpFoldResult postScalar;

    bool hasDivision() const { return divisor != 1; }
  };
  DivisionInfo division;

  int64_t getRank() const {
    assert(dims.size() == offsets.size() && "dims and offsets rank mismatch!");
    return dims.size();
  }

  MaskPosition getMaskPosition(llvm::ArrayRef<int64_t> &tensorShape) {
    if (getRank() != tensorShape.size()) {
      return MaskPosition::Unknown;
    }

    // A point comparison can be false in every lane. Do not construct a
    // slice (or an A2 prefix) past either end. Dynamic starts are guarded
    // by the select rewrite, which also needs a known extent.
    for (int i = 0; i < getRank(); ++i) {
      auto size = mlir::getConstantIntValue(dims[i]);
      auto offset = mlir::getConstantIntValue(offsets[i]);
      int64_t extent = tensorShape[i];
      if (extent <= 0 || (size && (*size <= 0 || *size > extent)))
        return MaskPosition::Unknown;
      if (offset && (*offset < 0 || *offset >= extent ||
                     (size && *size > extent - *offset)))
        return MaskPosition::Unknown;
    }

    bool isHead = true;
    int dynIndex = -1;

    for (int i = 0; i < getRank(); ++i) {
      auto offsetVal = mlir::getConstantIntValue(offsets[i]);
      if (!offsetVal.has_value() || offsetVal.value() != 0) {
        isHead = false;
        if (dynIndex == -1) {
          dynIndex = i;
        } else { // temporarily support only one dyn dim
          return MaskPosition::Unknown;
        }
      }
    }

    if (isHead) {
      return MaskPosition::Head;
    }

    for (int i = 0; i < getRank(); ++i) {
      auto dimVal = mlir::getConstantIntValue(dims[i]);
      if (i == dynIndex) {
        continue;
      }
      if (!dimVal.has_value() || dimVal.value() != tensorShape[i]) {
        return MaskPosition::Unknown;
      }
    }
    // A tail reaches the end of the only dimension with a nonzero start.
    // parseCmp(sge) represents its dynamic size as extent - offset. Recognize
    // that form without creating IR; other intervals remain Middle.
    auto offset = offsets[dynIndex];
    auto size = dims[dynIndex];
    int64_t extent = tensorShape[dynIndex];
    auto constantOffset = mlir::getConstantIntValue(offset);
    auto constantSize = mlir::getConstantIntValue(size);
    if (constantOffset && constantSize && *constantOffset >= 0 &&
        *constantOffset <= extent && *constantSize == extent - *constantOffset)
      return MaskPosition::Tail;
    if (auto sizeValue = mlir::dyn_cast<mlir::Value>(size)) {
      if (auto sub = sizeValue.getDefiningOp<mlir::arith::SubIOp>()) {
        if (mlir::isConstantIntValue(sub.getLhs(), extent) &&
            mlir::isEqualConstantIntOrValue(sub.getRhs(), offset))
          return MaskPosition::Tail;
      }
    }
    return MaskPosition::Middle;
  }

  bool isEmpty() const { return getRank() == 0 && !scalar && !start && !end; }

  bool isMask() const {
    return !start && !end && !scalar && dims.size() != 0 && offsets.size() != 0;
  }

  bool isMemrefSubviewValid(Value source, OpBuilder &builder) const;

  // parse value recursively
  LogicalResult parse(Value operand, const Location &loc, OpBuilder &builder);

  /// Selects can also slice a shifted quotient with one predicate transition.
  LogicalResult parseSelectMask(Value mask, const Location &loc,
                                OpBuilder &builder);

  tensor::ExtractSliceOp getExtractSlice(Value source, const Location &loc,
                                         OpBuilder &builder) const;

  tensor::ExtractSliceOp getExtractSlice(Value source, const Location &loc,
                                         OpBuilder &builder,
                                         SmallVector<OpFoldResult> offsets,
                                         SmallVector<OpFoldResult> dims) const;

  tensor::InsertSliceOp getInsertSlice(Value source, Value dest,
                                       const Location &loc,
                                       OpBuilder &builder) const;

  tensor::InsertSliceOp getInsertSlice(Value source, Value dest,
                                       const Location &loc, OpBuilder &builder,
                                       SmallVector<OpFoldResult> offsets,
                                       SmallVector<OpFoldResult> dims) const;

  memref::SubViewOp getSubview(Value source, const Location &loc,
                               OpBuilder &builder) const;

private:
  LogicalResult addStateScalar(const MaskState &state,
                               const OpFoldResult scalar, const Location &loc,
                               OpBuilder &builder);

  LogicalResult addStates(const MaskState &lhsState, const MaskState &rhsState,
                          const Location &loc, OpBuilder &builder);

  LogicalResult subStateScalar(const MaskState &state,
                               const OpFoldResult scalar, const Location &loc,
                               OpBuilder &builder);

  // Only supports (range - scalar).
  LogicalResult subStates(const MaskState &lhsState, const MaskState &rhsState,
                          const Location &loc, OpBuilder &builder);

  // Accumulate a scalar applied to the division result into
  // `DivisionInfo::postScalar`, leaving the numerator bounds in start/end
  // unchanged. Requires an active division.
  LogicalResult accumulatePostScalar(const OpFoldResult &scalar,
                                     bool isSubtract, const Location &loc,
                                     OpBuilder &builder);

  LogicalResult divStateScalar(const MaskState &state,
                               const OpFoldResult scalar, const Location &loc,
                               OpBuilder &builder);

  LogicalResult divStates(const MaskState &lhsState, const MaskState &rhsState,
                          const Location &loc, OpBuilder &builder);

  // Helper function to handle operator `and` both mask state
  LogicalResult minStates(const MaskState &lhsState, const MaskState &rhsState,
                          const Location &loc, OpBuilder &builder);

  OpFoldResult clampToNonNegativeIndex(const OpFoldResult value,
                                       const Location &loc, OpBuilder &builder,
                                       bool clampDynamic = false) const;

  // Helper functions to parse values to populate MaskState

  LogicalResult parseConstant(arith::ConstantOp constOp, const Location &loc,
                              OpBuilder &builder);

  // Operand is an integer scalar
  LogicalResult parseIntScalar(Value scalar, const Location &loc,
                               OpBuilder &builder);

  // TODO
  LogicalResult parseAdd(arith::AddIOp addOp, const Location &loc,
                         OpBuilder &builder);

  // Operand is the result of subi (range - scalar).
  LogicalResult parseSub(arith::SubIOp subOp, const Location &loc,
                         OpBuilder &builder);

  // operand is the result of divsi
  LogicalResult parseDiv(arith::DivSIOp divOp, const Location &loc,
                         OpBuilder &builder);

  // Operand is the result of andi
  LogicalResult parseAnd(arith::AndIOp andOp, const Location &loc,
                         OpBuilder &builder);

  // Operand is the result of cmpi, necessary method to fuse scalar, start and
  // end into dims and offset
  LogicalResult parseCmp(arith::CmpIOp cmpOp, const Location &loc,
                         OpBuilder &builder);

  // Operand is the result of select
  LogicalResult parseSel(arith::SelectOp selOp, const Location &loc,
                         OpBuilder &builder);

  // Operand is the result of make_range
  LogicalResult parseMakeRange(triton::MakeRangeOp rangeOp, const Location &loc,
                               OpBuilder &builder);

  // Operand is the result of broadcast
  LogicalResult parseBroadcast(triton::BroadcastOp broadcastOp,
                               const Location &loc, OpBuilder &builder);

  // Operand is the result of splat
  LogicalResult parseSplat(triton::SplatOp splatOp, const Location &loc,
                           OpBuilder &builder);

  // Operand is the result of expand_dims
  LogicalResult parseExpandDims(triton::ExpandDimsOp expandDimsOp,
                                const Location &loc, OpBuilder &builder);

  // Operand is the result of insert
  LogicalResult parseInsert(tensor::InsertOp insertOp, const Location &loc,
                            OpBuilder &builder);
};

/// The active lanes are exactly the rectangle intersected with residual.
/// No bounds means the whole tile; no residual means true. Both components
/// use the original tile coordinates. Analysis may materialize pure mask IR.
struct MaskDecomposition {
  std::optional<MaskState> bounds;
  Value residual;
  /// Proven equal residual predicates along each original logical axis.
  /// Empty when no residual exists or its invariance could not be analyzed.
  SmallVector<bool> residualInvariantAxes;

  /// Fold a capped signed comparison on the leading axis into bounds if
  /// its active lanes form one interval, including across signed wrap.
  bool canFoldCappedRows() const;
  bool foldCappedRows(Location loc, OpBuilder &builder);
};

/// Split conjunctions, including through shape operations, and parse their
/// proven rectangular part once. Unsupported predicates remain in residual.
MaskDecomposition decomposeMask(Value mask, Location loc,
                                ptr::PtrAnalysis &analysis);

/// Whether parsing this predicate proves the exact active rectangle.
bool isExactAccessMask(Value mask);

/// Select predicates supported directly by MaskState::parse.
bool isSliceableSelectMask(Value mask);

std::optional<MaskState> runMaskAnalysis(Operation *op, OpBuilder &builder);

} // namespace triton

} // namespace mlir

#endif // TRITON_MEMORY_ACCESS_MASK_ANALYSIS_H
