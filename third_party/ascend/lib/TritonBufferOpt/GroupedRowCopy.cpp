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

#include "TritonBufferOpt/BufferOptimizations.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <optional>

using namespace mlir;

namespace mlir::triton::bufferopt {

namespace {

// The discrete lowering can mask a row by taking a prefix on both sides of
// the copy. A rank-reducing, strided, or nonzero-offset slice is different.
Value stripRowPrefix(Value value, OpFoldResult &columns) {
  auto view = value.getDefiningOp<memref::SubViewOp>();
  if (view && view.getType().getRank() == 2 &&
      view.getSourceType().getRank() == 2 &&
      view.getStaticOffsets() == ArrayRef<int64_t>{0, 0} &&
      view.getStaticStrides() == ArrayRef<int64_t>{1, 1} &&
      isConstantIntValue(view.getMixedSizes()[0], 1)) {
    columns = view.getMixedSizes()[1];
    return view.getSource();
  }
  return value;
}

Value stripMemRefViews(Value value) {
  while (auto view = value.getDefiningOp<ViewLikeOpInterface>())
    value = view.getViewSource();
  return value;
}

bool hasDistinctBuffers(scf::ForOp loop, Value source, Value target) {
  if (!loop.isDefinedOutsideOfLoop(source) ||
      !loop.isDefinedOutsideOfLoop(target))
    return false;
  Value tile = stripMemRefViews(target);
  Value base = stripMemRefViews(source);
  if (!tile.getDefiningOp<memref::AllocOp>() || base == tile)
    return false;
  if (auto argument = dyn_cast<BlockArgument>(base))
    return argument.getOwner()->isEntryBlock() &&
           isa<func::FuncOp>(argument.getOwner()->getParentOp());
  return isa_and_nonnull<memref::AllocOp, memref::AllocaOp,
                         memref::GetGlobalOp>(base.getDefiningOp());
}

// The induction variable itself or the induction variable plus a loop
// invariant, e.g. a tile that starts at a runtime row offset.
bool isRowOrShiftedRow(Value offset, Value row, scf::ForOp loop) {
  if (offset == row)
    return true;
  auto add = offset.getDefiningOp<arith::AddIOp>();
  if (!add)
    return false;
  if (add.getLhs() == row)
    return loop.isDefinedOutsideOfLoop(add.getRhs());
  if (add.getRhs() == row)
    return loop.isDefinedOutsideOfLoop(add.getLhs());
  return false;
}

struct UniformValues {
  scf::ForOp loop;
  llvm::SmallDenseSet<Value> values;

  UniformValues(scf::ForOp loop, Value key = {}) : loop(loop) {
    if (key)
      values.insert(key);
    for (Operation &op : loop.getBody()->without_terminator())
      if (llvm::all_of(op.getOperands(),
                       [&](Value operand) { return contains(operand); }))
        values.insert(op.getResults().begin(), op.getResults().end());
  }

  bool contains(Value value) {
    return loop.isDefinedOutsideOfLoop(value) || values.contains(value);
  }
};

int64_t signedMaximum(Type type, unsigned indexBits) {
  unsigned bits =
      type.isIndex() ? indexBits : cast<IntegerType>(type).getWidth();
  return llvm::maxIntN(std::min(bits, 64u));
}

struct RowRamp {
  arith::AddIOp add;
  Value base;
  int64_t stride;
};

struct RowGroup {
  Operation *split;
  int64_t width;
  std::optional<RowRamp> ramp;

  bool isPeriodic() const { return isa<arith::RemUIOp, arith::RemSIOp>(split); }
};

Value stripLaneCasts(Value value, unsigned indexBits, int64_t &limit) {
  while (true) {
    limit = std::min(limit, signedMaximum(value.getType(), indexBits));
    Operation *op = value.getDefiningOp();
    if (!isa_and_nonnull<arith::ExtSIOp, arith::ExtUIOp, arith::IndexCastOp>(
            op))
      return value;
    value = op->getOperand(0);
  }
}

// Match base(key[row / width]) + (row % width) * stride. The base may
// include arbitrary group-invariant arithmetic and an outer tile offset.
std::optional<RowRamp> matchRamp(Value offset, Value row, int64_t width,
                                 int64_t tileRows, unsigned indexBits,
                                 UniformValues &uniform) {
  arith::AddIOp laneAdd;
  Value base;
  // Dropping invariant addends is valid in address-width arithmetic. A
  // narrower addition followed by sign extension could wrap inside a group.
  while (true) {
    if (auto castOp = offset.getDefiningOp<arith::IndexCastOp>();
        castOp && castOp.getIn().getType().isInteger(indexBits)) {
      offset = castOp.getIn();
      continue;
    }
    auto add = offset.getDefiningOp<arith::AddIOp>();
    if (!add ||
        !(offset.getType().isIndex() || offset.getType().isInteger(indexBits)))
      break;
    laneAdd = add;
    if (uniform.contains(add.getLhs())) {
      base = add.getLhs();
      offset = add.getRhs();
    } else if (uniform.contains(add.getRhs())) {
      base = add.getRhs();
      offset = add.getLhs();
    } else {
      return std::nullopt;
    }
  }
  if (!laneAdd)
    return std::nullopt;

  int64_t limit = signedMaximum(row.getType(), indexBits);
  offset = stripLaneCasts(offset, indexBits, limit);
  int64_t stride = 1;
  if (auto mul = offset.getDefiningOp<arith::MulIOp>()) {
    auto factor = getConstantIntValue(mul.getRhs());
    Value lane = mul.getLhs();
    if (!factor) {
      factor = getConstantIntValue(mul.getLhs());
      lane = mul.getRhs();
    }
    if (!factor || *factor <= 0 || *factor > limit / (width - 1))
      return std::nullopt;
    stride = *factor;
    offset = stripLaneCasts(lane, indexBits, limit);
  }

  Operation *rem = offset.getDefiningOp();
  if (width - 1 > limit ||
      !isa_and_nonnull<arith::RemSIOp, arith::RemUIOp>(rem) ||
      !isConstantIntValue(rem->getOperand(1), width))
    return std::nullopt;
  Value dividend = rem->getOperand(0);
  if (tileRows - 1 > signedMaximum(dividend.getType(), indexBits))
    return std::nullopt;
  if (auto castOp = dividend.getDefiningOp<arith::IndexCastOp>())
    dividend = castOp.getIn();
  if (dividend != row)
    return std::nullopt;
  return RowRamp{laneAdd, base, stride};
}

std::optional<RowGroup> matchRowGroup(scf::ForOp loop, Value offset,
                                      int64_t tileRows, unsigned indexBits) {
  Value row = loop.getInductionVar();
  int64_t maxIndex = signedMaximum(row.getType(), indexBits);
  if (tileRows <= 0 || tileRows > maxIndex)
    return std::nullopt;
  for (Operation &op : loop.getBody()->without_terminator()) {
    bool division = isa<arith::DivUIOp, arith::DivSIOp>(op);
    if ((!division && !isa<arith::RemUIOp, arith::RemSIOp>(op)) ||
        op.getOperand(0) != row)
      continue;
    auto width = getConstantIntValue(op.getOperand(1));
    if (!width || *width <= 1 || *width > tileRows ||
        (division && tileRows > maxIndex - (*width - 1)))
      continue;
    UniformValues uniform(loop, op.getResult(0));
    if (uniform.contains(offset) && (division || *width < tileRows))
      return RowGroup{&op, *width, std::nullopt};
    if (division) {
      if (auto ramp =
              matchRamp(offset, row, *width, tileRows, indexBits, uniform))
        return RowGroup{&op, *width, ramp};
    }
  }
  return std::nullopt;
}

void guardDynamicColumns(scf::ForOp loop, Value columns, int64_t maxColumns,
                         IRRewriter &rewriter) {
  Location loc = loop.getLoc();
  rewriter.setInsertionPoint(loop);
  Value limit = rewriter.create<arith::ConstantIndexOp>(loc, maxColumns);
  Value fits = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ule,
                                              columns, limit);
  auto branch = rewriter.create<scf::IfOp>(loc, fits, true);
  rewriter.setInsertionPointToStart(branch.elseBlock());
  rewriter.clone(*loop);
  rewriter.moveOpBefore(loop, branch.thenBlock()->getTerminator());
}

bool preservesSubBlockTiling(scf::ForOp loop, const RowGroup &group,
                             Value rowOffset, int64_t tileRows) {
  auto func = loop->getParentOfType<func::FuncOp>();
  auto mode = func ? func->getAttrOfType<StringAttr>("mix_mode") : StringAttr{};
  if (!mode || mode.getValue() != "mix")
    return true;
  constexpr int64_t subBlocks = 2;
  return group.ramp && rowOffset == loop.getInductionVar() &&
         tileRows % subBlocks == 0 && (tileRows / subBlocks) % group.width == 0;
}

void broadcastRemainingRows(memref::CopyOp copy, memref::SubViewOp dst,
                            OpFoldResult columns, Value count, Value one,
                            Value rowStride, IRRewriter &rewriter) {
  Location loc = copy.getLoc();
  rewriter.setInsertionPointAfter(copy);
  Value hasMore = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ugt,
                                                 count, one);
  auto branch = rewriter.create<scf::IfOp>(loc, hasMore, false);
  rewriter.setInsertionPointToStart(branch.thenBlock());
  Value tile = dst.getSource();
  auto tileType = dst.getSourceType();
  Value row = cast<Value>(dst.getMixedOffsets().front());
  Value pitch = rewriter.createOrFold<memref::DimOp>(loc, tile, 1);
  Value offset = rewriter.createOrFold<arith::MulIOp>(loc, row, pitch);
  auto layout =
      StridedLayoutAttr::get(rewriter.getContext(), ShapedType::kDynamic, {1});
  auto vectorType = MemRefType::get(
      {getConstantIntValue(columns).value_or(ShapedType::kDynamic)},
      tileType.getElementType(), layout, tileType.getMemorySpace());
  Value firstRow = rewriter.create<memref::ReinterpretCastOp>(
      loc, vectorType, tile, offset, ArrayRef<OpFoldResult>{columns},
      ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)});
  Value next = rewriter.create<arith::AddIOp>(loc, row, rowStride);
  Value rest = rewriter.create<arith::SubIOp>(loc, count, one);
  auto tail = rewriter.create<memref::SubViewOp>(
      loc, tile, SmallVector<OpFoldResult>{next, rewriter.getIndexAttr(0)},
      SmallVector<OpFoldResult>{rest, columns},
      SmallVector<OpFoldResult>{getAsOpFoldResult(rowStride),
                                rewriter.getIndexAttr(1)});
  rewriter.create<linalg::BroadcastOp>(loc, firstRow, tail,
                                       ArrayRef<int64_t>{0});
}

bool supportsRowBroadcast(Type element) {
  return element.isF16() || element.isBF16() || element.isF32() ||
         element.isInteger(8) || element.isInteger(16) ||
         element.isInteger(32) || element.isInteger(64);
}

void coalesceRowLoop(scf::ForOp loop, IRRewriter &rewriter,
                     unsigned indexBits) {
  Value row = loop.getInductionVar();
  if (!loop->hasAttr("ExtractedLoadOrStore") ||
      !loop->hasAttr("hivm.parallel_loop") || loop.getNumResults() ||
      loop.getUnsignedCmp() || !row.getType().isIndex() ||
      !isConstantIntValue(loop.getLowerBound(), 0) ||
      !isConstantIntValue(loop.getStep(), 1))
    return;

  memref::CopyOp copy;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto candidate = dyn_cast<memref::CopyOp>(op)) {
      if (copy || !op.getAttrs().empty())
        return;
      copy = candidate;
    } else if (!isa_and_nonnull<arith::ArithDialect>(op.getDialect()) &&
               !isa<tensor::ExtractOp, memref::ReinterpretCastOp,
                    memref::SubViewOp>(op)) {
      return;
    }
  }
  if (!copy)
    return;

  OpFoldResult readColumns, writeColumns;
  auto src = stripRowPrefix(copy.getSource(), readColumns)
                 .getDefiningOp<memref::ReinterpretCastOp>();
  auto dst = stripRowPrefix(copy.getTarget(), writeColumns)
                 .getDefiningOp<memref::SubViewOp>();
  if (!src || !dst || src.getType().getRank() != 2 ||
      dst.getType().getRank() != 2 || dst.getSourceType().getRank() != 2 ||
      !isa<MemRefType>(src.getSource().getType()) ||
      src.getSource().getType().getRank() != 1 ||
      !isConstantIntValue(src.getMixedSizes()[0], 1))
    return;
  auto columnStride = getConstantIntValue(src.getMixedStrides()[1]);
  if (!columnStride || *columnStride <= 0)
    return;
  Value rowOffset = dyn_cast<Value>(dst.getMixedOffsets()[0]);
  if (!dst.getSourceType().getLayout().isIdentity() ||
      !isConstantIntValue(dst.getMixedSizes()[0], 1) ||
      !isConstantIntValue(dst.getMixedOffsets()[1], 0) ||
      dst.getStaticStrides() != ArrayRef<int64_t>{1, 1} || !rowOffset ||
      !isRowOrShiftedRow(rowOffset, row, loop) ||
      !hasDistinctBuffers(loop, src.getSource(), dst.getSource()))
    return;

  if (!readColumns)
    readColumns = src.getMixedSizes()[1];
  if (!writeColumns)
    writeColumns = dst.getMixedSizes()[1];
  auto offset = dyn_cast<Value>(src.getMixedOffsets()[0]);
  if (!offset || readColumns != writeColumns)
    return;
  UniformValues invariants(loop);
  if (invariants.contains(offset) ||
      (isa<Value>(readColumns) &&
       !invariants.contains(cast<Value>(readColumns))))
    return;
  int64_t tileRows = dst.getSourceType().getDimSize(0);
  auto group = matchRowGroup(loop, offset, tileRows, indexBits);
  if (!group || !preservesSubBlockTiling(loop, *group, rowOffset, tileRows))
    return;

  auto staticColumns = getConstantIntValue(readColumns);
  if (staticColumns)
    readColumns = rewriter.getIndexAttr(*staticColumns);
  if (group->ramp) {
    int64_t maxColumns = group->ramp->stride / *columnStride;
    int64_t tileColumns = dst.getSourceType().getDimSize(1);
    if (staticColumns) {
      if (*staticColumns > maxColumns)
        return;
    } else if (ShapedType::isDynamic(tileColumns) || tileColumns > maxColumns) {
      Value columns = cast<Value>(readColumns);
      if (!loop.isDefinedOutsideOfLoop(columns))
        return;
      guardDynamicColumns(loop, columns, maxColumns, rewriter);
    }
  } else if (!supportsRowBroadcast(dst.getType().getElementType())) {
    return;
  }

  Location loc = copy.getLoc();
  Value upper = loop.getUpperBound();
  Value unitStep = loop.getStep();
  rewriter.setInsertionPoint(loop);
  Value width = group->split->getOperand(1);
  if (!loop.isDefinedOutsideOfLoop(width))
    width = rewriter.create<arith::ConstantIndexOp>(loc, group->width);
  if (group->isPeriodic()) {
    loop.getUpperBoundMutable().assign(
        rewriter.create<arith::MinSIOp>(loc, upper, width));
    rewriter.replaceAllUsesWith(group->split->getResult(0), row);
  } else {
    loop.getStepMutable().assign(width);
    if (group->ramp)
      rewriter.replaceOp(group->ramp->add, group->ramp->base);
  }
  rewriter.setInsertionPoint(copy);
  Value left = rewriter.create<arith::SubIOp>(loc, upper, row);
  Value count;
  if (group->isPeriodic())
    count = rewriter.create<arith::CeilDivUIOp>(loc, left, width);
  else
    count = rewriter.create<arith::MinSIOp>(loc, left, width);
  if (!group->ramp) {
    broadcastRemainingRows(copy, dst, readColumns, count, unitStep,
                           group->isPeriodic() ? width : unitStep, rewriter);
  } else {
    int64_t stride = group->ramp->stride;
    SmallVector<OpFoldResult> sizes{count, readColumns};
    auto one = rewriter.getIndexAttr(1);
    auto layout = StridedLayoutAttr::get(
        rewriter.getContext(), ShapedType::kDynamic, {stride, *columnStride});
    auto type = MemRefType::get(
        {ShapedType::kDynamic, staticColumns.value_or(ShapedType::kDynamic)},
        src.getType().getElementType(), layout, src.getType().getMemorySpace());
    auto source = rewriter.create<memref::ReinterpretCastOp>(
        loc, type, src.getSource(), src.getMixedOffsets()[0], sizes,
        SmallVector<OpFoldResult>{rewriter.getIndexAttr(stride),
                                  rewriter.getIndexAttr(*columnStride)});
    auto target = rewriter.create<memref::SubViewOp>(
        loc, dst.getSource(), dst.getMixedOffsets(), sizes,
        SmallVector<OpFoldResult>{one, one});
    rewriter.replaceOpWithNewOp<memref::CopyOp>(copy, source, target);
  }
  for (Operation &op :
       llvm::make_early_inc_range(llvm::reverse(*loop.getBody())))
    if (isOpTriviallyDead(&op))
      rewriter.eraseOp(&op);
}

} // namespace

void coalesceGroupedRowCopies(ModuleOp module) {
  IRRewriter rewriter(module.getContext());
  unsigned indexBits = DataLayout(module)
                           .getTypeSizeInBits(rewriter.getIndexType())
                           .getFixedValue();
  SmallVector<scf::ForOp> loops;
  module.walk([&](scf::ForOp loop) { loops.push_back(loop); });
  for (auto loop : loops)
    coalesceRowLoop(loop, rewriter, indexBits);
}

} // namespace mlir::triton::bufferopt
