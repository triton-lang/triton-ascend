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
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "llvm/ADT/DenseSet.h"

#include <limits>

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

struct RowGroup {
  int64_t width;
  int64_t stride;
  Value lane;
};

// Strip the views that only re-describe a memref, so that two operands can be
// compared by the buffer they ultimately address.
Value stripMemRefViews(Value value) {
  while (true) {
    if (auto view = value.getDefiningOp<memref::SubViewOp>())
      value = view.getSource();
    else if (auto cast = value.getDefiningOp<memref::CastOp>())
      value = cast.getSource();
    else if (auto view = value.getDefiningOp<memref::ViewOp>())
      value = view.getSource();
    else if (auto reinterpret = value.getDefiningOp<memref::ReinterpretCastOp>())
      value = reinterpret.getSource();
    else
      return value;
  }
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

// A value computed inside the loop is still row independent when its whole
// backward slice avoids the induction variable and the region arguments.
bool isRowIndependent(Value value, scf::ForOp loop) {
  llvm::SmallDenseSet<Value> visited;
  SmallVector<Value> worklist{value};
  while (!worklist.empty()) {
    Value current = worklist.pop_back_val();
    if (!visited.insert(current).second)
      continue;
    if (loop.isDefinedOutsideOfLoop(current))
      continue;
    if (isa<BlockArgument>(current))
      return false;
    Operation *defining = current.getDefiningOp();
    if (!loop->isAncestor(defining))
      continue;
    worklist.append(defining->getOperands().begin(),
                    defining->getOperands().end());
  }
  return true;
}

int64_t signedMaximum(Type type, unsigned indexBits) {
  unsigned bits =
      type.isIndex() ? indexBits : cast<IntegerType>(type).getWidth();
  return bits >= 64 ? std::numeric_limits<int64_t>::max()
                    : (int64_t{1} << (bits - 1)) - 1;
}

// Match base(key[row / width]) + (row % width) * stride. The base may
// include arbitrary group-invariant arithmetic and an outer tile offset.
std::optional<RowGroup> matchAddress(scf::ForOp loop, Value offset,
                                     int64_t tileRows, unsigned indexBits) {
  Value row = loop.getInductionVar();
  Value groupIndex, divisor;
  for (auto extract : loop.getBody()->getOps<tensor::ExtractOp>()) {
    if (extract.getIndices().size() != 1 ||
        !loop.isDefinedOutsideOfLoop(extract.getTensor()))
      continue;
    Value index = extract.getIndices()[0];
    Operation *div = index.getDefiningOp();
    // The row is non-negative (the loop starts at zero), so a signed division
    // groups the rows the same way the unsigned one does.
    if (div && isa<arith::DivUIOp, arith::DivSIOp>(div) &&
        div->getOperand(0) == row) {
      groupIndex = index;
      divisor = div->getOperand(1);
      break;
    }
  }
  if (!groupIndex)
    return std::nullopt;
  auto width = getConstantIntValue(divisor);
  if (!width || *width <= 1 || *width > tileRows ||
      tileRows > signedMaximum(row.getType(), indexBits) - (*width - 1))
    return std::nullopt;

  llvm::SmallDenseSet<Value> uniform{groupIndex};
  auto isUniform = [&](Value v) {
    return loop.isDefinedOutsideOfLoop(v) || uniform.contains(v);
  };
  for (Operation &op : loop.getBody()->without_terminator())
    if (llvm::all_of(op.getOperands(), isUniform))
      uniform.insert(op.getResults().begin(), op.getResults().end());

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
    if (isUniform(add.getLhs()))
      offset = add.getRhs();
    else if (isUniform(add.getRhs()))
      offset = add.getLhs();
    else
      return std::nullopt;
  }
  if (auto ext = offset.getDefiningOp<arith::ExtSIOp>())
    offset = ext.getIn();
  else if (auto ext = offset.getDefiningOp<arith::ExtUIOp>())
    offset = ext.getIn();
  int64_t stride = 1;
  if (auto mul = offset.getDefiningOp<arith::MulIOp>()) {
    auto factor = getConstantIntValue(mul.getRhs());
    Value lane = mul.getLhs();
    if (!factor) {
      factor = getConstantIntValue(mul.getLhs());
      lane = mul.getRhs();
    }
    if (!factor || *factor <= 0 ||
        *factor > signedMaximum(offset.getType(), indexBits) / (*width - 1))
      return std::nullopt;
    stride = *factor;
    offset = lane;
  }
  Operation *rem = offset.getDefiningOp();
  if (!isa_and_nonnull<arith::RemSIOp, arith::RemUIOp>(rem) ||
      !isConstantIntValue(rem->getOperand(1), *width))
    return std::nullopt;
  Value dividend = rem->getOperand(0);
  if (tileRows - 1 > signedMaximum(dividend.getType(), indexBits))
    return std::nullopt;
  if (auto castOp = dividend.getDefiningOp<arith::IndexCastOp>())
    dividend = castOp.getIn();
  if (dividend != row)
    return std::nullopt;
  return RowGroup{*width, stride, offset};
}

void coalesceRowLoop(scf::ForOp loop, IRRewriter &rewriter,
                     unsigned indexBits) {
  Value row = loop.getInductionVar();
  if (!loop->hasAttr("ExtractedLoadOrStore") ||
      !loop->hasAttr("hivm.parallel_loop") || loop.getNumResults() ||
      !row.getType().isIndex() ||
      !isConstantIntValue(loop.getLowerBound(), 0) ||
      !isConstantIntValue(loop.getStep(), 1))
    return;

  memref::CopyOp copy;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto candidate = dyn_cast<memref::CopyOp>(op)) {
      if (copy || !op.getAttrs().empty())
        return;
      copy = candidate;
    } else if (!isa<arith::ArithDialect>(op.getDialect()) &&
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
  // The read side is one row of the gathered buffer. Its columns may be
  // strided, and the buffer it describes may be a view of a bigger one.
  if (!src || !dst || src.getType().getRank() != 2 ||
      dst.getType().getRank() != 2 ||
      !isa<MemRefType>(src.getSource().getType()) ||
      src.getSource().getType().getRank() != 1 ||
      !isConstantIntValue(src.getMixedSizes()[0], 1))
    return;
  auto columnStride = getConstantIntValue(src.getMixedStrides()[1]);
  if (!columnStride || *columnStride <= 0)
    return;
  // The write side is one row of an identity-layout tile. The row may carry a
  // group-invariant offset when the tile starts at a runtime row.
  Value rowOffset = dyn_cast<Value>(dst.getMixedOffsets()[0]);
  if (dst.getSourceType().getRank() != 2 ||
      !dst.getSourceType().getLayout().isIdentity() ||
      !isConstantIntValue(dst.getMixedSizes()[0], 1) ||
      !isConstantIntValue(dst.getMixedOffsets()[1], 0) ||
      dst.getStaticStrides() != ArrayRef<int64_t>{1, 1} ||
      !rowOffset || !isRowOrShiftedRow(rowOffset, row, loop))
    return;

  // The tile is a local buffer, so it cannot alias the gathered rows.
  Value tile = stripMemRefViews(dst.getSource());
  Value readBase = stripMemRefViews(src.getSource());
  if (!isa_and_nonnull<memref::AllocOp>(tile.getDefiningOp()) ||
      !loop.isDefinedOutsideOfLoop(tile) ||
      !loop.isDefinedOutsideOfLoop(readBase) || readBase == tile)
    return;
  if (!readColumns)
    readColumns = src.getMixedSizes()[1];
  if (!writeColumns)
    writeColumns = dst.getMixedSizes()[1];
  if (readColumns != writeColumns ||
      (isa<Value>(readColumns) &&
       !isRowIndependent(cast<Value>(readColumns), loop)))
    return;
  auto offset = dyn_cast<Value>(src.getMixedOffsets()[0]);
  if (!offset)
    return;
  int64_t tileRows = dst.getSourceType().getDimSize(0);
  auto group = matchAddress(loop, offset, tileRows, indexBits);
  if (!group || !group->lane.hasOneUse())
    return;

  // Rows of the merged copy read `readColumns * columnStride` elements each,
  // starting `group->stride` elements apart, so they may not overlap.
  auto staticColumns = getConstantIntValue(readColumns);
  if (staticColumns && *staticColumns * *columnStride > group->stride)
    return;
  if (staticColumns)
    readColumns = rewriter.getIndexAttr(*staticColumns);
  int64_t tileColumns = dst.getSourceType().getDimSize(1);
  bool columnsFit = !ShapedType::isDynamic(tileColumns) &&
                    tileColumns * *columnStride <= group->stride;
  // The runtime overlap check runs before the loop, so it needs a column count
  // that is already available there.
  if (!staticColumns && !columnsFit &&
      !loop.isDefinedOutsideOfLoop(cast<Value>(readColumns)))
    return;
  Location loc = copy.getLoc();
  rewriter.setInsertionPoint(loop);
  Value step = rewriter.create<arith::ConstantIndexOp>(loc, group->width);
  if (!staticColumns && !columnsFit) {
    // Keep the individual copies when adjacent source rows would overlap.
    Value extent = cast<Value>(readColumns);
    if (*columnStride != 1)
      extent = rewriter.create<arith::MulIOp>(
          loc, extent,
          rewriter.create<arith::ConstantIndexOp>(loc, *columnStride));
    Value stride = rewriter.create<arith::ConstantIndexOp>(loc, group->stride);
    Value fits = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ule, extent, stride);
    auto branch =
        rewriter.create<scf::IfOp>(loc, fits, /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(branch.elseBlock());
    rewriter.clone(*loop);
    loop->moveBefore(branch.thenBlock()->getTerminator());
  }

  loop.getStepMutable().assign(step);
  rewriter.setInsertionPoint(group->lane.getDefiningOp());
  rewriter.replaceOpWithNewOp<arith::ConstantOp>(
      group->lane.getDefiningOp(),
      rewriter.getIntegerAttr(group->lane.getType(), 0));
  rewriter.setInsertionPoint(copy);
  Value left = rewriter.create<arith::SubIOp>(loc, loop.getUpperBound(), row);
  Value count = rewriter.create<arith::MinSIOp>(loc, left, step);
  SmallVector<OpFoldResult> sizes{count, readColumns};
  auto one = rewriter.getIndexAttr(1);
  auto layout = StridedLayoutAttr::get(
      rewriter.getContext(), ShapedType::kDynamic,
      {group->stride, *columnStride});
  auto type = MemRefType::get(
      {ShapedType::kDynamic, staticColumns.value_or(ShapedType::kDynamic)},
      src.getType().getElementType(), layout, src.getType().getMemorySpace());
  auto source = rewriter.create<memref::ReinterpretCastOp>(
      loc, type, src.getSource(), src.getMixedOffsets()[0], sizes,
      SmallVector<OpFoldResult>{
          rewriter.getIndexAttr(group->stride),
          rewriter.getIndexAttr(*columnStride)});
  auto target = rewriter.create<memref::SubViewOp>(
      loc, dst.getSource(),
      SmallVector<OpFoldResult>{rowOffset, rewriter.getIndexAttr(0)}, sizes,
      SmallVector<OpFoldResult>{one, one});
  rewriter.replaceOpWithNewOp<memref::CopyOp>(copy, source, target);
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
