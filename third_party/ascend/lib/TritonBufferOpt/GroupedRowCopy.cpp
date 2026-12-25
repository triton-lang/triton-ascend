#include "TritonBufferOpt/BufferOptimizations.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <limits>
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
    else if (auto reinterpret =
                 value.getDefiningOp<memref::ReinterpretCastOp>())
      value = reinterpret.getSource();
    else if (auto viewLike = value.getDefiningOp<ViewLikeOpInterface>()) {
      Value source = viewLike.getViewSource();
      if (source == value)
        return value;
      value = source;
    } else
      return value;
  }
}

bool isDistinctBufferRoot(Value value, Value tile) {
  if (value == tile)
    return false;
  if (auto argument = dyn_cast<BlockArgument>(value))
    return isa<func::FuncOp>(argument.getOwner()->getParentOp());
  Operation *defining = value.getDefiningOp();
  return isa_and_nonnull<memref::AllocOp, memref::AllocaOp,
                         memref::GetGlobalOp>(defining);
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

enum class RowGroupMode {
  StridedWithinGroup,
  BroadcastContiguous,
  BroadcastStrided,
};

struct RowGroup {
  RowGroupMode mode;
  int64_t width;
  int64_t stride;
  Value lane;
  llvm::SmallDenseSet<Value> uniform;
};

struct RowSplit {
  Value result;
  Value divisor;
};

bool isUniformValue(Value value, scf::ForOp loop,
                    const llvm::SmallDenseSet<Value> &uniform) {
  return loop.isDefinedOutsideOfLoop(value) || uniform.contains(value);
}

// Mark every value that is constant for all rows in one group. The seed is the
// row / width or row % width result; loop invariants are uniform as well.
llvm::SmallDenseSet<Value> buildUniformSet(scf::ForOp loop, Value seed) {
  llvm::SmallDenseSet<Value> uniform{seed};
  for (Operation &op : loop.getBody()->without_terminator())
    if (llvm::all_of(op.getOperands(), [&](Value operand) {
          return isUniformValue(operand, loop, uniform);
        }))
      for (Value result : op.getResults())
        uniform.insert(result);
  return uniform;
}

SmallVector<RowSplit> collectRowSplits(scf::ForOp loop, Value row,
                                       bool collectDivision) {
  SmallVector<RowSplit> splits;
  for (Operation &op : loop.getBody()->without_terminator()) {
    bool matches = collectDivision ? isa<arith::DivUIOp, arith::DivSIOp>(&op)
                                   : isa<arith::RemUIOp, arith::RemSIOp>(&op);
    if (!matches || op.getNumOperands() != 2 || op.getNumResults() != 1 ||
        op.getOperand(0) != row)
      continue;
    splits.push_back(RowSplit{op.getResult(0), op.getOperand(1)});
  }
  return splits;
}

std::optional<int64_t> matchWidth(Value divisor, Value row, int64_t tileRows,
                                  unsigned indexBits) {
  auto width = getConstantIntValue(divisor);
  if (!width || *width <= 1 || *width > tileRows || tileRows <= 0 ||
      tileRows > signedMaximum(row.getType(), indexBits) - (*width - 1))
    return std::nullopt;
  return *width;
}

// Match base + (row % width) * stride, where base is uniform within each
// division group. The base may include arbitrary group-invariant arithmetic
// and an outer tile offset.
std::optional<RowGroup> matchRamp(scf::ForOp loop, Value offset, Value row,
                                  int64_t width, int64_t tileRows,
                                  unsigned indexBits,
                                  llvm::SmallDenseSet<Value> uniform) {
  auto isUniform = [&](Value value) {
    return isUniformValue(value, loop, uniform);
  };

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
        *factor > signedMaximum(offset.getType(), indexBits) / (width - 1))
      return std::nullopt;
    stride = *factor;
    offset = lane;
  }

  if (auto ext = offset.getDefiningOp<arith::ExtSIOp>())
    offset = ext.getIn();
  else if (auto ext = offset.getDefiningOp<arith::ExtUIOp>())
    offset = ext.getIn();
  if (auto castOp = offset.getDefiningOp<arith::IndexCastOp>())
    offset = castOp.getIn();

  Operation *rem = offset.getDefiningOp();
  if (!isa_and_nonnull<arith::RemSIOp, arith::RemUIOp>(rem) ||
      !isConstantIntValue(rem->getOperand(1), width))
    return std::nullopt;
  Value dividend = rem->getOperand(0);
  if (tileRows - 1 > signedMaximum(dividend.getType(), indexBits))
    return std::nullopt;
  if (auto castOp = dividend.getDefiningOp<arith::IndexCastOp>())
    dividend = castOp.getIn();
  if (dividend != row)
    return std::nullopt;
  return RowGroup{RowGroupMode::StridedWithinGroup, width, stride, offset,
                  std::move(uniform)};
}

std::optional<RowGroup> matchRowGroup(scf::ForOp loop, Value offset,
                                      int64_t tileRows, unsigned indexBits) {
  Value row = loop.getInductionVar();

  for (const RowSplit &split : collectRowSplits(loop, row, true)) {
    std::optional<int64_t> width =
        matchWidth(split.divisor, row, tileRows, indexBits);
    if (!width)
      continue;
    llvm::SmallDenseSet<Value> uniform = buildUniformSet(loop, split.result);
    if (isUniformValue(offset, loop, uniform))
      return RowGroup{
          RowGroupMode::BroadcastContiguous, *width, 0, Value(), {}};
    if (auto group = matchRamp(loop, offset, row, *width, tileRows, indexBits,
                               std::move(uniform)))
      return group;
  }

  for (const RowSplit &split : collectRowSplits(loop, row, false)) {
    std::optional<int64_t> width =
        matchWidth(split.divisor, row, tileRows, indexBits);
    if (!width)
      continue;
    llvm::SmallDenseSet<Value> uniform = buildUniformSet(loop, split.result);
    if (isUniformValue(offset, loop, uniform))
      return RowGroup{RowGroupMode::BroadcastStrided, *width, 0, Value(), {}};
  }
  return std::nullopt;
}

LogicalResult
collectLaneDependentOps(Value value, Value lane, scf::ForOp loop,
                        const llvm::SmallDenseSet<Value> &uniform,
                        llvm::SmallPtrSetImpl<Operation *> &visited,
                        SmallVectorImpl<Operation *> &ops) {
  if (value == lane || isUniformValue(value, loop, uniform))
    return success();
  Operation *op = value.getDefiningOp();
  if (!op || !loop->isAncestor(op) || op->getNumResults() != 1 ||
      op->getNumRegions() != 0 || !isa<arith::ArithDialect>(op->getDialect()) ||
      !isMemoryEffectFree(op))
    return failure();
  if (!visited.insert(op).second)
    return success();
  for (Value operand : op->getOperands())
    if (failed(collectLaneDependentOps(operand, lane, loop, uniform, visited,
                                       ops)))
      return failure();
  ops.push_back(op);
  return success();
}

Value createZeroValue(IRRewriter &rewriter, Location loc, Type type) {
  if (type.isIndex())
    return rewriter.create<arith::ConstantIndexOp>(loc, 0);
  if (auto intType = dyn_cast<IntegerType>(type))
    return rewriter.create<arith::ConstantOp>(
        loc, rewriter.getIntegerAttr(intType, 0));
  return Value();
}

bool isZeroConstant(Value value) {
  auto constant = value.getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return false;
  auto integer = dyn_cast<IntegerAttr>(constant.getValue());
  return integer && integer.getValue().isZero();
}

// Rebuild the source address with the per-row remainder replaced by zero.
// The original remainder stays available for any other users.
std::optional<Value>
rebuildOffsetWithoutLane(Value root, Value lane, scf::ForOp loop,
                         const llvm::SmallDenseSet<Value> &uniform,
                         IRRewriter &rewriter, Location loc) {
  llvm::SmallPtrSet<Operation *, 16> visited;
  SmallVector<Operation *> ops;
  if (failed(collectLaneDependentOps(root, lane, loop, uniform, visited, ops)))
    return std::nullopt;

  llvm::SmallPtrSet<Value, 16> available{lane};
  for (Operation *op : ops) {
    for (Value operand : op->getOperands())
      if (operand != lane && !isUniformValue(operand, loop, uniform) &&
          !available.contains(operand))
        return std::nullopt;
    available.insert(op->getResult(0));
  }

  Value zero = createZeroValue(rewriter, loc, lane.getType());
  if (!zero)
    return std::nullopt;

  IRMapping mapping;
  mapping.map(lane, zero);
  for (Operation *op : ops) {
    for (Value operand : op->getOperands())
      if (!mapping.contains(operand))
        mapping.map(operand, operand);
    SmallVector<Value, 4> operands;
    for (Value operand : op->getOperands())
      operands.push_back(mapping.lookup(operand));
    Value simplified;
    if (auto mul = dyn_cast<arith::MulIOp>(op)) {
      if (isZeroConstant(operands[0]) || isZeroConstant(operands[1]))
        simplified = createZeroValue(rewriter, loc, mul.getType());
    } else if (auto add = dyn_cast<arith::AddIOp>(op)) {
      if (isZeroConstant(operands[0]))
        simplified = operands[1];
      else if (isZeroConstant(operands[1]))
        simplified = operands[0];
    } else if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::IndexCastOp>(op)) {
      if (isZeroConstant(operands[0]))
        simplified = createZeroValue(rewriter, loc, op->getResult(0).getType());
    }
    if (simplified) {
      mapping.map(op->getResult(0), simplified);
      continue;
    }
    Operation *cloned = rewriter.clone(*op, mapping);
    mapping.map(op->getResult(0), cloned->getResult(0));
  }
  return mapping.lookupOrDefault(root);
}

void eraseDeadBodyOps(scf::ForOp loop, IRRewriter &rewriter) {
  SmallVector<Operation *> operations;
  for (Operation &op : *loop.getBody())
    if (!op.hasTrait<OpTrait::IsTerminator>())
      operations.push_back(&op);
  for (Operation *op : llvm::reverse(operations))
    if (isOpTriviallyDead(op))
      rewriter.eraseOp(op);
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
      dst.getStaticStrides() != ArrayRef<int64_t>{1, 1} || !rowOffset ||
      !isRowOrShiftedRow(rowOffset, row, loop))
    return;

  // The tile is a local buffer, so it cannot alias the gathered rows.
  Value tile = stripMemRefViews(dst.getSource());
  Value readBase = stripMemRefViews(src.getSource());
  if (!isa_and_nonnull<memref::AllocOp>(tile.getDefiningOp()) ||
      !loop.isDefinedOutsideOfLoop(tile) ||
      !loop.isDefinedOutsideOfLoop(readBase) ||
      !isDistinctBufferRoot(readBase, tile))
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
  std::optional<RowGroup> group =
      matchRowGroup(loop, offset, tileRows, indexBits);
  if (!group)
    return;
  if (group->mode == RowGroupMode::StridedWithinGroup && !group->lane)
    return;

  auto staticColumns = getConstantIntValue(readColumns);
  if (group->mode == RowGroupMode::StridedWithinGroup && staticColumns &&
      *staticColumns > group->stride / *columnStride)
    return;
  if (staticColumns)
    readColumns = rewriter.getIndexAttr(*staticColumns);

  int64_t tileColumns = dst.getSourceType().getDimSize(1);
  bool columnsFit = true;
  if (group->mode == RowGroupMode::StridedWithinGroup)
    columnsFit = !ShapedType::isDynamic(tileColumns) &&
                 tileColumns <= group->stride / *columnStride;
  // The runtime overlap check runs before the loop, so it needs a column count
  // that is already available there.
  if (group->mode == RowGroupMode::StridedWithinGroup && !staticColumns &&
      !columnsFit && !loop.isDefinedOutsideOfLoop(cast<Value>(readColumns)))
    return;

  Location loc = copy.getLoc();
  Value upper = loop.getUpperBound();
  rewriter.setInsertionPoint(loop);
  Value step = rewriter.create<arith::ConstantIndexOp>(loc, group->width);

  if (group->mode == RowGroupMode::StridedWithinGroup && !staticColumns &&
      !columnsFit) {
    // Keep the individual copies when adjacent source rows would overlap.
    Value extent = cast<Value>(readColumns);
    if (*columnStride != 1)
      extent = rewriter.create<arith::MulIOp>(
          loc, extent,
          rewriter.create<arith::ConstantIndexOp>(loc, *columnStride));
    Value stride = rewriter.create<arith::ConstantIndexOp>(loc, group->stride);
    Value fits = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ule,
                                                extent, stride);
    auto branch =
        rewriter.create<scf::IfOp>(loc, fits, /*withElseRegion=*/true);
    rewriter.setInsertionPointToStart(branch.elseBlock());
    rewriter.clone(*loop);
    loop->moveBefore(branch.thenBlock()->getTerminator());
  }

  Value sourceOffset = offset;
  if (group->mode == RowGroupMode::StridedWithinGroup) {
    rewriter.setInsertionPoint(copy);
    std::optional<Value> rebuilt = rebuildOffsetWithoutLane(
        offset, group->lane, loop, group->uniform, rewriter, loc);
    if (!rebuilt)
      return;
    sourceOffset = *rebuilt;
  }

  if (group->mode == RowGroupMode::BroadcastStrided) {
    Value cappedUpper = rewriter.create<arith::MinSIOp>(loc, upper, step);
    loop.getUpperBoundMutable().assign(cappedUpper);
  } else {
    loop.getStepMutable().assign(step);
  }

  rewriter.setInsertionPoint(copy);
  Value left = rewriter.create<arith::SubIOp>(loc, upper, row);
  Value count;
  if (group->mode == RowGroupMode::BroadcastStrided)
    count = rewriter.create<arith::CeilDivUIOp>(loc, left, step);
  else
    count = rewriter.create<arith::MinSIOp>(loc, left, step);
  SmallVector<OpFoldResult> sizes{count, readColumns};
  auto one = rewriter.getIndexAttr(1);
  int64_t sourceRowStride =
      group->mode == RowGroupMode::StridedWithinGroup ? group->stride : 0;
  auto layout =
      StridedLayoutAttr::get(rewriter.getContext(), ShapedType::kDynamic,
                             {sourceRowStride, *columnStride});
  auto type = MemRefType::get(
      {ShapedType::kDynamic, staticColumns.value_or(ShapedType::kDynamic)},
      src.getType().getElementType(), layout, src.getType().getMemorySpace());
  auto source = rewriter.create<memref::ReinterpretCastOp>(
      loc, type, src.getSource(), sourceOffset, sizes,
      SmallVector<OpFoldResult>{rewriter.getIndexAttr(sourceRowStride),
                                rewriter.getIndexAttr(*columnStride)});
  OpFoldResult targetRowStride = group->mode == RowGroupMode::BroadcastStrided
                                     ? rewriter.getIndexAttr(group->width)
                                     : one;
  auto target = rewriter.create<memref::SubViewOp>(
      loc, dst.getSource(),
      SmallVector<OpFoldResult>{rowOffset, rewriter.getIndexAttr(0)}, sizes,
      SmallVector<OpFoldResult>{targetRowStride, one});
  rewriter.replaceOpWithNewOp<memref::CopyOp>(copy, source, target);
  eraseDeadBodyOps(loop, rewriter);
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
