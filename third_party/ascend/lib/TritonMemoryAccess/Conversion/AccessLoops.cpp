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

#include "AccessLoops.h"
#include "AccessLowering.h"
#include "MemoryView.h"
#include "TritonMemoryAccess/Utils/OpFoldResultUtils.h"
#include "Utils/Utils.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::triton::memory_access {

// Project a lane predicate through shape operations. A transposed broadcast
// need not materialize a full boolean tile just to read one bit.
static Value extractPredicate(Value value, ValueRange indices, Location loc,
                              ConversionPatternRewriter &rewriter) {
  if (auto trans = value.getDefiningOp<TransOp>()) {
    SmallVector<Value> sourceIndices(indices.size());
    for (auto [i, axis] : llvm::enumerate(trans.getOrder()))
      sourceIndices[axis] = indices[i];
    return extractPredicate(trans.getSrc(), sourceIndices, loc, rewriter);
  }
  if (auto broadcast = value.getDefiningOp<BroadcastOp>()) {
    SmallVector<Value> sourceIndices(indices);
    auto shape = broadcast.getSrc().getType().getShape();
    for (auto [i, size] : llvm::enumerate(shape))
      if (size == 1)
        sourceIndices[i] = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    return extractPredicate(broadcast.getSrc(), sourceIndices, loc, rewriter);
  }
  if (auto expand = value.getDefiningOp<ExpandDimsOp>()) {
    SmallVector<Value> sourceIndices(indices);
    sourceIndices.erase(sourceIndices.begin() + expand.getAxis());
    return extractPredicate(expand.getSrc(), sourceIndices, loc, rewriter);
  }
  return extractLane(value, indices, loc, rewriter);
}

static FailureOr<Value> getResidualPredicate(Operation *op, Value residual,
                                             ValueRange indices,
                                             ConversionPatternRewriter &rw) {
  if (!residual)
    return Value{};
  Value predicate = rw.getRemappedValue(residual);
  if (!predicate)
    return op->emitError("cannot remap the residual access predicate");
  return extractPredicate(predicate, indices, op->getLoc(), rw);
}

// Canonicalization removes static one-trip loops, including clipped tiles.
// Keep the original bounds and residual predicate for the selected lane.
static bool hasSingleLane(const AccessInfo &access) {
  return !access.tile || access.tile.getNumElements() == 1 ||
         (access.bounds() &&
          llvm::all_of(access.bounds()->dims, [](OpFoldResult size) {
            return isConstantIntValue(size, 1);
          }));
}

// One active lane performs its GM operation under the original predicate.
template <typename Op>
static FailureOr<Value>
emitLane(Op op, typename Op::Adaptor adaptor, LaneAddress addr,
         ValueRange indices, Value storeBuffer, bool templates,
         const AccessInfo &access, bool vectorAtomic, bool forceCas,
         ConversionPatternRewriter &rewriter) {
  Location loc = op.getLoc();
  if constexpr (std::is_same_v<Op, LoadOp>) {
    return emitLoadLane(op, addr, rewriter);
  } else if constexpr (std::is_same_v<Op, StoreOp>) {
    Value value = extractLane(adaptor.getValue(), indices, loc, rewriter);
    if (failed(emitStoreLane(op, value, addr, storeBuffer, rewriter)))
      return failure();
    return Value{};
  } else {
    Value val = extractLane(adaptor.getVal(), indices, loc, rewriter);
    Value view =
        accessView(addr, {rewriter.getIndexAttr(1)}, {1}, loc, rewriter);
    if constexpr (std::is_same_v<Op, AtomicCASOp>)
      return emitAtomicLane(
          op, val, extractLane(adaptor.getCmp(), indices, loc, rewriter), view,
          templates, rewriter);
    else {
      if (vectorAtomic && !templates && op.getScope() == MemSyncScope::GPU &&
          hasSingleLane(access))
        return emitLockedScalarRMW(op, val, view, rewriter);
      return emitAtomicLane(op, val, view, templates, forceCas, rewriter);
    }
  }
}

namespace {
struct AxisRange {
  OpFoldResult start, end;

  std::pair<Value, Value> materialize(Location loc, OpBuilder &builder) const {
    return {getValueOrCreateConstantIndexOp(builder, loc, start),
            getValueOrCreateConstantIndexOp(builder, loc, end)};
  }
};
} // namespace

// Keep [start, end) in tile coordinates. Slices clip the transfer to the
// checked block. Lanes must still visit out-of-block coordinates for padding.
static AxisRange getAxisRange(const AccessInfo &access, unsigned axis,
                              OpFoldResult zero, Location loc,
                              ConversionPatternRewriter &rw,
                              const MemoryBoundary *block = nullptr) {
  auto interval = [&](OpFoldResult start, OpFoldResult size) -> AxisRange {
    return {start, addOpFoldResult(start, size, loc, rw, rw.getIndexType())};
  };
  AxisRange range{zero, rw.getIndexAttr(access.tile.getDimSize(axis))};
  if (block)
    range = interval(block->tileStarts[axis], block->sizes[axis]);
  if (!access.bounds())
    return range;
  auto mask = interval(remapBound(access.bounds()->offsets[axis], rw),
                       remapBound(access.bounds()->dims[axis], rw));
  if (!block)
    return mask;
  auto start = maxOpFoldResult(range.start, mask.start, loc, rw);
  auto end = minOpFoldResult(range.end, mask.end, loc, rw);
  return {start, maxOpFoldResult(start, end, loc, rw)};
}

std::pair<Value, Value> materializeLaneRange(const AccessInfo &access,
                                             unsigned axis, Value zero,
                                             Location loc,
                                             ConversionPatternRewriter &rw) {
  return getAxisRange(access, axis, zero, loc, rw).materialize(loc, rw);
}

// DynamicCV groups vector accesses with their allocation and tensor result.
// NPU IR also treats the marker as a promise that the loop runs on AIV.
static Value enterAccessLoop(Operation *op, AxisRange range, OpFoldResult step,
                             ConversionPatternRewriter &rw, bool onVectorCore,
                             bool parallelRows) {
  Location loc = op->getLoc();
  auto [lower, upper] = range.materialize(loc, rw);
  Value stride = getValueOrCreateConstantIndexOp(rw, loc, step);
  auto loop = rw.create<scf::ForOp>(loc, lower, upper, stride);
  if (onVectorCore)
    loop->setAttr(hivm::ExtractLoadStoreAttr, rw.getUnitAttr());
  // The sub-block partitioner must split independent row iterations
  // rather than the single-row GM view inside the loop.
  if (parallelRows)
    loop->setAttr("hivm.parallel_loop", rw.getUnitAttr());
  rw.setInsertionPointToStart(loop.getBody());
  return loop.getInductionVar();
}

// Each axis outside the copy contributes one loop. With no copied axes the
// same traversal visits individual lanes. Rank zero needs no loops.
static SmallVector<Value>
enterAccessLoops(Operation *op, const AccessInfo &access, OpFoldResult zero,
                 OpFoldResult one, bool onVectorCore,
                 ConversionPatternRewriter &rw,
                 ArrayRef<unsigned> copyAxes = {},
                 ArrayRef<AxisRange> ranges = {}, bool parallelRows = false) {
  Location loc = op->getLoc();
  unsigned rank = access.tile ? access.tile.getRank() : 0;
  SmallVector<Value> indices(rank);
  for (unsigned axis = 0; axis < rank; ++axis) {
    // Copies need the clipped extents after entering the loops. For lanes
    // keep the original insertion point at each level of the nest.
    auto range = ranges.empty() ? getAxisRange(access, axis, zero, loc, rw)
                                : ranges[axis];
    if (!copyAxes.empty() && axis == copyAxes.back())
      continue; // The innermost copy coordinate depends on the run length.
    if (copyAxes.size() == 2 && axis == copyAxes.front()) {
      indices[axis] = getValueOrCreateConstantIndexOp(rw, loc, range.start);
      continue;
    }
    indices[axis] =
        enterAccessLoop(op, range, one, rw, onVectorCore, parallelRows);
  }
  return indices;
}

// A mask may narrow overlapping logical rows into disjoint intervals.
// The row stride must cover the selected width. Outer axes can still
// have arbitrary addresses, since each rectangle has its own origin.
std::optional<int64_t> getRowPitch(const AccessInfo &access, unsigned axis,
                                   int64_t run, bool allowMaskedRows) {
  auto tile = access.tile;
  if (!axis || axis + 1 != tile.getRank() || run <= 1 ||
      run != tile.getDimSize(axis))
    return std::nullopt;
  // The predicate at the first lane must cover the entire rectangle.
  bool guarded = access.mask.residual != nullptr;
  if (guarded) {
    const auto &invariant = access.mask.residualInvariantAxes;
    if (invariant.size() <= axis || !invariant[axis - 1] || !invariant[axis])
      return std::nullopt;
  }
  const auto &row = access.info.offsets.axes[axis - 1];
  if (row.kind != ptr::AxisKind::Structured)
    return std::nullopt;
  auto pitch = getConstantIntValue(row.stride);
  int64_t width = run;
  if (auto *bounds = access.bounds()) {
    // The address is extracted even for an empty row interval. Keep the
    // origin inside the tile and let the view size limit the transfer.
    auto start = getConstantIntValue(bounds->offsets[axis]);
    auto size = getConstantIntValue(bounds->dims[axis]);
    if (!isConstantIntValue(bounds->offsets[axis - 1], 0) || !start ||
        *start < 0 || *start >= run)
      return std::nullopt;
    guarded |= !size;
    // A clipped width cannot exceed the remaining columns. Only combine
    // guarded rows when the row axis itself is complete.
    width = size.value_or(run - *start);
    if (width <= 0 || width > run - *start)
      return std::nullopt;
    if (guarded &&
        !isConstantIntValue(bounds->dims[axis - 1], tile.getDimSize(axis - 1)))
      return std::nullopt;
  }
  if (!pitch || *pitch < width)
    return std::nullopt;
  if (guarded && !allowMaskedRows)
    return std::nullopt;
  return pitch;
}

namespace {
struct CopySlice {
  LaneAddress address;
  SmallVector<OpFoldResult> offsets, sizes;
};
} // namespace

// The view covers the transfer axis and, for pitched copies, the preceding
// row axis. Keep the foldable bounds outside the loop nest.
static FailureOr<CopySlice>
enterCopySlice(Operation *op, const AccessInfo &access, unsigned axis,
               int64_t run, SliceKind kind, bool parallelRows, bool pitched,
               const MemoryBoundary *blockBounds,
               ConversionPatternRewriter &rewriter) {
  Location loc = op->getLoc();
  auto tile = access.tile;
  unsigned rank = tile.getRank();
  bool bounded = access.bounds() || blockBounds;
  auto zero = rewriter.getIndexAttr(0);
  auto one = rewriter.getIndexAttr(1);
  SmallVector<AxisRange> ranges(rank);
  for (auto [i, range] : llvm::enumerate(ranges))
    range = getAxisRange(access, i, zero, loc, rewriter, blockBounds);

  auto index = [&](OpFoldResult x) {
    return getValueOrCreateConstantIndexOp(rewriter, loc, x);
  };
  // A matrix row can be loaded on Cube. Its predicate and row index
  // still need scalar transfers from the vector core.
  bool onVectorCore = kind != SliceKind::Matrix;
  auto enterGuard = [&](Value predicate) {
    auto guard = rewriter.create<scf::IfOp>(loc, predicate);
    rewriter.setInsertionPointToStart(&guard.getThenRegion().front());
  };
  SmallVector<unsigned, 2> copyAxes;
  if (pitched)
    copyAxes.push_back(axis - 1);
  copyAxes.push_back(axis);
  auto indices = enterAccessLoops(op, access, zero, one, onVectorCore, rewriter,
                                  copyAxes, ranges, parallelRows);

  const auto &columns = ranges[axis];
  OpFoldResult col = columns.start;
  OpFoldResult count = bounded
                           ? subOpFoldResult(columns.end, col, loc, rewriter)
                           : OpFoldResult(rewriter.getIndexAttr(run));
  if (run == 1) {
    col =
        enterAccessLoop(op, columns, one, rewriter, onVectorCore, parallelRows);
    count = one;
  } else if (run != tile.getDimSize(axis)) {
    auto step = rewriter.getIndexAttr(run);
    auto end = rewriter.getIndexAttr(tile.getDimSize(axis));
    Value group = enterAccessLoop(op, {zero, end}, step, rewriter, onVectorCore,
                                  parallelRows);
    col = group;
    if (bounded) {
      col = maxOpFoldResult(group, columns.start, loc, rewriter);
      auto next =
          addOpFoldResult(group, step, loc, rewriter, rewriter.getIndexType());
      count = subOpFoldResult(minOpFoldResult(next, columns.end, loc, rewriter),
                              col, loc, rewriter);
    }
  }
  // Never sample a predicate or address from an empty column interval.
  if (bounded && (!pitched || kind == SliceKind::FullRankVector)) {
    Value nonempty = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::sgt, index(count), index(zero));
    enterGuard(nonempty);
    if (pitched) {
      const auto &rows = ranges[axis - 1];
      enterGuard(rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::sgt, index(rows.end), index(rows.start)));
    }
  }
  indices[axis] = index(col);

  auto predicate =
      getResidualPredicate(op, access.mask.residual, indices, rewriter);
  if (failed(predicate))
    return failure();
  if (*predicate)
    enterGuard(*predicate);
  auto addr = getLaneAddress(access.info, indices, loc, rewriter);
  if (failed(addr))
    return op->emitError(
        "cannot materialize the first address of a memory slice");

  CopySlice slice;
  slice.address = *addr;
  slice.offsets.assign(indices.begin(), indices.end());
  slice.sizes.assign(rank, one);
  slice.sizes[axis] = count;
  if (pitched) {
    auto [start, end] = ranges[axis - 1];
    slice.offsets[axis - 1] = start;
    slice.offsets[axis] = columns.start;
    slice.sizes[axis - 1] = subOpFoldResult(end, start, loc, rewriter);
  }
  return slice;
}

template <typename Op>
FailureOr<Value> emitSlices(Op op, typename Op::Adaptor adaptor,
                            const AccessInfo &access,
                            ArrayRef<unsigned> copyAxes, int64_t run,
                            int64_t stride, SliceKind kind, bool parallelRows,
                            ConversionPatternRewriter &rewriter) {
  unsigned copyAxis = copyAxes.back();
  auto tile = access.tile;
  auto *bounds = access.bounds();
  Location loc = op.getLoc();
  std::optional<MemoryBoundary> blockBounds;
  if (!op.getBoundaryCheck().empty()) {
    auto boundary = getMemoryBoundary(op.getPtr(), op.getBoundaryCheck(), {},
                                      access.info, rewriter);
    if (failed(boundary))
      return failure();
    blockBounds = std::move(*boundary);
  }
  auto bufType = MemRefType::get(tile.getShape(), tile.getElementType());
  // A complete inner rectangle needs only one copy per outer coordinate.
  std::optional<int64_t> pitch;
  if (copyAxes.size() == 2)
    pitch =
        getConstantIntValue(access.info.offsets.axes[copyAxes.front()].stride);
  else if (kind == SliceKind::Matrix && !blockBounds)
    pitch = getRowPitch(access, copyAxis, run);
  Value local, deferredOther;
  bool restoreMatrixPad = false;
  if constexpr (std::is_same_v<Op, LoadOp>) {
    local = rewriter.create<memref::AllocOp>(loc, bufType);
    Value other = adaptor.getOther();
    if (!other && blockBounds) {
      Value scalar = loadPadding(op, tile.getElementType(), rewriter);
      other = rewriter.create<triton::SplatOp>(loc, tile, scalar);
    }
    if (other) {
      bool partial = bounds && !blockBounds &&
                     !isConstantIntValue(bounds->dims[copyAxis],
                                         tile.getDimSize(copyAxis));
      // Cube row DMA can zero-pad a short row, but it cannot supply an
      // arbitrary pad value or initialize a row that was never copied.
      restoreMatrixPad =
          kind == SliceKind::Matrix && bounds && !blockBounds &&
          (!isConstantIntValue(bounds->dims.front(), tile.getDimSize(0)) ||
           (partial && !matchPattern(other, m_PosZeroFloat()) &&
            !matchPattern(other, m_Zero()))) &&
          ConverterUtils::getScalarValue(other, loc, rewriter);
      // A full rectangle overwrites every lane. A residual predicate may
      // still skip arbitrary rows, even with full rectangular bounds.
      Value scalar;
      if (kind == SliceKind::FullRankVector && pitch && bounds &&
          !access.mask.residual && !blockBounds)
        scalar = ConverterUtils::getScalarValue(other, loc, rewriter);
      if (scalar) {
        MaskState rectangle;
        if (failed(getAccessRectangle(bounds, rewriter, rectangle)))
          return failure();
        fillPartialLoad(scalar, local, rectangle.dims, rewriter);
      } else if (!restoreMatrixPad) {
        deferredOther =
            initializeLoadBuffer(local, other, loc, rewriter, partial);
      }
    }
  } else if (!pitch || tile.getRank() > 2) {
    local = rewriter.create<bufferization::ToMemrefOp>(loc, bufType,
                                                       adaptor.getValue());
  }
  {
    OpBuilder::InsertionGuard insertion(rewriter);
    auto slice = enterCopySlice(
        op, access, copyAxis, run, kind, parallelRows, pitch.has_value(),
        blockBounds ? &*blockBounds : nullptr, rewriter);
    if (failed(slice))
      return failure();
    auto &offsets = slice->offsets;
    auto &sizes = slice->sizes;
    auto count = sizes[copyAxis];
    auto addr = slice->address;
    Value gm;
    if (kind == SliceKind::FullRankVector) {
      // RegBase propagates a collapse through the UB subview. Dropping
      // unit axes here would invalidate its reassociation. Those axes
      // never advance in GM, even for the single-row fallback.
      SmallVector<int64_t> strides(tile.getRank(), 1);
      if (pitch)
        strides[copyAxis - 1] = *pitch;
      gm = accessView(addr, sizes, strides, loc, rewriter);
    } else if (pitch) {
      unsigned row = copyAxis - 1;
      gm = accessView(addr, {sizes[row], count}, {*pitch, 1}, loc, rewriter);
      if constexpr (std::is_same_v<Op, StoreOp>) {
        // A single rectangle is a direct tensor writeback. Keep the
        // producer visible to the same lowering used by block stores.
        if (tile.getRank() == 2) {
          Value source = ConverterUtils::makeExtractSliceOp(
              adaptor.getValue(), offsets, sizes, loc, rewriter);
          storeToView(op, source, gm, rewriter);
          return Value{};
        }
      }
    } else if (kind == SliceKind::Matrix) {
      // ND2NZ needs both matrix dimensions even for a single row.
      gm = accessView(addr, sizes, {run, 1}, loc, rewriter);
    } else {
      gm = accessView(addr, {count}, {stride}, loc, rewriter);
    }
    auto shape = cast<MemRefType>(gm.getType()).getShape();
    Value row =
        makeTransferSubview(local, shape, offsets, sizes, loc, rewriter);
    if constexpr (std::is_same_v<Op, LoadOp>)
      copyFromView(op, gm, row, rewriter);
    else
      copyToView(op, row, gm, rewriter);
  }
  if constexpr (std::is_same_v<Op, LoadOp>) {
    Value loaded = rewriter.create<bufferization::ToTensorOp>(loc, tile, local,
                                                              true, true);
    if (restoreMatrixPad) {
      // Keep padding elementwise. Inserting a short slice into a filled
      // tile can overwrite the rest of the final transfer unit.
      Value init = rewriter.create<tensor::EmptyOp>(loc, tile, ValueRange{});
      auto select = rewriter.create<hfusion::SelectOp>(
          loc, ValueRange{adaptor.getMask(), loaded, adaptor.getOther()},
          ValueRange{init});
      return select.getResults().front();
    }
    if (deferredOther)
      loaded = rewriter.create<arith::SelectOp>(loc, adaptor.getMask(), loaded,
                                                deferredOther);
    return loaded;
  }
  return Value{};
}

template <typename Op>
LogicalResult emitLanes(Op op, typename Op::Adaptor adaptor,
                        const AccessInfo &access, bool templates,
                        ConversionPatternRewriter &rewriter, bool vectorAtomic,
                        bool forceCas) {
  auto tile = access.tile;
  auto *bounds = access.bounds();
  Location loc = op.getLoc();
  if (tile && !tile.hasStaticShape())
    return op.emitError("expected a static Triton memory tile");
  bool needsResult = !op->use_empty();
  Type element =
      needsResult ? getElementTypeOrSelf(op->getResult(0).getType()) : Type{};
  Value buffer;
  if (tile && needsResult)
    buffer = rewriter.create<memref::AllocOp>(
        loc, MemRefType::get(tile.getShape(), element));

  Value storeBuffer;
  if constexpr (std::is_same_v<Op, StoreOp>) {
    // Adjacent programs can share a GM cache line. Stage each active lane
    // in aligned UB and let DMA write just its bytes.
    Type physical = getElementTypeOrSelf(adaptor.getValue().getType());
    if (physical.isInteger(1))
      physical = rewriter.getI8Type();
    auto staging =
        rewriter.create<memref::AllocOp>(loc, MemRefType::get({1}, physical));
    staging.setAlignment(32);
    storeBuffer = staging;
  }

  if constexpr (std::is_same_v<Op, LoadOp>) {
    if (buffer && bounds && adaptor.getOther())
      initializeLoadBuffer(buffer, adaptor.getOther(), loc, rewriter);
  }
  // The target synchronization analysis sees memref loads/stores. Operations
  // with native pointer operands require explicit ordering with the DMA pipes.
  bool native = false;
  if constexpr (std::is_same_v<Op, LoadOp>)
    native = op.getIsVolatile();
  auto barrier = [&] {
    rewriter.create<hivm::PipeBarrierOp>(
        loc, hivm::PipeAttr::get(rewriter.getContext(), hivm::PIPE::PIPE_ALL));
  };
  if (native)
    barrier();
  Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  Value scalar;
  {
    OpBuilder::InsertionGuard outer(rewriter);
    Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    // Keep an atomic retry and its condition on the same core.
    bool onVectorCore = isa<LoadOp, StoreOp>(op.getOperation()) || vectorAtomic;
    auto indices =
        enterAccessLoops(op, access, zero, one, onVectorCore, rewriter);
    auto predicate =
        getResidualPredicate(op, access.mask.residual, indices, rewriter);
    if (failed(predicate))
      return failure();
    Value mask = *predicate;
    auto addr = getLaneAddress(access.info, indices, loc, rewriter);
    if (failed(addr))
      return op.emitError("cannot materialize the exact lane address");
    if constexpr (std::is_same_v<Op, LoadOp> || std::is_same_v<Op, StoreOp>) {
      if (!op.getBoundaryCheck().empty()) {
        if (!access.info.block)
          return op.emitError("missing checked block coordinates");
        const auto &block = *access.info.block;
        for (int32_t axis : op.getBoundaryCheck()) {
          auto origin = indexValue(
              remapField(block.coordinateOffsets[axis], loc, rewriter), loc,
              rewriter);
          auto limit =
              indexValue(remapField(block.parentShape[axis], loc, rewriter),
                         loc, rewriter);
          Value coord =
              rewriter.create<arith::AddIOp>(loc, origin, indices[axis]);
          Value lower = rewriter.create<arith::CmpIOp>(
              loc, arith::CmpIPredicate::sge, coord, zero);
          Value upper = rewriter.create<arith::CmpIOp>(
              loc, arith::CmpIPredicate::slt, coord, limit);
          Value in = rewriter.create<arith::AndIOp>(loc, lower, upper);
          mask = mask
                     ? rewriter.create<arith::AndIOp>(loc, mask, in).getResult()
                     : in;
        }
      }
    }
    scf::IfOp guard;
    if (mask) {
      guard = rewriter.create<scf::IfOp>(
          loc, needsResult ? TypeRange{element} : TypeRange{}, mask,
          needsResult);
      // The predicate and the guarded lane belong to the same vector
      // subblock. Do not copy the mask producer onto CUBE.
      if (vectorAtomic && (buffer || !needsResult))
        guard->setAttr(hivm::kVecOnlyAttrName, rewriter.getUnitAttr());
      rewriter.setInsertionPointToStart(&guard.getThenRegion().front());
    }
    // A one-trip loop can disappear before MIX splitting. Keep a template
    // retry, the test of its returned value, and the final handoff together.
    // A scalar SSA result cannot escape a no-result scope.
    if (templates && vectorAtomic && !guard && hasSingleLane(access) &&
        (buffer || !needsResult))
      enterAtomicVectorScope(loc, rewriter);
    auto active = emitLane(op, adaptor, *addr, indices, storeBuffer, templates,
                           access, vectorAtomic, forceCas, rewriter);
    if (failed(active))
      return failure();
    if (!guard) {
      scalar = *active;
    } else {
      if (needsResult) {
        rewriter.create<scf::YieldOp>(loc, *active);
        rewriter.setInsertionPointToStart(&guard.getElseRegion().front());
        Value inactive;
        if constexpr (std::is_same_v<Op, LoadOp>) {
          inactive = extractLane(adaptor.getOther(), indices, loc, rewriter);
          if (!inactive)
            inactive = loadPadding(op, element, rewriter);
        } else {
          inactive = rewriter.create<arith::ConstantOp>(
              loc, rewriter.getZeroAttr(element));
        }
        rewriter.create<scf::YieldOp>(loc, inactive);
        scalar = guard.getResult(0);
      }
      rewriter.setInsertionPointAfter(guard);
    }
    if (buffer)
      rewriter.create<memref::StoreOp>(loc, scalar, buffer, indices);
  }
  if (native)
    barrier();
  if (!needsResult)
    rewriter.eraseOp(op);
  else if (buffer)
    rewriter.replaceOpWithNewOp<bufferization::ToTensorOp>(op, tile, buffer,
                                                           true, true);
  else
    rewriter.replaceOp(op, scalar);
  return success();
}

template FailureOr<Value> emitSlices(LoadOp, LoadOp::Adaptor,
                                     const AccessInfo &access,
                                     ArrayRef<unsigned>, int64_t, int64_t,
                                     SliceKind, bool,
                                     ConversionPatternRewriter &rewriter);
template FailureOr<Value> emitSlices(StoreOp, StoreOp::Adaptor,
                                     const AccessInfo &access,
                                     ArrayRef<unsigned>, int64_t, int64_t,
                                     SliceKind, bool,
                                     ConversionPatternRewriter &rewriter);

template LogicalResult emitLanes(LoadOp, LoadOp::Adaptor, const AccessInfo &,
                                 bool, ConversionPatternRewriter &, bool, bool);
template LogicalResult emitLanes(StoreOp, StoreOp::Adaptor, const AccessInfo &,
                                 bool, ConversionPatternRewriter &, bool, bool);
template LogicalResult emitLanes(AtomicRMWOp, AtomicRMWOp::Adaptor,
                                 const AccessInfo &, bool,
                                 ConversionPatternRewriter &, bool, bool);
template LogicalResult emitLanes(AtomicCASOp, AtomicCASOp::Adaptor,
                                 const AccessInfo &, bool,
                                 ConversionPatternRewriter &, bool, bool);
} // namespace mlir::triton::memory_access
