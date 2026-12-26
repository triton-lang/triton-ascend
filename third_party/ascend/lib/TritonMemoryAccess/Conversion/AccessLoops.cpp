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
#include "TritonMemoryAccess/Utils/PointerAddress.h"
#include "Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir::triton::memory_access {

static Value extractLane(Value value, ValueRange indices, Location loc,
                         ConversionPatternRewriter &rewriter) {
  if (!value || !isa<RankedTensorType>(value.getType()))
    return value;
  return rewriter.create<tensor::ExtractOp>(loc, value, indices);
}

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

Value remapField(OpFoldResult field, Location loc,
                 ConversionPatternRewriter &rewriter) {
  if (auto value = dyn_cast<Value>(field))
    return rewriter.getRemappedValue(value);
  auto attr = cast<TypedAttr>(cast<Attribute>(field));
  return rewriter.create<arith::ConstantOp>(loc, attr);
}

Value indexValue(Value value, Location loc, OpBuilder &builder) {
  if (value.getType().isIndex())
    return value;
  return builder.create<arith::IndexCastOp>(loc, builder.getIndexType(), value);
}

FailureOr<LaneAddress> getLaneAddress(const ptr::PtrInfo &info,
                                      const AccessFacts &facts,
                                      ValueRange indices, Location loc,
                                      ConversionPatternRewriter &rewriter) {
  Value addresses = facts.laneBaseAddresses.lookup(info.base);
  Value base = rewriter.getRemappedValue(addresses ? addresses : info.base);
  if (!base)
    return failure();
  if (!info.hasScalarBase()) {
    // Pointer tensor block arguments and int_to_ptr results are carried as
    // numerical byte addresses. Loading the pointee here would read GM twice.
    if (!isa<RankedTensorType>(base.getType()) ||
        !getElementTypeOrSelf(base.getType()).isInteger(64))
      return failure();
    Value bytes = extractLane(base, indices, loc, rewriter);
    Type element = info.getElementType();
    if (element.isInteger(1))
      element = rewriter.getI8Type();
    base = createScalarPointerCast(
        rewriter, loc, MemRefType::get({ShapedType::kDynamic}, element), bytes);
  }
  if (!isa<MemRefType>(base.getType()))
    return failure();
  if (info.offsets.fullOffsets) {
    Value offsets = remapField(info.offsets.fullOffsets, loc, rewriter);
    if (!offsets)
      return failure();
    return LaneAddress{base,
                       indexValue(extractLane(offsets, indices, loc, rewriter),
                                  loc, rewriter)};
  }
  if (!info.block || !info.offsets.hasStructuredForm() ||
      indices.size() != info.offsets.axes.size())
    return failure();
  Value index = indexValue(remapField(info.offsets.scalarOffset, loc, rewriter),
                           loc, rewriter);
  for (auto [iv, axis] : llvm::zip_equal(indices, info.offsets.axes)) {
    Value stride =
        indexValue(remapField(axis.stride, loc, rewriter), loc, rewriter);
    Value delta = rewriter.create<arith::MulIOp>(loc, iv, stride);
    index = rewriter.create<arith::AddIOp>(loc, index, delta);
  }
  return LaneAddress{base, index};
}

// The pointer ABI may present only a single element at its current address.
// Establish the bounds of this access directly on the underlying allocation.
// In particular, do not take a subview past the bounds of an int_to_ptr
// carrier.
Value accessView(LaneAddress addr, ArrayRef<OpFoldResult> sizes,
                 ArrayRef<int64_t> strides, Location loc,
                 ConversionPatternRewriter &rewriter) {
  auto src = cast<MemRefType>(addr.base.getType());
  OpFoldResult origin = getAsOpFoldResult(addr.index);
  int64_t displacement = src.getStridesAndOffset().second;
  if (displacement != 0) {
    OpFoldResult baseOffset = rewriter.getIndexAttr(displacement);
    if (ShapedType::isDynamic(displacement))
      baseOffset =
          rewriter.create<memref::ExtractStridedMetadataOp>(loc, addr.base)
              .getOffset();
    origin = addOpFoldResult(baseOffset, origin, loc, rewriter,
                             rewriter.getIndexType());
  }
  int64_t offset = getConstantIntValue(origin).value_or(ShapedType::kDynamic);
  if (offset < 0 && !ShapedType::isDynamic(offset)) {
    origin = getValueOrCreateConstantIndexOp(rewriter, loc, origin);
    offset = ShapedType::kDynamic;
  }
  SmallVector<int64_t> shape;
  for (auto size : sizes)
    shape.push_back(getConstantIntValue(size).value_or(ShapedType::kDynamic));
  auto layout = StridedLayoutAttr::get(rewriter.getContext(), offset, strides);
  auto type = MemRefType::get(shape, src.getElementType(), layout,
                              src.getMemorySpace());
  return rewriter.create<memref::ReinterpretCastOp>(
      loc, type, addr.base, origin, sizes,
      getAsIndexOpFoldResult(rewriter.getContext(), strides));
}

static FailureOr<Value> nativeAddress(LaneAddress addr, Location loc,
                                      ConversionPatternRewriter &rewriter) {
  auto base = materializePointerAddress(addr.base, loc, rewriter);
  if (failed(base))
    return failure();
  auto ty = cast<MemRefType>(addr.base.getType()).getElementType();
  Value stride = rewriter.create<arith::ConstantIntOp>(
      loc, (ty.getIntOrFloatBitWidth() + 7) / 8, 64);
  Value off = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(),
                                                  addr.index);
  off = rewriter.create<arith::MulIOp>(loc, off, stride);
  Value address = rewriter.create<arith::AddIOp>(loc, *base, off);
  return rewriter
      .create<LLVM::IntToPtrOp>(
          loc, LLVM::LLVMPointerType::get(rewriter.getContext(), 1), address)
      .getResult();
}

static Value castBoolean(Value value, Type target, Location loc,
                         OpBuilder &builder) {
  if (value.getType() == target)
    return value;
  if (target.isInteger(1) && value.getType().isInteger(8))
    return builder.create<arith::TruncIOp>(loc, target, value);
  if (target.isInteger(8) && value.getType().isInteger(1))
    return builder.create<arith::ExtUIOp>(loc, target, value);
  return {};
}

// One active lane performs its GM operation under the original predicate.
template <typename Op>
FailureOr<Value> emitLane(Op op, typename Op::Adaptor adaptor, LaneAddress addr,
                          ValueRange indices, Value storeBuffer, bool templates,
                          ConversionPatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Type physical = cast<MemRefType>(addr.base.getType()).getElementType();
  if constexpr (std::is_same_v<Op, StoreOp>) {
    Value val =
        castBoolean(extractLane(adaptor.getValue(), indices, loc, rewriter),
                    physical, loc, rewriter);
    if (!val)
      return failure();
    Value view =
        accessView(addr, {rewriter.getIndexAttr(1)}, {1}, loc, rewriter);
    Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    rewriter.create<memref::StoreOp>(loc, val, storeBuffer, ValueRange{zero});
    rewriter.create<memref::CopyOp>(loc, storeBuffer, view);
    return Value{};
  } else if constexpr (std::is_same_v<Op, LoadOp>) {
    Value result;
    if (op.getIsVolatile()) {
      auto pointer = nativeAddress(addr, loc, rewriter);
      if (failed(pointer))
        return failure();
      result = rewriter.create<LLVM::LoadOp>(loc, physical, *pointer, 0, true);
    } else {
      Value view =
          accessView(addr, {rewriter.getIndexAttr(1)}, {1}, loc, rewriter);
      Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
      result = rewriter.create<memref::LoadOp>(loc, view, ValueRange{zero});
    }
    result =
        castBoolean(result, getElementTypeOrSelf(op.getType()), loc, rewriter);
    if (!result)
      return failure();
    return result;
  } else {
    Value val = extractLane(adaptor.getVal(), indices, loc, rewriter);
    Value view =
        accessView(addr, {rewriter.getIndexAttr(1)}, {1}, loc, rewriter);
    if constexpr (std::is_same_v<Op, AtomicCASOp>)
      return emitAtomicLane(
          op, val, extractLane(adaptor.getCmp(), indices, loc, rewriter), view,
          templates, rewriter);
    else
      return emitAtomicLane(op, val, view, templates, rewriter);
  }
}

Value makeTransferSubview(Value buffer, ArrayRef<int64_t> shape,
                          ArrayRef<OpFoldResult> offsets,
                          ArrayRef<OpFoldResult> sizes, Location loc,
                          ConversionPatternRewriter &rewriter) {
  auto bufferType = cast<MemRefType>(buffer.getType());
  SmallVector<OpFoldResult> strides(bufferType.getRank(),
                                    rewriter.getIndexAttr(1));
  auto type = cast<MemRefType>(memref::SubViewOp::inferRankReducedResultType(
      shape, bufferType, offsets, sizes, strides));
  return rewriter.create<memref::SubViewOp>(loc, type, buffer, offsets, sizes,
                                            strides);
}

OpFoldResult remapBound(OpFoldResult bound,
                        ConversionPatternRewriter &rewriter) {
  if (auto v = dyn_cast<Value>(bound))
    return rewriter.getRemappedValue(v);
  return bound;
}

// DynamicCV groups vector accesses with their allocation and tensor result.
// NPU IR also treats the marker as a promise that the loop runs on AIV.
Value enterAccessLoop(Operation *op, Value lower, Value upper, Value step,
                      ConversionPatternRewriter &rw, bool onVectorCore,
                      bool parallelRows) {
  auto loop = rw.create<scf::ForOp>(op->getLoc(), lower, upper, step);
  if (onVectorCore && isa<LoadOp, StoreOp>(op))
    loop->setAttr(hivm::ExtractLoadStoreAttr, rw.getUnitAttr());
  // The sub-block partitioner must split independent row iterations
  // rather than the single-row GM view inside the loop.
  if (parallelRows)
    loop->setAttr("hivm.parallel_loop", rw.getUnitAttr());
  rw.setInsertionPointToStart(loop.getBody());
  return loop.getInductionVar();
}

// A mask may narrow overlapping logical rows into disjoint intervals.
// The row stride must cover the selected width. Outer axes can still
// have arbitrary addresses, since each rectangle has its own origin.
static std::optional<int64_t> getRowPitch(const Access &access, unsigned axis,
                                          int64_t run) {
  auto tile = access.tile;
  if (!axis || axis + 1 != tile.getRank() || run <= 1 ||
      run != tile.getDimSize(axis) || access.residual)
    return std::nullopt;
  const auto &row = access.info.offsets.axes[axis - 1];
  if (row.kind != ptr::AxisKind::Structured)
    return std::nullopt;
  auto pitch = getConstantIntValue(row.stride);
  int64_t width = run;
  if (auto *bounds = access.bounds) {
    // The address is extracted even for an empty row interval. Keep the
    // origin inside the tile and let the view size limit the transfer.
    auto start = getConstantIntValue(bounds->offsets[axis]);
    auto size = getConstantIntValue(bounds->dims[axis]);
    if (!isConstantIntValue(bounds->offsets[axis - 1], 0) || !start ||
        *start < 0 || *start >= run || !size || *size <= 0 ||
        *size > run - *start)
      return std::nullopt;
    width = *size;
  }
  if (!pitch || *pitch < width)
    return std::nullopt;
  return pitch;
}

template <typename Op>
FailureOr<Value>
emitSlices(Op op, typename Op::Adaptor adaptor, const AccessFacts &facts,
           const Access &access, unsigned copyAxis, int64_t run, int64_t stride,
           SliceKind kind, ConversionPatternRewriter &rewriter) {
  auto tile = access.tile;
  auto *bounds = access.bounds;
  Value residual = access.residual;
  Location loc = op.getLoc();
  std::optional<MemoryBoundary> blockBounds;
  if (!op.getBoundaryCheck().empty()) {
    auto boundary = getMemoryBoundary(op.getPtr(), op.getBoundaryCheck(), {},
                                      facts.pointers, rewriter);
    if (failed(boundary))
      return failure();
    blockBounds = std::move(*boundary);
  }
  auto bufType = MemRefType::get(tile.getShape(), tile.getElementType());
  // A complete inner rectangle needs only one copy per outer coordinate.
  auto pitch = blockBounds ? std::nullopt : getRowPitch(access, copyAxis, run);
  Value local, deferredOther;
  if constexpr (std::is_same_v<Op, LoadOp>) {
    local = rewriter.create<memref::AllocOp>(loc, bufType);
    Value other = adaptor.getOther();
    if (!other && blockBounds) {
      Type element = tile.getElementType();
      TypedAttr padding = rewriter.getZeroAttr(element);
      if (op.getPadding() == PaddingOption::PAD_NAN) {
        auto floating = cast<FloatType>(element);
        padding = FloatAttr::get(floating,
                                 APFloat::getNaN(floating.getFloatSemantics()));
      }
      Value scalar = rewriter.create<arith::ConstantOp>(loc, padding);
      other = rewriter.create<triton::SplatOp>(loc, tile, scalar);
    }
    if (other) {
      bool partial = bounds && !blockBounds &&
                     !isConstantIntValue(bounds->dims[copyAxis],
                                         tile.getDimSize(copyAxis));
      deferredOther =
          initializeLoadBuffer(local, other, loc, rewriter, partial);
    }
  } else if (!pitch || tile.getRank() > 2) {
    local = rewriter.create<bufferization::ToMemrefOp>(loc, bufType,
                                                       adaptor.getValue());
  }
  auto zero = rewriter.getIndexAttr(0);
  auto one = rewriter.getIndexAttr(1);
  auto index = [&](OpFoldResult x) {
    return getValueOrCreateConstantIndexOp(rewriter, loc, x);
  };
  bool bounded = bounds || blockBounds;
  SmallVector<OpFoldResult> starts(tile.getRank(), zero), ends;
  for (auto [i, size] : llvm::enumerate(tile.getShape())) {
    if (bounded) {
      starts[i] = blockBounds ? blockBounds->tileStarts[i]
                              : remapBound(bounds->offsets[i], rewriter);
      OpFoldResult count = blockBounds ? blockBounds->sizes[i]
                                       : remapBound(bounds->dims[i], rewriter);
      ends.push_back(addOpFoldResult(starts[i], count, loc, rewriter,
                                     rewriter.getIndexType()));
    } else {
      ends.push_back(rewriter.getIndexAttr(size));
    }
    if (blockBounds && bounds) {
      auto maskStart = remapBound(bounds->offsets[i], rewriter);
      auto maskEnd =
          addOpFoldResult(maskStart, remapBound(bounds->dims[i], rewriter), loc,
                          rewriter, rewriter.getIndexType());
      starts[i] = maxOpFoldResult(starts[i], maskStart, loc, rewriter);
      ends[i] = maxOpFoldResult(
          starts[i], minOpFoldResult(ends[i], maskEnd, loc, rewriter), loc,
          rewriter);
    }
  }

  {
    OpBuilder::InsertionGuard insertion(rewriter);
    // A matrix row can be loaded on Cube. Its predicate and row index
    // still need scalar transfers from the vector core.
    auto enterSliceLoop = [&](OpFoldResult start, OpFoldResult end,
                              OpFoldResult step) {
      return enterAccessLoop(op, index(start), index(end), index(step),
                             rewriter, kind == SliceKind::Vector,
                             kind == SliceKind::ParallelRows);
    };
    SmallVector<Value> indices(tile.getRank());
    for (unsigned i = 0; i < tile.getRank(); ++i) {
      if (i == copyAxis)
        continue;
      if (pitch && i + 1 == copyAxis) {
        indices[i] = index(starts[i]);
        continue;
      }
      indices[i] = enterSliceLoop(starts[i], ends[i], one);
    }
    OpFoldResult col = starts[copyAxis];
    OpFoldResult count =
        bounded ? subOpFoldResult(ends[copyAxis], col, loc, rewriter)
                : OpFoldResult(rewriter.getIndexAttr(run));
    if (run == 1) {
      col = enterSliceLoop(col, ends[copyAxis], one);
      count = one;
    } else if (run != tile.getDimSize(copyAxis)) {
      auto step = rewriter.getIndexAttr(run);
      auto end = rewriter.getIndexAttr(tile.getDimSize(copyAxis));
      Value group = enterSliceLoop(zero, end, step);
      col = group;
      if (bounded) {
        col = maxOpFoldResult(group, starts[copyAxis], loc, rewriter);
        auto next = addOpFoldResult(group, step, loc, rewriter,
                                    rewriter.getIndexType());
        count = subOpFoldResult(
            minOpFoldResult(next, ends[copyAxis], loc, rewriter), col, loc,
            rewriter);
      }
    }
    if (bounded && !pitch) {
      Value nonempty = rewriter.create<arith::CmpIOp>(
          loc, arith::CmpIPredicate::sgt, index(count), index(zero));
      auto guard = rewriter.create<scf::IfOp>(loc, nonempty);
      rewriter.setInsertionPointToStart(&guard.getThenRegion().front());
    }
    indices[copyAxis] = index(col);
    if (residual) {
      Value active = extractPredicate(rewriter.getRemappedValue(residual),
                                      indices, loc, rewriter);
      auto guard = rewriter.create<scf::IfOp>(loc, active);
      rewriter.setInsertionPointToStart(&guard.getThenRegion().front());
    }
    auto addr = getLaneAddress(access.info, facts, indices, loc, rewriter);
    if (failed(addr)) {
      op.emitError("cannot materialize the first address of a memory slice");
      return failure();
    }
    SmallVector<OpFoldResult> offsets(indices.begin(), indices.end());
    SmallVector<OpFoldResult> sizes(tile.getRank(), one);
    sizes[copyAxis] = count;
    // ND2NZ changes a matrix destination from rank two to rank four.
    // Keep the source row and its destination slice at the same logical
    // rank so the layout conversion still sees both matrix dimensions.
    Value gm;
    if (pitch) {
      unsigned row = copyAxis - 1;
      offsets[row] = starts[row];
      offsets[copyAxis] = starts[copyAxis];
      sizes[row] = subOpFoldResult(ends[row], starts[row], loc, rewriter);
      gm = accessView(*addr, {sizes[row], count}, {*pitch, 1}, loc, rewriter);
      if constexpr (std::is_same_v<Op, StoreOp>) {
        // A single rectangle is a direct tensor writeback. Keep the
        // producer visible to the same lowering used by block stores.
        if (tile.getRank() == 2) {
          Value source = ConverterUtils::makeExtractSliceOp(
              adaptor.getValue(), offsets, sizes, loc, rewriter);
          auto store =
              rewriter.create<bufferization::MaterializeInDestinationOp>(
                  loc, source, gm);
          store.setWritable(true);
          return Value{};
        }
      }
    } else if (kind != SliceKind::Vector) {
      gm = accessView(*addr, sizes, {run, 1}, loc, rewriter);
    } else {
      gm = accessView(*addr, {count}, {stride}, loc, rewriter);
    }
    auto shape = cast<MemRefType>(gm.getType()).getShape();
    Value row =
        makeTransferSubview(local, shape, offsets, sizes, loc, rewriter);
    if constexpr (std::is_same_v<Op, LoadOp>)
      rewriter.create<memref::CopyOp>(loc, gm, row);
    else
      rewriter.create<memref::CopyOp>(loc, row, gm);
  }
  if constexpr (std::is_same_v<Op, LoadOp>) {
    Value loaded = rewriter.create<bufferization::ToTensorOp>(loc, tile, local,
                                                              true, true);
    if (deferredOther)
      loaded = rewriter.create<arith::SelectOp>(loc, adaptor.getMask(), loaded,
                                                deferredOther);
    return loaded;
  }
  return Value{};
}

template <typename Op>
LogicalResult emitUnstructured(Op op, typename Op::Adaptor adaptor,
                               const AccessFacts &facts, const Access &access,
                               bool templates,
                               ConversionPatternRewriter &rewriter) {
  auto tile = access.tile;
  auto *bounds = access.bounds;
  Value residual = access.residual;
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
  Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  Value scalar;
  {
    OpBuilder::InsertionGuard outer(rewriter);
    SmallVector<Value> indices;
    if (tile) {
      for (auto [axis, size] : llvm::enumerate(tile.getShape())) {
        Value start = zero, end;
        if (bounds) {
          start = getValueOrCreateConstantIndexOp(
              rewriter, loc, remapBound(bounds->offsets[axis], rewriter));
          Value count = getValueOrCreateConstantIndexOp(
              rewriter, loc, remapBound(bounds->dims[axis], rewriter));
          end = rewriter.create<arith::AddIOp>(loc, start, count);
        } else {
          end = rewriter.create<arith::ConstantIndexOp>(loc, size);
        }
        indices.push_back(enterAccessLoop(op, start, end, one, rewriter));
      }
    }
    Value mask;
    if (residual) {
      Value predicate = rewriter.getRemappedValue(residual);
      if (!predicate)
        return op.emitError("cannot remap the residual access predicate");
      mask = extractPredicate(predicate, indices, loc, rewriter);
    }
    auto addr = getLaneAddress(access.info, facts, indices, loc, rewriter);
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
    if (mask) {
      auto guard = rewriter.create<scf::IfOp>(
          loc, needsResult ? TypeRange{element} : TypeRange{}, mask,
          needsResult);
      {
        OpBuilder::InsertionGuard insertion(rewriter);
        rewriter.setInsertionPointToStart(&guard.getThenRegion().front());
        auto active = emitLane(op, adaptor, *addr, indices, storeBuffer,
                               templates, rewriter);
        if (failed(active))
          return failure();
        if (needsResult) {
          rewriter.create<scf::YieldOp>(loc, *active);
          rewriter.setInsertionPointToStart(&guard.getElseRegion().front());
          Value inactive;
          if constexpr (std::is_same_v<Op, LoadOp>) {
            inactive = extractLane(adaptor.getOther(), indices, loc, rewriter);
            if (!inactive && op.getPadding() == PaddingOption::PAD_NAN) {
              auto floating = cast<FloatType>(element);
              inactive = rewriter.create<arith::ConstantOp>(
                  loc,
                  FloatAttr::get(
                      floating, APFloat::getNaN(floating.getFloatSemantics())));
            }
          }
          if (!inactive)
            inactive = rewriter.create<arith::ConstantOp>(
                loc, rewriter.getZeroAttr(element));
          rewriter.create<scf::YieldOp>(loc, inactive);
        }
      }
      if (needsResult)
        scalar = guard.getResult(0);
    } else {
      auto active = emitLane(op, adaptor, *addr, indices, storeBuffer,
                             templates, rewriter);
      if (failed(active))
        return failure();
      scalar = *active;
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
template FailureOr<Value> emitLane(LoadOp, LoadOp::Adaptor, LaneAddress,
                                   ValueRange, Value, bool,
                                   ConversionPatternRewriter &);

template FailureOr<Value> emitSlices(LoadOp, LoadOp::Adaptor,
                                     const AccessFacts &facts,
                                     const Access &access, unsigned, int64_t,
                                     int64_t, SliceKind,
                                     ConversionPatternRewriter &rewriter);
template FailureOr<Value> emitSlices(StoreOp, StoreOp::Adaptor,
                                     const AccessFacts &facts,
                                     const Access &access, unsigned, int64_t,
                                     int64_t, SliceKind,
                                     ConversionPatternRewriter &rewriter);

template LogicalResult emitUnstructured(LoadOp, LoadOp::Adaptor,
                                        const AccessFacts &facts,
                                        const Access &access, bool,
                                        ConversionPatternRewriter &rewriter);

template LogicalResult emitUnstructured(StoreOp, StoreOp::Adaptor,
                                        const AccessFacts &facts,
                                        const Access &access, bool,
                                        ConversionPatternRewriter &rewriter);

template LogicalResult emitUnstructured(AtomicRMWOp, AtomicRMWOp::Adaptor,
                                        const AccessFacts &facts,
                                        const Access &access, bool,
                                        ConversionPatternRewriter &rewriter);

template LogicalResult emitUnstructured(AtomicCASOp, AtomicCASOp::Adaptor,
                                        const AccessFacts &facts,
                                        const Access &access, bool,
                                        ConversionPatternRewriter &rewriter);
} // namespace mlir::triton::memory_access
