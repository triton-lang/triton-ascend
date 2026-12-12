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

#include "AccessLowering.h"
#include "MemoryOpConverter.h"
#include "TritonMemoryAccess/Utils/MemoryAccessTags.h"
#include "TritonMemoryAccess/Utils/OpFoldResultUtils.h"
#include "TritonMemoryAccess/Utils/PtrAnalysisUtils.h"
#include "Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace mlir::triton;

namespace mlir::triton::memory_access {
namespace {

Value getMask(Operation *op) {
  return llvm::TypeSwitch<Operation *, Value>(op)
      .Case<LoadOp, StoreOp, AtomicRMWOp>(
          [](auto access) { return access.getMask(); })
      .Default([](Operation *) { return Value{}; });
}

// A block store must cover distinct addresses. Sort strides so permutations
// are accepted too. The occupied span includes gaps and can exceed numel.
bool hasDisjointLanes(const ptr::OffsetInfo &offsets) {
  SmallVector<std::pair<int64_t, int64_t>> axes;
  for (auto [axis, size] : llvm::zip_equal(offsets.axes, offsets.getShape())) {
    if (size == 1)
      continue;
    if (!axis.stride)
      return false;
    auto stride = getConstantIntValue(axis.stride);
    if (!stride || *stride == 0 ||
        *stride == std::numeric_limits<int64_t>::min() ||
        ShapedType::isDynamic(size))
      return false;
    axes.emplace_back(std::abs(*stride), size);
  }
  llvm::sort(axes);
  int64_t span = 1;
  for (auto [stride, size] : axes) {
    int64_t delta;
    if (stride < span || llvm::MulOverflow(stride, size - 1, delta) ||
        llvm::AddOverflow(span, delta, span))
      return false;
  }
  return true;
}

// A non-owning view of one access in the pre-conversion snapshot. The
// rectangle alone can describe a block only if no residual mask remains.
struct Access {
  const ptr::PtrInfo &info;
  RankedTensorType tile;
  const MaskState *bounds;
  Value residual;
  ArrayRef<bool> invariantAxes;

  bool isStructured() const {
    return info.hasScalarBase() && info.offsets.hasStructuredForm();
  }

  bool canUseBlock() const {
    return isStructured() &&
           (!tile || (!residual && hasDisjointLanes(info.offsets)));
  }
};

Value extractLane(Value value, ValueRange indices, Location loc,
                  ConversionPatternRewriter &rewriter) {
  if (!value || !isa<RankedTensorType>(value.getType()))
    return value;
  return rewriter.create<tensor::ExtractOp>(loc, value, indices);
}

// Project a lane predicate through shape operations. A transposed broadcast
// need not materialize a full boolean tile just to read one bit.
Value extractPredicate(Value value, ValueRange indices, Location loc,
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

struct LaneAddress {
  Value base;
  Value index;
};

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

bool canUseIndirectTemplate(const ptr::PtrInfo &info, RankedTensorType tile) {
  if (!tile || tile.getRank() < 1 || tile.getRank() > 5 ||
      !tile.hasStaticShape() || !info.hasScalarBase() ||
      !info.offsets.fullOffsets)
    return false;
  auto offsets = dyn_cast<Value>(info.offsets.fullOffsets);
  auto type = offsets ? dyn_cast<RankedTensorType>(offsets.getType())
                      : RankedTensorType();
  if (!type || type.getShape() != tile.getShape() ||
      !(type.getElementType().isInteger(32) ||
        type.getElementType().isInteger(64)))
    return false;
  Type el = tile.getElementType();
  return el.isF16() || el.isBF16() || el.isF32() || el.isInteger(8) ||
         el.isInteger(16) || el.isInteger(32) || el.isInteger(64) ||
         isa<Float8E4M3FNType, Float8E5M2Type>(el);
}

template <typename Op>
LogicalResult emitIndirectTemplate(Op op, typename Op::Adaptor adaptor,
                                   const ptr::PtrInfo &info, bool isVolatile,
                                   ConversionPatternRewriter &rewriter) {
  Location loc = op.getLoc();
  Value base = rewriter.getRemappedValue(info.base);
  auto type = base ? dyn_cast<MemRefType>(base.getType()) : MemRefType();
  if (!type || type.getRank() != 1)
    return failure();
  Value offsets = remapField(info.offsets.fullOffsets, loc, rewriter);
  if (!offsets)
    return failure();
  // Templates start at the aligned pointer. Account for a base view that
  // already carries a displacement, in addition to this addptr's offsets.
  if (type.getStridesAndOffset().second != 0) {
    Value off = rewriter.create<memref::ExtractStridedMetadataOp>(loc, base)
                    .getOffset();
    auto offsetType = cast<RankedTensorType>(offsets.getType());
    if (!offsetType.getElementType().isInteger(64)) {
      offsetType = offsetType.clone(rewriter.getI64Type());
      offsets = rewriter.create<arith::ExtSIOp>(loc, offsetType, offsets);
    }
    Value i64 =
        rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(), off);
    Value splat = rewriter.create<triton::SplatOp>(loc, offsetType, i64);
    offsets = rewriter.create<arith::AddIOp>(loc, offsets, splat);
  }
  SmallVector<Value> args{base, offsets};
  StringRef name;
  if constexpr (std::is_same_v<Op, LoadOp>) {
    name = "triton_indirect_load";
    if (adaptor.getMask())
      args.push_back(adaptor.getMask());
    if (adaptor.getOther())
      args.push_back(adaptor.getOther());
  } else {
    name = "triton_indirect_store";
    args.push_back(adaptor.getValue());
    if (adaptor.getMask())
      args.push_back(adaptor.getMask());

    // A vector expanded with singleton dimensions is still one sequence
    // of lanes. Drop those dimensions together on offsets, values and mask
    // before handing the store to the indirect template.
    auto shape = cast<RankedTensorType>(offsets.getType()).getShape();
    if (shape.size() > 1 &&
        llvm::count_if(shape, [](int64_t n) { return n != 1; }) == 1) {
      ReassociationIndices axes;
      for (unsigned i = 0; i < shape.size(); ++i)
        axes.push_back(i);
      for (Value &arg : llvm::drop_begin(args))
        arg = rewriter.create<tensor::CollapseShapeOp>(
            loc, arg, ArrayRef<ReassociationIndices>{axes});
    }
  }
  ModuleOp module = op->template getParentOfType<ModuleOp>();
  func::FuncOp fn;
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToEnd(module.getBody());
    auto symbol = ConverterUtils::generateUniqueFuncName(module, name);
    fn = rewriter.create<func::FuncOp>(
        loc, symbol.str(),
        rewriter.getFunctionType(ValueRange(args).getTypes(),
                                 op->getResultTypes()));
    fn.setPrivate();
  }
  auto call = rewriter.create<func::CallOp>(loc, fn, args);
  if constexpr (std::is_same_v<Op, LoadOp>) {
    auto attr = rewriter.getBoolAttr(isVolatile);
    fn->setAttr("isVolatile", attr);
    call->setAttr("isVolatile", attr);
  }
  rewriter.replaceOp(op, call.getResults());
  return success();
}

FailureOr<Value> nativeAddress(LaneAddress addr, Location loc,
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

Value castBoolean(Value value, Type target, Location loc, OpBuilder &builder) {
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

// Only the innermost proven unit-stride run may become a copy. A mixed-radix
// digit ends at its own boundary even when the logical tensor axis is longer.
int64_t contiguousRun(const ptr::PtrInfo &info, RankedTensorType tile) {
  if (!tile || !tile.hasStaticShape() || info.offsets.axes.empty() ||
      !info.hasScalarBase())
    return 1;
  const auto &axis = info.offsets.axes.back();
  if (axis.kind == ptr::AxisKind::Structured &&
      isConstantIntValue(axis.stride, 1))
    return tile.getShape().back();
  if (!axis.subAxes.empty() &&
      isConstantIntValue(axis.subAxes.back().stride, 1))
    return axis.subAxes.back().shape;
  return 1;
}

// The template threshold uses the entire contiguous suffix, even when the
// row copier emits separate transfers for each innermost row.
bool reachesTemplateThreshold(const ptr::OffsetInfo &offsets, Type element,
                              int64_t innerRun) {
  int64_t elements = innerRun;
  int64_t bytes = (element.getIntOrFloatBitWidth() + 7) / 8;
  int64_t minimum = 128 / bytes + 1;
  if (innerRun == offsets.getShape().back()) {
    for (int i = static_cast<int>(offsets.axes.size()) - 2;
         i >= 0 && elements < minimum; --i) {
      int64_t size = offsets.getShape()[i];
      if (size == 1)
        continue;
      if (size < 1 || !offsets.axes[i].stride ||
          !isConstantIntValue(offsets.axes[i].stride, elements))
        break;
      if (size >= llvm::divideCeil(minimum, elements))
        return true;
      elements *= size;
    }
  }
  return elements >= minimum;
}

OpFoldResult remapBound(OpFoldResult bound,
                        ConversionPatternRewriter &rewriter) {
  if (auto v = dyn_cast<Value>(bound))
    return rewriter.getRemappedValue(v);
  return bound;
}

// A partial DMA may pad its final transfer unit. Preserve per-lane padding
// across such copies by selecting it afterwards. Scalar fills can stay in
// the destination without keeping a second tile live.
Value initializeLoadBuffer(Value buffer, Value other, Location loc,
                           ConversionPatternRewriter &rewriter,
                           bool partialCopy = false) {
  if (Value scalar = ConverterUtils::getScalarValue(other, loc, rewriter)) {
    auto fill = rewriter.create<linalg::FillOp>(loc, ValueRange{scalar},
                                                ValueRange{buffer});
    // The generated named-op builder gives its implicit yield an unknown loc.
    fill->getRegion(0).front().getTerminator()->setLoc(loc);
    return {};
  }
  if (partialCopy)
    return other;
  auto fill = rewriter.create<bufferization::MaterializeInDestinationOp>(
      loc, other, buffer);
  fill.setWritable(true);
  return {};
}

enum class SliceKind { Vector, Matrix, ParallelRows };

// DynamicCV groups vector accesses with their allocation and tensor result.
// NPU IR also treats the marker as a promise that the loop runs on AIV.
Value enterAccessLoop(Operation *op, Value lower, Value upper, Value step,
                      ConversionPatternRewriter &rw,
                      SliceKind kind = SliceKind::Vector) {
  auto loop = rw.create<scf::ForOp>(op->getLoc(), lower, upper, step);
  if (kind == SliceKind::Vector && isa<LoadOp, StoreOp>(op))
    loop->setAttr(hivm::ExtractLoadStoreAttr, rw.getUnitAttr());
  // The sub-block partitioner must split independent row iterations
  // rather than the single-row GM view inside the loop.
  if (kind == SliceKind::ParallelRows)
    loop->setAttr("hivm.parallel_loop", rw.getUnitAttr());
  rw.setInsertionPointToStart(loop.getBody());
  return loop.getInductionVar();
}

// The two loads cover each interleaved row exactly. A dynamic outer
// stride may alias rows, so form a contiguous view of just one row.
LogicalResult emitAdjacentLoads(LoadOp first, LoadOp second,
                                const AccessFacts &facts, const Access &access,
                                ConversionPatternRewriter &rw) {
  Location loc = first.getLoc();
  auto tile = access.tile;
  SmallVector<int64_t> shape(tile.getShape());
  shape.back() *= 2;
  auto bufferType = MemRefType::get(shape, tile.getElementType());
  Value buffer = rw.create<memref::AllocOp>(loc, bufferType);
  {
    OpBuilder::InsertionGuard guard(rw);
    Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
    SmallVector<Value> indices(tile.getRank(), zero);
    Value dest = buffer;
    auto width = rw.getIndexAttr(shape.back());
    if (tile.getRank() == 2) {
      Value one = rw.create<arith::ConstantIndexOp>(loc, 1);
      Value end = rw.create<arith::ConstantIndexOp>(loc, shape.front());
      indices.front() = enterAccessLoop(first, zero, end, one, rw);
      auto unit = rw.getIndexAttr(1);
      SmallVector<OpFoldResult> offsets{indices.front(), rw.getIndexAttr(0)};
      SmallVector<OpFoldResult> sizes{unit, width}, strides{unit, unit};
      auto view =
          cast<MemRefType>(memref::SubViewOp::inferRankReducedResultType(
              {shape.back()}, bufferType, offsets, sizes, strides));
      dest = rw.create<memref::SubViewOp>(loc, view, buffer, offsets, sizes,
                                          strides);
    }
    auto addr = getLaneAddress(access.info, facts, indices, loc, rw);
    if (failed(addr))
      return failure();
    Value gm = accessView(*addr, {width}, {1}, loc, rw);
    rw.create<memref::CopyOp>(loc, gm, dest);
  }
  Value both = rw.create<bufferization::ToTensorOp>(loc, tile.clone(shape),
                                                    buffer, true, true);
  SmallVector<OpFoldResult> starts(tile.getRank(), rw.getIndexAttr(0));
  SmallVector<OpFoldResult> steps(tile.getRank(), rw.getIndexAttr(1));
  steps.back() = rw.getIndexAttr(2);
  auto sizes = getAsIndexOpFoldResult(rw.getContext(), tile.getShape());
  rw.replaceOpWithNewOp<tensor::ExtractSliceOp>(first, tile, both, starts,
                                                sizes, steps);
  starts.back() = rw.getIndexAttr(1);
  rw.replaceOpWithNewOp<tensor::ExtractSliceOp>(second, tile, both, starts,
                                                sizes, steps);
  return success();
}

// A mask may narrow overlapping logical rows into disjoint intervals.
// The row stride must cover the selected width. Outer axes can still
// have arbitrary addresses, since each rectangle has its own origin.
std::optional<int64_t> getRowPitch(const Access &access, unsigned axis,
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

// Unit-stride rows can be transferred independently. A single memref for
// the whole rectangle additionally requires a pitch at least as wide as
// a row, even when reading repeated addresses is legal.
bool hasDynamicRowPitch(const Access &access) {
  auto tile = access.tile;
  if (!tile || tile.getRank() != 2 || !tile.hasStaticShape() ||
      tile.getDimSize(0) <= 1 || tile.getDimSize(1) <= 1 || access.residual ||
      access.info.block || !access.isStructured())
    return false;
  const auto &axes = access.info.offsets.axes;
  return isConstantIntValue(axes[1].stride, 1) &&
         !getConstantIntValue(axes[0].stride);
}

bool needsPitchedStore(const Access &access) {
  auto tile = access.tile;
  if (!hasDynamicRowPitch(access) || !tile.getElementType().isIntOrFloat() ||
      tile.getElementType().isInteger(1))
    return false;
  constexpr uint64_t ubBlockBits = 32 * 8;
  uint64_t width = tile.getDimSize(1);
  return width * tile.getElementTypeBitWidth() % ubBlockBits != 0;
}

enum class MatrixLoad { Rows, DynamicPitch, DynamicInner, Gather };

std::optional<MatrixLoad> planMatrixLoad(LoadOp op, const Access &access,
                                         bool regBase, int64_t rowRun) {
  auto tile = access.tile;
  if (!tile || tile.getRank() != 2 || !tile.hasStaticShape() ||
      op.getIsVolatile() || !tile.getElementType().isIntOrFloat() ||
      tile.getElementType().isInteger(1))
    return std::nullopt;

  const auto &offsets = access.info.offsets;
  if (!op.getMask() && op.getBoundaryCheck().empty() &&
      hasDynamicRowPitch(access))
    return MatrixLoad::DynamicPitch;
  if (regBase)
    return std::nullopt;
  // A single column is already one complete matrix row per iteration.
  if (rowRun > 1 || tile.getDimSize(1) == 1 || access.residual ||
      !op.getBoundaryCheck().empty())
    return MatrixLoad::Rows;

  // A non-affine outer axis (e.g. modulo) does not invalidate the inner
  // stride. Check for a contiguous row before falling back to exact lanes.
  if (access.info.hasScalarBase() && !access.info.block &&
      offsets.axes.back().kind == ptr::AxisKind::Structured &&
      !getConstantIntValue(offsets.axes.back().stride))
    return MatrixLoad::DynamicInner;
  return MatrixLoad::Gather;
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
                             rewriter, kind);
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
    SmallVector<OpFoldResult> sizes(tile.getRank(), one),
        strides(tile.getRank(), one);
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
    auto rowType =
        cast<MemRefType>(memref::SubViewOp::inferRankReducedResultType(
            shape, bufType, offsets, sizes, strides));
    Value row = rewriter.create<memref::SubViewOp>(loc, rowType, local, offsets,
                                                   sizes, strides);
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

// The VF accepts one GM base plus an exact offset per lane, including
// repeated offsets. The emitter bounds VF scratch storage by chunking tiles.
template <typename Op>
LogicalResult emitAtomicTile(Op op, typename Op::Adaptor adaptor,
                             const ptr::PtrInfo &info,
                             ConversionPatternRewriter &rw) {
  Location loc = op.getLoc();
  Value base = rw.getRemappedValue(info.base);
  Value offsets = remapField(info.offsets.fullOffsets, loc, rw);
  if (!base || !offsets)
    return failure();
  if (offsets.getType().isIndex())
    offsets = rw.create<arith::IndexCastOp>(loc, rw.getI64Type(), offsets);
  auto baseType = dyn_cast<MemRefType>(base.getType());
  if (!baseType || baseType.getRank() != 1)
    return failure();
  if (baseType.getStridesAndOffset().second != 0) {
    auto bytes = materializePointerAddress(base, loc, rw);
    if (failed(bytes))
      return failure();
    base = createScalarPointerCast(
        rw, loc,
        MemRefType::get({ShapedType::kDynamic}, baseType.getElementType()),
        *bytes);
  }
  FailureOr<Value> old = failure();
  if constexpr (std::is_same_v<Op, AtomicRMWOp>)
    old = memory_access::emitAtomicTile(op, base, offsets, adaptor.getVal(),
                                        adaptor.getMask(), rw);
  else
    old = memory_access::emitAtomicTile(op, base, offsets, adaptor.getVal(),
                                        adaptor.getCmp(), rw);
  if (failed(old))
    return failure();
  if (*old)
    rw.replaceOp(op, *old);
  else
    rw.eraseOp(op);
  return success();
}

// On buffer-based targets a short row may start between UB transfer
// units. Keep the two-dimensional store when its rows are disjoint so
// the backend sees the full layout instead of separate unaligned rows.
LogicalResult emitPitchedStore(StoreOp op, StoreOp::Adaptor adaptor,
                               const AccessFacts &facts, const Access &access,
                               ConversionPatternRewriter &rw) {
  Location loc = op.getLoc();
  int64_t width = access.tile.getDimSize(1);
  Value stride = getValueOrCreateConstantIndexOp(
      rw, loc, remapBound(access.info.offsets.axes[0].stride, rw));
  Value limit = rw.create<arith::ConstantIndexOp>(loc, width);
  Value disjoint =
      rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, stride, limit);
  auto choice = rw.create<scf::IfOp>(loc, disjoint, true);
  OpBuilder::InsertionGuard guard(rw);
  rw.setInsertionPointToStart(choice.elseBlock());
  if (failed(emitSlices(op, adaptor, facts, access, 1, width, 1,
                        SliceKind::Vector, rw)))
    return failure();
  rw.setInsertionPointToStart(choice.thenBlock());
  return MemoryOpConverter::emitBlockStore(op, adaptor, facts.pointers,
                                           access.bounds, rw);
}

// A non-unit or unknown column stride cannot use a row transfer on
// buffer-based targets. Assemble the active rectangle in a tensor so that
// layout conversion never sees scalar stores into an NZ allocation.
FailureOr<Value> gatherMatrix(LoadOp op, LoadOp::Adaptor adaptor,
                              const AccessFacts &facts, const Access &access,
                              ConversionPatternRewriter &rw) {
  Location loc = op.getLoc();
  auto tile = access.tile;
  auto index = [&](OpFoldResult v) {
    return getValueOrCreateConstantIndexOp(rw, loc, remapBound(v, rw));
  };
  Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
  Value one = rw.create<arith::ConstantIndexOp>(loc, 1);
  Value tensor = adaptor.getOther();
  if (!tensor)
    tensor =
        rw.create<tensor::EmptyOp>(loc, tile.getShape(), tile.getElementType());

  OpBuilder::InsertionGuard insertion(rw);
  SmallVector<Value> indices;
  SmallVector<scf::ForOp> loops;
  for (auto [i, size] : llvm::enumerate(tile.getShape())) {
    Value start = zero, end;
    if (auto *bounds = access.bounds) {
      start = index(bounds->offsets[i]);
      end = rw.create<arith::AddIOp>(loc, start, index(bounds->dims[i]));
    } else {
      end = rw.create<arith::ConstantIndexOp>(loc, size);
    }
    auto loop = rw.create<scf::ForOp>(loc, start, end, one, ValueRange{tensor});
    loop->setAttr(hivm::ExtractLoadStoreAttr, rw.getUnitAttr());
    loops.push_back(loop);
    rw.setInsertionPointToStart(loop.getBody());
    indices.push_back(loop.getInductionVar());
    tensor = loop.getRegionIterArgs().front();
  }
  auto addr = getLaneAddress(access.info, facts, indices, loc, rw);
  if (failed(addr))
    return failure();
  auto value = emitLane(op, adaptor, *addr, indices, {}, false, rw);
  if (failed(value))
    return failure();
  Value result = rw.create<tensor::InsertOp>(loc, *value, tensor, indices);
  for (auto loop : llvm::reverse(loops)) {
    rw.create<scf::YieldOp>(loc, result);
    rw.setInsertionPointAfter(loop);
    result = loop.getResult(0);
  }
  return result;
}

FailureOr<Value> copyTile(LoadOp op, LoadOp::Adaptor adaptor,
                          const AccessFacts &facts, RankedTensorType tile,
                          ConversionPatternRewriter &rw) {
  auto view = materializeMemoryPointer(op.getPtr(), adaptor.getPtr(),
                                       facts.pointers, rw);
  if (failed(view))
    return failure();
  Location loc = op.getLoc();
  Value buffer = rw.create<memref::AllocOp>(
      loc, MemRefType::get(tile.getShape(), tile.getElementType()));
  rw.create<memref::CopyOp>(loc, *view, buffer);
  return rw.create<bufferization::ToTensorOp>(loc, tile, buffer, true, true)
      .getResult();
}

// On buffer-based targets a direct matrix operand can be transferred on
// Cube. Elementwise consumers and scaled operands read the tile on AIV
// first. Only the latter should split independent rows between sub-blocks.
bool hasVectorConsumers(LoadOp load) {
  return llvm::all_of(load->getUses(), [](OpOperand &use) {
    Operation *user = use.getOwner();
    if (auto dot = dyn_cast<DotScaledOp>(user)) {
      if (use.getOperandNumber() == 0)
        return static_cast<bool>(dot.getAScale());
      if (use.getOperandNumber() == 1)
        return static_cast<bool>(dot.getBScale());
    }
    return user->hasTrait<OpTrait::Elementwise>();
  });
}

FailureOr<Value> emitMatrixLoad(LoadOp op, LoadOp::Adaptor adaptor,
                                const AccessFacts &facts, const Access &access,
                                MatrixLoad plan, int64_t run, bool regBase,
                                ConversionPatternRewriter &rw) {
  auto rows = [&](int64_t width) {
    bool parallel =
        plan == MatrixLoad::DynamicPitch && (regBase || hasVectorConsumers(op));
    auto kind = parallel ? SliceKind::ParallelRows : SliceKind::Matrix;
    return emitSlices(op, adaptor, facts, access, 1, width, 1, kind, rw);
  };
  if (plan == MatrixLoad::Rows)
    return rows(run);
  auto gather = [&] { return gatherMatrix(op, adaptor, facts, access, rw); };
  if (plan == MatrixLoad::Gather)
    return gather();

  Location loc = op.getLoc();
  auto tile = access.tile;
  bool pitched = plan == MatrixLoad::DynamicPitch;
  int64_t width = tile.getDimSize(1);
  const auto &axis = access.info.offsets.axes[pitched ? 0 : 1];
  Value stride =
      getValueOrCreateConstantIndexOp(rw, loc, remapBound(axis.stride, rw));
  Value limit = rw.create<arith::ConstantIndexOp>(loc, pitched ? width : 1);
  auto cmp = pitched ? arith::CmpIPredicate::sge : arith::CmpIPredicate::eq;
  Value legal = rw.create<arith::CmpIOp>(loc, cmp, stride, limit);
  auto choice = rw.create<scf::IfOp>(loc, TypeRange{tile}, legal, true);
  OpBuilder::InsertionGuard guard(rw);
  rw.setInsertionPointToStart(choice.thenBlock());
  auto fast = pitched ? copyTile(op, adaptor, facts, tile, rw) : rows(width);
  if (failed(fast))
    return failure();
  rw.create<scf::YieldOp>(loc, *fast);
  rw.setInsertionPointToStart(choice.elseBlock());
  auto fallback = pitched ? rows(width) : gather();
  if (failed(fallback))
    return failure();
  rw.create<scf::YieldOp>(loc, *fallback);
  return choice.getResult(0);
}

// Only positive strides use a DMA view. A zero stride reads one address
// once, and negative strides use the original lane addresses.
LogicalResult emitDynamicStrideLoad(LoadOp op, LoadOp::Adaptor adaptor,
                                    const AccessFacts &facts,
                                    const Access &access,
                                    ConversionPatternRewriter &rw) {
  auto tile = access.tile;
  const auto &offsets = access.info.offsets;
  Location loc = op.getLoc();
  Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
  Value one = rw.create<arith::ConstantIndexOp>(loc, 1);
  Value size = rw.create<arith::ConstantIndexOp>(loc, tile.getDimSize(0));
  Value stride = remapField(offsets.axes.front().stride, loc, rw);
  if (!stride)
    return failure();
  stride = indexValue(stride, loc, rw);
  Value positive =
      rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, stride, zero);
  auto choice = rw.create<scf::IfOp>(loc, TypeRange{tile}, positive, true);
  {
    OpBuilder::InsertionGuard guard(rw);
    rw.setInsertionPointToStart(choice.thenBlock());
    auto copied = copyTile(op, adaptor, facts, tile, rw);
    if (failed(copied))
      return failure();
    rw.create<scf::YieldOp>(loc, *copied);

    rw.setInsertionPointToStart(choice.elseBlock());
    auto firstAddr = getLaneAddress(access.info, facts, zero, loc, rw);
    if (failed(firstAddr))
      return failure();
    auto first = emitLane(op, adaptor, *firstAddr, zero, {}, false, rw);
    if (failed(first))
      return failure();
    Value initial = rw.create<triton::SplatOp>(loc, tile, *first);
    Value uniform =
        rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, stride, zero);
    Value end = rw.create<arith::SelectOp>(loc, uniform, one, size);
    auto loop = rw.create<scf::ForOp>(loc, one, end, one, ValueRange{initial});
    rw.setInsertionPointToStart(loop.getBody());
    Value iv = loop.getInductionVar();
    auto addr = getLaneAddress(access.info, facts, iv, loc, rw);
    if (failed(addr))
      return failure();
    auto value = emitLane(op, adaptor, *addr, iv, {}, false, rw);
    if (failed(value))
      return failure();
    Value updated = rw.create<tensor::InsertOp>(
        loc, *value, loop.getRegionIterArgs().front(), ValueRange{iv});
    rw.create<scf::YieldOp>(loc, updated);
    rw.setInsertionPointAfter(loop);
    rw.create<scf::YieldOp>(loc, loop.getResults());
  }
  rw.replaceOp(op, choice.getResults());
  return success();
}

template <typename Op>
class LowerAccess final : public OpConversionPattern<Op> {
public:
  LowerAccess(const TypeConverter &converter, MLIRContext *ctx,
              const AccessFacts &facts, bool compileOn91095,
              triton::ascend::CompileMode mode, bool singleAiv)
      : OpConversionPattern<Op>(converter, ctx), facts(facts),
        compileOn91095(compileOn91095),
        templates(compileOn91095 && triton::ascend::isSimtTemplateMode(mode)),
        singleAiv(singleAiv) {}

  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type type;
    if constexpr (std::is_same_v<Op, StoreOp>)
      type = op.getValue().getType();
    else
      type = op.getType();
    auto pointer = facts.pointers.find(op.getPtr());
    if (pointer == facts.pointers.end())
      return op.emitError("missing pointer analysis for memory access");
    auto mask = facts.masks.find(getMask(op));
    const MaskDecomposition unmasked;
    const auto &parts = mask == facts.masks.end() ? unmasked : mask->second;
    Access access{pointer->second, dyn_cast<RankedTensorType>(type),
                  parts.bounds ? &*parts.bounds : nullptr, parts.residual,
                  parts.residualInvariantAxes};
    if constexpr (std::is_same_v<Op, AtomicRMWOp> ||
                  std::is_same_v<Op, AtomicCASOp>)
      return lowerAtomic(op, adaptor, access, rewriter);
    else
      return lowerLoadStore(op, adaptor, access, rewriter);
  }

private:
  LogicalResult lowerAtomic(Op op, typename Op::Adaptor adaptor,
                            const Access &access,
                            ConversionPatternRewriter &rewriter) const {
    const auto &info = access.info;
    auto tile = access.tile;
    bool whole =
        facts.blockAtomicCandidates.contains(op) && access.canUseBlock();
    Location loc = op.getLoc();
    bool blockDma = false;
    bool laneDma = false;
    bool blockXchg = false;
    if constexpr (std::is_same_v<Op, AtomicRMWOp>) {
      bool supportsDma = MemoryOpConverter::hasDmaAtomic(op);
      bool permitsDmaResult =
          op->use_empty() ||
          (!templates && singleAiv && op.getScope() == MemSyncScope::GPU);
      blockDma = supportsDma && permitsDmaResult && whole && tile &&
                 op.getScope() != MemSyncScope::SYSTEM;
      // An unused DMA result needs no cross-subblock old-value transport.
      // Preserve the exact lane addresses and residual mask when a whole
      // block view cannot represent the access.
      laneDma = !singleAiv && op->use_empty() && supportsDma &&
                op.getScope() != MemSyncScope::SYSTEM;
      blockXchg = !templates && singleAiv && op->use_empty() && whole && tile &&
                  op.getScope() == MemSyncScope::GPU &&
                  op.getAtomicRmwOp() == RMWOp::XCHG;
    }
    // The scalar executor and DMA access GM through different paths.
    // Drain the pipes and reconcile the scalar cache at both boundaries.
    bool scalarGM = !templates && op.getScope() == MemSyncScope::CTA &&
                    !blockDma && !laneDma;
    auto semantics = op.getSem();
    if (scalarGM || semantics == MemSemantic::RELEASE ||
        semantics == MemSemantic::ACQUIRE_RELEASE)
      atomicFence(loc, rewriter);
    auto lower = [&]() -> LogicalResult {
      if constexpr (std::is_same_v<Op, AtomicRMWOp>) {
        if (blockDma || blockXchg)
          return MemoryOpConverter::emitBlockAtomicRMW(
              op, adaptor, facts.pointers, access.bounds, rewriter);
        if (laneDma)
          return emitUnstructured(op, adaptor, facts, access, templates,
                                  rewriter);
      } else if (!templates && singleAiv && whole && tile &&
                 op.getScope() == MemSyncScope::GPU) {
        return MemoryOpConverter::emitBlockAtomicCAS(op, adaptor,
                                                     facts.pointers, rewriter);
      }
      // In a mixed program other vector subblocks can see the VF output
      // initializer instead of the old value. CAS retries also need it.
      if (!singleAiv)
        return op.emitError("this atomic requires one AIV executor per "
                            "program to observe the old value");
      if (templates && op.getScope() != MemSyncScope::SYSTEM && tile &&
          tile.hasStaticShape() && info.hasScalarBase() &&
          info.offsets.fullOffsets) {
        Type t = tile.getElementType();
        bool direct = t.isInteger(32) || t.isInteger(64) || t.isF32();
        if constexpr (std::is_same_v<Op, AtomicRMWOp>) {
          auto kind = op.getAtomicRmwOp();
          direct &= kind == RMWOp::ADD || kind == RMWOp::FADD ||
                    kind == RMWOp::XCHG || kind == RMWOp::MIN ||
                    kind == RMWOp::MAX;
        }
        if (direct)
          return emitAtomicTile(op, adaptor, info, rewriter);
      }
      return emitUnstructured(op, adaptor, facts, access, templates, rewriter);
    };
    if (failed(lower()))
      return failure();
    if (scalarGM || semantics == MemSemantic::ACQUIRE ||
        semantics == MemSemantic::ACQUIRE_RELEASE)
      atomicFence(loc, rewriter);
    return success();
  }

  LogicalResult lowerLoadStore(Op op, typename Op::Adaptor adaptor,
                               const Access &access,
                               ConversionPatternRewriter &rewriter) const {
    const auto &info = access.info;
    auto tile = access.tile;
    bool whole = access.canUseBlock();
    bool singleLoad = false;
    if constexpr (std::is_same_v<Op, LoadOp>)
      singleLoad = tile && tile.hasStaticShape() &&
                   tile.getNumElements() == 1 &&
                   !tile.getElementType().isInteger(1) &&
                   !facts.volatileLoads.contains(op);
    bool canIndirect =
        templates && !singleLoad && !op->hasAttr(ImplicitPermuteHandledTAG) &&
        (!info.offsets.hasStructuredForm() || access.residual) &&
        canUseIndirectTemplate(info, tile) && op.getBoundaryCheck().empty();

    if constexpr (std::is_same_v<Op, LoadOp>) {
      if (singleAiv && (!templates || (tile && tile.getRank() == 1)))
        if (auto next = facts.adjacentLoads.lookup(op))
          return emitAdjacentLoads(op, next, facts, access, rewriter);
      if (tile && tile.hasStaticShape() && tile.getNumElements() > 1 &&
          !op.getMask() && !op.getIsVolatile() &&
          op.getBoundaryCheck().empty() && info.hasScalarBase() &&
          info.offsets.isUniform()) {
        Location loc = op.getLoc();
        Value zero = rewriter.create<arith::ConstantIndexOp>(loc, 0);
        SmallVector<Value> origin(tile.getRank(), zero);
        auto addr = getLaneAddress(access.info, facts, origin, loc, rewriter);
        if (failed(addr))
          return failure();
        auto scalar =
            emitLane(op, adaptor, *addr, origin, {}, templates, rewriter);
        if (failed(scalar))
          return failure();
        rewriter.replaceOpWithNewOp<triton::SplatOp>(op, tile, *scalar);
        return success();
      }
      if (access.isStructured() && tile && tile.getRank() == 1 &&
          tile.getDimSize(0) > 1 && !tile.getElementType().isInteger(1) &&
          !op.getMask() && op.getBoundaryCheck().empty() &&
          !facts.volatileLoads.contains(op) && info.offsets.fullOffsets &&
          !getConstantIntValue(info.offsets.axes.front().stride))
        return emitDynamicStrideLoad(op, adaptor, facts, access, rewriter);
      if (whole && !op.getIsVolatile() &&
          !getElementTypeOrSelf(op.getType()).isInteger(1))
        return MemoryOpConverter::emitBlockLoad(
            op, adaptor, facts.pointers, access.bounds,
            facts.pairedLoads.contains(op), rewriter);
    } else {
      if (whole && tile && !tile.getElementType().isInteger(1))
        return MemoryOpConverter::emitBlockStore(op, adaptor, facts.pointers,
                                                 access.bounds, rewriter);
      if (!compileOn91095 && op.getBoundaryCheck().empty() &&
          needsPitchedStore(access))
        return emitPitchedStore(op, adaptor, facts, access, rewriter);
    }
    int64_t run = contiguousRun(info, tile);
    bool rowMask = !access.residual || (!access.invariantAxes.empty() &&
                                        access.invariantAxes.back());
    bool rowCopy = run > 1 && rowMask &&
                   (op.getBoundaryCheck().empty() || info.block) &&
                   !tile.getElementType().isInteger(1);
    auto finish = [&](FailureOr<Value> result) -> LogicalResult {
      if (failed(result))
        return failure();
      if constexpr (std::is_same_v<Op, LoadOp>)
        rewriter.replaceOp(op, *result);
      else
        rewriter.eraseOp(op);
      return success();
    };
    if constexpr (std::is_same_v<Op, LoadOp>) {
      rowCopy &= !op.getIsVolatile();
      if (!singleAiv) {
        int64_t width = rowCopy ? run : 1;
        if (auto matrix = planMatrixLoad(op, access, compileOn91095, width))
          return finish(emitMatrixLoad(op, adaptor, facts, access, *matrix,
                                       width, compileOn91095, rewriter));
      }
    }
    if (rowCopy &&
        (!canIndirect ||
         reachesTemplateThreshold(info.offsets, tile.getElementType(), run)))
      return finish(emitSlices(op, adaptor, facts, access, tile.getRank() - 1,
                               run, 1, SliceKind::Vector, rewriter));
    // A predicate that is invariant along an outer axis can guard a
    // strided slice, even when it varies along the contiguous inner axis.
    // Leave row-invariant masks to the profitability decision above. Only
    // known positive strides can describe a column copy.
    // Buffer-based targets cannot safely lower these column copies; use
    // guarded lanes there and keep this path on RegBase.
    bool canSlice = compileOn91095 && access.residual && !rowMask && tile &&
                    !tile.getElementType().isInteger(1) &&
                    op.getBoundaryCheck().empty() && info.hasScalarBase();
    if constexpr (std::is_same_v<Op, LoadOp>)
      canSlice &= !facts.volatileLoads.contains(op);
    if (canSlice) {
      const auto &axes = info.offsets.axes;
      const auto &invariant = access.invariantAxes;
      for (unsigned axis = 0; axis < invariant.size(); ++axis) {
        if (!invariant[axis] || tile.getDimSize(axis) <= 1 ||
            axes[axis].kind == ptr::AxisKind::Unknown)
          continue;
        auto stride = getConstantIntValue(axes[axis].stride);
        if (stride && *stride > 0)
          return finish(emitSlices(op, adaptor, facts, access, axis,
                                   tile.getDimSize(axis), *stride,
                                   SliceKind::Vector, rewriter));
      }
    }
    if (canIndirect)
      return emitIndirectTemplate(op, adaptor, info,
                                  facts.volatileLoads.contains(op), rewriter);

    return emitUnstructured(op, adaptor, facts, access, templates, rewriter);
  }

  const AccessFacts &facts;
  bool compileOn91095;
  bool templates;
  bool singleAiv;
};

} // namespace

// Compare displacements outside the common pointer expression. This avoids
// reassociating any i32 operations inside the original address.
static bool isNextElement(Value first, Value second) {
  auto b = second.getDefiningOp<AddPtrOp>();
  if (!b)
    return false;
  auto y = ptr::detail::getIntegerConstant(b.getOffset(), 64);
  if (failed(y))
    return false;
  if (b.getPtr() == first)
    return y->isOne();
  auto a = first.getDefiningOp<AddPtrOp>();
  if (!a || a.getPtr() != b.getPtr())
    return false;
  auto x = ptr::detail::getIntegerConstant(a.getOffset(), 64);
  return succeeded(x) && !x->isMaxSignedValue() && *x + 1 == *y;
}

// A wide read covers precisely the union of two adjacent unmasked loads.
// A lone even or odd load can sit on the edge of its allocation.
static void collectPairedLoads(ModuleOp module, AccessFacts &facts) {
  auto eligible = [&](LoadOp load) -> const ptr::PtrInfo * {
    if (load.getMask() || facts.volatileLoads.contains(load) ||
        !load.getBoundaryCheck().empty())
      return nullptr;
    auto it = facts.pointers.find(load.getPtr());
    if (it == facts.pointers.end())
      return nullptr;
    const auto &info = it->second;
    if (!info.hasScalarBase() || info.offsets.axes.empty() ||
        !info.offsets.axes.back().stride ||
        !isConstantIntValue(info.offsets.axes.back().stride, 2))
      return nullptr;
    return &info;
  };
  module.walk([&](LoadOp first) {
    const auto *a = eligible(first);
    if (!a)
      return;
    Operation *next = first->getNextNode();
    while (next && isMemoryEffectFree(next))
      next = next->getNextNode();
    auto second = dyn_cast_if_present<LoadOp>(next);
    if (!second || second.getType() != first.getType() ||
        second.getCache() != first.getCache() ||
        second.getEvict() != first.getEvict())
      return;
    const auto *b = eligible(second);
    if (!b || a->base != b->base)
      return;
    // The block emitter can normalize complementary constant origins
    // directly, including odd-before-even loads and higher-rank tiles.
    if (a->offsets.hasStructuredForm() && b->offsets.hasStructuredForm()) {
      auto x = getConstantIntValue(a->offsets.scalarOffset);
      auto y = getConstantIntValue(b->offsets.scalarOffset);
      if (x && y && (*x ^ *y) == 1) {
        for (auto [lhs, rhs] :
             llvm::zip_equal(a->offsets.axes, b->offsets.axes))
          if (!isEqualConstantIntOrValue(lhs.stride, rhs.stride))
            return;
        facts.pairedLoads.insert(first);
        facts.pairedLoads.insert(second);
        return;
      }
    }
    // A dynamic origin or outer stride need not be reconstructed in
    // order to identify adjacent pointers with a common SSA base.
    auto tile = cast<RankedTensorType>(first.getType());
    if (tile.hasStaticShape() && tile.getRank() <= 2 &&
        tile.getElementType().isIntOrFloat() &&
        !tile.getElementType().isInteger(1) && a->offsets.fullOffsets &&
        a->offsets.axes.back().kind == ptr::AxisKind::Structured &&
        isNextElement(first.getPtr(), second.getPtr()))
      facts.adjacentLoads.try_emplace(first, second);
  });
}

LogicalResult analyzeMemoryAccesses(ModuleOp module, AccessFacts &facts) {
  if (failed(collectMemoryPointerInfos(module, facts.pointers)))
    return failure();
  // Each reconstructed base dominates every access that uses it. Put it at
  // its original definition, including inside the proper SCF region.
  for (const auto &entry : facts.pointers) {
    Value base = entry.second.base;
    if (!base || entry.second.hasScalarBase() ||
        facts.laneBaseAddresses.count(base))
      continue;
    OpBuilder builder(module.getContext());
    builder.setInsertionPointAfterValue(base);
    PointerAddressBuilder addresses(builder);
    if (auto bytes = addresses.get(base); succeeded(bytes))
      facts.laneBaseAddresses.try_emplace(base, *bytes);
  }
  module.walk([&](Operation *op) {
    if (isa<AtomicRMWOp, AtomicCASOp>(op)) {
      auto it = facts.pointers.find(op->getOperand(0));
      if (it != facts.pointers.end() &&
          ptr::detail::hasNonWrappingAccessOffsets(
              it->second.offsets.fullOffsets))
        facts.blockAtomicCandidates.insert(op);
    }
    if (auto load = dyn_cast<LoadOp>(op))
      if (load.getIsVolatile() ||
          ConverterUtils::requiresVolatileIndirectLoad(load.getPtr(), load))
        facts.volatileLoads.insert(op);
    Value mask = getMask(op);
    if (!mask || facts.masks.contains(mask))
      return;
    OpBuilder builder(module.getContext());
    // Shared bounds must dominate all users, including sibling branches.
    builder.setInsertionPointAfterValue(mask);
    facts.masks.try_emplace(mask, decomposeMask(mask, op->getLoc(), builder));
  });
  collectPairedLoads(module, facts);
  return success();
}

void populateAccessPatterns(RewritePatternSet &patterns,
                            const TypeConverter &converter,
                            const AccessFacts &facts, bool compileOn91095,
                            triton::ascend::CompileMode mode, bool singleAiv) {
  patterns.add<LowerAccess<LoadOp>, LowerAccess<StoreOp>,
               LowerAccess<AtomicRMWOp>, LowerAccess<AtomicCASOp>>(
      converter, patterns.getContext(), facts, compileOn91095, mode, singleAiv);
}
} // namespace mlir::triton::memory_access
