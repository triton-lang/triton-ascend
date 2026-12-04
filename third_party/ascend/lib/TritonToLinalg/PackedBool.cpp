//===- PackedBool.cpp - Lower packed bool loads through memref views
//-------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// Licensed under the MIT license.
//
//===----------------------------------------------------------------------===//

#include "TritonToLinalg/PackedBool.h"
#include "TritonMemoryAccess/LoadStoreMaskAnalysis.h"
#include "TritonMemoryAccess/PtrAnalysis.h"
#include "TritonMemoryAccess/Utils.h"
#include "Utils/Utils.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>

using namespace mlir;
using namespace mlir::triton;

namespace {

// min/max and select preserve a common power-of-two divisibility fact. In
// particular clamp(K_PADDED - tile_start, 0, BN) stays byte aligned. Keep the
// proof bounded; failure means that the tail byte really needs protection.
bool isByteMultiple(OpFoldResult field, unsigned depth = 12) {
  if (mlir::triton::ptr::detail::isKnownMultiple(field, 8, depth))
    return true;
  auto value = dyn_cast<Value>(field);
  if (value && depth)
    if (auto argument = dyn_cast<BlockArgument>(value))
      // Signature conversion may temporarily detach the argument's old
      // block. It carries no enclosing-loop divisibility fact in that state.
      if (auto loop =
              dyn_cast_or_null<scf::ForOp>(argument.getOwner()->getParentOp()))
        if (argument == loop.getInductionVar())
          return isByteMultiple(loop.getLowerBound(), depth - 1) &&
                 isByteMultiple(loop.getStep(), depth - 1);
  Operation *op = value ? value.getDefiningOp() : nullptr;
  if (!op || !depth)
    return false;
  if (isa<arith::MinSIOp, arith::MaxSIOp, arith::MinUIOp, arith::MaxUIOp>(op))
    return isByteMultiple(op->getOperand(0), depth - 1) &&
           isByteMultiple(op->getOperand(1), depth - 1);
  if (auto select = dyn_cast<arith::SelectOp>(op))
    return isByteMultiple(select.getTrueValue(), depth - 1) &&
           isByteMultiple(select.getFalseValue(), depth - 1);
  if (auto branch = dyn_cast<scf::IfOp>(op)) {
    if (!branch.elseBlock())
      return false;
    unsigned result = cast<OpResult>(value).getResultNumber();
    return isByteMultiple(branch.thenYield().getOperand(result), depth - 1) &&
           isByteMultiple(branch.elseYield().getOperand(result), depth - 1);
  }
  if (isa<arith::AddIOp, arith::SubIOp>(op))
    return isByteMultiple(op->getOperand(0), depth - 1) &&
           isByteMultiple(op->getOperand(1), depth - 1);
  if (isa<arith::MulIOp, arith::AndIOp>(op))
    return isByteMultiple(op->getOperand(0), depth - 1) ||
           isByteMultiple(op->getOperand(1), depth - 1);
  if (auto shift = dyn_cast<arith::ShLIOp>(op)) {
    auto amount = getConstantIntValue(shift.getRhs());
    auto width = mlir::triton::ptr::detail::getIntegerWidth(shift.getType());
    return amount && succeeded(width) && *amount >= 3 &&
           uint64_t(*amount) < *width;
  }
  if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp, arith::IndexCastOp,
          arith::IndexCastUIOp>(op)) {
    auto width = mlir::triton::ptr::detail::getIntegerWidth(value.getType());
    return succeeded(width) && *width >= 3 &&
           isByteMultiple(op->getOperand(0), depth - 1);
  }
  return false;
}

Value indexValue(OpFoldResult field, Location loc,
                 ConversionPatternRewriter &rewriter) {
  if (auto attr = dyn_cast<Attribute>(field))
    return rewriter.create<arith::ConstantIndexOp>(
        loc, cast<IntegerAttr>(attr).getInt());
  Value value = cast<Value>(field);
  if (Value mapped = rewriter.getRemappedValue(value))
    value = mapped;
  if (!value.getType().isIndex())
    value = rewriter.createOrFold<arith::IndexCastOp>(
        loc, rewriter.getIndexType(), value);
  return value;
}

Value constant(int64_t value, Location loc, OpBuilder &builder) {
  return builder.create<arith::ConstantIndexOp>(loc, value);
}

Value clampSize(Value size, int64_t extent, Location loc, OpBuilder &builder) {
  Value zero = constant(0, loc, builder);
  Value maximum = constant(extent, loc, builder);
  size = builder.createOrFold<arith::MaxSIOp>(loc, size, zero);
  return builder.createOrFold<arith::MinSIOp>(loc, size, maximum);
}

Value subview(Value source, ArrayRef<OpFoldResult> sizes, Location loc,
              OpBuilder &builder) {
  SmallVector<OpFoldResult> zeros(sizes.size(), builder.getIndexAttr(0));
  SmallVector<OpFoldResult> ones(sizes.size(), builder.getIndexAttr(1));
  return builder.create<memref::SubViewOp>(loc, source, zeros, sizes, ones);
}

Value createPackedByteView(Value storage, ArrayRef<int64_t> shape,
                           Value byteOffset, Location loc, OpBuilder &builder) {
  auto type =
      MemRefType::get(shape, builder.getI8Type(), AffineMap{},
                      cast<MemRefType>(storage.getType()).getMemorySpace());
  return builder.create<memref::ViewOp>(loc, type, storage, byteOffset,
                                        ValueRange{});
}

Value createLowBitMask(Value bitCount, Location loc, OpBuilder &builder) {
  // Shift in i32 so a full byte (bitCount == 8) yields 0xff after truncation.
  Value shift =
      builder.create<arith::IndexCastOp>(loc, builder.getI32Type(), bitCount);
  Value one = builder.create<arith::ConstantIntOp>(loc, 1, 32);
  Value mask = builder.create<arith::ShLIOp>(loc, one, shift);
  mask = builder.create<arith::SubIOp>(loc, mask, one);
  return builder.create<arith::TruncIOp>(loc, builder.getI8Type(), mask);
}

// Only the final, partially valid byte is modified. This belongs to packed
// payload preparation, not a broadcast i1 expression in the score consumer.
void clearTailBits(Value payload, Value storage, ArrayRef<Value> activeSizes,
                   Value validBits, Location loc,
                   ConversionPatternRewriter &rewriter) {
  Value eight = constant(8, loc, rewriter);
  Value remainder =
      rewriter.createOrFold<arith::RemUIOp>(loc, validBits, eight);
  Value zero = constant(0, loc, rewriter);
  Value condition = rewriter.createOrFold<arith::CmpIOp>(
      loc, arith::CmpIPredicate::ne, remainder, zero);
  for (Value size : activeSizes) {
    Value nonempty = rewriter.createOrFold<arith::CmpIOp>(
        loc, arith::CmpIPredicate::sgt, size, zero);
    condition = rewriter.createOrFold<arith::AndIOp>(loc, condition, nonempty);
  }
  auto ifOp = rewriter.create<scf::IfOp>(loc, condition, false);
  ifOp->setAttr("packed_bool_tail_clear", rewriter.getUnitAttr());
  ifOp->setAttr("hivm.unlikely_condition", rewriter.getUnitAttr());
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
  Value last = rewriter.create<arith::DivUIOp>(loc, validBits, eight);
  Value step = constant(1, loc, rewriter);
  auto metadata =
      rewriter.create<memref::ExtractStridedMetadataOp>(loc, payload);
  Value byteOffset =
      rewriter.createOrFold<arith::AddIOp>(loc, metadata.getOffset(), last);
  // Keep each update contiguous. A strided column vector can otherwise be
  // gathered correctly but lowered to a contiguous vector store, corrupting
  // neighboring bytes instead of clearing the remaining rows' tail bits.
  for (unsigned axis = 0; axis + 1 < activeSizes.size(); ++axis) {
    auto loop = rewriter.create<scf::ForOp>(loc, zero, activeSizes[axis], step);
    rewriter.setInsertionPointToStart(loop.getBody());
    Value displacement = rewriter.create<arith::MulIOp>(
        loc, loop.getInductionVar(), metadata.getStrides()[axis]);
    byteOffset = rewriter.create<arith::AddIOp>(loc, byteOffset, displacement);
  }
  // The byte shift carries the address; the singleton view itself has an
  // identity layout, also suitable for named-op scalar broadcast allocation.
  Value tail = createPackedByteView(storage, {1}, byteOffset, loc, rewriter);
  Value mask = createLowBitMask(remainder, loc, rewriter);
  // Spell out the supported binary operation: a generic region capturing a
  // scalar mask is not recognized by the Linalg-to-HFusion named-op matcher.
  rewriter.create<hfusion::ElemwiseBinaryOp>(
      loc, ValueRange{tail, mask}, ValueRange{tail},
      ArrayRef<NamedAttribute>{rewriter.getNamedAttr(
          "fun", hfusion::BinaryFnAttr::get(rewriter.getContext(),
                                            hfusion::BinaryFn::vand))});
}

// The lock uses the existing shared kernel workspace ABI. Preserve both
// boundary bytes, including disjoint bit windows updated by other programs.
void emitPackedBoolStoreRMW(Value source, Value destination, Value payload,
                            Value storage, ArrayRef<int64_t> physicalByteShape,
                            ArrayRef<OpFoldResult> copyOffsets,
                            ArrayRef<OpFoldResult> copySizes,
                            ArrayRef<Value> activeOffsets,
                            ArrayRef<Value> activeSizes, Location loc,
                            ConversionPatternRewriter &rewriter) {
  auto lockType = MemRefType::get({1}, rewriter.getI64Type());
  Value lock =
      rewriter.create<hivm::CreateSyncBlockLockOp>(loc, lockType, Value());
  auto ordering = hivm::SyncBlockLockOrderingAttr::get(
      rewriter.getContext(), hivm::SyncBlockLockOrdering::Unordered);
  rewriter.create<hivm::SyncBlockLockOp>(loc, lock, ordering);

  auto oldStorage = rewriter.create<memref::AllocOp>(
      loc, cast<MemRefType>(storage.getType()));
  oldStorage.setAlignmentAttr(rewriter.getI64IntegerAttr(32));
  Value zero = constant(0, loc, rewriter);
  Value oldRows =
      createPackedByteView(oldStorage, physicalByteShape, zero, loc, rewriter);
  SmallVector<OpFoldResult> ones(copySizes.size(), rewriter.getIndexAttr(1));
  Value oldActive = rewriter.create<memref::SubViewOp>(
      loc, oldRows, copyOffsets, copySizes, ones);
  rewriter.create<memref::CopyOp>(loc, destination, oldActive);

  Value eight = constant(8, loc, rewriter);
  Value oneIndex = constant(1, loc, rewriter);
  Value begin = activeOffsets.back();
  Value end =
      rewriter.createOrFold<arith::AddIOp>(loc, begin, activeSizes.back());
  Value first = rewriter.createOrFold<arith::DivUIOp>(loc, begin, eight);
  Value lastBit = rewriter.createOrFold<arith::SubIOp>(loc, end, oneIndex);
  Value last = rewriter.createOrFold<arith::DivUIOp>(loc, lastBit, eight);
  Value firstShift = rewriter.createOrFold<arith::RemUIOp>(loc, begin, eight);
  Value endShift = rewriter.createOrFold<arith::RemUIOp>(loc, end, eight);
  Value endsAtByte = rewriter.createOrFold<arith::CmpIOp>(
      loc, arith::CmpIPredicate::eq, endShift, zero);
  endShift =
      rewriter.createOrFold<arith::SelectOp>(loc, endsAtByte, eight, endShift);
  Value all = rewriter.create<arith::ConstantIntOp>(loc, -1, 8);
  Value firstLow = createLowBitMask(firstShift, loc, rewriter);
  Value firstMask = rewriter.create<arith::XOrIOp>(loc, firstLow, all);
  Value lastMask = createLowBitMask(endShift, loc, rewriter);
  Value sameByte = rewriter.createOrFold<arith::CmpIOp>(
      loc, arith::CmpIPredicate::eq, first, last);
  Value both = rewriter.create<arith::AndIOp>(loc, firstMask, lastMask);
  firstMask = rewriter.create<arith::SelectOp>(loc, sameByte, both, firstMask);
  auto metadata =
      rewriter.create<memref::ExtractStridedMetadataOp>(loc, payload);

  auto mergeBoundary = [&](Value byte, Value mask, Value enabled) {
    Value partial = rewriter.createOrFold<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ne, mask, all);
    if (enabled)
      partial = rewriter.createOrFold<arith::AndIOp>(loc, partial, enabled);
    auto ifOp = rewriter.create<scf::IfOp>(loc, partial, false);
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
    Value inverse = rewriter.create<arith::XOrIOp>(loc, mask, all);
    Value byteOffset =
        rewriter.createOrFold<arith::AddIOp>(loc, metadata.getOffset(), byte);
    for (unsigned axis = 0; axis + 1 < activeSizes.size(); ++axis) {
      Value upper = rewriter.createOrFold<arith::AddIOp>(
          loc, activeOffsets[axis], activeSizes[axis]);
      auto loop = rewriter.create<scf::ForOp>(loc, activeOffsets[axis], upper,
                                              oneIndex);
      rewriter.setInsertionPointToStart(loop.getBody());
      Value displacement = rewriter.create<arith::MulIOp>(
          loc, loop.getInductionVar(), metadata.getStrides()[axis]);
      byteOffset =
          rewriter.create<arith::AddIOp>(loc, byteOffset, displacement);
    }
    Value newTail =
        createPackedByteView(storage, {1}, byteOffset, loc, rewriter);
    Value oldTail =
        createPackedByteView(oldStorage, {1}, byteOffset, loc, rewriter);
    auto binary = [&](Value lhs, Value rhs, Value out, hfusion::BinaryFn fn) {
      rewriter.create<hfusion::ElemwiseBinaryOp>(
          loc, ValueRange{lhs, rhs}, ValueRange{out},
          ArrayRef<NamedAttribute>{rewriter.getNamedAttr(
              "fun", hfusion::BinaryFnAttr::get(rewriter.getContext(), fn))});
    };
    binary(newTail, mask, newTail, hfusion::BinaryFn::vand);
    binary(oldTail, inverse, oldTail, hfusion::BinaryFn::vand);
    binary(newTail, oldTail, newTail, hfusion::BinaryFn::vor);
  };
  mergeBoundary(first, firstMask, {});
  Value different = rewriter.createOrFold<arith::CmpIOp>(
      loc, arith::CmpIPredicate::ne, first, last);
  mergeBoundary(last, lastMask, different);
  rewriter.create<memref::CopyOp>(loc, source, destination);
  rewriter.create<hivm::SyncBlockUnlockOp>(loc, lock, ordering);
}

// Bounds are in logical bit coordinates of the requested tile. Compute an
// intersection before dividing by eight, including signed block origins.
struct PackedBoolBounds {
  SmallVector<Value> offsets;
  SmallVector<Value> sizes;
  bool byteAlignedEnd = false;
};

FailureOr<PackedBoolBounds>
getPackedBoolBounds(Operation *op, Value mask, ArrayRef<int32_t> checks,
                    const mlir::triton::ptr::PtrInfo &info,
                    ArrayRef<int64_t> shape,
                    ConversionPatternRewriter &rewriter) {
  auto loc = op->getLoc();
  SmallVector<OpFoldResult> offsets(shape.size(), rewriter.getIndexAttr(0));
  SmallVector<OpFoldResult> sizes;
  for (int64_t extent : shape)
    sizes.push_back(rewriter.getIndexAttr(extent));
  PackedBoolBounds result;
  if (mask) {
    MaskState state;
    if (failed(state.parse(mask, loc, rewriter)) ||
        state.dims.size() != shape.size())
      return failure();
    offsets = state.offsets;
    sizes = state.dims;
  }
  Value zero = constant(0, loc, rewriter);
  for (auto [axis, extent] : llvm::enumerate(shape)) {
    Value begin = indexValue(offsets[axis], loc, rewriter);
    Value end = rewriter.createOrFold<arith::AddIOp>(
        loc, begin, indexValue(sizes[axis], loc, rewriter));
    if (llvm::is_contained(checks, axis)) {
      if (!info.block)
        return failure();
      Value origin =
          indexValue(info.block->coordinateOffsets[axis], loc, rewriter);
      Value parent = indexValue(info.block->parentShape[axis], loc, rewriter);
      Value lower = rewriter.createOrFold<arith::SubIOp>(loc, zero, origin);
      Value upper = rewriter.createOrFold<arith::SubIOp>(loc, parent, origin);
      begin = rewriter.createOrFold<arith::MaxSIOp>(loc, begin, lower);
      end = rewriter.createOrFold<arith::MinSIOp>(loc, end, upper);
    }
    if (axis + 1 == shape.size())
      result.byteAlignedEnd = isByteMultiple(end);
    begin = clampSize(begin, extent, loc, rewriter);
    end = clampSize(end, extent, loc, rewriter);
    Value size = rewriter.createOrFold<arith::SubIOp>(loc, end, begin);
    result.offsets.push_back(begin);
    result.sizes.push_back(clampSize(size, extent, loc, rewriter));
  }
  return result;
}

Value tensorInteger(int64_t value, RankedTensorType type, Location loc,
                    OpBuilder &builder) {
  return builder.create<arith::ConstantOp>(
      loc, type,
      DenseElementsAttr::get(type, ArrayRef<Attribute>{builder.getIntegerAttr(
                                       type.getElementType(), value)}));
}

Value splatIndex(Value value, ArrayRef<int64_t> shape, Location loc,
                 OpBuilder &builder) {
  value = builder.createOrFold<arith::IndexCastOp>(loc, builder.getI64Type(),
                                                   value);
  return builder.create<triton::SplatOp>(
      loc, RankedTensorType::get(shape, builder.getI64Type()), value);
}

Value getPackedBoolMask(const PackedBoolBounds &bounds, ArrayRef<int64_t> shape,
                        Location loc, OpBuilder &builder) {
  auto full = RankedTensorType::get(shape, builder.getI64Type());
  Value valid = tensorInteger(
      1, RankedTensorType::get(shape, builder.getI1Type()), loc, builder);
  for (auto [axis, extent] : llvm::enumerate(shape)) {
    SmallVector<int64_t> rangeShape{extent};
    Value range = builder.create<triton::MakeRangeOp>(
        loc, RankedTensorType::get(rangeShape, builder.getI32Type()), 0,
        extent);
    range = builder.create<arith::ExtSIOp>(
        loc, RankedTensorType::get(rangeShape, builder.getI64Type()), range);
    for (unsigned dim = 0; dim < shape.size(); ++dim) {
      if (dim == axis)
        continue;
      rangeShape.insert(rangeShape.begin() + dim, 1);
      range = builder.create<triton::ExpandDimsOp>(
          loc, RankedTensorType::get(rangeShape, builder.getI64Type()), range,
          dim);
    }
    range = builder.create<triton::BroadcastOp>(loc, full, range);
    Value begin = splatIndex(bounds.offsets[axis], shape, loc, builder);
    Value end = builder.create<arith::AddIOp>(loc, bounds.offsets[axis],
                                              bounds.sizes[axis]);
    end = splatIndex(end, shape, loc, builder);
    Value lower = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge,
                                                range, begin);
    Value upper = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                                range, end);
    valid = builder.create<arith::AndIOp>(loc, valid, lower);
    valid = builder.create<arith::AndIOp>(loc, valid, upper);
  }
  return valid;
}

FailureOr<Value> getPackedByteBase(Operation *op,
                                   const mlir::triton::ptr::PtrInfo &info,
                                   ConversionPatternRewriter &rewriter) {
  Value base = rewriter.getRemappedValue(info.base);
  while (auto castOp = base ? base.getDefiningOp<UnrealizedConversionCastOp>()
                            : nullptr) {
    if (castOp.getInputs().size() != 1)
      break;
    base = castOp.getInputs()[0];
  }
  auto type = base ? dyn_cast<MemRefType>(base.getType()) : MemRefType{};
  if (!type || !type.getElementType().isInteger(8))
    return failure();
  auto address = materializePointerAddress(base, op->getLoc(), rewriter);
  if (failed(address))
    return failure();
  return createScalarPointerCast(
             rewriter, op->getLoc(),
             MemRefType::get({ShapedType::kDynamic}, rewriter.getI8Type(),
                             AffineMap{}, type.getMemorySpace()),
             *address)
      .getResult();
}

// This is an ordinary logical bool value, not a packed pointer. Function
// signature conversion may represent it by one byte per bool; restore the
// logical tensor explicitly without broadening the general materializer.
Value getLogicalBoolTensor(Value value, RankedTensorType expected,
                           ConversionPatternRewriter &rewriter) {
  if (Value mapped = rewriter.getRemappedValue(value))
    value = mapped;
  while (auto cast = value.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (cast.getInputs().size() != 1)
      break;
    value = cast.getInputs().front();
  }
  auto loc = value.getLoc();
  if (auto memory = dyn_cast<MemRefType>(value.getType())) {
    auto tensor =
        RankedTensorType::get(memory.getShape(), memory.getElementType());
    value = rewriter.create<bufferization::ToTensorOp>(loc, tensor, value,
                                                       false, false);
  }
  if (value.getType() == expected)
    return value;
  auto tensor = dyn_cast<RankedTensorType>(value.getType());
  if (!tensor || tensor.getShape() != expected.getShape() ||
      !tensor.getElementType().isInteger(8))
    return {};
  return rewriter.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::ne, value,
      tensorInteger(0, tensor, loc, rewriter));
}

Value getPackedByteView(Operation *op, Value base, Value offset,
                        ConversionPatternRewriter &rewriter) {
  auto loc = op->getLoc();
  auto baseType = cast<MemRefType>(base.getType());
  auto byteViewType = MemRefType::get(
      {1}, rewriter.getI8Type(),
      StridedLayoutAttr::get(rewriter.getContext(), ShapedType::kDynamic,
                             ArrayRef<int64_t>{1}),
      baseType.getMemorySpace());
  return rewriter.create<memref::ReinterpretCastOp>(
      loc, byteViewType, base, getAsOpFoldResult(offset),
      ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)},
      ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1)});
}

// Scalar bit loops and locked RMW stores consume complete private tensors and
// must neither be partitioned independently nor enter asynchronous
// preload/ring scheduling.
void markPackedBoolDisableSubblock(Operation *op,
                                   ConversionPatternRewriter &rewriter) {
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp())
    if (isa<triton::FuncOp, func::FuncOp>(parent)) {
      parent->setAttr("hivm.packed_bool_disable_subblock",
                      rewriter.getUnitAttr());
      break;
    }
}

LogicalResult lowerScalarPackedBoolLoad(triton::LoadOp op,
                                        const mlir::triton::ptr::PtrInfo &info,
                                        const PackedBoolBounds *bounds,
                                        ConversionPatternRewriter &rewriter) {
  auto loc = op.getLoc();
  auto type = cast<RankedTensorType>(op.getType());
  auto base = getPackedByteBase(op, info, rewriter);
  if (failed(base))
    return rewriter.notifyMatchFailure(op, "packed byte base is not converted");
  auto byteType = type.clone(rewriter.getI8Type());
  auto space = rewriter.getAttr<hivm::AddressSpaceAttr>(hivm::AddressSpace::UB);
  auto bufferType = MemRefType::get(type.getShape(), rewriter.getI8Type(),
                                    AffineMap{}, space);
  auto allocate = [&]() -> Value {
    auto buffer = rewriter.create<memref::AllocOp>(loc, bufferType);
    buffer.setAlignmentAttr(rewriter.getI64IntegerAttr(32));
    return buffer;
  };
  auto materializeBool = [&](Value value) -> Value {
    value = getLogicalBoolTensor(value, type, rewriter);
    if (!value)
      return {};
    Value bytes = rewriter.create<arith::ExtUIOp>(loc, byteType, value);
    Value buffer = allocate();
    auto materialize =
        rewriter.create<bufferization::MaterializeInDestinationOp>(loc, bytes,
                                                                   buffer);
    materialize.setWritable(true);
    return buffer;
  };
  Value mask;
  if (op.getMask()) {
    mask = materializeBool(op.getMask());
    if (!mask)
      return rewriter.notifyMatchFailure(op, "cannot restore packed load mask");
  } else if (bounds && !op.getBoundaryCheck().empty()) {
    mask = materializeBool(
        getPackedBoolMask(*bounds, type.getShape(), loc, rewriter));
  }
  Value other;
  if (op.getOther()) {
    other = materializeBool(op.getOther());
    if (!other)
      return rewriter.notifyMatchFailure(op,
                                         "cannot restore packed load other");
  }
  Value output = allocate();
  Value zero = constant(0, loc, rewriter);
  Value one = constant(1, loc, rewriter);
  Value byteZero = rewriter.create<arith::ConstantIntOp>(loc, 0, 8);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    SmallVector<Value> indices;
    Value bit = indexValue(info.offsets.scalarOffset, loc, rewriter);
    for (unsigned axis = 0; axis < type.getRank(); ++axis) {
      auto loop = rewriter.create<scf::ForOp>(
          loc, zero, constant(type.getDimSize(axis), loc, rewriter), one);
      if (axis == 0)
        loop->setAttr("hivm.packed_bool_disable_subblock",
                      rewriter.getUnitAttr());
      rewriter.setInsertionPointToStart(loop.getBody());
      indices.push_back(loop.getInductionVar());
      Value stride = indexValue(info.offsets.axes[axis].stride, loc, rewriter);
      Value offset =
          rewriter.create<arith::MulIOp>(loc, indices.back(), stride);
      bit = rewriter.create<arith::AddIOp>(loc, bit, offset);
    }
    auto read = [&]() -> Value {
      Value offset = rewriter.create<arith::FloorDivSIOp>(
          loc, bit, constant(8, loc, rewriter));
      Value byteView = getPackedByteView(op, *base, offset, rewriter);
      auto byteLoad =
          rewriter.create<memref::LoadOp>(loc, byteView, ValueRange{zero});
      // Bypass scalar DCache via the existing HIVM uncached device-read path.
      byteLoad->setAttr("disableDCache", rewriter.getI32IntegerAttr(0));
      Value byte = byteLoad.getResult();
      Value wide =
          rewriter.create<arith::ExtUIOp>(loc, rewriter.getI32Type(), byte);
      Value shift =
          rewriter.create<arith::AndIOp>(loc, bit, constant(7, loc, rewriter));
      shift = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(),
                                                  shift);
      wide = rewriter.create<arith::ShRUIOp>(loc, wide, shift);
      Value one32 = rewriter.create<arith::ConstantIntOp>(loc, 1, 32);
      wide = rewriter.create<arith::AndIOp>(loc, wide, one32);
      return rewriter.create<arith::TruncIOp>(loc, rewriter.getI8Type(), wide);
    };
    Value result;
    if (mask) {
      Value enabled = rewriter.create<memref::LoadOp>(loc, mask, indices);
      enabled = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne,
                                               enabled, byteZero);
      auto branch = rewriter.create<scf::IfOp>(
          loc, TypeRange{rewriter.getI8Type()}, enabled, true);
      {
        OpBuilder::InsertionGuard branchGuard(rewriter);
        rewriter.setInsertionPointToStart(&branch.getThenRegion().front());
        rewriter.create<scf::YieldOp>(loc, read());
        rewriter.setInsertionPointToStart(&branch.getElseRegion().front());
        Value fallback =
            other ? rewriter.create<memref::LoadOp>(loc, other, indices)
                        .getResult()
                  : byteZero;
        rewriter.create<scf::YieldOp>(loc, fallback);
      }
      result = branch.getResult(0);
    } else {
      result = read();
    }
    rewriter.create<memref::StoreOp>(loc, result, output, indices);
  }
  markPackedBoolDisableSubblock(op, rewriter);
  Value tensor = rewriter.create<bufferization::ToTensorOp>(loc, byteType,
                                                            output, true, true);
  Value result =
      rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, tensor,
                                     tensorInteger(0, byteType, loc, rewriter));
  rewriter.replaceOp(op, result);
  return success();
}

// Restore inactive bits within a boundary byte after a rectangular DMA. Other
// bytes are initialized by the normal masked-load fill. Prefix-false loads
// retain clearTailBits above so the existing local-row fast path is unchanged.
void fillPackedBoundaryBits(Value payload, Value storage,
                            const PackedBoolBounds &bounds, bool padding,
                            Location loc, ConversionPatternRewriter &rewriter) {
  Value zero = constant(0, loc, rewriter);
  Value one = constant(1, loc, rewriter);
  Value eight = constant(8, loc, rewriter);
  Value begin = bounds.offsets.back();
  Value end =
      rewriter.createOrFold<arith::AddIOp>(loc, begin, bounds.sizes.back());
  Value first = rewriter.createOrFold<arith::DivUIOp>(loc, begin, eight);
  Value lastBit = rewriter.createOrFold<arith::SubIOp>(loc, end, one);
  Value last = rewriter.createOrFold<arith::DivUIOp>(loc, lastBit, eight);
  Value lowShift = rewriter.createOrFold<arith::RemUIOp>(loc, begin, eight);
  Value highShift = rewriter.createOrFold<arith::RemUIOp>(loc, end, eight);
  Value aligned = rewriter.createOrFold<arith::CmpIOp>(
      loc, arith::CmpIPredicate::eq, highShift, zero);
  highShift =
      rewriter.createOrFold<arith::SelectOp>(loc, aligned, eight, highShift);
  Value all = rewriter.create<arith::ConstantIntOp>(loc, -1, 8);
  Value firstLow = createLowBitMask(lowShift, loc, rewriter);
  Value firstMask = rewriter.create<arith::XOrIOp>(loc, firstLow, all);
  Value lastMask = createLowBitMask(highShift, loc, rewriter);
  Value same = rewriter.createOrFold<arith::CmpIOp>(
      loc, arith::CmpIPredicate::eq, first, last);
  Value combined = rewriter.create<arith::AndIOp>(loc, firstMask, lastMask);
  firstMask = rewriter.create<arith::SelectOp>(loc, same, combined, firstMask);
  auto emit = [&](Value byte, Value mask, Value enabled) {
    Value condition = rewriter.createOrFold<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ne, mask, all);
    if (enabled)
      condition = rewriter.createOrFold<arith::AndIOp>(loc, condition, enabled);
    for (Value size : bounds.sizes) {
      Value positive = rewriter.createOrFold<arith::CmpIOp>(
          loc, arith::CmpIPredicate::sgt, size, zero);
      condition =
          rewriter.createOrFold<arith::AndIOp>(loc, condition, positive);
    }
    auto branch = rewriter.create<scf::IfOp>(loc, condition, false);
    branch->setAttr("hivm.unlikely_condition", rewriter.getUnitAttr());
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&branch.getThenRegion().front());
    auto metadata =
        rewriter.create<memref::ExtractStridedMetadataOp>(loc, payload);
    Value offset =
        rewriter.create<arith::AddIOp>(loc, metadata.getOffset(), byte);
    for (unsigned axis = 0; axis + 1 < bounds.sizes.size(); ++axis) {
      Value end = rewriter.create<arith::AddIOp>(loc, bounds.offsets[axis],
                                                 bounds.sizes[axis]);
      auto loop =
          rewriter.create<scf::ForOp>(loc, bounds.offsets[axis], end, one);
      rewriter.setInsertionPointToStart(loop.getBody());
      Value delta = rewriter.create<arith::MulIOp>(loc, loop.getInductionVar(),
                                                   metadata.getStrides()[axis]);
      offset = rewriter.create<arith::AddIOp>(loc, offset, delta);
    }
    Value tail = createPackedByteView(storage, {1}, offset, loc, rewriter);
    if (padding)
      mask = rewriter.create<arith::XOrIOp>(loc, mask, all);
    rewriter.create<hfusion::ElemwiseBinaryOp>(
        loc, ValueRange{tail, mask}, ValueRange{tail},
        ArrayRef<NamedAttribute>{rewriter.getNamedAttr(
            "fun",
            hfusion::BinaryFnAttr::get(rewriter.getContext(),
                                       padding ? hfusion::BinaryFn::vor
                                               : hfusion::BinaryFn::vand))});
  };
  emit(first, firstMask, {});
  Value different = rewriter.createOrFold<arith::CmpIOp>(
      loc, arith::CmpIPredicate::ne, first, last);
  emit(last, lastMask, different);
}

// Fill the complement of the loaded byte rectangle after DMA. In particular,
// True padding must not rely on a short DMA preserving prefilled UB bytes in
// its last aligned block. The rectangles are disjoint; no valid byte is
// changed.
void fillPackedExterior(Value payload, ArrayRef<int64_t> payloadShape,
                        ArrayRef<OpFoldResult> activeOffsets,
                        ArrayRef<OpFoldResult> activeSizes, Location loc,
                        ConversionPatternRewriter &rewriter) {
  Value zero = constant(0, loc, rewriter);
  Value byte = rewriter.create<arith::ConstantIntOp>(loc, -1, 8);
  SmallVector<OpFoldResult> offsets(payloadShape.size(),
                                    rewriter.getIndexAttr(0));
  SmallVector<OpFoldResult> sizes;
  for (int64_t extent : payloadShape)
    sizes.push_back(rewriter.getIndexAttr(extent));
  SmallVector<OpFoldResult> ones(payloadShape.size(), rewriter.getIndexAttr(1));
  auto emit = [&]() {
    Value nonempty = rewriter.create<arith::ConstantIntOp>(loc, 1, 1);
    for (OpFoldResult size : sizes) {
      Value positive = rewriter.createOrFold<arith::CmpIOp>(
          loc, arith::CmpIPredicate::sgt, indexValue(size, loc, rewriter),
          zero);
      nonempty = rewriter.createOrFold<arith::AndIOp>(loc, nonempty, positive);
    }
    auto branch = rewriter.create<scf::IfOp>(loc, nonempty, false);
    branch->setAttr("hivm.unlikely_condition", rewriter.getUnitAttr());
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&branch.getThenRegion().front());
    Value outside =
        rewriter.create<memref::SubViewOp>(loc, payload, offsets, sizes, ones);
    rewriter.create<linalg::FillOp>(loc, ValueRange{byte}, ValueRange{outside});
  };
  for (unsigned axis = 0; axis < payloadShape.size(); ++axis) {
    Value begin = indexValue(activeOffsets[axis], loc, rewriter);
    Value size = indexValue(activeSizes[axis], loc, rewriter);
    Value end = rewriter.createOrFold<arith::AddIOp>(loc, begin, size);
    sizes[axis] = getAsOpFoldResult(begin);
    emit();
    offsets[axis] = getAsOpFoldResult(end);
    sizes[axis] = getAsOpFoldResult(rewriter.createOrFold<arith::SubIOp>(
        loc, constant(payloadShape[axis], loc, rewriter), end));
    emit();
    offsets[axis] = activeOffsets[axis];
    sizes[axis] = activeSizes[axis];
  }
}

LogicalResult
lowerRectangularPackedBoolLoad(triton::LoadOp op,
                               const mlir::triton::ptr::PtrInfo &info,
                               const PackedBoolBounds &bounds, bool padding,
                               ConversionPatternRewriter &rewriter) {
  auto loc = op.getLoc();
  auto type = cast<RankedTensorType>(op.getType());
  auto base = getPackedByteBase(op, info, rewriter);
  if (failed(base))
    return rewriter.notifyMatchFailure(op, "packed byte base is not converted");
  auto baseType = cast<MemRefType>((*base).getType());
  Value eight = constant(8, loc, rewriter);
  Value begin = bounds.offsets.back();
  Value end = rewriter.create<arith::AddIOp>(loc, begin, bounds.sizes.back());
  Value first = rewriter.createOrFold<arith::DivUIOp>(loc, begin, eight);
  Value last = rewriter.createOrFold<arith::CeilDivUIOp>(loc, end, eight);
  Value bytes = rewriter.createOrFold<arith::SubIOp>(loc, last, first);
  Value bitOffset = indexValue(info.offsets.scalarOffset, loc, rewriter);
  Value byteOffset =
      rewriter.createOrFold<arith::FloorDivSIOp>(loc, bitOffset, eight);
  SmallVector<int64_t> payloadShape(type.getShape());
  payloadShape.back() /= 8;
  SmallVector<OpFoldResult> sourceSizes, sourceStrides;
  SmallVector<int64_t> sourceShape, strides;
  SmallVector<OpFoldResult> offsets(bounds.offsets.begin(),
                                    bounds.offsets.end());
  offsets.back() = first;
  for (unsigned axis = 0; axis < type.getRank(); ++axis) {
    Value stride =
        axis + 1 == type.getRank()
            ? constant(1, loc, rewriter)
            : indexValue(mlir::triton::ptr::detail::divideIndex(
                             info.offsets.axes[axis].stride, 8, rewriter, loc),
                         loc, rewriter);
    Value offset = indexValue(offsets[axis], loc, rewriter);
    Value delta = rewriter.create<arith::MulIOp>(loc, offset, stride);
    byteOffset = rewriter.create<arith::AddIOp>(loc, byteOffset, delta);
    Value size = axis + 1 == type.getRank() ? bytes : bounds.sizes[axis];
    sourceSizes.push_back(getAsOpFoldResult(size));
    sourceStrides.push_back(getAsOpFoldResult(stride));
    sourceShape.push_back(
        getConstantIntValue(size).value_or(ShapedType::kDynamic));
    strides.push_back(
        getConstantIntValue(stride).value_or(ShapedType::kDynamic));
  }
  auto packed = createPackedBoolBuffer(rewriter, loc, type);
  if (failed(packed))
    return failure();
  auto storage = packed->storage;
  SmallVector<int64_t> physicalShape(
      cast<MemRefType>(packed->physical.getType()).getShape());
  physicalShape.back() /= 8;
  Value zero = constant(0, loc, rewriter);
  Value rows =
      createPackedByteView(storage, physicalShape, zero, loc, rewriter);
  SmallVector<OpFoldResult> logicalByteSizes;
  for (int64_t extent : payloadShape)
    logicalByteSizes.push_back(rewriter.getIndexAttr(extent));
  Value payload = subview(rows, logicalByteSizes, loc, rewriter);
  Value needsPadding = rewriter.create<arith::ConstantIntOp>(loc, 0, 1);
  Value nonempty = rewriter.create<arith::ConstantIntOp>(loc, 1, 1);
  for (unsigned axis = 0; axis < type.getRank(); ++axis) {
    Value shortAxis = rewriter.createOrFold<arith::CmpIOp>(
        loc, arith::CmpIPredicate::slt, bounds.sizes[axis],
        constant(type.getDimSize(axis), loc, rewriter));
    needsPadding =
        rewriter.createOrFold<arith::OrIOp>(loc, needsPadding, shortAxis);
    Value positive = rewriter.createOrFold<arith::CmpIOp>(
        loc, arith::CmpIPredicate::sgt, bounds.sizes[axis], zero);
    nonempty = rewriter.createOrFold<arith::AndIOp>(loc, nonempty, positive);
  }
  if (!padding) {
    auto fill = rewriter.create<scf::IfOp>(loc, needsPadding, false);
    fill->setAttr("hivm.unlikely_condition", rewriter.getUnitAttr());
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&fill.getThenRegion().front());
    Value byte = rewriter.create<arith::ConstantIntOp>(loc, 0, 8);
    rewriter.create<linalg::FillOp>(loc, ValueRange{byte}, ValueRange{payload});
  }
  auto copy = rewriter.create<scf::IfOp>(loc, nonempty, false);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&copy.getThenRegion().front());
    auto gmType =
        MemRefType::get(sourceShape, rewriter.getI8Type(),
                        StridedLayoutAttr::get(rewriter.getContext(),
                                               ShapedType::kDynamic, strides),
                        baseType.getMemorySpace());
    Value gm = rewriter.create<memref::ReinterpretCastOp>(
        loc, gmType, *base, byteOffset, sourceSizes, sourceStrides);
    SmallVector<OpFoldResult> ones(type.getRank(), rewriter.getIndexAttr(1));
    Value destination = rewriter.create<memref::SubViewOp>(
        loc, payload, offsets, sourceSizes, ones);
    rewriter.create<memref::CopyOp>(loc, gm, destination);
  }
  if (padding)
    fillPackedExterior(payload, payloadShape, offsets, sourceSizes, loc,
                       rewriter);
  fillPackedBoundaryBits(payload, storage, bounds, padding, loc, rewriter);
  Value logical = packed->logical;
  auto tensor = rewriter.create<bufferization::ToTensorOp>(loc, type, logical,
                                                           true, true);
  tensor->setAttr(kPackedBoolStorageAttr, rewriter.getUnitAttr());
  rewriter.replaceOp(op, tensor.getResult());
  return success();
}

// A non-byte-aligned bit origin cannot be represented by an ordinary byte
// view. Keep the input's i1-to-byte conversion local to UB, and update only
// enabled GM bits with uncached scalar reads and writes under the RMW lock.
LogicalResult lowerScalarPackedBoolStore(triton::StoreOp op, Value value,
                                         const mlir::triton::ptr::PtrInfo &info,
                                         const PackedBoolBounds &bounds,
                                         ConversionPatternRewriter &rewriter) {
  auto loc = op.getLoc();
  auto type = cast<RankedTensorType>(value.getType());
  auto base = getPackedByteBase(op, info, rewriter);
  if (failed(base))
    return rewriter.notifyMatchFailure(op, "packed byte base is not converted");
  value = getLogicalBoolTensor(value, type, rewriter);
  if (!value)
    return rewriter.notifyMatchFailure(
        op, "cannot restore logical packed store value");
  auto byteTensorType = type.clone(rewriter.getI8Type());
  Value bytes = rewriter.create<arith::ExtUIOp>(loc, byteTensorType, value);
  auto space = rewriter.getAttr<hivm::AddressSpaceAttr>(hivm::AddressSpace::UB);
  auto buffer = rewriter.create<memref::AllocOp>(
      loc, MemRefType::get(type.getShape(), rewriter.getI8Type(), AffineMap{},
                           space));
  buffer.setAlignmentAttr(rewriter.getI64IntegerAttr(32));
  auto materialize = rewriter.create<bufferization::MaterializeInDestinationOp>(
      loc, bytes, buffer);
  materialize.setWritable(true);

  Value zero = constant(0, loc, rewriter);
  Value one = constant(1, loc, rewriter);
  Value nonempty = rewriter.create<arith::ConstantIntOp>(loc, 1, 1);
  for (Value size : bounds.sizes) {
    Value positive = rewriter.createOrFold<arith::CmpIOp>(
        loc, arith::CmpIPredicate::sgt, size, zero);
    nonempty = rewriter.createOrFold<arith::AndIOp>(loc, nonempty, positive);
  }
  auto enabled = rewriter.create<scf::IfOp>(loc, nonempty, false);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&enabled.getThenRegion().front());
    auto lockType = MemRefType::get({1}, rewriter.getI64Type());
    Value lock =
        rewriter.create<hivm::CreateSyncBlockLockOp>(loc, lockType, Value());
    lock.getDefiningOp()->setAttr("hivm.packed_bool_disable_subblock",
                                  rewriter.getUnitAttr());
    auto ordering = hivm::SyncBlockLockOrderingAttr::get(
        rewriter.getContext(), hivm::SyncBlockLockOrdering::Unordered);
    rewriter.create<hivm::SyncBlockLockOp>(loc, lock, ordering);
    {
      OpBuilder::InsertionGuard loops(rewriter);
      SmallVector<Value> indices;
      Value bit = indexValue(info.offsets.scalarOffset, loc, rewriter);
      unsigned lastAxis = type.getRank() - 1;
      for (unsigned axis = 0; axis < lastAxis; ++axis) {
        Value end = rewriter.create<arith::AddIOp>(loc, bounds.offsets[axis],
                                                   bounds.sizes[axis]);
        auto loop =
            rewriter.create<scf::ForOp>(loc, bounds.offsets[axis], end, one);
        if (axis == 0)
          loop->setAttr("hivm.packed_bool_disable_subblock",
                        rewriter.getUnitAttr());
        rewriter.setInsertionPointToStart(loop.getBody());
        indices.push_back(loop.getInductionVar());
        Value stride =
            indexValue(info.offsets.axes[axis].stride, loc, rewriter);
        Value offset =
            rewriter.create<arith::MulIOp>(loc, indices.back(), stride);
        bit = rewriter.create<arith::AddIOp>(loc, bit, offset);
      }
      // Merge lanes in an SSA value before writing the GM byte. Otherwise
      // the next lane must reload the preceding lane's device store.
      Value eight = constant(8, loc, rewriter);
      Value firstBit =
          rewriter.create<arith::AddIOp>(loc, bit, bounds.offsets[lastAxis]);
      Value endBit =
          rewriter.create<arith::AddIOp>(loc, firstBit, bounds.sizes[lastAxis]);
      Value firstByte =
          rewriter.create<arith::FloorDivSIOp>(loc, firstBit, eight);
      Value lastBit = rewriter.create<arith::SubIOp>(loc, endBit, one);
      Value lastByte =
          rewriter.create<arith::FloorDivSIOp>(loc, lastBit, eight);
      Value endByte = rewriter.create<arith::AddIOp>(loc, lastByte, one);
      auto byteLoop = rewriter.create<scf::ForOp>(loc, firstByte, endByte, one);
      if (lastAxis == 0)
        byteLoop->setAttr("hivm.packed_bool_disable_subblock",
                          rewriter.getUnitAttr());
      rewriter.setInsertionPointToStart(byteLoop.getBody());
      Value byte = byteLoop.getInductionVar();
      Value byteStart = rewriter.create<arith::MulIOp>(loc, byte, eight);
      Value firstLane = rewriter.create<arith::MaxSIOp>(
          loc, zero, rewriter.create<arith::SubIOp>(loc, firstBit, byteStart));
      Value endLane = rewriter.create<arith::MinSIOp>(
          loc, eight, rewriter.create<arith::SubIOp>(loc, endBit, byteStart));
      Value byteView = getPackedByteView(op, *base, byte, rewriter);
      auto oldLoad =
          rewriter.create<memref::LoadOp>(loc, byteView, ValueRange{zero});
      oldLoad->setAttr("disableDCache", rewriter.getI32IntegerAttr(0));
      Value old = oldLoad.getResult();
      old = rewriter.create<arith::ExtUIOp>(loc, rewriter.getI32Type(), old);
      Value firstColumn = rewriter.create<arith::SubIOp>(loc, byteStart, bit);
      auto merge = rewriter.create<scf::ForOp>(
          loc, firstLane, endLane, one, ValueRange{old},
          [&](OpBuilder &builder, Location bodyLoc, Value lane,
              ValueRange acc) {
            Value col =
                builder.create<arith::AddIOp>(bodyLoc, firstColumn, lane);
            indices.push_back(col);
            Value pred =
                builder.create<memref::LoadOp>(bodyLoc, buffer, indices);
            indices.pop_back();
            Type i32 = builder.getI32Type();
            Value shift =
                builder.create<arith::IndexCastOp>(bodyLoc, i32, lane);
            Value one32 = builder.create<arith::ConstantIntOp>(bodyLoc, 1, 32);
            Value mask = builder.create<arith::ShLIOp>(bodyLoc, one32, shift);
            Value all = builder.create<arith::ConstantIntOp>(bodyLoc, -1, 32);
            Value inverse = builder.create<arith::XOrIOp>(bodyLoc, mask, all);
            Value kept =
                builder.create<arith::AndIOp>(bodyLoc, acc[0], inverse);
            Value wide = builder.create<arith::ExtUIOp>(bodyLoc, i32, pred);
            Value set = builder.create<arith::ShLIOp>(bodyLoc, wide, shift);
            Value combined = builder.create<arith::OrIOp>(bodyLoc, set, kept);
            builder.create<scf::YieldOp>(bodyLoc, combined);
          });
      Value merged = rewriter.create<arith::TruncIOp>(loc, rewriter.getI8Type(),
                                                      merge.getResult(0));
      auto store = rewriter.create<memref::StoreOp>(loc, merged, byteView,
                                                    ValueRange{zero});
      // Match the uncached read so a following core observes the locked update.
      store->setAttr("disableDCache", rewriter.getI32IntegerAttr(0));
      if (lastAxis != 0) {
        rewriter.setInsertionPointAfter(byteLoop);
        rewriter.create<hivm::PipeBarrierOp>(
            loc,
            hivm::PipeAttr::get(rewriter.getContext(), hivm::PIPE::PIPE_ALL));
      }
    }
    rewriter.create<hivm::SyncBlockUnlockOp>(loc, lock, ordering);
  }
  markPackedBoolDisableSubblock(op, rewriter);
  rewriter.eraseOp(op);
  return success();
}

} // namespace

static LogicalResult lowerPackedBoolPrefixLoad(
    triton::LoadOp op, const mlir::triton::ptr::PtrInfo &info,
    const PackedBoolBounds &bounds, ConversionPatternRewriter &rewriter) {
  auto type = cast<RankedTensorType>(op.getType());
  Location loc = op.getLoc();
  ArrayRef<Value> activeSizes = bounds.sizes;
  bool byteAlignedBoundary = bounds.byteAlignedEnd;
  Value validBits = activeSizes.back();
  Value eight = constant(8, loc, rewriter);
  Value byteCount =
      rewriter.createOrFold<arith::CeilDivUIOp>(loc, validBits, eight);

  Value base = rewriter.getRemappedValue(info.base);
  while (auto castOp = base ? base.getDefiningOp<UnrealizedConversionCastOp>()
                            : nullptr) {
    if (castOp.getInputs().size() != 1)
      break;
    base = castOp.getInputs()[0];
  }
  auto baseType = base ? dyn_cast<MemRefType>(base.getType()) : MemRefType{};
  if (!baseType || !baseType.getElementType().isInteger(8))
    return rewriter.notifyMatchFailure(
        op, "packed_bool byte base has not been converted yet");

  // A cast of an already displaced i8 pointer retains a BYTE base offset.
  // Divide only the subsequently accumulated logical BIT offset.
  Value baseOffset =
      rewriter.create<memref::ExtractStridedMetadataOp>(loc, base).getOffset();
  Value bitOffset = indexValue(info.offsets.scalarOffset, loc, rewriter);
  Value byteOffset =
      rewriter.createOrFold<arith::DivSIOp>(loc, bitOffset, eight);
  byteOffset =
      rewriter.createOrFold<arith::AddIOp>(loc, baseOffset, byteOffset);

  SmallVector<int64_t> byteShape(type.getShape());
  byteShape.back() /= 8;
  SmallVector<OpFoldResult> gmSizes, gmStrides;
  SmallVector<int64_t> staticStrides;
  for (auto [axis, extent] : llvm::enumerate(byteShape)) {
    gmSizes.push_back(rewriter.getIndexAttr(extent));
    OpFoldResult stride =
        axis + 1 == byteShape.size()
            ? OpFoldResult(rewriter.getIndexAttr(1))
            : mlir::triton::ptr::detail::divideIndex(
                  info.offsets.axes[axis].stride, 8, rewriter, loc);
    Value mappedStride = indexValue(stride, loc, rewriter);
    gmStrides.push_back(getAsOpFoldResult(mappedStride));
    staticStrides.push_back(
        getConstantIntValue(gmStrides.back()).value_or(ShapedType::kDynamic));
  }
  auto gmType = MemRefType::get(byteShape, rewriter.getI8Type(),
                                StridedLayoutAttr::get(rewriter.getContext(),
                                                       ShapedType::kDynamic,
                                                       staticStrides),
                                baseType.getMemorySpace());
  Value gm = rewriter.create<memref::ReinterpretCastOp>(
      loc, gmType, base, byteOffset, gmSizes, gmStrides);

  auto packed = createPackedBoolBuffer(rewriter, loc, type);
  if (failed(packed))
    return failure();
  auto storage = packed->storage;
  SmallVector<int64_t> physicalShape(
      cast<MemRefType>(packed->physical.getType()).getShape());
  physicalShape.back() /= 8;
  Value zero = constant(0, loc, rewriter);
  Value byteRows =
      createPackedByteView(storage, physicalShape, zero, loc, rewriter);
  Value payload = subview(byteRows, gmSizes, loc, rewriter);

  bool full = !op.getMask() && op.getBoundaryCheck().empty();
  SmallVector<OpFoldResult> copySizes(activeSizes.begin(), activeSizes.end());
  copySizes.back() = byteCount;
  if (!full) {
    // Match ordinary masked-load preparation: a complete byte tile overwrites
    // all payload and must not acquire a Vector-fill -> DMA dependency.
    Value needsPadding = rewriter.create<arith::ConstantIntOp>(loc, 0, 1);
    for (auto [size, extent] : llvm::zip_equal(copySizes, byteShape)) {
      Value shortAxis = rewriter.createOrFold<arith::CmpIOp>(
          loc, arith::CmpIPredicate::slt, indexValue(size, loc, rewriter),
          constant(extent, loc, rewriter));
      needsPadding =
          rewriter.createOrFold<arith::OrIOp>(loc, needsPadding, shortAxis);
    }
    auto fillIf = rewriter.create<scf::IfOp>(loc, needsPadding, false);
    fillIf->setAttr("hivm.unlikely_condition", rewriter.getUnitAttr());
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&fillIf.getThenRegion().front());
    Value falseByte = rewriter.create<arith::ConstantIntOp>(loc, 0, 8);
    rewriter.create<linalg::FillOp>(loc, ValueRange{falseByte},
                                    ValueRange{payload});
  }
  Value source = subview(gm, copySizes, loc, rewriter);
  Value destination = subview(payload, copySizes, loc, rewriter);
  if (full) {
    rewriter.create<memref::CopyOp>(loc, source, destination);
  } else {
    Value nonempty = rewriter.create<arith::ConstantIntOp>(loc, 1, 1);
    for (auto field : copySizes) {
      Value size = indexValue(field, loc, rewriter);
      Value positive = rewriter.createOrFold<arith::CmpIOp>(
          loc, arith::CmpIPredicate::sgt, size, zero);
      nonempty = rewriter.createOrFold<arith::AndIOp>(loc, nonempty, positive);
    }
    auto ifOp = rewriter.create<scf::IfOp>(loc, nonempty, false);
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
    rewriter.create<memref::CopyOp>(loc, source, destination);
  }
  if (!byteAlignedBoundary)
    clearTailBits(payload, storage, activeSizes, validBits, loc, rewriter);

  Value logical = packed->logical;
  auto tensor = rewriter.create<bufferization::ToTensorOp>(loc, type, logical,
                                                           true, true);
  tensor->setAttr(kPackedBoolStorageAttr, rewriter.getUnitAttr());
  rewriter.replaceOp(op, tensor.getResult());
  return success();
}

LogicalResult
mlir::triton::lowerPackedBoolLoad(triton::LoadOp op,
                                  const MemoryPointerInfos &pointerInfos,
                                  ConversionPatternRewriter &rewriter) {
  auto type = dyn_cast<RankedTensorType>(op.getType());
  if (!type || !type.hasStaticShape() || type.getRank() < 1 ||
      !type.getElementType().isInteger(1) || type.getShape().back() % 8 ||
      llvm::any_of(type.getShape(), [](int64_t extent) { return extent <= 0; }))
    return op.emitError("packed_bool requires a static nonempty-rank i1 tile "
                        "with a byte-multiple last dimension");
  auto found = pointerInfos.find(op.getPtr());
  if (found == pointerInfos.end() || !found->second.hasScalarBase() ||
      !found->second.offsets.hasStructuredForm() ||
      found->second.offsets.axes.size() != size_t(type.getRank()))
    return op.emitError(
        "packed_bool requires a structured rectangular pointer tile");
  const auto &info = found->second;
  if (!isConstantIntValue(info.offsets.axes.back().stride, 1))
    return op.emitError(
        "packed_bool requires contiguous bits in the last dimension");
  for (auto axis : ArrayRef(info.offsets.axes).drop_back())
    if (!isByteMultiple(axis.stride))
      return op.emitError("packed_bool prefix strides must be byte aligned");
  if (op.getPadding() && *op.getPadding() != triton::PaddingOption::PAD_ZERO)
    return op.emitError(
        "packed_bool i1 block loads accept empty or zero padding");

  auto bounds = getPackedBoolBounds(op, op.getMask(), op.getBoundaryCheck(),
                                    info, type.getShape(), rewriter);
  std::optional<bool> padding = false;
  if (op.getOther()) {
    Value scalar =
        ConverterUtils::getScalarValue(op.getOther(), op.getLoc(), rewriter);
    if (scalar && matchPattern(scalar, m_Zero()))
      padding = false;
    else if (scalar && matchPattern(scalar, m_One()))
      padding = true;
    else
      padding = std::nullopt;
  }
  // The scalar fallback dereferences only enabled bits' containing bytes.
  // Keep the established rectangular DMA path for its existing fast cases.
  if (failed(bounds) || !padding || op.getIsVolatile() ||
      !isByteMultiple(info.offsets.scalarOffset)) {
    if (failed(bounds) && !op.getBoundaryCheck().empty())
      return op.emitError("cannot recover packed block-pointer bounds");
    return lowerScalarPackedBoolLoad(
        op, info, succeeded(bounds) ? &*bounds : nullptr, rewriter);
  }
  bool prefix = !*padding && llvm::all_of(bounds->offsets, [](Value offset) {
    return isConstantIntValue(offset, 0);
  });
  if (info.block)
    for (int32_t axis : op.getBoundaryCheck())
      prefix &= mlir::triton::ptr::detail::isKnownNonNegative(
          info.block->coordinateOffsets[axis]);
  if (prefix)
    return lowerPackedBoolPrefixLoad(op, info, *bounds, rewriter);
  return lowerRectangularPackedBoolLoad(op, info, *bounds, *padding, rewriter);
}

LogicalResult
mlir::triton::lowerPackedBoolStore(triton::StoreOp op, Value value,
                                   const MemoryPointerInfos &pointerInfos,
                                   ConversionPatternRewriter &rewriter) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || !type.hasStaticShape() || type.getRank() < 1 ||
      !type.getElementType().isInteger(1) || type.getShape().back() % 8 ||
      llvm::any_of(type.getShape(), [](int64_t size) { return size <= 0; }))
    return op.emitError("packed_bool store requires a static nonempty-rank i1 "
                        "tile with a byte-multiple last dimension");
  auto found = pointerInfos.find(op.getPtr());
  if (found == pointerInfos.end() || !found->second.hasScalarBase() ||
      !found->second.offsets.hasStructuredForm() ||
      found->second.offsets.axes.size() != size_t(type.getRank()))
    return op.emitError(
        "packed_bool store requires a structured rectangular pointer tile");
  const auto &info = found->second;
  if (!isConstantIntValue(info.offsets.axes.back().stride, 1))
    return op.emitError(
        "packed_bool store requires contiguous bits in the last dimension");
  for (auto axis : ArrayRef(info.offsets.axes).drop_back())
    if (!isByteMultiple(axis.stride))
      return op.emitError(
          "packed_bool store prefix strides must be byte aligned");

  Location loc = op.getLoc();
  auto bounds = getPackedBoolBounds(op, op.getMask(), op.getBoundaryCheck(),
                                    info, type.getShape(), rewriter);
  if (failed(bounds))
    return op.emitError(
        "packed_bool store requires a rectangular mask and block bounds");
  if (!isByteMultiple(info.offsets.scalarOffset))
    return lowerScalarPackedBoolStore(op, value, info, *bounds, rewriter);
  SmallVector<Value> activeOffsets = bounds->offsets;
  SmallVector<Value> activeSizes = bounds->sizes;
  bool byteAlignedBoundary = isByteMultiple(activeOffsets.back()) &&
                             isByteMultiple(activeSizes.back());

  Value base = rewriter.getRemappedValue(info.base);
  while (auto castOp = base ? base.getDefiningOp<UnrealizedConversionCastOp>()
                            : nullptr) {
    if (castOp.getInputs().size() != 1)
      break;
    base = castOp.getInputs()[0];
  }
  auto baseType = base ? dyn_cast<MemRefType>(base.getType()) : MemRefType{};
  if (!baseType || !baseType.getElementType().isInteger(8))
    return rewriter.notifyMatchFailure(
        op, "packed_bool store byte base has not been converted yet");
  Value eight = constant(8, loc, rewriter);
  Value baseOffset =
      rewriter.create<memref::ExtractStridedMetadataOp>(loc, base).getOffset();
  Value bitOffset = indexValue(info.offsets.scalarOffset, loc, rewriter);
  Value byteOffset =
      rewriter.createOrFold<arith::FloorDivSIOp>(loc, bitOffset, eight);
  byteOffset =
      rewriter.createOrFold<arith::AddIOp>(loc, baseOffset, byteOffset);
  SmallVector<int64_t> byteShape(type.getShape());
  byteShape.back() /= 8;
  SmallVector<OpFoldResult> gmSizes, gmStrides;
  SmallVector<int64_t> staticStrides;
  for (auto [axis, extent] : llvm::enumerate(byteShape)) {
    gmSizes.push_back(rewriter.getIndexAttr(extent));
    OpFoldResult stride =
        axis + 1 == byteShape.size()
            ? OpFoldResult(rewriter.getIndexAttr(1))
            : mlir::triton::ptr::detail::divideIndex(
                  info.offsets.axes[axis].stride, 8, rewriter, loc);
    gmStrides.push_back(getAsOpFoldResult(indexValue(stride, loc, rewriter)));
    staticStrides.push_back(
        getConstantIntValue(gmStrides.back()).value_or(ShapedType::kDynamic));
  }
  auto gmType = MemRefType::get(byteShape, rewriter.getI8Type(),
                                StridedLayoutAttr::get(rewriter.getContext(),
                                                       ShapedType::kDynamic,
                                                       staticStrides),
                                baseType.getMemorySpace());
  Value gm = rewriter.create<memref::ReinterpretCastOp>(
      loc, gmType, base, byteOffset, gmSizes, gmStrides);

  auto packed = createPackedBoolBuffer(rewriter, loc, type);
  if (failed(packed))
    return failure();
  auto storage = packed->storage;
  SmallVector<int64_t> physicalByteShape(
      cast<MemRefType>(packed->physical.getType()).getShape());
  physicalByteShape.back() /= 8;
  Value zero = constant(0, loc, rewriter);
  Value byteRows =
      createPackedByteView(storage, physicalByteShape, zero, loc, rewriter);
  Value payload = subview(byteRows, gmSizes, loc, rewriter);
  Value logical = packed->logical;
  auto materialize = rewriter.create<bufferization::MaterializeInDestinationOp>(
      loc, value, logical);
  materialize.setWritable(true);
  materialize->setAttr(kPackedBoolStorageAttr, rewriter.getUnitAttr());

  SmallVector<OpFoldResult> copyOffsets(activeOffsets.begin(),
                                        activeOffsets.end());
  SmallVector<OpFoldResult> copySizes(activeSizes.begin(), activeSizes.end());
  Value begin =
      rewriter.createOrFold<arith::DivUIOp>(loc, activeOffsets.back(), eight);
  Value endBit = rewriter.createOrFold<arith::AddIOp>(loc, activeOffsets.back(),
                                                      activeSizes.back());
  Value end = rewriter.createOrFold<arith::CeilDivUIOp>(loc, endBit, eight);
  copyOffsets.back() = begin;
  copySizes.back() = rewriter.createOrFold<arith::SubIOp>(loc, end, begin);
  SmallVector<OpFoldResult> ones(type.getRank(), rewriter.getIndexAttr(1));
  Value source = rewriter.create<memref::SubViewOp>(loc, payload, copyOffsets,
                                                    copySizes, ones);
  Value destination =
      rewriter.create<memref::SubViewOp>(loc, gm, copyOffsets, copySizes, ones);
  Value nonempty = rewriter.create<arith::ConstantIntOp>(loc, 1, 1);
  for (Value size : activeSizes) {
    Value positive = rewriter.createOrFold<arith::CmpIOp>(
        loc, arith::CmpIPredicate::sgt, size, zero);
    nonempty = rewriter.createOrFold<arith::AndIOp>(loc, nonempty, positive);
  }
  auto ifOp = rewriter.create<scf::IfOp>(loc, nonempty, false);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
    if (byteAlignedBoundary) {
      rewriter.create<memref::CopyOp>(loc, source, destination);
    } else {
      markPackedBoolDisableSubblock(op, rewriter);
      Value firstRemainder = rewriter.createOrFold<arith::RemUIOp>(
          loc, activeOffsets.back(), eight);
      Value lastRemainder =
          rewriter.createOrFold<arith::RemUIOp>(loc, endBit, eight);
      Value partial = rewriter.createOrFold<arith::CmpIOp>(
          loc, arith::CmpIPredicate::ne, firstRemainder, zero);
      Value partialEnd = rewriter.createOrFold<arith::CmpIOp>(
          loc, arith::CmpIPredicate::ne, lastRemainder, zero);
      partial = rewriter.createOrFold<arith::OrIOp>(loc, partial, partialEnd);
      auto tailIf = rewriter.create<scf::IfOp>(loc, partial, true);
      rewriter.setInsertionPointToStart(&tailIf.getThenRegion().front());
      emitPackedBoolStoreRMW(source, destination, payload, storage,
                             physicalByteShape, copyOffsets, copySizes,
                             activeOffsets, activeSizes, loc, rewriter);
      rewriter.setInsertionPointToStart(&tailIf.getElseRegion().front());
      rewriter.create<memref::CopyOp>(loc, source, destination);
    }
  }
  rewriter.eraseOp(op);
  return success();
}

LogicalResult mlir::triton::normalizePackedBoolPointerJoins(ModuleOp module) {
  // Carry a byte base, a bit origin and byte strides. Selecting complete
  // pointer/offset tensors hides the affine lane map from later analysis.
  struct Parts {
    Value base;
    SmallVector<Value> fields;
  };
  IRRewriter rewriter(module.getContext());
  auto scalar = [&](OpFoldResult field, Location loc) -> FailureOr<Value> {
    mlir::triton::ptr::OffsetInfo info;
    info.fullOffsets = field;
    return mlir::triton::ptr::detail::materializeFullOffset(
        info, rewriter.getI64Type(), rewriter, loc);
  };
  auto parts = [&](Value value, Operation *before) -> FailureOr<Parts> {
    mlir::triton::ptr::PtrAnalysis analysis(rewriter);
    auto info = analysis.analyze(value);
    if (failed(info) || !info->hasScalarBase() ||
        !info->offsets.hasStructuredForm())
      return failure();
    auto baseType = dyn_cast<triton::PointerType>(info->base.getType());
    if (!baseType || !baseType.getPointeeType().isInteger(1))
      return failure();
    auto tensor = dyn_cast<RankedTensorType>(value.getType());
    if (tensor && (!tensor.hasStaticShape() || tensor.getRank() == 0 ||
                   info->offsets.axes.size() != size_t(tensor.getRank()) ||
                   !isConstantIntValue(info->offsets.axes.back().stride, 1)))
      return failure();
    rewriter.setInsertionPoint(before);
    auto origin = scalar(info->offsets.scalarOffset, value.getLoc());
    if (failed(origin))
      return failure();
    Parts result{info->base, {*origin}};
    if (tensor) {
      for (auto axis : ArrayRef(info->offsets.axes).drop_back()) {
        if (!isByteMultiple(axis.stride))
          return failure();
        auto stride = mlir::triton::ptr::detail::divideIndex(
            axis.stride, 8, rewriter, value.getLoc());
        auto bytes = scalar(stride, value.getLoc());
        if (failed(bytes))
          return failure();
        result.fields.push_back(*bytes);
      }
    }
    return result;
  };
  auto rebuild = [&](Type type, Value base, ArrayRef<Value> fields,
                     Location loc) {
    Value offset = fields.front();
    if (auto tensor = dyn_cast<RankedTensorType>(type)) {
      auto integer = tensor.clone(rewriter.getI64Type());
      offset = rewriter.create<triton::SplatOp>(loc, integer, offset);
      for (auto [axis, extent] : llvm::enumerate(tensor.getShape())) {
        SmallVector<int64_t> shape{extent};
        Value range = rewriter.create<triton::MakeRangeOp>(
            loc, RankedTensorType::get(shape, rewriter.getI32Type()), 0,
            extent);
        range = rewriter.create<arith::ExtSIOp>(
            loc, RankedTensorType::get(shape, rewriter.getI64Type()), range);
        for (unsigned dim = 0; dim < tensor.getRank(); ++dim) {
          if (dim == axis)
            continue;
          shape.insert(shape.begin() + dim, 1);
          range = rewriter.create<triton::ExpandDimsOp>(
              loc, RankedTensorType::get(shape, rewriter.getI64Type()), range,
              dim);
        }
        range = rewriter.create<triton::BroadcastOp>(loc, integer, range);
        if (axis + 1 < tensor.getRank()) {
          Value eight = rewriter.create<arith::ConstantIntOp>(loc, 8, 64);
          Value stride =
              rewriter.create<arith::MulIOp>(loc, fields[axis + 1], eight);
          stride = rewriter.create<triton::SplatOp>(loc, integer, stride);
          range = rewriter.create<arith::MulIOp>(loc, range, stride);
        }
        offset = rewriter.create<arith::AddIOp>(loc, offset, range);
      }
      base = rewriter.create<triton::SplatOp>(loc, type, base);
    }
    Value pointer = rewriter.create<triton::AddPtrOp>(loc, type, base, offset);
    auto mark = rewriter.create<annotation::MarkOp>(loc, pointer);
    mark->setAttr(kPackedBoolAttr, rewriter.getUnitAttr());
    return pointer;
  };
  SmallVector<Operation *> joins;
  module.walk<WalkOrder::PostOrder>([&](Operation *op) {
    if (isa<scf::IfOp, arith::SelectOp>(op))
      joins.push_back(op);
  });
  for (Operation *op : joins) {
    if (auto select = dyn_cast<arith::SelectOp>(op)) {
      auto pointer =
          dyn_cast<triton::PointerType>(getElementTypeOrSelf(select.getType()));
      if (!pointer || !pointer.getPointeeType().isInteger(1) ||
          !isPackedBoolPointer(select.getResult()))
        continue;
      Value condition = select.getCondition();
      while (Operation *source = condition.getDefiningOp()) {
        if (!isa<triton::SplatOp, triton::BroadcastOp, triton::ExpandDimsOp>(
                source))
          break;
        condition = source->getOperand(0);
      }
      rewriter.setInsertionPoint(select);
      if (auto tensor = dyn_cast<RankedTensorType>(condition.getType())) {
        auto constant = condition.getDefiningOp<arith::ConstantOp>();
        auto dense = constant ? dyn_cast<DenseElementsAttr>(constant.getValue())
                              : DenseElementsAttr{};
        if (!dense || !dense.isSplat())
          continue;
        condition = rewriter.create<arith::ConstantOp>(
            select.getLoc(), tensor.getElementType(),
            dense.getSplatValue<TypedAttr>());
      }
      if (!condition.getType().isInteger(1))
        continue;
      auto left = parts(select.getTrueValue(), select);
      auto right = parts(select.getFalseValue(), select);
      if (failed(left) || failed(right) ||
          left->base.getType() != right->base.getType() ||
          left->fields.size() != right->fields.size())
        continue;
      if (left->base == select.getTrueValue() &&
          right->base == select.getFalseValue())
        continue;
      rewriter.setInsertionPoint(select);
      auto base = rewriter.create<arith::SelectOp>(select.getLoc(), condition,
                                                   left->base, right->base);
      SmallVector<Value> fields;
      for (auto [a, b] : llvm::zip_equal(left->fields, right->fields))
        fields.push_back(
            rewriter.create<arith::SelectOp>(select.getLoc(), condition, a, b));
      Value result = rebuild(select.getType(), base, fields, select.getLoc());
      rewriter.replaceOp(select, result);
      continue;
    }
    auto branch = cast<scf::IfOp>(op);
    if (!branch.elseBlock())
      continue;
    struct Slot {
      unsigned index;
      Parts left;
      Parts right;
    };
    SmallVector<Slot> slots;
    for (auto [index, result] : llvm::enumerate(branch.getResults())) {
      auto pointer =
          dyn_cast<triton::PointerType>(getElementTypeOrSelf(result.getType()));
      if (!pointer || !pointer.getPointeeType().isInteger(1) ||
          !isPackedBoolPointer(result))
        continue;
      auto left =
          parts(branch.thenYield().getOperand(index), branch.thenYield());
      auto right =
          parts(branch.elseYield().getOperand(index), branch.elseYield());
      if (failed(left) || failed(right) ||
          left->base.getType() != right->base.getType() ||
          left->fields.size() != right->fields.size())
        continue;
      if (left->base == branch.thenYield().getOperand(index) &&
          right->base == branch.elseYield().getOperand(index))
        continue;
      slots.push_back({unsigned(index), *left, *right});
    }
    if (slots.empty())
      continue;
    SmallVector<Type> types(branch.getResultTypes());
    SmallVector<Value> left(branch.thenYield().getOperands());
    SmallVector<Value> right(branch.elseYield().getOperands());
    for (const auto &slot : slots) {
      types[slot.index] = slot.left.base.getType();
      for (Value field : slot.left.fields)
        types.push_back(field.getType());
      left[slot.index] = slot.left.base;
      right[slot.index] = slot.right.base;
      llvm::append_range(left, slot.left.fields);
      llvm::append_range(right, slot.right.fields);
    }
    rewriter.setInsertionPoint(branch);
    auto next = rewriter.create<scf::IfOp>(branch.getLoc(), types,
                                           branch.getCondition(), true);
    next->setAttrs(branch->getAttrs());
    rewriter.modifyOpInPlace(branch.thenYield(),
                             [&] { branch.thenYield()->setOperands(left); });
    rewriter.modifyOpInPlace(branch.elseYield(),
                             [&] { branch.elseYield()->setOperands(right); });
    rewriter.eraseBlock(next.thenBlock());
    rewriter.eraseBlock(next.elseBlock());
    rewriter.inlineRegionBefore(branch.getThenRegion(), next.getThenRegion(),
                                next.getThenRegion().end());
    rewriter.inlineRegionBefore(branch.getElseRegion(), next.getElseRegion(),
                                next.getElseRegion().end());
    rewriter.setInsertionPointAfter(next);
    SmallVector<Value> results;
    for (unsigned index = 0; index < branch.getNumResults(); ++index)
      results.push_back(next.getResult(index));
    unsigned cursor = branch.getNumResults();
    for (const auto &slot : slots) {
      SmallVector<Value> fields;
      for (unsigned i = 0; i < slot.left.fields.size(); ++i)
        fields.push_back(next.getResult(cursor++));
      results[slot.index] =
          rebuild(branch.getResult(slot.index).getType(),
                  next.getResult(slot.index), fields, branch.getLoc());
    }
    rewriter.replaceOp(branch, results);
  }
  return success();
}

LogicalResult mlir::triton::validatePackedBoolContracts(ModuleOp module,
                                                        bool is950) {
  bool invalid = false;
  // Validate every pointer use, including unsupported escapes. Merely checking
  // surviving annotation names would miss a join converted to byte-bool by an
  // earlier pass. A failure to understand an alias must never change its ABI.
  SmallVector<Value> pointers;
  module.walk([&](annotation::MarkOp mark) {
    if (mark->hasAttr(kPackedBoolAttr))
      pointers.push_back(mark.getSrc());
  });
  llvm::DenseSet<Value> visited;
  unsigned budget = 4096;
  while (!pointers.empty()) {
    Value pointer = pointers.pop_back_val();
    if (!visited.insert(pointer).second)
      continue;
    if (!budget--) {
      module.emitError("packed_bool pointer provenance exceeds the supported "
                       "analysis budget");
      return failure();
    }
    for (Operation *user : pointer.getUsers()) {
      if (isa<annotation::MarkOp>(user))
        continue;
      if (auto load = dyn_cast<triton::LoadOp>(user)) {
        if (!getElementTypeOrSelf(load.getType()).isInteger(1)) {
          load.emitError("packed_bool load lost its logical i1 type");
          invalid = true;
        }
        load->setAttr(kPackedBoolAttr, UnitAttr::get(module.getContext()));
        continue;
      }
      if (auto store = dyn_cast<triton::StoreOp>(user)) {
        if (store.getPtr() != pointer ||
            !getElementTypeOrSelf(store.getValue().getType()).isInteger(1)) {
          store.emitError(
              "packed_bool store lost its logical i1 pointer/value");
          invalid = true;
        }
        store->setAttr(kPackedBoolAttr, UnitAttr::get(module.getContext()));
        continue;
      }
      if (auto loop = dyn_cast<scf::ForOp>(user)) {
        for (auto [i, init] : llvm::enumerate(loop.getInitArgs()))
          if (init == pointer) {
            auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
            if (!isPackedBoolPointer(yield.getOperand(i))) {
              yield.emitError("packed_bool cannot merge packed and ordinary "
                              "pointer storage");
              invalid = true;
            }
            pointers.push_back(loop.getRegionIterArgs()[i]);
            pointers.push_back(loop.getResult(i));
          }
        continue;
      }
      if (auto yield = dyn_cast<scf::YieldOp>(user)) {
        if (auto loop = dyn_cast<scf::ForOp>(yield->getParentOp())) {
          for (auto [i, value] : llvm::enumerate(yield.getOperands()))
            if (value == pointer) {
              if (!isPackedBoolPointer(loop.getInitArgs()[i])) {
                yield.emitError("packed_bool cannot merge packed and ordinary "
                                "pointer storage");
                invalid = true;
              }
              pointers.push_back(loop.getRegionIterArgs()[i]);
              pointers.push_back(loop.getResult(i));
            }
          continue;
        }
      }
      if (auto select = dyn_cast<arith::SelectOp>(user)) {
        if (!isPackedBoolPointer(select.getResult())) {
          select.emitError("packed_bool cannot merge packed and ordinary "
                           "pointer storage");
          invalid = true;
        }
        pointers.push_back(select.getResult());
        continue;
      }
      if (auto yield = dyn_cast<scf::YieldOp>(user)) {
        if (auto branch = dyn_cast<scf::IfOp>(yield->getParentOp())) {
          for (auto [i, value] : llvm::enumerate(yield.getOperands())) {
            if (value != pointer)
              continue;
            if (!isPackedBoolPointer(branch.getResult(i))) {
              yield.emitError("packed_bool cannot merge packed and ordinary "
                              "pointer storage");
              invalid = true;
            }
            pointers.push_back(branch.getResult(i));
          }
          continue;
        }
      }
      if (isa<triton::AddPtrOp, triton::SplatOp, triton::BroadcastOp,
              triton::ExpandDimsOp, triton::MakeTensorPtrOp, triton::AdvanceOp,
              triton::ReshapeOp, triton::TransOp>(user)) {
        llvm::append_range(pointers, user->getResults());
        continue;
      }
      user->emitError("unsupported packed_bool pointer escape");
      invalid = true;
    }
  }
  module.walk([&](Operation *op) {
    // A preceding structural rewrite may have rebuilt a load. Recover its
    // contract from the still-live annotation rather than silently using the
    // ordinary byte-bool converter.
    if (auto load = dyn_cast<triton::LoadOp>(op))
      if (isPackedBoolPointer(load.getPtr()))
        load->setAttr(kPackedBoolAttr, UnitAttr::get(module.getContext()));
    if (auto store = dyn_cast<triton::StoreOp>(op))
      if (isPackedBoolPointer(store.getPtr()))
        store->setAttr(kPackedBoolAttr, UnitAttr::get(module.getContext()));
    if (!op->hasAttr(kPackedBoolAttr))
      return;
    if (!is950) {
      op->emitError("packed_bool requires an Ascend950 SIMD target");
      invalid = true;
    }
    if (!isa<triton::LoadOp, triton::StoreOp, annotation::MarkOp>(op)) {
      op->emitError("unhandled packed_bool contract");
      invalid = true;
    }
  });
  return failure(invalid);
}

LogicalResult mlir::triton::finishPackedBoolContracts(ModuleOp module) {
  SmallVector<annotation::MarkOp> marks;
  bool invalid = false;
  module.walk([&](Operation *op) {
    if (!op->hasAttr(kPackedBoolAttr))
      return;
    if (auto mark = dyn_cast<annotation::MarkOp>(op))
      marks.push_back(mark);
    else {
      op->emitError("packed_bool access was not lowered; refusing ordinary "
                    "bool storage fallback");
      invalid = true;
    }
  });
  if (invalid)
    return failure();
  for (auto mark : marks)
    mark.erase();
  return success();
}
