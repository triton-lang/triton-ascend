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

#include "TritonToLinalg/MemoryPointer.h"
#include "TritonMemoryAccess/PtrAnalysis.h"
#include "TritonMemoryAccess/Utils.h"
#include "Utils/PtrAnalysisUtils.h"
#include "Utils/Utils.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <iterator>
#include <limits>
#include <optional>
#include <tuple>

using namespace mlir;
namespace mlir::triton {
hivm::PointerCastOp createScalarPointerCast(OpBuilder &builder, Location loc,
                                            MemRefType resultType,
                                            Value address) {
  SmallVector<Value> dynamicSizes;
  if (resultType.getNumDynamicDims() != 0) {
    Value defaultSize = builder.create<arith::ConstantIndexOp>(loc, 1);
    dynamicSizes.assign(resultType.getNumDynamicDims(), defaultSize);
  }
  auto pointerCast = builder.create<hivm::PointerCastOp>(
      loc, resultType, ValueRange{address}, ValueRange{dynamicSizes});
  pointerCast->setAttr(kScalarPointerCarrierAttr,
                       UnitAttr::get(builder.getContext()));
  return pointerCast;
}

FailureOr<Value>
materializePointerAddress(Value value, Location loc,
                          ConversionPatternRewriter &rewriter) {
  auto stripMemRefCasts = [](Value v) {
    while (auto cast = v.getDefiningOp<UnrealizedConversionCastOp>()) {
      if (cast.getInputs().size() != 1 ||
          !isa<MemRefType>(cast.getInputs()[0].getType()))
        break;
      v = cast.getInputs()[0];
    }
    return v;
  };
  value = stripMemRefCasts(value);
  auto memrefType = dyn_cast<MemRefType>(value.getType());
  if (!memrefType)
    return failure();
  Type elementType = memrefType.getElementType();
  if (!elementType.isIntOrFloat())
    return failure();

  // ReinterpretCast preserves the aligned pointer and records the absolute
  // element offset directly. Unwrapping it avoids leaving a dead view alive or
  // emitting extract_strided_metadata to recover a known offset.
  Value baseValue = value;
  std::optional<OpFoldResult> explicitOffset;
  if (auto cast = value.getDefiningOp<memref::ReinterpretCastOp>()) {
    explicitOffset = cast.getConstifiedMixedOffset();
    baseValue = stripMemRefCasts(cast.getSource());
    while (auto prev = baseValue.getDefiningOp<memref::ReinterpretCastOp>())
      baseValue = stripMemRefCasts(prev.getSource());
  }

  int64_t staticOffset = 0;
  if (!explicitOffset) {
    SmallVector<int64_t> strides;
    if (failed(memrefType.getStridesAndOffset(strides, staticOffset)))
      return failure();
  }
  bool hasZeroOffset = explicitOffset ? isConstantIntValue(*explicitOffset, 0)
                                      : staticOffset == 0;

  // A canonical scalar PointerCast already stores the complete byte address
  // that IntToPtr received. Extracting its aligned pointer immediately and
  // casting it back to i64 is an identity round trip. In current failing
  // kernels this chain also survives into InjectSync, so folding it keeps a
  // redundant region-local form out of the backend. Only fold the canonical
  // one-dimensional carrier; descriptors with a non-zero offset or a non-unit
  // stride still require the general address materialization below.
  Value address;
  if (auto pointerCast = baseValue.getDefiningOp<hivm::PointerCastOp>();
      pointerCast && pointerCast->hasAttr(kScalarPointerCarrierAttr)) {
    if (auto baseMemRefType = dyn_cast<MemRefType>(baseValue.getType())) {
      SmallVector<int64_t> strides;
      int64_t offset = 0;
      if (succeeded(baseMemRefType.getStridesAndOffset(strides, offset)) &&
          pointerCast.getAddrs().size() == 1 && baseMemRefType.getRank() == 1 &&
          offset == 0 && strides.size() == 1 && strides.front() == 1) {
        Value rawAddress = pointerCast.getAddrs().front();
        if (hasZeroOffset) {
          if (rawAddress.getType().isInteger(64))
            return rawAddress;
          if (rawAddress.getType().isIndex())
            return rewriter
                .create<arith::IndexCastOp>(loc, rewriter.getI64Type(),
                                            rawAddress)
                .getResult();
        } else if (rawAddress.getType().isIndex()) {
          address = rawAddress;
        } else if (rawAddress.getType().isInteger(64)) {
          address = rewriter
                        .create<arith::IndexCastOp>(
                            loc, rewriter.getIndexType(), rawAddress)
                        .getResult();
        }
      }
    }
  }

  if (!address)
    address =
        rewriter.create<memref::ExtractAlignedPointerAsIndexOp>(loc, baseValue);

  if (!hasZeroOffset) {
    Value elementOffset;
    if (explicitOffset) {
      elementOffset =
          getValueOrCreateConstantIndexOp(rewriter, loc, *explicitOffset);
    } else if (ShapedType::isDynamic(staticOffset)) {
      elementOffset =
          rewriter.create<memref::ExtractStridedMetadataOp>(loc, value)
              .getOffset();
    } else {
      elementOffset =
          rewriter.create<arith::ConstantIndexOp>(loc, staticOffset);
    }

    int64_t elementBytes = (elementType.getIntOrFloatBitWidth() + 7) / 8;
    if (elementBytes != 1) {
      Value scale = rewriter.create<arith::ConstantIndexOp>(loc, elementBytes);
      elementOffset = rewriter.create<arith::MulIOp>(loc, elementOffset, scale);
    }
    address = rewriter.create<arith::AddIOp>(loc, address, elementOffset);
  }
  return rewriter
      .create<arith::IndexCastOp>(loc, rewriter.getI64Type(), address)
      .getResult();
}

static bool isPointer(Type type) {
  if (auto tensor = dyn_cast<RankedTensorType>(type))
    type = tensor.getElementType();
  return isa<triton::PointerType>(type);
}

LogicalResult collectMemoryPointerInfos(ModuleOp module,
                                        MemoryPointerInfos &infos) {
  infos.clear();
  llvm::SetVector<Value> values;
  module.walk([&](Operation *op) {
    for (Value value : op->getOperands())
      if (isPointer(value.getType()))
        values.insert(value);
  });
  OpBuilder builder(module.getContext());
  ptr::PtrAnalysis analysis(builder);
  if (failed(importPointerDescriptorFacts(module, analysis)))
    return failure();
  for (unsigned i = 0; i < values.size(); ++i) {
    Value value = values[i];
    auto info = analysis.analyze(value);
    if (failed(info))
      continue;
    infos.try_emplace(value, *info);
    // A tensor bitcast can introduce a scalar pointer base. Its own address
    // conversion needs the same source facts as pre-existing pointer users.
    if (info->base) {
      values.insert(info->base);
      if (auto *producer = info->base.getDefiningOp())
        for (Value operand : producer->getOperands())
          if (isPointer(operand.getType()))
            values.insert(operand);
    }
  }
  return success();
}

static OpFoldResult remap(OpFoldResult field,
                          ConversionPatternRewriter &rewriter) {
  if (auto value = dyn_cast<Value>(field)) {
    Value mapped = rewriter.getRemappedValue(value);
    return mapped ? OpFoldResult(mapped) : field;
  }
  return field;
}

// Keep the producer-local view order of structured AddPtr lowering. Address
// arithmetic and the memory operation stay at their existing insertion points.
static void trySetAddPtrViewInsertionPoint(
    triton::AddPtrOp anchor, Value base, OpFoldResult offset,
    ArrayRef<OpFoldResult> sizes, ArrayRef<OpFoldResult> strides,
    ConversionPatternRewriter &rewriter) {
  auto original = rewriter.saveInsertionPoint();
  Block *block = original.getBlock();
  if (!anchor || !block || anchor->getBlock() != block)
    return;
  if (original.getPoint() != block->end() &&
      !anchor->isBeforeInBlock(&*original.getPoint()))
    return;

  SmallVector<Value> dependencies{base};
  auto addDependency = [&](OpFoldResult field) {
    if (auto value = dyn_cast<Value>(field))
      dependencies.push_back(value);
  };
  addDependency(offset);
  for (OpFoldResult size : sizes)
    addDependency(size);
  for (OpFoldResult stride : strides)
    addDependency(stride);

  // Append after views already created at this anchor, rather than reversing
  // their order when several accesses share one pointer.
  auto point = std::next(anchor->getIterator());
  while (point != original.getPoint() && isa<memref::ReinterpretCastOp>(*point))
    ++point;
  rewriter.setInsertionPoint(block, point);
  if (failed(ptr::checkInsertionPoint(rewriter, dependencies)))
    rewriter.restoreInsertionPoint(original);
}

static FailureOr<Value>
resolveMemoryPointerBase(const ptr::PtrInfo &info,
                         ConversionPatternRewriter &rewriter) {
  Value sourceBase = info.base;
  if (auto bridge = sourceBase.getDefiningOp<UnrealizedConversionCastOp>();
      bridge && bridge.getInputs().size() == 1 &&
      bridge.getInputs()[0].getDefiningOp() &&
      isDistributedTypeCustomOp(bridge.getInputs()[0].getDefiningOp()))
    sourceBase = bridge.getInputs()[0];
  Value base = rewriter.getRemappedValue(sourceBase);
  if (!base)
    return failure();
  while (auto cast = base.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (cast.getInputs().size() != 1 ||
        !isa<MemRefType>(cast.getInputs()[0].getType()))
      break;
    base = cast.getInputs()[0];
  }
  if (!isa<MemRefType>(base.getType()))
    return failure();
  return base;
}

static FailureOr<Value>
materializeMemoryPointer(const ptr::PtrInfo &info, Value base,
                         ArrayRef<OpFoldResult> remappedStrides, Location loc,
                         ConversionPatternRewriter &rewriter,
                         OpFoldResult remappedOrigin = {},
                         triton::AddPtrOp viewAnchor = {}) {
  auto baseType = cast<MemRefType>(base.getType());
  // A scalar base with no displacement already denotes the requested address.
  // Reusing it also preserves the complete-address fold for int_to_ptr.
  if (info.offsets.getShape().empty() && baseType.getRank() == 1 &&
      isConstantIntValue(
          remappedOrigin ? remappedOrigin : info.offsets.scalarOffset, 0))
    return base;
  OpFoldResult baseOffset;
  if (auto cast = base.getDefiningOp<memref::ReinterpretCastOp>())
    baseOffset = cast.getConstifiedMixedOffset();
  else if (!ShapedType::isDynamic(baseType.getStridesAndOffset().second))
    baseOffset = rewriter.getIndexAttr(baseType.getStridesAndOffset().second);
  else
    baseOffset = rewriter.create<memref::ExtractStridedMetadataOp>(loc, base)
                     .getOffset();

  OpFoldResult offset = addOpFoldResult(
      baseOffset,
      remappedOrigin ? remappedOrigin
                     : remap(info.offsets.scalarOffset, rewriter),
      loc, rewriter, rewriter.getIndexType());
  SmallVector<OpFoldResult> sizes, strides;
  for (auto [size, stride] :
       llvm::zip_equal(info.offsets.getShape(), remappedStrides)) {
    if (ShapedType::isDynamic(size))
      return failure();
    sizes.push_back(rewriter.getIndexAttr(size));
    if (size == 1) {
      // DMA uses the physical pitch to select a transfer for block views,
      // even when the tile touches only one position along this axis.
      OpFoldResult one = rewriter.getIndexAttr(1);
      strides.push_back(info.block ? maxOpFoldResult(stride, one, loc, rewriter)
                                   : one);
    } else {
      strides.push_back(stride);
    }
  }
  // A tensor of pointers has no descriptor pitch. Give unit axes the
  // natural stride of their contiguous suffix so DMA can flatten the view.
  if (!info.block) {
    int64_t pitch = 1;
    for (auto [size, stride] : llvm::zip_equal(
             llvm::reverse(info.offsets.getShape()), llvm::reverse(strides))) {
      if (size == 1)
        stride = rewriter.getIndexAttr(pitch);
      else if (size == 0 || !isConstantIntValue(stride, pitch) ||
               llvm::MulOverflow(pitch, size, pitch))
        break;
    }
  }
  if (sizes.empty()) {
    sizes.push_back(rewriter.getIndexAttr(1));
    strides.push_back(rewriter.getIndexAttr(1));
  }
  // reinterpret_cast offsets are absolute from the underlying allocation;
  // composing with a converted base requires adding its offset exactly once.
  SmallVector<int64_t> shape, staticStrides;
  for (auto size : sizes)
    shape.push_back(*getConstantIntValue(size));
  for (auto stride : strides)
    staticStrides.push_back(
        getConstantIntValue(stride).value_or(ShapedType::kDynamic));
  int64_t staticOffset =
      getConstantIntValue(offset).value_or(ShapedType::kDynamic);
  if (staticOffset < 0 && !ShapedType::isDynamic(staticOffset)) {
    offset =
        rewriter.create<arith::ConstantIndexOp>(loc, staticOffset).getResult();
    staticOffset = ShapedType::kDynamic;
  }
  auto layout = StridedLayoutAttr::get(rewriter.getContext(), staticOffset,
                                       staticStrides);
  auto type = MemRefType::get(shape, baseType.getElementType(), layout,
                              baseType.getMemorySpace());
  OpBuilder::InsertionGuard guard(rewriter);
  trySetAddPtrViewInsertionPoint(viewAnchor, base, offset, sizes, strides,
                                 rewriter);
  return rewriter
      .create<memref::ReinterpretCastOp>(loc, type, base, offset, sizes,
                                         strides)
      .getResult();
}

FailureOr<Value> materializeMemoryPointer(Value pointer, Value converted,
                                          const MemoryPointerInfos &infos,
                                          ConversionPatternRewriter &rewriter) {
  if (!isPointer(pointer.getType())) {
    if (isa<MemRefType>(converted.getType()))
      return converted;
    return failure();
  }
  auto found = infos.find(pointer);
  if (found == infos.end())
    return failure();
  const ptr::PtrInfo &info = found->second;
  if (!info.hasScalarBase() || !info.offsets.hasStructuredForm())
    return failure();
  // Scalar pointers and block descriptors retain their existing placement.
  // In particular, checked MakeTensorPtr origins use a separate contract.
  triton::AddPtrOp viewAnchor;
  if (auto tensor = dyn_cast<RankedTensorType>(pointer.getType());
      tensor && tensor.hasStaticShape() && !info.block) {
    auto element = dyn_cast<triton::PointerType>(tensor.getElementType());
    if (element && !isa<ShapedType>(element.getPointeeType()))
      viewAnchor = pointer.getDefiningOp<triton::AddPtrOp>();
  }
  auto base = resolveMemoryPointerBase(info, rewriter);
  if (failed(base))
    return failure();
  SmallVector<OpFoldResult> strides;
  for (const auto &axis : info.offsets.axes)
    strides.push_back(remap(axis.stride, rewriter));
  Location loc = pointer.getLoc();
  return materializeMemoryPointer(info, *base, strides, loc, rewriter,
                                  /*remappedOrigin=*/{}, viewAnchor);
}

FailureOr<BoundaryCheckedPointer> materializeBoundaryCheckedMemoryPointer(
    Value pointer, Value converted, ArrayRef<int32_t> checks,
    const MemoryPointerInfos &infos, ConversionPatternRewriter &rewriter) {
  auto unchanged = [&]() -> FailureOr<BoundaryCheckedPointer> {
    auto view = materializeMemoryPointer(pointer, converted, infos, rewriter);
    if (failed(view))
      return failure();
    return BoundaryCheckedPointer{*view, {}};
  };
  // Ascend950 memory planning is sensitive to equivalent descriptor
  // expressions. Retain the legacy nonnegative coordinates for checked axes
  // while getMemoryBoundary keeps the original tile padding and lengths.
  auto make = pointer.getDefiningOp<triton::MakeTensorPtrOp>();
  if (checks.empty() || !make ||
      !hacc::utils::isAscend910_95(make->getParentOfType<ModuleOp>()) ||
      make->hasAttr(controlflow::kPointerDescriptorRebuildAttr))
    return unchanged();

  auto found = infos.find(pointer);
  if (found == infos.end())
    return unchanged();
  const ptr::PtrInfo &info = found->second;
  if (!info.hasScalarBase() || !info.block ||
      !info.offsets.hasStructuredForm() ||
      info.block->descriptorBase != make.getBase())
    return unchanged();
  auto shape = info.offsets.getShape();
  if (llvm::any_of(shape, ShapedType::isDynamic) ||
      llvm::any_of(checks, [&](int32_t axis) {
        return axis < 0 || static_cast<size_t>(axis) >= shape.size();
      }))
    return unchanged();

  // The descriptor base may already include scalar addptr displacements.
  // Rebuild from that origin, not from the complete old block offset.
  auto base = infos.find(info.block->descriptorBase);
  if (base == infos.end())
    return unchanged();
  const ptr::PtrInfo &baseInfo = base->second;
  if (baseInfo.base != info.base || !baseInfo.hasScalarBase() ||
      baseInfo.block || !baseInfo.offsets.valueType.isIndex() ||
      !baseInfo.offsets.scalarOffset ||
      baseInfo.getElementType() != info.getElementType())
    return unchanged();

  SmallVector<Value> checkedCoordinates;
  for (int32_t axis : checks) {
    Value coordinate = rewriter.getRemappedValue(make.getOffsets()[axis]);
    if (!coordinate || !coordinate.getType().isInteger(32))
      return unchanged();
    checkedCoordinates.push_back(coordinate);
  }

  auto remappedBase = resolveMemoryPointerBase(info, rewriter);
  if (failed(remappedBase))
    return failure();
  OpFoldResult origin = remap(baseInfo.offsets.scalarOffset, rewriter);
  SmallVector<OpFoldResult> coordinates, strides;
  for (OpFoldResult coordinate : info.block->coordinateOffsets)
    coordinates.push_back(remap(coordinate, rewriter));
  for (const auto &axis : info.offsets.axes)
    strides.push_back(remap(axis.stride, rewriter));

  SmallVector<Value> dependencies{*remappedBase};
  auto addDependency = [&](OpFoldResult field) {
    if (auto value = dyn_cast<Value>(field))
      dependencies.push_back(value);
  };
  addDependency(origin);
  for (auto [axis, coordinate] : llvm::enumerate(coordinates))
    if (!llvm::is_contained(checks, static_cast<int32_t>(axis)))
      addDependency(coordinate);
  llvm::append_range(dependencies, checkedCoordinates);
  for (OpFoldResult stride : strides)
    addDependency(stride);

  // Match producer-local block views from the legacy lowering. Moving only
  // the cast leaves its clamped origin at the access and cannot restore this
  // order. The complete remapped inputs must dominate the same-block anchor;
  // otherwise keep the view and its address arithmetic at the access.
  OpBuilder::InsertionGuard guard(rewriter);
  auto original = rewriter.saveInsertionPoint();
  Block *block = original.getBlock();
  if (make->getBlock() == block &&
      (original.getPoint() == block->end() ||
       make->isBeforeInBlock(&*original.getPoint()))) {
    // Insert before the retained producer so multiple accesses append their
    // view construction in order, without moving any memory operation.
    rewriter.setInsertionPoint(make);
    if (failed(ptr::checkInsertionPoint(rewriter, dependencies)))
      rewriter.restoreInsertionPoint(original);
  }

  Location loc = pointer.getLoc();
  Value zero;
  SmallVector<ClampedPointerAxis> clampedAxes;
  for (auto [axis, coordinate] : llvm::zip_equal(checks, checkedCoordinates)) {
    OpFoldResult gmCoordinate;
    if (auto constant = getConstantIntValue(coordinates[axis])) {
      // Boundary sizes must retain static axes for unit-axis load/store guards.
      gmCoordinate = rewriter.getIndexAttr(std::max<int64_t>(0, *constant));
    } else {
      if (!zero)
        zero = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
      Value clamped = rewriter.create<arith::MaxSIOp>(loc, coordinate, zero);
      gmCoordinate =
          rewriter
              .create<arith::IndexCastOp>(loc, rewriter.getIndexType(), clamped)
              .getResult();
    }
    coordinates[axis] = gmCoordinate;
    clampedAxes.push_back({axis, gmCoordinate});
  }

  for (auto [coordinate, stride] : llvm::zip_equal(coordinates, strides)) {
    // A unit tile axis may have memref stride 1; its address contribution
    // must still use the original descriptor stride.
    auto contribution = mulOpFoldResult(coordinate, stride, loc, rewriter,
                                        rewriter.getIndexType());
    origin = addOpFoldResult(origin, contribution, loc, rewriter,
                             rewriter.getIndexType());
  }
  auto view = materializeMemoryPointer(info, *remappedBase, strides, loc,
                                       rewriter, origin);
  if (failed(view))
    return failure();
  return BoundaryCheckedPointer{*view, std::move(clampedAxes)};
}

// Both parent - coordinate and parent - max(coordinate, 0) must fit in
// index64. Checked GM coordinates come from i32; keep the old expression
// when the parent's range cannot be proven without an integer-range analysis.
static bool hasSafeBoundaryDifference(OpFoldResult parent) {
  if (auto constant = getConstantIntValue(parent)) {
    constexpr int64_t minParent = std::numeric_limits<int64_t>::min() +
                                  std::numeric_limits<int32_t>::max();
    constexpr int64_t maxParent = std::numeric_limits<int64_t>::max() +
                                  std::numeric_limits<int32_t>::min();
    return *constant >= minParent && *constant <= maxParent;
  }
  Value value = dyn_cast<Value>(parent);
  while (value) {
    if (auto type = dyn_cast<IntegerType>(value.getType());
        type && type.getWidth() <= 32)
      return true;
    if (auto cast = value.getDefiningOp<arith::IndexCastOp>())
      value = cast.getIn();
    else if (auto ext = value.getDefiningOp<arith::ExtSIOp>())
      value = ext.getIn();
    else
      break;
  }
  return false;
}

// Return the local slice offset and length for one checked tile axis.
static std::pair<OpFoldResult, OpFoldResult>
getCheckedTileSlice(OpFoldResult coordinate, OpFoldResult parent,
                    OpFoldResult gmCoordinate, int64_t extent, Location loc,
                    OpBuilder &builder) {
  OpFoldResult zero = builder.getIndexAttr(0);
  OpFoldResult tile = builder.getIndexAttr(extent);
  bool useGmStart = gmCoordinate && hasSafeBoundaryDifference(parent);
  if (useGmStart && extent > 1 && !getConstantIntValue(coordinate) &&
      ptr::detail::isKnownMultiple(coordinate, extent)) {
    // A negative aligned coordinate puts the entire tile before the parent.
    // Every nonempty transfer therefore starts at local offset zero.
    Value x = cast<Value>(coordinate);
    Value zeroValue = builder.create<arith::ConstantIndexOp>(loc, 0);
    Value active;
    Value count;
    if (auto bound = getConstantIntValue(parent);
        bound && *bound > 0 && *bound % extent == 0) {
      // An aligned parent also rules out a partial right edge.
      Value limit = builder.create<arith::ConstantIndexOp>(loc, *bound);
      active = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, x,
                                             limit);
      count = builder.create<arith::ConstantIndexOp>(loc, extent);
    } else {
      active = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, x,
                                             zeroValue);
      auto available = maxOpFoldResult(
          zero, subOpFoldResult(parent, gmCoordinate, loc, builder), loc,
          builder);
      count = getValueOrCreateConstantIndexOp(
          builder, loc, minOpFoldResult(available, tile, loc, builder));
    }
    return {zero, builder.create<arith::SelectOp>(loc, active, count, zeroValue)
                      .getResult()};
  }

  auto start = minOpFoldResult(
      tile,
      maxOpFoldResult(zero, subOpFoldResult(zero, coordinate, loc, builder),
                      loc, builder),
      loc, builder);
  if (useGmStart) {
    // For x=-2, parent=5, tile=32 this copies 5 elements into lanes [2,7).
    auto available = maxOpFoldResult(
        zero, subOpFoldResult(parent, gmCoordinate, loc, builder), loc,
        builder);
    auto capacity = subOpFoldResult(tile, start, loc, builder);
    return {start, minOpFoldResult(available, capacity, loc, builder)};
  }
  auto end = minOpFoldResult(
      tile,
      maxOpFoldResult(zero, subOpFoldResult(parent, coordinate, loc, builder),
                      loc, builder),
      loc, builder);
  return {start,
          maxOpFoldResult(zero, subOpFoldResult(end, start, loc, builder), loc,
                          builder)};
}

FailureOr<MemoryBoundary>
getMemoryBoundary(Value pointer, ArrayRef<int32_t> checks,
                  ArrayRef<ClampedPointerAxis> clampedAxes,
                  const MemoryPointerInfos &infos,
                  ConversionPatternRewriter &rewriter) {
  auto found = infos.find(pointer);
  if (found == infos.end() || !found->second.block)
    return failure();
  const auto &info = found->second;
  Location loc = pointer.getLoc();
  OpFoldResult zero = rewriter.getIndexAttr(0);
  MemoryBoundary boundary;
  for (auto [dim, extent] : llvm::enumerate(info.offsets.getShape())) {
    OpFoldResult size = rewriter.getIndexAttr(extent);
    OpFoldResult start = zero;
    const int32_t axisNumber = static_cast<int32_t>(dim);
    auto clampedAxis =
        llvm::find_if(clampedAxes, [axisNumber](const auto &axis) {
          return axis.axis == axisNumber;
        });
    OpFoldResult gmCoordinate = clampedAxis != clampedAxes.end()
                                    ? clampedAxis->coordinate
                                    : OpFoldResult{};
    if (llvm::is_contained(checks, axisNumber)) {
      OpFoldResult coordinate =
          remap(info.block->coordinateOffsets[dim], rewriter);
      OpFoldResult parent = remap(info.block->parentShape[dim], rewriter);
      std::tie(start, size) = getCheckedTileSlice(
          coordinate, parent, gmCoordinate, extent, loc, rewriter);
    }
    boundary.tileStarts.push_back(start);
    boundary.gmStarts.push_back(gmCoordinate ? zero : start);
    boundary.sizes.push_back(size);
  }
  return boundary;
}
} // namespace mlir::triton
