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

#include "MemoryView.h"
#include "PointerConversion.h"
#include "TritonMemoryAccess/Analysis/PtrAnalysis.h"
#include "TritonMemoryAccess/Utils/OpFoldResultUtils.h"
#include "TritonMemoryAccess/Utils/PointerAddress.h"
#include "TritonMemoryAccess/Utils/PtrAnalysisUtils.h"
#include "Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <limits>
#include <tuple>

namespace mlir::triton::memory_access {

FailureOr<ptr::PtrInfo> analyzePointer(Value pointer,
                                       ptr::PtrAnalysis &analysis) {
  ptr::PtrAnalysis::FailureKind reason;
  auto info = analysis.analyzeForAccess(pointer, reason);
  if (succeeded(info) || reason == ptr::PtrAnalysis::FailureKind::Invalid)
    return info;
  // Do not install an opaque fallback in the public analysis cache.
  return ptr::detail::buildPointerInfo(pointer, analysis.getBuilder());
}

Value castMemoryElement(Value value, Type target, Location loc,
                        OpBuilder &builder) {
  if (value.getType() == target)
    return value;
  if (target.isInteger(1) && value.getType().isInteger(8))
    return builder.create<arith::TruncIOp>(loc, target, value);
  if (target.isInteger(8) && value.getType().isInteger(1))
    return builder.create<arith::ExtUIOp>(loc, target, value);
  return {};
}

Value extractLane(Value value, ValueRange indices, Location loc,
                  ConversionPatternRewriter &rewriter) {
  if (!value || !isa<RankedTensorType>(value.getType()))
    return value;
  return rewriter.create<tensor::ExtractOp>(loc, value, indices);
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
                                      ValueRange indices, Location loc,
                                      ConversionPatternRewriter &rewriter) {
  Value base;
  if (info.hasScalarBase()) {
    auto allocation = resolveMemoryPointerBase(info, rewriter);
    if (failed(allocation))
      return failure();
    base = *allocation;
  } else {
    // A computed lane base need not be a block argument. Materialize only
    // this address, in the defining scope so it dominates the loop body.
    base = rewriter.getRemappedValue(info.base);
    if (!base || !getElementTypeOrSelf(base.getType()).isInteger(64)) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointAfterValue(info.base);
      PointerAddressBuilder addresses(rewriter);
      auto bytes = addresses.get(info.base);
      if (failed(bytes))
        return failure();
      base = rewriter.getRemappedValue(*bytes);
    }
    // Pointer tensor block arguments and int_to_ptr results are carried as
    // numerical byte addresses. Loading the pointee here would read GM twice.
    if (!base || !isa<RankedTensorType>(base.getType()) ||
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

// Consume the proven source rectangle and remap its numerical bounds.
// A missing rectangle is a dispatch error; conversion never reanalyzes masks.
LogicalResult getAccessRectangle(const MaskState *rectangle,
                                 ConversionPatternRewriter &rewriter,
                                 MaskState &result) {
  if (!rectangle)
    return failure();
  result = *rectangle;
  for (auto *fields : {&result.offsets, &result.dims}) {
    for (OpFoldResult &field : *fields)
      if (auto value = dyn_cast<Value>(field)) {
        auto mapped = rewriter.getRemappedValue(value);
        if (!mapped)
          return failure();
        field = mapped;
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

Value getEntryMemRef(Value pointer) {
  auto type = dyn_cast<triton::PointerType>(pointer.getType());
  auto bridge = pointer.getDefiningOp<UnrealizedConversionCastOp>();
  if (!type || !bridge || bridge.getInputs().size() != 1 ||
      bridge.getOutputs().size() != 1)
    return {};
  auto arg = dyn_cast<BlockArgument>(bridge.getInputs().front());
  if (!arg || !arg.getOwner()->isEntryBlock() ||
      !isa<triton::FuncOp>(arg.getOwner()->getParentOp()) ||
      arg.getType() != convertPointerType(type))
    return {};
  return arg;
}

FailureOr<Value> resolveMemoryPointerBase(const ptr::PtrInfo &info,
                                          ConversionPatternRewriter &rewriter) {
  Value sourceBase = info.base;
  if (auto cast = sourceBase.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (cast.getInputs().size() != 1 || cast.getOutputs().size() != 1)
      return failure();
    Value input = cast.getInputs().front();
    auto type = dyn_cast<triton::PointerType>(sourceBase.getType());
    if (!type)
      return failure();
    if (Value argument = getEntryMemRef(sourceBase))
      return argument;
    // A distributed pointer source contributes layout, not the allocation.
    auto tensor = dyn_cast<RankedTensorType>(input.getType());
    if (!tensor || tensor.getElementType() != type || !input.getDefiningOp() ||
        !isDistributedTypeCustomOp(input.getDefiningOp()))
      return failure();
    sourceBase = input;
  }
  Value base = rewriter.getRemappedValue(sourceBase);
  if (!base || !isa<MemRefType>(base.getType()))
    return failure();
  return base;
}

FailureOr<Value> resolveTemplateBase(const ptr::PtrInfo &info, Location loc,
                                     ConversionPatternRewriter &rewriter) {
  auto base = resolveMemoryPointerBase(info, rewriter);
  if (failed(base))
    return failure();
  auto type = cast<MemRefType>(base->getType());
  if (type.getRank() == 1)
    return *base;
  // Custom results carry the shape of the pointer tensor. Only collapse
  // a contiguous allocation. The consumer accounts for the offsets once.
  if (type.getRank() == 0 || !type.getLayout().isIdentity())
    return failure();
  ReassociationIndices axes;
  for (int64_t axis = 0; axis < type.getRank(); ++axis)
    axes.push_back(axis);
  return rewriter
      .create<memref::CollapseShapeOp>(loc, *base,
                                       ArrayRef<ReassociationIndices>(axes))
      .getResult();
}

OpFoldResult getMemoryViewOffset(Value view, Location loc, OpBuilder &builder) {
  if (auto cast = view.getDefiningOp<memref::ReinterpretCastOp>())
    return cast.getConstifiedMixedOffset();
  int64_t offset =
      cast<MemRefType>(view.getType()).getStridesAndOffset().second;
  if (!ShapedType::isDynamic(offset))
    return builder.getIndexAttr(offset);
  return builder.create<memref::ExtractStridedMetadataOp>(loc, view)
      .getOffset();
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
  OpFoldResult baseOffset = getMemoryViewOffset(base, loc, rewriter);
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
                                          ptr::PtrAnalysis &analysis,
                                          ConversionPatternRewriter &rewriter) {
  if (!isa<triton::PointerType>(getElementTypeOrSelf(pointer.getType()))) {
    if (isa<MemRefType>(converted.getType()))
      return converted;
    return failure();
  }
  auto result = analyzePointer(pointer, analysis);
  if (failed(result))
    return failure();
  const ptr::PtrInfo &info = *result;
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
    Value pointer, Value converted, ArrayRef<int32_t> checks, bool isAscend950,
    ptr::PtrAnalysis &analysis, ConversionPatternRewriter &rewriter) {
  auto unchanged = [&]() -> FailureOr<BoundaryCheckedPointer> {
    auto view =
        materializeMemoryPointer(pointer, converted, analysis, rewriter);
    if (failed(view))
      return failure();
    return BoundaryCheckedPointer{*view, {}};
  };
  // Ascend950 memory planning is sensitive to equivalent descriptor
  // expressions. Retain the legacy nonnegative coordinates for checked axes
  // while getMemoryBoundary keeps the original tile padding and lengths.
  auto make = pointer.getDefiningOp<triton::MakeTensorPtrOp>();
  if (checks.empty() || !make || !isAscend950)
    return unchanged();

  auto result = analyzePointer(pointer, analysis);
  if (failed(result))
    return unchanged();
  const ptr::PtrInfo &info = *result;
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
  const auto *base = analysis.findCached(info.block->descriptorBase);
  if (!base)
    return unchanged();
  const ptr::PtrInfo &baseInfo = *base;
  if (baseInfo.base != info.base || !baseInfo.hasScalarBase() ||
      baseInfo.block || !baseInfo.offsets.valueType.isIndex() ||
      !baseInfo.offsets.scalarOffset ||
      baseInfo.getElementType() != info.getElementType())
    return unchanged();

  SmallVector<Value> checkedCoordinates;
  for (int32_t axis : checks) {
    Value coordinate = rewriter.getRemappedValue(make.getOffsets()[axis]);
    // Keep GM and UB starts coupled for selected and loop-carried
    // coordinates. The original block may be detached during conversion.
    if (!coordinate || !coordinate.getType().isInteger(32) ||
        ptr::detail::isControlFlowDependent(coordinate))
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
                  const ptr::PtrInfo &info,
                  ConversionPatternRewriter &rewriter) {
  if (!info.block)
    return failure();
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

} // namespace mlir::triton::memory_access
