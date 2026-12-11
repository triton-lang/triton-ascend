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

#include "TritonMemoryAccess/Conversion/MemoryPointer.h"
#include "TritonControlFlowOpt/ControlFlowRewrite.h"
#include "TritonMemoryAccess/Analysis/PtrAnalysis.h"
#include "TritonMemoryAccess/Utils/PtrAnalysisUtils.h"
#include "Utils/Utils.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <iterator>
#include <limits>
#include <tuple>

using namespace mlir;
namespace mlir::triton {
FailureOr<Value> PointerAddressBuilder::get(Value pointer) {
  if (Value known = addresses.lookup(pointer))
    return known;
  auto type = dyn_cast<PointerType>(getElementTypeOrSelf(pointer.getType()));
  if (!type || isa<ShapedType>(type.getPointeeType()))
    return failure();

  auto address = build(pointer, type.getPointeeType());
  if (succeeded(address))
    addresses[pointer] = *address;
  return address;
}

Type PointerAddressBuilder::addressType(Value value) const {
  if (auto tensor = dyn_cast<RankedTensorType>(value.getType()))
    return tensor.clone(builder.getI64Type());
  return builder.getI64Type();
}

Value PointerAddressBuilder::splatLike(Value value, Type type, Location loc) {
  if (value.getType() == type)
    return value;
  return builder.create<SplatOp>(loc, type, value);
}

FailureOr<Value> PointerAddressBuilder::addOffset(Value base, Value offset,
                                                  Type pointee, Type resultType,
                                                  Location loc) {
  int64_t bytes;
  if (pointee.isIntOrFloat())
    bytes = (pointee.getIntOrFloatBitWidth() + 7) / 8;
  else if (isa<PointerType>(pointee))
    bytes = 8;
  else
    return failure();

  if (offset.getType() != resultType)
    offset = builder.create<arith::ExtSIOp>(loc, resultType, offset);
  if (bytes != 1) {
    Value scale = builder.create<arith::ConstantIntOp>(loc, bytes, 64);
    offset = builder.create<arith::MulIOp>(loc, offset,
                                           splatLike(scale, resultType, loc));
  }
  return builder
      .create<arith::AddIOp>(loc, splatLike(base, resultType, loc), offset)
      .getResult();
}

FailureOr<Value> PointerAddressBuilder::mapLanes(OpResult result) {
  Operation *op = result.getOwner();
  IRMapping mapping;
  for (Value operand : op->getOperands()) {
    if (!isa<PointerType>(getElementTypeOrSelf(operand.getType())))
      continue;
    auto address = get(operand);
    if (failed(address))
      return failure();
    mapping.map(operand, *address);
  }
  Operation *copy = builder.clone(*op, mapping);
  for (auto [original, address] :
       llvm::zip(op->getResults(), copy->getResults())) {
    address.setType(addressType(original));
    addresses[original] = address;
  }
  return copy->getResult(result.getResultNumber());
}

FailureOr<Value> PointerAddressBuilder::build(Value pointer, Type pointee) {
  Location loc = pointer.getLoc();
  Type type = addressType(pointer);
  if (auto cast = pointer.getDefiningOp<IntToPtrOp>())
    return cast.getSrc();
  if (auto cast = pointer.getDefiningOp<BitcastOp>())
    return get(cast.getSrc());
  if (auto add = pointer.getDefiningOp<AddPtrOp>()) {
    auto address = get(add.getPtr());
    if (failed(address))
      return failure();
    return addOffset(*address, add.getOffset(), pointee, type, loc);
  }

  Operation *op = pointer.getDefiningOp();
  if (op && isa<SplatOp, UnsplatOp, BroadcastOp, ExpandDimsOp, ReshapeOp,
                TransOp, CatOp, JoinOp, SplitOp, GatherOp, arith::SelectOp,
                tensor::ExtractOp, tensor::InsertOp, tensor::ExtractSliceOp,
                tensor::InsertSliceOp, tensor::CastOp, tensor::CollapseShapeOp,
                tensor::ExpandShapeOp, tensor::FromElementsOp>(op))
    return mapLanes(cast<OpResult>(pointer));

  if (!isa<RankedTensorType>(pointer.getType()) || isa<BlockArgument>(pointer))
    return builder.create<PtrToIntOp>(loc, type, pointer).getResult();
  return failure();
}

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
  while (auto cast = value.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (cast.getInputs().size() != 1 ||
        !isa<MemRefType>(cast.getInputs()[0].getType()))
      break;
    value = cast.getInputs()[0];
  }
  auto memrefType = dyn_cast<MemRefType>(value.getType());
  if (!memrefType)
    return failure();
  Type elementType = memrefType.getElementType();
  if (!elementType.isIntOrFloat())
    return failure();

  // A canonical scalar PointerCast already stores the complete byte address
  // that IntToPtr received. Extracting its aligned pointer immediately and
  // casting it back to i64 is an identity round trip. In current failing
  // kernels this chain also survives into InjectSync, so folding it keeps a
  // redundant region-local form out of the backend. Only fold the canonical
  // one-dimensional carrier; descriptors with a non-zero offset or a non-unit
  // stride still require the general address materialization below.
  if (auto pointerCast = value.getDefiningOp<hivm::PointerCastOp>();
      pointerCast && pointerCast->hasAttr(kScalarPointerCarrierAttr)) {
    auto [strides, offset] = memrefType.getStridesAndOffset();
    if (pointerCast.getAddrs().size() == 1 && memrefType.getRank() == 1 &&
        offset == 0 && strides.size() == 1 && strides.front() == 1) {
      Value address = pointerCast.getAddrs().front();
      if (address.getType().isInteger(64))
        return address;
      if (address.getType().isIndex())
        return rewriter
            .create<arith::IndexCastOp>(loc, rewriter.getI64Type(), address)
            .getResult();
    }
  }

  // reinterpret_cast retains the underlying aligned pointer and supplies its
  // own absolute element offset, even when its source is another view.
  Value base = value;
  OpFoldResult offset;
  if (auto view = value.getDefiningOp<memref::ReinterpretCastOp>()) {
    offset = view.getMixedOffsets().front();
    while (auto sourceView = base.getDefiningOp<memref::ReinterpretCastOp>())
      base = sourceView.getSource();
  } else {
    int64_t staticOffset = memrefType.getStridesAndOffset().second;
    if (ShapedType::isDynamic(staticOffset))
      offset = rewriter.create<memref::ExtractStridedMetadataOp>(loc, value)
                   .getOffset();
    else
      offset = rewriter.getIndexAttr(staticOffset);
  }

  Value address =
      rewriter.create<memref::ExtractAlignedPointerAsIndexOp>(loc, base);
  if (!isConstantIntValue(offset, 0)) {
    Value elementOffset =
        getValueOrCreateConstantIndexOp(rewriter, loc, offset);
    int64_t elementBytes = (elementType.getIntOrFloatBitWidth() + 7) / 8;
    Value scale = rewriter.create<arith::ConstantIndexOp>(loc, elementBytes);
    Value bytes =
        rewriter.createOrFold<arith::MulIOp>(loc, elementOffset, scale);
    address = rewriter.createOrFold<arith::AddIOp>(loc, address, bytes);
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

// CFO owns these qualitative proofs. Import them at the consumer boundary;
// obtain numerical origins/strides from the current complete offset SSA.
// The public analysis remains independent of conversion-pass attributes.
static LogicalResult importPointerDescriptorFacts(Operation *root,
                                                  ptr::PtrAnalysis &analysis) {
  SmallVector<triton::AddPtrOp> rebuilds;
  root->walk([&](triton::AddPtrOp op) {
    if (op->hasAttr(controlflow::kPointerDescriptorStructuredAxesAttr))
      rebuilds.push_back(op);
  });
  SmallVector<std::pair<Value, ptr::PtrInfo>, 0> known;
  OpBuilder &builder = analysis.getBuilder();
  OpBuilder::InsertionGuard guard(builder);
  for (auto rebuild : rebuilds) {
    auto axes = rebuild->getAttrOfType<DenseI32ArrayAttr>(
        controlflow::kPointerDescriptorStructuredAxesAttr);
    auto type = dyn_cast<RankedTensorType>(rebuild.getOffset().getType());
    // These proofs describe the offset independently of the pointer base.
    // CFO also rebuilds pointers with a different base in each lane.
    if (!rebuild->hasAttr(controlflow::kPointerDescriptorRebuildAttr) ||
        !axes || !type || !type.hasStaticShape() ||
        axes.size() != type.getRank() ||
        llvm::any_of(axes.asArrayRef(),
                     [](int32_t axis) { return axis != 0 && axis != 1; }))
      return rebuild.emitError("invalid pointer descriptor axis handoff");
    if (auto form =
            rebuild->getAttr(controlflow::kPointerDescriptorOffsetFormAttr)) {
      auto name = dyn_cast<StringAttr>(form);
      if (!name || name.getValue() != controlflow::kStrided1DOffsetForm ||
          type.getRank() != 1 || axes[0] != 1)
        return rebuild.emitError("invalid pointer descriptor offset form");
    }
    auto info = analysis.analyze(rebuild.getOffset());
    if (failed(info))
      return failure();
    bool needsProof =
        llvm::any_of(llvm::enumerate(axes.asArrayRef()), [&](auto axis) {
          return axis.value() == 1 && info->offsets.axes[axis.index()].kind ==
                                          ptr::AxisKind::Unknown;
        });
    if (!needsProof)
      continue;
    // The imported key can have users before this rebuild or in sibling
    // regions. Its sampled fields must be available to all of those users.
    builder.setInsertionPointAfterValue(rebuild.getOffset());
    SmallVector<Value> indices(
        type.getRank(),
        builder.create<arith::ConstantIndexOp>(rebuild.getLoc(), 0));
    auto sample = [&]() -> Value {
      Value value = builder.create<tensor::ExtractOp>(
          rebuild.getLoc(), rebuild.getOffset(), indices);
      return *castIntegerLike(builder, rebuild.getLoc(), value,
                              builder.getIndexType());
    };
    Value origin = sample();
    info->offsets.scalarOffset = origin;
    for (auto [dim, proved] : llvm::enumerate(axes.asArrayRef())) {
      if (!proved || info->offsets.axes[dim].kind != ptr::AxisKind::Unknown)
        continue;
      if (type.getDimSize(dim) == 1) {
        info->offsets.axes[dim] = {ptr::AxisKind::Invariant,
                                   builder.getIndexAttr(0)};
        continue;
      }
      Value zero = indices[dim];
      indices[dim] =
          builder.create<arith::ConstantIndexOp>(rebuild.getLoc(), 1);
      Value stride =
          builder.create<arith::SubIOp>(rebuild.getLoc(), sample(), origin);
      indices[dim] = zero;
      info->offsets.axes[dim] = {ptr::AxisKind::Structured, stride};
    }
    known.emplace_back(rebuild.getOffset(), *info);
  }
  if (failed(analysis.reset(known)))
    return failure();
  SmallVector<Operation *> customOps;
  root->walk([&](Operation *op) {
    if (isDistributedTypeCustomOp(op))
      customOps.push_back(op);
  });
  for (Operation *op : customOps) {
    auto sources = op->getAttrOfType<DenseI32ArrayAttr>(
        ConverterUtils::customSrcPtrIndexAttrName);
    if (!sources)
      continue;
    for (auto result : op->getResults()) {
      auto type = dyn_cast<RankedTensorType>(result.getType());
      if (!type || !isa<triton::PointerType>(type.getElementType()))
        continue;
      unsigned index = result.getResultNumber();
      if (index >= sources.size() || sources[index] < 0 ||
          sources[index] >= op->getNumOperands())
        return op->emitError("invalid custom pointer layout source");
      auto layout = analysis.analyze(op->getOperand(sources[index]));
      if (failed(layout) || !layout->hasScalarBase() || layout->block ||
          layout->offsets.getShape() != type.getShape())
        return op->emitError(
            "custom pointer result requires a compatible scalar-base layout");
      // A distributed custom result is converted to one memref allocation.
      // This explicit type bridge names that allocation; SrcPtrIndex
      // contributes its layout, never the input allocation's address.
      Value base;
      for (Operation *user : result.getUsers()) {
        if (auto cast = dyn_cast<UnrealizedConversionCastOp>(user);
            cast && cast.getInputs().size() == 1 &&
            cast.getOutputs().size() == 1 &&
            cast.getOutputs()[0].getType() == type.getElementType()) {
          base = cast.getOutputs()[0];
          break;
        }
      }
      if (!base) {
        builder.setInsertionPointAfter(op);
        base = builder
                   .create<UnrealizedConversionCastOp>(
                       op->getLoc(), type.getElementType(), result)
                   .getResult(0);
      }
      layout->base = base;
      if (failed(analysis.setInfo(result, *layout)))
        return failure();
    }
  }
  return success();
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
    if (auto cast = value.getDefiningOp<triton::BitcastOp>();
        failed(info) && cast) {
      // A missed layout may still use the exact byte address. A statically
      // misaligned widening cast has already been diagnosed by the analysis.
      unsigned src =
          ptr::detail::getPointeeStorageWidth(cast.getSrc().getType());
      unsigned dst = ptr::detail::getPointeeStorageWidth(cast.getType());
      if (src && dst > src) {
        auto source = analysis.analyze(cast.getSrc());
        if (succeeded(source) &&
            ptr::detail::findNondivisibleOffset(source->offsets, dst / src))
          return failure();
      }
    }
    // A pointer with no decomposition still carries its own exact byte address.
    if (failed(info))
      info = ptr::detail::buildPointerInfo(value, builder);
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

bool hasStructuredMemoryPointer(Value pointer,
                                const MemoryPointerInfos &infos) {
  auto found = infos.find(pointer);
  return found != infos.end() && found->second.hasScalarBase() &&
         found->second.offsets.hasStructuredForm();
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
