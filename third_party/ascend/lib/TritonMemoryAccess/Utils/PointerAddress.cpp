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

#include "TritonMemoryAccess/Utils/PointerAddress.h"
#include "Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/IRMapping.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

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

} // namespace mlir::triton
