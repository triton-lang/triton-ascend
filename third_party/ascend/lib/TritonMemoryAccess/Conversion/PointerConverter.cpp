/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Copyright (c) Microsoft Corporation.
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

#include "PointerConverter.h"
#include "Utils/DebugUtils.h"
#include "Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "llvm/ADT/TypeSwitch.h"

namespace PointerConverter {
using namespace mlir;
using namespace triton;

LogicalResult
BitcastConverter::matchAndRewrite(triton::BitcastOp op, OpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const {
  auto dstPtrTy = dyn_cast<triton::PointerType>(op.getType());
  if (!dstPtrTy || isa<ShapedType>(dstPtrTy.getPointeeType()))
    return failure();
  auto loc = op.getLoc();
  Value result;
  auto source = materializeMemoryPointer(op.getSrc(), adaptor.getSrc(),
                                         pointerInfos, rewriter);
  if (failed(source))
    return failure();
  Type element = dstPtrTy.getPointeeType();
  if (element.isInteger(1))
    element = rewriter.getI8Type();
  auto resultType = MemRefType::get({ShapedType::kDynamic}, element);
  // Bool and byte pointers lower to the same memref. Preserve its base so
  // downstream bufferization can trace views back to the kernel argument.
  // An offset-bearing source still needs its displacement in the address.
  if (source->getType() == resultType) {
    rewriter.replaceOp(op, *source);
    return success();
  }

  auto address = materializePointerAddress(*source, loc, rewriter);
  if (failed(address))
    return failure();
  result = createScalarPointerCast(rewriter, loc, resultType, *address);

  rewriter.replaceOp(op, result);
  return success();
}

bool hasScalarPointerResult(scf::IfOp op) {
  bool hasPointerResult = false;
  for (Type resultType : op.getResultTypes()) {
    auto pointerType = dyn_cast<triton::PointerType>(resultType);
    if (!pointerType)
      continue;
    if (isa<ShapedType>(pointerType.getPointeeType()))
      return false;
    hasPointerResult = true;
  }
  return hasPointerResult;
}

bool isScalarPointerSelect(arith::SelectOp op) {
  auto pointerType = dyn_cast<triton::PointerType>(op.getType());
  return pointerType && !isa<ShapedType>(pointerType.getPointeeType());
}

// Convert a scalar Triton pointer type to the canonical memref descriptor used
// by TritonTypeConverter. It is reconstructed only after a complete byte
// address has crossed control flow, so it needs no dynamic layout.
static FailureOr<MemRefType>
getScalarPointerCarrierType(Type originalType,
                            const TypeConverter &typeConverter) {
  auto pointerType = dyn_cast<triton::PointerType>(originalType);
  if (!pointerType || isa<ShapedType>(pointerType.getPointeeType()))
    return failure();

  Type convertedType = typeConverter.convertType(originalType);
  if (!convertedType)
    return failure();
  auto memrefType = dyn_cast<MemRefType>(convertedType);
  if (!memrefType)
    return failure();

  return memrefType;
}

static Type getIfResultCarrierType(Type originalType) {
  if (isa<triton::PointerType>(originalType))
    return IntegerType::get(originalType.getContext(), 64);

  // This converter exists only to carry scalar pointers as integer addresses.
  // Sibling results already have valid SSA types and must stay unchanged; using
  // the global type converter here would turn a tensor mask into a memref even
  // though its existing users still consume the tensor value.
  return originalType;
}

// Materialize a no-op-compatible memref cast to the common carrier. Returning
// failure for non-memref or incompatible values prevents the pointer transport
// pattern from silently changing element, shape, rank, or memory-space types.
static FailureOr<Value>
castToMemRefCarrier(Value value, MemRefType carrierType, Location loc,
                    ConversionPatternRewriter &rewriter) {
  if (value.getType() == carrierType)
    return value;

  auto sourceType = dyn_cast<MemRefType>(value.getType());
  if (!sourceType ||
      !memref::CastOp::areCastCompatible(sourceType, carrierType))
    return failure();

  return rewriter.create<memref::CastOp>(loc, carrierType, value).getResult();
}

// Dialect conversion may adapt a lane-local pointer descriptor such as
// `memref<1xT, strided<[1], offset: ?>>` to the canonical scalar-pointer
// carrier `memref<?xT>`. Address materialization must inspect the original
// descriptor: its dynamic layout offset is part of the represented address and
// cannot be recovered from the shape-only carrier type.
//
// Only unwrap a one-to-one memref materialization that preserves rank, element
// type, and memory space. Other unrealized casts may represent a real element
// or address-space conversion and must remain visible to their converters.

// Converts a memref descriptor into the complete byte address represented by
// that descriptor. extract_aligned_pointer_as_index yields the aligned buffer
// pointer; the descriptor's element offset must therefore be converted to
// bytes and added explicitly before the address crosses control flow.
LogicalResult
IfConverter::matchAndRewrite(scf::IfOp op, OpAdaptor adaptor,
                             ConversionPatternRewriter &rewriter) const {
  const TypeConverter *typeConverter = getTypeConverter();
  if (!typeConverter)
    return rewriter.notifyMatchFailure(op, "requires a type converter");
  if (!hasScalarPointerResult(op))
    return failure();
  if (!op->hasAttr(kScalarPointerCarrierBoundaryAttr))
    return rewriter.notifyMatchFailure(
        op, "scalar-pointer if is missing its carrier boundary marker");

  SmallVector<Type> convertedResultTypes;
  convertedResultTypes.reserve(op.getNumResults());
  for (Type resultType : op.getResultTypes()) {
    convertedResultTypes.push_back(getIfResultCarrierType(resultType));
  }

  auto newIfOp = rewriter.create<scf::IfOp>(op.getLoc(), convertedResultTypes,
                                            adaptor.getCondition(),
                                            /*withElseRegion=*/true);
  newIfOp->setAttrs(op->getAttrs());
  newIfOp->setAttr(kScalarPointerCarrierBoundaryAttr,
                   UnitAttr::get(rewriter.getContext()));

  // Move the original regions instead of cloning them. Besides preserving
  // side effects, this keeps nested operations in the conversion driver's
  // worklist so their operands are remapped normally.
  rewriter.eraseBlock(newIfOp.thenBlock());
  rewriter.eraseBlock(newIfOp.elseBlock());
  rewriter.inlineRegionBefore(op.getThenRegion(), newIfOp.getThenRegion(),
                              newIfOp.getThenRegion().end());
  rewriter.inlineRegionBefore(op.getElseRegion(), newIfOp.getElseRegion(),
                              newIfOp.getElseRegion().end());

  SmallVector<Value> replacementResults;
  replacementResults.reserve(op.getNumResults());
  rewriter.setInsertionPointAfter(newIfOp);
  for (auto [originalResultType, newResult] :
       llvm::zip(op.getResultTypes(), newIfOp.getResults())) {
    if (!isa<triton::PointerType>(originalResultType)) {
      replacementResults.push_back(newResult);
      continue;
    }
    FailureOr<MemRefType> resultType =
        getScalarPointerCarrierType(originalResultType, *typeConverter);
    if (failed(resultType))
      return rewriter.notifyMatchFailure(
          op, "could not reconstruct a scalar pointer result");
    replacementResults.push_back(
        createScalarPointerCast(rewriter, op.getLoc(), *resultType, newResult)
            .getResult());
  }
  rewriter.replaceOp(op, replacementResults);
  return success();
}

LogicalResult PointerSelectConverter::matchAndRewrite(
    arith::SelectOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  if (!isScalarPointerSelect(op))
    return failure();

  const TypeConverter *typeConverter = getTypeConverter();
  if (!typeConverter)
    return rewriter.notifyMatchFailure(op, "requires a type converter");

  FailureOr<MemRefType> resultType =
      getScalarPointerCarrierType(op.getType(), *typeConverter);
  if (failed(resultType))
    return rewriter.notifyMatchFailure(
        op, "could not build a scalar pointer memref carrier");

  auto truePointer = materializeMemoryPointer(
      op.getTrueValue(), adaptor.getTrueValue(), pointerInfos, rewriter);
  auto falsePointer = materializeMemoryPointer(
      op.getFalseValue(), adaptor.getFalseValue(), pointerInfos, rewriter);
  if (failed(truePointer) || failed(falsePointer))
    return failure();
  FailureOr<Value> trueAddress =
      materializePointerAddress(*truePointer, op.getLoc(), rewriter);
  FailureOr<Value> falseAddress =
      materializePointerAddress(*falsePointer, op.getLoc(), rewriter);
  if (failed(trueAddress) || failed(falseAddress))
    return rewriter.notifyMatchFailure(
        op, "selected pointer values have no complete integer address");

  auto selectedAddress = rewriter.create<arith::SelectOp>(
      op.getLoc(), rewriter.getI64Type(), adaptor.getCondition(), *trueAddress,
      *falseAddress);
  selectedAddress->setAttrs(op->getAttrs());
  auto pointerCast = createScalarPointerCast(rewriter, op.getLoc(), *resultType,
                                             selectedAddress.getResult());
  rewriter.replaceOp(op, pointerCast.getResult());
  return success();
}

LogicalResult
YieldConverter::matchAndRewrite(scf::YieldOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
  auto parentIf = dyn_cast<scf::IfOp>(op->getParentOp());
  if (!parentIf || !parentIf->hasAttr(kScalarPointerCarrierBoundaryAttr))
    return failure();

  SmallVector<Value> convertedOperands(adaptor.getOperands());

  if (parentIf.getNumResults() != convertedOperands.size())
    return rewriter.notifyMatchFailure(op, "yield/result arity does not match");

  for (auto [index, targetType] : llvm::enumerate(parentIf.getResultTypes())) {
    Value &operand = convertedOperands[index];
    if (operand.getType() == targetType)
      continue;

    if (targetType.isInteger(64) &&
        (isa<MemRefType>(operand.getType()) ||
         isa<triton::PointerType>(op.getOperand(index).getType()))) {
      auto pointer = materializeMemoryPointer(op.getOperand(index), operand,
                                              pointerInfos, rewriter);
      if (failed(pointer))
        return failure();
      FailureOr<Value> address =
          materializePointerAddress(*pointer, op.getLoc(), rewriter);
      if (failed(address))
        return rewriter.notifyMatchFailure(
            op, "could not materialize a yielded pointer address");
      operand = *address;
      continue;
    }
    auto targetMemrefType = dyn_cast<MemRefType>(targetType);
    if (!targetMemrefType)
      return rewriter.notifyMatchFailure(
          op, "converted yield operand is incompatible with if result");

    FailureOr<Value> casted =
        castToMemRefCarrier(operand, targetMemrefType, op.getLoc(), rewriter);
    if (failed(casted))
      return rewriter.notifyMatchFailure(
          op, "converted yield operand is incompatible with if result");
    operand = *casted;
  }

  rewriter.replaceOpWithNewOp<scf::YieldOp>(op, convertedOperands);
  return success();
}

/*
 * Move tt.bitcast to a previous location if tt.bitcast is not directly
 * applied on function arguments
 */
LogicalResult
BitcastCanonicalizer::matchAndRewrite(triton::BitcastOp bitcastOp,
                                      PatternRewriter &rewriter) const {
  Value castSrc = bitcastOp.getSrc();
  Value castRes = bitcastOp.getResult();
  Type castSrcTy = castSrc.getType();
  Type castSrcPtrTy = isa<ShapedType>(castSrcTy)
                          ? cast<ShapedType>(castSrcTy).getElementType()
                          : castSrcTy;
  if (!isa<triton::PointerType>(castSrcPtrTy))
    return failure();

  auto origBitwidth = getPointeeBitWidth(castSrc.getType());
  auto castBitwidth = getPointeeBitWidth(castRes.getType());

  if (origBitwidth == 1)
    origBitwidth = 8;
  if (castBitwidth == 1)
    castBitwidth = 8;
  if (origBitwidth != castBitwidth)
    return rewriter.notifyMatchFailure(
        bitcastOp,
        "moving a pointer bitcast across addptr requires equal storage widths");

  Operation *beforeCastOp = castSrc.getDefiningOp();
  if (beforeCastOp == nullptr) {
    return failure();
  }

  auto newRes =
      TypeSwitch<Operation *, FailureOr<Operation *>>(beforeCastOp)
          // before: addptr - bitcast - load/store
          // after: bitcast - addptr - load/store
          .Case<triton::AddPtrOp>([&](triton::AddPtrOp addptrOp) {
            auto newCastOp = rewriter.create<triton::BitcastOp>(
                bitcastOp.getLoc(), castRes.getType(), addptrOp.getPtr());
            return rewriter.create<triton::AddPtrOp>(
                bitcastOp.getLoc(), castRes.getType(), newCastOp.getResult(),
                addptrOp.getOffset());
          })
          .Case<triton::SplatOp>([&](triton::SplatOp splatOp) {
            Type newCastSrcTy =
                cast<RankedTensorType>(castRes.getType()).getElementType();

            Value splatSrc = splatOp.getSrc();
            Type splatSrcTy = splatSrc.getType();
            if (auto splatSrcTensorTy = dyn_cast<RankedTensorType>(splatSrcTy))
              newCastSrcTy =
                  splatSrcTensorTy.cloneWith(std::nullopt, newCastSrcTy);
            auto newCastOp = rewriter.create<triton::BitcastOp>(
                bitcastOp.getLoc(), newCastSrcTy, splatSrc);
            return rewriter.create<triton::SplatOp>(
                bitcastOp.getLoc(), castRes.getType(), newCastOp);
          })
          // before: bitcast - bitcast
          // after(fusion optimization): bitcast
          .Case<triton::BitcastOp>([&](triton::BitcastOp prevCastOp) {
            return rewriter.create<triton::BitcastOp>(
                bitcastOp.getLoc(), castRes.getType(), prevCastOp.getSrc());
          })
          .Default([&](Operation *op) {
            return rewriter.notifyMatchFailure(bitcastOp,
                                               "Unknown bitcast pattern");
          });
  if (succeeded(newRes)) {
    // Preserve debug location in case beforeCastOp is erased below.
    insertDebugNop(beforeCastOp->getLoc(), rewriter);
    rewriter.replaceOp(bitcastOp, newRes.value());
    if (beforeCastOp->use_empty()) {
      rewriter.eraseOp(beforeCastOp);
    }
    return success();
  }
  return failure();
}

LogicalResult
IntToPtrConverter::matchAndRewrite(triton::IntToPtrOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter) const {
  if (isa<RankedTensorType>(op.getType()) &&
      getElementTypeOrSelf(adaptor.getSrc().getType()).isInteger(64)) {
    rewriter.replaceOp(op, adaptor.getSrc());
    return success();
  }
  auto pointerType = dyn_cast<triton::PointerType>(op.getType());
  if (!pointerType || isa<ShapedType>(pointerType.getPointeeType()))
    return rewriter.notifyMatchFailure(
        op, "only scalar pointer reconstruction is supported");

  const TypeConverter *typeConverter = getTypeConverter();
  if (!typeConverter)
    return rewriter.notifyMatchFailure(op, "requires a type converter");
  auto resultType =
      dyn_cast<MemRefType>(typeConverter->convertType(op.getType()));
  if (!resultType)
    return rewriter.notifyMatchFailure(
        op, "pointer result did not convert to a memref type");

  // Rebuild the memref only after the integer address has crossed control
  // flow. Selecting an i64 address is a pure SSA operation and avoids the
  // backend interpreting a memref-valued merge as a GM-to-UB copy.
  auto pointerCast = createScalarPointerCast(rewriter, op.getLoc(), resultType,
                                             adaptor.getSrc());
  rewriter.replaceOp(op, pointerCast.getResult());
  return success();
}

LogicalResult
PtrToIntConverter::matchAndRewrite(triton::PtrToIntOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter) const {
  Value pointer = adaptor.getSrc();
  if (isa<RankedTensorType>(op.getType()) &&
      pointer.getType() == op.getType()) {
    rewriter.replaceOp(op, pointer);
    return success();
  }
  auto materialized =
      materializeMemoryPointer(op.getSrc(), pointer, pointerInfos, rewriter);
  if (failed(materialized))
    return failure();
  pointer = *materialized;
  FailureOr<Value> address =
      materializePointerAddress(pointer, op.getLoc(), rewriter);
  if (failed(address)) {
    return rewriter.notifyMatchFailure(op, "input is not a memref type");
  }

  rewriter.replaceOp(op, *address);
  return success();
}

} // namespace PointerConverter
