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

#include "PointerConversion.h"
#include "../PointerBoundary.h"
#include "MemoryView.h"
#include "TritonMemoryAccess/Analysis/PtrAnalysis.h"
#include "TritonMemoryAccess/Utils/PointerAddress.h"
#include "Utils/Utils.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"

namespace mlir::triton::memory_access {

static Type normalizeMemoryElementType(Type elementType, MLIRContext *context) {
  if (isa<triton::PointerType>(elementType))
    return IntegerType::get(context, 64);
  if (auto intType = dyn_cast<IntegerType>(elementType);
      intType && intType.getWidth() == 1)
    return IntegerType::get(context, 8);
  return elementType;
}

MemRefType convertPointerType(triton::PointerType pointerType) {
  if (auto tile = dyn_cast<RankedTensorType>(pointerType.getPointeeType())) {
    // A block pointer crossing a function boundary retains its physical
    // strides and displacement, including noncontiguous views.
    SmallVector<int64_t> strides(tile.getRank(), ShapedType::kDynamic);
    return MemRefType::get(
        tile.getShape(),
        normalizeMemoryElementType(tile.getElementType(), tile.getContext()),
        StridedLayoutAttr::get(tile.getContext(), ShapedType::kDynamic,
                               strides));
  }
  Type elementType = normalizeMemoryElementType(pointerType.getPointeeType(),
                                                pointerType.getContext());
  return MemRefType::get({ShapedType::kDynamic}, elementType);
}

MemoryTypeConverter::MemoryTypeConverter() {
  addConversion([](Type type) { return type; });
  // Materialize the source type only for existing TTIR uses of an entry
  // argument. No offset or allocated extent is implied by this bridge.
  addSourceMaterialization(
      [](OpBuilder &b, Type type, ValueRange inputs, Location loc) -> Value {
        if (inputs.size() != 1)
          return {};
        Value input = inputs.front();
        if (auto pointer = dyn_cast<triton::PointerType>(type);
            pointer && convertPointerType(pointer) == input.getType())
          return b.create<UnrealizedConversionCastOp>(loc, type, input)
              .getResult(0);
        if (auto tensor = dyn_cast<RankedTensorType>(type);
            tensor && isa<triton::PointerType>(tensor.getElementType()) &&
            tensor.clone(b.getI64Type()) == input.getType())
          return b.create<triton::IntToPtrOp>(loc, type, input);
        return {};
      });

  addConversion([](triton::PointerType pointerType) {
    return convertPointerType(pointerType);
  });

  addConversion([](TensorType tensorType) -> Type {
    auto pointerType =
        dyn_cast<triton::PointerType>(tensorType.getElementType());
    if (!pointerType)
      return tensorType;
    return tensorType.clone(IntegerType::get(tensorType.getContext(), 64));
  });
}

bool isScalarPointerSelect(arith::SelectOp op) {
  auto pointerType = dyn_cast<triton::PointerType>(op.getType());
  return pointerType && !isa<ShapedType>(pointerType.getPointeeType());
}

// A returned tensor of pointers crosses the ABI as a tensor of byte addresses.
// Replace the operand before conversion so the normal SSA use tracks remaps.
LogicalResult preparePointerReturns(ModuleOp module) {
  auto walk = module.walk([&](triton::ReturnOp ret) {
    OpBuilder builder(ret);
    PointerAddressBuilder addresses(builder);
    for (OpOperand &operand : ret->getOpOperands()) {
      Value v = operand.get();
      if (!isa<RankedTensorType>(v.getType()) ||
          !containsTritonPointer(v.getType()))
        continue;
      auto address = addresses.get(v);
      if (failed(address)) {
        ret.emitError("cannot materialize returned pointer tensor");
        return WalkResult::interrupt();
      }
      operand.set(*address);
    }
    return WalkResult::advance();
  });
  return failure(walk.wasInterrupted());
}

// Distributed custom operations expose source pointers outside the ordinary
// TTIR address graph. All other facts follow directly from the numeric SSA.
LogicalResult bindCustomPointerSources(Operation *root,
                                       ptr::PtrAnalysis &analysis) {
  OpBuilder &builder = analysis.getBuilder();
  OpBuilder::InsertionGuard guard(builder);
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
      ptr::PtrAnalysis::FailureKind reason;
      auto layout =
          analysis.analyzeForAccess(op->getOperand(sources[index]), reason);
      if (reason == ptr::PtrAnalysis::FailureKind::Invalid)
        return failure();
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

namespace {
// Convert a scalar-pointer select into a select over complete integer addresses
// and reconstruct one memref after the selection. This handles both BlockPtr
// bases and ordinary scalar pointers without asking the backend to merge two
// memory objects.
//
// Example:
//   %base = arith.select %cond, %lhs, %rhs : !tt.ptr<f32>
//   %ptr = tt.make_tensor_ptr %base, ...
// becomes:
//   %lhs_addr = memref.extract_aligned_pointer_as_index %lhs
//   %rhs_addr = memref.extract_aligned_pointer_as_index %rhs
//   %selected_addr = arith.select %cond, %lhs_addr, %rhs_addr : i64
//   %base = hivm.pointer_cast %selected_addr : i64 to memref<?xf32>
class PointerSelectConverter : public OpConversionPattern<arith::SelectOp> {
public:
  PointerSelectConverter(const TypeConverter &converter, MLIRContext *context,
                         ptr::PtrAnalysis &analysis,
                         PatternBenefit benefit = PatternBenefit(1))
      : OpConversionPattern<arith::SelectOp>(converter, context, benefit),
        analysis(analysis) {}

  LogicalResult
  matchAndRewrite(arith::SelectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  ptr::PtrAnalysis &analysis;
};

class PtrToIntConverter : public OpConversionPattern<triton::PtrToIntOp> {
public:
  PtrToIntConverter(MLIRContext *context, ptr::PtrAnalysis &analysis,
                    PatternBenefit benefit = PatternBenefit(1))
      : OpConversionPattern<triton::PtrToIntOp>(context, benefit),
        analysis(analysis) {}

  LogicalResult
  matchAndRewrite(triton::PtrToIntOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  ptr::PtrAnalysis &analysis;
};

class IntToPtrConverter : public OpConversionPattern<triton::IntToPtrOp> {
public:
  using OpConversionPattern<triton::IntToPtrOp>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(triton::IntToPtrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;
};

class BitcastConverter : public OpConversionPattern<triton::BitcastOp> {
public:
  BitcastConverter(const TypeConverter &converter, MLIRContext *context,
                   ptr::PtrAnalysis &analysis,
                   PatternBenefit benefit = PatternBenefit(1))
      : OpConversionPattern<triton::BitcastOp>(converter, context, benefit),
        analysis(analysis) {}

  LogicalResult
  matchAndRewrite(triton::BitcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  ptr::PtrAnalysis &analysis;
};

LogicalResult
BitcastConverter::matchAndRewrite(triton::BitcastOp op, OpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const {
  auto dstPtrTy = dyn_cast<triton::PointerType>(op.getType());
  if (!dstPtrTy || isa<ShapedType>(dstPtrTy.getPointeeType()))
    return failure();
  auto loc = op.getLoc();
  Value result;
  auto source = materializeMemoryPointer(op.getSrc(), adaptor.getSrc(),
                                         analysis, rewriter);
  if (failed(source))
    return failure();
  // Use the physical representation from the pointer ABI, including
  // i64 storage for a slot containing another pointer.
  auto resultType = dyn_cast_if_present<MemRefType>(
      getTypeConverter()->convertType(dstPtrTy));
  if (!resultType)
    return failure();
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

LogicalResult PointerSelectConverter::matchAndRewrite(
    arith::SelectOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  if (!isScalarPointerSelect(op))
    return failure();

  const TypeConverter *typeConverter = getTypeConverter();
  if (!typeConverter)
    return rewriter.notifyMatchFailure(op, "requires a type converter");

  auto resultType =
      dyn_cast_if_present<MemRefType>(typeConverter->convertType(op.getType()));
  if (!resultType)
    return rewriter.notifyMatchFailure(
        op, "could not build a scalar pointer memref carrier");

  auto truePointer = materializeMemoryPointer(
      op.getTrueValue(), adaptor.getTrueValue(), analysis, rewriter);
  auto falsePointer = materializeMemoryPointer(
      op.getFalseValue(), adaptor.getFalseValue(), analysis, rewriter);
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
  auto pointerCast = createScalarPointerCast(rewriter, op.getLoc(), resultType,
                                             selectedAddress.getResult());
  rewriter.replaceOp(op, pointerCast.getResult());
  return success();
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
      materializeMemoryPointer(op.getSrc(), pointer, analysis, rewriter);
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

class ConvertPointerMark final
    : public OpConversionPattern<annotation::MarkOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(annotation::MarkOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> operands(adaptor.getOperands());
    for (auto [i, source] : llvm::enumerate(op->getOperands()))
      if (Value entry = getEntryMemRef(source))
        operands[i] = entry;
    rewriter.modifyOpInPlace(op, [&] { op->setOperands(operands); });
    return success();
  }
};

// Custom results retain their own converted address; SrcPtrIndex supplies
// layout facts only. Inputs are materialized at this memory boundary.
template <typename CustomOpT>
class StructuredCustomOpConverter : public OpConversionPattern<CustomOpT> {
public:
  StructuredCustomOpConverter(MLIRContext *context, ptr::PtrAnalysis &analysis)
      : OpConversionPattern<CustomOpT>(context), analysis(analysis) {}
  LogicalResult
  matchAndRewrite(CustomOpT op, typename CustomOpT::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> inputs, outputs;
    auto isPointer = [](Type type) {
      if (auto tensor = dyn_cast<RankedTensorType>(type))
        type = tensor.getElementType();
      return isa<triton::PointerType>(type);
    };
    auto convertOperands = [&](ValueRange originalValues,
                               ValueRange convertedValues,
                               SmallVectorImpl<Value> &results) {
      for (auto [original, converted] :
           llvm::zip_equal(originalValues, convertedValues)) {
        if (isPointer(original.getType())) {
          auto value =
              materializeMemoryPointer(original, converted, analysis, rewriter);
          if (failed(value))
            return failure();
          results.push_back(*value);
        } else {
          results.push_back(converted);
        }
      }
      return success();
    };
    SmallVector<Value> tempBuffers;
    if (failed(convertOperands(op.getInputs(), adaptor.getInputs(), inputs)) ||
        failed(convertOperands(op.getTempBuffers(), adaptor.getTempBuffers(),
                               tempBuffers)))
      return failure();
    bool distributed = isDistributedTypeCustomOp(op);
    for (auto [original, converted] :
         llvm::zip_equal(op.getOutputs(), adaptor.getOutputs())) {
      auto tensor = dyn_cast<RankedTensorType>(original.getType());
      if (distributed && tensor &&
          isa<triton::PointerType>(tensor.getElementType()))
        continue;
      if (isPointer(original.getType())) {
        auto value =
            materializeMemoryPointer(original, converted, analysis, rewriter);
        if (failed(value))
          return failure();
        outputs.push_back(*value);
      } else {
        outputs.push_back(converted);
      }
    }
    SmallVector<Type> types;
    for (Type type : op->getResultTypes()) {
      if (auto pointer = dyn_cast<triton::PointerType>(type))
        type =
            MemRefType::get({ShapedType::kDynamic}, pointer.getPointeeType());
      else if (auto tensor = dyn_cast<RankedTensorType>(type)) {
        if (auto pointer =
                dyn_cast<triton::PointerType>(tensor.getElementType()))
          type = MemRefType::get(tensor.getShape(), pointer.getPointeeType());
      }
      types.push_back(type);
    }
    CustomOpT replacement;
    if constexpr (std::is_same_v<CustomOpT, hivm::CustomMacroOp>)
      replacement = rewriter.create<CustomOpT>(op.getLoc(), types, op.getName(),
                                               inputs, outputs, tempBuffers,
                                               adaptor.getSyncRelatedArgs());
    else
      replacement = rewriter.create<CustomOpT>(op.getLoc(), types, op.getName(),
                                               inputs, outputs, tempBuffers);
    auto segments = replacement->getAttr("operandSegmentSizes");
    replacement->setAttrs(op->getAttrs());
    replacement->setAttr("operandSegmentSizes", segments);
    rewriter.replaceOp(op, replacement.getResults());
    return success();
  }

private:
  ptr::PtrAnalysis &analysis;
};

struct ReturnPointerValues final : OpConversionPattern<triton::ReturnOp> {
  ReturnPointerValues(const TypeConverter &types, MLIRContext *ctx,
                      ptr::PtrAnalysis &analysis)
      : OpConversionPattern(types, ctx), analysis(analysis) {}

  LogicalResult matchAndRewrite(triton::ReturnOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rw) const override {
    SmallVector<Value> results;
    for (OpOperand &operand : op->getOpOperands()) {
      Value source = operand.get();
      Value mapped = adaptor.getOperands()[operand.getOperandNumber()];
      if (auto ptr = dyn_cast<triton::PointerType>(source.getType())) {
        auto target = cast<MemRefType>(getTypeConverter()->convertType(ptr));
        if (Value entry = getEntryMemRef(source)) {
          results.push_back(entry);
          continue;
        }
        auto view = materializeMemoryPointer(source, mapped, analysis, rw);
        if (failed(view))
          return failure();
        mapped = *view;
        if (mapped.getType() != target) {
          if (isa<RankedTensorType>(ptr.getPointeeType()))
            mapped = rw.create<memref::CastOp>(op.getLoc(), target, mapped);
          else {
            auto address = materializePointerAddress(mapped, op.getLoc(), rw);
            if (failed(address))
              return failure();
            mapped = createScalarPointerCast(rw, op.getLoc(), target, *address);
          }
        }
      }
      if (!mapped)
        return failure();
      results.push_back(mapped);
    }
    rw.replaceOpWithNewOp<triton::ReturnOp>(op, results);
    return success();
  }

  ptr::PtrAnalysis &analysis;
};
} // namespace

void populatePointerConversionPatterns(RewritePatternSet &patterns,
                                       const TypeConverter &converter,
                                       ptr::PtrAnalysis &analysis) {
  MLIRContext *ctx = patterns.getContext();
  patterns.add<PtrToIntConverter, StructuredCustomOpConverter<hivm::CustomOp>,
               StructuredCustomOpConverter<hivm::CustomMacroOp>>(ctx, analysis);
  patterns.add<BitcastConverter, PointerSelectConverter>(converter, ctx,
                                                         analysis);
  patterns.add<IntToPtrConverter, ConvertPointerMark>(converter, ctx);
  patterns.add<ReturnPointerValues>(converter, ctx, analysis);
}

} // namespace mlir::triton::memory_access
