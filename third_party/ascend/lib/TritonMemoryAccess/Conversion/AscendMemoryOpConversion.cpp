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

#include "AscendMemoryOpConversion.h"
#include "MemoryView.h"
#include "TritonMemoryAccess/Utils/PointerAddress.h"
#include "Utils/Utils.h"
#include "ascend/include/Dialect/TritonAscend/IR/TritonAscendDialect.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"

#include <iterator>
#include <optional>
#include <type_traits>

namespace mlir::triton::memory_access {

namespace {

constexpr llvm::StringLiteral indirectLoadName = "triton_indirect_load";
constexpr llvm::StringLiteral indirectStoreName = "triton_indirect_store";

SmallVector<Value> getIndirectLoadArgs(Value base, Value offsets, Value mask,
                                       Value other) {
  SmallVector<Value> args{base, offsets};
  if (mask)
    args.push_back(mask);
  if (other)
    args.push_back(other);
  return args;
}

SmallVector<Value> getIndirectStoreArgs(Value base, Value offsets, Value value,
                                        Value mask) {
  SmallVector<Value> args{base, offsets, value};
  if (mask)
    args.push_back(mask);
  return args;
}

// Explicit Ascend and static stride declarations precede the last module
// operation. General indirect accesses append their declarations at the end.
llvm::SmallString<128> prepareAscendCall(Operation *op, StringRef name,
                                         ConversionPatternRewriter &rewriter) {
  auto module = op->getParentOfType<ModuleOp>();
  rewriter.setInsertionPoint(module.getBody(),
                             std::prev(module.getBody()->end()));
  return ConverterUtils::generateUniqueFuncName(module, name);
}

// Build the view at its use and restore the declaration insertion point.
FailureOr<Value> materializeCallPointer(Operation *op, Value pointer,
                                        Value converted,
                                        ptr::PtrAnalysis &analysis,
                                        ConversionPatternRewriter &rewriter) {
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(op);
  return materializeMemoryPointer(pointer, converted, analysis, rewriter);
}

// Only indirect loads carry isVolatile on both the declaration and the call.
func::CallOp createExternalCall(Operation *op, StringRef symbol,
                                ValueRange arguments,
                                ConversionPatternRewriter &rewriter,
                                std::optional<bool> isVolatile = std::nullopt) {
  auto loc = op->getLoc();
  auto type =
      rewriter.getFunctionType(arguments.getTypes(), op->getResultTypes());
  auto fn = rewriter.create<func::FuncOp>(loc, symbol, type);
  fn.setPrivate();
  rewriter.setInsertionPoint(op);
  auto call = rewriter.create<func::CallOp>(loc, fn, arguments);
  if (isVolatile) {
    auto attr = rewriter.getBoolAttr(*isVolatile);
    fn->setAttr("isVolatile", attr);
    call->setAttr("isVolatile", attr);
  }
  return call;
}

void emitExternalCall(Operation *op, StringRef symbol, ValueRange arguments,
                      ConversionPatternRewriter &rewriter,
                      std::optional<bool> isVolatile = std::nullopt) {
  auto call = createExternalCall(op, symbol, arguments, rewriter, isVolatile);
  rewriter.replaceOp(op, call.getResults());
}

class IndexPutConverter
    : public OpConversionPattern<triton::ascend::IndexPutOp> {
public:
  IndexPutConverter(MLIRContext *context, ptr::PtrAnalysis &analysis,
                    PatternBenefit benefit = PatternBenefit(1))
      : OpConversionPattern<triton::ascend::IndexPutOp>(context, benefit),
        analysis(analysis) {}

  LogicalResult
  matchAndRewrite(triton::ascend::IndexPutOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  static constexpr llvm::StringRef funcNameBase = "triton_index_put";
  ptr::PtrAnalysis &analysis;
};

class GatherOutToUbConverter
    : public OpConversionPattern<triton::ascend::GatherOutToUbOp> {
public:
  GatherOutToUbConverter(MLIRContext *context, ptr::PtrAnalysis &analysis,
                         PatternBenefit benefit = PatternBenefit(1))
      : OpConversionPattern<triton::ascend::GatherOutToUbOp>(context, benefit),
        analysis(analysis) {}

  LogicalResult
  matchAndRewrite(triton::ascend::GatherOutToUbOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  static constexpr llvm::StringRef funcNameBase = "triton__gather_out_to_ub";
  ptr::PtrAnalysis &analysis;
};

class ScatterUbToOutConverter
    : public OpConversionPattern<triton::ascend::ScatterUbToOutOp> {
public:
  ScatterUbToOutConverter(MLIRContext *context, ptr::PtrAnalysis &analysis,
                          PatternBenefit benefit = PatternBenefit(1))
      : OpConversionPattern<triton::ascend::ScatterUbToOutOp>(context, benefit),
        analysis(analysis) {}

  LogicalResult
  matchAndRewrite(triton::ascend::ScatterUbToOutOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  static constexpr llvm::StringRef funcNameBase = "triton_scatter_ub_to_out";
  ptr::PtrAnalysis &analysis;
};

template <typename Op>
class IndirectConverter : public OpConversionPattern<Op> {
public:
  IndirectConverter(MLIRContext *context, ptr::PtrAnalysis &analysis,
                    PatternBenefit benefit = PatternBenefit(1))
      : OpConversionPattern<Op>(context, benefit), analysis(analysis) {}

  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    constexpr bool isLoad = std::is_same_v<Op, triton::ascend::IndirectLoadOp>;
    // Explicit Ascend operations carry offsets relative to their source view.
    // Materialize the view at the operation and keep the original operands.
    auto src = materializeCallPointer(op, op.getSrc(), adaptor.getSrc(),
                                      analysis, rewriter);
    if (failed(src))
      return rewriter.notifyMatchFailure(op,
                                         "cannot materialize memory address");
    auto type = dyn_cast<MemRefType>(src->getType());
    if (!type)
      return rewriter.notifyMatchFailure(op, "expected MemRefType for src");

    // Indirect indexes the aligned pointer, ignoring the GM descriptor
    // offset. Rebase a shifted source without narrowing the displacement
    // or changing the explicit index tensor's ABI.
    Value base = *src;
    if (type.getStridesAndOffset().second != 0) {
      auto address = materializePointerAddress(base, op.getLoc(), rewriter);
      if (failed(address))
        return op.emitError("cannot materialize indirect base address");
      auto flat =
          MemRefType::get({ShapedType::kDynamic}, type.getElementType());
      base = createScalarPointerCast(rewriter, op.getLoc(), flat, *address);
    }
    if constexpr (isLoad)
      emitIndirectCall(op, base, adaptor.getOffsets(), adaptor.getMask(),
                       adaptor.getOther(), op.getIsVolatile(), rewriter);
    else
      emitIndirectCall(op, base, adaptor.getOffsets(), adaptor.getMask(),
                       adaptor.getValue(),
                       /*isVolatile=*/false, rewriter);
    return success();
  }

private:
  ptr::PtrAnalysis &analysis;
};

class StrideLoadConverter
    : public OpConversionPattern<triton::ascend::StrideLoadOp> {
public:
  StrideLoadConverter(MLIRContext *context, ptr::PtrAnalysis &analysis,
                      PatternBenefit benefit = PatternBenefit(1))
      : OpConversionPattern<triton::ascend::StrideLoadOp>(context, benefit),
        analysis(analysis) {}

  LogicalResult
  matchAndRewrite(triton::ascend::StrideLoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  ptr::PtrAnalysis &analysis;
};

class StrideStoreConverter
    : public OpConversionPattern<triton::ascend::StrideStoreOp> {
public:
  StrideStoreConverter(MLIRContext *context, ptr::PtrAnalysis &analysis,
                       PatternBenefit benefit = PatternBenefit(1))
      : OpConversionPattern<triton::ascend::StrideStoreOp>(context, benefit),
        analysis(analysis) {}

  LogicalResult
  matchAndRewrite(triton::ascend::StrideStoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  ptr::PtrAnalysis &analysis;
};

class IndexSelectSimdConverter
    : public OpConversionPattern<triton::ascend::IndexSelectSimdOp> {
public:
  IndexSelectSimdConverter(MLIRContext *context, ptr::PtrAnalysis &analysis,
                           PatternBenefit benefit = PatternBenefit(1))
      : OpConversionPattern<triton::ascend::IndexSelectSimdOp>(context,
                                                               benefit),
        analysis(analysis) {}

  LogicalResult
  matchAndRewrite(triton::ascend::IndexSelectSimdOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  ptr::PtrAnalysis &analysis;
};

LogicalResult
IndexPutConverter::matchAndRewrite(triton::ascend::IndexPutOp op,
                                   OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter) const {
  auto symbol = prepareAscendCall(op, funcNameBase, rewriter);
  auto ptr = materializeCallPointer(op, op.getPtr(), adaptor.getPtr(), analysis,
                                    rewriter);
  if (failed(ptr))
    return failure();
  if (!isa<MemRefType>(ptr->getType()))
    return rewriter.notifyMatchFailure(op, "expected MemRefType for ptr");

  SmallVector<Value> args{*ptr, op.getIndex(), op.getValue(), op.getDim(),
                          op.getIndexBoundary()};
  llvm::append_range(args, op.getEndOffset());
  llvm::append_range(args, op.getStartOffset());
  llvm::append_range(args, adaptor.getDstStride());
  emitExternalCall(op, symbol.str(), args, rewriter);
  return success();
}

LogicalResult GatherOutToUbConverter::matchAndRewrite(
    triton::ascend::GatherOutToUbOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto symbol = prepareAscendCall(op, funcNameBase, rewriter);
  auto src = materializeCallPointer(op, op.getSrc(), adaptor.getSrc(), analysis,
                                    rewriter);
  if (failed(src))
    return rewriter.notifyMatchFailure(op, "cannot materialize memory address");
  if (!isa<MemRefType>(src->getType()))
    return rewriter.notifyMatchFailure(op, "expected MemRefType for src");

  SmallVector<Value> args{*src, op.getIndex(), op.getIndexBoundary(),
                          op.getDim()};
  llvm::append_range(args, op.getSrcStride());
  llvm::append_range(args, op.getEndOffset());
  llvm::append_range(args, op.getStartOffset());
  if (Value other = op.getOther())
    args.push_back(other);
  emitExternalCall(op, symbol.str(), args, rewriter);
  return success();
}

LogicalResult ScatterUbToOutConverter::matchAndRewrite(
    triton::ascend::ScatterUbToOutOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto symbol = prepareAscendCall(op, funcNameBase, rewriter);
  auto ptr = materializeCallPointer(op, op.getPtr(), adaptor.getPtr(), analysis,
                                    rewriter);
  if (failed(ptr))
    return failure();
  if (!isa<MemRefType>(ptr->getType()))
    return rewriter.notifyMatchFailure(op, "expected MemRefType for ptr");

  SmallVector<Value> args{*ptr, op.getValue(), op.getIndex(),
                          op.getIndexBoundary(), op.getDim()};
  llvm::append_range(args, op.getDstStride());
  llvm::append_range(args, op.getEndOffset());
  llvm::append_range(args, op.getStartOffset());
  emitExternalCall(op, symbol.str(), args, rewriter);
  return success();
}

LogicalResult StrideLoadConverter::matchAndRewrite(
    triton::ascend::StrideLoadOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto src = materializeCallPointer(op, op.getSrc(), adaptor.getSrc(), analysis,
                                    rewriter);
  if (failed(src))
    return rewriter.notifyMatchFailure(op, "cannot materialize memory address");
  if (!isa<MemRefType>(src->getType()))
    return rewriter.notifyMatchFailure(op, "expected MemRefType for src");

  auto *call =
      createStrideCall(op, *src, adaptor.getOffset(), adaptor.getOther(),
                       adaptor.getStride(), adaptor.getNumel(), rewriter);
  rewriter.replaceOp(op, call->getResults());
  return success();
}

LogicalResult StrideStoreConverter::matchAndRewrite(
    triton::ascend::StrideStoreOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto dst = materializeCallPointer(op, op.getDst(), adaptor.getDst(), analysis,
                                    rewriter);
  if (failed(dst))
    return rewriter.notifyMatchFailure(op, "cannot materialize memory address");
  if (!isa<MemRefType>(dst->getType()))
    return rewriter.notifyMatchFailure(op, "expected MemRefType for dst");

  auto *call =
      createStrideCall(op, *dst, adaptor.getOffset(), adaptor.getSrc(),
                       adaptor.getStride(), adaptor.getNumel(), rewriter);
  rewriter.replaceOp(op, call->getResults());
  return success();
}

LogicalResult IndexSelectSimdConverter::matchAndRewrite(
    triton::ascend::IndexSelectSimdOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto loc = op.getLoc();

  // Get converted operands
  Value src = adaptor.getSrc();
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(op);
    auto pointer =
        materializeMemoryPointer(op.getSrc(), src, analysis, rewriter);
    if (failed(pointer))
      return rewriter.notifyMatchFailure(op,
                                         "cannot materialize memory address");
    src = *pointer;
  }
  Value indexTensor = adaptor.getIndex();
  auto srcShapeVals = adaptor.getSrcShape();
  auto srcOffsetVals = adaptor.getSrcOffset();
  auto readShapeAttr = op.getReadShape();
  int32_t dim = op.getDim();

  // Get result type
  auto resultTensorType = cast<RankedTensorType>(op.getResult().getType());
  static constexpr llvm::StringLiteral wasBoolToInt8AttrName =
      "was_bool_to_int8";
  bool wasBoolToInt8 = op->hasAttr(wasBoolToInt8AttrName);

  auto elemType = resultTensorType.getElementType();
  auto resultShape = resultTensorType.getShape();

  // Convert src (tt.ptr -> memref) to the correct memref shape
  // src is now memref<?xT> after type conversion, need to reinterpret to full
  // shape
  auto srcMemRefType = cast<MemRefType>(src.getType());

  // DenseI32ArrayAttr can be implicitly converted to ArrayRef<int32_t>
  ArrayRef<int32_t> readShape = readShapeAttr;

  // Helper lambda to convert Value to Index type if needed
  auto toIndexValue = [&](Value val) -> Value {
    if (!val.getType().isIndex()) {
      return rewriter.create<arith::IndexCastOp>(loc, rewriter.getIndexType(),
                                                 val);
    }
    return val;
  };

  // Build multi-dimensional memref type and determine static sizes
  // Merge two passes: build fullSrcShape and staticSizes in one loop
  SmallVector<int64_t> fullSrcShape;
  SmallVector<int64_t> staticSizes;
  SmallVector<Value> sizes;

  for (size_t i = 0; i < srcShapeVals.size(); ++i) {
    bool isDynamicDim = (i == static_cast<size_t>(dim) && readShape[i] == -1);
    int64_t staticSize;

    if (isDynamicDim) {
      // Dynamic dimension: readShape[i] == -1 indicates dynamic
      staticSize = ShapedType::kDynamic;
      fullSrcShape.push_back(ShapedType::kDynamic);
      sizes.push_back(toIndexValue(srcShapeVals[i]));
    } else if (auto constOp =
                   srcShapeVals[i].getDefiningOp<arith::ConstantIndexOp>()) {
      // Static dimension: use constant value
      staticSize = constOp.value();
      fullSrcShape.push_back(staticSize);
    } else {
      // Runtime value: must use dynamic
      staticSize = ShapedType::kDynamic;
      fullSrcShape.push_back(ShapedType::kDynamic);
      sizes.push_back(toIndexValue(srcShapeVals[i]));
    }
    staticSizes.push_back(staticSize);
  }
  // reinterpret_cast replaces the offset instead of composing it with src.
  // Indexing starts at the pointer that materializeMemoryPointer returned.
  OpFoldResult offset = getMemoryViewOffset(src, loc, rewriter);
  SmallVector<Value> offsets, strides;
  SmallVector<int64_t> staticOffsets, staticStrides;
  if (auto cst = getConstantIntValue(offset); cst && *cst < 0)
    offset = rewriter.create<arith::ConstantIndexOp>(loc, *cst).getResult();
  dispatchIndexOpFoldResult(offset, offsets, staticOffsets);

  // Calculate static strides: stride[i] = product of all dimensions after i
  for (size_t i = 0; i < srcShapeVals.size(); ++i) {
    int64_t staticStride = 1;
    bool isDynamic = false;

    // Check if stride needs to be dynamic (any dimension after i is dynamic)
    for (size_t j = i + 1; j < srcShapeVals.size(); ++j) {
      if (staticSizes[j] == ShapedType::kDynamic) {
        isDynamic = true;
        break;
      }
      staticStride *= staticSizes[j];
    }

    if (isDynamic) {
      staticStride = ShapedType::kDynamic;
      // Compute stride dynamically: stride[i] = product of sizes after i
      Value strideVal = rewriter.create<arith::ConstantIndexOp>(loc, 1);
      for (size_t j = i + 1; j < srcShapeVals.size(); ++j) {
        if (staticSizes[j] != ShapedType::kDynamic) {
          strideVal = rewriter.create<arith::MulIOp>(
              loc, strideVal,
              rewriter.create<arith::ConstantIndexOp>(loc, staticSizes[j]));
        } else {
          // Dynamic dimension: use runtime value
          strideVal = rewriter.create<arith::MulIOp>(
              loc, strideVal, toIndexValue(srcShapeVals[j]));
        }
      }
      strides.push_back(strideVal);
    }
    staticStrides.push_back(staticStride);
  }

  MemRefLayoutAttrInterface layout;
  if (staticOffsets.front() != 0)
    layout = StridedLayoutAttr::get(rewriter.getContext(),
                                    staticOffsets.front(), staticStrides);
  auto fullSrcMemRefType = MemRefType::get(fullSrcShape, elemType, layout,
                                           srcMemRefType.getMemorySpace());
  auto srcMemRef = rewriter.create<memref::ReinterpretCastOp>(
      loc, fullSrcMemRefType, src, offsets, sizes, strides, staticOffsets,
      staticSizes, staticStrides);

  // Allocate output buffer
  auto resultMemRefType = MemRefType::get(resultShape, elemType);
  auto outputBuffer = rewriter.create<memref::AllocOp>(loc, resultMemRefType);

  // Get indices tensor type for extracting
  auto indicesTensorType = cast<RankedTensorType>(indexTensor.getType());
  int64_t numIndices = indicesTensorType.getShape()[0];

  // Create for loop
  auto zeroIdx = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  auto numIndicesVal = rewriter.create<arith::ConstantIndexOp>(loc, numIndices);
  auto stepOne = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  auto forOp =
      rewriter.create<scf::ForOp>(loc, zeroIdx, numIndicesVal, stepOne);

  // Mark as parallel loop
  forOp->setAttr("hivm.parallel_loop", rewriter.getUnitAttr());

  // Build loop body
  Block *loopBody = forOp.getBody();
  auto savedInsertionPoint = rewriter.saveInsertionPoint();
  rewriter.setInsertionPointToStart(loopBody);

  // Remove the terminator temporarily
  Operation *terminator = &loopBody->back();
  rewriter.setInsertionPoint(terminator);

  Value iv = forOp.getInductionVar();

  // Extract index from indices tensor
  Value selectedIdx =
      rewriter.create<tensor::ExtractOp>(loc, indexTensor, ValueRange{iv});
  Value selectedIdxAsIndex = rewriter.create<arith::IndexCastOp>(
      loc, rewriter.getIndexType(), selectedIdx);

  // Build source subview offsets/sizes/strides
  SmallVector<OpFoldResult> srcSubviewOffsets, srcSubviewSizes,
      srcSubviewStrides;

  for (size_t i = 0; i < srcOffsetVals.size(); ++i) {
    if (i == static_cast<size_t>(dim)) {
      // Use the selected index for this dimension
      srcSubviewOffsets.push_back(selectedIdxAsIndex);
      srcSubviewSizes.push_back(rewriter.getIndexAttr(1));
    } else {
      // Use provided offset and read size for other dimensions
      Value offsetVal = srcOffsetVals[i];
      if (!offsetVal.getType().isIndex()) {
        offsetVal = rewriter.create<arith::IndexCastOp>(
            loc, rewriter.getIndexType(), offsetVal);
      }
      srcSubviewOffsets.push_back(offsetVal);
      srcSubviewSizes.push_back(rewriter.getIndexAttr(readShape[i]));
    }
    srcSubviewStrides.push_back(rewriter.getIndexAttr(1));
  }

  auto srcSubview = rewriter.create<memref::SubViewOp>(
      loc, srcMemRef, srcSubviewOffsets, srcSubviewSizes, srcSubviewStrides);

  // Build destination subview
  SmallVector<OpFoldResult> dstSubviewOffsets, dstSubviewSizes,
      dstSubviewStrides;
  for (size_t i = 0; i < resultShape.size(); ++i) {
    if (i == static_cast<size_t>(dim)) {
      dstSubviewOffsets.push_back(iv);
      dstSubviewSizes.push_back(rewriter.getIndexAttr(1));
    } else {
      dstSubviewOffsets.push_back(rewriter.getIndexAttr(0));
      dstSubviewSizes.push_back(rewriter.getIndexAttr(readShape[i]));
    }
    dstSubviewStrides.push_back(rewriter.getIndexAttr(1));
  }

  auto dstSubview = rewriter.create<memref::SubViewOp>(
      loc, outputBuffer, dstSubviewOffsets, dstSubviewSizes, dstSubviewStrides);

  // Check if index_select is on the trailing axis (last dimension)
  if (static_cast<size_t>(dim) == fullSrcShape.size() - 1) {
    // For index_select on the trailing axis, mark as discrete memory access
    // This degrades to scalar read/write handling to avoid alignment issues
    auto copyOp = rewriter.create<memref::CopyOp>(loc, srcSubview, dstSubview);
    if (wasBoolToInt8)
      copyOp->setAttr(wasBoolToInt8AttrName, rewriter.getBoolAttr(true));
    copyOp->setAttr(ConverterUtils::discreteAttrName, rewriter.getUnitAttr());
  } else {
    // For index_select on non-trailing axes, add stride alignment annotation
    // This tells the backend to handle address alignment for DMA operations
    auto dstMarkOp = rewriter.create<annotation::MarkOp>(loc, dstSubview);
    dstMarkOp->setAttr(
        "hfusion.stride_align_dims",
        rewriter.getDenseI32ArrayAttr({static_cast<int32_t>(dim)}));
    dstMarkOp->setAttr("hfusion.stride_align_value_in_byte",
                       rewriter.getDenseI32ArrayAttr({32}));

    // Copy from source to destination
    auto copyOp = rewriter.create<memref::CopyOp>(loc, srcSubview, dstSubview);
    if (wasBoolToInt8)
      copyOp->setAttr(wasBoolToInt8AttrName, rewriter.getBoolAttr(true));
  }

  // Restore insertion point
  rewriter.restoreInsertionPoint(savedInsertionPoint);

  // Convert memref to tensor
  auto resultTensor = rewriter.create<bufferization::ToTensorOp>(
      loc, resultTensorType, outputBuffer, true, true);
  if (wasBoolToInt8)
    resultTensor->setAttr(wasBoolToInt8AttrName, rewriter.getBoolAttr(true));

  // Mark as index_select_simd
  resultTensor->setAttr("index_select_simd", rewriter.getUnitAttr());

  // Replace the original op
  rewriter.replaceOp(op, resultTensor);

  return success();
}

} // namespace

Operation *createStrideCall(Operation *op, Value base, Value offset, Value data,
                            ValueRange strides, ValueRange numels,
                            ConversionPatternRewriter &rw) {
  bool load = isa<LoadOp, ascend::StrideLoadOp>(op);
  auto symbol = prepareAscendCall(
      op, load ? "triton_stride_load" : "triton_stride_store", rw);
  SmallVector<Value> args = load ? SmallVector<Value>{base, offset, data}
                                 : SmallVector<Value>{base, data, offset};
  llvm::append_range(args, strides);
  llvm::append_range(args, numels);
  return createExternalCall(op, symbol.str(), args, rw).getOperation();
}

void emitIndirectCall(Operation *op, Value base, Value offsets, Value mask,
                      Value data, bool isVolatile,
                      ConversionPatternRewriter &rw) {
  bool load = isa<LoadOp, ascend::IndirectLoadOp>(op);
  auto symbol =
      prepareAscendCall(op, load ? indirectLoadName : indirectStoreName, rw);
  if (load)
    emitExternalCall(op, symbol.str(),
                     getIndirectLoadArgs(base, offsets, mask, data), rw,
                     isVolatile);
  else
    emitExternalCall(op, symbol.str(),
                     getIndirectStoreArgs(base, offsets, data, mask), rw);
}

Value addIndirectBaseOffset(Value base, Value offset, Location loc,
                            ConversionPatternRewriter &rw) {
  if (cast<MemRefType>(base.getType()).getStridesAndOffset().second == 0)
    return offset;
  Value off =
      rw.create<memref::ExtractStridedMetadataOp>(loc, base).getOffset();
  Value shift = rw.create<arith::IndexCastOp>(loc, rw.getI64Type(), off);
  auto tensor = cast<RankedTensorType>(offset.getType());
  if (!tensor.getElementType().isInteger(64)) {
    tensor = tensor.clone(rw.getI64Type());
    offset = rw.create<arith::ExtSIOp>(loc, tensor, offset);
  }
  shift = rw.create<triton::SplatOp>(loc, tensor, shift);
  return rw.create<arith::AddIOp>(loc, offset, shift);
}

template <typename Op>
LogicalResult emitIndirectTemplate(Op op, typename Op::Adaptor adaptor,
                                   const ptr::PtrInfo &info, bool isVolatile,
                                   ConversionPatternRewriter &rewriter) {
  Location loc = op.getLoc();
  auto allocation = resolveTemplateBase(info, loc, rewriter);
  if (failed(allocation))
    return failure();
  Value base = *allocation;
  Value offsets = remapField(info.offsets.fullOffsets, loc, rewriter);
  if (!offsets)
    return failure();
  offsets = addIndirectBaseOffset(base, offsets, loc, rewriter);
  SmallVector<Value> args;
  StringRef name;
  std::optional<bool> volatileAttr;
  if constexpr (std::is_same_v<Op, LoadOp>) {
    name = indirectLoadName;
    args = getIndirectLoadArgs(base, offsets, adaptor.getMask(),
                               adaptor.getOther());
    volatileAttr = isVolatile;
  } else {
    name = indirectStoreName;
    args = getIndirectStoreArgs(base, offsets, adaptor.getValue(),
                                adaptor.getMask());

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
  rewriter.setInsertionPointToEnd(module.getBody());
  auto symbol = ConverterUtils::generateUniqueFuncName(module, name);
  emitExternalCall(op, symbol.str(), args, rewriter, volatileAttr);
  return success();
}

template LogicalResult
emitIndirectTemplate(LoadOp, LoadOp::Adaptor, const ptr::PtrInfo &info, bool,
                     ConversionPatternRewriter &rewriter);

template LogicalResult
emitIndirectTemplate(StoreOp, StoreOp::Adaptor, const ptr::PtrInfo &info, bool,
                     ConversionPatternRewriter &rewriter);

void populateAscendMemoryOpPatterns(RewritePatternSet &patterns,
                                    ptr::PtrAnalysis &analysis) {
  patterns.add<IndirectConverter<triton::ascend::IndirectLoadOp>,
               IndirectConverter<triton::ascend::IndirectStoreOp>,
               StrideLoadConverter, StrideStoreConverter,
               GatherOutToUbConverter, ScatterUbToOutConverter,
               IndexSelectSimdConverter, IndexPutConverter>(
      patterns.getContext(), analysis);
}

} // namespace mlir::triton::memory_access
