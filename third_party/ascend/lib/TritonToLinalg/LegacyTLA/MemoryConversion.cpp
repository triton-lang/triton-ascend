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

// Compatibility lowering for the descriptor-first TLA adapter. The ordinary
// Triton memory pass owns numerical pointer facts and never calls this file.
#include "MemoryConversion.h"
#include "BlockPtrAnalysis.h"
#include "TritonMemoryAccess/Conversion/MemoryOpConversion.h"
#include "TritonMemoryAccess/Utils/OpFoldResultUtils.h"
#include "Utils/DebugUtils.h"
#include "Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::triton::legacy_tla {
namespace {

static bool shouldMaterializeCustomPointer(Value ptr) {
  auto result = dyn_cast<OpResult>(ptr);
  if (!result)
    return false;
  Operation *defOp = result.getOwner();
  if (!defOp || !isDistributedTypeCustomOp(defOp))
    return false;
  auto srcIndices = defOp->getAttrOfType<DenseI32ArrayAttr>(
      ConverterUtils::customSrcPtrIndexAttrName);
  if (!srcIndices)
    return false;
  auto values = srcIndices.asArrayRef();
  unsigned resultIdx = result.getResultNumber();
  return resultIdx < values.size() && values[resultIdx] >= 0;
}

static FailureOr<Value>
resolveMemoryPointer(Value originalPtr, Value convertedPtr,
                     ConversionPatternRewriter &rewriter) {
  llvm::SmallDenseMap<Value, BlockData> known;
  if (shouldMaterializeCustomPointer(originalPtr))
    return BlockDataParser::materializePointer(originalPtr, rewriter, known);
  if (isa<MemRefType>(convertedPtr.getType()))
    return convertedPtr;
  return BlockDataParser::materializePointer(originalPtr, rewriter, known);
}

static void propagateWasBoolToInt8Attr(Operation *srcLoadOp, Operation *dstOp,
                                       PatternRewriter &rewriter) {
  if (srcLoadOp && dstOp && srcLoadOp->hasAttr("was_bool_to_int8"))
    dstOp->setAttr("was_bool_to_int8", rewriter.getBoolAttr(true));
}

class AddPtrConverter final : public OpConversionPattern<triton::AddPtrOp> {
public:
  using OpConversionPattern<triton::AddPtrOp>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(triton::AddPtrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    insertDebugNop(op.getLoc(), rewriter);
    llvm::SmallDenseMap<Value, BlockData> known;
    return BlockDataParser::rewriteAddPtr(op, adaptor, rewriter, known);
  }
};

class MakeTensorPtrConverter
    : public OpConversionPattern<triton::MakeTensorPtrOp> {
public:
  using OpConversionPattern<triton::MakeTensorPtrOp>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(triton::MakeTensorPtrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    llvm::SmallDenseMap<Value, BlockData> known;
    return BlockDataParser::rewriteMakeTensorPtrOp(op, adaptor.getBase(),
                                                   rewriter, known);
  }
};

class TLAMakeTensorPtrConverter final : public MakeTensorPtrConverter {
public:
  using MakeTensorPtrConverter::MakeTensorPtrConverter;
  LogicalResult
  matchAndRewrite(triton::MakeTensorPtrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op->hasAttr("tla.gm_view"))
      return MakeTensorPtrConverter::matchAndRewrite(op, adaptor, rewriter);

    auto blockType =
        cast<RankedTensorType>(triton::getPointeeType(op.getType()));
    if (adaptor.getShape().size() != static_cast<size_t>(blockType.getRank()))
      return rewriter.notifyMatchFailure(op,
                                         "expected one size per GM view axis");
    if (!llvm::all_of(adaptor.getOffsets(), [](Value offset) {
          return isConstantIntValue(offset, 0);
        }))
      return rewriter.notifyMatchFailure(op,
                                         "expected zero GM view block offsets");

    Value base = adaptor.getBase();
    auto baseType = dyn_cast<MemRefType>(base.getType());
    if (!baseType || baseType.getElementType() != blockType.getElementType())
      return rewriter.notifyMatchFailure(op, "incompatible converted GM base");

    OpFoldResult offset;
    if (auto cast = base.getDefiningOp<memref::ReinterpretCastOp>()) {
      offset = cast.getConstifiedMixedOffset();
    } else {
      SmallVector<int64_t> baseStrides;
      int64_t staticOffset;
      if (failed(baseType.getStridesAndOffset(baseStrides, staticOffset)) ||
          ShapedType::isDynamic(staticOffset))
        return rewriter.notifyMatchFailure(op,
                                           "expected a known GM base offset");
      offset = rewriter.getIndexAttr(staticOffset);
    }
    if (auto constant = getConstantIntValue(offset); constant && *constant < 0)
      offset = rewriter.create<arith::ConstantIndexOp>(op.getLoc(), *constant)
                   .getResult();
    auto foldLayout = [&](Value value) {
      return getOpFoldResultOfLayoutInfo(value, rewriter);
    };
    auto sizes = llvm::map_to_vector(adaptor.getShape(), foldLayout);
    auto strides = llvm::map_to_vector(adaptor.getStrides(), foldLayout);
    rewriter.replaceOpWithNewOp<memref::ReinterpretCastOp>(op, base, offset,
                                                           sizes, strides);
    return success();
  }
};

class PtrToIntConverter final : public OpConversionPattern<triton::PtrToIntOp> {
public:
  using OpConversionPattern<triton::PtrToIntOp>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(triton::PtrToIntOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value pointer = adaptor.getSrc();
    if (isa<RankedTensorType>(op.getType()) &&
        pointer.getType() == op.getType()) {
      rewriter.replaceOp(op, pointer);
      return success();
    }
    FailureOr<Value> address =
        materializePointerAddress(pointer, op.getLoc(), rewriter);
    if (failed(address))
      return rewriter.notifyMatchFailure(op, "input is not a memref type");
    rewriter.replaceOp(op, *address);
    return success();
  }
};

static void getLegacyBoundary(triton::LoadOp op, Value ptr,
                              ConversionPatternRewriter &rewriter,
                              SmallVectorImpl<OpFoldResult> &gmStarts,
                              SmallVectorImpl<OpFoldResult> &tileStarts,
                              SmallVectorImpl<OpFoldResult> &sizes) {
  auto loc = op.getLoc();
  auto boundaryCheck = op.getBoundaryCheck();
  auto makeTensorPtrOp = op.getPtr().getDefiningOp<triton::MakeTensorPtrOp>();
  sizes = ConverterUtils::getBoundarySizes(boundaryCheck, ptr, loc, rewriter);
  gmStarts.assign(sizes.size(), rewriter.getIndexAttr(0));
  if (!makeTensorPtrOp) {
    tileStarts = gmStarts;
    return;
  }
  auto zeroVal = rewriter.createOrFold<arith::ConstantOp>(
      loc, rewriter.getI32IntegerAttr(0));
  for (auto [idx, offVal] : llvm::enumerate(makeTensorPtrOp.getOffsets())) {
    if (llvm::find(boundaryCheck, idx) == boundaryCheck.end()) {
      tileStarts.push_back(gmStarts[idx]);
      continue;
    }
    Value offset = rewriter.createOrFold<arith::SubIOp>(loc, zeroVal, offVal);
    Value size = getValueOrCreateConstantIndexOp(rewriter, loc, sizes[idx]);
    offset = rewriter.createOrFold<arith::MaxSIOp>(loc, offset, zeroVal);
    offset = rewriter.createOrFold<arith::IndexCastOp>(
        loc, rewriter.getIndexType(), offset);
    OpFoldResult ofr;
    if (auto constOp = offset.getDefiningOp<arith::ConstantOp>())
      ofr = constOp.getValue();
    else
      ofr = offset;
    ofr = minOpFoldResult(ofr, size, loc, rewriter);
    sizes[idx] = subOpFoldResult(size, ofr, loc, rewriter);
    tileStarts.push_back(ofr);
  }
}

static bool skipNonComplementaryStaticDeinterleave(triton::LoadOp lhs) {
  if (lhs->hasAttr("skip_deinterleave"))
    return true;
  auto lhsAddPtr = lhs.getPtr().getDefiningOp<triton::AddPtrOp>();
  if (!lhsAddPtr)
    return false;
  auto lhsOffset = getConstantIntValue(lhsAddPtr.getOffset());
  if (!lhsOffset)
    return false;
  auto pairBase = [](int64_t offset) {
    int64_t lane = offset % 2;
    return offset - (lane < 0 ? lane + 2 : lane);
  };
  for (triton::LoadOp rhs : lhs->getBlock()->getOps<triton::LoadOp>()) {
    if (lhs == rhs || rhs.getMask() || rhs.getOther() ||
        lhs.getResult().getType() != rhs.getResult().getType())
      continue;
    auto rhsAddPtr = rhs.getPtr().getDefiningOp<triton::AddPtrOp>();
    if (!rhsAddPtr || lhsAddPtr.getPtr() != rhsAddPtr.getPtr())
      continue;
    auto rhsOffset = getConstantIntValue(rhsAddPtr.getOffset());
    if (!rhsOffset)
      continue;
    if (lhsOffset.value() != rhsOffset.value() &&
        pairBase(lhsOffset.value()) == pairBase(rhsOffset.value()))
      continue;
    auto skipAttr = UnitAttr::get(lhs->getContext());
    lhs->setAttr("skip_deinterleave", skipAttr);
    rhs->setAttr("skip_deinterleave", skipAttr);
    return true;
  }
  return false;
}

class LoadConverter final : public OpConversionPattern<triton::LoadOp> {
public:
  using OpConversionPattern<triton::LoadOp>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(triton::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (succeeded(rewriteLegacyIndirectLoad(op, adaptor, rewriter)))
      return success();
    insertDebugNopForMask(op.getMask(), rewriter);

    bool isScalarLoad = !isa<ShapedType>(op.getResult().getType());
    Value pointer;
    Value convertedPointer = adaptor.getPtr();
    if (isScalarLoad && op.getResult().getType().isInteger(8)) {
      pointer = memory_access::unwrapCanonicalI8ScalarPointerMaterialization(
          op.getPtr(), convertedPointer);
    }
    if (!pointer) {
      auto resolved =
          resolveMemoryPointer(op.getPtr(), convertedPointer, rewriter);
      if (failed(resolved))
        return rewriter.notifyMatchFailure(
            op, "unable to materialize the load pointer as a memref");
      pointer = *resolved;
      if (!isa<ShapedType>(op.getType())) {
        auto scalar = BlockDataParser::getScalarMemRef(op.getPtr(), pointer,
                                                       op.getLoc(), rewriter);
        if (failed(scalar))
          return failure();
        pointer = *scalar;
      }
    }

    std::optional<memory_access::MemoryBoundary> boundary;
    if (isa<ShapedType>(op.getType()) && !op.getBoundaryCheck().empty()) {
      memory_access::MemoryBoundary value;
      getLegacyBoundary(op, pointer, rewriter, value.gmStarts, value.tileStarts,
                        value.sizes);
      boundary = std::move(value);
    }

    MaskState maskState;
    const MaskState *mask = nullptr;
    if (op.getMask() && !isScalarLoad && !boundary) {
      if (failed(maskState.parse(op.getMask(), op.getLoc(), rewriter)))
        return rewriter.notifyMatchFailure(
            op, "can not lower uncontinuout masked loads");
      mask = &maskState;
    }

    bool tryDeinterleave = false;
    auto pointerType = dyn_cast<MemRefType>(pointer.getType());
    SmallVector<int64_t> pointerStrides;
    int64_t pointerOffset;
    if (!isScalarLoad && !boundary && pointerType &&
        succeeded(
            pointerType.getStridesAndOffset(pointerStrides, pointerOffset)) &&
        !pointerStrides.empty() && pointerType.getShape().back() % 2 == 0 &&
        pointerStrides.back() == 2) {
      if (mask) {
        tryDeinterleave = maskState.getRank() == pointerType.getRank() &&
                          isConstantIntValue(maskState.offsets.back(), 0) &&
                          isConstantIntValue(maskState.dims.back(),
                                             pointerType.getShape().back());
      } else {
        tryDeinterleave = !skipNonComplementaryStaticDeinterleave(op);
      }
    }
    return memory_access::emitLoadFromView(op, adaptor, pointer, mask,
                                           boundary ? &*boundary : nullptr,
                                           tryDeinterleave, rewriter);
  }

private:
  static LogicalResult
  rewriteLegacyIndirectLoad(triton::LoadOp op, OpAdaptor adaptor,
                            ConversionPatternRewriter &rewriter) {
    if (!isa<scf::ForOp>(op->getParentOp()) || !op->hasAttr("IndirectLoad"))
      return failure();
    Operation *ptrOp = op.getPtr().getDefiningOp();
    if (!ptrOp || ptrOp->getBlock() == op->getBlock())
      return failure();

    auto loc = op.getLoc();
    auto forOp = op->getParentOfType<scf::ForOp>();
    auto extractOp = cast<tensor::ExtractOp>(&forOp.getBody()->front());
    auto ivs = extractOp.getIndices();
    auto iterArg = forOp.getRegionIterArg(0);
    rewriter.setInsertionPointAfter(op);
    Value castVal = adaptor.getPtr().getDefiningOp<memref::ReinterpretCastOp>();
    Value idxZero =
        rewriter.create<arith::ConstantOp>(loc, rewriter.getIndexAttr(0));
    Value loadVal =
        rewriter.create<memref::LoadOp>(loc, castVal, ValueRange{idxZero});
    propagateWasBoolToInt8Attr(op, loadVal.getDefiningOp(), rewriter);
    Value insertedVal = rewriter.create<tensor::InsertOp>(loc, loadVal, iterArg,
                                                          ValueRange{ivs});
    Operation *terminator = forOp.getBody()->getTerminator();
    auto oldYieldOp = cast<scf::YieldOp>(terminator);
    auto yieldOp = rewriter.create<scf::YieldOp>(loc, ValueRange{insertedVal});
    rewriter.replaceOp(oldYieldOp, yieldOp);
    auto rank = cast<ShapedType>(op.getResult().getType()).getShape().size();
    Operation *rootForOp = op;
    while (rank != 0) {
      rank--;
      rootForOp = rootForOp->getParentOfType<scf::ForOp>();
    }
    rewriter.replaceOp(op, rootForOp);
    return success();
  }
};

} // namespace

void populateMemoryPatterns(RewritePatternSet &patterns) {
  patterns.add<AddPtrConverter, LoadConverter, TLAMakeTensorPtrConverter,
               PtrToIntConverter>(patterns.getContext());
}

} // namespace mlir::triton::legacy_tla
