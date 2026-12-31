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

#include "AccessLoops.h"
#include "AccessLowering.h"
#include "MemoryView.h"
#include "TritonMemoryAccess/Conversion/MemoryOpConversion.h"
#include "Utils/Utils.h"
#include "ascend/include/Utils/DebugUtils.h"
#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/STLExtras.h"
#include <cassert>

#include "TritonMemoryAccess/Utils/MemoryAccessTags.h"
#include "TritonMemoryAccess/Utils/OpFoldResultUtils.h"
#include "bishengir/Dialect/HIVM/IR/HIVMImpl.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
namespace mlir::triton::memory_access {

static LogicalResult emitLoadFromViewImpl(triton::LoadOp op,
                                          triton::LoadOp::Adaptor adaptor,
                                          Value ptr, const MaskState *rectangle,
                                          const MemoryBoundary *boundary,
                                          bool requiresCube,
                                          ConversionPatternRewriter &rewriter,
                                          ptr::PtrAnalysis *analysis = nullptr);

LogicalResult emitBlockLoad(triton::LoadOp op, triton::LoadOp::Adaptor adaptor,
                            ptr::PtrAnalysis &analysis,
                            const AccessInfo &access, AccessTarget target,
                            ConversionPatternRewriter &rewriter) {
  auto ptr = adaptor.getPtr();
  insertDebugNopForMask(op.getMask(), rewriter);

  bool isScalarLoad = !isa<ShapedType>(op.getResult().getType());
  Value normalizedScalarMemref;
  if (isScalarLoad && op.getResult().getType().isInteger(8))
    normalizedScalarMemref =
        unwrapCanonicalI8ScalarPointerMaterialization(op.getPtr(), ptr);

  SmallVector<ClampedPointerAxis> clampedAxes;
  if (normalizedScalarMemref) {
    ptr = normalizedScalarMemref;
  } else {
    auto resolved = materializeBoundaryCheckedMemoryPointer(
        op.getPtr(), ptr, op.getBoundaryCheck(), target.isAscend950, analysis,
        rewriter);
    if (failed(resolved))
      return rewriter.notifyMatchFailure(
          op, "unable to materialize the load pointer as a memref");
    ptr = resolved->view;
    clampedAxes = std::move(resolved->clampedAxes);
  }

  std::optional<MemoryBoundary> boundary;
  if (!isScalarLoad && !op.getBoundaryCheck().empty()) {
    auto resolved = getMemoryBoundary(op.getPtr(), op.getBoundaryCheck(),
                                      clampedAxes, access.info, rewriter);
    if (failed(resolved))
      return rewriter.notifyMatchFailure(op, "missing block boundary facts");
    boundary = std::move(*resolved);
  }

  MaskState mappedMask;
  const MaskState *mask = nullptr;
  if (op.getMask() && !isScalarLoad && op.getBoundaryCheck().empty()) {
    if (failed(getAccessRectangle(access.bounds(), rewriter, mappedMask)))
      return rewriter.notifyMatchFailure(op,
                                         "expected a rectangular load mask");
    mask = &mappedMask;
  }
  return emitLoadFromViewImpl(op, adaptor, ptr, mask,
                              boundary ? &*boundary : nullptr,
                              target.requiresCube, rewriter, &analysis);
}

// During dialect conversion the adaptor may expose the converted memref
// directly, while a failed rewrite later leaves a one-input, one-output UCC in
// the diagnostic IR. Accept both representations, but only for the canonical
// i1-to-i8 scalar pointer normalization.
Value unwrapCanonicalI8ScalarPointerMaterialization(Value originalPointer,
                                                    Value convertedPointer) {
  auto bitcastOp = originalPointer.getDefiningOp<triton::BitcastOp>();
  if (!bitcastOp)
    return nullptr;

  auto sourceType = dyn_cast<triton::PointerType>(bitcastOp.getSrc().getType());
  auto resultType = dyn_cast<triton::PointerType>(originalPointer.getType());
  if (!sourceType || !resultType || !sourceType.getPointeeType().isInteger(1) ||
      !resultType.getPointeeType().isInteger(8))
    return nullptr;

  Value memref = convertedPointer;
  if (auto castOp = memref.getDefiningOp<UnrealizedConversionCastOp>()) {
    if (castOp.getInputs().size() != 1 || castOp.getOutputs().size() != 1 ||
        castOp.getOutputs().front() != memref)
      return nullptr;
    memref = castOp.getInputs().front();
  }

  auto memrefType = dyn_cast<MemRefType>(memref.getType());
  if (!memrefType || memrefType.getRank() != 1 ||
      !memrefType.getElementType().isInteger(8) ||
      !memrefType.getLayout().isIdentity() || memrefType.getMemorySpace() ||
      memrefType.getDimSize(0) != ShapedType::kDynamic)
    return nullptr;

  return memref;
}

const std::string MayImplicitTransposeWithLastAxisTAG =
    "MayImplicitTransposeWithLastAxis";

// A single-use chain through the loop arguments is what lets us replace
// tensor.insert_slice with a write at the load site. A marker alone says
// nothing about other readers, init values or the order of the indices.
struct DiscreteWriteback {
  scf::ForOp outer;
  tensor::InsertSliceOp insert;
  Value initialFill;
};

static std::optional<DiscreteWriteback> matchWriteback(LoadOp load,
                                                       MemRefType view) {
  if (!load->hasAttr(ConverterUtils::discreteAttrName) || !load->hasOneUse())
    return std::nullopt;
  auto insert = dyn_cast<tensor::InsertSliceOp>(*load->getUsers().begin());
  if (!insert || insert->getBlock() != load->getBlock() ||
      insert.getSource() != load.getResult() ||
      insert.getStaticSizes() != view.getShape() ||
      insert.getSourceType().getEncoding())
    return std::nullopt;
  // Indices defined later in this block cannot be moved ahead of the load.
  // Values captured from enclosing regions already dominate both operations.
  for (Value index : insert->getOperands().drop_front(2))
    if (Operation *def = index.getDefiningOp();
        def && def->getBlock() == load->getBlock() &&
        !def->isBeforeInBlock(load))
      return std::nullopt;

  Value input = insert.getDest();
  Value output = insert.getResult();
  scf::ForOp outer;
  for (Operation *parent = load->getParentOp();
       parent && parent->hasAttr("ExtractedLoadOrStore");
       parent = parent->getParentOp()) {
    outer = dyn_cast<scf::ForOp>(parent);
    if (!outer || outer.getNumRegionIterArgs() != 1 ||
        outer.getRegionIterArgs().front() != input || !input.hasOneUse() ||
        !output.hasOneUse() ||
        outer.getBody()->getTerminator()->getOperand(0) != output)
      return std::nullopt;
    input = outer.getInitArgs().front();
    output = outer.getResult(0);
  }
  if (!outer)
    return std::nullopt;
  auto tile = dyn_cast<RankedTensorType>(input.getType());
  if (!tile || !tile.hasStaticShape() || tile.getEncoding() ||
      tile.getElementType() != view.getElementType())
    return std::nullopt;
  Value initialFill;
  if (auto fill = input.getDefiningOp<linalg::FillOp>()) {
    initialFill = fill.getInputs().front();
    input = fill.getOutputs().front();
  }
  if (!input.getDefiningOp<tensor::EmptyOp>())
    return std::nullopt;
  return DiscreteWriteback{outer, insert, initialFill};
}

static bool canParallelizeRowLoad(LoadOp load, scf::ForOp loop,
                                  tensor::InsertSliceOp insert) {
  // All other operations in the loop must be pure. The disjoint tiles
  // must also use separate UB blocks, even when the last row is masked.
  constexpr uint64_t ubBlockBits = 32 * 8;
  auto type = insert.getSourceType();
  if (load.getIsVolatile() || type.getRank() != 2 || !type.hasStaticShape() ||
      type.getDimSize(0) != 1 || !type.getElementType().isIntOrFloat() ||
      (static_cast<uint64_t>(type.getDimSize(1)) *
       type.getElementTypeBitWidth()) %
          ubBlockBits ||
      !isConstantIntValue(insert.getMixedOffsets()[1], 0) ||
      !isConstantIntValue(insert.getMixedStrides()[1], 1) ||
      type.getDimSize(1) != insert.getDestType().getDimSize(1))
    return false;
  return llvm::all_of(loop.getBody()->without_terminator(), [&](Operation &op) {
    return &op == load.getOperation() || &op == insert.getOperation() ||
           isPure(&op);
  });
}

static bool hasDisjointLoopSlices(scf::ForOp innerLoop, scf::ForOp outerLoop,
                                  tensor::InsertSliceOp insertSlice) {
  auto offsets = insertSlice.getMixedOffsets();
  auto sizes = insertSlice.getMixedSizes();
  auto strides = insertSlice.getMixedStrides();
  for (scf::ForOp loop = innerLoop; loop;
       loop = dyn_cast<scf::ForOp>(loop->getParentOp())) {
    if (!isConstantIntValue(loop.getStep(), 1))
      return false;
    bool advancesSlice = llvm::any_of(
        llvm::zip_equal(offsets, sizes, strides), [&](auto dimension) {
          auto [offset, size, stride] = dimension;
          return dyn_cast<Value>(offset) == loop.getInductionVar() &&
                 isConstantIntValue(size, 1) && isConstantIntValue(stride, 1);
        });
    if (!advancesSlice)
      return false;
    if (loop == outerLoop)
      return true;
  }
  return false;
}

static bool samePaddingValue(Value left, Value right) {
  if (!left || !right)
    return false;
  if (left == right)
    return true;
  Attribute leftAttr, rightAttr;
  return matchPattern(left, m_Constant(&leftAttr)) &&
         matchPattern(right, m_Constant(&rightAttr)) && leftAttr == rightAttr;
}

static void propagateWasBoolToInt8Attr(Operation *srcLoadOp, Operation *dstOp,
                                       PatternRewriter &rewriter);
static void
fillTensorWithOtherForMaskScenario(Value other, Value localMem,
                                   ArrayRef<OpFoldResult> maskDim,
                                   ConversionPatternRewriter &rewriter);
static LogicalResult
toTensorAndReplace(triton::LoadOp &op, RankedTensorType &tensorType,
                   Value localMem, bool mayImplicitTransposeWithLastAxis,
                   const Location &loc, ConversionPatternRewriter &rewriter);
static LogicalResult
replaceMaskedLoadWithTensorOther(triton::LoadOp op, Value alloc,
                                 bool mayImplicitTransposeWithLastAxis,
                                 ConversionPatternRewriter &rewriter);

static LogicalResult
toTensorAndReplace(triton::LoadOp &op, RankedTensorType &tensorType,
                   Value localMem, bool mayImplicitTransposeWithLastAxis,
                   const Location &loc, ConversionPatternRewriter &rewriter) {
  Value loadedTensor = rewriter.create<bufferization::ToTensorOp>(
      loc, tensorType, localMem, true, true);
  propagateWasBoolToInt8Attr(op.getOperation(), loadedTensor.getDefiningOp(),
                             rewriter);

  if (mayImplicitTransposeWithLastAxis) {
    auto markOp = rewriter.create<annotation::MarkOp>(loc, loadedTensor);
    markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                    UnitAttr::get(rewriter.getContext()));
  }
  rewriter.replaceOp(op, loadedTensor);
  return success();
}

static void propagateWasBoolToInt8Attr(Operation *srcLoadOp, Operation *dstOp,
                                       PatternRewriter &rewriter) {
  const std::string WasBoolToInt8TAG = "was_bool_to_int8";
  if (!srcLoadOp || !dstOp)
    return;
  if (srcLoadOp->hasAttr(WasBoolToInt8TAG)) {
    dstOp->setAttr(WasBoolToInt8TAG, rewriter.getBoolAttr(true));
  }
}

static void
fillTensorWithOtherForMaskScenario(Value other, Value localMem,
                                   ArrayRef<OpFoldResult> maskDim,
                                   ConversionPatternRewriter &rewriter) {
  auto loc = localMem.getLoc();
  MemRefType originalType = cast<MemRefType>(localMem.getType());
  assert(originalType.hasStaticShape() && "only support static shape");
  assert(originalType.getRank() == maskDim.size() &&
         "shape and mask must have same rank");

  auto fillFlag =
      rewriter.create<arith::ConstantOp>(loc, rewriter.getBoolAttr(false))
          .getResult();

  for (size_t i = 0; i < originalType.getShape().size(); ++i) {
    // Use dynamic value to judge whether overstep boundary
    auto shapeVal = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getIndexAttr(originalType.getDimSize(i)));

    Value maskDimVal;
    if (isa<Attribute>(maskDim[i]))
      maskDimVal = rewriter.create<arith::ConstantOp>(
          loc, cast<IntegerAttr>(cast<Attribute>(maskDim[i])));
    else
      maskDimVal = cast<Value>(maskDim[i]);

    auto curCmp = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt,
                                                 maskDimVal, shapeVal);

    fillFlag = rewriter.create<arith::OrIOp>(loc, fillFlag, curCmp.getResult())
                   .getResult();
  }
  auto ifOp = rewriter.create<scf::IfOp>(loc, fillFlag);
  {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
    rewriter.create<linalg::FillOp>(loc, ValueRange{other},
                                    ValueRange{localMem});
  }
  ifOp->setAttr(rewriter.getStringAttr("hivm.unlikely_condition"),
                UnitAttr::get(rewriter.getContext()));
}

// Masked load whose `other` is a non-scalar tensor.
// ---------------------------------------------------------------------------
// Case 1: other = mask   (Python: tl.load(ptr, mask=mask, other=mask))
//
// DSL:
//   mask = offs < N
//   x = tl.load(in_ptr + offs, mask=mask, other=mask)
//   tl.store(out_ptr + offs, x, mask=mask)
//
// TTIR (fp — uitofp; int — extui/extsi):
//   %mask  = arith.cmpi slt, %offs, %N : tensor<Nx i1>
//   %other = arith.uitofp %mask …            // or arith.extui for i8
//   %x     = tt.load %ptr, %mask, %other
//
// Lowering (linalg):
//   %alloc = memref.alloc()
//   memref.copy %src_view, %dst_view         // active SRC only
//   %loaded = bufferization.to_tensor %alloc
//   %zeros  = linalg.fill 0                  // [OTHER] cast(mask)→0 on pad
//   %x = arith.select %mask, %loaded, %zeros
// ---------------------------------------------------------------------------
// Case 2: other = prior tensor
//   (Python: other = tl.load(fill_ptr+offs); x = tl.load(ptr, mask=mask,
//   other=other); tl.store(out, x)  # full store — pad must stay OTHER)
//
// TTIR:
//   %other = tt.load %fill_ptr
//   %x     = tt.load %ptr, %mask, %other
//
// Lowering:
//   %other_t = bufferization.to_tensor …    // prior load
//   %alloc = memref.alloc()
//   memref.copy …                           // active SRC
//   %loaded = bufferization.to_tensor %alloc
//   %x = arith.select %mask, %loaded, %other_t
// ---------------------------------------------------------------------------
static LogicalResult
replaceMaskedLoadWithTensorOther(triton::LoadOp op, Value alloc,
                                 bool mayImplicitTransposeWithLastAxis,
                                 ConversionPatternRewriter &rewriter) {
  auto loc = op.getLoc();
  auto tensorType = cast<RankedTensorType>(op.getResult().getType());
  Value mask = op.getMask();
  Value tensorOther = op.getOther();
  if (!mask || !tensorOther) {
    return rewriter.notifyMatchFailure(
        op,
        "replaceMaskedLoadWithTensorOther requires non-null mask and other");
  }

  Value loadedTensor = rewriter.create<bufferization::ToTensorOp>(
      loc, tensorType, alloc, true, true);
  propagateWasBoolToInt8Attr(op.getOperation(), loadedTensor.getDefiningOp(),
                             rewriter);
  if (mayImplicitTransposeWithLastAxis) {
    auto markOp = rewriter.create<annotation::MarkOp>(loc, loadedTensor);
    markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                    UnitAttr::get(rewriter.getContext()));
  }

  // Case 1: cast(mask) → inactive is 0. Cover fp (uitofp/sitofp) and int
  // (extui/extsi). Case 2: keep prior tensor as-is.
  Value otherVal = tensorOther;
  if (Value remappedOther = rewriter.getRemappedValue(tensorOther))
    otherVal = remappedOther;

  bool otherIsZeroOnInactive = false;
  if (auto uitofp = tensorOther.getDefiningOp<arith::UIToFPOp>())
    otherIsZeroOnInactive = (uitofp.getIn() == mask);
  else if (auto sitofp = tensorOther.getDefiningOp<arith::SIToFPOp>())
    otherIsZeroOnInactive = (sitofp.getIn() == mask);
  else if (auto extui = tensorOther.getDefiningOp<arith::ExtUIOp>())
    otherIsZeroOnInactive = (extui.getIn() == mask);
  else if (auto extsi = tensorOther.getDefiningOp<arith::ExtSIOp>())
    otherIsZeroOnInactive = (extsi.getIn() == mask);

  if (otherIsZeroOnInactive) {
    auto empty = rewriter.create<tensor::EmptyOp>(loc, tensorType.getShape(),
                                                  tensorType.getElementType());
    Value zero = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getZeroAttr(tensorType.getElementType()));
    otherVal =
        rewriter
            .create<linalg::FillOp>(loc, ValueRange{zero}, ValueRange{empty})
            .getResult(0);
  }

  if (Value remappedMask = rewriter.getRemappedValue(mask))
    mask = remappedMask;

  Value result =
      rewriter.create<arith::SelectOp>(loc, mask, loadedTensor, otherVal);
  rewriter.replaceOp(op, result);
  return success();
}

Value loadPadding(LoadOp op, Type element,
                  ConversionPatternRewriter &rewriter) {
  TypedAttr padding = rewriter.getZeroAttr(element);
  if (op.getPadding() == PaddingOption::PAD_NAN) {
    auto floating = cast<FloatType>(element);
    padding =
        FloatAttr::get(floating, APFloat::getNaN(floating.getFloatSemantics()));
  }
  return rewriter.create<arith::ConstantOp>(op.getLoc(), padding);
}

// Cache policies belong to individual GM transfers. Several loads may
// share the same view with different policies.
static void setLoadAttrs(LoadOp op, Operation *transfer, PatternRewriter &rw) {
  auto cache = op.getCache();
  if (cache == CacheModifier::CA || cache == CacheModifier::CG ||
      cache == CacheModifier::CV)
    transfer->setAttr("cache_modifier",
                      rw.getStringAttr(stringifyCacheModifier(cache)));
  if (op.getIsVolatile() && !isa<LLVM::LoadOp>(transfer))
    transfer->setAttr("isVolatile", rw.getBoolAttr(true));
  propagateWasBoolToInt8Attr(op, transfer, rw);
}

void copyFromView(LoadOp op, Value source, Value buffer,
                  ConversionPatternRewriter &rw) {
  auto copy = rw.create<memref::CopyOp>(op.getLoc(), source, buffer);
  setLoadAttrs(op, copy, rw);
}

FailureOr<Value> emitLoadLane(LoadOp op, LaneAddress addr,
                              ConversionPatternRewriter &rw) {
  Location loc = op.getLoc();
  Value result;
  if (op.getIsVolatile()) {
    auto pointer = nativeAddress(addr, loc, rw);
    if (failed(pointer))
      return failure();
    Type physical = cast<MemRefType>(addr.base.getType()).getElementType();
    result = rw.create<LLVM::LoadOp>(loc, physical, *pointer, 0, true);
  } else {
    Value view = accessView(addr, {rw.getIndexAttr(1)}, {1}, loc, rw);
    Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
    result = rw.create<memref::LoadOp>(loc, view, ValueRange{zero});
  }
  setLoadAttrs(op, result.getDefiningOp(), rw);
  result =
      castMemoryElement(result, getElementTypeOrSelf(op.getType()), loc, rw);
  if (!result)
    return failure();
  return result;
}

static FailureOr<Value> loadElement(LoadOp op, const AccessInfo &access,
                                    ValueRange indices,
                                    ConversionPatternRewriter &rw) {
  auto addr = getLaneAddress(access.info, indices, op.getLoc(), rw);
  if (failed(addr))
    return failure();
  return emitLoadLane(op, *addr, rw);
}

static Value copyTileToTensor(LoadOp op, Value source, RankedTensorType tile,
                              ConversionPatternRewriter &rw) {
  Location loc = op.getLoc();
  Value buffer = rw.create<memref::AllocOp>(
      loc, MemRefType::get(tile.getShape(), tile.getElementType()));
  copyFromView(op, source, buffer, rw);
  return rw.create<bufferization::ToTensorOp>(loc, tile, buffer, true, true);
}

LogicalResult emitLoadFromView(triton::LoadOp op,
                               triton::LoadOp::Adaptor adaptor, Value ptr,
                               const MaskState *rectangle,
                               const MemoryBoundary *boundary,
                               ConversionPatternRewriter &rewriter) {
  // The legacy adapter starts in vector mode. A previous TT module must
  // not decide how to transpose a load in this module.
  return emitLoadFromViewImpl(op, adaptor, ptr, rectangle, boundary,
                              /*requiresCube=*/false, rewriter);
}

static LogicalResult emitLoadFromViewImpl(triton::LoadOp op,
                                          triton::LoadOp::Adaptor adaptor,
                                          Value ptr, const MaskState *rectangle,
                                          const MemoryBoundary *boundary,
                                          bool requiresCube,
                                          ConversionPatternRewriter &rewriter,
                                          ptr::PtrAnalysis *analysis) {
  auto mask = op.getMask();
  auto other = adaptor.getOther();
  auto loc = op.getLoc();
  bool isScalarLoad = !isa<ShapedType>(op.getResult().getType());
  // handling scalar
  if (isScalarLoad) {
    Value scalarMemref = ptr;

    auto resTy = op.getResult().getType();
    auto idxZero =
        rewriter.create<arith::ConstantOp>(loc, rewriter.getIndexAttr(0));
    auto createScalarLoad = [&]() -> Value {
      auto load = rewriter.create<memref::LoadOp>(loc, resTy, scalarMemref,
                                                  idxZero.getResult());
      setLoadAttrs(op, load, rewriter);
      return load.getResult();
    };
    if (!mask) {
      rewriter.replaceOp(op, createScalarLoad());
      return success();
    }

    // Keep scalar results scalar, and guard the access itself: a select after
    // an unconditional load would still read a masked-off, possibly invalid
    // address.
    auto ifOp = rewriter.create<scf::IfOp>(loc, TypeRange{resTy},
                                           adaptor.getMask(), true);
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&ifOp.getThenRegion().front());
      rewriter.create<scf::YieldOp>(loc, createScalarLoad());

      rewriter.setInsertionPointToStart(&ifOp.getElseRegion().front());
      Value inactiveValue = adaptor.getOther();
      if (!inactiveValue) {
        // Without `other`, the inactive value is undefined. Choose zero
        // without accessing memory or introducing a tensor temporary.
        inactiveValue = rewriter.create<arith::ConstantOp>(
            loc, resTy, rewriter.getZeroAttr(resTy));
      }
      rewriter.create<scf::YieldOp>(loc, inactiveValue);
    }
    rewriter.replaceOp(op, ifOp.getResults());
    return success();
  }

  auto memRefType = dyn_cast<MemRefType>(ptr.getType());
  if (!memRefType)
    return rewriter.notifyMatchFailure(
        op, "LoadOp expects a memref, not a memref of pointers");
  bool mayImplicitTransposeWithLastAxis =
      requiresCube &&
      !op->hasAttr(ConverterUtils::GeneratedByMakeTensorPtrTAG) &&
      mlir::ConverterUtils::isaPermutedMemRefType(memRefType);
  if (mayImplicitTransposeWithLastAxis) {
    Value origin = ptr;
    while (auto arg = dyn_cast<BlockArgument>(origin)) {
      auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
      if (!loop || !arg.getArgNumber())
        break;
      origin = loop.getInitArgs()[arg.getArgNumber() - 1];
    }
    if (auto cast = origin.getDefiningOp<memref::ReinterpretCastOp>())
      mayImplicitTransposeWithLastAxis =
          ConverterUtils::getLastStrideOfReinterpretCastOp(cast) != 1;
  }
  auto memRefShape = memRefType.getShape();
  auto memRefElementType = memRefType.getElementType();

  Value allocOp;
  Value reusablePadding;
  // A non-splat other is selected on the tensor after the copy. Keep the
  // original insert_slice in that case, or the inactive lanes would be lost.
  Value scalarOther = other && mask
                          ? ConverterUtils::getScalarValue(other, loc, rewriter)
                          : Value{};
  auto writeback = matchWriteback(op, memRefType);
  if ((other && !scalarOther) || mayImplicitTransposeWithLastAxis)
    writeback.reset();
  if (writeback) {
    auto loopOp = writeback->outer;
    auto insertSliceOp = writeback->insert;
    auto parentLoop = cast<scf::ForOp>(op->getParentOp());
    rewriter.setInsertionPoint(loopOp);
    auto fullMemRefShape =
        cast<RankedTensorType>(loopOp.getInitArgs()[0].getType()).getShape();
    auto fullMemRefType = MemRefType::get(fullMemRefShape, memRefElementType);
    bool disjoint = hasDisjointLoopSlices(parentLoop, loopOp, insertSliceOp);
    if (disjoint && parentLoop == loopOp &&
        canParallelizeRowLoad(op, loopOp, insertSliceOp))
      loopOp->setAttr("hivm.parallel_loop", rewriter.getUnitAttr());
    allocOp = rewriter.create<memref::AllocOp>(loc, fullMemRefType);
    // Reproduce initialization even on zero-trip loops. Reuse padding only
    // when an earlier row cannot have overwritten it.
    if (auto fill = writeback->initialFill) {
      rewriter.create<linalg::FillOp>(loc, ValueRange{fill},
                                      ValueRange{allocOp});
      if (disjoint)
        reusablePadding = fill;
    }
    // The driver only replaces uses dominated by to_tensor at commit.
    // A later address query could otherwise insert its origin or stride
    // samples immediately after the loop, before the new result, and read
    // the forwarded initial value. Cache this carrier before that boundary.
    if (analysis && memRefElementType.isIntOrIndex() &&
        !loopOp.getResult(0).use_empty()) {
      ptr::PtrAnalysis::FailureKind reason;
      if (failed(analysis->analyzeForAccess(loopOp.getResult(0), reason)) &&
          reason == ptr::PtrAnalysis::FailureKind::Invalid)
        return failure();
    }
    rewriter.setInsertionPointAfter(loopOp);
    auto toTensorOp = rewriter.create<bufferization::ToTensorOp>(
        loc, RankedTensorType::get(fullMemRefShape, memRefElementType), allocOp,
        true, true);
    rewriter.replaceAllUsesWith(loopOp->getResult(0), toTensorOp->getResult(0));
    auto offsets = insertSliceOp.getMixedOffsets();
    auto sizes = insertSliceOp.getMixedSizes();
    auto strides = insertSliceOp.getMixedStrides();
    auto allocType = memref::SubViewOp::inferResultType(fullMemRefType, offsets,
                                                        sizes, strides);
    rewriter.setInsertionPoint(op);
    allocOp = rewriter.create<memref::SubViewOp>(
        loc, cast<MemRefType>(allocType), allocOp, offsets, sizes, strides);
    rewriter.replaceAllUsesExcept(insertSliceOp.getResult(),
                                  insertSliceOp.getDest(), insertSliceOp);
    rewriter.eraseOp(insertSliceOp);
  } else {
    allocOp = rewriter.create<memref::AllocOp>(
        loc, MemRefType::get(memRefShape, memRefElementType));
  }

  auto tensorType = RankedTensorType::get(memRefShape, memRefElementType);
  auto finishCopy = [&]() -> LogicalResult {
    if (writeback) {
      // Only the full buffer escapes. A second restrict on an aliasing
      // row view would violate the bufferization contract.
      rewriter.eraseOp(op);
      return success();
    }
    return toTensorAndReplace(op, tensorType, allocOp,
                              mayImplicitTransposeWithLastAxis, loc, rewriter);
  };
  // The caller has already resolved checked GM and tile coordinates.
  if (boundary) {
    const auto &srcOffsets = boundary->gmStarts;
    const auto &dstOffsets = boundary->tileStarts;
    const auto &boundarySizes = boundary->sizes;
    auto padding = op.getPadding();
    if (padding.has_value()) {
      Value padVal = loadPadding(op, memRefElementType, rewriter);
      fillTensorWithOtherForMaskScenario(padVal, allocOp, boundarySizes,
                                         rewriter);
    }
    auto srcSubView = mlir::ConverterUtils::makeSubViewOp(
        ptr, srcOffsets, boundarySizes, loc, rewriter);
    auto dstSubview = mlir::ConverterUtils::makeSubViewOp(
        allocOp, dstOffsets, boundarySizes, loc, rewriter);
    copyFromView(op, srcSubView, dstSubview, rewriter);
    if (mayImplicitTransposeWithLastAxis) {
      auto markOp = rewriter.create<annotation::MarkOp>(loc, dstSubview);
      markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                      UnitAttr::get(rewriter.getContext()));
    }
    return finishCopy();
  }

  if (!mask) {
    assert(!other && "can not input 'other' when 'mask' is not set");
    if (auto unrealizedCastOp =
            ptr.getDefiningOp<UnrealizedConversionCastOp>()) {
      // TODO : not support handle  associate with "module"
      // hint : can be handled in Linearize
      op->emitError("meeting unexpected UCC in LoadConverter!");
      return failure();
    }
    copyFromView(op, ptr, allocOp, rewriter);
    if (mayImplicitTransposeWithLastAxis) {
      auto markOp = rewriter.create<annotation::MarkOp>(loc, allocOp);
      markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                      UnitAttr::get(rewriter.getContext()));
    }
    return finishCopy();
  }

  if (!rectangle) {
    return rewriter.notifyMatchFailure(
        op, "can not lower uncontinuout masked loads");
  }
  const MaskState &mstate = *rectangle;

  Value tensorOtherBase;
  if (other) {
    if (scalarOther) {
      // Only disjoint slices can reuse the full allocation's padding.
      if (!samePaddingValue(reusablePadding, scalarOther))
        fillTensorWithOtherForMaskScenario(scalarOther, allocOp, mstate.dims,
                                           rewriter);
    } else if (isa<RankedTensorType>(other.getType())) {
      tensorOtherBase = other;
    } else {
      return rewriter.notifyMatchFailure(
          op, "other value used in masked load produced by unsupported "
              "instruction");
    }
  }

  if (auto unrealizedCastOp = ptr.getDefiningOp<UnrealizedConversionCastOp>()) {
    // TODO : not support handle  associate with "module"
    // hint : can be handled in Linearize
    op->emitError("meeting unexpected UCC in LoadConverter!");
    return failure();
  } else {
    if (mstate.isMemrefSubviewValid(ptr, rewriter)) {
      memref::SubViewOp srcSubView = mstate.getSubview(ptr, loc, rewriter);
      memref::SubViewOp dstSubView = mstate.getSubview(allocOp, loc, rewriter);
      MemRefType dstSubViewType = mlir::cast<MemRefType>(dstSubView.getType());

      auto [srcStrides, srcOffset] = dstSubViewType.getStridesAndOffset();
      MemRefType castType = MemRefType::get(
          dstSubViewType.getShape(), dstSubViewType.getElementType(),
          makeStridedLinearLayoutMap(srcStrides, srcOffset,
                                     rewriter.getContext()));
      auto castOp = rewriter.create<memref::CastOp>(loc, castType, dstSubView);
      copyFromView(op, srcSubView, castOp, rewriter);
    }

    if (mayImplicitTransposeWithLastAxis) {
      auto markOp = rewriter.create<annotation::MarkOp>(loc, allocOp);
      markOp->setAttr(MayImplicitTransposeWithLastAxisTAG,
                      UnitAttr::get(rewriter.getContext()));
    }
  }

  if (!tensorOtherBase) {
    return finishCopy();
  }

  return replaceMaskedLoadWithTensorOther(
      op, allocOp, mayImplicitTransposeWithLastAxis, rewriter);
}

// A partial DMA may pad its final transfer unit. Preserve per-lane padding
// across such copies by selecting it afterwards. Scalar fills can stay in
// the destination without keeping a second tile live.
Value initializeLoadBuffer(Value buffer, Value other, Location loc,
                           ConversionPatternRewriter &rewriter,
                           bool partialCopy) {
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

// A non-unit or unknown column stride cannot use a row transfer on
// buffer-based targets. Assemble the active rectangle in a tensor so that
// layout conversion never sees scalar stores into an NZ allocation.
static FailureOr<Value> gatherMatrix(LoadOp op, LoadOp::Adaptor adaptor,
                                     const AccessInfo &access,
                                     ConversionPatternRewriter &rw) {
  Location loc = op.getLoc();
  auto tile = access.tile;
  Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
  Value one = rw.create<arith::ConstantIndexOp>(loc, 1);
  Value tensor = adaptor.getOther();
  if (!tensor)
    tensor =
        rw.create<tensor::EmptyOp>(loc, tile.getShape(), tile.getElementType());

  OpBuilder::InsertionGuard insertion(rw);
  SmallVector<Value> indices;
  SmallVector<scf::ForOp> loops;
  for (unsigned axis = 0; axis < tile.getRank(); ++axis) {
    auto [start, end] = materializeLaneRange(access, axis, zero, loc, rw);
    auto loop = rw.create<scf::ForOp>(loc, start, end, one, ValueRange{tensor});
    loop->setAttr(hivm::ExtractLoadStoreAttr, rw.getUnitAttr());
    loops.push_back(loop);
    rw.setInsertionPointToStart(loop.getBody());
    indices.push_back(loop.getInductionVar());
    tensor = loop.getRegionIterArgs().front();
  }
  auto value = loadElement(op, access, indices, rw);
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

static FailureOr<Value> copyTile(LoadOp op, LoadOp::Adaptor adaptor,
                                 ptr::PtrAnalysis &analysis,
                                 RankedTensorType tile,
                                 ConversionPatternRewriter &rw) {
  auto view =
      materializeMemoryPointer(op.getPtr(), adaptor.getPtr(), analysis, rw);
  if (failed(view))
    return failure();
  return copyTileToTensor(op, *view, tile, rw);
}

// On buffer-based targets a direct matrix operand can be transferred on
// Cube. Elementwise consumers and scaled operands read the tile on AIV
// first. Only the latter should split independent rows between sub-blocks.
static bool hasVectorConsumers(LoadOp load) {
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
                                ptr::PtrAnalysis &analysis,
                                const AccessInfo &access, MatrixLoad plan,
                                int64_t run, bool regBase,
                                ConversionPatternRewriter &rw) {
  auto rows = [&](int64_t width) {
    bool parallel =
        plan == MatrixLoad::DynamicPitch && (regBase || hasVectorConsumers(op));
    return emitSlices(op, adaptor, access, {1}, width, 1, SliceKind::Matrix,
                      parallel, rw);
  };
  auto gather = [&] { return gatherMatrix(op, adaptor, access, rw); };
  if (plan == MatrixLoad::Gather)
    return gather();

  Location loc = op.getLoc();
  auto tile = access.tile;
  bool pitched = plan == MatrixLoad::DynamicPitch;
  int64_t width = tile.getDimSize(1);
  Value condition;
  if (plan != MatrixLoad::Rows) {
    const auto &axis = access.info.offsets.axes[pitched ? 0 : 1];
    Value stride =
        getValueOrCreateConstantIndexOp(rw, loc, remapBound(axis.stride, rw));
    Value limit = rw.create<arith::ConstantIndexOp>(loc, pitched ? width : 1);
    auto cmp = pitched ? arith::CmpIPredicate::sge : arith::CmpIPredicate::eq;
    condition = rw.create<arith::CmpIOp>(loc, cmp, stride, limit);
  }
  // Cube can fold a scalar fill into the row DMA. With no active rows or
  // columns that DMA never runs. Keep the pad explicit on the empty path.
  Value other = adaptor.getOther();
  const auto *bounds = access.bounds();
  Value scalarPad = bounds && other
                        ? ConverterUtils::getScalarValue(other, loc, rw)
                        : Value{};
  if (scalarPad) {
    for (OpFoldResult size : bounds->dims) {
      if (auto extent = getConstantIntValue(size)) {
        if (*extent <= 0)
          return other;
        continue;
      }
      Value extent =
          getValueOrCreateConstantIndexOp(rw, loc, remapBound(size, rw));
      Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
      Value active = rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt,
                                              extent, zero);
      condition =
          condition
              ? rw.create<arith::AndIOp>(loc, condition, active).getResult()
              : active;
    }
  }
  if (!condition)
    return rows(run);
  auto choice = rw.create<scf::IfOp>(loc, TypeRange{tile}, condition, true);
  OpBuilder::InsertionGuard guard(rw);
  rw.setInsertionPointToStart(choice.thenBlock());
  auto fast = pitched ? copyTile(op, adaptor, analysis, tile, rw)
                      : rows(plan == MatrixLoad::Rows ? run : width);
  if (failed(fast))
    return failure();
  rw.create<scf::YieldOp>(loc, *fast);
  rw.setInsertionPointToStart(choice.elseBlock());
  if (plan == MatrixLoad::Rows) {
    // Keep the fill in the same memory space as the row copy. Yielding
    // the original tensor here can require an unsupported cross-core copy.
    auto type = MemRefType::get(tile.getShape(), tile.getElementType());
    Value buffer = rw.create<memref::AllocOp>(loc, type);
    initializeLoadBuffer(buffer, scalarPad, loc, rw, false);
    Value pad =
        rw.create<bufferization::ToTensorOp>(loc, tile, buffer, true, true);
    rw.create<scf::YieldOp>(loc, pad);
    return choice.getResult(0);
  }
  auto fallback = pitched ? rows(width) : gather();
  if (failed(fallback))
    return failure();
  rw.create<scf::YieldOp>(loc, *fallback);
  return choice.getResult(0);
}

// Only positive strides use a DMA view. A zero stride reads one address
// once, and negative strides use the original lane addresses.
// The non-positive arm starts with one exact read. Only a negative stride
// needs more lanes.
static FailureOr<Value> loadAndSplat(LoadOp op, const AccessInfo &access,
                                     Value zero,
                                     ConversionPatternRewriter &rw) {
  SmallVector<Value> origin(access.tile.getRank(), zero);
  auto scalar = loadElement(op, access, origin, rw);
  if (failed(scalar))
    return failure();
  return rw.create<triton::SplatOp>(op.getLoc(), access.tile, *scalar)
      .getResult();
}

LogicalResult emitDynamicStrideLoad(LoadOp op, LoadOp::Adaptor adaptor,
                                    ptr::PtrAnalysis &analysis,
                                    const AccessInfo &access,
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
    auto copied = copyTile(op, adaptor, analysis, tile, rw);
    if (failed(copied))
      return failure();
    rw.create<scf::YieldOp>(loc, *copied);

    rw.setInsertionPointToStart(choice.elseBlock());
    auto initial = loadAndSplat(op, access, zero, rw);
    if (failed(initial))
      return failure();
    Value uniform =
        rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, stride, zero);
    Value end = rw.create<arith::SelectOp>(loc, uniform, one, size);
    auto loop = rw.create<scf::ForOp>(loc, one, end, one, ValueRange{*initial});
    rw.setInsertionPointToStart(loop.getBody());
    Value iv = loop.getInductionVar();
    auto value = loadElement(op, access, iv, rw);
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

} // namespace mlir::triton::memory_access
