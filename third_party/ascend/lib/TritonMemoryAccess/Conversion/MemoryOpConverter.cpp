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

#include "MemoryOpConverter.h"
#include "ascend/include/Utils/DebugUtils.h"
#include "ascend/include/Utils/InterleaveOptimization.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "Utils/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/Value.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MathExtras.h"

#include <cassert>
#include <numeric>
#include <type_traits>

#define DEBUG_TYPE "triton-memory-op-converter"

namespace MemoryOpConverter {

using namespace mlir;
using namespace triton;

bool hasDmaAtomic(triton::AtomicRMWOp op) {
  Type type = getElementTypeOrSelf(op.getType());
  auto kind = op.getAtomicRmwOp();
  return (type.isF16() || type.isBF16() || type.isF32() || type.isInteger(8) ||
          type.isInteger(16) || type.isInteger(32)) &&
         (kind == RMWOp::ADD || kind == RMWOp::FADD || kind == RMWOp::MAX ||
          kind == RMWOp::MIN);
}

static hfusion::AtomicKind getHFusionAtomicKind(RMWOp kind) {
  static const std::map<RMWOp, hfusion::AtomicKind> kinds = {
      {RMWOp::ADD, hfusion::AtomicKind::ADD},
      {RMWOp::FADD, hfusion::AtomicKind::ADD},
      {RMWOp::OR, hfusion::AtomicKind::OR},
      {RMWOp::XOR, hfusion::AtomicKind::XOR},
      {RMWOp::AND, hfusion::AtomicKind::AND},
      {RMWOp::MIN, hfusion::AtomicKind::MIN},
      {RMWOp::UMIN, hfusion::AtomicKind::UMIN},
      {RMWOp::MAX, hfusion::AtomicKind::MAX},
      {RMWOp::UMAX, hfusion::AtomicKind::UMAX},
      {RMWOp::XCHG, hfusion::AtomicKind::XCHG},
  };
  return kinds.at(kind);
}

static constexpr llvm::StringLiteral kAlreadySyncAttr = "already_sync";

// Consume the proven source rectangle and remap its numerical bounds.
// A missing rectangle is a dispatch error; conversion never reanalyzes masks.
static LogicalResult getAccessRectangle(const MaskState *rectangle,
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

LogicalResult
LoadConverter::matchAndRewrite(triton::LoadOp op, OpAdaptor adaptor,
                               ConversionPatternRewriter &rewriter) const {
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
        op.getPtr(), ptr, op.getBoundaryCheck(), pointerInfos, rewriter);
    if (failed(resolved))
      return rewriter.notifyMatchFailure(
          op, "unable to materialize the load pointer as a memref");
    ptr = resolved->view;
    clampedAxes = std::move(resolved->clampedAxes);
  }

  std::optional<MemoryBoundary> boundary;
  if (!isScalarLoad && !op.getBoundaryCheck().empty()) {
    auto resolved = getMemoryBoundary(op.getPtr(), op.getBoundaryCheck(),
                                      clampedAxes, pointerInfos, rewriter);
    if (failed(resolved))
      return rewriter.notifyMatchFailure(op, "missing block boundary facts");
    boundary = std::move(*resolved);
  }

  MaskState mappedMask;
  const MaskState *mask = nullptr;
  if (op.getMask() && !isScalarLoad && op.getBoundaryCheck().empty()) {
    if (failed(getAccessRectangle(rectangle, rewriter, mappedMask)))
      return rewriter.notifyMatchFailure(
          op, "can not lower uncontinuout masked loads");
    mask = &mappedMask;
  }
  bool tryDeinterleave = !isScalarLoad && !op.getMask() && pairedLoads &&
                         pairedLoads->contains(op);
  return emitLoad(op, adaptor, ptr, mask, boundary ? &*boundary : nullptr,
                  tryDeinterleave, rewriter);
}

// lowering tt.atomicRMW to linalg.generic
// If atomic op's return value is used by other op as it's the old value stored
// at the ptrwe will use tt.load to get it
//
// example:
// input:
//  %return_value = tt.atomic_rmw fadd, acq_rel, gpu,
//     %output_memref, %input_tensor, %mask :
//             (tensor<256x!tt.ptr<f32>>, tensor<256xf32>, tensor<256xi1>)
//                       -> tensor<256xf32>
//
// output:
//  memref.copy %output_memref, %ub_buf : memref<?xf32> to memref<?xf32>
//  %17 = bufferization.to_tensor %alloc_3 restrict writable : memref<256xf32>
//  linalg.generic
//    {indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]}
//    ins(%output_memref, %masked_input_memref : memref<?xf32>, memref<?xf32>)
//    outs(%subview_2 : memref<?xf32>)
//    attrs = {GenericAtomicRMW = "fadd", MemSemantic = "acq_rel",
//                                        MemSyncScope = "gpu"} {
//    ^bb0(%in: f32, %in_9: f32, %out: f32):
//      %25 = arith.addf %in, %in_9 : f32
//      linalg.yield %25 : f32
//    }
LogicalResult
AtomicRMWConverter::matchAndRewrite(triton::AtomicRMWOp op, OpAdaptor adaptor,
                                    ConversionPatternRewriter &rewriter) const {
  auto ptr = adaptor.getPtr();
  auto val = adaptor.getVal();
  auto loc = op.getLoc();
  auto mask = op.getMask();
  auto rmwOp = op.getAtomicRmwOp();
  bool isHardwareSupported = hasDmaAtomic(op);
  bool hasUsedReturn = !op.getResult().use_empty();
  // Block lowering supports DMA, plus an unused XCHG. Software fetch-and-update
  // uses the primitive's own result in atomicLane, never a separate GM copy.
  if (!isHardwareSupported && (rmwOp != RMWOp::XCHG || hasUsedReturn))
    return rewriter.notifyMatchFailure(op, "atomic requires lane lowering");
  auto resType = dyn_cast<TensorType>(op.getResult().getType());
  insertDebugNop(loc, rewriter);
  insertDebugNopForMask(mask, rewriter);

  FailureOr<Value> resolvedPtr =
      materializeMemoryPointer(op.getPtr(), ptr, pointerInfos, rewriter);
  if (failed(resolvedPtr))
    return rewriter.notifyMatchFailure(
        op, "unable to materialize the atomic RMW pointer as a memref");
  ptr = *resolvedPtr;
  auto ptrType = dyn_cast<MemRefType>(ptr.getType());
  if (!resType)
    return rewriter.notifyMatchFailure(
        op, "atomicRMWConverter: scalar will be handled by "
            "memory operation preparation");
  if (!ptrType)
    return rewriter.notifyMatchFailure(
        op, "AtomicRMWOp expects a memref, not a memref of pointers");

  auto dmaKind = rmwOp == RMWOp::MIN   ? hivm::AtomicKind::MIN
                 : rmwOp == RMWOp::MAX ? hivm::AtomicKind::MAX
                                       : hivm::AtomicKind::ADD;
  auto atomicKind = hivm::AtomicKindAttr::get(rewriter.getContext(), dmaKind);

  auto dstMemref = ptr;
  Value inputVal = val;

  // Tensor inputs use dense local storage. Destination GM offsets and strides
  // belong to the pointer operand and must not be copied into this buffer type.
  auto getInputMemref = [&]() -> Value {
    if (isa<MemRefType>(inputVal.getType()))
      return inputVal;
    auto tensorType = cast<RankedTensorType>(inputVal.getType());
    auto inputType =
        MemRefType::get(tensorType.getShape(), tensorType.getElementType());
    if (rmwOp == RMWOp::XCHG && !compileOn91095Flag) {
      // A2/A3 dead-store elimination can erase XCHG on a direct allocation
      // because the backend op lacks read effects. Preserve the legacy view
      // boundary, with strides from the value rather than the GM pointer.
      auto layout =
          StridedLayoutAttr::get(rewriter.getContext(), ShapedType::kDynamic,
                                 inputType.getStridesAndOffset().first);
      inputType = MemRefType::get(tensorType.getShape(),
                                  tensorType.getElementType(), layout);
    }
    return rewriter.create<bufferization::ToMemrefOp>(loc, inputType, inputVal);
  };
  auto inputMemref = getInputMemref();
  auto inputMemrefType = cast<MemRefType>(inputMemref.getType());

  bool hasContinuousMaskSubview = false;
  MaskState mstate;
  if (mask) {
    auto constantMask = mask.getDefiningOp<arith::ConstantOp>();
    if (constantMask && matchPattern(mask, m_Zero())) {
      if (hasUsedReturn)
        rewriter.replaceOpWithNewOp<tensor::EmptyOp>(op, resType.getShape(),
                                                     resType.getElementType());
      else
        rewriter.eraseOp(op);
      return success();
    }
    if (failed(getAccessRectangle(rectangle, rewriter, mstate)))
      return rewriter.notifyMatchFailure(op,
                                         "atomic requires a proven rectangle");
    if (!matchPattern(mask, m_One())) {
      // For dstMemref (store output), use subview to maintain reference to
      // original memref. For inputVal (store input), use tensor.extract_slice
      // to keep tensor semantics.
      dstMemref = mstate.getSubview(ptr, loc, rewriter);
      hasContinuousMaskSubview = true;
      if (isHardwareSupported) {
        auto inputTensorType = RankedTensorType::get(
            inputMemrefType.getShape(), inputMemrefType.getElementType());
        if (!isa<RankedTensorType>(inputVal.getType()))
          inputVal = rewriter.create<bufferization::ToTensorOp>(
              loc, inputTensorType, inputMemref, true, true);
        inputVal = mstate.getExtractSlice(inputVal, loc, rewriter);
      } else {
        inputMemref = mstate.getSubview(inputMemref, loc, rewriter);
      }
    }
  }

  bool needsReturnValueLock = hasUsedReturn && isHardwareSupported;
  auto markUnordered = [&](Operation *lockOp) {
    lockOp->setAttr(hivm::SyncBlockLockUnorderedAttr::name,
                    rewriter.getUnitAttr());
  };
  Value returnValueLock;
  if (hasUsedReturn) {
    auto tensorType =
        RankedTensorType::get(ptrType.getShape(), ptrType.getElementType());
    auto alloc = rewriter.create<memref::AllocOp>(
        loc, MemRefType::get(ptrType.getShape(), ptrType.getElementType()));
    Value copySrc = ptr;
    Value copyDst = alloc;
    if (hasContinuousMaskSubview) {
      // Masked-off atomic results are undefined. Copy only the active region
      // so the old-value read and the atomic store use the same address view.
      copySrc = dstMemref;
      copyDst = mstate.getSubview(alloc, loc, rewriter);
    }
    if (needsReturnValueLock) {
      auto lockType = MemRefType::get({1}, rewriter.getI64Type());
      auto lockVar =
          rewriter.create<hivm::CreateSyncBlockLockOp>(loc, lockType, Value());
      markUnordered(lockVar);
      returnValueLock = lockVar.getResult();
      markUnordered(
          rewriter.create<hivm::SyncBlockLockOp>(loc, returnValueLock));
    }
    rewriter.create<memref::CopyOp>(loc, copySrc, copyDst);
    Value tensorToReplace = rewriter.create<bufferization::ToTensorOp>(
        loc, tensorType, alloc, true /* restrict */, true /* writable */);
    rewriter.replaceOp(op, tensorToReplace);
  }

  if (isHardwareSupported) {
    auto storeOp = rewriter.create<hivm::StoreOp>(
        op.getLoc(), TypeRange{}, inputVal, dstMemref, atomicKind);
    if (needsReturnValueLock) {
      // The return-value copy and the atomic update must be one critical
      // section. Mark the store so HIVM does not add another lock.
      storeOp->setAttr(kAlreadySyncAttr, rewriter.getUnitAttr());
      markUnordered(
          rewriter.create<hivm::SyncBlockUnlockOp>(loc, returnValueLock));
    }
  } else {
    rewriter.create<hfusion::AtomicXchgOp>(op.getLoc(), TypeRange(),
                                           inputMemref, dstMemref);
  }

  if (op.getResult().use_empty()) {
    rewriter.eraseOp(op);
  }
  return success();
}

LogicalResult
AtomicCASConverter::matchAndRewrite(triton::AtomicCASOp op, OpAdaptor adaptor,
                                    ConversionPatternRewriter &rewriter) const {
  // Lower tt.atomic_cas to a single hfusion.atomic_cas.
  // When the result is used, keep it as the op result (old value) — do not
  // split into memref.copy + CAS. NPU-IR must lower that one op with sync
  // scoped to the CAS itself (e.g. inside each scf.while iteration).
  auto ptr = adaptor.getPtr();
  auto cmp = op.getCmp();
  auto val = op.getVal();
  auto loc = op.getLoc();

  FailureOr<Value> resolvedPtr =
      materializeMemoryPointer(op.getPtr(), ptr, pointerInfos, rewriter);
  if (failed(resolvedPtr))
    return rewriter.notifyMatchFailure(
        op, "unable to materialize the atomic CAS pointer as a memref");
  ptr = *resolvedPtr;
  auto resType = dyn_cast<TensorType>(op.getResult().getType());
  if (!resType) {
    return rewriter.notifyMatchFailure(
        op, "atomicCASConverter: scalar will be handled by "
            "memory operation preparation");
  }

  auto type = dyn_cast<MemRefType>(ptr.getType());
  if (!type) {
    // Seen when implicit broadcasting is done late in a chain of
    // operations. The workaround is to broadcast the pointers early in the
    // address calculation. A proper fix is complicated, but at least we can
    // provide a better error message.
    return rewriter.notifyMatchFailure(
        op, "AtomicCASOp expects a memref, not a memref of pointers");
  }

  bool hasUsedReturn = !op.getResult().use_empty();
  if (hasUsedReturn) {
    auto tensorType =
        RankedTensorType::get(type.getShape(), type.getElementType());
    auto casOp = rewriter.create<hfusion::AtomicCasOp>(
        loc, TypeRange{tensorType}, ValueRange{cmp, val}, ptr);
    rewriter.replaceOp(op, casOp.getOutput());
  } else {
    rewriter.create<hfusion::AtomicCasOp>(loc, TypeRange(),
                                          ValueRange{cmp, val}, ptr);
    rewriter.eraseOp(op);
  }
  return success();
}

// getMemoryBoundary clips each checked axis to the tile. A unit axis thus
// contains either no element or its complete element at offset zero. Guard the
// store itself so the backend sees static storage, rather than deriving a
// buffer capacity from a dynamic 0/1 slice on Ascend950.
static LogicalResult
storeWithUnitBoundaryGuard(triton::StoreOp op, Value value, Value pointer,
                           ArrayRef<OpFoldResult> offsets,
                           ArrayRef<OpFoldResult> sizes,
                           ConversionPatternRewriter &rewriter) {
  if (!hacc::utils::isAscend910_95(op->getParentOfType<ModuleOp>()))
    return failure();
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || !type.hasStaticShape())
    return failure();

  SmallVector<OpFoldResult> guardedSizes;
  for (auto [dim, extent] : llvm::enumerate(type.getShape())) {
    if (isConstantIntValue(offsets[dim], 0) &&
        isConstantIntValue(sizes[dim], extent))
      continue;
    if (extent != 1)
      return failure();
    guardedSizes.push_back(sizes[dim]);
  }
  if (guardedSizes.empty())
    return failure();

  Location loc = op.getLoc();
  Value one = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  Value active;
  for (OpFoldResult size : guardedSizes) {
    Value length = getValueOrCreateConstantIndexOp(rewriter, loc, size);
    Value full = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                length, one);
    if (active)
      full = rewriter.create<arith::AndIOp>(loc, active, full);
    active = full;
  }
  auto guard = rewriter.create<scf::IfOp>(loc, active);
  {
    OpBuilder::InsertionGuard insertionGuard(rewriter);
    rewriter.setInsertionPointToStart(guard.thenBlock());
    auto store = rewriter.create<bufferization::MaterializeInDestinationOp>(
        loc, value, pointer);
    store.setWritable(true);
  }
  rewriter.eraseOp(op);
  return success();
}

LogicalResult
StoreConverter::matchAndRewrite(triton::StoreOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {

  // triton store op basic
  auto mask = op.getMask();
  auto loc = op.getLoc();
  insertDebugNopForMask(mask, rewriter);
  auto ptr = adaptor.getPtr();
  auto val = adaptor.getValue();

  auto boundaryCheck = op.getBoundaryCheck();
  auto resolved = materializeBoundaryCheckedMemoryPointer(
      op.getPtr(), ptr, boundaryCheck, pointerInfos, rewriter);
  if (failed(resolved))
    return rewriter.notifyMatchFailure(
        op, "unable to materialize the store pointer as a memref");
  ptr = resolved->view;
  // 1. boundary size check
  if (!boundaryCheck.empty()) {
    auto boundary =
        getMemoryBoundary(op.getPtr(), boundaryCheck, resolved->clampedAxes,
                          pointerInfos, rewriter);
    if (failed(boundary))
      return rewriter.notifyMatchFailure(op, "missing block boundary facts");
    if (succeeded(storeWithUnitBoundaryGuard(op, val, ptr, boundary->tileStarts,
                                             boundary->sizes, rewriter)))
      return success();
    auto srcSlice = mlir::ConverterUtils::makeExtractSliceOp(
        val, boundary->tileStarts, boundary->sizes, loc, rewriter);
    auto dstSubview = mlir::ConverterUtils::makeSubViewOp(
        ptr, boundary->gmStarts, boundary->sizes, loc, rewriter);
    auto storeOp = rewriter.create<bufferization::MaterializeInDestinationOp>(
        loc, srcSlice, dstSubview);
    storeOp.setWritable(true);
    rewriter.eraseOp(op);
    return success();
  }

  // 2. Simple load with no mask
  if (!mask) {
    auto storeOp = rewriter.create<bufferization::MaterializeInDestinationOp>(
        loc, val, ptr);
    storeOp.setWritable(true);
    rewriter.eraseOp(op);
    return success();
  }

  // 3. Use the already analyzed rectangular mask to bound the store.
  MaskState mstate;
  auto isContMask = getAccessRectangle(rectangle, rewriter, mstate);

  if (isContMask.failed()) {
    return failure();
  }
  LLVM_DEBUG({ llvm::dbgs() << *getModuleOpFromOperation(op) << "\n"; });
  auto srcSlice = mstate.getExtractSlice(val, loc, rewriter);
  auto dstSubview = mstate.getSubview(ptr, loc, rewriter);
  auto storeOp = rewriter.create<bufferization::MaterializeInDestinationOp>(
      loc, srcSlice, dstSubview);
  storeOp.setWritable(true);
  rewriter.eraseOp(op);
  return success();
}

} // namespace MemoryOpConverter

namespace mlir::triton::memory_access {
namespace {
constexpr llvm::StringLiteral kIndirectAtomicBuiltin =
    "__builtin_indirect_atomic";

FailureOr<Attribute> getZeroAttr(Type elementType, PatternRewriter &rewriter) {
  if (auto floatType = dyn_cast<FloatType>(elementType))
    return rewriter.getFloatAttr(floatType, 0.0);
  if (auto intType = dyn_cast<IntegerType>(elementType))
    return rewriter.getIntegerAttr(intType, 0);
  return failure();
}

FailureOr<Value> createSplatConstantTensor(Location loc,
                                           RankedTensorType tensorType,
                                           Attribute splatAttr,
                                           PatternRewriter &rewriter) {
  if (!tensorType.hasStaticShape()) {
    return failure();
  }
  auto constant = rewriter.create<arith::ConstantOp>(
      loc, tensorType, DenseElementsAttr::get(tensorType, splatAttr));
  return constant.getResult();
}

FailureOr<Value> createZeroTensor(Location loc, RankedTensorType tensorType,
                                  PatternRewriter &rewriter) {
  auto zeroAttr = getZeroAttr(tensorType.getElementType(), rewriter);
  if (failed(zeroAttr)) {
    return failure();
  }
  return createSplatConstantTensor(loc, tensorType, *zeroAttr, rewriter);
}

// Convert i1 mask to i8 before reshape to avoid hardware alignment issues.
// Directly reshaping 2x3xi1 to 6xi1 without casting leads to incorrect memory
// layout: Expected: 1 1 1 1 1 1 0 0 Actual (due to i8 alignment padding): 1 1 1
// 0 0 0 0 0, 1 1 1 0 0 0 0 0 This layout mismatch breaks mask matching and
// causes accuracy errors. Casting to i8 first ensures proper element packing
// without alignment padding.
Value castMaskToI8(Location loc, Value maskValue, PatternRewriter &rewriter) {
  Type maskType = maskValue.getType();
  if (auto tensorType = dyn_cast<RankedTensorType>(maskType)) {
    auto targetType =
        RankedTensorType::get(tensorType.getShape(), rewriter.getI8Type());
    return rewriter.create<arith::ExtUIOp>(loc, targetType, maskValue);
  }
  return rewriter.create<arith::ExtUIOp>(loc, rewriter.getI8Type(), maskValue);
}

// Converts inputValue into a 1D tensor of type flatTensorType.
// This 1D flattening is mandatory: the low-level SIMT execution model only
// supports 1D tensor. If inputValue is scalar-like, it is first splatted to
// expandedTensorShape and then reshaped into the flattened 1D tensor type.
FailureOr<Value> createFlattenedTensorValue(
    Location loc, Value inputValue, ArrayRef<int64_t> expandedTensorShape,
    RankedTensorType flatTensorType, PatternRewriter &rewriter) {
  Value flattenedValue = inputValue;
  if (auto inputTensorType = dyn_cast<RankedTensorType>(inputValue.getType())) {
    if (!inputTensorType.hasStaticShape()) {
      return failure();
    }
    if (inputTensorType != flatTensorType) {
      if (inputTensorType.getNumElements() != flatTensorType.getNumElements()) {
        return failure();
      }
      flattenedValue =
          rewriter.create<triton::ReshapeOp>(loc, flatTensorType, inputValue);
    }
    return flattenedValue;
  }

  auto expandedTensorType = RankedTensorType::get(
      expandedTensorShape, flatTensorType.getElementType());
  Value splatValue =
      rewriter.create<triton::SplatOp>(loc, expandedTensorType, inputValue);
  if (expandedTensorType == flatTensorType) {
    return splatValue;
  }
  auto reshape =
      rewriter.create<triton::ReshapeOp>(loc, flatTensorType, splatValue);
  return reshape.getResult();
}

// Restores a flattened 1D tensor result to targetTensorType, which is the
// destination result tensor type expected by the original Triton op.
Value restoreFlattenedTensorShape(Location loc, Value flatTensorValue,
                                  RankedTensorType targetTensorType,
                                  PatternRewriter &rewriter) {
  if (cast<RankedTensorType>(flatTensorValue.getType()) == targetTensorType) {
    return flatTensorValue;
  }
  return rewriter.create<triton::ReshapeOp>(loc, targetTensorType,
                                            flatTensorValue);
}

std::optional<llvm::StringRef> normalizeRmwOperate(RMWOp op) {
  switch (op) {
  case RMWOp::ADD:
  case RMWOp::FADD:
    return llvm::StringRef("add");
  case RMWOp::MAX:
  case RMWOp::UMAX:
    return llvm::StringRef("max");
  case RMWOp::MIN:
  case RMWOp::UMIN:
    return llvm::StringRef("min");
  case RMWOp::XCHG:
    return llvm::StringRef("xchg");
  case RMWOp::AND:
    return llvm::StringRef("and");
  case RMWOp::OR:
    return llvm::StringRef("or");
  case RMWOp::XOR:
    return llvm::StringRef("xor");
  default:
    return std::nullopt;
  }
}

Value createIndirectAtomicCustom(Location loc,
                                 RankedTensorType customResultType,
                                 ValueRange inputs, ValueRange outputs,
                                 llvm::StringRef operate,
                                 PatternRewriter &rewriter) {
  auto custom = rewriter.create<hivm::CustomOp>(
      loc, TypeRange{customResultType}, kIndirectAtomicBuiltin, inputs, outputs,
      ValueRange{});
  custom->setAttr("symbol", rewriter.getStringAttr(kIndirectAtomicBuiltin));
  custom->setAttr("extra_attr",
                  rewriter.getStringAttr(("operate=" + operate).str()));
  custom->setAttr("hivm.pipe", hivm::PipeAttr::get(rewriter.getContext(),
                                                   hivm::PIPE::PIPE_V));
  custom->setAttr(
      "hivm.tcore_type",
      hivm::TCoreTypeAttr::get(rewriter.getContext(), hivm::TCoreType::VECTOR));
  custom->setAttr("hivm.vf_mode", hivm::VFModeAttr::get(rewriter.getContext(),
                                                        hivm::VFMode::SIMT));
  return custom->getResult(0);
}

Value updatedAtomicValue(AtomicRMWOp op, Value old, Value val, OpBuilder &b) {
  Location loc = op.getLoc();
  switch (op.getAtomicRmwOp()) {
  case RMWOp::ADD:
    return b.create<arith::AddIOp>(loc, old, val);
  case RMWOp::FADD:
    return b.create<arith::AddFOp>(loc, old, val);
  case RMWOp::AND:
    return b.create<arith::AndIOp>(loc, old, val);
  case RMWOp::OR:
    return b.create<arith::OrIOp>(loc, old, val);
  case RMWOp::XOR:
    return b.create<arith::XOrIOp>(loc, old, val);
  case RMWOp::MIN:
    return isa<FloatType>(val.getType())
               ? Value(b.create<arith::MinimumFOp>(loc, old, val))
               : Value(b.create<arith::MinSIOp>(loc, old, val));
  case RMWOp::MAX:
    return isa<FloatType>(val.getType())
               ? Value(b.create<arith::MaximumFOp>(loc, old, val))
               : Value(b.create<arith::MaxSIOp>(loc, old, val));
  case RMWOp::UMIN:
    return b.create<arith::MinUIOp>(loc, old, val);
  case RMWOp::UMAX:
    return b.create<arith::MaxUIOp>(loc, old, val);
  case RMWOp::XCHG:
    return val;
  }
  llvm_unreachable("unknown Triton atomic kind");
}

Value singleton(Value val, Location loc, OpBuilder &b) {
  return b.create<tensor::FromElementsOp>(
      loc, RankedTensorType::get({1}, val.getType()), ValueRange{val});
}

// Use the address of the complete view as a zero-offset template base. This
// also handles per-lane pointer bases and nonzero offsets in an input memref.
Value regBaseAtomic(StringRef kind, Value base, Value compare, Value value,
                    Location loc, PatternRewriter &rw) {
  auto type = RankedTensorType::get({1}, value.getType());
  Value zeroOffsets = rw.create<arith::ConstantOp>(
      loc, DenseElementsAttr::get(RankedTensorType::get({1}, rw.getI64Type()),
                                  rw.getI64IntegerAttr(0)));
  SmallVector<Value> inputs{base, zeroOffsets};
  if (compare)
    inputs.push_back(singleton(compare, loc, rw));
  inputs.push_back(singleton(value, loc, rw));
  Value out =
      rw.create<tensor::EmptyOp>(loc, type.getShape(), type.getElementType());
  Value old =
      createIndirectAtomicCustom(loc, type, inputs, ValueRange{out}, kind, rw);
  Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
  return rw.create<tensor::ExtractOp>(loc, old, ValueRange{zero});
}

// Preserve the observed value returned by the target CAS critical section.
Value hfusionAtomicCas(Value base, Value compare, Value value, bool used,
                       Location loc, PatternRewriter &rw) {
  Type element = value.getType();
  auto ref = MemRefType::get({1}, element);
  auto asMemref = [&](Value v) -> Value {
    return rw.create<bufferization::ToMemrefOp>(loc, ref,
                                                singleton(v, loc, rw));
  };
  SmallVector<Type, 1> results;
  if (used)
    results.push_back(RankedTensorType::get({1}, element));
  auto cas = rw.create<hfusion::AtomicCasOp>(
      loc, results, ValueRange{asMemref(compare), asMemref(value)}, base);
  if (!used)
    return {};
  Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
  return rw.create<tensor::ExtractOp>(loc, cas.getOutput(), ValueRange{zero});
}

template <typename Op>
FailureOr<Value> atomicLane(Op op, Value val, Value cmp, Value one,
                            bool templates, ConversionPatternRewriter &rw) {
  Location loc = op.getLoc();
  Type element = val.getType();
  if (op.getScope() == MemSyncScope::SYSTEM)
    return op.emitError(
        "system-scope GM atomics require a system-coherent target primitive");
  if constexpr (std::is_same_v<Op, AtomicRMWOp>) {
    if (op->use_empty() && MemoryOpConverter::hasDmaAtomic(op)) {
      auto scalar = singleton(val, loc, rw);
      auto src = rw.create<bufferization::ToMemrefOp>(
          loc, MemRefType::get({1}, element), scalar);
      auto k = op.getAtomicRmwOp() == RMWOp::MIN   ? hivm::AtomicKind::MIN
               : op.getAtomicRmwOp() == RMWOp::MAX ? hivm::AtomicKind::MAX
                                                   : hivm::AtomicKind::ADD;
      rw.create<hivm::StoreOp>(loc, TypeRange{}, src, one,
                               hivm::AtomicKindAttr::get(rw.getContext(), k));
      return Value{};
    }
  }
  if (!templates && op.getScope() == MemSyncScope::CTA) {
    // One AIV executes the CTA. Volatile scalar accesses keep the target
    // compiler from sharing a GM read between lanes that may alias.
    auto bytes = materializePointerAddress(one, loc, rw);
    if (failed(bytes))
      return failure();
    auto ptrType = LLVM::LLVMPointerType::get(rw.getContext(), 1);
    Value ptr = rw.create<LLVM::IntToPtrOp>(loc, ptrType, *bytes);
    Type storage = cast<MemRefType>(one.getType()).getElementType();
    Value loaded = rw.create<LLVM::LoadOp>(loc, storage, ptr, 0, true);
    Value old = element.isInteger(1)
                    ? Value(rw.create<arith::TruncIOp>(loc, element, loaded))
                    : loaded;
    Value update;
    if constexpr (std::is_same_v<Op, AtomicRMWOp>)
      update = updatedAtomicValue(op, old, val, rw);
    else {
      Type bits = rw.getIntegerType(element.getIntOrFloatBitWidth());
      Value x = old, y = cmp;
      if (element != bits) {
        x = rw.create<arith::BitcastOp>(loc, bits, x);
        y = rw.create<arith::BitcastOp>(loc, bits, y);
      }
      Value equal =
          rw.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, x, y);
      update = rw.create<arith::SelectOp>(loc, equal, val, old);
    }
    if (element.isInteger(1))
      update = rw.create<arith::ExtUIOp>(loc, loaded.getType(), update);
    rw.create<LLVM::StoreOp>(loc, update, ptr, 0, true);
    return old;
  }
  if constexpr (std::is_same_v<Op, AtomicCASOp>) {
    if (!templates && !element.isInteger(1)) {
      return hfusionAtomicCas(one, cmp, val, !op->use_empty(), loc, rw);
    }
  }
  bool nativeRmw = false;
  if constexpr (std::is_same_v<Op, AtomicRMWOp>) {
    nativeRmw = !templates && !element.isInteger(1);
    if (nativeRmw && (op->use_empty() || op.getAtomicRmwOp() == RMWOp::XCHG)) {
      auto type = MemRefType::get({1}, element);
      if (op.getAtomicRmwOp() == RMWOp::XCHG) {
        // Preserve the input view boundary needed by A2/A3 backend DSE.
        auto layout = StridedLayoutAttr::get(
            rw.getContext(), ShapedType::kDynamic, ArrayRef<int64_t>{1});
        type = MemRefType::get({1}, element, layout);
      }
      Value input = rw.create<bufferization::ToMemrefOp>(
          loc, type, singleton(val, loc, rw));
      if (op.getAtomicRmwOp() != RMWOp::XCHG) {
        auto kind = hfusion::AtomicKindAttr::get(
            rw.getContext(),
            MemoryOpConverter::getHFusionAtomicKind(op.getAtomicRmwOp()));
        rw.create<hfusion::AtomicRMWOp>(loc, TypeRange{}, input, one, kind);
        return Value{};
      }
      SmallVector<Type, 1> results;
      if (!op->use_empty())
        results.push_back(RankedTensorType::get({1}, element));
      auto exchange =
          rw.create<hfusion::AtomicXchgOp>(loc, results, input, one);
      if (results.empty())
        return Value{};
      Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
      return rw
          .create<tensor::ExtractOp>(loc, exchange.getOutput(),
                                     ValueRange{zero})
          .getResult();
    }
  }
  if (!templates && !nativeRmw)
    return op.emitError("this GPU-scope atomic requires a RegBase SIMT "
                        "template for an indivisible read and update");
  // HFusion RMW cannot return a tensor with a GM memref destination under
  // the target's destination-style verifier. Reuse the CAS retry below for
  // software fetch-and-update, with the original element width.

  unsigned width = element.getIntOrFloatBitWidth();
  if (width != 8 && width != 16 && width != 32 && width != 64)
    return op.emitError("unsupported element width for GM atomics");
  auto address = materializePointerAddress(one, loc, rw);
  if (failed(address))
    return failure();
  Value bytes = *address, shift;
  unsigned wordWidth = templates ? std::max(width, 32u) : width;
  Type bits = rw.getIntegerType(width), word = rw.getIntegerType(wordWidth);
  if (width < wordWidth) {
    // RegBase implements sub-word atomics with an aligned 32-bit CAS. The
    // other bits of that GM word are carried unchanged on every retry.
    Value three = rw.create<arith::ConstantIntOp>(loc, 3, 64);
    Value byteInWord = rw.create<arith::AndIOp>(loc, bytes, three);
    bytes = rw.create<arith::SubIOp>(loc, bytes, byteInWord);
    shift = rw.create<arith::TruncIOp>(loc, word, byteInWord);
    shift = rw.create<arith::MulIOp>(
        loc, shift, rw.create<arith::ConstantIntOp>(loc, 8, 32));
  }
  auto baseFor = [&](Type t) {
    return createScalarPointerCast(
               rw, loc,
               MemRefType::get({templates ? ShapedType::kDynamic : 1}, t),
               bytes)
        .getResult();
  };
  auto bitcast = [&](Value x, Type type) -> Value {
    return x.getType() == type
               ? x
               : Value(rw.create<arith::BitcastOp>(loc, type, x));
  };
  if (!shift && templates) {
    if constexpr (std::is_same_v<Op, AtomicCASOp>) {
      return bitcast(regBaseAtomic("cas", baseFor(bits), bitcast(cmp, bits),
                                   bitcast(val, bits), loc, rw),
                     element);
    } else {
      if ((op.getAtomicRmwOp() == RMWOp::ADD && isa<IntegerType>(element)) ||
          (op.getAtomicRmwOp() == RMWOp::FADD && element.isF32()))
        return regBaseAtomic("add", baseFor(element), {}, val, loc, rw);
      if (op.getAtomicRmwOp() == RMWOp::XCHG)
        return bitcast(regBaseAtomic("xchg", baseFor(bits), {},
                                     bitcast(val, bits), loc, rw),
                       element);
    }
  }
  Value base = baseFor(word);
  auto laneBits = [&](Value full) -> Value {
    if (!shift)
      return full;
    Value shifted = rw.create<arith::ShRUIOp>(loc, full, shift);
    return rw.create<arith::TruncIOp>(loc, bits, shifted);
  };
  Value keep;
  if (shift) {
    Value mask = rw.create<arith::ConstantIntOp>(loc, (int64_t(1) << width) - 1,
                                                 wordWidth);
    Value atLane = rw.create<arith::ShLIOp>(loc, mask, shift);
    keep = rw.create<arith::XOrIOp>(
        loc, atLane, rw.create<arith::ConstantIntOp>(loc, -1, wordWidth));
  }
  // CAS returns the observed word on success and failure. The next trial
  // consumes that exact word, including concurrent updates to neighboring
  // lanes.
  Value guess = rw.create<arith::ConstantIntOp>(loc, 0, wordWidth);
  auto loop = rw.create<scf::WhileOp>(
      loc, TypeRange{word}, ValueRange{guess},
      [&](OpBuilder &b, Location l, ValueRange args) {
        OpBuilder::InsertionGuard guard(rw);
        rw.setInsertionPoint(b.getInsertionBlock(), b.getInsertionPoint());
        Value old = laneBits(args[0]), wanted;
        if constexpr (std::is_same_v<Op, AtomicRMWOp>) {
          wanted = bitcast(
              updatedAtomicValue(op, bitcast(old, element), val, rw), bits);
        } else {
          Value matches = rw.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq,
                                                   old, bitcast(cmp, bits));
          wanted =
              rw.create<arith::SelectOp>(l, matches, bitcast(val, bits), old);
        }
        if (shift) {
          Value wide = rw.create<arith::ExtUIOp>(l, word, wanted);
          Value part = rw.create<arith::ShLIOp>(l, wide, shift);
          Value rest = rw.create<arith::AndIOp>(l, args[0], keep);
          wanted = rw.create<arith::OrIOp>(l, rest, part);
        }
        Value seen = templates
                         ? regBaseAtomic("cas", base, args[0], wanted, l, rw)
                         : hfusionAtomicCas(base, args[0], wanted, true, l, rw);
        Value retry = rw.create<arith::CmpIOp>(l, arith::CmpIPredicate::ne,
                                               seen, args[0]);
        rw.create<scf::ConditionOp>(l, retry, ValueRange{seen});
      },
      [](OpBuilder &b, Location l, ValueRange args) {
        b.create<scf::YieldOp>(l, args);
      });
  return bitcast(laneBits(loop.getResult(0)), element);
}

} // namespace

void atomicFence(Location loc, ConversionPatternRewriter &rw) {
  auto all = hivm::PipeAttr::get(rw.getContext(), hivm::PIPE::PIPE_ALL);
  rw.create<hivm::PipeBarrierOp>(loc, all);
  rw.create<hivm::DCCIOp>(loc, hivm::DCCIMode::ALL_CACHE_LINES,
                          hivm::DataCacheKind::OUT, Value{});
  rw.create<hivm::PipeBarrierOp>(loc, all);
}

namespace {
// Flatten only the current chunk. In particular, slice masks before widening
// them to i8 so BubbleUp can push the slice through their original producers.
FailureOr<Value> emitAtomicChunk(Location loc, RankedTensorType type,
                                 Value base, Value offsets, Value update,
                                 Value compare, Value mask, StringRef operate,
                                 ConversionPatternRewriter &rw) {
  auto flat =
      RankedTensorType::get({type.getNumElements()}, type.getElementType());
  auto flatten = [&](Value value, Type element) {
    return createFlattenedTensorValue(loc, value, type.getShape(),
                                      flat.clone(element), rw);
  };
  auto flatOffsets = flatten(offsets, rw.getI64Type());
  auto flatUpdate = flatten(update, type.getElementType());
  if (failed(flatOffsets) || failed(flatUpdate))
    return failure();
  SmallVector<Value> inputs{base, *flatOffsets};
  if (compare) {
    auto flatCompare = flatten(compare, type.getElementType());
    if (failed(flatCompare))
      return failure();
    inputs.push_back(*flatCompare);
  }
  inputs.push_back(*flatUpdate);
  if (mask) {
    auto flatMask = flatten(castMaskToI8(loc, mask, rw), rw.getI8Type());
    if (failed(flatMask))
      return failure();
    inputs.push_back(*flatMask);
  }
  auto initial = createZeroTensor(loc, flat, rw);
  if (failed(initial))
    return failure();
  Value old = createIndirectAtomicCustom(loc, flat, inputs,
                                         ValueRange{*initial}, operate, rw);
  return restoreFlattenedTensorShape(loc, old, type, rw);
}

FailureOr<Value> emitAtomicChunks(Operation *op, RankedTensorType type,
                                  Value base, Value offsets, Value update,
                                  Value compare, Value mask, StringRef operate,
                                  ConversionPatternRewriter &rw) {
  // Bound the offset, mask and VF scratch buffers independently of the source
  // tile size. Input loads stay before the atomic; only pure address/mask
  // producers may be sliced into the loops by BubbleUp.
  constexpr int64_t maxChunkElements = 1024;
  Location loc = op->getLoc();
  if (type.getNumElements() <= maxChunkElements)
    return emitAtomicChunk(loc, type, base, offsets, update, compare, mask,
                           operate, rw);
  SmallVector<int64_t> shape(type.getRank(), 1);
  int64_t budget = maxChunkElements;
  // Divisors keep every slice statically shaped, without a dynamic tail.
  for (int i = type.getRank() - 1; i >= 0; --i) {
    shape[i] = std::gcd(type.getDimSize(i), budget);
    budget /= shape[i];
  }
  auto chunkType = type.clone(shape);
  auto bufferType = MemRefType::get(type.getShape(), type.getElementType());
  Value buffer;
  if (!op->use_empty())
    buffer = rw.create<memref::AllocOp>(loc, bufferType);
  {
    OpBuilder::InsertionGuard insertion(rw);
    SmallVector<OpFoldResult> starts, sizes,
        strides(type.getRank(), rw.getIndexAttr(1));
    Value zero = rw.create<arith::ConstantIndexOp>(loc, 0);
    for (auto [i, extent] : llvm::enumerate(type.getShape())) {
      sizes.push_back(rw.getIndexAttr(shape[i]));
      if (shape[i] == extent) {
        starts.push_back(rw.getIndexAttr(0));
        continue;
      }
      Value end = rw.create<arith::ConstantIndexOp>(loc, extent);
      Value step = rw.create<arith::ConstantIndexOp>(loc, shape[i]);
      auto loop = rw.create<scf::ForOp>(loc, zero, end, step);
      rw.setInsertionPointToStart(loop.getBody());
      starts.push_back(loop.getInductionVar());
    }
    auto slice = [&](Value value) -> Value {
      if (!value || !isa<RankedTensorType>(value.getType()))
        return value;
      auto slicedType = chunkType.clone(getElementTypeOrSelf(value.getType()));
      return rw.create<tensor::ExtractSliceOp>(loc, slicedType, value, starts,
                                               sizes, strides);
    };
    auto old =
        emitAtomicChunk(loc, chunkType, base, slice(offsets), slice(update),
                        slice(compare), slice(mask), operate, rw);
    if (failed(old))
      return failure();
    if (buffer) {
      Value dest =
          rw.create<memref::SubViewOp>(loc, buffer, starts, sizes, strides);
      auto copy =
          rw.create<bufferization::MaterializeInDestinationOp>(loc, *old, dest);
      copy.setWritable(true);
    }
  }
  if (!buffer)
    return Value{};
  return rw.create<bufferization::ToTensorOp>(loc, type, buffer, true, true)
      .getResult();
}
} // namespace

FailureOr<Value> emitAtomicTile(triton::AtomicRMWOp op, Value base,
                                Value offsets, Value update, Value mask,
                                ConversionPatternRewriter &rw) {
  auto type = dyn_cast<RankedTensorType>(op.getType());
  auto operate = normalizeRmwOperate(op.getAtomicRmwOp());
  if (!type || !type.hasStaticShape() || !operate)
    return failure();
  return emitAtomicChunks(op, type, base, offsets, update, {}, mask, *operate,
                          rw);
}

FailureOr<Value> emitAtomicTile(triton::AtomicCASOp op, Value base,
                                Value offsets, Value update, Value compare,
                                ConversionPatternRewriter &rw) {
  auto type = dyn_cast<RankedTensorType>(op.getType());
  if (!type || !type.hasStaticShape())
    return failure();
  return emitAtomicChunks(op, type, base, offsets, update, compare, {}, "cas",
                          rw);
}

FailureOr<Value> emitAtomicLane(AtomicRMWOp op, Value value, Value view,
                                bool templates, ConversionPatternRewriter &rw) {
  return atomicLane(op, value, {}, view, templates, rw);
}

FailureOr<Value> emitAtomicLane(AtomicCASOp op, Value value, Value compare,
                                Value view, bool templates,
                                ConversionPatternRewriter &rw) {
  return atomicLane(op, value, compare, view, templates, rw);
}
} // namespace mlir::triton::memory_access
