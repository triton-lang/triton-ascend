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

#include "MemoryPreparation.h"
#include "Utils/DebugUtils.h"
#include "Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include <type_traits>

using namespace mlir;
using namespace mlir::triton;

namespace {
static LogicalResult canonicalizeScalar(triton::StoreOp op,
                                        PatternRewriter &rewriter) {
  if (!op.getValue().getType().isIntOrIndexOrFloat()) {
    return rewriter.notifyMatchFailure(op,
                                       "expected a scalar memory operation");
  }
  auto ptr = op.getPtr();
  auto mask = op.getMask();
  auto value = op.getValue();
  if (mask) {
    rewriter.replaceOpWithNewOp<scf::IfOp>(
        op, mask, [&](OpBuilder &b, Location loc) {
          b.create<triton::StoreOp>(loc, ptr, value, op.getCache(),
                                    op.getEvict());
          b.create<scf::YieldOp>(loc);
        });
    return success();
  }

  auto ptrTy = RankedTensorType::get({(int64_t)1}, ptr.getType());
  auto ptrSplat = rewriter.create<triton::SplatOp>(op.getLoc(), ptrTy, ptr);
  auto valTy = RankedTensorType::get({(int64_t)1}, value.getType());
  auto valSplat = rewriter.create<triton::SplatOp>(op.getLoc(), valTy, value);
  auto newStoreOp = rewriter.create<triton::StoreOp>(
      op.getLoc(), ptrSplat, valSplat, op.getCache(), op.getEvict());
  rewriter.replaceOp(op, newStoreOp);
  return success();
}

static LogicalResult canonicalizeScalar(triton::AtomicRMWOp op,
                                        PatternRewriter &rewriter) {
  if (!op.getVal().getType().isIntOrIndexOrFloat()) {
    return rewriter.notifyMatchFailure(op,
                                       "expected a scalar memory operation");
  }

  auto ptr = op.getPtr();
  auto ptrTy = RankedTensorType::get({(int64_t)1}, ptr.getType());
  auto ptrSplat = rewriter.create<triton::SplatOp>(op.getLoc(), ptrTy, ptr);
  auto valTy = RankedTensorType::get({(int64_t)1}, op.getVal().getType());
  auto valSplat =
      rewriter.create<triton::SplatOp>(op.getLoc(), valTy, op.getVal());
  Value maskSplat;
  if (Value mask = op.getMask()) {
    auto maskTy = RankedTensorType::get({1}, mask.getType());
    maskSplat = rewriter.create<triton::SplatOp>(op.getLoc(), maskTy, mask);
  }

  auto newAtomicOp = rewriter.create<triton::AtomicRMWOp>(
      op.getLoc(), valTy, op.getAtomicRmwOp(), ptrSplat, valSplat, maskSplat,
      op.getSem(), op.getScope());
  auto idxZero =
      rewriter.create<arith::ConstantOp>(op.getLoc(), rewriter.getIndexAttr(0));
  rewriter.replaceOpWithNewOp<tensor::ExtractOp>(op, newAtomicOp,
                                                 ValueRange({idxZero}));
  return success();
}

static LogicalResult canonicalizeScalar(triton::AtomicCASOp op,
                                        PatternRewriter &rewriter) {
  if (!op.getVal().getType().isIntOrIndexOrFloat() &&
      !op.getCmp().getType().isIntOrIndexOrFloat()) {
    return rewriter.notifyMatchFailure(op,
                                       "expected a scalar memory operation");
  }

  auto ptr = op.getPtr();
  auto ptrTy = RankedTensorType::get({(int64_t)1}, ptr.getType());
  auto ptrSplat = rewriter.create<triton::SplatOp>(op.getLoc(), ptrTy, ptr);
  auto cmpTy = RankedTensorType::get({(int64_t)1}, op.getCmp().getType());
  auto cmpSplat =
      rewriter.create<triton::SplatOp>(op.getLoc(), cmpTy, op.getCmp());
  auto valTy = RankedTensorType::get({(int64_t)1}, op.getVal().getType());
  auto valSplat =
      rewriter.create<triton::SplatOp>(op.getLoc(), valTy, op.getVal());

  auto newAtomicOp = rewriter.create<triton::AtomicCASOp>(
      op.getLoc(), valTy, ptrSplat, cmpSplat, valSplat, op.getSem(),
      op.getScope());
  auto idxZero =
      rewriter.create<arith::ConstantOp>(op.getLoc(), rewriter.getIndexAttr(0));
  rewriter.replaceOpWithNewOp<tensor::ExtractOp>(op, newAtomicOp,
                                                 ValueRange({idxZero}));
  return success();
}

template <typename OpTy>
class MemoryOpCanonicalizer : public OpRewritePattern<OpTy> {
public:
  using OpRewritePattern<OpTy>::OpRewritePattern;
  LogicalResult matchAndRewrite(OpTy op,
                                PatternRewriter &rewriter) const override {
    Value ptrVal = op.getPtr();

    // A uniform scalar pointer can be broadcast and immediately extracted at
    // a memory boundary. Fold that round-trip here so scalar pointer
    // conversion does not require a tensor-of-pointer materialization.
    if (auto extractOp = ptrVal.getDefiningOp<tensor::ExtractOp>()) {
      if (auto splatOp =
              extractOp.getTensor().getDefiningOp<triton::SplatOp>()) {
        Value scalarPointer = splatOp.getSrc();
        auto pointerType =
            dyn_cast<triton::PointerType>(scalarPointer.getType());
        if (pointerType && !isa<ShapedType>(pointerType.getPointeeType()) &&
            scalarPointer.getType() == ptrVal.getType()) {
          rewriter.modifyOpInPlace(
              op, [&]() { op->replaceUsesOfWith(ptrVal, scalarPointer); });
          return success();
        }
      }
    }

    if constexpr (!std::is_same_v<OpTy, triton::LoadOp>) {
      if (isa<triton::PointerType>(ptrVal.getType()))
        return canonicalizeScalar(op, rewriter);
    }

    auto ptrTy = dyn_cast<RankedTensorType>(ptrVal.getType());
    if (!ptrTy || !isa<triton::PointerType>(ptrTy.getElementType()))
      return failure();

    // ReorderBroadcast may turn
    //   addptr(splat(base), splat(offset))
    // into
    //   splat(addptr(base, offset)).
    // Recover the scalar base and numerical offset at the memory boundary.
    auto splatOp = ptrVal.getDefiningOp<triton::SplatOp>();
    if (!splatOp)
      return failure();

    auto scalarAddPtr = splatOp.getSrc().getDefiningOp<triton::AddPtrOp>();
    if (!scalarAddPtr)
      return failure();

    Value ptrSplat = rewriter.create<triton::SplatOp>(op.getLoc(), ptrTy,
                                                      scalarAddPtr.getPtr());
    auto offsetTy =
        ptrTy.cloneWith(std::nullopt, scalarAddPtr.getOffset().getType());
    Value offsetSplat = rewriter.create<triton::SplatOp>(
        op.getLoc(), offsetTy, scalarAddPtr.getOffset());
    Value addptr = rewriter.create<triton::AddPtrOp>(op.getLoc(), ptrTy,
                                                     ptrSplat, offsetSplat);

    rewriter.modifyOpInPlace(op,
                             [&]() { op->replaceUsesOfWith(ptrVal, addptr); });
    return success();
  }
};

class AtomicMaxMinCanonicalizer : public OpRewritePattern<triton::AtomicRMWOp> {
  using OpRewritePattern<triton::AtomicRMWOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(triton::AtomicRMWOp op,
                                PatternRewriter &rewriter) const override;
};

// The atomic max op with float input will be devided into
// two atomic max ops with integer input
// One handles the part of the tensor greater than zero
// the other deals with the part less than zero
// It will lead to maskAnalysis failure
// So here we need to revert the procedures in semantics.py
// The triton IR is like
//
// %cst_0 = arith.constant dense<0.000000e+00> : tensor<1x256xf32>
// %1 = tt.bitcast %value : tensor<1x256xf32> -> tensor<1x256xi32>
// %2 = tt.bitcast %ptr : tensor<1x256x!tt.ptr<f32>> ->
// tensor<1x256x!tt.ptr<i32>> %3 = arith.cmpf oge, %1, %cst_0 %4 = arith.cmpf
// olt, %1, %cst_0 %5 = arith.andi %8, %3 %6 = tt.atomic_rmw max, acq_rel, gpu,
// %2, %1, %5 :
//    (tensor<1x256x!tt.ptr<i32>>, tensor<1x256xi32>, tensor<1x256xi1>) ->
//    tensor<1x256xi32>
// %7 = arith.andi %8, %4
// %8 = tt.atomic_rmw umin, acq_rel, gpu, %2, %1, %7 :
//    (tensor<1x256x!tt.ptr<i32>>, tensor<1x256xi32>, tensor<1x256xi1>) ->
//    tensor<1x256xi32>
//
// it's hard to handle and meaningless complicated for our device
// so we revert it to
// %0 = tt.atomic_rmw max, acq_rel, gpu, %23, %21, %8 :
//    (tensor<1x256x!tt.ptr<f32>>, tensor<1x256xf32>, tensor<1x256xi1>) ->
//    tensor<1x256xf32>
LogicalResult
AtomicMaxMinCanonicalizer::matchAndRewrite(triton::AtomicRMWOp op,
                                           PatternRewriter &rewriter) const {
  // Revert the op to its original form
  auto ptrBitcastOp = op.getPtr().getDefiningOp<triton::BitcastOp>();
  triton::SplatOp ptrSplatOp;
  if (!ptrBitcastOp) {
    // For tensor atomics on a scalar base pointer, semantic.py emits
    //   splat(bitcast(ptr<f32> -> ptr<i32>))
    // instead of
    //   bitcast(tensor<ptr<f32>> -> tensor<ptr<i32>>).
    // Accept both forms before pointer normalization and access analysis.
    ptrSplatOp = op.getPtr().getDefiningOp<triton::SplatOp>();
    if (ptrSplatOp)
      ptrBitcastOp = ptrSplatOp.getSrc().getDefiningOp<triton::BitcastOp>();
  }
  auto valueBitcastOp = op.getVal().getDefiningOp<triton::BitcastOp>();
  if (!ptrBitcastOp || !valueBitcastOp) {
    return failure();
  }

  auto eraseDeadPointerCasts = [&]() {
    if (ptrSplatOp && ptrSplatOp->use_empty())
      rewriter.eraseOp(ptrSplatOp);
    if (ptrBitcastOp->use_empty())
      rewriter.eraseOp(ptrBitcastOp);
  };

  // We only need to handle the op when the element type is float
  auto elementType = getElementTypeOrSelf(valueBitcastOp.getSrc().getType());
  if (!isa<FloatType>(elementType)) {
    return failure();
  }

  auto rmwOp = op.getAtomicRmwOp();
  // here we know that atomic UMAX/UMIN
  // is created by special logic of triton right now
  // so we can simply delete it
  if (rmwOp == triton::RMWOp::UMAX || rmwOp == triton::RMWOp::UMIN) {
    // if the return value of op is used, we can't simply erase it
    if (op.getResult().use_empty()) {
      rewriter.eraseOp(op);
      eraseDeadPointerCasts();
      return success();
    }
    return failure();
  }

  if (rmwOp != triton::RMWOp::MAX && rmwOp != triton::RMWOp::MIN) {
    return failure();
  }

  // 1. Though semantic interpreter will generate full true tensor as original
  // mask if atomicrmwOp don't have it, above float devision process will also
  // generate positive and negative comparison mask, which will cause to fold
  // true mask.
  // 2. While if atomicrmwOp has original mask, there exists andiop between
  // original mask and positive/negative comparison mask
  //
  // Here wanna extract original mask
  Value originalMask = op.getMask();
  auto createAllTrueMask = [&]() -> Value {
    Type maskType = op.getMask().getType();
    if (auto shapedMaskType = dyn_cast<ShapedType>(maskType)) {
      return rewriter.create<arith::ConstantOp>(
          op->getLoc(), DenseElementsAttr::get(shapedMaskType, true));
    }
    if (maskType.isInteger(1)) {
      return rewriter.create<arith::ConstantOp>(op->getLoc(),
                                                rewriter.getBoolAttr(true));
    }
    return {};
  };

  if (auto andOp = originalMask.getDefiningOp<arith::AndIOp>())
    // LHS is convention in semantic interpreter
    originalMask = andOp.getLhs();
  else if (auto xorOp = originalMask.getDefiningOp<arith::XOrIOp>()) {
    // Current f32 atomic_min uses !signbit as the positive mask:
    //   shrui(value_bits, 31) -> cmpi ne 0 -> xori true.
    if ((rmwOp != triton::RMWOp::MIN && rmwOp != triton::RMWOp::MAX) ||
        (!elementType.isF32() && !elementType.isF64()) ||
        !matchPattern(xorOp.getRhs(), m_One())) {
      return failure();
    }

    auto cmpOp = xorOp.getLhs().getDefiningOp<arith::CmpIOp>();
    if (!cmpOp || cmpOp.getPredicate() != arith::CmpIPredicate::ne ||
        !matchPattern(cmpOp.getRhs(), m_Zero()))
      return op->emitError("Illegal mask for atomicrmwOp of float type");

    auto shiftOp = cmpOp.getLhs().getDefiningOp<arith::ShRUIOp>();
    if (!shiftOp || shiftOp.getLhs() != valueBitcastOp.getResult())
      return op->emitError("Illegal mask for atomicrmwOp of float type");

    // Restore the implicit all-true mask.
    originalMask = createAllTrueMask();
    if (!originalMask)
      return failure();
  } else if (auto cmpOp = originalMask.getDefiningOp<arith::CmpIOp>()) {
    // Scalar floating-point atomic max/min represents !signbit as:
    //   shrui(value_bits, 31/63) -> cmpi eq 0.
    if (cmpOp.getPredicate() != arith::CmpIPredicate::eq ||
        !matchPattern(cmpOp.getRhs(), m_Zero()))
      return failure();

    auto shiftOp = cmpOp.getLhs().getDefiningOp<arith::ShRUIOp>();
    if (!shiftOp || shiftOp.getLhs() != valueBitcastOp.getResult())
      return failure();

    originalMask = createAllTrueMask();
    if (!originalMask)
      return failure();
  } else if (auto cmpOp = originalMask.getDefiningOp<arith::CmpFOp>()) {
    if (cmpOp.getPredicate() != mlir::arith::CmpFPredicate::OGE ||
        !matchPattern(cmpOp.getRhs(),
                      /*positive float zero matcher*/ m_PosZeroFloat()))
      // Here recheck frontend interpreter generation in no manual mask state
      return op->emitError("Illegal mask for atomicrmwOp of float type");
    // Restore original true mask
    originalMask = createAllTrueMask();
    if (!originalMask)
      return failure();
  } else
    return op->emitError("Illegal mask for atomicrmwOp of float type");

  Value originalPtr = ptrBitcastOp.getSrc();
  if (ptrSplatOp) {
    auto ptrTensorType = dyn_cast<RankedTensorType>(op.getPtr().getType());
    if (!ptrTensorType)
      return failure();
    auto originalPtrType = RankedTensorType::get(
        ptrTensorType.getShape(), ptrBitcastOp.getSrc().getType(),
        ptrTensorType.getEncoding());
    originalPtr = rewriter.create<triton::SplatOp>(op.getLoc(), originalPtrType,
                                                   ptrBitcastOp.getSrc());
  }

  auto originAtomicOp = rewriter.create<triton::AtomicRMWOp>(
      op.getLoc(), valueBitcastOp.getSrc().getType(), op.getAtomicRmwOp(),
      originalPtr, valueBitcastOp.getSrc(), originalMask, op.getSem(),
      op.getScope());

  // if the return value of op is used
  // we need to handle its usage
  // In semantic.py, if the atomic Max/Min with float input is used
  // It will use select + bitcast to get float value
  // so here we need to revert it too
  //
  // For example:
  // %0 = tt.atomic_rmw max, acq_rel, gpu, %gm, %input, %mask1 :
  // (tensor<32x!tt.ptr<i32>>... %1 = tt.atomic_rmw umin, acq_rel, gpu, %gm,
  // %input, %mask2 : (tensor<32x!tt.ptr<i32>>... %2 = arith.select
  // %devidedMask, %0, %1 : tensor<32xi1>, tensor<32xi32> %3 = tt.bitcast %2 :
  // tensor<32xi32> -> tensor<32xf32> tt.store %outputMemref, %3 :
  // tensor<32x!tt.ptr<f32>>
  //
  // will be revert to:
  // %0 = tt.atomic_rmw max, acq_rel, gpu, %gm, %input, %mask :
  // (tensor<32x!tt.ptr<f32>>... tt.store %outputMemref, %0 :
  // tensor<32x!tt.ptr<f32>>
  //
  if (!op.getResult().use_empty()) {
    for (OpOperand &use : op->getUses()) {
      auto selectOp = dyn_cast<arith::SelectOp>(use.getOwner());
      if (!selectOp)
        continue;

      for (OpOperand &selectUse : selectOp->getUses()) {
        if (auto bitcastOp =
                dyn_cast<triton::BitcastOp>(selectUse.getOwner())) {
          bitcastOp.getResult().replaceAllUsesWith(originAtomicOp);
        }
      }
    }
    rewriter.replaceOp(op, originAtomicOp);
  } else {
    rewriter.eraseOp(op);
  }

  // The restored atomic uses the original floating-point GM pointer. Remove
  // the expanded pointer splat/bitcast once the paired integer atomic is gone.
  eraseDeadPointerCasts();

  return success();
}

class BitcastCanonicalizer : public OpRewritePattern<triton::BitcastOp> {
public:
  using OpRewritePattern<triton::BitcastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(triton::BitcastOp bitcastOp,
                                PatternRewriter &rewriter) const override;
};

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

} // namespace

namespace mlir::triton::memory_access {
void populateMemoryOpPreparationPatterns(RewritePatternSet &patterns) {
  patterns.add<MemoryOpCanonicalizer<triton::LoadOp>,
               MemoryOpCanonicalizer<triton::StoreOp>,
               MemoryOpCanonicalizer<triton::AtomicRMWOp>,
               MemoryOpCanonicalizer<triton::AtomicCASOp>>(
      patterns.getContext());
  patterns.add<BitcastCanonicalizer>(patterns.getContext());
}

void populateAtomicMaxMinPatterns(RewritePatternSet &patterns) {
  patterns.add<AtomicMaxMinCanonicalizer>(patterns.getContext());
}
} // namespace mlir::triton::memory_access
