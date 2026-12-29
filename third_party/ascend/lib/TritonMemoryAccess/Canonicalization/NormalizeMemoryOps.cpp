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

#include "../MemoryStages.h"
#include "TritonMemoryAccess/Analysis/PtrAnalysis.h"
#include "TritonMemoryAccess/Utils/PtrAnalysisUtils.h"
#include "Utils/DebugUtils.h"
#include "Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include <type_traits>

using namespace mlir;
using namespace mlir::triton;

namespace {
// A constant displacement is enough only when every lane also has the same
// base. For a partially repeated tile keep the exact offsets on all other axes.
static Value projectRepeatedPointers(triton::LoadOp load,
                                     ptr::PtrAnalysis &analysis) {
  auto type = dyn_cast<RankedTensorType>(load.getPtr().getType());
  if (!type || type.getEncoding() || !type.hasStaticShape() ||
      type.getNumElements() <= 1 || load.getMask() || load.getOther() ||
      load.getIsVolatile() || load.getCache() == triton::CacheModifier::CV ||
      !load.getBoundaryCheck().empty() || load.getPadding() ||
      !getElementTypeOrSelf(load.getType()).isIntOrFloat())
    return {};
  auto info = analysis.analyze(load.getPtr());
  if (failed(info) || !info->hasScalarBase() ||
      info->base.getType() != type.getElementType())
    return {};

  SmallVector<int64_t> shape(type.getShape());
  for (auto [extent, axis] : llvm::zip_equal(shape, info->offsets.axes))
    if (axis.kind == ptr::AxisKind::Invariant)
      extent = 1;
  if (type.getShape() == ArrayRef<int64_t>(shape) ||
      ConverterUtils::mayReadAfterWrite(load.getPtr(), load))
    return {};

  auto &builder = analysis.getBuilder();
  builder.setInsertionPoint(load);
  Location loc = load.getLoc();
  if (info->offsets.isUniform()) {
    OpFoldResult origin = info->offsets.scalarOffset;
    if (isConstantIntValue(origin, 0))
      return info->base;
    Value offset = getValueOrCreateConstantIndexOp(builder, loc, origin);
    auto wide = castIntegerLike(builder, loc, offset, builder.getI64Type());
    if (failed(wide))
      return {};
    return builder.create<triton::AddPtrOp>(loc, type.getElementType(),
                                            info->base, *wide);
  }

  auto full = ptr::detail::materializeFullOffset(
      info->offsets, type.clone(builder.getI64Type()), builder, loc);
  if (failed(full))
    return {};
  SmallVector<OpFoldResult> starts(type.getRank(), builder.getIndexAttr(0));
  SmallVector<OpFoldResult> strides(type.getRank(), builder.getIndexAttr(1));
  auto sizes = getAsIndexOpFoldResult(builder.getContext(), shape);
  Value offsets = builder.create<tensor::ExtractSliceOp>(loc, *full, starts,
                                                         sizes, strides);
  auto small = type.clone(shape);
  Value bases = builder.create<triton::SplatOp>(loc, small, info->base);
  return builder.create<triton::AddPtrOp>(loc, small, bases, offsets);
}

static void normalizeRepeatedLoads(ModuleOp module) {
  IRRewriter rewriter(module.getContext());
  SmallVector<std::pair<triton::LoadOp, Value>> replacements;
  {
    // Keep source SSA stable until all queries have finished. A loaded
    // integer may itself be part of a later address.
    ptr::PtrAnalysis analysis(rewriter,
                              ptr::PtrAnalysis::Widening::RequireProof);
    module.walk([&](triton::LoadOp load) {
      if (Value pointer = projectRepeatedPointers(load, analysis))
        replacements.emplace_back(load, pointer);
    });
  }
  for (auto [load, pointer] : replacements) {
    rewriter.setInsertionPoint(load);
    auto small = rewriter.create<triton::LoadOp>(
        load.getLoc(), pointer, load.getCache(), load.getEvict(),
        /*isVolatile=*/false);
    small->setDiscardableAttrs(load->getDiscardableAttrDictionary());
    if (isa<RankedTensorType>(pointer.getType()))
      rewriter.replaceOpWithNewOp<triton::BroadcastOp>(load, load.getType(),
                                                       small);
    else
      rewriter.replaceOpWithNewOp<triton::SplatOp>(load, load.getType(), small);
  }
}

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
  // Opaque pointees, including pointer slots, do not have a numerical
  // element width. Preserve their complete address through conversion.
  auto origBitwidth = ptr::detail::getPointeeStorageWidth(castSrc.getType());
  auto castBitwidth = ptr::detail::getPointeeStorageWidth(castRes.getType());
  if (!origBitwidth || origBitwidth != castBitwidth)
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
// A floating comparison considers signed zeros equal and every NaN
// unequal. CAS compares bit patterns. Use equal-width integer pointers and
// operands before address analysis so block and lane lowering agree.
static void normalizeFloatingCas(AtomicCASOp op, FloatType element) {
  auto ptr =
      cast<triton::PointerType>(getElementTypeOrSelf(op.getPtr().getType()));
  OpBuilder builder(op);
  Location loc = op.getLoc();
  Type bits = builder.getIntegerType(element.getWidth());
  Type integerPtr = triton::PointerType::get(bits, ptr.getAddressSpace());
  Type result = op.getType();
  if (auto tile = dyn_cast<RankedTensorType>(result)) {
    bits = tile.clone(bits);
    integerPtr = tile.clone(integerPtr);
  }
  Value addr = builder.create<triton::BitcastOp>(loc, integerPtr, op.getPtr());
  Value cmp = builder.create<arith::BitcastOp>(loc, bits, op.getCmp());
  Value val = builder.create<arith::BitcastOp>(loc, bits, op.getVal());
  op->setOperands(ValueRange{addr, cmp, val});
  op.getResult().setType(bits);
  if (!op->use_empty()) {
    builder.setInsertionPointAfter(op);
    auto old = builder.create<arith::BitcastOp>(loc, result, op.getResult());
    op.getResult().replaceAllUsesExcept(old.getResult(), old);
  }
}

// Validate the original access before inactive masks can erase it or a
// layout rewrite can rebuild a mismatched result using the value type.
static LogicalResult validateAtomicAccesses(ModuleOp module) {
  auto check = [](auto op) -> LogicalResult {
    Type type = op.getType();
    Type element = getElementTypeOrSelf(type);
    if (!element.isIntOrFloat())
      return op.emitError(
          "atomic access requires integer or floating-point values");
    if (op.getVal().getType() != type)
      return op.emitError("atomic value and result types must match");
    if constexpr (std::is_same_v<decltype(op), AtomicCASOp>) {
      if (op.getCmp().getType() != type)
        return op.emitError("atomic compare and result types must match");
    } else {
      switch (op.getAtomicRmwOp()) {
      case RMWOp::FADD:
        if (!isa<FloatType>(element))
          return op.emitError("atomic fadd requires floating-point values");
        break;
      case RMWOp::ADD:
      case RMWOp::AND:
      case RMWOp::OR:
      case RMWOp::XOR:
      case RMWOp::UMIN:
      case RMWOp::UMAX:
        if (!isa<IntegerType>(element))
          return op.emitError(
              "integer atomic operation requires integer values");
        break;
      case RMWOp::MIN:
      case RMWOp::MAX:
      case RMWOp::XCHG:
        break;
      }
    }
    return success();
  };
  auto result = module.walk([&](Operation *op) {
    if (auto rmw = dyn_cast<AtomicRMWOp>(op))
      return failed(check(rmw)) ? WalkResult::interrupt()
                                : WalkResult::advance();
    if (auto cas = dyn_cast<AtomicCASOp>(op))
      return failed(check(cas)) ? WalkResult::interrupt()
                                : WalkResult::advance();
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

namespace {
static bool canDropInactiveRMW(triton::AtomicRMWOp op) {
  if (!op->use_empty() || op.getSem() != MemSemantic::RELAXED ||
      op.getScope() != MemSyncScope::GPU || !op.getMask())
    return false;
  Value mask = op.getMask();
  if (auto splat = mask.getDefiningOp<triton::SplatOp>())
    mask = splat.getSrc();
  return matchPattern(mask, m_Zero());
}

struct DropInactiveRMW : OpRewritePattern<triton::AtomicRMWOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(triton::AtomicRMWOp op,
                                PatternRewriter &rewriter) const override {
    if (!canDropInactiveRMW(op))
      return failure();
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

LogicalResult validateAndPruneAtomicAccesses(ModuleOp module) {
  if (failed(validateAtomicAccesses(module)))
    return failure();

  // An inactive RMW may be the last user of a dot. Revisit just the
  // affected operations before deciding whether this is a MIX kernel.
  SmallVector<Operation *> inactive;
  module.walk([&](triton::AtomicRMWOp op) {
    if (canDropInactiveRMW(op))
      inactive.push_back(op);
  });
  if (inactive.empty())
    return success();
  RewritePatternSet patterns(module.getContext());
  patterns.add<DropInactiveRMW>(module.getContext());
  return applyOpPatternsGreedily(inactive, std::move(patterns));
}

LogicalResult verifyCanonicalMemoryOps(ModuleOp module) {
  if (failed(validateAtomicAccesses(module)))
    return failure();
  auto result = module.walk([](Operation *op) {
    bool needsNormalization = false;
    if (auto store = dyn_cast<StoreOp>(op))
      needsNormalization = !isa<RankedTensorType>(store.getValue().getType());
    if (auto rmw = dyn_cast<AtomicRMWOp>(op))
      needsNormalization =
          !isa<RankedTensorType>(rmw.getType()) || canDropInactiveRMW(rmw);
    if (auto cas = dyn_cast<AtomicCASOp>(op))
      needsNormalization = !isa<RankedTensorType>(cas.getType()) ||
                           isa<FloatType>(getElementTypeOrSelf(cas.getType()));
    if (!needsNormalization)
      return WalkResult::advance();
    op->emitOpError(
        "requires triton-canonicalize-memory-access before conversion");
    return WalkResult::interrupt();
  });
  return failure(result.wasInterrupted());
}

LogicalResult canonicalizeMemoryAccesses(ModuleOp module, RunPipeline run) {
  if (failed(verifyDecomposedPointers(module)) ||
      failed(validateAndPruneAtomicAccesses(module)))
    return failure();
  module.walk([](AtomicCASOp op) {
    if (auto fp = dyn_cast<FloatType>(getElementTypeOrSelf(op.getType())))
      normalizeFloatingCas(op, fp);
  });
  normalizeRepeatedLoads(module);
  RewritePatternSet patterns(module.getContext());
  // Folding a pointer extract can remove the last use of an old value.
  // Revisit such atomics in the same fixed point as their consumers.
  patterns.add<DropInactiveRMW, MemoryOpCanonicalizer<triton::LoadOp>,
               MemoryOpCanonicalizer<triton::StoreOp>,
               MemoryOpCanonicalizer<triton::AtomicRMWOp>,
               MemoryOpCanonicalizer<triton::AtomicCASOp>>(
      patterns.getContext());
  patterns.add<BitcastCanonicalizer>(patterns.getContext());
  // Revisit new memory ops inside scalar guards and retire dead helpers.
  // Keep the source arithmetic rebuilt by offset compression unchanged.
  GreedyRewriteConfig config;
  config.enableFolding(false);
  if (failed(applyPatternsGreedily(module, std::move(patterns), config)))
    return module.emitError("failed to canonicalize memory operands");

  // Retire unused helpers and fold equivalent address expressions before
  // conversion starts a fresh analysis session.
  OpPassManager cleanup(module.getOperationName());
  cleanup.addPass(createCSEPass());
  return run(cleanup, module);
}
} // namespace mlir::triton::memory_access
