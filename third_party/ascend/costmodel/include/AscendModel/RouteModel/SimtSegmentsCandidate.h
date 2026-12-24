// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef ASCENDMODEL_SIMT_SEGMENTS_CANDIDATE_H
#define ASCENDMODEL_SIMT_SEGMENTS_CANDIDATE_H

#include "AscendModel/RouteModel/SegmentsStoreOwnershipAdapter.h"
#include "AscendModel/RouteModel/SimdSimtCostModel.h"
#include "AscendModel/RouteModel/SimtSegmentsF1F2Load.h"
#include "AscendModel/RouteModel/SimtSegmentsF1Store.h"
#include "AscendModel/RouteModel/SimtSegmentsF2Store.h"
#include "AscendModel/RouteModel/SimtSegmentsF4.h"
#include "llvm/ADT/STLExtras.h"
#include <algorithm>
#include <cmath>

namespace mlir::ascend::simt_segments {

using namespace specialized_segments_ownership;

struct Geometry {
  int64_t rows;
  int64_t columns;
  bool isLoad;
  F2StoreShape fullGroupStoreShape;
  int64_t rowPitch;
  bool isRowDiscreteMask = false;
};

// Row-discrete mask calibration constants (56 TRAIN points @ 1650 MHz).
inline constexpr double kRowDiscreteMaskDefaultActiveRatio = 0.75;
inline constexpr double kRowDiscreteF4W16LoadDivergenceScale = 2.43;
inline constexpr double kRowDiscreteF2StoreOverlapScale = 0.33;
inline constexpr double kRowDiscreteF4StoreOverlapScale = 0.35;

inline Value peelIntCasts(Value value) {
  while (Operation *op = def(value)) {
    if (!(named(op, "arith.extsi") || named(op, "arith.extui") ||
          named(op, "arith.trunci")) ||
        op->getNumOperands() != 1)
      break;
    value = op->getOperand(0);
  }
  return value;
}

inline Value peelViewsAndCasts(Value value) {
  while (Operation *op = def(value)) {
    if (!(named(op, "tt.splat") || named(op, "tt.expand_dims") ||
          named(op, "tt.broadcast") || named(op, "arith.extsi") ||
          named(op, "arith.extui") || named(op, "arith.trunci")) ||
        op->getNumOperands() != 1)
      break;
    value = op->getOperand(0);
  }
  return value;
}

inline bool isUniformOrScalarValue(Value v) {
  v = peelViewsAndCasts(v);
  return !isa<RankedTensorType>(v.getType()) || uniformInteger(v).has_value();
}

inline bool isContiguousColumnRange1D(Value v, int64_t cols) {
  Value leaf = peelIntCasts(v);
  if (range(leaf, cols))
    return true;
  if (Operation *add = def(leaf);
      named(add, "arith.addi") && add->getNumOperands() == 2) {
    return (isUniformOrScalarValue(add->getOperand(1)) &&
            range(peelIntCasts(add->getOperand(0)), cols)) ||
           (isUniformOrScalarValue(add->getOperand(0)) &&
            range(peelIntCasts(add->getOperand(1)), cols));
  }
  return false;
}

inline bool matchColumnRange(Value plane, int64_t rows, int64_t cols,
                             bool allowCastsAndUnit) {
  if (rectangularAxisRange(plane, rows, cols, 0))
    return true;
  if (!allowCastsAndUnit)
    return false;
  auto planeType = dyn_cast<RankedTensorType>(plane.getType());
  if (!planeType || planeType.getRank() != 2 ||
      planeType.getDimSize(0) != rows || planeType.getDimSize(1) != cols ||
      planeType.getEncoding())
    return false;
  if (cols == 1 && uniformInteger(peelViewsAndCasts(plane)) == 0)
    return true;
  Value cur = peelIntCasts(plane);
  if (Operation *add = def(cur);
      named(add, "arith.addi") && add->getNumOperands() == 2) {
    if (isUniformOrScalarValue(add->getOperand(1)))
      cur = peelIntCasts(add->getOperand(0));
    else if (isUniformOrScalarValue(add->getOperand(0)))
      cur = peelIntCasts(add->getOperand(1));
  }
  Value inner =
      unwrapExpandAxis(peelIntCasts(peelUnary(cur, "tt.broadcast")), 0);
  if (!inner)
    return false;
  Value leaf = peelIntCasts(inner);
  return isContiguousColumnRange1D(leaf, cols) ||
         (cols == 1 && uniformInteger(leaf) == 0);
}

inline bool isGridRowOffsets1D(Value v, int64_t r) {
  v = peelIntCasts(v);
  if (range(v, r))
    return true;
  Operation *op = def(v);
  return (named(op, "arith.addi") || named(op, "arith.subi")) &&
         op->getNumOperands() == 2 &&
         (isGridRowOffsets1D(op->getOperand(0), r) ||
          isGridRowOffsets1D(op->getOperand(1), r));
}

// Match grid-tile row boundary mask `(pid * r + arange(0, r) < N)[:, None]`.
inline bool isGridRowBoundaryMask(Value mask, int64_t r) {
  auto checkCmp = [&](Value cmpVal) {
    auto cmp = dyn_cast_or_null<arith::CmpIOp>(def(cmpVal));
    if (!cmp)
      return false;
    const auto pred = cmp.getPredicate();
    if (pred != arith::CmpIPredicate::slt &&
        pred != arith::CmpIPredicate::ult &&
        pred != arith::CmpIPredicate::sle && pred != arith::CmpIPredicate::ule)
      return false;
    Value lhs = cmp.getLhs();
    if (Value ex = unwrapExpandAxis(lhs, 1))
      lhs = ex;
    return isGridRowOffsets1D(lhs, r) && isUniformOrScalarValue(cmp.getRhs());
  };
  Value cur = peelUnary(mask, "tt.broadcast");
  if (checkCmp(cur))
    return true;
  if (Value ex = unwrapExpandAxis(cur, 1))
    return checkCmp(ex);
  return false;
}

inline std::optional<std::pair<Value, int64_t>>
matchRowIndexAndPitch(Value rowOffset, int64_t r, int64_t c,
                      bool generalizedF1F2Load, bool fullGroupF4,
                      bool fullGroupStore) {
  const bool allowTritonForms = generalizedF1F2Load || fullGroupStore;
  auto validatePitch = [&](int64_t pitch) {
    return (fullGroupF4 || allowTritonForms) ? pitch >= c : pitch == 32768;
  };
  auto extractPitch =
      [&](Operation *op) -> std::optional<std::pair<Value, int64_t>> {
    if (!op || op->getNumOperands() != 2)
      return std::nullopt;
    if (named(op, "arith.muli")) {
      for (int i = 0; i < 2; ++i) {
        Value maybePitch = peelViewsAndCasts(op->getOperand(1 - i));
        auto pitch = uniformInteger(maybePitch);
        if (!pitch && allowTritonForms && i == 0 &&
            maybePitch.getType().isSignlessInteger())
          pitch = std::max<int64_t>(c, 256);
        if (pitch && validatePitch(*pitch))
          return std::pair{op->getOperand(i), *pitch};
      }
    } else if (allowTritonForms && named(op, "arith.shli")) {
      if (auto shift = uniformInteger(peelViewsAndCasts(op->getOperand(1)));
          shift && *shift >= 0 && *shift < 62 &&
          validatePitch(int64_t(1) << *shift))
        return std::pair{op->getOperand(0), int64_t(1) << *shift};
    }
    return std::nullopt;
  };
  auto extractLoadedIndex1D = [&](Value idx1D) -> std::optional<Value> {
    Value leaf = peelIntCasts(idx1D);
    if (allowTritonForms) {
      // Peel guarded index clamping such as `page = tl.where(valid, slot, 0)`.
      for (unsigned depth = 0; depth < 4; ++depth) {
        auto sel = dyn_cast_or_null<arith::SelectOp>(def(leaf));
        if (!sel)
          break;
        if (isUniformOrScalarValue(sel.getFalseValue()))
          leaf = peelIntCasts(sel.getTrueValue());
        else if (isUniformOrScalarValue(sel.getTrueValue()))
          leaf = peelIntCasts(sel.getFalseValue());
        else
          break;
      }
    }
    auto indexType = dyn_cast<RankedTensorType>(leaf.getType());
    if (!leaf.getDefiningOp<triton::LoadOp>() || !indexType ||
        indexType.getRank() != 1 || indexType.getDimSize(0) != r ||
        (!indexType.getElementType().isSignlessInteger(32) &&
         !indexType.getElementType().isSignlessInteger(64)))
      return std::nullopt;
    return leaf;
  };

  Value cur = peelIntCasts(peelUnary(peelIntCasts(rowOffset), "tt.broadcast"));
  // Form 1: 2D mul/shl outside expand_dims (`expand_dims(idx, 1) * pitch`).
  if (auto mulPair = extractPitch(def(cur))) {
    Value expandedVal =
        peelIntCasts(peelUnary(peelIntCasts(mulPair->first), "tt.broadcast"));
    if (Value ex = unwrapExpandAxis(expandedVal, 1))
      if (auto leaf = extractLoadedIndex1D(ex))
        return std::pair{*leaf, mulPair->second};
  }
  // Form 2: 1D mul/shl inside expand_dims (`(idx * pitch)[:, None]`), or
  // folded unit-stride (`idx[:, None]` when c == 1).
  if (allowTritonForms) {
    if (Value ex = unwrapExpandAxis(cur, 1)) {
      Value inner = peelIntCasts(ex);
      if (auto mulPair = extractPitch(def(inner)))
        if (auto leaf = extractLoadedIndex1D(mulPair->first))
          return std::pair{*leaf, mulPair->second};
      if (c == 1 && validatePitch(1))
        if (auto leaf = extractLoadedIndex1D(inner))
          return std::pair{*leaf, int64_t(1)};
    }
  }
  return std::nullopt;
}

// Prefix masks occur in either expanded comparison form after canonicalization.
inline std::optional<int64_t> prefixBound(Value mask, int64_t size,
                                          int64_t expansionAxis) {
  if (auto known = bound(mask, size, expansionAxis))
    return known;
  Operation *b = def(mask);
  if (!named(b, "tt.broadcast") || b->getNumOperands() != 1)
    return std::nullopt;
  Value ex = unwrapExpandAxis(b->getOperand(0), expansionAxis);
  auto cmp = ex ? dyn_cast_or_null<arith::CmpIOp>(def(ex)) : arith::CmpIOp{};
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
      !range(cmp.getLhs(), size))
    return std::nullopt;
  auto active = uniformInteger(peelViews(cmp.getRhs()));
  return (active && *active > 0 && *active <= size) ? active : std::nullopt;
}

inline bool isRowIndexPredicate1D(Value v, Value indexLeaf, int64_t r,
                                  unsigned depth = 0) {
  auto ty = dyn_cast<RankedTensorType>(v.getType());
  Operation *op = depth < 8 ? def(v) : nullptr;
  if (!op || !ty || ty.getRank() != 1 || ty.getDimSize(0) != r ||
      !ty.getElementType().isInteger(1))
    return false;
  if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
    const bool lhs = cmp.getLhs() == indexLeaf, rhs = cmp.getRhs() == indexLeaf;
    if (!lhs && !rhs)
      return false;
    Value other = peelViews(lhs ? cmp.getRhs() : cmp.getLhs());
    return uniformInteger(other).has_value() ||
           other.getType().isSignlessInteger();
  }
  return (named(op, "arith.andi") || named(op, "arith.ori")) &&
         op->getNumOperands() == 2 &&
         (isRowIndexPredicate1D(op->getOperand(0), indexLeaf, r, depth + 1) ||
          isRowIndexPredicate1D(op->getOperand(1), indexLeaf, r, depth + 1));
}

// Derive static upper bound min(r, topk) when `indexLeaf` is loaded with
// `mask=(r < topk), other=const` and `other` falsifies `valid1D`.
inline int64_t deriveRowDiscreteUpperBound(Value valid1D, Value indexLeaf,
                                           int64_t r) {
  auto idxLoad = indexLeaf.getDefiningOp<triton::LoadOp>();
  auto cmpMask = idxLoad && idxLoad.getMask() && idxLoad.getOther()
                     ? dyn_cast_or_null<arith::CmpIOp>(def(idxLoad.getMask()))
                     : arith::CmpIOp{};
  auto topk = (cmpMask && cmpMask.getPredicate() == arith::CmpIPredicate::slt &&
               range(cmpMask.getLhs(), r))
                  ? uniformInteger(peelViews(cmpMask.getRhs()))
                  : std::nullopt;
  auto otherVal =
      topk ? uniformInteger(peelViews(idxLoad.getOther())) : std::nullopt;
  auto pred = otherVal ? dyn_cast_or_null<arith::CmpIOp>(def(valid1D))
                       : arith::CmpIOp{};
  if (!pred || *topk <= 0 || *topk > r)
    return r;
  const bool lhs = pred.getLhs() == indexLeaf, rhs = pred.getRhs() == indexLeaf;
  auto thresh =
      (lhs || rhs)
          ? uniformInteger(peelViews(lhs ? pred.getRhs() : pred.getLhs()))
          : std::nullopt;
  if (!thresh)
    return r;
  const int64_t ov = *otherVal, tv = *thresh;
  const bool falsifies =
      (pred.getPredicate() == arith::CmpIPredicate::sge &&
       (lhs ? ov < tv : tv < ov)) ||
      (pred.getPredicate() == arith::CmpIPredicate::sgt &&
       (lhs ? ov <= tv : tv <= ov)) ||
      (pred.getPredicate() == arith::CmpIPredicate::ne && ov == tv);
  return falsifies ? std::min(r, *topk) : r;
}

// Match a 2D mask broadcast from a 1D row-index predicate (`valid[:, None]`),
// optionally intersected with a static column prefix `c < K`.
inline std::optional<std::pair<int64_t, int64_t>>
matchRowDiscreteMask(Value mask, int64_t r, int64_t c, Value indexLeaf) {
  auto matchRowOnly2D = [&](Value m) -> Value {
    Value ex = unwrapExpandAxis(unwrapUnary(m, "tt.broadcast"), 1);
    return (ex && isRowIndexPredicate1D(ex, indexLeaf, r)) ? ex : Value{};
  };
  Value valid1D = matchRowOnly2D(mask);
  int64_t activeCols = c;
  if (!valid1D) {
    if (Operation *both = def(mask);
        named(both, "arith.andi") && both->getNumOperands() == 2) {
      for (int i = 0; i < 2 && !valid1D; ++i)
        if (Value v = matchRowOnly2D(both->getOperand(i)))
          if (auto k = prefixBound(both->getOperand(1 - i), c, 0)) {
            valid1D = v;
            activeCols = *k;
          }
    }
  }
  if (!valid1D)
    return std::nullopt;
  const int64_t hMax = deriveRowDiscreteUpperBound(valid1D, indexLeaf, r);
  return std::pair<int64_t, int64_t>{
      std::clamp<int64_t>(
          std::llround(double(hMax) * kRowDiscreteMaskDefaultActiveRatio), 1,
          r),
      activeCols};
}

inline std::optional<Geometry> match(Operation *op, bool fullGroupStore = false,
                                     bool fullGroupF4 = false,
                                     bool generalizedF1F2Load = false) {
  const bool generalizedPayload =
      fullGroupStore || fullGroupF4 || generalizedF1F2Load;
  Value value, address, mask;
  auto load = dyn_cast<triton::LoadOp>(op);
  if (load) {
    if ((fullGroupStore && !fullGroupF4 && !generalizedF1F2Load) ||
        !isDefaultLoadPolicy(load))
      return std::nullopt;
    if (!generalizedF1F2Load) {
      if (!load.getResult().hasOneUse())
        return std::nullopt;
      auto consumer =
          dyn_cast<triton::StoreOp>(*load.getResult().getUsers().begin());
      if (!consumer || consumer.getValue() != load.getResult() ||
          consumer->getBlock() != op->getBlock())
        return std::nullopt;
    }
    value = load.getResult();
    address = load.getPtr();
    mask = load.getMask();
  } else {
    auto store = dyn_cast<triton::StoreOp>(op);
    if (generalizedF1F2Load || !isDefaultStorePolicy(store) ||
        (!generalizedPayload &&
         !store.getValue().getDefiningOp<triton::LoadOp>()))
      return std::nullopt;
    value = store.getValue();
    address = store.getPtr();
    mask = store.getMask();
  }

  auto type = dyn_cast<RankedTensorType>(value.getType());
  auto ptrType = dyn_cast<RankedTensorType>(address.getType());
  if (!type || type.getRank() != 2 || type.getEncoding() || !ptrType)
    return std::nullopt;
  Type element = type.getElementType();
  int64_t bytes = 4;
  if (!generalizedPayload) {
    if (!element.isF32())
      return std::nullopt;
  } else if (element.isSignlessInteger(8)) {
    if (generalizedF1F2Load)
      return std::nullopt;
    bytes = 1;
  } else if (element.isF16() || element.isBF16()) {
    bytes = 2;
  } else if (element.isSignlessInteger(64)) {
    bytes = 8;
  } else if (!element.isF32() && !element.isSignlessInteger(32)) {
    return std::nullopt;
  }
  auto leaf = dyn_cast<triton::PointerType>(ptrType.getElementType());
  if (!leaf || leaf.getAddressSpace() != 1 ||
      (generalizedPayload && (leaf.getPointeeType() != element ||
                              ptrType.getShape() != type.getShape())))
    return std::nullopt;
  const int64_t r = type.getDimSize(0), c = type.getDimSize(1);
  const bool shapeOk =
      generalizedF1F2Load
          ? (r > 0 && c > 0 && r * c >= 32 && r * c * bytes <= 65536)
      : fullGroupF4 ? (r > 0 && c > 0 && r * c >= 32 && r * c * bytes <= 16384)
      : fullGroupStore
          ? (r > 0 && c > 0 && r <= 1024 && c <= 4096 && r * c >= 32 &&
             r * c * bytes <= 65536)
          : (r >= 2 && c >= 2 && r <= 4096 && c <= 4096 && r * c <= 8192);
  if (!shapeOk)
    return std::nullopt;
  const bool allowTritonForms = generalizedF1F2Load || fullGroupStore;
  Operation *add = def(address);
  if (!named(add, "tt.addptr") || add->getNumOperands() != 2)
    return std::nullopt;
  Value rowOffset;
  if (Operation *sum = def(add->getOperand(1));
      named(sum, "arith.addi") && sum->getNumOperands() == 2) {
    if (matchColumnRange(sum->getOperand(1), r, c, allowTritonForms))
      rowOffset = sum->getOperand(0);
    else if (allowTritonForms &&
             matchColumnRange(sum->getOperand(0), r, c, true))
      rowOffset = sum->getOperand(1);
    else
      return std::nullopt;
  } else if (allowTritonForms && c == 1) {
    // For UNIT_SIZE == 1 (e.g. 2B fp16 gather/scatter), `+ arange(0, 1)` folds.
    rowOffset = add->getOperand(1);
  } else {
    Operation *rowAdd = def(peelUnary(add->getOperand(0), "tt.broadcast"));
    if (!named(rowAdd, "tt.addptr") || rowAdd->getNumOperands() != 2 ||
        !matchColumnRange(add->getOperand(1), r, c, allowTritonForms))
      return std::nullopt;
    rowOffset = rowAdd->getOperand(1);
  }

  auto rowMatch = matchRowIndexAndPitch(rowOffset, r, c, generalizedF1F2Load,
                                        fullGroupF4, fullGroupStore);
  if (!rowMatch)
    return std::nullopt;
  auto [indexLeaf, pitch] = *rowMatch;
  auto makeGeometry = [&](int64_t h, int64_t k, bool rowDiscrete = false) {
    return Geometry{
        h,
        k,
        bool(load),
        F2StoreShape{r, c, h, k, bytes, element.isSignlessInteger(8)},
        pitch,
        rowDiscrete};
  };
  if (!mask)
    return makeGeometry(r, c);
  if (generalizedPayload) {
    if (auto h = prefixBound(mask, r, 1))
      return makeGeometry(*h, c);
    if (auto k = prefixBound(mask, c, 0))
      return makeGeometry(r, *k);
    if (auto rd = matchRowDiscreteMask(mask, r, c, indexLeaf))
      return makeGeometry(rd->first, rd->second, true);
    if (allowTritonForms && isGridRowBoundaryMask(mask, r))
      return makeGeometry(r, c);
  }
  Operation *both = def(mask);
  if (!named(both, "arith.andi") || both->getNumOperands() != 2)
    return std::nullopt;
  auto h = prefixBound(both->getOperand(0), r, 1);
  auto k = prefixBound(both->getOperand(1), c, 0);
  if (generalizedPayload && (!h || !k)) {
    h = prefixBound(both->getOperand(1), r, 1);
    k = prefixBound(both->getOperand(0), c, 0);
  }
  return (h && k) ? std::optional(makeGeometry(*h, *k)) : std::nullopt;
}

inline double fittedStageCycles(const Geometry &g, int64_t factor) {
  const double bytes512 = (4.0 * g.rows * g.columns) / 512.0;
  if (factor == 1)
    return 43.46427574221577 + 108.32142184621522 * bytes512;
  if (factor == 2)
    return 57.999949370111736 + 99.49999595327037 * bytes512;
  return std::numeric_limits<double>::quiet_NaN();
}

inline bool usesCalibratedSegments(const StageRoutePlan &plan) {
  return plan.diagnostic<bool>("calibrated_simt_segments_applied") ||
         plan.diagnostic<bool>("calibrated_simd_segments_load_applied");
}

inline bool priceCompatibleSchedule(const StageRoutePlan &plan, int64_t factor,
                                    const SimdSimtCostModelOptions &options) {
  const int64_t programs = factor == 1 ? 1 : 4;
  if (!plan.legal || options.logicalProgramCountHint != programs ||
      options.sourceLogicalProgramCountHint != programs ||
      plan.runtimePhysicalProgramCount != programs ||
      plan.runtimeSchedulingSlotCount != programs ||
      plan.runtimeLogicalProgramsPerSchedulingSlot != 1 ||
      plan.runtimeLoopIterationCount != 1 ||
      plan.diagnostic<bool>("native_indirect_chain_applied"))
    return false;
  if (factor == 1)
    return plan.runtimeFullGroupCount == 1 && plan.runtimeTailProgramCount == 0;
  return options.compileOn91095 &&
         options.wholeKernelSuperblockMaterializable &&
         options.physicalVectorCoreCountHint == 56 &&
         plan.runtimeFullGroupCount == 0 && plan.runtimeTailProgramCount == 1;
}

inline bool generalizedF1LoadSchedule(const StageRoutePlan &plan) {
  if (!plan.legal || plan.diagnostic<bool>("native_indirect_chain_applied") ||
      plan.runtimeTailProgramCount != 0)
    return false;
  return plan.runtimePhysicalProgramCount > 1
             ? (plan.runtimeLogicalProgramsPerSchedulingSlot >= 1 &&
                plan.runtimeFullGroupCount >= 1)
             : (plan.runtimeLogicalProgramsPerSchedulingSlot == 1 &&
                plan.runtimeFullGroupCount == 1);
}

inline bool multiCoreFactorSchedule(const StageRoutePlan &plan, unsigned warps,
                                    int64_t factor) {
  return f1f2_load_detail::isLegalMultiCoreLoadWF(warps, factor) &&
         plan.legal && plan.runtimePhysicalProgramCount > 1 &&
         plan.runtimeLogicalProgramsPerSchedulingSlot >= factor &&
         plan.runtimeFullGroupCount >= 1 && plan.runtimeTailProgramCount >= 0 &&
         plan.runtimeTailProgramCount < factor &&
         !plan.diagnostic<bool>("native_indirect_chain_applied");
}

inline bool fullGroupSchedule(const StageRoutePlan &plan,
                              const SimdSimtCostModelOptions &options,
                              int64_t factor, int64_t blocks) {
  const int64_t programs = factor * blocks;
  return plan.legal && options.compileOn91095 &&
         options.wholeKernelSuperblockMaterializable &&
         options.logicalProgramCountHint == programs &&
         options.sourceLogicalProgramCountHint == programs &&
         plan.runtimePhysicalProgramCount == blocks &&
         plan.runtimeSchedulingSlotCount == blocks &&
         plan.runtimeLogicalProgramsPerSchedulingSlot == factor &&
         plan.runtimeFullGroupCount == 1 && plan.runtimeTailProgramCount == 0 &&
         plan.runtimeLoopIterationCount == 1 &&
         !plan.diagnostic<bool>("native_indirect_chain_applied");
}

inline bool fullF2StoreSchedule(const StageRoutePlan &plan,
                                const SimdSimtCostModelOptions &options) {
  return fullGroupSchedule(plan, options, 2, 1);
}

inline bool fullF4Schedule(const StageRoutePlan &plan,
                           const SimdSimtCostModelOptions &options) {
  const int64_t b = plan.runtimePhysicalProgramCount;
  return (b == 1 || b == 2 || b == 4 || b == 8) &&
         fullGroupSchedule(plan, options, 4, b);
}

inline double expectedScaledQuote(const StageRoutePlan &plan, size_t stageIndex,
                                  double unitPrice, bool hasV1Schedule,
                                  bool insideV1Loop,
                                  bool hasLinearPredicatedTail) {
  if (stageIndex >= plan.runtimeStages.size())
    return unitPrice;
  const auto &run = plan.runtimeStages[stageIndex];
  if (hasV1Schedule && !insideV1Loop)
    return unitPrice;
  if (plan.candidate == StageKernelRouteKind::AllSIMD)
    return double(std::max<int64_t>(1, run.logicalProgramsPerSchedulingSlot)) *
           unitPrice;
  if (plan.candidate == StageKernelRouteKind::AllSIMT) {
    if (hasV1Schedule && insideV1Loop && hasLinearPredicatedTail &&
        run.tailProgramCount > 0 && plan.routeSuperblockFactor > 1)
      return double(run.fullGroupCount) * unitPrice +
             (unitPrice / double(plan.routeSuperblockFactor)) *
                 double(run.tailProgramCount);
    return double(std::max<int64_t>(1, run.loopIterationCount)) * unitPrice;
  }
  return unitPrice;
}

inline bool quotesPreserved(const StageRoutePlan &plan,
                            const StageRoutePlan &baseline,
                            const StagePartition &partition,
                            const std::map<size_t, double> &quotes,
                            bool hasV1Schedule, bool hasLinearPredicatedTail) {
  if (plan.logicalStageCycles.size() != baseline.logicalStageCycles.size() ||
      plan.scopeHandoffCycles != baseline.scopeHandoffCycles)
    return false;
  for (size_t i = 0; i < plan.logicalStageCycles.size(); ++i) {
    auto q = quotes.find(i);
    const double expected =
        q == quotes.end()
            ? baseline.logicalStageCycles[i]
            : expectedScaledQuote(
                  plan, i, q->second, hasV1Schedule,
                  partition.stages[i].features.insideAutoBlockifyV1Loop,
                  hasLinearPredicatedTail);
    if (!std::isfinite(expected) || !std::isfinite(plan.logicalStageCycles[i]))
      return false;
    const double tol = 1.e-8 * std::max(1.0, std::abs(expected));
    if (std::abs(plan.logicalStageCycles[i] - expected) >= tol)
      return false;
  }
  return true;
}

inline F1F2LoadShape makeLoadShape(const Geometry &g, int64_t activeCores) {
  const auto &sh = g.fullGroupStoreShape;
  return F1F2LoadShape{sh.rows,          sh.columns, sh.activeRows,
                       sh.activeColumns, g.rowPitch, sh.elementBytes,
                       activeCores};
}

inline F1StoreShape makeStoreShape(const Geometry &g, int64_t activeCores) {
  const auto &sh = g.fullGroupStoreShape;
  return F1StoreShape{sh.rows,          sh.columns, sh.activeRows,
                      sh.activeColumns, g.rowPitch, sh.elementBytes,
                      activeCores};
}

template <typename Costs>
inline auto findImpl(Costs &costs, StageMode mode, bool localScope,
                     int64_t factor, int64_t aivSubblocks) {
  return llvm::find_if(costs, [&](const auto &cost) {
    const auto &p = cost.implementation;
    return p.mode == mode && p.localScope == localScope &&
           p.superblockFactor == factor && p.aivSubblocks == aivSubblocks;
  });
}

inline std::vector<Geometry> matchAllStageOps(ArrayRef<Operation *> ops,
                                              bool fullGroupStore,
                                              bool fullGroupF4,
                                              bool generalizedF1F2Load) {
  std::vector<Geometry> out;
  out.reserve(ops.size());
  for (Operation *op : ops) {
    auto g = match(op, fullGroupStore, fullGroupF4, generalizedF1F2Load);
    if (!g)
      return {};
    out.push_back(*g);
  }
  return out;
}

inline double priceSimtOp(const Geometry &g, int64_t factor, unsigned warps,
                          int64_t activeCores, int64_t physicalPrograms,
                          bool multiCoreFactor, bool fullGroupStore,
                          bool fullGroupF4, bool allowLegacyFallback,
                          bool &usedF1LoadFormula) {
  const auto &sh = g.fullGroupStoreShape;
  if (multiCoreFactor)
    return g.isLoad ? fittedMultiCoreLoadGroupSystemCycles(
                          makeLoadShape(g, activeCores), warps, factor)
                    : fittedMultiCoreStoreGroupSystemCycles(
                          makeStoreShape(g, activeCores), warps, factor);
  if (factor == 1 && !g.isLoad)
    return fittedF1StoreSystemCycles(makeStoreShape(g, activeCores), warps);
  if (factor == 1 && g.isLoad) {
    const double p =
        fittedF1LoadSystemCycles(makeLoadShape(g, activeCores), warps);
    if (std::isfinite(p)) {
      usedF1LoadFormula = true;
      return p;
    }
    return allowLegacyFallback ? fittedStageCycles(g, factor) : p;
  }
  if (fullGroupStore) {
    if (g.isLoad)
      return fittedF2LoadSystemCycles(makeLoadShape(g, activeCores), warps);
    if (g.rowPitch != 256 && g.rowPitch != 1024 && g.rowPitch != 32768)
      return std::numeric_limits<double>::quiet_NaN();
    double p = fittedF2StoreSystemCycles(sh, warps);
    return (g.isRowDiscreteMask && std::isfinite(p))
               ? std::max(1.0, p * kRowDiscreteF2StoreOverlapScale)
               : p;
  }
  if (fullGroupF4) {
    const F4SegmentsShape f4{sh.rows,          sh.columns, sh.activeRows,
                             sh.activeColumns, g.rowPitch, sh.elementBytes};
    double p =
        g.isLoad ? fittedF4LoadSystemCycles(f4, warps)
                 : fittedF4StoreSystemCycles(f4, warps, physicalPrograms,
                                             /*disableConf2kMultiBlock=*/true);
    if (g.isRowDiscreteMask && std::isfinite(p)) {
      if (g.isLoad && warps == 16)
        p = std::max(1.0, p * kRowDiscreteF4W16LoadDivergenceScale);
      else if (!g.isLoad)
        p = std::max(1.0, p * kRowDiscreteF4StoreOverlapScale);
    }
    return p;
  }
  return fittedStageCycles(g, factor);
}

inline double priceSimdOp(const Geometry &g, int64_t activeCores,
                          int64_t iterCount, int64_t sharedLoopMaskLoadCount,
                          bool &anyLoopRowMask) {
  const auto &sh = g.fullGroupStoreShape;
  const bool loopRowMask = g.isRowDiscreteMask && g.isLoad && iterCount > 1 &&
                           sh.columns * sh.elementBytes >= 32;
  anyLoopRowMask |= loopRowMask;
  if (loopRowMask)
    return fittedSimdRank2SegmentsLoopRowMaskedLoadSystemCycles(
        makeLoadShape(g, activeCores), sharedLoopMaskLoadCount);
  if (g.isRowDiscreteMask)
    return fittedSimdRank2SegmentsRowDiscreteSystemCycles(
        makeLoadShape(g, activeCores), g.isLoad);
  if (!g.isLoad && activeCores > 1 && sh.activeRows == sh.rows &&
      sh.activeColumns == sh.columns)
    return fittedSimdRank2SegmentsStoreSystemCycles(
        makeStoreShape(g, activeCores));
  return fittedSimdRank2SegmentsLoadSystemCycles(makeLoadShape(g, activeCores));
}

inline bool syncMixedStageQuotes(StageCostTable &mixedPriced,
                                 const std::map<size_t, double> &stageQuotes,
                                 StageMode mode, bool localScope,
                                 int64_t factor,
                                 bool clearLocalCompletionInclusive) {
  bool synced = false;
  for (const auto &[index, price] : stageQuotes) {
    for (auto &cost : mixedPriced.stages[index].implementations) {
      const auto &p = cost.implementation;
      if (p.mode == mode && p.localScope == localScope &&
          p.superblockFactor == factor) {
        cost.totalCycles = price;
        cost.resources = StageResourceCycles{};
        if (clearLocalCompletionInclusive)
          cost.localScopeCompletionInclusive = false;
        synced = true;
      }
    }
  }
  return synced;
}

inline bool stageRunMatches(const StageRoutePlan &baseline,
                            const LogicalStage &s,
                            const StageRuntimeSchedule &run, int64_t factor,
                            bool fullGroupStore, bool fullGroupF4,
                            bool multiCoreFactor, bool multiTileMultiCoreF1) {
  if (!multiCoreFactor && !multiTileMultiCoreF1 && run.loopIterationCount != 1)
    return false;
  if (fullGroupStore || fullGroupF4) {
    const int64_t expectedLps = fullGroupF4 ? 4 : 2;
    const int64_t expectedSlots =
        fullGroupF4 ? baseline.runtimePhysicalProgramCount : 1;
    return run.logicalProgramsPerSchedulingSlot == expectedLps &&
           run.schedulingSlotCount == expectedSlots &&
           run.fullGroupCount == 1 && run.tailProgramCount == 0 &&
           run.tailMode == "factorF_only" &&
           !s.features.insideAutoBlockifyV1Loop;
  }
  if (multiCoreFactor)
    return run.logicalProgramsPerSchedulingSlot >= factor &&
           run.fullGroupCount >= 1 && run.tailProgramCount >= 0 &&
           run.tailProgramCount < factor;
  return multiTileMultiCoreF1 ||
         (run.logicalProgramsPerSchedulingSlot == 1 &&
          (factor <= 1 || (s.features.insideAutoBlockifyV1Loop &&
                           run.tailMode == "factorF_predicated_tail")));
}

using TargetList = std::vector<std::pair<size_t, std::vector<Geometry>>>;

inline bool tryRepriceSimdStage(
    size_t index, const std::vector<Geometry> &geoms,
    const StagePartition &partition, const TargetList &selectedTargets,
    const StageCostModelSummary &routes,
    std::vector<StageImplementationCost> &costs, int64_t activeCores,
    unsigned warps, double iterScale, std::map<size_t, double> &simdQuotes,
    bool &syncedMixedSimd) {
  if (index >= routes.allSimd.implementations.size())
    return false;
  const auto &sImpl = routes.allSimd.implementations[index];
  if (sImpl.mode != StageMode::SIMD || sImpl.localScope ||
      sImpl.superblockFactor != 1 || sImpl.aivSubblocks != 1)
    return false;
  bool allEligible = true, anyFullMc = false, anyRowDiscrete = false;
  for (const Geometry &g : geoms) {
    const auto &sh = g.fullGroupStoreShape;
    const bool full =
        sh.activeRows == sh.rows && sh.activeColumns == sh.columns;
    allEligible &=
        (g.isLoad && full) ||
        (!g.isLoad && !g.isRowDiscreteMask && activeCores > 1 && full) ||
        (g.isRowDiscreteMask && sh.activeColumns == sh.columns);
    anyFullMc |= !g.isRowDiscreteMask && activeCores > 1 && full;
    anyRowDiscrete |= g.isRowDiscreteMask;
  }
  if (!allEligible)
    return false;
  auto simdIt = findImpl(costs, StageMode::SIMD, false, 1, 1);
  if (simdIt == costs.end() ||
      !(warps == 32 || anyFullMc || anyRowDiscrete ||
        simdIt->resources.indirectMemoryAnalyticalFallback))
    return false;
  const auto &s = partition.stages[index];
  int64_t sharedLoopMaskLoadCount = 1;
  if (s.iterationCount > 1 && anyRowDiscrete) {
    int64_t count = 0;
    for (const auto &[otherIdx, otherGeoms] : selectedTargets) {
      if (partition.stages[otherIdx].iterationCount != s.iterationCount ||
          partition.stages[otherIdx].enclosingLoopStages !=
              s.enclosingLoopStages)
        continue;
      count += llvm::count_if(otherGeoms, [](const Geometry &og) {
        return og.isRowDiscreteMask && og.isLoad;
      });
    }
    sharedLoopMaskLoadCount = std::max<int64_t>(1, count);
  }
  double singleIterSimd = 0.0;
  bool anyLoopRowMask = false;
  for (const Geometry &g : geoms) {
    const double opSimd = priceSimdOp(g, activeCores, s.iterationCount,
                                      sharedLoopMaskLoadCount, anyLoopRowMask);
    if (!std::isfinite(opSimd) || opSimd <= 0)
      return false;
    singleIterSimd += opSimd;
  }
  if (!std::isfinite(singleIterSimd) || singleIterSimd <= 0)
    return false;
  const double simdPrice = iterScale * singleIterSimd;
  simdIt->totalCycles = simdPrice;
  simdIt->resources = StageResourceCycles{};
  if (geoms.front().isLoad) {
    simdIt->resources.load = simdPrice;
    simdIt->indirectLoadPricing =
        anyLoopRowMask   ? "calibrated_simd_rank2_segments_load_loop_row_masked"
        : anyRowDiscrete ? "calibrated_simd_rank2_segments_load_row_discrete"
                         : "calibrated_simd_rank2_segments_load";
  } else {
    simdIt->resources.store = simdPrice;
    simdIt->indirectStorePricing =
        anyRowDiscrete ? "calibrated_simd_rank2_segments_store_row_discrete"
                       : "calibrated_simd_rank2_segments_store";
  }
  simdQuotes.emplace(index, simdPrice);
  if (routes.mixed.legal && index < routes.mixed.implementations.size() &&
      routes.mixed.implementations[index].mode == StageMode::SIMD)
    syncedMixedSimd = true;
  return true;
}

inline bool apply(const StagePartition &partition, const StageCostTable &table,
                  const HardwareProfile &hardware,
                  const SimdSimtCostModelOptions &options, double mhz,
                  unsigned warps, StageCostModelSummary &routes) {
  if (hardware.target != "Ascend950PR/dav-c310" ||
      options.actualTarget != "Ascend950PR_9579" || mhz != 1000 ||
      (!supportsF2StoreWarps(warps) && warps != 64) ||
      !partition.operationOwnershipComplete ||
      partition.stages.size() != table.stages.size())
    return false;
  const bool hasV1Schedule = llvm::any_of(table.stages, [](const auto &stage) {
    return stage.model == "auto_blockify_dispatch" ||
           stage.model == "auto_blockify_loop";
  });
  const bool canQuoteSimdLoad =
      (!hasV1Schedule || routes.allSimd.runtimePhysicalProgramCount > 1) &&
      routes.allSimd.legal && routes.allSimd.routeSuperblockFactor == 1 &&
      !routes.allSimd.diagnostic<bool>(
          "qualified_normal_segments_load_bundle_applied") &&
      !routes.allSimd.diagnostic<bool>(
          "qualified_normal_segments_bundle_applied");
  const auto fullF2 = routes.allSimtFactorPlans.find(2);
  const bool canQuoteFullStore = supportsF2StoreWarps(warps) &&
                                 !hasV1Schedule &&
                                 fullF2 != routes.allSimtFactorPlans.end() &&
                                 fullF2StoreSchedule(fullF2->second, options);
  const auto fullF4 = routes.allSimtFactorPlans.find(4);
  const bool canQuoteFullF4 = supportsF4Warps(warps) && !hasV1Schedule &&
                              fullF4 != routes.allSimtFactorPlans.end() &&
                              fullF4Schedule(fullF4->second, options);
  const auto f1 = routes.allSimtFactorPlans.find(1);
  const bool canQuoteF1 = f1 != routes.allSimtFactorPlans.end() &&
                          priceCompatibleSchedule(f1->second, 1, options);
  const bool canQuoteF1Load =
      canQuoteF1 || (f1 != routes.allSimtFactorPlans.end() &&
                     generalizedF1LoadSchedule(f1->second));
  const bool canQuoteMultiCoreF1Store =
      f1 != routes.allSimtFactorPlans.end() &&
      generalizedF1LoadSchedule(f1->second) &&
      f1->second.runtimePhysicalProgramCount > 1 &&
      f1_store_detail::isLegalMultiCoreStoreWF(warps, 1);

  TargetList targets, f1Targets, fullStoreTargets, fullF4Targets;
  for (size_t i = 0; i < partition.stages.size(); ++i) {
    const auto &s = partition.stages[i];
    if (table.stages[i].model != "partial_continuous_tile_memory" ||
        s.operations.empty() || s.iterationCount < 1 ||
        s.workload.paysKernelSetup || s.features.hasDot)
      continue;
    const bool singleStraightLine =
        (s.operations.size() == 1 && s.iterationCount == 1);
    bool f1Matched = false;
    if (canQuoteF1Load || (canQuoteFullStore && singleStraightLine)) {
      if (auto matched = matchAllStageOps(s.operations, false, false, true);
          !matched.empty()) {
        if (canQuoteF1Load) {
          f1Targets.emplace_back(i, matched);
          f1Matched = true;
        }
        if (canQuoteFullStore && singleStraightLine)
          fullStoreTargets.emplace_back(i, std::move(matched));
      }
    }
    if (warps == 4 && singleStraightLine) {
      if (auto g = match(s.operations.front())) {
        std::vector<Geometry> one{*g};
        targets.emplace_back(i, one);
        if (canQuoteF1 && g->isLoad && !f1Matched)
          f1Targets.emplace_back(i, std::move(one));
      }
    }
    if (canQuoteFullStore || canQuoteF1 || canQuoteMultiCoreF1Store) {
      if (auto matched = matchAllStageOps(s.operations, true, false, false);
          !matched.empty()) {
        const bool allF1Legal = llvm::all_of(matched, [&](const Geometry &g) {
          const auto &sh = g.fullGroupStoreShape;
          return (canQuoteF1 && singleStraightLine && sh.rows <= 64 &&
                  sh.rows * sh.columns <= 8192) ||
                 (canQuoteMultiCoreF1Store && sh.rows <= 1024 &&
                  sh.rows * sh.columns * sh.elementBytes <= 65536);
        });
        if (canQuoteFullStore && singleStraightLine)
          fullStoreTargets.emplace_back(i, matched);
        if (allF1Legal)
          f1Targets.emplace_back(i, std::move(matched));
      }
    }
    if (canQuoteFullF4 && singleStraightLine) {
      if (auto g = match(s.operations.front(), false, true))
        fullF4Targets.emplace_back(i, std::vector<Geometry>{*g});
    }
  }
  if (targets.empty() && f1Targets.empty() && fullStoreTargets.empty() &&
      fullF4Targets.empty())
    return false;

  bool changed = false, syncedMixedAny = false;
  StageCostTable mixedPriced = table;
  for (auto &entry : routes.allSimtFactorPlans) {
    const int64_t factor = entry.first;
    auto &baseline = entry.second;
    const bool fullGroupStore = factor == 2 && canQuoteFullStore;
    const bool fullGroupF4 = factor == 4 && canQuoteFullF4;
    const bool multiCoreFactor =
        !fullGroupStore && !fullGroupF4 && factor > 1 &&
        multiCoreFactorSchedule(baseline, warps, factor);
    const auto &selectedTargets = (factor == 1 || multiCoreFactor) ? f1Targets
                                  : fullGroupStore ? fullStoreTargets
                                  : fullGroupF4    ? fullF4Targets
                                                   : targets;
    if (selectedTargets.empty() ||
        (!fullGroupStore && !fullGroupF4 && !multiCoreFactor &&
         ((factor != 1 && factor != 2) ||
          (factor == 1 ? !canQuoteF1Load
                       : !priceCompatibleSchedule(baseline, factor, options)))))
      continue;

    StageCostTable priced = table;
    std::map<size_t, double> quotes, simdQuotes, localMixedUpdates;
    bool syncedMixedLocal = false, syncedMixedSimd = false;
    for (const auto &[index, geoms] : selectedTargets) {
      if (geoms.empty() || index >= baseline.implementations.size() ||
          index >= baseline.runtimeStages.size())
        continue;
      const Geometry &primary = geoms.front();
      if (factor == 2 && !fullGroupStore && !multiCoreFactor && !primary.isLoad)
        continue;
      const auto &s = partition.stages[index];
      const auto &impl = baseline.implementations[index];
      const auto &run = baseline.runtimeStages[index];
      const bool multiTileMultiCoreF1 =
          factor == 1 && baseline.runtimePhysicalProgramCount > 1 &&
          run.logicalProgramsPerSchedulingSlot >= 1 &&
          run.fullGroupCount >= 1 && run.tailProgramCount == 0;
      if (impl.mode != StageMode::SIMT || impl.localScope ||
          impl.superblockFactor != factor || impl.aivSubblocks != 1 ||
          !stageRunMatches(baseline, s, run, factor, fullGroupStore,
                           fullGroupF4, multiCoreFactor, multiTileMultiCoreF1))
        continue;
      auto &costs = priced.stages[index].implementations;
      auto it = findImpl(costs, StageMode::SIMT, false, factor, 1);
      if (it == costs.end())
        continue;
      const int64_t activeCores =
          std::max<int64_t>(1, baseline.runtimePhysicalProgramCount);
      const double iterScale = double(std::max<int64_t>(1, s.iterationCount));
      double singleIterPrice = 0.0;
      bool allOpsPriced = true, usedF1LoadFormula = false;
      for (const Geometry &g : geoms) {
        const double opPrice = priceSimtOp(
            g, factor, warps, activeCores, baseline.runtimePhysicalProgramCount,
            multiCoreFactor, fullGroupStore, fullGroupF4,
            geoms.size() == 1 && s.iterationCount == 1, usedF1LoadFormula);
        if (!std::isfinite(opPrice) || opPrice <= 0) {
          allOpsPriced = false;
          break;
        }
        singleIterPrice += opPrice;
      }
      if (!allOpsPriced || !std::isfinite(singleIterPrice) ||
          singleIterPrice <= 0)
        continue;
      const double price = iterScale * singleIterPrice;
      const double delta = price - it->totalCycles;
      it->totalCycles = price;
      it->resources = StageResourceCycles{};
      if (multiCoreFactor) {
        it->predicatedTailBodyCycles.clear();
        it->predicatedTailBodyCycles.reserve(static_cast<size_t>(factor - 1));
        const double perTilePrice = price / double(factor);
        for (int64_t active = 1; active < factor; ++active)
          it->predicatedTailBodyCycles.push_back(perTilePrice * double(active));
      }
      if (primary.isLoad) {
        it->resources.load = price;
        it->indirectLoadPricing =
            fullGroupF4         ? "calibrated_simt_segments_f4_full_load"
            : fullGroupStore    ? "calibrated_simt_segments_f2_full_load"
            : usedF1LoadFormula ? "calibrated_simt_segments_f1_load"
                                : "calibrated_simt_segments";
      } else {
        it->resources.store = price;
        it->indirectStorePricing =
            (factor == 1)    ? "calibrated_simt_segments_f1_dev7_store"
            : fullGroupStore ? "calibrated_simt_segments_f2_full_store"
            : fullGroupF4    ? "calibrated_simt_segments_f4_full_store"
                             : "calibrated_simt_segments";
      }
      const bool repricedSimdStage =
          factor == 1 && canQuoteSimdLoad &&
          tryRepriceSimdStage(index, geoms, partition, selectedTargets, routes,
                              costs, activeCores, warps, iterScale, simdQuotes,
                              syncedMixedSimd);
      // Keep mixed local-scope SIMT pricing symmetric with whole-kernel SIMT.
      if (routes.mixed.legal && index < routes.mixed.implementations.size()) {
        const auto &mImpl = routes.mixed.implementations[index];
        if (factor == 1 &&
            (repricedSimdStage ||
             (mImpl.mode == StageMode::SIMT && mImpl.localScope &&
              mImpl.superblockFactor == 1))) {
          if (auto localIt =
                  findImpl(costs, StageMode::SIMT, true, 1, mImpl.aivSubblocks);
              localIt != costs.end()) {
            localIt->totalCycles = std::max(1.0, localIt->totalCycles + delta);
            syncedMixedLocal = true;
          }
        }
        if (baseline.runtimePhysicalProgramCount > 1 &&
            (factor == 1 || multiCoreFactor))
          localMixedUpdates.emplace(index, price);
      }
      quotes.emplace(index, price);
    }
    if (quotes.empty() && simdQuotes.empty())
      continue;
    auto updated = solveStageRoutes(priced, hardware.scopeHandoff);
    if (!updated) {
      llvm::consumeError(updated.takeError());
      continue;
    }
    bool factorApplied = false, simdApplied = false;
    if (auto result = updated->allSimtFactorPlans.find(factor);
        !quotes.empty() && result != updated->allSimtFactorPlans.end()) {
      auto &plan = result->second;
      const bool schedulePreserved =
          fullGroupStore    ? fullF2StoreSchedule(plan, options)
          : fullGroupF4     ? fullF4Schedule(plan, options)
          : multiCoreFactor ? multiCoreFactorSchedule(plan, warps, factor)
          : factor == 1     ? generalizedF1LoadSchedule(plan)
                            : priceCompatibleSchedule(plan, factor, options);
      if (schedulePreserved &&
          quotesPreserved(plan, baseline, partition, quotes, hasV1Schedule,
                          multiCoreFactor)) {
        plan.diagnostic<bool>("calibrated_simt_segments_applied") = true;
        if (fullGroupStore)
          plan.diagnostic<bool>(
              "calibrated_simt_segments_f2_full_store_applied") = true;
        if (fullGroupF4)
          plan.diagnostic<bool>("calibrated_simt_segments_f4_full_applied") =
              true;
        plan.diagnostic<int64_t>("calibrated_simt_segments_owner_count") =
            static_cast<int64_t>(quotes.size());
        baseline = std::move(plan);
        factorApplied = changed = true;
      }
    }
    if (!simdQuotes.empty() && updated->allSimd.legal &&
        quotesPreserved(updated->allSimd, routes.allSimd, partition, simdQuotes,
                        hasV1Schedule, /*hasLinearPredicatedTail=*/false)) {
      updated->allSimd.diagnostic<bool>(
          "calibrated_simd_segments_load_applied") = true;
      updated->allSimd.diagnostic<int64_t>(
          "calibrated_simd_segments_load_owner_count") =
          static_cast<int64_t>(simdQuotes.size());
      routes.allSimd = std::move(updated->allSimd);
      simdApplied = changed = true;
    }
    if ((factorApplied || simdApplied) &&
        (syncedMixedLocal || syncedMixedSimd) && updated->mixed.legal)
      routes.mixed = std::move(updated->mixed);
    if (simdApplied)
      syncedMixedAny |= syncMixedStageQuotes(mixedPriced, simdQuotes,
                                             StageMode::SIMD, false, 1, false);
    if (factorApplied && !localMixedUpdates.empty())
      syncedMixedAny |= syncMixedStageQuotes(
          mixedPriced, localMixedUpdates, StageMode::SIMT, true, factor, true);
  }
  if (syncedMixedAny) {
    auto mixedUpdated = solveStageRoutes(mixedPriced, hardware.scopeHandoff);
    if (!mixedUpdated) {
      llvm::consumeError(mixedUpdated.takeError());
    } else if (mixedUpdated->mixed.legal) {
      routes.mixed = std::move(mixedUpdated->mixed);
      routes.mixedFactorPlans = std::move(mixedUpdated->mixedFactorPlans);
      changed = true;
    }
  }
  return changed;
}

} // namespace mlir::ascend::simt_segments
#endif
