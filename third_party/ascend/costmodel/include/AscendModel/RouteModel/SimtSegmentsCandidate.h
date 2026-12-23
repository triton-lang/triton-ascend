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
    Value lhs = add->getOperand(0);
    Value rhs = add->getOperand(1);
    if (isUniformOrScalarValue(rhs) && range(peelIntCasts(lhs), cols))
      return true;
    if (isUniformOrScalarValue(lhs) && range(peelIntCasts(rhs), cols))
      return true;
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
  if (cols == 1) {
    if (auto zero = uniformInteger(peelViewsAndCasts(plane));
        zero && *zero == 0)
      return true;
  }
  Value cur = peelIntCasts(plane);
  if (Operation *add = def(cur);
      named(add, "arith.addi") && add->getNumOperands() == 2) {
    if (isUniformOrScalarValue(add->getOperand(1)))
      cur = peelIntCasts(add->getOperand(0));
    else if (isUniformOrScalarValue(add->getOperand(0)))
      cur = peelIntCasts(add->getOperand(1));
  }
  if (Operation *b = def(cur);
      named(b, "tt.broadcast") && b->getNumOperands() == 1)
    cur = peelIntCasts(b->getOperand(0));
  Operation *expanded = def(cur);
  if (!named(expanded, "tt.expand_dims") || expanded->getNumOperands() != 1 ||
      !axis(expanded, 0))
    return false;
  Value leaf = peelIntCasts(expanded->getOperand(0));
  if (isContiguousColumnRange1D(leaf, cols))
    return true;
  if (cols == 1) {
    if (auto zero = uniformInteger(leaf); zero && *zero == 0)
      return true;
  }
  return false;
}

inline bool isGridRowOffsets1D(Value v, int64_t r) {
  v = peelIntCasts(v);
  if (range(v, r))
    return true;
  Operation *op = def(v);
  if ((named(op, "arith.addi") || named(op, "arith.subi")) &&
      op->getNumOperands() == 2) {
    return isGridRowOffsets1D(op->getOperand(0), r) ||
           isGridRowOffsets1D(op->getOperand(1), r);
  }
  return false;
}

// Match a standard grid-tile row boundary mask `(pid * r + arange(0, r) < N)[:,
// None]` where the mask guards only the final grid tile and steady-state tiles
// are full.
inline bool isGridRowBoundaryMask(Value mask, int64_t r) {
  auto checkCmp = [&](Value cmpVal) -> bool {
    auto cmp = dyn_cast_or_null<arith::CmpIOp>(def(cmpVal));
    if (!cmp)
      return false;
    const auto pred = cmp.getPredicate();
    if (pred != arith::CmpIPredicate::slt &&
        pred != arith::CmpIPredicate::ult &&
        pred != arith::CmpIPredicate::sle && pred != arith::CmpIPredicate::ule)
      return false;
    Value lhs = cmp.getLhs();
    Value rhs = cmp.getRhs();
    if (Operation *ex = def(lhs);
        named(ex, "tt.expand_dims") && ex->getNumOperands() == 1 && axis(ex, 1))
      lhs = ex->getOperand(0);
    return isGridRowOffsets1D(lhs, r) && isUniformOrScalarValue(rhs);
  };
  Value cur = mask;
  if (Operation *b = def(cur);
      named(b, "tt.broadcast") && b->getNumOperands() == 1)
    cur = b->getOperand(0);
  if (checkCmp(cur))
    return true;
  if (Operation *ex = def(cur);
      named(ex, "tt.expand_dims") && ex->getNumOperands() == 1 && axis(ex, 1))
    return checkCmp(ex->getOperand(0));
  return false;
}

inline std::optional<std::pair<Value, int64_t>>
matchRowIndexAndPitch(Value rowOffset, int64_t r, int64_t c,
                      bool generalizedF1F2Load, bool fullGroupF4,
                      bool fullGroupStore) {
  const bool allowTritonForms = generalizedF1F2Load || fullGroupStore;
  auto validatePitch = [&](int64_t pitch) -> bool {
    if (fullGroupF4 || generalizedF1F2Load || fullGroupStore)
      return pitch >= c;
    return pitch == 32768;
  };
  auto extractPitchFromMulOrShl =
      [&](Operation *op) -> std::optional<std::pair<Value, int64_t>> {
    if (!op || op->getNumOperands() != 2)
      return std::nullopt;
    if (named(op, "arith.muli")) {
      for (int idxOp = 0; idxOp < 2; ++idxOp) {
        Value maybePitch = op->getOperand(1 - idxOp);
        Value maybeIdx = op->getOperand(idxOp);
        std::optional<int64_t> pitch =
            uniformInteger(peelViewsAndCasts(maybePitch));
        if (!pitch && allowTritonForms && idxOp == 0) {
          Value pitchLeaf = peelViewsAndCasts(maybePitch);
          if (pitchLeaf.getType().isSignlessInteger())
            pitch = std::max<int64_t>(c, 256);
        }
        if (pitch && validatePitch(*pitch))
          return std::pair<Value, int64_t>{maybeIdx, *pitch};
      }
      return std::nullopt;
    }
    if (allowTritonForms && named(op, "arith.shli")) {
      if (auto shift = uniformInteger(peelViewsAndCasts(op->getOperand(1)));
          shift && *shift >= 0 && *shift < 62) {
        const int64_t pitch = int64_t(1) << *shift;
        if (validatePitch(pitch))
          return std::pair<Value, int64_t>{op->getOperand(0), pitch};
      }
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

  Value cur = peelIntCasts(rowOffset);
  if (Operation *b = def(cur);
      named(b, "tt.broadcast") && b->getNumOperands() == 1)
    cur = peelIntCasts(b->getOperand(0));

  // Form 1: 2D mul/shl outside expand_dims (`expand_dims(idx, 1) * pitch`).
  if (auto mulPair = extractPitchFromMulOrShl(def(cur))) {
    Value expandedVal = peelIntCasts(mulPair->first);
    if (Operation *b = def(expandedVal);
        named(b, "tt.broadcast") && b->getNumOperands() == 1)
      expandedVal = peelIntCasts(b->getOperand(0));
    Operation *expanded = def(expandedVal);
    if (named(expanded, "tt.expand_dims") && expanded->getNumOperands() == 1 &&
        axis(expanded, 1)) {
      if (auto leaf = extractLoadedIndex1D(expanded->getOperand(0)))
        return std::pair<Value, int64_t>{*leaf, mulPair->second};
    }
  }

  // Form 2: 1D mul/shl inside expand_dims (`(idx * pitch)[:, None]`), or
  // folded unit-stride (`idx[:, None]` when c == 1).
  if (allowTritonForms) {
    Operation *expanded = def(cur);
    if (named(expanded, "tt.expand_dims") && expanded->getNumOperands() == 1 &&
        axis(expanded, 1)) {
      Value inner = peelIntCasts(expanded->getOperand(0));
      if (auto mulPair = extractPitchFromMulOrShl(def(inner))) {
        if (auto leaf = extractLoadedIndex1D(mulPair->first))
          return std::pair<Value, int64_t>{*leaf, mulPair->second};
      }
      if (c == 1 && validatePitch(1)) {
        if (auto leaf = extractLoadedIndex1D(inner))
          return std::pair<Value, int64_t>{*leaf, 1};
      }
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
  Operation *expand = def(b->getOperand(0));
  if (!named(expand, "tt.expand_dims") || expand->getNumOperands() != 1 ||
      !axis(expand, expansionAxis))
    return std::nullopt;
  auto cmp = dyn_cast_or_null<arith::CmpIOp>(def(expand->getOperand(0)));
  if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::slt ||
      !range(cmp.getLhs(), size))
    return std::nullopt;
  auto active = uniformInteger(peelViews(cmp.getRhs()));
  if (!active || *active <= 0 || *active > size)
    return std::nullopt;
  return active;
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
    Operation *b = def(m);
    Operation *ex = (named(b, "tt.broadcast") && b->getNumOperands() == 1)
                        ? def(b->getOperand(0))
                        : nullptr;
    if (!named(ex, "tt.expand_dims") || ex->getNumOperands() != 1 ||
        !axis(ex, 1) || !isRowIndexPredicate1D(ex->getOperand(0), indexLeaf, r))
      return Value{};
    return ex->getOperand(0);
  };
  Value valid1D = matchRowOnly2D(mask);
  int64_t activeCols = c;
  if (!valid1D) {
    if (Operation *both = def(mask);
        named(both, "arith.andi") && both->getNumOperands() == 2) {
      for (int i = 0; i < 2 && !valid1D; ++i) {
        if (Value v = matchRowOnly2D(both->getOperand(i))) {
          if (auto k = prefixBound(both->getOperand(1 - i), c, 0)) {
            valid1D = v;
            activeCols = *k;
          }
        }
      }
    }
  }
  if (!valid1D)
    return std::nullopt;
  const int64_t hMax = deriveRowDiscreteUpperBound(valid1D, indexLeaf, r);
  const int64_t hHat =
      std::clamp<int64_t>(std::llround(static_cast<double>(hMax) *
                                       kRowDiscreteMaskDefaultActiveRatio),
                          1, r);
  return std::pair<int64_t, int64_t>{hHat, activeCols};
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
        load.getIsVolatile() ||
        load.getCache() != triton::CacheModifier::NONE ||
        load.getEvict() != triton::EvictionPolicy::NORMAL ||
        !load.getBoundaryCheck().empty())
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
    if (generalizedF1F2Load)
      return std::nullopt;
    auto store = dyn_cast<triton::StoreOp>(op);
    if (!store || store.getCache() != triton::CacheModifier::NONE ||
        store.getEvict() != triton::EvictionPolicy::NORMAL ||
        !store.getBoundaryCheck().empty() ||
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
  if (!leaf || leaf.getAddressSpace() != 1)
    return std::nullopt;
  if (generalizedPayload && (leaf.getPointeeType() != element ||
                             ptrType.getShape() != type.getShape()))
    return std::nullopt;
  const int64_t r = type.getDimSize(0), c = type.getDimSize(1);
  if (generalizedF1F2Load) {
    if (r <= 0 || c <= 0 || r * c < 32 || r * c * bytes > 65536)
      return std::nullopt;
  } else if (fullGroupF4) {
    if (r <= 0 || c <= 0 || r * c < 32 || r * c * bytes > 16384)
      return std::nullopt;
  } else if (fullGroupStore) {
    if (r <= 0 || c <= 0 || r > 1024 || c > 4096 || r * c < 32 ||
        r * c * bytes > 65536)
      return std::nullopt;
  } else if (r < 2 || c < 2 || r > 4096 || c > 4096 || r * c > 8192) {
    return std::nullopt;
  }
  const bool allowTritonForms = generalizedF1F2Load || fullGroupStore;
  Operation *add = def(address);
  if (!named(add, "tt.addptr") || add->getNumOperands() != 2)
    return std::nullopt;
  Value rowOffset, columnOffset;
  Operation *sum = def(add->getOperand(1));
  if (named(sum, "arith.addi") && sum->getNumOperands() == 2) {
    if (matchColumnRange(sum->getOperand(1), r, c, allowTritonForms)) {
      rowOffset = sum->getOperand(0);
      columnOffset = sum->getOperand(1);
    } else if (allowTritonForms &&
               matchColumnRange(sum->getOperand(0), r, c,
                                /*allowCastsAndUnit=*/true)) {
      rowOffset = sum->getOperand(1);
      columnOffset = sum->getOperand(0);
    } else {
      return std::nullopt;
    }
  } else if (allowTritonForms && c == 1) {
    // For UNIT_SIZE == 1 (e.g. 2B fp16 gather/scatter), `+ arange(0, 1)` folds.
    rowOffset = add->getOperand(1);
  } else {
    Operation *rowAdd = def(add->getOperand(0));
    if (named(rowAdd, "tt.broadcast") && rowAdd->getNumOperands() == 1)
      rowAdd = def(rowAdd->getOperand(0));
    if (!named(rowAdd, "tt.addptr") || rowAdd->getNumOperands() != 2)
      return std::nullopt;
    rowOffset = rowAdd->getOperand(1);
    columnOffset = add->getOperand(1);
    if (!matchColumnRange(columnOffset, r, c, allowTritonForms))
      return std::nullopt;
  }

  auto rowMatch = matchRowIndexAndPitch(rowOffset, r, c, generalizedF1F2Load,
                                        fullGroupF4, fullGroupStore);
  if (!rowMatch)
    return std::nullopt;
  Value indexLeaf = rowMatch->first;
  const int64_t pitch = rowMatch->second;

  const auto makeGeometry = [&](int64_t h, int64_t k,
                                bool rowDiscrete = false) {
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
      return makeGeometry(rd->first, rd->second, /*rowDiscrete=*/true);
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
  if (!h || !k)
    return std::nullopt;
  return makeGeometry(*h, *k);
}

inline double fittedStageCycles(const Geometry &g, int64_t factor) {
  const double bytes512 = (4.0 * g.rows * g.columns) / 512.0;
  // SYS1000 from matched device-event A/B. A higher F in this scope is a
  // one-live-program predicated tail, so there is no factor multiplier.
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
  if (!plan.legal || plan.diagnostic<bool>("native_indirect_chain_applied"))
    return false;
  if (plan.runtimePhysicalProgramCount > 1)
    return plan.runtimeLogicalProgramsPerSchedulingSlot >= 1 &&
           plan.runtimeFullGroupCount >= 1 && plan.runtimeTailProgramCount == 0;
  return plan.runtimeLogicalProgramsPerSchedulingSlot == 1 &&
         plan.runtimeFullGroupCount == 1 && plan.runtimeTailProgramCount == 0;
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

// This measurement owns the two concurrent logical programs of one full
// physical group. A V1 launch with one live program per slot has its own fit.
inline bool fullF2StoreSchedule(const StageRoutePlan &plan,
                                const SimdSimtCostModelOptions &options) {
  return plan.legal && options.compileOn91095 &&
         options.wholeKernelSuperblockMaterializable &&
         options.logicalProgramCountHint == 2 &&
         options.sourceLogicalProgramCountHint == 2 &&
         plan.runtimePhysicalProgramCount == 1 &&
         plan.runtimeSchedulingSlotCount == 1 &&
         plan.runtimeLogicalProgramsPerSchedulingSlot == 2 &&
         plan.runtimeFullGroupCount == 1 && plan.runtimeTailProgramCount == 0 &&
         plan.runtimeLoopIterationCount == 1 &&
         !plan.diagnostic<bool>("native_indirect_chain_applied");
}

// Full-group F4 calibration covers four concurrent logical programs per
// physical AIV block across B in {1, 2, 4, 8} (P = 4 * B, no tail group).
inline bool fullF4Schedule(const StageRoutePlan &plan,
                           const SimdSimtCostModelOptions &options) {
  const int64_t blocks = plan.runtimePhysicalProgramCount;
  if (blocks != 1 && blocks != 2 && blocks != 4 && blocks != 8)
    return false;
  const int64_t programs = 4 * blocks;
  return plan.legal && options.compileOn91095 &&
         options.wholeKernelSuperblockMaterializable &&
         options.logicalProgramCountHint == programs &&
         options.sourceLogicalProgramCountHint == programs &&
         plan.runtimeSchedulingSlotCount == blocks &&
         plan.runtimeLogicalProgramsPerSchedulingSlot == 4 &&
         plan.runtimeFullGroupCount == 1 && plan.runtimeTailProgramCount == 0 &&
         plan.runtimeLoopIterationCount == 1 &&
         !plan.diagnostic<bool>("native_indirect_chain_applied");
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
    return static_cast<double>(
               std::max<int64_t>(1, run.logicalProgramsPerSchedulingSlot)) *
           unitPrice;
  if (plan.candidate == StageKernelRouteKind::AllSIMT) {
    if (hasV1Schedule && insideV1Loop && hasLinearPredicatedTail &&
        run.tailProgramCount > 0 && plan.routeSuperblockFactor > 1) {
      return static_cast<double>(run.fullGroupCount) * unitPrice +
             (unitPrice / static_cast<double>(plan.routeSuperblockFactor)) *
                 static_cast<double>(run.tailProgramCount);
    }
    return static_cast<double>(std::max<int64_t>(1, run.loopIterationCount)) *
           unitPrice;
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

  std::vector<std::pair<size_t, std::vector<Geometry>>> targets;
  std::vector<std::pair<size_t, std::vector<Geometry>>> f1Targets;
  std::vector<std::pair<size_t, std::vector<Geometry>>> fullStoreTargets;
  std::vector<std::pair<size_t, std::vector<Geometry>>> fullF4Targets;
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
      std::vector<Geometry> matchedLoads;
      bool allMatched = true;
      for (Operation *op : s.operations) {
        auto geometry = match(op, /*fullGroupStore=*/false,
                              /*fullGroupF4=*/false,
                              /*generalizedF1F2Load=*/true);
        if (!geometry) {
          allMatched = false;
          break;
        }
        matchedLoads.push_back(*geometry);
      }
      if (allMatched && !matchedLoads.empty()) {
        if (canQuoteF1Load) {
          f1Targets.emplace_back(i, matchedLoads);
          f1Matched = true;
        }
        if (canQuoteFullStore && singleStraightLine)
          fullStoreTargets.emplace_back(i, std::move(matchedLoads));
      }
    }
    if (warps == 4 && singleStraightLine) {
      if (auto geometry = match(s.operations.front())) {
        std::vector<Geometry> one{*geometry};
        targets.emplace_back(i, one);
        if (canQuoteF1 && geometry->isLoad && !f1Matched)
          f1Targets.emplace_back(i, std::move(one));
      }
    }
    if (canQuoteFullStore || canQuoteF1 || canQuoteMultiCoreF1Store) {
      std::vector<Geometry> matchedStores;
      bool allMatched = true;
      bool allF1Legal = true;
      for (Operation *op : s.operations) {
        auto geometry = match(op, /*fullGroupStore=*/true);
        if (!geometry) {
          allMatched = false;
          break;
        }
        const auto &sh = geometry->fullGroupStoreShape;
        const bool p1StoreOk = canQuoteF1 && singleStraightLine &&
                               sh.rows <= 64 && sh.rows * sh.columns <= 8192;
        const bool mcStoreOk = canQuoteMultiCoreF1Store && sh.rows <= 1024 &&
                               sh.rows * sh.columns * sh.elementBytes <= 65536;
        if (!p1StoreOk && !mcStoreOk)
          allF1Legal = false;
        matchedStores.push_back(*geometry);
      }
      if (allMatched && !matchedStores.empty()) {
        if (canQuoteFullStore && singleStraightLine)
          fullStoreTargets.emplace_back(i, matchedStores);
        if (allF1Legal)
          f1Targets.emplace_back(i, std::move(matchedStores));
      }
    }
    if (canQuoteFullF4 && singleStraightLine) {
      if (auto geometry = match(s.operations.front(), /*fullGroupStore=*/false,
                                /*fullGroupF4=*/true))
        fullF4Targets.emplace_back(i, std::vector<Geometry>{*geometry});
    }
  }
  if (targets.empty() && f1Targets.empty() && fullStoreTargets.empty() &&
      fullF4Targets.empty())
    return false;

  bool changed = false;
  StageCostTable mixedPriced = table;
  bool syncedMixedAny = false;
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
    if (selectedTargets.empty())
      continue;
    if (!fullGroupStore && !fullGroupF4 && !multiCoreFactor &&
        ((factor != 1 && factor != 2) ||
         (factor == 1 ? !canQuoteF1Load
                      : !priceCompatibleSchedule(baseline, factor, options))))
      continue;
    StageCostTable priced = table;
    std::map<size_t, double> quotes;
    std::map<size_t, double> simdQuotes;
    std::map<size_t, double> localMixedUpdates;
    bool syncedMixedLocal = false;
    bool syncedMixedSimd = false;
    for (const auto &[index, geoms] : selectedTargets) {
      if (geoms.empty())
        continue;
      const Geometry &primary = geoms.front();
      // F2 Store calibration on P=1 is defined only for a full two-program
      // group; multi-core F=2 Store is priced via the unified P=56 Store model.
      if (factor == 2 && !fullGroupStore && !multiCoreFactor && !primary.isLoad)
        continue;
      const auto &s = partition.stages[index];
      if (index >= baseline.implementations.size() ||
          index >= baseline.runtimeStages.size())
        continue;
      const auto &impl = baseline.implementations[index];
      const auto &run = baseline.runtimeStages[index];
      const bool multiTileMultiCoreF1 =
          factor == 1 && baseline.runtimePhysicalProgramCount > 1 &&
          run.logicalProgramsPerSchedulingSlot >= 1 &&
          run.fullGroupCount >= 1 && run.tailProgramCount == 0;
      if (impl.mode != StageMode::SIMT || impl.localScope ||
          impl.superblockFactor != factor || impl.aivSubblocks != 1 ||
          (!multiCoreFactor && !multiTileMultiCoreF1 &&
           run.loopIterationCount != 1))
        continue;
      if (fullGroupStore) {
        if (run.logicalProgramsPerSchedulingSlot != 2 ||
            run.schedulingSlotCount != 1 || run.fullGroupCount != 1 ||
            run.tailProgramCount != 0 || run.tailMode != "factorF_only" ||
            s.features.insideAutoBlockifyV1Loop)
          continue;
      } else if (fullGroupF4) {
        if (run.logicalProgramsPerSchedulingSlot != 4 ||
            run.schedulingSlotCount != baseline.runtimePhysicalProgramCount ||
            run.fullGroupCount != 1 || run.tailProgramCount != 0 ||
            run.tailMode != "factorF_only" ||
            s.features.insideAutoBlockifyV1Loop)
          continue;
      } else if (multiCoreFactor) {
        if (run.logicalProgramsPerSchedulingSlot < factor ||
            run.fullGroupCount < 1 || run.tailProgramCount < 0 ||
            run.tailProgramCount >= factor)
          continue;
      } else if (multiTileMultiCoreF1) {
        // Multi-core F=1 supports arbitrary logicalProgramsPerSchedulingSlot.
      } else if (run.logicalProgramsPerSchedulingSlot != 1 ||
                 (factor > 1 && (!s.features.insideAutoBlockifyV1Loop ||
                                 run.tailMode != "factorF_predicated_tail"))) {
        continue;
      }
      auto &costs = priced.stages[index].implementations;
      auto it = llvm::find_if(costs, [&](const auto &cost) {
        const auto &p = cost.implementation;
        return p.mode == StageMode::SIMT && !p.localScope &&
               p.superblockFactor == factor && p.aivSubblocks == 1;
      });
      if (it == costs.end())
        continue;
      const int64_t activeVectorCores =
          std::max<int64_t>(1, baseline.runtimePhysicalProgramCount);
      const double iterScale =
          static_cast<double>(std::max<int64_t>(1, s.iterationCount));
      const bool dev7Store = factor == 1 && !primary.isLoad;
      double singleIterPrice = 0.0;
      bool allOpsPriced = true;
      bool usedF1LoadFormula = false;
      for (const Geometry &geometry : geoms) {
        const auto &shape = geometry.fullGroupStoreShape;
        const F1F2LoadShape f1f2LoadShape{
            shape.rows,          shape.columns,     shape.activeRows,
            shape.activeColumns, geometry.rowPitch, shape.elementBytes,
            activeVectorCores};
        const F1StoreShape f1StoreShape{shape.rows,        shape.columns,
                                        shape.activeRows,  shape.activeColumns,
                                        geometry.rowPitch, shape.elementBytes,
                                        activeVectorCores};
        double opPrice = std::numeric_limits<double>::quiet_NaN();
        if (multiCoreFactor) {
          opPrice = geometry.isLoad
                        ? fittedMultiCoreLoadGroupSystemCycles(f1f2LoadShape,
                                                               warps, factor)
                        : fittedMultiCoreStoreGroupSystemCycles(f1StoreShape,
                                                                warps, factor);
        } else if (factor == 1 && !geometry.isLoad) {
          opPrice = fittedF1StoreSystemCycles(f1StoreShape, warps);
        } else if (factor == 1 && geometry.isLoad) {
          opPrice = fittedF1LoadSystemCycles(f1f2LoadShape, warps);
          if (std::isfinite(opPrice))
            usedF1LoadFormula = true;
          else if (geoms.size() == 1 && s.iterationCount == 1)
            opPrice = fittedStageCycles(geometry, factor);
        } else if (fullGroupStore) {
          if (geometry.isLoad) {
            opPrice = fittedF2LoadSystemCycles(f1f2LoadShape, warps);
          } else if (geometry.rowPitch == 256 || geometry.rowPitch == 1024 ||
                     geometry.rowPitch == 32768) {
            opPrice = fittedF2StoreSystemCycles(shape, warps);
            if (geometry.isRowDiscreteMask && std::isfinite(opPrice))
              opPrice =
                  std::max(1.0, opPrice * kRowDiscreteF2StoreOverlapScale);
          }
        } else if (fullGroupF4) {
          const F4SegmentsShape f4Shape{shape.rows,        shape.columns,
                                        shape.activeRows,  shape.activeColumns,
                                        geometry.rowPitch, shape.elementBytes};
          opPrice = geometry.isLoad ? fittedF4LoadSystemCycles(f4Shape, warps)
                                    : fittedF4StoreSystemCycles(
                                          f4Shape, warps,
                                          baseline.runtimePhysicalProgramCount,
                                          /*disableConf2kMultiBlock=*/true);
          if (geometry.isRowDiscreteMask && std::isfinite(opPrice)) {
            if (geometry.isLoad && warps == 16)
              opPrice =
                  std::max(1.0, opPrice * kRowDiscreteF4W16LoadDivergenceScale);
            else if (!geometry.isLoad)
              opPrice =
                  std::max(1.0, opPrice * kRowDiscreteF4StoreOverlapScale);
          }
        } else {
          opPrice = fittedStageCycles(geometry, factor);
        }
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
        const double perTilePrice = price / static_cast<double>(factor);
        for (int64_t activePrograms = 1; activePrograms < factor;
             ++activePrograms)
          it->predicatedTailBodyCycles.push_back(
              perTilePrice * static_cast<double>(activePrograms));
      }
      if (primary.isLoad) {
        it->resources.load = price;
        it->indirectLoadPricing =
            fullGroupF4
                ? "calibrated_simt_segments_f4_full_load"
                : (fullGroupStore
                       ? "calibrated_simt_segments_f2_full_load"
                       : (usedF1LoadFormula ? "calibrated_simt_segments_f1_load"
                                            : "calibrated_simt_segments"));
      } else {
        it->resources.store = price;
        it->indirectStorePricing =
            dev7Store
                ? "calibrated_simt_segments_f1_dev7_store"
                : (fullGroupStore
                       ? "calibrated_simt_segments_f2_full_store"
                       : (fullGroupF4 ? "calibrated_simt_segments_f4_full_store"
                                      : "calibrated_simt_segments"));
      }
      // Reprice pure-SIMD Rank-2 Segments Load (and full-tile multi-core or
      // row-discrete Store) alongside F1 SIMT when no normal-segments bundle or
      // measured operator incremental curve owns it (and unconditionally at
      // W=32 where paired 1650 MHz single-stage SIMD vs SIMT models are jointly
      // calibrated).
      bool repricedSimdStage = false;
      const bool allSimdEligible = llvm::all_of(geoms, [&](const Geometry &g) {
        const auto &sh = g.fullGroupStoreShape;
        const bool fullLoad = g.isLoad && sh.activeRows == sh.rows &&
                              sh.activeColumns == sh.columns;
        const bool fullMcStore =
            !g.isLoad && !g.isRowDiscreteMask && activeVectorCores > 1 &&
            sh.activeRows == sh.rows && sh.activeColumns == sh.columns;
        const bool rowDisc =
            g.isRowDiscreteMask && sh.activeColumns == sh.columns;
        return fullLoad || fullMcStore || rowDisc;
      });
      const bool anyFullMc = llvm::any_of(geoms, [&](const Geometry &g) {
        const auto &sh = g.fullGroupStoreShape;
        return !g.isRowDiscreteMask && activeVectorCores > 1 &&
               sh.activeRows == sh.rows && sh.activeColumns == sh.columns;
      });
      const bool anyRowDiscrete = llvm::any_of(
          geoms, [](const Geometry &g) { return g.isRowDiscreteMask; });
      if (factor == 1 && canQuoteSimdLoad && allSimdEligible &&
          index < routes.allSimd.implementations.size()) {
        const auto &sImpl = routes.allSimd.implementations[index];
        if (sImpl.mode == StageMode::SIMD && !sImpl.localScope &&
            sImpl.superblockFactor == 1 && sImpl.aivSubblocks == 1) {
          auto simdIt = llvm::find_if(costs, [&](const auto &cost) {
            const auto &p = cost.implementation;
            return p.mode == StageMode::SIMD && !p.localScope &&
                   p.superblockFactor == 1 && p.aivSubblocks == 1;
          });
          if (simdIt != costs.end() &&
              (warps == 32 || anyFullMc || anyRowDiscrete ||
               simdIt->resources.indirectMemoryAnalyticalFallback)) {
            int64_t sharedLoopMaskLoadCount = 1;
            if (s.iterationCount > 1 && anyRowDiscrete) {
              int64_t count = 0;
              for (const auto &[otherIdx, otherGeoms] : selectedTargets) {
                if (partition.stages[otherIdx].iterationCount !=
                        s.iterationCount ||
                    partition.stages[otherIdx].enclosingLoopStages !=
                        s.enclosingLoopStages)
                  continue;
                for (const Geometry &og : otherGeoms) {
                  if (og.isRowDiscreteMask && og.isLoad)
                    ++count;
                }
              }
              sharedLoopMaskLoadCount = std::max<int64_t>(1, count);
            }
            double singleIterSimd = 0.0;
            bool allSimdPriced = true;
            bool anyLoopRowMask = false;
            for (const Geometry &geometry : geoms) {
              const auto &shape = geometry.fullGroupStoreShape;
              const F1F2LoadShape f1f2LoadShape{
                  shape.rows,          shape.columns,     shape.activeRows,
                  shape.activeColumns, geometry.rowPitch, shape.elementBytes,
                  activeVectorCores};
              const F1StoreShape f1StoreShape{
                  shape.rows,          shape.columns,     shape.activeRows,
                  shape.activeColumns, geometry.rowPitch, shape.elementBytes,
                  activeVectorCores};
              const bool loopPipelinedRowMaskLoad =
                  geometry.isRowDiscreteMask && geometry.isLoad &&
                  s.iterationCount > 1 &&
                  shape.columns * shape.elementBytes >= 32;
              anyLoopRowMask |= loopPipelinedRowMaskLoad;
              const bool fullTileMultiCoreStore =
                  !geometry.isLoad && !geometry.isRowDiscreteMask &&
                  activeVectorCores > 1 && shape.activeRows == shape.rows &&
                  shape.activeColumns == shape.columns;
              const double opSimd =
                  loopPipelinedRowMaskLoad
                      ? fittedSimdRank2SegmentsLoopRowMaskedLoadSystemCycles(
                            f1f2LoadShape, sharedLoopMaskLoadCount)
                  : geometry.isRowDiscreteMask
                      ? fittedSimdRank2SegmentsRowDiscreteSystemCycles(
                            f1f2LoadShape, geometry.isLoad)
                      : (fullTileMultiCoreStore
                             ? fittedSimdRank2SegmentsStoreSystemCycles(
                                   f1StoreShape)
                             : fittedSimdRank2SegmentsLoadSystemCycles(
                                   f1f2LoadShape));
              if (!std::isfinite(opSimd) || opSimd <= 0) {
                allSimdPriced = false;
                break;
              }
              singleIterSimd += opSimd;
            }
            if (allSimdPriced && std::isfinite(singleIterSimd) &&
                singleIterSimd > 0) {
              const double simdPrice = iterScale * singleIterSimd;
              simdIt->totalCycles = simdPrice;
              simdIt->resources = StageResourceCycles{};
              if (primary.isLoad) {
                simdIt->resources.load = simdPrice;
                simdIt->indirectLoadPricing =
                    anyLoopRowMask
                        ? "calibrated_simd_rank2_segments_load_loop_row_masked"
                    : anyRowDiscrete
                        ? "calibrated_simd_rank2_segments_load_row_discrete"
                        : "calibrated_simd_rank2_segments_load";
              } else {
                simdIt->resources.store = simdPrice;
                simdIt->indirectStorePricing =
                    anyRowDiscrete
                        ? "calibrated_simd_rank2_segments_store_row_discrete"
                        : "calibrated_simd_rank2_segments_store";
              }
              simdQuotes.emplace(index, simdPrice);
              repricedSimdStage = true;
              if (routes.mixed.legal &&
                  index < routes.mixed.implementations.size() &&
                  routes.mixed.implementations[index].mode == StageMode::SIMD)
                syncedMixedSimd = true;
            }
          }
        }
      }
      // Keep mixed local-scope SIMT pricing symmetric with whole-kernel SIMT
      // so route comparison and mixedFactorPlans reflect calibrated pricing.
      if (routes.mixed.legal && index < routes.mixed.implementations.size()) {
        const auto &mImpl = routes.mixed.implementations[index];
        if (factor == 1) {
          if (repricedSimdStage ||
              (mImpl.mode == StageMode::SIMT && mImpl.localScope &&
               mImpl.superblockFactor == 1)) {
            auto localIt = llvm::find_if(costs, [&](const auto &cost) {
              const auto &p = cost.implementation;
              return p.mode == StageMode::SIMT && p.localScope &&
                     p.superblockFactor == 1 &&
                     p.aivSubblocks == mImpl.aivSubblocks;
            });
            if (localIt != costs.end()) {
              localIt->totalCycles =
                  std::max(1.0, localIt->totalCycles + delta);
              syncedMixedLocal = true;
            }
          }
        }
        if (baseline.runtimePhysicalProgramCount > 1 &&
            (factor == 1 || multiCoreFactor)) {
          localMixedUpdates.emplace(index, price);
        }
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
    bool factorApplied = false;
    auto result = updated->allSimtFactorPlans.find(factor);
    if (!quotes.empty() && result != updated->allSimtFactorPlans.end()) {
      auto &plan = result->second;
      const bool schedulePreserved =
          fullGroupStore
              ? fullF2StoreSchedule(plan, options)
              : (fullGroupF4
                     ? fullF4Schedule(plan, options)
                     : (multiCoreFactor
                            ? multiCoreFactorSchedule(plan, warps, factor)
                            : (factor == 1 ? generalizedF1LoadSchedule(plan)
                                           : priceCompatibleSchedule(
                                                 plan, factor, options))));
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
        factorApplied = true;
        changed = true;
      }
    }
    bool simdApplied = false;
    if (!simdQuotes.empty() && updated->allSimd.legal &&
        quotesPreserved(updated->allSimd, routes.allSimd, partition, simdQuotes,
                        hasV1Schedule, /*hasLinearPredicatedTail=*/false)) {
      updated->allSimd.diagnostic<bool>(
          "calibrated_simd_segments_load_applied") = true;
      updated->allSimd.diagnostic<int64_t>(
          "calibrated_simd_segments_load_owner_count") =
          static_cast<int64_t>(simdQuotes.size());
      routes.allSimd = std::move(updated->allSimd);
      simdApplied = true;
      changed = true;
    }
    if ((factorApplied || simdApplied) &&
        (syncedMixedLocal || syncedMixedSimd) && updated->mixed.legal)
      routes.mixed = std::move(updated->mixed);
    if (simdApplied) {
      for (const auto &[index, simdPrice] : simdQuotes) {
        auto &mCosts = mixedPriced.stages[index].implementations;
        for (auto &cost : mCosts) {
          const auto &p = cost.implementation;
          if (p.mode == StageMode::SIMD && !p.localScope &&
              p.superblockFactor == 1) {
            cost.totalCycles = simdPrice;
            cost.resources = StageResourceCycles{};
            syncedMixedAny = true;
          }
        }
      }
    }
    if (factorApplied && !localMixedUpdates.empty()) {
      for (const auto &[index, mixedPrice] : localMixedUpdates) {
        auto &mCosts = mixedPriced.stages[index].implementations;
        for (auto &cost : mCosts) {
          const auto &p = cost.implementation;
          if (p.mode == StageMode::SIMT && p.localScope &&
              p.superblockFactor == factor) {
            cost.totalCycles = mixedPrice;
            cost.resources = StageResourceCycles{};
            cost.localScopeCompletionInclusive = false;
            syncedMixedAny = true;
          }
        }
      }
    }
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
