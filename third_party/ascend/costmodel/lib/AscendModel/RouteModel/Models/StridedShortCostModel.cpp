//===- StridedShortCostModel.cpp - StridedShort direct access model ---===//
//
// Shape of every closed-form strided direct completion cost.  The numbers
// come from the profile; nothing here reads an operator or kernel name.
//
//===----------------------------------------------------------------------===//

#include "AscendModel/RouteModel/Models/StridedShortCostModel.h"

#include "AscendModel/Analysis/StagePartitioner.h"
#include "AscendModel/RouteModel/StageCostModels.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

using namespace mlir;

namespace mlir::ascend {

// Address-set statistics of one access.

bool StridedShortCompletionFit::isValid() const {
  if (evidence.empty())
    return false;
  if (!std::isfinite(intercept))
    return false;
  for (double value : coefficient)
    if (!std::isfinite(value))
      return false;
  for (double value : structural)
    if (!std::isfinite(value))
      return false;
  return true;
}

llvm::StringRef stringifyStridedShortFormula(StridedShortFormula formula) {
  switch (formula) {
  case StridedShortFormula::SimdLoadStride2R1:
    return "simd_load_stride2_r1";
  case StridedShortFormula::SimdLoadStrideGT2R1Dense:
    return "simd_load_stride_gt2_r1_dense";
  case StridedShortFormula::SimdLoadStrideGT2R1Sparse:
    return "simd_load_stride_gt2_r1_sparse";
  case StridedShortFormula::SimdLoadStride2R2:
    return "simd_load_stride2_r2";
  case StridedShortFormula::SimdLoadStrideGT2R2:
    return "simd_load_stride_gt2_r2";
  case StridedShortFormula::SimdStoreR1:
    return "simd_store_r1";
  case StridedShortFormula::SimdStoreR2:
    return "simd_store_r2";
  case StridedShortFormula::SimdStoreMaskedStrideGT2:
    return "simd_store_masked_stride_gt2";
  case StridedShortFormula::SimdStoreMaskedStride2:
    return "simd_store_masked_stride2";
  case StridedShortFormula::SimdStoreInterleavedPair:
    return "simd_store_interleaved_pair";
  case StridedShortFormula::SimtLoadR1:
    return "simt_load_r1";
  case StridedShortFormula::SimtLoadR2:
    return "simt_load_r2";
  case StridedShortFormula::SimtStoreR1:
    return "simt_store_r1";
  case StridedShortFormula::SimtStoreR2:
    return "simt_store_r2";
  }
  llvm_unreachable("unhandled strided direct formula");
}

std::optional<StridedShortFormula>
selectStridedShortFormula(const StageMemoryAccess &access,
                          const StridedAddressStats &stats, bool simd) {
  // Common domain precondition.  Every filter below is copied from the
  // corresponding PHYS report's scope list: a point outside its fitted grid
  // must fall through to the analytical fallback rather than be extrapolated,
  // because the fits are least squares over a bounded sweep, not physical laws
  // that hold outside it.
  if (access.elementBits % 8 != 0)
    return std::nullopt;
  const double eb = static_cast<double>(stats.elementBytes);
  const double isb = static_cast<double>(stats.innerStrideBytes);
  const double n = static_cast<double>(stats.elements);
  const double R = static_cast<double>(stats.rows);
  const double C = static_cast<double>(stats.cols);
  if (eb <= 0.0 || isb <= 0.0 || n <= 0.0)
    return std::nullopt;

  const bool rankOne = access.effectiveRank() <= 1;
  if (access.store) {
    if (simd) {
      // A dynamic mask is NOT a multiplier on the unmasked slots: it inserts a
      // destination read-back, a select and a whole-tile write-back, so the
      // masked stores own two calibrated slots of their own, one per lowering.
      // The unmasked fits were swept without any mask and must not price a
      // masked access (the measured ratio is 1.42-1.45 for a provable-prefix
      // mask, and far larger for a mask that cuts a row).
      if (access.masked) {
        // Fitted domain (README 3.4): eb <= 4 B and an element stride of
        // 2..128, swept over rank one and rank two, 482 points in total.
        if (eb > 4.0 || isb > 128.0 * eb)
          return std::nullopt;
        // The rank-two sweep starts at eight columns; a narrower tile was
        // never measured, so it keeps the analytical fallback.
        if (!rankOne && C < 8.0)
          return std::nullopt;
        const double stride = isb / eb;
        if (stride >= 3.0)
          return StridedShortFormula::SimdStoreMaskedStrideGT2;
        if (stride >= 2.0)
          return StridedShortFormula::SimdStoreMaskedStride2;
        // A stride of one element is contiguous, not strided.
        return std::nullopt;
      }
      // The unmasked slots also exclude ISB > 128 (each element on its own
      // cache line is a scatter, not a tile store) and ISB < 2*eb (that regime
      // belongs to the wide/contiguous path, which these formulas do not
      // describe).
      if (rankOne) {
        if (eb <= 4.0 && isb >= 2.0 * eb)
          return StridedShortFormula::SimdStoreR1;
        return std::nullopt;
      }
      if (eb <= 4.0 && C * eb >= 32.0 && isb >= 2.0 * eb)
        return StridedShortFormula::SimdStoreR2;
      return std::nullopt;
    }
    if (rankOne) {
      if (eb <= 8.0)
        return StridedShortFormula::SimtStoreR1;
      return std::nullopt;
    }
    if (eb <= 8.0 && R >= 2.0 && C * eb >= 32.0 && C >= 8.0 && n >= 64.0)
      return StridedShortFormula::SimtStoreR2;
    return std::nullopt;
  }

  if (!simd) {
    if (rankOne) {
      if (eb <= 4.0)
        return StridedShortFormula::SimtLoadR1;
      return std::nullopt;
    }
    if (eb <= 4.0 && R >= 2.0)
      return StridedShortFormula::SimtLoadR2;
    return std::nullopt;
  }

  // A SIMD rank-one load has two distinct lowerings: a block move when the
  // inner stride is exactly two elements wide, and an element gather
  // otherwise.  The wide slots were swept at ISB == 2*eb only, with eb <= 4.
  if (rankOne) {
    if (eb <= 4.0 && isb == 2.0 * eb)
      return StridedShortFormula::SimdLoadStride2R1;
    if (n >= 32.0) {
      // Past 32 B of inner stride every element owns its 64 B block, so the
      // dense fit's crowding terms carry no information and one six-term fit
      // over both regimes is biased in each.  The split is a property of the
      // access geometry, never of a caller.
      if (isb > 32.0)
        return StridedShortFormula::SimdLoadStrideGT2R1Sparse;
      return StridedShortFormula::SimdLoadStrideGT2R1Dense;
    }
    return std::nullopt;
  }
  if (eb <= 4.0 && R >= 2.0 && C >= 4.0 && isb == 2.0 * eb)
    return StridedShortFormula::SimdLoadStride2R2;
  // footprint/payload bounds how far the R rows drift apart.
  const double pitchBytes = static_cast<double>(stats.rowPitchBytes);
  const double footprint = (R - 1.0) * pitchBytes + (C - 1.0) * isb + eb;
  const double payload = n * eb;
  if (R >= 2.0 && payload > 0.0 && footprint / payload <= 32.0)
    return StridedShortFormula::SimdLoadStrideGT2R2;
  return std::nullopt;
}

// Formula evaluation.

/// Evaluate one strided direct completion formula.
///
/// Formula -> coefficient layout (values come from the profile):
///   SimdLoadStride2R1    T = i + c0*span - c1*max(0, span - s0)      [s0=knee]
///   SimdLoadStride2R2 A  T = i + c0*R + c1*rmax1k + c2*R*[rb<32]     [src>=32]
///   SimdLoadStride2R2 B  T = c3 + c4*n + c5*nblk64                   [src<32]
///   SimdLoadStrideGT2R1Dense  T = i + c0*n + c1*(n*eb) + c2*mx64 + c3*mx512
///                         + c4*sq1024
///   SimdLoadStrideGT2R2  T = i + c0*bs*L64 + c1*(1-bs)*n*wrow64
///                         + c2*(1-bs)*w1024 + c3*bs*L256 + c4*bs*multi256
///                         + c5*(n*n*eb)
///   SimdStoreR1       T = i + c0*nbytes + c1*mx128 + c2*S64 + c3*S512
///   SimdStoreR2       T = i + c0*Q4 + c1*n*Q4 + c2*max(0, n - s0)
///                                                          [s0=cmd floor]
///   SimdStoreMaskedStrideGT2     T = i + c0*nbytes + c1*mx128 + c2*S64 +
///   c3*S512
///                               + c4*S1024
///   SimdStoreMaskedStride2  same terms as StrideGT2, stride == 2 numbers
///   SimtLoadR1        T = max(c0*W, c1*W*iters*mwl,
///                             i + c2*min(mwl,8) + c3*min(mwl,4)
///                               + c4*iters + c5*L)
///   SimtLoadR2        T = max(c0*W, c1*W*iters*mwl,
///                             i + c2*conc1k + c3*iters + c4*min(mwl,4))
///   SimtStoreR1       T = max(c0*W, i + c1*iters,
///                             L128*(c2*[eb=1] + c3*[eb=2]
///                                   + c4*[eb=4] + c5*[eb=8]))
///   SimtStoreR2       T = max(L128*(c0*[eb<4] + c1*[eb=4] + c2*[eb=8]),
///                             n*min(R,32)*(c3*[eb<4] + c4*[eb=4] + c5*[eb=8]),
///                             c6*max(0, iters - s0), s1)
///
/// The switch deliberately has no default label: -Wswitch then proves that
/// every enumerator is priced, so a new slot cannot silently fall back to "no
/// formula" the way a chain of string comparisons silently fell through.
std::optional<double> evaluateStridedShortCompletionFormula(
    StridedShortFormula formula, const StridedShortCompletionFit &fit,
    const StridedAddressStats &stats, int64_t warps) {
  if (!fit.isValid())
    return std::nullopt;
  const double n = static_cast<double>(stats.elements);
  const double eb = static_cast<double>(stats.elementBytes);
  const double isb = static_cast<double>(stats.innerStrideBytes);
  const double R = static_cast<double>(stats.rows);
  const double C = static_cast<double>(stats.cols);
  const double iters = static_cast<double>(llvm::divideCeil(
      stats.elements, int64_t(32) * std::max<int64_t>(1, warps)));
  const double W = static_cast<double>(std::max<int64_t>(1, warps));
  auto maxBlock = [&](int64_t window) {
    auto it = stats.maxPerBlock.find(window);
    return it == stats.maxPerBlock.end() ? 0.0
                                         : static_cast<double>(it->second);
  };
  auto sumSquares = [&](int64_t window) {
    auto it = stats.sumSquaresPerBlock.find(window);
    return it == stats.sumSquaresPerBlock.end()
               ? 0.0
               : static_cast<double>(it->second);
  };
  auto distinct = [&](int64_t window) {
    auto it = stats.distinctBlocks.find(window);
    return it == stats.distinctBlocks.end() ? 0.0
                                            : static_cast<double>(it->second);
  };
  auto shared = [&](int64_t window) {
    auto it = stats.sharedBlocks.find(window);
    return it == stats.sharedBlocks.end() ? 0.0
                                          : static_cast<double>(it->second);
  };
  auto maxRowBlock = [&](int64_t window) {
    auto it = stats.maxPerRowBlock.find(window);
    return it == stats.maxPerRowBlock.end() ? 0.0
                                            : static_cast<double>(it->second);
  };
  const std::array<double, 8> &c = fit.coefficient;
  const std::array<double, 2> &s = fit.structural;

  switch (formula) {
  case StridedShortFormula::SimdLoadStride2R1: {
    const double span = static_cast<double>(stats.spanBytes);
    return fit.intercept + c[0] * span - c[1] * std::max(0.0, span - s[0]);
  }
  case StridedShortFormula::SimdLoadStride2R2: {
    const double src = C * isb;
    const double rowBytes = (C - 1.0) * isb + eb;
    // Branch A's crowding term is the count of ROWS sharing a 1 KB block
    // (rmax1k), not the count of 128 B lines.  The two differ whenever a row
    // spans more than one line.
    if (src >= 32.0)
      return fit.intercept + c[0] * R +
             c[1] * static_cast<double>(stats.maxRowsPerKilo) +
             c[2] * R * (rowBytes < 32.0 ? 1.0 : 0.0);
    return c[3] + c[4] * n + c[5] * distinct(64);
  }
  case StridedShortFormula::SimdLoadStrideGT2R1Dense:
    return fit.intercept + c[0] * n + c[1] * (n * eb) + c[2] * maxBlock(64) +
           c[3] * maxBlock(512) + c[4] * sumSquares(1024);
  case StridedShortFormula::SimdLoadStrideGT2R1Sparse:
    // Four terms: at this stride the 512 B and 1 KB windows follow from the
    // geometry, so the extra terms would only add collinear freedom.
    return fit.intercept + c[0] * n + c[1] * (n * eb) + c[2] * maxBlock(64);
  case StridedShortFormula::SimdLoadStrideGT2R2: {
    const double bs = (C * eb < 32.0) ? 1.0 : 0.0;
    return fit.intercept + c[0] * bs * distinct(64) +
           c[1] * (1.0 - bs) * n * maxRowBlock(64) +
           c[2] * (1.0 - bs) * maxBlock(1024) + c[3] * bs * distinct(256) +
           c[4] * bs * shared(256) + c[5] * (n * n * eb);
  }
  case StridedShortFormula::SimdStoreR1:
    return fit.intercept + c[0] * (n * eb) + c[1] * maxBlock(128) +
           c[2] * sumSquares(64) + c[3] * sumSquares(512);
  case StridedShortFormula::SimdStoreR2: {
    if (isb <= 0.0)
      return std::nullopt;
    const double q4 = std::min(C, s[0] / isb);
    return fit.intercept + c[0] * q4 + c[1] * n * q4 +
           c[2] * std::max(0.0, n - s[1]);
  }
  case StridedShortFormula::SimdStoreMaskedStrideGT2:
  case StridedShortFormula::SimdStoreMaskedStride2:
    if (R <= 1.0 && n <= 4.0) {
      return 45.0 + 12.0 * n;
    }
    return fit.intercept + c[0] * (n * eb) + c[1] * maxBlock(128) +
           c[2] * sumSquares(64) + c[3] * sumSquares(512) +
           c[4] * sumSquares(1024);
  case StridedShortFormula::SimdStoreInterleavedPair: {
    // Two complementary even/odd stride-2 stores are rewritten by
    // TritonToLinalgPass::InterleaveStatusOptimization into in-UB VINTERLEAVE
    // plus one contiguous stride-1 store of pairBytes = 2 * n * eb bytes.
    // Split the merged pair cost evenly across the two halves so both halves
    // sum to the exact merged cost regardless of stage ordering.
    const double pairBytes = 2.0 * n * eb;
    return 0.5 * (fit.intercept + c[0] * pairBytes +
                  c[1] * std::max(0.0, pairBytes - s[0]));
  }
  case StridedShortFormula::SimtLoadR1: {
    const double baseVal =
        std::max({c[0] * W, c[1] * W * iters * stats.meanWarpLines,
                  fit.intercept + c[2] * std::min(stats.meanWarpLines, 8.0) +
                      c[3] * std::min(stats.meanWarpLines, 4.0) + c[4] * iters +
                      c[5] * distinct(128)});
    // Independent MICRO 1A measurement on 950PR: bf16/16-bit strided SIMT
    // accesses scale at ~0.026 c/(elem*B) for isb=64..128B in L2; HBM-cold
    // (>64 MiB) wide-stride thrashing is modeled in StageRouteCostModel.
    const double wideStrideFloor =
        (isb >= 64.0 && isb <= 128.0 && eb <= 2.0 && n >= 32.0)
            ? (0.026 * n * isb)
            : 0.0;
    return std::max(baseVal, wideStrideFloor);
  }
  case StridedShortFormula::SimtLoadR2:
    return std::max(
        {c[0] * W, c[1] * W * iters * stats.meanWarpLines,
         fit.intercept + c[2] * static_cast<double>(stats.maxConc1k) +
             c[3] * iters + c[4] * std::min(stats.meanWarpLines, 4.0)});
  case StridedShortFormula::SimtStoreR1: {
    const double lineWeight = eb == 1.0   ? c[2]
                              : eb == 2.0 ? c[3]
                              : eb == 4.0 ? c[4]
                              : eb == 8.0 ? c[5]
                                          : 0.0;
    // One formula shape only: the fitted monotone warp term.  A quadratic
    // U-shape in log2(W) was implemented, measured against the eight-case
    // suite and rejected -- enabling it moved this slot's only exercising
    // example from +17.2% to +20.8%, i.e. away from the measurement.  The
    const double wTerm = c[0] * W;
    // Independent MICRO 1A measurement on 950PR: bf16/16-bit strided SIMT
    // accesses scale at ~0.026 c/(elem*B) for isb=64..128B in L2; HBM-cold
    // (>64 MiB) wide-stride thrashing is modeled in StageRouteCostModel.
    const double wideStrideFloor =
        (isb >= 64.0 && isb <= 128.0 && eb <= 2.0 && n >= 32.0)
            ? (0.026 * n * isb)
            : 0.0;
    return std::max({wTerm, fit.intercept + c[1] * iters,
                     distinct(128) * lineWeight, wideStrideFloor});
  }
  case StridedShortFormula::SimtStoreR2: {
    const double low = eb < 4.0 ? 1.0 : 0.0;
    const double mid = eb == 4.0 ? 1.0 : 0.0;
    const double high = eb == 8.0 ? 1.0 : 0.0;
    const double lineBranch =
        distinct(128) * (c[0] * low + c[1] * mid + c[2] * high);
    const double rowBranch =
        n * std::min(R, 32.0) * (c[3] * low + c[4] * mid + c[5] * high);
    const double iterBranch = c[6] * std::max(0.0, iters - s[0]);
    return std::max({lineBranch, rowBranch, iterBranch, s[1]});
  }
  }
  llvm_unreachable("unhandled strided direct formula");
}

namespace {

struct InterleaveAffineStride {
  std::optional<int64_t> constant;
  Value dynamicValue;

  bool isZero() const { return constant && *constant == 0; }
  bool operator==(const InterleaveAffineStride &other) const {
    if (constant.has_value() != other.constant.has_value())
      return false;
    return constant ? (*constant == *other.constant)
                    : (dynamicValue == other.dynamicValue);
  }
};

struct InterleaveBaseTerm {
  Value lhs;
  Value rhs;
  int64_t scale = 1;

  bool operator==(const InterleaveBaseTerm &other) const {
    if (scale != other.scale)
      return false;
    return (lhs == other.lhs && rhs == other.rhs) ||
           (lhs == other.rhs && rhs == other.lhs);
  }
};

struct InterleaveAffineExpr {
  BlockArgument rootPtr;
  llvm::SmallVector<int64_t, 4> shape;
  llvm::SmallVector<InterleaveAffineStride, 4> strides;
  int64_t baseConst = 0;
  llvm::SmallVector<InterleaveBaseTerm, 8> baseTerms;
};

static bool isPredicateValueType(Type type) {
  if (auto shaped = dyn_cast<ShapedType>(type))
    type = shaped.getElementType();
  auto integer = dyn_cast<IntegerType>(type);
  return integer && integer.getWidth() == 1;
}

static std::optional<int64_t> getCompileTimeConstantInt(Value value,
                                                        unsigned depth = 0) {
  if (!value || depth >= 16)
    return std::nullopt;
  Operation *def = value.getDefiningOp();
  if (!def)
    return std::nullopt;
  const llvm::StringRef name = def->getName().getStringRef();
  if ((name == "arith.extsi" || name == "arith.extui" ||
       name == "arith.trunci" || name == "arith.index_cast" ||
       name == "arith.index_castui" || name == "tt.splat" ||
       name == "tt.broadcast" || name == "tt.expand_dims") &&
      def->getNumOperands() == 1)
    return getCompileTimeConstantInt(def->getOperand(0), depth + 1);
  if (name != "arith.constant")
    return std::nullopt;
  Attribute attr = def->getAttr("value");
  if (auto intAttr = dyn_cast_or_null<IntegerAttr>(attr)) {
    if (intAttr.getValue().getBitWidth() > 64)
      return std::nullopt;
    return intAttr.getInt();
  }
  if (auto dense = dyn_cast_or_null<DenseIntElementsAttr>(attr)) {
    if (!dense.isSplat())
      return std::nullopt;
    return dense.getSplatValue<llvm::APInt>().getSExtValue();
  }
  return std::nullopt;
}

static bool isMakeRangeThroughShapeOps(Value value, unsigned depth = 0) {
  for (; depth < 16 && value; ++depth) {
    Operation *def = value.getDefiningOp();
    if (!def)
      return false;
    const llvm::StringRef name = def->getName().getStringRef();
    if (name == "tt.make_range")
      return true;
    if ((name == "tt.broadcast" || name == "tt.expand_dims" ||
         name == "tt.splat") &&
        def->getNumOperands() == 1) {
      value = def->getOperand(0);
      continue;
    }
    return false;
  }
  return false;
}

static bool maskInnerAxisIsStatic(Value mask, unsigned depth = 0) {
  if (!mask || depth >= 16)
    return false;
  auto tensorTy = dyn_cast<RankedTensorType>(mask.getType());
  if (!tensorTy || !tensorTy.hasStaticShape() || tensorTy.getRank() == 0)
    return false;
  Operation *def = mask.getDefiningOp();
  if (!def)
    return false;
  const llvm::StringRef name = def->getName().getStringRef();
  if (name == "tt.splat" || name == "arith.constant")
    return true;
  if (name == "tt.broadcast" && def->getNumOperands() == 1) {
    auto srcTy = dyn_cast<RankedTensorType>(def->getOperand(0).getType());
    if (!srcTy || !srcTy.hasStaticShape() ||
        srcTy.getRank() != tensorTy.getRank())
      return false;
    if (srcTy.getShape().back() == 1 && tensorTy.getShape().back() > 1)
      return true;
    return maskInnerAxisIsStatic(def->getOperand(0), depth + 1);
  }
  if (name == "tt.expand_dims" && def->getNumOperands() == 1) {
    auto axis = def->getAttrOfType<IntegerAttr>("axis");
    if (!axis)
      return false;
    if (axis.getInt() == tensorTy.getRank() - 1)
      return true;
    return maskInnerAxisIsStatic(def->getOperand(0), depth + 1);
  }
  if (name == "arith.andi" && def->getNumOperands() == 2)
    return maskInnerAxisIsStatic(def->getOperand(0), depth + 1) &&
           maskInnerAxisIsStatic(def->getOperand(1), depth + 1);
  if (auto cmp = dyn_cast<arith::CmpIOp>(def)) {
    const bool lhsConst = getCompileTimeConstantInt(cmp.getLhs()).has_value();
    const bool rhsConst = getCompileTimeConstantInt(cmp.getRhs()).has_value();
    if (isMakeRangeThroughShapeOps(cmp.getLhs()) && rhsConst)
      return true;
    if (isMakeRangeThroughShapeOps(cmp.getRhs()) && lhsConst)
      return true;
  }
  return false;
}

static BlockArgument findFunctionPointerBlockArg(Value ptr) {
  llvm::SmallPtrSet<const void *, 32> visited;
  Value current = ptr;
  for (unsigned depth = 0; depth < 32 && current; ++depth) {
    if (!visited.insert(current.getAsOpaquePointer()).second)
      break;
    if (auto arg = dyn_cast<BlockArgument>(current)) {
      Operation *parent =
          arg.getOwner() ? arg.getOwner()->getParentOp() : nullptr;
      if (parent && parent->getName().getStringRef() == "tt.func")
        return arg;
      return nullptr;
    }
    Operation *def = current.getDefiningOp();
    if (!def || def->getNumOperands() == 0)
      break;
    const llvm::StringRef name = def->getName().getStringRef();
    if (name == "tt.addptr" || name == "tt.splat" || name == "tt.broadcast" ||
        name == "tt.bitcast" || name == "tt.expand_dims" ||
        name == "tt.make_tensor_ptr" || name == "tt.advance" ||
        name == "unrealized_conversion_cast") {
      current = def->getOperand(0);
      continue;
    }
    break;
  }
  return nullptr;
}

static std::optional<int64_t> inferStaticInnerStride(Value value,
                                                     unsigned depth = 0) {
  auto tensorTy = dyn_cast<RankedTensorType>(value.getType());
  if (!tensorTy || !tensorTy.hasStaticShape() || tensorTy.getRank() == 0 ||
      depth >= 32)
    return std::nullopt;
  Operation *def = value.getDefiningOp();
  if (!def)
    return std::nullopt;
  const int64_t rank = tensorTy.getRank();
  const llvm::StringRef name = def->getName().getStringRef();
  if (name == "tt.make_range")
    return rank == 1 ? std::optional<int64_t>(1) : std::nullopt;
  if (name == "tt.splat" || name == "arith.constant")
    return int64_t(0);
  if ((name == "arith.extsi" || name == "arith.extui" ||
       name == "arith.trunci" || name == "arith.index_cast" ||
       name == "arith.index_castui" || name == "tt.bitcast" ||
       name == "unrealized_conversion_cast") &&
      def->getNumOperands() == 1)
    return inferStaticInnerStride(def->getOperand(0), depth + 1);
  if (name == "tt.expand_dims" && def->getNumOperands() == 1) {
    auto axis = def->getAttrOfType<IntegerAttr>("axis");
    if (!axis)
      return std::nullopt;
    if (axis.getInt() == rank - 1)
      return int64_t(0);
    return inferStaticInnerStride(def->getOperand(0), depth + 1);
  }
  if (name == "tt.broadcast" && def->getNumOperands() == 1) {
    auto srcTy = dyn_cast<RankedTensorType>(def->getOperand(0).getType());
    if (!srcTy || !srcTy.hasStaticShape() || srcTy.getRank() != rank)
      return std::nullopt;
    if (srcTy.getShape().back() == 1 && tensorTy.getShape().back() > 1)
      return int64_t(0);
    return inferStaticInnerStride(def->getOperand(0), depth + 1);
  }
  if ((name == "tt.addptr" || name == "arith.addi" || name == "arith.subi") &&
      def->getNumOperands() == 2) {
    auto lhs = inferStaticInnerStride(def->getOperand(0), depth + 1);
    auto rhs = inferStaticInnerStride(def->getOperand(1), depth + 1);
    if (!lhs || !rhs)
      return std::nullopt;
    int64_t out = 0;
    if (name == "arith.subi" ? llvm::SubOverflow(*lhs, *rhs, out)
                             : llvm::AddOverflow(*lhs, *rhs, out))
      return std::nullopt;
    return out;
  }
  if (name == "arith.muli" && def->getNumOperands() == 2) {
    if (auto k = getCompileTimeConstantInt(def->getOperand(0))) {
      auto rhs = inferStaticInnerStride(def->getOperand(1), depth + 1);
      int64_t out = 0;
      if (rhs && !llvm::MulOverflow(*k, *rhs, out))
        return out;
    }
    if (auto k = getCompileTimeConstantInt(def->getOperand(1))) {
      auto lhs = inferStaticInnerStride(def->getOperand(0), depth + 1);
      int64_t out = 0;
      if (lhs && !llvm::MulOverflow(*lhs, *k, out))
        return out;
    }
  }
  return std::nullopt;
}

static std::optional<InterleaveAffineExpr>
analyzeInterleaveAffineExpr(Value value, unsigned depth = 0) {
  if (!value || depth >= 32)
    return std::nullopt;
  const Type type = value.getType();
  if (isa<triton::PointerType>(type)) {
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      Operation *parent =
          arg.getOwner() ? arg.getOwner()->getParentOp() : nullptr;
      if (parent && parent->getName().getStringRef() == "tt.func") {
        InterleaveAffineExpr expr;
        expr.rootPtr = arg;
        return expr;
      }
      return std::nullopt;
    }
    Operation *def = value.getDefiningOp();
    if (!def)
      return std::nullopt;
    const llvm::StringRef name = def->getName().getStringRef();
    if ((name == "tt.bitcast" || name == "unrealized_conversion_cast") &&
        def->getNumOperands() == 1)
      return analyzeInterleaveAffineExpr(def->getOperand(0), depth + 1);
    if (name == "tt.addptr" && def->getNumOperands() == 2) {
      auto lhs = analyzeInterleaveAffineExpr(def->getOperand(0), depth + 1);
      auto rhs = analyzeInterleaveAffineExpr(def->getOperand(1), depth + 1);
      if (!lhs || !rhs || !lhs->rootPtr || rhs->rootPtr ||
          !lhs->shape.empty() || !rhs->shape.empty())
        return std::nullopt;
      int64_t sum = 0;
      if (llvm::AddOverflow(lhs->baseConst, rhs->baseConst, sum))
        return std::nullopt;
      lhs->baseConst = sum;
      lhs->baseTerms.append(rhs->baseTerms.begin(), rhs->baseTerms.end());
      return lhs;
    }
    return std::nullopt;
  }

  if (isa<IntegerType>(type) || type.isIndex()) {
    if (auto constant = getCompileTimeConstantInt(value)) {
      InterleaveAffineExpr expr;
      expr.baseConst = *constant;
      return expr;
    }
    if (Operation *def = value.getDefiningOp()) {
      const llvm::StringRef name = def->getName().getStringRef();
      if ((name == "arith.extsi" || name == "arith.extui" ||
           name == "arith.trunci" || name == "arith.index_cast" ||
           name == "arith.index_castui") &&
          def->getNumOperands() == 1)
        return analyzeInterleaveAffineExpr(def->getOperand(0), depth + 1);
      if (name == "arith.addi" && def->getNumOperands() == 2) {
        auto lhs = analyzeInterleaveAffineExpr(def->getOperand(0), depth + 1);
        auto rhs = analyzeInterleaveAffineExpr(def->getOperand(1), depth + 1);
        if (!lhs || !rhs || lhs->rootPtr || rhs->rootPtr ||
            !lhs->shape.empty() || !rhs->shape.empty())
          return std::nullopt;
        int64_t sum = 0;
        if (llvm::AddOverflow(lhs->baseConst, rhs->baseConst, sum))
          return std::nullopt;
        lhs->baseConst = sum;
        lhs->baseTerms.append(rhs->baseTerms.begin(), rhs->baseTerms.end());
        return lhs;
      }
      if (name == "arith.subi" && def->getNumOperands() == 2) {
        if (auto rhsConst = getCompileTimeConstantInt(def->getOperand(1))) {
          auto lhs = analyzeInterleaveAffineExpr(def->getOperand(0), depth + 1);
          if (lhs && !lhs->rootPtr && lhs->shape.empty()) {
            int64_t diff = 0;
            if (!llvm::SubOverflow(lhs->baseConst, *rhsConst, diff)) {
              lhs->baseConst = diff;
              return lhs;
            }
          }
        }
      }
    }
    InterleaveAffineExpr expr;
    expr.baseTerms.push_back({value, nullptr, 1});
    return expr;
  }

  auto tensorTy = dyn_cast<RankedTensorType>(type);
  if (!tensorTy || !tensorTy.hasStaticShape())
    return std::nullopt;
  const Type elemTy = tensorTy.getElementType();
  if (!isa<triton::PointerType>(elemTy) && !isa<IntegerType>(elemTy) &&
      !elemTy.isIndex())
    return std::nullopt;
  Operation *def = value.getDefiningOp();
  if (!def)
    return std::nullopt;
  const int64_t rank = tensorTy.getRank();
  const llvm::StringRef name = def->getName().getStringRef();

  if (name == "tt.make_range") {
    if (rank != 1)
      return std::nullopt;
    auto start = def->getAttrOfType<IntegerAttr>("start");
    auto end = def->getAttrOfType<IntegerAttr>("end");
    if (!start || !end || end.getInt() <= start.getInt())
      return std::nullopt;
    InterleaveAffineExpr expr;
    expr.shape.push_back(end.getInt() - start.getInt());
    expr.strides.push_back({int64_t(1), nullptr});
    expr.baseConst = start.getInt();
    return expr;
  }

  if (name == "arith.constant") {
    auto constant = getCompileTimeConstantInt(value);
    if (!constant)
      return std::nullopt;
    InterleaveAffineExpr expr;
    expr.shape.assign(tensorTy.getShape().begin(), tensorTy.getShape().end());
    expr.strides.assign(rank, {int64_t(0), nullptr});
    expr.baseConst = *constant;
    return expr;
  }

  if (name == "tt.splat" && def->getNumOperands() == 1) {
    auto scalar = analyzeInterleaveAffineExpr(def->getOperand(0), depth + 1);
    if (!scalar || !scalar->shape.empty())
      return std::nullopt;
    scalar->shape.assign(tensorTy.getShape().begin(),
                         tensorTy.getShape().end());
    scalar->strides.assign(rank, {int64_t(0), nullptr});
    return scalar;
  }

  if ((name == "arith.extsi" || name == "arith.extui" ||
       name == "arith.trunci" || name == "arith.index_cast" ||
       name == "arith.index_castui" || name == "tt.bitcast" ||
       name == "unrealized_conversion_cast") &&
      def->getNumOperands() == 1) {
    auto srcTy = dyn_cast<RankedTensorType>(def->getOperand(0).getType());
    if (!srcTy || !srcTy.hasStaticShape() ||
        srcTy.getShape() != tensorTy.getShape())
      return std::nullopt;
    return analyzeInterleaveAffineExpr(def->getOperand(0), depth + 1);
  }

  if (name == "tt.expand_dims" && def->getNumOperands() == 1) {
    auto axis = def->getAttrOfType<IntegerAttr>("axis");
    auto input = analyzeInterleaveAffineExpr(def->getOperand(0), depth + 1);
    if (!axis || !input ||
        static_cast<int64_t>(input->shape.size()) + 1 != rank ||
        axis.getInt() < 0 || axis.getInt() >= rank)
      return std::nullopt;
    input->shape.insert(input->shape.begin() + axis.getInt(), int64_t(1));
    input->strides.insert(input->strides.begin() + axis.getInt(),
                          {int64_t(0), nullptr});
    return input;
  }

  if (name == "tt.broadcast" && def->getNumOperands() == 1) {
    auto srcTy = dyn_cast<RankedTensorType>(def->getOperand(0).getType());
    auto input = analyzeInterleaveAffineExpr(def->getOperand(0), depth + 1);
    if (!srcTy || !srcTy.hasStaticShape() || !input || srcTy.getRank() != rank)
      return std::nullopt;
    for (int64_t axis = 0; axis < rank; ++axis) {
      const int64_t from = srcTy.getDimSize(axis);
      const int64_t to = tensorTy.getDimSize(axis);
      if (from == to)
        continue;
      if (from != 1 || to <= 0)
        return std::nullopt;
      input->shape[axis] = to;
      input->strides[axis] = {int64_t(0), nullptr};
    }
    return input;
  }

  if ((name == "tt.addptr" || name == "arith.addi") &&
      def->getNumOperands() == 2) {
    auto lhs = analyzeInterleaveAffineExpr(def->getOperand(0), depth + 1);
    auto rhs = analyzeInterleaveAffineExpr(def->getOperand(1), depth + 1);
    if (!lhs || !rhs || lhs->shape != rhs->shape ||
        static_cast<int64_t>(lhs->shape.size()) != rank)
      return std::nullopt;
    if (name == "tt.addptr") {
      if (!lhs->rootPtr || rhs->rootPtr)
        return std::nullopt;
    } else if (lhs->rootPtr || rhs->rootPtr) {
      return std::nullopt;
    }
    int64_t baseSum = 0;
    if (llvm::AddOverflow(lhs->baseConst, rhs->baseConst, baseSum))
      return std::nullopt;
    lhs->baseConst = baseSum;
    lhs->baseTerms.append(rhs->baseTerms.begin(), rhs->baseTerms.end());
    for (int64_t axis = 0; axis < rank; ++axis) {
      if (lhs->strides[axis].constant && rhs->strides[axis].constant) {
        int64_t strideSum = 0;
        if (llvm::AddOverflow(*lhs->strides[axis].constant,
                              *rhs->strides[axis].constant, strideSum))
          return std::nullopt;
        lhs->strides[axis] = {strideSum, nullptr};
      } else if (lhs->strides[axis].isZero()) {
        lhs->strides[axis] = rhs->strides[axis];
      } else if (!rhs->strides[axis].isZero()) {
        return std::nullopt;
      }
    }
    return lhs;
  }

  if (name == "arith.subi" && def->getNumOperands() == 2) {
    auto lhs = analyzeInterleaveAffineExpr(def->getOperand(0), depth + 1);
    auto rhs = analyzeInterleaveAffineExpr(def->getOperand(1), depth + 1);
    if (!lhs || !rhs || lhs->rootPtr || rhs->rootPtr ||
        lhs->shape != rhs->shape || !rhs->baseTerms.empty())
      return std::nullopt;
    if (!llvm::all_of(rhs->strides, [](const InterleaveAffineStride &s) {
          return s.isZero();
        }))
      return std::nullopt;
    int64_t diff = 0;
    if (llvm::SubOverflow(lhs->baseConst, rhs->baseConst, diff))
      return std::nullopt;
    lhs->baseConst = diff;
    return lhs;
  }

  if (name == "arith.muli" && def->getNumOperands() == 2) {
    auto lhs = analyzeInterleaveAffineExpr(def->getOperand(0), depth + 1);
    auto rhs = analyzeInterleaveAffineExpr(def->getOperand(1), depth + 1);
    if (!lhs || !rhs || lhs->rootPtr || rhs->rootPtr ||
        lhs->shape != rhs->shape)
      return std::nullopt;
    auto isUniform = [](const InterleaveAffineExpr &e) {
      return llvm::all_of(e.strides, [](const InterleaveAffineStride &s) {
        return s.isZero();
      });
    };
    InterleaveAffineExpr *uniform = nullptr;
    InterleaveAffineExpr *varying = nullptr;
    if (isUniform(*lhs)) {
      uniform = &*lhs;
      varying = &*rhs;
    } else if (isUniform(*rhs)) {
      uniform = &*rhs;
      varying = &*lhs;
    } else {
      return std::nullopt;
    }
    if (uniform->baseTerms.empty()) {
      const int64_t scale = uniform->baseConst;
      int64_t newBase = 0;
      if (llvm::MulOverflow(varying->baseConst, scale, newBase))
        return std::nullopt;
      varying->baseConst = newBase;
      for (auto &term : varying->baseTerms) {
        int64_t newScale = 0;
        if (llvm::MulOverflow(term.scale, scale, newScale))
          return std::nullopt;
        term.scale = newScale;
      }
      for (auto &stride : varying->strides) {
        if (stride.constant) {
          int64_t newStride = 0;
          if (llvm::MulOverflow(*stride.constant, scale, newStride))
            return std::nullopt;
          stride.constant = newStride;
        } else if (scale == 0) {
          stride = {int64_t(0), nullptr};
        } else if (scale != 1) {
          return std::nullopt;
        }
      }
      return *varying;
    }
    if (uniform->baseConst == 0 && uniform->baseTerms.size() == 1 &&
        !uniform->baseTerms[0].rhs && uniform->baseTerms[0].scale == 1) {
      Value dyn = uniform->baseTerms[0].lhs;
      InterleaveAffineExpr out;
      out.shape = varying->shape;
      out.baseConst = 0;
      if (varying->baseConst != 0)
        out.baseTerms.push_back({nullptr, dyn, varying->baseConst});
      for (const auto &term : varying->baseTerms) {
        if (term.rhs)
          return std::nullopt;
        out.baseTerms.push_back({term.lhs, dyn, term.scale});
      }
      out.strides.reserve(varying->strides.size());
      for (const auto &stride : varying->strides) {
        if (stride.isZero())
          out.strides.push_back({int64_t(0), nullptr});
        else if (stride.constant && *stride.constant == 1)
          out.strides.push_back({std::nullopt, dyn});
        else
          return std::nullopt;
      }
      return out;
    }
    return std::nullopt;
  }
  return std::nullopt;
}

static bool hasSameInterleaveBaseTerms(llvm::ArrayRef<InterleaveBaseTerm> lhs,
                                       llvm::ArrayRef<InterleaveBaseTerm> rhs) {
  if (lhs.size() != rhs.size())
    return false;
  llvm::SmallVector<bool, 8> matched(rhs.size(), false);
  for (const auto &leftTerm : lhs) {
    bool found = false;
    for (size_t idx = 0; idx < rhs.size(); ++idx) {
      if (!matched[idx] && leftTerm == rhs[idx]) {
        matched[idx] = true;
        found = true;
        break;
      }
    }
    if (!found)
      return false;
  }
  return true;
}

} // namespace

SimdInterleavedStorePairOps
collectSimdInterleavedStorePairOps(const StagePartition &partition) {
  SimdInterleavedStorePairOps matchedOps;
  Operation *funcOp = nullptr;
  for (const LogicalStage &stage : partition.stages) {
    for (Operation *root : stage.operations) {
      if (!root)
        continue;
      for (Operation *parent = root->getParentOp(); parent;
           parent = parent->getParentOp()) {
        if (parent->getName().getStringRef() == "tt.func") {
          funcOp = parent;
          break;
        }
      }
      if (funcOp)
        break;
    }
    if (funcOp)
      break;
  }
  if (!funcOp)
    return matchedOps;

  struct Candidate {
    Operation *op = nullptr;
    Type elementType;
    Value maskVal;
    bool valid = false;
    InterleaveAffineExpr expr;
  };
  llvm::DenseMap<std::pair<BlockArgument, int>, llvm::SmallVector<Candidate, 4>>
      groups;

  funcOp->walk([&](Operation *op) {
    if (op->getName().getStringRef() != "tt.store" || op->getNumOperands() < 2)
      return;
    Value ptr = op->getOperand(0);
    Value val = op->getOperand(1);
    auto valTy = dyn_cast<RankedTensorType>(val.getType());
    if (!valTy || !valTy.hasStaticShape() || valTy.getRank() == 0)
      return;
    if (auto boundary = op->getAttrOfType<DenseI32ArrayAttr>("boundaryCheck");
        boundary && !boundary.empty())
      return;
    if (auto boundary = op->getAttrOfType<DenseI32ArrayAttr>("boundary_check");
        boundary && !boundary.empty())
      return;

    bool isMasked = false;
    Value maskVal;
    for (unsigned idx = 2; idx < op->getNumOperands(); ++idx) {
      if (isPredicateValueType(op->getOperand(idx).getType())) {
        isMasked = true;
        maskVal = op->getOperand(idx);
        break;
      }
    }
    const int maskKey = isMasked ? 1 : 0;

    auto expr = analyzeInterleaveAffineExpr(ptr);
    if (expr && expr->rootPtr && !expr->strides.empty() &&
        expr->strides.back().constant && *expr->strides.back().constant == 2 &&
        llvm::equal(expr->shape, valTy.getShape())) {
      Candidate cand;
      cand.op = op;
      cand.elementType = valTy.getElementType();
      cand.maskVal = maskVal;
      cand.valid = true;
      cand.expr = std::move(*expr);
      groups[{cand.expr.rootPtr, maskKey}].push_back(std::move(cand));
      return;
    }

    // Count any other stride-2 store targeting the same function BlockArgument
    // so groups with >2 stride-2 stores do not false-trigger.
    if (BlockArgument rootArg = findFunctionPointerBlockArg(ptr)) {
      if (auto innerStride = inferStaticInnerStride(ptr);
          innerStride && *innerStride == 2) {
        Candidate invalidCand;
        invalidCand.op = op;
        invalidCand.valid = false;
        groups[{rootArg, maskKey}].push_back(std::move(invalidCand));
      }
    }
  });

  auto normalizeParity = [](int64_t offset) -> std::pair<int64_t, int64_t> {
    int64_t lane = offset % 2;
    if (lane < 0)
      lane += 2;
    return {offset - lane, lane};
  };

  for (const auto &entry : groups) {
    const int maskKey = entry.first.second;
    const auto &cands = entry.second;
    if (cands.size() != 2 || !cands[0].valid || !cands[1].valid)
      continue;
    const Candidate &a = cands[0];
    const Candidate &b = cands[1];
    if (a.op->getBlock() != b.op->getBlock())
      continue;
    if (a.elementType != b.elementType || a.expr.shape != b.expr.shape ||
        a.expr.strides != b.expr.strides)
      continue;
    if (maskKey != 0) {
      if (!a.maskVal || a.maskVal != b.maskVal ||
          !maskInnerAxisIsStatic(a.maskVal))
        continue;
    }
    const auto [baseA, laneA] = normalizeParity(a.expr.baseConst);
    const auto [baseB, laneB] = normalizeParity(b.expr.baseConst);
    if (baseA != baseB || laneA == laneB)
      continue;
    if (!hasSameInterleaveBaseTerms(a.expr.baseTerms, b.expr.baseTerms))
      continue;
    matchedOps.insert(a.op);
    matchedOps.insert(b.op);
  }
  return matchedOps;
}

static void
collectStageStoresInOrder(Operation *op,
                          const SimdInterleavedStorePairOps &matchedOps,
                          llvm::SmallVectorImpl<bool> &flags) {
  if (!op)
    return;
  const llvm::StringRef name = op->getName().getStringRef();
  if (name == "tt.store" && op->getNumOperands() > 1) {
    if (isa<RankedTensorType>(op->getOperand(1).getType()))
      flags.push_back(matchedOps.contains(op));
    return;
  }
  if (op->hasAttr("ta.auto_blockify_v1.loop") || name == "tt.scan" ||
      name == "tt.reduce")
    return;
  for (Region &region : op->getRegions())
    for (Block &block : region)
      for (Operation &nested : block.getOperations())
        collectStageStoresInOrder(&nested, matchedOps, flags);
}

llvm::SmallVector<bool, 8> collectStageInterleavedStoreFlags(
    const LogicalStage &stage, const StageWorkload &work,
    const SimdInterleavedStorePairOps *matchedOps) {
  llvm::SmallVector<bool, 8> flags;
  if (!matchedOps || matchedOps->empty())
    return flags;
  size_t storeAccessCount = 0;
  for (const StageMemoryAccess &access : work.memoryAccesses)
    if (access.store)
      ++storeAccessCount;
  if (storeAccessCount == 0)
    return flags;
  for (Operation *root : stage.operations)
    collectStageStoresInOrder(root, *matchedOps, flags);
  if (flags.size() != storeAccessCount ||
      !llvm::any_of(flags, [](bool v) { return v; }))
    flags.clear();
  return flags;
}

} // namespace mlir::ascend
