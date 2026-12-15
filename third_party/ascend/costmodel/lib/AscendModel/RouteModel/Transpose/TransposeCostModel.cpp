//===- TransposeCostModel.cpp - Transpose workload pricing -----*- C++ -*-===//
//
// Implements `TransposeWorkload` helpers and legacy fallback transpose pricing.
//
//===----------------------------------------------------------------------===//

#include "AscendModel/RouteModel/Transpose/TransposeCostModel.h"

#include "llvm/Support/ErrorHandling.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mlir::ascend {

bool TransposeWorkload::isValid() const {
  if (elementBits < 0 || logicalElements <= 0 || !std::isfinite(count) ||
      count < 0.0 || legacyInnermostExtent <= 0 ||
      legacyFallbackElementsOverride < 0)
    return false;
  if (hasStaticGeometry) {
    if (inputShape.size() < 2 || order.size() != inputShape.size())
      return false;
    for (int64_t dim : inputShape)
      if (dim <= 0)
        return false;
  }
  return true;
}

bool TransposeWorkload::canMergeWith(const TransposeWorkload &other) const {
  return inputShape == other.inputShape && order == other.order &&
         elementBits == other.elementBits &&
         logicalElements == other.logicalElements &&
         preservesInnermostAxis == other.preservesInnermostAxis &&
         hasStaticGeometry == other.hasStaticGeometry &&
         legacyInnermostExtent == other.legacyInnermostExtent &&
         legacyFallbackElementsOverride ==
             other.legacyFallbackElementsOverride &&
         directSimdCubeDotRhsOnly == other.directSimdCubeDotRhsOnly;
}

int64_t TransposeWorkload::legacyFallbackWorkElements() const {
  if (legacyFallbackElementsOverride > 0)
    return legacyFallbackElementsOverride;
  if (hasStaticGeometry && legacyInnermostExtent > 1 &&
      logicalElements <=
          std::numeric_limits<int64_t>::max() / legacyInnermostExtent)
    return logicalElements * legacyInnermostExtent;
  return logicalElements;
}

llvm::json::Object TransposeWorkload::toJSON() const {
  llvm::json::Array shapeJSON;
  for (int64_t dim : inputShape)
    shapeJSON.push_back(dim);
  llvm::json::Array orderJSON;
  for (int32_t axis : order)
    orderJSON.push_back(static_cast<int64_t>(axis));
  return llvm::json::Object{
      {"input_shape", std::move(shapeJSON)},
      {"order", std::move(orderJSON)},
      {"element_bits", elementBits},
      {"logical_elements", logicalElements},
      {"count_per_iteration", count},
      {"preserves_innermost_axis", preservesInnermostAxis},
      {"has_static_geometry", hasStaticGeometry},
      {"legacy_innermost_extent", legacyInnermostExtent},
      {"legacy_fallback_work_elements", legacyFallbackWorkElements()},
      {"direct_simd_cube_dot_rhs_only", directSimdCubeDotRhsOnly},
  };
}

llvm::StringRef stringifyTransposePricingMode(TransposePricingMode mode) {
  switch (mode) {
  case TransposePricingMode::LegacyMaterializedFallback:
    return "legacy_materialized_fallback";
  case TransposePricingMode::CubeDotRhsAbsorbed:
    return "cube_dot_rhs_absorbed";
  }
  llvm_unreachable("unknown TransposePricingMode");
}

bool isVerifiedSimdCubeDotRhsTarget(llvm::StringRef actualTarget) {
  // Only Ascend950PR_9579 has verified SIMD Cube `LOAD_L1_TO_L0B_2DV2`
  // dot-RHS absorption. Empty targets, profile names, generic A5/dav-c310
  // aliases, and unverified SKUs conservatively fall back.
  return actualTarget == "Ascend950PR_9579";
}

TransposeCostResult
evaluateTransposeWorkload(const TransposeWorkload &workload,
                          const StageModeProfile &modeProfile, StageMode mode,
                          bool verifiedSimdCubeDotRhsAbsorption) {
  TransposeCostResult result;
  if (mode == StageMode::SIMD && verifiedSimdCubeDotRhsAbsorption &&
      workload.directSimdCubeDotRhsOnly) {
    // Verified SIMD Cube absorption folds static 2D [1, 0] FP16/BF16 plain
    // `tt.dot` RHS transposes into `LOAD_L1_TO_L0B_2DV2` + `MMAD` with no
    // standalone exchange. Remove compute, issue, completion, and
    // transpose-only startup while keeping real load/dot/store costs.
    result.pricingMode = TransposePricingMode::CubeDotRhsAbsorbed;
    result.hasPricingRate = true;
    result.triggersGridStrideStartup = false;
    return result;
  }

  result.pricingMode = TransposePricingMode::LegacyMaterializedFallback;
  const int64_t fallbackElements = workload.legacyFallbackWorkElements();
  result.issueWorkElements = static_cast<double>(fallbackElements);
  result.triggersGridStrideStartup = (workload.count > 0.0);

  auto found = modeProfile.operationRates.find("layout.transpose");
  if (found == modeProfile.operationRates.end() ||
      found->second.throughput <= 0.0)
    return result;

  result.hasPricingRate = true;
  const StageOperationRate &rate = found->second;
  const bool simd = (mode == StageMode::SIMD);
  const double workUnits =
      simd ? std::ceil(static_cast<double>(fallbackElements) /
                       static_cast<double>(modeProfile.vectorWidth))
           : static_cast<double>(fallbackElements);
  if (fallbackElements >= rate.minimumStartupElements)
    result.operationCompletionCycles = workload.count * rate.startupCycles;
  result.tTransposeSystemCycles =
      workload.count * std::max(0.0, workUnits - rate.freeWorkUnits) /
      rate.throughput * rate.factor;
  return result;
}

} // namespace mlir::ascend
