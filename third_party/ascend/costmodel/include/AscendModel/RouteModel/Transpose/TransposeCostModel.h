//===- TransposeCostModel.h - Transpose workload pricing -------*- C++ -*-===//
//
// Evaluates structured `TransposeWorkload` entries against a mode profile.
//
//===----------------------------------------------------------------------===//

#ifndef ASCENDMODEL_ROUTEMODEL_TRANSPOSE_TRANSPOSECOSTMODEL_H
#define ASCENDMODEL_ROUTEMODEL_TRANSPOSE_TRANSPOSECOSTMODEL_H

#include "AscendModel/RouteModel/StageCostModels.h"
#include "AscendModel/RouteModel/Transpose/TransposeWorkload.h"

#include "llvm/ADT/StringRef.h"

namespace mlir::ascend {

enum class TransposePricingMode {
  /// Legacy weighted fallback pricing for materialized transposes.
  LegacyMaterializedFallback,
  /// Verified SIMD Cube on-the-fly RHS layout absorption.
  CubeDotRhsAbsorbed,
};

llvm::StringRef stringifyTransposePricingMode(TransposePricingMode mode);

/// Returns true only for concrete device targets with verified SIMD Cube
/// `LOAD_L1_TO_L0B_2DV2` dot-RHS absorption (`Ascend950PR_9579`). Empty
/// targets, profile names, generic aliases, and unverified SKUs return false.
bool isVerifiedSimdCubeDotRhsTarget(llvm::StringRef actualTarget);

/// Pricing breakdown returned for one `TransposeWorkload` entry.
struct TransposeCostResult {
  /// Compute contribution per iteration in model system cycles. Already
  /// included in `StageResourceCycles::compute` (diagnostic attribution only,
  /// not additive).
  double tTransposeSystemCycles = 0.0;
  /// Optional per-instance startup completion from the profile rate table.
  double operationCompletionCycles = 0.0;
  /// Per-invocation work elements projected into issue instruction counts.
  double issueWorkElements = 0.0;
  /// True when this transpose remains materialized and should preserve the
  /// profile's `layout.transpose` `gridStrideKernelStartupCycles`.
  bool triggersGridStrideStartup = false;
  TransposePricingMode pricingMode =
      TransposePricingMode::LegacyMaterializedFallback;
  bool hasPricingRate = false;
};

/// Evaluate one `TransposeWorkload` entry for a candidate execution mode and
/// per-invocation Cube dot-RHS absorption capability (defaulting to false).
TransposeCostResult
evaluateTransposeWorkload(const TransposeWorkload &workload,
                          const StageModeProfile &modeProfile, StageMode mode,
                          bool verifiedSimdCubeDotRhsAbsorption = false);

} // namespace mlir::ascend

#endif // ASCENDMODEL_ROUTEMODEL_TRANSPOSE_TRANSPOSECOSTMODEL_H
