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

#include <memory>
#include <string>
#include <vector>

namespace mlir::ascend {

struct TransposeProfile {
  bool hosts = false;
  // One descriptor, measured independently from shared completion groups.
  struct SingleRead {
    int64_t maxSlice = 0;
    double base = 0, element = 0, crossSetup = 0, crossRow = 0;
    double firstFloor = 0, firstElement = 0;
    double largeRow = 0, largeWord = 0, largeHalf = 0, largePhase = 0;
    std::vector<std::string> domains;
  } single;
  // Shared descriptor stream, priced per AIV, including one completion.
  struct WideRead {
    int64_t maxSlice = 0, pageBytes = 0;
    double base = 0, row = 0, element = 0, wide = 0;
    double descriptor = 0, stream = 0;
    double pageScale = 0, oddScale = 0, splitScale = 0;
    std::vector<std::string> domains;
  } wideRead;
  double readBaseNs = 0, readPerElementNs = 0, readFirstNs = 0;
  double groupBaseNs = 0, groupElementNs = 0, descriptorNs = 0,
         groupSplitNs = 0;
  double ubSetupNs = 0, ubWideNs = 0, ubElementNs = 0;
  int64_t alignmentBytes = 0, minSlice = 0, maxSlice = 0, maxReads = 0;
  double systemMHz = 0;
};
std::shared_ptr<const TransposeProfile>
readTransposeHosts(const llvm::json::Object *, double);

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
