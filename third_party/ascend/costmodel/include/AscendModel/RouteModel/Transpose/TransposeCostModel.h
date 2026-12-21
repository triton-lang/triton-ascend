//===- TransposeCostModel.h - Transpose workload pricing -------*- C++ -*-===//
//
// Interface between TTIR layout extraction, per-group pricing and
// sequence diagnostics. All target-specific rates come from the profile.
//
//===----------------------------------------------------------------------===//

#ifndef ASCENDMODEL_ROUTEMODEL_TRANSPOSE_TRANSPOSECOSTMODEL_H
#define ASCENDMODEL_ROUTEMODEL_TRANSPOSE_TRANSPOSECOSTMODEL_H

#include "AscendModel/RouteModel/StageCostModels.h"
#include "AscendModel/RouteModel/Transpose/TransposeWorkload.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace mlir::ascend {

/// Versioned calibration for a single physical target. Missing or invalid
/// profiles never enable physical pricing.
struct TransposeProfile {
  bool applySingle = false;
  // Fused short rows compete with W1 on the same TTIR. Keep one policy
  // for both candidates, including when only one can produce a quote.
  bool applyFusedAndW1 = false;
  double systemMHz = 0, simtMHz = 0;
  double gatherFixed = 0, gatherStride = 0, gatherUnaligned = 0;
  double copyFixed = 0, copyRow = 0, copyLoop = 0;
  double barFixed = 0, barSlope = 0, barWarp = 0, parallelSlope = 0;
  double fusedFixed = 0, fusedSlope = 0;
  double w4Fixed = 0, w4Pair = 0;
  double w1Fixed = 0, w1Pair = 0;
  double w1Inactive = 0, w1Bandwidth = 0, w1Tail = 0, groupKnee = 0;
};

std::shared_ptr<const TransposeProfile>
readTransposeProfile(const llvm::json::Object *object, double systemMHz);

enum class TransposePricingMode {
  /// Upstream-compatible fallback weighting for materialized transposes.
  LegacyMaterializedFallback,
  /// Machine-code-verified SIMD Cube on-the-fly RHS absorption.
  CubeDotRhsAbsorbed,
  Physical,
};

llvm::StringRef stringifyTransposePricingMode(TransposePricingMode mode);

/// Returns true only for concrete Ascend950PR device targets with
/// machine-code-verified SIMD Cube `LOAD_L1_TO_L0B_2DV2` dot-RHS absorption.
/// Profile names, generic A5/dav-c310 aliases, unknown prefixes, and empty
/// targets return false so they conservatively fall back to legacy pricing.
bool isVerifiedSimdCubeDotRhsTarget(llvm::StringRef actualTarget);

/// Transpose pricing result returned to StageCostModels.
struct TransposeCostResult {
  /// Per-program contribution, already included in compute.
  double tTransposeSystemCycles = 0.0;
  /// Optional per-instance startup completion from the profile rate table.
  double operationCompletionCycles = 0.0;
  /// Per-invocation work elements projected into `countIssueInstructions`.
  double issueWorkElements = 0.0;
  /// True when this transpose remains materialized and should preserve the
  /// profile's `layout.transpose` `gridStrideKernelStartupCycles` contribution.
  bool triggersGridStrideStartup = false;
  TransposePricingMode pricingMode =
      TransposePricingMode::LegacyMaterializedFallback;
  bool hasPricingRate = false;
  std::optional<TransposeQuote> quote;

  llvm::json::Object toJSON() const;
};

/// An independently verified group price is required for a sequence quote.
struct TransposeSequenceInput {
  int64_t fullGroupCount = 0;
  int64_t fullGroupFactor = 1;
  int64_t tailActivePrograms = 0;
  double fullGroupTTransposeSystemCycles = 0.0;
  double tailGroupTTransposeSystemCycles = 0.0;
  bool verifiedSingleGroup = false;
};

/// Unknown or unverified sequences have no time estimate.
struct TransposeSequenceResult {
  std::optional<double> tSequenceSystemCycles = std::nullopt;
  bool applicable = false;
  std::string aggregationRule = "unverified_sequence";

  llvm::json::Object toJSON() const;
};

/// Evaluate one `TransposeWorkload` entry for a candidate mode, SuperBlock
/// factor, and per-invocation verified Cube dot-RHS absorption capability
/// (resolved from the actual device target, defaulting to false).
TransposeCostResult evaluateTransposeWorkload(
    const TransposeWorkload &workload, const StageModeProfile &modeProfile,
    StageMode mode, bool verifiedSimdCubeDotRhsAbsorption = false,
    int64_t superblockFactor = 1, const HardwareProfile *hardware = nullptr);

/// Unknown or multi-group sequences remain unavailable.
TransposeSequenceResult
evaluateTransposeSequence(const TransposeSequenceInput &input);

} // namespace mlir::ascend

#endif // ASCENDMODEL_ROUTEMODEL_TRANSPOSE_TRANSPOSECOSTMODEL_H
