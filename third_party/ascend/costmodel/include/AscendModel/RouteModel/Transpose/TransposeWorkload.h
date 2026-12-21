//===- TransposeWorkload.h - Logical transpose workload --------*- C++ -*-===//
//
// Mode-independent semantic description of TTIR `tt.trans` operations.
// Separates logical element counts and layout geometry from legacy profile
// weighting.
//
//===----------------------------------------------------------------------===//

#ifndef ASCENDMODEL_ROUTEMODEL_TRANSPOSE_TRANSPOSEWORKLOAD_H
#define ASCENDMODEL_ROUTEMODEL_TRANSPOSE_TRANSPOSEWORKLOAD_H

#include "llvm/Support/JSON.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mlir::ascend {

enum class TransposeLayout {
  Unknown,
  Dense,
  DynamicMaskedTrunc,
  StridedHalf,
  DenseRows
};

/// Candidate diagnostics keep the complete group time separate from the
/// per-program resource contribution and the legacy fallback.
struct TransposeQuote {
  std::string family;
  double systemCycles = 0;
  int64_t warps = 0, factor = 0, activePrograms = 0;
  int64_t outputRowBytes = 0;
  int64_t programsPerSlot = 0;
  // A group mean compares modes. It is not an elapsed sequence estimate.
  double fullCycles = 0, tailCycles = 0;
  int64_t lastSlotPrograms = 0;
  double lastSlotMeanCycles = 0;
  int64_t pairsPerThread = 0, exchangeBits = 0, internalBarriers = 0;
  bool applied = false;
  bool ownsTrunc = false;
  llvm::json::Object toJSON() const;
};

/// Mode-independent semantic description of one TTIR `tt.trans` operation.
struct TransposeWorkload {
  /// Input tensor shape when statically known; empty for dynamic shapes.
  std::vector<int64_t> inputShape;
  /// Permutation order attribute when valid (a permutation of [0, rank)).
  std::vector<int32_t> order;
  /// Element scalar bit width (e.g., 16 for f16/bf16, 32 for f32).
  int64_t elementBits = 0;
  /// Logical element count of one transpose invocation (product of inputShape).
  int64_t logicalElements = 0;
  /// Dynamic occurrences per Stage iteration.
  double count = 1.0;
  /// True when the permutation keeps the innermost axis unchanged
  /// (`order.back() == rank - 1`).
  bool preservesInnermostAxis = false;
  /// True when the input tensor has static shape and a valid non-identity
  /// permutation order.
  bool hasStaticGeometry = false;
  /// Input innermost dimension extent used by legacy `layout.transpose`
  /// throughput profiles.
  int64_t legacyInnermostExtent = 1;
  /// Optional sliced fallback element override for per-AIV partitioning so
  /// ceil-division matches legacy integer element scaling. Zero means derive
  /// from `logicalElements * legacyInnermostExtent`.
  int64_t legacyFallbackElementsOverride = 0;
  /// True when the transpose is a static 2D `[1, 0]` FP16/BF16 op whose result
  /// is consumed exclusively as the direct RHS operand (operand #1) of plain
  /// `tt.dot` within the same or a descendant region, and every consuming Stage
  /// is guaranteed SIMD-only (SIMD-legal and not local-SIMT-materializable).
  bool directSimdCubeDotRhsOnly = false;

  TransposeLayout layout = TransposeLayout::Unknown;
  std::string sourceType, transposeType, outputType;
  int64_t inputDivisibility = 0, outputDivisibility = 0;
  // Exact generic tensor operation bucket of the same-stage unique truncf.
  int64_t truncSegment = 0;
  int64_t truncElementBits = 0;

  bool isValid() const;
  bool canMergeWith(const TransposeWorkload &other) const;
  /// Legacy weighted work proxy (`logicalElements * legacyInnermostExtent`)
  /// matching the `layout.transpose` profile rate unit.
  int64_t legacyFallbackWorkElements() const;
  llvm::json::Object toJSON() const;
};

} // namespace mlir::ascend

#endif // ASCENDMODEL_ROUTEMODEL_TRANSPOSE_TRANSPOSEWORKLOAD_H
