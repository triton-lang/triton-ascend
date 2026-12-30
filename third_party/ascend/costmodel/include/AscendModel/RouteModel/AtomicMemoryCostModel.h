//===- AtomicMemoryCostModel.h - Atomic workload pricing ------------------===//
//
// Pricer for TTIR atomic_rmw / atomic_cas workloads, isolated from
// StageCostModels.cpp so atomic serialization, result-used deltas, float
// min/max complementary-pair folding, and SIMD 32B row alignment degradation
// live in one place.
//
//===----------------------------------------------------------------------===//

#ifndef ASCEND_MODEL_ROUTE_MODEL_ATOMIC_MEMORY_COST_MODEL_H
#define ASCEND_MODEL_ROUTE_MODEL_ATOMIC_MEMORY_COST_MODEL_H

#include "AscendModel/RouteModel/StageCostModels.h"
#include "llvm/ADT/ArrayRef.h"

namespace mlir::ascend {

class IndirectAtomicParameters;

/// Accumulates one atomic workload into `resources`. Returns false when no
/// profile rate entry applies.
bool accumulateAtomicWorkload(
    StageResourceCycles &resources, const AtomicWorkload &atomic,
    const StageModeProfile &profile, StageMode mode,
    const IndirectAtomicParameters *indirectAtomicParameters = nullptr);

/// Accumulates all atomic workloads of a stage, folding complementary float
/// min/max pairs (`max+umin` / `min+umax`) into a single float atomic so
/// Triton's sign-bit split is not double-counted.
void accumulateAtomicWorkloads(
    StageResourceCycles &resources, llvm::ArrayRef<AtomicWorkload> atomics,
    const StageModeProfile &profile, StageMode mode,
    const IndirectAtomicParameters *indirectAtomicParameters = nullptr);

} // namespace mlir::ascend

#endif // ASCEND_MODEL_ROUTE_MODEL_ATOMIC_MEMORY_COST_MODEL_H
