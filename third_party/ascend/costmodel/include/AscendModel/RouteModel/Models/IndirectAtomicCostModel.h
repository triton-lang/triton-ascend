//===- IndirectAtomicCostModel.h - Indirect atomic pricing ----------------===//
//
// Independent cost model and parameter asset for indirect (loaded_index /
// unstructured) atomics. Indirect atomics lower to __builtin_indirect_atomic
// (vf_mode=SIMT, per-lane) and are priced separately from direct atomics using
// a random-scatter prior (matching IndirectGatherMemoryCostModel).
//
// Zero-regression: callers fall back to legacy StageAtomicRate pricing when no
// IndirectAtomicParameters asset is attached to HardwareProfile, when the
// workload does not lower through the SIMT indirect atomic template, or when a
// slot is absent.
//
//===----------------------------------------------------------------------===//

#ifndef ASCENDMODEL_ROUTEMODEL_MODELS_INDIRECTATOMICCOSTMODEL_H
#define ASCENDMODEL_ROUTEMODEL_MODELS_INDIRECTATOMICCOSTMODEL_H

#include "AscendModel/RouteModel/StageCostModels.h"
#include "AscendModel/RouteModel/StageRouteCostModel.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

namespace mlir::ascend {

/// Physical equivalence family for SIMT __builtin_indirect_atomic operations.
enum class IndirectAtomicOpFamily {
  HardwareRmw,     // add, fadd, max, min, umax, umin -> "hw_rmw"
  SoftwareCasXchg, // cas, exch, xchg -> "sw_cas_xchg"
  SoftwareBitwise, // and, or, xor -> "sw_bitwise"
};

llvm::StringRef stringifyIndirectAtomicOpFamily(IndirectAtomicOpFamily family);

std::optional<IndirectAtomicOpFamily>
classifyIndirectAtomicOpFamily(llvm::StringRef op);

/// Return true iff `atomic` lowers through SIMT `__builtin_indirect_atomic`
/// under `mode` (SIMT mode, unstructured address, supported family/dtype, no
/// f16/bf16 resultUsed, trailing contiguous run < 64 bytes).
bool isSimtIndirectAtomicEligible(const AtomicWorkload &atomic, StageMode mode);

/// One calibrated indirect-atomic slot: supports linear pricing
/// (startup + per-program + elements / rate) and/or a measured body curve
/// keyed by logical element count per program.
struct IndirectAtomicSlot {
  double operationStartupCycles = 0.0;
  double perProgramCycles = 0.0;
  double logicalElementsPerCycle = 0.0;
  double singlePhysicalProgramLogicalElementsPerCycle = 0.0;
  double unknownContentionMultiplier = 1.0;
  std::map<int64_t, double> bodySystemCyclesByLogicalElements;
};

/// Result of pricing one indirect atomic workload into stage resource cycles.
struct IndirectAtomicEstimate {
  double atomicCycles = 0.0;
  double singlePhysicalProgramAtomicCycles = 0.0;
  bool hasSinglePhysicalProgramRate = false;
};

/// Validated immutable parameter asset for IndirectAtomicCostModel, loaded from
/// the central profile's `atomic_indirect_profile` reference (schema_version
/// 1), analogous to IndirectMemoryParameters.
class IndirectAtomicParameters {
public:
  std::string contentSha256;
  /// perElem[op_or_family][dtype] = calibrated random-scatter slot.
  std::unordered_map<std::string,
                     std::unordered_map<std::string, IndirectAtomicSlot>>
      perElem;
  /// Additive used-result delta for the hardware RMW family, keyed by
  /// "<op_or_family>.<dtype>.loaded_index" (or "<op_or_family>.<dtype>").
  std::unordered_map<std::string, IndirectAtomicSlot> resultUsed;

  static llvm::Expected<std::shared_ptr<const IndirectAtomicParameters>>
  load(llvm::StringRef path);

  /// Look up a slot for (op, dtype): checks exact (op, dtype) override first,
  /// then (stringifyIndirectAtomicOpFamily(family), dtype).
  const IndirectAtomicSlot *findSlot(llvm::StringRef op,
                                     llvm::StringRef dtype) const;

  /// Look up the additive used-result delta slot. Returns nullptr for
  /// SoftwareCasXchg and SoftwareBitwise (zero delta), and checks
  /// hardware-family keys for HardwareRmw.
  const IndirectAtomicSlot *findResultUsedSlot(llvm::StringRef op,
                                               IndirectAtomicOpFamily family,
                                               llvm::StringRef dtype) const;
};

class IndirectAtomicCostModel {
public:
  /// Price one indirect atomic workload into system cycles, or return nullopt
  /// when the workload is ineligible for the SIMT indirect atomic template or
  /// outside the calibrated asset so callers can fall back to legacy pricing.
  static std::optional<IndirectAtomicEstimate>
  cost(const AtomicWorkload &atomic, StageMode mode,
       const IndirectAtomicParameters &parameters);
};

} // namespace mlir::ascend

#endif // ASCENDMODEL_ROUTEMODEL_MODELS_INDIRECTATOMICCOSTMODEL_H
