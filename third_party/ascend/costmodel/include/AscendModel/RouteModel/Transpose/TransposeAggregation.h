#pragma once

#include "AscendModel/RouteModel/StageCostModels.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::ascend::transpose {

struct TransposeMapping {
  // Partial physical group exchange, indexed by active programs minus one.
  std::vector<double> partialGroupCycles;
  double cyclesPerProgram = 0.0;
  llvm::SmallVector<llvm::StringRef, 4> evidence;

  void addEvidence(llvm::StringRef tag) {
    if (!llvm::is_contained(evidence, tag))
      evidence.push_back(tag);
  }
};

// An SSA edge between exchange and store serializes each individual warp.
struct OverlapEligibility {
  bool sameVectorDomain;
  bool carriedOrSynchronized;
  int64_t independentPrograms;
  bool acrossPrograms() const {
    return sameVectorDomain && !carriedOrSynchronized && independentPrograms > 1;
  }
};
bool isTransposeWorkload(llvm::StringRef key);
TransposeMapping
mapTransposeWorkload(StageWorkload &work, const StageModeProfile &profile,
                     const StageImplementation &implementation);

} // namespace mlir::ascend::transpose
