//===- StageMemoryPatternAnalysis.h - Cached memory address facts --------===//

#ifndef TRITON_ASCEND_MODEL_STAGE_MEMORY_PATTERN_ANALYSIS_H
#define TRITON_ASCEND_MODEL_STAGE_MEMORY_PATTERN_ANALYSIS_H

#include "AscendModel/RouteModel/StageRouteCostModel.h"
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/DenseMap.h"
#include <optional>

namespace mlir::ascend {

struct PartialContinuousTile {
  double rows = 0.0;
  double elementsPerRow = 0.0;
};

struct TiledRange2DAccess {
  int64_t rows = 0;
  int64_t cols = 0;
  std::optional<int64_t> rowStride;
  std::optional<int64_t> colStride;
};

// Recognize 1D range-tiled 2D structured addresses of the form:
//   base + (j / C) * rowStride + (j % C) * colStride + uniform_terms
// where j = tt.make_range(0, N), C > 1 divides N, rows = N / C > 1,
// and (j % C) is either arith.remsi(j, C) or expanded modulo
// arith.subi(j, arith.muli(arith.divsi(j, C), C)).
std::optional<TiledRange2DAccess> matchTiledRange2DAccess(Operation *operation);

struct SharedScalarTable {
  int64_t rows;
  int64_t programsPerRow;
};

/// Match table[row] and table[rows + row], where row = task / programsPerRow.
std::optional<SharedScalarTable>
matchSharedScalarTable(llvm::ArrayRef<Operation *> operations,
                       int64_t logicalPrograms);

// Run OffsetAnalysis on a detached clone without modifying the input module.
// Cache only original-operation facts, never cloned Values. Classification
// and calibrated pricing share this snapshot; rebuild it after IR mutation.
class StageMemoryPatternAnalysis {
public:
  explicit StageMemoryPatternAnalysis(ModuleOp module);

  std::optional<PartialContinuousTile> lookup(Operation *operation) const {
    auto found = tiles.find(operation);
    return found == tiles.end() ? std::nullopt : found->second;
  }

  const AddressPatternSummary *lookupSummary(Operation *operation) const {
    auto found = summaries.find(operation);
    return found == summaries.end() ? nullptr : &found->second;
  }

  std::optional<bool> hasUnstructuredAxes(Operation *operation) const {
    auto found = unstructuredMemory.find(operation);
    if (found == unstructuredMemory.end())
      return std::nullopt;
    return found->second;
  }

private:
  llvm::DenseMap<Operation *, std::optional<PartialContinuousTile>> tiles;
  llvm::DenseMap<Operation *, AddressPatternSummary> summaries;
  llvm::DenseMap<Operation *, bool> unstructuredMemory;
};

} // namespace mlir::ascend

#endif // TRITON_ASCEND_MODEL_STAGE_MEMORY_PATTERN_ANALYSIS_H
