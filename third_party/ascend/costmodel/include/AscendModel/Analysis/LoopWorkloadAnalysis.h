//===- LoopWorkloadAnalysis.h - Describe runtime loop work --------*- C++
//-*-===//
#ifndef ASCEND_MODEL_ANALYSIS_LOOP_WORKLOAD_ANALYSIS_H
#define ASCEND_MODEL_ANALYSIS_LOOP_WORKLOAD_ANALYSIS_H

#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"
#include <optional>
#include <string>
#include <vector>

namespace mlir::ascend {

/// A read-only description of one invocation of an algorithm loop. Memory
/// expressions require a consistent readonly snapshot; they do not authorize
/// hoisting a load or synchronizing a device. Unknown expressions remain
/// unknown.
struct LoopTripCountInfo {
  std::string loopId;
  Operation *operation = nullptr;
  std::optional<int64_t> constantTripCount;
  /// Exact only for the scalar launch bindings carried by the analysis module.
  std::optional<int64_t> launchBoundTripCount;
  std::optional<int64_t> upperBoundTripCount;
  std::optional<int64_t> gridStrideTripCount;
  int64_t workloadTripCount = 1;
  bool workloadUsesUpperBound = false;
  bool workloadUsesFallback = false;
  bool supported = false;
  llvm::json::Object description;
};

/// The single authoritative parser for exact, bounded, launch-derived and
/// symbolic trip-count facts of one algorithm loop.
LoopTripCountInfo analyzeLoopTripCount(Operation *loop,
                                       int64_t logicalProgramCountHint = 0,
                                       llvm::StringRef loopId = {});

/// Loop IDs match StagePartitioner's function-local preorder, excluding
/// generated blockify shells (but including algorithm loops inside them).
std::vector<LoopTripCountInfo>
analyzeLoopTripCountInfos(ModuleOp module, int64_t logicalProgramCountHint = 0);

/// Model-only attribute on the private analysis view. A positive value
/// describes a uniform observed-by-the-caller workload, not an IR constant
/// and not a reason to admit a static lowering or profile.
inline constexpr llvm::StringLiteral kReadonlyHostTripCount =
    "ascend.costmodel.host_uniform_trip_count";

/// Bind launch-provided integer work on correlated algorithm loops.
/// Report the reason when the expression or the workload is outside domain.
void bindReadonlyHostLoopWorkload(std::vector<LoopTripCountInfo> &source,
                                 const std::vector<LoopTripCountInfo> &prepared,
                                 const llvm::json::Object &workload,
                                 int64_t logicalPrograms);

} // namespace mlir::ascend
#endif
