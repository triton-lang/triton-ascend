// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef ASCENDMODEL_SPECIALIZEDMEMORYMAIN_H
#define ASCENDMODEL_SPECIALIZEDMEMORYMAIN_H
#include "mlir/IR/BuiltinOps.h"
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mlir::ascend {

enum class SpecializedMemoryOperation { Load, Store };

/// Pointer and source/sink facts proved from the input TTIR.
struct SpecializedMemoryGeometry {
  SpecializedMemoryOperation operation = SpecializedMemoryOperation::Load;
  std::vector<int64_t> shape;
  std::string pattern;
  std::string payloadType = "float32";
  int64_t storageBytes = 4;
  std::optional<int64_t> regularStep;
  std::vector<std::optional<int64_t>> regularAxisCoefficients;
  std::vector<std::optional<int64_t>> discreteAxisCoefficients;
  bool completeFragmentBoundary = false;
  bool directThreePointerEnvelope = false;
};

/// Prove a complete, single-program, three-pointer DS source/sink envelope.
/// Returns no geometry for an internal target or an unowned auxiliary op.
std::optional<SpecializedMemoryGeometry>
proveSpecializedMemoryFragment(ModuleOp module);
} // namespace mlir::ascend
#endif
