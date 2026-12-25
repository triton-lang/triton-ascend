//===- Passes.h - AscendModel Transformation Passes -------------*- C++ -*-===//
//
// This file declares transformation passes for the AscendModel dialect.
//
//===----------------------------------------------------------------------===//

#ifndef ASCEND_MODEL_TRANSFORMS_PASSES_H
#define ASCEND_MODEL_TRANSFORMS_PASSES_H

#include "mlir/Pass/Pass.h"
#include <cstdint>
#include <memory>
#include <optional>

namespace mlir {
class ModuleOp;

namespace ascend {

//===----------------------------------------------------------------------===//
// Pass Declarations (TableGen generated)
//===----------------------------------------------------------------------===//

#define GEN_PASS_DECL
#include "AscendModel/Transforms/Passes.h.inc"

/// No value means that none of rules 01, 02 or 05 permits route selection.
std::optional<int64_t> costModelWarpsIfEligible(ModuleOp module,
                                                int64_t numWarps,
                                                bool numWarpsExplicit);

/// Compatibility API for callers interested only in the warp count.
int64_t resolveCostModelNumWarps(ModuleOp module, int64_t numWarps,
                                 bool numWarpsExplicit);

//===----------------------------------------------------------------------===//
// Pass Registration (TableGen generated)
//===----------------------------------------------------------------------===//

#define GEN_PASS_REGISTRATION
#include "AscendModel/Transforms/Passes.h.inc"

//===----------------------------------------------------------------------===//
// Pipeline Registration
//===----------------------------------------------------------------------===//

/// Register the performance modeling pipeline.
void registerAscendModelPipeline();

/// Register all AscendModel passes and pipelines.
inline void registerAllAscendModelPasses() {
  registerAscendModelPasses();   // TableGen generated
  registerAscendModelPipeline(); // Custom pipeline
}

} // namespace ascend
} // namespace mlir

#endif // ASCEND_MODEL_TRANSFORMS_PASSES_H
