#ifndef TRITON_BUFFER_OPT_PASSES_H
#define TRITON_BUFFER_OPT_PASSES_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir::triton {

std::unique_ptr<OperationPass<ModuleOp>> createTritonBufferOptPass();

#define GEN_PASS_REGISTRATION
#include "ascend/include/TritonBufferOpt/Passes.h.inc"

} // namespace mlir::triton

#endif // TRITON_BUFFER_OPT_PASSES_H
