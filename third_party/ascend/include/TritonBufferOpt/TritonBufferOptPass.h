#ifndef TRITON_BUFFER_OPT_PASS_H
#define TRITON_BUFFER_OPT_PASS_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#define GEN_PASS_CLASSES
#include "ascend/include/TritonBufferOpt/Passes.h.inc"

namespace mlir::triton {

std::unique_ptr<OperationPass<ModuleOp>> createTritonBufferOptPass();

} // namespace mlir::triton

#endif // TRITON_BUFFER_OPT_PASS_H
