#ifndef TRITON_BUFFER_OPT_PASSES
#define TRITON_BUFFER_OPT_PASSES

include "mlir/Pass/PassBase.td"

def TritonBufferOpt : Pass<"triton-buffer-opt", "mlir::ModuleOp"> {
  let summary = "Optimize lowered Triton buffer accesses";
  let description = [{
    Applies buffer-level rewrites after Triton-to-Linalg conversion.

    The pass folds broadcast-plus-reshape index expressions into direct index
    arithmetic and coalesces grouped row copies into multi-row memref copies.
  }];
  let constructor = "mlir::triton::createTritonBufferOptPass()";
}

#endif // TRITON_BUFFER_OPT_PASSES
