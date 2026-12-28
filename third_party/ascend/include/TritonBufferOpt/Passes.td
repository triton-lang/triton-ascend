#ifndef TRITON_BUFFER_OPT_PASSES
#define TRITON_BUFFER_OPT_PASSES

include "mlir/Pass/PassBase.td"

def TritonBufferOpt : Pass<"triton-buffer-opt", "mlir::ModuleOp"> {
  let summary = "Optimize lowered Triton buffer accesses";
  let description = [{
    Applies buffer-level rewrites after Triton-to-Linalg conversion.

    The pass currently owns grouped row-copy coalescing. Other buffer
    optimizations will be moved here incrementally while their existing
    interfaces remain available to their current callers.
  }];
  let constructor = "mlir::triton::createTritonBufferOptPass()";
}

#endif // TRITON_BUFFER_OPT_PASSES
