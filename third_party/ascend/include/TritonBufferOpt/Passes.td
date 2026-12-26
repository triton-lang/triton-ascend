#ifndef TRITON_BUFFER_OPT_PASSES
#define TRITON_BUFFER_OPT_PASSES

include "mlir/Pass/PassBase.td"

def TritonBufferOpt : Pass<"triton-buffer-opt", "mlir::ModuleOp"> {
  let summary = "Optimize lowered Triton buffer accesses";
  let description = [{
    Applies buffer-level rewrites after Triton-to-Linalg conversion.

    Group discrete gathers by the quotient or remainder of their row index.
    Copy strided source rows together, or load a repeated row once and
    broadcast it locally. Keep mixed-kernel groups within sub-block boundaries.
  }];
  let constructor = "mlir::triton::createTritonBufferOptPass()";
}

#endif // TRITON_BUFFER_OPT_PASSES
