#ifndef TRITON_L1_SOFTWARE_PREFETCH_PASSES
#define TRITON_L1_SOFTWARE_PREFETCH_PASSES

include "mlir/Pass/PassBase.td"

// Materialize the caller's no-alias promise for L1 staging.
// AscendNPU-IR recognizes and transforms eligible kernels.
def L1PrefetchAttachNoalias
    : Pass<"l1-prefetch-attach-noalias", "mlir::ModuleOp"> {
  let summary = "Materialize the caller's kernel-pointer no-alias contract onto kernel entries";
  let constructor = "triton::createL1PrefetchAttachNoaliasPass()";
  let options = [Option<"onlyArgumentCount", "only-argument-count", "unsigned", "0",
                         "Restrict contract attachment to this ABI arity (0 = all)">];
}

#endif // TRITON_L1_SOFTWARE_PREFETCH_PASSES
