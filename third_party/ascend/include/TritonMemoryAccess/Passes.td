#ifndef TRITON_MEMORY_ACCESS_PASSES
#define TRITON_MEMORY_ACCESS_PASSES

include "mlir/Pass/PassBase.td"

def TritonMemoryAccess : Pass<"triton-memory-access", "mlir::ModuleOp"> {
  let summary = "Lower Triton memory operations and pointer transports";
  let constructor = "mlir::triton::createTritonMemoryAccessPass()";
  let options = [
        Option<"compileOn91095", "compile-on-910-95",
            "bool", /*default*/"false",
            "compile on 910_95">,
        Option<"forceExplicitLoadTranspose", "force-explicit-load-transpose",
            "bool", "false", "Allow explicit transpose for regular RegBase loads">,
        Option<"compileMode", "compile-mode",
            "std::string", /*default*/"\"simd_simt_template\"",
            "Compilation mode: simd, simd_simt_template (or unstructured_in_simt), simt_only">
  ];
}


#endif
