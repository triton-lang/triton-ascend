#ifndef TRITON_MEMORY_ACCESS_PASSES
#define TRITON_MEMORY_ACCESS_PASSES

include "mlir/Pass/PassBase.td"

def TritonDecomposePointers : Pass<"triton-decompose-pointers", "mlir::ModuleOp"> {
  let summary = "Expose block and tensor pointer components across control flow";
  let constructor = "mlir::triton::createTritonDecomposePointersPass()";
}

class MemoryAccessPass<string name> : Pass<name, "mlir::ModuleOp"> {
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

def TritonOptimizeMemoryAccess : MemoryAccessPass<"triton-optimize-memory-access"> {
  let summary = "Normalize source accesses and optimize address layouts";
  let constructor = "mlir::triton::createTritonOptimizeMemoryAccessPass()";
}

def TritonConvertMemoryAccess : MemoryAccessPass<"triton-convert-memory-access"> {
  let summary = "Analyze prepared accesses and lower them to views and transfers";
  let constructor = "mlir::triton::createTritonConvertMemoryAccessPass()";
}

def TritonMemoryAccess : MemoryAccessPass<"triton-memory-access"> {
  let summary = "Optimize and lower Triton memory operations and pointer transports";
  let constructor = "mlir::triton::createTritonMemoryAccessPass()";
}

#endif
