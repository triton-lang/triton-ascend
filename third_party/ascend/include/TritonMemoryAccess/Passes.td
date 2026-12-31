#ifndef TRITON_MEMORY_ACCESS_PASSES
#define TRITON_MEMORY_ACCESS_PASSES

include "mlir/Pass/PassBase.td"

def TritonDecomposePointers : Pass<"triton-decompose-pointers", "mlir::ModuleOp"> {
  let summary = "Inline device calls, expand descriptors and decompose pointer and offset recurrences";
  let constructor = "mlir::triton::createTritonDecomposePointersPass()";
}

class MemoryAccessPass<string name>
    : Pass<name, "mlir::ModuleOp"> {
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
  let summary = "Optimize loads, stores, masks and layouts on decomposed TTIR";
  let constructor = "mlir::triton::createTritonOptimizeMemoryAccessPass()";
}

def TritonCanonicalizeMemoryAccess : Pass<"triton-canonicalize-memory-access", "mlir::ModuleOp"> {
  let summary = "Normalize memory operands and project repeated load addresses";
  let constructor = "mlir::triton::createTritonCanonicalizeMemoryAccessPass()";
}

def TritonConvertMemoryAccess : MemoryAccessPass<"triton-convert-memory-access"> {
  let summary = "Lower canonicalized Triton memory accesses to views and transfers";
  let constructor = "mlir::triton::createTritonConvertMemoryAccessPass()";
}

def TritonMemoryAccess : MemoryAccessPass<"triton-memory-access"> {
  let summary = "Run pointer decomposition, memory optimization, canonicalization and lowering";
  let constructor = "mlir::triton::createTritonMemoryAccessPass()";
}

#endif
