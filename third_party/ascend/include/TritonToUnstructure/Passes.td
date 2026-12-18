#ifndef TRITON_TO_UNSTRUCTURE_CONVERSION_PASSES
#define TRITON_TO_UNSTRUCTURE_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

def TritonToUnstructure : Pass<"triton-to-unstructure", "mlir::ModuleOp"> {
    let summary = "Convert Triton for unstructure case";
    let constructor = "triton::createTritonToUnstructurePass()";
    let options = [
        Option<"forceScalarizeMode", "force-scalarize-mode", "bool", "false",
           "Scalarize unstructured memory access even if structured dimensions are mixed.">,
        Option<"compileOn91095", "compile-on-910-95",
            "bool", /*default*/"false",
            "compile on 910_95">,
        Option<"compileMode", "compile-mode",
            "std::string", /*default*/"\"simd_simt_template\"",
            "Compilation mode: simd, simd_simt_template (or unstructured_in_simt), simt_only">,
        Option<"keepPureDiscreteGatherOnSimt", "keep-pure-discrete-gather-on-simt",
            "bool", /*default*/"false",
            "Keep AxisDiscreteMask gather loads with a purely discrete mask on the SIMT template path instead of the SIMD rewrite.">,
        Option<"enableEmbeddingGather", "enable-embedding-gather",
            "bool", /*default*/"false",
            "Rewrite row-wise loads (base + index[:, None] * ROW + columns[None, :]) of at least 128B per row, optionally with a row-uniform mask, into ascend.embedding_gather.">,
        Option<"enableRowScatter", "enable-row-scatter",
            "bool", /*default*/"false",
            "Rewrite row-wise stores (base + index[:, None] * ROW + columns[None, :]) of at least 128B per row, optionally with a row-uniform mask, into ascend.scatter_ub_to_out.">
    ];
}

def BubbleUpOperation : Pass<"bubble-up-operation", "mlir::ModuleOp"> {
    let summary = "Apply bubble up operation optimization";
    let constructor = "triton::createBubbleUpOperationPass()";
    let options = [
        Option<"enableAggressiveMode", "enable-aggressive-mode", "bool", "true",
           "Enable aggressive bubble up operation.">,
        Option<"compileOn91095", "compile-on-910-95",
            "bool", /*default*/"false",
            "compile on 910_95">,
    ];
}

#endif // TRITON_TO_UNSTRUCTURE_CONVERSION_PASSES
