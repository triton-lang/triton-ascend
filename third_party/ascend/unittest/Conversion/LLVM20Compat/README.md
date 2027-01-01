# Triton to BishengIR interchange

TTIR and TLA run `--export-bishengir` after lowering and metadata extraction.
Ordinary MLIR printing and optimization keep their native behavior.

| LLVM 22 producer | ttadapter | LLVM 19 consumer |
| --- | --- | --- |
| `bufferization.to_tensor` | `hfusion.to_tensor` | `bufferization.to_tensor` |
| `bufferization.to_buffer` | `hfusion.to_buffer` | `bufferization.to_memref` |
| `llvm.intr.assume` without bundles | `hfusion.assume` | `llvm.intr.assume` |

Both view types preserve layouts, memory spaces and alias flags. Custom
matmul indexing maps are preserved through `linalg.generic`.

Use the pinned AscendNPU-IR revision for both the dialect and the compiler.
Run the fixtures with `triton-opt` as indicated by their RUN lines. To check
the consumer, pipe the exported IR to `bishengir-opt --hfusion-import-triton-ops`.
Import before any analysis that matches native bufferization ops.
