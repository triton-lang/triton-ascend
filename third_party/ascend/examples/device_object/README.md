# Compile and call an Ascend device operator

From this directory, export the TA helper and compile a caller with just the
object and its declaration. Use an A5 NPUIR driver that supports relocatable output, its matching
template libraries, and the CANN BiSheng compiler and device linker.
The driver needs the flag-forwarding fix from
[AscendNPU-IR #5270](https://gitcode.com/Ascend/AscendNPU-IR/pull/5270).
Build the templates with `BISHENGIR_BUILD_TEMPLATE=ON` and install them
in the driver's sibling `lib/` directory. For offline compilation, use
the full SoC name so NPUIR can resolve its core counts.

```bash
export TRITON_COMPILE_ONLY=1
python -m triton.tools.compile vector_add.py -n vector_add \
    --target=npu:Ascend950PR_9579:0 -s 'u64,u64,u64,i32,i32,256' \
    --num-stages 1 --emit obj -o vector_add.o

mkdir -p consumer
cp call.py vector_add.o consumer/
(cd consumer && python call.py vector_add.o --compile-only caller.npubin)
llvm-nm --defined-only vector_add.o | grep _mlir_ciface_vector_add
llvm-nm --undefined-only consumer/caller.npubin
```

NPUIR compiles the helper directly into one relocatable object. When a helper
imports native objects, TA includes them with a relocatable device link. For a
kernel launch, TA links the caller and its imported objects into an executable.
The resulting `caller.npubin` contains the resolved call.

On an A5 device, unset `TRITON_COMPILE_ONLY` and run `python call.py vector_add.o --device 0` to launch the
caller and compare six vector lengths against PyTorch, including partial tiles.

Declare the helper with `object_file="vector_add.o"`, `symbol="vector_add"`,
and the core and pipe shown in `call.py`. The caller must pass scalar types
matching the exported signature. Replacing the file
at the same path invalidates the caller's JIT and disk cache entries.

With a Triton `ASTSource`, call `triton.compile(src, target=target,
options={"emit": "obj", "output_file": "vector_add.o"})`. Use `export_symbol`
to override the function name.
The result gives the path in `library.object_file` and the core and exact ELF
symbol for each entry in `library.variants`. For a MIX helper, register the
Cube and Vector symbols separately with the same object path. The final
link includes that object once.

The default export ABI takes scalar arguments. Pass GM addresses as `u64`, write results
through those addresses, and pass program IDs explicitly. The caller owns
pipeline completion and must join the participating cores before reusing scratch.

Omitting `output_file` returns the cached object. Pass an existing directory
for a fingerprinted filename, or a path ending in `.o` to choose its name.

For operators with handwritten intra-core synchronization, set
`disable_hivm_auto_inject_sync=True` on the export.

## A5 vector functions

A single Vector entry can use SIMD, SIMT or both. The caller declares
which modes the object uses, including any functions it calls.

| Helper implementation | Export option | Caller declaration |
| --- | --- | --- |
| SIMD | `compile_mode="simd"` | `al.MODE.SIMD` |
| Pure SIMT | `compile_mode="simt_only"` | `al.MODE.SIMT` |
| SIMD and SIMT templates | `compile_mode="simd_simt_template"` | `al.MODE.MIX` |

For a mixed AIV helper such as FP32 `tl.sin(x) + y`, the core remains
`al.CORE.VECTOR`. The mode tells the compiler which launch resources the
caller needs. Use an NPUIR build with [SIMT export](https://gitcode.com/Ascend/AscendNPU-IR/merge_requests/6445)
and [imported VF modes](https://gitcode.com/Ascend/AscendNPU-IR/merge_requests/6597).
The 2026-12-23 compiler package predates both changes. It can emit a
launchable entry for a SIMT helper and omit the caller's VF requirements
even when the object links successfully.

To export the same vector addition through the pure SIMT pipeline, run
this Python example from the directory containing `vector_add.py`.

```python
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from vector_add import vector_add

target = GPUTarget("npu", "Ascend950PR_9579", 0)
src = ASTSource(vector_add, {"X": "u64", "Y": "u64", "Z": "u64",
                             "N": "i32", "tile_id": "i32"}, {"BLOCK": 256})
op = triton.compile(src, target=target, options={
    "emit": "obj", "compile_mode": "simt_only", "output_file": "vector_add.o",
    "num_warps": 4, "num_stages": 1,
})
```

Then run `python call.py vector_add.o --vf-mode simt --compile-only caller.npubin`.
The exported wrapper launches a private SIMT function. The caller must
synchronize before reusing UB.

## Exporting one logical program

An A5 scheduler can call an existing Triton kernel once per logical program.
Use `program_context="explicit"` with `emit="obj"` in the Python API. The
kernel keeps its original pointers and grid queries.

```python
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def mark_tiles(out, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    indices = tile * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + indices, tile + tl.num_programs(0))


src = ASTSource(mark_tiles, {"out": "*i32", "BLOCK": "constexpr"}, constexprs={"BLOCK": 32})
op = triton.compile(src, target=GPUTarget("npu", "Ascend950DT_9582", 0),
                    options={"emit": "obj", "program_context": "explicit"})
assert op.signature == ("u64",) + ("i32",) * 6
```

Each GM pointer becomes one `u64` address at the call boundary. Runtime
scalars keep their types and `tl.constexpr` arguments disappear. The caller
then supplies six `i32` values, including the unused axes.

| Trailing arguments | Kernel expression |
| --- | --- |
| `grid_x, grid_y, grid_z` | `tl.num_programs(0)`, `tl.num_programs(1)`, `tl.num_programs(2)` |
| `pid_x, pid_y, pid_z` | `tl.program_id(0)`, `tl.program_id(1)`, `tl.program_id(2)` |

For a grid of four tiles, the call for tile 2 passes
`(out_address, 4, 1, 1, 2, 0, 0)`. It writes 6 to elements 64 through 95.
The scheduler supplies the logical tile ID even if one physical core handles
several tiles. TA replaces the grid queries with these arguments before
lowering to Linalg or entering the pure SIMT pipeline.

Helpers that read the grid must inline. Launch-time workspace, program
regrouping and manual synchronization are unsupported. For paired Cube
and Vector entries, pass the same program context to both and keep
automatic Cube/Vector synchronization enabled.
