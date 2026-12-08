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

The export ABI takes scalar arguments. Pass GM addresses as `u64`, write results
through those addresses, and pass program IDs explicitly. The caller owns
pipeline completion and must join the participating cores before reusing scratch.

Omitting `output_file` returns the cached object. Pass an existing directory
for a fingerprinted filename, or a path ending in `.o` to choose its name.

For operators with handwritten intra-core synchronization, set
`disable_hivm_auto_inject_sync=True` on the export.
