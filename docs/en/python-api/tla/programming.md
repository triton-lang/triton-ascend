# Programming model and execution scopes

Use these APIs inside `@tla.jit` kernels, except for `tla.jit` itself, which decorates a Python function on the host. For a complete launch example, see {doc}`../../programming_guide/tla`.

## tla.jit

`tla.jit(fn=None, **kwargs)`

Wraps a Python function for compilation through the TLA frontend. `fn` is the function to decorate. Omitting it returns a decorator. `kwargs` are forwarded to the Triton JIT constructor and include options such as `debug` and `noinline`. Use `@tla.jit` or `@tla.jit(debug=True)`, and launch with `kernel[grid](...)`. The decorator selects the frontend.

At launch, an option such as `npuir_extra_options=["--mlir-print-ir-after-all"]` appends command-line arguments to the backend compiler. Each list entry is a separate argument, and a nonempty list contributes to kernel specialization.

## tla.constexpr

`tla.constexpr(value)`

Represents a compile-time value and is the same type as `tl.constexpr`. Annotate a kernel parameter with it, for example `def kernel(X, BLOCK: tla.constexpr):`. The host-supplied `BLOCK` can define buffer shapes, static loop bounds, or compile-time configuration. The API that consumes the value determines its valid range.

## tla.program_id

`tla.program_id(axis)`

Returns the zero-based int32 scalar ID of the current program instance along launch grid axis `0`, `1`, or `2`. `axis` is a compile-time integer. For example, `start = tla.program_id(0) * BLOCK` computes the tile start for a one-dimensional grid.

## tla.sub_block_id

`tla.sub_block_id()`

In a Vector scope, returns the zero-based int64 scalar index of the current AIV sub-block within its Cube block. With two AIVs per AIC, the result is `0` or `1`. Repeated calls in the same sub-block return the same ID, which can be used for addressing or control flow, for example `if tla.sub_block_id() == 0:`. The target configuration determines the number of sub-blocks.

## tla.range

```python
tla.range(arg1, arg2=None, step=None, num_stages=None, loop_unroll_factor=None,
          disallow_acc_multi_buffer=False, flatten=False, warp_specialize=False,
          disable_licm=False)
```

Creates a runtime `for` loop. `arg1` is the start if `arg2` is supplied, or the exclusive end if it is the only argument, with a start of zero. `step` defaults to 1 and must be a nonzero integer. A negative step must be a compile-time value. Bounds may be scalar integers. The induction variable is a runtime integer scalar and the loop remains in IR. The API is the same object as `tl.range` and accepts compilation hints such as `loop_unroll_factor=2`.

```python
for i in tla.range(1, n, 2):
    value = tla.load_scalar(tla.view(X, (1,), offsets=(i,)))
```

## tla.static_range

`tla.static_range(arg1, arg2=None, step=None)`

Fully unrolls a loop in the frontend. The induction variable is a compile-time integer. The arguments follow `tla.range` positional semantics, and all must be compile-time integers when supplied. The step can be negative and must be nonzero. `for i in tla.static_range(4, 0, -2):` expands to two iterations, for `i=4` and `i=2`. Large trip counts increase generated code size.

## tla.scope.vector

`tla.scope.vector()`

Use `with tla.scope.vector():` to mark a regular AIV region for GM↔UB transfers, control flow, and nested SIMD regions. It takes no arguments, has no `as` binding, and produces no standalone return value. For example, use `tla.load_gm_to_ub(tla.view(X, (64,)), tile_ub)` inside it.

## tla.scope.simd

`tla.scope.simd()`

Use `with tla.scope.simd():` to mark an AIV SIMD vector function (VF). The compiler can outline it as a separate vector function. A Vector-only kernel may use it independently or inside `tla.scope.vector()`. It takes no arguments, has no `as` binding, and produces no standalone return value.

```python
with tla.scope.simd():
    values = tla.simd.vlds(x_ub[0])
    tla.simd.vsts(y_ub[0], values)
```

Each UB buffer in the example holds 64 contiguous float32 elements. Put `tla.simd.*` memory and compute operations inside a SIMD region.

## tla.scope.cube

`tla.scope.cube()`

Use `with tla.scope.cube():` to mark an AIC region for L1/L0C allocation, GM→L1 transfers, Cube operations, and Fixpipe transfers. It takes no arguments, has no `as` binding, and produces no standalone return value. Express cross-core synchronization at the producer and consumer.

```python
with tla.scope.cube():
    tla.cube.mmad(a_l1, b_l1, acc_l0c, clear_accum=True)
```

The example uses populated L1 tiles `a_l1` and `b_l1` and an L0C buffer `acc_l0c` shaped for the product.
