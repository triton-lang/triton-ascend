# Programming model and execution scopes

Use these APIs inside `@tla.jit` kernels, except for `tla.jit` itself, which decorates a Python function on the host. For a complete launch example, see {doc}`../../programming_guide/tla`.

## tla.jit

`tla.jit(fn=None, **kwargs)`

Returns a TLA JIT function when given `fn`. Calling `tla.jit` with no `fn` returns a decorator. Use `@tla.jit` or `@tla.jit(debug=True)`. Launch with `kernel[grid](...)` as shown in the programming guide.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `fn` | Python callable or `None` | Compilable Python function. Omit it to get a decorator. | `None` |
| `**kwargs` | Keyword arguments | Options inherited from the Triton JIT constructor, such as `debug` and `noinline`. | Omitted |

## tla.constexpr

`tla.constexpr(value)`

Represents a compile-time value and is the same type as `tl.constexpr`. For example, `def allocate_tile_kernel(TILE_SIZE: tla.constexpr):` annotates `TILE_SIZE` for use in compile-time expressions such as buffer shapes.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `value` | Python object | Must be known at compile time. The consuming expression determines valid values. It does not become a runtime kernel argument. | Required |

## tla.program_id

`tla.program_id(axis)`

Returns the zero-based ID of the current program along the specified launch axis as an int32 scalar `tl.tensor`. For example, `block_offset = tla.program_id(0) * BLOCK_SIZE` computes the tile start for a one-dimensional grid.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `axis` | Compile-time integer | Launch-grid axis `0`, `1`, or `2`. | Required |

(tla-sub-block-id)=

## tla.sub_block_id

`tla.sub_block_id()`

In a Vector scope, returns the zero-based int64 scalar index of the current AIV sub-block within its Cube block. With two AIVs per AIC, the result is `0` or `1`. Repeated calls in the same sub-block return the same ID, which can be used for addressing or control flow, for example `if tla.sub_block_id() == 0:`. The target configuration determines the number of sub-blocks. The call has no side effects. Use the ID as an offset for `tla.view` or `tla.subview`, or to select the AIV that owns a Fixpipe output. The spec defines the value for the Vector scope.

## tla.range

`tla.range(arg1, arg2=None, step=None)`

Creates a runtime `for` loop. `arg1` is the start if `arg2` is supplied, or the exclusive end if it is the only argument, with a start of zero. `step` defaults to 1 and can be any nonzero integer, including a negative one. The spec requires the bounds and step to be compile-time integers. The induction variable is a runtime integer scalar, and the frontend emits a loop in IR without static unrolling. `input_ptr` in the example contains at least nine elements.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `arg1` | Compile-time integer | Start. If supplied alone, this is the exclusive end and the start is zero. | Required |
| `arg2` | Compile-time integer or `None` | Exclusive end. | `None` |
| `step` | Compile-time integer or `None` | Nonzero step, which may be negative. | `None` (step 1) |

```python
for element_index in tla.range(1, 9, 2):
    element_value = tla.load_scalar(tla.view(input_ptr, (1,), offsets=(element_index,)))
```

## tla.static_range

`tla.static_range(arg1, arg2=None, step=None)`

Fully unrolls a loop in the frontend. The induction variable is a compile-time integer. The arguments follow `tla.range` positional semantics, and all must be compile-time integers when supplied. The step can be negative and must be nonzero. `for element_index in tla.static_range(4, 0, -2):` expands to two iterations, for `element_index = 4` and `element_index = 2`. The frontend rejects runtime arguments. Large trip counts increase generated code size.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `arg1` | Compile-time integer | Start. If supplied alone, this is the exclusive end and the start is zero. | Required |
| `arg2` | Compile-time integer or `None` | Exclusive end. | `None` |
| `step` | Compile-time integer or `None` | Nonzero step, which may be negative. | `None` (step 1) |

## tla.scope.vector

`tla.scope.vector()`

Use `with tla.scope.vector():` to mark a regular AIV region for GM↔UB transfers, control flow, and nested SIMD regions. It takes no arguments, has no `as` binding, and produces no standalone return value. For example, use `tla.load_gm_to_ub(tla.view(input_ptr, (64,)), tile_ub)` inside it.

## tla.scope.simd

`tla.scope.simd()`

Use `with tla.scope.simd():` to mark an AIV SIMD vector function (VF). The compiler can outline it as a separate vector function. A Vector-only kernel may use it independently or inside `tla.scope.vector()`. It takes no arguments, has no `as` binding, and produces no standalone return value.

```python
with tla.scope.simd():
    values = tla.simd.vlds(input_ub[0])
    tla.simd.vsts(output_ub[0], values)
```

Each UB buffer in the example holds 64 contiguous float32 elements. The SIMD memory and compute APIs in this reference require a SIMD scope.

## tla.scope.cube

`tla.scope.cube()`

Use `with tla.scope.cube():` to mark an AIC region for L1/L0C allocation, GM→L1 transfers, Cube operations, and Fixpipe transfers. It takes no arguments, has no `as` binding, and produces no standalone return value. Express cross-core synchronization at the producer and consumer.

```python
with tla.scope.cube():
    tla.cube.mmad(left_l1, right_l1, accumulator_l0c, clear_accum=True)
```

The example uses populated L1 tiles `a_l1` and `b_l1` and an L0C buffer `acc_l0c` shaped for the product.
