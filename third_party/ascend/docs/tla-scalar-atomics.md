# TLA scalar atomics: contract and agent guidance

Use `atomic_cas`, `atomic_xchg`, `atomic_add`, `atomic_max`, or `atomic_min`
on Ascend950 GM `int32`, `uint32`, `int64`, `uint64`, or `float32` elements.
Each call returns the old value. CAS compares bits, including NaNs and signed
zero. Atomicity is per addressed element; unrelated memory is not published
by these relaxed operations.

## What the checker rejects

TLA checks scheduling after JIT helper inlining and before handing IR to
NPU-IR. NPU-IR verifies operation types, memory space and hardware legality;
it does not enforce this frontend scheduling contract on hand-written IR.

- Non-GM or non-scalar operands, unsupported types, and scalar SIMD/SIMT use.
- Ambiguous execution ownership in a MIX kernel. Put the operation, its retry
  loop and old-value consumers in one `tla.scope.cube()` or
  `tla.scope.vector()`. TLA core scopes do not export SSA values.
- `[TLA-ATOMIC-CORE]`: inconsistent core annotations or a MIX atomic outside
  the result-free core scopes emitted by TLA. This also protects the early
  core analysis; attaching a core attribute alone is not a scope.
- `[TLA-ATOMIC-PRELOAD]`: an atomic inside a loop actually being preloaded,
  including through a helper. Current preload can duplicate operations
  outside stages and reorder dependent accesses across stages.

The checks are local to the affected operation or loop. An ordinary atomic
loop and an unrelated `tla.pipeline` loop may coexist in one kernel.
Scalar-only AIV entries need no explicit scope. JIT helpers inherit their
caller's core. Ordinary loops, conditional CAS retries and dynamic GM indices
remain supported.

## What remains allowed and caller-owned

Separate Cube and Vector atomics may alias the same GM address. Do not reject
this pattern or assume Cube receives the first ticket:

~~~python
with tla.scope.cube():
    old_c = tla.atomic_add(counter, 1)
    tla.store_scalar(tla.view(cube_old, (1,)), old_c, bypass_dcache=True)
with tla.scope.vector():
    old_v = tla.atomic_add(counter_alias, 1)
    tla.store_scalar(tla.view(vector_old + tla.sub_block_id(), (1,)),
                     old_v, bypass_dcache=True)
~~~

Count actual participants, including Vector sub-blocks. To communicate an old
value across cores, use explicit shared memory and the matching synchronization,
not a direct SSA value or an extra atomic pretending to repeat the same read.

The checker does not infer dynamic aliasing, cache-line ownership, natural
alignment, or publication of unrelated data. Keep atomic state on separate
cache lines. Ordinary scalar accesses to those lines need `bypass_dcache=True`;
also mark `load_gm_to_ub` when its scalar fallback may access them. Handle
pre-existing dirty cached state with the required DCCI protocol. Leave unrelated
accesses at their normal cache policy.

## Prompt for an operator agent

> Preserve the operator's observable results and synchronization protocol.
> Give each atomic one execution core and keep its old value local to that
> core. Allow distinct atomics to share addresses; never serialize the whole
> kernel merely because addresses alias.
>
> For an atomic/preload diagnostic, first separate state management from the
> pipelined computation. Move a reservation outside the affected pipeline loop
> when legal; batch reservations only if individual interleavings and old
> values are not observable. Otherwise use an ordinary loop for that stateful
> section and retain independent compute/DMA pipelines.
>
> Use atomic_add for a pure counter increment when CAS-specific conditions are
> unnecessary. Reduce contention with semantically valid per-core aggregation.
> Do not replace atomic updates with load/store, fabricate old values, remove
> synchronization, disable all pipelining, or bypass DCache for all GM accesses
> just to pass the checker.
>
> Validate returned old values and final shared state under contention.
> For mixed CV kernels, also validate compute outputs and every participating
> sub-block. Treat passing IR checks as distinct from device correctness.
