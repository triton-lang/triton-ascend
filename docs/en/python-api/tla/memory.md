# Memory and data movement

The DMA restrictions below apply to Ascend 950 (RegBase). Buffer shapes, strides, and offsets are expressed in elements. Convert to bytes when checking alignment and capacity.

## tla.alloc

`tla.alloc(shape, dtype, space=None)`

Allocates a contiguous row-major on-chip buffer and returns a `tla.buffer`. `shape` is a nonempty tuple or list of positive compile-time integers. `dtype` is a compile-time Triton dtype whose available values depend on the address space and subsequent operations. `space` is a compile-time `tla.AddressSpace` or corresponding string and defaults to UB. This reference covers allocation in UB, L1, and L0C. Initialize the buffer before reading it and allocate L1 and L0C buffers in a Cube scope. The host supplies GM, which the kernel wraps with `tla.view`.

Example: `tile = tla.alloc((16, 16), tl.float16, space="ub")`.

## tla.view

`tla.view(src, shape, strides=None, offsets=None)`

Wraps a scalar GM pointer `src` as a `tla.buffer` and inherits its byte-addressable integer or floating-point element type. `shape` is a sequence of positive compile-time integers. `strides` has one positive compile-time integer per dimension and defaults to row-major. `offsets` has one compile-time integer or runtime integer scalar per dimension and defaults to zeros. The effective pointer is offset by `sum(offsets[i] * strides[i])` elements. The caller must keep accesses within the actual allocation.

Example: `tla.view(X, (16, 32), strides=(64, 1), offsets=(row, 0))` creates a matrix tile with a row pitch.

## tla.subview

`tla.subview(src, offsets, sizes, strides=None)`

Slices a GM or on-chip `tla.buffer` without changing rank. The returned `tla.buffer` shares storage and retains the source address space and dtype. `sizes` specifies extents and `strides` specifies relative steps. Both take sequences of positive compile-time integers, and relative strides default to one. Each result stride is the source stride times the corresponding relative stride. `offsets` specifies the starting indices as compile-time integers or runtime integer scalars. Statically out-of-bounds slices are rejected, and the caller must validate dynamic offsets.

Example: `tile = tla.subview(ub, (0, 0), (2, 30))` selects 30 elements per row of a `(2, 32)` allocation.

## tla.reshape

`tla.reshape(src, shape)`

Returns a new `tla.buffer` view that shares storage and inherits dtype, address space, and offset. The source must have a static shape and contiguous row-major strides. `shape` is a sequence of positive compile-time integers with the same total number of elements as the source. The source offset may be nonzero or dynamic.

Example: `flat = tla.reshape(tile, (256,))` flattens a contiguous `(16, 16)` buffer.

## tla.load_scalar

`tla.load_scalar(buf)`

Returns the only element of a GM or UB `tla.buffer` as a Triton scalar of the same dtype. Each buffer extent must be 1 at compile time. Supports int8/16/32/64, uint8/16/32/64, float16, bfloat16, float32, and float64. Call outside the SIMD VF and ensure dynamic offsets stay in bounds.

Example: `value = tla.load_scalar(tla.view(X, (1,), offsets=(index,)))`.

## tla.load_gm_to_ub

`tla.load_gm_to_ub(src, dst, params=None)`

Copies `src` (GM) to `dst` (UB) in a Vector scope outside a SIMD VF, updates the destination, and returns `None`. Both operands are buffers of the same rank, logical shape, and dtype. This transfer excludes float64. The effective GM address must be aligned to the element size and the effective UB address to 32 bytes. `params` is a compile-time `tla.LoadGM2UBParams` or `None`. The `l2_cache_ctrl` field defaults to `None`, equivalent to `tla.L2CachePolicy.NORMAL_FV` (evict first). Use `NORMAL_LV` to retain data longer.

Reserve padding based on the UB layout for both directions of GM↔UB transfer. For contiguous 1-D data or tightly packed 2-D rows, allocate at least the valid byte count rounded up to 32 bytes from the view start. For 2-D data with gaps between rows, each UB row must be contiguous and the pitch must fit a row and be a multiple of 32 bytes. Reserve a full pitch for the last row as well. GM-to-UB transfer can write padding bytes.

```python
with tla.scope.vector():
    ub = tla.alloc((2, 32), tl.float32)
    valid = tla.subview(ub, (0, 0), (2, 30))
    cache: tla.constexpr = tla.LoadGM2UBParams(l2_cache_ctrl=tla.L2CachePolicy.NORMAL_LV)
    tla.load_gm_to_ub(tla.view(X, (2, 30)), valid, cache)
```

`X` points to 60 contiguous float32 elements. Each UB row reserves eight bytes of padding.

## tla.store_ub_to_gm

`tla.store_ub_to_gm(src, dst)`

Writes `src` (UB) to `dst` (GM) in a Vector scope outside a SIMD VF and returns `None`. Both buffers must have the same rank, logical shape, and dtype. This transfer excludes float64. Align the UB start to 32 bytes and the GM start to the element size. The UB capacity and pitch rules are the same as for `load_gm_to_ub`.

Example: `tla.store_ub_to_gm(valid, tla.view(Y, (2, 30)))` writes the valid elements from the previous example to a contiguous GM output.

## tla.load_gm_to_l1

`tla.load_gm_to_l1(src, dst, params=None)`

Converts a two-dimensional GM matrix from ND to NZ in a Cube scope, writes the L1 destination, and returns `None`.

| Argument | Type and constraints |
| --- | --- |
| `src` | GM buffer with logical shape `(M, N)`, a contiguous last dimension, and a row pitch of at least `N`. Supports float16, bfloat16, and float32. For float32, align the effective address, pitch, and transfer width to 32 bytes. |
| `dst` | Contiguous L1 buffer of the same dtype. Its physical shape is `(N // C, M // 16, 16, C)`, where `C = 32 // sizeof(dtype)`. For float32, align the effective address to 32 bytes. |
| `params` | Compile-time `tla.LoadGM2L1Params` or `None`. `mode` defaults to `tla.LoadGM2L1Mode.ENABLE_ND2NZ` and this is the supported mode. `l2_cache_ctrl` accepts `0..4` and defaults to `None`, which selects backend mode 0. |

`M` and `N` must be positive, at most 65535, and multiples of 16 and `C` respectively. Transfers cover complete blocks. The access range and byte count must fit the backing allocation and available L1 capacity. Wait for the previous consumer to finish before reusing L1 storage.

```python
with tla.scope.cube():
    tile = tla.alloc((2, 1, 16, 16), tl.float16, space="l1")
    tla.load_gm_to_l1(tla.view(X, (16, 32)), tile)
```

## tla.copy_ub_to_l1

`tla.copy_ub_to_l1(src, dst)`

Copies `src` (UB) to `dst` (L1) in a Vector scope, updates the destination, and returns `None`. The buffers must have matching dtypes, compatible physical layouts, and contiguous last dimensions. Supports float16, bfloat16, and float32. Align effective start addresses including view offsets, row widths, and row pitches to 32 bytes. The copy preserves element order and provides no padding for unaligned data.

Let `A = 32 // sizeof(dtype)`. For a pitched 2-D transfer, the row count is at most 8189 and row pitches must be at least the row length and at most `(65535 // A) * A` elements. Account for pitch in each buffer's access span. When multiple AIVs write to shared L1, their destination ranges must be disjoint. Synchronize before AIC reads the data.

For example, call `tla.copy_ub_to_l1(src_ub, dst_l1)` inside `with tla.scope.vector():`. For a complete handoff, see {doc}`cube`.
