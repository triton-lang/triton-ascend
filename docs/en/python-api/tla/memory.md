# Memory and data movement

The DMA restrictions below apply to Ascend 950 (RegBase). Buffer shapes, strides, and offsets are expressed in elements. Convert to bytes when checking alignment and capacity.

## tla.alloc

`tla.alloc(shape, dtype, space=None)`

Allocates a contiguous row-major on-chip buffer and returns a `tla.buffer`. `shape` is a nonempty tuple or list of positive compile-time integers. `dtype` is a compile-time Triton dtype whose available values depend on the address space and subsequent operations. `space` is a compile-time `tla.AddressSpace` or corresponding string and defaults to UB. This reference covers allocation in UB, L1, and L0C. Initialize the buffer before reading it and allocate L1 and L0C buffers in a Cube scope. The host supplies GM, which the kernel wraps with `tla.view`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `shape` | Tuple or list of compile-time integers | Nonempty. Every extent is positive and expressed in elements. | Required |
| `dtype` | Compile-time Triton dtype | Integer or floating-point type that can be stored in a buffer. It must satisfy memory planning and the subsequent operation. | Required |
| `space` | Compile-time `tla.AddressSpace`, string, or `None` | UB, L1, or L0C. `None` selects UB. | `None` |

For example, `tile_ub = tla.alloc((16, 16), tl.float16, space="ub")`.

## tla.view

`tla.view(src, shape, strides=None, offsets=None)`

Wraps a scalar GM pointer `src` as a `tla.buffer` and inherits its byte-addressable integer or floating-point element type. `shape` is a nonempty tuple or list of positive compile-time integers. `strides` has one positive compile-time integer per dimension and defaults to row-major. `offsets` has one compile-time integer or runtime integer scalar per dimension and defaults to zeros. The effective pointer is offset by `sum(offsets[i] * strides[i])` using signed 64-bit element indices. The caller must keep accesses within the actual allocation.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src` | Scalar Triton pointer | GM kernel pointer with byte-addressable integer or floating-point elements. | Required |
| `shape` | Tuple or list of compile-time integers | Nonempty, with positive extents. | Required |
| `strides` | Tuple or list of compile-time integers, or `None` | Positive element strides, one per dimension. `None` selects row-major strides. | `None` |
| `offsets` | Tuple of compile-time integers or integer scalars, or `None` | Starting indices in elements, one per dimension. `None` selects zero offsets. | `None` |

For example, `tla.view(input_ptr, (16, 32), strides=(64, 1), offsets=(row_offset, 0))` creates a matrix tile with a row pitch.

## tla.subview

`tla.subview(src, offsets, sizes, strides=None)`

Slices a `tla.buffer` in GM, UB, L1, or L0C without changing rank. The returned `tla.buffer` shares storage and retains the source address space and dtype. `sizes` specifies extents and `strides` specifies relative steps. Both take sequences of positive compile-time integers, and relative strides default to one. Each result stride is the source stride times the corresponding relative stride. `offsets` specifies the starting indices as compile-time integers or runtime integer scalars. All three sequences must match the source rank. Statically out-of-bounds slices are rejected, and the caller must validate dynamic offsets.

**IR**. `memref.subview`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src` | `tla.buffer` | Source in GM, UB, L1, or L0C. | Required |
| `offsets` | Tuple of compile-time integers or integer scalars | Starting logical indices in elements, relative to the source view. | Required |
| `sizes` | Tuple or list of compile-time integers | Nonempty, positive extents in elements. | Required |
| `strides` | Tuple or list of compile-time integers, or `None` | Positive relative steps. `None` selects a step of one on each axis. | `None` |

For example, `valid_ub = tla.subview(padded_ub, (0, 0), (2, 30))` selects 30 elements per row of a `(2, 32)` allocation.

## tla.reshape

`tla.reshape(src, shape)`

Returns a new `tla.buffer` view that shares storage and inherits dtype, address space, and offset. The source must have a static shape and contiguous row-major strides. `shape` is a sequence of positive compile-time integers with the same total number of elements as the source. The source offset may be nonzero or dynamic.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src` | `tla.buffer` | Statically shaped, with contiguous row-major strides. A nonzero or runtime offset is allowed and preserved. | Required |
| `shape` | Tuple or list of compile-time integers | Nonempty, positive extents with the same element count as the source. | Required |

For example, `flat_ub = tla.reshape(tile_ub, (256,))` flattens a contiguous `(16, 16)` buffer.

## tla.load_scalar

`tla.load_scalar(buf, *, bypass_dcache=True)`

Returns the only element of a GM or UB `tla.buffer` as a Triton scalar of the same dtype. Each buffer extent must be 1 at compile time. Supports int8/16/32/64, uint8/16/32/64, float16, bfloat16, float32, and float64. Call outside the SIMD VF and ensure dynamic offsets stay in bounds. For cross-core or cross-pipeline handoffs, ensure the write has completed and the data is visible.

**IR**. `memref.load`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `buf` | `tla.buffer` | One element in GM or UB. Every extent is 1 at compile time. | Required |
| `bypass_dcache` | Compile-time bool, keyword-only | On A5, `True` requests bypassing the Scalar DCache for GM scalar reads. `False` uses the cache. UB reads use ordinary scalar memory access and ignore this parameter. | `True` |

For example, `element_value = tla.load_scalar(tla.view(input_ptr, (1,), offsets=(element_index,)))`.

ScatterBlockUpdate can read an int32 destination index from a tile already in UB. After the DMA transfer completes, select one element outside the SIMD scope. Here `ids` holds 128 entries and the index at offset 64 selects the output row.

```python
tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 0)
tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.S, 0)
row = tla.load_scalar(tla.subview(ids, (64,), (1,)))
```

(tla-load-gm-to-ub)=

## tla.load_gm_to_ub

`tla.load_gm_to_ub(src, dst, params=None)`

Copies `src` (GM) to `dst` (UB) in a Vector scope outside a vector function, updates the destination, and returns `None`. Both operands are buffers of the same rank, logical shape, and dtype. This transfer excludes float64. The effective GM address must be aligned to the element size and the effective UB address to 32 bytes.

**IR**. `hivm.hir.load`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src` | `tla.buffer` | GM. Align the effective address to the element size. Match the destination rank, shape, and dtype, excluding float64. | Required |
| `dst` | `tla.buffer` | UB. Align the effective address to 32 bytes and reserve padding as described below. | Required |
| `params` | Compile-time `tla.LoadGM2UBParams` or `None` | `None` uses the default configuration. | `None` |
| `params.l2_cache_ctrl` | `tla.LoadL2CachePolicy` or `None` | `NORMAL_FV` evicts first. `NORMAL_LV` retains data longer. | `None` (`NORMAL_FV`) |

Reserve padding based on the UB layout for both directions of GM↔UB transfer. For contiguous 1-D data or tightly packed 2-D rows, allocate at least the valid byte count rounded up to 32 bytes from the view start. For 2-D data with gaps between rows, each UB row must be contiguous and the pitch must fit a row and be a multiple of 32 bytes. Reserve a full pitch for the last row as well. GM-to-UB transfer can write padding bytes. Pass only the valid-data view to `dst`. For pitched allocations, select that region with `tla.subview`.

```python
with tla.scope.vector():
    padded_ub = tla.alloc((2, 32), tl.float32)
    valid_ub = tla.subview(padded_ub, (0, 0), (2, 30))
    load_params: tl.constexpr = tla.LoadGM2UBParams(l2_cache_ctrl=tla.LoadL2CachePolicy.NORMAL_LV)
    tla.load_gm_to_ub(tla.view(input_ptr, (2, 30)), valid_ub, load_params)
```

`input_ptr` points to 60 contiguous float32 elements. Each UB row reserves eight bytes of padding.

Choose the policy independently for each input. For example, an Exp input read once can use `NOTALLOC_KEEP` (load mode 4) to skip allocation and retain existing lines. A SwiGLU kernel can use `NOTALLOC_CLEAN` (load mode 5) for both input halves to skip allocation and mark existing lines clean. These settings leave the output store policy unchanged.

```python
keep: tl.constexpr = tla.LoadGM2UBParams(l2_cache_ctrl=tla.LoadL2CachePolicy.NOTALLOC_KEEP)
stream: tl.constexpr = tla.LoadGM2UBParams(l2_cache_ctrl=tla.LoadL2CachePolicy.NOTALLOC_CLEAN)
tla.load_gm_to_ub(exp_input, exp_tile, keep)
tla.load_gm_to_ub(gate_input, gate_tile, stream)
tla.load_gm_to_ub(value_input, value_tile, stream)
```

## tla.store_ub_to_gm

`tla.store_ub_to_gm(src, dst)`

Writes `src` (UB) to `dst` (GM), updates the destination in place, and returns `None`. Call within `tla.scope.vector()`, outside a vector function.

**IR**. `hivm.hir.store`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src` | `tla.buffer` | UB. Align the effective start address to 32 bytes. Match the destination dtype, excluding float64. | Required |
| `dst` | `tla.buffer` | GM. Align the effective start address to the element size. Match the source rank, logical shape, and dtype. | Required |

Use the start address and layout of `src` when applying the {ref}`UB capacity and row pitch rules <tla-load-gm-to-ub>`.

For example, `tla.store_ub_to_gm(valid_ub, tla.view(output_ptr, (2, 30)))` writes the valid elements from the previous example to a contiguous GM output.

## tla.load_gm_to_l1

`tla.load_gm_to_l1(src, dst, params=None)`

Converts a two-dimensional GM matrix from ND to NZ in a Cube scope, writes the L1 destination, and returns `None`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src` | `tla.buffer` | GM ND tile `(M, N)` with a contiguous last axis and row pitch of at least `N`. Use float16, bfloat16, or float32. For float32, align the effective address, row pitch, and row width to 32 bytes. | Required |
| `dst` | `tla.buffer` | Contiguous L1 NZ tile `(N // C, M // 16, 16, C)` of the same dtype, where `C = 32 // sizeof(dtype)`. Align the effective address to 32 bytes for float32. | Required |
| `params` | Compile-time `tla.LoadGM2L1Params` or `None` | `None` uses the default configuration. | `None` |
| `params.l2_cache_ctrl` | Compile-time integer or `None` | Supported native MTE2 mode `0..4`. A supplied value is passed through. | `None` (backend mode 0) |
| `params.mode` | `tla.LoadGM2L1Mode` | `ENABLE_ND2NZ` converts ND to NZ. | `ENABLE_ND2NZ` |

`M` and `N` must be positive, at most 65535, and multiples of 16 and `C` respectively. The largest `M` is 65520. The largest `N` is `(65535 // C) * C`. Transfers cover complete blocks without padding for a partial tile. The access range and byte count must fit the backing allocation and available L1 capacity. Wait for the previous consumer to finish before reusing L1 storage.

```python
with tla.scope.cube():
    matrix_l1 = tla.alloc((2, 1, 16, 16), tl.float16, space="l1")
    tla.load_gm_to_l1(tla.view(input_ptr, (16, 32)), matrix_l1)
```

## tla.copy_ub_to_l1

`tla.copy_ub_to_l1(src, dst)`

Copies `src` (UB) to `dst` (L1) in a Vector scope, updates the destination, and returns `None`. The buffers must have matching dtypes, compatible physical layouts, and contiguous last dimensions. Supports float16, bfloat16, and float32. Align effective start addresses including view offsets, row widths, and row pitches to 32 bytes. The copy preserves element order and provides no padding for unaligned data.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src` | `tla.buffer` | UB. The last dimension is contiguous. Use float16, bfloat16, or float32. | Required |
| `dst` | `tla.buffer` | L1. Match the source dtype and physical layout. Both buffers must meet the address, row width, and row pitch limits below. | Required |

Let `A = 32 // sizeof(dtype)`. For a pitched 2-D transfer, the row count is at most 8189 and row pitches must be at least the row length and at most `(65535 // A) * A` elements. The row width and pitch must both be multiples of `A`, such as 16 elements for float16 or 8 for float32. Account for pitch in each buffer's access span and keep it within the actual allocation and available UB/L1 capacity. When multiple AIVs write to shared L1, their destination ranges must be disjoint. Synchronize before AIC reads the data.

For example, call `tla.copy_ub_to_l1(input_ub, output_l1)` inside `with tla.scope.vector():`. For a complete handoff, see {doc}`cube`.
