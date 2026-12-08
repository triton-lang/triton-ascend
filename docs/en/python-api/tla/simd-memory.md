# SIMD memory and predicates

Call these APIs inside `tla.scope.simd()`. Full registers have 256, 128, or 64 lanes for 8-, 16-, or 32-bit elements. The spec uses 64 lanes for 64-bit integer data. Full-register loads and stores for 64-bit elements still require target verification.

## `tla.simd.vlds`

`tla.simd.vlds(ptr, offsets=None, *, dist=tla.simd.LOAD_DIST.NORM, elem=None)`

Returns one `tla.vector` register without updating the address.

**IR**. `ave.hir.vload`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `ptr` | `tla.buffer` or `buffer_access` | UB start address. int8/16/32/64, uint8/16/32/64, float8e4nv (E4M3FN), float8e5 (E5M2), float16, bfloat16, or float32. | Required |
| `offsets` | Sequence of compile-time integers or integer scalars, or `None` | One element index per dimension. Supply these for a raw buffer and omit them for `buf[i, ...]`. | `None` |
| `dist` | Compile-time `tla.simd.LOAD_DIST` | `NORM`, `BRC_B8`, `BRC_B16`, `BRC_B32`, or `BRC_B64`. The suffix must match the element width. | `LOAD_DIST.NORM` |
| `elem` | Compile-time Triton dtype or `None` | Matches the buffer dtype. `None` uses that dtype. | `None` |

| `dist` | Read behavior | Required start alignment |
| --- | --- | --- |
| `LOAD_DIST.NORM` (default) | Reads a full contiguous register, potentially crossing logical row boundaries | 32 bytes |
| `LOAD_DIST.BRC_B8` / `BRC_B16` / `BRC_B32` / `BRC_B64` | Reads one element and broadcasts it to every lane | Element size |

`vlds` has no mask. Reserve enough space for a full read when using `NORM` on tail data. For example, `values = tla.simd.vlds(input_ub[0])` reads one register from a contiguous 64-element float32 UB buffer.

## `tla.simd.vsts`

`tla.simd.vsts(ptr, offsets_or_val, val=None, *, dist=None, mask=None)`

Stores a register into a same-dtype UB buffer and returns `None`. Use `vsts(buf[i, ...], values)` or `vsts(buf, [i, ...], values)`.

**IR**. `ave.hir.masked_store`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `ptr` | `tla.buffer` or `buffer_access` | UB start address. Match the value dtype. int8/16/32/64, uint8/16/32/64, float8e4nv (E4M3FN), float8e5 (E5M2), float16, bfloat16, or float32. | Required |
| `offsets_or_val` | Integer index sequence or `tla.vector` | For `buf[i, ...]`, this is the vector to store. Otherwise, provide one element index per dimension. | Required |
| `val` | `tla.vector` or `None` | Required when passing the buffer and explicit offsets. Match the buffer dtype. | `None` |
| `dist` | Compile-time `tla.simd.STORE_DIST` or `None` | Use one of the `NORM_B*` or `ONEPT_B*` distributions in the table below. The suffix must match the value dtype. | `None` (`NORM_B32`) |
| `mask` | `tla.vector` or `None` | For normal stores, an int1 predicate matching the value lane count. False lanes retain their memory values. Use `None` to write every lane, and for single-lane stores. | `None` |

| `dist` | Write behavior | Required start alignment |
| --- | --- | --- |
| `NORM_B8` / `NORM_B16` / `NORM_B32` / `NORM_B64` | Writes contiguous elements. The destination must hold the full vector. A same-lane-count int1 `mask` writes true lanes and leaves false lanes untouched in memory. `None` writes all lanes. | 32 bytes |
| `ONEPT_B8` / `ONEPT_B16` / `ONEPT_B32` / `ONEPT_B64` | Writes only lane 0. Keep `mask=None`. | Element size |

For example, `tla.simd.vsts(out_ub[0], values, dist="NORM_B16")` writes an FP16 vector.

### Current implementation of `tla.simd.vsts`

Supply `dist` as a compile-time string, such as `"NORM_B32"`.

## `tla.simd.vsstb`

`tla.simd.vsstb(src, dst, stride, mask=None, update=False)`

Writes `src` in 32-byte blocks to a same-dtype, two-dimensional UB `dst` and returns `None`. Pass the full buffer to start at `[0, 0]` or pass `buf[row, col]`. Block `k` starts `k * stride` elements after the destination start.

**IR**. `ave.hir.store_with_stride`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src` | `tla.vector` | Values to store. int8/16/32, uint8/16/32, float8e4nv (E4M3FN), float8e5 (E5M2), float16, bfloat16, or float32. | Required |
| `dst` | `tla.buffer` or `buffer_access` | A 2-D UB buffer or indexed address in one. The dtype must match `src`. | Required |
| `stride` | Compile-time integer | Element distance between 32-byte blocks. Must be a multiple of `32 // sizeof(dtype)` and encode a distance of `1..65535` blocks. | Required |
| `mask` | `tla.vector` or `None` | Int1 predicate with the same lane count as `src`. `None` enables all lanes. | `None` |
| `update` | Compile-time bool | Only `False`. `True` raises `NotImplementedError`. | `False` |

For example, `tla.simd.vsstb(values, out_ub[0, 0], 16)` writes an FP16 vector in consecutive 32-byte blocks.

## `tla.simd.pset`

`tla.simd.pset(elem_width, dist=tla.simd.PAT.ALL)`

Returns an int1 predicate vector in the specified pattern.

**IR**. `ave.hir.pge`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `elem_width` | Compile-time integer | `8`, `16`, `32`, or `64`, yielding 256, 128, 64, or 32 int1 lanes respectively. | Required |
| `dist` | Compile-time `tla.simd.PAT` | One of the pattern members listed below, valid for the predicate width. | `PAT.ALL` |

| Pattern | Active lanes |
| --- | --- |
| `ALL`, `ALLF` | All true, all false |
| `VL1`, `VL2`, `VL3`, `VL4`, `VL8`, `VL16`, `VL32`, `VL64`, `VL128` | Prefix of the specified length, which must fit the predicate width |
| `H`, `Q` | First half, first quarter |
| `M3`, `M4` | Periodic patterns of the target instruction. For example, `M4` selects lanes `0, 4, 8, …, 60` of a 64-lane predicate. |

For example, `tla.simd.pset(32, tla.simd.PAT.VL32)` creates a 64-lane mask with its first 32 lanes true. Use `pset(32, ...)` to match the lane count of a 64-lane int64 or uint64 vector.
