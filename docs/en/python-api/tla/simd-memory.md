# SIMD memory and predicates

Use these operations inside `tla.scope.simd()`. Full registers have 256, 128, or 64 lanes for 8-, 16-, or 32-bit elements. Operations supporting 64-bit integers use 64 lanes (4096 bits). `buf[i, ...]` identifies a starting element. When passing a buffer directly, supply one element index per dimension. Contiguous accesses use physical addresses from that starting point, so the caller must reserve enough storage.

| Width | Typical memory dtypes |
| --- | --- |
| 8 bits | int8, uint8, float8e4nv (E4M3FN), float8e5 (E5M2) |
| 16 bits | int16, uint16, float16, bfloat16 |
| 32 bits | int32, uint32, float32 |
| 64 bits | int64, uint64 |

## tla.simd.vlds

`tla.simd.vlds(ptr, offsets=None, *, dist=tla.simd.LOAD_DIST.NORM, elem=None)`

Returns a full `tla.vector` register. `ptr` is either a UB buffer or `buf[i, ...]`. Omit `offsets` for the indexed form. `elem` is the result dtype and defaults to the buffer dtype. The distributions below are covered in this reference. The `B8`, `B16`, `B32`, or `B64` suffix must match the element width.

| `dist` | Read behavior | Required start alignment |
| --- | --- | --- |
| `LOAD_DIST.NORM` (default) | Reads a full contiguous register, potentially crossing logical row boundaries | 32 bytes |
| `LOAD_DIST.BRC_B8` / `BRC_B16` / `BRC_B32` / `BRC_B64` | Reads one element and broadcasts it to every lane | Element size |

`vlds` has no mask. Reserve enough space for a full read when using `NORM` on tail data. For example, `values = tla.simd.vlds(ub[0])` reads one register from a contiguous 64-element float32 UB buffer.

## tla.simd.vsts

`tla.simd.vsts(ptr, offsets_or_val, val=None, *, dist=None, mask=None)`

Stores a register into a same-dtype UB buffer and returns `None`. Use `vsts(buf[i, ...], values)` or `vsts(buf, [i, ...], values)`. Use compile-time strings for the distributions below in this version. `dist=None` selects `"NORM_B32"` regardless of dtype. Specify the distribution for other widths.

| `dist` | Write behavior | Required start alignment |
| --- | --- | --- |
| `"NORM_B8"` / `"NORM_B16"` / `"NORM_B32"` / `"NORM_B64"` | Writes contiguous elements. The destination must hold the full vector. A same-lane-count int1 `mask` writes true lanes and leaves false lanes untouched in memory. `None` writes all lanes. | 32 bytes |
| `"ONEPT_B8"` / `"ONEPT_B16"` / `"ONEPT_B32"` / `"ONEPT_B64"` | Writes only lane 0. Keep `mask=None`. | Element size |

For example, `tla.simd.vsts(out_ub[0], values, dist="NORM_B16")` writes an FP16 vector.

## tla.simd.vsstb

`tla.simd.vsstb(src, dst, stride, mask=None, update=False)`

Writes `src` in 32-byte blocks to a same-dtype, two-dimensional UB `dst` and returns `None`. Pass the full buffer to start at `[0, 0]` or pass `buf[row, col]`. The 8-, 16-, and 32-bit types in the table above are supported. Block `k` starts `k * stride` elements after the destination start. `stride` is a positive compile-time integer and a multiple of `32 // sizeof(dtype)`, with a block count in `1..65535`. A same-lane-count int1 `mask` selects which lanes to write and defaults to all true. `update` supports only compile-time `False`.

For example, `tla.simd.vsstb(values, out_ub[0, 0], 16)` writes an FP16 vector in consecutive 32-byte blocks.

## tla.simd.pset

`tla.simd.pset(elem_width, dist=tla.simd.PAT.ALL)`

Returns an int1 predicate vector. The compile-time `elem_width` can be `8`, `16`, `32`, or `64`, yielding 256, 128, 64, or 32 lanes respectively. Select a `tla.simd.PAT` pattern for `dist`.

| Pattern | Active lanes |
| --- | --- |
| `ALL`, `ALLF` | All true, all false |
| `VL1`, `VL2`, `VL3`, `VL4`, `VL8`, `VL16`, `VL32`, `VL64`, `VL128` | Prefix of the specified length, which must fit the predicate width |
| `H`, `Q` | First half, first quarter |
| `M3`, `M4` | Periodic patterns of the target instruction. For example, `M4` selects lanes `0, 4, 8, …, 60` of a 64-lane predicate. |

For example, `tla.simd.pset(32, tla.simd.PAT.VL32)` creates a 64-lane mask with its first 32 lanes true. Use `pset(32, ...)` to match the lane count of a 64-lane int64 or uint64 vector.
