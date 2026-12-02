# SIMD compute and conversion

Use these operations inside `tla.scope.simd()`. Operand dtypes and lane counts must meet the requirements of each operation. Multi-vector operations require matching types, including integer signedness. The operations return new register values. An optional `mask` is an int1 predicate with the same lane count as the relevant operand and defaults to all true. With the default `MODE.ZEROING`, inactive elementwise results are zero. With `MODE.MERGING`, inactive lanes depend on the operation.

The dtypes below describe ordinary Ascend 950 (RegBase) paths. The examples use same-type registers `a`, `b`, and `acc` loaded with `vlds`.

## tla.simd.vadd

`tla.simd.vadd(src0, src1, mask=None, mode=tla.simd.MODE.ZEROING)`

Computes `src0 + src1` per lane and returns a same-type vector. Ordinary types are int8/16/32, uint8/16/32, float16, bfloat16, and float32. `MERGING` also fills inactive lanes with zero. Example: `result = tla.simd.vadd(a, b)`.

## tla.simd.vsub

`tla.simd.vsub(lhs, rhs, mask=None, mode=tla.simd.MODE.ZEROING)`

Subtracts `rhs` from `lhs` per lane and returns a same-type vector. Supports int8/16/32, uint8/16/32, float16, bfloat16, and float32. Integer results wrap at the element width. `MERGING` also fills inactive lanes with zero. Example: `result = tla.simd.vsub(a, b)`.

## tla.simd.vmul

`tla.simd.vmul(lhs, rhs, mask=None, mode=tla.simd.MODE.ZEROING)`

Multiplies the operand values per lane and returns a same-type vector. Supports int8/16/32, uint8/16/32, float16, bfloat16, and float32. Integer results wrap at the element width. `MERGING` also fills inactive lanes with zero. Example: `result = tla.simd.vmul(a, b)`.

## tla.simd.vmula

`tla.simd.vmula(acc, src0, src1, mask=None, mode=tla.simd.MODE.ZEROING)`

Computes `acc + src0 * src1` per lane and returns a same-type vector. Ordinary types are int16, uint16, int32, uint32, float16, bfloat16, and float32. `MERGING` takes inactive lanes from `acc`. Example: `result = tla.simd.vmula(acc, a, b, mask=mask, mode=tla.simd.MODE.MERGING)`.

## tla.simd.vdiv

`tla.simd.vdiv(src0, src1, mask=None, mode=tla.simd.MODE.ZEROING, precision=None)`

Divides `src0` by `src1` per lane and returns a same-type vector. Supports float16, float32, int16/32/64, and uint16/32/64. Both modes fill inactive lanes with zero. For integers, use a nonzero divisor and avoid dividing the minimum signed value by −1.

| `precision` | Implementation |
| --- | --- |
| `None`, `tla.simd.PRECISION.FTZ_TRUE` | Ordinary path, using a hardware instruction for floats. FTZ means flush-to-zero for subnormal values. |
| `tla.simd.PRECISION.EXACT`, `tla.simd.PRECISION.VDIV_0ULP_FTZ_TRUE` | High-precision 0 ULP FTZ path, for float32 only. |

For example, use `result = tla.simd.vdiv(a, b, precision=tla.simd.PRECISION.EXACT)` for float32 registers.

## tla.simd.vmax

`tla.simd.vmax(src0, src1, mask=None, mode=tla.simd.MODE.ZEROING)`

Takes the larger value per lane and returns a same-type vector. Supports int8/16/32/64, uint8/16/32/64, float16, bfloat16, and float32. Unsigned integers are compared as unsigned values. `MERGING` also fills inactive lanes with zero. Example: `result = tla.simd.vmax(a, b)`.

## tla.simd.vexp

`tla.simd.vexp(src, mask=None, mode=tla.simd.MODE.ZEROING, precision=None)`

Computes the natural exponential `exp(src)` per active lane and returns a same-type vector. Supports float16 and float32. Both supported precision settings, `None` and `tla.simd.PRECISION.FTZ_TRUE`, use the hardware SFU. `MERGING` also fills inactive lanes with zero. Example: `result = tla.simd.vexp(a)`.

## tla.simd.vdup

`tla.simd.vdup(scalar, dtype, mask=None, mode=tla.simd.MODE.ZEROING)`

Broadcasts `scalar` to a full register of the specified `dtype`. `scalar` can be a compile-time number or a rank-zero Triton scalar. Integer constants must fit the target type. `dtype` accepts a compile-time Triton dtype or recognized type name. Supports int8/16/32, uint8/16/32, float8e4nv, float16, bfloat16, and float32. The `mask` matches the output register width, and `MERGING` also fills inactive lanes with zero. Example: `ones = tla.simd.vdup(1.0, tl.float32)`.

## tla.simd.vdupv

`tla.simd.vdupv(src, mask=None, pos=tla.simd.POS.LOWEST, mode=tla.simd.MODE.ZEROING)`

Broadcasts one lane of `src` and returns a same-type vector. `pos` selects `POS.LOWEST` (lane 0, the default) or `POS.HIGHEST` (last lane). Supports the `vdup` types plus int64 and uint64. The `mask` controls output lanes, and `MERGING` also fills inactive lanes with zero. Example: `result = tla.simd.vdupv(a, pos=tla.simd.POS.HIGHEST)`.

## tla.simd.vcadd

`tla.simd.vcadd(src, mask=None, mode=tla.simd.MODE.ZEROING)`

Sums all active lanes into lane 0 of a same-type vector and zeroes the remaining lanes. The confirmed types are 64-lane int32 and float32. `mode` supports only `ZEROING`. Floating-point addition follows the hardware reduction order. For example, use `summed = tla.simd.vcadd(a)` and `vsts(..., dist="ONEPT_B32")` to store lane 0.

## tla.simd.vcmax

`tla.simd.vcmax(src, mask=None, mode=tla.simd.MODE.ZEROING)`

Places the maximum active value in lane 0 of a same-type result. Read only lane 0 as the reduction result. Supports int8/16/32, uint8/16/32, float16, bfloat16, and float32. `mode` supports only `ZEROING`. Example: `largest = tla.simd.vcmax(a, mask=mask)`.

## tla.simd.vcmp

`tla.simd.vcmp(src0, src1, mask=None, op=tla.simd.CMP.EQ)`

Compares two same-type vectors per lane and returns a same-lane-count int1 predicate. Inactive lanes return false. Supports int8/16/32/64, uint8/16/32/64, float16, bfloat16, and float32. `op` accepts `CMP.EQ`, `NE`, `GT`, `GE`, `LT`, and `LE`. Ordered comparisons follow input signedness. The explicit unsigned forms `UGT`, `UGE`, `ULT`, and `ULE` apply to integers only. Example: `greater = tla.simd.vcmp(a, b, op=tla.simd.CMP.GT)`.

## tla.simd.vsel

`tla.simd.vsel(mask, true_val, false_val)`

Selects `true_val` on true lanes and `false_val` on false lanes. The required int1 `mask` must match the lane count of both value vectors. Both values and the result have the same type. Supports int1 and the data vector types listed in {doc}`simd-memory`. Example: `result = tla.simd.vsel(greater, a, b)`.

## tla.simd.vdintlv

`tla.simd.vdintlv(src1, src2)`

Logically concatenates two same-type registers and returns vectors of their even and odd positions as `(even, odd)`. Each result has the same type as the inputs. Supports int8/16/32, uint8/16/32, float8e4nv, float8e5, float16, bfloat16, and float32. For example, `even, odd = tla.simd.vdintlv(a, b)` gives `[a0, a2, ... , b0, b2, ...]` and `[a1, a3, ... , b1, b3, ...]`.

## tla.simd.vcvt

`tla.simd.vcvt(src, target_dtype, mask=None, round=tla.simd.ROUND.R, sat=True, part=tla.simd.PART.EVEN, mode=tla.simd.MODE.ZEROING)`

Converts elements of `src` to the compile-time Triton `target_dtype`. Returns a full register of 256, 128, or 64 lanes for 8-, 16-, or 32-bit results. The `mask` matches the **source** lane count. `mode` supports only `ZEROING`, and unwritten result lanes are zero.

`part` selects even or odd slots for width-changing conversions. For float16→float32, read source lane `2*i` or `2*i+1`. For float32→float16, write source lane `i` to result lane `2*i` or `2*i+1`. `sat` selects saturation where it applies. Floating-point to integer conversion rounds before applying the range behavior selected by `sat`. With `sat=False`, overflow does not have a guaranteed wraparound behavior.

| Source dtype | Target dtype | Effective arguments | Supported rounding modes |
| --- | --- | --- | --- |
| float16, bfloat16 | float32 | `part` | Use the default |
| float32 | float16 | `round`, `sat`, `part` | R, A, F, C, Z, O |
| float32 | bfloat16 | `round`, `sat`, `part` | R, A, F, C, Z |
| int8, uint8 | float16 | `part` | Use the default |
| int16 | float16 | `round` | R, A, F, C, Z |
| int16 | float32 | `part` | Use the default |
| int32 | float32 | `round` | R, A, F, C, Z |
| float16 | int8, uint8 | `round`, `sat`, `part` | R, A, F, C, Z |
| float16 | int16 | `round`, `sat` | R, A, F, C, Z |
| float16 | int32 | `round`, `part` | R, A, F, C, Z |
| bfloat16 | int32 | `round`, `sat`, `part` | R, A, F, C, Z |
| float32 | int16 | `round`, `sat`, `part` | R, A, F, C, Z |
| float32 | int32 | `round`, `sat` | R, A, F, C, Z |

Keep the default for arguments that have no effect for a type pair. The exact lane mapping for uint8 and float16 conversions requires target verification. The table excludes FP8, 64-bit types, and integer-to-integer conversions.

| `tla.simd.ROUND` | Rounding behavior |
| --- | --- |
| `R` | To nearest, ties to even |
| `A` | To nearest, ties away from zero |
| `F` | Toward negative infinity |
| `C` | Toward positive infinity |
| `Z` | Toward zero |
| `O` | Preserve exact values. Otherwise truncate toward zero and set the low bit of the retained significand. |

`ROUND.O` specifies rounding and `PART.ODD` selects lane slots. For example, `result = tla.simd.vcvt(a, tl.float16, part=tla.simd.PART.ODD)` writes converted float32 values into the odd lanes of the FP16 result.
