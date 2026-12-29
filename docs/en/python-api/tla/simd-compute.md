# SIMD compute and conversion

Call these APIs inside `tla.scope.simd()`. The types and predication requirements below follow the Ascend 950 (RegBase) spec. Vector lane counts are at most 256, 128, 64, and 64 for 8-, 16-, 32-, and supported 64-bit elements, respectively. The examples use vector registers loaded with `vlds`.

## `tla.simd.vadd`

`tla.simd.vadd(src0, src1, mask=None, mode=tla.simd.MODE.ZEROING)`

Computes `src0 + src1` per lane and returns a same-type vector. For example, `sum_values = tla.simd.vadd(left_values, right_values)`.

**IR**. `ave.hir.vadd`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src0` | `tla.vector` | First operand. int8/16/32/64, uint8/16/32/64, float16, bfloat16, or float32. Match the other data operand's dtype, including signedness, and lane count. No implicit conversion or broadcasting. | Required |
| `src1` | `tla.vector` | Second operand. int8/16/32/64, uint8/16/32/64, float16, bfloat16, or float32. Match the other data operand's dtype, including signedness, and lane count. No implicit conversion or broadcasting. | Required |
| `mask` | `tla.vector` or `None` | Int1 predicate with the same lane count as `src0`. `None` enables all lanes. | `None` |
| `mode` | Compile-time `tla.simd.MODE` | The spec defines `ZEROING` to fill unwritten lanes with zero and `MERGING` to preserve the initialized destination. | `MODE.ZEROING` |

### Current implementation of `tla.simd.vadd`

This release merges inactive lanes with zero. The 64-bit entries are spec limits. Device coverage of dtype, mask, and mode combinations remains to be verified.

## `tla.simd.vsub`

`tla.simd.vsub(lhs, rhs, mask=None, mode=tla.simd.MODE.ZEROING)`

Subtracts `rhs` from `lhs` per lane and returns a same-type vector. Integer results wrap at the element width. For example, `differences = tla.simd.vsub(left_values, right_values)`.

**IR**. `ave.hir.vsub`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `lhs` | `tla.vector` | First operand. int8/16/32/64, uint8/16/32, float16, bfloat16, or float32. Match the other data operand's dtype, including signedness, and lane count. No implicit conversion or broadcasting. | Required |
| `rhs` | `tla.vector` | Second operand. int8/16/32/64, uint8/16/32, float16, bfloat16, or float32. Match the other data operand's dtype, including signedness, and lane count. No implicit conversion or broadcasting. | Required |
| `mask` | `tla.vector` or `None` | Int1 predicate with the same lane count as `lhs`. `None` enables all lanes. | `None` |
| `mode` | Compile-time `tla.simd.MODE` | The spec defines `ZEROING` to fill unwritten lanes with zero and `MERGING` to preserve the initialized destination. | `MODE.ZEROING` |

### Current implementation of `tla.simd.vsub`

This release merges inactive lanes with zero. The 64-bit entries are spec limits. Device coverage of dtype, mask, and mode combinations remains to be verified.

## `tla.simd.vmul`

`tla.simd.vmul(lhs, rhs, mask=None, mode=tla.simd.MODE.ZEROING)`

Multiplies the operand values per lane and returns a same-type vector. Integer results wrap at the element width. For example, `products = tla.simd.vmul(left_values, right_values)`.

**IR**. `ave.hir.vmul`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `lhs` | `tla.vector` | First operand. int8/16/32/64, uint8/16/32, float16, bfloat16, or float32. Match the other data operand's dtype, including signedness, and lane count. No implicit conversion or broadcasting. | Required |
| `rhs` | `tla.vector` | Second operand. int8/16/32/64, uint8/16/32, float16, bfloat16, or float32. Match the other data operand's dtype, including signedness, and lane count. No implicit conversion or broadcasting. | Required |
| `mask` | `tla.vector` or `None` | Int1 predicate with the same lane count as `lhs`. `None` enables all lanes. | `None` |
| `mode` | Compile-time `tla.simd.MODE` | The spec defines `ZEROING` to fill unwritten lanes with zero and `MERGING` to preserve the initialized destination. | `MODE.ZEROING` |

### Current implementation of `tla.simd.vmul`

This release merges inactive lanes with zero. The 64-bit entries are spec limits. Device coverage of dtype, mask, and mode combinations remains to be verified.

## `tla.simd.vmula`

`tla.simd.vmula(acc, src0, src1, mask=None, mode=tla.simd.MODE.ZEROING)`

Computes `acc + src0 * src1` per lane and returns a same-type vector. Ordinary types are int16, uint16, int32, uint32, float16, bfloat16, and float32. `MERGING` takes inactive lanes from `acc`. For example, `accumulated_values = tla.simd.vmula(accumulator, left_values, right_values, mask=active_mask, mode=tla.simd.MODE.MERGING)`.

**IR**. `ave.hir.vmula`, `ave.hir.vsel`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `acc` | `tla.vector` | Accumulator. int16, uint16, int32, uint32, float16, bfloat16, or float32. All three values must match in dtype (including signedness) and lane count. A mismatch raises `ValueError`. | Required |
| `src0` | `tla.vector` | First multiply operand. int16, uint16, int32, uint32, float16, bfloat16, or float32. All three values must match in dtype (including signedness) and lane count. A mismatch raises `ValueError`. | Required |
| `src1` | `tla.vector` | Second multiply operand. int16, uint16, int32, uint32, float16, bfloat16, or float32. All three values must match in dtype (including signedness) and lane count. A mismatch raises `ValueError`. | Required |
| `mask` | `tla.vector` or `None` | Int1 predicate with the same lane count as `acc`. `None` enables all lanes. | `None` |
| `mode` | Compile-time `tla.simd.MODE` | `ZEROING` fills unwritten lanes with zero. `MERGING` takes those lanes from `acc`. | `MODE.ZEROING` |

## `tla.simd.vdiv`

`tla.simd.vdiv(src0, src1, mask=None, mode=tla.simd.MODE.ZEROING, precision=None)`

Divides `src0` by `src1` per lane and returns a same-type vector. Supports float16, float32, int16/32/64, and uint16/32/64. For integers, use a nonzero divisor and avoid dividing the minimum signed value by −1.

**IR**. `ave.hir.vdiv`, `ave.hir.vdivfhp`, `ave.hir.vsel`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src0` | `tla.vector` | Dividend. int16/32/64, uint16/32/64, float16, or float32. Match the other data operand's dtype, including signedness, and lane count. No implicit conversion or broadcasting. | Required |
| `src1` | `tla.vector` | Divisor. int16/32/64, uint16/32/64, float16, or float32. Match the other data operand's dtype, including signedness, and lane count. No implicit conversion or broadcasting. | Required |
| `mask` | `tla.vector` or `None` | Int1 predicate with the same lane count as `src0`. `None` enables all lanes. | `None` |
| `mode` | Compile-time `tla.simd.MODE` | The spec defines `ZEROING` to fill unwritten lanes with zero and `MERGING` to preserve the initialized destination. | `MODE.ZEROING` |
| `precision` | Compile-time `tla.simd.PRECISION` or `None` | `None` and `FTZ_TRUE` use the default path. `EXACT` and `VDIV_0ULP_FTZ_TRUE` use the high-precision float32-only path. | `None` |

| `precision` | Implementation |
| --- | --- |
| `None`, `tla.simd.PRECISION.FTZ_TRUE` | Ordinary path, using a hardware instruction for floats. FTZ means flush-to-zero for subnormal values. |
| `tla.simd.PRECISION.EXACT`, `tla.simd.PRECISION.VDIV_0ULP_FTZ_TRUE` | High-precision 0 ULP FTZ path, for float32 only. |

For example, use `quotients = tla.simd.vdiv(numerators, denominators, precision=tla.simd.PRECISION.EXACT)` for float32 registers.

### Current implementation of `tla.simd.vdiv`

This release merges inactive lanes with zero.

## `tla.simd.vmax`

`tla.simd.vmax(src0, src1, mask=None, mode=tla.simd.MODE.ZEROING)`

Takes the larger value per lane and returns a same-type vector. Unsigned integers are compared as unsigned values. For example, `max_values = tla.simd.vmax(left_values, right_values)`.

**IR**. `ave.hir.vmax`, `ave.hir.vumax`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src0` | `tla.vector` | First operand. int8/16/32/64, uint8/16/32/64, float16, bfloat16, or float32. Match the other data operand's dtype, including signedness, and lane count. No implicit conversion or broadcasting. | Required |
| `src1` | `tla.vector` | Second operand. int8/16/32/64, uint8/16/32/64, float16, bfloat16, or float32. Match the other data operand's dtype, including signedness, and lane count. No implicit conversion or broadcasting. | Required |
| `mask` | `tla.vector` or `None` | Int1 predicate with the same lane count as `src0`. `None` enables all lanes. | `None` |
| `mode` | Compile-time `tla.simd.MODE` | The spec defines `ZEROING` to fill unwritten lanes with zero and `MERGING` to preserve the initialized destination. | `MODE.ZEROING` |

### Current implementation of `tla.simd.vmax`

This release merges inactive lanes with zero.

## `tla.simd.vexp`

`tla.simd.vexp(src, mask=None, mode=tla.simd.MODE.ZEROING, precision=None)`

Computes the natural exponential `exp(src)` per active lane and returns a same-type vector. For example, `exp_values = tla.simd.vexp(input_values)`.

**IR**. `ave.hir.vexp`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src` | `tla.vector` | float16 or float32 input. | Required |
| `mask` | `tla.vector` or `None` | Int1 predicate with the same lane count as `src`. `None` enables all lanes. | `None` |
| `mode` | Compile-time `tla.simd.MODE` | The spec defines `ZEROING` to fill unwritten lanes with zero and `MERGING` to preserve the initialized destination. | `MODE.ZEROING` |
| `precision` | Compile-time `tla.simd.PRECISION` or `None` | Use `None` or `FTZ_TRUE` for the hardware SFU. The supported path flushes subnormals to zero. | `None` |

### Current implementation of `tla.simd.vexp`

This release merges inactive lanes with zero.

## `tla.simd.vdup`

`tla.simd.vdup(scalar, dtype, mask=None, mode=tla.simd.MODE.ZEROING)`

Broadcasts `scalar` to a full register of the specified `dtype`. `scalar` can be a compile-time number or a rank-zero Triton scalar. Integer constants must fit the target type. Pass a compile-time Triton dtype. The spec covers int8/16/32, uint8/16/32, float8e4nv, float16, bfloat16, and float32. The `mask` matches the output register width. For example, `ones = tla.simd.vdup(1.0, tl.float32)`.

**IR**. `ave.hir.broadcast`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `scalar` | Python `int` or `float`, or rank-0 `tl.tensor` | Value to broadcast. It must be convertible to `dtype`. Integer constants must fit the target type. | Required |
| `dtype` | Compile-time Triton dtype | int8/16/32, uint8/16/32, float8e4nv (E4M3FN), float16, bfloat16, or float32. | Required |
| `mask` | `tla.vector` or `None` | Int1 predicate with the same lane count as the returned vector. `None` enables all lanes. | `None` |
| `mode` | Compile-time `tla.simd.MODE` | The spec defines `ZEROING` to fill unwritten lanes with zero and `MERGING` to preserve the initialized destination. | `MODE.ZEROING` |

### Current implementation of `tla.simd.vdup`

This release merges inactive lanes with zero.

## `tla.simd.vdupv`

`tla.simd.vdupv(src, mask=None, pos=tla.simd.POS.LOWEST, mode=tla.simd.MODE.ZEROING)`

Broadcasts one lane of `src` and returns a same-type vector. `pos` selects `POS.LOWEST` (lane 0, the default) or `POS.HIGHEST` (last lane). For example, `broadcast_values = tla.simd.vdupv(input_values, pos=tla.simd.POS.HIGHEST)`.

**IR**. `ave.hir.vector_broadcast`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src` | `tla.vector` | Vector to broadcast from. int8/16/32/64, uint8/16/32/64, float8e4nv (E4M3FN), float16, bfloat16, or float32. | Required |
| `mask` | `tla.vector` or `None` | Int1 predicate with the same lane count as `src`. `None` enables all lanes. | `None` |
| `pos` | Compile-time `tla.simd.POS` | `LOWEST` selects the first lane. `HIGHEST` selects the last lane. | `POS.LOWEST` |
| `mode` | Compile-time `tla.simd.MODE` | The spec defines `ZEROING` to fill unwritten lanes with zero and `MERGING` to preserve the initialized destination. | `MODE.ZEROING` |

### Current implementation of `tla.simd.vdupv`

This release merges inactive lanes with zero.

## `tla.simd.vcadd`

`tla.simd.vcadd(src, mask=None, mode=tla.simd.MODE.ZEROING)`

Sums all active lanes into lane 0 of a same-type vector and zeroes the remaining lanes. The spec confirms 64-lane int32 and float32. Support on Ascend 960 (A6) still needs verification. `mode` supports only `ZEROING`. Floating-point addition follows the hardware reduction order. For example, use `lane_sum = tla.simd.vcadd(input_values)` and `vsts(..., dist="ONEPT_B32")` to store lane 0.

**IR**. `ave.hir.reduction`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src` | `tla.vector` | 64 lanes of int32 or float32. Other types are pending verification. | Required |
| `mask` | `tla.vector` or `None` | Int1 predicate with the same lane count as `src`. `None` enables all lanes. | `None` |
| `mode` | Compile-time `tla.simd.MODE` | Only `ZEROING`. The lanes other than lane 0 are zero. | `MODE.ZEROING` |

## `tla.simd.vcmax`

`tla.simd.vcmax(src, mask=None, mode=tla.simd.MODE.ZEROING)`

Places the maximum active value in lane 0 of a same-type result. Read only lane 0 as the reduction result. Supports int8/16/32, uint8/16/32, float16, bfloat16, and float32. For example, `lane_max = tla.simd.vcmax(input_values, mask=active_mask)`.

**IR**. `ave.hir.reduction`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src` | `tla.vector` | Vector to reduce. int8/16/32, uint8/16/32, float16, bfloat16, or float32. | Required |
| `mask` | `tla.vector` or `None` | Int1 predicate with the same lane count as `src`. `None` enables all lanes. | `None` |
| `mode` | Compile-time `tla.simd.MODE` | The spec defines `ZEROING` to fill unwritten lanes with zero and `MERGING` to preserve the initialized destination. Lane 0 always receives the reduction result. | `MODE.ZEROING` |

### Current implementation of `tla.simd.vcmax`

This release accepts only `MODE.ZEROING`.

## `tla.simd.vcmp`

`tla.simd.vcmp(src0, src1, mask=None, op=tla.simd.CMP.EQ)`

Compares two vectors per lane and returns an int1 predicate with the same lane count. Inactive lanes return false.

**IR**. `ave.hir.vcmp`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src0` | `tla.vector` | First operand. int8/16/32/64, uint8/16/32/64, float16, bfloat16, or float32. Match the other data operand's dtype, including signedness, and lane count. No implicit conversion or broadcasting. | Required |
| `src1` | `tla.vector` | Second operand. int8/16/32/64, uint8/16/32/64, float16, bfloat16, or float32. Match the other data operand's dtype, including signedness, and lane count. No implicit conversion or broadcasting. | Required |
| `mask` | `tla.vector` or `None` | Int1 predicate with the same lane count as `src0`. Inactive lanes return false. | `None` |
| `op` | Compile-time `tla.simd.CMP` | `EQ`, `NE`, `GT`, `GE`, `LT`, `LE`, `UGT`, `UGE`, `ULT`, or `ULE`. Ordered forms follow the dtype. The explicit unsigned forms only accept integers. | `CMP.EQ` |

For example, `greater_mask = tla.simd.vcmp(left_values, right_values, mask=active_mask, op=tla.simd.CMP.GT)`. If the first four lanes of `left_values` are `[4, 1, 4, 1]`, those of `right_values` are `[2, 2, 2, 2]`, and `active_mask` is `[true, true, false, false]`, these four result lanes are `[true, false, false, false]`.

## `tla.simd.vsel`

`tla.simd.vsel(mask, true_val, false_val)`

Selects `true_val` on true lanes and `false_val` on false lanes. The required int1 `mask` must match the lane count of both value vectors. Both values and the result have the same type. For example, `selected_values = tla.simd.vsel(greater_mask, left_values, right_values)`.

**IR**. `ave.hir.vsel`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `mask` | `tla.vector` | Int1 predicate with the same lane count as the value vectors. | Required |
| `true_val` | `tla.vector` | Values for true lanes. int1 or int8/16/32/64, uint8/16/32/64, float8e4nv (E4M3FN), float8e5 (E5M2), float16, bfloat16, or float32. Match the other data operand's dtype, including signedness, and lane count. No implicit conversion or broadcasting. | Required |
| `false_val` | `tla.vector` | Values for false lanes. int1 or int8/16/32/64, uint8/16/32/64, float8e4nv (E4M3FN), float8e5 (E5M2), float16, bfloat16, or float32. Match the other data operand's dtype, including signedness, and lane count. No implicit conversion or broadcasting. | Required |

## `tla.simd.vdintlv`

`tla.simd.vdintlv(src1, src2)`

Logically concatenates two same-type registers and returns vectors of their even and odd positions as `(even, odd)`. Each result has the same type as the inputs. Supports int8/16/32, uint8/16/32, float8e4nv, float8e5, float16, bfloat16, and float32. For example, `even_values, odd_values = tla.simd.vdintlv(first_values, second_values)` puts the even lanes from each input in `even_values` and the odd lanes in `odd_values`.

**IR**. `ave.hir.vdintlv`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src1` | `tla.vector` | First operand. int8/16/32, uint8/16/32, float8e4nv (E4M3FN), float8e5 (E5M2), float16, bfloat16, or float32. Both inputs must match in dtype (including signedness) and lane count. A mismatch raises `ValueError`. | Required |
| `src2` | `tla.vector` | Second operand. int8/16/32, uint8/16/32, float8e4nv (E4M3FN), float8e5 (E5M2), float16, bfloat16, or float32. Both inputs must match in dtype (including signedness) and lane count. A mismatch raises `ValueError`. | Required |

## `tla.simd.vtrc`

`tla.simd.vtrc(src, mask=None, mode=tla.simd.MODE.ZEROING)`

Rounds each active lane to the nearest integral float32 value. Ties go to even, so `2.5` and `3.5` become `2.0` and `4.0`. The result stays in FP32 even for values outside the int32 range.

**IR**. `ave.hir.vtrc` with `rint` rounding.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src` | `tla.vector` | One full register of 64 float32 lanes. | Required |
| `mask` | `tla.vector` or `None` | A 64-lane predicate. | All active |
| `mode` | `tla.simd.MODE` | `ZEROING` and `MERGING` both produce zero in inactive lanes. | `ZEROING` |

A floating-point GCD loop can use a rounded quotient to form a centered remainder. The example assumes exactly representable integers and nonzero divisors in active lanes.

```python
with tla.scope.simd():
    a = tla.simd.vlds(dividend[0])
    b = tla.simd.vlds(divisor[0])
    q = tla.simd.vtrc(tla.simd.vdiv(a, b))
    r = tla.simd.vabs(tla.simd.vsub(a, tla.simd.vmul(q, b)))
    tla.simd.vsts(remainder[0], r)
```

## `tla.simd.vcvt`

`tla.simd.vcvt(src, target_dtype, mask=None, round=tla.simd.ROUND.R, sat=True, part=tla.simd.PART.EVEN, mode=tla.simd.MODE.ZEROING)`

Converts elements of `src` to the compile-time Triton `target_dtype`. Returns a full register of 256, 128, or 64 lanes for 8-, 16-, or 32-bit results. The `mask` matches the **source** lane count.

**IR**. `ave.hir.vtruncf`, `ave.hir.vextf`, `ave.hir.vsitofp`, `ave.hir.vuitofp`, `ave.hir.vfptosi`, `ave.hir.vfptoui（按源、目标类型选择其一）`.

| Parameter | Type | Meaning and constraints | Default |
| --- | --- | --- | --- |
| `src` | `tla.vector` | Full input register. int8, uint8, int16, float16, bfloat16, int32, or float32, subject to the type pairs below. | Required |
| `target_dtype` | Compile-time Triton dtype | Output element type. int8, uint8, int16, float16, bfloat16, int32, or float32, subject to the type pairs below. Supply a dtype object. | Required |
| `mask` | `tla.vector` or `None` | Int1 predicate with the same lane count as the source vector. `None` enables all source lanes. A mismatched dtype or lane count raises an error. | `None` |
| `round` | Compile-time `tla.simd.ROUND` | Rounding mode selected by the source and destination type pair. `O` is limited to float32→float16. | `ROUND.R` |
| `sat` | Compile-time bool | When true, clamp out-of-range finite values where the type pair supports saturation. | `True` |
| `part` | Compile-time `tla.simd.PART` | `EVEN` or `ODD`. Applies only to the type pairs marked below. | `PART.EVEN` |
| `mode` | Compile-time `tla.simd.MODE` | The spec defines `ZEROING` to fill unwritten lanes with zero and `MERGING` to preserve the initialized destination. | `MODE.ZEROING` |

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

Keep the default for arguments that have no effect for a type pair. The exact lane mapping for uint8 and float16 conversions requires target verification. The published type pairs are limited to this table. For example, `ROUND.O` is valid for float32→float16. Use R, A, F, C, or Z for float32→int32 and float16→int16.

| `tla.simd.ROUND` | Rounding behavior |
| --- | --- |
| `R` | To nearest, ties to even |
| `A` | To nearest, ties away from zero |
| `F` | Toward negative infinity |
| `C` | Toward positive infinity |
| `Z` | Toward zero |
| `O` | Preserve exact values. Otherwise truncate toward zero and set the low bit of the retained mantissa. |

`ROUND.O` specifies rounding and `PART.ODD` selects lane slots. With float32→float16, `1 + 2^-12` rounds to `1 + 2^-10` under O and to `1` under R. Both preserve an exact `1`. For example, `float16_values = tla.simd.vcvt(input_values, tl.float16, part=tla.simd.PART.ODD)` writes converted float32 values into the odd lanes of the FP16 result.

### Current implementation of `tla.simd.vcvt`

This release accepts only `MODE.ZEROING`. The type-pair and rounding tables list the supported combinations.
