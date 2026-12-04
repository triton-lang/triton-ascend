# triton.language.extra.cann.extension.compile_hint

## 1.函数概述

`compile_hint` 是一个编译器提示（hint）机制，允许用户为张量附加元数据信息，这些信息会被传递到编译器后端，用于指导优化和代码生成。

```python
triton.language.extra.cann.extension.compile_hint(ptr, hint_name, hint_val=None)
```

## 2.规格

### 2.1 参数说明

| 参数 | 类型 | 默认值 | 含义说明 |
|------|------|------|------|
| `ptr` | `tensor` | 必需 | 需要附加提示的张量对象 |
| `hint_name` | `str` `constexpr` | 必需 | 提示的名称标识符（必须为字符串） |
| `hint_val` | `None` `bool` `int` `constexpr` `list` | `None` | 提示的值，支持多种类型 |

### 2.2 类型支持

A3：

| | int8 | int16 | int32 | uint8 | uint16 | uint32 | uint64 | int64 | fp16 | fp32 | fp64 | bf16 | bool |
|------|-------|-------|-------|-------|--------|--------|--------|-------|------|------|------|------|------|
| Ascend A2/A3 | ✓ | ✓ | ✓ | × | × | ×| × | ✓ | ✓ | ✓ | × | ✓ | ✓ |

### 2.3 特殊限制说明

1. **hint_name 必须为字符串类型**：不能传入其他类型作为提示名称
2. **list 参数仅支持整数数组**：元素须为整数（`int` 或 `constexpr` 整数），不支持浮点数或混合类型的列表
3. **非侵入式设计**：`compile_hint` 不改变计算语义，仅添加元数据
4. **同一张量可多次标注**：同一个张量可以附加多个不同名称的提示
5. **`packed_bool`**：仅支持 Ascend 950（A5）的 SIMD 模式。标注显式转换为 `tl.pointer_type(tl.int1)` 的标量指针。GM 使用 LSB-first 压缩布局，指针偏移和 stride 按逻辑 bit 计数。当 `hint_name="packed_bool"` 时，编译器忽略 `hint_val`。传入 `False` 或 `0` 也会启用压缩存取。

   访问连续 bit 且行距按字节对齐时，编译器可按字节批量搬运。若可以确定共同的标量基地址和每个元素的 bit 偏移，离散地址也可以逐元素读写。写入时会在锁内保留同一字节的其他 bit。当 Store 的 mask 无法解析为矩形区间时，编译器使用带锁的标量读改写。只有 mask 为真的元素才访问目标字节，其他位保持原值。

   需要交换地址轴时，请先转置整数偏移再加基地址，例如 `bits + tl.trans(offsets)`。直接使用 `tl.trans(bits + offsets)` 可能导致编译器无法识别共同的基地址。

### 2.4 使用方法

```python
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def triton_compile_hint(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr, XBLOCK_SUB: tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    for xoffset_sub in range(0, XBLOCK, XBLOCK_SUB):
        xindex = xoffset + xoffset_sub + tl.arange(0, XBLOCK_SUB)[:]
        xmask = xindex < xnumel
        x0 = xindex
        tmp0 = tl.load(in_ptr0 + (x0), xmask)
        al.compile_hint(tmp0, "hint_a")
        al.multibuffer(tmp0, 2)
        tmp2 = tmp0
        al.compile_hint(tmp2, "hint_b", 42)
        al.compile_hint(tmp2, "hint_c", True)
        al.compile_hint(tmp2, "hint_d", [XBLOCK, XBLOCK_SUB])
        tl.store(out_ptr0 + (xindex), tmp2, xmask)
```
