# GPU Triton算子迁移

概述：本文介绍GPU Triton算子迁移到昇腾NPU时的通用处理思路和常见问题。迁移时建议先完成Python侧设备与运行时接口替换，再检查grid分核、访存对齐、单核计算、UB空间和coreDim限制，最后结合具体示例完成代码修改和正确性验证。

## 通用迁移流程

### 迁移Python侧设备和运行时接口

在修改具体Triton kernel前，先完成Python侧设备迁移：

1. 在Python文件中增加`import torch_npu`；
2. 查找`device="cuda"`、`device='cuda'`、`.cuda()`和`.to("cuda")`等设备指定方式，改为`device="npu"`、`device='npu'`、`.npu()`或`.to("npu")`；
3. 查找`torch.cuda.*`、CUDA stream、CUDA event、CUDA synchronize等GPU专属接口，改为NPU对应接口或删除不必要的同步逻辑；
4. 删除只为GPU设备发现服务的逻辑，例如`triton.runtime.driver.active.get_active_torch_device()`相关设备断言；
5. 保持Triton kernel主体逻辑不变，先用NPU Tensor完成编译和正确性验证。

### 调整grid分核

GPU上常见的写法会把grid设计为大量逻辑program，由硬件和运行时调度到SM上执行。迁移到NPU时，应优先考虑物理AI Core数量和算子类型：

- grid优先使用1D；2D NPU适配写法也会合并为1D，例如`(20,)`与`(4, 5)`的效果相同；
- Vector-only算子的并发任务数通常按Vector Core数量组织；包含`tl.dot`的算子通常按AI Core数量组织；
- 当逻辑grid远大于物理核数时，后端会自动把符合条件且逻辑Program相互独立的任务折叠到可用物理核。对于存在顺序依赖或未通过IR安全分析的kernel，应改成每个program内部循环处理多个tile；
- coreDim不能超过`UINT16_MAX`（65535），大shape算子需要结合BLOCK_SIZE或分块方式控制grid大小。

因此逻辑grid、物理核数与msprof op中的`Block Dim`可能互不相同。`Block Dim`反映的是折叠后实际下发和占用的核数，而不是Triton Grid，两者的对应关系见[Triton Grid与msprof op中的Block Dim](../debug_guide/profiling.md#grid-vs-block-dim)。

| 维度 | 核心结构 | 算子类型 |
|------|----------|----------|
| 昇腾NPU (Neural-Network Processing Unit) | 多个AI Core，分为Cube Core（矩阵乘）和Vector Core（向量计算） | Vector-only算子 → 并发任务数 = Vector Core数；含`tl.dot`算子 → 并发任务数 = AI Core数 |
| GPU NVIDIA/AMD | 多个CUDA Core（标量/向量计算） + Tensor Core（矩阵乘） | GPU算子一般由编译器和硬件自动决定并发度 |

### 检查单核数据搬运

完成设备替换后，需要继续检查单个program内的数据搬运方式：

- Vector算子场景下要求32Byte访存对齐，Cube-Vector融合算子场景下要求512Byte对齐；
- 保留tail mask，确认边界元素不会越界访问；
- 检查一次tile的片上内存占用，避免触发UB空间溢出；
- 移除或替换GPU专属同步API，例如CUDA thread、stream、event或kernel synchronize相关接口。

### 检查单核数据运算

NPU与GPU的计算单元和支持的数据类型存在差异。迁移后应先保证正确性，再根据性能问题调整：

- 对整数索引、offset、长度等中间值，优先确认当前数据类型是否被NPU路径高效支持；
- 对含`tl.dot`的算子，确认M/N/K tile、累加dtype和输出dtype是否符合NPU后端要求；
- 对长序列、长hidden size或大K维循环，优先通过tiling控制单次搬入和计算规模。

## 迁移示例

### 示例1：向量加法完整迁移

以下示例展示将向量加法算子从CUDA迁移到NPU后，通过对比PyTorch原生计算与Triton kernel结果进行正确性验证：

```python
import torch
import torch_npu  # Added: import the PyTorch extension for Ascend NPU support.
import triton
import triton.language as tl

# DEVICE = triton.runtime.driver.active.get_active_torch_device()  # Removed: automatic GPU device selection is unnecessary on the NPU.

@triton.jit
def add_kernel(
    x_ptr,  # Pointer to first input vector.
    y_ptr,  # Pointer to second input vector.
    output_ptr,  # Pointer to output vector.
    n_elements,  # Size of the vector.
    BLOCK_SIZE: tl.constexpr,  # Number of elements each program should process.
):
    pid = tl.program_id(axis=0) # We use a 1D launch grid so axis is 0.
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)

def add(x: torch.Tensor, y: torch.Tensor):
    output = torch.empty_like(x)
    # assert x.device == DEVICE and y.device == DEVICE and output.device == DEVICE  # Removed: an explicit GPU device check is unnecessary on the NPU.
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    return output

torch.manual_seed(0)
size = 98432
# x = torch.rand(size, device='cuda')  # Removed: explicit CUDA device selection.
x = torch.rand(size, device='npu')  # Changed: select the Ascend NPU device.
# y = torch.rand(size, device='cuda')  # Removed: explicit CUDA device selection.
y = torch.rand(size, device='npu')  # Changed: select the Ascend NPU device.
output_torch = x + y
output_triton = add(x, y)
print(output_torch)
print(output_triton)
print(
    f'The maximum difference between torch and triton is '
    f'{torch.max(torch.abs(output_torch - output_triton))}'
)
```

将上述代码保存为`test_vector_add.py`后执行`python3 test_vector_add.py`，预期输出如下：

```text
tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
The maximum difference between torch and triton is 0.0
```

### 示例2：设备替换与单核数据搬运

以下示例展示将设备从CUDA替换为NPU后，对单核数据搬运场景进行正确性验证：

```python
import pytest
import torch
import torch_npu
import triton
import triton.language as tl

@triton.jit
def fn_broadcast_1d(output_ptr, x_ptr, XS: tl.constexpr, YS: tl.constexpr):
    # Broadcast the one-dimensional input x across rows and write the (YS, XS) result to output_ptr.
    # x_ptr points to XS input elements. YS is the number of output rows, and output_ptr points to the (YS, XS) result.
    # The output should match torch.broadcast_to(x, (YS, XS)) exactly.
    xidx = tl.arange(0, XS)[None, :]
    base = tl.load(x_ptr + xidx)
    out = base.broadcast_to((YS, XS))
    oidx = tl.arange(0, YS)[:, None] * XS + tl.arange(0, XS)[None, :]
    tl.store(output_ptr + oidx, out)

@pytest.mark.parametrize('shape', [(1,), (2,), (4,)])
@pytest.mark.parametrize('dtype', [torch.int32])
def test_npu_1d(shape, dtype):
    XS = shape[0]
    YS = 4

    # x = torch.randint(-1000, 1000, (XS,), dtype=dtype, device='cuda')
    x = torch.randint(-1000, 1000, (XS,), dtype=dtype, device='npu')
    std = torch.broadcast_to(x, (YS, XS))
    # output = torch.randint(-1000, 1000, (YS, XS), dtype=dtype, device='cuda')
    output = torch.randint(-1000, 1000, (YS, XS), dtype=dtype, device='npu')
    fn_broadcast_1d[(1,)](output, x, XS, YS)
    assert torch.allclose(std, output)
```

将上述代码保存为`test_migrate_from_gpu.py`后，执行`pytest -sv test_migrate_from_gpu.py`运行用例，预期输出如下：

```text
test_migrate_from_gpu.py::test_npu_1d[dtype0-shape0] PASSED
test_migrate_from_gpu.py::test_npu_1d[dtype0-shape1] PASSED
test_migrate_from_gpu.py::test_npu_1d[dtype0-shape2] PASSED
======================== 3 passed, 3 warnings in 18.44s ========================
```

## 常见问题概览

完成迁移基础步骤后，可能会遇到新的问题，新问题可归纳为以下两类：

1. coreDim限制问题

   当grid维度超过NPU硬件限制时触发。
   典型错误信息：`coreDim=xxxx can't be greater than UINT16_MAX`。

2. UB空间溢出

   内存使用超出NPU的UB缓存容量。
   典型错误信息：`ub overflow, requires xxxx bits while 1572864 bits available!`。

### 解决coreDim超限问题

问题分析：
NPU的coreDim参数不能超过UINT16_MAX（65535）。当处理大规模数据时，简单的grid划分可能导致该限制被突破。

案例：zeros_like函数优化
数据规模：N = 1073741824，原始BLOCK_SIZE = 2048，计算得到的coreDim = 524288 > 65535（超限）。

解决思路1：
后端会对通过IR安全分析的kernel自动启用block mapping，将多个独立的逻辑program分配到可用物理核上依次执行，无需再设置环境变量。需要确认各逻辑program之间不存在顺序依赖；如果编译器提示自动block mapping已跳过，请采用解决思路2中的显式tiling。

解决思路2：
通过增大BLOCK_SIZE来减少所需的核心数量，确保coreDim不超过限制。
计算公式如下：

```text
coreDim = ceil(N / BLOCK_SIZE)
ceil(N / BLOCK_SIZE) <= 65535
BLOCK_SIZE >= ceil(N / 65535)
```

代入`N = 1073741824`可得：

```text
ceil(1073741824 / 65535) = 16385
triton.next_power_of_2(16385) = 32768
```

因此，如果`BLOCK_SIZE`按2的幂取值，至少应设置为`32768`。

优化前的代码：

```python
import logging
import torch
import torch_npu
import triton
import triton.language as tl
logger = logging.getLogger(__name__)
@triton.jit
def zeros_kernel(
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    ):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    tl.store(output_ptr + offsets, 0.0, mask=mask)

def zeros_like(x, *, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None):
    logger.debug("GEMS ZEROS_LIKE")
    if device is None:
        device = x.device # x.device = "npu"
    if dtype is None:
        dtype = x.dtype

    out = torch.empty_like(x, device=device, dtype=dtype)
    N = x.numel()
    grid_fn = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)

    zeros_kernel[grid_fn](out, N, BLOCK_SIZE=2048)  # The original block size is too small.
    return out
```

优化后的代码：

```python
import logging
import torch
import torch_npu
import triton
import triton.language as tl
logger = logging.getLogger(__name__)
@triton.jit
def zeros_kernel(
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    ):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    tl.store(output_ptr + offsets, 0.0, mask=mask)

def zeros_like(x, *, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None):
    logger.debug("GEMS ZEROS_LIKE")
    if device is None:
        device = x.device # x.device = "npu"
    if dtype is None:
        dtype = x.dtype

    out = torch.empty_like(x, device=device, dtype=dtype)
    N = x.numel()
    min_block_size = triton.next_power_of_2(triton.cdiv(N, 65535))
    BLOCK_SIZE = max(32768, min_block_size) # Use a block size of at least 32768.
    grid_fn = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)

    zeros_kernel[grid_fn](out, N, BLOCK_SIZE=BLOCK_SIZE)
    return out
```

### 动态计算合适的BLOCK_SIZE以避免coreDim超限

```python
# Reuse zeros_kernel from the previous section. Choose a block width that keeps the grid within the limit.
def zeros_like(x):
    out = torch.empty_like(x)
    n = out.numel()
    if n:
        block = triton.next_power_of_2(triton.cdiv(n, 65535))
        zeros_kernel[(triton.cdiv(n, block),)](out, n, BLOCK_SIZE=block)
    return out
```

### 处理复合问题：coreDim与UB溢出

问题分析：
在某些情况下，解决了coreDim问题后可能引发新的UB溢出问题。这通常发生在增大BLOCK_SIZE后，单个program需要处理的数据量超出了NPU的UB缓存容量。

案例：
数据规模：N = 1073741824，原始BLOCK_SIZE = 4096，计算得到的coreDim = 262144 > 65535（超限），调整为BLOCK_SIZE = 32768后，coreDim = 32768（合规），但出现UB溢出。

解决思路：
引入BLOCK_SIZE_SUB参数，将大块进一步细分，在保持合理coreDim的同时控制内存使用。
优化前的代码：

```python
import logging
import torch
import torch_npu
import triton
import triton.language as tl
logger = logging.getLogger(__name__)

@triton.jit
def masked_fill_kernel(inp, expand_mask, value, out, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    fill_mask = tl.load(expand_mask + offsets, mask=mask, other=0).to(tl.int1)
    cur_inp = tl.load(inp + offsets, mask=(~fill_mask) & mask, other=0)
    tl.store(out + offsets, cur_inp, (~fill_mask) & mask)
    tl.store(out + offsets, value, fill_mask & mask)

def masked_fill(inp, mask, value):
    # ... argument validation ...
    # inp.device = "npu"
    out = torch.zeros_like(inp)
    N = inp.numel()
    if N == 0:
        return out

    grid = lambda meta: (triton.cdiv(N, 4096),)  # This launch exceeds the coreDim limit.
    masked_fill_kernel[grid](inp, mask.to(torch.int), value, out, N, 4096)
    return out
```

优化后的代码：

```python
import logging
import torch
import torch_npu
import triton
import triton.language as tl
logger = logging.getLogger(__name__)

@triton.jit
def masked_fill_kernel(inp, expand_mask, value, out, N,
    BLOCK_SIZE: tl.constexpr, BLOCK_SIZE_SUB: tl.constexpr):
    pid = tl.program_id(axis=0)
    base_offset = pid * BLOCK_SIZE
    # Compute the number of sub-blocks to process.
    num_sub_blocks = tl.cdiv(BLOCK_SIZE, BLOCK_SIZE_SUB)
    # Process sub-blocks to avoid overflowing the UB.
    for sub_block_idx in range(num_sub_blocks):
        sub_offset = base_offset + sub_block_idx * BLOCK_SIZE_SUB
        offsets = sub_offset + tl.arange(0, BLOCK_SIZE_SUB)
        mask = offsets < N
        # Load and process one sub-block at a time.
        input_vals = tl.load(inp + offsets, mask=mask, other=0)
        fill_mask_vals = tl.load(expand_mask + offsets, mask=mask, other=0).to(tl.int1)
        # Write the original values first.
        tl.store(out + offsets, input_vals, mask=mask)
        # Overwrite the positions that require padding with the target value.
        value_to_write = tl.full([BLOCK_SIZE_SUB], value, dtype=input_vals.dtype)
        final_vals = tl.where(fill_mask_vals, value_to_write, input_vals)
        tl.store(out + offsets, final_vals, mask=mask)

def masked_fill(inp, expand_mask, value):
    logger.debug("GEMS MASKED FILL")

    out = torch.zeros_like(inp)
    # ... argument validation ...
    # inp.device = "npu"
    N = inp.numel()
    if N == 0:
        return out

    # Use the optimized configuration.
    MAIN_BLOCK_SIZE = 32768  # Keep coreDim within the limit.
    SUB_BLOCK_SIZE = 1024    # Limit UB usage.

    grid = lambda meta: (triton.cdiv(N, MAIN_BLOCK_SIZE),)
    masked_fill_kernel[grid](inp, expand_mask.to(torch.int), value, out, N,
                        MAIN_BLOCK_SIZE, SUB_BLOCK_SIZE)
    return out
```

### 为什么会出现UB空间大小超限的错误

切分不合理，存在过多的非对齐访存或者运算，例如对(64, 32)二维数据搬运，对应stride(12832, 128)，如果是对齐数据的访存，对应的stride(32, 1)。对于非对齐访问的数据，在最内轴新增一个大小为16的轴，变为(64, 32, 16)，由于硬件要求Vector算子场景UB内存32Byte对齐，假设type = float16，对应stride应该为(512, 16, 1)。

### 离散访存代码逐行对比观察标量低效映射

设置环境变量`TRITON_DEBUG=1`，编译后在`~/.triton/dump/<hash>/`目录下获取`kernel.ttadapter.mlir`（根目录可用`TRITON_DUMP_DIR`指定），然后执行：

```bash
bishengir-compile kernel.ttadapter.mlir --target=Ascend910B3 --enable-auto-multi-buffer=True --enable-hfusion-compile=true --enable-hivm-compile=true --enable-triton-kernel-compile=true --hivm-compile-args=bishengir-print-ir-after=hivm-inject-sync
```

会输出IR，对比Triton算子逻辑与IR内部的操作，观察是否有未映射成指令的操作。
此外，需观察HIVM IR阶段是否存在纯标量搬运或者计算，没有映射为SIMD指令，这会成为性能瓶颈。

问题：离散访存 && 标量低效映射
b[1024, 32] = a[1024, 32] Triton原先写法利用thread的方式将线程块绑定到[1024, 32]中的最低维度32，再对1024切16，分为[64, 16, 32]，再对64绑定线程块。

```python
# Original layout: the one-dimensional shape and stride map 32 elements along the innermost dimension, following the GPU thread layout.
block_ptr = tl.make_block_ptr(
    base=input_ptr,
    shape=(1024,), # One-dimensional tensor.
    strides=(32,), # Contiguous memory.
    offsets=(i_t * 16,), # Start at the beginning of the tensor.
    block_shape=(BT,), # Block size.
    order=(0,) # Contiguous access.
)
```

优化思路：

调整block_ptr的shape/stride：
把 (1024, 32) 看成二维矩阵，最低维度32是连续的，所以stride应该是 (32, 1)，而不是 (32,)，这样每个线程块能访问连续的32个元素。让线程块绑定到行维度（1024），每个线程处理一整行的32个元素。这样访存就是连续的，亲和性好。

比如：

```python
block_ptr = tl.make_block_ptr(
    base=input_ptr,
    shape=(1024, 32),
    strides=(32, 1),
    offsets=(i_t * BT, 0),
    block_shape=(BT, 32),
    order=(1, 0) # Row-major layout: dimension 1 is contiguous (stride 1), and dimension 0 has the largest stride.
)
```
