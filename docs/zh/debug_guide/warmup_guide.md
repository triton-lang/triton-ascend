# Warmup使用指南

在服务启动或CI中调用`warmup()`可以提前编译Kernel。本页给出普通JIT kernel和Autotune kernel的调用方式，并说明何时需要传入真实张量。

## 概述

`kernel.warmup(*args, grid=...)`只编译kernel，不执行。编译产物写入Triton缓存，后续真实launch可以直接命中，因此适合在服务启动或CI阶段提前完成编译，避免把编译耗时留到运行时。

以下场景推荐使用：

- **降低首次推理时延**：真实请求命中同一特化的缓存时，可以省去该次编译；
- **提前暴露编译错误**：编译问题在启动或CI阶段即可发现，避免推迟到运行时；
- **只验证编译、不执行**：可不分配输出、不实际运行，仅确认kernel能否编译。

## 普通JIT kernel使用

下面的向量加法从`x_ptr`和`y_ptr`读取输入，写入`output_ptr`。`n_elements`是元素总数，`BLOCK_SIZE`是每个program处理的元素数。

```python
import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    # 向量加法Kernel：按BLOCK_SIZE分块，逐元素计算 x + y 并写回 output_ptr
    # x_ptr/y_ptr：输入张量指针；output_ptr：输出张量指针
    # n_elements：元素总数；BLOCK_SIZE：每个program处理的元素数
    # 获取当前program的一维ID（每个program负责一批元素）
    pid = tl.program_id(axis=0)
    # 当前program负责的元素索引：从 pid*BLOCK_SIZE 开始，共 BLOCK_SIZE 个
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # mask：尾块越界保护，超出 n_elements 的元素不加载、不写回
    mask = offsets < n_elements
    # 按mask加载x、y的元素
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    # 计算结果并按mask写回输出缓冲区
    tl.store(output_ptr + offsets, x + y, mask=mask)


n = 1024
# 计算所需program数量：ceil(1024/256)=4，即启动4个program，每个处理256个元素
grid = (triton.cdiv(n, 256),)
```

### 场景一：用dtype占位

`warmup()`只依赖参数类型和指针属性，不读取张量内容，因此无需分配和初始化设备内存，给出dtype即可；在设备内存紧张，或启动脚本、CI中尚未准备输入数据时尤其方便：

```python
compiled = add_kernel.warmup(
    torch.float32, torch.float32, torch.float32, n,
    BLOCK_SIZE=256, grid=grid,
)
print(compiled.metadata)
```

调用时有两个要点：

- `grid`必须显式传入；
- `warmup()`返回`CompiledKernel`，可以读取`metadata`、`asm`等编译结果。

### 场景二：传真实张量

占位符按“指针16字节对齐”的普通张量处理。如果真实输入是切片、偏移视图等可能未对齐的指针，应传真实张量，否则编译特化可能不同：

```python
x = torch.randn(n, device="npu", dtype=torch.float32)
y = torch.randn(n, device="npu", dtype=torch.float32)
out = torch.empty_like(x)
compiled = add_kernel.warmup(x, y, out, n, BLOCK_SIZE=256, grid=grid)
```

## Autotune kernel使用

如果kernel使用了`@triton.autotune`，warmup会编译每个候选配置，写法与普通kernel相同：

```python
import torch
import torch_npu
import triton
import triton.language as tl


configs = [
    triton.Config({"BLOCK_SIZE": 256}, num_warps=4),
    triton.Config({"BLOCK_SIZE": 512}, num_warps=8),
]


@triton.autotune(configs=configs, key=["n_elements"])
@triton.jit
def add_kernel_autotune(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x + y, mask=mask)


n = 1024
grid = (1,)

handles = add_kernel_autotune.warmup(
    torch.float32, torch.float32, torch.float32, n, grid=grid,
)
kernels = [h.result() if hasattr(h, "result") else h for h in handles]
```

与普通kernel相比，有三点不同：

- 返回的是列表，每个候选配置对应一项；Ascend后端默认并行编译，元素可能是`FutureKernel`，用`.result()`取到`CompiledKernel`后即可统一处理；
- `configs=[]`时也支持自动Tiling，即根据识别出的分块参数生成候选配置；并行编译的异常会在`warmup()`返回前抛出；
- warmup **不做benchmark、不选最优配置**，选优仍发生在第一次真实launch，不要把warmup当作“选优预热”。

## 注意事项

- warmup不会读写输入输出，也不会发现越界、数值错误等运行期问题；但UB overflow是编译期错误，warmup会执行完整编译，因此可以在warmup阶段提前发现；
- warmup的收益依赖缓存命中：真实launch应与warmup使用相同的Triton缓存目录（`TRITON_CACHE_DIR`）和编译选项；
- 可以开启`TRITON_DEBUG=1`确认是否命中：真实launch命中缓存后，不会再出现该kernel的编译日志。
