# 自动调优（Autotune）

Triton Ascend 支持两种配置来源：手工列出的 `triton.Config`，以及 Ascend 后端根据 kernel 生成的候选配置。两种方式都可以用实测延迟选择配置。有关适用范围，见 [Triton Ascend autotune 使用指南](../autotune_guide.md)。

下面每个 Python 代码块都可以单独保存为 `.py` 文件，在装有 Triton Ascend 和 `torch_npu` 的 NPU 环境中直接运行。

## 社区autotune使用示例

这个 kernel 计算 `exp(x) + y`。四组手工配置改变块大小 `XS` 和编译选项 `multibuffer`，装饰器为同一个输入长度比较这些配置。`grid` 按每组配置的 `XS` 计算需要启动的 program 数量。手工配置的接口见 [triton.autotune](https://triton-lang.org/main/python-api/generated/triton.autotune.html)。

```python
import torch
import torch_npu
import triton
import triton.language as tl
import triton.backends.ascend.runtime
from triton.backends.ascend.testing import do_bench_npu


@triton.autotune(
    configs=[
        triton.Config({"XS": 128, "multibuffer": True}),
        triton.Config({"XS": 1024, "multibuffer": True}),
        triton.Config({"XS": 1024, "multibuffer": False}),
        triton.Config({"XS": 8192, "multibuffer": True}),
    ],
    key=["numel"],
)
@triton.jit
def triton_calc_kernel(out_ptr, x_ptr, y_ptr, numel, XS: tl.constexpr):
    offsets = tl.program_id(0) * XS + tl.arange(0, XS)
    mask = offsets < numel
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, tl.exp(x) + y, mask=mask)


if __name__ == "__main__":
    x = torch.rand(192 * 1024, device="npu", dtype=torch.float32)
    y = torch.rand_like(x)
    out = torch.empty_like(x)
    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta["XS"]),)

    def launch():
        triton_calc_kernel[grid](out, x, y, n)

    launch()
    torch.testing.assert_close(out, torch.exp(x) + y)
    latency_ms = do_bench_npu(launch)
    print(f"device={torch.npu.get_device_name(x.device)}, shape={tuple(x.shape)}, dtype={x.dtype}")
    print(f"best_config={triton_calc_kernel.best_config}")
    print(f"mean kernel latency={latency_ms:.4f} ms")
```

第一次调用 `launch()` 会为当前输入选择配置。校验结果后，`do_bench_npu(launch)` 复用该配置，测量多次执行 kernel 的平均设备耗时（毫秒）。输出中的芯片型号、shape 和 dtype 标明了这次测量的条件；换芯片、shape 或 dtype 后，选中的配置和延迟都可能变化。要查看调优时各候选配置的成绩，可在运行脚本前设置环境变量 `TRITON_PRINT_AUTOTUNING=1`。

例如，以下是该脚本在一台 Ascend910B4 上的一次输出：

```text
device=Ascend910B4, shape=(196608,), dtype=torch.float32
best_config=XS: 8192, multibuffer: True, num_warps: 4, num_ctas: 1, num_stages: 3, maxnreg: None
mean kernel latency=0.0025 ms
```

## 进阶autotune使用示例

先导入 `triton.backends.ascend.runtime`，把 `@triton.autotune` 直接放在 `@triton.jit` 上方。此时 `configs=[]` 会启用 Ascend 的候选配置生成。传入非空的 `configs` 时，默认只评估手工配置；设置 `hints={"auto_gen_config": True}` 可以同时评估自动生成的配置。`key` 列出用于缓存选择结果的参数名。

### 显式指定切分轴

向量加法只有一个轴。`hints["axes"]` 将轴 `x` 对应到向量长度 `n_elements`，`split_params` 指定每个 program 处理的元素数由 `BLOCK_SIZE` 控制。显式描述轴时，一起提供 `split_params`、`tiling_params`、`low_dim_axes` 和 `reduction_axes`。这个 kernel 没有内层分块或规约，相应字段分别填 `{}` 和 `[]`。

```python
import torch
import torch_npu
import triton
import triton.language as tl
import triton.backends.ascend.runtime
from triton.backends.ascend.testing import do_bench_npu


@triton.autotune(
    configs=[],
    key=["n_elements"],
    hints={
        "axes": {"x": "n_elements"},
        "split_params": {"x": "BLOCK_SIZE"},
        "tiling_params": {},
        "low_dim_axes": ["x"],
        "reduction_axes": [],
    },
)
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x + y, mask=mask)


if __name__ == "__main__":
    x = torch.rand(98432, device="npu", dtype=torch.float32)
    y = torch.rand_like(x)
    out = torch.empty_like(x)
    n = x.numel()
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)

    def launch():
        add_kernel[grid](x, y, out, n)

    launch()
    torch.testing.assert_close(out, x + y)
    latency_ms = do_bench_npu(launch)
    print(f"device={torch.npu.get_device_name(x.device)}, shape={tuple(x.shape)}, dtype={x.dtype}")
    print(f"best_config={add_kernel.best_config}")
    print(f"mean kernel latency={latency_ms:.4f} ms")
```

### 参数自动解析

下面的二维 kernel 对每个元素加一。调用方为 127 列显式传入 `BLOCK_SIZE=128`。行方向的 `XBLOCK` 和 `XBLOCK_SUB` 声明为无默认值的 `tl.constexpr`，启动时省略。Ascend autotuner 根据它们在分核和循环中的用法生成候选值。运行后可在 `best_config` 中看到两者最终取值。

```python
import torch
import torch_npu
import triton
import triton.language as tl
import triton.backends.ascend.runtime
from triton.backends.ascend.testing import do_bench_npu


@triton.autotune(configs=[], key=["n_rows", "n_cols"])
@triton.jit
def add_one_kernel(x_ptr, out_ptr, n_rows, n_cols, BLOCK_SIZE: tl.constexpr,
                   XBLOCK: tl.constexpr, XBLOCK_SUB: tl.constexpr):
    row_start = tl.program_id(0) * XBLOCK
    for row_idx in tl.range(0, XBLOCK, XBLOCK_SUB):
        rows = row_start + row_idx + tl.arange(0, XBLOCK_SUB)[:, None]
        cols = tl.arange(0, BLOCK_SIZE)[None, :]
        row_mask = rows < min(row_start + XBLOCK, n_rows)
        col_mask = cols < n_cols
        mask = row_mask & col_mask
        offsets = rows * n_cols + cols
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        tl.store(out_ptr + offsets, x + 1.0, mask=mask)


if __name__ == "__main__":
    x = torch.rand((1025, 127), device="npu", dtype=torch.float32)
    out = torch.empty_like(x)
    n_rows, n_cols = x.shape
    block_size = triton.next_power_of_2(n_cols)
    grid = lambda meta: (triton.cdiv(n_rows, meta["XBLOCK"]),)

    def launch():
        add_one_kernel[grid](x, out, n_rows, n_cols, BLOCK_SIZE=block_size)

    launch()
    torch.testing.assert_close(out, x + 1.0)
    latency_ms = do_bench_npu(launch)
    print(f"device={torch.npu.get_device_name(x.device)}, shape={tuple(x.shape)}, dtype={x.dtype}")
    print(f"best_config={add_one_kernel.best_config}")
    print(f"mean kernel latency={latency_ms:.4f} ms")
```

省略参数依赖于启用上述装饰器，以及后端能识别参数用途并生成配置。只用 `@triton.jit` 启动这个 kernel 时，调用方必须提供两个必需的 `tl.constexpr` 参数。普通 Python 包装函数直接引用未定义的 `XBLOCK` 或 `XBLOCK_SUB` 会触发 `NameError`。示例中的 `grid` 从 `meta["XBLOCK"]` 读取当前候选值。

#### 切分轴参数解析

`row_start = tl.program_id(0) * XBLOCK` 让相邻 program 的起始行相隔 `XBLOCK`。`row_mask` 将行索引与 `min(row_start + XBLOCK, n_rows)` 比较，把切分参数关联到 `key` 中的行数，同时限制最后一批的写入范围。

#### 分块轴参数解析

在一个 program 内，`tl.range(0, XBLOCK, XBLOCK_SUB)` 每次推进 `XBLOCK_SUB` 行，`tl.arange(0, XBLOCK_SUB)` 生成这一批的行索引。因此 `XBLOCK_SUB` 成为行分块参数。列方向的 `BLOCK_SIZE` 也用于 `tl.arange`，其值已在启动时固定。

#### 低维轴参数解析

`rows` 通过 `[:, None]` 增加列维度，`cols` 通过 `[None, :]` 增加行维度。广播后，最后一个维度沿列连续变化。`cols < n_cols` 将这个低维轴与列数关联起来。

#### 指针参数解析

`tl.load(x_ptr + offsets, ...)` 从输入读取，`tl.store(out_ptr + offsets, ...)` 向输出写入。解析器通过访存地址识别 `x_ptr` 和 `out_ptr`。地址也可以先赋给局部变量，再传给 `tl.load` 或 `tl.store`。

更多 Vector、Cube 和 CV 融合算子的示例见 [autotune 样例目录](https://github.com/triton-lang/triton-ascend/tree/main/third_party/ascend/unittest/autotune_ut)。

## 更多功能

### 自动生成最优配置的profiling结果

要保存最优配置的性能数据，可在第一个示例已有的 `@triton.autotune` 参数列表中加入 `auto_prof_dir="./profile_result"`。重新运行脚本，调优器实际比较候选配置后，会把所选配置的 profiling 结果写入该目录。

如需在**候选配置的比较阶段**也采集设备侧耗时，可在运行脚本前设置 `TRITON_BENCH_METHOD=npu`。这对短 kernel 尤其有用，但会增加调优时间。详见 [do_bench_npu 使用指南](../debug_guide/do_bench_npu_guide.md)。
