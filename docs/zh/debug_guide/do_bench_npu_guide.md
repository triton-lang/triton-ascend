# Triton Ascend do_bench_npu指导文档

## 文档定位

本指南面向已经掌握如何编写Triton算子，并已了解社区`triton.testing.do_bench`基本概念的用户。主要介绍在昇腾NPU上进行性能基准测试的推荐用法：

- Triton Ascend上`do_bench_npu`的推荐用法；
- 在Ascend后端中“纯Device侧执行时间”的含义；
- 何时使用默认的`mspti`路径，以及何时需要回退到`torch_npu.profiler`路径。

## 快速上手

在Triton Ascend中，当用户需要构建算子性能基线或测量kernel的纯硬件执行时间时，推荐导入并使用`do_bench_npu`：

```python
import torch
import torch_npu
import triton
import triton.language as tl
from triton.backends.ascend.testing import do_bench_npu


@triton.jit
def copy_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    # 每个program负责复制 BLOCK_SIZE 个元素；
    # 偏移 = 当前program编号 * BLOCK_SIZE + 块内连续偏移(0 ~ BLOCK_SIZE-1)
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # 掩码：当总元素数 n 不能被 BLOCK_SIZE 整除时，块末尾的偏移会越界，
    # 通过掩码避免访问越界内存
    mask = offsets < n
    # 从输入张量加载数据，掩码外的位置以 0.0 填充
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    # 将加载的数据按相同掩码写回输出张量，完成本块的复制
    tl.store(out_ptr + offsets, x, mask=mask)


if __name__ == "__main__":
    x = torch.randn(128 * 1024 + 1, device="npu")
    out = torch.full_like(x, float("nan"))
    block_size = 256
    grid = (triton.cdiv(x.numel(), block_size),)

    def fn():
        copy_kernel[grid](x, out, x.numel(), BLOCK_SIZE=block_size)

    fn()
    torch.testing.assert_close(out, x)
    ms = do_bench_npu(fn)
    print(f"Mean copy kernel time: {ms:.4f} ms")
```

示例用一维grid将输入完整复制到输出并校验结果，最后打印每次复制的平均设备耗时（毫秒）。

- `fn`的语义与社区`do_bench`相同，代表要进行基准测试的可调用函数；
- `do_bench_npu`在Triton Ascend上的意思是“让NPU性能分析工具捕获纯Device侧kernel执行时间”，从而有效消除Host侧开销对测量的影响。

## 参数说明

`do_bench_npu`的完整参数列表如下（基于源码`third_party/ascend/backend/testing.py`）：

| 参数名 | 类型 | 默认值 | 说明 |
|:---|:---|:---|:---|
| `funcs` | Callable或List[Callable] | （必填） | 待基准测试的可调用函数或函数列表。传入列表时返回对应的时间列表。 |
| `warmup` | int | 5 | 预热迭代次数。在实际计时前运行`fn`的次数，用于稳定性能。 |
| `active` | int | 30 | 实际计时的迭代次数。最终结果为这些迭代耗时的平均值。 |
| `clear_l2_cache` | bool | False | 是否在每次`fn`执行前清除L2缓存。默认为`False`（热态，不主动清缓存）；设为`True`时在每轮执行前清缓存（冷态），用于测量最坏情况性能或与上游`triton.testing.do_bench()`对齐缓存策略。 |
| `prof_dir` | str | None | profiler结果保存目录。设为非None时强制使用`torch_npu.profiler`路径。 |
| `keep_res` | bool | False | 是否保留原始profiler输出文件（如CSV）。设为True时强制使用`torch_npu.profiler`路径。 |
| `target_kernel_name` | str | None | 指定要测量的NPU kernel名称。设为非None时仅测量该kernel的执行时间，并强制使用`torch_npu.profiler`路径。 |

## 前提条件

### 1. 理解Host侧和Device侧计时的区别

在NPU性能基准测试中，理解Host侧与Device侧计时的区别至关重要：

- **Host侧（CPU侧）**：Python代码运行和kernel启动下发所在的一侧。Host侧计时会包含kernel启动开销、Python调用开销、驱动层开销等与kernel本身计算无关的时间；
- **Device侧（NPU硬件侧）**：kernel实际在NPU硬件上执行计算的一侧。Device侧计时仅测量kernel在硬件上的纯执行时间，不包含Host侧的启动和下发开销。

社区`triton.testing.do_bench`使用`Event`来测量时间，记录的开始和结束时间会包含Host侧启动开销。

`do_bench_npu`利用NPU性能分析工具（`mspti`或`torch_npu.profiler`），保证返回的时间严格是Device侧执行时间。

**为什么这很重要**：对于执行时间很短的kernel，Host侧的启动开销可能远大于kernel本身的执行时间，此时Host侧计时会被开销主导，难以准确比较不同kernel的真实性能差异。使用Device侧计时可以消除这一干扰，获得反映kernel真实计算效率的测量结果。

### 2. 快速路径（mspti）的环境要求

为了实现与社区`do_bench`相当的运行速度，`do_bench_npu`默认尝试使用轻量级的`mspti`库。要启用此功能：

- 必须可以导入`mspti`包；
- 如果CANN版本低于9.1.0，需要在LD_PRELOAD环境变量中设置`libmspti.so`。否则，系统将打印警告提示用户进行设置。
  - `libmspti.so`设置方式：

    ```bash
    source ${install_path}/set_env.sh
    export LD_PRELOAD=${ASCEND_HOME_PATH}/lib64/libmspti.so
    ```

    其中`${install_path}`为CANN安装路径，例如`/usr/local/Ascend/cann`。
- 如果`mspti`不可用，`do_bench_npu`将打印警告并自动回退到`torch_npu.profiler`路径，该路径较慢但功能完整。

## 使用说明

### 1. 传入单个函数与多个函数的区别

用户可以传入单个可调用对象，也可以传入可调用对象的列表：

```python
# For one callable, do_bench_npu returns a float.
time_ms = do_bench_npu(fn_A)

# For a list of callables, do_bench_npu returns a list of floats.
times_ms = do_bench_npu([fn_A, fn_B, fn_C])
```

约束：

- 当传入单个函数时，`do_bench_npu`会测量`fn`中所有指令的总时间，包括非kernel的指令。因此不要在传入的`fn`中包含无需测量的指令，或者使用`target_kernel_name`参数；
- 当传入多个函数时，`do_bench_npu`只有在每个函数只包含一个kernel时，才能准确返回每个函数的Device侧时间。如果函数包含多个kernel（包括非kernel的其他指令），`do_bench_npu`无法正确区分哪个kernel属于哪个函数。请避免测试复杂函数的列表。

### 2. 清除L2缓存与冷/热态测试策略

`do_bench_npu`与上游`triton.testing.do_bench`在L2缓存清理的**默认策略**上存在差异：

- **上游`triton.testing.do_bench()`**：在每轮正式测量前都会无条件调用`runtime.driver.active.clear_cache(cache)`清除L2缓存，默认反映**Cache冷态**性能；
- **Triton Ascend `do_bench_npu()`**：默认`clear_l2_cache=False`，即迭代之间不主动清除L2缓存，默认反映**Cache热态**性能；需显式传入`clear_l2_cache=True`才会在每轮`fn`执行前执行虚拟缓冲区读取以刷新L2缓存（`do_bench_npu`会自动过滤掉该缓存清除操作消耗的时间）。

两种模式均具有实际参考价值，适用场景如下：

| 测试模式 | 参数配置 | 缓存状态 | 适用场景 |
|:---|:---|:---|:---|
| 热态测试（默认） | `clear_l2_cache=False` | 不主动清理L2 | 评估数据可驻留L2的场景（如高频复用权重、小张量连续命中缓存的稳态延迟）。 |
| 冷态测试 | `clear_l2_cache=True` | 每轮执行前清理L2 | 评估最坏情况/HBM受限访存性能、模拟冷启动场景，以及排除缓存命中差异的公平基线对比。 |

> **可比性说明**：对于数据规模较小、可部分或全部驻留在L2缓存中的访存密集型算子，热态与冷态延迟可能存在较明显差异（具体幅度取决于算子类型、张量规模、硬件及缓存命中情况）。
>
> - 在将`do_bench_npu()`与上游`triton.testing.do_bench()`做横向对比时，请务必显式设置`clear_l2_cache=True`以统一L2缓存清理策略（同时注意前者统计纯Device侧执行时间，后者基于`Event`计时会包含Host侧启动开销）；
> - 在对比同一算子的不同实现时，应确保双方采用相同的`clear_l2_cache`配置，避免将热态结果与冷态结果直接比较。

下面给出一个热态与冷态对比示例，分别在小张量（易驻留L2）与大张量（超出L2容量、受HBM带宽主导）上运行`do_bench_npu`：

```python
import torch
import torch_npu
import triton
import triton.language as tl
from triton.backends.ascend.testing import do_bench_npu


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def main():
    for label, n_elements in [
        ("small (L2-resident)", 64 * 1024),
        ("large (HBM-bound)", 16 * 1024 * 1024),
    ]:
        x = torch.randn(n_elements, device="npu", dtype=torch.float16)
        y = torch.randn(n_elements, device="npu", dtype=torch.float16)
        out = torch.empty_like(x)
        grid = (triton.cdiv(n_elements, 1024),)

        def fn():
            add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=1024)

        warm_ms = do_bench_npu(fn, clear_l2_cache=False)
        cold_ms = do_bench_npu(fn, clear_l2_cache=True)
        print(
            f"{label}: warm={warm_ms:.4f} ms, cold={cold_ms:.4f} ms, "
            f"cold/warm={cold_ms / warm_ms:.2f}x"
        )


if __name__ == "__main__":
    main()
```

### 3. 按名称对特定kernel进行基准测试

如果你的`fn`包含多个kernel，但你只想测量其中一个的执行时间，请使用`target_kernel_name`参数：

```python
ms = do_bench_npu(fn, target_kernel_name="triton_matmul_kernel")
```

指定`target_kernel_name`后，`do_bench_npu`将强制回退到`torch_npu.profiler`路径。profiler将解析详细的CSV并严格过滤确切的kernel名称。
如果捕获到的kernel数量与预期的`(warmup + active)`迭代次数不匹配，它将抛出`ProfilerResultMismatchError`以确保数据完整性。

### 4. 保留原始profiler结果

如果用户正在调试性能异常，需要检查原始profiler输出文件（如`task_time*.csv`或`kernel_details.csv`），请使用：

```python
ms = do_bench_npu(fn, prof_dir="./my_prof_results", keep_res=True)
```

设置`prof_dir`或`keep_res=True`中的任意一个都将强制使用`torch_npu.profiler`路径，因为`mspti`不会写入这些CSV文件。

### 5. 设置预热和运行次数

可以自主传入预热和实际运行次数：

```python
ms = do_bench_npu(fn, warmup=1, active=1)
```

`warmup`是实际计时前调用`fn`的次数。`active`是计时迭代次数，结果取这些迭代的平均值。

## 计时收集的范围与行为

`do_bench_npu`相对于社区`do_bench`的核心扩展集中在准确性和硬件亲和性上。

### 1. 纯Device侧时间收集

收集机制聚焦于片上执行时间。此功能不记录Host侧开销或启动延迟。它保证返回的时间严格是Device侧kernel执行时间的总和。

### 2. 自动过滤缓存清除操作

当使用`clear_l2_cache=True`时，profiler会自动识别并过滤掉用于清除缓存的虚拟kernel（例如包含“ReduceSum”或“zero”的操作），确保它们不会污染最终的计时计算。

### 3. 单函数中含有多kernel的时间收集

在实际NPU执行中，单次Triton kernel启动可能会被底层调度程序拆分为多个硬件任务。`do_bench_npu`会自动检测捕获到的实际行数（任务数）是否为预期迭代次数的倍数。如果是，它会计算倍数并正确平均时间，从而返回逻辑函数的准确总时间。

## 高级用法：与Triton Autotune集成

Triton Ascend的Autotune扩展支持切换autotune基准测试期间使用的性能收集方法。通过设置环境变量`TRITON_BENCH_METHOD="npu"`，Autotune机制将在内部调用`do_bench_npu`来评估候选配置。

```bash
export TRITON_BENCH_METHOD="npu"
```

对于执行时间短的kernel，建议使用此方法，否则Host侧启动延迟将主导社区`do_bench`的测量结果，从而导致选择的配置非Device侧最优。

## 总结

`do_bench_npu`相对于社区`do_bench`的关键扩展在于从基于事件的计时过渡到基于profiler的计时。对于大多数用户，推荐用法是：

- 调用`do_bench_npu(fn)`获取纯Device侧执行时间；
- 如果需要在复杂函数中隔离特定kernel，请使用`target_kernel_name`；
- 测量L2冷缓存场景，或需要与上游`triton.testing.do_bench()`在相同L2缓存条件下对比时，请显式启用`clear_l2_cache=True`；
- 确保安装了`mspti`，以保持与社区`do_bench`的运行时性能持平。
