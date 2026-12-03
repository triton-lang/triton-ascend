# Proton 使用指南

## 1. 功能概述

Proton 是 Triton 提供的 kernel 性能分析框架，在 Triton Ascend 中支持性能采集（profiling）和核内打点（instrumentation）两种模式。Triton Ascend 通过 MSPTI 后端将 profiling 模式扩展到 NPU。用户可以沿用 Triton 社区的 Session、Scope、State 和暂停、恢复接口指定采集范围，获取 kernel 调用次数、设备执行时间（`time (ns)`，即 kernel 在 NPU 上执行的时间，不含 Host 发射耗时）和设备标识，也可以通过 Hook 为 kernel 指定自定义名称，并补充 FLOPs 和访存量。该模式支持多 Session、多线程和多 Stream 场景，并输出 NPU 架构、核心数和时钟频率等设备信息。核内打点模式支持在 Triton kernel 中使用 `pl.scope` 标记可嵌套的代码区间，采集各区间的执行周期，用于比较数据加载、计算和写回等阶段的开销。两种模式的结果均可保存为 Hatchet 聚合调用树或 Chrome Trace 时间线：前者可通过 Proton Viewer 查看、过滤和对比，后者可通过 Perfetto 查看各次事件的起止时间。

## 2. 运行依赖

在 Triton Ascend 环境中使用 Proton 前，需满足以下条件：

- 已安装与 Triton Ascend 配套的 CANN 9.1.0 或更高版本。
- 使用 `proton-viewer` 查看 Hatchet 文件时，需在当前 Python 环境中安装 `llnl-hatchet`。
- 使用性能采集模式（`backend="mspti"`）时，需通过 `LD_PRELOAD` 预加载 `libmspti.so`。核内打点模式无需预加载该库。

以 CANN 9.2.0 为例，性能采集模式的环境配置如下：

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export LD_PRELOAD="${ASCEND_HOME_PATH}/lib64/libmspti.so"
```

上述路径以实际安装环境为准。`libmspti.so` 应与当前 CANN 版本配套。`LD_PRELOAD` 必须在启动 Python 进程前设置；进程启动后再修改该环境变量，无法使 MSPTI 回调生效。

## 3. 用户接口总表

以下接口在 Host 侧的 Python 代码中调用，导入方式为 `import triton.profiler as proton`。其中 `proton.scope` 用于组织 kernel 调用，不是 kernel 内部的打点区间。

| 接口 | 主要参数 | 作用 | 返回值或输出 |
| --- | --- | --- | --- |
| `proton.start(...)` | `name`、`context`、`data`、`backend`、`mode`、`hook` | 创建并启动 Session | Session ID |
| `proton.activate(session=None)` | Session ID；`None` 表示全部 | 恢复采集 | 无 |
| `proton.deactivate(session=None)` | Session ID；`None` 表示全部 | 暂停采集但保留已有数据 | 无 |
| `proton.finalize(session=None, output_format="")` | Session ID；`output_format` 通常留空，使用 `data` 对应的默认格式。显式指定时，`tree` 对应 `"hatchet"`，`trace` 对应 `"chrome_trace"` | 写出结果并结束 Session | Profile 文件 |
| `proton.profile(...)` | 与 `start()` 相同 | 装饰一个 Python 函数并采集其执行范围 | 函数返回值 |
| `proton.scope(name, metrics=None)` | 名称、自定义数值指标 | 创建逻辑区间，可作为上下文管理器或装饰器 | Scope 节点 |
| `proton.cpu_timed_scope(name, metrics=None)` | 名称、自定义数值指标 | 创建 Scope 并记录 Host 墙钟时间 | `cpu_time (ns)(exc)` |
| `proton.enter_scope(name, metrics=None)` | 名称、自定义数值指标 | 手动进入 Scope | Scope ID |
| `proton.exit_scope(name=None, metrics=None)` | 可选名称和指标 | 手动退出最近进入的 Scope | Scope ID |
| `proton.state(name)` | State 名称 | 在当前 Scope 下区分运行状态 | State 节点 |
| `proton.enter_state(name)` | State 名称 | 手动进入 State | 无 |
| `proton.exit_state()` | 无 | 退出当前 State | 无 |
| `proton.context.depth(session=0)` | Session ID | 查询当前上下文深度 | 整数或 `None` |

### 3.1 `proton.start()` 参数

```text
proton.start(
    name=None,
    *,
    context="shadow",
    data="tree",
    backend=None,
    mode=None,
    hook=None,
)
```

| 参数 | 可用值 | 默认值 | 行为 |
| --- | --- | --- | --- |
| `name` | 文件名或带目录的路径，不含扩展名 | `"proton"` | 决定输出文件基础名 |
| `context` | `"shadow"`、`"python"` | `"shadow"` | 按显式标记的 Scope/State 查看业务阶段时用 `"shadow"`；要追溯发起 kernel 调用的 Python 函数和代码行时用 `"python"` |
| `data` | `"tree"`、`"trace"` | `"tree"` | 分别输出聚合调用树或逐事件时间线 |
| `backend` | `None`、`"mspti"`、`"instrumentation"` | `None` | `"mspti"` 启动性能采集（profiling）模式；`"instrumentation"` 启动核内打点模式。NPU 上默认选择 `"mspti"`。 |
| `mode` | `None` | `None` | MSPTI 当前仅支持默认模式，不支持 `pcsampling` |
| `hook` | `None`、`"triton"` | `None` | 两者都采集基础 MSPTI 指标；显式 Triton hook 额外解析 `launch_metadata` |

输出扩展名由 `data` 决定：

- `data="tree"`：`<name>.hatchet`
- `data="trace"`：`<name>.chrome_trace`

### 3.2 核内打点接口

导入方式为 `import triton.profiler.language as pl`。使用 Triton DSL 时，在 Host 侧启用打点语义，再在 JIT kernel 内标记需要测量的代码区间。

| 接口 | 调用位置 | 参数 | 作用 |
| --- | --- | --- | --- |
| `pl.enable_semantic(semantic_name)` | Host 侧 Python 代码，首次编译带打点的 kernel 前 | `semantic_name`：使用 Triton DSL 时传入 `"triton"` | 允许在该 DSL 中使用打点接口，不会启动采集。采集需调用 `proton.start(..., backend="instrumentation")`。 |
| `pl.scope(name)` | JIT kernel 内 | `name`：编译时确定的区间名称，如 `"load"` | 以 `with pl.scope(name):` 标记一段代码，进入和退出代码块时自动打点，支持嵌套。 |
| `pl.enter_scope(name)` | JIT kernel 内 | `name`：编译时确定的区间名称 | 手动标记区间起点，需与同名的 `pl.exit_scope(name)` 配对。 |
| `pl.exit_scope(name)` | JIT kernel 内 | `name`：与对应起点相同的区间名称 | 手动标记区间终点；区间嵌套时，先结束内层，再结束外层。 |

## 4. 性能采集使用说明

### 4.1 启动与结束采集

`proton.start` 与 `proton.finalize` 应配套使用。执行待测代码前，调用 `session = proton.start(name, backend="mspti")` 启动采集并保存返回的 Session ID；待测 kernel 执行完成后，调用 `proton.finalize(session)` 结束同一 Session 并写出结果。默认生成 `<name>.hatchet`；启动时指定 `data="trace"` 则生成 `<name>.chrome_trace`。

### 4.2 Scope：组织逻辑区间

例如，下列两次调用都属于 `encoder`（`kernel_a`、`kernel_b` 代表应用中的两个 kernel）：

```python
with proton.scope("encoder"):
    kernel_a[grid](...)
    torch.npu.synchronize()
    kernel_b[grid](...)
    torch.npu.synchronize()
```

装饰器写法：

```python
@proton.scope("encoder")
def run_encoder():
    kernel_a[grid](...)
    torch.npu.synchronize()
    kernel_b[grid](...)
    torch.npu.synchronize()
```

手动写法：

```python
proton.enter_scope("encoder", metrics={"batch_size": 8})
kernel_a[grid](...)
torch.npu.synchronize()
proton.exit_scope("encoder")
```

前两种写法在调用两个 kernel 后，会得到相同的 Hatchet 层级：

```text
ROOT
└── encoder
    ├── kernel_a
    └── kernel_b
```

Scope 节点的原始 `metrics` 可以为空，因为设备指标记录在子 kernel 节点。Viewer 默认展示包含子节点在内的累计时间。

Tree 模式会聚合同一路径下的同名节点，其子节点排布不承诺等同于实际启动顺序。需要检查逐次调用顺序时应使用 `data="trace"`。

### 4.3 `hook=None` 与 `hook="triton"`

对于普通 Triton kernel，以下两种方式都能采集基础 MSPTI 数据：

```python
proton.start("basic", backend="mspti")
```

```python
proton.start("basic", backend="mspti", hook="triton")
```

对于没有自定义指标的 kernel，两者得到的基础指标相同。

| 项目 | `hook=None` | `hook="triton"` |
| --- | --- | --- |
| MSPTI kernel 设备执行时间 | 支持 | 支持 |
| `count` 和设备 ID | 支持 | 支持 |
| 解析 `launch_metadata` | 不支持 | 支持 |
| 自定义 kernel 名称 | 不支持 | 支持 |
| `flops8/16/32/64`、`bytes` | 不支持 | 支持 |

### 4.4 `metadata_fn`：增加名称和工作量指标

下面以 FP32 向量加法为例，指定 kernel 的显示名称，并声明每次调用的浮点运算次数和访存字节数。

```python
def metadata_fn(grid, metadata, args):
    n = args["n_elements"]
    return {
        "name": "vector_add_fp32",
        "flops32": n,
        "bytes": n * 3 * 4,
    }


@triton.jit(launch_metadata=metadata_fn)
def vector_add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)
```

假设 `x`、`y` 和 `out` 是已分配的、包含 4096 个元素的 FP32 NPU 张量。下文用 `launch()` 表示执行一次向量加法并同步。预热后显式指定 hook，采集一次调用：

```python
def launch():
    vector_add_kernel[(16,)](x, y, out, 4096, BLOCK=256)
    torch.npu.synchronize()


for _ in range(5):
    launch()

session = proton.start(
    "vector_add_metadata",
    backend="mspti",
    hook="triton",
)
launch()
proton.finalize(session)
```

当 `n_elements=4096` 时，一次向量加法有 4096 次加法，两读一写共 49152 字节。Hatchet 节点示例如下，设备 ID 和时间仅作示意：

```json
{
  "frame": {"name": "vector_add_fp32", "type": "function"},
  "metrics": {
    "bytes": 49152,
    "count": 1,
    "device_id": "5",
    "device_type": "NPU",
    "flops32": 4096,
    "time (ns)": 12000
  }
}
```

其中 `flops32` 和 `bytes` 是用户描述的工作量，`time (ns)` 是 MSPTI 测到的 设备执行时间。多次同路径调用后，这些指标与 `count/time` 一样聚合求和。

### 4.5 State：区分同一 Scope 的运行阶段

```python
session = proton.start("state_profile", backend="mspti")

with proton.scope("vector_add"):
    with proton.state("warmup"):
        launch()

    with proton.state("steady"):
        launch()

proton.finalize(session)
```

预期层级：

```text
ROOT
└── vector_add
    ├── warmup
    │   └── vector_add_kernel
    └── steady
        └── vector_add_kernel
```

### 4.6 `proton.context.depth()`：查询当前 Scope 深度

`context.depth()` 是 Host Python 侧的只读查询接口，用于返回指定 Session 当前所在的 Scope 深度。根节点深度为 0，每进入一层 `scope` 增加 1，退出后减少 1。

```python
import triton.profiler as proton


session = proton.start("context_depth", backend="mspti")

print(proton.context.depth(session))  # 0

with proton.scope("outer"):
    print(proton.context.depth(session))  # 1

    with proton.scope("inner"):
        print(proton.context.depth(session))  # 2

    print(proton.context.depth(session))  # 1

print(proton.context.depth(session))  # 0
proton.finalize(session)
```

### 4.7 Session 生命周期

```python
session = proton.start("lifecycle", backend="mspti")

launch()              # Recorded
proton.deactivate(session)
launch()              # Not recorded
proton.activate(session)
launch()              # Recorded

proton.finalize(session)
```

上例中 kernel 的预期 `count` 为 2。

接口语义：

- `deactivate()`：暂停后续采集，不删除已采集结果。
- `activate()`：重新启用 Session，之后的 kernel 继续写入同一结果。
- `finalize()`：写出结果并结束 Session。
- 参数为 `None` 时操作当前全部 Session。

### 4.8 `cpu_timed_scope`

```python
session = proton.start("host_time", backend="mspti")
with proton.cpu_timed_scope("host_region"):
    launch()
proton.finalize(session)
```

`host_region` 会多一个 `cpu_time (ns)(exc)` 指标。这是 Python 从进入到退出区间经过的时间。示例中的 `launch()` 包含同步，因此这段时间也包含 Host 等待 NPU 的时间；子节点的 `time (ns)` 才是 kernel 的设备执行时间。

### 4.9 `proton.profile` 装饰器

```python
@proton.profile(name="decorated_run", backend="mspti")
def run():
    launch()


run()
proton.finalize()
```

装饰器在函数进入时创建 Session，在函数返回时执行 `deactivate()`。结果仍需在程序结束前调用 `proton.finalize()` 写出。

## 5. 核内打点使用说明

核内打点用于测量 Triton kernel 中指定的代码区间。使用时需要区分两处操作：

1. 在 Host 侧调用 `pl.enable_semantic("triton")`，允许在 Triton DSL 中打点。在 kernel 内用 `with pl.scope("区间名"):` 包住待测代码。区间可以嵌套，也可使用同名的 `pl.enter_scope` 和 `pl.exit_scope` 手动配对。
2. 在 Host 侧调用 `proton.start(..., backend="instrumentation")` 启动采集，执行待测 kernel 并同步，然后用 `proton.finalize(session)` 结束本次采集。仅调用 `pl.enable_semantic` 不会启动采集。

下面的 `intra_add.py` 将向量加法分为 `load`、`compute` 和 `store` 三段，并用外层 `kernel` 区间记录这三段的整体耗时。

```python
import torch
import torch_npu
import triton
import triton.language as tl
import triton.profiler as proton
import triton.profiler.language as pl

pl.enable_semantic("triton")


@triton.jit
def scoped_add(x, y, out, n: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    with pl.scope("kernel"):
        with pl.scope("load"):
            a = tl.load(x + i, i < n, other=0)
            b = tl.load(y + i, i < n, other=0)
        with pl.scope("compute"):
            value = a + b
        with pl.scope("store"):
            tl.store(out + i, value, i < n)


n = 4096
x = torch.randn(n, device="npu")
y = torch.randn_like(x)
out = torch.empty_like(x)


def launch():
    scoped_add[(16,)](x, y, out, n, BLOCK=256)
    torch.npu.synchronize()


launch()  # Warm up before profiling.
session = proton.start("intra_add", backend="instrumentation", data="tree")
launch()
proton.finalize(session)
torch.testing.assert_close(out, x + y)
```

## 6. 输出文件与结果解释

### 6.1 Hatchet 调用树

默认使用 `data="tree"`。结束采集后，Proton 将结果写入 `<name>.hatchet`，按调用路径聚合，同一路径下的多次调用不会逐次列出。

**性能采集**：文件包含调用树和设备信息表。kernel 节点记录调用次数和累计设备执行时间；节点中的 `device_id` 对应设备信息表中的条目。使用 `hook="triton"` 并提供工作量时，节点还会包含 `flops32`、`bytes` 等自定义指标。

下面是一个 kernel 节点的示例：

```json
{
  "children": [],
  "frame": {"name": "vector_add_kernel", "type": "function"},
  "metrics": {"count": 5, "device_id": "3", "device_type": "NPU", "time (ns)": 82421}
}
```

`vector_add_kernel` 在设备 3 上执行了 5 次，累计设备执行时间为 82421 ns。

**核内打点**：调用树按照 kernel 内标记的区间组织。嵌套的 scope 对应父子节点，每个区间的周期指标保存在该节点的 `metrics` 中。

下面是 kernel 单个 scope 节点示例：

```json
{
  "children": [],
  "frame": {"name": "load", "type": "function"},
  "metrics": {
    "cycles": 700,
    "device_id": "0",
    "device_type": "2",
    "normalized_cycles": 700.0
  }
}
```

`cycles` 表示该区间的累计周期数，`normalized_cycles` 表示归一化周期数。本例中，`load` 区间记录了 700 个周期。

两种模式沿用 Proton 的 Hatchet 输出格式：性能采集的 kernel 节点用类型名称表示 `device_type`（`"NPU"`），核内打点的 scope 节点用枚举值的字符串表示（在 Triton Ascend 中，`"2"` 表示 NPU）。设备编号由 `device_id` 给出，因此上例记录的是编号为 0 的 NPU 上的区间，而不是 2 号设备。

### 6.2 Chrome Trace 时间线

指定 `data="trace"` 后，Proton 将结果写入 `<name>.chrome_trace`。文件中的 `traceEvents` 按事件保存采集记录，不按调用路径聚合。

**性能采集**：每次被采集的 kernel 调用对应一个时间线事件，记录 kernel 名称、开始时间和持续时间。下面是一次调用的事件节选：

```json
{"name": "vector_sub_kernel", "cat": "kernel", "ph": "X", "ts": 222.058, "dur": 30.008}
```

这次调用的开始时间（`ts`）为 222.058 µs，持续时间（`dur`）为 30.008 µs。

**核内打点**：时间线记录 kernel 内各个 scope 的起止位置。对于嵌套区间，可以在同一组轨道中看到外层区间及其内部各段。下图是 Chrome Trace Viewer 中的 `scoped_add` 采集结果：

![Chrome Trace Viewer 中两次 scoped_add 调用的 kernel、load、compute 和 store 区间](../figures/proton_scoped_add_chrome_trace.png)

图中第一组的上排是外层 `kernel` 区间，约 1.48 µs；下排依次是 `load`、`compute` 和 `store`，其中 `load` 约 0.67 µs。

### 6.3 Proton Viewer

`proton-viewer` 命令随启用了 Proton 的 Triton Ascend 安装包提供。查看 Hatchet 调用树时，还需在同一 Python 环境中安装读取依赖：

```bash
python3 -m pip install llnl-hatchet
```

列出原始和可派生指标：

```bash
proton-viewer --list vector_add_metadata.hatchet
```

查看第 4.4 节示例生成的 Hatchet 文件中向量加法的累计设备执行时间和调用次数：

```bash
proton-viewer -m time/us,count vector_add_metadata.hatchet
```

```text
12.000 1.000 ROOT
└─ 12.000 1.000 vector_add_fp32
```

两列依次为累计设备执行时间（µs）和调用次数。按第 4.4 节的示例数据，`vector_add_fp32` 调用了 1 次，耗时 12 µs（12000 ns）。`ROOT` 显示子树的合计值，不代表额外执行了一次。

查看同一文件的单次平均设备执行时间：

```bash
proton-viewer -m avg_time/us,count vector_add_metadata.hatchet
```

存在 `flops32` 和 `bytes` 时查看吞吐率：

```bash
proton-viewer -m flop32/s vector_add_metadata.hatchet
proton-viewer -m byte/s vector_add_metadata.hatchet
```

每次最多指定两个展示指标。常用选项：

| 选项 | 作用 |
| --- | --- |
| `-l, --list` | 列出可用指标 |
| `-m, --metrics` | 指定最多两个指标 |
| `-i, --include` | 只保留匹配正则表达式的路径 |
| `-e, --exclude` | 排除匹配节点及其子节点 |
| `-t, --threshold` | 按第一个指标过滤低于阈值的节点 |
| `-d, --depth` | 限制显示深度 |
| `--print-sorted` | 按指标值排序 |
| `-diff, --diff-profile` | 对比两个 Profile |

## 7. 注意事项

1. **逐次采集 MSPTI 时，在相邻 kernel 之间同步。** NPU 发射是异步的。需要逐次核对设备执行时间和次数时，在每次发射后调用 `torch.npu.synchronize()`，尤其不要带着未完成的工作暂停或结束 Session；否则部分环境可能拿不到完整的 kernel 性能记录。逐次同步会改变原本的多 stream 重叠行为，不要把这种测量当作原应用的并发吞吐率。
2. **先预热，再测稳态性能。** 和 [do_bench_npu](./do_bench_npu_guide.md) 不同，MSPTI 的 `proton.start()` 不会替用户运行 warmup。用与待测场景相同的 shape、dtype 和启动参数，在 Session 外执行若干次并同步，再开始正式采集。比较时用平均单次设备执行时间，注意单位：`1 µs = 1000 ns`。
3. **真机采集避免争用。** 不要让 Proton 和 `msprof` 等工具在同一设备上同时占用 profiling 通道。核内打点本身也有开销；要比较算子优化前后的整核时间，用不带核内打点的 MSPTI 结果，或用相同条件的 `do_bench_npu` 基线。
