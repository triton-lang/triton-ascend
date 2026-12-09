# Proton User Guide

## 1. Overview

Proton is Triton's kernel profiler. Triton Ascend supports two ways to measure performance: profiling and intra-kernel instrumentation. With the MSPTI profiling backend, use sessions, scopes, states, and pause/resume controls to select which kernel calls to record. Each kernel node reports the call count, device ID, and device execution time (`time (ns)`): the time the kernel ran on the NPU, not the time the host spent launching it. A launch hook can also supply a kernel name, FLOP count, and byte count. Profiling supports multiple sessions, threads, and streams, and reports the NPU architecture, core count, and clock rates. With intra-kernel instrumentation, use nested `pl.scope` regions to compare the cycles spent loading data, computing, and storing results. Both modes can write a Hatchet call tree for inspection, filtering, and comparison in Proton Viewer, or a Chrome Trace timeline for inspecting individual events in Perfetto.

## 2. Runtime requirements

In addition to your Triton Ascend installation, check the following:

- Install a compatible CANN release, version 9.1.0 or later.
- To read Hatchet files with `proton-viewer`, install `llnl-hatchet` in the same Python environment.
- For profiling (`backend="mspti"`), preload `libmspti.so` with `LD_PRELOAD`. Intra-kernel instrumentation does not require this library to be preloaded.

For example, configure profiling with CANN 9.2.0 as follows:

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export LD_PRELOAD="${ASCEND_HOME_PATH}/lib64/libmspti.so"
```

Adjust the paths to match your installation. Use the `libmspti.so` from the active CANN release and set `LD_PRELOAD` **before starting Python**. Changing it inside a running Python process does not enable MSPTI callbacks.

## 3. API reference

Import `triton.profiler` as `proton` in host-side Python code. The host-side `proton.scope` groups kernel calls; it does not mark code inside a kernel.

| API | Parameters | Purpose | Return value or output |
| --- | --- | --- | --- |
| `proton.start(...)` | `name`, `context`, `data`, `backend`, `mode`, `hook` | Start a profiling session | Session ID |
| `proton.activate(session=None)` | Session ID; `None` selects all sessions | Resume collection | None |
| `proton.deactivate(session=None)` | Session ID; `None` selects all sessions | Pause collection without discarding records | None |
| `proton.finalize(session=None, output_format="")` | Session ID and optional format. Leave `output_format` empty to use the default for `data`. If set explicitly, use `"hatchet"` for `tree` or `"chrome_trace"` for `trace`. | Write the results and end the session | Profile file |
| `proton.profile(...)` | Same as `start()` | Decorate a Python function to profile its execution | Wrapped function's return value |
| `proton.scope(name, metrics=None)` | Name and optional numeric metrics | Group calls with a context manager or decorator | Scope node |
| `proton.cpu_timed_scope(name, metrics=None)` | Name and optional numeric metrics | Group calls and measure host wall-clock time | `cpu_time (ns)(exc)` |
| `proton.enter_scope(name, metrics=None)` | Name and optional numeric metrics | Enter a scope explicitly | Scope ID |
| `proton.exit_scope(name=None, metrics=None)` | Optional name and metrics | Exit the most recently entered scope | Scope ID |
| `proton.state(name)` | State name | Distinguish execution phases within a scope | State node |
| `proton.enter_state(name)` | State name | Enter a state explicitly | None |
| `proton.exit_state()` | None | Exit the current state | None |
| `proton.context.depth(session=0)` | Session ID | Read the current context depth | Integer or `None` |

### 3.1 `proton.start()` parameters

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

| Parameter | Accepted values | Default | Behavior |
| --- | --- | --- | --- |
| `name` | File name or path without an extension | `"proton"` | Sets the base name of the output file |
| `context` | `"shadow"`, `"python"` | `"shadow"` | Use `"shadow"` to group work by the scopes and states you mark. Use `"python"` to trace a kernel launch back to the Python function and source line that issued it. |
| `data` | `"tree"`, `"trace"` | `"tree"` | Record an aggregated call tree or a timeline of individual events |
| `backend` | `None`, `"mspti"`, `"instrumentation"` | `None` | `"mspti"` enables profiling and is the default on NPU. `"instrumentation"` enables intra-kernel instrumentation. |
| `mode` | `None` for MSPTI | `None` | MSPTI supports only its default mode, not `pcsampling`. |
| `hook` | `None`, `"triton"` | `None` | Both collect basic MSPTI metrics. The Triton hook also reads `launch_metadata`. |

The `data` setting determines the output extension:

- `data="tree"`: `<name>.hatchet`
- `data="trace"`: `<name>.chrome_trace`

### 3.2 Intra-kernel instrumentation API

Import `triton.profiler.language` as `pl`. When using the Triton DSL, enable instrumentation on the host, then mark the regions to measure inside the JIT kernel.

| API | Where to call it | Parameters | Purpose |
| --- | --- | --- | --- |
| `pl.enable_semantic(semantic_name)` | Host Python, before the first compilation of an instrumented kernel | Pass `"triton"` for the Triton DSL | Enable the instrumentation operations for this DSL. This does not start collection; use `proton.start(..., backend="instrumentation")` for that. |
| `pl.scope(name)` | Inside a JIT kernel | Compile-time region name, such as `"load"` | Use `with pl.scope(name):` to mark both boundaries of a block. Scopes can be nested. |
| `pl.enter_scope(name)` | Inside a JIT kernel | Compile-time region name | Mark the start of a region. Pair it with `pl.exit_scope(name)` using the same name. |
| `pl.exit_scope(name)` | Inside a JIT kernel | The name passed to the matching `enter_scope` | Mark the end of the region. Close inner scopes before outer scopes. |

## 4. Profiling with MSPTI

### 4.1 Start and finish a session

Pair `proton.start` with `proton.finalize`. Before launching the kernels of interest, call `session = proton.start(name, backend="mspti")` and keep the session ID. Once the kernels have finished, call `proton.finalize(session)` to end that session and write its results. The default output is `<name>.hatchet`; specifying `data="trace"` at startup produces `<name>.chrome_trace`.

### 4.2 Group kernel calls with scopes

In this example, both kernel calls belong to `encoder`. Replace `kernel_a` and `kernel_b` with kernels from your application:

```python
with proton.scope("encoder"):
    kernel_a[grid](...)
    torch.npu.synchronize()
    kernel_b[grid](...)
    torch.npu.synchronize()
```

As a decorator:

```python
@proton.scope("encoder")
def run_encoder():
    kernel_a[grid](...)
    torch.npu.synchronize()
    kernel_b[grid](...)
    torch.npu.synchronize()
```

With explicit scope boundaries:

```python
proton.enter_scope("encoder", metrics={"batch_size": 8})
kernel_a[grid](...)
torch.npu.synchronize()
proton.exit_scope("encoder")
```

The first two forms produce the same Hatchet hierarchy after the two calls:

```text
ROOT
└── encoder
    ├── kernel_a
    └── kernel_b
```

The scope node's own `metrics` can be empty because the device metrics belong to its child kernel nodes. By default, Proton Viewer displays inclusive time, which includes the children's time.

Tree mode aggregates nodes with the same name on the same call path. Their order in the tree does not indicate launch order. Use `data="trace"` to inspect individual launches in sequence.

### 4.3 Choosing between `hook=None` and `hook="triton"`

Either of the following collects basic MSPTI data for a regular Triton kernel:

```python
proton.start("basic", backend="mspti")
```

```python
proton.start("basic", backend="mspti", hook="triton")
```

If the kernel supplies no custom metrics, both configurations report the same basic metrics.

| Feature | `hook=None` | `hook="triton"` |
| --- | --- | --- |
| MSPTI kernel device execution time | Yes | Yes |
| `count` and device ID | Yes | Yes |
| Read `launch_metadata` | No | Yes |
| Custom kernel name | No | Yes |
| `flops8/16/32/64`, `bytes` | No | Yes |

<a id="proton-metadata-fn"></a>

### 4.4 Supply a kernel name and work estimates with `metadata_fn`

This FP32 vector addition kernel sets its display name and declares how many floating-point operations it performs and how many bytes it reads and writes per call.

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

Assume `x`, `y`, and `out` are FP32 NPU tensors of 4096 elements each. In the following examples, `launch()` runs one vector addition and waits for it to finish. Warm up first, then enable the Triton hook to record one call:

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

For `n_elements=4096`, one call performs 4096 additions. Two reads and one write per element account for 49152 bytes. The device ID and time in this Hatchet node are illustrative:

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

`flops32` and `bytes` are work estimates supplied by the user; `time (ns)` is the device execution time measured by MSPTI. For repeated calls on the same path, the tree sums these metrics along with the call count.

### 4.5 Distinguish phases within a scope using state

```python
session = proton.start("state_profile", backend="mspti")

with proton.scope("vector_add"):
    with proton.state("warmup"):
        launch()

    with proton.state("steady"):
        launch()

proton.finalize(session)
```

Expected hierarchy:

```text
ROOT
└── vector_add
    ├── warmup
    │   └── vector_add_kernel
    └── steady
        └── vector_add_kernel
```

### 4.6 Read the current scope depth with `proton.context.depth()`

`context.depth()` is a read-only, host-side query for the specified session. With the default shadow context, the root is at depth 0. Entering a scope increases the depth by one, and leaving it decreases the depth by one.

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

### 4.7 Pause and resume a session

```python
session = proton.start("lifecycle", backend="mspti")

launch()              # Recorded
proton.deactivate(session)
launch()              # Not recorded
proton.activate(session)
launch()              # Recorded

proton.finalize(session)
```

The expected kernel `count` is 2.

Session controls:

- `deactivate()` pauses collection and keeps the data already recorded.
- `activate()` resumes collection in the same session.
- `finalize()` writes the results and ends the session.
- Passing `None` as the session ID applies the operation to all current sessions.

### 4.8 Measure host time with `cpu_timed_scope`

```python
session = proton.start("host_time", backend="mspti")
with proton.cpu_timed_scope("host_region"):
    launch()
proton.finalize(session)
```

`host_region` also reports `cpu_time (ns)(exc)`: the wall-clock time between entering and leaving the Python scope. Here `launch()` synchronizes, so the host time includes waiting for the NPU. The child kernel's `time (ns)` is its device execution time.

### 4.9 Profile a function with the `proton.profile` decorator

```python
@proton.profile(name="decorated_run", backend="mspti")
def run():
    launch()


run()
proton.finalize()
```

The decorator starts a session when the function is entered and deactivates it when the function returns. Call `proton.finalize()` before the program ends to write the results.

## 5. Intra-kernel instrumentation

To measure a region inside a Triton kernel, mark the region and start an instrumentation session:

1. On the host, call `pl.enable_semantic("triton")` to enable instrumentation in the Triton DSL. Inside the kernel, wrap the code to measure in `with pl.scope("region_name"):`. You can nest regions or mark their boundaries explicitly with a matching pair of `pl.enter_scope` and `pl.exit_scope` calls.
2. On the host, call `proton.start(..., backend="instrumentation")`, launch the kernel, and synchronize. End the session with `proton.finalize(session)`. Calling `pl.enable_semantic` alone does not start collection.

The following `intra_add.py` example splits vector addition into `load`, `compute`, and `store` regions. The outer `kernel` scope measures the three stages together.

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

## 6. Reading the results

### 6.1 Hatchet call tree

With the default `data="tree"`, Proton writes `<name>.hatchet` when you finalize the session. The tree aggregates calls by path rather than listing every invocation separately.

**Profiling:** The file contains a call tree and a device information table. Each kernel node records its call count and cumulative device execution time. Its `device_id` identifies the corresponding entry in the device table. With `hook="triton"`, the node also carries any work estimates supplied by the kernel, such as `flops32` and `bytes`.

Example kernel node:

```json
{
  "children": [],
  "frame": {"name": "vector_add_kernel", "type": "function"},
  "metrics": {"count": 5, "device_id": "3", "device_type": "NPU", "time (ns)": 82421}
}
```

`vector_add_kernel` ran five times on device 3, for a cumulative device execution time of 82421 ns.

**Intra-kernel instrumentation:** The tree follows the regions marked inside the kernel. Nested scopes appear as parent and child nodes, each with its own cycle counts under `metrics`.

Example of a single scope node inside a kernel:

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

`cycles` is the cumulative cycle count for the region; `normalized_cycles` is its normalized cycle count. Here the `load` region recorded 700 cycles.

Both modes follow Proton's Hatchet conventions. A profiling kernel node writes `device_type` as a name (`"NPU"`); an instrumentation scope node writes the enumeration value as a string (`"2"` means NPU in Triton Ascend). The device number is `device_id`, so this example describes a region on NPU 0, not device 2.

### 6.2 Chrome Trace timeline

With `data="trace"`, Proton writes `<name>.chrome_trace`. Its `traceEvents` array contains individual events rather than totals by call path.

**Profiling:** Each recorded kernel call produces a timeline event with a kernel name, start time, and duration. For example:

```json
{"name": "vector_sub_kernel", "cat": "kernel", "ph": "X", "ts": 222.058, "dur": 30.008}
```

This call started at 222.058 µs (`ts`) and lasted 30.008 µs (`dur`).

**Intra-kernel instrumentation:** The timeline shows the boundaries of each scope inside the kernel. For nested scopes, the outer region and its inner stages appear in the same track group. The following trace shows `scoped_add` in Chrome Trace Viewer:

![Chrome Trace Viewer showing the kernel, load, compute, and store scopes for two scoped_add calls](../figures/proton_scoped_add_chrome_trace.png)

In the first group, the upper row shows the outer `kernel` scope, about 1.48 µs long. The lower row shows `load`, `compute`, and `store` in sequence; `load` takes about 0.67 µs.

### 6.3 Proton Viewer

The `proton-viewer` command is included in Triton Ascend packages built with Proton enabled. To read Hatchet call trees, install the reader dependency in the same Python environment:

```bash
python3 -m pip install llnl-hatchet
```

List the available raw and derived metrics:

```bash
proton-viewer --list vector_add_metadata.hatchet
```

To see the cumulative device execution time and call count for the vector addition in [section 4.4](#proton-metadata-fn), open its Hatchet file:

```bash
proton-viewer -m time/us,count vector_add_metadata.hatchet
```

```text
12.000 1.000 ROOT
└─ 12.000 1.000 vector_add_fp32
```

The two columns show cumulative device execution time in microseconds and call count, in that order. With the example values from [section 4.4](#proton-metadata-fn), `vector_add_fp32` ran once for 12 µs (12000 ns). `ROOT` includes its child's metrics; it does not represent an additional call.

Display the mean device execution time per call in the same file:

```bash
proton-viewer -m avg_time/us,count vector_add_metadata.hatchet
```

If `flops32` and `bytes` are available, display throughput:

```bash
proton-viewer -m flop32/s vector_add_metadata.hatchet
proton-viewer -m byte/s vector_add_metadata.hatchet
```

You can display up to two metrics at a time. Common options:

| Option | Purpose |
| --- | --- |
| `-l, --list` | List available metrics |
| `-m, --metrics` | Select up to two metrics to display |
| `-i, --include` | Keep paths matching a regular expression |
| `-e, --exclude` | Exclude matching nodes and their descendants |
| `-t, --threshold` | Filter nodes below a threshold on the first metric |
| `-d, --depth` | Limit the displayed depth |
| `--print-sorted` | Sort by metric value |
| `-diff, --diff-profile` | Compare two profiles |

## 7. Measurement guidelines

1. **Synchronize between kernels when checking individual MSPTI records.** The host launches NPU work asynchronously. To check each kernel's device execution time and call count, call `torch.npu.synchronize()` after each launch. In particular, do not pause or end the session while work is outstanding: on some systems, kernel records may be missing. Synchronizing after each launch changes how streams overlap, so do not use this measurement as the application's concurrent throughput.
2. **Warm up before measuring steady-state performance.** Unlike [do_bench_npu](./do_bench_npu_guide.md), the MSPTI backend does not run a warmup when you call `proton.start()`. Outside the session, run several calls with the same shape, dtype, and launch parameters as the measured workload, then synchronize before you start collection. Compare mean device execution time per call in the same units: `1 µs = 1000 ns`.
3. **Avoid contention on profiling channels.** Do not run Proton and another profiler such as `msprof` on the same device at the same time. Intra-kernel instrumentation also has a cost. To compare whole-kernel performance before and after an optimization, use MSPTI without intra-kernel instrumentation or run `do_bench_npu` under the same conditions.
