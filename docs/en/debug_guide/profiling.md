# Triton Ascend Performance Analysis Method

Use `msprof` to collect performance data for a Triton kernel, then compare pipeline utilization and transfer times to locate its bottleneck.

## Obtaining Performance Data

Before performance optimization, you need to obtain accurate performance data, understand the current performance status, and analyze the next optimization direction based on the current performance status. MindStudio provides multiple methods for testing the performance of the Triton operator, including board profiling and single-operator performance simulation pipeline.

### Board Profiling

The msProf performance analysis tool is used to collect and analyze key performance metrics of operators running on Ascend AI Processors. You can efficiently locate software and hardware performance bottlenecks of operators based on the output performance data, thereby enhancing the overall efficiency of operator performance analysis.

- Note: The msProf tool depends on the msprof executable file in the CANN package. The interface functions in this file are the same as those in msprof op. This file is provided by the CANN package and does not need to be installed separately. For details about common msProf commands, see [Common msProf Commands](https://www.hiascend.com/document/detail/zh/mindstudio/82RC1/ODtools/Operatordevelopmenttools/atlasopdev_16_0082.html).

The following command is an example of collecting performance data of an operator on a board. You can flexibly combine and configure parameters as required. In the example:

- `--output`: an optional parameter for specifying the path for storing the collected performance data;
- `--kernel-name`: an optional parameter for specifying the performance data of a single kernel to be collected. If it is not specified, only the first operator scheduled during the program execution is collected;
- `$HOME/projects/test_op.py`: the executable script of the operator.

```bash
msprof op --kernel-name=target_kernel_name --output=$HOME/projects/output python3 $HOME/projects/test_op.py
```

The following uses the [03-layer-norm.py](../../../third_party/ascend/unittest/autotune_ut/03-layer-norm.py) test case as an example (the generated data file is saved in the current path when `--output` is omitted):

```bash
# Run from the repository root.
msprof op --kernel-name=_layer_norm_fwd_fused python3 third_party/ascend/unittest/autotune_ut/03-layer-norm.py
```

- Note: For details about the result data of all the following collection items, see [op_summary (Operator Details)](https://www.hiascend.com/document/detail/zh/canncommercial/83RC1/devaids/Profiling/atlasprofiling_16_0067.html) in the *CANN Performance Optimization Tool User Guide*.
**Figure 1** PipeUtilization.csv (ratios of time taken by compute units and MTEs)
![Time spent in the layer-normalization pipeline stages](../figures/time_consumed.png)

<a id="operator-simulation-pipeline"></a>

### Operator Simulation Pipeline Diagram

The operator optimization tool msProf supports profile data collection and automatic parsing in a simulation environment. For details about how to obtain the simulation pipeline diagram by using the msProf tool, see [Pipeline diagram](https://www.hiascend.com/document/detail/zh/canncommercial/83RC1/devaids/optool/atlasopdev_16_0087.html).
The command for generating the operator simulation pipeline diagram is similar to that for collecting operator board performance data. The preceding `03-layer-norm.py` is used as an example. `--soc-version` is used to specify the hardware version of the current machine. You can enter `npu-smi info` in the terminal to view the hardware version.

```bash
# Path of the source simulator
export LD_LIBRARY_PATH=$CANN_INSTALL_PATH/Ascend/ascend_toolkit/latest/tools/simulator/{soc-version}/lib:$LD_LIBRARY_PATH
# Run from the repository root.
msprof op simulator --kernel-name=_layer_norm_fwd_fused --soc-version={soc-version} python3 third_party/ascend/unittest/autotune_ut/03-layer-norm.py
```

- Note: In the preceding example, `soc-version=Ascend910B3`. The following table is generated based on the CANN 9.2.0 version.

| Ascend 910 series | Ascend 310 / 310P series | Ascend 310B series | Ascend 610 series | Ascend 920 series | Ascend 950 series |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Ascend910A | Ascend310 | Ascend310B1 | Ascend610 | Ascend920A | Ascend950PR_950x |
| Ascend910B | Ascend310P1 | Ascend310B2 | Ascend610Lite | - | Ascend950PR_950y |
| Ascend910B1 | Ascend310P2 | Ascend310B3 | - | - | Ascend950PR_950z |
| Ascend910B2 | Ascend310P3 | Ascend310B4 | - | - | Ascend950PR_9571 |
| Ascend910B2C | Ascend310P4 | - | - | - | Ascend950PR_9572 |
| Ascend910B3 | Ascend310P5 | - | - | - | Ascend950PR_9573 |
| Ascend910B4 | Ascend310P7 | - | - | - | Ascend950PR_9574 |
| Ascend910PremiumA | - | - | - | - | Ascend950PR_9575 |
| Ascend910ProA | - | - | - | - | Ascend950PR_9576 |
| Ascend910ProB | - | - | - | - | Ascend950PR_9577 |
| Ascend910_9362 | - | - | - | - | Ascend950PR_9578 |
| Ascend910_9372 | - | - | - | - | Ascend950PR_957b |
| Ascend910_9381 | - | - | - | - | Ascend950PR_957c |
| Ascend910_9382 | - | - | - | - | Ascend950PR_957d |
| Ascend910_9391 | - | - | - | - | Ascend950PR_9581 |
| Ascend910_9392 | - | - | - | - | Ascend950PR_9582 |
| - | - | - | - | - | Ascend950PR_9583 |
| - | - | - | - | - | Ascend950PR_9584 |
| - | - | - | - | - | Ascend950PR_9585 |
| - | - | - | - | - | Ascend950PR_9586 |
| - | - | - | - | - | Ascend950PR_9587 |
| - | - | - | - | - | Ascend950PR_9588 |
| - | - | - | - | - | Ascend950PR_9589 |
| - | - | - | - | - | Ascend950PR_958a |
| - | - | - | - | - | Ascend950PR_958b |
| - | - | - | - | - | Ascend950PR_9591 |
| - | - | - | - | - | Ascend950PR_9592 |
| - | - | - | - | - | Ascend950PR_9595 |
| - | - | - | - | - | Ascend950PR_9596 |
| - | - | - | - | - | Ascend950PR_9599 |
| - | - | - | - | - | Ascend950PR_95A1 |
| - | - | - | - | - | Ascend950PR_95A2 |

The following two files save the obtained performance data:

- trace.json
- visualize_data.bin

The trace.json file supports the following two visualized display modes:

- Chrome browser
  Enter the `chrome://tracing` address in the address box of the Chrome browser, drag the instruction pipeline file (**trace.json**) generated by msprof op simulator to the blank area, and press the shortcut keys on the keyboard (**W**: zoom in; **S**: zoom out; **A**: move left; **D**: move right) to view the file.
  **Figure 2** Timeline page on Chrome
![Instruction timeline in Chrome tracing](../figures/trace_json_with_chrome.png)

- [MindStudio Insight](https://www.hiascend.com/document/detail/zh/mindstudio/82RC1/GUI_baseddevelopmenttool/msascendinsightug/Insight_userguide_0005.html) visualized display
MindStudio Insight provides the running status of instructions on the Ascend AI Processor in a sequence diagram. Users can identify the sequence optimization points of micro instructions by analyzing the instruction details, instruction execution time, call stack of the code associated with the instruction, and synchronization lines between instructions and pipelines in the sequence diagram.
  **Figure 3** Timeline page on MindStudio Insight
  ![Instruction timeline in MindStudio Insight](../figures/trace_json_with_insight.png)

The **visualize_data.bin** file can be visualized on MindStudio Insight.

- In addition to collecting performance data like **trace.json**, **visualize_data.bin** also provides an instruction association dashboard corresponding to the source code (for example, **03-layer-norm.py**).
  **Figure 4** MindStudio Insight-visualize_data.bin instruction association
  - Note: For details about the result data of the following collection items, see [Operator Optimization](https://www.hiascend.com/document/detail/zh/mindstudio/82RC1/GUI_baseddevelopmenttool/msascendinsightug/Insight_userguide_0068.html) in *MindStudio Insight*.
  ![Instruction associations and source code in MindStudio Insight](../figures/visualize_data_with_insight.png)

#### Building a Debug Version of a Triton Kernel for Simulation Pipeline Profiling

By default, the simulation pipeline files (`trace.json` / `visualize_data.bin`) contain only instruction addresses and instruction names. To use the instruction-correlation panel in MindStudio Insight — i.e. to view the Triton/Python source line and call stack associated with each instruction (Method 4 in [Locating Bottlenecks](#locating-bottlenecks)) — the kernel must be built with `debug_line` debug information. When this is disabled, `msprof op simulator` emits the following warnings and the code-correlation files are empty:

```output
[WARN] Kernel missed debug_line information. If you need code call stack, please recompile kernel with -g option
[WARN] Code call stack is empty
[WARN] Lack of code info of files
```

A Triton kernel does not need a manual `-g`. The Triton Ascend backend controls whether `--enable-debug-info=true` is appended to the `bishengir-compile` command via the environment variable `TRITON_DISABLE_LINE_INFO`. Note that Triton Ascend defaults this to `true` (i.e. line-number information is **off** by default, the opposite of upstream Triton, which enables it by default), so it must be set to `0` (equivalent to `false`) explicitly:

```bash
export TRITON_DISABLE_LINE_INFO=0
```

To verify it took effect: the `[DEBUG] cmd_list:` line in the log should now include `--enable-debug-info=true`, and the `Kernel missed debug_line information` warning should disappear. After that, import `visualize_data.bin` into MindStudio Insight to view the source line and call stack associated with each instruction in the instruction timeline.

## Analyzing Performance Data

<a id="theoretical-parameters"></a>

### Theoretical Parameters

The theoretical performance is the ideal objective of the actual performance of the operator. Different hardware platforms have different hardware specifications. Theoretical performance helps us understand the potential of hardware and set performance optimization objectives.

- Theoretical time required for transfer-related pipelines (such as MTE1, MTE2, and MTE3) = Data volume (unit: byte)/Theoretical bandwidth. For example, if the peak GM bandwidth of an AI processor is about 1.8 TB/s, the theoretical time required for transferring a float-type matrix of size 4096 x 4096 is `sizeof(float) x 4096 x 4096/1.8 TB/s = 37.28 μs` (calculated based on 1 TB = 10^12 B).

> Note:
>
> - If multiple transfer instructions exist at the same time, the bandwidth is shared. Data cannot be moved at a rate close to the theoretical bandwidth. For example, if the MTE2 and MTE3 read and write the GM at the same time, the time consumed by the transfer pipeline is (MTE2 transfer volume + MTE3 transfer volume)/GM bandwidth.
> - The bandwidth usage (effective bandwidth/theoretical bandwidth) varies according to the size of data blocks to be transferred. If the amount of data transferred each time is small, the actual performance cannot reach the theoretical bandwidth.
>
- Theoretical time required for compute-related pipelines (such as Cube, Vector, and Scalar) = Data volume (unit: element)/Theoretical computing power. For example, if the theoretical peak computing power of a certain AI processor for float data type vectors is 11.06 TOPS, the theoretical time required for performing a single instruction computation of 32k float elements is 32k/11.06 TOPS = 3 ns (calculated based on 1k = 1000).

<a id="grid-vs-block-dim"></a>

### Triton Grid vs. Block Dim in msprof op

The Triton `grid` and the `Block Dim` in msprof op performance data are different concepts at different levels. Distinguish them before analyzing tiling:

- **Triton grid**: the number of logical programs configured at kernel launch. For example, `grid = (2560,)` means the kernel contains 2560 logical programs, each identified by `program_id`; this count is independent of the physical core count.
- **Block Dim in msprof op**: the Block Dim column of the task-level data (`OpBasicInfo.csv` from `msprof op`, `op_summary_*.csv` from `msprof`), which is the number of task splits and corresponds to the number of cores used at runtime, that is, the launch parameter `block_dim`. When the block count does not exceed the physical core count, each block can be understood as occupying one physical core; when it does, the hardware schedules blocks in batches.

The two values can differ. With auto-blockify enabled (see [Auto-Blockify: Lifting the 65,535 Logical-Block Limit](../migration_guide/architecture_difference.md#auto-blockify)), the backend folds multiple logical blocks onto physical cores and runs them sequentially in an in-core loop, and the launch clamps `block_dim` from the logical grid to `min(number of logical blocks, physical core count)`. For example, a kernel with `grid = (2560,)` may report `Block Dim: 40` on a processor with 40 vector cores. This is expected: the 40 physical blocks each process 64 logical programs in a loop; it does not mean that only 40 programs are executed.

Without auto-blockify (for example, when the kernel has ordering dependencies or does not pass IR safety analysis, and no other block folding applies), `block_dim` normally equals the logical grid and `Block Dim` may exceed the physical core count. The hardware then schedules blocks in batches, and too many blocks cause host scheduling overhead, which is what method 2 of [Locating Bottlenecks](#locating-bottlenecks) focuses on.

When analyzing performance data:

- `Block Dim` is neither the Triton grid nor the instantaneous concurrency width: a physical block may process several logical programs sequentially, and the hardware may schedule blocks in batches.
- To judge whether tiling is reasonable, compare `Block Dim` with the physical core count (vector core count or AI Core count), not with the Triton grid.
- The work per program (data moved and computed) is determined by kernel parameters such as `BLOCK_SIZE`, not by `Block Dim`.

For mixed Cube+Vector operators, `Block Dim` covers only the Cube cores; the Vector core count is recorded in `Mix Block Dim` (`N/A` for non-mixed operators).

<a id="performance-data-fields"></a>

### Performance Data Fields

Task-level board profiling data: `msprof op` writes `OpBasicInfo.csv`, `msprof` writes `op_summary_*.csv`; block-level pipeline data is in `PipeUtilization.csv`. Common fields (Cube operators use `aic_*`):

| Field | Meaning | How to use it |
|:---|:---|:---|
| `Task Duration(us)` | Total task time (task scheduling, device execution, and response completion) | Primary metric for before/after comparison; check it first |
| `Block Dim` | Number of task splits, corresponding to the number of cores used at runtime (see [Triton Grid vs. Block Dim in msprof op](#grid-vs-block-dim)) | Compare with the physical core count to judge block partitioning |
| `aiv_time(us)` | Execution time of each Vector Core (one row per block in `PipeUtilization.csv`) | When close to `Task Duration`, the core is busy for most of the task |
| `aiv_vec_time(us)`/`aiv_vec_ratio` | Vector pipeline time/share | The closer the ratio is to 1, the better the Vector utilization |
| `aiv_scalar_time(us)`/`aiv_scalar_ratio` | Scalar pipeline time/share | When it dominates, the bottleneck is usually scalar computation or vector fallback |
| `aiv_mte2_time(us)`/`aiv_mte2_ratio` | MTE2 (GM to UB) time/share | Use [Theoretical Parameters](#theoretical-parameters) to check for excessive or small-block transfers |
| `aiv_mte3_time(us)`/`aiv_mte3_ratio` | MTE3 (UB to GM) time/share | Check whether write-back is the bottleneck |
| `aiv_icache_miss_rate` | Instruction cache miss rate | A high value suggests scalar control flow, loop unrolling, or instruction footprint issues |

Notes:

- Each ratio is the share of the core's total cycles used by that pipeline: for example, `aiv_vec_ratio` is Vector instruction cycles divided by `aiv_total_cycles`; Cube pipelines use `aic_*`/`aic_total_cycles`. It measures how busy the pipeline is, not time divided by `aiv_time`. Pipelines can run concurrently, so ratios must not be added up as total time.
- Large `aiv_time` differences across blocks of the same kernel indicate load imbalance; check `PipeUtilization.csv`.
- Judge performance against both the before/after comparison and the theoretical values from [Theoretical Parameters](#theoretical-parameters).

<a id="locating-bottlenecks"></a>

### Locating Bottlenecks

After the performance data is obtained, processes that deviate significantly from theoretical values or consume excessive time are identified as "bottlenecks." The following describes how to find bottlenecks and corresponding optimization directions based on performance data. See [Example: i64/i32 Comparison Scalar Fallback](#profiling-example) for a complete walkthrough.

- Method 1: Use board profiling to analyze the pipeline.
View the task-level data (`OpBasicInfo.csv` from `msprof op`, or `op_summary_*.csv` from `msprof`) and `PipeUtilization.csv` (block level) produced by board profiling to analyze the pipeline.
![Pipeline utilization columns in the layer-normalization op_summary report](../figures/performance_analysis_analyse_data_op_summary.png)

    In ideal cases, the utilization rate of each pipeline should be 100%. Any pipeline falling short of this target represents room for improvement. The preceding figure shows the data obtained from an AI processor. In the first scenario of the Vector operator _layer_norm_fwd_fused, the Vector pipeline utilization **aiv_vec_ratio** is less than 10%, indicating that the computing power is not fully utilized. The Scalar pipeline utilization **aiv_scalar_ratio** is about 60%, indicating that Scalar is the longest pipeline. \
    When Scalar is the longest pipeline, analyze whether complex operations are performed on scalar values in the operator source code. The SIMD microarchitecture of Ascend is more suitable for multi-data parallel computing. Another possibility is that the Triton stack degrades vector computing to scalar computing because some instructions do not support specific data types on the hardware. Optimization should involve both pipeline and scalar optimization methods. For details, see method 3 to view the simulation pipeline diagram and method 4 to view the code hotspots for further analysis. \
    For more general cases such as MTE2 data transfer and actual scenarios: The shapes of the three input matrices are (128,128), (128,1), and (128,1), respectively, and the data type is float16. The current algorithm uses the two-pass method. Therefore, X is moved in for three times, and W and B are moved in for one time. The total amount of data to be transferred can be calculated accordingly. The theoretical value calculated based on the method described in the [Theoretical Parameters](#theoretical-parameters) section is `sizeof(float16) *(128* 128 * 3 + 128 + 128)/1.8 TB/s ≈ 55 ns` (calculated based on 1 TB = 10^12 B), which is greatly different from the actual performance data aiv_mte2_time. Analysis shows the total input size is smaller than the Unified Buffer (UB) capacity (192 KB for the A2 model). Therefore, if the MTE2 time is excessive, the tile (the portion of the input processed per iteration) may be too small, triggering redundant transfer instructions. In this case, pipeline optimization and tiling optimization are required, you can refer to method 3 to view the simulation pipeline diagram and analyze each pipeline for further analysis.

- Method 2: Use board profiling to analyze the tiling.
The AI processor used in the previous example has 48 vector cores. The _layer_norm_fwd_fused operator is a pure vector operator. However, in some scenarios, too many blocks (Block Dim > 48) are delivered, causing excessive host scheduling overhead. In this case, the next step is to optimize the tiling. For the relationship between `Block Dim` and the Triton grid, see [Triton Grid vs. Block Dim in msprof op](#grid-vs-block-dim).

- Method 3: Use the simulation pipeline diagram to analyze the pipeline.
![Scalar and Vector pipeline activity in the simulator timeline](../figures/performance_analysis_analyse_data_waveform.png) \
    The preceding figure shows the data obtained from an AI processor simulator. It can be seen that the SCALAR and FLOWCTRL instructions of the Vector core are saturated. You can analyze the operator logic to check whether there are too many scalar computations and unsupported vectorization operations. The next step is to optimize scalar computation. On the other hand, the related pipelines (such as MTE2 and VECTOR of veccore0) of the Vector core are regularly interrupted, that is, there are a large number of blank segments without operations. You can analyze the operator logic to check whether the stream interruption is caused by small basic block splitting. The main optimization direction is pipeline optimization. In addition, the vector pipeline utilization is further improved using tiling optimization and memory optimization.

- Method 4: Analyze the code hotspot.
![Source code mapped to instructions in the selected time interval](../figures/performance_analysis_analyse_data_code_mapping.png) \
    The preceding figure shows the data obtained from an AI processor simulator. The load interface on the left corresponds to a group of assembly instructions on the right (only instructions related to code lines are displayed and sorted in descending order by cycle count). The high proportion of scalar instructions is inconsistent with the scenario where the MTE proportion should be high when load is used as the memory access interface. Therefore, the main optimization direction is scalar calculation.

<a id="profiling-example"></a>

### Example: i64/i32 Comparison Failing to Vectorize on NPU, Leading to Scalar Fallback

In `npu_vector_cmp_kernel`, `xbar = tl.where(cols < N, x - mean, 0.0)` falls back to per-element scalar computation under i64 comparison. The steps below locate the issue from profiling data and verify the fix. Kernel code: step 5 diff; `test_op.py`: test script containing the kernel.

#### Step 1: Collect Data

Board profiling:

```bash
msprof op --kernel-name=npu_vector_cmp_kernel --output=./prof_before python3 test_op.py
```

For instruction-level data, collect a simulation trace as described in [Operator Simulation Pipeline Diagram](#operator-simulation-pipeline) (set `TRITON_DISABLE_LINE_INFO=0` to keep source line information). Artifacts:

| Artifact | Content | Purpose |
|:---|:---|:---|
| `OpBasicInfo.csv`/`op_summary_*.csv` | One row per task: Task Duration, Block Dim, etc. | Judge total time and block partitioning |
| `PipeUtilization.csv` | One row per block: pipeline time/ratio | Identify the bottleneck pipeline and check load balance |
| `trace.json`/`visualize_data.bin` | Instruction timeline and source correlation from simulation | Locate the exact source line |
| MindStudio Insight | Visualizes `visualize_data.bin` | Inspect instruction types and call stacks of hotspot lines |

For a pure Device-side baseline, see the [`do_bench_npu` guide](./do_bench_npu_guide.md).

#### Step 2: Analyze Task Duration and Block Dim

- First check whether `Task Duration(us)` is clearly above the estimate from [Theoretical Parameters](#theoretical-parameters);
- `Block Dim` shows block partitioning: compare it with the Vector core count for a pure Vector operator; if it far exceeds the core count without folding, watch host scheduling overhead (see method 2 in [Locating Bottlenecks](#locating-bottlenecks));
- Use the same collection configuration and shapes before and after optimization to avoid mistaking run-to-run variance for a gain.

#### Step 3: Analyze Pipeline Metrics and Identify the Bottleneck

Field definitions: [Performance Data Fields](#performance-data-fields); examples: the op_summary figure in [Method 1](#locating-bottlenecks). Judge in this order:

- Find the pipeline with the highest `time`/`ratio`: a high `aiv_scalar_ratio` means Scalar is the longest pipeline; a high `aiv_mte2_ratio`/`aiv_mte3_ratio` means data movement is the bottleneck; a high `aiv_vec_ratio` means compute-bound;
- Here `aiv_scalar_time`/`aiv_scalar_ratio` are clearly higher than the Vector pipelines while MTE2/MTE3 are not dominant, so the bottleneck is scalar computation, not data movement;
- If the actual time is far above the [Theoretical Parameters](#theoretical-parameters) estimate, suspect instruction fallback or an inefficient access pattern;
- If no pipeline has a high share but `Task Duration` is long, suspect pipeline bubbles, synchronization waits, or load imbalance.

#### Step 4: Locate the Hotspot Code

To locate the hotspot, see the figures in [Method 3](#locating-bottlenecks) and [Method 4](#locating-bottlenecks).

- If SCALAR/FLOWCTRL stay saturated while VECTOR and MTE2 have blank segments, scalar computation is the bottleneck;
- Import `visualize_data.bin` into MindStudio Insight and sort by cycle count to find the hotspot line;
- Here the hotspot is `xbar = tl.where(cols < N, x - mean, 0.0)`, mapping to many SCALAR instructions;
- If the i64 comparison is lowered to a per-element scalar loop instead of a vector `vcmp`, the fallback is confirmed.

#### Step 5: Apply the Optimization

Cause: i64 comparison cannot use Vector in some cases, so `tl.where` falls back to per-element scalar computation. Converting the operands to int32 or fp32 enables vector `vcmp`:

```diff
import triton
import triton.language as tl

@triton.jit
def npu_vector_cmp_kernel(
    X,                 # [Tensor] input tensor (row x col)
    Out,               # [Tensor] output tensor (row x col)
    Mean,              # [Vector] mean tensor (row, ) of X
    Rstd,              # [Vector] std tensor (row, ) of X
    stride_x_row,      # [Scalar] stride of row in X
    stride_out_row,    # [Scalar] stride of row in Out, normally equals to stride_x_row
    M,                 # [Scalar] row number
    N,                 # [Scalar] col number
    eps,               # [Scalar] epsilon to avoid division by zeros
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr
):
    """
    an example of layernorm to checkout Vector Cmp
    Out = ((X - E[X]) / sqrt(V[X] + eps)) on dim -1

    just for easy case, we assume that:
    1. BLOCK_N >= X.shape(-1), group_n = 0 only
    2. BLOCK_M = 1, group_m = range(0, row, 1)
    """
    group_m = tl.program_id(0)
    group_n = tl.program_id(1)
    row = group_m

    # calculate index & offset
    Mean = Mean + group_n * M
    Rstd = Rstd + group_n * M
    X = X + row * stride_x_row + group_n * N
    Out = Out + row * stride_out_row + group_n * N

    cols = tl.arange(0, BLOCK_N).to(tl.int64)  # force i64 comparison
    x = tl.load(X + cols, mask=cols < N, other=0.0).to(tl.float32)

    # calculate mean & rstd
    mean = tl.sum(x, axis=0) / N
    tl.store(Mean + row, mean)

-   xbar = tl.where(cols < N, x - mean, 0.0) # N is the column count.

+   # change cols(i64) into cols_cmp(f32) to enable vector processing
+   cols_cmp = cols.to(tl.float32)
+   xbar = tl.where(cols_cmp < N, x - mean, 0.0)

    var = tl.sum(xbar * xbar, axis=0) / N
    rstd = 1 / tl.sqrt(var + eps)
    tl.store(Rstd + row, rstd)

    # calculate Out
    mask = cols < N
    out = (x - mean) * rstd
    tl.store(Out + cols, out, mask=mask)
```

Notes:

- int32 requires the values to fit in the int32 range;
- fp32 requires the values to be exactly representable in f32 (large i64 values may lose precision); otherwise split the comparison or avoid i64 comparison;
- If the comparison values come from constants/`arange` and are folded by the compiler, the fallback may not be observable; rely on the collected Scalar share and code hotspots.

#### Step 6: Re-measure and Judge the Result

Collect again with the same configuration and compare:

- Whether `Task Duration` decreases;
- Whether `aiv_scalar_time`/`aiv_scalar_ratio` decrease and `aiv_vec_ratio` increases;
- Whether `Block Dim` and the MTE2/MTE3 shares change, and whether the bottleneck moves to another pipeline;
- If the main metrics do not improve, first confirm the optimization took effect (see below).

**Before/after data comparison** (same collection configuration)

![Comparison of scalar execution time and ratio before and after optimization](../figures/optimization.png)

If the Scalar share does not drop, first check the IR/assembly for a vector `vcmp` and whether `cols_cmp` is folded away; if the optimization took effect and nothing improved, the comparison is not the bottleneck — return to step 3.

#### Typical Performance Analysis Checklist

| No. | Analysis Area | Judgment | Optimization Direction |
|:---|:---|:---|:---|
| 1 | `Task Duration`, `Block Dim` | Whether the total time and block partitioning are reasonable | Tiling, grid adjustments |
| 2 | Pipeline times/ratios | Which pipeline is longest | Scalar, transfer, or compute optimization |
| 3 | Comparison with theoretical values | Gap to theoretical bandwidth/compute | Tiling, alignment, fewer redundant transfers |
| 4 | Simulation timeline/code hotspots | Bubbles and hotspot instruction types | Pipeline optimization, vectorization, dtype changes |
| 5 | Re-measurement | Whether metrics improve and the bottleneck moves | Confirm the gain and start the next optimization round |
