# Triton Ascend性能分析方法

本页介绍如何在真实昇腾NPU上采集算子耗时与流水利用率，再用仿真流水图和源码关联定位瓶颈。

## 获取性能数据

在进行性能优化之前，需要获取准确的性能数据，了解性能现状，并根据性能现状分析下一步的优化方向。MindStudio提供了多种针对Triton算子的性能测试方法，包括上板Profiling、单算子性能仿真流水图等手段。

### 上板Profiling

msProf工具用于采集和分析运行在昇腾AI处理器上的算子的关键性能指标，用户可根据输出的性能数据，快速定位算子的软、硬件性能瓶颈，提升算子性能的分析效率。

- 注：msProf工具的使用依赖CANN包中的msprof可执行文件，该文件中的接口功能和msprof op一致，该文件为CANN包自带，无需单独安装，msProf工具常用命令请参考[msProf常用命令](https://www.hiascend.com/document/detail/zh/mindstudio/82RC1/ODtools/Operatordevelopmenttools/atlasopdev_16_0082.html)。

如下命令行是一个算子上板性能数据采集的示例，可以根据自身的需要灵活组合配置参数。示例中：

- `--output`：可选参数，用于指定收集到的性能数据的存放路径；
- `--kernel-name`：可选参数，用于指定需要收集的单个kernel的性能数据；如果不指定，则只对程序运行过程中调度的第一个算子进行采集；
- `$HOME/projects/test_op.py`：算子可执行脚本。

```bash
msprof op --kernel-name=target_kernel_name --output=$HOME/projects/output python3 $HOME/projects/test_op.py
```

以示范测试用例[03-layer-norm.py](../../../third_party/ascend/unittest/autotune_ut/03-layer-norm.py)为例（不指定--output时生成的数据文件保存在当前路径下）：

```bash
# Run from the repository root.
msprof op --kernel-name=_layer_norm_fwd_fused python3 third_party/ascend/unittest/autotune_ut/03-layer-norm.py
```

- 注：以下所有采集项的结果数据含义可参考《CANN性能调优工具用户指南》中的[op_summary（算子详细信息）](https://www.hiascend.com/document/detail/zh/canncommercial/83RC1/devaids/Profiling/atlasprofiling_16_0067.html)章节。
**图1** PipeUtilization.csv（计算单元和搬运单元耗时占比）文件示例
![各算子的流水耗时与利用率统计表](../figures/time_consumed.png)

<a id="operator-simulation-pipeline"></a>

### 算子仿真流水图

算子调优工具msProf支持仿真环境下的性能数据采集和自动解析。使用msProf工具获取仿真流水图的具体方式请参考[指令流水图](https://www.hiascend.com/document/detail/zh/canncommercial/83RC1/devaids/optool/atlasopdev_16_0087.html)。
生成算子仿真流水图的命令与算子上板性能数据采集的命令类似。同样以上述`03-layer-norm.py`为例，`--soc-version`用于指定当前机器的硬件版本，可在终端中输入`npu-smi info`查看：

```bash
# Add the simulator library directory to the search path.
export LD_LIBRARY_PATH=$CANN_INSTALL_PATH/Ascend/ascend_toolkit/latest/tools/simulator/{soc-version}/lib:$LD_LIBRARY_PATH
# Run from the repository root.
msprof op simulator --kernel-name=_layer_norm_fwd_fused --soc-version={soc-version} python3 third_party/ascend/unittest/autotune_ut/03-layer-norm.py
```

- 注：上述示例`soc-version=Ascend910B3`。下面列表基于CANN 9.2.0版本整理输出。

| Ascend 910系列 | Ascend 310/310P系列 | Ascend 310B系列 | Ascend 610系列 | Ascend 920系列 | Ascend 950系列 |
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

以下两个文件中保存了获取的性能数据：

- trace.json
- visualize_data.bin

trace.json支持以下两种可视化呈现方式：

- Chrome浏览器
  在Chrome浏览器中输入`chrome://tracing`地址，并将通过msprof op simulator生成的指令流水图文件（trace.json）拖到空白处打开，键盘上输入快捷键（W：放大；S：缩小；A：左移；D：右移）可进行查看。
  **图2** Chrome浏览器时间线界面
![Chrome tracing中并列显示的SCALAR、VECTOR和MTE指令时间线](../figures/trace_json_with_chrome.png)

- [MindStudio Insight](https://www.hiascend.com/document/detail/zh/mindstudio/82RC1/GUI_baseddevelopmenttool/msascendinsightug/Insight_userguide_0005.html)可视化呈现
MindStudio Insight工具以时序图方式为用户提供指令在昇腾AI处理器上的运行情况，用户可通过分析时序图中的指令详情、指令执行时间、指令关联代码的调用栈及指令/流水间同步连线等信息，识别微观指令的时序优化点。
  **图3** MindStudio Insight时间线界面
  ![MindStudio Insight中各流水指令在同一时间轴上的执行区间](../figures/trace_json_with_insight.png)

visualize_data.bin支持在MindStudio Insight可视化呈现：

- 除了与trace.json一样可以采集到性能数据之外，visualize_data.bin还提供了与源代码（如：03-layer-norm.py）对应的指令关联看板。
  **图4** MindStudio Insight-visualize_data.bin指令关联\
  - 注：以下采集项的结果数据含义可参考《MindStudio Insight工具》的[算子调优](https://www.hiascend.com/document/detail/zh/mindstudio/82RC1/GUI_baseddevelopmenttool/msascendinsightug/Insight_userguide_0068.html)章节。
  ![MindStudio Insight的源码与关联指令视图](../figures/visualize_data_with_insight.png)

#### 仿真流水图采集Triton算子Debug版本

仿真流水图（trace.json / visualize_data.bin）默认只包含指令地址与指令名。若希望在MindStudio Insight中使用指令关联看板、查看指令对应的Triton/Python源码行与调用栈（即[查找瓶颈](#locating-bottlenecks)中的方法四），需要将算子编译为带debug_line调试信息的版本。未开启时，msprof op simulator会输出如下提示，且代码关联文件为空：

```output
[WARN] Kernel missed debug_line information. If you need code call stack, please recompile kernel with -g option
[WARN] Code call stack is empty
[WARN] Lack of code info of files
```

Triton算子无需手动添加`-g`，Triton Ascend后端通过环境变量`TRITON_DISABLE_LINE_INFO`控制是否在`bishengir-compile`命令中追加`--enable-debug-info=true`。注意Triton Ascend默认值为`true`（即默认**关闭**行号信息，与社区Triton默认开启相反），需显式置为`0`（等价于`false`）：

```bash
export TRITON_DISABLE_LINE_INFO=0
```

验证是否生效：日志中`[DEBUG] cmd_list:`一行应包含`--enable-debug-info=true`，且`Kernel missed debug_line information`告警消失。随后将`visualize_data.bin`导入MindStudio Insight，即可在指令时序图中查看每条指令关联的源码行与调用栈。

## 分析性能数据

<a id="theoretical-parameters"></a>

### 理论参数

理论性能为算子实际性能的理想目标。不同的硬件平台的硬件规格各异，理论性能可以帮助我们了解硬件的潜能，从而设定性能优化的目标。

- 搬运相关流水（MTE1/MTE2/MTE3等）的理论耗时 = 搬运数据量（单位：Byte）/ 理论带宽。例如：某款AI处理器的GM峰值带宽约为1.8TB/s，想要进行一次float数据类型、4096 * 4096大小的矩阵搬运，搬运的理论耗时是`sizeof(float) * 4096 * 4096 / 1.8 TB/s = 37.28 μs`（按照1 TB = 10^12 Byte来计算）。

> 说明：
>
> - 多条搬运指令同时存在时，会存在共享带宽的情况，并不能每条都以接近理论带宽的速率搬运数据。比如，当MTE2/MTE3同时进行GM读写时，搬运流水线的耗时应该是（MTE2搬运量 + MTE3搬运量）/ GM带宽；
> - 搬运不同大小的数据块时，对带宽的利用率（有效带宽/理论带宽）不一样。针对每次搬运数据量较小的情况，实测性能达不到理论带宽。
>
- 计算相关流水（Cube/Vector/Scalar等）的理论耗时 = 计算数据量（单位：Element）/ 理论算力。例如：某款AI处理器对float数据类型的Vector理论峰值算力为11.06 TOPS，想要进行一次32k float类型的Element单指令计算，计算的理论耗时是32k / 11.06 TOPS ≈ 2.9 ns（按照1k = 1000来计算）。

<a id="grid-vs-block-dim"></a>

### Triton Grid与msprof op中的Block Dim

Triton的`grid`与msprof op性能数据中的`Block Dim`不是同一层级的参数，分析Tiling前需要先区分：

- **Triton Grid**：Kernel Launch时配置的逻辑Program数量。例如`grid = (2560,)`表示该Kernel包含2560个逻辑Program，每个Program通过`program_id`区分自己处理的数据，与物理核数无关；
- **msprof op中的Block Dim**：任务级数据中的Block Dim列（`msprof op`为`OpBasicInfo.csv`，`msprof`为`op_summary_*.csv`），表示本次Task的切分数，对应运行时使用的核数，即启动参数`block_dim`。Block数不超过物理核数时，可理解为每个Block占用一个物理核；超过物理核数时，硬件按批次调度。

两者数值可以不同。启用auto-blockify时（见[auto-blockify：突破65,535逻辑块上限](../migration_guide/architecture_difference.md#auto-blockify)），后端会把多个逻辑Block折叠到物理核上，由核内循环依次执行，启动时`block_dim`从逻辑grid收敛到`min(逻辑Block数, 物理核数)`。例如`grid = (2560,)`的Kernel在有40个Vector核的处理器上，msprof op中显示`Block Dim: 40`属于正常现象：40个物理Block各循环处理64个逻辑Program，并非只执行了40个Program。

未启用auto-blockify（例如Kernel存在顺序依赖或未通过IR安全分析，且未应用其他Block折叠）时，`block_dim`通常等于逻辑grid，`Block Dim`可能大于物理核数，硬件按批次调度Block；Block数过多会带来Host调度开销，这也是[查找瓶颈](#locating-bottlenecks)方法二关注的问题。

分析性能数据时注意：

- `Block Dim`既不是Triton Grid，也不是任意时刻的实际并发宽度：一个物理Block可能顺序处理多个逻辑Program，硬件也可能分批次调度Block；
- 判断Tiling是否合理时，应将`Block Dim`与物理核数（Vector核数或AI Core数）比较，而不是与Triton Grid比较；
- 单个Program的计算量和搬运量由Kernel中的`BLOCK_SIZE`等参数决定，与`Block Dim`无关。

混合算子（Cube+Vector）的`Block Dim`只对应Cube核数，Vector核数记录在`Mix Block Dim`；非混合算子的`Mix Block Dim`为`N/A`。

<a id="performance-data-fields"></a>

### 性能数据字段说明

上板Profiling的任务级数据：`msprof op`写`OpBasicInfo.csv`，`msprof`写`op_summary_*.csv`；block级流水数据在`PipeUtilization.csv`。常用字段（Cube算子为`aic_*`）：

| 字段 | 含义 | 如何使用 |
|:---|:---|:---|
| `Task Duration(us)` | 该Task的总耗时（包含任务调度、设备执行和响应完成） | 优化前后对比的核心指标，先看它 |
| `Block Dim` | 本次Task的切分数，对应运行时使用的核数（见[Triton Grid与msprof op中的Block Dim](#grid-vs-block-dim)） | 与物理核数比较，判断分核是否合理 |
| `aiv_time(us)` | 每个Vector Core的执行时间（`PipeUtilization.csv`中每个block一行） | 与`Task Duration`接近时，说明该核基本占满整个Task时长 |
| `aiv_vec_time(us)`/`aiv_vec_ratio` | Vector计算流水的耗时/占比 | ratio越接近1，Vector算力利用越充分 |
| `aiv_scalar_time(us)`/`aiv_scalar_ratio` | Scalar流水的耗时/占比 | 占比最高时，瓶颈通常是标量运算或向量退化 |
| `aiv_mte2_time(us)`/`aiv_mte2_ratio` | MTE2（GM到UB搬入）耗时/占比 | 结合[理论参数](#theoretical-parameters)判断搬运是否过多、块是否过小 |
| `aiv_mte3_time(us)`/`aiv_mte3_ratio` | MTE3（UB到GM搬出）耗时/占比 | 判断写回是否成为瓶颈 |
| `aiv_icache_miss_rate` | 指令缓存缺失率 | 偏高时留意标量控制流、循环展开和指令footprint |

说明：

- 每个ratio表示该流水占该核总cycle数的比例，例如`aiv_vec_ratio`是Vector指令cycle数占`aiv_total_cycles`的比例，Cube流水使用`aic_*`/`aic_total_cycles`；反映该流水在核上的忙碌程度，非耗时除以`aiv_time`。多条流水可以并行，不能把ratio相加当作总耗时；
- 同一kernel不同block的`aiv_time`差异过大，说明核间负载不均，可结合`PipeUtilization.csv`查看；
- 不能只看单个数值：需同时做优化前后对比和[理论参数](#theoretical-parameters)理论值对比。

<a id="locating-bottlenecks"></a>

### 查找瓶颈

获取性能数据后，和理论数值差异较大的地方、耗时较长的流程被认为是“瓶颈点”。下文将介绍如何通过性能数据找到瓶颈点和对应的优化方向。完整示例见[示例：i64比较退化为标量运算](#profiling-example)。

- 方法一：通过上板Profiling分析流水情况 \
查看上板Profiling解析后的任务级数据（`msprof op`为`OpBasicInfo.csv`，`msprof`为`op_summary_*.csv`）和`PipeUtilization.csv`（block级）分析流水情况。
![_layer_norm_fwd_fused各场景的算子耗时和流水利用率](../figures/performance_analysis_analyse_data_op_summary.png)

    每条流水线的利用率理想情况下应为100%，没有达到100%的流水就可能有提升空间。上图示例中为某款AI处理器上获取的数据，可以看到Vector算子_layer_norm_fwd_fused的第一个场景中，Vector流水的利用率aiv_vec_ratio小于10%，判断未充分发挥算力；Scalar流水的利用率aiv_scalar_ratio已经在60%左右，判断Scalar是最长的流水。

    当Scalar是最长的流水时：需要分析算子源码中是否对标量值进行复杂的运算，昇腾的SIMD微架构更适合多数据并行计算；另一种可能性是，由于一部分指令在硬件上不支持特定的数据类型，Triton栈将向量计算退化为标量计算。需要结合流水和标量优化手段进行优化，可参考方法三、查看仿真流水图，以及方法四、查看代码热点的情况进一步分析。

    对于更一般的情况，例如MTE2搬运的实际场景：三个输入矩阵的shape分别为(128,128)、(128,1)、(128,1)，数据类型为float16。当前算法为Two-pass方法，因此有三次X的搬入，以及W、B的各一次搬入，由此可以计算出总共需要搬运的数据量，继而通过[理论参数](#theoretical-parameters)中介绍的搬运流水理论耗时计算方法计算出理论值为`sizeof(float16) * (128 * 128 * 3 + 128 + 128) / 1.8 TB/s ≈ 55ns`（按照1 TB = $10^{12}$ Byte来计算），与实际性能数据aiv_mte2_time存在比较大的差距。经分析，输入数据的总大小小于UB空间的大小（A2型号为192KB）。因此MTE2时间过长可能是分块（Tiling）得到的基本块太小，导致发射冗余的搬运指令。需要结合流水优化和Tiling优化手段进行优化。可参考方法三，查看仿真流水图，进一步分析各条流水的情况。

- 方法二：通过上板Profiling分析Tiling情况 \
先前示例中使用的AI处理器，可以通过硬件平台查看到有48个Vector核，_layer_norm_fwd_fused算子是一个纯Vector算子，但是有些场景下发了过多的Block（Block Dim > 48），造成Host调度开销过大。那么下一步的主要优化方向为Tiling优化。`Block Dim`与Triton Grid的关系见[Triton Grid与msprof op中的Block Dim](#grid-vs-block-dim)。

- 方法三：通过仿真流水图分析流水情况 \
![Vector核的MTE2与VECTOR流水上反复出现空白区间](../figures/performance_analysis_analyse_data_waveform.png) \
    上图示例中为某款AI处理器仿真器上获取的数据，可以看到Vector核的SCALAR以及FLOWCTRL的指令饱和，可以结合算子逻辑分析，是否存在过多标量计算以及不支持的向量化操作。下一步的主要优化方向为标量计算优化。另一方面，可以看到Vector核的相关流水（veccore0的MTE2、VECTOR等）有规律性的断流现象，即大量无操作的空白段。可以结合算子逻辑分析，是否存在基本块切分过小等因素导致断流。主要优化方向为流水优化，其次结合Tiling优化和内存优化等手段进一步提升Vector流水利用率。

- 方法四：通过代码热点分析情况 \
![左侧load源码关联到右侧按运行周期排序的汇编指令](../figures/performance_analysis_analyse_data_code_mapping.png) \
    上图示例中为某款AI处理器仿真器上获取的数据，可以看到左侧load接口对应到右侧的一组汇编指令中（已筛选仅显示代码行相关指令，并按运行周期数降序排序），标量指令占比高，不符合load作为访存接口应该是MTE占比高的情况。因此主要优化方向为标量计算。

<a id="profiling-example"></a>

### 示例：i64/i32的compare在NPU上无法启用Vector导致向量计算转为标量计算

`npu_vector_cmp_kernel`中的`xbar = tl.where(cols < N, x - mean, 0.0)`在i64比较下退化为逐元素标量计算。下面从性能数据定位该问题并优化复测。kernel代码见步骤5，`test_op.py`为包含该kernel的测试脚本。

#### 步骤1：采集数据

上板采集：

```bash
msprof op --kernel-name=npu_vector_cmp_kernel --output=./prof_before python3 test_op.py
```

需要指令级信息时，按[算子仿真流水图](#operator-simulation-pipeline)采集仿真数据（先设置`TRITON_DISABLE_LINE_INFO=0`保留源码行号）。分析产物：

| 产物 | 内容 | 用途 |
|:---|:---|:---|
| `OpBasicInfo.csv`/`op_summary_*.csv` | 每个Task一行：Task Duration、Block Dim等 | 判断总耗时和分核 |
| `PipeUtilization.csv` | 每个block一行：各流水的time/ratio | 判断瓶颈流水、核间是否均衡 |
| `trace.json`/`visualize_data.bin` | 仿真得到的指令级时间线/源码关联 | 定位到具体代码行 |
| MindStudio Insight | 可视化`visualize_data.bin` | 查看热点行的指令类型和调用栈 |

纯Device侧耗时基线可参考[`do_bench_npu`指导](./do_bench_npu_guide.md)。

#### 步骤2：分析Task Duration和Block Dim

- 先分析`Task Duration(us)`是否明显高于[理论参数](#theoretical-parameters)估算的耗时；
- `Block Dim`用于判断分核：纯Vector算子与Vector核数比较；远超核数且未折叠时，关注Host调度开销（见[查找瓶颈](#locating-bottlenecks)方法二）；
- 优化前后使用同一采集配置和shape，避免把数据波动误判为收益。

#### 步骤3：分析流水指标，判断瓶颈类型

字段含义见[性能数据字段说明](#performance-data-fields)，示例见[方法一](#locating-bottlenecks)的op_summary图。判断顺序：

- 先找`time`或`ratio`最高的流水：`aiv_scalar_ratio`高说明Scalar是长流水，`aiv_mte2_ratio`/`aiv_mte3_ratio`高说明搬运是瓶颈，`aiv_vec_ratio`高说明计算密集；
- 本例`aiv_scalar_time`/`aiv_scalar_ratio`明显高于Vector流水，MTE2/MTE3占比不高，瓶颈在标量计算而非搬运；
- 实际耗时远高于[理论参数](#theoretical-parameters)估算值时，怀疑指令退化或访问模式问题；
- 所有流水占比都不高但`Task Duration`很长时，怀疑流水断流、同步等待或负载不均。

#### 步骤4：用仿真流水图和代码热点定位

定位方法见[方法三](#locating-bottlenecks)、[方法四](#locating-bottlenecks)的配图。

- SCALAR/FLOWCTRL长时间饱和、VECTOR/MTE2出现空白段时，瓶颈在标量计算；
- 在MindStudio Insight中导入`visualize_data.bin`，按周期数排序找到热点行；
- 本例热点行为`xbar = tl.where(cols < N, x - mean, 0.0)`，对应大量SCALAR指令；
- 若i64比较未映射为向量`vcmp`而是逐元素标量循环，即可确认“i64比较退化”。

#### 步骤5：实施优化

原因：i64比较在部分场景无法使用Vector，`tl.where`退化为逐元素标量计算。将比较操作数转为int32或fp32即可用向量`vcmp`完成比较：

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

-   xbar = tl.where(cols < N, x - mean, 0.0) # N is the number of columns.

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

注意事项：

- 转int32要求取值在int32范围内；
- 转fp32要求数值能被f32精确表示（大i64值可能丢精度），否则拆分比较或避免i64比较；
- 比较值来自常量/`arange`且被编译器折叠时可能观察不到退化，以实际Scalar占比和代码热点为准。

#### 步骤6：复测并判断优化效果

用同一配置重新采集，对比：

- `Task Duration`是否下降；
- `aiv_scalar_time`/`aiv_scalar_ratio`是否下降，`aiv_vec_ratio`是否上升；
- `Block Dim`和MTE2/MTE3占比是否变化，瓶颈是否转移；
- 主要指标没有改善时，先确认优化是否生效（见下文）。

**优化前后数据对比图**（同一采集配置）

![优化前后数据对比图](../figures/optimization.png)

标量占比未下降时，先检查IR/汇编中是否出现向量`vcmp`、`cols_cmp`是否被折叠；若优化已生效仍无改善，说明瓶颈不在该比较，回到步骤3继续分析。

#### 典型性能分析检查清单

| 序号 | 分析方向 | 判断 | 优化方向 |
|:---|:---|:---|:---|
| 1 | `Task Duration`、`Block Dim` | 总耗时是否偏高、分核是否合理 | Tiling、grid调整 |
| 2 | 各流水time/ratio | 哪条流水最长 | 标量/搬运/计算优化 |
| 3 | 理论值对比 | 离理论带宽/算力还有多少差距 | Tiling、对齐、减少冗余搬运 |
| 4 | 仿真流水图/代码热点 | 是否断流、热点指令类型 | 流水优化、向量化、dtype调整 |
| 5 | 复测对比 | 指标是否改善、瓶颈是否转移 | 确认收益，进入下一轮优化 |
