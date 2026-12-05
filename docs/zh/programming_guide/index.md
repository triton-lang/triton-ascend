# Triton算子开发指南

概述：本文着重介绍了在NPU上进行Triton算子开发中值得注意的问题，分为四个方面：多核任务并行、单核数据搬运、单核数据运算、多维张量切分。首先在多核任务并行中介绍了设置最大硬件核数的依据以及具体的实现。然后在单核数据搬运中具体描述了如何设置合适的循环内数据分块大小，并且介绍了过程中常用的优化手段，还补充了可能面临的UB OVERFLOW问题的处理方式。最后回归单个算子，在单核数据运算层面着重介绍了如何开发Triton算子，并强调了相关的关键点。

## 文档组织

本指南将通用开发原则和按硬件执行单元划分的算子开发路径分开组织：

- 本页介绍所有Triton Ascend算子都需要关注的通用问题，包括分核、片上内存、访存、Tiling和Autotune。
- [Vector算子开发](./vector_operator.md) 介绍主要由Vector Core执行的逐元素、归约、Gather/Scatter等算子。
- [Cube算子开发](./cube_operator.md) 介绍以 `tl.dot`、矩阵乘、批量矩阵乘为核心的算子。
- [CV融合算子开发](./cv_fusion_operator.md) 介绍同一个算子中同时存在Cube计算和Vector后处理、归约、Softmax或跨核协同的场景。

简单算子优先参考本仓 [docs/zh/examples/](https://github.com/triton-lang/triton-ascend/tree/main/docs/zh/examples) 和 [third_party/ascend/tutorials/](https://github.com/triton-lang/triton-ascend/tree/main/third_party/ascend/tutorials)；复杂算子优先参考 GitHub 上的 [Ascend/triton-ascend-ops](https://github.com/Ascend/triton-ascend-ops) 中 `tutorial/best_practice/` 的完整优化案例。

## 通用多核任务并行

### 设置最大硬件核数

在一个Triton算子中，启动网格（grid）定义并行 program 的数量，各 program 通过自己的编号领取一份计算任务。对于GPU而言，其计算核心SM通常是几十到几百量级。但是对于昇腾NPU平台而言，其计算核心AI Core的数量在几十个的量级。\
虽然运行时接口允许下发并发任务数最大为65535，但超过物理核数的部分是通过新一轮的下发来完成的。如果直接将GPU上的Triton算子拿到昇腾平台上运行，这些大量的任务会引入可观的核启动和核初始化时的额外开销，影响到算子性能表现。\
因此，需要针对昇腾平台特性修改分核逻辑。最推荐的做法是**将分核的数量直接固定为硬件的物理核数**，在核内做更为细致的数据分块。对于逻辑核相互独立且通过IR安全分析的kernel，后端默认开启的AutoBlockify也可以把GPU式逻辑grid折叠到物理核上循环执行（受op黑名单、row coalescing等条件限制）；固定物理核数仍是更可控的持久化写法，未通过安全分析的kernel不会启用该折叠。

- 对于纯Vector算子，分核数等于**Vector核数量**。
- 对于CV融合算子，分核数等于**Cube核数量**（通常为Vector核数量的一半），算子执行时会按1:2的比例调用Vector核。

一般而言，在NPU卡上，一个计算核心AI Core含有一个Cube核，每个Cube核配有两个Vector核，因此可以通过以下接口获取**Vector核数（vectorcore_num）**与**Cube核数量（aicore_num）**：

```python
import torch
import triton.runtime.driver as driver
import torch_npu

device = torch_npu.npu.current_device()
properties = driver.active.utils.get_device_properties(device)
vectorcore_num = properties["num_vectorcore"]
aicore_num = properties["num_aicore"]

```

参考示例代码，先固定核数，再通过内部循环分批处理任务分块：

```python
NUM_CORE = vectorcore_num  # 纯Vector算子使用 vectorcore_num；CV融合算子应使用 aicore_num
grid = (NUM_CORE ,)
_attn_fwd[grid](Q, K, V, M, Out, acc, scale, ...)

@triton.jit
def _attn_fwd(Q, K, V, M, Out, acc, scale,
              ...,
              stride_qz, stride_qh,
              Z: tl.constexpr, H: tl.constexpr,
              N_CTX: tl.constexpr,
              HEAD_DIM: tl.constexpr,
              BLOCK_M: tl.constexpr,
              BLOCK_N: tl.constexpr,
              STAGE: tl.constexpr
              ):
    # 计算任务总量，将三维任务(Z,H,M)展平为一维总任务数
    NUM_BLOCKS_M = N_CTX // BLOCK_M
    NUM_BLOCKS = NUM_BLOCKS_M * Z * H

    # 每个核根据自己标识选取要处理的任务
    pid = tl.program_id(0)  # 当前核的唯一ID
    NUM_CORE = tl.num_programs(0)  # 获取固定启动的总核数
    # 循环规则：range(pid, NUM_BLOCKS, NUM_CORE) 实现"跨步分配任务"
    # - 起始值pid：每个核从自己的ID开始取任务，避免任务重叠
    # - 步长NUM_CORE：按总核数跨步，确保任务均匀分配到各个核
    for block_idx in range(pid, NUM_BLOCKS, NUM_CORE):
        # 计算每次任务的数据偏移
        # 【核心：一维任务索引反向还原为原始多维索引】
        # block_idx是展平后的一维任务索引，通过整除/取余拆分回原始维度
        # 1.拆分Z+H合并轴 & M分块轴：
        #   - 整除NUM_BLOCKS_M：提取Z+H合并轴的索引（task_hz_idx）
        #   - 取余NUM_BLOCKS_M：提取M维度的分块索引（task_m_idx）
        task_hz_idx = block_idx // NUM_BLOCKS_M
        task_m_idx = block_idx % NUM_BLOCKS_M
        # 2.拆分Z+H合并轴为原始Z轴和H轴：
        #   - 整除H：还原Z轴索引（off_z）
        #   - 取余H：还原H轴索引（off_h）
        off_z = task_hz_idx // H
        off_h = task_hz_idx % H
        # 3.计算数据偏移量：根据还原的Z/H索引，定位Q/K/V张量中对应的数据起始位置
        qvk_offset = off_z.to(tl.int64) * stride_qz + off_h.to(tl.int64) * stride_qh
```

## 通用单核数据搬运

### 设置合适的循环内数据分块大小（BLOCK_SIZE）

以add_kernel为例，变量和操作共同决定了片上内存的空间占用大小，通过修改BLOCK_SIZE大小可以调整循环内数据分块和计算中间结果占用的大小。如果超过上限则算子编译时会提示预期占用大小并报错。要达到最大计算访存比，BLOCK_SIZE需要在不超出片上内存的空间时尽可能大，这可以通过Triton Ascend的[Autotune](../examples/06_autotune_example.md)预先设置不同的BLOCK_SIZE，运行时会自动选取最优设置。

```python
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr,
               y_ptr,
               out_ptr,
               n,  # 元素总数量。
               BLOCK_SIZE: tl.constexpr,  # 分块元素数量。
               ):
    pid = tl.program_id(0)
    NUM_CORE = tl.num_programs(0)
    NUM_BLOCKS = tl.cdiv(n, BLOCK_SIZE)
    for block_idx in range(pid, NUM_BLOCKS, NUM_CORE):
        block_start = block_idx * BLOCK_SIZE
        # 分块大小为 BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n
        # 加载 x,y 数据到片上内存
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)

        output = x + y

        tl.store(out_ptr + offsets, output, mask=mask)
```

### 保证Tensor尾轴大小对齐

【描述】昇腾硬件的UB（Unified Buffer，统一缓冲区）对Tensor的尾轴（最后一个维度）大小有对齐要求：尾轴数据量需为对齐单位的整数倍，若尾轴长度不足，硬件会自动补齐。不同算子类型的对齐要求如下表所示。

| 算子类型 | 使用的计算单元 | 尾轴对齐要求 |
| --- | --- | --- |
| VV类算子（Vector-Vector，纯向量计算类算子） | 仅使用Vector核 | 尾轴大小能被32Byte整除 |
| CV类算子（Cube-Vector，Cube核与Vector核融合计算类算子） | 使用Cube核+Vector核 | 尾轴大小能被512Byte整除 |

【描述】对模型中shape为(2048,3)和(2048,1)Tensor的种种操作，都会因为自动补齐导致性能明显恶化，此时可考虑通过转置操作将对齐轴转到低维，直到store时再转置为原始状态，从而规避自动补齐，优化计算速度。
同时由于转置操作本身也受自动补齐规则的影响，因此同样需要特殊技巧来规避补齐。这里列出一个“借轴转置”的tip，适用于**tensor.numel() % 256Byte == 0**的场景，具体操作如下：

- 注：VV类算子表示该类算子在运算过程中只使用了Vector Core；CV类算子表示该类算子运算过程中既使用了Cube Core又使用了Vector Core。
- 示例

```python
# conv_state = tensor([2048, 3], bfloat16)
conv_state = tl.load(conv_state_ptr + conv_batch_offs * conv_batch_stride + doffs * 3 + tl.arange(0, 2048 * 3)) # 当成1D tensor load，此时由于numel对齐，不会自动补齐。
conv_state_T = conv_state.reshape(128, 16 * 3).trans().reshape(16, 3 * 128).trans().reshape(3 * 2048,) # 长轴(2048)裂出一根对齐轴(16)借给短轴(3)，从而让两个轴都对齐
```

### 先将数据搬运到UB上，再从UB中select目标值

【描述】在NPU的离散场景下，可以先将数据搬运到UB，再从UB中select目标值。

- 示例

```python
@triton.jit
def pick_kernel(
        x_ptr,
        idx_ptr,
        y_ptr,
        stride_x,
        stride_idx,
        stride_y,
        M: tl.constexpr,
        N: tl.constexpr
):
    pid = tl.program_id(0)
    rn = tl.arange(0, N)

    idx = tl.load(idx_ptr + rn * stride_idx)
    mask = idx < M

    # 原先写法
    # val = tl.load(x_ptr + idx * stride_x, mask=mask)
    # 修改后写法
    rm = tl.arange(0, M)
    x_shared = tl.load(x_ptr + rm * stride_x)  # [M]
    val = tl.gather(x_shared, idx, 0)

    tl.store(y_ptr + rn * stride_y, val, mask=mask)
```

- 优化前后性能分析和对比

通过msprof工具执行用例可得到PROF_*文件夹，里面包含了op_summary_\*.csv文件，该文件可以帮助分析流水情况。注：“\*”表示时间戳，[性能数据采集参考方法](../debug_guide/profiling.md)。

|优化状态|Op Name|aiv_mte2_time(μs)|aiv_mte2_ratio|
|:---- |:--------|:--------|:--------|
|未优化|pick_kernel|0.686|0.008|
|优化|pick_kernel|1.041|0.066|

各指标含义说明：

- **aiv_mte2_time(μs)**：AI Vector（AIV）核上MTE2（Memory Transfer Engine 2）搬运阶段耗时，单位为微秒（μs），反映数据从全局内存搬运到片上内存（UB）的时间开销。
- **aiv_mte2_ratio**：MTE2搬运时间占算子总执行时间的比例，数值越大说明搬运耗时占比越高，可用于评估搬运与计算的重叠程度。

通过分析表格中的数据可以发现，优化前后的aiv_mte2_time(μs)和aiv_mte2_ratio差距较大，优化方案通过先将大部分数据搬运到UB上，减少小批量数据通过L2搬运到UB的次数，减少了L2搬运到UB上的总时间。

> 注意：优化后的aiv_mte2_time反而更高，这是因为优化方案一次性将大量数据搬运到UB（增加MTE2耗时），但消除了原先通过L2逐条搬运到UB的低效路径，整体性能更优。

### 存算并行

Triton Ascend支持两种数据处理模式：存算串行和存算并行。串行模式先搬运数据再计算；并行模式让一个数据块的计算与另一块的数据搬运在时间上重叠。

存算串行：先从全局内存搬运数据到片上内存，完成计算后，再搬运下一批数据。这种方式存在明显的空闲等待时间，效率较低。

存算并行：在搬运第一批数据至片上内存的同时，已开始对其执行计算；随后继续搬运第二批数据，形成“搬运+计算”重叠的流水线式操作，显著提升整体吞吐率。

实现存算并行的关键在于合理设计数据切分（Tiling）策略，使得在当前批次数据计算过程中，能够提前准备下一阶段所需的数据，从而实现数据搬运与计算过程的并行化。目前，编译器默认配置multiBuffer=True，默认支持存算并行。

### Tiling优化

AI Core进行计算的时候要先将数据搬运至片上内存，而片上内存的空间通常远小于AI Core要处理的总数据量，以Atlas 800T A2训练服务器、Atlas 800I A2推理服务器产品为例，片上内存容量为192KB，默认开启doublebuffer特性后容量还会减至原来的一半。因此算子计算时需要对数据进行分块操作，每次只加载处理其中的一小部分数据。

- 示例

```diff
@libentry()
@triton.autotune(configs=runtime.get_tuned_config("masked_fill"), key=["N"])
@triton.jit
- def masked_fill_kernel(inp, expand_mask, value, out, N, BLOCK_SIZE: tl.constexpr):
+ def masked_fill_kernel(inp, expand_mask, value, out, N, BLOCK_SIZE: tl.constexpr, BLOCK_SIZE_SUB: tl.constexpr):
    pid = tl.program_id(axis=0)
+   base_offset = pid * BLOCK_SIZE

+   # 计算需要处理的块的总数
+   num_sub_blocks = tl.cdiv(BLOCK_SIZE, BLOCK_SIZE_SUB)

+   # 针对每个子块进行循环处理
+   for sub_block_idx in range(num_sub_blocks):
+       # 计算当前子块的偏移量
+       sub_offset = base_offset + sub_block_idx * BLOCK_SIZE_SUB
+       offsets = sub_offset + tl.arange(0, BLOCK_SIZE_SUB)
-       offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N
        # Load input and mask
        input_vals = tl.load(inp + offsets, mask=mask, other=0)
        fill_mask_vals = tl.load(expand_mask + offsets, mask=mask, other=0).to(tl.int1)

        # Write the original input first
        tl.store(out + offsets, input_vals, mask=mask)

        # Overlay and write value at the position that needs to be filled
-       value_to_write = tl.full([BLOCK_SIZE], value, dtype=input_vals.dtype)
+       value_to_write = tl.full([BLOCK_SIZE_SUB], value, dtype=input_vals.dtype)
        overwrite_vals = tl.where(fill_mask_vals, value_to_write, tl.load(out + offsets, mask=mask, other=0))
        tl.store(out + offsets, overwrite_vals, mask=mask)
```

### Triton Autotune自动调优

在Tiling分块优化中，BLOCK_SIZE、BLOCK_SIZE_SUB等分块参数的取值直接影响算子性能，但手动调试参数组合效率低且难以找到最优值。triton.autotune是Triton框架提供的自动调优工具，能遍历预设的参数配置，通过实际运行对比性能，自动选择最优参数组合，是Tiling优化的核心配套手段。

如果你关注Triton Ascend上 `configs=[]` 的推荐用法、自动Tiling的适用边界，可进一步参考 [Triton Ascend autotune使用指南](../autotune_guide.md)。

**核心作用**

- 自动遍历参数空间：针对BLOCK_SIZE、BLOCK_SIZE_SUB等constexpr类型的分块参数，批量测试不同取值的性能。

- 性能基准对比：以算子的执行耗时为指标，筛选出适配当前硬件的最优参数。

- 缓存调优结果：调优后的最优配置会被缓存，后续调用算子时直接复用，避免重复调优。

**简单示例**

    ```python
    import triton.language as tl

    @triton.autotune(
    configs=[ # 待测试的参数配置列表，参数候选值需要是2的幂次
            triton.Config({'BLOCK_SIZE': 128}),
            triton.Config({'BLOCK_SIZE': 256}),
            triton.Config({'BLOCK_SIZE': 512}),
        ],
        key=['n_elements'], # 调优维度：参数取值依赖的输入维度
    )
    @triton.jit
    def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        output = x + y
        tl.store(output_ptr + offsets, output, mask=mask)
    ```

注：设置以下环境变量，便可打印出最优参数信息。

    ```bash
    export TRITON_PRINT_AUTOTUNING=1
    ```

### 进阶：使用max_autotune自动调优

对于Ascend NPU算子，要想达到最优性能，除BLOCK_SIZE外，还需调优num_stages、enable_hivm_auto_cv_balance、tile_mix_vector_loop等多个硬件相关参数；各参数的作用、取值及架构限制见[环境变量与编译选项参考](../environment_variable_and_compiler_options_reference.md)。若使用 @triton.autotune手动枚举所有组合，会导致配置列表爆炸式增长，代码难以维护。

max_autotune是专为Ascend NPU设计的扩展装饰器（位于triton.backends.ascend.runtime），允许用户仅提供基础配置，其余调优参数以列表形式传入，装饰器自动生成全部组合的Config列表。

- 核心作用
开发者只需提供少量基础配置（如BLOCK_SIZE），所有与该算子类型相关的编译器选项（例如num_stages、enable_hivm_auto_cv_balance、tile_mix_vector_loop、enable_ubuf_saving等）都会通过内置的合理默认值自动纳入最优组合的搜索范围，无需开发者显式列举，一次性完成最优tiling和编译器选项组合的自动寻优。若开发者希望对某些参数进行限定，也可通过显式传入列表来覆盖默认搜索范围。

- 简单示例

    ```python
    import triton
    from triton.backends.ascend.runtime import max_autotune

    @max_autotune(
        configs=[
            triton.Config({'BLOCK_SIZE': 128}, num_stages=2),
            triton.Config({'BLOCK_SIZE': 256}, num_stages=2),
        ],
        key=['n_elements'],
        kernel_type="vector",           # 算子类型，支持 cube/mixcv/vector，默认 mixcv
        enable_ubuf_saving=[True, False] # 可选，默认已包含
    )
    @triton.jit
    def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        output = x + y
        tl.store(output_ptr + offsets, output, mask=mask)
    ```

### 避免UB溢出

【描述】在NPU上，UB（Unified Buffer，统一缓冲区）与L1（一级片上缓存）等片上内存的容量存在硬件上限。当核函数单个tile（分块）搬运、计算所需的片上缓冲区超过该上限时，编译器会在编译期报`ub overflow`错误，核函数无法编译通过。该错误高发于以下场景：块大小参数（如BLOCK_SIZE）设置过大、长序列被一次性整段搬运、核函数内中间张量过多，以及multi-buffer（存算并行多缓冲）默认开启导致部分张量需要保留多份副本。出现该错误时，需要减少单次搬运的数据量：调小块大小参数，或在核函数内以for循环按序列维度分块处理长序列场景。

#### 错误信息示例

以下为pytest回显的Triton编译失败日志：每行开头的`E`为pytest错误输出前缀（表示该行来自pytest捕获的错误输出），并非日志本身内容。

```output
E triton.compiler.errors.MLIRCompilationError:
E ///--------------------- [ERROR][Triton][BEG]-------------------------
E [ConvertLinalgIRToBinary] encounters error:
E loc("/tmp/tmpsb6qkdih/kernel.ttadapter.mlir":2:1): error: Failed to run BishengHIR pipeline
E
E loc("/tmp/tmpsb6qkdih/kernel.ttadapter.mlir":3:3): error: ub overflow, requires 3072256 bits while 1572864 bits available! (possible reason
large or block number is more than what user expect due to multi-buffer feature is enabled and some ops need extra local buffer. )
```

#### 错误原因分析

1. **触发阶段：** 该错误发生在核函数编译期——昇腾后端在将MLIR转换为二进制阶段失败，而非程序运行期；编译失败意味着核函数未生成可执行二进制。

2. **直接原因：** 编译器估算单个tile所需UB为3072256 bit，而硬件可用UB上限为1572864 bit（Atlas A2系列产品，即 192 KiB），需求量超出上限1499392 bit（3072256 − 1572864 = 1499392），约为可用容量的1.95倍，因此判定ub overflow。

3. **根本原因：** ①块大小参数（如BLOCK_SIZE）过大，单个tile元素数过多；②编译器默认开启multi-buffer存算并行（编译器侧配置项为`multiBuffer=True`，用户在`triton.Config`或kernel launch中通过`multibuffer`参数控制，默认开启），为搬运与计算的流水重叠创建多份张量副本，部分算子需要额外local buffer，使UB占用成倍放大；③核函数内中间张量过多，累积占用超过上限。

日志关键字段解读如下：

| 日志关键字段 | 含义 |
| --- | --- |
| `triton.compiler.errors.MLIRCompilationError` | Triton编译器在MLIR编译阶段抛出的编译错误，核函数未生成可执行二进制 |
| `[ConvertLinalgIRToBinary] encounters error`、`Failed to run BishengHIR pipeline` | 昇腾后端在MLIR到二进制的转换阶段失败 |
| `ub overflow` | UB（统一缓冲区）溢出：编译期估算的片上缓冲区需求量超过硬件容量上限 |
| `requires 3072256 bits` | 本次编译中单个tile所需的UB位数：3072256 bit（约375 KB） |
| `1572864 bits available` | 当前硬件可用UB上限：1572864 bit，即 192 KiB（Atlas A2系列产品） |
| `multi-buffer feature is enabled and some ops need extra local buffer` | 编译器提示：multi-buffer（存算并行多缓冲）已开启，部分算子需要额外local buffer副本，会放大UB占用 |

#### 解决步骤

按以下顺序处理，每完成一步即重新编译验证；任一步骤后溢出消失即可停止：

1. **调小块大小参数。** 将BLOCK_SIZE等块大小参数按2的幂次逐级调小（如由4096调至2048、1024），grid会随块大小自动扩大（grid = ceil(n_elements / BLOCK_SIZE)），处理的元素总量不变。

    修改前（BLOCK_SIZE过大，触发ub overflow）：

    ```python
    add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=4096)
    ```

    修改后（调小BLOCK_SIZE）：

    ```python
    add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=1024)
    ```

2. **for循环按序列维度分块处理长序列。** 当序列长度远大于单个tile可安全容纳的元素数时，在核函数内部用for循环按序列轴切分：load、计算、store均在循环体内完成，每次只处理BLOCK_SIZE_SUB个元素，任一时刻UB中仅驻留一个子块的数据。参数约束：BLOCK_SIZE_SUB应不大于BLOCK_SIZE，建议取2的幂次（如1024、2048）且最好能整除BLOCK_SIZE；不能整除时尾块由mask自动处理，不影响正确性。完整核函数示例如下：

    ```python
    @triton.jit
    def add_kernel_tiled(x_ptr, y_ptr, out_ptr, n_elements,
                        BLOCK_SIZE: tl.constexpr, BLOCK_SIZE_SUB: tl.constexpr):
        pid = tl.program_id(axis=0)
        base_offset = pid * BLOCK_SIZE

        # 计算当前program需要处理的子块总数
        num_sub_blocks = tl.cdiv(BLOCK_SIZE, BLOCK_SIZE_SUB)

        # 按序列维度循环分块：每次只搬运/计算BLOCK_SIZE_SUB个元素
        for sub_block_idx in range(num_sub_blocks):
            sub_offset = base_offset + sub_block_idx * BLOCK_SIZE_SUB
            offsets = sub_offset + tl.arange(0, BLOCK_SIZE_SUB)
            mask = offsets < n_elements
            x = tl.load(x_ptr + offsets, mask=mask, other=0)
            y = tl.load(y_ptr + offsets, mask=mask, other=0)
            tl.store(out_ptr + offsets, x + y, mask=mask)
    ```

    与触发溢出的大块写法（核函数内一次性load整个BLOCK_SIZE，如`offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)`）相比，关键差异是：分块写法把同样的数据量拆到for循环中逐子块搬运和计算，单次搬运数据量从BLOCK_SIZE降为BLOCK_SIZE_SUB。

3. **关闭multi-buffer存算并行。** 若调小块大小后仍溢出，可在autotune配置中设置`multibuffer=False`关闭多缓冲（对应编译器侧默认开启的`multiBuffer=True`配置），减少张量副本带来的额外local buffer占用：

    ```python
    @triton.autotune(
        configs=[
            triton.Config({'BLOCK_SIZE': 1024, 'multibuffer': False}),
            triton.Config({'BLOCK_SIZE': 2048, 'multibuffer': False}),
        ],
        key=['n_elements'],
    )
    @triton.jit
    def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, x + y, mask=mask)
    ```

    也可在kernel launch时作为meta-parameter传入：

    ```python
    add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=1024, multibuffer=False)
    ```

    关闭multi-buffer会降低搬运与计算的流水重叠度、可能影响性能，建议仅在UB紧张时使用，并优先通过autotune在多组配置间对比取舍（参见本文档 [存算并行](#存算并行) 章节）。

4. **重新编译验证。** 重新运行核函数编译或测试用例，确认日志中不再出现`ub overflow`、`MLIRCompilationError`报错，核函数编译通过且输出结果与预期一致，即为解决。若以上步骤全部执行后仍溢出，请对照日志中`requires`与`available`两个数值继续减小分块参数，并核对目标产品的UB规格（见本节末规格表）。

#### 预防措施

| 预防措施 | 说明 |
| --- | --- |
| 编码前估算UB占用 | 单个tile的UB占用（bit）≈ tile元素数 × 每元素字节数 × buffer份数 × 8；实际还需叠加多个中间张量与对齐开销，应预留充足余量。建议BLOCK_SIZE_SUB从1024~4096起步并以autotune实测为准 |
| 优先使用autotune | 用`triton.autotune`枚举多组BLOCK_SIZE（可含`multibuffer`开关）配置，由运行时自动选择不溢出且性能最优的组合，避免手工反复试错（参见本文档 [Triton Autotune自动调优](#triton-autotune自动调优) 章节） |
| 关注multi-buffer影响 | 编译器默认开启存算并行（`multiBuffer=True`），多缓冲使UB占用按buffer份数成倍增加；UB紧张时在Config的kwargs字典中设置`multibuffer=False`（参见本文档 [存算并行](#存算并行) 章节） |
| 长序列分批处理 | 当序列长度导致单tile估算占用接近或超过UB上限时，在核函数内用for循环按序列维度分块load/计算/store，避免单次整段搬运 |

UB占用估算示例：65536个float32元素（4Byte）、双缓冲（2份）时，仅该张量即需65536×4×2×8 = 4194304 bit，已超过Atlas A2系列产品可用的1572864 bit；按Atlas A2系列产品1572864 bit上限反推，单个float16张量、双缓冲下的理论上限约49152个元素（1572864÷8÷2÷2 = 49152）。

【注意】Atlas A2系列产品UB大小为192KB（即1572864bit）。各产品系列片上内存规格如下：

| 产品系列 | UB容量 | L1容量 |
| --- | --- | --- |
| Atlas A2系列产品 | 192KB | 512KB |
| Atlas A3系列产品 | 192KB | 512KB |
| Ascend 950PR&950DT系列产品 | 248KB | 512KB |

## 通用单核数据运算

### 开发目标

在昇腾NPU单核上实现基础数据运算算子（如加减乘除、激活函数、简单矩阵元素运算）。保证算子在单核内高效执行，为后续多核并行和分布式扩展打下基础。

### 开发步骤与要点

1. 确定算子功能
    - 明确输入/输出张量的形状、数据类型（float16/float32/int32等）。
    - 确认是否需要广播、边界处理。

2. 编写核函数（kernel）
    单核运算通常对应块级的数据处理。
    单核数据运算示例：向量加法

    ```python

    @triton.jit
    def add_kernel(x_ptr, # 指向第一个输入向量的指针。
        y_ptr, # 指向第二个输入向量的指针。
        output_ptr, # output 向量的指针。
        n_elements, # 向量的大小。
        BLOCK_SIZE: tl.constexpr, # 每个程序需要处理的元素个数。
        # 注意：constexpr属性表示它可以被用作shape值。
    ):
        pid = tl.program_id(axis=0) # 我们使用一维发射网格，所以axis是0。
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        output = x + y
        tl.store(output_ptr + offsets, output, mask=mask)
    ```

    调用：

    ```python
    def add(x: torch.Tensor, y: torch.Tensor):
        output = torch.empty_like(x)
        n_elements = output.numel()
        grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']), )
        add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
        return output
    ```

    使用上述函数计算两个torch.tensor对象的element-wise sum，并测试其正确性。

    ```python
    torch.manual_seed(0)
    size = 98432
    x = torch.rand(size, device='npu')
    y = torch.rand(size, device='npu')
    output_torch = x + y
    output_triton = add(x, y)
    print(output_torch)
    print(output_triton)
    print(f'The maximum difference between torch and triton is '
    f'{torch.max(torch.abs(output_torch - output_triton))}')
    # Out:
    # tensor([1.3713, 1.3076, 0.4940, ..., 0.6724, 1.2141, 0.9733], device='npu')
    # tensor([1.3713, 1.3076, 0.4940, ..., 0.6724, 1.2141, 0.9733], device='npu')
    # The maximum difference between torch and triton is 0.0
    ```

3. 单核运算的关键点

    - 块级数据处理：每个计算块负责一小段数据，保证并行性。

    - 边界检查：使用 `mask` 保护 `tl.load`/`tl.store` 避免越界。

    - 块大小选择：合理设置block和grid。

4. 性能要点：

    （1）访存优化
    - 保证连续访问。
    - 使用对齐的stride，避免跨行/跨列跳跃式访问。
    - 尽量让数据块大小对齐到32字节边界。
    输入输出buffer在分配时保证对齐，避免访存性能下降。
    例：

    ```python
    BLOCK_SIZE = 256  # 256 * 4 Byte = 1024 Byte，对齐良好

    @triton.jit
    def vec_add_kernel(X, Y, Z, N,
                    BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)

        # 计算当前 block 负责的 index 范围
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

        # mask 防止越界
        mask = offsets < N

        # 连续访存：offsets 是连续的
        x = tl.load(X + offsets, mask=mask)
        y = tl.load(Y + offsets, mask=mask)

        z = x + y

        # 连续写回
        tl.store(Z + offsets, z, mask=mask)


    def vec_add(x, y):
        assert x.numel() == y.numel()
        N = x.numel()

        # 分配对齐内存（PyTorch 默认已经对齐到 64 字节）
        z = torch.empty_like(x)

        # grid：每个 block 处理 BLOCK_SIZE 个元素
        grid = lambda meta: (triton.cdiv(N, meta['BLOCK_SIZE']),)

        vec_add_kernel[grid](x, y, z, N, BLOCK_SIZE=BLOCK_SIZE)

        return z
    ```

    （2）子块划分
    - 将大矩阵分解为小block，每个block在UB内完成计算。
    - 子块划分要兼顾访存连续性和计算单元利用率。
    例：

    ```python
    BLOCK_M = 64   # 每个 block 处理 64 行
    BLOCK_N = 64   # 每个 block 处理 64 列
    BLOCK_K = 32   # 内部累加维度

    @triton.jit
    def matmul_kernel(
        A, B, C,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
    ):
        pid_m = tl.program_id(0)  # block 在 M 方向的 id
        pid_n = tl.program_id(1)  # block 在 N 方向的 id

        # 当前 block 对应的起始坐标
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        # 初始化累加器
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        # 循环分块计算
        for k in range(0, K, BLOCK_K):
            a = tl.load(
                A + (offs_m[:, None] * stride_am + (offs_k[None, :] + k) * stride_ak),
                mask=(offs_m[:, None] < M) & (offs_k[None, :] + k < K),
                other=0.0
            )
            b = tl.load(
                B + ((offs_k[:, None] + k) * stride_bk + offs_n[None, :] * stride_bn),
                mask=(offs_k[:, None] + k < K) & (offs_n[None, :] < N),
                other=0.0
            )
            acc += tl.dot(a, b)

        # 写回结果
        c = C + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
        tl.store(c, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
    ```

## 通用多维张量切分

Triton算子处理多维张量时，核心思想是按维度切分为若干数据块（Block），每个数据块由一个program处理，并行调度到硬件Core执行。本节提供二维与三维张量的典型处理示例。

### 二维张量切分：以矩阵乘法（GEMM）为例

对于二维矩阵乘法，通常需要在高度（M）和宽度（N）上进行二维切分，并在深度（K）上进行循环迭代。

```python
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  stride_am, stride_ak,
                  stride_bk, stride_bn,
                  stride_cm, stride_cn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # 1. 任务划分：计算当前 Block 在 M 和 N 维度上的坐标
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # 2. 定义块指针（Block Pointers），处理多维步长（Strides）
    offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

    # 3. 循环迭代 K 维度进行累加计算
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=(offs_am[:, None] < M) & (offs_k[None, :] + k < K), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] + k < K) & (offs_bn[None, :] < N), other=0.0)
        accumulator += tl.dot(a, b)

        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    tl.store(c_ptr + offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn, accumulator, mask=(offs_am[:, None] < M) & (offs_bn[None, :] < N))
```

**要点**：

- `pid_m` / `pid_n` 分别对应M / N维度上的block编号

- `stride_*` 显式处理多维步长，避免假设连续内存

- K维度通过循环分块累加

### 三维及以上张量切分：以Batched GEMM为例

处理三维张量（如 `[Batch, M, N]`）时，可以将 `Batch` 维度（B）直接映射到Triton的 `Grid` 维度上，或者将其与 `M/N` 维度展平后重新映射。

> 这种写法按逻辑任务量设置grid，与“固定物理核数”的持久化写法并不冲突：对于逻辑核相互独立且通过IR安全分析的kernel，后端默认开启的AutoBlockify会把多个逻辑Block折叠到物理核上循环执行；如果kernel依赖严格的Block执行顺序，或未通过安全分析，应改用固定`grid=物理核数`并在核内用`for`循环处理多个tile的写法。

#### 启动 `Grid` 时增加 `Batch` 维度

```python
grid = lambda meta: (triton.cdiv(M, meta['BLOCK_M']), triton.cdiv(N, meta['BLOCK_N']), B)
```

#### 核函数实现

```python
@triton.jit
def batched_matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, B, ...):
    # 获取当前 Batch 的索引
    pid_b = tl.program_id(2)

    # 根据 Batch 索引计算全局内存的基地址偏移
    a_batch_ptr = a_ptr + pid_b * M * K
    b_batch_ptr = b_ptr + pid_b * K * N
    c_batch_ptr = c_ptr + pid_b * M * N

    # 后续 M、N、K 维度的切分与二维 GEMM 完全一致，只需替换基地址指针即可
    # ...
```

**要点**：

- `tl.program_id(2)` 取得Batch维度的索引

- 每个Batch独立计算自己的 `a_batch_ptr` / `b_batch_ptr` / `c_batch_ptr`

- 后续M / N / K维度的切分逻辑与二维GEMM一致
