# 架构差异分析

本文系统性梳理两大平台的核心架构、编程规则与优化手段差异，拆解昇腾NPU Triton专属开发特性与适配要点，帮助开发者快速建立昇腾NPU Triton开发思维，精准完成算子迁移、代码适配与性能调优工作，规避迁移常见问题。

<a id="multi-core-task-parallelism-strategy"></a>

## 多核任务并行策略

在两个平台上，grid都表示Triton逻辑program的数量。后端和硬件决定这些program如何使用物理核。

|维度       |GPU（NVIDIA） |昇腾（Ascend）|
|-----------|--------------|-----------|
|grid含义| 最多三维的逻辑program | 最多三维的逻辑program |
|调度方式| 线程块由流式多处理器（SM）调度执行 | 未启用auto-blockify时，program可以在可用核上分轮执行；启用后，各核可在循环中执行多个逻辑program。 |

三维grid`(n, m, l)`启动`n × m × l`个逻辑program。在GPU上，一个program由一组线程执行。\
昇腾设备的Vector核和Cube核是物理执行资源，其数量取决于型号。对于符合条件的kernel，auto-blockify会让每个参与计算的核通过循环执行多个独立的逻辑program。

### 充分利用核数

昇腾NPU具备多个计算核心，合理分配并充分利用所有可用核心，是提升算子性能的关键因素之一。
调用Triton kernel时，启动grid指定逻辑program的数量。以GELU算子为例：

```Python
triton_gelu[n, 1, 1](...)  # Launch n logical programs.
```

未启用`auto-blockify`时，grid各维度的乘积是传给运行时的block数，可以超过物理核数，单次启动上限为65,535个block。

<a id="auto-blockify"></a>

### auto-blockify：突破65,535逻辑块上限

在昇腾上启动超过65,535个[逻辑program](#multi-core-task-parallelism-strategy)时，需要通过映射使实际下发的block数保持在启动上限内。

`auto-blockify`（`SIMTAutoBlockify`编译期pass + 配套的运行期cap）通过“编译期视为逻辑、启动期折叠到物理核”消除该限制：

- **编译期**：Triton pass把kernel函数体包进一层`scf.for`，迭代变量由`gpu.linear_block_id`提供。chunk大小 = `ceildiv(logical_block_count, physical_core_count)`，每个物理块依次跑`chunk`个逻辑block id；
- **运行期**：传给launcher的block-count参数从逻辑grid clamp到`physical_core_count`，与编译期的折叠保持一致。

编译期和运行期共享同一份后端内部策略。自动block mapping由后端统一启用，编译器生成的IR安全标记会排除不适用的kernel。因此，编译期循环包与运行期cap始终同步，不存在kernel按一种模式编译却按另一种模式启动的情形。

从GPU Triton kernel移植时的注意事项：

- 对于符合auto-blockify条件的kernel，逻辑grid可超过65,535个program，无需手动编写核内循环；
- 逻辑块之间必须保持顺序无关（循环按chunk顺序访问）。依赖严格逻辑块id顺序的kernel（如基于特定顺序的跨块同步）需要改写；
- per-block workspace分配从`O(logical_block_count)`降到`O(physical_core_count)`，因为workspace在内层`scf.for`各次迭代间复用。

## 单核数据搬运策略

### 数据切分Tiling

写Triton内核函数时，合理的数据切分策略对性能优化至关重要。通过调整不同的切分粒度参数，可以在不同维度上平衡计算负载与内存访问效率。

常见的切分参数包括：

- `ncore`是参与计算的核数，为正整数，按设备可用核数和任务量选择；
- `xblock`是每个核一次领取的元素数，为正整数；
- `xblock_sub`是核内每次处理的元素数，为正整数。选择时考虑片上缓冲区容量；若尾块不足，需要在访存时加掩码。

开发者可根据实际场景手动选择最优的切分配置，使得每次计算尽可能充分利用片上内存（On-chip Memory），避免频繁访问全局内存（Global Memory）造成的
性能瓶颈。

以GELU算子为例，通过调整切分参数，可以有效适配片上内存容量限制，从而提升执行效率。

注：Atlas 800T A2训练服务器、Atlas 800I A2推理服务器的片上内存容量为192KB，因此在设计切分策略时需考虑该限制，确保每轮计算的数据量不超过片上内存容量。

#### GELU算子示例

GELU算子开发示例，使用3种方式计算结果。

`standard_unary`为标准PyTorch计算；`triton_easy_kernel`为简单Triton实现；`triton_better_kernel`为更高效的Triton实现。

#### 标准PyTorch写法

输入张量x0，经过Torch计算实现GELU算子，返回结果值。

```Python
def standard_unary(x0):
    res = x0 * 0.5 * (1.0 + torch.erf(x0 / torch.sqrt(torch.tensor(2.0))))
    return res
```

#### 简单Triton写法

以下是一个使用Triton编写的简单内核示例，用于展示如何定义和调用一个基本的Triton内核函数。此示例实现了一个简单的数学运算（GELU激活函数）。

```Python

import torch
import torch_npu

import triton
import triton.language as tl

# Define triton_kernel.
@triton.jit
def triton_easy_kernel(in_ptr0, out_ptr0, NUMEL: tl.constexpr):
    idx_block = tl.arange(0, NUMEL)
    x = tl.load(in_ptr0 + idx_block)
    ret = x * 0.5 * (1.0 + tl.erf(x / tl.sqrt(2.0)))
    tl.store(out_ptr0 + idx_block, ret)

# Launch triton_kernel.
x0 = torch.rand(32768, device='npu')
out1 = torch.empty_like(x0)
triton_easy_kernel[1, 1, 1](x0, out1, x0.numel())
```

上例的启动网格为`(1, 1, 1)`，由一个program处理完整输入。

1. 内存限制：上述写法中，所有输入数据一次性被加载到内存中进行计算。如果输入张量过大，可能会超出单个内核的片上内存容量，导致内存溢出错误。
因此，这种简单的写法更适合于小规模张量的计算或用于理解Triton内核的基本写法和调用方式。

2. 适用场景：尽管这种方法有助于快速理解和入门Triton编程，但对于大规模数据集或高性能要求的应用场景，建议采用更复杂的数据切分策略（如Tiling）。
以充分利用硬件资源并避免内存溢出问题。通过这种方式，开发者可以快速上手Triton编程，同时了解如何定义、调用以及优化Triton内核函数。

#### 更高效Triton写法

在昇腾NPU上使用Triton编写高性能算子时，为了充分利用硬件资源、避免内存溢出并提升执行效率，通常需要采用数据切分（Tiling）策略。
下面是一个经过优化的Triton内核实现示例，适用于大规模张量计算。

```Python

import torch
import torch_npu

import triton
import triton.language as tl

# Define triton_kernel.
@triton.jit
def triton_better_kernel(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr, XBLOCK_SUB: tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    for xoffset_sub in range(0, XBLOCK, XBLOCK_SUB):
        x_index = xoffset + xoffset_sub + tl.arange(0, XBLOCK_SUB)[:]
        xmask = x_index < xnumel
        x = tl.load(in_ptr0 + x_index, xmask)
        ret = x * 0.5 * (1.0 + tl.erf(x / tl.sqrt(2.0)))
        tl.store(out_ptr0 + x_index, ret, xmask)

ncore = 32
xblock = 32768
xblock_sub = 8192
x0 = torch.rand(ncore * xblock, device='npu')
out1 = torch.empty_like(x0)
# Launch triton_kernel.
triton_better_kernel[ncore, 1, 1](x0, out1, x0.numel(), xblock, xblock_sub)
```

上述内核按两个层次切分输入：

- `tl.program_id(0) * XBLOCK`给出每个program负责的数据块起点；
- 核内循环每次前进`XBLOCK_SUB`个元素，`tl.arange(0, XBLOCK_SUB)`生成本次迭代的索引；
- `x_index < xnumel`同时保护`tl.load`和`tl.store`的尾部访问。

## 编译优化能力

### AscendNPU IR优化

针对昇腾软硬件特性，适配了AscendNPU IR优化的编译选项，如下表所示：
**使用方法**：在autotune的配置阶段，传入编译选项的值。
以开启`multibuffer`选项举例，在autotune的配置阶段，即`triton.Config`中，传入`'multibuffer': True`，详见[autotune示例](../examples/06_autotune_example.md)：

```Python
import triton

def get_autotune_config():
    # XS is the number of elements per program.
    return [triton.Config({'XS': 128, 'multibuffer': True})]
```

| 选项      | 能力       | 默认值与取值范围 |
| ----------------- | ------------ | ----------------- |
| multibuffer                                   | 开启流水并行数据搬运  | 默认true；true, false。autotune中可配置                     |
| unit_flag                                     | Cube搬出的一个优化项                                         | 默认None；true, false。autotune中可配置                     |
| limit_auto_multi_buffer_only_for_local_buffer | CV算子一个优化项，Cube搬出的一个优化项                         | 默认None；true, false。autotune中可配置 |
| limit_auto_multi_buffer_of_local_buffer       | Cube算子开启double buffer具体的scope                         | 默认None；可取值"no-limit"或"no-l0c"。autotune中可配置           |
| set_workspace_multibuffer                     | 配置workspace multi-buffer档位，用于为workspace相关数据搬运启用多缓冲。 | 默认None；可取单个值，如2或4。autotune中可配置候选值                            |
| enable_hivm_auto_cv_balance                   | 启用或禁用自动CV balance，用于在CV融合场景下平衡Cube与Vector执行。 | 默认None；true, false。autotune中可配置 |
| tile_mix_vector_loop                          | CV算子的一个优化项，当前Vector可以切几份                        | 默认None；可取单个值，如2、4或8。autotune中可配置候选值                       |
| tile_mix_cube_loop                            | CV算子一个优化项，当前Cube可以切几份      | 默认None；可取单个值，如2、4或8。autotune中可配置候选值                      |

- 注：优化编译选项位于`third_party/ascend/backend/compiler.py`；
- 注：CV融合算子同时使用Cube矩阵计算单元和Vector向量计算单元；
- 注：当前有效编译选项及废弃名称的迁移方式见 {ref}`编译选项清理与兼容性 <compiler-option-cleanup-and-compatibility>`。
