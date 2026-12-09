# 快速入门

本文以**Ubuntu**环境下通过软件包部署方式在线安装并运行向量加法示例为例，指导用户快速上手使用**Triton Ascend**。如需了解更多安装方式请阅读[安装指南](./installation_guide.md)文档。

> 本文按“确认芯片 → 准备环境 → 安装 → 运行样例”的顺序完成向量加法示例跑通。已有GPU算子需要迁移，或需要做性能调优时，见[迁移](#migrate-operator)与[调优](#tune-performance)。

## 整体流程

| 步骤 | 预期结果 | 遇到问题 |
| --- | --- | --- |
| [1. 确认芯片类型](#check-chip) | 得到完整SoC名，如`Ascend910B4`、`Ascend910_9382` | [确认芯片型号与镜像标签](./FAQ.md#faq-identify-chip) |
| [2. 准备环境](#environment-preparation) | `torch.npu.is_available()`输出`True` | [环境准备](./installation_guide.md#environment-preparation) |
| [3. 安装Triton Ascend](#quick-installation) | 打印`triton-ascend version: ...` | [安装常见问题](./installation_guide.md#installation-faq) |
| [4. 运行向量加法示例](#run-first-example) | 输出`Vector Add Test Passed!` | [FAQ](./FAQ.md) |

## 项目介绍

**Triton Ascend**是适配华为昇腾处理器的Triton优化版本，用于高效进行核函数自动调优、算子编译及部署，通过兼容Triton核心语法并针对华为昇腾NPU特性进行深度优化，能够帮助用户在华为昇腾平台上快速开发和部署高性能计算任务。

<a id="check-chip"></a>

## 确认芯片类型

镜像标签和CANN安装包需要与芯片匹配。确认芯片型号和镜像标签的完整方法见[FAQ：如何确认芯片型号](./FAQ.md#faq-identify-chip)。

提示`npu-smi: command not found`时，说明驱动尚未安装，请先完成[环境准备](./installation_guide.md#environment-preparation)。

<a id="environment-preparation"></a>

## 环境准备

### 硬件要求

支持的操作系统：Linux（aarch64/x86_64）

支持的华为昇腾产品：Atlas A2系列产品、Atlas A3系列产品、Ascend 950PR&950DT系列产品

最小硬件配置：单卡32GB内存（推荐）

### 软件依赖

确定CANN、Python和torch_npu软件版本并安装。其中，可以参考华为昇腾社区官网《[CANN快速安装](https://www.hiascend.com/cann/download)》完成驱动与固件安装。torch_npu的完整安装方法请参考华为昇腾社区官网[《PyTorch安装指南》](https://github.com/Ascend/pytorch/blob/master/docs/zh/installation_guide/quick_install.md)。

- CANN版本：9.2.0
- Python版本：3.11（推荐配套版本；支持范围3.10-3.13）
- torch_npu版本：2.10.0.post7

在CANN安装完成后，执行以下命令安装torch_npu（该命令会自动安装对应版本的PyTorch）：

```bash
pip install torch_npu==2.10.0.post7
```

如果默认源找不到torch_npu，可使用华为云镜像安装：

```bash
pip install torch_npu==2.10.0.post7 --extra-index-url=https://repo.huaweicloud.com/repository/pypi/simple
```

> torch_npu安装报错时，见[安装常见问题](./installation_guide.md#installation-faq)问题一。

注：torch_npu版本需与CANN、Python版本配套（当前推荐2.10.0.post7），更多配套关系请参考[版本说明表](./release_note.md#version-compatibility-matrix)。

安装完成后确认环境可用。`set_env.sh`的路径取决于CANN的安装位置：下面以root用户默认安装路径`/usr/local/Ascend/ascend-toolkit`为例；普通用户默认在`$HOME/Ascend/ascend-toolkit`下，自定义安装请替换为实际路径。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -c "import torch, torch_npu; print(torch.npu.is_available())"
```

> 说明：Triton Ascend容器镜像已在ENV和ENTRYPOINT中配置CANN环境，通常无需手动执行`set_env.sh`；pip安装、宿主机源码安装或自定义CANN路径需要执行。Triton Ascend编译launcher时依赖`ASCEND_HOME_PATH`，可用`echo "$ASCEND_HOME_PATH"`确认；为空时再source对应CANN版本的`set_env.sh`。

预期输出`True`。如果出现`ImportError`或输出`False`，先按[版本推荐配套表](./release_note.md#version-compatibility-matrix)核对CANN和torch_npu版本，再参考[安装常见问题](./installation_guide.md#installation-faq)。

<a id="quick-installation"></a>

## 快速安装

```bash
pip install triton-ascend --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

> 未指定版本号时默认安装最新版本；指定版本和配套要求见[快速安装](./installation_guide.md#quick-installation)。
>
> 该命令只安装Triton Ascend，不会自动安装torch_npu；若环境中尚未安装torch_npu，请先完成[环境准备](#environment-preparation)中的torch_npu安装步骤。

安装完成后确认版本：

```bash
python3 -c "import triton.backends.ascend as ascend; print('triton-ascend version:', ascend.__version__)"
```

预期输出：

```output
triton-ascend version: <版本号>
```

如果报`ModuleNotFoundError: No module named 'triton._C.libtriton.ascend'`，通常是Triton Ascend目录被社区Triton覆盖，处理方式见[安装常见问题](./installation_guide.md#installation-faq)问题三。如需源码安装或镜像安装，见[如何选择安装方式](./installation_guide.md#choose-installation-method)。

<a id="run-first-example"></a>

## 快速开始

### 运行向量加法示例

向量加法示例：[01-vector-add.py](https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/tutorials/01-vector-add.py)。
通过对比Triton算子与PyTorch原生计算的输出结果，证明华为昇腾NPU设备可正确调用Triton算子并保证计算精度。

> ⚠️ 下述命令需在bash环境下执行。若使用POSIX sh，请将`source`替换为`.`。

```bash
# Set up the CANN environment. Replace the path if CANN is installed elsewhere.
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# Clone the triton-ascend repository and examples.
git clone https://github.com/triton-lang/triton-ascend.git
cd triton-ascend
# Run the tutorial example from the repository root.
python3 third_party/ascend/tutorials/01-vector-add.py
```

观察到类似的输出即说明环境配置正确。

```output
output_torch: tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
output_triton: tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
The maximum difference between torch and triton is 0.0
======Vector Add Test Passed!======
```

<a id="next-steps"></a>

## 下一步：从样例到完整开发

本页帮助用户完成安装与首个样例验证。若希望继续上手算子开发全流程，可按下面路径推进：

1. **算子开发**：按算子类型阅读Vector / Cube / 融合开发教程，再对照典型样例修改Kernel，完成开发、编译、验证闭环。
2. **自动调优**：使用Autotune比较不同数据分块（Tiling）配置的性能。
3. **调试与调优**：掌握打印调试与性能采集方法。
4. **迁移与进阶**：从GPU Triton迁移到华为昇腾，或查阅环境变量与编译选项。

其中，迁移已有GPU算子与性能调优的具体步骤如下。

<a id="migrate-operator"></a>

### 迁移已有GPU算子

1. 阅读[架构差异分析](./migration_guide/architecture_difference.md)和[GPU Triton算子迁移](./migration_guide/migrate_from_gpu.md)，按其中步骤迁移一个已有算子；
2. 用[精度比对示例](./examples/07_accuracy_comparison_example.md)验证结果。迁移后的Kernel应能在NPU上正常执行，与PyTorch/CPU参考结果的误差在算子容差内，例如`torch.allclose`返回`True`；
3. 结果不一致时，参考[精度对比与误差分析](./debug_guide/precision.md)和[架构差异分析](./migration_guide/architecture_difference.md)；编译失败时，参考[编译错误调试方法](./debug_guide/debugging.md#debug-compilation-error)。

<a id="tune-performance"></a>

### 性能调优

1. 用[Autotune](./autotune_guide.md)为Kernel增加候选tiling配置，输出中会显示选中的最优配置；
2. 用[msprof](./debug_guide/profiling.md)采集性能数据，输出目录中应包含`trace.json`和`visualize_data.bin`，可导入MindStudio Insight或`chrome://tracing`查看；
3. 根据[NPU高性能编程指南](./migration_guide/performance_guidelines.md)和[性能调优指南](./programming_guide/performance.md)调整分核、数据搬运和tiling。

UB不足导致编译失败时，参考[UB Overflow排查指南](./debug_guide/ub_overflow.md)；Autotune找不到可用配置时，先按该指南缩小单次计算的数据块。

### 开发指南

| 文档 | 说明 |
|------|------|
| [Triton Ascend算子开发](./programming_guide/index.md) | 分核、片上内存、访存、Tiling等通用开发原则 |
| [Triton Ascend算子迁移](./migration_guide/index.md) | GPU Triton算子迁移到华为昇腾NPU |
| [Triton Ascend算子调试与调优](./debug_guide/index.md) | 调试、性能分析与精度排查 |
| [环境变量与编译选项](./environment_variable_and_compiler_options_reference.md) | 运行与编译相关配置说明 |

### 教程与样例

| 文档 | 说明 |
|------|------|
| [Vector算子开发](./programming_guide/vector_operator.md) | 逐元素、归约、Gather/Scatter等Vector Core算子 |
| [Cube算子开发](./programming_guide/cube_operator.md) | 以`tl.dot`、矩阵乘为核心的Cube算子 |
| [融合算子开发](./programming_guide/cv_fusion_operator.md) | 同一Kernel中Cube + Vector协同的CV融合场景 |
| [Triton Ascend Autotune](./autotune_guide.md) | Autotune推荐用法与自动Tiling适用边界 |
| [典型算子样例](./examples/index.md) | Softmax、LayerNorm、Attention、Matmul等端到端样例 |
