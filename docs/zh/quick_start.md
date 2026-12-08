# 快速入门

本文以**Ubuntu**环境下通过软件包部署方式在线安装并运行向量加法示例为例，指导用户快速上手使用**Triton Ascend**。如需了解更多安装方式请阅读[安装指南](./installation_guide.md)文档。

## 项目介绍

**Triton Ascend**是适配华为昇腾处理器的Triton优化版本，用于高效进行核函数自动调优、算子编译及部署，通过兼容Triton核心语法并针对华为昇腾NPU特性进行深度优化，能够帮助用户在华为昇腾平台上快速开发和部署高性能计算任务。

## 环境准备

### 硬件要求

支持的操作系统：Linux（aarch64/x86_64）

支持的华为昇腾产品：Atlas A2系列产品、Atlas A3系列产品、Ascend 950PR&950DT系列产品

最小硬件配置：单卡32GB内存（推荐）

### 软件依赖

确定CANN、Python和torch_npu软件版本并安装。其中，可以参考华为昇腾社区官网《[CANN快速安装](https://www.hiascend.com/cann/download)》完成驱动与固件安装。

- CANN版本：9.2.0
- Python版本：3.11
- torch_npu版本：2.10.0.post7

TorchNPU 需与 PyTorch、CANN 版本配套。完成 CANN 安装与配置后，创建并激活 Python 3.11 虚拟环境。后续安装和运行示例均使用该环境。

```bash
python3.11 -m venv .venv
. .venv/bin/activate
```

如果在 Ubuntu 上创建虚拟环境时提示缺少 `ensurepip`，请从安装 Python 3.11 的同一软件源安装 `python3.11-venv` 后重试。

```bash
# 安装配套的 PyTorch CPU 版本
python -m pip install torch==2.10.0+cpu --index-url https://download.pytorch.org/whl/cpu
# 安装配套的 TorchNPU
python -m pip install torch-npu==2.10.0.post7 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/
```

如果安装 PyTorch 时 pip 提示 `No matching distribution found`，请确认命令使用了上面的 PyTorch CPU 索引。运行 `python --version` 确认 Python 版本为 3.11，再用 `python -m pip debug --verbose` 检查当前架构是否支持对应的 wheel 标签 `cp311-cp311-manylinux_2_28_x86_64` 或 `cp311-cp311-manylinux_2_28_aarch64`。

本快速入门使用上面列出的版本。其他版本配套和 TorchNPU 通用安装说明请参阅[版本说明表](./release_note.md#version-compatibility-matrix)和[昇腾 PyTorch 安装指南](https://github.com/Ascend/pytorch/blob/master/docs/zh/installation_guide/quick_install.md)。

## 快速安装

```bash
python -m pip install triton-ascend --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

运行向量加法示例前，请按上文在同一个虚拟环境中单独安装 PyTorch 和 TorchNPU。

## 快速开始

### 运行tutorials中的向量加法示例验证结果

向量加法示例：[01-vector-add.py](https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/tutorials/01-vector-add.py)。
通过对比Triton算子与PyTorch原生计算的输出结果，证明华为昇腾NPU设备可正确调用Triton算子并保证计算精度。
> ⚠️ 下述命令需在bash环境下执行。若使用POSIX sh，请将 `source` 替换为 `.`。

```bash
# Set up the CANN environment for the default root installation in /usr/local/Ascend.
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# Clone the triton-ascend repository and examples.
git clone https://github.com/triton-lang/triton-ascend.git
# Run the tutorial example.
cd triton-ascend
python third_party/ascend/tutorials/01-vector-add.py
```

观察到类似的输出即说明环境配置正确。

```output
output_torch: tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
output_triton: tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
The maximum difference between torch and triton is 0.0
======Vector Add Test Passed!======
```

## 下一步：从样例到完整开发

本页帮助您完成安装与首个样例验证。若希望继续上手算子开发全流程，可按下面路径推进：

1. **算子开发**：按算子类型阅读Vector / Cube / 融合开发教程，再对照典型样例修改Kernel，完成开发、编译、验证闭环。
2. **自动调优**：使用 Autotune 比较不同数据分块（Tiling）配置的性能。
3. **调试与调优**：掌握打印调试与性能采集方法。
4. **迁移与进阶**：从GPU Triton迁移到华为昇腾，或查阅环境变量与编译选项。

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
| [Cube算子开发](./programming_guide/cube_operator.md) | 以 `tl.dot`、矩阵乘为核心的Cube算子 |
| [融合算子开发](./programming_guide/cv_fusion_operator.md) | 同一Kernel中Cube + Vector协同的CV融合场景 |
| [Triton Ascend Autotune](./autotune_guide.md) | Autotune推荐用法与自动Tiling适用边界 |
| [典型算子样例](./examples/index.md) | Softmax、LayerNorm、Attention、Matmul等端到端样例 |
