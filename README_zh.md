<!-- markdownlint-disable-file MD041 -->

<h3 align="center"><font size="6">
Triton Ascend
</font></h3>

<p align="center">
  <a href="https://deepwiki.com/triton-lang/triton-ascend">
    <img src="https://img.shields.io/badge/DeepWiki-Ask_AI-_.svg?style=flat&color=0052D9&labelColor=000000&logo=data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACwAAAAyCAYAAAAnWDnqAAAAAXNSR0IArs4c6QAAA05JREFUaEPtmUtyEzEQhtWTQyQLHNak2AB7ZnyXZMEjXMGeK/AIi+QuHrMnbChYY7MIh8g01fJoopFb0uhhEqqcbWTp06/uv1saEDv4O3n3dV60RfP947Mm9/SQc0ICFQgzfc4CYZoTPAswgSJCCUJUnAAoRHOAUOcATwbmVLWdGoH//PB8mnKqScAhsD0kYP3j/Yt5LPQe2KvcXmGvRHcDnpxfL2zOYJ1mFwrryWTz0advv1Ut4CJgf5uhDuDj5eUcAUoahrdY/56ebRWeraTjMt/00Sh3UDtjgHtQNHwcRGOC98BJEAEymycmYcWwOprTgcB6VZ5JK5TAJ+fXGLBm3FDAmn6oPPjR4rKCAoJCal2eAiQp2x0vxTPB3ALO2CRkwmDy5WohzBDwSEFKRwPbknEggCPB/imwrycgxX2NzoMCHhPkDwqYMr9tRcP5qNrMZHkVnOjRMWwLCcr8ohBVb1OMjxLwGCvjTikrsBOiA6fNyCrm8V1rP93iVPpwaE+gO0SsWmPiXB+jikdf6SizrT5qKasx5j8ABbHpFTx+vFXp9EnYQmLx02h1QTTrl6eDqxLnGjporxl3NL3agEvXdT0WmEost648sQOYAeJS9Q7bfUVoMGnjo4AZdUMQku50McDcMWcBPvr0SzbTAFDfvJqwLzgxwATnCgnp4wDl6Aa+Ax283gghmj+vj7feE2KBBRMW3FzOpLOADl0Isb5587h/U4gGvkt5v60Z1VLG8BhYjbzRwyQZemwAd6cCR5/XFWLYZRIMpX39AR0tjaGGiGzLVyhse5C9RKC6ai42ppWPKiBagOvaYk8lO7DajerabOZP46Lby5wKjw1HCRx7p9sVMOWGzb/vA1hwiWc6jm3MvQDTogQkiqIhJV0nBQBTU+3okKCFDy9WwferkHjtxib7t3xIUQtHxnIwtx4mpg26/HfwVNVDb4oI9RHmx5WGelRVlrtiw43zboCLaxv46AZeB3IlTkwouebTr1y2NjSpHz68WNFjHvupy3q8TFn3Hos2IAk4Ju5dCo8B3wP7VPr/FGaKiG+T+v+TQqIrOqMTL1VdWV1DdmcbO8KXBz6esmYWYKPwDL5b5FA1a0hwapHiom0r/cKaoqr+27/XcrS5UwSMbQAAAABJRU5ErkJggg==" alt="Ask AI on DeepWiki">
  </a>
</p>

<p align="center">
<a href="README.md"><b>English</b></a> | <a href="README_zh.md"><b>中文</b></a>
</p>

<p align="center">
| <a href="https://triton-ascend.readthedocs.io/zh-cn/latest/"><b>官方文档</b></a> | <a href="https://www.hiascend.com/cn/developer/operator?tag=triton&tab=triton"><b>算子开发用户旅程</b></a> | <a href="https://docs.google.com/document/d/1qfat2wZtO2nfZb5FC2dWAcR6sTqgTNSvvh7MzTDoI4s/edit?pli=1&tab=t.0"><b>社区例会</b></a> | <a href="https://www.hiascend.com/"><b>关于华为昇腾</b></a> |
</p>

---

## 🔥 最新消息

- [2026.12.15]Triton Ascend 3.6.0.post3正式版本上线
- [2026.10.29]Triton Ascend 3.6.0.post2正式版本上线
- [2026.10.15]Triton Ascend 3.2.2.post2及3.6.0正式版本上线
- [2026.07.31]Triton Ascend 3.2.2正式版本上线
- [2026.04.30]Triton Ascend 3.2.1正式版本上线
- [2026.01.20]Triton Ascend 3.2.0正式版本上线

<div style="margin-left:1em">
<details>
<summary>更多最新消息</summary>

- [2025.11.14]Triton Ascend 3.2.0rc4预发布版本上线：<br>- [扩展tt.fp_to_fp接口，新增对FP8的类型转换支持](https://gitcode.com/Ascend/triton-ascend/pull/891) <br>- [新增scatter_ub_to_out接口，支持从UB到GM的高效数据分散操作](https://gitcode.com/Ascend/triton-ascend/pull/864)
- [2025.09.30]完善Scan/Sort类Triton Python API，支持非连续访存，完成vLLM、SGLang开源仓中重点Triton算子适配
- [2025.09.19]支持Triton Ascend [nightly包](https://test.pypi.org/project/triton-ascend/#history)提取
- [2025.08.15]完善Atomic类Triton Python API支持，完成FlagGems开源仓重点Triton算子适配，提供Matmul等简单算子高性能实现参考用例
- [2025.06.30]支持85% Triton Python API，支持连续访存，覆盖基本使用场景需求
- [2025.05.20]Triton Ascend开源，GitCode代码仓Alive！

</details>
</div>

---

## 介绍

**Triton Ascend**是适配华为昇腾处理器的Triton优化版本，用于高效进行核函数自动调优、算子编译及部署，通过兼容Triton核心语法并针对华为昇腾NPU特性进行深度优化，能够帮助用户在华为昇腾平台上快速开发和部署高性能计算任务。

## 📖 快速安装

### 环境准备

#### 硬件要求

支持的操作系统：Linux(aarch64/x86_64)

支持的华为昇腾产品：Atlas A2系列产品、Atlas A3系列产品、Ascend 950PR&950DT系列产品

最小硬件配置：单卡32GB显存（推荐）

#### 软件依赖

确定Python、CANN和TorchNPU软件版本并安装，软件包安装和源码编译安装均需要先完成这一步。

- Python版本选择：支持3.10-3.14，推荐3.11（详见[版本说明表](./docs/zh/release_note.md#version-compatibility-matrix)）。

- CANN版本选择：可以访问华为昇腾社区官网，根据其提供的<a href="https://www.hiascend.com/cann/download" style="text-decoration: none; color: #0066cc;">社区软件安装指引</a>完成CANN的安装与配置。建议下载安装9.3.0版本。

- TorchNPU版本选择：当前配套的TorchNPU版本为2.10.0.post8。

### 华为昇腾NPU资源访问

若需要访问华为昇腾NPU算力资源进行开发或测试，请进入HiDevLab平台的[HiDevLab-在线开发](https://hidevlab.huawei.com/online-develop-intro)页面申请并使用算力。

### 快速安装

```bash
#以安装triton-ascend 3.6.0.post3 为例
pip install triton-ascend
```

### Nightly包安装

我们提供每周更新的Nightly测试包，安装命令如下：

```bash
pip install triton-ascend --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly
```

> 注意：若已安装正式版`triton-ascend`，pip可能提示`Requirement already satisfied`并保留旧版本。请先执行`pip uninstall -y triton-ascend triton`，或在命令中显式指定nightly版本。

所有Nightly包可在[历史列表](https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/triton-ascend/)中查看。

> 注意：Nightly包为测试版本，不建议生产环境使用。

### 源码安装

<div style="margin-left:1em">
<details>
<summary>更多源码安装</summary>

#### 安装依赖

```bash
apt update
# 支持的 clang 版本：clang-15、clang-17、clang-20（推荐 clang-20）
# Ubuntu 22.04 (jammy) 默认源最高只提供 clang-15，需添加 LLVM 官方 apt 源安装 clang-20：
curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key -o /etc/apt/trusted.gpg.d/apt.llvm.org.asc
echo "deb http://apt.llvm.org/jammy/ llvm-toolchain-jammy-20 main" > /etc/apt/sources.list.d/llvm-toolchain.list
apt update
apt install zlib1g-dev clang-20 lld-20
apt install ccache # optional
update-alternatives --install /usr/bin/clang clang /usr/bin/clang-20 100
update-alternatives --install /usr/bin/clang++ clang++ /usr/bin/clang++-20 100
pip install ninja cmake wheel pybind11 # build-time dependencies
```

#### 编译Triton Ascend

```bash
git clone https://github.com/triton-lang/triton-ascend.git && cd triton-ascend
git checkout main
pip install -e . --extra-index-url=https://repo.huaweicloud.com/repository/pypi/simple
```

> 提示：`pip install`传入`--no-build-isolation`参数，可加快无变更构建速度。

#### 自定义LLVM构建（可选）

```bash
# 如果需要自定义构建LLVM过程的，可以先执行这一步再去编译Triton-Ascend
# 检出指定版本的LLVM源码并应用补丁
git clone --no-checkout https://github.com/llvm/llvm-project.git
cd llvm-project
git checkout 18f9e623e4c891ba31ff817c07197707ac9bc593
wget https://raw.githubusercontent.com/triton-lang/triton-ascend/main/third_party/ascend/patch/llvm_patch_18f9e62.patch
git apply llvm_patch_18f9e62.patch

export LLVM_INSTALL_PREFIX=/path/to/llvm-install

# 构建自定义LLVM版本
cd {PATH_TO}/llvm-project
mkdir build
cd build
cmake ../llvm \
    -G Ninja \
    -DCMAKE_C_COMPILER=/usr/bin/clang-20 \
    -DCMAKE_CXX_COMPILER=/usr/bin/clang++-20 \
    -DCMAKE_LINKER=/usr/bin/lld-20 \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_ENABLE_ASSERTIONS=ON \
    -DLLVM_ENABLE_PROJECTS="mlir;llvm;lld" \
    -DLLVM_TARGETS_TO_BUILD="host;NVPTX;AMDGPU" \
    -DLLVM_ENABLE_LLD=ON \
    -DCMAKE_INSTALL_PREFIX=${LLVM_INSTALL_PREFIX}
ninja install

# 编译Triton-Ascend
git clone https://github.com/triton-lang/triton-ascend.git && cd triton-ascend

LLVM_SYSPATH=${LLVM_INSTALL_PREFIX} \
TRITON_BUILD_WITH_CCACHE=true \
TRITON_BUILD_WITH_CLANG_LLD=true \
TRITON_BUILD_PROTON=OFF \
TRITON_WHEEL_NAME="triton-ascend" \
TRITON_APPEND_CMAKE_ARGS="-DTRITON_BUILD_UT=OFF" \
python3 setup.py install
```

#### 验证安装

执行以下命令：

```bash
python3 -c "import triton.backends.ascend as ascend;print('triton-ascend version:', ascend.__version__)"
```

如果输出：

```bash
triton-ascend version: 版本号
```

说明Triton Ascend安装成功了。

</details>
</div>

### 镜像使用

<div style="margin-left:1em">
<details>
<summary>更多镜像使用</summary>

- Triton Ascend提供了Dockerfile帮助开发者安装Docker环境镜像。构建过程使用`quay.io/ascend/cann`预构建镜像作为基础镜像，跳过CANN安装步骤，显著加快构建速度。

- 通过`--build-arg`指定`CANN_BASE_IMAGE`参数来选择适配的CANN基础镜像。适配的CANN基础镜像标签可在[quay.io/ascend/cann](https://quay.io/repository/ascend/cann?tab=tags)查看。

- 可通过npu-smi命令查看系统上的NPU型号。

```bash
git clone https://github.com/triton-lang/triton-ascend.git && cd triton-ascend
docker build \
--build-arg CANN_BASE_IMAGE=quay.io/ascend/cann:9.2.1-a3-ubuntu22.04-py3.12 \
-t triton-ascend-image:latest -f ./docker/Dockerfile .
```

- 根据该镜像启动容器，可以参考下面的命令：

```bash
docker run -u 0 -dit --shm-size=512g --name=triton-ascend_container \
--security-opt seccomp=unconfined \
--device=/dev/davinci0 \
--device=/dev/davinci_manager \
--device=/dev/devmm_svm \
--device=/dev/hisi_hdc \
-v /usr/local/dcmi:/usr/local/dcmi \
-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
-v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
-v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
-v /home:/home \
-v /etc/ascend_install.info:/etc/ascend_install.info \
triton-ascend-image:latest \
/bin/bash

# 进入容器
docker exec -u root -it triton-ascend_container /bin/bash
```

</details>
</div>

## ✏️ 文档入口

- [快速开始](./docs/zh/quick_start.md)

- [在线完整文档（推荐）](https://triton-ascend.readthedocs.io/zh-cn/latest/index.html)

- [安装指南](./docs/zh/installation_guide.md)

- [架构设计与核心特性](./docs/zh/architecture_design_and_core_features.md)

- [算子开发指南](./docs/zh/programming_guide/index.md)

- [算子迁移指南](./docs/zh/migration_guide/migrate_from_gpu.md)

- [算子调试指南](./docs/zh/debug_guide/debugging.md#)

- [性能调优指南](./docs/zh/debug_guide/profiling.md#)

- [环境变量参考](./docs/zh/environment_variable_and_compiler_options_reference.md)

- [常见问题FAQ](./docs/zh/FAQ.md)

## 🏘️ 社区活动信息

1. [社区例会](https://docs.google.com/document/d/1qfat2wZtO2nfZb5FC2dWAcR6sTqgTNSvvh7MzTDoI4s/edit?pli=1&tab=t.0)

## 🤝 社区与贡献

- 欢迎参与Triton Ascend的开发及代码贡献，详情请参阅[贡献指南](./docs/zh/community/CONTRIBUTING.md)。

- 请通过[Issue](https://github.com/triton-lang/triton-ascend/issues)来反馈遇到的任何Bug。
