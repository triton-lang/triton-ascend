# 安装指南

**Triton Ascend**是适配华为昇腾处理器的Triton优化版本，支持为核函数（由主机启动、在设备上执行的函数）自动调优、算子编译及部署能力。支持Atlas A2系列产品、Atlas A3系列产品、Ascend 950PR&950DT系列产品，兼容Triton核心语法，并针对华为昇腾NPU特性进行了深度优化，包括自动解析核函数参数、优化内存访问逻辑、完善安全部署机制等。

本指南指导开发者在**Ubuntu**环境下安装**Triton Ascend**，涵盖快速安装、源码安装及镜像安装三种方式，并包含环境验证与常见问题排查。

## 安装方式概览

本文档提供以下三种安装方式，安装前请先完成[环境准备](#environment-preparation)：

- [快速安装](#quick-installation)
- [源码安装](#install-from-source)
- [镜像安装](#container-image-installation)

<a id="choose-installation-method"></a>

### 如何选择安装方式

按以下顺序判断：

1. **需要修改Triton Ascend源码或自定义LLVM？**
   是 → [源码安装](#install-from-source)。需要额外安装clang/lld等构建依赖。
2. **宿主机是否已安装CANN和torch_npu，且版本符合待安装的Triton Ascend版本的配套要求？**（可按[版本推荐配套表](./release_note.md#version-compatibility-matrix)自检）
   是 → [快速安装](#quick-installation)。用pip直接管理安装，升级或卸载。
3. **是否希望在容器内获得完整、隔离的运行环境（宿主机无CANN，或不便在宿主机安装CANN）？**
   是 → [镜像安装](#container-image-installation)。镜像已内置CANN、torch_npu和Triton Ascend，无需再执行pip安装。
   否 → 先按[环境准备](#environment-preparation)安装CANN与torch_npu，再执行[快速安装](#quick-installation)。

| 你的场景 | 推荐方式 | 前置条件 |
| --- | --- | --- |
| 首次体验、快速验证、算子开发 | 快速安装 | 已安装匹配芯片的CANN与torch_npu，且版本符合配套要求 |
| 修改后端/编译器源码、调试编译流程 | 源码安装 | 同上，另需clang/lld、cmake、ninja等构建依赖 |
| 使用容器开发、宿主机无CANN环境、需要环境隔离 | 镜像安装 | 已安装NPU驱动与Docker，芯片型号与镜像标签匹配 |

> 三种安装方式只需选择其中一种。镜像中已包含Triton Ascend，进入容器后无需再执行`pip install triton-ascend`；若要测试源码安装，请先执行`pip uninstall triton-ascend triton`。

<a id="environment-preparation"></a>

## 环境准备

### 硬件要求

- 华为昇腾产品：支持Atlas A2系列产品、Atlas A3系列产品、Ascend 950PR&950DT系列产品。

- NPU配置：建议单卡32GB及以上内存。

- 操作系统：需Linux系统，具体请参考[兼容性查询助手](https://www.hiascend.com/hardware/compatibility)。

### 软件依赖

确定CANN、Python和torch_npu软件版本并安装。如需具体安装步骤，请参考华为昇腾社区官网[《CANN快速安装》](https://www.hiascend.com/cann/download)完成驱动与固件安装。

- CANN版本：9.2.0
- Python版本：3.11（推荐配套版本；支持范围3.10-3.13）
- torch_npu版本：2.10.0.post7

注：更多配套关系请参考[版本说明表](./release_note.md#version-compatibility-matrix)。

<a id="quick-installation"></a>

## 快速安装

```bash
pip install triton-ascend --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

> **说明**：上述命令未指定版本号，默认安装当前软件源中的最新版本。如需安装指定版本，请显式指定版本号，并确认该版本与已安装的CANN、torch_npu配套（参见[版本推荐配套表](./release_note.md#version-compatibility-matrix)）。

```bash
pip install "triton-ascend==<版本号>" --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

<a id="install-from-source"></a>

## 源码安装

### 安装依赖

```bash
apt update
apt install zlib1g-dev clang-15 lld-15
apt install ccache # optional
update-alternatives --install /usr/bin/clang clang /usr/bin/clang-15 100
update-alternatives --install /usr/bin/clang++ clang++ /usr/bin/clang++-15 100
pip install ninja cmake wheel pybind11 # build-time dependencies
```

### 编译Triton Ascend

```bash
git clone https://github.com/triton-lang/triton-ascend.git
cd triton-ascend
git checkout main
pip install -e . --extra-index-url=https://repo.huaweicloud.com/repository/pypi/simple
```

> 提醒：`pip install`传入`--no-build-isolation`参数，可加快无变更构建速度。

### 自定义LLVM构建（可选）

如需自定义构建LLVM，可执行以下步骤编译Triton Ascend：

1. **代码准备**：通过`git checkout`检出指定版本的LLVM源码并应用补丁。

    ```bash
    git clone --no-checkout https://github.com/llvm/llvm-project.git
    cd llvm-project
    git checkout f6ded0be897e2878612dd903f7e8bb85448269e5
    wget https://raw.githubusercontent.com/triton-lang/triton-ascend/main/third_party/ascend/patch/llvm_patch_f6ded0b.patch
    git apply llvm_patch_f6ded0b.patch
    ```

2. **构建LLVM**：路径`/path/llvm-install`为用户规划的LLVM安装路径，需根据实际调整。

    ```bash
    export LLVM_INSTALL_PREFIX=/path/llvm-install
    mkdir build && cd build
    cmake ../llvm \
        -G Ninja \
        -DCMAKE_C_COMPILER=/usr/bin/clang-15 \
        -DCMAKE_CXX_COMPILER=/usr/bin/clang++-15 \
        -DCMAKE_LINKER=/usr/bin/lld-15 \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLVM_ENABLE_ASSERTIONS=ON \
        -DLLVM_ENABLE_PROJECTS="mlir;llvm;lld" \
        -DLLVM_TARGETS_TO_BUILD="host;NVPTX;AMDGPU" \
        -DLLVM_ENABLE_LLD=ON \
        -DCMAKE_INSTALL_PREFIX=${LLVM_INSTALL_PREFIX}
    ninja install

    cp bin/FileCheck ${LLVM_INSTALL_PREFIX}/bin/FileCheck
    ```

3. **编译Triton Ascend**：通过配置LLVM路径定位依赖库，启用ccache加速编译，并关闭Proton和单元测试来减少构建开销。

    ```bash
    git clone https://github.com/triton-lang/triton-ascend.git
    cd triton-ascend
    LLVM_SYSPATH=${LLVM_INSTALL_PREFIX} \
    TRITON_BUILD_WITH_CCACHE=true \
    TRITON_BUILD_WITH_CLANG_LLD=true \
    TRITON_BUILD_PROTON=OFF \
    TRITON_WHEEL_NAME="triton_ascend" \
    TRITON_APPEND_CMAKE_ARGS="-DTRITON_BUILD_UT=OFF" \
    python3 setup.py install
    ```

    **表1**源码编译参数说明表

    | 参数（环境变量）                 | 默认值         | 说明               |
    |-------------------------------|---------------|------------------|
    | `LLVM_SYSPATH`                | None          | 指定本地已编译好的LLVM安装路径。设置后不再下载LLVM预编译包，离线构建时必填，即上文构建LLVM步骤中的`${LLVM_INSTALL_PREFIX}`。 |
    | `TRITON_BUILD_WITH_CLANG_LLD` | true          | 使用clang/clang++ 作为编译器、lld作为链接器，需提前安装clang>=15、lld>=15。 |
    | `TRITON_BUILD_WITH_CCACHE`    | true          | 启用ccache缓存编译结果，加速重复构建，需提前安装ccache。 |
    | `TRITON_BUILD_PROTON`         | OFF           | 是否构建Proton性能分析器（profiler）。需要时设为`ON`。 |
    | `TRITON_BUILD_TD`             | OFF           | 是否构建TD（Triton-distributed-ascend）相关组件，默认关闭。 |
    | `TRITON_BUILD_NPUIR`          | OFF           | 是否在安装过程中同步编译AscendNPU-IR。设为`ON`时会触发`build_npuir.py`流程；AscendNPU-IR编译依赖CANN，需source /usr/local/Ascend/ascend-toolkit/set_env.sh（以root用户默认安装路径为例）且可用磁盘大于30GB。 |
    | `TRITON_WHEEL_NAME`           | triton_ascend | 生成的wheel包名称，一般无需修改。 |
    | `TRITON_APPEND_CMAKE_ARGS`    | None          | 追加透传给CMake的参数，多个参数用空格分隔。例如追加`-DTRITON_BUILD_UT=OFF`可关闭单元测试构建。 |
    | `TRITON_OFFLINE_BUILD`        | OFF           | 设为`ON`后禁止构建过程中访问网络下载依赖（会自动关闭需联网拉取googletest的单元测试构建），用于离线环境。 |
    | `MAX_JOBS`                    | 2 × CPU core  | 编译并行任务数。内存紧张时可调小，例如`export MAX_JOBS=8`。 |
    | `TRITON_PARALLEL_LINK_JOBS`   | None          | 并行链接任务数。链接阶段占用内存较大，内存不足时可设为`1`。 |
    | `IS_MANYLINUX`                | OFF           | 设为`ON`后构建生成的wheel包为manylinux兼容格式，用于在不同Linux发行版上安装。 |

4. **（可选）Triton-distributed-ascend**：若使用[Triton-distributed-ascend](https://gitcode.com/Ascend/Triton-distributed-ascend)的功能，需源码编译shmem v1.7.0组件。

4.1 获取源码：

  ```bash
    git clone https://gitcode.com/cann/shmem.git
    cd shmem
    git checkout v1.7.0
  ```

4.2 源码编译：

请参考[shmem项目](https://gitcode.com/cann/shmem) README.md中的[“安装”->“方式三：源码编译”](https://gitcode.com/cann/shmem/blob/v1.7.0/README.md#%E5%AE%89%E8%A3%85:~:text=%E6%96%B9%E5%BC%8F%E4%B8%89%EF%BC%9A%E6%BA%90%E7%A0%81%E7%BC%96%E8%AF%91)章节。

<a id="container-image-installation"></a>

## 镜像安装

<a id="identify-chip-model"></a>

### 确认芯片型号与镜像标签

镜像标签中的芯片型号（`910b`/`a3`/`950`）需要和真实芯片一致，镜像选择错误会导致镜像无法正常使用。确认命令、字段判断规则和芯片系列对照表见[FAQ：如何确认芯片型号](./FAQ.md#faq-identify-chip)。

Triton Ascend部分镜像

::::::{tabs}
:::::{tab} Atlas A2 products

::::{tabs}
:::{tab} Debian 12

```bash
docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-910b-debian12-py3.11
```

:::

:::{tab} Ubuntu 24.04

```bash
docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-910b-ubuntu24.04-py3.11
```

:::

:::{tab} openEuler 24.03

```bash
docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-910b-openeuler24.03-py3.11
```

:::

::::

:::::

:::::{tab} Atlas A3 products

::::{tabs}
:::{tab} Debian 12

```bash
docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-a3-debian12-py3.11
```

:::

:::{tab} Ubuntu 24.04

```bash
docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-a3-ubuntu24.04-py3.11
```

:::

:::{tab} openEuler 24.03

```bash
docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-a3-openeuler24.03-py3.11
```

:::

::::

:::::

:::::{tab} Ascend 950PR&950DT products

::::{tabs}
:::{tab} Debian 12

```bash
docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-950-debian12-py3.11
```

:::

:::{tab} Ubuntu 24.04

```bash
docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-950-ubuntu24.04-py3.11
```

:::

:::{tab} openEuler 24.03

```bash
docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-950-openeuler24.03-py3.11
```

:::

::::

:::::

::::::

> 更多镜像请参考[OVERVIEW.md](https://github.com/triton-lang/triton-ascend/blob/main/docker/OVERVIEW.zh.md)。

### 镜像使用

```bash
# Example image tag: 3.6.0-cann9.2.0-torch_npu2.10.0.post7-910b-ubuntu24.04-py3.11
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
quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-910b-ubuntu24.04-py3.11 \
/bin/bash

# The image includes CANN, torch_npu, and Triton Ascend, so the examples are ready to run.
docker exec -u root -it triton-ascend_container /bin/bash
```

> 说明：镜像已通过ENV/ENTRYPOINT配置CANN环境，进入容器后通常无需再执行`source set_env.sh`；如果覆盖了ENTRYPOINT或使用自定义镜像，请按实际CANN路径执行source。
>
> 如果`--device`指定的卡已被占用，容器内初始化可能报资源忙。排查时先在宿主机执行`npu-smi info`确认设备占用情况，再查看容器信息确认目标设备映射，并区分占用者来自其他容器还是宿主机进程：若来自容器，停止该容器，或改用空闲设备重新创建当前容器；若来自宿主机进程，按宿主机进程处理。运行中的容器不能直接更换设备映射，需等设备释放后重新创建。

**注**：如需使用该类镜像测试源码编译安装，则先运行`pip uninstall triton-ascend triton`命令卸载已安装的**Triton Ascend**组件。

## 验证与测试

### 验证安装

执行以下命令：

```bash
python3 -c "import triton.backends.ascend as ascend;print('triton-ascend version:', ascend.__version__)"
```

如果输出：

```output
triton-ascend version: 版本号
```

说明Triton Ascend包安装成功了。继续运行tutorials中向量加法示例验证后端是否编译成功。

```bash
# Set up the CANN environment for the default root installation in /usr/local/Ascend.
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# Clone the triton-ascend repository and examples. Skip this step if you already have the source checkout.
git clone https://github.com/triton-lang/triton-ascend.git
cd triton-ascend
# Run the tutorial example from the repository root.
python3 third_party/ascend/tutorials/01-vector-add.py
```

观察到类似的输出即说明环境配置正确：

```output
output_torch: tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
output_triton: tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
The maximum difference between torch and triton is 0.0
======Vector Add Test Passed!======
```

示例会导入torch_npu并执行一次算子；若运行时出现`libruntime_common.so: undefined symbol`，检查`LD_LIBRARY_PATH`中`devlib`与`lib64`的顺序，见[FAQ](./FAQ.md#faq-devlib-order)。

### 运行单元测试（可选）

源码仓中提供了单OP测试用例，位于`third_party/ascend/unittest/pytest_ut`目录下。

```bash
# Set up the CANN environment for the default root installation in /usr/local/Ascend.
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# Install pytest if needed.
pip install pytest pytest-xdist
# Run a single test, using vector addition as an example.
python -m pytest third_party/ascend/unittest/pytest_ut/test_add.py
```

执行完成后输出示例如下：

```output
collected 6 items
third_party/ascend/unittest/pytest_ut/test_add.py ......
```

如需运行全部测试用例以及打印测试过程信息，可参考以下相关命令：

```bash
# Run all tests sequentially.
python -m pytest third_party/ascend/unittest/pytest_ut

# Run tests in parallel with pytest-xdist.
python -m pytest -n 8 third_party/ascend/unittest/pytest_ut

# Show detailed test output.
python -m pytest -sv -n 8 third_party/ascend/unittest/pytest_ut
```

**注**：`pytest_ut`中的门禁用例会随功能开发持续演进并新增，其中部分用例覆盖release版本尚未支持的特性，在release版本上无法通过，属于预期现象。若需跑通全量单元测试，请先安装最新的Nightly（日构建）测试包：

```bash
# 若已安装release版本，请先卸载（否则pip可能保持旧版本）
pip uninstall -y triton-ascend triton
# 安装最新Nightly包
pip install triton-ascend --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly
```

另外，部分用例依赖三方Python包（例如`einops`、`scipy`），若未安装，相关用例将无法运行，请按需安装，例如：`pip install einops scipy`。

> **运行全部用例前请先安装开发依赖。** 这些依赖以及其余测试专用依赖都列在`requirements_dev.txt`中。
> 若只按上文安装`pytest`、`pytest-xdist`，pytest会在收集阶段报`ModuleNotFoundError`
> （实测一次约15个模块收集失败），这并不代表Triton Ascend安装失败。
> 请先执行`pip install -r requirements_dev.txt`，或只运行需要的测试文件。

<a id="installation-faq"></a>

## 安装常见问题

### 问题一：安装torch_npu时出现报错“ERROR: No matching distribution found for torch==2.7.1+cpu”

**解决措施**：

可以尝试手动安装Torch后再安装torch_npu：

```bash
pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
```

### 问题二：编译安装Triton Ascend时，如果GCC < 9.4.0，可能报错“ld.lld: error: unable to find library -lstdc++fs”

**解决措施**：

一般是链接器无法找到stdc++fs库引起的报错。该库用于支持GCC 9之前版本的文件系统特性。此时需要手动把CMake文件中以下相关代码片段的注释打开。
文件路径：`triton-ascend/CMakeLists.txt`

```cmake
if (NOT WIN32 AND NOT APPLE)
link_libraries(stdc++fs)
endif()
```

### 问题三：执行算子时报错“ModuleNotFoundError: No module named 'triton._C.libtriton.ascend'; 'triton._C.libtriton' is not a package”

**根因分析**：

Triton Ascend目录被Triton覆盖，导致Triton Ascend功能受损。

**解决措施**：

卸载已损坏的Triton Ascend，重新安装即可。以3.2.1版本为例，可执行如下命令修复：

```bash
pip uninstall triton-ascend triton
pip install triton-ascend==3.2.1 --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

### 问题四：Triton Ascend 3.2.1版本为何新增依赖Triton？

答复：Triton Ascend是基于Triton进行的二次开发，与Triton安装目录同名。若用户安装Triton Ascend之后，再次安装Triton或依赖Triton的三方件，会覆盖Triton目录，导致Triton Ascend功能受损。
因此通过增加Triton依赖，当Triton被覆盖安装时会有如下提醒：

```text
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.
triton-ascend 3.2.1 requires triton==3.5.0, but you have triton 3.5.1 which is incompatible.
```

若用户遇到该问题且想恢复Triton Ascend功能，可根据问题三的解决措施进行命令修复。

### 问题五：Triton Ascend 3.2.1版本依赖的Triton版本为何不一致？

答复：x86与ARM使用不同版本的社区Triton安装包，是因为社区从Triton 3.2版本开始提供x86安装包，而ARM安装包是从Triton 3.5版本开始提供的。
