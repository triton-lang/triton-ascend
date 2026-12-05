# 安装指南

**Triton Ascend**是适配华为昇腾处理器的Triton优化版本，支持为核函数（由主机启动、在设备上执行的函数）自动调优、算子编译及部署能力。支持Atlas A2系列产品、Atlas A3系列产品、Ascend 950PR&950DT系列产品，兼容Triton核心语法，并针对华为昇腾NPU特性进行了深度优化，包括自动解析核函数参数、优化内存访问逻辑、完善安全部署机制等。

本指南指导开发者在**Ubuntu**环境下安装**Triton Ascend**，涵盖快速安装、源码安装及镜像安装三种方式，并包含环境验证与常见问题排查。

## 安装方式概览

本文档提供以下三种安装方式，安装前请先完成[环境准备](#environment-preparation)：

- [快速安装](#quick-installation)
- [源码安装](#install-from-source)
- [镜像安装](#container-image-installation)

<a id="environment-preparation"></a>

## 环境准备

**硬件要求**

- 华为昇腾产品：支持Atlas A2系列产品、Atlas A3系列产品、Ascend 950PR&950DT系列产品。

- NPU配置：建议单卡32GB及以上内存。

- 操作系统：需Linux系统，具体请参考[兼容性查询助手](https://www.hiascend.com/hardware/compatibility)。

**软件依赖**

确定CANN、Python和torch_npu软件版本并安装。如需具体安装步骤，请参考华为昇腾社区官网[《CANN快速安装》](https://www.hiascend.com/cann/download)完成驱动与固件安装。

- CANN版本：9.2.0
- Python版本：3.11
- torch_npu版本：2.10.0.post7

注：更多配套关系请参考[版本说明表](./release_note.md#version-compatibility-matrix)。

<a id="quick-installation"></a>

## 快速安装

```bash
pip install triton-ascend --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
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

> 提醒：`pip install` 传入 `--no-build-isolation` 参数，可加快无变更构建速度。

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
    | `LLVM_SYSPATH`                | None          | 指定本地已编译好的LLVM安装路径。设置后不再下载LLVM预编译包，离线构建时必填，即上文构建LLVM步骤中的 `${LLVM_INSTALL_PREFIX}`。 |
    | `TRITON_BUILD_WITH_CLANG_LLD` | true          | 使用 clang/clang++ 作为编译器、lld作为链接器，需提前安装clang>=15、lld>=15。 |
    | `TRITON_BUILD_WITH_CCACHE`    | true          | 启用ccache缓存编译结果，加速重复构建，需提前安装ccache。 |
    | `TRITON_BUILD_PROTON`         | OFF           | 是否构建Proton性能分析器（profiler）。需要时设为 `ON`。 |
    | `TRITON_BUILD_TD`             | OFF           | 是否构建TD（Triton-distributed-ascend）相关组件，默认关闭。 |
    | `TRITON_BUILD_NPUIR`          | OFF           | 是否在安装过程中同步编译AscendNPU-IR。设为 `ON` 时会触发 `build_npuir.py` 流程；AscendNPU-IR编译依赖CANN，需source /usr/local/Ascend/ascend-toolkit/set_env.sh（以root用户默认安装路径为例）且可用磁盘大于30GB。 |
    | `TRITON_WHEEL_NAME`           | triton_ascend | 生成的wheel包名称，一般无需修改。 |
    | `TRITON_APPEND_CMAKE_ARGS`    | None          | 追加透传给CMake的参数，多个参数用空格分隔。例如追加 `-DTRITON_BUILD_UT=OFF` 可关闭单元测试构建。 |
    | `TRITON_OFFLINE_BUILD`        | OFF           | 设为 `ON` 后禁止构建过程中访问网络下载依赖（会自动关闭需联网拉取googletest的单元测试构建），用于离线环境。 |
    | `MAX_JOBS`                    | 2 × CPU core  | 编译并行任务数。内存紧张时可调小，例如 `export MAX_JOBS=8`。 |
    | `TRITON_PARALLEL_LINK_JOBS`   | None          | 并行链接任务数。链接阶段占用内存较大，内存不足时可设为 `1`。 |
    | `IS_MANYLINUX`                | OFF           | 设为 `ON` 后构建生成的wheel包为manylinux兼容格式，用于在不同Linux发行版上安装。 |

4. **（可选）Triton-distributed-ascend**：若使用[Triton-distributed-ascend](https://gitcode.com/Ascend/Triton-distributed-ascend)的功能，需源码编译shmem v1.7.0组件。

4.1 获取源码：

  ```bash
    git clone https://gitcode.com/cann/shmem.git
    cd shmem
    git checkout v1.7.0
  ```

4.2 源码编译：

请参考[shmem项目](https://gitcode.com/cann/shmem) README.md中“安装”->“方式三：源码编译”章节。

<a id="container-image-installation"></a>

## 镜像安装

**表2**Triton Ascend部分镜像表

| 芯片类型 | 镜像标签 |  镜像下载命令 |
|----------|----------|-------------|
| A2 | 3.6.0-cann9.2.0-torch_npu2.10.0.post7-910b-debian12-py3.11 | `docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-910b-debian12-py3.11` |
| A2 | 3.6.0-cann9.2.0-torch_npu2.10.0.post7-910b-ubuntu24.04-py3.11 | `docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-910b-ubuntu24.04-py3.11` |
| A2 | 3.6.0-cann9.2.0-torch_npu2.10.0.post7-910b-openeuler24.03-py3.11 | `docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-910b-openeuler24.03-py3.11` |
| A3 | 3.6.0-cann9.2.0-torch_npu2.10.0.post7-a3-debian12-py3.11 |  `docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-a3-debian12-py3.11` |
| A3 | 3.6.0-cann9.2.0-torch_npu2.10.0.post7-a3-ubuntu24.04-py3.11 | `docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-a3-ubuntu24.04-py3.11` |
| A3 | 3.6.0-cann9.2.0-torch_npu2.10.0.post7-a3-openeuler24.03-py3.11| `docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-a3-openeuler24.03-py3.11` |
| 950 | 3.6.0-cann9.2.0-torch_npu2.10.0.post7-950-debian12-py3.11  | `docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-950-debian12-py3.11` |
| 950 | 3.6.0-cann9.2.0-torch_npu2.10.0.post7-950-ubuntu24.04-py3.11  | `docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-950-ubuntu24.04-py3.11` |
| 950 | 3.6.0-cann9.2.0-torch_npu2.10.0.post7-950-openeuler24.03-py3.11 | `docker pull quay.io/ascend/triton:3.6.0-cann9.2.0-torch_npu2.10.0.post7-950-openeuler24.03-py3.11` |

> 更多镜像请参考[OVERVIEW.md](https://github.com/triton-lang/triton-ascend/blob/main/docker/OVERVIEW.zh.md)。

**镜像使用**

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

说明Triton Ascend包安装成功了。继续运行tutorials中向量加法示例验证后端是否编译成功。向量加法示例：[01-vector-add.py](https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/tutorials/01-vector-add.py)。

```bash
# Set up the CANN environment for the default root installation in /usr/local/Ascend.
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# Clone the triton-ascend repository and examples. Skip this step if you already have the source checkout.
git clone https://github.com/triton-lang/triton-ascend.git
# Run the tutorial example.
python3 ./triton-ascend/third_party/ascend/tutorials/01-vector-add.py
```

观察到类似的输出即说明环境配置正确：

``` output
output_torch: tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
output_triton: tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
The maximum difference between torch and triton is 0.0
======Vector Add Test Passed!======
```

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

``` output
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

> **运行全部用例前请先安装开发依赖。**`pytest_ut` 目录包含仅列入 `requirements_dev.txt` 的测试模块
> （例如 `test_attn_cp.py` 依赖 `einops`）。只按上文 `pip install pytest pytest-xdist` 准备环境时，pytest 会在
> 收集阶段报 `ModuleNotFoundError: No module named 'einops'` 一类错误（实测一次约 15 个模块收集失败），
> 这并不代表 Triton Ascend 安装失败。请先执行 `pip install -r requirements_dev.txt`，或只运行需要的测试文件。

## 安装常见问题

**问题一：安装torch_npu时出现报错“ERROR: No matching distribution found for torch==2.7.1+cpu”**

**解决措施**

可以尝试手动安装Torch后再安装torch_npu：

```bash
pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
```

**问题二：编译安装Triton Ascend时，如果GCC < 9.4.0，可能报错“ld.lld: error: unable to find library -lstdc++fs”**

**解决措施**

一般是链接器无法找到stdc++fs库引起的报错。该库用于支持GCC 9之前版本的文件系统特性。此时需要手动把CMake文件中以下相关代码片段的注释打开。
文件路径：`triton-ascend/CMakeLists.txt`

```cmake
if (NOT WIN32 AND NOT APPLE)
link_libraries(stdc++fs)
endif()
```

**问题三：执行算子时报错“ModuleNotFoundError: No module named 'triton._C.libtriton.ascend'; 'triton._C.libtriton' is not a package”**

**根因分析**

Triton Ascend目录被Triton覆盖，导致Triton Ascend功能受损。

**解决措施**

卸载已损坏的Triton Ascend，重新安装即可。以3.2.1版本为例，可执行如下命令修复：

```bash
pip uninstall triton-ascend triton
pip install triton-ascend==3.2.1 --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

**问题四：Triton Ascend 3.2.1版本为何新增依赖Triton？**

答复：Triton Ascend是基于Triton进行的二次开发，与Triton安装目录同名。若用户安装Triton Ascend之后，再次安装Triton或依赖Triton的三方件，会覆盖Triton目录，导致Triton Ascend功能受损。
因此通过增加Triton依赖，当Triton被覆盖安装时会有如下提醒：

```text
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.
triton-ascend 3.2.1 requires triton==3.5.0, but you have triton 3.5.1 which is incompatible.
```

若用户遇到该问题且想恢复Triton Ascend功能，可根据问题三的解决措施进行命令修复。

**问题五：Triton Ascend 3.2.1版本依赖的Triton版本为何不一致？**

答复：x86与ARM使用不同版本的社区Triton安装包，是因为社区从Triton 3.2版本开始提供x86安装包，而ARM安装包是从Triton 3.5版本开始提供的。

**问题六：如何确认芯片类型？**

可以使用npu-smi命令查看系统上的NPU型号。例如，在npu-smi info命令的输出中，“910B4”对应芯片类型Atlas A2系列产品：

```bash
npu-smi info
```

```text
+------------------------------------------------------------------------------------------------------------------+
| npu-smi 26.0.rc1                            Version: 26.0.rc1                                                    |
+---------------------------+---------------+----------------------------------------------------------------------+
| NPU   Name                | Health        | Power(W)             Temp(C)                 Hugepages-Usage(page)   |
| Chip                      | Bus-Id        | AICore(%)            Memory-Usage(MB)        HBM-Usage(MB)           |
+===========================+===============+======================================================================+
| 0     910B4               | OK            | 82.6                 32                      0    / 0                |
| 0                         | 0000:C1:00.0  | 0                    0    / 0                2871 / 32768            |
+===========================+===============+======================================================================+
+---------------------------+---------------+----------------------------------------------------------------------+
| NPU     Chip              | Process id    | Process name       | Process memory(MB)    | Process id in container |
+===========================+===============+======================================================================+
| No running processes found in NPU 0                                                                              |
```
