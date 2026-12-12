# Installation Guide

**Triton Ascend** is an optimized version of Triton adapted for Huawei Ascend processors. It provides automatic kernel tuning, operator compilation and deployment capabilities. It supports Atlas A2 products/Atlas A3 products/Ascend 950PR&950DT products, is compatible with core Triton syntax, and has been deeply optimized for Huawei Ascend NPU features, including automatic parsing of kernel parameters, optimized memory access logic, and improved secure deployment mechanisms.

This guide instructs developers to install **Triton Ascend** on **Ubuntu**, covering three installation methods: quick installation, source installation and container image installation. It also includes environment validation and common issue troubleshooting.

## Installation Methods

This guide provides the following three installation methods. Complete [Environment Preparation](#environment-preparation) first:

- [Quick Installation](#quick-installation): Install directly with pip, suitable for quick trials and general use.
- [Source Installation](#install-from-source): Build from source, suitable for developers who need to modify the source code or customize the LLVM build.
- [Container Image Installation](#container-image-installation): Use a prebuilt container image, suitable for a complete runtime environment or containerized deployment.

<a id="choose-installation-method"></a>

### How to Choose an Installation Method

Determine the method in the following order:

1. **Do you need to modify the Triton Ascend source or customize LLVM?**
   Yes → [Source Installation](#install-from-source). Additional build dependencies such as clang/lld are required.
2. **Are CANN and torch_npu installed on the host, and do their versions meet the compatibility requirements for the Triton Ascend version you plan to install?** (Check with the [recommended version compatibility table](./release_note.md#version-compatibility-matrix).)
   Yes → [Quick Installation](#quick-installation). Use pip to directly manage installation, upgrades, and uninstalls.
3. **Do you want a complete, isolated runtime environment in a container (no CANN on the host, or inconvenient to install CANN on the host)?**
   Yes → [Container Image Installation](#container-image-installation). The image already contains CANN, torch_npu, and Triton Ascend; there is no need to run pip installation again.
   No → First install CANN and torch_npu as described in [Environment Preparation](#environment-preparation), then perform [Quick Installation](#quick-installation).

| Your Scenario | Recommended Method | Prerequisites |
| --- | --- | --- |
| First trial, quick verification, operator development | Quick Installation | CANN and torch_npu matching the chip are installed, and their versions meet the compatibility requirements |
| Modifying backend/compiler source, debugging the build | Source Installation | The same as above, plus build dependencies such as clang/lld, cmake, and ninja |
| Container-based development, no CANN on the host, or environment isolation | Container Image Installation | NPU driver and Docker are installed, and the chip matches the image tag |

> Choose only one of the three methods. The image already contains Triton Ascend, so there is no need to run `pip install triton-ascend` again inside the container. To test a source installation in the image, first run `pip uninstall triton-ascend triton`.

<a id="environment-preparation"></a>

## Environment Preparation

### Hardware Requirements

- Huawei Ascend products: Atlas A2 products/Atlas A3 products/Ascend 950PR&950DT products.

- NPU configuration: at least 32 GB of memory per card is recommended.

- Operating system: A Linux system is required. For details, refer to the [Compatibility Query Assistant](https://www.hiascend.com/hardware/compatibility).

### Software Dependencies

Determine the CANN, Python, and TorchNPU software versions and install them. For the driver and firmware installation, refer to [CANN Quick Installation](https://www.hiascend.com/cann/download) on the official Huawei Ascend community website.

- CANN version: 9.2.0
- Python version: 3.11 (recommended; supported range: 3.10-3.13)
- TorchNPU version: 2.10.0.post7

Note: For more compatibility relationships, refer to the [Release Notes](./release_note.md#version-compatibility-matrix).

<a id="quick-installation"></a>

## Quick Installation

```bash
pip install triton-ascend --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

> **Note**: The command above does not specify a version, so the latest version available in the software source is installed by default. To install a specific version, specify the version explicitly and make sure it is compatible with your installed CANN and torch_npu (see the [recommended version compatibility table](./release_note.md#version-compatibility-matrix)).

```bash
pip install "triton-ascend==<version>" --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

<a id="install-from-source"></a>

## Source Installation

### Install Dependencies

```bash
apt update
apt install zlib1g-dev clang-15 lld-15
apt install ccache # optional
update-alternatives --install /usr/bin/clang clang /usr/bin/clang-15 100
update-alternatives --install /usr/bin/clang++ clang++ /usr/bin/clang++-15 100
pip install ninja cmake wheel pybind11 # build-time dependencies
```

### Compile Triton Ascend

```bash
git clone https://github.com/triton-lang/triton-ascend.git && cd triton-ascend
git checkout main
pip install -e . --extra-index-url=https://repo.huaweicloud.com/repository/pypi/simple
```

> Tip: Pass `--no-build-isolation` to `pip install` to make nop builds faster.

### Custom LLVM Build (Optional)

If you need to customize the LLVM build process, follow the steps below to compile Triton Ascend.

1. **Prepare the source code**: Check out the LLVM source code of the specified version with `git checkout` and apply the patch.

    ```bash
    git clone --no-checkout https://github.com/llvm/llvm-project.git
    cd llvm-project
    git checkout f6ded0be897e2878612dd903f7e8bb85448269e5
    wget https://raw.githubusercontent.com/triton-lang/triton-ascend/main/third_party/ascend/patch/llvm_patch_f6ded0b.patch
    git apply llvm_patch_f6ded0b.patch
    ```

2. **Build LLVM**: The path `/path/llvm-install` is the LLVM installation path planned by the user, which needs to be adjusted according to the actual situation.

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

3. **Compile Triton Ascend**

    ```bash
    git clone https://github.com/triton-lang/triton-ascend.git && cd triton-ascend
    LLVM_SYSPATH=${LLVM_INSTALL_PREFIX} \
    TRITON_BUILD_WITH_CCACHE=true \
    TRITON_BUILD_WITH_CLANG_LLD=true \
    TRITON_BUILD_PROTON=OFF \
    TRITON_WHEEL_NAME="triton_ascend" \
    TRITON_APPEND_CMAKE_ARGS="-DTRITON_BUILD_UT=OFF" \
    python3 setup.py install
    ```

    **Table 1** Source‑build environment‑variable reference

    | Option (Environment Variable) | Default                 | Description                                                                                                                                                                                                                                                                          |
    |-------------------------------|-------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
    | `LLVM_SYSPATH`                | None                    | Path to a locally pre-built LLVM installation. When set, the prebuilt LLVM package is not downloaded; required for offline builds, pointing to the `${LLVM_INSTALL_PREFIX}` from the LLVM build step above.                                                                          |
    | `TRITON_BUILD_WITH_CLANG_LLD` | true                    | Use clang/clang++ as the compiler and lld as the linker; clang>=15 and lld>=15 must be installed in advance.                                                                                                                                                                         |
    | `TRITON_BUILD_WITH_CCACHE`    | true                    | Enable ccache to cache build results and speed up repeated builds; ccache must be installed in advance.                                                                                                                                                                              |
    | `TRITON_BUILD_PROTON`         | OFF                     | Builds the Proton profiler for collecting execution metrics. Set to `ON` when needed.                                                                                                                                                                                                                       |
    | `TRITON_BUILD_TD`             | OFF                     | Whether to build the TD (Triton-distributed-ascend) components; disabled by default.                                                                                                                                                                                                 |
    | `TRITON_BUILD_NPUIR`          | OFF                     | Whether to build AscendNPU-IR during installation. Setting it to `ON` triggers the `build_npuir.py` flow. AscendNPU-IR compilation depends on CANN. Source `/usr/local/Ascend/ascend-toolkit/set_env.sh` (example for default root install path) and ensure >30GB free disk space. |
    | `TRITON_WHEEL_NAME`           | triton_ascend           | Name of the generated wheel package; usually no need to modify.                                                                                                                                                                                                                      |
    | `TRITON_APPEND_CMAKE_ARGS`    | None                    | Extra arguments passed through to CMake, separated by spaces. For example, append `-DTRITON_BUILD_UT=OFF` disables unit test compilation.                                                                                                                                              |
    | `TRITON_OFFLINE_BUILD`        | OFF                     | When set to `ON`, prevents the build from accessing the network to download dependencies (it also disables unit-test builds that fetch googletest); used in offline environments.                                                                                                    |
    | `MAX_JOBS`                    | 2 × number of CPU cores | Number of parallel compile jobs. Lower it when memory is tight, e.g. `export MAX_JOBS=8`.                                                                                                                                                                                            |
    | `TRITON_PARALLEL_LINK_JOBS`   | None                    | Number of parallel link jobs. Linking is memory intensive; set to `1` when memory is insufficient.                                                                                                                                                                                   |
    | `IS_MANYLINUX`                | OFF                     | When set to `ON`, the generated wheel package is built in the manylinux-compatible format, so it can be installed across different Linux distributions.                                                                                                                              |

4. **(Optional) Triton-distributed-ascend**: If you use the features of [Triton-distributed-ascend](https://gitcode.com/Ascend/Triton-distributed-ascend), you need to build shmem v1.7.0, the shared-memory communication library, from source.

4.1 Obtain the source code:

```bash
    git clone https://gitcode.com/cann/shmem.git
    cd shmem
    git checkout v1.7.0
```

4.2 Compile from source:

Refer to the ['Installation' -> 'Method 3: Build from source' section](https://gitcode.com/cann/shmem/blob/v1.7.0/README_en.md#installation:~:text=Method%203%3A%20Build%20from%20source) of the [shmem project](https://gitcode.com/cann/shmem) README.md.

<a id="container-image-installation"></a>

## Container Image Installation

<a id="identify-chip-model"></a>

### Confirm the Chip Model and Image Tag

The chip segment in an image tag (`910b`/`a3`/`950`) must match the actual chip. Selecting the wrong one causes errors such as `aclnnAdd_5_AddAiCore cannot be found` when running operators. For the full procedure, field rules, and chip-family mapping, see [FAQ: How can I confirm the chip model?](./FAQ.md#faq-identify-chip).

Selected Triton Ascend Container Images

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

For more images, please refer to [OVERVIEW.md](https://github.com/triton-lang/triton-ascend/blob/main/docker/OVERVIEW.md).

### Using the Image

```bash
# Using 3.6.0-cann9.2.0-torch_npu2.10.0.post7-910b-ubuntu24.04-py3.11 as an example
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

# The image has installed the basic components(such as CANN, TorchNPU, and Triton Ascend) required by the operators
# and can directly run the sample.
docker exec -u root -it triton-ascend_container /bin/bash
```

> Note: The image already configures the CANN environment through ENV/ENTRYPOINT, so manual execution of `source set_env.sh` is usually unnecessary inside the container. If you override ENTRYPOINT or use a custom image, source the `set_env.sh` for the actual CANN installation path.
>
> If the card specified by `--device` is already in use, container initialization may fail with a resource-busy error. On the host, first run `npu-smi info` to check device usage, then check the container information to verify the target device mapping and determine whether the occupying process belongs to another container or the host. If it belongs to another container, stop that container, or recreate the current container with a free device. If it is a host process, handle it as a host process. A running container cannot change its device mapping; wait for the device to be released and recreate the container. Do not bind the same card to multiple containers.

Note: If you want to compile Triton Ascend from source inside this container, first uninstall pre‑installed packages: `pip uninstall triton-ascend triton`.

## Installation Verification & Testing

### Verify Installation

Run:

```bash
python3 -c "import triton.backends.ascend as ascend;print('triton-ascend version:', ascend.__version__)"
```

If the output is:

```output
triton-ascend version: <version>
```

The Triton Ascend package is installed successfully. Continue by running the vector-add example in the tutorials to verify that the backend compiled successfully.

```bash
# Set CANN environment variables (using root user default install path `/usr/local/Ascend` as example)
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# Clone the triton-ascend repository and examples. Skip this step if you already have the source checkout.
git clone https://github.com/triton-lang/triton-ascend.git
cd triton-ascend
# Run the tutorial example from the repository root.
python3 third_party/ascend/tutorials/01-vector-add.py
```

If you see similar output, the environment is configured correctly:

```output
output_torch: tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
output_triton: tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
The maximum difference between torch and triton is 0.0
======Vector Add Test Passed!======
```

The example imports torch_npu and runs one operator. If it fails with `libruntime_common.so: undefined symbol`, check the order of `devlib` and `lib64` in `LD_LIBRARY_PATH` (see [FAQ](./FAQ.md#faq-devlib-order)).

### Run Unit Tests (Optional)

Unit‑test cases are located under `third_party/ascend/unittest/pytest_ut`.

```bash
# Set CANN environment variables (using the default installation path `/usr/local/Ascend` as an example)
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# Install pytest
pip install pytest pytest-xdist
# Run single test case (vector‑add example)
python -m pytest third_party/ascend/unittest/pytest_ut/test_add.py
```

The output after execution is similar to the following:

```output
collected 6 items
third_party/ascend/unittest/pytest_ut/test_add.py ......
```

Use these commands for full test suites:

```bash
# Run all test cases serially
python -m pytest third_party/ascend/unittest/pytest_ut

# Run all tests in parallel (requires pytest‑xdist)
python -m pytest -n 8 third_party/ascend/unittest/pytest_ut

# Run parallel tests with verbose output
python -m pytest -sv -n 8 third_party/ascend/unittest/pytest_ut
```

**Note**: The gated test cases in `pytest_ut` keep evolving as features are developed, and some cases cover features not yet supported by the release version, so they are expected to fail on release versions. To run the full unit test suite, install the latest Nightly (daily build) test package first:

```bash
# If a release version is already installed, uninstall it first (otherwise pip may keep the old version)
pip uninstall -y triton-ascend triton
# Install the latest Nightly package
pip install triton-ascend --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly
```

In addition, some test cases depend on third-party Python packages (such as `einops` and `scipy`); without them the corresponding cases cannot run, so install them as needed, for example: `pip install einops scipy`.

> **Before running the whole suite, install the development requirements.** Those packages, plus the rest of
> the test-only dependencies, are pinned in `requirements_dev.txt`. With only `pip install pytest pytest-xdist`,
> pytest fails during collection with `ModuleNotFoundError` for roughly 15 modules - that is a missing
> development-dependency symptom, not a broken Triton Ascend installation. Run
> `pip install -r requirements_dev.txt` first, or run only the test files you need.

<a id="installation-faq"></a>

## Installation FAQ

### Question 1: An error "ERROR: No matching distribution found for torch==2.7.1+cpu" is reported when installing TorchNPU

**Solution:**

You can try installing Torch manually first and then installing TorchNPU:

```bash
pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
```

### Question 2: When compiling and installing Triton Ascend, if GCC < 9.4.0, the error "ld.lld: error: unable to find library -lstdc++fs" may be reported

**Solution:**

This error is usually caused by the linker being unable to find the stdc++fs library. This library is used to support the file system features of versions before GCC 9. In this case, you need to manually uncomment the following code snippet in the CMake file.
File path: triton-ascend/CMakeLists.txt

```cmake
if (NOT WIN32 AND NOT APPLE)
link_libraries(stdc++fs)
endif()
```

### Question 3: An error ModuleNotFoundError: No module named 'triton._C.libtriton.ascend'; 'triton._C.libtriton' is not a package is reported when running operators

**Root Cause Analysis:**

The Triton Ascend directory is overwritten by Triton, which damages the functionality of Triton Ascend.

**Solution:**

Uninstall the corrupted Triton Ascend and reinstall it. Taking version 3.2.1 as an example, you can run the following commands to fix the issue:

```bash
pip uninstall triton-ascend triton
pip install triton-ascend==3.2.1 --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

### Question 4: Why does Triton Ascend 3.2.1 add a dependency on Triton?

Answer: Triton Ascend is a secondary development based on Triton and shares the same name as the Triton installation directory. If users install Triton or third-party packages that depend on Triton after installing Triton Ascend, the Triton directory will be overwritten, which damages the functionality of Triton Ascend.
Therefore, by adding a dependency on Triton, the following reminder will be shown when Triton is overwritten:

```text
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.
triton-ascend 3.2.1 requires triton==3.5.0, but you have triton 3.5.1 which is incompatible.
```

If you encounter this issue and want to restore the functionality of Triton Ascend, perform the command repair described in Question 3.

### Question 5: Why are the Triton versions depended on by Triton Ascend 3.2.1 inconsistent?

Answer: x86 and Arm use different versions of community Triton installation packages because the community has provided x86 installation packages since Triton 3.2, while Arm installation packages have been provided only since Triton 3.5.
