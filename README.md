<!-- markdownlint-disable-file MD041 -->

<h3 align="center"><font size="68">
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
| <a href="https://triton-ascend.readthedocs.io/en/latest/"><b>Official Documentation</b></a> | <a href="https://www.hiascend.com/cn/developer/operator?tag=triton&tab=triton"><b>Operator Development User Journey</b></a> | <a href="https://docs.google.com/document/d/1qfat2wZtO2nfZb5FC2dWAcR6sTqgTNSvvh7MzTDoI4s/edit?pli=1&tab=t.0"><b>Community Meetings</b></a> | <a href="https://www.hiascend.com/"><b>About Huawei Ascend</b></a> |
</p>

---

## 🔥 Latest News

- [2026.12.15] Triton Ascend 3.6.0.post3 official release is now available
- [2026.10.29] Triton Ascend 3.6.0.post2 official release is now available
- [2026.10.15] Triton Ascend 3.2.2.post2 and 3.6.0 official releases are now available
- [2026.07.31] Triton Ascend 3.2.2 official release is now available
- [2026.04.30] Triton Ascend 3.2.1 official release is now available
- [2026.01.20] Triton Ascend 3.2.0 official release is now available

<div style="margin-left:1em">
<details>
<summary>More latest news</summary>

- [2025.11.14] Triton Ascend 3.2.0rc4 pre-release is now available:<br>- [Extended the tt.fp_to_fp interface to add FP8 type conversion support](https://gitcode.com/Ascend/triton-ascend/pull/891) <br>- [Added the scatter_ub_to_out interface to support efficient data scatter operations from UB to GM](https://gitcode.com/Ascend/triton-ascend/pull/864).
- [2025.09.30] Improved Scan/Sort Triton Python APIs, supporting non-contiguous memory access, and completed adaptation of key Triton operators in vLLM and SGLang open-source repositories.
- [2025.09.19] Supported Triton Ascend [nightly package](https://test.pypi.org/project/triton-ascend/#history) extraction.
- [2025.08.15] Improved Atomic-class Triton Python API support, completed adaptation of key Triton operators in the FlagGems open-source repository, and provided reference examples for high-performance implementations of simple operators such as Matmul.
- [2025.06.30] Supported 85% of Triton Python APIs, supporting contiguous memory access, covering basic usage scenarios.
- [2025.05.20] Triton Ascend is open-sourced, GitCode repository is alive.

</details>
</div>

---

## Introduction

**Triton Ascend** is an optimized version of Triton adapted for Huawei Ascend processors. It is used for efficient automatic kernel tuning, operator compilation, and deployment. By remaining compatible with Triton's core syntax while being deeply optimized for Huawei Ascend NPU features, it helps users quickly develop and deploy high-performance computing tasks on the Huawei Ascend platform.

## 📖 Quick Installation

### Environment Preparation

#### Hardware Requirements

Supported operating systems: Linux (aarch64/x86_64)

Supported Huawei Ascend products: Atlas A2 products/Atlas A3 products/Ascend 950PR&950DT products

Minimum hardware configuration: single card with 32GB memory (recommended)

#### Software Dependencies

Determine and install the Python, CANN, and TorchNPU software versions. This step must be completed before both package installation and source code compilation installation.

- Python version selection: 3.11 recommended, 3.10-3.14 supported (see the [Release Notes](./docs/en/release_note.md#version-compatibility-matrix)).

- CANN version selection: You can visit the Huawei Ascend community website and follow the <a href="https://www.hiascend.com/cann/download" style="text-decoration: none; color: #0066cc;">community software installation guide</a> to complete the CANN installation and configuration. It is recommended to download and install version 9.3.0.

- TorchNPU version selection: The currently bundled TorchNPU version is 2.10.0.post8.

### Accessing Huawei Ascend NPU

If you need to access Huawei Ascend NPU computing resources for development or testing, please visit the [HiDevLab - Online Development](https://hidevlab.huawei.com/online-develop-intro) page on the HiDevLab platform to apply for free access.

### Quick Installation

```bash
# Taking the installation of triton-ascend 3.6.0.post3 as an example
pip install triton-ascend
```

### Nightly Build Installation

We provide weekly-updated nightly test packages. Use the command below to install:

```bash
pip install triton-ascend --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly
```

> Note: If a release version of `triton-ascend` is already installed, pip may report `Requirement already satisfied` and keep the old version. Uninstall it first (`pip uninstall -y triton-ascend triton`) or pin the nightly version explicitly.

All nightly packages can be found in the [package list](https://mirrors.huaweicloud.com/ascend/repos/pypi/nightly/triton-ascend/).

> Note: Nightly builds are for testing only and not intended for production.

### Source Installation

<div style="margin-left:1em">
<details>
<summary>More source installation</summary>

#### Install Dependencies

```bash
apt update
# Supported clang versions: clang-15, clang-17, clang-20 (clang-20 recommended)
# Ubuntu 22.04 (jammy) archives only ship clang up to 15; add the official
# LLVM apt repository to install clang-20:
curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key -o /etc/apt/trusted.gpg.d/apt.llvm.org.asc
echo "deb http://apt.llvm.org/jammy/ llvm-toolchain-jammy-20 main" > /etc/apt/sources.list.d/llvm-toolchain.list
apt update
apt install zlib1g-dev clang-20 lld-20
apt install ccache # optional
update-alternatives --install /usr/bin/clang clang /usr/bin/clang-20 100
update-alternatives --install /usr/bin/clang++ clang++ /usr/bin/clang++-20 100
pip install ninja cmake wheel pybind11 # build-time dependencies
```

#### Build Triton Ascend

```bash
git clone https://github.com/triton-lang/triton-ascend.git && cd triton-ascend
git checkout main
pip install -e . --extra-index-url=https://repo.huaweicloud.com/repository/pypi/simple
```

> Tip: Pass `--no-build-isolation` to `pip install` to make nop builds faster.

#### Custom LLVM Build (Optional)

```bash
# If you need to customize the LLVM build process, you can execute this step first before compiling Triton Ascend
# Check out the specified version of LLVM source code and apply patches
git clone --no-checkout https://github.com/llvm/llvm-project.git
cd llvm-project
git checkout 18f9e623e4c891ba31ff817c07197707ac9bc593
wget https://raw.githubusercontent.com/triton-lang/triton-ascend/main/third_party/ascend/patch/llvm_patch_18f9e62.patch
git apply llvm_patch_18f9e62.patch

export LLVM_INSTALL_PREFIX=/path/to/llvm-install

# Build a custom LLVM version
cd {PATH_TO}/llvm_project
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

# Compile Triton Ascend
git clone https://github.com/triton-lang/triton-ascend.git && cd triton-ascend

LLVM_SYSPATH=${LLVM_INSTALL_PREFIX} \
TRITON_BUILD_WITH_CCACHE=true \
TRITON_BUILD_WITH_CLANG_LLD=true \
TRITON_BUILD_PROTON=OFF \
TRITON_WHEEL_NAME="triton-ascend" \
TRITON_APPEND_CMAKE_ARGS="-DTRITON_BUILD_UT=OFF" \
python3 setup.py install
```

#### Verify the Installation

Run:

```bash
python3 -c "import triton.backends.ascend as ascend;print('triton-ascend version:', ascend.__version__)"
```

If the output is:

```bash
triton-ascend version: <version>
```

Triton Ascend is installed successfully.

</details>
</div>

### Docker Image Usage

<div style="margin-left:1em">
<details>
<summary>More Docker image usage</summary>

- We provide a Dockerfile to help you install the Docker environment image. The build process uses the `quay.io/ascend/cann` pre-built image as the base image, skipping the CANN installation step and significantly speeding up the build.

- You need to specify the `CANN_BASE_IMAGE` parameter via `--build-arg` to select the appropriate CANN base image for your machine. Available CANN base image tags can be found at [quay.io/ascend/cann](https://quay.io/repository/ascend/cann?tab=tags).

- You can check the NPU model on your system using the npu-smi command.

```bash
git clone https://github.com/triton-lang/triton-ascend.git && cd triton-ascend
docker build \
--build-arg CANN_BASE_IMAGE=quay.io/ascend/cann:9.2.1-a3-ubuntu22.04-py3.12 \
-t triton-ascend-image:latest -f ./docker/Dockerfile .
```

- To start a container from this image, you can refer to the following command:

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

# Enter the container
docker exec -u root -it triton-ascend_container /bin/bash
```

</details>
</div>

## ✏️ Documentation Entry

- [Quick Start](./docs/en/quick_start.md)

- [Complete Online Documentation (Recommended)](https://triton-ascend.readthedocs.io/en/latest/index.html)

- [Installation Guide](./docs/en/installation_guide.md)

- [Architecture Design and Core Features](./docs/en/architecture_design_and_core_features.md)

- [Operator Development Guide](./docs/en/programming_guide/index.md)

- [Operator Migration Guide](./docs/en/migration_guide/migrate_from_gpu.md)

- [Operator Debugging Guide](./docs/en/debug_guide/debugging.md#)

- [Performance Tuning Guide](./docs/en/debug_guide/profiling.md#)

- [Environment Variables Reference](./docs/en/environment_variable_and_compiler_options_reference.md)

- [FAQ](./docs/en/FAQ.md)

## 🏘️ Community Activities

1. [Meeting Time, Link, and Minutes](https://docs.google.com/document/d/1qfat2wZtO2nfZb5FC2dWAcR6sTqgTNSvvh7MzTDoI4s/edit?pli=1&tab=t.0)

## 🤝 Community and Contribution

- Welcome to participate in Triton Ascend development and code contribution. For details, please refer to the [Contribution Guide](./docs/en/community/CONTRIBUTING.md)

- Please report any bugs you encounter via [Issue](https://github.com/triton-lang/triton-ascend/issues).
