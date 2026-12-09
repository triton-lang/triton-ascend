# Triton Ascend Quick Start

This document uses the online installation and running of the vector addition example via the software package deployment method in an **Ubuntu 22.04** environment as an example, guiding users to quickly get started with **Triton Ascend**. For more installation methods, please refer to the [Installation Guide](./installation_guide.md).

> This page follows the order “confirm the chip → prepare the environment → install → run an example” to get the vector addition example running. If you already have a GPU operator to migrate, or want to tune performance, see [Migrate an Operator](#migrate-operator) and [Tune Performance](#tune-performance).

## Workflow

| Step | Expected Result | If Something Goes Wrong |
| --- | --- | --- |
| [1. Confirm the chip type](#check-chip) | Full SoC name, such as `Ascend910B4` or `Ascend910_9382` | [Confirm the Chip Model and Image Tag](./FAQ.md#faq-identify-chip) |
| [2. Prepare the environment](#environment-preparation) | `torch.npu.is_available()` prints `True` | [Environment Preparation](./installation_guide.md#environment-preparation) |
| [3. Install Triton Ascend](#quick-installation) | `triton-ascend version: ...` is printed | [Installation FAQ](./installation_guide.md#installation-faq) |
| [4. Run the vector addition example](#run-first-example) | `Vector Add Test Passed!` is printed | [FAQ](./FAQ.md) |

## Project Introduction

**Triton Ascend** is an optimized version of Triton adapted for Huawei Ascend processors. It is used for efficient automatic kernel tuning, operator compilation, and deployment. By remaining compatible with Triton's core syntax while being deeply optimized for Huawei Ascend NPU features, it helps users quickly develop and deploy high-performance computing tasks on the Huawei Ascend platform.

<a id="check-chip"></a>

## Confirm the Chip Type

Image tags and CANN packages must match the chip. On A3 machines, `npu-smi info` may show only `Ascend910`, so do not use it to choose an `910b` (A2) image. For the complete procedure and image-tag mapping, see [FAQ: How can I confirm the chip model?](./FAQ.md#faq-identify-chip).

If `npu-smi: command not found` appears, the driver is not installed; complete [Environment Preparation](./installation_guide.md#environment-preparation) first.

<a id="environment-preparation"></a>

## Environment Preparation

### Hardware Requirements

Supported operating systems: Linux (aarch64/x86_64)

Supported Huawei Ascend products: Atlas A2 products/Atlas A3 products/Ascend 950PR&950DT products

Minimum hardware configuration: 32 GB memory per card (recommended)

### Software Dependencies

Determine and install the CANN, Python, and TorchNPU software versions. For the driver and firmware installation, you can refer to [CANN Quick Installation](https://www.hiascend.com/cann/download) on the Huawei Ascend community official website. For complete torch_npu installation instructions, see the [PyTorch Installation Guide](https://github.com/Ascend/pytorch/blob/master/docs/zh/installation_guide/quick_install.md).

- CANN version: 9.2.0
- Python version: 3.11 (recommended; supported range: 3.10-3.13)
- TorchNPU version: 2.10.0.post7

After CANN is installed, run the following command to install torch_npu (it installs the matching PyTorch version automatically):

```bash
pip install torch_npu==2.10.0.post7
```

If torch_npu cannot be found in the default source, install it from the Huawei Cloud mirror:

```bash
pip install torch_npu==2.10.0.post7 --extra-index-url=https://repo.huaweicloud.com/repository/pypi/simple
```

> If the torch_npu installation fails, see Question 1 in the [Installation FAQ](./installation_guide.md#installation-faq).

Note: The torch_npu version must match the CANN and Python versions (2.10.0.post7 is currently recommended). For more compatibility relationships, please refer to the [Version Description Table](./release_note.md#version-compatibility-matrix).

Once installed, verify the environment is available. The path to `set_env.sh` depends on where CANN is installed: the examples below use the default root install path `/usr/local/Ascend/ascend-toolkit`; for non-root installations the default is `$HOME/Ascend/ascend-toolkit`. Replace the path if CANN is installed elsewhere.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -c "import torch, torch_npu; print(torch.npu.is_available())"
```

> Note: Triton Ascend container images already have the CANN environment configured through image ENV and ENTRYPOINT, so manual execution of `set_env.sh` is usually unnecessary; pip installations on a host, host source installations, and custom CANN paths must source `set_env.sh`. Triton Ascend needs `ASCEND_HOME_PATH` when building the launcher; run `echo "$ASCEND_HOME_PATH"` to verify, and source the matching CANN version's `set_env.sh` if it is empty.

The expected output is `True`. If you get an `ImportError` or `False`, check the CANN and torch_npu versions against the [recommended version compatibility table](./release_note.md#version-compatibility-matrix), then see the [Installation FAQ](./installation_guide.md#installation-faq).

<a id="quick-installation"></a>

## Quick Installation

```bash
pip install triton-ascend --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

> If no version is specified, the latest version is installed. For a specific version and compatibility requirements, see [Quick Installation](./installation_guide.md#quick-installation).
>
> This command installs Triton Ascend only; it does not install torch_npu. If torch_npu is not installed yet, complete the torch_npu installation steps in [Environment Preparation](#environment-preparation) first.

After installation, verify the version:

```bash
python3 -c "import triton.backends.ascend as ascend; print('triton-ascend version:', ascend.__version__)"
```

Expected output:

```output
triton-ascend version: <version>
```

If you see `ModuleNotFoundError: No module named 'triton._C.libtriton.ascend'`, the Triton Ascend directory was usually overwritten by community Triton; see Question 3 in the [Installation FAQ](./installation_guide.md#installation-faq). For source or container image installation, see [How to Choose an Installation Method](./installation_guide.md#choose-installation-method).

<a id="run-first-example"></a>

## Quick Start

### Run the Vector Addition Example

Vector addition example: [01-vector-add.py](https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/tutorials/01-vector-add.py)
By comparing the output of the Triton kernel with that of native PyTorch computation, it proves that the Huawei Ascend NPU device can correctly call the Triton kernel and ensure computational accuracy.

> ⚠️ The following commands must be run in a bash environment. If using POSIX sh, replace `source` with `.`.

```bash
# Set up the CANN environment. Replace the path if CANN is installed elsewhere.
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# Clone the triton-ascend repository and examples.
git clone https://github.com/triton-lang/triton-ascend.git
cd triton-ascend
# Run the tutorial example from the repository root.
python3 third_party/ascend/tutorials/01-vector-add.py
```

If you observe similar output, the environment is configured correctly.

```output
output_torch: tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
output_triton: tensor([0.8329, 1.0024, 1.3639,  ..., 1.0796, 1.0406, 1.5811], device='npu:0')
The maximum difference between torch and triton is 0.0
======Vector Add Test Passed!======
```

<a id="next-steps"></a>

## Next Steps: From Examples to Full Development

This page helps you finish installation and verify the first example. To continue through the full operator development workflow, follow the path below:

1. **Operator development**: Read the Vector / Cube / fusion tutorials for your operator type, then modify an example kernel to complete the develop–compile–verify loop.
2. **Autotune**: Use Autotune to compare configurations and choose tile sizes for the kernel.
3. **Debug and profiling**: Learn print-based debugging and performance collection.
4. **Migration and advanced topics**: Migrate from GPU Triton to Huawei Ascend NPU, or check environment variables and compiler options.

The migration and tuning paths are described in more detail below.

<a id="migrate-operator"></a>

### Migrate an Existing GPU Operator

1. Read [Architecture Differences](./migration_guide/architecture_difference.md) and [Migrating GPU Triton Operators](./migration_guide/migrate_from_gpu.md), then migrate an existing operator by following those steps.
2. Validate the result with the [accuracy comparison example](./examples/07_accuracy_comparison_example.md). The migrated kernel should run on the NPU with an error against the PyTorch/CPU reference within the operator tolerance, for example `torch.allclose` returns `True`.
3. If results differ, see [Accuracy Comparison and Error Analysis](./debug_guide/precision.md) and [Architecture Differences](./migration_guide/architecture_difference.md); for compilation failures, see [Compilation Error Debugging](./debug_guide/debugging.md#debug-compilation-error).

<a id="tune-performance"></a>

### Tune Performance

1. Add candidate tiling configurations with [Autotune](./autotune_guide.md); the output shows the selected configuration.
2. Collect performance data with [msprof](./debug_guide/profiling.md). The output directory should contain `trace.json` and `visualize_data.bin`, which can be opened in MindStudio Insight or `chrome://tracing`.
3. Adjust core partitioning, data movement, and tiling according to the [NPU High-Performance Programming Guide](./migration_guide/performance_guidelines.md) and the [Performance Tuning Guide](./programming_guide/performance.md).

If UB overflow causes a compilation failure, see the [UB Overflow Troubleshooting Guide](./debug_guide/ub_overflow.md). If Autotune finds no viable configuration, reduce the per-iteration data block size as described there.

### Development Guide

| Document | Description |
|----------|-------------|
| [Triton Ascend Operator Programming](./programming_guide/index.md) | General principles: multi-core split, on-chip memory, access patterns, and tiling |
| [Triton Ascend Operator Migration](./migration_guide/index.md) | Migrate GPU Triton operators to Huawei Ascend NPU |
| [Triton Ascend Operator Debugging and Profiling](./debug_guide/index.md) | Debugging, profiling, and accuracy troubleshooting |
| [Environment Variables and Compiler Options](./environment_variable_and_compiler_options_reference.md) | Runtime and compilation configuration reference |

### Tutorials & Examples

| Document | Description |
|----------|-------------|
| [Vector Operator Development](./programming_guide/vector_operator.md) | Element-wise, reduction, gather/scatter, and other Vector Core operators |
| [Cube Operator Development](./programming_guide/cube_operator.md) | Cube operators centered on `tl.dot` and matrix multiplication |
| [CV Fusion Operator Development](./programming_guide/cv_fusion_operator.md) | Kernels that combine Cube compute with Vector post-processing |
| [Triton Ascend Autotune](./autotune_guide.md) | Recommended Autotune usage and automatic tiling scope |
| [Example Operators](./examples/index.md) | End-to-end examples such as Softmax, LayerNorm, Attention, and Matmul |
