# Triton Ascend FAQ

## 1. Installation and Environment Configuration

**Q: How can I correctly install Triton Ascend? Is it possible to install it directly using pip?**

A: Triton Ascend 3.2 can be installed directly with pip; version 3.6 and later require specifying the installation URL:

```bash
pip install triton-ascend --extra-index-url=https://mirrors.huaweicloud.com/ascend/repos/pypi
```

**Q: Can community Triton and Triton Ascend coexist?**

A: For Triton Ascend 3.2.0 and earlier versions, you need to uninstall the community Triton first before installing Triton Ascend.
For Triton Ascend 3.2.1 and later versions, Triton Ascend declares Triton as an installation dependency to mitigate the installation overwriting issue. When installing Triton Ascend, the community Triton is installed first, and the Triton Ascend overwrites the directory with the same name.
This prevents the installation of Triton from overwriting Triton Ascend when other software packages that depend on Triton are installed.
For Triton Ascend 3.2, the reason why x86 and Arm use different versions of the community Triton installation package is that the community provides the Arm installation package only from version 3.5 onwards.
Specifically, x86 depends on triton==3.2.0, and Arm depends on triton==3.5.0.
Version 3.6 and later depend on the same community Triton version.

- Note: If you install a third-party software or Triton itself that depends on Triton after installing Triton Ascend, the installed Triton Ascend directory will be overwritten.
In this case, you also need to uninstall the community Triton and Triton Ascend first before installing Triton Ascend.

```bash
pip uninstall triton
pip uninstall triton-ascend
pip install triton-ascend
```

<a id="faq-identify-chip"></a>
<a id="identify-chip-model"></a>

**Q: How can I confirm the chip model to avoid selecting the wrong image?**

A: The chip segment in an image tag (`910b`/`a3`/`950`) must match the actual chip; selecting the wrong image prevents the image from working properly on the machine.

`npu-smi info` output can be imprecise (on A3 environments it may show only `Ascend910`). First run `npu-smi info -m` to get the NPU ID and Chip ID. Atlas A2/A3 use the `-c` parameter to specify the Chip ID; Ascend 950PR&950DT has no `-c` parameter:

```bash
npu-smi info -m
# Atlas A2/A3: use the NPU ID and Chip ID; -i 0 -c 0 is used as an example
npu-smi info -t board -i 0 -c 0
# Ascend 950PR&950DT: no -c parameter; specify the NPU ID only
npu-smi info -t board -i 0
cat /etc/os-release
```

- Output contains a `Chip Type` field and no `NPU Name` field → Atlas A2 (Ascend910B). The SoC name is `Chip Type` + `Chip Name` (for example, `Ascend` + `910B4` = `Ascend910B4`); use the `910b` image tag.
- Output contains an `NPU Name` field and no `Chip Type` field → Atlas A3 (Ascend910_93). The SoC name is `Chip Name` + `_` + `NPU Name` (for example, `Ascend910` + `_` + `9382` = `Ascend910_9382`); use the `a3` image tag.
- Output or device name contains `950` / `910_95` → Ascend 950PR&950DT; use the `950` image tag.

For example, an Atlas A2 board reports a `Chip Type` field with `Chip Name` set to `910B4`, which corresponds to the SoC name `Ascend910B4`:

```text
    NPU ID                         : 0
    Chip ID                        : 0
    Chip Type                      : Ascend
    Chip Name                      : 910B4
    Chip Version                   : V1
```

If torch_npu is installed, cross-check with the device name (the full SoC name is printed):

```bash
python3 -c "import torch, torch_npu; print(torch.npu.get_device_name(0))"
```

| Chip Family | Typical Identifier | Image Tag |
| --- | --- | --- |
| Atlas A2 | `Ascend910B1`/`910B2`/`910B3`/`910B4`, etc. | `910b` |
| Atlas A3 | `Ascend910_9362`/`9363`/`9372`/`9381`/`9382`/`9391`/`9392`, etc. | `a3` |
| Ascend 950PR&950DT | `Ascend950PR_*` / `Ascend910_95*` | `950` |

> In the image tags, `910b`, `a3`, and `950` denote the chip, while `debian12`, `ubuntu24.04`, and `openeuler24.03` denote the OS; do not mix them. If the chip cannot be confirmed, determine it with the method above before pulling an image.

**Q: Can Triton Ascend be used on non-Ascend hardware (such as CUDA AMD)?**

A: No. Triton Ascend can be used only in the Ascend NPU hardware environment.

<a id="faq-devlib-order"></a>

**Q: `import torch_npu` fails with `libruntime_common.so: undefined symbol ... ATCReportErrMessage`. How can I fix it?**

A: This usually means `devlib` precedes the full `lib64` directory in `LD_LIBRARY_PATH`, so fallback libraries such as a `liberror_manager.so` without the required symbols are loaded. `devlib` is only used when no driver is detected and should come after `lib64`; check the order after sourcing `set_env.sh`.

```bash
# Check the library directory order
echo "$LD_LIBRARY_PATH" | tr ':' '\n' | nl | grep -E 'devlib|lib64'
# Prepend the full library directory (replace the path with your actual installation location)
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH"
```

Verify:

```bash
python3 -c "import torch_npu; print('ok')"
```

## 2. Accuracy and Numerical Consistency Issues

**Q: How can I troubleshoot the inconsistency between the NPU running result and the PyTorch/CPU/GPU reference result?**

A: For details, see [07_accuracy_comparison_example.md](../en/examples/07_accuracy_comparison_example.md).
For details about the debugging method, see [Debugging in Interpreter Mode](./debug_guide/debugging.md#debug-interpreter-mode).

## 3. Error Code and Exception Handling

**Q: Why is the error message "MLIRCompilationError" displayed during kernel compilation? How can I locate the failed pass?**

A: For details, see [Compilation Error Debugging](./debug_guide/debugging.md#debug-compilation-error).

**Q: How do I troubleshoot `[Errno 39] Directory not empty` during compilation?**

A: If the `ConvertLinalgIRToBinary` traceback points to cleanup on exit from `tempfile.TemporaryDirectory`, check the file system of the reported path. On NFS, files that are still open can delay directory removal. Python's `tempfile` selects the compiler's temporary directory independently of `TRITON_CACHE_DIR`.

If `/tmp` is on a local file system with enough free space, set a private temporary directory before starting Python. Replace `your_script.py` with the original entry point. The printed path should match `$scratch`.

```bash
(
    scratch=$(mktemp -d /tmp/triton-ascend.XXXXXXXX) || exit 1
    trap 'rmdir "$scratch"' EXIT
    export TMPDIR="$scratch" TEMP="$scratch" TMP="$scratch"
    python3 -c 'import tempfile; print(tempfile.gettempdir())'
    python3 your_script.py
)
```

<a id="faq-aclnn-kernel-not-found"></a>

**Q: How to troubleshoot the error "aclnnAdd_5_AddAiCore cannot be found" (or a similar aclnnXxx_*_*AiCore cannot be found) when running operators?**

A: This error indicates that CANN cannot find the operator kernel configuration for the current chip. The most common cause is that the image or CANN does not match the actual chip (for example, using a `910b` image on an A3 machine). First confirm the chip according to [Confirm the Chip Model and Image Tag](#faq-identify-chip) and switch to the matching image tag. For host installations, reinstall the CANN kernel package matching the chip and verify that `opp/built-in/data/op/<SoC>/` contains the corresponding kernel configuration. If the chip is correct, check for leftover custom operator paths such as `ASCEND_CUSTOM_OPP_PATH` and retry in a clean shell.

## 4. Debugging and Logging

**Q: How can I enable detailed log output? Where is the output of TRITON_DEBUG=1?**

A: You can use **TRITON_DEBUG=1** to obtain detailed dump files for debugging. For details, see [Dump Files](./debug_guide/debugging.md#debug-dump-files).

**Q: Can I print the intermediate tensor value in the kernel? Is tl.device_print available?**

A: You can use tl.device_print to print the tensor in the kernel. For details, see [Debugging by Printing](./debug_guide/debugging.md#debug-printing).

## 5. Development and Contributions

**Q: How can I build and test Triton Ascend locally?**

A: For details about the local build and test methods, see [Installing Triton Ascend Using the Source Code](./installation_guide.md#install-from-source).

**Q: What CI checks are required for submitting a PR?**

A: The CI checks for a PR include: coding security and specifications check, open-source code check, malicious code check, compilation and building, and developer testing.

## 6. Performance Optimization

**Q: Is there any performance analysis tool (profiler) available?**

A: There is an integrated performance analysis tool (profiler). For details, see [Operator Performance Optimization Methods](./debug_guide/profiling.md).

## 7. Common UB Overflow Issues

**Q: How to resolve "UB Overflow" errors during compilation?**

A: UB overflow occurs when a kernel’s live tiles and temporary buffers exceed the available Unified Buffer (UB) space. Reduce the tile size or use autotuning to compare candidate configurations that compile and fit. See the [UB Overflow Troubleshooting Guide](./debug_guide/ub_overflow.md) and the [Autotune Guide](./autotune_guide.md).

When migrating operators from Ascend 950PR&950DT products to Atlas A2 products/Atlas A3 products, UB size differences may cause UB Overflow. If manual troubleshooting doesn't resolve the issue, Autotune can also be used to automatically select the optimal configuration.

## 8. Triton Usage Constraints

**Q: What are the usage constraints for pointer parameters in Triton kernels?**

A: The Triton Ascend compiler assumes at compile time that all externally input pointer parameters essentially point to different memory regions and cannot identify pointer alias scenarios. When multiple pointer parameters actually point to the same memory at runtime but this fact cannot be known at compile time, it may result in optimization failures or abnormal runtime results. For example:

```python
@triton.jit
def func(ptr0, ptr1):
    # load from ptr0 and do something
    # store to ptr0
    # load from ptr1 and do something
    # store to ptr1

in_out_tensor = torch.randn(shape)
func[grid](in_out_tensor, in_out_tensor)
```

In the above code, `ptr0` and `ptr1` actually point to the same memory (i.e., the same `in_out_tensor`), but the compiler cannot identify this pointer alias relationship. Therefore, passing the same tensor as multiple pointer parameters is not supported, and the corresponding kernel will not be able to enable related optimizations.
