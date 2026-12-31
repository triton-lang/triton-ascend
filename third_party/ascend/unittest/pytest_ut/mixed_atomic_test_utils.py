import pytest
import triton
from triton.backends.ascend.utils import AscendArchGen, arch_generation


def xfail_nested_atomic_error(error, *, floating_point):
    stage = getattr(error, "stage_name", "")
    message = str(error)
    # Some compiler installations omit stage_name while retaining the stage
    # marker in the formatted diagnostic. Keep the same binary-stage scope in
    # either representation.
    if stage != "ConvertLinalgIRToBinary" and "[ConvertLinalgIRToBinary]" not in message:
        return

    arch = str(triton.runtime.driver.active.get_current_target().arch)
    # TODO: Remove these checks once NPU IR fixes the two failures seen in 1223.
    # On A2/A3, TileCubeVectorLoop exposes a pointer_cast to NormalizeToTensorOp.
    # NPU IR has emitted both "unexpected value" and "unexpected defOp" for
    # this same pointer_cast check across its toolchain releases.
    if (floating_point and arch.startswith(("Ascend910B", "Ascend910_93", "Ascend910D"))
            and "when check memref written before to_tensor" in message and "hivm.hir.pointer_cast" in message):
        pytest.xfail("NPU IR cannot normalize the nested MIX float atomic's pointer_cast")

    if (not floating_point and arch.startswith(("Ascend910B", "Ascend910_93", "Ascend910D"))
            and "memref.alloc" in message and "bufferization.to_tensor" in message):
        pytest.xfail("NPU IR cannot legalize the nested MIX integer atomic buffers")

    # On 950, the MIX 1:1 transfer retains a UB destination and requests a UB-to-UB load.
    if (arch_generation(arch) == AscendArchGen.GEN5
            and "undefined symbol: _mlir_ciface_load_ubuf_to_ubuf_1d_float" in message):
        pytest.xfail("NPU IR emits an unavailable UB-to-UB load for nested MIX atomics")
