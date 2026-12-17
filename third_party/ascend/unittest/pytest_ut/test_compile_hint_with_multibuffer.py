import pytest
import torch
import torch_npu
import triton
import triton.language as tl
import triton.language.extra.cann.extension as extension


@triton.jit
def kernel_with_invalid_multibuffer(in_ptr, out_ptr, XBLOCK: tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    tmp0 = tl.load(in_ptr + xindex)
    extension.compile_hint(tmp0, "hivm.multi_buffer", 4)
    tl.store(out_ptr + xindex, tmp0)


def test_compile_hint_multibuffer_invalid_value():
    x = torch.randn(128, dtype=torch.float32).npu()
    y = torch.empty_like(x)

    with pytest.raises(triton.compiler.errors.CompilationError) as exc_info:
        kernel_with_invalid_multibuffer[(1, )](x, y, XBLOCK=128)
    assert "only support bufferize equals 2" in str(exc_info.value)
