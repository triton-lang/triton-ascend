import torch
import pytest
import triton
import triton.language as tl


@triton.jit
def _return_kernel(x_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    return x + 1  # value return from a kernel must be rejected


def test_kernel_return_is_rejected(device):
    x = torch.randn(64, device=device)
    with pytest.raises(triton.CompilationError, match="returning values from a kernel"):
        _return_kernel[(1, )](x, BLOCK=64)


def test_kernel_bare_return_is_allowed(device):
    # A bare `return` (no value) must still be accepted.
    @triton.jit
    def k(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        if pid > 0:  # only exercises the no-value early-return path structurally
            return
        tl.store(o_ptr + offs, tl.load(x_ptr + offs, mask=m), mask=m)

    n = 64
    x = torch.randn(n, device=device)
    o = torch.empty(n, device=device)
    k[(1, )](x, o, n, BLOCK=n)
