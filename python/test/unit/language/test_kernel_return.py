import pytest

import triton
import triton.language as tl
from triton._filecheck import run_parser
from triton.compiler.errors import CompilationError


@triton.jit
def _kernel_returning_value(BLOCK: tl.constexpr):
    x = tl.full((BLOCK, ), 1.0, tl.float32)
    return x + 1


@triton.jit
def _kernel_with_bare_return():
    return


@triton.jit
def _void_helper():
    tl.device_print("void helper")


@triton.jit
def _kernel_returning_void_helper_call():
    return _void_helper()


@triton.jit
def _value_returning_helper(x):
    return x * 2 + 1


@triton.jit
def _kernel_calling_value_returning_helper():
    x = tl.full((16, ), 1.0, tl.float32)
    tl.device_print("helper result", _value_returning_helper(x))


def test_kernel_value_return_is_rejected():
    with pytest.raises(CompilationError, match="returning values from a kernel"):
        run_parser(_kernel_returning_value, kwargs={"BLOCK": 64})


def test_kernel_bare_return_is_allowed():
    run_parser(_kernel_with_bare_return)


def test_kernel_can_return_void_helper_call():
    module = run_parser(_kernel_returning_void_helper_call)
    assert "tt.call @" in module.str_nodebug()


def test_value_returning_helper_is_allowed():
    run_parser(_kernel_calling_value_returning_helper)
