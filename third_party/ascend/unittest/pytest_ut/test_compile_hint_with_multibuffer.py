import pytest
import triton
import triton.language as tl
import triton.language.extra.cann.extension as extension


@triton.jit
def kernel_with_invalid_multibuffer(XBLOCK: tl.constexpr):
    buf = tl.alloc(tl.float32, [XBLOCK, XBLOCK], extension.ascend_address_space.UB)
    extension.compile_hint(buf, "hivm.multi_buffer", 4)


def test_compile_hint_multibuffer_invalid_value():
    ast = triton.compiler.ASTSource(
        fn=kernel_with_invalid_multibuffer,
        signature={"XBLOCK": "constexpr"},
        constants={"XBLOCK": 128},
    )

    with pytest.raises(triton.compiler.errors.CompilationError) as exc_info:
        triton.compile(ast)
    assert "only support bufferize equals 2" in str(exc_info.value)
