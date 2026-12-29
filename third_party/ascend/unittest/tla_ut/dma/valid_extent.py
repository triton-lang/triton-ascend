"""DMA prefixes, padded loads and atomic writeback."""
import re
import sys
from pathlib import Path

# Do not let this category's copy.py shadow Python's standard library.
_CASE_DIR = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _CASE_DIR]
sys.path.insert(0, str(_CASE_DIR.parent))
import pytest
import torch
from triton.compiler.errors import CompilationError
import triton.language as tl
from triton.language.extra import tla
from utils.tla_test_utils import Options, check_kernel_binary, compile_offline, lower_offline, matrix


@tla.jit
def copy_prefix(X, Y, length, AXIS: tl.constexpr):
    with tla.scope.vector():
        tile = tla.alloc((32, 64), tl.float16)
        tla.load_gm_to_ub(tla.view(X, (32, 64)), tile, tla.LoadGM2UBParams(valid_extent=(AXIS, length)))
        tla.sync.barrier(tla.sync.PIPE.ALL)
        tla.store_ub_to_gm(tile, tla.view(Y, (32, 64)), tla.StoreUB2GMParams(valid_extent=(AXIS, length)))


@pytest.mark.parametrize("axis,shape", ((0, r"\?x64xf16"), (1, r"32x\?xf16")))
def test_dynamic_prefix(axis, shape):
    module, ctx = compile_offline(copy_prefix, dict(X="*fp16", Y="*fp16", length="i32"), dict(AXIS=axis))
    text = str(lower_offline(module, ctx))
    for op in ("load", "store"):
        assert re.search(rf"hivm\.hir\.{op} ins\([^\n]*{shape}[^\n]*outs\([^\n]*{shape}", text)
    subview_lengths = re.findall(r"memref\.subview [^\n]*?\] \[([^\]]+)\]", text)
    assert subview_lengths
    lengths = {sizes.split(", ")[axis] for sizes in subview_lengths}
    casts = dict(re.findall(r"(%\w+) = arith\.index_cast (%\w+) : i32 to index", text))
    assert lengths <= casts.keys()
    assert len({casts[length] for length in lengths}) == 1


def test_invalid_axis():
    with pytest.raises(CompilationError, match="matching view ranks and a valid axis"):
        compile_offline(copy_prefix, dict(X="*fp16", Y="*fp16", length="i32"), dict(AXIS=2))


@tla.jit
def dynamic_capacity(X, rows, LENGTH: tl.constexpr):
    tile = tla.alloc((32, 64), tl.float16)
    tla.load_gm_to_ub(tla.view(X, (rows, 64)), tile, tla.LoadGM2UBParams(valid_extent=(0, LENGTH)))


def test_dynamic_capacity():
    sig = dict(X="*fp16", rows="i32")
    mod, _ = compile_offline(dynamic_capacity, sig, dict(LENGTH=16))
    assert "memref.subview" in str(mod)
    with pytest.raises(CompilationError, match="outside the view capacities"):
        compile_offline(dynamic_capacity, sig, dict(LENGTH=33))
    with pytest.raises(CompilationError, match="DMA index operands must be integers"):
        compile_offline(dynamic_capacity, sig, dict(LENGTH=True))


@tla.jit
def padded_atomic(X, Y, LEFT: tl.constexpr, RIGHT: tl.constexpr):
    with tla.scope.vector():
        tile = tla.alloc((2, 64), tl.float16)
        params: tl.constexpr = tla.LoadGM2UBParams(pad_mode=tla.PadMode.PadValue, pad_value=-3.0, left_padding_num=LEFT,
                                                   right_padding_num=RIGHT)
        # Legacy padding starts LEFT elements before the destination view.
        # With explicit right padding on A6, both pads are inside the view.
        if RIGHT is None and LEFT > 0:
            dst = tla.subview(tile, (0, LEFT), (2, 56))
        else:
            dst = tile
        tla.load_gm_to_ub(tla.view(X, (2, 56)), dst, params)
        tla.sync.barrier(tla.sync.PIPE.ALL)
        tla.set_atomic(tla.AtomicKind.ADD, tl.float16)
        tla.store_ub_to_gm(tile, tla.view(Y, (2, 64)))
        tla.sync.barrier(tla.sync.PIPE.ALL)
        tla.set_atomic(tla.AtomicKind.NONE, tl.float16)


@pytest.mark.parametrize("left", [0, 4])
def test_padding_and_atomic(left):
    mod, ctx = compile_offline(padded_atomic, dict(X="*fp16", Y="*fp16"), dict(LEFT=left, RIGHT=None))
    text = str(lower_offline(mod, ctx))
    assert "PadValue" in text
    store = text.index("hivm.hir.store ")
    assert text.index("hivm.hir.set_atomic kind = <add>") < store < text.index("hivm.hir.set_atomic kind = <none>")
    assert "atomic = <add>" not in text


def test_explicit_right_padding_a6():
    options = Options()
    options.arch = "Ascend960"
    mod, _ = compile_offline(padded_atomic, dict(X="*fp16", Y="*fp16"), dict(LEFT=0, RIGHT=8), options=options)
    assert "right_padding_num = %" in str(mod)


@pytest.mark.parametrize("left,right,message", [(-1, None, "nonnegative"), (0, -1, "nonnegative"),
                                                (0, 8, "right_padding_num requires Ascend960")])
def test_invalid_padding(left, right, message):
    with pytest.raises(CompilationError, match=message):
        compile_offline(padded_atomic, dict(X="*fp16", Y="*fp16"), dict(LEFT=left, RIGHT=right))


CONFIGS = [
    dict(name="prefix_empty", axis=0, length=0),
    dict(name="prefix_rows", axis=0, length=13),
    dict(name="prefix_columns", axis=1, length=48),
    dict(name="prefix_columns_unaligned", axis=1, length=37),
    dict(name="padded_add", left=4, right=None),
    dict(name="explicit_right_add_a6", left=0, right=8),
]


def launch(case, compile_only=False):
    if "axis" in case:
        axis, length = case["axis"], case["length"]
        src = torch.arange(32 * 64).reshape(32, 64).half()
        y = torch.full_like(src, -1, device="npu")
        # Bytes outside the prefix must retain the sentinel, including row gaps.
        expected = torch.full_like(src, -1)
        expected.narrow(axis, 0, length).copy_(src.narrow(axis, 0, length))
        kernel, args, kwargs = copy_prefix, (src.npu(), y, length), dict(AXIS=axis)
    else:
        from triton.runtime import driver

        left, right = case["left"], case["right"]
        if right is not None and not driver.active.get_current_target().arch.startswith(("Ascend910_96", "Ascend960")):
            pytest.skip("Explicit right padding requires Ascend960")
        src = torch.arange(2 * 56).reshape(2, 56).half()
        y = torch.full((2, 64), 2, dtype=torch.float16, device="npu")
        expected = torch.full((2, 64), -3, dtype=torch.float16)
        expected[:, left:left + 56] = src
        expected += 2
        kernel, args, kwargs = padded_atomic, (src.npu(), y), dict(LEFT=left, RIGHT=right)
    if compile_only:
        return kernel.warmup(*args, grid=(1, ), **kwargs)
    kernel[(1, )](*args, **kwargs)
    torch.npu.synchronize()
    return y.cpu(), expected


@matrix(CONFIGS)
def test_compile(case):
    check_kernel_binary(launch(case, compile_only=True))


@matrix(CONFIGS)
def test_run(case):
    actual, expected = launch(case)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
