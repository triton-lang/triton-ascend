# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Regression tests for explicit program context on A5 device exports."""
import shutil

import pytest
import triton
import triton.language as tl
from triton.backends.ascend import device_export, device_object
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

pytestmark = pytest.mark.backend("none")

TARGET = GPUTarget("npu", "Ascend950DT_9582", 0)
EXPORT = {"emit": "obj", "program_context": "explicit"}
TOOLCHAIN = pytest.mark.skipif(any(shutil.which(t) is None for t in ("bishengir-compile", "bisheng")),
                               reason="requires the A5 language compiler and CANN")


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_COMPILE_ONLY", "1")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))


@triton.jit
def _y():
    return tl.program_id(1), tl.num_programs(1)


@triton.jit
def _write_context(out):
    py, gy = _y()
    tl.store(out, tl.num_programs(0))
    tl.store(out + 1, gy)
    tl.store(out + 2, tl.num_programs(2))
    tl.store(out + 3, tl.program_id(0))
    tl.store(out + 4, py)
    tl.store(out + 5, tl.program_id(2))


@triton.jit
def _copy(x, y, bias, BLOCK: tl.constexpr):
    py, gy = _y()
    p = tl.program_id(0) + tl.num_programs(0) * (py + gy * tl.program_id(2))
    idx = p * BLOCK + tl.arange(0, BLOCK)
    tl.store(y + idx, tl.load(x + idx) + tl.num_programs(2) + bias)


@triton.jit(noinline=True)
def _read_context():
    return tl.program_id(0)


@triton.jit
def _nested(x):
    v = tl.arange(0, 32)
    tl.store(x + v, v + _read_context())


@triton.jit
def _plain(base):
    x = base.to(tl.pointer_type(tl.int32))
    v = tl.arange(0, 32)
    tl.store(x + v, v)


@triton.jit
def _mix(x, y, dst):
    v = tl.arange(0, 64)
    i = v[:, None] * 64 + v[None, :]
    p = tl.program_id(0) * 4096 + i
    a = tl.load(x + p)
    b = tl.load(y + i)
    tl.store(dst + p, (tl.dot(a, b) + tl.num_programs(0)).to(tl.float16))


@pytest.mark.parametrize("config", [
    {"program_context": "explicit"},
    {"program_context": "invalid", "emit": "obj"},
    {**EXPORT, "block_batching_factor": 2},
    {**EXPORT, "superblock_factor": 2},
    {**EXPORT, "enable_auto_bind_sub_block": True},
    {**EXPORT, "enable_dynamic_cv_pipeline": True},
    {**EXPORT, "debug": True},
    {**EXPORT, "profile_scratch_size": 128},
    {**EXPORT, "disable_hivm_auto_inject_sync": True},
    {**EXPORT, "enable_cube_block_merge": True},
])
def test_invalid_program_export(config):
    with pytest.raises(ValueError, match="program"):
        AscendBackend(TARGET).parse_options(dict(config))


def test_reject_non_a5():
    with pytest.raises(ValueError, match="A5"):
        AscendBackend(GPUTarget("npu", "Ascend910B1", 0)).parse_options({"emit": "obj", "program_context": "explicit"})


def test_reject_pure_simt():
    src = ASTSource(_plain, {"base": "u64"})
    with pytest.raises(NotImplementedError, match="A5 Linalg"):
        triton.compile(src, target=TARGET, options={**EXPORT, "compile_mode": "simt_only"})


def test_reject_tla():
    from triton.language.extra.tla.jit import TLASTSource

    with pytest.raises(ValueError, match="Triton source"):
        triton.compile(TLASTSource(_plain, {"base": "u64"}), target=TARGET, options=dict(EXPORT))


def test_grid_operand_order(monkeypatch):
    # Check operand identity before native lowering. All six arguments are i32,
    # so checking just the exported signature would miss swapped axes.
    def inspect(backend, module, *args):
        assert module.verify()
        entry = module.get_function(module.get_entry_func_name())
        assert entry.get_num_args() == 7
        stores = []

        def visit(op):
            assert op.get_name() not in ("tt.get_program_id", "tt.get_num_programs")
            if op.get_name() == "tt.store":
                stores.append(op.get_operand(1).id())

        module.walk(visit)
        assert stores == [entry.args(i).id() for i in range(1, 7)]
        return b"\x7fELF\x02\x01" + bytes(10) + b"\x01\x00\x29\x10", "aiv"

    monkeypatch.setattr(device_export, "_toolchain_key", lambda module: ())
    monkeypatch.setattr(device_export, "_lower_object", inspect)
    src = ASTSource(_write_context, {"out": "*i32"})
    obj = triton.compile(src, target=TARGET, options=dict(EXPORT))
    assert obj.signature == ("u64", ) + ("i32", ) * 6


def test_surviving_helper_with_grid_read():
    with pytest.raises(ValueError, match="inlined grid-reading helpers"):
        triton.compile(ASTSource(_nested, {"x": "*i32"}), target=TARGET, options=dict(EXPORT))


@TOOLCHAIN
def test_all_axes_and_abi(tmp_path):
    src = ASTSource(_copy, {"x": "*i32", "y": "*i32", "bias": "i32", "BLOCK": "constexpr"}, constexprs={"BLOCK": 32},
                    attrs={(0, ): [["tt.divisibility", 16]]})
    opts = dict(EXPORT, export_symbol="test_all_axes", output_file=str(tmp_path / "all.o"))
    obj = triton.compile(src, target=TARGET, options=opts)
    assert obj.signature == ("u64", "u64", "i32") + ("i32", ) * 6
    assert [(v.core, v.symbol) for v in obj.variants] == [("aiv", "_mlir_ciface_test_all_axes")]
    assert obj.object_file.read_bytes()[16:18] == b"\x01\x00"
    assert src.signature["x"] == "*i32"
    image = tmp_path / "linked.o"
    device_object.device_link([obj.object_file], image)
    assert image.read_bytes()[16:18] == b"\x02\x00"
    with pytest.raises(ValueError, match="scalar signatures"):
        triton.compile(src, target=TARGET, options={**opts, "program_context": None})


@TOOLCHAIN
def test_context_cache_isolation():
    src = ASTSource(_plain, {"base": "u64"})
    a = triton.compile(src, target=TARGET, options={**EXPORT, "program_context": None})
    b = triton.compile(src, target=TARGET, options=dict(EXPORT))
    c = triton.compile(src, target=TARGET, options=dict(EXPORT))
    assert a.signature == ("u64", )
    assert b.signature == c.signature == ("u64", ) + ("i32", ) * 6
    assert a.object_file != b.object_file == c.object_file


@TOOLCHAIN
def test_paired_requires_sync():
    src = ASTSource(_mix, {"x": "*fp16", "y": "*fp16", "dst": "*fp16"})
    with pytest.raises(ValueError, match="Cube/Vector synchronization"):
        triton.compile(src, target=TARGET, options={**EXPORT, "disable_auto_inject_block_sync": True})
    obj = triton.compile(src, target=TARGET, options=dict(EXPORT))
    assert tuple(v.core for v in obj.variants) == ("aic", "aiv")
