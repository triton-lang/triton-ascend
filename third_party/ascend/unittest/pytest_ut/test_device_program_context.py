# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""A5 device export, program context and vector call tests."""
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
from triton.backends.ascend import compiler, device_export, device_object, launcher
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

pytestmark = pytest.mark.backend("none")

TARGET = GPUTarget("npu", "Ascend950DT_9582", 0)
# Compile against an explicit A5 configuration without a runtime device query.
OFFLINE = {"block_compile_context": (TARGET.arch, 64, (False, 32, 64), 1152)}
EXPORT = {"emit": "obj", "program_context": "explicit"}
SIMT = {"emit": "obj", "compile_mode": "simt_only"}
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
    {**SIMT, "block_batching_factor": 2},
    {**SIMT, "superblock_factor": 2},
    {**SIMT, "debug": True},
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
@pytest.mark.parametrize("mode", ["simd", "simt_only"])
def test_all_axes_and_abi(tmp_path, mode):
    src = ASTSource(_copy, {"x": "*i32", "y": "*i32", "bias": "i32", "BLOCK": "constexpr"}, constexprs={"BLOCK": 32},
                    attrs={(0, ): [["tt.divisibility", 16]]})
    opts = dict(EXPORT, compile_mode=mode, export_symbol="test_all_axes", output_file=str(tmp_path / "all.o"))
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
@pytest.mark.parametrize("mode", ["simd", "simt_only"])
def test_context_cache_isolation(mode):
    src = ASTSource(_plain, {"base": "u64"})
    opts = dict(EXPORT, compile_mode=mode)
    a = triton.compile(src, target=TARGET, options={**opts, "program_context": None})
    b = triton.compile(src, target=TARGET, options=dict(opts))
    c = triton.compile(src, target=TARGET, options=dict(opts))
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


@triton.jit
def _sin_add(x, y, bias, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(y + idx, tl.sin(tl.load(x + idx)) + bias)


@triton.jit
def _gather_add(x, y, bias, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    indices = tl.load(y + idx)
    tl.store(y + idx, tl.load(x + indices) + bias)


@triton.jit
def _call_simt(x, y, bias):
    al.custom("call_simt_copy", x.to(tl.uint64), y.to(tl.uint64), bias, tl.num_programs(0), tl.num_programs(1),
              tl.num_programs(2), tl.program_id(0), tl.program_id(1), tl.program_id(2))
    tl.debug_barrier()


@TOOLCHAIN
def test_simt_export_and_launch(monkeypatch):
    # Check TA's inputs to NPUIR for both ways of compiling the same kernel.
    inputs = []
    run = subprocess.run

    def capture(cmd, *args, **kwargs):
        if "--pure-simt" in cmd:
            inputs.append((cmd, Path(cmd[1]).read_text()))
        return run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", capture)
    src = ASTSource(_plain, {"base": "u64"})
    triton.compile(src, target=TARGET, options={**OFFLINE, **SIMT})
    launched = triton.compile(src, target=TARGET, options={**OFFLINE, "compile_mode": "simt_only"})
    (export_cmd, exported), (launch_cmd, kernel) = inputs
    assert "export_device" in exported and "export_device" not in kernel
    assert "--enable-bin-relocation=false" in export_cmd and "--enable-bin-relocation=false" not in launch_cmd
    assert "--enable-auto-blockify-loop" in export_cmd and "--enable-auto-blockify-loop" in launch_cmd
    assert launched.asm["npubin"][16:18] == b"\x02\x00"


@TOOLCHAIN
@pytest.mark.parametrize("kernel,dtype,mode,vf_mode", [
    (_copy, "*i32", "simt_only", "SIMT"),
    (_sin_add, "*fp32", "simd_simt_template", "MIX"),
    (_gather_add, "*i32", "simd_simt_template", "MIX"),
])
def test_simt_call_from_vector(tmp_path, monkeypatch, kernel, dtype, mode, vf_mode):
    monkeypatch.setattr("triton.language.extra.cann.extension.custom_op._custom_op_registry", {})
    signature = {"x": dtype, "y": dtype, "bias": "i32"}
    src = ASTSource(kernel, signature, {"BLOCK": 256})
    opts = dict(EXPORT, compile_mode=mode, export_symbol="simt_copy", num_warps=2)
    library = triton.compile(src, target=TARGET, options=opts)
    other = triton.compile(src, target=TARGET, options={**opts, "num_warps": 4})
    assert other.object_file != library.object_file
    symbols = subprocess.check_output(["llvm-nm", "--defined-only", library.object_file], text=True)
    assert " T _mlir_ciface_simt_copy\n" in symbols
    # Import a standalone copy from a warm cache, as the dispatcher does.
    library = triton.compile(src, target=TARGET, options={**opts, "output_file": str(tmp_path / "helper.o")})

    @al.register_custom_op
    class SimtCopy:
        name = "call_simt_copy"
        core = al.CORE.VECTOR
        pipe = al.PIPE.PIPE_ALL
        mode = al.MODE[vf_mode]
        symbol = library.symbol
        object_file = library.object_file
        auto_bind_sub_block = False

    src = ASTSource(_call_simt, signature)
    caller = triton.compile(src, target=TARGET, options={**OFFLINE, "num_stages": 1})
    # TA sends the declared mode to NPUIR and enables SIMT resources on the caller.
    assert f"hivm.vf_mode = #hivm.vf_mode<{vf_mode}>" in caller.asm["ttadapter"]
    assert 'device_object = "' in caller.asm["ttadapter"]
    assert caller.metadata.parallel_mode == "mix_simd_simt"
    spec = launcher.make_launch_spec(caller.metadata, SimpleNamespace(get_aivector_core_num=lambda: 64))
    assert spec.flags & launcher.DYNAMIC_SHARED
    assert not spec.flags & launcher.PURE_SIMT
    assert spec.shared_mem_dynamic_size == 221184
    image = tmp_path / "caller.npubin"
    image.write_bytes(caller.asm["npubin"])
    assert not subprocess.check_output(["llvm-nm", "--undefined-only", image]).strip()
    assert "_mlir_ciface_simt_copy" in subprocess.check_output(["llvm-nm", "--defined-only", image], text=True)


def test_simt_cache_includes_runtime_limits(monkeypatch):
    src = ASTSource(_plain, {"base": "u64"})
    builds = []

    def lower(backend, module, language, options, *args):
        builds.append(options.block_compile_context)
        return b"\x7fELF\x02\x01" + bytes(10) + b"\x01\x00\x29\x10", "aiv"

    monkeypatch.setattr(device_export, "_toolchain_key", lambda module: ())
    monkeypatch.setattr(device_export, "_lower_object", lower)
    monkeypatch.setenv("TRITON_COMPILE_ONLY", "0")
    monkeypatch.setattr(compiler, "_compile_device_limit", lambda options: (False, 32, 64))
    for size in (1152, 1152, 2048):
        monkeypatch.setattr(compiler, "get_simt_stack_limit", lambda: size)
        triton.compile(src, target=TARGET, options={"emit": "obj", "compile_mode": "simt_only"})
    assert builds == [(TARGET.arch, None, (False, 32, 64), size) for size in (1152, 2048)]
