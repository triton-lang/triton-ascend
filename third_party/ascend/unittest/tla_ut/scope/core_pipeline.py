"""Core-scoped, manually synchronized CreatePreload schedules."""
import re
from functools import partial

import pytest
import triton.language as tl
import triton.language.extra.tla as tla
from triton.compiler.errors import CompilationError
from triton.language.extra.tla._options import _CORE_PIPELINE, _PIPELINE_MODE
from triton.language.extra.tla.compiler import ast_to_ttir
from utils.tla_test_utils import Options, compile_offline, lower_offline, make_context


# Keep N dynamic even for one row. Folding the loop before CreatePreload loses its schedule.
@partial(tla.jit, do_not_specialize=["N"])
def staged_copy(X, Y, N, DEPTH: tl.constexpr = 2):
    with tla.scope.vector():
        buf = tla.alloc((1, 64), tl.float32, buffering=DEPTH)
        offset = 0
        for i in tla.pipeline(N):
            with tla.scope.vector().task("store", stage=2):
                slot = i % DEPTH
                tla.sync.mutex_lock(slot, tla.sync.PIPE.MTE3)
                row = tla.subview(buf, (slot, 0), (1, 64))
                tla.store_ub_to_gm(row, tla.view(Y + offset, (1, 64)))
                tla.sync.mutex_unlock(slot, tla.sync.PIPE.MTE3)
                offset += 64
            with tla.scope.vector().task("load", stage=0):
                slot = i % DEPTH
                tla.sync.mutex_lock(slot, tla.sync.PIPE.MTE2)
                row = tla.subview(buf, (slot, 0), (1, 64))
                tla.load_gm_to_ub(tla.view(X + i * 64, (1, 64)), row)
                tla.sync.mutex_unlock(slot, tla.sync.PIPE.MTE2)
        tla.sync.barrier(tla.sync.PIPE.ALL)


@tla.jit
def bad_writer(N):
    with tla.scope.vector():
        x = 0
        for i in tla.pipeline(N):
            with tla.scope.vector().task("a", stage=1):
                x += 1
            with tla.scope.vector().task("b", stage=0):
                x += 2


@tla.jit
def wrong_core(N):
    with tla.scope.cube():
        for i in tla.pipeline(N):
            with tla.scope.vector().task("wrong", stage=0):
                tla.sync.barrier(tla.sync.PIPE.ALL)


SIG = {"X": "*fp32", "Y": "*fp32", "N": "i32"}


def test_core_ir():
    module, ctx = compile_offline(staged_copy, SIG, {"DEPTH": 2})
    assert module.get_int_attr(_PIPELINE_MODE) == _CORE_PIPELINE
    text = str(lower_offline(module, ctx))
    assert "memref<2x64xf32" in text and "hivm.multi_buffer" not in text
    assert "iter_args(" in text and "scope.return %" in text
    assert re.findall(r"hivm.preload_num = (\d+)", text) == ["0", "2"]
    assert text.count("hivm.hir.get_buf") == text.count("hivm.hir.rls_buf") == 2


@pytest.mark.parametrize("kernel,reason", [(bad_writer, "single-writer"), (wrong_core, "enclosing core")])
def test_rejects_invalid_task(kernel, reason):
    with pytest.raises(CompilationError, match=reason):
        compile_offline(kernel, {"N": "i32"}, {})


def test_requires_preload():
    opts = Options()
    opts.npuir_extra_options = ("--enable-tla-cv-pipelining=false", )
    with pytest.raises(CompilationError, match="require native preload"):
        ast_to_ttir(staged_copy, SIG, {"DEPTH": 2}, make_context(), opts)


def test_run():
    import torch
    host = torch.arange(7 * 64, dtype=torch.float32)
    src = host.npu()
    for n in (0, 1, 2, 7):
        dst = torch.full_like(src, -1)
        staged_copy[(1, )](src, dst, n)
        expected = torch.full_like(host, -1)
        expected[:n * 64] = host[:n * 64]
        torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)


@tla.jit
def no_state(N):
    with tla.scope.vector():
        for i in tla.pipeline(N):
            with tla.scope.vector().task("barrier", stage=0):
                tla.sync.barrier(tla.sync.PIPE.ALL)


def test_no_state():
    from triton._C.libtriton.ascend import ir as ascend_ir
    from triton.language.extra.tla._options import infer_sync_options

    module, ctx = compile_offline(no_state, {"N": "i32"}, {})
    features = ascend_ir.get_tla_kernel_features(module)
    flags = infer_sync_options(features, None, (), core_pipeline=True)
    assert flags == ("--disable-hivm-auto-inject-sync=true", "--disable-auto-inject-block-sync=true")
    for option in flags:
        with pytest.raises(ValueError):
            infer_sync_options(features, None, (option.replace("=true", "=false"), ), core_pipeline=True)
    assert "hivm.cv_pipelined_loop" in str(lower_offline(module, ctx))


@tla.jit
def repeated_stage(N, MIX: tl.constexpr):
    with tla.scope.vector():
        for i in tla.pipeline(N):
            with tla.scope.vector().task("first", stage=2):
                tla.sync.barrier(tla.sync.PIPE.ALL)
            with tla.scope.vector().task("next", stage=0):
                tla.sync.barrier(tla.sync.PIPE.ALL)
            with tla.scope.vector().task("last", stage=2):
                tla.sync.barrier(tla.sync.PIPE.ALL)
    if MIX:
        for j in tla.pipeline(N):
            with tla.scope.vector().task("other", stage=0):
                tla.sync.barrier(tla.sync.PIPE.ALL)


def test_repeated_stage_preserves_issue_order():
    module, ctx = compile_offline(repeated_stage, {"N": "i32"}, {"MIX": False})
    assert re.findall(r"hivm.preload_num = (\d+)", str(lower_offline(module, ctx))) == ["0", "2", "0"]


def test_rejects_mixed_pipeline_modes():
    with pytest.raises(CompilationError, match="cannot mix"):
        compile_offline(repeated_stage, {"N": "i32"}, {"MIX": True})
