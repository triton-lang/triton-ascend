# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""Scalar atomic operands, ownership and pipeline contract."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pytest
import triton.language as tl
from triton.language.extra import tla
from triton.language.extra.tla.compiler import add_ttir_pipeline, lower_for_backend
from triton._C.libtriton import ir
from utils.tla_test_utils import Options, compile_offline, lower_offline


@tla.jit
def unsupported_type(P):
    tla.atomic_add(P, 1)


@tla.jit
def wrong_scalar(P):
    value = tl.full((), 1, tl.int64)
    tla.atomic_add(P, value)


@tla.jit
def inside_vf(P):
    with tla.scope.simd():
        tla.atomic_add(P, 1)


@pytest.mark.parametrize("kernel,signature,message", [
    (unsupported_type, {"P": "*i16"}, "supports int32"),
    (wrong_scalar, {"P": "*i32"}, "must have destination dtype"),
    (inside_vf, {"P": "*i32"}, "cannot be used inside SIMD VF"),
])
def test_invalid(kernel, signature, message):
    with pytest.raises(Exception, match=message):
        compile_offline(kernel, signature, {})


@tla.jit
def atomic_helper(P):
    return tla.atomic_add(P, 1)


@tla.jit
def helper_placement(P, Out):
    with tla.scope.cube():
        old = atomic_helper(P)
        tla.store_scalar(tla.view(Out, (1, )), old, bypass_dcache=True)
    with tla.scope.vector():
        old = atomic_helper(P)
        tla.store_scalar(tla.view(Out + 1 + tla.sub_block_id(), (1, )), old, bypass_dcache=True)


def test_helper_placement():
    module, ctx = compile_offline(helper_placement, {"P": "*i32", "Out": "*i32"}, {})
    text = str(lower_offline(module, ctx))
    atomics = [line for line in text.splitlines() if "hivm.hir.scalar_atomic_add " in line]
    assert len(atomics) == 2
    assert sum("#hivm.tcore_type<CUBE>" in line for line in atomics) == 1
    assert sum("#hivm.tcore_type<VECTOR>" in line for line in atomics) == 1


@tla.jit
def staged_atomic(P, Out, INSIDE: tl.constexpr):
    for i in tla.pipeline(4):
        if not INSIDE:
            old = tla.atomic_add(P, 1)
        with tla.scope.vector().task("update", stage=0):
            if INSIDE:
                old = atomic_helper(P)
            tla.store_scalar(tla.view(Out + i, (1, )), old, bypass_dcache=True)
        with tla.scope.vector().task("observe", stage=1):
            observed = tla.load_scalar(tla.view(P, (1, )), bypass_dcache=True)
            tla.store_scalar(tla.view(Out + 4 + i, (1, )), observed, bypass_dcache=True)


@pytest.mark.parametrize("inside", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_staged_atomic_contract(inside, enabled):
    options = Options()
    options.compile_on_register_based = True
    options.disable_auto_inject_block_sync = None
    options.npuir_extra_options = ("--enable-tla-cv-pipelining=" + str(enabled).lower(), )
    module, ctx = compile_offline(staged_atomic, {"P": "*i32", "Out": "*i32"}, dict(INSIDE=inside), options=options)
    pm = ir.pass_manager(ctx)
    add_ttir_pipeline(pm)
    pm.run(module, "module")
    if enabled:
        with pytest.raises(ValueError, match=r"\[TLA-ATOMIC-PRELOAD\].*Move the atomic"):
            lower_for_backend(module, options)
        return
    lower_for_backend(module, options)
    text = str(module)
    assert "hivm.hir.scalar_atomic_add" in text
    assert ("hivm.preload_num" in text) == enabled


@tla.jit
def reserve_then_pipeline(P, Out):
    for batch in range(3):
        base = tla.atomic_add(P, 4)
        for i in tla.pipeline(4):
            with tla.scope.vector().task("first", stage=0):
                tla.store_scalar(tla.view(Out + batch * 8 + i, (1, )), base + i, bypass_dcache=True)
            with tla.scope.vector().task("second", stage=1):
                tla.store_scalar(tla.view(Out + batch * 8 + 4 + i, (1, )), base + i + 100, bypass_dcache=True)


def test_reservation_outside_pipeline():
    module, ctx = compile_offline(reserve_then_pipeline, {"P": "*i32", "Out": "*i32"}, {})
    text = str(lower_offline(module, ctx))
    assert text.count("hivm.hir.scalar_atomic_add") == 1
    assert text.count("scf.for") == 2
    assert "hivm.preload_num" in text


@tla.jit
def unscoped_mix(P, Out):
    old = tla.atomic_add(P, 1)
    with tla.scope.cube():
        tla.store_scalar(tla.view(Out, (1, )), old, bypass_dcache=True)
    with tla.scope.vector():
        tla.store_scalar(tla.view(Out + 1, (1, )), old, bypass_dcache=True)


def test_unscoped_mix():
    module, ctx = compile_offline(unscoped_mix, {"P": "*i32", "Out": "*i32"}, {})
    with pytest.raises(ValueError, match=r"\[TLA-ATOMIC-CORE\].*same tla.scope"):
        lower_offline(module, ctx)
