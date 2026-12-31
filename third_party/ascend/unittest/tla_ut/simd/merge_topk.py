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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Compare merge_topk word for word with the same full hardware merge tree."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
import triton.language.extra.tla as tla
from triton.compiler.errors import CompilationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.tla_test_utils import check_kernel_binary, compile_offline, get_stages, lower_offline

SIGNATURE = {"Scores": "*fp32", "Indices": "*u32", "Out": "*u32"}
CASES = {
    512: (1, 16, 31, 32, 33, 63, 64, 65, 96, 97, 127, 128, 129, 256, 511, 512),
    4096: (1, 16, 32, 33, 64, 65, 127, 128, 129, 256, 480, 511, 512, 513, 2016, 2047, 2048, 4095, 4096),
}


@tla.jit
def merge_kernel(Scores, Indices, Out, W: tl.constexpr, K: tl.constexpr, FULL: tl.constexpr):
    with tla.scope.vector():
        row = tl.program_id(0)
        scores = tla.alloc((W, ), tl.float32)
        indices = tla.alloc((W, ), tl.uint32)
        pairs = tla.alloc((2 * W, ), tl.uint32)
        scratch = tla.alloc((2 * W, ), tl.uint32)
        tla.load_gm_to_ub(tla.view(Scores, (W, ), offsets=(row * W, )), scores)
        tla.load_gm_to_ub(tla.view(Indices, (W, ), offsets=(row * W, )), indices)
        tla.sync.barrier(tla.sync.PIPE.ALL)
        tla.simd.vbs(scores, indices, pairs)
        tla.sync.barrier(tla.sync.PIPE.ALL)
        if FULL:
            tla.simd.vmrgsort4(pairs, scratch, 32)
            tla.sync.barrier(tla.sync.PIPE.ALL)
            tla.simd.vmrgsort4(scratch, pairs, 128)
            if W == 4096:
                tla.sync.barrier(tla.sync.PIPE.ALL)
                tla.simd.vmrgsort4(pairs, scratch, 512)
                tla.sync.barrier(tla.sync.PIPE.ALL)
                tla.simd.vmrgsort4(scratch, pairs, 2048)
            result = pairs
        else:
            result = tla.simd.merge_topk(pairs, scratch, W, K)
        tla.sync.barrier(tla.sync.PIPE.ALL)
        tla.store_ub_to_gm(tla.subview(result, (0, ), (2 * K, )), tla.view(Out, (2 * K, ), offsets=(row * 2 * K, )))


def test_ir():
    for w, ks in CASES.items():
        for k in ks:
            module, ctx = compile_offline(merge_kernel, SIGNATURE, dict(W=w, K=k, FULL=False))
            ir = str(lower_offline(module, ctx))
            stages = (32, 128) if w == 512 else (32, 128, 512, 2048)
            # Check both the physical run length and the number of runs.
            merges = [line for line in ir.splitlines() if "ave.hir.vmrgsort4" in line]
            assert len(merges) == len(stages)
            assert "func.call" not in ir and "tt.call" not in ir
            if k == 64:
                # Keep the prototype's two loads and two stores per prefix loop.
                assert ir.count("ave.hir.vload") == ir.count("ave.hir.masked_store") == 2 * (len(stages) - 1)
            for line, size in zip(merges, stages):
                run = min(size, (k + 31) // 32 * 32)
                assert f"run_size = {run} :" in line
                assert line.count(f"memref<{2 * (w // size) * run}xi32") == 2
    print("IR PASS: merge_topk aligned run sizes and buffer lengths")


@tla.jit
def invalid_kernel(k, W: tl.constexpr, K: tl.constexpr, WORDS: tl.constexpr):
    with tla.scope.vector():
        pairs = tla.alloc((2 * W, ), tl.uint32)
        if WORDS is None:
            tla.simd.merge_topk(pairs, pairs, W, K)
        else:
            scratch = tla.alloc((WORDS, ), tl.uint32)
            if K is None:
                tla.simd.merge_topk(pairs, scratch, W, k)
            else:
                tla.simd.merge_topk(pairs, scratch, W, K)


def test_validation():
    for w, k, words, reason in ((256, 64, 512, "W of 512 or 4096"), (512, 64, 1023, "2 * W words"),
                                (512, 0, 1024, "integer K"), (4096, 4097, 8192, "integer K"),
                                (512, 1.5, 1024, "integer K"), (512, True, 1024, "integer K"),
                                (512, None, 1024, "integer K"), (512, 64, None, "non-overlapping")):
        with pytest.raises(CompilationError) as caught:
            compile_offline(invalid_kernel, {"k": "i32"}, dict(W=w, K=k, WORDS=words))
        # JIT call sites wrap the original validation error.
        error = caught.value
        while error.__cause__ is not None:
            error = error.__cause__
        assert reason in str(error), error
    print("VALIDATION PASS: merge_topk width, capacity, static K and bounds")


def _inputs(w, k):
    rng = np.random.default_rng(w + k)
    cutoff = np.full(w, -1, np.float32)
    cutoff[:k - 1] = 1
    cutoff[k - 1:k + 1] = 0
    rng.shuffle(cutoff)
    scores = np.stack([
        rng.normal(size=w),
        np.full(w, 7),
        np.resize([0., -0.], w), cutoff,
        rng.integers(-4, 5, w),
        np.arange(w),
        np.arange(w)[::-1],
        np.resize([np.inf, -np.inf, 0., -0.], w)
    ]).astype(np.float32)
    # Keep the original column in the low bits and exercise opaque high bits.
    ids = np.arange(w, dtype=np.uint32)
    ids |= (ids % 4) << 30
    return scores, np.tile(ids.view(np.int32), (len(scores), 1))


def _launch(scores, ids, k, *, full=False, compile_only=False):
    rows, w = scores.shape
    out = torch.empty((rows, 2 * k), dtype=torch.int32, device="npu")
    args = (torch.from_numpy(scores).npu(), triton.reinterpret(torch.from_numpy(ids).npu(),
                                                               tl.uint32), triton.reinterpret(out,
                                                                                              tl.uint32), w, k, full)
    if compile_only:
        check_kernel_binary(merge_kernel.warmup(*args, grid=(rows, )))
        return
    merge_kernel[(rows, )](*args)
    return out.cpu().numpy()


def test_compile():
    import torch_npu  # noqa: F401

    for w, ks in CASES.items():
        for k in ks:
            _launch(*_inputs(w, k), k, compile_only=True)


def test_run():
    import torch_npu  # noqa: F401

    for w, ks in CASES.items():
        for k in ks:
            scores, ids = _inputs(w, k)
            actual = _launch(scores, ids, k)
            expected = _launch(scores, ids, w, full=True)
            # Same tree on this device, including ties. The API promises no stability.
            np.testing.assert_array_equal(actual, expected[:, :2 * k])
            bits, payload = actual[:, ::2], actual[:, 1::2]
            cols = payload & (w - 1)
            assert np.all(np.diff(np.sort(cols, axis=1), axis=1) > 0)
            np.testing.assert_array_equal(payload, np.take_along_axis(ids, cols, axis=1))
            np.testing.assert_array_equal(bits, np.take_along_axis(scores.view(np.int32), cols, axis=1))
            np.testing.assert_array_equal(bits.view(np.float32), np.sort(scores, axis=1)[:, ::-1][:, :k])
            print("RUN PASS: merge_topk", w, k, flush=True)


if __name__ == "__main__":
    ir, compile_, run = get_stages()
    if ir:
        test_ir()
        test_validation()
    if compile_:
        test_compile()
    if run:
        test_run()
