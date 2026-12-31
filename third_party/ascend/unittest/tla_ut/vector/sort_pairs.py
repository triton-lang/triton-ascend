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
"""Full UB sort_pairs: exact payload preservation, unstable ties."""
from collections import Counter
import sys
from pathlib import Path
import numpy as np
import torch
import triton
import triton.language as tl
import triton.language.extra.tla as tla

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.tla_test_utils import compile_offline, lower_offline, get_stages, check_kernel_binary

SIZES = (32, 64, 128, 256, 512, 1024, 2048, 4096)
PATTERNS = ('random', 'ascending', 'descending', 'equal', 'duplicates', 'negative', 'extremes', 'infinity',
            'signed_zero')


@tla.jit
def sort_kernel(S, I, O, W, SO, IO, N: tl.constexpr):
    with tla.scope.vector():
        scores = tla.alloc((N, ), tl.float32)
        indices = tla.alloc((N, ), tl.uint32)
        dst = tla.alloc((2 * N, ), tl.uint32)
        scratch = tla.alloc((2 * N, ), tl.uint32)
        tla.load_gm_to_ub(tla.view(S, (N, )), scores)
        tla.load_gm_to_ub(tla.view(I, (N, )), indices)
        tla.sort_pairs(scores, indices, dst, scratch)
        tla.store_ub_to_gm(dst, tla.view(O, (2 * N, )))
        tla.store_ub_to_gm(scratch, tla.view(W, (2 * N, )))
        tla.store_ub_to_gm(scores, tla.view(SO, (N, )))
        tla.store_ub_to_gm(indices, tla.view(IO, (N, )))


def scores_for(n, pattern, seed):
    rng = np.random.default_rng(seed)
    if pattern == 'random': x = rng.normal(size=n)
    elif pattern == 'ascending': x = np.arange(n)
    elif pattern == 'descending': x = np.arange(n)[::-1]
    elif pattern == 'equal': x = np.full(n, 7)
    elif pattern == 'duplicates': x = rng.integers(-4, 5, n)
    elif pattern == 'negative': x = -1 - rng.random(n) * 100
    elif pattern == 'extremes':
        x = np.resize(
            np.array([
                np.finfo(np.float32).max, -np.finfo(np.float32).max,
                np.finfo(np.float32).tiny, -np.finfo(np.float32).tiny
            ], dtype=np.float32), n)
    elif pattern == 'infinity':
        x = np.resize([-np.inf, np.inf, 1, -1], n)
    elif pattern == 'signed_zero':
        x = np.resize(np.array([0., -0., 1., -1.], dtype=np.float32), n)
    else:
        raise AssertionError(pattern)
    return np.array(x, dtype=np.float32)


def check_pairs(scores, payload, actual):
    pairs = actual.reshape(-1, 2)
    values = pairs[:, 0].copy().view(np.float32)
    assert not np.isnan(values).any()
    assert np.all(values[:-1] >= values[1:]), 'not descending'
    expected = Counter(zip(scores.view(np.int32).tolist(), payload.tolist()))
    assert Counter(map(tuple, pairs.tolist())) == expected, 'score/index bits changed'


def u32(tensor):
    # Torch holds the same 32-bit words as signed int32.
    return triton.reinterpret(tensor, tl.uint32)


def launch(n, pattern, seed, compile_only=False):
    scores = scores_for(n, pattern, seed)
    ids = _ids_for(n, seed)
    s_dev = torch.from_numpy(scores.copy()).npu()
    i_dev = torch.from_numpy(ids.copy()).npu()
    out = torch.empty(2 * n, dtype=torch.int32).npu()
    workspace = torch.empty(2 * n, dtype=torch.int32).npu()
    s_after = torch.empty_like(s_dev)
    i_after = torch.empty_like(i_dev)

    args = (s_dev, u32(i_dev), u32(out), u32(workspace), s_after, u32(i_after))
    if compile_only:
        return sort_kernel.warmup(*args, N=n, grid=(1, ))
    sort_kernel[(1, )](*args, N=n)
    torch.npu.synchronize()
    actual = out.cpu().numpy()
    check_pairs(scores, ids, actual)
    np.testing.assert_array_equal(s_after.cpu().numpy().view(np.int32), scores.view(np.int32))
    np.testing.assert_array_equal(i_after.cpu().numpy(), ids)
    np.testing.assert_array_equal(s_dev.cpu().numpy().view(np.int32), scores.view(np.int32))
    np.testing.assert_array_equal(i_dev.cpu().numpy(), ids)


@tla.jit
def sort_kernel_multi(S, I, O, N: tl.constexpr):
    """One row of N pairs per block; exercises grid > 1."""
    with tla.scope.vector():
        row = tl.program_id(0)
        scores = tla.alloc((N, ), tl.float32)
        indices = tla.alloc((N, ), tl.uint32)
        dst = tla.alloc((2 * N, ), tl.uint32)
        scratch = tla.alloc((2 * N, ), tl.uint32)
        tla.load_gm_to_ub(tla.view(S, (N, ), offsets=(row * N, )), scores)
        tla.load_gm_to_ub(tla.view(I, (N, ), offsets=(row * N, )), indices)
        tla.sort_pairs(scores, indices, dst, scratch)
        tla.store_ub_to_gm(dst, tla.view(O, (2 * N, ), offsets=(row * 2 * N, )))


@tla.jit
def sort_kernel_twice(S, I, O, S2, I2, O2, N: tl.constexpr):
    """Two sorts in one kernel that reuse the same UB destination and workspace."""
    with tla.scope.vector():
        scores = tla.alloc((N, ), tl.float32)
        indices = tla.alloc((N, ), tl.uint32)
        dst = tla.alloc((2 * N, ), tl.uint32)
        scratch = tla.alloc((2 * N, ), tl.uint32)
        tla.load_gm_to_ub(tla.view(S, (N, )), scores)
        tla.load_gm_to_ub(tla.view(I, (N, )), indices)
        tla.sort_pairs(scores, indices, dst, scratch)
        tla.store_ub_to_gm(dst, tla.view(O, (2 * N, )))
        tla.load_gm_to_ub(tla.view(S2, (N, )), scores)
        tla.load_gm_to_ub(tla.view(I2, (N, )), indices)
        tla.sort_pairs(scores, indices, dst, scratch)
        tla.store_ub_to_gm(dst, tla.view(O2, (2 * N, )))


def _ids_for(n, seed):
    return (np.arange(n, dtype=np.uint32) * np.uint32(2654435761) + np.uint32(seed)).view(np.int32)


def test_run_multi():
    """grid > 1: every block sorts its own row and must not disturb the others."""
    n, rows = 256, 4
    patterns = ('random', 'equal', 'extremes', 'signed_zero')
    scores = np.stack([scores_for(n, p, i) for i, p in enumerate(patterns)])
    ids = np.stack([_ids_for(n, i) for i in range(rows)])
    s_dev = torch.from_numpy(scores.copy()).npu()
    i_dev = torch.from_numpy(ids.copy()).npu()
    out = torch.empty(rows * 2 * n, dtype=torch.int32).npu()
    sort_kernel_multi[(rows, )](s_dev, u32(i_dev), u32(out), N=n)
    torch.npu.synchronize()
    actual = out.cpu().numpy().reshape(rows, 2 * n)
    for row in range(rows):
        check_pairs(scores[row], ids[row], actual[row])
    print('RUN PASS: sort_pairs grid=%d rows, %s' % (rows, ','.join(patterns)))


def test_run_twice():
    """Two sorts in one kernel reusing the same UB dst/scratch."""
    n = 512
    a_scores, b_scores = scores_for(n, 'random', 7), scores_for(n, 'extremes', 8)
    a_ids, b_ids = _ids_for(n, 1), _ids_for(n, 2)
    s1 = torch.from_numpy(a_scores.copy()).npu()
    i1 = torch.from_numpy(a_ids.copy()).npu()
    s2 = torch.from_numpy(b_scores.copy()).npu()
    i2 = torch.from_numpy(b_ids.copy()).npu()
    o1 = torch.empty(2 * n, dtype=torch.int32).npu()
    o2 = torch.empty(2 * n, dtype=torch.int32).npu()
    sort_kernel_twice[(1, )](s1, u32(i1), u32(o1), s2, u32(i2), u32(o2), N=n)
    torch.npu.synchronize()
    check_pairs(a_scores, a_ids, o1.cpu().numpy())
    check_pairs(b_scores, b_ids, o2.cpu().numpy())
    print('RUN PASS: sort_pairs two sorts in one kernel, shared dst/scratch')


@tla.jit
def invalid_simd_scope():
    with tla.scope.simd():
        s = tla.alloc((32, ), tl.float32)
        i = tla.alloc((32, ), tl.uint32)
        d = tla.alloc((64, ), tl.uint32)
        w = tla.alloc((64, ), tl.uint32)
        tla.sort_pairs(s, i, d, w)


@tla.jit
def invalid_cube_scope():
    with tla.scope.cube():
        s = tla.alloc((32, ), tl.float32)
        i = tla.alloc((32, ), tl.uint32)
        d = tla.alloc((64, ), tl.uint32)
        w = tla.alloc((64, ), tl.uint32)
        tla.sort_pairs(s, i, d, w)


def test_scope_rejections():
    for kernel, message in ((invalid_simd_scope, 'outside SIMD/SIMT'), (invalid_cube_scope, 'vector core')):
        try:
            compile_offline(kernel, {}, {})
        except Exception as error:
            assert message in str(error), str(error)
        else:
            raise AssertionError('sort_pairs accepted an invalid scope')
    print('VALIDATION PASS: sort_pairs scope restrictions')


def test_ir():
    signature = {'S': '*fp32', 'I': '*u32', 'O': '*u32', 'W': '*u32', 'SO': '*fp32', 'IO': '*u32'}
    for n in SIZES:
        mod, ctx = compile_offline(sort_kernel, signature, {'N': n})
        text = str(mod)
        assert 'hivm.hir.vsort_pairs' in text
        assert 'hivm.vector_function' not in text
        lower_offline(mod, ctx)
    print('IR PASS: sort_pairs 8 sizes at offset 0')


def test_compile():
    import torch_npu  # noqa: F401

    for n in SIZES:
        check_kernel_binary(launch(n, 'random', 0, True))


def test_run():
    import torch_npu  # noqa: F401

    for n in SIZES:
        for seed, pattern in enumerate(PATTERNS + ('random', )):
            launch(n, pattern, seed)
        print('RUN PASS: sort_pairs', n, 'offset 0, 10 inputs, exact pairs')


if __name__ == "__main__":
    ir, compile_, run = get_stages()
    if ir:
        test_ir()
        test_scope_rejections()
    if compile_:
        test_compile()
    if run:
        test_run()
        test_run_multi()
        test_run_twice()
