"""Full UB sort_pairs: exact payload preservation, unstable ties."""
from collections import Counter
import sys
from pathlib import Path
import numpy as np
import pytest
import torch
import triton
import triton.language as tl
import triton.language.extra.tla as tla

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.tla_test_utils import compile_offline, lower_offline, get_stages, check_kernel_binary

# 96 needs a three-way merge. At 160 and 544 a lone 32-pair run must
# survive one and two rounds, respectively. 1152 and 1280 are TopK widths.
SIZES = (32, 64, 96, 128, 160, 256, 512, 544, 1024, 1152, 1280, 2048, 4064, 4096)
PATTERNS = ('random', 'ascending', 'descending', 'equal', 'duplicates', 'negative', 'extremes', 'infinity',
            'signed_zero')


@tla.jit
def sort_kernel(S, I, O, W, SO, IO, N: tl.constexpr):
    with tla.scope.vector():
        scores = tla.alloc((N, ), tl.float32)
        indices = tla.alloc((N, ), tl.uint32)
        dst = tla.alloc((2 * N, ), tl.float32)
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
    pairs = actual.view(np.int32).reshape(-1, 2)
    values = pairs[:, 0].copy().view(np.float32)
    assert not np.isnan(values).any()
    assert np.all(values[:-1] >= values[1:]), 'not descending'
    expected = Counter(zip(scores.view(np.int32).tolist(), payload.tolist()))
    assert Counter(map(tuple, pairs.tolist())) == expected, 'score/index bits changed'


def launch(scores, ids, compile_only=False):
    import torch_npu  # noqa: F401 - register the NPU backend for device stages

    n = len(scores)
    s_dev = torch.from_numpy(scores.copy()).npu()
    i_dev = torch.from_numpy(ids.copy()).npu()
    out = torch.empty(2 * n, dtype=torch.float32).npu()
    workspace = torch.empty(2 * n, dtype=torch.int32).npu()
    s_after = torch.empty_like(s_dev)
    i_after = torch.empty_like(i_dev)
    # uint32 UB buffers; torch keeps the same 32-bit words as signed int32.
    u32 = lambda t: triton.reinterpret(t, tl.uint32)
    args = (s_dev, u32(i_dev), out, u32(workspace), s_after, u32(i_after))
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
    return actual


@tla.jit
def sort_kernel_multi(S, I, O, N: tl.constexpr):
    """One row of N pairs per block; exercises grid > 1."""
    with tla.scope.vector():
        row = tl.program_id(0)
        scores = tla.alloc((N, ), tl.float32)
        indices = tla.alloc((N, ), tl.uint32)
        dst = tla.alloc((2 * N, ), tl.float32)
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
        dst = tla.alloc((2 * N, ), tl.float32)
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
    # Distinct opaque payloads exercise the high bit independently of the scores.
    return (np.arange(n, dtype=np.uint32) * np.uint32(2654435761) + np.uint32(seed)).view(np.int32)


def _check_one_row(scores, ids, actual):
    check_pairs(scores, ids, actual)


def _run_multi():
    """grid > 1: every block sorts its own row and must not disturb the others."""
    n, rows = 256, 4
    patterns = ('random', 'equal', 'extremes', 'signed_zero')
    scores = np.stack([scores_for(n, p, i) for i, p in enumerate(patterns)])
    ids = np.stack([_ids_for(n, i) for i in range(rows)])
    s_dev = torch.from_numpy(scores.copy()).npu()
    i_dev = torch.from_numpy(ids.copy()).npu()
    out = torch.empty(rows * 2 * n, dtype=torch.float32).npu()
    u32 = lambda t: triton.reinterpret(t, tl.uint32)
    sort_kernel_multi[(rows, )](s_dev, u32(i_dev), out, N=n)
    torch.npu.synchronize()
    actual = out.cpu().numpy().reshape(rows, 2 * n)
    for row in range(rows):
        _check_one_row(scores[row], ids[row], actual[row])
    print('RUN PASS: sort_pairs grid=%d rows, %s' % (rows, ','.join(patterns)))


def _run_twice():
    """Two sorts in one kernel reusing the same UB dst/scratch."""
    n = 512
    a_scores, b_scores = scores_for(n, 'random', 7), scores_for(n, 'extremes', 8)
    a_ids, b_ids = _ids_for(n, 1), _ids_for(n, 2)
    u32 = lambda t: triton.reinterpret(t, tl.uint32)
    s1 = torch.from_numpy(a_scores.copy()).npu()
    i1 = torch.from_numpy(a_ids.copy()).npu()
    s2 = torch.from_numpy(b_scores.copy()).npu()
    i2 = torch.from_numpy(b_ids.copy()).npu()
    o1 = torch.empty(2 * n, dtype=torch.float32).npu()
    o2 = torch.empty(2 * n, dtype=torch.float32).npu()
    sort_kernel_twice[(1, )](s1, u32(i1), o1, s2, u32(i2), o2, N=n)
    torch.npu.synchronize()
    _check_one_row(a_scores, a_ids, o1.cpu().numpy())
    _check_one_row(b_scores, b_ids, o2.cpu().numpy())
    print('RUN PASS: sort_pairs two sorts in one kernel, shared dst/scratch')


@tla.jit
def invalid_simd_scope():
    with tla.scope.simd():
        s = tla.alloc((32, ), tl.float32)
        i = tla.alloc((32, ), tl.uint32)
        d = tla.alloc((64, ), tl.float32)
        w = tla.alloc((64, ), tl.uint32)
        tla.sort_pairs(s, i, d, w)


@tla.jit
def invalid_cube_scope():
    with tla.scope.cube():
        s = tla.alloc((32, ), tl.float32)
        i = tla.alloc((32, ), tl.uint32)
        d = tla.alloc((64, ), tl.float32)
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


def test_validation():

    def ub(n, dtype, offset=0, handle=None):
        ty = tla.buffer_type((n, ), dtype, "ub", offset=offset)
        return tla.buffer(object() if handle is None else handle, ty)

    check = tla.sort._check_sort_pairs
    for n in range(32, 4097, 32):
        assert check(ub(n, tl.float32), ub(n, tl.uint32), ub(2 * n, tl.float32), ub(2 * n, tl.uint32)) == n
    for n in (None, 16, 31, 33, 48, 4095, 4128):
        words = None if n is None else 2 * n
        with pytest.raises(ValueError, match="multiple of 32"):
            check(ub(n, tl.float32), ub(n, tl.uint32), ub(words, tl.float32), ub(words, tl.uint32))

    scores, ids = ub(96, tl.float32), ub(96, tl.uint32)
    dst, scratch = ub(192, tl.float32), ub(192, tl.uint32)
    with pytest.raises(TypeError, match="uint32"):
        check(scores, ub(96, tl.int32), dst, scratch)
    with pytest.raises(ValueError, match="indices requires 96"):
        check(scores, ub(95, tl.uint32), dst, scratch)
    with pytest.raises(ValueError, match="dst requires 192"):
        check(scores, ids, ub(191, tl.float32), scratch)
    with pytest.raises(ValueError, match="scratch requires 192"):
        check(scores, ids, dst, ub(191, tl.uint32))
    with pytest.raises(ValueError, match="non-overlapping"):
        check(scores, ids, dst, ub(192, tl.uint32, handle=dst.handle))
    for offset in (None, -8, 1):
        with pytest.raises(ValueError, match="32-byte-aligned"):
            check(ub(96, tl.float32, offset), ids, dst, scratch)


def test_ir():
    signature = {'S': '*fp32', 'I': '*u32', 'O': '*fp32', 'W': '*u32', 'SO': '*fp32', 'IO': '*u32'}
    for n in SIZES:
        mod, ctx = compile_offline(sort_kernel, signature, {'N': n})
        text = str(mod)
        assert 'hivm.hir.vsort_pairs' in text
        assert 'hivm.vector_function' not in text
        lowered = str(lower_offline(mod, ctx))
        ops = [line for line in lowered.splitlines() if 'hivm.hir.vsort_pairs' in line]
        assert len(ops) == 1 and f'memref<{n}xf32' in ops[0], ops
    print('IR PASS: sort_pairs', len(SIZES), 'sizes at offset 0')


def test_compile():
    for n in SIZES:
        check_kernel_binary(launch(scores_for(n, 'random', 0), _ids_for(n, 0), compile_only=True))
        print('COMPILE PASS:', n)


def _run_topk_candidates():
    # Replay the sort inputs for one TopK column. The external operator's
    # filter and exact reselection are outside the scope of this kernel.
    k = 1024
    column = np.random.default_rng(23).permutation(8192).astype(np.float32)
    expected = np.argsort(column)[::-1][:k]
    for live, width in ((1151, 1152), (1152, 1152), (1153, 1280), (1280, 1280), (1281, 1152)):
        candidates = np.flatnonzero(column >= len(column) - live)
        if live > 1280:
            # Capacity overflow supplies the exact K candidates to the short sort.
            candidates = np.argpartition(column, -k)[-k:]
        scores = np.full(width, -np.inf, dtype=np.float32)
        ids = np.full(width, -1, dtype=np.int32)
        scores[:len(candidates)] = column[candidates]
        ids[:len(candidates)] = candidates
        actual = launch(scores, ids)
        np.testing.assert_array_equal(actual[:2 * k:2], column[expected])
        np.testing.assert_array_equal(actual.view(np.int32)[1:2 * k:2], expected)


def test_run():
    for n in SIZES:
        # Reuse each specialization with changing data, including repeated random launches.
        for seed, pattern in enumerate(PATTERNS + ('random', )):
            launch(scores_for(n, pattern, seed), _ids_for(n, seed))
        print('RUN PASS: sort_pairs', n, 'offset 0, 10 inputs, exact pairs')
    _run_topk_candidates()
    _run_multi()
    _run_twice()


def main():
    ir, compile_, run = get_stages()
    if ir:
        test_validation()
        test_ir()
        test_scope_rejections()
    if compile_:
        test_compile()
    if run:
        test_run()
    print('ALL PASS: sort_pairs')


if __name__ == '__main__': main()
