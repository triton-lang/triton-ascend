"""TLA 3-in-1 test: low-level ``vbs32`` / ``merge_sort`` UB pair primitives.

Stages: ir (offline frontend IR), compile (kernel artifacts), run (numerics).

Coverage
  * N=256: one ``vbs32`` plus the two ``merge_sort`` merges (run sizes 32 and
    128) needed for a full descending sort, and one ``vbs32`` plus a single
    four-way merge (run size 32) that leaves two sorted 128-pair runs;
  * N=64: one ``vbs32`` plus one two-way merge (run size 32), and the same
    ``vbs32`` without any merge, which leaves two sorted 32-pair blocks;
  * N=96: ``vbs32`` alone leaves three sorted 32-pair blocks. A single
    ``merge_sort`` needs two or a multiple of four runs. ``sort_pairs``
    handles this three-run tail internally;
  * frontend validation errors: score/index/destination dtypes, rank,
    destination size, score-count range and modulus, merge buffer length,
    the 8192-word limit, run-size type, range, modulus and divisibility, and
    incomplete two-/four-way merge groups.

The IR stage asserts the HIVM ops in both the frontend module and the
ttadapter-boundary IR.  The compile/run stages need a rebuilt TLA extension
and an NPU.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import triton
import triton.language as tl
import triton.language.extra.tla as tla
from utils.tla_test_utils import (check_compile_artifacts, check_lowered_ir, compile_offline, get_stages, lower_offline)

SIGNATURE = {"Scores": "*fp32", "Indices": "*u32", "Out": "*fp32"}
NEG_SIGNATURE = {"O": "*fp32"}

# (N, STAGES): STAGES = (N.bit_length() - 5) // 2 fully sorts N pairs.
# N -> merge stages; larger N also drives larger run_size and the 8192-word cap.
FULL_CASES = ((64, 1), (256, 2), (1024, 3), (4096, 4))
SCORE_PATTERNS = ('random', 'ties', 'equal', 'infinity', 'signed_zero')


@tla.jit
def sort_kernel(Scores, Indices, Out, N: tl.constexpr, STAGES: tl.constexpr):
    """``vbs32`` then STAGES ping-pong merges; the result must end in ``Out``."""
    with tla.scope.vector():
        scores = tla.alloc((N, ), tl.float32)
        indices = tla.alloc((N, ), tl.uint32)
        pairs = tla.alloc((2 * N, ), tl.float32)
        scratch = tla.alloc((2 * N, ), tl.float32)
        tla.load_gm_to_ub(tla.view(Scores, (N, )), scores)
        tla.load_gm_to_ub(tla.view(Indices, (N, )), indices)
        # Ping-pong so that the final result always lands in ``pairs``.
        if STAGES % 2 == 0:
            tla.vbs32(scores, indices, pairs)
        else:
            tla.vbs32(scores, indices, scratch)
        for stage in tl.static_range(STAGES):
            if (STAGES - stage) % 2 == 0:
                tla.merge_sort(pairs, scratch, 32 * 4**stage)
            else:
                tla.merge_sort(scratch, pairs, 32 * 4**stage)
        tla.store_ub_to_gm(pairs, tla.view(Out, (2 * N, )))


@tla.jit
def bad_vbs32(O, N: tl.constexpr, MODE: tl.constexpr):
    """One invalid ``vbs32`` operand set per MODE; the call must be rejected."""
    with tla.scope.vector():
        if MODE == "scores_dtype":
            scores = tla.alloc((N, ), tl.int32)
            indices = tla.alloc((N, ), tl.uint32)
            dst = tla.alloc((2 * N, ), tl.float32)
        elif MODE == "indices_dtype":
            scores = tla.alloc((N, ), tl.float32)
            indices = tla.alloc((N, ), tl.int32)
            dst = tla.alloc((2 * N, ), tl.float32)
        elif MODE == "dst_dtype":
            scores = tla.alloc((N, ), tl.float32)
            indices = tla.alloc((N, ), tl.uint32)
            dst = tla.alloc((2 * N, ), tl.uint32)
        elif MODE == "rank":
            scores = tla.alloc((8, N // 8), tl.float32)
            indices = tla.alloc((N, ), tl.uint32)
            dst = tla.alloc((2 * N, ), tl.float32)
        elif MODE == "dst_size":
            scores = tla.alloc((N, ), tl.float32)
            indices = tla.alloc((N, ), tl.uint32)
            dst = tla.alloc((N, ), tl.float32)
        else:
            scores = tla.alloc((N, ), tl.float32)
            indices = tla.alloc((N, ), tl.uint32)
            dst = tla.alloc((2 * N, ), tl.float32)
        tla.vbs32(scores, indices, dst)
        tla.store_ub_to_gm(dst, tla.view(O, (2 * N, )))


@tla.jit
def bad_merge_sort(O, WORDS: tl.constexpr, RUN: tl.constexpr, MODE: tl.constexpr):
    """One invalid ``merge_sort`` operand set per MODE; the call must be rejected."""
    with tla.scope.vector():
        if MODE == "src_dtype":
            src = tla.alloc((WORDS, ), tl.uint32)
            dst = tla.alloc((WORDS, ), tl.float32)
        elif MODE == "dst_dtype":
            src = tla.alloc((WORDS, ), tl.float32)
            dst = tla.alloc((WORDS, ), tl.uint32)
        elif MODE == "length":
            src = tla.alloc((WORDS, ), tl.float32)
            dst = tla.alloc((WORDS + 2, ), tl.float32)
        else:
            src = tla.alloc((WORDS, ), tl.float32)
            dst = tla.alloc((WORDS, ), tl.float32)
        tla.merge_sort(src, dst, RUN)
        tla.store_ub_to_gm(dst, tla.view(O, (WORDS, )))


def test_sort_exports():
    for name in ("vbs32", "merge_sort", "sort_pairs"):
        assert name in tla.__all__
        assert getattr(tla, name) is getattr(tla.sort, name)
        assert not hasattr(tla.simd, name)


def test_ir():
    for n, stages, merges, runs in ((256, 2, 2, (32, 128)), (256, 1, 1, (32, )), (64, 1, 1, (32, )), (64, 0, 0, ()),
                                    (96, 0, 0, ())):
        module, ctx = compile_offline(sort_kernel, SIGNATURE, {"N": n, "STAGES": stages})
        text = str(module)
        assert text.count("hivm.hir.vbs32 ") == 1, f"N={n} must emit exactly one vbs32"
        assert text.count("hivm.hir.mergesort") == merges, f"N={n} must emit {merges} merges"
        for run in runs:
            assert f"run_size = {run} :" in text, f"N={n} must merge with run_size {run}"
        # The sort ops must sit outside a register VF at the frontend boundary.
        assert "hivm.vector_function" not in text, "vbs32/merge_sort must stay outside a register vector function"
        lowered = str(lower_offline(module, ctx))
        assert lowered.count("hivm.hir.vbs32 ") == 1, f"N={n} lost vbs32 at the ttadapter boundary"
        assert lowered.count("hivm.hir.mergesort") == merges, f"N={n} lost merges at the ttadapter boundary"
        check_lowered_ir(lowered, loads=2, stores=1)
    print("IR PASS: vbs32/merge_sort N=256/64/96 at frontend and ttadapter boundary")


def _expect_error(fn, needle):
    try:
        fn()
    except Exception as error:  # noqa: BLE001 - the frontend raises several kinds
        assert needle in str(error), f"expected {needle!r} in {type(error).__name__}: {error}"
        return
    raise AssertionError(f"expected an error containing {needle!r}")


def test_validation():
    for mode, needle in (
        ("scores_dtype", "expected a fp32 buffer"),
        ("indices_dtype", "expected a uint32 buffer"),
        ("dst_dtype", "expected a fp32 buffer"),
        ("rank", "contiguous one-dimensional buffer"),
        ("dst_size", "two destination words per score"),
    ):
        _expect_error(lambda mode=mode: compile_offline(bad_vbs32, NEG_SIGNATURE, {"N": 256, "MODE": mode}), needle)
    for n in (24, 48, 4128):
        _expect_error(lambda n=n: compile_offline(bad_vbs32, NEG_SIGNATURE, {"N": n, "MODE": "width"}),
                      "multiple of 32 in [32, 4096]")

    for mode, needle in (
        ("src_dtype", "expected a fp32 buffer"),
        ("dst_dtype", "expected a fp32 buffer"),
        ("length", "same number of words"),
    ):
        _expect_error(
            lambda mode=mode: compile_offline(bad_merge_sort, NEG_SIGNATURE, {"WORDS": 512, "RUN": 32, "MODE": mode}),
            needle)
    _expect_error(lambda: compile_offline(bad_merge_sort, NEG_SIGNATURE, {"WORDS": 8256, "RUN": 32, "MODE": "ok"}),
                  "at most 8192 words")
    # run_size must be a compile-time int in [32, words // 4], a multiple of 32
    # that divides the word count in half.
    for run in (16, 33, 256):
        _expect_error(
            lambda run=run: compile_offline(bad_merge_sort, NEG_SIGNATURE, {"WORDS": 512, "RUN": run, "MODE": "ok"}),
            "multiple of 32 in [32, words // 4]")
    _expect_error(lambda: compile_offline(bad_merge_sort, NEG_SIGNATURE, {"WORDS": 512, "RUN": "bad", "MODE": "ok"}),
                  "compile-time int")
    # Unlike sort_pairs, a single merge stage cannot handle three or six runs.
    for words in (192, 384):
        _expect_error(
            lambda w=words: compile_offline(bad_merge_sort, NEG_SIGNATURE, {"WORDS": w, "RUN": 32, "MODE": "ok"}),
            "complete two-way or four-way merge groups")
    print("VALIDATION PASS: vbs32/merge_sort dtype, shape, range, run-size and group errors")


def _scores_for(n, pattern, seed=20261126):
    """Score distribution for one device case."""
    import numpy as np

    rng = np.random.default_rng(seed)
    if pattern == "random":
        x = rng.normal(size=n)
    elif pattern == "ties":
        x = rng.integers(-4, 5, n)
    elif pattern == "equal":
        x = np.full(n, 7)
    elif pattern == "infinity":
        x = np.resize([-np.inf, np.inf, 1.0, -1.0], n)
    elif pattern == "signed_zero":
        x = np.resize([0.0, -0.0, 1.0, -1.0], n)
    else:
        raise AssertionError(pattern)
    return np.asarray(x, dtype=np.float32)


def _payload_for(n, high_bits, seed=20261126):
    """Opaque payloads; the high-bit variant keeps the top bits set."""
    import numpy as np

    if high_bits:
        words = (np.arange(n, dtype=np.uint32) * np.uint32(2654435761) + np.uint32(seed)).view(np.int32)
    else:
        words = np.random.default_rng(seed).permutation(n).astype(np.int32)
    return words


def _launch(n, stages, pattern="random", high_bits=False):
    import torch_npu  # noqa: F401: register the NPU backend only for device stages

    scores = _scores_for(n, pattern)
    payload = _payload_for(n, high_bits)
    out = torch.empty(2 * n, dtype=torch.float32, device="npu")
    sort_kernel[(1, )](torch.from_numpy(scores.copy()).npu(),
                       triton.reinterpret(torch.from_numpy(payload.copy()).npu(), tl.uint32), out, N=n, STAGES=stages)
    torch.npu.synchronize()
    return scores, payload, out


def test_compile():
    for n, stages in FULL_CASES:
        _launch(n, stages)
        print("COMPILE PASS: vbs32/merge_sort", n, "pairs,", stages, "merge stages")
    artifacts = check_compile_artifacts()
    assert artifacts, "no .o/.npubin artifact in TRITON_CACHE_DIR"
    print("COMPILE PASS: vbs32/merge_sort generated artifacts", len(artifacts), "->", artifacts[0])


def _check_pairs(scores, payload, out):
    import numpy as np
    from collections import Counter

    pairs = out.cpu().numpy().view(np.int32).reshape(-1, 2)
    values = pairs[:, 0].copy().view(np.float32)
    assert not np.isnan(values).any(), "unexpected NaN in sorted output"
    assert np.all(values[:-1] >= values[1:]), "not sorted descending"
    expected = Counter(zip(scores.view(np.int32).tolist(), payload.tolist()))
    assert Counter(map(tuple, pairs.tolist())) == expected, "score bits or payload changed"


def test_run():
    import numpy as np

    for n, stages in FULL_CASES:
        # Every legal run_size this N needs, over several score distributions.
        for pattern in SCORE_PATTERNS:
            scores, payload, out = _launch(n, stages, pattern)
            _check_pairs(scores, payload, out)
            np.testing.assert_array_equal(out.cpu().numpy()[::2], np.sort(scores)[::-1])
            print("RUN PASS: vbs32/merge_sort", n, "pairs,", stages, "stages,", pattern)
        # High-bit payloads must survive the primitive chain unchanged.
        scores, payload, out = _launch(n, stages, "random", high_bits=True)
        _check_pairs(scores, payload, out)
        print("RUN PASS: vbs32/merge_sort", n, "pairs, high-bit payload")


def main():
    do_ir, do_compile, do_run = get_stages()
    if do_ir:
        test_sort_exports()
        test_ir()
        test_validation()
    if do_compile:
        test_compile()
    if do_run:
        test_run()
    print("ALL PASS: vbs32/merge_sort", "ir" if do_ir else "", "compile" if do_compile else "", "run" if do_run else "")


if __name__ == "__main__":
    main()
