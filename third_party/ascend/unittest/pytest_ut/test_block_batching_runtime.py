# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Runtime contracts at the compiler, cached guard, and submission boundaries."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from block_batching_test_utils import batching, arg, const, add, mul, pid, assign_npu  # noqa: F401


def access(root, write=False, **kwargs):
    entry = dict(root=root, write=write, volatile=False, device_address=False, bytes=4, shape=[], loops=[],
                 pointer_checks=[], mask=None, offset=mul(pid(0), const(4)))
    return dict(entry, **kwargs)


def guard_spec(*accesses):
    return dict(
        version=3, axis=0, accesses=list(accesses), plan_kind="unified", semantic_contract_version=4,
        memory_policy="disjoint_or_terminal_store", factor=2, terminal_read_ids=[],
        obligations=[dict(access_id=i, rule="SupportedEffect", proof="byte_domain") for i in range(len(accesses))])


def test_guard_keeps_intermediate_overflow_and_only_reads_live_arguments():
    overflow = mul(add(const(2**31 - 1, 32), const(1, 32), 32), const(0, 32))
    proof = batching.RuntimeGuard(guard_spec(access(0, offset=overflow)), 2)
    assert proof([0, 4096], (64, 1, 1), (1, )) == (False, "INDEX_OVERFLOW")
    safe = batching.RuntimeGuard(guard_spec(access(0, offset=add(const(2), const(3)))), 2)
    assert safe([object(), 4096], (64, 1, 1), (1, ))[0]
    assert safe([object(), 4096], (64, 1, 1), (1, ))[0]
    assert safe.evaluate.cache_info().hits == 1


def test_cached_proof_tracks_live_pointers_and_grid():
    offset = mul(add(mul(pid(0), const(8, 32), 32), ["coord", 0, 8, 32], 32), const(4))
    spec = guard_spec(*(access(i, bool(i), offset=offset, shape=[8]) for i in range(2)))
    proof = batching.RuntimeGuard(spec, 2)
    for ptr, size, reason in [(8192, 2, "PROVEN_AT_RUNTIME"), (4096, 2, "WRITE_ALIAS"), (4156, 2, "WRITE_ALIAS"),
                              (4160, 2, "PROVEN_AT_RUNTIME"), (4160, 3, "WRITE_ALIAS"), (8192, 2**29, "INDEX_OVERFLOW"),
                              (8192, 0, "EMPTY_GRID"), (0, 2, "INVALID_MEMORY_ARGUMENT"),
                              (8192, 2, "PROVEN_AT_RUNTIME")]:
        value = proof([4096, SimpleNamespace(data_ptr=lambda: ptr)], (size, 1, 1))
        assert value == (reason == "PROVEN_AT_RUNTIME", reason)
        assert value == batching.check_guard(spec, [4096, ptr], (size, 1, 1), 2)
    assert proof.evaluate.cache_info().hits == 1
    for i in range(100):
        assert proof([4096, 8192 + i], (2, 1, 1))[0]
    assert proof.evaluate.cache_info().currsize <= 64


def test_effects_are_bound_once_and_fail_closed(monkeypatch):
    spec = guard_spec(access(0, device_address=True, offset=None))
    spec["obligations"][0].update(rule="ReplicateEffect", proof="lane_correspondence")
    verify = Mock(wraps=batching._bind_guard)
    monkeypatch.setattr(batching, "_bind_guard", verify)
    evaluate = batching.RuntimeGuard(spec, 2)
    spec["obligations"][0]["proof"] = "invalid"
    assert evaluate([4096], (128, 1, 1))[0]
    assert evaluate([8192], (256, 1, 1))[0]
    assert evaluate([0], (128, 1, 1)) == (False, "INVALID_MEMORY_ARGUMENT")
    verify.assert_called_once()
    assert batching.check_guard(spec, [4096], (128, 1, 1), 2) == (False, "INVALID_EFFECT_PROOF")


@pytest.mark.parametrize("field,value", [("axis", True), ("factor", 4), ("version", 1), ("version", 2),
                                         ("obligations", []), ("semantic_contract_version", 3),
                                         ("plan_kind", "unverified"), ("require_same_fractal_bounds", True),
                                         ("terminal_read_ids", [1])])
def test_inconsistent_guard_never_authorizes_a_launch(field, value):
    spec = guard_spec(access(0), access(1, True))
    spec[field] = value
    assert not batching.check_guard(spec, [4096, 8192], (128, 1, 1), 2)[0]


@pytest.mark.parametrize("field,value", [("write", 1), ("bytes", True), ("bytes", 0), ("root", -1), ("loops", None),
                                         ("offset", ["missing", 32]), ("shape", [-1]),
                                         ("pointer_checks", [const(-4097)])])
def test_invalid_effects_fail_closed(field, value):
    spec = guard_spec(access(0, True))
    spec["accesses"][0][field] = value
    assert not batching.check_guard(spec, [4096], (128, 1, 1), 2)[0]


def test_masked_rows_tighten_the_span_without_hiding_a_collision():
    col = add(mul(pid(0), const(32)), ["coord", 1, 32, 32])
    row = ["coord", 0, 32, 32]
    offset = mul(add(mul(row, arg(2)), col), const(4))
    mask = ["slt", col, const(4095), 64]
    guard = batching.RuntimeGuard(
        guard_spec(access(0, True, offset=offset, mask=mask, shape=[32, 32]), access(1, offset=const(0))), 2)
    end = 4096 + 32 * 4095 * 4
    assert guard([4096, end, 4095], (128, 1, 1))[0]
    assert guard([4096, end - 1, 4095], (128, 1, 1)) == (False, "WRITE_ALIAS")
    assert guard([4096, end, 4094], (128, 1, 1)) == (False, "WRITE_OVERLAP")


def test_grid_strided_loop_requires_positive_step_and_disjoint_writes():
    loop = dict(id=0, bits=32, lower=pid(0), upper=arg(1, 32), step=arg(2, 32))
    proof = batching.RuntimeGuard(guard_spec(access(0, True, loops=[loop], offset=mul(["iv", 0, 32], const(4)))), 2)
    for step, ok in [(0, False), (8, True), (4, False), (8, True)]:
        assert proof([4096, 100, step], (8, 1, 1))[0] is ok


def test_mapping_guards_check_pointer_arithmetic_and_pitch():
    g = guard_spec(access(0, True))
    g["layout_checks"] = [
        dict(access_id=0, axis=0, factor=2, version=1, root=0, bytes=4, positive=[arg(1)], checks=[mul(pid(0), arg(1))],
             pointer_checks=[const(0), arg(2)])
    ]
    guard = batching.RuntimeGuard(g, 2)
    assert guard([4096, 1, -4096], (128, 1, 1))[0]
    assert not guard([4096, 0, 0], (128, 1, 1))[0]
    assert not guard([4096, 1, -4097], (128, 1, 1))[0]
    assert not guard([4096, 1 << 61, 0], (128, 1, 1))[0]


def test_cv_effect_proof_keeps_both_reduction_axes_and_padding():
    row, column = ['coord', 0, 32, 32], ['coord', 1, 32, 32]
    offset = [
        'addi', 64, ['muli', 64, ['pid', 0, 32], ['const', 4096, 64]],
        ['addi', 64, ['muli', 64, row, ['const', 128, 64]], ['muli', 64, column, ['const', 4, 64]]]
    ]
    accesses = [
        dict(root=i, bytes=4, write=bool(i), mask=None, offset=offset, shape=[32, 32], pointer_checks=[], loops=[],
             volatile=False, device_address=False) for i in range(2)
    ]
    accesses[0]['mask'] = ['slt', row, ['arg', 2, 32], 32]
    spec = guard_spec(*accesses)
    spec.update(
        require_same_fractal_bounds=True,
        cv_mask_contract=dict(version=1, inputs=[dict(access=0, operand=i, axes=[0, 1]) for i in range(2)],
                              outputs=[1]))
    for limit, expected in [(32, (True, 'PROVEN_AT_RUNTIME')), (31, (False, 'CV_BATCH_REDUCTION_MASK_NOT_PROVEN')),
                            (24, (False, 'CV_BATCH_PADDING_NOT_PROVEN'))]:
        assert batching.check_guard(spec, [1 << 20, 1 << 30, limit], (2, 1, 1), 2) == expected
    spec['obligations'][1]['rule'] = 'ShareInvariantLoad'
    assert batching.check_guard(spec, [1 << 20, 1 << 30, 32], (2, 1, 1), 2) == (False, 'INVALID_EFFECT_PROOF')


@pytest.fixture
def bundle(monkeypatch):
    import triton.runtime
    device = SimpleNamespace(utils=SimpleNamespace(get_aivector_core_num=lambda: 56))
    monkeypatch.setattr(triton.runtime, "driver", SimpleNamespace(active=device))
    monkeypatch.setattr(batching, "_capture_state", lambda: False)
    monkeypatch.delenv("TA_BLOCK_BATCHING_CORE_FLOOR", raising=False)

    def make(cv=False):

        def kernel(role):
            return SimpleNamespace(run=Mock(), launch_metadata=Mock(return_value=role + "-meta"),
                                   packed_metadata=role + "-packed", function=role, hash=role)

        report = dict(guard=guard_spec(access(0), access(1, True)), selected_axis=0,
                      cv_mode="independent_batch_v1" if cv else "disabled")
        return batching.BatchKernel(kernel("F1"), kernel("F2"), 2, report, [0, 2])

    return make


def launch(h, n=128, out=8192):
    h.run(n, 1, 1, "stream", None, None, None, "enter", "exit", 4096, object(), out)


@pytest.mark.parametrize("cv", [True, False])
def test_selection_precedes_single_submission_and_keeps_live_diagnostics(bundle, cv, monkeypatch):
    h = bundle(cv)
    assert h.last_launch == dict(runtime_status="NOT_LAUNCHED")
    launch(h)
    h.candidate.run.assert_called_once_with(128, 1, 1, "stream", "F2", "F2-packed", "F2-meta", "enter", "exit", 4096,
                                            h.candidate.run.call_args.args[-2], 8192)
    h.baseline.run.assert_not_called()
    h.block_batching.clear()
    h.last_launch["applied_factor"] = 4
    assert h.last_launch["batch_grid"] == (64, 1, 1)
    launch(h, out=4096)
    assert h.last_launch["reason"] == "WRITE_ALIAS"
    assert h.baseline.run.call_args.args[4:7] == ("F1", "F1-packed", "F1-meta")
    launch(h, n=56)
    assert h.last_launch["applied_factor"] == 1
    launch(h, n=64)
    assert h.last_launch["applied_factor"] == (2 if cv else 1)
    launch(h, n=129)
    assert h.last_launch["applied_factor"] == (1 if cv else 2)
    launch(h)
    assert h.last_launch["applied_factor"] == 2
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(lambda: h.last_launch).result() == dict(runtime_status="NOT_LAUNCHED")
        pool.submit(launch, h, 0).result()
    assert h.last_launch["applied_factor"] == 2
    monkeypatch.setattr(batching, "_capture_state", lambda: True)
    launch(h)
    assert h.last_launch["reason"] == "CAPTURE_BASELINE"


def test_submission_failure_never_replays_or_replaces_last_success(bundle):
    h = bundle()
    launch(h, n=0)
    h.candidate.run.side_effect = RuntimeError("already submitted")
    with pytest.raises(RuntimeError, match="already submitted"):
        launch(h)
    h.candidate.run.assert_called_once()
    h.baseline.run.assert_not_called()
    assert h.last_launch["reason"] == "EMPTY_GRID"


def test_declined_kernel_does_not_probe_device_or_mutable_report(monkeypatch):
    h = batching.BatchKernel(object(), None, 1, dict(reason="DECLINED"), [])
    h.block_batching.clear()
    monkeypatch.setattr(batching, "_capture_state", Mock(side_effect=AssertionError))
    assert h.select((128, 1, 1), ()) == (h.baseline, "DECLINED")


def test_projection_drops_unused_scalar_and_retries_after_internal_errors(monkeypatch):
    spec = guard_spec(access(0, offset=arg(1)))
    spec["obligations"][0].update(rule="ReplicateEffect", proof="lane_correspondence")
    guard = batching.RuntimeGuard(spec, 2)
    proof = Mock(side_effect=[ValueError("unexpected failure"), (True, "PROVEN_AT_RUNTIME")])
    monkeypatch.setattr(batching, "_prove", proof)
    with pytest.raises(ValueError, match="unexpected failure"):
        guard([4096, 10], (128, 1, 1))
    assert guard.evaluate.cache_info().currsize == 0
    assert guard([4096, 20], (128, 1, 1))[0]
    assert guard([4096, object()], (128, 1, 1))[0]
    assert proof.call_count == 2
    assert guard.evaluate.cache_info().hits == 1


@pytest.mark.parametrize("source", ["arg", "pid", "grid"])
def test_direct_bounds_match_full_proof_without_reading_addresses(source):
    offset = mul([source, 1 if source == "arg" else 0, 32], const(128, 32), 32)
    spec = guard_spec(access(0, offset=offset))
    rule = batching.RuntimeGuard(spec, 2, ("*fp32", "i32"))
    assert rule.direct and not hasattr(rule, "evaluate")
    for v in (1, 4096, 16777215, 16777216, 16777217):
        grid = (128 if source == "arg" else v, 1, 1)
        expected = batching.check_guard(spec, [8192, v], grid, 2)
        assert rule([object(), v], grid, (0, 1)) == expected


def test_static_guard_and_mixed_rules():
    spec = guard_spec(access(0, offset=add(const(1), const(2))))
    fixed = batching.RuntimeGuard(spec, 2, ("*fp32", ))
    assert fixed.direct == () and not hasattr(fixed, "evaluate")
    assert fixed([], (64, 1, 1))[0]
    two = guard_spec(access(0, offset=arg(1)), access(0, offset=arg(2)))
    assert batching.RuntimeGuard(two, 2, ("*fp32", "i32", "i32")).direct is None
    alias = guard_spec(access(0), access(1, True))
    assert batching.RuntimeGuard(alias, 2, ("*fp32", "*fp32")).direct is None


def test_constant_refusal_does_not_remove_a_sibling_factor():
    overflow = add(const(2**31 - 1, 32), const(1, 32), 32)
    bad = guard_spec(access(0, offset=mul(overflow, const(0, 32), 32)))
    assert batching.static_refusal(bad, 2) == "INDEX_OVERFLOW"
    assert bad["accesses"][0]["offset"][0] == "muli"
    dynamic = guard_spec(access(0, offset=mul(arg(1, 32), const(128, 32), 32)))
    assert batching.static_refusal(dynamic, 2) is None


def test_scalar_negative_endpoints_and_fallback_are_equivalent():
    spec = guard_spec(access(0, offset=mul(arg(1), const(3, 32), 32)))
    direct = batching.RuntimeGuard(spec, 2, ("*fp32", "i64"))
    assert direct.direct and not hasattr(direct, "evaluate")
    for n in (-715827883, -715827882, 0, 715827882, 715827883):
        answer = batching.check_guard(spec, [1 << 36, n], (128, 1, 1), 2)
        assert direct([None, n], (128, 1, 1)) == answer


def test_one_integer_rules_read_once_and_match_independent_checks(monkeypatch):
    spec = guard_spec(access(0, offset=arg(1, 32)))
    source = ("arg", 1)
    checks = ((source, 1, 4096, 1), (source, -4096, 8192, 128))
    guard = batching.RuntimeGuard(spec, 2, ("*fp32", "i32"), checks=checks)
    assert guard.direct and not hasattr(guard, "evaluate")
    monkeypatch.setattr(batching, "_prove", Mock(side_effect=AssertionError))
    for n in (0, 1, 127, 128, 129, 4096, 4097, 4224, 256):
        getter = Mock(return_value=n)
        args = type("Args", (), {"__getitem__": getter})()
        assert guard(args, (128, 1, 1), (1, 3))[0] == (1 <= n <= 4096 and n % 128 == 0)
        getter.assert_called_once_with(3)
    assert not guard([None, True], (128, 1, 1))[0]
    equal = batching.RuntimeGuard(spec, 2, ("*fp32", "i32"), checks=((source, 128, 128, 1), ))
    assert [equal([None, n], (128, 1, 1))[0] for n in (127, 128, 129)] == [False, True, False]


def test_mixed_grid_and_scalar_rules_share_one_proof(monkeypatch):
    spec = guard_spec(access(0, offset=arg(1, 32)))
    guard = batching.RuntimeGuard(spec, 2, ("*fp32", "i32"), checks=((("grid", 0), 1, 4096, 128), ))
    assert guard.direct is None
    for n, g, ok in ((128, 128, True), (128, 129, False), (128, 129, False), (127, 128, True), (128, 128, True)):
        assert guard([4096, n], (g, 1, 1))[0] is ok
    assert guard.evaluate.cache_info().hits == 2


def test_unmasked_linear_store_preserves_three_axes_and_shift_overflow():

    def wide(op, i):
        return ["extsi", 64, [op, i, 32], 32]

    linear = add(wide("pid", 0), mul(wide("grid", 0), add(wide("pid", 1), mul(wide("grid", 1), wide("pid", 2)))))
    shift = ["extsi", 64, mul(arg(1, 32), const(128, 32), 32), 32]
    for index in (linear, add(linear, shift)):
        offset = add(const(0), mul(index, const(4)))
        spec = guard_spec(access(0, True, offset=offset, pointer_checks=[offset]))
        rule = batching.RuntimeGuard(spec, 2, ("*i32", "i32"))
        assert rule.direct is not None and bool(rule.direct) == (index is not linear)
        assert not hasattr(rule, "evaluate")
        for dims in ((128, 2, 3), (1024, 3, 1), (1 << 30, 2, 2)):
            for n in (0, 128, 16777215, 16777216):
                expected = batching.check_guard(spec, [4096, n], dims, 2)
                assert rule([object(), n], dims) == expected
        # (x + gx*y) + x overlaps when gx is even and y advances by one.
        varying = add(linear, ["extsi", 64, mul(pid(0), const(1, 32), 32), 32])
        shifted = mul(varying, const(4))
        unsafe = guard_spec(access(0, True, offset=shifted, pointer_checks=[shifted]))
        proof = batching.RuntimeGuard(unsafe, 2, ("*i32", ))
        assert proof.direct is None
        assert proof([4096], (128, 2, 1)) == (False, "WRITE_OVERLAP")
        for change in (dict(mask=["unknown"]), dict(pointer_checks=[const(-8192)]),
                       dict(offset=mul(pid(0), const(4)), pointer_checks=[])):
            mixed = guard_spec(dict(spec["accesses"][0], **change))
            assert batching.RuntimeGuard(mixed, 2, ("*i32", "i32")).direct is None


def test_intermediate_i32_multiplication_is_not_elided():
    yz = add(pid(1), mul(["grid", 1, 32], pid(2), 32), 32)
    offset = add(mul(pid(0), const(4)), mul(mul(["grid", 0, 32], yz, 32), const(4)))
    rule = batching.RuntimeGuard(guard_spec(access(0, True, offset=offset)), 2, ("*i32", ))
    assert rule.direct is None
    assert rule([4096], (1 << 30, 2, 1))[0]
    assert rule([4096], (1 << 30, 3, 1)) == (False, "INDEX_OVERFLOW")


def test_cache_eviction_and_retry_never_retain_arguments():
    from weakref import ref
    import gc

    class Argument:

        def data_ptr(self):
            return 4096

    arg0 = Argument()
    weak = ref(arg0)
    proof = batching.RuntimeGuard(guard_spec(access(0), access(1, True)), 2)
    grid = (128, 1, 1)
    for p in (4096, 8192, 4096, 8192):
        assert proof([arg0, p], grid)[0] == (p == 8192)
    assert proof.evaluate.cache_info().hits == 2
    for p in range(10000, 10064):
        assert proof([arg0, p], grid)[0]
    assert not proof([arg0, 4096], grid)[0]
    assert proof.evaluate.cache_info().misses == 67
    ptr = Mock(side_effect=[ValueError("not ready"), 8192])
    other = SimpleNamespace(data_ptr=ptr)
    assert not proof([arg0, other], grid)[0]
    assert proof.evaluate.cache_info().misses == 67
    assert proof([arg0, other], grid)[0]
    # Release the test double and its exception traceback. Keep the proof cache alive.
    del arg0, other, ptr
    gc.collect()
    assert weak() is None


def test_concurrent_proofs_cannot_overwrite_another_threads_selection(bundle):
    from threading import Barrier
    gate = Barrier(2)
    handle = bundle()

    def submit(address):
        gate.wait(5)
        launch(handle, out=address)
        gate.wait(5)
        return handle.last_launch["applied_factor"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(submit, [4096, 8192])) == [1, 2]
    assert handle.baseline.run.call_count == handle.candidate.run.call_count == 1
    assert handle.last_launch == dict(runtime_status="NOT_LAUNCHED")


def test_malformed_live_expression_fails_during_binding():
    for invalid in (["missing", 32], ["arg", -1, 32], ["pid", 4, 32], ["muli", 16, pid(0), const(4)]):
        bad = guard_spec(access(0, True, offset=invalid))
        with pytest.raises(batching.BatchCompileError):
            batching.BatchKernel(object(), object(), 2, dict(guard=bad, selected_axis=0), [0])
