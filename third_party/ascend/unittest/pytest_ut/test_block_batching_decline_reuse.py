# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Reuse deterministic refusals without losing the JIT/bundle launch contract."""
from collections import namedtuple
from copy import deepcopy
from unittest.mock import Mock

import pytest
from test_block_batching_small_grid import host, jit_source, assign_npu  # noqa: F401


@pytest.fixture(params=["UNSUPPORTED_ADDRESS_EXPRESSION", "UNSUPPORTED_BATCH_OP"])
def declined(host, monkeypatch, request):
    selection = dict(
        selected_factor=1, candidates={"unmerged": dict(cv=False)}, compile_rejections=[],
        candidate_plan=dict(candidates=[dict(axis=-1, factor=f) for f in (2, 4)],
                            declines=[dict(axis=-1, factor=f, stage="ttir", reason=request.param) for f in (2, 4)]))

    def compile_bundle(base, ordinary, options, cache):
        base.metadata = namedtuple("Metadata", ["mix_mode"])("aiv")
        base.hash = "ordinary"
        base._init_handles = lambda: None
        base.run = lambda *a: host.events.append(("launch", False, a[:3], a[7:9]))
        report = dict(compile_status="DISABLED", requested_factor=1, applied_factor=1, reason="LOWEST_TTIR_SCORE")
        kernel = host.batching.BatchKernel(base, None, 1, report, [])
        kernel.block_auto_selection = deepcopy(selection)
        return kernel

    monkeypatch.setattr(host.backend, "prepare_block_candidate", compile_bundle)
    host.selection = selection
    return host


def test_auto_and_manual_declines_keep_separate_launch_records(declined, monkeypatch):
    # Each request returns its own diagnostic handle and shares the same F1.
    auto = declined.run((128, ))
    manual = declined.run((256, ), block_batching_factor=2)
    assert manual is not auto and manual.baseline is auto.baseline
    monkeypatch.setattr(declined.batching.BatchKernel, "select", Mock(side_effect=AssertionError("selected candidate")))
    assert declined.run((512, ), block_batching_factor=2, warmup=True) is auto.baseline
    assert declined.run((512, ), block_batching_factor="auto") is auto
    assert auto.last_launch["original_grid"] == (512, 1, 1)
    assert manual.last_launch["original_grid"] == (256, 1, 1)
    assert declined.run((1024, ), block_batching_factor=2) is manual
    assert manual.last_launch["original_grid"] == (1024, 1, 1)
    assert auto.last_launch["original_grid"] == (512, 1, 1)


@pytest.mark.parametrize("explicit_auto", [False, True])
def test_declined_bundle_reuses_binding_and_preserves_launch_interface(declined, monkeypatch, explicit_auto):
    env = declined
    options = dict(block_batching_factor="auto") if explicit_auto else {}
    first = env.run((128, ), **options)
    forbidden = Mock(side_effect=AssertionError("repeated auto preparation"))
    monkeypatch.setattr(env.batching, "_argument", forbidden)
    monkeypatch.setattr(env.batching.json, "dumps", forbidden)
    monkeypatch.setattr(env.fn, "_do_compile", forbidden)
    env.backend.prepare_block_compile_options.side_effect = forbidden
    knobs = env.namespace["knobs"].runtime
    knobs.launch_enter_hook, knobs.launch_exit_hook = object(), object()
    env.tensor.shape = (32768, )
    for grid in ((256, ), [256], Mock(return_value=(256, ))):
        env.events.clear()
        assert env.run(grid, **options) is (first.baseline if callable(grid) else first)
        assert env.events.count("bind") == 1
        assert ("launch", False, (256, 1, 1), (knobs.launch_enter_hook, knobs.launch_exit_hook)) in env.events
        assert first.last_launch["applied_factor"] == 1
        assert first.last_launch["original_grid"] == (256, 1, 1)
        assert first.block_auto_selection == env.selection
        if isinstance(grid, Mock):
            grid.assert_called_once()
    forbidden.assert_not_called()


@pytest.mark.parametrize("change", ["partial", "score", "resource", "failure", "cv", "empty", "compile"])
def test_all_f1_decisions_skip_repeated_preparation(declined, monkeypatch, change):
    selection = declined.selection
    plan = selection["candidate_plan"]
    if change == "partial":
        plan["declines"].pop()
    elif change == "score":
        plan["declines"] = []
    elif change == "resource":
        plan["declines"][0]["reason"] = "RESOURCE_LIMIT"
    elif change == "failure":
        selection["failure_kind"] = "Timeout"
    elif change == "cv":
        selection["candidates"]["unmerged"]["cv"] = True
    elif change == "empty":
        plan.update(candidates=[], declines=[])
    else:
        selection["compile_rejections"] = [dict(reason="OutOfResources")]
    first = declined.run((128, ))
    inspect = Mock(wraps=declined.batching._argument)
    monkeypatch.setattr(declined.batching, "_argument", inspect)
    assert declined.run((128, )) is first
    inspect.assert_not_called()


def test_specializations_devices_and_cleared_caches_analyze_again(declined, monkeypatch):
    env = declined
    first = env.run((128, ))
    inspect = Mock(wraps=env.batching._argument)
    monkeypatch.setattr(env.batching, "_argument", inspect)
    for options in (dict(enable_hivm_batch_matmul=True), dict(device=1)):
        inspect.reset_mock()
        assert env.run((128, ), **options) is not first
        assert inspect.call_count > 0
    bind = env.fn.device_caches[0][4]

    def changed_specialization(*args, **kwargs):
        bound, specs, options = bind(*args, **kwargs)
        return bound, [("*fp16", None), *specs[1:]], options

    env.fn.device_caches[0][4] = changed_specialization
    inspect.reset_mock()
    assert env.run((128, )) is not first
    assert inspect.call_count > 0
    env.fn.device_caches[0][0].clear()
    env.fn.device_caches[0][1].clear()
    inspect.reset_mock()
    assert env.run((128, )) is not first
    assert inspect.call_count > 0


def test_warmup_and_capture_keep_existing_lifecycle(declined, monkeypatch):
    env = declined
    baseline = env.run((128, ), warmup=True)
    assert not hasattr(baseline, "candidate")
    assert not any(isinstance(e, tuple) and e[0] == "launch" for e in env.events)
    first = env.run((128, ))
    assert first.baseline is baseline
    env.events.clear()
    assert env.run((128, ), warmup=True) is baseline
    assert not any(isinstance(e, tuple) and e[0] == "launch" for e in env.events)
    monkeypatch.setattr(env.batching, "_capture_state", lambda: True)
    assert env.run((128, )) is first
    assert first.last_launch["applied_factor"] == 1
