"""Functional coverage of direct comparisons against a prepared Vector limit."""
from functools import partial
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from test_block_batching_small_grid import host, jit_source, assign_npu  # noqa: F401


def direct(host, cores=56):
    tail = lambda *a, **k: host.namespace["_run_jit_tail"](host.fn, *a, **k)
    fallback = partial(host.batching.get_launch_handler().run, host.fn, backend=host.backend, jit_tail=tail)
    return host.batching._bind_small_grid_launch(tail, fallback, cores)


@pytest.mark.parametrize("grid", [(1, ), (28, ), (56, ), (28, 1, 1), (2, 7, 4)])
@pytest.mark.parametrize("explicit_auto", [False, True])
@pytest.mark.skip(
    reason="1221 sync leftover: packaged JIT fixture does not inject add_stages_inspection_hook from current jit.py")
def test_new_small_grid_needs_no_policy_cache_or_device_query(host, monkeypatch, grid, explicit_auto):
    run = direct(host)
    forbidden = Mock(side_effect=AssertionError("small-grid policy repeated"))
    monkeypatch.setattr(host.batching, "_prepare_launch", forbidden)
    monkeypatch.setattr(host.batching.os, "getenv", forbidden)
    monkeypatch.setattr(sys.modules[host.batching.__package__ + ".reuse.config"], "enabled", forbidden)
    host.properties.side_effect = forbidden
    opts = {"block_batching_factor": "auto"} if explicit_auto else {}
    first = run((host.tensor, 4096), opts, grid, False, 0, 42)
    assert first.function is False
    assert run((host.tensor, 4096), opts, grid, False, 0, 42) is first
    assert not any(isinstance(k, tuple) and k[0] == "block_auto_plain_grid" for k in host.fn.device_caches[0][1])
    forbidden.assert_not_called()


@pytest.mark.skip(
    reason="1221 sync leftover: packaged JIT fixture does not inject add_stages_inspection_hook from current jit.py")
def test_boundary_grid_switch_and_changed_options(host):
    run = direct(host)
    for grid in ((28, ), (57, ), (56, ), (256, ), (2, 7, 4)):
        result = run((host.tensor, 4096), {}, grid, False, 0, 42)
        assert result.function is False
    base = run((host.tensor, 4096), {}, (28, ), False, 0, 42)
    changed = run((host.tensor, 4096), {"enable_hivm_batch_matmul": True}, (28, ), False, 0, 42)
    assert changed is not base


@pytest.mark.parametrize("grid", [(), (-1, ), (True, ), (1.0, ), (2147483648, ), (1, 1, 1, 1), ([1], )])
def test_invalid_or_unsupported_grid_retains_fallback(host, monkeypatch, grid):
    handler = host.batching.get_launch_handler()
    called = Mock(return_value="validated by original path")
    monkeypatch.setattr(handler, "run", called)
    run = direct(host)
    assert run((), {}, grid, False, 0, 42) == "validated by original path"
    called.assert_called_once()


@pytest.mark.parametrize("grid", [(0, ), (0, 1), (4, 0, 2)])
@pytest.mark.parametrize("explicit_auto", [False, True])
@pytest.mark.skip(
    reason="1221 sync leftover: packaged JIT fixture does not inject add_stages_inspection_hook from current jit.py")
def test_empty_grid_skips_policy_before_and_after_binding(host, monkeypatch, grid, explicit_auto):
    options = dict(block_batching_factor="auto") if explicit_auto else {}
    forbidden = Mock(side_effect=AssertionError("empty grid entered automatic preparation"))
    monkeypatch.setattr(host.batching, "_prepare_launch", forbidden)
    monkeypatch.setattr(host.batching.get_launch_handler(), "run", forbidden)
    # The first launch of a kernel reaches the handler before it is bound.
    first = host.run(grid, **options)
    assert first.function is False
    assert ("launch", False, (*grid, *((1, ) * (3 - len(grid))))) in host.events
    # A device whose launcher is already bound to the small-grid policy.
    primed = host.run((28, ), device=1, **options)
    host.events.clear()
    host.properties.side_effect = forbidden
    assert host.run(grid, device=1, **options) is primed
    assert ("launch", False, (*grid, *((1, ) * (3 - len(grid))))) in host.events
    assert host.events.count("bind") == 1
    forbidden.assert_not_called()


@pytest.mark.parametrize("factor", [2, 4, 64])
def test_manual_factor_retains_fallback(host, monkeypatch, factor):
    handler = host.batching.get_launch_handler()
    called = Mock(return_value="manual")
    monkeypatch.setattr(handler, "run", called)
    assert direct(host)((), {"block_batching_factor": factor}, (28, ), False, 0, 42) == "manual"
    called.assert_called_once()


def test_reuse_and_argument_name_conflict_retain_original_owner(host, monkeypatch):
    handler = host.batching.get_launch_handler()
    called = Mock(return_value="original")
    monkeypatch.setattr(handler, "run", called)
    config = sys.modules[host.batching.__package__ + ".reuse.config"]
    monkeypatch.setattr(config, "enabled", lambda: True)
    assert host.run((28, )) == "original"
    monkeypatch.setattr(config, "enabled", lambda: False)
    host.fn.arg_names.append("block_batching_factor")
    assert host.run((28, ), device=1, block_batching_factor=1) == "original"
    assert called.call_count == 2


@pytest.mark.skip(
    reason="1221 sync leftover: packaged JIT fixture does not inject add_stages_inspection_hook from current jit.py")
def test_callable_grid_once_and_list_mutation(host):
    run = direct(host)
    grid = Mock(return_value=(28, ))
    assert run((host.tensor, 4096), {}, grid, False, 0, 42).function is False
    grid.assert_called_once()
    values = [28]
    assert run((host.tensor, 4096), {}, values, False, 0, 42).function is False
    values[0] = 256
    assert run((host.tensor, 4096), {}, values, False, 0, 42).function is False


@pytest.mark.skip(
    reason="1221 sync leftover: packaged JIT fixture does not inject add_stages_inspection_hook from current jit.py")
def test_warmup_and_capture_and_launch_failure(host, monkeypatch):
    run = direct(host)
    kernel = run((host.tensor, 4096), {}, (28, ), True, 0, 42)
    assert not any(isinstance(e, tuple) and e[0] == "launch" for e in host.events)
    monkeypatch.setattr(host.batching, "_capture_state", lambda: True)
    assert run((host.tensor, 4096), {}, (28, ), False, 0, 42) is kernel
    kernel.run = Mock(side_effect=TypeError("launch failed"))
    with pytest.raises(TypeError, match="launch failed"):
        run((host.tensor, 4096), {}, (28, ), False, 0, 42)
    kernel.run.assert_called_once()


@pytest.mark.skip(
    reason="1221 sync leftover: packaged JIT fixture does not inject add_stages_inspection_hook from current jit.py")
def test_initialized_runner_accepts_unseen_small_grids_without_queries(host, monkeypatch):
    host.run((28, ))
    forbidden = Mock(side_effect=AssertionError("repeated policy work for a new grid"))
    monkeypatch.setattr(host.batching, "_prepare_launch", forbidden)
    monkeypatch.setattr(host.batching, "_capture_state", forbidden)
    monkeypatch.setattr(host.batching.os, "getenv", forbidden)
    monkeypatch.setattr(host.batching.math, "prod", forbidden)
    host.properties.side_effect = forbidden
    for grid in ((55, ), (56, ), (2, 7, 4), (7, 4)):
        assert host.run(grid).function is False
    forbidden.assert_not_called()


@pytest.mark.skip(
    reason="1221 sync leftover: packaged JIT fixture does not inject add_stages_inspection_hook from current jit.py")
def test_cleared_key_cache_rebinds_before_explicit_f1_repopulates_it(host, monkeypatch):
    assert host.run((28, )).function is False
    host.fn.device_caches[0][1].clear()
    host.fn.device_caches[0][0].clear()
    monkeypatch.setenv("NPU_DEVICE_LIMIT", "8,16")
    host.properties.return_value = dict(num_aicore=8, num_vectorcore=16)
    host.run((28, ), block_batching_factor=1)
    assert host.run((28, )).function is True
    assert host.properties.call_count == 2
