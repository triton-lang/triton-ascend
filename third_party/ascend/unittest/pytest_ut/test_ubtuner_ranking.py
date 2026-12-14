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

from types import SimpleNamespace

import pytest
from triton.backends.ascend.runtime import ubtuner as ubtuner_mod

pytestmark = pytest.mark.backend("native")


@pytest.fixture(scope="module", autouse=True)
def assign_npu():
    """Override pytest_ut/conftest.py's xdist/NPU fixture for these host-only tests."""
    yield


def _make_fake_kernel(ub_bits_by_option):
    state = {"last_opt": None}

    class _FakeKernel:

        def run(self, *args, **kwargs):
            matched = None
            for opt, ub_key in ubtuner_mod.UB_TO_NPU_OPTION_MAP.items():
                if ub_key in kwargs:
                    val = kwargs[ub_key]
                    matched = opt if isinstance(val, bool) else f"{opt}#{val}"
            state["last_opt"] = matched
            ub_bits = ub_bits_by_option.get(matched, 0)
            return SimpleNamespace(metadata=SimpleNamespace(_asdict=lambda: {"required_ub_bits": ub_bits}))

    return _FakeKernel(), state


def test_run_mode_prefers_higher_benefit_to_cost_ratio(monkeypatch):
    # Non-monotonic tradeoff so neither cost-only nor time-only sorting can pass:
    #   auto_multi_buffer:             cost=2000, time=0.5ms -> benefit=2.0, ratio=1.0e-3 (#1)
    #   vf_fusion_mode#max-parallel:   cost=1000, time=2.0ms -> benefit=0.5, ratio=5.0e-4 (#2)
    #   vf_fusion_mode#ub-aware-op:    cost=4000, time=1.0ms -> benefit=1.0, ratio=2.5e-4 (#3)
    profiles = {
        "auto_multi_buffer": (2000, 0.5),
        "vf_fusion_mode#max-parallel": (1000, 2.0),
        "vf_fusion_mode#ub-aware-op": (4000, 1.0),
    }
    fake_kernel, state = _make_fake_kernel({k: v[0] for k, v in profiles.items()})

    def _fake_do_bench_npu(bench_fn, clear_l2_cache=False):
        bench_fn()
        return profiles[state["last_opt"]][1]

    import triton.backends.ascend.testing as testing_mod

    monkeypatch.setattr(testing_mod, "do_bench_npu", _fake_do_bench_npu)

    benefit_cost = ubtuner_mod.run_mode_get_benefit_cost(
        ["auto_multi_buffer", "vf_fusion_mode"],
        fake_kernel,
        (),
        {},
    )

    assert benefit_cost["auto_multi_buffer"]["benefit"] == pytest.approx(2.0)
    assert benefit_cost["vf_fusion_mode#max-parallel"]["benefit"] == pytest.approx(0.5)
    assert benefit_cost["vf_fusion_mode#ub-aware-op"]["benefit"] == pytest.approx(1.0)

    sorted_opts = ubtuner_mod._build_sorted_option_list(
        benefit_cost,
        ["auto_multi_buffer", "vf_fusion_mode"],
    )
    assert [(opt, val) for _, val, opt, _ in sorted_opts] == [
        ("auto_multi_buffer", True),
        ("vf_fusion_mode", "max-parallel"),
        ("vf_fusion_mode", "ub-aware-op"),
    ]
    assert [ratio for _, _, _, ratio in sorted_opts] == pytest.approx([1.0e-3, 5.0e-4, 2.5e-4])

    tried = []

    def _fake_try_compile_option(option, current_config, linalg_ir, metadata, npu_options, try_value):
        tried.append((option, try_value))
        return False, "UB overflow"

    monkeypatch.setattr(ubtuner_mod, "_try_compile_option", _fake_try_compile_option)
    ubtuner_mod.greedy_optimize(
        benefit_cost,
        ["auto_multi_buffer", "vf_fusion_mode"],
        "linalg_ir",
        {},
        None,
    )
    assert tried == [
        ("auto_multi_buffer", True),
        ("vf_fusion_mode", "max-parallel"),
        ("vf_fusion_mode", "ub-aware-op"),
    ]


def test_run_mode_zero_ub_cost_uses_max_cost_guard(monkeypatch):
    profiles = {
        "auto_multi_buffer": (0, 2.0),
        "vf_fusion_mode#max-parallel": (1000, 0.5),
        "vf_fusion_mode#ub-aware-op": (0, 1e-10),
    }
    fake_kernel, state = _make_fake_kernel({k: v[0] for k, v in profiles.items()})

    def _fake_do_bench_npu(bench_fn, clear_l2_cache=False):
        bench_fn()
        return profiles[state["last_opt"]][1]

    import triton.backends.ascend.testing as testing_mod

    monkeypatch.setattr(testing_mod, "do_bench_npu", _fake_do_bench_npu)

    benefit_cost = ubtuner_mod.run_mode_get_benefit_cost(
        ["auto_multi_buffer", "vf_fusion_mode"],
        fake_kernel,
        (),
        {},
    )
    sorted_opts = ubtuner_mod._build_sorted_option_list(
        benefit_cost,
        ["auto_multi_buffer", "vf_fusion_mode"],
    )
    assert [(opt, val) for _, val, opt, _ in sorted_opts] == [
        ("vf_fusion_mode", "ub-aware-op"),
        ("auto_multi_buffer", True),
        ("vf_fusion_mode", "max-parallel"),
    ]
    assert [ratio for _, _, _, ratio in sorted_opts] == pytest.approx([1e10, 0.5, 0.002])


@pytest.mark.parametrize("bad_time", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_run_mode_rejects_invalid_benchmark_time(monkeypatch, bad_time):
    profiles = {
        "auto_multi_buffer": (1000, bad_time),
        "vf_fusion_mode#max-parallel": (2000, 2.0),
        "vf_fusion_mode#ub-aware-op": (1000, 1.0),
    }
    fake_kernel, state = _make_fake_kernel({k: v[0] for k, v in profiles.items()})

    def _fake_do_bench_npu(bench_fn, clear_l2_cache=False):
        bench_fn()
        return profiles[state["last_opt"]][1]

    import triton.backends.ascend.testing as testing_mod

    monkeypatch.setattr(testing_mod, "do_bench_npu", _fake_do_bench_npu)

    with pytest.raises(RuntimeError, match="Invalid benchmark time"):
        ubtuner_mod._measure_option_cost_onboard(fake_kernel, (), {}, "auto_multi_buffer", True)

    benefit_cost = ubtuner_mod.run_mode_get_benefit_cost(
        ["auto_multi_buffer", "vf_fusion_mode"],
        fake_kernel,
        (),
        {},
    )
    assert benefit_cost["auto_multi_buffer"] == {"cost": 0, "benefit": -1e100}

    sorted_opts = ubtuner_mod._build_sorted_option_list(
        benefit_cost,
        ["auto_multi_buffer", "vf_fusion_mode"],
    )
    assert [(opt, val) for _, val, opt, _ in sorted_opts] == [
        ("vf_fusion_mode", "ub-aware-op"),
        ("vf_fusion_mode", "max-parallel"),
        ("auto_multi_buffer", True),
    ]


def test_compile_mode_default_ranking_unchanged():
    fake_kernel, _ = _make_fake_kernel({})
    tuner = ubtuner_mod.UBTuner(fake_kernel)
    benefit_cost = tuner._get_benefit_cost(
        "compile",
        ["auto_multi_buffer", "vf_fusion_mode"],
        (),
        {},
        None,
    )
    sorted_opts = ubtuner_mod._build_sorted_option_list(
        benefit_cost,
        ["auto_multi_buffer", "vf_fusion_mode"],
    )
    assert [key for key, *_ in sorted_opts] == [
        "vf_fusion_mode#max-parallel",
        "vf_fusion_mode#ub-aware-op",
        "auto_multi_buffer",
    ]
    assert [ratio for _, _, _, ratio in sorted_opts] == pytest.approx([2.0 / 3.0, 0.5, 1.5 / 8.0])
