import json

import pytest

from triton.backends.ascend.compiler import _select_backend_resource_aware_factor


@pytest.mark.parametrize("protected,cliff,selected", [
    (False, False, 8),
    (True, False, 4),
    (True, True, 2),
])
def test_transpose_mode_and_factor_use_separate_orders(protected, cliff, selected):
    routes = {
        str(f): {"legal": True, "total_system_cycles": cost, "runtime_full_group_count": 1}
        for f, cost in [(2, 7), (4, 6), (8, 3)]
    }
    stages = {"all_simt_factor_routes": routes}
    if protected:
        stages["transpose_baseline_factor_cycles"] = {"2": 8, "4": 6, "8": 9}
    report = {
        "stage_model": stages,
        "selectable_candidates": ["all_simd", "all_simt_only"],
        "candidate_elapsed_costs": {"all_simd": 5, "all_simt_only": 6},
    }
    resources = {f: {"used_registers": 100, "stack_size_bytes": 0} for f in (2, 4, 8)}
    if cliff:
        resources[4] = {"used_registers": 50, "stack_size_bytes": 128}
    factor, feedback, encoded = _select_backend_resource_aware_factor(report, resources, 4)
    assert factor == selected
    assert feedback["post_backend_selected_candidate"] == "all_simt_only"
    assert json.loads(encoded)["effective_runtime_factor"] == selected
    if protected:
        assert feedback["transpose_mode_comparison_factor"] == 8
    if cliff:
        assert feedback["rejected_factors"] == [4]
