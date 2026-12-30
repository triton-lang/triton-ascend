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

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from triton.backends.ascend.compiler import (
    NPUOptions,
    _compile_device_limit,
    _append_pure_simt_auto_blockify_options,
    _build_costmodel_analysis_ttir,
    _can_materialize_scope_superblock,
    _publish_route_transform_capability,
    _resolve_auto_blockify_v1_policy,
    _select_backend_resource_aware_factor,
    _selected_npuir_superblock_factor,
)

pytestmark = pytest.mark.backend("cpu")

SAFE_TTIR = "module { tt.func public @safe() { tt.return } }"
ATOMIC_TTIR = "module { tt.func public @atomic() { %0 = tt.atomic_rmw add } }"
CACHE_MODIFIER_TTIR = (
    'module { tt.func public @cached() { tt.store %ptr, %value {cacheModifier = 1 : i32} : tensor<8x!tt.ptr<f16>> } }')


@pytest.mark.parametrize(
    "env_enabled,option,expected,source",
    [
        (True, None, True, "TRITON_ALL_BLOCKS_PARALLEL"),
        (False, None, False, "TRITON_ALL_BLOCKS_PARALLEL"),
        (True, False, False, "option"),
        (False, True, True, "option"),
    ],
)
def test_auto_blockify_v1_enable_policy(env_enabled, option, expected, source):
    metadata = {}
    opt = SimpleNamespace(enable_auto_blockify=option)
    with patch("triton.backends.ascend.compiler._is_auto_map_parallel_blocks_enabled", return_value=env_enabled):
        assert _resolve_auto_blockify_v1_policy(SAFE_TTIR, metadata, opt) is expected
    assert metadata["auto_blockify_v1_enabled"] is expected
    assert metadata["auto_blockify_v1_selection_source"] == source


def test_auto_blockify_v1_blacklist_disables_both_implementations():
    metadata = {}
    opt = SimpleNamespace(enable_auto_blockify=None)
    with patch("triton.backends.ascend.compiler._is_auto_map_parallel_blocks_enabled", return_value=True), \
         patch("triton.backends.ascend.compiler._warn_auto_blockify_disabled") as warn:
        assert not _resolve_auto_blockify_v1_policy(ATOMIC_TTIR, metadata, opt)
    assert metadata["has_auto_blockify_blacklist_op"]
    warn.assert_called_once()


def test_auto_blockify_v1_explicit_blacklist_override_is_preserved():
    metadata = {"has_auto_blockify_blacklist_op": False}
    opt = SimpleNamespace(enable_auto_blockify=True)
    with patch("triton.backends.ascend.compiler._is_auto_map_parallel_blocks_enabled", return_value=False):
        assert _resolve_auto_blockify_v1_policy(ATOMIC_TTIR, metadata, opt)


def test_cache_modifier_does_not_disable_auto_blockify_v1():
    metadata = {}
    opt = SimpleNamespace(enable_auto_blockify=True)
    with patch("triton.backends.ascend.compiler._is_auto_map_parallel_blocks_enabled", return_value=False):
        assert _resolve_auto_blockify_v1_policy(CACHE_MODIFIER_TTIR, metadata, opt)
    assert not metadata["has_auto_blockify_blacklist_op"]


def test_device_limits_override_profile_for_analysis_and_compilation(monkeypatch):
    monkeypatch.delenv("TRITON_ASCEND_COMPILE_MODE", raising=False)
    monkeypatch.setenv("NPU_DEVICE_LIMIT", "8,16")
    torch = SimpleNamespace(npu=SimpleNamespace(is_available=lambda: True))
    with patch.dict("sys.modules", torch=torch), patch("triton.backends.ascend.compiler.NPUUtils") as utils:
        utils.return_value.get_device_properties.return_value = {"num_aicore": 8, "num_vectorcore": 16}
        opt = NPUOptions(arch="Ascend950PR_9579", compile_mode="simd_simt", auto_simt_scope_mode="auto")
        capability = json.loads(_publish_route_transform_capability({}, opt))
        assert capability["physical_aicore_count"] == 8
        assert capability["physical_vector_core_count"] == 16
        assert _compile_device_limit(opt) == (True, 8, 16)


def test_offline_device_limit_overrides_profile_core_counts(monkeypatch):
    monkeypatch.delenv("TRITON_ASCEND_COMPILE_MODE", raising=False)
    monkeypatch.setenv("NPU_DEVICE_LIMIT", "8,16")
    with patch.dict("sys.modules", torch=SimpleNamespace()):
        opt = NPUOptions(arch="Ascend950PR_9579", compile_mode="simd_simt", auto_simt_scope_mode="auto")
    capability = json.loads(_publish_route_transform_capability({}, opt))
    assert capability["physical_aicore_count"] == 8
    assert capability["physical_vector_core_count"] == 16
    assert _compile_device_limit(opt) == (True, 8, 16)
    # Without a limit the offline pair is the profile's SKU table entry.
    monkeypatch.delenv("NPU_DEVICE_LIMIT")
    with patch.dict("sys.modules", torch=SimpleNamespace()):
        nominal = NPUOptions(arch="Ascend950PR_9579", compile_mode="simd_simt", auto_simt_scope_mode="auto")
    assert nominal.costmodel_cores == (28, 56)
    assert _compile_device_limit(nominal) == (False, 28, 56)
    monkeypatch.setenv("NPU_DEVICE_LIMIT", "32,64")
    with pytest.raises(ValueError, match="NPU_DEVICE_LIMIT"):
        with patch.dict("sys.modules", torch=SimpleNamespace()):
            NPUOptions(arch="Ascend950PR_9579", compile_mode="simd_simt", auto_simt_scope_mode="auto")


def test_route_transform_groups_programs_after_axis_coalescing():
    metadata = {
        "ttir_layout_merge_applied": True,
        "ttir_layout_coalesce_factor": 4,
        "ttir_layout_coalesce_axis": 1,
        "ttir_layout_coalesce_grid_ceil_div": True,
        "auto_blockify_v1_requested": True,
        "auto_blockify_v1_enabled": True,
        "auto_blockify_v1_disable_reasons": [],
    }
    opt = SimpleNamespace(compile_on_910_95=True, num_warps=4, logical_program_grid=(3, 5, 1))
    capability = json.loads(_publish_route_transform_capability(metadata, opt))
    assert capability["layout_coalescing_applied"]
    assert capability["layout_coalescing_factor"] == 4
    assert capability["auto_blockify_v1_materializable"]
    assert capability["modeled_superblock_factors"] == [1, 2, 4, 8, 16, 32, 64]
    assert capability["whole_kernel_superblock_factors"] == [1, 2, 4, 8, 16]
    assert capability["scope_superblock_factors"] == [1, 2, 4]
    assert capability["source_logical_program_grid"] == [3, 5, 1]
    assert capability["logical_program_grid"] == [3, 2, 1]
    assert capability["source_logical_program_count"] == 15
    assert capability["logical_program_count"] == 6
    groups = capability["superblock_runtime_groups"]
    assert groups["4"] == {"full_group_count": 1, "tail_count": 2}
    assert groups["16"] == {"full_group_count": 0, "tail_count": 6}


@pytest.mark.parametrize(
    "num_warps,expected",
    [
        (1, [1, 2, 4, 8, 16, 32, 64]),
        (2, [1, 2, 4, 8, 16, 32]),
        (4, [1, 2, 4, 8, 16]),
        (8, [1, 2, 4, 8]),
        (16, [1, 2, 4]),
        (32, [1, 2]),
        (64, [1]),
    ],
)
def test_route_transform_capability_respects_warp_limit(num_warps, expected):
    metadata = {
        "auto_blockify_v1_enabled": True,
        "auto_blockify_v1_disable_reasons": [],
    }
    opt = SimpleNamespace(
        compile_on_910_95=True,
        num_warps=num_warps,
    )
    capability = __import__("json").loads(_publish_route_transform_capability(metadata, opt))
    assert "logical_program_grid" not in capability
    assert capability["logical_program_count"] == 0
    assert capability["whole_kernel_superblock_factors"] == expected
    assert capability["scope_superblock_factors"] == [factor for factor in expected if factor <= 4]


@pytest.mark.parametrize(
    "compile_on_910_95,num_warps,v1_materializable,expected",
    [
        (True, 1, True, True),
        (True, 4, True, True),
        (True, 4, False, False),
        (False, 4, True, False),
        (True, 0, True, False),
    ],
)
def test_scope_superblock_uses_npuir_abi_v2(compile_on_910_95, num_warps, v1_materializable, expected):
    opt = SimpleNamespace(compile_on_910_95=compile_on_910_95, num_warps=num_warps)
    assert _can_materialize_scope_superblock({}, opt, v1_materializable) is expected


@pytest.mark.parametrize(
    "metadata,option_factor,expected",
    [
        ({}, 2, 2),
        ({"auto_simt_scope_superblock_factor": 1}, 4, 4),
        ({
            "auto_simt_effective_kind": "mixed_simd_simt",
            "auto_simt_scope_superblock_factor": 2,
        }, 4, 1),
        ({
            "compile_mode": "simd_simt",
            "auto_simt_scope_superblock_factor": 4,
        }, 4, 1),
        ({
            "auto_simt_effective_kind": "all_simt_only",
            "auto_simt_superblock_factor": 4,
        }, 2, 4),
    ],
)
def test_selected_npuir_superblock_factor_respects_route_owner(metadata, option_factor, expected):
    opt = SimpleNamespace(superblock_factor=option_factor)
    assert _selected_npuir_superblock_factor(metadata, opt) == expected


@pytest.mark.parametrize("selected_factor", [32, 64])
@pytest.mark.parametrize(
    "ta_materializes,runtime_cap,expected_prefix",
    [
        (False, True, ["--enable-auto-blockify-loop"]),
        (True, True, []),
        (True, False, None),
    ],
)
def test_pure_simt_passes_selected_factor_to_bishengir(selected_factor, ta_materializes, runtime_cap, expected_prefix):
    options = []
    metadata = {
        "auto_blockify_v1_enabled": True,
        "auto_blockify_v1_runtime_cap": runtime_cap,
        "auto_simt_effective_kind": "all_simt_only",
        "auto_simt_superblock_factor": selected_factor,
    }
    opt = SimpleNamespace(
        enable_ta_auto_blockify_v1=ta_materializes,
        superblock_factor=1,
    )
    _append_pure_simt_auto_blockify_options(options, metadata, opt)
    expected = ([] if expected_prefix is None else [*expected_prefix, f"--super-block-factor={selected_factor}"])
    assert options == expected


def test_costmodel_analysis_view_materializes_v1_only_on_clone():
    metadata = {"auto_blockify_v1_enabled": True}
    original = SimpleNamespace(context=object())
    analysis = SimpleNamespace()
    with patch("triton.backends.ascend.compiler._parse_ttir_text", return_value=analysis) as parse, \
         patch("triton.backends.ascend.compiler._run_ta_simt_auto_blockify_v1", return_value=True) as run_v1:
        result = _build_costmodel_analysis_ttir(original, metadata, SimpleNamespace())
    parse.assert_called_once()
    run_v1.assert_called_once()
    assert run_v1.call_args.args[0] is analysis
    assert run_v1.call_args.kwargs["super_block_factor"] == 1
    assert metadata["auto_simt_costmodel_analysis_v1_materialized"]
    assert metadata["auto_simt_costmodel_analysis_ir"] == "post_auto_blockify_v1_f1_ttir"
    assert result == str(analysis)


def test_backend_reranking_refreshes_elapsed_breakdown():
    report = {
        "selected_route_elapsed_prediction": {
            "candidate": "all_simt_only",
            "scalar_prologue_system_cycles": 250.0,
            "scalar_epilogue_system_cycles": 250.0,
            "system_counter_frequency_mhz": 1000,
        },
        "stage_model": {
            "all_simt_factor_routes": {
                "1": {
                    "legal": True,
                    "total_system_cycles": 200.0,
                    "complete_kernel_system_cycles": 335.0,
                    "complete_fixed_system_cycles": 135.0,
                    "effective_kernel_launch_system_cycles": 120.0,
                    "scalar_boundary_model": "simulator_partition_of_fitted_scalar_budget",
                    "first_dispatch_system_cycles": 30.0,
                    "last_parent_start_offset_system_cycles": 10.0,
                    "scalar_prologue_system_cycles": 15.0,
                    "scalar_epilogue_system_cycles": 5.0,
                    "task_response_system_cycles": 60.0,
                    "global_load_completion_system_cycles": 10.0,
                    "runtime_argument_setup_system_cycles": 5.0,
                },
                "2": {"legal": True, "total_system_cycles": 150.0, "complete_kernel_system_cycles": 650.0},
            },
        },
    }
    factor, _, updated = _select_backend_resource_aware_factor(report, {1: {}, 2: {}}, 2)
    elapsed = json.loads(updated)["selected_route_elapsed_prediction"]

    assert factor == 1
    assert elapsed["effective_kernel_launch_system_cycles"] == 120.0
    assert elapsed["global_load_completion_system_cycles"] == 10.0
    assert elapsed["runtime_argument_setup_system_cycles"] == 5.0
    assert elapsed["fixed_system_cycles"] == 135.0
    assert elapsed["scalar_boundary_model"] == "simulator_partition_of_fitted_scalar_budget"
    assert elapsed["first_dispatch_system_cycles"] == 30.0
    assert elapsed["last_parent_start_offset_system_cycles"] == 10.0
    assert elapsed["scalar_prologue_system_cycles"] == 15.0
    assert elapsed["scalar_epilogue_system_cycles"] == 5.0
    assert elapsed["task_response_system_cycles"] == 60.0
    assert (elapsed["base_selection_score"] +
            elapsed["fixed_system_cycles"] == elapsed["predicted_system_counter_cycles"])


@pytest.mark.parametrize("programs,critical_offset,working_parents", [(97, 235, 49), (112, 275, 56)])
def test_v1_wave_uses_last_full_parent_start(tmp_path, programs, critical_offset, working_parents, monkeypatch):
    from triton._C.libtriton import ascend, ir
    from triton.backends.ascend.compiler import _costmodel_profiles_dir, _run_ta_auto_blockify_v1

    source = tmp_path / "input.ttir"
    source.write_text("""module {
      tt.func public @copy_tile(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
        %pid = tt.get_program_id x : i32
        %width = arith.constant 1024 : i32
        %base = arith.muli %pid, %width : i32
        %range = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
        %offset = tt.splat %base : i32 -> tensor<1024xi32>
        %index = arith.addi %range, %offset : tensor<1024xi32>
        %srcs = tt.splat %src : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
        %dsts = tt.splat %dst : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
        %in = tt.addptr %srcs, %index : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
        %out = tt.addptr %dsts, %index : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
        %v = tt.load %in : tensor<1024x!tt.ptr<f32>>
        tt.store %out, %v : tensor<1024x!tt.ptr<f32>>
        tt.return
      }
    }""")
    context = ir.context()
    ir.load_dialects(context)
    ascend.load_dialects(context)
    module = ir.parse_mlir_module(str(source), context)
    module.context = context
    profile = _costmodel_profiles_dir() / "simd_simt" / "ascend_950pr_simd_simt_v1.json"
    monkeypatch.delenv("TRITON_ASCEND_COMPILE_MODE", raising=False)
    with patch.dict("sys.modules", torch=SimpleNamespace()):
        opt = NPUOptions(arch="Ascend950PR_9579", compile_mode="simd_simt", auto_simt_scope_mode="report",
                         auto_simt_model_profile=str(profile))
    metadata = {}
    assert _run_ta_auto_blockify_v1(module, metadata, opt, super_block_factor=1)
    assert metadata["ta_auto_blockify_v1_physical_core_count"] == 56
    report = tmp_path / "report.jsonl"
    caps = json.dumps({"logical_program_grid": [programs, 1, 1]})
    pm = ir.pass_manager(context)
    ascend.passes.ttir.add_select_simd_simt_costmodel(pm, "report", str(profile), "Ascend950PR_9579", 4, True, False,
                                                      False, 1, 1, "", caps, str(report))
    pm.run(module, "critical_parent")
    route = json.loads(report.read_text().splitlines()[-1])["stage_model"]["routes"]["all_simd"]

    # With 97 tiles, only 48 parents get two tiles. With 112, all 56 do.
    assert route["runtime_physical_program_count"] == 56
    assert route["last_parent_start_offset_system_cycles"] == 275
    assert route["critical_parent_start_offset_system_cycles"] == critical_offset
    assert route["critical_parent_body_adjustment_system_cycles"] == 0
    assert route["parent_body_pressure_system_cycles"] == pytest.approx((working_parents - 1) * 1.997)
    assert route["scalar_prologue_system_cycles"] == 264
