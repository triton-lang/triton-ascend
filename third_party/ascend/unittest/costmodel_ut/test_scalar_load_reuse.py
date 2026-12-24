"""Cost the first and subsequent reads of a compact two-column scalar table."""
import json

import pytest

from test_prefixscan_profile_migration import PROFILE

# The indexed vector load splits the source loop into stages. Only the two
# scalar loads before the conditional belong to the scalar_load stage.
TTIR = """
module {
  tt.func public @read_table(%table: !tt.ptr<i32>, %p: tensor<32x!tt.ptr<i32>>,
                             %src: tensor<32x!tt.ptr<f32>>, %dst: tensor<32x!tt.ptr<f32>>) {
    %n = arith.constant 512 : i32
    %gap = arith.constant GAP : i32
    %share = arith.constant SHARING : i32
    %pid = tt.get_program_id x : i32
    %step = tt.get_num_programs x : i32
    %second = tt.addptr %table, %gap : !tt.ptr<i32>, i32
    scf.for %task = %pid to %n step %step : i32 {
      %row = arith.divsi %task, %share : i32
      %pa = tt.addptr %table, %row : !tt.ptr<i32>, i32
      %a = tt.load %pa : !tt.ptr<i32>
      %pb = tt.addptr %second, %row : !tt.ptr<i32>, i32
      %b = tt.load %pb : !tt.ptr<i32>
      %ok = arith.cmpi slt, %a, %b : i32
      scf.if %ok {
        %idx = tt.load %p : tensor<32x!tt.ptr<i32>>
        %ptr = tt.addptr %src, %idx : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
        %v = tt.load %ptr : tensor<32x!tt.ptr<f32>>
        tt.store %dst, %v : tensor<32x!tt.ptr<f32>>
      }
    }
    tt.return
  }
}
"""


@pytest.mark.parametrize("gap,sharing,reuse", [(32, 16, True), (33, 16, False), (64, 8, False)])
def test_simd_scalar_load_fill(tmp_path, gap, sharing, reuse):
    from triton._C.libtriton import ascend, ir
    ctx = ir.context()
    ir.load_dialects(ctx)
    ascend.load_dialects(ctx)
    path = tmp_path / "table.mlir"
    path.write_text(TTIR.replace("GAP", str(gap)).replace("SHARING", str(sharing)))
    mod = ir.parse_mlir_module(str(path), ctx)
    pm = ir.pass_manager(ctx)
    ascend.passes.ttir.add_auto_blockify_v1(pm, 56, 1)
    cap = json.dumps({"physical_vector_core_count_hint": 56, "whole_kernel_superblock_factors": [1]})
    ascend.passes.ttir.add_select_simd_simt_costmodel(pm, "report", str(PROFILE), "Ascend950PR_9579", 4, True, True,
                                                      False, 1, 1, 512, "", cap, "")
    pm.run(mod, "scalar_load")
    report = json.loads(ascend.ir.get_string_attr(mod, "ascend.simt_costmodel.report_json"))["stage_model"]
    i, stage = next((i, s) for i, s in enumerate(report["logical_stages"]) if s["model"] == "scalar_load")
    simd = next(c for c in stage["implementations"] if c["implementation"]["mode"] == "simd")
    route = report["routes"]["all_simd"]["stages"][i]
    assert route["runtime_loop_iteration_count"] == 10
    fill = json.loads(PROFILE.read_text())["simd"]["stage_resources"]["scalar_memory"]["main_load_fill_system_cycles"]
    first = simd["total_system_cycles"]
    expected = first + 9 * (first - fill if reuse else first)
    assert route["logical_stage_system_cycles"] == pytest.approx(expected)
