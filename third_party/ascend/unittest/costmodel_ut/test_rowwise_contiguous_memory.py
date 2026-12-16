"""Check memory and reduction costs in rowwise reductions."""
import pytest

from test_prefixscan_profile_migration import evaluate


def row_module(paired):
    pair = """
        %other = arith.cmpi sge, %rows, %cut : tensor<32xi32>
        %n = tt.expand_dims %other {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
        %rest = tt.broadcast %n : tensor<32x1xi1> -> tensor<32x64xi1>
        %c = tt.load %bptr, %rest, %zero : tensor<32x64x!tt.ptr<f16>>
        %both = arith.addf %b, %c : tensor<32x64xf16>
"""
    rhs = "%both" if paired else "%b"
    return f"""module {{
  tt.func public @kernel(%x: !tt.ptr<f16>, %y: !tt.ptr<f16>, %start: i32, %cond: i1) {{
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c7 = arith.constant 7 : i32
    scf.for %pid = %c0 to %c7 step %c1 : i32 {{
      scf.if %cond {{
        %rows = tt.make_range {{end = 32 : i32, start = 0 : i32}} : tensor<32xi32>
        %cols = tt.make_range {{end = 64 : i32, start = 0 : i32}} : tensor<64xi32>
        %col = tt.expand_dims %cols {{axis = 0 : i32}} : tensor<64xi32> -> tensor<1x64xi32>
        %cc = tt.broadcast %col : tensor<1x64xi32> -> tensor<32x64xi32>
        %lo = tt.splat %start : i32 -> tensor<32xi32>
        %index = arith.maxsi %rows, %lo : tensor<32xi32>
        %pitch = arith.constant dense<64> : tensor<32xi32>
        %base = tt.splat %x : !tt.ptr<f16> -> tensor<32x64x!tt.ptr<f16>>
        %cut = arith.constant dense<24> : tensor<32xi32>
        %valid = arith.cmpi slt, %rows, %cut : tensor<32xi32>
        %m = tt.expand_dims %valid {{axis = 1 : i32}} : tensor<32xi1> -> tensor<32x1xi1>
        %mask = tt.broadcast %m : tensor<32x1xi1> -> tensor<32x64xi1>
        %zero = arith.constant dense<0.0> : tensor<32x64xf16>
{load("a", "index")}{load("b", "rows")}{pair if paired else ""}
        %sum = arith.addf %a, {rhs} : tensor<32x64xf16>
        %red = "tt.reduce"(%sum) ({{
        ^bb0(%u: f16, %v: f16):
          %r = arith.addf %u, %v : f16
          "tt.reduce.return"(%r) : (f16) -> ()
        }}) {{axis = 0 : i32}} : (tensor<32x64xf16>) -> tensor<64xf16>
        %out = tt.splat %y : !tt.ptr<f16> -> tensor<64x!tt.ptr<f16>>
        %ptr = tt.addptr %out, %cols : tensor<64x!tt.ptr<f16>>, tensor<64xi32>
        tt.store %ptr, %red : tensor<64x!tt.ptr<f16>>
      }}
    }} {{ta.auto_blockify_v1.loop}}
    tt.return
  }}
}}"""


def load(name, row):
    return f"""
        %{name}off = arith.muli %{row}, %pitch : tensor<32xi32>
        %{name}row = tt.expand_dims %{name}off {{axis = 1 : i32}} : tensor<32xi32> -> tensor<32x1xi32>
        %{name}rr = tt.broadcast %{name}row : tensor<32x1xi32> -> tensor<32x64xi32>
        %{name}idx = arith.addi %{name}rr, %cc : tensor<32x64xi32>
        %{name}ptr = tt.addptr %base, %{name}idx : tensor<32x64x!tt.ptr<f16>>, tensor<32x64xi32>
        %{name} = tt.load %{name}ptr, %mask, %zero : tensor<32x64x!tt.ptr<f16>>
"""


@pytest.mark.parametrize('paired', [False, True])
def test_rowwise_contiguous_memory(tmp_path, paired):
    report = evaluate(tmp_path, (), module_text=row_module(paired), factors=(1, 2, 4))
    stage, = (s for s in report['stage_model']['logical_stages'] if s['model'] == 'rowwise_reduction')
    whole = {(i['implementation']['mode'], i['implementation']['superblock_factor']): i
             for i in stage['implementations']
             if i['implementation']['materialization'] == 'whole_kernel'}
    assert {('simd', 1), ('simt', 1), ('simt', 2), ('simt', 4)} <= whole.keys()
    for (mode, factor), item in whole.items():
        r = item['resource_system_cycles']
        assert 'rowwise_contiguous_transfers' in item['formula_evidence']
        assert r['store_per_iteration'] == 0
        # The partial load has 24 rows of 64 elements. Complementary direct
        # loads share one full tile and stay on generic service together.
        if mode == 'simt':
            rows = 24 + (32 if paired else 0)
            assert r['generic_gm_load_warp_instructions_per_iteration'] == rows * 64 // 32
        group = r['contiguous_memory_total_cycles']
        assert group > 0
        latency = r['fitted_reduction_latency_per_iteration']
        work = r['load_per_iteration'] + r['critical_path_per_iteration'] - latency
        expected = max(group + latency + factor * work, factor * r['issue_per_iteration'])
        assert item['total_system_cycles'] == pytest.approx(expected)


@pytest.mark.parametrize('axis, family', [(0, 'first'), (1, 'middle')])
def test_reduction_warp_filter_only_applies_to_simt(tmp_path, axis, family):
    src = 'tensor<32x64xf32>' if axis == 0 else 'tensor<2x32x64xf32>'
    dst = 'tensor<64xf32>' if axis == 0 else 'tensor<2x64xf32>'
    module = f"""module {{
      tt.func public @main(%input: {src}) -> {dst} {{
        %sum = "tt.reduce"(%input) ({{
        ^bb0(%a: f32, %b: f32):
          %c = arith.addf %a, %b : f32
          "tt.reduce.return"(%c) : (f32) -> ()
        }}) {{axis = {axis} : i32}} : ({src}) -> {dst}
        tt.return %sum : {dst}
      }}
    }}"""
    calibrated = f'calibrated_{family}_reduction'
    simd_cycles = []
    # Three warps is an unsupported input to the model, never a device launch.
    for warps in (4, 2, 3):
        report = evaluate(tmp_path, (), module_text=module, warps=warps)
        stage, = (s for s in report['stage_model']['logical_stages'] if s['model'] == 'rowwise_reduction')
        whole = {
            i['implementation']['mode']: i
            for i in stage['implementations']
            if i['implementation']['materialization'] == 'whole_kernel'
        }
        assert whole['simd'][calibrated]
        assert whole['simt'][calibrated] == (warps != 3)
        simd_cycles.append(whole['simd']['resource_system_cycles']['reduction_per_iteration'])
    assert simd_cycles[0] == simd_cycles[1] == simd_cycles[2]
