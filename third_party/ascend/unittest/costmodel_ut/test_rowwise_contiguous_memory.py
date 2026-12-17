"""Check contiguous transfers in rowwise reductions and recurrences."""
import pytest

from test_prefixscan_profile_migration import evaluate


def row_module(paired, recurrence=False, column_stride=1):
    region = "scf.if %cond"
    begin = end = ""
    output = "%red"
    if recurrence:
        region = "scf.for %task = %c0 to %c1 step %c1 : i32"
        begin = """
        %init = arith.constant dense<0.0> : tensor<64xf16>
        %result = scf.for %i = %c0 to %c7 step %c1 iter_args(%acc = %init) -> (tensor<64xf16>) : i32 {"""
        end = """
        %next = arith.addf %acc, %red : tensor<64xf16>
        scf.yield %next : tensor<64xf16>
        }"""
        output = "%result"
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
      {region} {{
        %rows = tt.make_range {{end = 32 : i32, start = 0 : i32}} : tensor<32xi32>
        %cols = tt.make_range {{end = 64 : i32, start = 0 : i32}} : tensor<64xi32>
        %col = tt.expand_dims %cols {{axis = 0 : i32}} : tensor<64xi32> -> tensor<1x64xi32>
        %cc = tt.broadcast %col : tensor<1x64xi32> -> tensor<32x64xi32>
{begin}
        %lo = tt.splat %start : i32 -> tensor<32xi32>
        %index = arith.maxsi %rows, %lo : tensor<32xi32>
        %pitch = arith.constant dense<64> : tensor<32xi32>
        %base = tt.splat %x : !tt.ptr<f16> -> tensor<32x64x!tt.ptr<f16>>
        %cut = arith.constant dense<24> : tensor<32xi32>
        %valid = arith.cmpi slt, %rows, %cut : tensor<32xi32>
        %m = tt.expand_dims %valid {{axis = 1 : i32}} : tensor<32xi1> -> tensor<32x1xi1>
        %mask = tt.broadcast %m : tensor<32x1xi1> -> tensor<32x64xi1>
        %zero = arith.constant dense<0.0> : tensor<32x64xf16>
{load("a", "index", column_stride)}{load("b", "rows")}{pair if paired else ""}
        %sum = arith.addf %a, {rhs} : tensor<32x64xf16>
        %red = "tt.reduce"(%sum) ({{
        ^bb0(%u: f16, %v: f16):
          %r = arith.addf %u, %v : f16
          "tt.reduce.return"(%r) : (f16) -> ()
        }}) {{axis = 0 : i32}} : (tensor<32x64xf16>) -> tensor<64xf16>
{end}
        %out = tt.splat %y : !tt.ptr<f16> -> tensor<64x!tt.ptr<f16>>
        %ptr = tt.addptr %out, %cols : tensor<64x!tt.ptr<f16>>, tensor<64xi32>
        tt.store %ptr, {output} : tensor<64x!tt.ptr<f16>>
      }}
    }} {{ta.auto_blockify_v1.loop}}
    tt.return
  }}
}}"""


def load(name, row, column_stride=1):
    columns = "%cc"
    scale = ""
    if column_stride == 2:
        columns = "%even"
        scale = "        %even = arith.addi %cc, %cc : tensor<32x64xi32>"
    return f"""
        %{name}off = arith.muli %{row}, %pitch : tensor<32xi32>
        %{name}row = tt.expand_dims %{name}off {{axis = 1 : i32}} : tensor<32xi32> -> tensor<32x1xi32>
        %{name}rr = tt.broadcast %{name}row : tensor<32x1xi32> -> tensor<32x64xi32>
{scale}
        %{name}idx = arith.addi %{name}rr, {columns} : tensor<32x64xi32>
        %{name}ptr = tt.addptr %base, %{name}idx : tensor<32x64x!tt.ptr<f16>>, tensor<32x64xi32>
        %{name} = tt.load %{name}ptr, %mask, %zero : tensor<32x64x!tt.ptr<f16>>
"""


@pytest.mark.parametrize('paired', [False, True])
@pytest.mark.parametrize('column_stride', [1, 2])
def test_rowwise_contiguous_memory(tmp_path, paired, column_stride):
    module = row_module(paired, column_stride=column_stride)
    report = evaluate(tmp_path, (), module_text=module, factors=(1, 2, 4))
    stage, = (s for s in report['stage_model']['logical_stages'] if s['model'] == 'rowwise_reduction')
    partial, direct = stage['workload']['memory_accesses_per_iteration'][:2]
    assert partial['strides'] == [None, 1 if column_stride == 1 else None]
    assert partial['proven_contiguous_elements'] == (64 if column_stride == 1 else 1)
    assert direct['strides'] == [64, 1]
    whole = {(i['implementation']['mode'], i['implementation']['superblock_factor']): i
             for i in stage['implementations']
             if i['implementation']['materialization'] == 'whole_kernel'}
    assert {('simd', 1), ('simt', 1), ('simt', 2), ('simt', 4)} <= whole.keys()
    for (mode, factor), item in whole.items():
        r = item['resource_system_cycles']
        assert 'rowwise_contiguous_transfers' in item['formula_evidence']
        assert r['store_per_iteration'] == 0
        # Only the non-unit stride leaves 24 active rows on generic service.
        # Complementary direct loads still share one full tile.
        if mode == 'simt':
            rows = (24 if column_stride != 1 else 0) + (32 if paired else 0)
            assert r['generic_gm_load_warp_instructions_per_iteration'] == rows * 64 // 32
        group = r['contiguous_memory_total_cycles']
        assert group > 0
        latency = r['fitted_reduction_latency_per_iteration']
        work = r['load_per_iteration'] + r['critical_path_per_iteration'] - latency
        expected = max(group + latency + factor * work, factor * r['issue_per_iteration'])
        assert item['total_system_cycles'] == pytest.approx(expected)


@pytest.mark.parametrize('paired', [False, True])
@pytest.mark.parametrize('column_stride', [1, 2])
def test_recurrence_contiguous_loads(tmp_path, paired, column_stride):
    module = row_module(paired, recurrence=True, column_stride=column_stride)
    report = evaluate(tmp_path, (), module_text=module, factors=(1, 2))
    stage, = (s for s in report['stage_model']['logical_stages'] if s['model'] == 'loop_carried_recurrence')
    assert stage['iteration_count'] == 7 and stage['features']['loop_backedge_count'] == 2
    whole = {(i['implementation']['mode'], i['implementation']['superblock_factor']): i
             for i in stage['implementations']
             if i['implementation']['materialization'] == 'whole_kernel'}
    for mode, factor in [('simd', 1), ('simt', 1), ('simt', 2)]:
        item = whole[mode, factor]
        r = item['resource_system_cycles']
        has_fit = column_stride == 1 or not paired
        assert ('recurrence_contiguous_loads' in item['formula_evidence']) == has_fit
        assert r['store_per_iteration'] > 0  # The store is outside the recurrence.
        if mode == 'simt':
            generic_tiles = int(column_stride != 1) + int(paired)
            assert r['generic_gm_load_warp_instructions_per_iteration'] == 64 * generic_tiles
        # The contiguous fit covers all seven iterations and all active programs.
        group = r.get('contiguous_memory_total_cycles', 0)
        assert (group > 0) == has_fit
        body = r['load_per_iteration'] + r['store_per_iteration'] + r['critical_path_per_iteration']
        # The fitted reduction in the critical path runs once per group per iteration.
        fitted = r['fitted_reduction_latency_per_iteration']
        assert fitted > 0
        assert item['total_system_cycles'] == pytest.approx(group + 7 * (fitted + factor * (body - fitted)))


@pytest.mark.parametrize('recurrence', [False, True])
def test_runtime_complementary_loads(tmp_path, recurrence):
    # Two contiguous loads split at a runtime row. A third load with
    # non-unit column stride must retain all of its generic service.
    module = row_module(True, recurrence=recurrence, column_stride=2).replace('%rows, %cut', '%rows, %lo')

    def simt_costs(text):
        report = evaluate(tmp_path, (), module_text=text, factors=(1, 2))
        stage, = (s for s in report['stage_model']['logical_stages']
                  if s['model'] in ('rowwise_reduction', 'loop_carried_recurrence'))
        return {
            i['implementation']['superblock_factor']: i['resource_system_cycles']
            for i in stage['implementations']
            if i['implementation']['materialization'] == 'whole_kernel' and i['implementation']['mode'] == 'simt'
        }

    split = simt_costs(module)
    overlapping = simt_costs(module.replace('cmpi sge', 'cmpi sle'))
    for factor in (1, 2):
        assert split[factor]['generic_gm_load_warp_instructions_per_iteration'] == 32 * 64 // 32
        assert split[factor]['issue_per_iteration'] == overlapping[factor]['issue_per_iteration']
        fit = 'contiguous_memory_total_cycles'
        assert 0 < split[factor][fit] < overlapping[factor][fit]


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
