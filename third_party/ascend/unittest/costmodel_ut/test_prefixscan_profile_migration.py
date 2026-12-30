"""Exercise the compiled C++ scan model through its MLIR pass, without GoogleTest."""
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
PROFILE = ROOT / 'third_party/ascend/costmodel/profiles/simd_simt/ascend_950pr_simd_simt_v1.json'


def scan_module(shape, axis, copies=1, dtype='f32', reverse=False):
    combine = 'arith.addf' if dtype == 'f32' else 'arith.addi'
    ty = 'tensor<' + 'x'.join(map(str, shape)) + f'x{dtype}>'
    body = []
    for i in range(copies):
        operand = '%input' if i == 0 else f'%s{i-1}'
        body.append(f'''%s{i} = "tt.scan"({operand}) ({{
        ^bb0(%a: {dtype}, %b: {dtype}):
          %sum = {combine} %a, %b : {dtype}
          "tt.scan.return"(%sum) : ({dtype}) -> ()
        }}) {{axis = {axis} : i32, reverse = {str(reverse).lower()}}} : ({ty}) -> {ty}''')
    return f'module {{ tt.func public @main(%input: {ty}) -> {ty} {{' + '\n'.join(
        body) + f'\ntt.return %s{copies-1} : {ty}\n}} }}'


def evaluate(tmp_path, shape, axis=0, copies=1, warps=4, profile=PROFILE, module_text=None, factors=(1, ),
             programs=None):
    report = tmp_path / 'report.jsonl'
    if report.exists():
        report.unlink()
    from triton._C.libtriton import ir, ascend
    context = ir.context()
    ir.load_dialects(context)
    ascend.load_dialects(context)
    module_path = tmp_path / 'scan.mlir'
    module_path.write_text(module_text or scan_module(shape, axis, copies))
    module = ir.parse_mlir_module(str(module_path), context)
    pm = ir.pass_manager(context)
    capability = json.dumps({
        'whole_kernel_superblock_factors': list(factors),
        'logical_program_grid': [programs if programs is not None else max(factors), 1, 1],
    })
    ascend.passes.ttir.add_select_simd_simt_costmodel(pm, 'report', str(profile), 'Ascend950PR_9579', warps, True,
                                                      max(factors) > 1, False, max(factors), 1, '', capability,
                                                      str(report))
    pm.run(module, "prefixscan_migration")
    assert report.is_file()
    return json.loads(report.read_text().splitlines()[-1])


def scan_costs(report, mode):
    costs = []
    for stage in report['stage_model']['logical_stages']:
        if not stage['workload'].get('prefix_scan_instances_per_iteration'):
            continue
        impls = [i for i in stage['implementations'] if i['implementation']['mode'] == mode]
        assert impls
        resources = impls[0]['resource_system_cycles']
        costs.append(resources['prefix_scan_critical_path_per_iteration'] +
                     resources.get('scan_completion_per_iteration', 0))
    assert costs
    return sum(costs)


@pytest.mark.parametrize('n,expected', [(32, 26.4 + 227.3 / 64 * 32), (64, 26.4 + 227.3),
                                        (128, 252.4 + 4.6015 / 64 * 128 * 7), (2048, 252.4 + 5.5717 / 64 * 2048 * 11)])
def test_simd_segments(tmp_path, n, expected):
    assert scan_costs(evaluate(tmp_path, (n, )), 'simd') == pytest.approx(expected)


@pytest.mark.parametrize('shape,axis,reverse,expected', [
    ((64, ), 0, False, 26.4 + 227.3),
    ((96, ), 0, False, 523.52711 + 4.74210 * 96 * math.log2(96) / 64),
    ((128, ), 0, False, 523.52711 + 4.74210 * 128 * 7 / 64),
    ((512, ), 0, False, 523.52711 + 4.74210 * 512 * 9 / 64),
    ((1024, ), 0, False, 523.52711 + 4.74210 * 1024 * 10 / 64),
    ((2048, ), 0, False, 252.4 + 5.5717 * 2048 * 11 / 64),
    ((128, ), 0, True, 252.4 + 4.6015 * 128 * 7 / 64),
    ((1, 128), 1, False, 252.4 + 4.6015 * 128 * 7 / 64),
])
def test_simd_i64_cumsum_mid_coefficients(tmp_path, shape, axis, reverse, expected):
    module = scan_module(shape, axis, dtype='i64', reverse=reverse)
    assert scan_costs(evaluate(tmp_path, shape, axis, module_text=module), 'simd') == pytest.approx(expected)


@pytest.mark.parametrize('n,expected', [(32, 96.8), (64, 144.8 + 25.5), (128, 144.8 + 25.5 * 2),
                                        (256, 181.427 + 0.1425 * 256)])
def test_simt_segments(tmp_path, n, expected):
    assert scan_costs(evaluate(tmp_path, (n, )), 'simt') == pytest.approx(expected, abs=0.02)


@pytest.mark.parametrize('shape,axis,dtype,warps,extra_cycles', [
    ((64, ), 0, 'i32', 4, 88.645),
    ((96, ), 0, 'i32', 4, 0),
    ((128, ), 0, 'i32', 4, 88.645),
    ((32, ), 0, 'i32', 4, 0),
    ((256, ), 0, 'i32', 4, 0),
    ((128, ), 0, 'f32', 4, 0),
    ((128, ), 0, 'i64', 4, 0),
    ((64, ), 0, 'i32', 2, 0),  # W2 borrows the W4 bucket but uses its default intercept.
    ((128, ), 0, 'i32', 8, 0),
    ((1, 128), 1, 'i32', 4, 0),
])
def test_reverse_cumsum_cross_warp_cost(tmp_path, shape, axis, dtype, warps, extra_cycles):

    def estimate(reverse):
        module = scan_module(shape, axis, dtype=dtype, reverse=reverse)
        return evaluate(tmp_path, shape, axis, warps=warps, module_text=module)

    forward, reverse = estimate(False), estimate(True)
    assert scan_costs(reverse, 'simt') - scan_costs(forward, 'simt') == pytest.approx(extra_cycles)
    if dtype != 'i64':
        assert scan_costs(reverse, 'simd') == pytest.approx(scan_costs(forward, 'simd'))


def test_multiple_scans_keep_local_segment(tmp_path):
    report = evaluate(tmp_path, (32, ), copies=2)
    assert scan_costs(report, 'simt') == pytest.approx(2 * 96.8)


def test_nonleading_axis_transpose(tmp_path):
    leading = scan_costs(evaluate(tmp_path, (64, 64), axis=0), 'simd')
    transposed = scan_costs(evaluate(tmp_path, (64, 64), axis=1), 'simd')
    assert transposed - leading == pytest.approx(323 + 2 * 64 * 64 * 4 / 4.2)


def test_prefixscan_asset_changes_binary_cache_key(tmp_path):
    import ast
    import hashlib

    source = (ROOT / 'third_party/ascend/backend/compiler.py').read_text()
    function = next(n for n in ast.parse(source).body
                    if isinstance(n, ast.FunctionDef) and n.name == '_auto_simt_asset_hash')
    namespace = {'Path': Path, 'json': json, 'hashlib': hashlib}
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<asset-hash>', 'exec'), namespace)
    profile = tmp_path / 'profile.json'
    asset = tmp_path / 'scan.json'
    profile.write_text(json.dumps({'prefixscan_profile': 'scan.json'}))
    asset.write_text('{"coefficient":1}')
    before = namespace['_auto_simt_asset_hash'](str(profile), '')
    asset.write_text('{"coefficient":2}')
    after = namespace['_auto_simt_asset_hash'](str(profile), '')
    assert before != after


@pytest.mark.parametrize('shape,axis,expected', [
    ((16, 64), 0, 190.4707 + 0.04753 * 1024),
    ((64, 64), 0, 412.9181 + 10.4793 * 4096 * 2 / 128),
    ((256, 64), 0, 412.9181 + 10.4793 * 16384 * 4 / 128 + 40.6469 * 64),
])
def test_simt_multidimensional_segments(tmp_path, shape, axis, expected):
    assert scan_costs(evaluate(tmp_path, shape, axis=axis), 'simt') == pytest.approx(expected)


def test_simd_multidimensional_hinge(tmp_path):
    report = evaluate(tmp_path, (512, 64))
    expected = 202.5 + (573.6 * 512 + 1347.7 * 256) / 64
    assert scan_costs(report, 'simd') == pytest.approx(expected)


def local_profile(tmp_path):
    profile = json.loads(PROFILE.read_text())
    # Keep unrelated assets valid when relocating the selection profile.
    for key in ('microbenchmark_profile', 'indirect_memory_profile', 'contiguous_memory_profile',
                'strided_memory_profile', 'reduction_profile', 'bitwise_scan_profile'):
        if key in profile:
            profile[key] = str((PROFILE.parent / profile[key]).resolve())
    calibration = json.loads((PROFILE.parent / profile['prefixscan_profile']).read_text())
    # These tests exercise the cumsum coefficients independently of the formula table.
    for mode in ('simd', 'simt'):
        calibration[mode].pop('formulas', None)
    asset = tmp_path / 'calibration.json'
    asset.write_text(json.dumps(calibration))
    profile['prefixscan_profile'] = str(asset)
    path = tmp_path / 'selection.json'
    path.write_text(json.dumps(profile))
    return path, asset, calibration


def test_external_asset_invalidates_in_process_profile_cache(tmp_path):
    profile, asset, calibration = local_profile(tmp_path)
    first = scan_costs(evaluate(tmp_path, (32, ), profile=profile), 'simd')
    calibration['simd']['dependency_factor_1d_small'] *= 2
    asset.write_text(json.dumps(calibration))
    second = scan_costs(evaluate(tmp_path, (32, ), profile=profile), 'simd')
    assert second - first == pytest.approx(227.3 / 64 * 32)


def test_negative_scan_coefficient_is_rejected(tmp_path):
    profile, asset, calibration = local_profile(tmp_path)
    calibration['simt']['simt_1d_warp_segments']['4']['c_local'] = -1
    asset.write_text(json.dumps(calibration))
    with pytest.raises(RuntimeError):
        evaluate(tmp_path, (32, ), profile=profile)


def test_missing_external_asset_is_rejected(tmp_path):
    profile, asset, calibration = local_profile(tmp_path)
    asset.unlink()
    with pytest.raises(RuntimeError):
        evaluate(tmp_path, (32, ), profile=profile)


@pytest.mark.parametrize('combine', ['arith.addf', 'arith.maxnumf'])
def test_loop_scan_uses_same_calibration(tmp_path, combine):
    module = """module {
      tt.func public @main(%input: tensor<128xf32>) -> tensor<128xf32> {
        %c0 = arith.constant 0 : index
        %c1 = arith.constant 1 : index
        %c2 = arith.constant 2 : index
        %out = scf.for %i = %c0 to %c2 step %c1 iter_args(%acc = %input) -> tensor<128xf32> {
          %scan = "tt.scan"(%acc) ({
          ^bb0(%a: f32, %b: f32):
            %sum = arith.addf %a, %b : f32
            "tt.scan.return"(%sum) : (f32) -> ()
          }) {axis = 0 : i32, reverse = false} : (tensor<128xf32>) -> tensor<128xf32>
          scf.yield %scan : tensor<128xf32>
        }
        tt.return %out : tensor<128xf32>
      }
    }"""
    profile, asset, calibration = local_profile(tmp_path)
    expected = {'simd': 316.821, 'simt': 195.8}
    if combine == 'arith.maxnumf':
        # Make the fitted dependency dominate issue and execution for every F.
        expected = {'simd': 10000.0, 'simt': 12000.0}
        for mode, branch in [('simd', 'short'), ('simt', 'cross_warp')]:
            calibration[mode]['formulas'] = [{
                'id':
                'test_max_' + mode,
                'domains': [
                    dict(operation='cummax', data_type='f32', rank=1, axis=0, branch=branch,
                         warps=4 if mode == 'simt' else 0)
                ],
                'terms': {'one': expected[mode]},
            }]
        asset.write_text(json.dumps(calibration))
    report = evaluate(tmp_path, (128, ), profile=profile, module_text=module.replace('arith.addf', combine),
                      factors=(1, 2, 4))
    stage, = [
        s for s in report['stage_model']['logical_stages'] if s['workload']['prefix_scan_instances_per_iteration']
    ]
    assert stage['model'] == 'loop_carried_recurrence'
    impls = stage['implementations']
    assert {i['implementation']['superblock_factor'] for i in impls} == {1, 2, 4}
    for impl in impls:
        mode = impl['implementation']['mode']
        r = impl['resource_system_cycles']
        assert r['prefix_scan_critical_path_per_iteration'] == pytest.approx(expected[mode])
        assert r['scan_completion_per_iteration'] == 0
        if combine == 'arith.maxnumf':
            assert r['scan_formula_instances_per_iteration'] == {'test_max_' + mode: 1}
            assert impl['total_system_cycles'] == pytest.approx(2 * expected[mode])


@pytest.mark.parametrize('replacement', [('reverse = false', 'reverse = true'), ('f32', 'f16')])
def test_add_calibration_ignores_direction_and_dtype(tmp_path, replacement):
    profile, _, _ = local_profile(tmp_path)
    module = scan_module((128, ), 0).replace(*replacement)
    calibrated = evaluate(tmp_path, (128, ), profile=profile, module_text=module)
    assert scan_costs(calibrated, 'simd') == pytest.approx(316.821)
    assert scan_costs(calibrated, 'simt') == pytest.approx(195.8)


@pytest.mark.parametrize('dtype,bits', [('f16', 16), ('f32', 32), ('i32', 32), ('i64', 64)])
@pytest.mark.parametrize('axis', [0, 1])
def test_multidimensional_scan_uses_operand_width(tmp_path, dtype, bits, axis):
    shape = (16, 128) if axis == 0 else (128, 16)
    module = scan_module(shape, axis).replace('f32', dtype)
    if dtype.startswith('i'):
        module = module.replace('arith.addf', 'arith.addi')
    report = evaluate(tmp_path, shape, axis=axis, module_text=module)
    steps = {16: 16, 32: 32, 64: 64}[bits]
    expected = 202.5 + steps * 573.6 / 64
    if axis == 1:
        expected += 323 + 2 * 2048 * (bits / 8) / 4.2
    assert scan_costs(report, 'simd') == pytest.approx(expected)
    instances = [
        entry for stage in report['stage_model']['logical_stages']
        for entry in stage['workload']['prefix_scan_instances_per_iteration']
    ]
    assert instances and all(entry['element_bit_width'] == bits for entry in instances)


def test_mixed_scan_combines_only_add_uses_cumsum_fit(tmp_path):
    module = scan_module((32, ), 0, copies=2).replace('arith.addf', 'arith.mulf', 1)
    profile, _, _ = local_profile(tmp_path)
    report = evaluate(tmp_path, (32, ), profile=profile, module_text=module)
    for mode, expected in [('simd', 26.4 + 227.3 / 2), ('simt', 96.8)]:
        values = [
            next(impl['resource_system_cycles']
                 for impl in stage['implementations']
                 if impl['implementation']['mode'] == mode)
            for stage in report['stage_model']['logical_stages']
        ]
        assert sum(r['scan_completion_per_iteration'] for r in values) == pytest.approx(expected)
        assert scan_costs(report, mode) > expected


def test_multi_result_scan_uses_first_operand_geometry(tmp_path):
    module = """module {
      tt.func public @main(%input: tensor<32xf32>, %other: tensor<32xf32>)
          -> (tensor<32xf32>, tensor<32xf32>) {
        %scan:2 = "tt.scan"(%input, %other) ({
        ^bb0(%a: f32, %b: f32, %c: f32, %d: f32):
          %sum0 = arith.addf %a, %c : f32
          %sum1 = arith.addf %b, %d : f32
          "tt.scan.return"(%sum0, %sum1) : (f32, f32) -> ()
        }) {axis = 0 : i32, reverse = false} :
          (tensor<32xf32>, tensor<32xf32>) -> (tensor<32xf32>, tensor<32xf32>)
        tt.return %scan#0, %scan#1 : tensor<32xf32>, tensor<32xf32>
      }
    }"""
    report = evaluate(tmp_path, (32, ), module_text=module)
    for mode in ('simd', 'simt'):
        assert scan_costs(report, mode) > 0
        values = [
            impl['resource_system_cycles']
            for stage in report['stage_model']['logical_stages']
            for impl in stage['implementations']
            if impl['implementation']['mode'] == mode
        ]
        assert all(r['scan_completion_per_iteration'] == 0 for r in values)


@pytest.mark.parametrize('shape,axis,folded,folded_axis', [
    ((8, 2, 2, 8), 0, (8, 32), 0),
    ((2, 2, 2, 32), 3, (8, 32), 1),
    ((1, 2, 16, 2, 4), 2, (2, 16, 8), 1),
])
@pytest.mark.parametrize('mode', ['simd', 'simt'])
def test_high_rank_table_uses_canonical_geometry(tmp_path, shape, axis, folded, folded_axis, mode):
    # The SIMT head regime has a rank-three calibration domain only.
    if mode == 'simt' and axis == 0:
        folded = (8, 1, 32)

    def estimate(sh, ax, folder):
        folder.mkdir()
        text = scan_module(sh, ax).replace('f32', 'f16').replace('arith.addf', 'arith.maxnumf')
        report = evaluate(folder, sh, axis=ax, warps=8, module_text=text)
        return next(impl['resource_system_cycles']
                    for stage in report['stage_model']['logical_stages']
                    for impl in stage['implementations']
                    if impl['implementation']['mode'] == mode)

    actual = estimate(shape, axis, tmp_path / 'higher_rank')
    expected = estimate(folded, folded_axis, tmp_path / 'canonical')
    assert actual.get('scan_formula_instances_per_iteration')
    assert actual['scan_formula_instances_per_iteration'] == expected['scan_formula_instances_per_iteration']
    assert actual['scan_completion_per_iteration'] == pytest.approx(expected['scan_completion_per_iteration'])


@pytest.mark.parametrize('shape,axis,warps', [
    ((32, ), 0, 1),
    ((128, ), 0, 1),
    ((2048, ), 0, 1),
    ((128, ), 0, 4),
    ((2048, ), 0, 4),
    ((2048, ), 0, 8),
    ((32, 64), 0, 4),
    ((8, 32), 1, 4),
    ((32, 64), 0, 8),
])
@pytest.mark.parametrize('integer', [False, True])
def test_superblock_keeps_per_program_cumsum_calibration(tmp_path, shape, axis, warps, integer):
    profile, _, _ = local_profile(tmp_path)
    text = scan_module(shape, axis)
    if integer:
        text = text.replace('f32', 'i32').replace('arith.addf', 'arith.addi')
    report = evaluate(tmp_path, shape, axis=axis, warps=warps, profile=profile, module_text=text, factors=(1, 2, 4))
    scans = [
        stage for stage in report['stage_model']['logical_stages']
        if stage['workload'].get('prefix_scan_instances_per_iteration')
    ]
    assert len(scans) == 1
    implementations = {
        impl['implementation']['superblock_factor']: impl
        for impl in scans[0]['implementations']
        if impl['implementation']['mode'] == 'simt' and impl['implementation']['materialization'] == 'whole_kernel'
    }
    assert set(implementations) == {1, 2, 4}
    costs, formulas = [], []
    for factor in (1, 2, 4):
        resources = implementations[factor]['resource_system_cycles']
        costs.append(resources['scan_completion_per_iteration'] + resources['prefix_scan_critical_path_per_iteration'])
        formulas.append(resources['scan_formula_instances_per_iteration'])
    # F changes concurrent programs, not the algorithm/calibration of each
    # program's scan. The complete group price can still vary with F.
    assert costs[1:] == pytest.approx([costs[0], costs[0]])
    assert formulas[1:] == [formulas[0], formulas[0]]


@pytest.mark.parametrize('shape,axis', [((128, ), 0), ((2048, ), 0), ((32, 64), 0), ((8, 32), 1)])
@pytest.mark.parametrize('warps', [1, 4])
@pytest.mark.parametrize('integer', [False, True])
def test_superblock_scan_completion_is_one_group_envelope(tmp_path, shape, axis, warps, integer):
    profile, _, _ = local_profile(tmp_path)
    text = scan_module(shape, axis)
    if integer:
        text = text.replace('f32', 'i32').replace('arith.addf', 'arith.addi')
    report = evaluate(tmp_path, shape, axis=axis, warps=warps, profile=profile, module_text=text, factors=(1, 2, 4, 8))
    stages = [
        s for s in report['stage_model']['logical_stages'] if s['workload'].get('prefix_scan_instances_per_iteration')
    ]
    assert len(stages) == 1
    implementations = [
        i for i in stages[0]['implementations']
        if i['implementation']['mode'] == 'simt' and i['implementation']['materialization'] == 'whole_kernel'
    ]
    assert {i['implementation']['superblock_factor'] for i in implementations} == {1, 2, 4, 8}
    for impl in implementations:
        resource = impl['resource_system_cycles']
        factor = impl['implementation']['superblock_factor']
        completion = resource['scan_completion_per_iteration']
        assert completion > 0
        # A pure fitted scan has no residual resource body. Grouping must not
        # replicate its elapsed completion envelope, but issue remains a bound.
        assert impl['total_system_cycles'] == pytest.approx(resource['setup'] +
                                                            max(completion, factor * resource['issue_per_iteration']))
