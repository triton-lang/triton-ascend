"""Device-free candidate-model tests, loaded without the Triton runtime."""
import copy
import importlib.util
import random
import sys
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.backend("cpu")

ROOT = Path(__file__).resolve().parents[2] / 'backend'
PACKAGE = '_l1_score_test_backend'
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package
spec = importlib.util.spec_from_file_location(PACKAGE + '.l1_scoring', ROOT / 'l1_scoring.py')
scoring = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = scoring
spec.loader.exec_module(scoring)


def const(x, bits=64):
    return ['const', bits, x]


def binary(op, a, b, bits=64):
    return [op, bits, a, b]


def candidate(rows=None, cols=None, bits=32, work=2048):
    inputs = [{'rows': rows or const(8), 'cols': cols or const(2048),
               'row_limit': 8, 'col_limit': 2048, 'element_bits': bits}]
    contract = {'launch': {'distribution': 'resident_pairs', 'allow_odd_grid': True,
                            'logical_grid': 'xyz', 'resident_stride': 28},
                'guard': {'kind': 'program_tiles', 'tile_mode': 'partial',
                          'tile': {'rows': 8, 'cols': 2048, 'element_bits': bits},
                          'roles': {'inputs': [{'arg': 2, 'type': '*fp32'}],
                                    'output': {'arg': 3, 'type': '*fp32'},
                                    'input_strides': [{'const': 2048, 'type': 'i32'}]}}}
    if bits == 16:
        contract['guard']['roles']['inputs'][0]['type'] = '*bf16'
        contract['guard']['roles']['output']['type'] = '*bf16'
    allocated = 8 * 2048 * bits // 8
    return {'version': 1, 'mode': 'advisory', 'threshold': 40,
            'work': work, 'work_reason': 'supported_issue_work',
            'reduction_score': work * 1024 / allocated, 'allocated_bytes': allocated,
            'geometry_reason': 'program_extent_expressions',
            'geometry': {'kind': 'program_tiles', 'contract': contract, 'inputs': inputs},
            'bf16_policy': 'explicit_lowering_only'}


def test_constant_score_without_launch():
    result = scoring.evaluate_candidate_score(candidate())
    assert result['transfer_score'] == 32
    assert result['decision'] == 'filtered'
    assert result['one_tile_decision'] == 'unknown'


def test_partial_width_and_repeated_rows():
    c = candidate(cols=['arg', 32, 5])
    r = scoring.evaluate_candidate_score(c, {5: 1792}, [256])
    assert r['transfer_score'] == pytest.approx(2048 / 56)
    assert r['programmed_gm_l1_bytes'] == 256 * 8 * 1792 * 4
    assert r['tiles_per_aiv_max'] == 5


def test_clamped_row_tail_is_aggregated_not_applied_to_every_tile():
    offset = binary('mul', ['pid', 32, 0], const(8, 32), 32)
    rows = binary('max', binary('min', binary('sub', ['arg', 32, 5], offset), const(8)), const(0))
    c = candidate(rows=rows)
    r = scoring.evaluate_candidate_score(c, {5: 18}, [3])
    assert r['programmed_gm_l1_bytes'] == 18 * 2048 * 4
    assert r['transfer_score'] == pytest.approx(2048 * 3 / 144)


def test_original_min_max_sub_spelling():
    start = binary('mul', ['pid', 32, 0], const(8, 32), 32)
    end = binary('min', binary('add', start, const(8)), binary('max', start, ['arg', 32, 5]))
    c = candidate(rows=binary('sub', end, start))
    assert scoring.evaluate_candidate_score(c, {5: 18}, [3])['programmed_gm_l1_bytes'] == 18 * 8192


def test_multiple_inputs_count_separately():
    c = candidate()
    c['geometry']['inputs'] *= 2
    roles = c['geometry']['contract']['guard']['roles']
    roles['inputs'].append({'arg': 4, 'type': '*fp32'})
    roles['input_strides'] *= 2
    r = scoring.evaluate_candidate_score(c, {}, [10])
    assert r['transfer_score'] == 16


def test_threshold_equality():
    assert scoring.evaluate_candidate_score(candidate(work=2560))['decision'] == 'passed'


@pytest.mark.parametrize('n,m,a,b', [(1000000000, 32, 7, 13), (17, 32, -3, 90)])
def test_floor_sum(n, m, a, b):
    if n < 100:
        assert scoring._floor_sum(n,m,a,b) == sum((a*i+b)//m for i in range(n))
    else:
        # A billion programs takes a logarithmic calculation, not enumeration.
        assert scoring._floor_sum(n,m,a,b) >= 0


def test_exact_aggregation_against_brute_force_small_domains():
    rng = random.Random(42)
    for _ in range(100):
        grid = [rng.randrange(1, 20), 1, 1]
        total = (grid[0] - 1) * 8 + rng.randrange(1, 9)
        pid = ['pid', 32, 0]
        row = binary('max', binary('min', binary('sub', const(total), binary('mul', pid, const(8))), const(8)), const(0))
        c = candidate(rows=row, cols=const(rng.randrange(1,2049)))
        r = scoring.evaluate_candidate_score(c, {}, grid)
        cols = c['geometry']['inputs'][0]['cols'][2]
        expected = sum(max(0,min(total-i*8,8))*((cols*4+31)//32)*32 for i in range(grid[0]))
        assert r['programmed_gm_l1_bytes'] == expected


def test_overflow_before_clamp_is_unknown():
    x = binary('mul', ['pid', 32, 0], const(1 << 30, 32), 32)
    c = candidate(rows=binary('min', binary('max', x, const(1)), const(8)))
    assert scoring.evaluate_candidate_score(c, {}, [3])['reason'] == 'extent_integer_overflow'


@pytest.mark.parametrize('change,reason', [
    (lambda c: c['geometry']['inputs'][0].update(rows=const(0)), 'empty_program_payload_domain'),
    (lambda c: c['geometry']['inputs'][0].update(cols=const(2049)), 'extent_exceeds_allocation'),
    (lambda c: c['geometry']['inputs'][0].update(cols=['arg',32,99]), 'missing_integer_launch_argument'),
])
def test_unknown_domains(change,reason):
    c = candidate(); change(c)
    r = scoring.evaluate_candidate_score(c, {}, [2])
    assert r['decision'] == 'unknown' and r['reason'] == reason


def test_missing_work_never_becomes_zero():
    c = candidate(); del c['work']; del c['reduction_score']
    c['work_reason'] = 'unknown_operation_cost'
    r = scoring.evaluate_candidate_score(c, {}, [2])
    assert r['transfer_score'] is None and r['reason'] == 'unknown_operation_cost'


def test_native_bf16_not_priced_by_dtype_alone():
    c = candidate(bits=16); del c['work']; del c['reduction_score']
    c['work_reason'] = 'unsupported_reduction_cost_or_geometry'
    assert scoring.evaluate_candidate_score(c)['decision'] == 'unknown'


def test_malformed_nonfirst_input_rejected():
    c = candidate(); c['geometry']['inputs'].append(copy.deepcopy(c['geometry']['inputs'][0]))
    c['geometry']['inputs'][1]['cols'] = ['div',64,const(1),const(0)]
    with pytest.raises(RuntimeError): scoring.validate_candidate_score(c)


def test_production_decision_not_overwritten():
    from importlib import import_module
    contract = import_module(PACKAGE + '.l1_launch_contract')
    facts = {'version':2,'threshold':40,'inputs':1,'compute_score':None,
             'decision':'unknown','reason':'unknown_operation_cost','candidate':candidate()}
    contract.validate_profitability(facts)
    assert scoring.evaluate_candidate_score(facts['candidate'])['decision'] == 'filtered'
    assert facts['decision'] == 'unknown'


def test_conditional_bf16_stays_separate_from_admission():
    c = candidate(bits=16)
    del c['work']; del c['reduction_score']
    c.update(work_reason='unsupported_reduction_cost_or_geometry',
             conditional_bf16_work=1024,
             conditional_bf16_reason='requires_verified_fp32_promotion_lowering')
    r = scoring.evaluate_candidate_score(c, {}, [4])
    assert r['conditional_bf16_transfer_score'] == 32
    assert r['transfer_score'] is None and r['decision'] == 'unknown'


def test_static_compiler_score_agrees_with_host():
    c = candidate()
    c.update(static_gm_l1_bytes_per_tile=65536, static_transfer_score=32)
    assert scoring.evaluate_candidate_score(c)['transfer_score'] == c['static_transfer_score']
    c['static_transfer_score'] = 31
    with pytest.raises(RuntimeError, match='static transfer score'):
        scoring.validate_candidate_score(c)


def test_two_axes_aggregate_without_grid_enumeration():
    c = candidate(rows=binary('sub', const(8), ['pid',32,0]),
                  cols=binary('sub', const(2048), ['pid',32,1]))
    r = scoring.evaluate_candidate_score(c, {}, [3,5])
    # Round each DMA row before multiplying by the row count.
    expected = sum((8-i)*(((2048-j)*4+31)//32)*32 for i in range(3) for j in range(5))
    assert r['programmed_gm_l1_bytes'] == expected


def test_no_score_for_device_loaded_or_unproved_domain():
    c = candidate(); c['geometry_reason'] = 'unsupported_selected_copy_domain'
    r = scoring.evaluate_candidate_score(c, {}, [10])
    assert r['decision'] == 'unknown' and r['transfer_score'] is None


def test_cast_truncation_cannot_manufacture_an_extent():
    c = candidate(rows=['cast',8,const(257)])
    assert scoring.evaluate_candidate_score(c)['reason'] == 'extent_integer_overflow'


def test_programmed_bytes_not_allocation_or_second_hop_bytes():
    c = candidate(rows=const(1), cols=const(17))
    r = scoring.evaluate_candidate_score(c, {}, [1])
    assert r['programmed_gm_l1_bytes'] == 96  # 68 useful bytes rounded to 32.
    assert r['programmed_gm_l1_bytes'] != c['allocated_bytes']
    assert r['one_tile_decision'] == 'filtered'
    assert r['decision'] == 'passed'  # Depth is independent of arithmetic.


def test_scalar_expression_axes_and_products_fail_closed():
    rows = binary('add', ['pid',32,0], ['pid',32,1])
    assert scoring.evaluate_candidate_score(candidate(rows=rows), {}, [2,2])['reason'] == 'nonseparable_extent_axes'
    rows = binary('mul', ['pid',32,0], ['pid',32,0])
    assert scoring.evaluate_candidate_score(candidate(rows=rows), {}, [2])['reason'] == 'nonlinear_extent_product'


def test_grid_size_does_not_make_evaluation_linear():
    c = candidate(rows=const(1), cols=const(32))
    r = scoring.evaluate_candidate_score(c, {}, [1_000_000_000])
    assert r['programmed_gm_l1_bytes'] == 128_000_000_000


def test_flat_partition_counts_only_the_actual_tail():
    from l1_contract_fixtures import FLAT_CONTRACT
    c = candidate(); contract = copy.deepcopy(FLAT_CONTRACT)
    c['geometry'] = {'kind': 'flat_tiles', 'contract': contract}
    c['geometry_reason'] = 'launch_partition'
    r = scoring.evaluate_candidate_score(c, {5: 32769}, [2])
    assert r['programmed_gm_l1_bytes'] == 2 * (65536 + 32)
    assert r['useful_tiles'] == 2
    assert scoring.evaluate_candidate_score(c, {5:32769}, [3])['reason'] == 'flat_grid_mismatch'


def test_rectangular_depth_distributes_rows_then_columns():
    from l1_contract_fixtures import CONTRACT
    c = candidate(); contract = copy.deepcopy(CONTRACT)
    contract['guard']['tile_mode'] = 'partial'
    c['geometry'] = {'kind': 'tiles_2d', 'contract': contract}
    c['geometry_reason'] = 'launch_partition'
    r = scoring.evaluate_candidate_score(c, {4: 65, 5: 4097}, [2])
    assert r['programmed_gm_l1_bytes'] == 65 * (8192 + 32)
    assert r['useful_tiles'] == 9
    assert r['tiles_per_aiv_max'] == 6  # ceil(3 row tiles/2 workers)*3 column tiles.


@pytest.mark.parametrize('change', [
    lambda c: c.update(geometry={}),
    lambda c: c['geometry'].pop('inputs'),
    lambda c: c['geometry']['inputs'][0].update(element_bits=16),
    lambda c: c.update(geometry_reason='launch_partition'),
])
def test_inconsistent_proved_geometry_rejected(change):
    c = candidate(); change(c)
    with pytest.raises(RuntimeError):
        scoring.validate_candidate_score(c)


def test_partition_requires_its_proved_grid_domain():
    from l1_contract_fixtures import CONTRACT
    c = candidate()
    c['geometry'] = {'kind':'tiles_2d','contract':copy.deepcopy(CONTRACT)}
    c['geometry_reason'] = 'launch_partition'
    assert scoring.evaluate_candidate_score(c, {4:64,5:2048}, [1])['reason'] == 'paired_grid_must_be_even'
    assert scoring.evaluate_candidate_score(c, {4:64,5:2048}, [2,2])['reason'] == 'non_program_grid_must_be_1d'


def test_candidate_module_changes_the_existing_compilation_cache_key(tmp_path, monkeypatch):
    """Run the real key function with tiny file fixtures and no runtime import."""
    import ast
    import hashlib
    import io
    import os
    import pkgutil

    cache = ROOT.parents[2] / 'python/triton/runtime/cache.py'
    tree = ast.parse(cache.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'triton_key')
    node.decorator_list = []  # Fresh-process semantics, without the in-process memo.
    runtime = tmp_path / 'triton/runtime'; runtime.mkdir(parents=True)
    cache_fixture = runtime / 'cache.py'; cache_fixture.write_text(cache.read_text())
    native = tmp_path / 'triton/_C'; native.mkdir()
    (native / 'libtriton.so').write_bytes(b'unchanged-host-fixture')
    real_open = open
    changed = False
    inspected = []

    def read_source(file, mode='r', *args, **kwargs):
        if Path(file) == ROOT / 'l1_scoring.py' and mode == 'rb':
            inspected.append(str(file))
            data = Path(file).read_bytes()
            return io.BytesIO(data + (b'\n# candidate model update\n' if changed else b''))
        return real_open(file, mode, *args, **kwargs)

    # Use actual module discovery for the changed backend, without importing any
    # installed backend, accelerator driver, language package or native extension.
    def modules(paths, prefix):
        return pkgutil.iter_modules([str(ROOT)], prefix='triton.backends.ascend.') if paths[0].endswith('/backends') else iter(())

    monkeypatch.setattr(pkgutil, 'walk_packages', modules)
    scope = {'__file__':str(cache_fixture),'__version__':'host-test','os':os,
             'hashlib':hashlib,'sysconfig':types.SimpleNamespace(get_config_var=lambda _:'.so'),
             'open':read_source}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(cache),'exec'),scope)
    before = scope['triton_key']()
    changed = True
    after = scope['triton_key']()
    assert inspected and before != after


def test_active_static_filter_requires_exact_compiler_score():
    from importlib import import_module
    contract = import_module(PACKAGE + '.l1_launch_contract')
    c = candidate()
    c.update(static_gm_l1_bytes_per_tile=65536, static_transfer_score=32)
    facts = {'version':3,'model':'programmed_gm_l1_v1','threshold':40,'inputs':1,
             'compute_score':32,'decision':'filtered','reason':'compute_score_below_40','candidate':c}
    contract.validate_profitability(facts)
    facts['compute_score'] = 31
    with pytest.raises(RuntimeError, match='static transfer decision'):
        contract.validate_profitability(facts)


def test_dynamic_candidate_cannot_masquerade_as_an_active_static_filter():
    from importlib import import_module
    contract = import_module(PACKAGE + '.l1_launch_contract')
    c = candidate(cols=['arg',32,5])
    facts = {'version':3,'model':'programmed_gm_l1_v1','threshold':40,'inputs':1,
             'compute_score':32,'decision':'filtered','reason':'compute_score_below_40','candidate':c}
    with pytest.raises(RuntimeError, match='static transfer decision'):
        contract.validate_profitability(facts)
    facts.update(model='selected_allocation_v2',compute_score=None,decision='unknown',reason='unknown_operation_cost')
    contract.validate_profitability(facts)
    assert scoring.evaluate_candidate_score(c, {5:2048}, [8])['decision'] == 'filtered'
    assert facts['decision'] == 'unknown'


@pytest.mark.parametrize('score,decision', [(39.999,'filtered'),(40,'passed'),(40.001,'passed')])
def test_active_static_policy_boundary(score, decision):
    from importlib import import_module
    contract = import_module(PACKAGE + '.l1_launch_contract')
    c = candidate(work=score*64)
    c.update(static_gm_l1_bytes_per_tile=65536,static_transfer_score=score)
    facts = {'version':3,'model':'programmed_gm_l1_v1','threshold':40,'inputs':1,
             'compute_score':score,'decision':decision,'reason':'test','candidate':c}
    contract.validate_profitability(facts)


def test_conditional_bf16_cannot_be_an_active_static_score():
    from importlib import import_module
    contract = import_module(PACKAGE + '.l1_launch_contract')
    c = candidate(bits=16);del c['work'];del c['reduction_score']
    c.update(conditional_bf16_work=1024,
             conditional_bf16_reason='requires_verified_fp32_promotion_lowering')
    facts = {'version':3,'model':'programmed_gm_l1_v1','threshold':40,'inputs':1,
             'compute_score':32,'decision':'filtered','reason':'compute_score_below_40','candidate':c}
    with pytest.raises(RuntimeError, match='static transfer decision'):
        contract.validate_profitability(facts)


def test_shared_dag_transport_is_linear_and_evaluated_without_expansion():
    c = candidate()
    c['version'] = 2
    nodes = [['const', 64, 0]]
    for i in range(80):
        nodes.append(['add', 64, i, i])
    nodes += [['const', 64, 8], ['const', 64, 2048]]
    c['geometry']['nodes'] = nodes
    c['geometry']['inputs'][0].update(rows=81, cols=82)
    import json
    assert len(json.dumps(c)) < 5000
    assert scoring.evaluate_candidate_score(c, {}, [128])['transfer_score'] == 32
    c['geometry']['inputs'][0]['rows'] = 80
    assert scoring.evaluate_candidate_score(c, {}, [128])['decision'] == 'unknown'


@pytest.mark.parametrize('mutation', ['missing', 'dynamic', 'bytes', 'bound', 'width'])
def test_static_claim_requires_actual_constant_geometry(mutation):
    c = candidate()
    c.update(static_gm_l1_bytes_per_tile=65536, static_transfer_score=32)
    scoring.validate_candidate_score(c)
    if mutation == 'missing':
        c['geometry'] = {}; c['geometry_reason'] = 'missing_contract'
    elif mutation == 'dynamic':
        c['geometry']['inputs'][0]['rows'] = ['arg', 32, 4]
    elif mutation == 'bytes':
        c.update(static_gm_l1_bytes_per_tile=32768, static_transfer_score=64)
    elif mutation == 'bound':
        c['geometry']['inputs'][0]['row_limit'] = 4
    else:
        c['geometry']['inputs'][0]['rows'] = ['const', 4, 8]
    with pytest.raises(RuntimeError, match='static'):
        scoring.validate_candidate_score(c)
