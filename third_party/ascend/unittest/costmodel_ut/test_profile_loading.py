"""Check profile selection and diagnostic parity through the native CPU pass."""
import json
from pathlib import Path

import pytest

from test_prefixscan_profile_migration import PROFILE, scan_module


def run_pass(tmp_path, text, profile=PROFILE, dump=None):
    from triton._C.libtriton import ir, ascend
    context = ir.context()
    ir.load_dialects(context)
    ascend.load_dialects(context)
    path = tmp_path / 'input.mlir'
    path.write_text(text)
    module = ir.parse_mlir_module(str(path), context)
    pm = ir.pass_manager(context)
    ascend.passes.ttir.add_select_simd_simt_costmodel(pm, 'auto', str(profile), 'Ascend950PR_9579', 4, True, True,
                                                      True, 64, 4, '', '{"logical_program_grid": [100, 1, 1]}',
                                                      str(dump or ''))
    pm.run(module, 'profile_loading')
    return json.loads(ascend.ir.get_string_attr(module, 'ascend.simt_costmodel.report_json'))


def reduction(axis):
    shape = [4, 8, 64]
    shape.pop(axis)
    result = 'tensor<' + 'x'.join(map(str, shape)) + 'xf32>'
    return f'''module {{
      tt.func public @sum(%x: tensor<4x8x64xf32>) -> {result} {{
        %r = "tt.reduce"(%x) <{{axis = {axis} : i32}}> ({{
        ^bb0(%a: f32, %b: f32):
          %v = arith.addf %a, %b : f32
          tt.reduce.return %v : f32
        }}) : (tensor<4x8x64xf32>) -> {result}
        tt.return %r : {result}
      }}
    }}'''


PLAIN = '''module { tt.func public @f(%x: tensor<64xi32>) -> tensor<64xi32> {
    %r = arith.addi %x, %x : tensor<64xi32>
    tt.return %r : tensor<64xi32> } }'''
GATHER = '''module { tt.func @probe(%x: !tt.ptr<f32>, %i: !tt.ptr<i64>, %o: !tt.ptr<f32>) {
      %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
      %ip = tt.splat %i : !tt.ptr<i64> -> tensor<8x!tt.ptr<i64>>
      %ia = tt.addptr %ip, %r : tensor<8x!tt.ptr<i64>>, tensor<8xi32>
      %idx = tt.load %ia : tensor<8x!tt.ptr<i64>>
      %xp = tt.splat %x : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
      %xa = tt.addptr %xp, %idx : tensor<8x!tt.ptr<f32>>, tensor<8xi64>
      %v = tt.load %xa : tensor<8x!tt.ptr<f32>>
      %op = tt.splat %o : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
      %oa = tt.addptr %op, %r : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
      tt.store %oa, %v : tensor<8x!tt.ptr<f32>>
      tt.return
    } }'''
SCAN = scan_module((64, ), 0, dtype='i32')
BITWISE = SCAN.replace('arith.addi', 'arith.andi')
BOTH = scan_module((64, ), 0, copies=2, dtype='i32').replace('arith.addi', 'arith.andi', 1)


@pytest.mark.parametrize(
    'text', [PLAIN, SCAN, BITWISE, BOTH, reduction(2),
             reduction(0), reduction(1), GATHER],
    ids=['plain', 'scan', 'bitwise', 'both', 'tail', 'first', 'middle', 'gather'])
def test_auto_agrees_with_full_profile(tmp_path, monkeypatch, text):
    monkeypatch.delenv('TRITON_ASCEND_COSTMODEL_DETAILED_REPORT', raising=False)
    compact = run_pass(tmp_path, text)
    path = tmp_path / 'full.jsonl'
    full = run_pass(tmp_path, text, dump=path)
    assert json.loads(path.read_text()) == full
    assert 'profile_content_sha256' in full and 'logical_stages' in full['stage_model']
    assert 'profile_content_sha256' not in compact and 'logical_stages' not in compact['stage_model']
    for key in ('candidate_costs', 'candidate_elapsed_costs', 'effective_decision_kind', 'selected_superblock_factor'):
        assert compact[key] == full[key]
    routes = full['stage_model']['all_simt_factor_routes']
    assert routes.keys() == compact['stage_model']['all_simt_factor_routes'].keys()
    for factor, summary in compact['stage_model']['all_simt_factor_routes'].items():
        assert all(routes[factor][key] == value for key, value in summary.items())


@pytest.mark.parametrize('missing,unused,required', [('prefixscan_profile', BITWISE, SCAN),
                                                     ('bitwise_scan_profile', SCAN, BITWISE),
                                                     ('reduction_profile', SCAN, reduction(2)),
                                                     ('indirect_memory_profile', SCAN, GATHER)])
def test_unused_dependency_then_required_in_same_process(tmp_path, monkeypatch, missing, unused, required):
    monkeypatch.delenv('TRITON_ASCEND_COSTMODEL_DETAILED_REPORT', raising=False)
    selection = local_selection()
    selection[missing] = str(tmp_path / 'missing.json')
    profile = tmp_path / 'selection.json'
    profile.write_text(json.dumps(selection))
    run_pass(tmp_path, PLAIN, profile)
    run_pass(tmp_path, unused, profile)
    with pytest.raises(RuntimeError):
        run_pass(tmp_path, required, profile)
    monkeypatch.setenv('TRITON_ASCEND_COSTMODEL_DETAILED_REPORT', '1')
    with pytest.raises(RuntimeError):
        run_pass(tmp_path, PLAIN, profile)


def local_selection():
    selection = json.loads(PROFILE.read_text())
    for name in ('prefixscan_profile', 'bitwise_scan_profile', 'reduction_profile', 'microbenchmark_profile',
                 'indirect_memory_profile', 'contiguous_memory_profile', 'strided_memory_profile'):
        if name in selection:
            selection[name] = str((PROFILE.parent / selection[name]).resolve())
    return selection


def test_modified_file_uses_full_parser(tmp_path, monkeypatch):
    monkeypatch.delenv('TRITON_ASCEND_COSTMODEL_DETAILED_REPORT', raising=False)
    selection = local_selection()
    data = json.loads(Path(selection['reduction_profile']).read_text())
    dependency = tmp_path / 'changed.json'
    dependency.write_text(json.dumps(data, sort_keys=True))
    selection['reduction_profile'] = str(dependency)
    profile = tmp_path / 'selection.json'
    profile.write_text(json.dumps(selection))
    for axis in range(3):
        expected = run_pass(tmp_path, reduction(axis))
        actual = run_pass(tmp_path, reduction(axis), profile)
        assert expected['candidate_costs'] == actual['candidate_costs']

    # A custom file must still validate the tail even for a first-axis kernel.
    del data['families']['tail_axis']
    dependency.write_text(json.dumps(data))
    with pytest.raises(RuntimeError):
        run_pass(tmp_path, reduction(0), profile)
