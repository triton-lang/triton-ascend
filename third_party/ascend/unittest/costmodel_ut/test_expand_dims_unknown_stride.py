"""Regression for affine strides after expanding a non-affine loaded index."""
import json
from pathlib import Path

import pytest

from triton._C.libtriton import ascend, ir

ROOT = Path(__file__).resolve().parents[4]
PROFILE = ROOT / 'third_party/ascend/costmodel/profiles/simd_simt/ascend_950pr_simd_simt_v1.json'


@pytest.mark.parametrize('index_op, axis, step, expected_strides, contiguous', [
    pytest.param('remsi', 1, 1, [None, 1], 64, id='vllm_decode'),
    pytest.param('select', 1, 1, [None, 1], 64, id='sparse_mla_decode'),
    pytest.param('remsi', 0, 1, [1, None], 64, id='contiguous_outer_axis'),
    pytest.param('select', 1, 2, [None, 2], 1, id='non_unit_inner_stride'),
])
def test_expand_dims_preserves_only_provable_stride(tmp_path, index_op, axis, step, expected_strides, contiguous):
    # Both decoders derive a non-affine row index from a load. The other
    # coordinate varies independently of the row after broadcasting.
    if index_op == 'remsi':
        index = """
        %c16 = arith.constant dense<16> : tensor<64xi32>
        %row = arith.remsi %loaded, %c16 : tensor<64xi32>"""
    else:
        index = """
        %zero = arith.constant dense<0> : tensor<64xi32>
        %valid = arith.cmpi sge, %loaded, %zero : tensor<64xi32>
        %row = arith.select %valid, %loaded, %zero : tensor<64xi1>, tensor<64xi32>"""
    row_shape, col_shape = ('64x1', '1x64') if axis == 1 else ('1x64', '64x1')
    dtype = 'f16' if index_op == 'remsi' else 'bf16'
    source = f'''module {{
      tt.func public @main(%index: !tt.ptr<i32>, %data: !tt.ptr<{dtype}>) -> tensor<64x64x{dtype}> {{
        %r = tt.make_range {{start = 0 : i32, end = 64 : i32}} : tensor<64xi32>
        %ip = tt.splat %index : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
        %ips = tt.addptr %ip, %r : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
        %loaded = tt.load %ips : tensor<64x!tt.ptr<i32>>
        {index}
        %wide = arith.extsi %row : tensor<64xi32> to tensor<64xi64>
        %u = tt.expand_dims %wide {{axis = {axis} : i32}} : tensor<64xi64> -> tensor<{row_shape}xi64>
        %ub = tt.broadcast %u : tensor<{row_shape}xi64> -> tensor<64x64xi64>
        %step = arith.constant dense<{step}> : tensor<64xi32>
        %col = arith.muli %r, %step : tensor<64xi32>
        %k = tt.expand_dims %col {{axis = {1 - axis} : i32}} : tensor<64xi32> -> tensor<{col_shape}xi32>
        %kb = tt.broadcast %k : tensor<{col_shape}xi32> -> tensor<64x64xi32>
        %cols = arith.extsi %kb : tensor<64x64xi32> to tensor<64x64xi64>
        %stride = arith.constant dense<128> : tensor<64x64xi64>
        %scaled = arith.muli %ub, %stride : tensor<64x64xi64>
        %offset = arith.addi %scaled, %cols : tensor<64x64xi64>
        %base = tt.splat %data : !tt.ptr<{dtype}> -> tensor<64x64x!tt.ptr<{dtype}>>
        %ptr = tt.addptr %base, %offset : tensor<64x64x!tt.ptr<{dtype}>>, tensor<64x64xi64>
        %mask = arith.cmpi ult, %ub, %stride : tensor<64x64xi64>
        %values = tt.load %ptr, %mask : tensor<64x64x!tt.ptr<{dtype}>>
        tt.return %values : tensor<64x64x{dtype}>
      }}
    }}'''
    context = ir.context()
    ir.load_dialects(context)
    ascend.load_dialects(context)
    module_path = tmp_path / 'input.mlir'
    module_path.write_text(source)
    module = ir.parse_mlir_module(str(module_path), context)
    report = tmp_path / 'report.jsonl'
    pm = ir.pass_manager(context)
    ascend.passes.ttir.add_select_simd_simt_costmodel(pm, 'report', str(PROFILE), 'Ascend950PR_9579', 32, True, False,
                                                      False, 1, 1, 1, '', '{}', str(report))
    pm.run(module, 'expand_dims_unknown_stride')
    result = json.loads(report.read_text().splitlines()[-1])
    loads = [
        access for stage in result['stage_model']['logical_stages']
        for access in stage.get('workload', {}).get('memory_accesses_per_iteration', [])
        if access.get('address_depends_on_loaded_index') and not access.get('store')
    ]
    assert len(loads) == 1
    assert loads[0]['masked']
    assert loads[0]['strides'] == expected_strides
    assert loads[0]['proven_contiguous_elements'] == contiguous
