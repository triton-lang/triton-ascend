import pytest
from triton._C.libtriton import ir
from triton.language.extra.tla.compiler import lower_ttir
from utils.tla_test_utils import make_context


def lower(tmp_path, source):
    path = tmp_path / 'input.mlir'
    path.write_text(source)
    context = make_context()
    module = ir.parse_mlir_module(str(path), context)
    module.context = context
    lower_ttir(module, context)
    assert module.verify() and '!tt.ptr' not in str(module)
    return module


@pytest.fixture(params=['custom', 'custom_macro'])
def custom_op(request):
    kind = request.param
    pipe = ('hivm.pipe = #hivm.pipe<PIPE_V>'
            if kind == 'custom' else 'hivm.pipe_in = #hivm.pipe<PIPE_MTE2>, hivm.pipe_out = #hivm.pipe<PIPE_V>, '
            'hivm.vf_mode = #hivm.vf_mode<SIMD>')
    return (f'hivm.hir.{kind} {{hivm.is_distributed, {pipe}, hivm.tcore_type = #hivm.tcore_type<VECTOR>, '
            'symbol = "test_impl"} "test"')


@pytest.mark.parametrize('result_type, expected', [('!tt.ptr<f32>', 'memref<?xf32>'),
                                                   ('tensor<8x!tt.ptr<f32>>', 'memref<8xf32>')])
def test_custom_pointer_result(tmp_path, custom_op, result_type, expected):
    tensor_result = result_type.startswith('tensor<')
    empty = f'%empty = tensor.empty() : {result_type}' if tensor_result else ''
    outputs = f'outs(%empty : {result_type})' if tensor_result else ''
    source = f'''module {{
      tt.func public @convert(%base: !tt.ptr<f32>) {{
        {empty}
        %result = {custom_op} ins(%base : !tt.ptr<f32>) {outputs} -> {result_type}
        tt.return
      }}
    }}'''
    module = lower(tmp_path, source)
    call, = (line for line in str(module).splitlines() if 'hivm.hir.custom' in line)
    assert 'hivm.is_distributed' in call
    assert f'memref<?xf32>) -> {expected}' in call


def test_rejects_pointer_tensor_input(tmp_path, custom_op):
    source = f'''module {{
      tt.func public @consume(%ptrs: tensor<4x!tt.ptr<f16>>) {{
        {custom_op} ins(%ptrs : tensor<4x!tt.ptr<f16>>)
        tt.return
      }}
    }}'''
    with pytest.raises(RuntimeError, match='PassManager::run failed'):
        lower(tmp_path, source)


def test_invalid_custom_pointer_layout_source(tmp_path, capfd):
    source = '''module {
      tt.func public @invalid_index(%base: !tt.ptr<f32>) {
        %empty = tensor.empty() : tensor<8x!tt.ptr<f32>>
        %result = hivm.hir.custom {hivm.is_distributed, hivm.pipe = #hivm.pipe<PIPE_V>,
                                   hivm.tcore_type = #hivm.tcore_type<VECTOR>, symbol = "test_impl",
                                   SrcPtrIndex = array<i32: 3>}
                                  "test" ins(%base : !tt.ptr<f32>) outs(%empty : tensor<8x!tt.ptr<f32>>)
                                  -> tensor<8x!tt.ptr<f32>>
        tt.return
      }
    }'''
    with pytest.raises(RuntimeError, match='PassManager::run failed'):
        lower(tmp_path, source)
    assert 'invalid SrcPtrIndex' in capfd.readouterr().err


def test_non_distributed_scalar_pointer(tmp_path):
    source = '''module {
      tt.func public @scalar(%base: !tt.ptr<f32>) {
        %result = hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_V>,
                                  hivm.tcore_type = #hivm.tcore_type<VECTOR>, symbol = "scalar_impl"}
                                  "scalar" ins(%base : !tt.ptr<f32>) -> !tt.ptr<f32>
        tt.return
      }
    }'''
    module = lower(tmp_path, source)
    call, = (line for line in str(module).splitlines() if 'hivm.hir.custom' in line)
    assert 'memref<?xf32>) -> memref<?xf32>' in call
