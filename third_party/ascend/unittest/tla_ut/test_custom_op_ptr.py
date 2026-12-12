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
            if kind == 'custom' else 'hivm.pipe_in = #hivm.pipe<PIPE_MTE2>, hivm.pipe_out = #hivm.pipe<PIPE_V>')

    def build(mapping=None, mode=None):
        attr = f'SrcPtrIndex = {mapping}, ' if mapping is not None else ''
        if mode or kind == 'custom_macro':
            attr += f'hivm.vf_mode = #hivm.vf_mode<{mode or "SIMD"}>, '
        return (f'hivm.hir.{kind} {{{attr}hivm.is_distributed, {pipe}, hivm.tcore_type = #hivm.tcore_type<VECTOR>, '
                'symbol = "test_impl"} "test"')

    return build


@pytest.mark.parametrize('mode,parallel', [('SIMD', 'simd'), ('SIMT', 'mix_simd_simt'), ('MIX', 'mix_simd_simt')])
def test_custom_vf_kernel_parallel_mode(tmp_path, custom_op, mode, parallel):
    from triton.backends.ascend.compiler import _parse_linalg_metadata

    source = f'''module {{
      tt.func public @kernel(%src: !tt.ptr<f32>) {{
        scope.scope : () -> () {{
          {custom_op(mode=mode)} ins(%src : !tt.ptr<f32>)
          scope.return
        }} {{hivm.tcore_type = #hivm.tcore_type<VECTOR>}}
        tt.return
      }}
    }}'''
    text = str(lower(tmp_path, source))
    header = next(line for line in text.splitlines() if 'func.func @' in line)
    assert ('#hivm.vf_mode<MIX>' in header) == (mode != 'SIMD')
    _, metadata = _parse_linalg_metadata(text, {})
    assert metadata['parallel_mode'] == parallel
    assert metadata['mix_mode'] == 'aiv'


@pytest.mark.parametrize('index', [0, 1])
def test_custom_pointer_tensor_result(tmp_path, custom_op, index):
    ptrs = 'tensor<8x!tt.ptr<f32>>'
    operands = f'%ptrs, %token : {ptrs}, i32' if index == 0 else f'%token, %ptrs : i32, {ptrs}'
    mapping = f'array<i32: {index}>'
    source = f'''module {{
      tt.func public @consume(%ptrs: {ptrs}, %token: i32) {{
        %empty = tensor.empty() : {ptrs}
        %result = {custom_op(mapping)} ins({operands}) outs(%empty : {ptrs}) -> {ptrs}
        annotation.mark %result {{ContinuousMemAccess}} : {ptrs}
        {custom_op()} ins(%result : {ptrs})
        tt.return
      }}
    }}'''
    text = str(lower(tmp_path, source))
    result, call = next(line.strip().split(' = ', 1) for line in text.splitlines() if 'hivm.hir.custom' in line)
    expected = 'memref<8xf32>, i32' if index == 0 else 'i32, memref<8xf32>'
    assert f': {expected}) -> memref<8xf32>' in call
    assert f'SrcPtrIndex = {mapping}' in call and 'hivm.is_distributed' in call
    assert f'ins({result} : memref<8xf32>)' in text
    assert 'annotation.mark' not in text
    assert 'tensor.empty' not in text and 'memref.extract_strided_metadata' not in text


def test_skips_only_mapped_out(tmp_path, custom_op):
    ptrs = 'tensor<8x!tt.ptr<f32>>'
    data = 'tensor<4xf32>'
    source = f'''module {{
      tt.func public @mixed(%ptrs: {ptrs}, %init: {data}) {{
        %pair:2 = {custom_op('array<i32: -1, 0>')} ins(%ptrs : {ptrs})
                  outs(%init, %ptrs : {data}, {ptrs}) -> ({data}, {ptrs})
        annotation.mark %pair#1 {{ContinuousMemAccess}} : {ptrs}
        {custom_op()} ins(%pair#0, %pair#1 : {data}, {ptrs})
        tt.return
      }}
    }}'''
    text = str(lower(tmp_path, source))
    call, = (line for line in text.splitlines() if 'SrcPtrIndex' in line)
    assert 'ins(%arg2 : memref<8xf32>)' in call
    assert f'outs(%arg3 : {data}) -> ({data}, memref<8xf32>)' in call


def test_rejects_untied_tensor_after_mapped_out(tmp_path, custom_op, capfd):
    ptrs = 'tensor<8x!tt.ptr<f32>>'
    data = 'tensor<4xf32>'
    source = f'''module {{
      tt.func public @mixed(%ptrs: {ptrs}, %init: {data}) {{
        %pair:2 = {custom_op('array<i32: 0, -1>')} ins(%ptrs : {ptrs})
                  outs(%ptrs, %init : {ptrs}, {data}) -> ({ptrs}, {data})
        annotation.mark %pair#0 {{ContinuousMemAccess}} : {ptrs}
        tt.return
      }}
    }}'''
    with pytest.raises(RuntimeError, match='PassManager::run failed'):
        lower(tmp_path, source)
    assert 'removing a mapped out would untie a tensor result' in capfd.readouterr().err


def test_mapped_out_with_shared_empty(tmp_path, custom_op):
    ptrs = 'tensor<8x!tt.ptr<f32>>'
    source = f'''module {{
      tt.func public @shared(%ptrs: {ptrs}) {{
        %empty = tensor.empty() : {ptrs}
        %pair:2 = {custom_op('array<i32: 0, 0>')} ins(%ptrs : {ptrs})
                  outs(%empty, %empty : {ptrs}, {ptrs}) -> ({ptrs}, {ptrs})
        annotation.mark %pair#0 {{ContinuousMemAccess}} : {ptrs}
        annotation.mark %pair#1 {{ContinuousMemAccess}} : {ptrs}
        tt.return
      }}
    }}'''
    text = str(lower(tmp_path, source))
    assert 'outs(' not in text and 'tensor.empty' not in text
    assert '-> (memref<8xf32>, memref<8xf32>)' in text


@pytest.mark.parametrize('mark', [
    '',
    'annotation.mark %result {OtherMark} : tensor<8x!tt.ptr<f32>>',
    'annotation.mark %token {ContinuousMemAccess} : i32',
    'annotation.mark %token {ContinuousMemAccess} keys = ["payload"] values = [%result : tensor<8x!tt.ptr<f32>>] : i32',
])
def test_requires_continuous_mark_on_pointer_tensor_result(tmp_path, custom_op, mark, capfd):
    ptrs = 'tensor<8x!tt.ptr<f32>>'
    source = f'''module {{
      tt.func public @mark_scope(%ptrs: {ptrs}, %token: i32) {{
        %empty = tensor.empty() : {ptrs}
        %result = {custom_op('array<i32: 0>')} ins(%ptrs : {ptrs}) outs(%empty : {ptrs}) -> {ptrs}
        {mark}
        tt.return
      }}
    }}'''
    with pytest.raises(RuntimeError, match='PassManager::run failed'):
        lower(tmp_path, source)
    assert 'pointer tensor result #0 requires annotation.mark with ContinuousMemAccess' in capfd.readouterr().err


def test_requires_mark_for_each_pointer_tensor_result(tmp_path, custom_op, capfd):
    ptrs = 'tensor<8x!tt.ptr<f32>>'
    source = f'''module {{
      tt.func public @two_results(%ptrs: {ptrs}) {{
        %empty = tensor.empty() : {ptrs}
        %pair:2 = {custom_op('array<i32: 0, 0>')} ins(%ptrs : {ptrs})
                  outs(%empty, %empty : {ptrs}, {ptrs}) -> ({ptrs}, {ptrs})
        annotation.mark %pair#0 {{ContinuousMemAccess}} : {ptrs}
        tt.return
      }}
    }}'''
    with pytest.raises(RuntimeError, match='PassManager::run failed'):
        lower(tmp_path, source)
    assert 'pointer tensor result #1 requires annotation.mark with ContinuousMemAccess' in capfd.readouterr().err


def test_no_mapping_needed_without_pointer_tensor_result(tmp_path, custom_op):
    source = f'''module {{
      tt.func public @consume(%base: !tt.ptr<f16>, %ptrs: tensor<4x!tt.ptr<f16>>) {{
        %result = {custom_op()} ins(%base : !tt.ptr<f16>) -> !tt.ptr<f16>
        {custom_op()} ins(%result, %ptrs : !tt.ptr<f16>, tensor<4x!tt.ptr<f16>>)
        tt.return
      }}
    }}'''
    text = str(lower(tmp_path, source))
    assert ': memref<?xf16>) -> memref<?xf16>' in text
    assert ': memref<?xf16>, memref<4xf16>)' in text


@pytest.mark.parametrize('mapping,input_type,error', [
    (None, 'tensor<8x!tt.ptr<f32>>', 'requires SrcPtrIndex'),
    (None, '!tt.ptr<f32>', 'requires SrcPtrIndex'),
    ('array<i32>', 'tensor<8x!tt.ptr<f32>>', 'invalid SrcPtrIndex'),
    ('array<i32: -1>', 'tensor<8x!tt.ptr<f32>>', 'invalid SrcPtrIndex'),
    ('array<i32: 1>', 'tensor<8x!tt.ptr<f32>>', 'invalid SrcPtrIndex'),
    ('array<i32: 0>', '!tt.ptr<f32>', 'matching pointer tensor input'),
    ('array<i32: 0>', 'tensor<4x!tt.ptr<f32>>', 'matching pointer tensor input'),
    ('array<i32: 0>', 'tensor<8x!tt.ptr<f16>>', 'matching pointer tensor input'),
])
def test_invalid_custom_pointer_layout_source(tmp_path, custom_op, mapping, input_type, error, capfd):
    source = f'''module {{
      tt.func public @invalid(%src: {input_type}) {{
        %empty = tensor.empty() : tensor<8x!tt.ptr<f32>>
        %result = {custom_op(mapping)} ins(%src : {input_type}) outs(%empty : tensor<8x!tt.ptr<f32>>)
                  -> tensor<8x!tt.ptr<f32>>
        annotation.mark %result {{ContinuousMemAccess}} : tensor<8x!tt.ptr<f32>>
        tt.return
      }}
    }}'''
    with pytest.raises(RuntimeError, match='PassManager::run failed'):
        lower(tmp_path, source)
    assert error in capfd.readouterr().err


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
