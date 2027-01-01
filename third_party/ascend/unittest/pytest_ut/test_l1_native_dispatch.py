"""One native production evaluator shared by Python and the versioned C API."""
import importlib
import pytest
from test_l1_scoring import candidate, const, binary, scoring, PACKAGE

native = importlib.import_module(PACKAGE + '.l1_native_score')
dispatch = importlib.import_module(PACKAGE + '.l1_dispatch')
pytestmark = pytest.mark.backend('cpu')


@pytest.mark.parametrize('cols', [
    ['arg', 32, 4],
    binary('min', ['arg', 32, 4], const(2048)),
    binary('max', const(1), binary('sub', const(2048), ['arg', 32, 4])),
    binary('add', binary('mul', ['pid', 32, 0], const(2)), ['arg', 32, 4]),
    binary('min', const(2048), binary('sub', ['arg', 32, 4], binary('mul', ['pid', 32, 0], const(17)))),
    binary('mul', ['pid', 32, 0], ['pid', 32, 0]),
    binary('add', ['pid', 32, 0], ['pid', 32, 1]),
    ['cast', 64, ['arg', 8, 4]],
])
def test_native_matches_exact_reference(cols):
    c = candidate(cols=cols)
    prepared = native.prepare(c)
    for width in [1, 32, 127, 128, 1024, 1632, 1633, 2048, 2049, 2**31 - 1]:
        for grid in [[128], [128, 2]]:
            old = scoring.evaluate_candidate_score(c, {4: width}, grid)
            result = prepared.select({4: width}, grid)
            assert result['variant'] == ('ordinary' if old['decision'] == 'filtered' else 'l1'), (width, grid, old,
                                                                                                  result)
            assert (result['score'] is None) == (old['transfer_score'] is None), (old, result)
            if result['score'] is not None: assert result['score'] == pytest.approx(old['transfer_score'])


@pytest.mark.parametrize('work,expected', [(2559.9999999999995, 'ordinary'), (2560.0, 'l1'),
                                           (2560.0000000000005, 'l1')])
def test_exact_threshold(work, expected):
    assert native.prepare(candidate(work=work)).select({}, [128])['variant'] == expected


def test_native_helper_reloads_by_content_identity():
    c = candidate()
    a = native.PreparedScore(c)
    b = native.PreparedScore(c)
    assert a.path == b.path and a.identity == b.identity
    assert a.select({}, [1]) == b.select({}, [1])


@pytest.mark.parametrize('path,valid', [('A.ordinary/kernel.o', True), ('B.ordinary/kernel.o', True),
                                        ('ordinary/kernel.o', False), ('../A.ordinary/kernel.o', False),
                                        ('/A.ordinary/kernel.o', False), ('A.ordinary/../kernel.o', False),
                                        ('A.ordinary/libkernel.so', False), ('A.ordinary\\kernel.o', False)])
def test_companion_relative_ownership(path, valid):
    assert dispatch.valid_companion_path(path) == valid


@pytest.mark.parametrize('scalar_type', ['i16', 'i32', 'i64', 'u16', 'u32', 'u64'])
@pytest.mark.parametrize('work', [2559.9999999999995, 2560.0, 2560.0000000000005, 1e-300])
def test_exported_c_uses_the_same_native_selection(tmp_path, work, scalar_type):
    import ctypes, subprocess
    from types import SimpleNamespace
    api = importlib.import_module(PACKAGE + '.l1_c_dispatch')
    c = candidate(cols=['arg', 64, 4], work=work)
    prepared = native.prepare(c)
    meta = SimpleNamespace(l1_dispatch={'l1_binary_sha256': 'primary', 'ordinary_binary_sha256': 'ordinary'},
                           l1_program_split_profitability={'candidate': c})
    signature = {0: '*fp32', 1: '*fp32', 2: scalar_type}
    guard = 'if (gridX<=0 || gridY<=0 || gridZ<=0) return;'
    from triton.backends.ascend.launcher import ty_to_cpp
    generated = api.emit(meta, {}, signature, guard, ty_to_cpp)
    code = '#include <cstdint>\n#include <cstddef>\n#include <cstring>\nusing cann_func_handle=void*;using cann_stream=void*;\n' + generated
    source = tmp_path / 'dispatch.cpp'
    source.write_text(code)
    library = tmp_path / 'dispatch.so'
    subprocess.run(['c++', '-shared', '-fPIC', '-std=c++17', str(source), '-o', str(library)], check=True)
    lib = ctypes.CDLL(str(library))
    fn = lib.triton_launch_kernel_v2
    fn.argtypes = [
        ctypes.POINTER(api.Descriptor), ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t), ctypes.c_int,
        ctypes.POINTER(api.Result)
    ]
    fn.restype = ctypes.c_int
    calls = []

    @api.SINGLE
    def callback(name, function, stream, gx, gy, gz, *args):
        calls.append((name, function, stream, gx, gy, gz))

    d = api.Descriptor(1, ctypes.sizeof(api.Descriptor), prepared.identity.encode(), prepared.function,
                       api.Variant(b'primary', 11, callback, b'primary'),
                       api.Variant(b'ordinary', 22, callback, b'ordinary'))
    scalar = {
        'i16': ctypes.c_int16, 'i32': ctypes.c_int32, 'i64': ctypes.c_int64, 'u16': ctypes.c_uint16, 'u32':
        ctypes.c_uint32, 'u64': ctypes.c_uint64
    }[scalar_type]
    values = [ctypes.c_void_p(4096), ctypes.c_void_p(8192), scalar()]
    pointers = (ctypes.c_void_p * 3)(*[ctypes.addressof(v) for v in values])
    sizes = (ctypes.c_size_t * 3)(*[ctypes.sizeof(v) for v in values])
    result = api.Result()

    def invoke(count=3):
        return fn(ctypes.byref(d), 33, 128, 1, 1, None, None, 0, None, pointers, sizes, count, ctypes.byref(result))

    for width in [2048, 1024, 0] + ([2**63 - 1, 2**63, 2**64 - 1] if scalar_type == 'u64' else []):
        values[2].value = width
        expected = prepared.select({4: width}, [128])
        assert invoke() == 0
        assert result.variant == (0 if expected['variant'] == 'ordinary' else 1)
        assert result.reason.decode() == expected['reason']
        assert calls[-1][1] == (22 if result.variant == 0 else 11)
        assert calls[-1][2:] == (33, 128, 1, 1)
    before = len(calls)
    assert invoke(2) == 2
    original = sizes[2]
    sizes[2] = original + 1
    assert invoke() == 2
    sizes[2] = original
    d.version = 2
    assert invoke() == 1
    d.version = 1
    d.l1.binary_sha256 = b'incorrect'
    assert invoke() == 1
    assert len(calls) == before


def test_native_representation_limit_is_explicit_unknown():
    result = native.prepare(candidate(work=1e-300)).select({}, [128])
    assert result == {'variant': 'l1', 'reason': 'native_score_integer_overflow', 'score': None}
    assert scoring.evaluate_candidate_score(candidate(work=1e-300), {}, [1])['decision'] == 'filtered'


def test_native_policy_enters_only_l1_option_identity(monkeypatch):
    from pathlib import Path
    from triton.backends.ascend import compiler
    # This test isolates policy identity from availability of a toolkit install.
    monkeypatch.setattr(compiler, "get_cann_version_file_hash", lambda: "host-toolkit-fixture")
    NPUOptions = compiler.NPUOptions
    l1 = NPUOptions(arch='Ascend950PR_9579', enable_l1_staging=True)
    ordinary = NPUOptions(arch='Ascend950PR_9579', enable_l1_staging=False)
    before = (l1.hash(), ordinary.hash())
    read = Path.read_bytes
    monkeypatch.setattr(
        Path, 'read_bytes', lambda path: read(path) + (b'\n// new host policy\n'
                                                       if path.name == 'l1_score_runtime.h' else b''))
    assert l1.hash() != before[0]
    assert ordinary.hash() == before[1]
