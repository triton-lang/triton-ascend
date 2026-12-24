"""Device-free dispatch, variant-identity and cache-boundary regressions."""
import importlib
import json
from pathlib import Path
from types import SimpleNamespace, ModuleType
import sys
import pytest
from test_l1_scoring import candidate, PACKAGE, scoring

dispatch = importlib.import_module(PACKAGE + '.l1_dispatch')
pytestmark = pytest.mark.backend('cpu')


def dynamic():
    return candidate(cols=['arg', 32, 4])


@pytest.mark.parametrize('width,variant', [(2048, 'ordinary'), (1632, 'l1'), (1024, 'l1')])
def test_actual_arguments_select_both_variants(width, variant):
    assert dispatch.select_variant(dynamic(), {4: width}, [128])['variant'] == variant


def test_threshold_unknown_and_one_tile_are_separate():
    c = candidate(work=2560)
    assert dispatch.select_variant(c, {}, [1])['reason'] == 'at_most_one_work_tile_per_aiv'
    assert dispatch.select_variant(c, {}, [57])['variant'] == 'l1'  # Exact 40, two tiles.
    assert dispatch.select_variant(dynamic(), {}, [128])['variant'] == 'l1'
    del c['work']
    del c['reduction_score']
    c.update(conditional_bf16_work=1, conditional_bf16_reason='requires_verified_fp32_promotion_lowering')
    assert dispatch.select_variant(c, {}, [128])['variant'] == 'l1'


def test_specialized_argument_positions():
    src = SimpleNamespace(fn=SimpleNamespace(arg_names=['x', 'out', 'tile', 'cols']), constants={(2, ): 2048},
                          signature={(3, ): 'i32', (2, ): 'constexpr', (1, ): '*fp32', (0, ): '*fp32'})
    assert dispatch.public_arguments(src, [object(), object(), 2048, 900]) == {4: 900}


class Cache:

    def __init__(self, root):
        self.root = root

    def put(self, data, name):
        p = self.root / name
        p.write_bytes(data if isinstance(data, bytes) else str(data).encode())
        return str(p)

    def get_file(self, name):
        p = self.root / name
        return str(p) if p.exists() else None


def cache_fixture(monkeypatch, tmp_path):
    cache = Cache(tmp_path)
    m = ModuleType('triton.runtime.cache')
    m.get_cache_manager = lambda _: cache
    monkeypatch.setitem(sys.modules, 'triton.runtime.cache', m)
    target = SimpleNamespace(backend='npu', arch='Ascend950PR_9589', warp_size=0)
    meta = {'hash': 'parent', 'target': target, 'l1_program_split_profitability': {'candidate': dynamic()}}
    ordinary = dict(meta, l1_program_split_runtime_contract={}, workspace_size=17, mix_mode='aiv', required_ub_bits=999)
    dispatch.prepare_companion(meta, ordinary, b'ordinary', b'l1')
    for name, payload in meta.pop('_auxiliary_payloads').items():
        cache.put(payload, name)
    cache.put(b'l1', 'kernel.npubin')
    loaded = []
    m = ModuleType('triton.compiler.compiler')
    m.CompiledKernel = lambda *args: loaded.append(args) or args
    monkeypatch.setitem(sys.modules, 'triton.compiler.compiler', m)
    return cache, meta, loaded


def test_companion_cache_reload_and_distinct_metadata(monkeypatch, tmp_path):
    cache, meta, loaded = cache_fixture(monkeypatch, tmp_path)
    meta = json.loads(json.dumps(meta, default=vars))
    meta['target'] = SimpleNamespace(**meta['target'])
    dispatch.load_companion(SimpleNamespace(name='kernel'), SimpleNamespace(**meta))
    dispatch.load_companion(SimpleNamespace(name='kernel'), SimpleNamespace(**meta))
    assert loaded[0][1] == loaded[1][1]
    payload = json.loads(Path(loaded[0][1]['kernel.json']).read_text())
    assert payload['workspace_size'] == 17 and payload['l1_program_split_kind'] == 'ordinary'
    assert payload['enable_l1_staging'] is False
    assert payload.get('enable_l1_program_split') is None
    assert 'l1_program_split_runtime_contract' not in payload
    assert 'l1_program_split_profitability' not in payload
    assert 'required_ub_bits' not in payload  # The L1 stdout counter is not an ordinary fact.


@pytest.mark.parametrize('filename', [dispatch.BINARY, dispatch.METADATA, 'kernel.npubin'])
@pytest.mark.parametrize('missing', [True, False])
def test_missing_or_corrupt_variants_fail_closed(monkeypatch, tmp_path, filename, missing):
    cache, meta, _ = cache_fixture(monkeypatch, tmp_path)
    p = tmp_path / filename
    if missing: p.unlink()
    else: p.write_bytes(b'corrupted')
    with pytest.raises(RuntimeError, match='variant'):
        dispatch.load_companion(SimpleNamespace(name='kernel'), SimpleNamespace(**meta))


def test_submission_choice_is_local_and_precedes_variant_allocation(monkeypatch):
    calls = []

    class Lazy:

        def __init__(self):
            self.data = {}

        def add(self, callback, args):
            self.data.update(callback(*args))

    fallback = SimpleNamespace(function=222, packed_metadata={'kernel_name':
                                                              'ordinary'}, _init_handles=lambda: calls.append('load'),
                               launch_metadata=lambda *args: Lazy(), run=lambda *args: calls.append(('ordinary', args)))
    monkeypatch.setattr(dispatch, 'load_companion', lambda *_: fallback)
    src = SimpleNamespace(fn=SimpleNamespace(arg_names=['x', 'out', 'cols']), constants={},
                          signature={0: '*fp32', 1: '*fp32', 2: 'i32'})
    meta = SimpleNamespace(l1_program_split_profitability={'candidate': dynamic()},
                           l1_dispatch={'ordinary_binary_sha256': 'ordinary-sha', 'l1_binary_sha256': 'l1-sha'})

    def validate(*args):
        calls.append('validate')
        if args[0] != 128: raise ValueError('invalid launch')

    launch = dispatch.L1Dispatch(src, meta, lambda *args: calls.append(('l1', args)), validate)

    def submit(width, stream):
        launch(128, 1, 1, stream, 111, {'kernel_name': 'l1'}, Lazy(), None, None, object(), object(), width)

    submit(2048, 10)
    submit(1024, 20)
    submit(2048, 30)
    assert [x[0] for x in calls if isinstance(x, tuple)] == ['ordinary', 'l1', 'ordinary']
    entries = [x for x in calls if isinstance(x, tuple)]
    assert [x[1][3] for x in entries] == [10, 20, 30]
    assert [x[1][4] for x in entries] == [222, 111, 222]
    assert entries[0][1][6].data['l1_dispatch']['variant'] == 'ordinary'
    assert calls == ['load', 'validate', entries[0], 'validate', entries[1], 'validate', entries[2]]
    with pytest.raises(ValueError):
        launch(3, 1, 1, 10, 111, {}, None, None, None, object(), object(), 2048)
    assert len([x for x in calls if isinstance(x, tuple)]) == 3


@pytest.mark.parametrize('members', [
    ('kernel.json', 'kernel.npubin'),
    ('__aux_ordinary.json', '__aux_ordinary.npubin', 'kernel.json', 'kernel.npubin'),
    ('kernel.json', 'kernel.npubin', '__aux_ordinary.json', '__aux_ordinary.npubin'),
], ids=['ordinary', 'companion-first', 'companion-last'])
def test_primary_asm_and_metadata_ignore_auxiliary_namespace(monkeypatch, tmp_path, members):
    # Exercise real CompiledKernel construction without loading device handles.
    from triton.compiler import compiler
    from triton.backends.compiler import GPUTarget
    backend = SimpleNamespace(binary_ext='npubin', pack_metadata=lambda meta: {'hash': meta.hash})
    monkeypatch.setattr(compiler, 'make_backend', lambda target: backend)
    metadata = dict(target=dict(backend='npu', arch='Ascend950PR_9589', warp_size=0), hash='primary', name='kernel',
                    kernel_name='kernel')
    files = {
        '__aux_ordinary.json': b'{"wrong":true}', '__aux_ordinary.npubin': b'ordinary', 'kernel.json':
        json.dumps(metadata).encode(), 'kernel.npubin': b'l1'
    }
    group = {}
    for name in members:
        path = tmp_path / name
        path.write_bytes(files[name])
        group[name] = str(path)
    kernel = compiler.CompiledKernel(SimpleNamespace(), group, 'primary')
    assert kernel.kernel == b'l1' and kernel.metadata.hash == 'primary'
    assert kernel.asm == {'npubin': b'l1'}
    assert kernel.metadata_group is group
    assert kernel.module is None and kernel.function is None


def test_batch_baseline_publishes_companion_members_atomically(monkeypatch, tmp_path):
    from triton.backends.ascend.block_batching_worker import baseline_writer
    from triton.runtime.cache import FileCacheManager
    from triton.compiler import compiler
    from triton.backends.compiler import GPUTarget

    monkeypatch.setattr(compiler, "make_backend",
                        lambda target: SimpleNamespace(binary_ext="npubin", pack_metadata=lambda metadata: {}))
    cache = FileCacheManager(str(tmp_path / "cache"))
    src = SimpleNamespace(name="kernel")
    meta = dict(hash="variant", name=src.name, kernel_name=src.name, target=GPUTarget("npu", "Ascend950PR_9589", 0))
    dispatch.prepare_companion(meta, dict(meta), b"ordinary", b"primary")
    with baseline_writer(cache) as writer:
        group = {name: writer.put(payload, name) for name, payload in meta.pop("_auxiliary_payloads").items()}
        group["kernel.json"] = writer.put(json.dumps(meta, default=vars), "kernel.json", binary=False)
        group["kernel.npubin"] = writer.put(b"primary", "kernel.npubin")
        compiled = writer.commit(src, group, meta["hash"])
    assert compiled.kernel == b"primary"
    cached = cache.get_group("kernel.json")
    assert set(cached) == {"kernel.json", "kernel.npubin", dispatch.BINARY, dispatch.METADATA}
    assert Path(cached[dispatch.BINARY]).read_bytes() == b"ordinary"
