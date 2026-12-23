"""Launch-time profitability selection over two complete, cached executables.

Safety guards run before selection. UNKNOWN retains L1. Proved at-most-one work tile per AIV or a strict score
below 40 selects ordinary code. This module neither constructs nor repairs device IR.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Literal, Optional, TypedDict

from .l1_scoring import validate_candidate_score
from .l1_native_score import prepare

POLICY = 'programmed_gm_l1_and_work_tiles_v2'
BINARY = '__aux_ordinary.npubin'
METADATA = '__aux_ordinary.json'


class DispatchDecision(TypedDict):
    version: int
    policy: str
    variant: Literal['ordinary', 'l1']
    reason: str
    score: Optional[float]


def needs_companion(candidate):
    validate_candidate_score(candidate)
    kind = candidate['geometry'].get('kind')
    # Depth is launch-dependent even when work is unknown or the transfer score
    # is static. Unsupported metadata/loop trip domains remain single-variant.
    return kind in ('program_tiles', 'flat_tiles', 'tiles_2d', 'persistent_tiles')



def valid_companion_path(value):
    if not isinstance(value, str):
        return False
    path = PurePosixPath(value)
    return (len(path.parts) == 2 and not path.is_absolute() and
            path.parts[0].endswith('.ordinary') and path.parts[0] != '.ordinary' and
            path.parts[1] == 'kernel.o' and str(path) == value and '\\' not in value)


def validate_descriptor(record, candidate):
    if not (isinstance(record, dict) and set(record) == {'version', 'policy', 'ordinary_binary'} and
            type(record['version']) is int and record['version'] == 1 and
            record['policy'] == POLICY and valid_companion_path(record['ordinary_binary']) and
            needs_companion(candidate)):
        raise RuntimeError('invalid L1 staging runtime dispatch descriptor')


def select_variant(candidate, arguments, logical_grid) -> DispatchDecision:
    return dict(version=1, policy=POLICY, **prepare(candidate).select(arguments, logical_grid))


def public_argument_indices(src):
    """Map original Python call positions to the specialized TTAdapter ABI."""
    def index(key):
        if isinstance(key, tuple):
            if len(key) != 1:
                raise RuntimeError('L1 staging dispatch requires a flat public argument ABI')
            key = key[0]
        return src.fn.arg_names.index(key) if isinstance(key, str) else key
    constants = {index(key) for key in getattr(src, 'constants', {})}
    signature = sorted((index(key), ty) for key, ty in src.signature.items())
    if any(isinstance(ty, (tuple, list)) or str(ty).startswith('tensordesc') for _, ty in signature):
        raise RuntimeError('L1 staging dispatch requires a flat public argument ABI')
    public = [i for i, ty in signature if i not in constants and ty != 'constexpr']
    return public


def public_arguments(src, arguments):
    return {abi+2: arguments[i] for abi,i in enumerate(public_argument_indices(src))
            if type(arguments[i]) is int}


def prepare_companion(metadata, ordinary_metadata, binary, l1_binary):
    """Hand companion bytes to the writer owning this compilation's cache transaction."""
    companion = dict(ordinary_metadata)
    for key in list(companion):
        if key.startswith('l1_program_split_') or key in ('l1_dispatch', 'auxiliary_artifacts', 'required_ub_bits'):
            del companion[key]
    companion.update(hash=hashlib.sha256((metadata['hash'] + ':ordinary:' + POLICY).encode()).hexdigest(),
                     enable_l1_staging=False, multibuffer=False,
                     l1_program_split_kind='ordinary', l1_program_split_reason='runtime_profitability_alternative')
    encoded = json.dumps(companion, default=vars, sort_keys=True).encode()
    metadata['_auxiliary_payloads'] = {BINARY: binary, METADATA: encoded}
    metadata['auxiliary_artifacts'] = [BINARY, METADATA]
    metadata['l1_dispatch'] = {
        'version': 1, 'policy': POLICY, 'binary': BINARY, 'metadata': METADATA,
        'ordinary_binary_sha256': hashlib.sha256(binary).hexdigest(),
        'ordinary_metadata_sha256': hashlib.sha256(encoded).hexdigest(),
        'l1_binary_sha256': hashlib.sha256(l1_binary).hexdigest(),
    }


def load_companion(src, metadata):
    """Validate artifact identity, then reuse the normal CompiledKernel loader."""
    from triton.compiler.compiler import CompiledKernel
    from triton.runtime.cache import get_cache_manager
    record = metadata.l1_dispatch
    fields = {'version', 'policy', 'binary', 'metadata', 'ordinary_binary_sha256',
              'ordinary_metadata_sha256', 'l1_binary_sha256'}
    if not (isinstance(record, dict) and set(record) == fields and
            type(record['version']) is int and record['version'] == 1 and record['policy'] == POLICY and
            record['binary'] == BINARY and record['metadata'] == METADATA):
        raise RuntimeError('invalid cached L1 staging dispatch manifest')
    candidate = metadata.l1_program_split_profitability['candidate']
    if not needs_companion(candidate):
        raise RuntimeError('L1 staging dispatch manifest has no launch-dependent decision')
    cache = get_cache_manager(metadata.hash)
    paths = {}
    for name, digest in ((BINARY, record['ordinary_binary_sha256']),
                         (METADATA, record['ordinary_metadata_sha256']),
                         (src.name[:150] + '.npubin', record['l1_binary_sha256'])):
        path = cache.get_file(name)
        if path is None or hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError('missing or inconsistent L1 staging variant: ' + name + '; recompile kernel')
        paths[name] = path
    companion_metadata = json.loads(Path(paths[METADATA]).read_text())
    if (companion_metadata.get('l1_program_split_kind') != 'ordinary' or
            'l1_dispatch' in companion_metadata or
            companion_metadata.get('l1_program_split_runtime_contract') is not None or
            companion_metadata['target'] != metadata.target.__dict__):
        raise RuntimeError('ordinary companion metadata does not match dispatch target')
    return CompiledKernel(src, {'kernel.json': paths[METADATA], 'kernel.npubin': paths[BINARY]},
                          companion_metadata['hash'])


class L1Dispatch:
    """One selection per submission; no mutable last-variant or queue state."""
    def __init__(self, src, metadata, l1_launch, validate_launch, compile_only=False):
        self.src, self.metadata = src, metadata
        self.l1_launch, self.validate_launch = l1_launch, validate_launch
        self.prepared = prepare(metadata.l1_program_split_profitability['candidate'])
        self.public_indices = public_argument_indices(src)
        self.ordinary = load_companion(src, metadata)
        if not compile_only:
            self.ordinary._init_handles()  # Preload before graph capture.

    def decision(self, grid, arguments):
        values = {abi+2: arguments[index] for abi,index in enumerate(self.public_indices)
                  if type(arguments[index]) is int}
        result = dict(version=1, policy=POLICY, **self.prepared.select(values, grid))
        key = 'ordinary_binary_sha256' if result['variant'] == 'ordinary' else 'l1_binary_sha256'
        return dict(result, binary_sha256=self.metadata.l1_dispatch[key])

    def __call__(self, *args):
        self.validate_launch(*args)  # Common valid domain, before any workspace allocation.
        choice = self.decision(args[:3], args[9:])
        selected = list(args)
        if choice['variant'] == 'ordinary':
            selected[4] = self.ordinary.function
            selected[5] = self.ordinary.packed_metadata
            selected[6] = self.ordinary.launch_metadata(args[:3], args[3], *args[9:])
        if selected[6] is not None:
            # Launch metadata belongs to this call; queued work does not consult
            # a process-global or kernel-global last selection.
            selected[6].add(lambda: {'l1_dispatch': choice}, ())
        launch = self.ordinary.run if choice['variant'] == 'ordinary' else self.l1_launch
        return launch(*selected)
