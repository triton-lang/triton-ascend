# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Isolated compilation workers. The parent alone binds and publishes artifacts."""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

I32_MAX = (1 << 31) - 1

_PROTOCOL = 3
_TIMEOUT = 600
_TERMINATION_GRACE = 0.5
_MAX_REPLY = 32 * 1024 * 1024
_LOG_TAIL = 16384
_MANIFEST = 'block_batching.artifacts'
_DECLINE = 'block_batching.decline'
# Extend only for audited, deterministic TTIR failures. Resource limits,
# analysis budgets and abnormal worker exits must remain retryable.
# Unsupported batch ops are rejected by the static operation registry.
_CACHEABLE_DECLINES = frozenset(
    {'MULTI_BLOCK_ENTRY_BODY', 'UNSUPPORTED_ADDRESS_EXPRESSION', 'UNSUPPORTED_BATCH_OP', 'UNSUPPORTED_BYTE_OPERATION'})
# Cost model limits reported by scoring itself. These are raised while reading
# the TTIR, so the same module always reaches the same limit, and the request
# identity carries the backend revision the model ships with.
_DETERMINISTIC_MODEL_LIMITS = frozenset({'dynamic loop trip count in TTIR cost model'})
_BOOTSTRAP = ('import resource; resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); '
              'import site; site.main(); from triton.backends.ascend.block_batching_worker import _worker; _worker()')


class BatchCompileError(RuntimeError):

    def __init__(self, message, *, kind='InternalError', stage='compile'):
        self.kind, self.stage = kind, stage
        super().__init__(f'block batching [{stage}/{kind}]: {message}')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _stage(directory):
    try:
        return (directory / 'stage').read_text()[:128] or 'startup'
    except FileNotFoundError:
        return 'startup'


def _stop_group(process):
    # The vendor compiler may outlive the Python worker. Check the group even
    # when its leader exited first. Reap the directly owned child on every path.
    try:
        os.killpg(process.pid, signal.SIGTERM)
        # Keep the grace period even if the group leader exits immediately;
        # surviving compiler subprocesses still need a chance to stop.
        time.sleep(_TERMINATION_GRACE)
        process.poll()
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    finally:
        process.wait()


def _run_isolated(command, directory, timeout):
    """Drain diagnostics even after the tail fills, and always wait for the exit status."""
    deadline = time.monotonic() + timeout
    log = bytearray()
    try:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    except OSError as exc:
        raise BatchCompileError(f'cannot start worker: {exc}', stage='startup') from exc
    with process as child:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(child.stdout, selectors.EVENT_READ)
                while selector.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise subprocess.TimeoutExpired(command, timeout)
                    chunk = os.read(child.stdout.fileno(), 65536)
                    if chunk:
                        log.extend(chunk)
                        del log[:-_LOG_TAIL]
                    else:
                        selector.unregister(child.stdout)
            code = child.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired as exc:
            _stop_group(child)
            raise BatchCompileError(
                log.decode(errors='replace') or 'candidate deadline expired', kind='Timeout',
                stage=_stage(directory)) from exc
        except BaseException:
            _stop_group(child)
            raise
        if code:
            _stop_group(child)
            kind = 'Signal' if code < 0 else 'InternalError'
            raise BatchCompileError(f'worker exit {code}: {log.decode(errors="replace")}', kind=kind,
                                    stage=_stage(directory))
        return log.decode(errors='replace').strip()


class CompileOutcome:
    """Validate the entire operation-specific reply before interpreting its status."""

    def __init__(self, request, reply, diagnostic=''):
        if not isinstance(reply, dict) or any(
                reply.get(k) != request[k] for k in ('protocol', 'id', 'operation', 'identity')):
            raise BatchCompileError('invalid response identity', kind='ProtocolError')
        self.status, self.payload = reply.get('status'), reply.get('payload')
        if not isinstance(self.payload, dict):
            raise BatchCompileError('invalid response payload', kind='ProtocolError')
        operation = request['operation']
        if self.status == 'InternalError':
            kind = self.payload.get('kind')
            if (kind not in ('InternalError', 'InvalidArtifact', 'ProtocolError')
                    or not isinstance(self.payload.get('message'), str)
                    or not isinstance(self.payload.get('stage'), str)):
                raise BatchCompileError('invalid error response', kind='ProtocolError')
            message = self.payload['message']
            if diagnostic:
                message = f'{message}\n{diagnostic}'
            raise BatchCompileError(message, kind=kind, stage=self.payload['stage'])
        if self.status == 'NotApplicable':
            reason = self.payload.get('reason')
            if not isinstance(reason, str) or (reason not in _CAPABILITIES and reason not in _RESOURCE_REASONS):
                raise BatchCompileError(f'unrecognized refusal {reason!r}', kind='ProtocolError')
            if 'manifest' in self.payload or (operation != 'compile' and reason in _RESOURCE_REASONS):
                raise BatchCompileError('refusal does not match operation', kind='ProtocolError')
        elif self.status == 'Success':
            required = 'manifest' if operation == 'compile' else 'report'
            allowed = {'manifest', 'timings'} if operation == 'compile' else {'report'}
            if not isinstance(self.payload.get(required), dict) or self.payload.keys() - allowed:
                raise BatchCompileError(f'invalid {operation} success payload', kind='ProtocolError')
        else:
            raise BatchCompileError('unknown response status', kind='ProtocolError')


def _attempt(operation, body, *, timeout=None):
    with tempfile.TemporaryDirectory(prefix='triton-batch-worker-') as root:
        directory = Path(root)
        request = dict(protocol=_PROTOCOL, operation=operation, id=uuid4().hex, identity=_digest([operation, body]),
                       body=body)
        (directory / 'request').write_text(json.dumps(request, allow_nan=False))
        diagnostic = _run_isolated(
            [sys.executable, '-S', '-c', _BOOTSTRAP, str(directory)], directory,
            _TIMEOUT if timeout is None else timeout)
        result = directory / 'result'
        try:
            if result.stat().st_size > _MAX_REPLY:
                raise ValueError('worker reply exceeds size limit')
            response = json.loads(result.read_bytes())
        except (OSError, UnicodeError, ValueError) as exc:
            raise BatchCompileError(f'invalid worker reply: {exc}', kind='ProtocolError',
                                    stage=_stage(directory)) from exc
        return CompileOutcome(request, response, diagnostic)


def _report_status(operation, report):
    status = report.get('compile_status')
    if status == ('ANALYZED' if operation == 'analyze' else 'REWRITTEN'):
        return 'Success', dict(report=report)
    if status == 'REJECTED' and report.get('reason') in _CAPABILITIES:
        return 'NotApplicable', dict(reason=report['reason'], report=report)
    raise BatchCompileError(f'unrecognized native {operation} result: {status!r}, {report.get("reason")!r}',
                            stage=operation)


def isolated_report(operation, ttir, factor, axis, policy='semantic_only', cv_batch=False):
    """Analyze immutable source or probe an actual rewrite on a disposable module."""
    if operation not in ('analyze', 'probe') or policy not in ('auto', 'semantic_only') or type(cv_batch) is not bool:
        raise ValueError('invalid block batching report request')
    result = _attempt(operation, dict(ttir=ttir, factor=factor, axis=axis, policy=policy, cv_batch=cv_batch))
    report = result.payload.get('report')
    expected = 'REJECTED' if result.status == 'NotApplicable' else (
        'ANALYZED' if operation == 'analyze' else 'REWRITTEN')
    if (not isinstance(report, dict) or report.get('compile_status') != expected
            or (result.status == 'NotApplicable' and report.get('reason') != result.payload['reason'])
            or report.get('requested_factor') != factor or report.get('requested_axis') != axis
            or report.get('report_version') != 1):
        raise BatchCompileError('invalid native report', kind='ProtocolError', stage=operation)
    return report


def _native_report(operation, body, directory):
    from triton._C.libtriton import ascend, buffer_ir, ir
    from .compiler import distributed
    from .block_batching_report import _has_dot
    context = ir.context()
    ir.load_dialects(context)
    if distributed is not None:
        distributed.ir.load_dialects(context)
    buffer_ir.load_dialects(context)
    ascend.ir.load_dialects(context)
    ascend.load_dialects(context)
    path = directory / 'source.ttir'
    path.write_text(body['ttir'])
    module = ir.parse_mlir_module(str(path), context)
    cv = _has_dot(module)
    if operation == 'analyze':
        report = ascend.passes.ttir.analyze_block_batching(module, body['factor'], body['axis'], cv)
    else:
        report = ascend.passes.ttir.rewrite_block_batching(module, body['factor'], body['axis'], body['policy'], cv, cv
                                                           and body['cv_batch'])
    return _report_status(operation, dict(report))


# These are refusals of a source operation, proof or supported target mode. A new
# compiler diagnostic must be classified deliberately; generated IR/ABI failures
# (e.g. INVALID_BATCH_PLAN and VALUE_MAPPING_MISSING) must propagate as errors.
_CAPABILITIES = frozenset('''
ALREADY_MAPPED ANALYSIS_BUDGET_EXCEEDED BASIC_CONTROL_FLOW_NOT_IMPLEMENTED BASIC_OP_NOT_IMPLEMENTED CROSS_LANE_REORDER
CV_BATCH_LOAD_LAYOUT_NOT_PROVEN CV_BATCH_MASK_LAYOUT_NOT_PROVEN CV_BATCH_MASK_RECTANGLE_NOT_PROVEN
CV_BATCH_QUOTIENT_GROUP_CROSSES_PERIOD CV_BATCH_VOLATILE_TRANSPOSE_NOT_VALIDATED CV_DEVICE_ADDRESS_NOT_PROVEN
CV_DOT_REQUIRED CV_FACTOR_REQUIRES_POWER_OF_TWO CV_INTEGER_BATCH_MATMUL_UNAVAILABLE CV_LOOP_BATCH_MATMUL_DISABLED
CV_MASKED_DOT_COORDINATES_NOT_PROVEN CV_MASKED_LOAD_REQUIRES_ZERO_OTHER CV_OPT_IN_REQUIRED CV_REQUIRES_RANK_TWO_DOT
CV_SHARED_ACCUMULATOR_NOT_VALIDATED CV_SPATIAL_ACCUMULATOR_AXIS_NOT_PROVEN CV_SPATIAL_BROADCAST_AXIS_NOT_PROVEN
CV_SPATIAL_COORDINATE_NOT_PROVEN CV_SPATIAL_DOT_AXIS_NOT_PROVEN CV_SPATIAL_LOAD_AXIS_NOT_PROVEN CV_SPATIAL_MIXED_AXES
CV_SPATIAL_MULTIPLE_COORDINATES CV_SPATIAL_MULTIPLE_PROGRAM_IDS CV_SPATIAL_OPERATION_NOT_SUPPORTED
CV_SPATIAL_PROGRAM_USE_NOT_PROVEN CV_SPATIAL_RECURRENCE_BUDGET_EXCEEDED CV_SPATIAL_REQUIRES_SINGLE_DOT
CV_SPATIAL_REQUIRES_ZERO_ACCUMULATOR CV_SPATIAL_SCALAR_RESULT_NOT_SUPPORTED CV_SPATIAL_STORE_NOT_CONCATENATED
CV_SPATIAL_UNIFORM_INIT_NOT_PROVEN CV_SPATIAL_UNIFORM_VALUE_NOT_PROVEN CV_SPATIAL_UNIFORM_YIELD_NOT_PROVEN
CV_SPATIAL_VARYING_CONTROL CV_STATIC_LANE_CODE_SIZE_EXCEEDED CV_UNSTRUCTURED_MEMORY_MASK CV_UNSUPPORTED_DOT_TYPE
CV_VARYING_LOOP_BOUND CV_BATCH_PADDING_NOT_PROVEN CV_BATCH_REDUCTION_MASK_NOT_PROVEN CV_MASKED_BATCH_MEMORY_LOWERING_UNSUPPORTED
CV_AUTO_BLOCKIFY_NOT_PROVEN CV_GLOBAL_SYNC_NOT_SUPPORTED EXPECTED_SINGLE_PUBLIC_ENTRY FACTOR_EXCEEDS_LANE_CAPACITY
FACTOR_OUT_OF_RANGE G0_MAPPING_CONFLICT HIDDEN_ARGUMENT_CONFLICT INACTIVE_COMBINER_UNSAFE INDEX_LAYOUT_NOT_PROVEN
NESTED_SIGNATURE_NOT_SUPPORTED CUSTOM_CACHE_NOT_SUPPORTED INVALID_AXIS_HINT INVALID_PROGRAM_AXIS INNER_TRIP_COUNT_NOT_INVARIANT LOOP_ACCESS_NOT_PROVEN LOOP_GROUP_CODE_SIZE_EXCEEDED LOOP_MASK_UNIT_MISMATCH
LOOP_NESTING_MISMATCH LOOP_ORIGIN_UNPROVEN LOOP_POINTWISE_MEMORY_VIEW_REQUIRED LOOP_VARIATION_DID_NOT_CONVERGE
LOOP_WITHOUT_MEMORY_ACCESS MASKED_LOAD_REQUIRES_OTHER MASK_NOT_INTERVAL_OR_RECTANGLE MERGED_POINTER_ROOTS
MULTI_AXIS_PROVENANCE_UNPROVEN MULTI_BLOCK_ENTRY_BODY NEW_BYTE_ENDPOINT_UNPROVEN NON_ELEMENT_ALIGNED_LAYOUT
NON_INTEGER_ADDRESS NO_MEMORY_ACCESSES NO_PROGRAM_AXIS POINTER_ROUNDTRIP_NOT_LOWERABLE REGION_DEPTH_EXCEEDED
TENSOR_SHAPE_BUDGET_EXCEEDED UNIFORM_STORE UNKNOWN_POINTER_ROOT UNNORMALIZED_BOUNDARY_CHECK UNPROVEN_LANE_SEGMENT_BOUND
UNPROVEN_LOOP_COALESCING UNPROVEN_MEMORY_NONINTERFERENCE UNPROVEN_POSITIVE_LOOP_STEP UNSUPPORTED_ADDRESS_EXPRESSION
UNSUPPORTED_BATCH_OP UNSUPPORTED_BLOCK_POINTER_FLOW UNSUPPORTED_BLOCK_POINTER_TYPE UNSUPPORTED_BYTE_OPERATION
UNSUPPORTED_CALL UNSUPPORTED_COMBINER_TYPE UNSUPPORTED_EFFECT UNSUPPORTED_ENTRY_SIGNATURE UNSUPPORTED_EXTERNAL_FUNCTION
UNSUPPORTED_INDEX_CAPTURE UNSUPPORTED_INDEX_RESHAPE UNSUPPORTED_LAYOUT_HINT UNSUPPORTED_MODULE_OPERATION
UNSUPPORTED_NAN_REDUCTION_COMBINER UNSUPPORTED_OPERATION_ATTRIBUTE UNSUPPORTED_POINTER_BITCAST UNSUPPORTED_POINTER_TYPE
UNSUPPORTED_REDUCTION UNSUPPORTED_REDUCTION_COMBINER UNSUPPORTED_REDUCTION_RETURN_CAPTURE UNSUPPORTED_REDUCTION_TYPE
UNSUPPORTED_REGION_CAPTURE UNSUPPORTED_REGION_SHAPE UNSUPPORTED_RESULT_SCHEMA UNSUPPORTED_TYPE_OR_RANK UNUSED_BATCH_AXIS
VALUE_VARIATION_UNKNOWN VARYING_CONTROL_CONDITION VARYING_INDEX_NOT_IMPLEMENTED VARYING_LOOP_BOUND
VV_AGGREGATION_ANALYSIS_BUDGET_EXCEEDED VV_AGGREGATION_DOMAIN_NOT_PROVEN VV_MULTI_AXIS_REDUCTION_NOT_SUPPORTED
VV_SCAN_DOMAIN_NOT_SUPPORTED VV_POINTWISE_MEMORY_VIEW_REQUIRED VV_SYMBOLIC_LAYOUT_NOT_PROVEN VV_INDIRECT_MEMORY_NOT_SUPPORTED UNSUPPORTED_FINAL_EXECUTION_MODE
'''.split())
_RESOURCE_REASONS = ('LAYOUT_TARGET_RESOURCE_REJECTED', 'CV_TARGET_RESOURCE_REJECTED', 'VV_TARGET_RESOURCE_REJECTED')


@dataclass(frozen=True)
class BatchDecline:
    """A modeled stage result. Construction rejects unknown and contradictory reasons."""
    reason: str
    stage: str
    analysis: dict = None
    diagnostic: str = None
    factor: int = None
    axis: int = None

    def __post_init__(self):
        if self.reason not in _CAPABILITIES and self.reason not in _RESOURCE_REASONS:
            raise BatchCompileError(self.reason, stage=self.stage)
        if self.reason in _RESOURCE_REASONS and (self.stage != 'npubin' or not self.diagnostic):
            raise BatchCompileError('resource decline without matching evidence', stage=self.stage)

    def payload(self):
        return {key: value for key, value in vars(self).items() if value is not None}


def _classify(error, stage):
    from triton.compiler.errors import MLIRCompilationError
    cause = error
    while isinstance(cause, MLIRCompilationError) and cause.__cause__ is not None:
        cause = cause.__cause__
    evidence = []
    for stream in ('stdout', 'stderr'):
        value = getattr(cause, stream, None)
        if value:
            value = value.decode(errors='replace') if isinstance(value, bytes) else str(value)
            evidence.append(f'{stream}: {value[-_LOG_TAIL:]}')
    return 'InternalError', dict(kind=getattr(cause, 'kind', 'InternalError'), stage=getattr(cause, 'stage', stage),
                                 message='\n'.join([str(cause)[:_LOG_TAIL], *evidence]))


def _variant_key(source, backend, options, env_vars):
    from triton.runtime.cache import get_cache_key
    return hashlib.sha256(get_cache_key(source, backend, options, env_vars).encode()).hexdigest()


def _baseline_environment(source, backend, baseline_options, baseline):
    """Recover the submitted compiler environment from a cold or cached F1 result."""
    if baseline.metadata.hash != baseline.hash:
        raise BatchCompileError('baseline metadata disagrees with its cache key', kind='InvalidArtifact', stage='bind')
    # Triton flattens its uppercase cache environment into the kernel metadata.
    # Prove that projection against F1's actual key before using it in a child.
    env_vars = {key: value for key, value in baseline.metadata._asdict().items() if key.isupper()}
    normalized = backend.parse_options(dict(baseline_options, **source.parse_options()))
    if _variant_key(source, backend, normalized, env_vars) == baseline.hash:
        return env_vars
    return None


def _artifact_manifest(group, directory, variant):
    files = {}
    for name, location in group.items():
        path = Path(location)
        if not path.is_file() or path.is_symlink() or path.resolve() != directory / name or Path(name).name != name:
            raise ValueError(f'invalid candidate artifact: {name}')
        files[name] = dict(size=path.stat().st_size, digest=_file_digest(path))
    return dict(version=_PROTOCOL, variant=variant, files=files)


def _checked_group(manifest, directory, variant, name):
    """Read a complete immutable generation; the cache's get_group can omit missing files."""
    try:
        entries = manifest['files']
        if manifest['version'] != _PROTOCOL or manifest['variant'] != variant or not isinstance(entries, dict):
            raise ValueError('manifest identity')
        if not {f'{name}.json', f'{name}.npubin'}.issubset(entries):
            raise ValueError('missing metadata or binary')
        allowed = {f'{name}.{ext}' for ext in ('json', 'npubin', 'source', 'ttir', 'ttadapter')}
        if not entries.keys() <= allowed:
            raise ValueError('unexpected artifact names')
        group = {key: str(directory / key) for key in entries}
        if _artifact_manifest(group, directory, variant) != manifest:
            raise ValueError('artifact checksum or size changed')
        with (directory / f'{name}.npubin').open('rb') as stream:
            if stream.read(4) != b'\x7fELF':
                raise ValueError('missing ELF binary header')
        return group
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise BatchCompileError(str(error), kind='InvalidArtifact', stage='validate') from error


def _knob_overrides(group):
    # A fresh interpreter already inherits the parent's environment. An unset
    # variable and an explicitly set default can mean different things to CANN.
    return {name: value for name, value in vars(group).items() if name in group.knob_descriptors}


def _restore_knobs(knobs, body):
    # Restore the Python view without invoking setters that write to os.environ.
    vars(knobs.compilation).update(body['knobs'])
    knobs.compilation.instrumentation_mode = body['instrumentation_mode']
    vars(knobs.ascend).update(body['ascend_knobs'])
    vars(knobs.cache).update(dir=body['cache_dir'], dump_dir=body['dump_dir'])
    vars(knobs.autotuning).update(body['autotuning_knobs'])
    knobs.propagate_env = body['propagate_env']


_active_attempt = ContextVar('ascend_batch_compiler_attempt', default=None)


class _CandidateStages:
    """Child-only cache and stage binding for a single call to Triton's compiler."""

    def __init__(self, source, directory, writer, prepared=None):
        self.source, self.directory, self.writer = source, directory, writer
        self.prepared = prepared
        self.index_root = directory / 'core-cache'
        self.decline = None
        self.stop = Exception('candidate stage declined')

    def bind_writer(self, source, index, options):
        from triton import knobs
        if (source is not self.source or options.block_batching_factor <= 1
                or Path(index.cache_dir).parent != self.index_root):
            raise BatchCompileError('worker stage writer identity mismatch', stage='cache')
        # The core retains its private group manager. Backend tools and dumps use
        # the original configuration for the actual compiler stages.
        vars(knobs.cache)['dir'] = self.original_cache_dir
        return self.writer

    def wrap(self, ext, stage):

        def run(module, metadata):
            (self.directory / 'stage').write_text(ext)
            if ext == 'ttir' and self.prepared is not None:
                result = _restore_ttir(self.prepared, metadata, module.context, self.directory)
            else:
                result = stage(module, metadata)
            if isinstance(result, BatchDecline):
                if result.stage != ext:
                    raise BatchCompileError('decline does not match the running stage', stage=ext)
                self.decline = result
                raise self.stop
            return result

        return run

    def compile(self, compile_single, target, options, env_vars):
        from triton import knobs
        from triton.compiler.errors import MLIRCompilationError
        # The request directory is private and new, so no existing ordinary
        # group can be hit. The parent separately owns the generation directory.
        self.index_root.mkdir()
        if any(Path(self.writer.cache_dir).iterdir()):
            raise BatchCompileError('candidate generation is not empty', stage='cache')
        self.original_cache_dir = knobs.cache.dir
        token = _active_attempt.set(self)
        try:
            vars(knobs.cache)['dir'] = str(self.index_root)
            with ExitStack() as build_stack:
                return compile_single(self.source, target, options, _env_vars=env_vars, build_stack=build_stack)
        except MLIRCompilationError as error:
            if error.__cause__ is self.stop and self.decline is not None:
                return self.decline
            raise
        finally:
            vars(knobs.cache)['dir'] = self.original_cache_dir
            _active_attempt.reset(token)


def _worker_input(body, directory):
    from triton import knobs
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import make_backend
    from .block_batching_source import FrozenSource
    from .reuse.snapshot import decode
    target = GPUTarget(**body['target'])
    source = FrozenSource.from_wire(body['source'], directory)
    _restore_knobs(knobs, body)
    options = decode(body['options'])
    backend = make_backend(target)
    normalized = backend.parse_options(dict(options))
    if normalized.block_compile_context is None:
        raise ValueError('candidate worker requires explicit block_compile_context')
    if _variant_key(source, backend, normalized, body['env_vars']) != body['variant']:
        raise ValueError('worker source, backend, options or environment differ')
    return source, backend, options, normalized


def _compile(body, directory):
    from dataclasses import asdict
    from triton import knobs
    from triton.compiler.compiler import _compile as compile_single
    from triton.runtime.cache import FileCacheManager
    source, backend, options, normalized = _worker_input(body, directory)
    prepared = body.get('prepared')
    if prepared is not None:
        _check_ttir(prepared, body['variant'], normalized)
    target = backend.target
    cache = FileCacheManager(body['stage_key'])
    stage_dir = Path(cache.cache_dir).resolve()
    timings = {}
    if body['timing']:

        def collect(**kwargs):
            timings.update(asdict(kwargs['times']))

        knobs.compilation.listener = collect
    candidate = _CandidateStages(source, directory, cache, prepared).compile(compile_single, target, options,
                                                                             body['env_vars'])
    if isinstance(candidate, BatchDecline):
        return 'NotApplicable', candidate.payload()
    if candidate.hash != body['variant']:
        raise ValueError('compiled candidate identity differs')
    manifest = _artifact_manifest(candidate.metadata_group, stage_dir, candidate.hash)
    return 'Success', dict(manifest=manifest, timings=timings)


def _worker():
    # The bootstrap sets the core limit before Python processes site imports.
    directory = Path(sys.argv[1])
    request = json.loads((directory / 'request').read_bytes())
    operation, body = request['operation'], request['body']
    (directory / 'stage').write_text(operation)
    try:
        if request['protocol'] != _PROTOCOL or request['identity'] != _digest([operation, body]):
            raise ValueError('invalid request identity')
        if operation == 'compile':
            status, payload = _compile(body, directory)
        elif operation in ('analyze', 'probe'):
            status, payload = _native_report(operation, body, directory)
        elif operation == 'select':
            from .block_auto import _select_ttir
            source, backend, options, _ = _worker_input(body, directory)
            report = _select_ttir(backend, source, options, body['env_vars'], body['contract'],
                                  body['scalar_arguments'], Path(body['output']))
            status, payload = 'Success', dict(report=report)
        else:
            raise ValueError('unknown worker operation')
    except Exception as error:
        status, payload = _classify(error, _stage(directory))
    reply = {key: request[key] for key in ('protocol', 'id', 'identity', 'operation')}
    reply.update(status=status, payload=payload)
    (directory / 'result').write_text(json.dumps(reply, allow_nan=False))


def _remove_stage(directory):
    if directory.exists():
        shutil.rmtree(directory)


@contextmanager
def _cache_lock(directory):
    """Serialize group reads and publication, never compilation, for one key."""
    import fcntl
    locks = directory.parent / '.block-locks'
    locks.mkdir(parents=True, exist_ok=True)
    previous = directory.parent / '.block-staging' / (directory.name + '.previous')
    with (locks / directory.name).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Recover a writer interrupted between the two directory renames.
        if previous.exists():
            if directory.exists() and any(directory.glob('__grp__*.json')):
                _remove_stage(previous)
            else:
                if directory.exists():
                    directory.rmdir()  # Only an empty cache-manager placeholder is removable.
                previous.replace(directory)
        yield previous


@contextmanager
def flat_cache(variant):
    from triton import knobs
    from triton.runtime.cache import FileCacheManager, get_cache_manager, _base32
    directory = Path(knobs.cache.dir).resolve() / _base32(variant)
    with _cache_lock(directory):
        cache = get_cache_manager(variant)
        if type(cache) is not FileCacheManager or Path(cache.cache_dir).resolve() != directory:
            raise BatchCompileError('nonlocal block cache', kind='InvalidArtifact', stage='cache')
        yield cache


def _new_stage(cache):
    from triton.runtime.cache import FileCacheManager
    directory = Path(cache.cache_dir).resolve().parent / '.block-staging' / uuid4().hex
    return FileCacheManager(str(directory))


def _publish_artifacts(cache, stage, group, manifest=None):
    """Move validated files into the ordinary key directory without copying bytes."""
    from triton.runtime.cache import FileCacheManager
    directory = Path(cache.cache_dir).resolve()
    flat = {name: str(directory / name) for name in group}
    metadata_name, = (name for name in group if name.endswith('.json'))
    writer = FileCacheManager(str(stage))
    writer.put_group(metadata_name, flat)
    if manifest is not None:
        writer.put(json.dumps(manifest), _MANIFEST, binary=False)
    with _cache_lock(directory) as previous:
        if directory.exists():
            directory.replace(previous)
        try:
            stage.replace(directory)
        except BaseException:
            # A signal can arrive after rename committed. Never remove the new
            # visible group; a later reader can discard its previous backup.
            if not directory.exists() and previous.exists():
                previous.replace(directory)
            raise
        _remove_stage(previous)
    return flat


class _BaselineWriter:
    """Stage F1 through the existing compiler and publish before its listener runs."""

    def __init__(self, cache):
        self.cache = cache
        self.writer = _new_stage(cache)

    def __getattr__(self, name):
        return getattr(self.writer, name)

    def commit(self, source, group, variant):
        from triton.compiler.compiler import CompiledKernel
        stage = Path(self.writer.cache_dir)
        # Forced compilation can inherit old IR entries from get_group(). Only
        # files produced in this attempt belong to the replacement directory.
        group = {name: path for name, path in group.items() if Path(path).parent == stage}
        result = CompiledKernel(source, group, variant)
        if result.metadata.hash != variant:
            raise BatchCompileError('baseline artifact identity mismatch', kind='InvalidArtifact', stage='cache')
        result.metadata_group = _publish_artifacts(self.cache, stage, group)
        return result


@contextmanager
def baseline_writer(cache):
    writer = _BaselineWriter(cache)
    try:
        yield writer
    finally:
        _remove_stage(Path(writer.cache_dir))


def _worker_request(backend, source, options, env_vars, variant):
    from dataclasses import asdict
    from triton import knobs
    from .reuse.snapshot import encode
    return dict(source=source.to_wire(), target=asdict(backend.target), env_vars=env_vars,
                options=encode(dict(options)), variant=variant, cache_dir=str(Path(knobs.cache.dir).resolve()),
                dump_dir=str(Path(knobs.cache.dump_dir).resolve()), knobs=_knob_overrides(knobs.compilation),
                instrumentation_mode=knobs.compilation.instrumentation_mode, ascend_knobs=_knob_overrides(knobs.ascend),
                autotuning_knobs=_knob_overrides(knobs.autotuning), propagate_env=knobs.propagate_env)


def _plan_decline_payload(decline):
    # Axis and factor identify the variant, not the compiler diagnostic.
    return {k: v for k, v in decline.items() if k not in ('axis', 'factor')}


def _cacheable_decline(payload, *, reasons=_CACHEABLE_DECLINES):
    return (isinstance(payload, dict) and payload.keys() <= {'reason', 'stage', 'analysis'}
            and payload.get('stage') == 'ttir' and payload.get('reason') in reasons
            and ('analysis' not in payload or isinstance(payload['analysis'], dict)))


def _candidate_cache(variant):
    from triton.runtime.cache import get_cache_manager
    return get_cache_manager(_digest(['batch_artifacts', _PROTOCOL, variant]))


def _remember_decline(cache, variant, payload):
    # Replaying a cached selection re-reports its declines, so only write when
    # the stored record is absent or says something else. Rewriting an identical
    # record would swap the inode and bump mtime, which strict AOT cache
    # inventories compare and report as a modified artifact.
    if _cacheable_decline(payload) and _cached_decline(cache, variant) != payload:
        cache.put(json.dumps(dict(version=_PROTOCOL, variant=variant, decline=payload, digest=_digest(payload))),
                  _DECLINE, binary=False)


def _pack_ttir(module, metadata, output):
    from triton._C.libtriton import ascend
    data = ascend.serialize_block_input(module)
    with output.open('xb') as stream:
        stream.write(data)
    return dict(variant=metadata['hash'], digest=hashlib.sha256(data).hexdigest(), report=metadata['block_batching'])


def _check_ttir(prepared, variant, options):
    """Bind the selected frontend to exactly the candidate being compiled."""
    report = prepared['report']
    if (prepared.keys() != {'variant', 'digest', 'path', 'report'} or prepared['variant'] != variant
            or report.get('plan_id') != variant or report.get('compile_status') != 'REWRITTEN'
            or report.get('owner') != 'block_batching'
            or report.get('candidate_factor') != options.block_batching_factor
            or report.get('requested_axis') != options.block_batching_axis
            or report.get('selected_axis') not in (0, 1, 2)):
        raise BatchCompileError('selected TTIR identity differs', kind='InvalidArtifact', stage='ttir')


def _restore_ttir(prepared, metadata, context, directory):
    from triton._C.libtriton import ir
    if metadata['hash'] != prepared['variant']:
        raise BatchCompileError('prepared TTIR cache identity differs', kind='InvalidArtifact', stage='ttir')
    path = directory / 'selected.ttir'
    data = Path(prepared['path']).read_bytes()
    if hashlib.sha256(data).hexdigest() != prepared['digest']:
        raise BatchCompileError('selected TTIR bytes changed', kind='InvalidArtifact', stage='ttir')
    path.write_bytes(data)
    module = ir.parse_mlir_module(str(path), context)
    module.context = context
    metadata['block_batching'] = prepared['report']
    return module


def _cached_decline(cache, variant):
    path = cache.get_file(_DECLINE)
    if path:
        try:
            record = json.loads(Path(path).read_bytes())
            payload = record['decline']
            if (_cacheable_decline(payload) and type(record['version']) is int
                    and record == dict(version=_PROTOCOL, variant=variant, decline=payload, digest=_digest(payload))):
                return payload
        except (OSError, ValueError, KeyError, TypeError):
            pass  # Incomplete or stale negative entries require fresh analysis.
    return None


class CandidateCompiler:
    """Own one bundle request and at most one resource-directed retry."""

    def __init__(self, backend, source, env_vars, *, prepared=None):
        self.backend, self.source, self.env_vars = backend, source, dict(env_vars)
        self.prepared = prepared

    def _variant(self, options, pending, *, cached_only=False):
        from triton import knobs
        from triton.compiler.compiler import CompileTimer

        listener = knobs.compilation.listener
        timer = CompileTimer() if listener else None
        normalized = self.backend.parse_options(dict(options))
        variant = _variant_key(self.source, self.backend, normalized, self.env_vars)
        if self.prepared is not None:
            _check_ttir(self.prepared, variant, normalized)
        name = self.source.name[:150]
        if Path(name).name != name or not name:
            raise BatchCompileError('invalid candidate artifact basename', kind='InvalidArtifact')
        with ExitStack() as reading:
            cache = reading.enter_context(flat_cache(variant))
            index = cache.get_file(_MANIFEST)
            if index and not knobs.compilation.always_compile:
                try:
                    manifest = json.loads(Path(index).read_bytes())
                    group = _checked_group(manifest, Path(cache.cache_dir).resolve(), variant, name)
                except (OSError, ValueError, TypeError, KeyError) as error:
                    raise BatchCompileError(f'invalid published index: {error}', kind='InvalidArtifact',
                                            stage='cache') from error
                # Keep the read lock until CompiledKernel has read the complete
                # group and the parent has bound its execution contract.
                pending.enter_context(reading.pop_all())
                return None, (cache, None, group, variant, timer.end() if timer else None)
        if cached_only:
            return None, None
        decline_cache = _candidate_cache(variant)
        if not knobs.compilation.always_compile:
            refusal = _cached_decline(decline_cache, variant)
            if refusal is not None:
                return refusal, None
        body = _worker_request(self.backend, self.source, options, self.env_vars, variant)
        if self.prepared is not None:
            body['prepared'] = self.prepared
        stage_dir = Path(_new_stage(cache).cache_dir).resolve()
        body.update(stage_key=str(stage_dir), timing=bool(listener))
        pending.callback(_remove_stage, stage_dir)
        outcome = _attempt('compile', body)
        if outcome.status == 'NotApplicable':
            refusal = outcome.payload
            if (refusal['reason'] == 'LAYOUT_TARGET_RESOURCE_REJECTED'
                    and (refusal.get('stage') != 'npubin' or refusal.get('factor') != normalized.block_batching_factor
                         or refusal.get('axis') != normalized.block_batching_axis
                         or normalized.block_batching_layout != 'auto')):
                raise BatchCompileError('layout refusal does not match the attempt', kind='ProtocolError')
            if refusal['reason'] in _RESOURCE_REASONS and (refusal.get('stage') != 'npubin'
                                                           or not isinstance(refusal.get('diagnostic'), str)):
                raise BatchCompileError('invalid resource refusal evidence', kind='ProtocolError')
            _remember_decline(decline_cache, variant, refusal)
            return refusal, None
        manifest = outcome.payload['manifest']
        group = _checked_group(manifest, stage_dir, variant, name)
        try:
            timings = knobs.CompileTimes(**outcome.payload['timings']) if timer else None
        except (KeyError, TypeError) as error:
            raise BatchCompileError('invalid compilation timing record', kind='ProtocolError') from error
        return None, (cache, dict(stage=stage_dir, manifest=manifest), group, variant, timings)

    def compile(self, baseline, options, request, positions, *, allow_layout_retry=True, cached_only=False):
        with ExitStack() as pending:
            return self._compile_and_bind(baseline, options, request, positions, pending, allow_layout_retry,
                                          cached_only)

    def _compile_and_bind(self, baseline, options, request, positions, pending, allow_layout_retry=True,
                          cached_only=False):
        from triton import knobs
        from triton.compiler.compiler import CompiledKernel, _notify_compilation_listener
        from .block_batching import BatchKernel, IMPLEMENTATION_VERSION
        from .block_batching_report import validated_candidate_report
        options = dict(options)
        try:
            if cached_only:
                decline, compiled = self._variant(options, pending, cached_only=True)
                if compiled is None:
                    return None
            else:
                decline, compiled = self._variant(options, pending)
            retry = None
            if (allow_layout_retry and decline and decline['reason'] == 'LAYOUT_TARGET_RESOURCE_REJECTED'
                    and decline.get('stage') == 'npubin' and decline.get('factor') == request.factor
                    and decline.get('axis') == request.axis and options.get('block_batching_layout', 'auto') == 'auto'):
                retry = {key: decline[key] for key in ('reason', 'stage', 'diagnostic')}
                pending.close()
                decline, compiled = self._variant(dict(options, block_batching_layout='semantic_only'), pending)
            if decline:
                return rejected_bundle(baseline, request, decline, positions, retry)
            cache, record, group, variant, timings = compiled
            try:
                candidate = CompiledKernel(self.source, group, variant)
                normalized = self.backend.parse_options(dict(options))
                if (candidate.metadata.hash != variant or self.backend.target != candidate.metadata.target or
                        candidate.metadata.block_batching_backend_revision != normalized.block_batching_backend_revision
                        or json.dumps(candidate.metadata.block_compile_context) != json.dumps(
                            normalized.block_compile_context)):
                    raise ValueError('artifact metadata disagrees with candidate identity')
                report = validated_candidate_report(candidate, request, IMPLEMENTATION_VERSION)
                if retry:
                    report['layout'] = dict(report['layout'], requested_policy='auto', selected_policy='semantic_only',
                                            compile_fallback=retry)
                bundle = BatchKernel(baseline, candidate, request, report, positions, publish_manifest=False)
            except Exception as exc:
                raise BatchCompileError(str(exc), kind='InvalidArtifact', stage='bind') from exc
        except BatchCompileError as error:
            # F1 is already compiled. Release private artifacts and cache locks
            # before falling back; publication and listener errors still propagate.
            pending.close()
            decline = dict(reason='CANDIDATE_COMPILATION_FAILED', failure_kind=error.kind, stage=error.stage,
                           diagnostic=str(error))
            return rejected_bundle(baseline, request, decline, positions)
        if record is not None:
            group = _publish_artifacts(cache, record['stage'], group, record['manifest'])
            candidate.metadata_group = group
        pending.close()
        bundle.publish_manifest()
        if knobs.compilation.listener:
            _notify_compilation_listener(knobs.compilation.listener, src=self.source,
                                         metadata=candidate.metadata._asdict(), metadata_group=group, times=timings,
                                         cache_hit=record is None)
        return bundle


# Prepare and compile a baseline/candidate bundle.
def analyze_request(mod, request, binding=None, *, report_listener=None):
    """Run native preflight in a worker. Observe its completed report in the caller."""
    if request.factor == 1:
        return {
            "report_version": 1, "compile_status": "DISABLED", "requested_factor": 1, "requested_axis": request.axis,
            "applied_factor": 1, "owner": "none", "reason": "DISABLED"
        }
    # MLIR shapes and the native launch contract use signed i32 extents.
    # A positive Python integer outside that capability is not a config error.
    if request.factor > I32_MAX:
        return {
            "report_version": 1, "compile_status": "REJECTED", "requested_factor": request.factor, "requested_axis":
            request.axis, "applied_factor": 1, "owner": "none", "reason": "FACTOR_OUT_OF_RANGE"
        }
    if binding is not None:
        from types import BuiltinFunctionType
        analyze = getattr(binding, 'analyze_block_batching', None)
        if analyze is None:
            raise RuntimeError("block_batching requires a matching rebuilt Ascend C++ extension")
        # An arbitrary Python wrapper may itself call native MLIR. Only the
        # canonical pybind function can be reconstructed in the new interpreter.
        native_analyze = None
        if isinstance(analyze, BuiltinFunctionType):
            from triton._C.libtriton import ascend
            native_analyze = getattr(ascend.passes.ttir, 'analyze_block_batching', None)
        if analyze is not native_analyze:
            raise BatchCompileError(
                'custom analysis bindings cannot be reconstructed in the worker. '
                'use report_listener to observe native reports', kind='UnsupportedBinding', stage='analyze')
    report = isolated_report('analyze', str(mod), request.factor, request.axis)
    if report_listener is not None:
        from copy import deepcopy
        report_listener(deepcopy(report))
    return report


def probe_request(mod, request, layout_policy='semantic_only', cv_batch_matmul=False):
    if request.factor == 1 or request.factor > I32_MAX:
        return analyze_request(mod, request)
    return isolated_report('probe', str(mod), request.factor, request.axis, layout_policy, cv_batch_matmul)


def _runtime_positions(src):
    constants = getattr(src, "constants", {})
    result = []
    for index, name in enumerate(src.fn.arg_names):
        signature = src.signature.get(name, src.signature.get(index))
        if not isinstance(signature, str):
            return BatchDecline("NESTED_SIGNATURE_NOT_SUPPORTED", "signature")
        if signature != "constexpr" and (index, ) not in constants and index not in constants and name not in constants:
            result.append(index)
    return result


def _freeze_source(backend, src, baseline_options, backend_revision, *, scalar_positions=()):
    """Generate frontend IR once, then parse the same immutable snapshot per variant."""
    import hashlib
    from triton._C.libtriton import ascend, ir
    from triton.compiler.compiler import ASTSource
    from triton.runtime.cache import get_cache_manager
    if not isinstance(src, ASTSource) or hasattr(src, "block_batching_source_hash"):
        return src
    options = backend.parse_options(baseline_options)
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = src.make_ir(backend.target, options, backend.get_codegen_implementation(options), backend.get_module_map(),
                         context)
    # Vendor-compatible text deliberately omits newer LLVM properties. Use
    # lossless bytecode for compiler-internal snapshots (including tl.assume).
    data = ascend.serialize_block_input(module)
    fingerprint = hashlib.sha256((src.hash() + "\n" + backend_revision + "\n").encode() + data).hexdigest()
    from triton.runtime.cache import FileCacheManager
    cache = get_cache_manager(fingerprint)
    if type(cache) is not FileCacheManager:
        return BatchDecline("CUSTOM_CACHE_NOT_SUPPORTED", "freeze")
    # The fingerprint digests this snapshot, so an entry already stored under it
    # is byte-identical. Rewriting it would swap the inode and bump mtime, which
    # strict AOT cache inventories compare and report as a modified artifact.
    path = cache.get_file("block_batching.original.ttir")
    if path is None:
        path = cache.put(data, "block_batching.original.ttir", binary=True)

    from .block_batching_source import FrozenSource
    frozen = FrozenSource(src, path, fingerprint, hashlib.sha256(data).hexdigest())
    if scalar_positions:
        frozen.block_auto_data_arguments = tuple(
            src.fn.arg_names[scalar_positions[i]]
            for i in ascend.block_data_only_arguments(module, len(scalar_positions)))
    return frozen


def rejected_bundle(baseline, request, decline, positions=(), retry=None):
    from .block_batching import BatchKernel
    reason = decline['reason']
    report = dict(report_version=1, compile_status='REJECTED', owner='none', requested_factor=request.factor,
                  requested_axis=request.axis, applied_factor=1, reason=reason)
    if decline.get('analysis') is not None:
        report['candidate_analysis'] = decline['analysis']
    if 'diagnostic' in decline:
        report.update(backend_diagnostic=decline['diagnostic'], stage=decline['stage'])
    if 'failure_kind' in decline:
        report['failure_kind'] = decline['failure_kind']
    if retry:
        report['layout'] = dict(requested_policy='auto', selected_policy='baseline', compile_fallback=retry)
    return BatchKernel(baseline, None, request, report, positions)


def _freeze_refusal(normalized):
    from triton import knobs
    if knobs.compilation.override or getattr(normalized, 'ir_override', None):
        return 'IR_OVERRIDE_NOT_SUPPORTED'
    if knobs.cache.manager_class is not None or knobs.cache.remote_manager_class is not None:
        return 'CUSTOM_CACHE_NOT_SUPPORTED'
    return None


def _candidate_refusal(backend, src, normalized):
    from .block_batching import supports_target
    from .utils import backend_policy
    if not supports_target(backend.target.arch):
        return 'TARGET_NOT_VALIDATED'
    if normalized.is_pure_simt or normalized.compile_mode == 'simt_only':
        return 'SIMT_NOT_SUPPORTED'
    if backend_policy not in (None, 'torch_npu'):
        return 'FRAMEWORK_NOT_VALIDATED'
    if not hasattr(src, 'fn'):
        return 'AST_SOURCE_REQUIRED'
    return None


def compile_bundle(backend, src, options, compile_variant):
    from .block_batching import BatchRequest
    request = BatchRequest(options.get('block_batching_factor', 1), options.get('block_batching_axis', -1))
    if request.factor == 1:
        return compile_variant(dict(options), src)
    normalized = backend.parse_options(dict(options))
    baseline_options = dict(options, block_batching_factor=1, block_batching_axis=-1)
    baseline_options.pop('block_batching_grid', None)
    refusal = _freeze_refusal(normalized)
    frozen = src if refusal else _freeze_source(backend, src, baseline_options,
                                                normalized.block_batching_backend_revision)
    if isinstance(frozen, BatchDecline):
        refusal, frozen = frozen.reason, src
    baseline = compile_variant(baseline_options, frozen)
    refusal = refusal or _candidate_refusal(backend, src, normalized)
    if refusal:
        return rejected_bundle(baseline, request, dict(reason=refusal))
    positions = _runtime_positions(src)
    if isinstance(positions, BatchDecline):
        return rejected_bundle(baseline, request, positions.payload())
    env_vars = _baseline_environment(frozen, backend, baseline_options, baseline)
    if env_vars is None:
        return rejected_bundle(baseline, request, dict(reason='BASELINE_ENVIRONMENT_NOT_PROVEN'), positions)
    return CandidateCompiler(backend, frozen, env_vars).compile(baseline, options, request, positions)
