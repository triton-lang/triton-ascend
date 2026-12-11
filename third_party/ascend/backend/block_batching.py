# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Block batching runtime: launch preparation, handle reuse and guarded dispatch.

Compilation and artifact validation live in the worker and report modules.
This module always launches a complete baseline or candidate executable.
"""
from collections import namedtuple
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
import hashlib
import json
import math
import os
import threading

IMPLEMENTATION_VERSION = 56


# Requests and the execution state owned by each compiled candidate.
def supports_target(arch):
    return isinstance(arch, str) and arch.startswith(('Ascend950', 'Ascend910_95', 'Ascend910_93', 'Ascend910B'))


def _is_cv_report(report):
    return report.get("cv_mode") in ("independent_batch_v1", "spatial_concat_v1")


@dataclass(frozen=True)
class BatchRequest:
    factor: int = 1
    axis: int = -1

    def __post_init__(self):
        if type(self.factor) is not int or self.factor <= 0:
            raise ValueError("block_batching_factor must be a positive integer (not bool)")
        if type(self.axis) is not int or self.axis not in (-1, 0, 1, 2):
            raise ValueError("block_batching_axis must be -1, 0, 1 or 2 (not bool)")


@dataclass(frozen=True, slots=True)
class ExecutionContract:
    _factor: int
    _axis: int
    preserve_grid: bool
    positions: object
    candidate_hash: str
    candidate: object = field(repr=False, compare=False)
    guard: object = field(repr=False, compare=False)
    _legacy_report: object = field(default=None, repr=False, compare=False)
    _legacy_request: object = field(default=None, repr=False, compare=False)

    @property
    def factor(self):
        return self._legacy_request.factor if self._legacy_report is not None else self._factor

    @property
    def axis(self):
        return self._legacy_report.get('selected_axis') if self._legacy_report is not None else self._axis

    @classmethod
    def from_validated_candidate(cls, candidate, request, report, positions, preserve_grid):
        from .block_batching_worker import BatchCompileError
        from .block_batching_guard import RuntimeGuard
        owned = report.get('cv_mode') == 'disabled'
        axis = report.get('selected_axis')
        if owned:
            positions = tuple(positions)
            if (report.get('owner') != 'block_batching' or type(axis) is not int or axis not in (0, 1, 2)
                    or report.get('lane_width') != request.factor or type(preserve_grid) is not bool
                    or any(type(p) is not int or p < 0 for p in positions)):
                raise BatchCompileError('VV_EXECUTION_CONTRACT_MISMATCH', kind='InvalidArtifact', stage='bind')
        # RuntimeGuard owns a deep copy and mutable evaluation caches. The
        # existing CV dispatch policy intentionally reads its live public report;
        # moving state into this class must not change that compatibility rule.
        return cls(request.factor, axis, preserve_grid, positions, candidate.hash, candidate,
                   RuntimeGuard(report['guard'], request.factor), None if owned else report, None if owned else request)


# Prepare launch options before the ordinary JIT cache lookup.
def _capture_state():
    import sys
    torch = sys.modules.get("torch")
    query = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    return query() if query is not None else None


def _argument(value):
    if value is None or type(value) in (bool, int) or type(value) is float and math.isfinite(value):
        return dict(kind="scalar", value=value)
    if (hasattr(value, "dtype") and hasattr(value, "shape") and callable(getattr(value, "stride", None))
            and callable(getattr(value, "storage_offset", None))):
        shape, stride, offset = list(value.shape), list(value.stride()), value.storage_offset()
        if all(type(n) is int for n in (*shape, *stride, offset)):
            return dict(kind="tensor", dtype=str(value.dtype), shape=shape, stride=stride, storage_offset=offset)
    return dict(kind="unsupported")


def prepare_launch(fn, args, kwargs, grid, warmup, device, backend, binding=None):
    return _prepare_launch(fn, args, kwargs, grid, warmup, device, backend, binding=binding)[:2]


def _generalize_data_arguments(arguments, names):
    for name in names:
        argument = arguments.get(name, {})
        value = argument.get("value")
        # Preserve common constant-folding cases; other data-only integers
        # are scored as runtime operands, independent of first launch order.
        if type(value) is int and value not in (-1, 0, 1):
            del argument["value"]


def _baseline_options(values):
    if "block_batching_factor" not in values and "block_auto_contract" not in values:
        return values
    return {key: value for key, value in values.items() if key not in ("block_batching_factor", "block_auto_contract")}


def _available_vector_cores(fn, device):
    # Like an initialized launcher, keep the device limit for this JIT cache's
    # lifetime. Set NPU_DEVICE_LIMIT before using the device; clearing the device
    # cache also discards this snapshot.
    cache = fn.device_caches[device][1]
    saved = cache.get("block_auto_vector_cores")
    if saved is None:
        from triton.runtime import driver
        properties = driver.active.utils.get_device_properties(device)
        saved = properties["num_vectorcore"]
        cache["block_auto_vector_cores"] = saved
    return saved


def _auto_cache_key(cache, family, extents):
    # CV selection depends on grid occupancy. VV reuses one specialization.
    selected = cache.get(("block_auto_cache_grid", family))
    if selected is None or selected == extents:
        return family
    return f"{family}:block_auto_cache_grid={extents}"


def _prepare_launch(fn, args, kwargs, grid, warmup, device, backend, binding=None):
    """Resolve the automatic launch contract before the ordinary JIT lookup.

    ``binding`` optionally collects the argument binding performed here. It is
    taken before any option is injected, so it carries the ordinary cache
    identity, and it stays empty on paths that must not bind, such as capture.
    ``prebound`` reuses a binding already taken for the same arguments.
    """
    if "block_batching_factor" in fn.arg_names or kwargs.get("block_batching_factor", "auto") != "auto":
        return kwargs, grid, None
    from .reuse.config import enabled as reuse_enabled

    def baseline():
        # Only an omitted or automatic factor reaches this point, and both mean
        # the ordinary compilation. Dropping the key keeps that launch on the
        # ordinary JIT cache identity instead of splitting it, while an omitted
        # and an explicit "auto" factor still resolve to the same options.
        return _baseline_options(kwargs), grid, None

    from triton.runtime.autotuner import _autotuning_kernel
    if "block_batching_factor" not in kwargs and _autotuning_kernel.get() is fn.fn:
        return baseline()

    # Dynamic reuse owns constexpr/tile adaptation and must receive the original
    # callable grid. A concrete auto contract would split its variant families.
    # Compile-only runs have no device to resolve the selection inputs from, so
    # an automatic launch there is an ordinary one rather than a hard error.
    from triton import knobs

    if (reuse_enabled() or getattr(getattr(fn, "ASTSource", None), "frontend_kind", "triton") != "triton"
            or not supports_target(backend.target.arch) or backend.target.arch.startswith("Ascend910_93")
            or _capture_state() is not False or knobs.ascend.compile_only):
        return baseline()
    bound, specialization, raw_options = fn.device_caches[device][4](*args, **kwargs)
    if binding is not None:
        binding.update(bound=bound, specialization=specialization, options=raw_options)
    if callable(grid):
        grid = grid(bound)
    if not isinstance(grid, (tuple, list)) or not 1 <= len(grid) <= 3 or any(
            type(n) is not int or not 0 < n <= 2147483647 for n in grid):
        return baseline()
    extents = tuple(grid) + (1, ) * (3 - len(grid))
    axis = kwargs.get("block_batching_axis", -1)
    if max(extents) == 1 or type(axis) is int and 0 <= axis < 3 and extents[axis] == 1:
        # No two programs can share a group. Keep the ordinary JIT cache key,
        # including its runtime scalar/pointer specialization policy.
        return baseline()
    # Treat grids within one vector-core wave as already tuned, for VV and CV.
    # Decide before inspecting layouts or compiling anything to discover mode.
    if math.prod(extents) <= _available_vector_cores(fn, device):
        return baseline()
    from triton.runtime.jit import compute_cache_key
    kernels, key_cache = fn.device_caches[device][:2]
    baseline_key = compute_cache_key(key_cache, specialization, _baseline_options(raw_options))
    family_key = baseline_key + ":block_auto"
    kernel = kernels.get(family_key)
    # A plain eager specialization also serves later grids. Do not trigger
    # optional auto compilation merely because a warmed grid grows; existing
    # automatic bundles retain their selection and grid-dependent CV policy.
    if kernel is None and (plain := kernels.get(baseline_key)) is not None:
        if binding is not None and not warmup:
            binding["prepared"] = plain
        return baseline()
    if binding is not None:
        binding["baseline_key"] = baseline_key
        if not warmup and kernel is not None:
            kernel = kernels.get(_auto_cache_key(key_cache, family_key, extents))
            initialized = (key_cache.get(
                ("block_auto_initialized", kernel)) if isinstance(kernel, BatchKernel) else None)
            if (initialized is not None and initialized.candidate is not None
                    and not initialized.block_auto_selection.get("failure_kind")
                    and not initialized.block_auto_selection.get("compile_rejections")):
                binding["prepared"] = initialized
                # A cache hit still represents the caller's automatic request.
                options = kwargs if "block_batching_factor" in kwargs else dict(kwargs, block_batching_factor="auto")
                return options, grid, None
        if not warmup and getattr(kernel, "_block_auto_static_decline", False):
            # A TTIR refusal needs no new tensor-layout or JSON contract.
            # Keep the bundle itself for launch hooks and public diagnostics.
            binding["prepared"] = kernel
            return baseline()
    arguments = {
        name: _argument(value)
        for (name, value), spec in zip(bound.items(), specialization)
        if spec[0] != "constexpr"
    }
    # dtype-only warmup uses MockTensor, which has no real storage/layout.
    if warmup and any(value["kind"] == "unsupported" for value in arguments.values()):
        return baseline()
    family = None
    if any(type(arg.get("value")) is int for arg in arguments.values()):
        # The input TTIR depends on the ordinary JIT specialization and
        # compiler options. The decision below still includes grid and layout.
        key = ("block_auto_data_arguments", fn.cache_key, tuple(specialization), str(raw_options))
        known = fn.device_caches[device][1].get(key)
        if known is None:
            family = key
        else:
            _generalize_data_arguments(arguments, known)
    contract = dict(grid=extents, arguments=arguments, argument_order=list(arguments),
                    core_floor=os.getenv("TA_BLOCK_BATCHING_CORE_FLOOR"), device_limit=os.getenv("NPU_DEVICE_LIMIT"))
    # Inject the public default before JIT cache selection and the bundle hook.
    # Concrete compilation stages still receive numeric factors only.
    # Raw option order participates in the in-memory JIT key. Canonicalize our
    # keys so an omitted factor and an explicit "auto" share the same bundle.
    result = {
        key: value
        for key, value in kwargs.items()
        if key not in ("block_batching_factor", "block_batching_grid", "block_auto_contract")
    }
    result.update(block_batching_factor="auto", block_batching_grid=extents,
                  block_auto_contract=json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return result, grid, family


def _annotate_launch_grid(kwargs, grid, *, bind=None):
    """Attach launch extents before cache selection; return the launch grid.

    Automatic axis selection needs callable extents as well as static ones.
    The batching continuation binds arguments only for actual launches, keeping
    warmup callbacks unevaluated. Returning the resolved value also keeps
    reuse and launch from invoking the callback a second time.
    """
    factor = kwargs.get("block_batching_factor", 1)
    # An explicit axis is already selected; launch extents must not split
    # the candidate or its baseline cache, for static or callable grids.
    if (factor == 1 or "block_batching_grid" in kwargs or kwargs.get("block_batching_axis", -1) != -1):
        return grid
    if callable(grid):
        if bind is None or type(factor) is not int or factor <= 1:
            return grid
        grid = grid(bind())
    if not isinstance(grid, (tuple, list)) or not 1 <= len(grid) <= 3:
        return grid
    extents = [*grid, *((1, ) * (3 - len(grid)))]
    if all(type(extent) is int and extent > 0 for extent in extents):
        kwargs["block_batching_grid"] = tuple(extents)
    return grid


class _BaselineFuture:
    """Expose an asynchronously compiled bundle's F1 through the ordinary cache."""

    def __init__(self, future, cache, key):
        self.future, self.cache, self.key = future, cache, key

    def result(self):
        kernel = self.future.result()
        baseline = getattr(kernel, "baseline", kernel)
        self.cache[self.key] = baseline
        return baseline


def _make_warm_binding(fn, backend, binder, args, kwargs, bound, specialization, options, memory_key):
    """Keep scalar defaults and native type decisions, never live tensors."""
    from operator import itemgetter
    from struct import pack

    from torch import Tensor
    from triton._C.libtriton import native_specialize_impl
    from . import utils
    from .compiler import NPUOptions

    binder_globals = getattr(binder, "__globals__", {})
    if (binder_globals.get("backend") is not backend
            or binder_globals.get("specialize_impl") is not native_specialize_impl):
        return None

    fields = tuple(kwargs)
    nargs = len(args)
    supplied = (*fn.arg_names[:nargs], *fields)
    params = {p.name: p for p in fn.params}
    literals = (type(None), bool, int, float, str)
    defaults = {name: value for name, value in bound.items() if name not in supplied}
    if any(type(name) is not str for name in fields) or any(type(v) not in literals for v in defaults.values()):
        return None
    # Share the compiler's policy, including its legacy option normalization.
    raw_options = {name: kwargs[name] for name in fields if name not in params}
    alignment = backend.use_alignment_specialization(raw_options)
    rules = []
    for name, value in zip(supplied, (*args, *kwargs.values())):
        p = params.get(name)
        kind = type(value)
        if p is not None and not p.is_constexpr and not p.annotation_type and kind in (Tensor, bool, int, float):
            specialize = not p.do_not_specialize
            flags = (p.is_const, specialize, alignment and specialize and not p.do_not_specialize_on_alignment)
            rules.append((kind, None if kind is Tensor else value, flags, specialization[p.num]))
        elif kind in literals:
            rules.append((kind, value, None, None))
        else:
            return None

    names = (*supplied, *defaults)
    positions = tuple(names.index(name) for name in bound)
    select = itemgetter(*positions) if len(positions) > 1 else None
    default_values = tuple(defaults.values())
    ordered = positions == tuple(range(len(bound)))
    default_mode = NPUOptions.compile_mode
    warned = utils._DEPRECATED_NPU_OPTIONS.intersection(n for n in fields if n not in params and n not in options)

    def lookup(args, kwargs, kernels):
        if (len(args) != nargs or tuple(kwargs) != fields or NPUOptions.compile_mode is not default_mode
                or warned and not warned.issubset(utils._WARNED_DEPRECATED_NPU_OPTIONS)):
            return None
        values = args + tuple(kwargs.values())
        for value, (kind, previous, flags, expected) in zip(values, rules):
            if type(value) is not kind:
                return None
            if value is previous:
                continue
            if flags is not None:
                if native_specialize_impl(backend, value, *flags) != expected:
                    return None
            elif kind is float:
                if pack("d", value) != pack("d", previous):
                    return None
            elif value != previous:
                return None
        kernel = kernels.get(memory_key)
        if kernel is None:
            return None
        values += default_values
        if ordered:
            return kernel, values[:len(positions)]
        return kernel, select(values) if select is not None else (values[positions[0]], )

    return lookup


def _bind_ordinary_launch(fn, backend, jit_tail):
    """Reuse the ordinary executable with the current arguments, kernel cache and launch hooks."""
    from triton.runtime import jit
    from triton import knobs
    from triton.compiler import CompiledKernel

    names = tuple(fn.arg_names)
    original_policy = backend.use_alignment_specialization
    original_binder = None
    plans = {}
    from struct import pack
    from torch import Tensor

    def _hashable(value):
        kind = type(value)
        if kind is Tensor:
            return ("t", id(value))
        if kind is float:
            return ("f", pack("d", value))
        if kind in (int, bool, str, type(None)):
            return value
        return ("o", id(value))

    def launch(args, kwargs, grid, warmup, device, stream, **continuation):
        nonlocal original_binder
        if warmup or continuation or backend.use_alignment_specialization is not original_policy:
            return jit_tail(args, kwargs, grid, warmup, device, stream, **continuation)
        kernels, keys, _, _, binder = fn.device_caches[device]
        if original_binder is None:
            original_binder = binder
        elif binder is not original_binder:
            return jit_tail(args, kwargs, grid, False, device, stream)
        form = (len(args), tuple(kwargs), tuple(_hashable(v)
                                                for v in args), tuple(_hashable(v) for v in kwargs.values()))
        lookup = plans.get(form)
        hit = lookup(args, kwargs, kernels) if lookup is not None else None
        if hit is not None:
            kernel, values = hit
            if (type(kernel) is CompiledKernel and kernel._initialization_complete and not fn.used_global_vals
                    and type(grid) is tuple and 1 <= len(grid) <= 3):
                x, y, z = grid + (1, ) * (3 - len(grid))
                metadata = kernel.launch_metadata(grid, stream, *values)
                kernel.run(x, y, z, stream, kernel.function, kernel.packed_metadata, metadata,
                           knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook, *values)
                return kernel
            return jit_tail(args, kwargs, grid, False, device, stream, bound=dict(zip(names, values)), prepared=kernel)

        bound, specialization, options = binder(*args, **kwargs)
        key = jit.compute_cache_key(keys, specialization, options)
        kernel = kernels.get(key)
        if kernel is not None:
            if form not in plans:
                if len(plans) == 16:
                    plans.clear()
                plans[form] = _make_warm_binding(fn, backend, binder, args, kwargs, bound, specialization, options, key)
        return jit_tail(args, kwargs, grid, False, device, stream, bound=bound, specialization=specialization,
                        raw_options=options, memory_key=key, prepared=kernel)

    return launch


class _BatchLaunchCache(dict):
    """Reset the bound launch policy when its device's key cache is cleared."""

    reset_launch = None

    def clear(self):
        super().clear()
        if self.reset_launch is not None:
            self.reset_launch()


def _bind_small_grid_launch(jit_tail, fallback, vector_cores):
    """Use the prepared Vector limit directly, without a per-grid decision cache."""

    def launch(args, kwargs, grid, warmup, device, stream):
        factor = kwargs.get("block_batching_factor", "auto")
        if factor == 1:
            return jit_tail(args, kwargs, grid, warmup, device, stream)
        if factor == "auto" and type(grid) is tuple and 1 <= len(grid) <= 3:
            # Invalid grids keep the fallback so the original path reports them.
            if not all(type(extent) is int and extent >= 0 for extent in grid):
                return fallback(args, kwargs, grid, warmup, device, stream)
            # A zero extent launches no program, so it needs no policy work.
            if 0 not in grid:
                blocks = 1
                for extent in grid:
                    blocks *= extent
                    if blocks > vector_cores:
                        return fallback(args, kwargs, grid, warmup, device, stream)
            if "block_batching_factor" in kwargs or "block_auto_contract" in kwargs:
                kwargs = _baseline_options(kwargs)
            return jit_tail(args, kwargs, grid, warmup, device, stream)
        return fallback(args, kwargs, grid, warmup, device, stream)

    return launch


class _BatchLaunchHandler:
    """Block-batching policy behind the existing backend JIT continuation."""

    @staticmethod
    def create_key_cache():
        return _BatchLaunchCache()

    def bind(self, fn, backend, jit_tail, cache):
        """Bind the Vector threshold once when an automatic launch needs it."""
        from triton import knobs
        from triton.runtime.autotuner import _autotuning_kernel
        from .reuse.config import enabled

        fallback = partial(self.run, fn, backend=backend, jit_tail=jit_tail)
        if (enabled() or "block_batching_factor" in fn.arg_names or knobs.ascend.compile_only
                or getattr(getattr(fn, "ASTSource", None), "frontend_kind", "triton") != "triton"
                or not supports_target(backend.target.arch)):
            return fallback

        if getattr(backend, "supports_native_tensor_specialization", False):
            from .compiler import AscendBackend
            if type(backend) is AscendBackend and backend.use_alignment_specialization is backend._warm_binding_policy:
                jit_tail = _bind_ordinary_launch(fn, backend, jit_tail)
                fallback = partial(self.run, fn, backend=backend, jit_tail=jit_tail)

        if backend.target.arch.startswith("Ascend910_93"):
            # A3 disables automatic selection; explicit factors retain their dispatch.
            def launch(args, kwargs, grid, warmup, device, stream):
                factor = kwargs.get("block_batching_factor", "auto")
                if factor == "auto":
                    kwargs = _baseline_options(kwargs)
                elif factor != 1:
                    return fallback(args, kwargs, grid, warmup, device, stream)
                return jit_tail(args, kwargs, grid, warmup, device, stream)

            return launch

        def initialize(args, kwargs, grid, warmup, device, stream):
            factor = kwargs.get("block_batching_factor", "auto")
            if factor == 1:
                return jit_tail(args, kwargs, grid, warmup, device, stream)
            if (factor == "auto" and type(grid) is tuple and 1 <= len(grid) <= 3
                    and all(type(n) is int and 0 < n <= 2147483647 for n in grid)):
                if max(grid) == 1:
                    backend.jit_run = _bind_small_grid_launch(jit_tail, fallback, 1)
                    return backend.jit_run(args, kwargs, grid, warmup, device, stream)
                if (("block_batching_factor" in kwargs or _autotuning_kernel.get() is not fn.fn)
                        and _capture_state() is False):
                    # Device properties are resolved once, before preparing the
                    # hot continuation. New tuple grids then need no cache entry.
                    vector_cores = _available_vector_cores(fn, device)
                    backend.jit_run = _bind_small_grid_launch(jit_tail, fallback, vector_cores)
                    return backend.jit_run(args, kwargs, grid, warmup, device, stream)
            return fallback(args, kwargs, grid, warmup, device, stream)

        # A single program always uses the ordinary kernel.
        initial = _bind_small_grid_launch(jit_tail, initialize, 1)
        cache.reset_launch = lambda: setattr(backend, "jit_run", initial)
        return initial

    def run(self, fn, args, kwargs, grid, warmup, device, stream, backend, jit_tail):
        if (kwargs.get("block_batching_factor", "auto") == "auto" and "block_batching_factor" not in fn.arg_names
                and type(grid) in (tuple, list) and 1 <= len(grid) <= 3
                and all(type(n) is int and 0 < n <= 2147483647 for n in grid)):
            blocks = math.prod(grid)
            saved = fn.device_caches[device][1].get("block_auto_vector_cores")
            # Lists and callers without a bound runner retain the snapshot path.
            if blocks == 1 or (saved is not None and blocks <= saved):
                from .reuse.config import enabled

                if not enabled():
                    # Ordinary JIT still owns binding, cache lookup and launch.
                    return jit_tail(args, _baseline_options(kwargs), grid, warmup, device, stream)
        binding = {}
        kwargs, grid, family = _prepare_launch(fn, args, kwargs, grid, warmup, device, backend, binding=binding)
        if binding and ("prepared" in binding or kwargs.get("block_batching_factor", 1) == 1):
            return jit_tail(args, kwargs, grid, warmup, device, stream, bound=binding["bound"],
                            specialization=binding["specialization"], raw_options=_baseline_options(binding["options"]),
                            prepared=binding.get("prepared"))
        # Preserve pre-run hooks, cache identity and single callback evaluation
        # without adding a hook to the common JIT frontend.
        bind = None if warmup else lambda: fn.device_caches[device][4](*args, **kwargs)[0]
        grid = _annotate_launch_grid(kwargs, grid, bind=bind)
        # Compilation and selection bookkeeping shares the per-device key-cache
        # lifetime; executable handles remain in the native kernel cache.
        if "block_batching_factor" not in fn.arg_names and kwargs.get("block_batching_factor", 1) != 1:
            kwargs = backend.prepare_block_compile_options(kwargs, cache=fn.device_caches[device][1])
        from .reuse.config import enabled

        if enabled():
            from .reuse.bridge import get_handler

            return get_handler().run(fn, args, kwargs, grid, warmup, device, stream, backend, jit_tail)
        if kwargs.get("block_batching_factor") == "auto":
            cache = fn.device_caches[device][1]
            # Keep launch contracts out of ordinary specialization reuse. Once
            # a family is known to contain CV work, retain its grid-dependent
            # decisions without splitting every VV shape into a new compilation.
            memory_key = None
            baseline_key = None
            grid_key = None
            if binding:
                baseline_key = binding["baseline_key"]
                # Ordinary kernels and automatic bundles must never shadow each
                # other when the same specialization crosses the core boundary.
                memory_key = baseline_key + ":block_auto"
                grid_key = ("block_auto_cache_grid", memory_key)
                memory_key = _auto_cache_key(cache, memory_key, kwargs["block_batching_grid"])
            kernel = jit_tail(args, kwargs, grid, warmup, device, stream, memory_key=memory_key,
                              initialize=lambda kernel: initialize_auto_kernel(cache, kernel))
            if baseline_key is not None and kernel is not None:
                # A warmed automatic launch must also make its complete F1
                # executable available to plain launches, including capture.
                kernels = fn.device_caches[device][0]
                baseline = (_BaselineFuture(kernel, kernels, baseline_key) if hasattr(kernel, "result") else getattr(
                    kernel, "baseline", kernel))
                kernels.setdefault(baseline_key, baseline)
            if grid_key is not None and getattr(kernel, "block_auto_cache_grid", None) is not None:
                cache.setdefault(grid_key, kernel.block_auto_cache_grid)
            if family is not None and isinstance(kernel, BatchKernel) and hasattr(kernel, "block_auto_data_arguments"):
                fn.device_caches[device][1][family] = kernel.block_auto_data_arguments
            return kernel
        return jit_tail(args, kwargs, grid, warmup, device, stream)


_launch_handler = _BatchLaunchHandler()


def get_launch_handler():
    return _launch_handler


def _static_auto_decline(kernel):
    """Only complete, deterministic VV refusals can skip launch preparation."""
    from .block_batching_worker import _cacheable_decline

    selection = kernel.block_auto_selection
    plan = selection.get("candidate_plan", {})
    candidates, declines = plan.get("candidates", ()), plan.get("declines", ())
    if (not candidates or selection.get("selected_factor") != 1 or kernel.candidate is not None
            or selection.get("failure_kind") or selection.get("compile_rejections")
            or hasattr(kernel, "block_auto_cache_grid")
            or any(row.get("cv") for row in selection.get("candidates", {}).values())):
        return False
    planned = {(p["axis"], p["factor"]) for p in candidates}
    rejected = {(p["axis"], p["factor"]) for p in declines}
    return planned == rejected and all(
        _cacheable_decline({k: v
                            for k, v in p.items()
                            if k not in ("axis", "factor")})
        for p in declines)


def initialize_auto_kernel(cache, kernel):
    """Share identical automatic decisions within the native per-device cache.

    Launch contracts may differ in runtime scalars while producing the same
    complete artifact and decision. Keep those contracts separate for selection,
    but do not load an identical executable again. Clearing the JIT cache also
    clears this identity; no process-global device handles are retained.
    """
    if isinstance(kernel, BatchKernel) and hasattr(kernel, "block_auto_selection"):
        initialized_key = ("block_auto_initialized", kernel)
        initialized = cache.get(initialized_key)
        if initialized is not None:
            return initialized
        key = ("block_auto_kernel", kernel.hash, repr(kernel.block_batching), repr(kernel.block_auto_selection))
        kernel = cache.setdefault(key, kernel)
        kernel._init_handles()
        kernel._block_auto_static_decline = _static_auto_decline(kernel)
        # Initialization may fail or replace a candidate with its baseline.
        # Remember the resolved object only after initialization succeeds.
        cache[initialized_key] = kernel
    else:
        kernel._init_handles()
    return kernel


# Select a complete executable after grid, capture and guard checks.
def _core_floor():
    """Minimum merged task count for the supported AIV-only candidates.

    Batching validates final execution mode as AIV, so its scheduling floor
    must use available vector cores rather than cube cores. Device limits
    remain owned and validated by the device interface. An explicit override
    is honored only after that validation; zero disables the floor.
    """
    from triton.runtime import driver
    available_aiv = driver.active.utils.get_aivector_core_num()
    override = os.getenv("TA_BLOCK_BATCHING_CORE_FLOOR")
    return int(override) if override is not None else available_aiv


def _batched_blocks(grid, axis, factor):
    batched = list(grid)
    batched[axis] = (grid[axis] + factor - 1) // factor
    return batched[0] * batched[1] * batched[2]


def _reduces_blocks(grid, axis, factor):
    """Whether batching this axis reduces the flattened block count."""
    return _batched_blocks(grid, axis, factor) < _batched_blocks(grid, axis, 1)


def candidate_launch_refusal(request, report, grid, preserve_grid, capture, *, cv):
    """Return a refusal or None, preserving lazy queries and refusal precedence.

    The caller queries capture only after finding a candidate. The core query
    remains lazy: earlier refusals must not read device/environment state.
    Report reads intentionally retain their existing timing; isolating public
    reports from execution is a separate behavior change.
    """
    if cv and grid[report["selected_axis"]] % request.factor:
        # VV uses lane masks for tails; CV still requires complete groups.
        return "CV_GRID_NOT_DIVISIBLE"
    if not preserve_grid and not _reduces_blocks(grid, report["selected_axis"], request.factor):
        return "GRID_NOT_REDUCED"
    # Manual and automatic CV use the same gates; only VV keeps the core floor.
    if (not cv
            and _batched_blocks(grid, report["selected_axis"], 1 if preserve_grid else request.factor) < _core_floor()):
        return "GRID_BELOW_CORE_FLOOR"
    if capture is not False:
        return "CAPTURE_BASELINE" if capture else "CAPTURE_QUERY_UNAVAILABLE"
    return None


class BatchKernel:
    """CompiledKernel-compatible facade selecting a complete variant per call."""

    def __init__(self, baseline, candidate, request, report, positions, *, publish_manifest=True):
        self.baseline, self.candidate = baseline, candidate
        self._vv_mode = report.get("cv_mode") == "disabled"
        if self._vv_mode:
            report = deepcopy(report)
        self.request, self.block_batching = request, report
        self.positions = positions
        from .block_batching_report import validate_vv_loop_contract
        self._preserve_grid = (validate_vv_loop_contract(candidate.metadata._asdict())
                               if candidate is not None else False)
        self._contract = (ExecutionContract.from_validated_candidate(
            candidate, request, report, positions, self._preserve_grid) if candidate is not None else None)
        # Legacy performance diagnostics inspect this evaluator. Dispatch and
        # ownership stay in the common contract; this is an alias, not a copy.
        self._guard = self._contract.guard if self._contract is not None and not self._vv_mode else None
        self._lock = threading.RLock()
        self._ready = False
        self._local = threading.local()
        self._set_primary(candidate if candidate is not None else baseline)
        if publish_manifest:
            self.publish_manifest()

    def _set_primary(self, kernel):
        self._primary = kernel
        self.hash = kernel.hash
        fields = dict(kernel.metadata._asdict(), block_batching=self.block_batching)
        self.metadata = namedtuple("BatchKernelMetadata", sorted(fields))(**fields)

    def publish_manifest(self):
        from triton.runtime.cache import get_cache_manager
        manifest = {
            "version": 1, "baseline_hash": self.baseline.hash, "candidate_hash":
            self.candidate.hash if self.candidate is not None else None, "request":
            {"factor": self.request.factor, "axis": self.request.axis}, "report": self.block_batching
        }
        payload = json.dumps(manifest, sort_keys=True)
        identity = hashlib.sha256(payload.encode()).hexdigest()
        manager = get_cache_manager(identity)
        # The identity is the digest of this payload, so an entry already stored
        # under that key is byte-identical. Writing it again would still swap the
        # inode and bump mtime, which strict AOT cache inventories compare and
        # report as a modified artifact. get_file() is the CacheManager contract;
        # has_file() exists on FileCacheManager alone, and refusal bundles still
        # publish under a custom manager.
        if manager.get_file("block_batching.bundle.json") is None:
            manager.put(payload, "block_batching.bundle.json")

    def __getattr__(self, name):
        return getattr(self._primary, name)

    @property
    def last_launch(self):
        result = getattr(self._local, "launch", {"runtime_status": "NOT_LAUNCHED"})
        if self._vv_mode:
            return deepcopy(result)
        return result

    def _init_handles(self):
        with self._lock:
            if self._ready:
                return
            # Capture cannot trigger loading a new guarded variant. A normal
            # eager warmup initializes both complete handles beforehand.
            if _capture_state() and getattr(self.baseline, "_run", None) is None:
                raise RuntimeError("warm up the block batching baseline before graph capture")
            self.baseline._init_handles()
            if self.candidate is not None:
                from triton.runtime.errors import OutOfResources
                try:
                    self.candidate._init_handles()
                except (OutOfResources, NotImplementedError) as error:
                    if isinstance(error,
                                  NotImplementedError) and not getattr(error, 'ascend_launcher_abi_mismatch', False):
                        raise
                    self.block_batching.update(compile_status="REJECTED", reason=str(error), owner="none")
                    self.candidate = None
                    self._contract = None
                    self._set_primary(self.baseline)
            self._ready = True

    @property
    def run(self):
        self._init_handles()
        return self._dispatch

    def launch_metadata(self, grid, stream, *arguments):
        # Hooks are constructed in _dispatch, after actual variant selection.
        return None

    def _dispatch(self, *launch):
        from triton import knobs
        from .block_batching_guard import integer, I32_MAX
        grid = tuple(integer(x) for x in launch[:3])
        if any(x < 0 or x > I32_MAX for x in grid):
            raise ValueError("original grid must contain nonnegative i32 extents")
        if any(x == 0 for x in grid):
            self._local.launch = {"runtime_status": "EMPTY_GRID", "applied_factor": 1, "original_grid": grid}
            return
        selected = self.baseline
        reason = self.block_batching.get("reason", "CANDIDATE_UNAVAILABLE")
        accepted = False
        arguments = launch[9:]
        contract = self._contract
        if self.candidate is not None:
            capture = _capture_state()
            live = contract._legacy_report
            request = contract._legacy_request if live is not None else contract
            report = live if live is not None else {'selected_axis': contract.axis}
            reason = candidate_launch_refusal(request, report, grid, contract.preserve_grid, capture,
                                              cv=_is_cv_report(live) if live is not None else False)
            if reason is None:
                accepted, reason = contract.guard([arguments[index] for index in contract.positions], grid)
                if accepted:
                    selected = contract.candidate
        # Never mix baseline function/metadata/workspace/layout with candidate.
        forwarded = list(launch)
        forwarded[4], forwarded[5] = selected.function, selected.packed_metadata
        forwarded[6] = selected.launch_metadata(grid, launch[3], *arguments)
        result = selected.run(*forwarded)
        requested_factor = contract.factor if contract is not None else self.request.factor
        preserve_grid = contract.preserve_grid if contract is not None else self._preserve_grid
        axis = contract.axis if contract is not None else self.block_batching.get("selected_axis")
        factor = requested_factor if accepted else 1
        batch_grid = list(grid)
        if accepted and not preserve_grid:
            batch_grid[axis] = (grid[axis] + factor - 1) // factor
        self._local.launch = {
            "runtime_status": "APPLIED" if accepted else "BASELINE_SELECTED", "owner":
            "block_batching" if accepted else "baseline", "requested_factor": requested_factor, "applied_factor":
            factor, "selected_axis": axis, "original_grid": grid, "batch_grid": tuple(batch_grid), "reason": reason,
            "plan_id": self.hash
        }
        self._local.launch['grouping'] = 'loop_iterations' if accepted and preserve_grid else 'programs'
        if knobs.ascend.compile_only:
            self._local.launch.update(runtime_status="NOT_LAUNCHED", reason="COMPILE_ONLY")
        return result

    def __getitem__(self, grid):

        def runner(*args, stream=None):
            from triton import knobs
            from triton.runtime import driver
            self._init_handles()
            if stream is None:
                stream = driver.active.get_current_stream(driver.active.get_current_device())
            return self.run(*grid, stream, self.function, self.packed_metadata, None, knobs.runtime.launch_enter_hook,
                            knobs.runtime.launch_exit_hook, *args)

        return runner
