# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Ascend block batching. A JIT entry owns F1 and optional guarded executables."""
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache, partial
from hashlib import sha256
import json
import math
import operator
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace

IMPLEMENTATION_VERSION = 56  # Native rewrite ABI
VALIDATION_POLICY = "jit-entry-v3"
CV_MASKED_BATCH_LOWERINGS = {"rank3_masked_batch_v1", "rank3_uniform_control_batch_v1"}
_CV_CONTROL_LOWERINGS = {
    "static_uniform_control_lanes_v1": ("original_program_clone", 2),
    "m_concat_matmul_uniform_control": ("spatial_concatenation", 2),
    "n_concat_matmul_uniform_control": ("spatial_concatenation", 2),
    "rank3_uniform_control_batch_v1": ("independent_batch", 3),
}
CV_AUTO_BLOCKIFY_LOWERINGS = CV_MASKED_BATCH_LOWERINGS | _CV_CONTROL_LOWERINGS.keys() | {
    "m_concat_matmul", "n_concat_matmul", "batched_matmul", "static_integer_lanes_v1"
}
_MAX_GRID = 2**31 - 1
_MAX_WARM_BINDINGS = 8
_OPTIONS = frozenset(("block_batching_factor", "block_batching_axis", "block_batching_layout", "block_batching_grid",
                      "block_auto_contract"))


# Normalize batching options separately from the ordinary JIT specialization.
def is_a5_target(arch):
    return isinstance(arch, str) and arch.startswith(("Ascend950", "Ascend910_95"))


def _validate_factor(factor):
    if factor != "auto" and (type(factor) is not int or factor < 1):
        raise ValueError("block_batching_factor must be a positive integer (not bool)")


def validate(factor, axis, layout):
    _validate_factor(factor)
    if type(axis) is not int or not -1 <= axis <= 2:
        raise ValueError("block_batching_axis must be -1, 0, 1 or 2 (not bool)")
    if layout not in ("auto", "semantic_only"):
        raise ValueError("block_batching_layout must be auto or semantic_only")


def _request(options, automatic, tuning, grid, names):
    """Return ordinary launch options and the plan slot, or None for a plain launch."""
    if "block_batching_factor" in names:
        return options, None
    if _OPTIONS.isdisjoint(options):
        return options, "auto" if automatic and not tuning and not callable(grid) else None
    plain = options.copy()
    factor = plain.pop("block_batching_factor", "auto")
    axis = -1 if "block_batching_axis" in names else plain.pop("block_batching_axis", -1)
    layout = "auto" if "block_batching_layout" in names else plain.pop("block_batching_layout", "auto")
    if "block_batching_grid" not in names:
        plain.pop("block_batching_grid", None)
    if "block_auto_contract" not in names:
        plain.pop("block_auto_contract", None)
    validate(factor, axis, layout)
    if factor == 1 or tuning or callable(grid) or factor == "auto" and not automatic:
        return plain, None
    key = factor, axis, layout
    return plain, "auto" if key == ("auto", -1, "auto") else key


def _available_vector_cores(cache, device):
    from triton.runtime import driver
    count = driver.active.utils.get_device_properties(device).get("num_vectorcore")
    if type(count) is int and count > 0:
        cache["block_auto_vector_cores"] = count
        return count
    return None


def _resources():
    # CPython on Linux stores bytes. Compare the live values without raising
    # two KeyErrors on every launch when both settings are unset.
    env = getattr(os.environ, "_data", None)
    if os.name == "posix" and type(env) is dict:
        return env.get(b"NPU_DEVICE_LIMIT"), env.get(b"TA_BLOCK_BATCHING_CORE_FLOOR")
    return os.environ.get("NPU_DEVICE_LIMIT"), os.environ.get("TA_BLOCK_BATCHING_CORE_FLOOR")


def _grid(grid, cache, device):
    if type(grid) not in (tuple, list) or not 1 <= len(grid) <= 3:
        return None
    tasks = 1
    for dim in grid:
        if type(dim) is not int or not 0 < dim <= _MAX_GRID:
            return None
        tasks *= dim
    if tasks > 1:
        resource = _resources()
        if resource[0] != cache.resource[0]:
            cache.pop("block_auto_vector_cores", None)
        cache.resource = resource
        limit = cache.get("block_auto_vector_cores") or _available_vector_cores(cache, device)
        if limit and tasks > limit:
            return (grid[0], 1, 1) if len(grid) == 1 else tuple(grid) + (1, ) * (3 - len(grid))


def _capture_state():
    query = getattr(getattr(sys.modules.get("torch"), "npu", None), "is_current_stream_capturing", None)
    return query() if query else None


def _argument(arg):
    if arg is None or type(arg) in (bool, int) or type(arg) is float and math.isfinite(arg):
        return dict(kind="scalar", value=arg)
    if hasattr(arg, "dtype") and hasattr(arg, "shape") and callable(getattr(arg, "stride", None)) and callable(
            getattr(arg, "storage_offset", None)):
        dims, strides, offset = list(arg.shape), list(arg.stride()), arg.storage_offset()
        if all(type(i) is int for i in (*dims, *strides, offset)):
            return dict(kind="tensor", dtype=str(arg.dtype), shape=dims, stride=strides, storage_offset=offset)
    return dict(kind="unsupported")


def _prepare_launch(key, grid, bound, spec, warmup):
    factor, axis, layout = ("auto", -1, "auto") if key == "auto" else key
    result = dict(block_batching_factor=factor, block_batching_axis=axis, block_batching_layout=layout)
    if axis == -1 or factor == "auto":
        result["block_batching_grid"] = grid
    if factor == "auto":
        args = {k: _argument(v) for (k, v), (ty, _) in zip(bound.items(), spec) if ty != "constexpr"}
        if warmup and any(a["kind"] == "unsupported" for a in args.values()):
            return None
        result["block_auto_contract"] = dict(arguments=args, argument_order=list(args), grid=grid,
                                             core_floor=os.getenv("TA_BLOCK_BATCHING_CORE_FLOOR"),
                                             device_limit=os.getenv("NPU_DEVICE_LIMIT"))
    return result


class _KernelCache(dict):
    """Clear unpublished async work along with the executable entries."""

    def __init__(self):
        super().__init__()
        self.pending = {}
        self.lock = threading.RLock()

    def clear(self):
        with self.lock:
            self.pending.clear()
            super().clear()


class _BatchLaunchCache(dict):
    """Coordinate cold misses and cache device limits. Kernels own their plans."""

    def __init__(self):
        super().__init__()
        self.kernel_cache = _KernelCache()
        self.resource = (None, None)
        self.has_auto = False  # Clearing key strings alone can leave live kernels with plans.


def _once(table, slot, build, *, publish):
    task = Future()
    task.owner = threading.get_ident()
    other = table.setdefault(slot, task)
    if other is not task:
        return _wait(other)
    try:
        value = build(task)
        if publish and value is not None and table.get(slot) is task:
            table[slot] = value
        task.set_result(value)
        return value
    except BaseException as error:
        task.set_exception(error)
        raise
    finally:
        if table.get(slot) is task:
            del table[slot]


def _wait(value):
    if isinstance(value, Future):
        if value.owner == threading.get_ident():
            raise RuntimeError("Recursive JIT preparation")
        return value.result()
    return value


_F1_ONLY = object()


def _attach(backend, cache, key, options, ordinary, policy, base):
    if options is None or policy != _resources():
        return None
    state = vars(base)
    if key == "auto":
        cache.has_auto = True
        table, slot = state, "_auto_plan"
    else:
        table, slot = state.setdefault("_manual_plans", {}), key

    def build(task):
        state["_batch_policy"] = policy
        plan = backend.prepare_block_candidate(base, ordinary, options, cache)
        if plan is base or table.get(slot) is not task or policy != _resources() or state.get(
                "_batch_policy") != policy:
            return None
        return plan

    return _once(table, slot, build, publish=True)


def _defer(pending, kernels, key, prepare, cache, task):
    """Keep FutureKernel private until Triton publishes the completed F1."""
    # AsyncCompileMode can return the same future after a cache clear.
    # Only wrap Triton's original publisher, never a superseded plan callback.
    finalize = getattr(pending.finalize_compile, "_ordinary_finalize", pending.finalize_compile)
    table = cache.pending

    def owns_slot():
        return table.get(key) is pending and pending.finalize_compile is finish

    def finish(kernel):
        with cache.lock:
            if not owns_slot():
                return
            try:
                if key in kernels:
                    return
                finalize(kernel)
            finally:
                if owns_slot():
                    del table[key]
        if prepare is not None and kernels.get(key) is kernel and _capture_state() is False:
            prepare(kernel)

    def failed(future):
        if future.cancelled() or future.exception() is not None:
            with cache.lock:
                if owns_slot():
                    del table[key]

    finish._ordinary_finalize = finalize
    with cache.lock:
        if table.get(key) is not task:
            # A clear raced with submission. Guard the original callback unless
            # a later request has already claimed this same FutureKernel.
            if pending.finalize_compile is finalize:
                pending.finalize_compile = finish
            return
        if pending.kernel is not None:
            # result() on an already consumed future skips finalize_compile.
            kernels.setdefault(key, pending.kernel)
            return
        pending.finalize_compile = finish
        table[key] = pending
    pending.future.add_done_callback(failed)


def _make_warm_binding(fn, backend, binder, args, kwargs, bound, specialization, options):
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

    def lookup(args, kwargs, current_binder):
        if (current_binder is not binder or len(args) != nargs or tuple(kwargs) != fields
                or NPUOptions.compile_mode is not default_mode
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
        values += default_values
        if ordered:
            values = values[:len(positions)]
        else:
            values = select(values) if select is not None else (values[positions[0]], )
        return values, specialization, options

    return lookup


class _Entry:
    create_key_cache = _BatchLaunchCache

    @staticmethod
    def run(fn, args, kwargs, grid, warmup, device, stream, backend, jit_tail):
        cache = _BatchLaunchCache()
        cache.has_auto = True  # A legacy runner has no persistent per-device cache.
        return _Entry.bind(fn, backend, jit_tail, cache)(args, kwargs, grid, warmup, device, stream)

    @staticmethod
    def bind(fn, backend, tail, cache):
        from triton import knobs
        from triton.runtime.autotuner import _in_autotune
        from triton.runtime.jit import compute_cache_key
        from .reuse.config import enabled
        reuse = enabled()
        arch = backend.target.arch
        automatic = is_a5_target(arch)
        supported = (not knobs.ascend.compile_only and (automatic or arch.startswith(("Ascend910_93", "Ascend910B")))
                     and getattr(getattr(fn, "ASTSource", None), "frontend_kind", "triton") == "triton")
        names = frozenset(fn.arg_names)
        simple_options = _OPTIONS.isdisjoint(names)
        auto_default = "auto" if automatic else None

        # Share binding rules across launch policies, never a kernel or batching decision.
        bindings = {}
        lookup = None
        native = False
        if supported and not reuse and getattr(backend, "supports_native_tensor_specialization", False):
            from triton.compiler import CompiledKernel
            from .compiler import AscendBackend
            native = type(backend) is AscendBackend

        def compile_missing(kernels, key, plain, bound, spec, opts, grid, warmup, device, request):
            """Only the F1 creator gets options for a new auto plan."""
            ordinary = None

            def compile_first(task):
                nonlocal ordinary
                cached = kernels.get(key)
                if cached is not None:
                    return cached
                ordinary, sig, constants, attrs = fn._pack_args(backend, plain, bound, spec, opts)
                result = fn._do_compile(key, sig, device, constants, ordinary, attrs, warmup)
                if hasattr(result, "finalize_compile"):
                    prepare = None
                    if warmup and request and (dims := _grid(grid, cache, device)) and _capture_state() is False:
                        options = _prepare_launch(request, dims, bound, spec, True)
                        prepare = partial(_attach, backend, cache, request, options, ordinary, cache.resource)
                    _defer(result, kernels, key, prepare, cache.kernel_cache, task)
                return result

            base = _once(cache.kernel_cache.pending, key, compile_first, publish=False)
            return base, ordinary

        def run(args, kwargs, grid, warmup, device, stream):
            nonlocal lookup
            # Default and factor-only calls skip extended validation. Keep layout
            # requests on the same path when the kernel owns none of the options.
            if simple_options and "block_batching_grid" not in kwargs and "block_auto_contract" not in kwargs:
                plain, factor, axis, layout = kwargs, "auto", -1, "auto"
                if "block_batching_axis" in kwargs or "block_batching_layout" in kwargs:
                    plain = kwargs.copy()
                    factor = plain.pop("block_batching_factor", "auto")
                    axis = plain.pop("block_batching_axis", -1)
                    layout = plain.pop("block_batching_layout", "auto")
                    validate(factor, axis, layout)
                elif "block_batching_factor" in kwargs:
                    plain = kwargs.copy()
                    factor = plain.pop("block_batching_factor")
                    _validate_factor(factor)
                if factor == 1 or callable(grid) or _in_autotune.get():
                    request = None
                elif factor == "auto" and (not automatic or axis == -1 and layout == "auto"):
                    request = auto_default
                else:
                    request = (factor, axis, layout)
            else:
                plain, request = _request(kwargs, automatic, _in_autotune.get(), grid, names)
            if reuse:
                from .reuse.bridge import get_handler
                return get_handler().run(fn, args, plain, grid, warmup, device, stream, backend, tail)
            if not supported:
                return tail(args, plain, grid, warmup, device, stream)

            kernels, keys, _, _, binder = fn.device_caches[device]
            can_reuse = (native and not warmup and type(grid) is tuple and 1 <= len(grid) <= 3
                         and (request is None or request == "auto")
                         and backend.use_alignment_specialization is backend._warm_binding_policy)
            current = lookup if can_reuse else None
            hit = current(args, plain, binder) if current is not None else None
            if hit is None:
                bound, spec, opts = binder(*args, **plain)
            else:
                values, spec, opts = hit
            key = compute_cache_key(keys, spec, opts)
            base = kernels.get(key)
            ordinary = None
            if base is None:
                if hit is not None:
                    bound, spec, opts = binder(*args, **plain)
                    hit = None
                base, ordinary = compile_missing(kernels, key, plain, bound, spec, opts, grid, warmup, device, request)
                if base is None:
                    return None
            elif can_reuse and hit is None:
                form = key, len(args), tuple(plain)
                binding = bindings.get(form, ...)
                if binding is ...:
                    if len(bindings) >= _MAX_WARM_BINDINGS:
                        bindings.clear()
                    binding = _make_warm_binding(fn, backend, binder, args, plain, bound, spec, opts)
                    bindings[form] = binding
                lookup = binding
            # A primed F1 never acquires a new automatic plan. For a small grid
            # only the live device limit matters, not the scoring policy.
            if request == "auto" and not cache.has_auto and ordinary is None and not hasattr(base, "result"):
                request = None
            if (request and type(grid) is tuple and len(grid) == 1 and type(grid[0]) is int
                    and grid[0] <= cache.get("block_auto_vector_cores", 0) and os.name == "posix"
                    and type(env := getattr(os.environ, "_data", None)) is dict
                    and env.get(b"NPU_DEVICE_LIMIT") == cache.resource[0]):
                request = None
            dims = _grid(grid, cache, device) if request else None
            if hit is not None:
                # Only an ordinary launch can skip the tail. Large grids still need live guards.
                if (not dims and type(base) is CompiledKernel and base._initialization_complete
                        and not fn.used_global_vals):
                    x, y, z = grid + (1, ) * (3 - len(grid))
                    metadata = base.launch_metadata(grid, stream, *values)
                    base.run(x, y, z, stream, base.function, base.packed_metadata, metadata,
                             knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook, *values)
                    return base
                bound = dict(zip(fn.arg_names, values))
            if not dims:
                return tail(args, plain, grid, warmup, device, stream, prepared=base, bound=bound)
            if warmup and fn.used_global_vals:
                tail(args, plain, grid, True, device, stream, prepared=base, bound=bound)
            cores = cache["block_auto_vector_cores"]
            policy = cache.resource
            if hasattr(base, "result"):
                if warmup:
                    return base
                base = base.result()
            state = vars(base)
            if state.get("_batch_policy", policy) != policy:
                for field in ("_auto_plan", "_manual_plans", "_batch_policy"):
                    state.pop(field, None)
            plan = (getattr(base, "_auto_plan", None)
                    if request == "auto" else state.get("_manual_plans", {}).get(request))
            if isinstance(plan, Future):
                plan = _wait(plan) if _capture_state() is False else None
            elif plan is None:
                manual = request != "auto" and request[0] != "auto"
                if (manual or ordinary is not None) and _capture_state() is False:
                    options = _prepare_launch(request, dims, bound, spec, warmup)
                    if ordinary is None:
                        ordinary = backend.parse_options(plain)
                    plan = _attach(backend, cache, request, options, ordinary, policy, base)
            if plan is None or plan is _F1_ONLY:
                plan = base
            # A declined plan owns its diagnostics but never dispatches a candidate.
            batch = isinstance(plan, BatchKernel)
            if warmup:
                return base if batch and plan.candidate is None else plan
            selected = plan
            if batch:
                if plan.candidate is None:
                    selected, why = base, plan.reason
                else:
                    selected, why = plan.select(dims, tuple(bound.values()), cores, policy[1])
            tail(args, plain, grid, False, device, stream, bound=bound, prepared=selected)
            if batch:
                plan.record(dims, selected, why)
            return plan

        return run


def get_launch_handler():
    return _Entry


# Evaluate the C++ guard language as affine forms on the original program box.
# A form is a dictionary. Its None coefficient is the constant term.
class GuardFailure(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise GuardFailure(reason)


def index(n):
    require(not isinstance(n, bool), "BOOLEAN_INDEX")
    return operator.index(n)


def bounded(lo, hi, bits, unsigned=False):
    require(type(bits) is int and bits in (1, 32, 64), "INVALID_INDEX_WIDTH")
    end = 1 << (bits if unsigned else bits - 1)
    require((0 if unsigned else -end) <= lo <= hi < end, "INDEX_OVERFLOW")


def add(a, b, scale=1):
    return {i: a.get(i, 0) + scale * b.get(i, 0) for i in a.keys() | b.keys()}


def bounds(form, counts):
    low = high = form[None]
    for i, stride in form.items():
        if i is not None:
            delta = stride * (counts[i] - 1)
            low += min(0, delta)
            high += max(0, delta)
    return low, high


def scalar(form):
    require(not any(v for k, v in form.items() if k is not None), "NON_AFFINE_ADDRESS")
    return form[None]


def nodes(tree):
    if isinstance(tree, list) and tree:
        yield tree
        for child in tree[1:]:
            yield from nodes(child)


class _Domain:

    def __init__(self, values, grid, access, *, physical=None):
        self.values, self.grid = values, grid
        shape = access.get("shape", [])
        require(len(shape) <= 8 and all(type(n) is int and n > 0 for n in shape), "INVALID_EFFECT_SCHEMA")
        self.counts = dict(enumerate([*(physical or grid), *shape]))
        self.iv = {}
        self.splits = {}
        self.prefixes = []
        self.remaining = 1024
        loops = access.get("loops", [])
        require(len(loops) <= 8, "INVALID_LOOP_DOMAIN")
        exprs = [access.get("offset"), access.get("mask"), *access.get("pointer_checks", [])]
        for loop in loops:
            exprs.extend(loop[k] for k in ("lower", "upper", "step"))
        for expr in exprs:
            for item in nodes(expr):
                if item[0] not in ("pid_div", "pid_rem"):
                    continue
                _, axis, d, bits = item
                require(
                    bits == 32 and 0 <= index(axis) < 3 and 0 < index(d) <= _MAX_GRID
                    and self.splits.setdefault(axis, d) == d, "INVALID_PROGRAM_SPLIT")
                self.counts[axis] = (grid[axis] + d - 1) // d
                self.counts["rem", axis] = d
        for loop in loops:
            self.loop(loop)

    def loop(self, loop, factor=None):
        ident, width = index(loop["id"]), loop["bits"]
        require(ident >= 0 and ident not in self.iv, "INVALID_LOOP_DOMAIN")
        low = self.expr(loop["lower"])
        high = self.expr(loop["upper"])
        step = scalar(self.expr(loop["step"]))
        require(step > 0, "UNPROVEN_POSITIVE_LOOP_STEP")
        lo, last = bounds(low, self.counts)
        ub = bounds(high, self.counts)[1]
        if factor:
            ub = scalar(high)
            require(lo >= 0 and ub > last + (factor - 1) * step, "LOOP_GROUP_NOT_FORMED")
            bounded(0, max(ub - lo + step - 1, ub + step * factor), width)
            return
        varied = [k for k, v in low.items() if k is not None and v]
        if varied:
            require(len(varied) == 1 and varied[0] in (0, 1, 2), "NON_UNIFORM_LOOP_DOMAIN")
            axis = varied[0]
            require(
                axis not in self.splits and low[axis] > 0 and step == self.grid[axis] * low[axis]
                and scalar(high) == ub, "NON_UNIFORM_LOOP_DOMAIN")
            # Removing the program residue from the induction variable is safe
            # only when that program id is never used independently afterwards.
            self.counts[axis] = 1
            self.iv["absorbed", axis] = ident
            step = low[axis]
        count = max(0, (ub - lo + step - 1) // step)
        bounded(lo, max(lo + count * step, ub), width)
        self.iv[ident] = ({None: lo, ("iv", ident): step}, width)
        self.counts["iv", ident] = count

    def expr(self, e):
        self.remaining -= 1
        require(self.remaining >= 0, "ANALYSIS_BUDGET_EXCEEDED")
        op, key = e[:2]
        if op in ("arg", "const", "grid"):
            if op == "grid":
                require(0 <= index(key) < 3, "INVALID_PROGRAM_AXIS")
                value = self.grid[key]
            else:
                value = self.values[index(key)] if op == "arg" else index(key)
            bounded(value, value, e[2])
            return {None: value}
        if op == "iv":
            term, width = self.iv[key]
            require(width == e[2], "INVALID_LOOP_DOMAIN")
            return term
        if op == "coord":
            require(index(key) >= 0 and self.counts[key + 3] == index(e[2]), "INVALID_LOCAL_AXIS")
            return {None: 0, key + 3: 1}
        if op in ("pid", "pid_div", "pid_rem"):
            require(0 <= index(key) < 3 and ("absorbed", key) not in self.iv, "INVALID_PROGRAM_AXIS")
            if op == "pid_rem":
                return {None: 0, ("rem", key): 1}
            if op == "pid" and key in self.splits:
                return {None: 0, key: self.splits[key], ("rem", key): 1}
            return {None: 0, key: 1}
        a = self.expr(e[2])
        if op == "extui":
            low, high = bounds(a, self.counts)
            require(not low < 0 <= high, "NON_AFFINE_UNSIGNED_EXTENSION")
            if high < 0:
                a = add(a, {None: 1 << e[3]})
        elif op not in ("extsi", "trunci"):
            b = self.expr(e[3])
            if op in ("addi", "subi"):
                a = add(a, b, 1 if op == "addi" else -1)
            elif op == "muli":
                if any(k is not None and v for k, v in b.items()):
                    a, b = b, a
                a = add({None: 0}, a, scalar(b))
            elif op in ("minsi", "maxsi"):
                a = {None: (min if op == "minsi" else max)(scalar(a), scalar(b))}
            else:
                raise GuardFailure("UNSUPPORTED_GUARD_EXPRESSION")
        bounded(*bounds(a, self.counts), key)
        return a

    def region(self, mask, counts, reduction=(), quantum=None, full=False):
        if not mask or mask == ["true"]:
            return
        if mask[0] == "and":
            for term in mask[1:]:
                self.region(term, counts, reduction, quantum, full)
            return
        if mask[0] not in ("slt", "ult"):
            require(not (full or quantum), "CV_BATCH_PADDING_NOT_PROVEN")
            return
        lhs, rhs = self.expr(mask[1]), self.expr(mask[2])
        if mask[0] == "ult":
            for f in (lhs, rhs):
                bounded(*bounds(f, self.counts), mask[3], True)
        diff = add(lhs, rhs, -1)
        minimum, maximum = bounds(diff, self.counts)
        if maximum < 0:
            return
        require(not full, "CV_MASK_NOT_FULL")
        # Each positive term is zero at the minimum. Its coordinate can
        # therefore grow by at most ceil(-minimum / c) - 1 before the cutoff.
        for k, c in diff.items():
            if k is not None and c > 0:
                counts[k] = min(counts[k], max(0, (-minimum + c - 1) // c))
        if all(v >= 0 for k, v in diff.items() if k is not None):
            self.prefixes.append(diff)
        if quantum:
            axes = [i for i in (3, 4) if diff.get(i)]
            require(len(axes) == 1 and diff[axes[0]] == 1, "CV_BATCH_PADDING_NOT_PROVEN")
            k = axes[0]
            size = self.counts[k]
            # The unit-stride axis contributes size - 1 at the maximum.
            active = size - 1 - maximum
            require(active > ((size - 1) // quantum) * quantum, "CV_BATCH_PADDING_NOT_PROVEN")
            require(k - 3 not in reduction or active >= size, "CV_BATCH_REDUCTION_MASK_NOT_PROVEN")

    def extent(self, offset, counts, axes):
        # A predicate p.x <= limit caps the displacement of its coordinates
        # by limit * max(stride / p). Never subtract overlapping caps twice.
        parts = {k: offset[k] * (counts[k] - 1) for k in axes if offset.get(k, 0) > 0}
        span = sum(parts.values())
        for pred in self.prefixes:
            covered = [k for k in parts if pred.get(k, 0) > 0]
            if covered:
                cap = max(offset[k] * (-1 - pred[None]) // pred[k] for k in covered)
                span -= max(0, sum(parts.pop(k) for k in covered) - cap)
        return span

    def interval(self, access, pointer, reduction, masked, full):
        offset = self.expr(access["offset"])
        width = access["bytes"]
        for expr in access.get("pointer_checks", []):
            lo, hi = bounds(self.expr(expr), self.counts)
            bounded(pointer + lo, pointer + hi, 64, True)
        active = self.counts.copy()
        self.region(access.get("mask"), active, reduction, 32 // width if masked else None, full)
        if 0 in active.values() or any(p[None] >= 0 for p in self.prefixes):
            return None
        lo, hi = bounds(offset, active)
        if self.prefixes:
            hi = offset[None] + self.extent(offset, active, active)
        bounded(pointer + lo, pointer + hi + width - 1, 64, True)
        if access["write"]:
            occupied = width
            dimensions = sorted((k for k, n in active.items() if n > 1), key=lambda k: offset.get(k, 0))
            for j, k in enumerate(dimensions):
                stride = offset.get(k, 0)
                if stride < occupied:
                    occupied = width + self.extent(offset, active, dimensions[:j])
                require(stride >= occupied, "WRITE_OVERLAP")
                occupied += stride * (active[k] - 1)
        return pointer + lo, pointer + hi + width, access["write"]


def _bind_guard(g, factor, cv_lowering):
    accesses = g["accesses"]
    proofs = g["obligations"]
    require(
        type(factor) is int and type(g["factor"]) is int and type(g["axis"]) is int and g["version"] == 3
        and g["factor"] == factor and 2 <= factor <= 64 and g["axis"] in (0, 1, 2) and g["plan_kind"] == "unified"
        and g["semantic_contract_version"] == 4 and g["memory_policy"] == "disjoint_or_terminal_store" and accesses
        and len(proofs) == len(accesses) and not {"noninterference_pairs", "ordered_effects"}.intersection(g),
        "INVALID_PROOF_SCHEMA")
    require(
        all(type(g.get(k, False)) is bool for k in ("require_full_masks", "require_same_fractal_bounds"))
        and bool(g.get("cv_mask_contract")) == g.get("require_same_fractal_bounds", False), "INVALID_CV_MASK")
    control = g.get("cv_control_flow_contract")
    expected = _CV_CONTROL_LOWERINGS.get(cv_lowering)
    if expected or control is not None:
        require(
            isinstance(control, dict) and control.get("version") == 1 and control.get("uniform_bounds") is True
            and (control.get("lane_semantics"), control.get("dot_rank")) == expected
            and all(type(control.get(k)) is int and control[k] >= 0 for k in ("if_count", "for_count"))
            and control["if_count"] + control["for_count"] > 0, "INVALID_CV_CONTROL")
    writes = [i for i, a in enumerate(accesses) if a["write"]]
    device = [i for i, a in enumerate(accesses) if a["device_address"]]
    terminal = g["terminal_read_ids"]
    require((not terminal and not (writes and device))
            or (terminal == device and len(writes) == 1 and all(i < writes[0]
                                                                for i in terminal) and not any(a["volatile"]
                                                                                               for a in accesses)),
            "INVALID_EFFECT_DEPENDENCY")
    intervals = {}
    for i, (access, proof) in enumerate(zip(accesses, proofs)):
        rule, kind = proof["rule"], proof["proof"]
        require(
            type(proof["access_id"]) is int and proof["access_id"] == i and type(access["bytes"]) is int
            and type(access["root"]) is int and access["root"] >= 0 and access["bytes"] in (1, 2, 4, 8)
            and all(type(access[s]) is bool for s in ("write", "volatile", "device_address")), "INVALID_EFFECT_SCHEMA")
        readonly = not access["write"] and not access["volatile"]
        same = rule == "ReplicateEffect" and readonly and kind == "lane_correspondence"
        require(all(type(access[k]) is list for k in ("pointer_checks", "loops", "shape")), "INVALID_EFFECT_SCHEMA")
        if access["device_address"]:
            require(
                same and access["offset"] is None and not access["pointer_checks"] and not g.get("cv_mask_contract"),
                "INVALID_EFFECT_PROOF")
        else:
            require(
                access["offset"] is not None
                and (same or (kind == "byte_domain" and
                              (rule == "SupportedEffect" or rule == "PreserveVolatile" and access["volatile"] or rule in
                               ("ReplicateEffect", "ShareInvariantLoad") and readonly))), "INVALID_EFFECT_PROOF")
        if not access["device_address"] and (writes or not same or g.get("cv_mask_contract")
                                             or g.get("require_full_masks")):
            intervals[i] = access

    schedule = g.get("loop_schedule")
    if schedule is not None:
        require(
            schedule["kind"] == "sequential_iterations_v1" and schedule["version"] == 1
            and schedule["grid_policy"] == "preserve" and schedule["factor"] == factor and not g.get("layout_checks")
            and any(schedule["loop"] in a["loops"] for a in accesses), "INVALID_LOOP_SCHEDULE")
    reduction = {}
    if g.get("require_same_fractal_bounds"):
        mask = g["cv_mask_contract"]
        require(
            mask["version"] == 1 and len(mask["inputs"]) == 2 and {x["operand"]
                                                                   for x in mask["inputs"]} == {0, 1}
            and mask["outputs"] and sorted(map(index, mask["outputs"])) == writes, "INVALID_CV_MASK")
        for x in mask["inputs"]:
            i = x["access"]
            require(
                index(i) in intervals and i not in writes and sorted(map(index, x["axes"])) == [0, 1],
                "INVALID_CV_MASK")
            reduction.setdefault(i, set()).add(x["axes"][1 - x["operand"]])
    seen = set()
    for layout in g.get("layout_checks", ()):
        i = layout["access_id"]
        require(
            i in intervals and i not in seen and layout["factor"] == factor and layout["axis"] == g["axis"]
            and layout["version"] == 1 and layout["root"] == accesses[i]["root"]
            and layout["bytes"] == accesses[i]["bytes"] and len(layout["positive"]) == 1
            and 1 <= len(layout["checks"]) <= 16 and len(layout["pointer_checks"]) == 2, "INVALID_LAYOUT_GUARD")
        seen.add(i)
    return intervals, reduction


def _prove(g, plan, values, grid, factor):
    axis = g["axis"]
    physical = list(grid)
    if g.get("loop_schedule"):
        _Domain(values, grid, {}).loop(g["loop_schedule"]["loop"], factor)
    else:
        physical[axis] = (grid[axis] + factor - 1) // factor
    require(math.prod(physical) <= _MAX_GRID, "G0_TASK_COUNT_OVERFLOW")
    intervals, reduction = plan
    spans = []
    for i, a in enumerate(g["accesses"]):
        ptr = values[a["root"]]
        require(0 < ptr < 2**64, "INVALID_MEMORY_ARGUMENT")
        if i not in intervals:
            continue
        span = _Domain(values, grid, a).interval(a, ptr, reduction.get(i, ()), bool(reduction),
                                                 g.get("require_full_masks"))
        if span:
            lo, hi, write = span
            for start, end, other in spans:
                require(not (write or other) or end <= lo or hi <= start, "WRITE_ALIAS")
            spans.append(span)
    for view in g.get("layout_checks", ()):
        domain = _Domain(values, grid, view, physical=physical)
        require(axis not in domain.splits, "INVALID_LAYOUT_PROGRAM_SPLIT")
        require(scalar(domain.expr(view["positive"][0])) > 0, "NON_POSITIVE_LAYOUT_STRIDE")
        for check in view["checks"]:
            domain.expr(check)
        for check in view["pointer_checks"]:
            lo, hi = bounds(domain.expr(check), domain.counts)
            address = values[view["root"]]
            bounded(address + lo, address + hi + view["bytes"] - 1, 64, True)
    return True, "PROVEN_AT_RUNTIME"


_INVALID = (GuardFailure, KeyError, IndexError, TypeError, ValueError, ArithmeticError, RecursionError)


def _simplify(expr, dependencies):
    """Validate live expressions and fold only checked constant subtrees."""
    if isinstance(expr, dict):
        for part in expr.values():
            _simplify(part, dependencies)
    elif isinstance(expr, list) and expr:
        for part in expr:
            _simplify(part, dependencies)
        op = expr[0]
        if not isinstance(op, str):
            return
        if op in ("true", "false", "unknown", "and"):
            require(len(expr) == (3 if op == "and" else 1), "INVALID_MASK")
            return
        if op in ("arg", "const", "pid", "grid", "iv", "pid_div", "pid_rem", "coord"):
            split = op in ("pid_div", "pid_rem", "coord")
            require(len(expr) == 3 + split and type(expr[1]) is int, "INVALID_GUARD_EXPRESSION")
            bounded(0, 0, expr[-1])
            if op == "const":
                bounded(expr[1], expr[1], expr[2])
            elif op == "arg":
                require(expr[1] >= 0, "INVALID_MEMORY_ARGUMENT")
                dependencies.add(expr[1])
            elif op in ("pid", "grid", "pid_div", "pid_rem"):
                require(0 <= expr[1] < 3 and expr[-1] == 32, "INVALID_PROGRAM_AXIS")
            if split:
                require(0 < index(expr[2]) <= _MAX_GRID, "INVALID_EXTENT")
            return
        require(len(expr) == 4, "INVALID_GUARD_EXPRESSION")
        if op in ("slt", "ult", "eq"):
            bounded(0, 0, expr[3])
            return
        require(op in ("addi", "subi", "muli", "minsi", "maxsi", "extsi", "trunci", "extui"),
                "UNSUPPORTED_GUARD_EXPRESSION")
        bounded(0, 0, expr[1])
        cast = op in ("extsi", "trunci", "extui")
        if cast:
            bounded(0, 0, expr[3])
        operands = expr[2:3] if cast else expr[2:]
        require(all(isinstance(t, list) and t for t in operands), "INVALID_GUARD_EXPRESSION")
        if all(t[0] == "const" for t in operands):
            value = scalar(_Domain({}, (1, 1, 1), {}).expr(expr))
            expr[:] = ["const", value, expr[1]]


def _prepare_guard(guard, factor, cv_lowering):
    spec = deepcopy(guard)
    intervals, reduction = _bind_guard(spec, factor, cv_lowering)
    dependencies = set()
    layouts = spec.get("layout_checks", ())
    # Only byte-domain accesses, layout checks and a grouped loop read live scalars.
    _simplify([*intervals.values(), *layouts, (spec.get("loop_schedule") or {}).get("loop")], dependencies)
    for view in layouts:
        check, = view["positive"]
        require(check[0] != "const" or check[1] > 0, "NON_POSITIVE_LAYOUT_STRIDE")
    for access in intervals.values():
        require(
            len(access["shape"]) <= 8 and all(type(n) is int and n > 0 for n in access["shape"]),
            "INVALID_EFFECT_SCHEMA")
        if spec.get("require_full_masks"):
            for node in nodes(access.get("mask")):
                if node[0] == "slt" and node[1][0] == node[2][0] == "const":
                    require(node[1][1] < node[2][1], "CV_MASK_NOT_FULL")
                require(node != ["false"], "CV_MASK_NOT_FULL")
    return spec, (intervals, reduction), dependencies


def static_refusal(guard, factor, cv_lowering=None):
    """Reject a provably impossible transform before auto ranks its siblings."""
    try:
        _prepare_guard(guard, factor, cv_lowering)
    except GuardFailure as error:
        if str(error) not in ("INDEX_OVERFLOW", "NON_POSITIVE_LAYOUT_STRIDE", "CV_MASK_NOT_FULL"):
            raise
        return str(error)


def _dense_store(expr, width):
    # Exactly one unmasked store at x + gx * (y + gy * z). The physical task
    # count is checked on each call, so even 64 lanes times 8 bytes plus a
    # signed i32 translation cannot overflow these i64 operations.
    if expr[:2] != ["muli", 64] or expr[3] != ["const", width, 64]:
        return None

    def wide(op, i):
        return ["extsi", 64, [op, i, 32], 32]

    linear = wide("pid", 2)
    for i in (1, 0):
        linear = ["addi", 64, wide("pid", i), ["muli", 64, wide("grid", i), linear]]
    offset = expr[2]
    if offset == linear:
        return ["const", 0, 64]
    if offset[:3] == ["addi", 64, linear] and offset[3][:2] == ["extsi", 64] and offset[3][3] == 32:
        shift = offset[3][2]
        # A translation must be uniform. A pid-dependent shift changes strides.
        scalar = shift[2] if shift[:2] == ["muli", 32] and shift[3][0] == "const" else shift
        if scalar[0] in ("arg", "const") and scalar[2] == 32:
            return shift


def _direct_rule(g, intervals, signature, checks):
    """Reduce all remaining integer obligations to one closed interval and a divisor."""
    if (not signature or g.get("layout_checks") or g.get("loop_schedule") or g.get("cv_mask_contract")
            or g.get("require_full_masks")):
        return None
    source, low, high, divisor = None, -(1 << 63), (1 << 63) - 1, 1
    for origin, lower, upper, multiple in checks:
        if source and source != origin:
            return None
        source = origin
        low, high, divisor = max(low, lower), min(high, upper), math.lcm(divisor, multiple)
    for i, a in enumerate(g["accesses"]):
        # A legal F1 call already guarantees the final address of an unconditional access.
        # Never infer this from a sample pointer, a mask or a speculative intermediate.
        if (a["volatile"] or a["device_address"] or a["loops"] or a["shape"] or a["mask"] not in (None, ["true"])
                or any(p != a["offset"] for p in a["pointer_checks"])):
            return None
        if i not in intervals:
            continue
        expr = a["offset"]
        if not isinstance(expr, list):
            return None
        while expr[:3] == ["addi", 64, ["const", 0, 64]]:
            expr = expr[3]
        if a["write"]:
            if len(g["accesses"]) != 1 or (expr := _dense_store(expr, a["bytes"])) is None:
                return None
        scale, width = 1, 64
        if expr[0] == "muli" and expr[3][0] == "const":
            scale, width = expr[3][1], expr[1]
            if scale <= 0:
                return None
            expr = expr[2]
        if expr[0] == "const":
            # _simplify already checked and folded constant arithmetic.
            continue
        if expr[0] not in ("arg", "grid", "pid") or width not in (32, 64) or expr[2] not in (32, 64):
            return None
        k = expr[1]
        origin = ("arg" if expr[0] == "arg" else "grid", k)
        if source and source != origin:
            return None
        if origin[0] == "arg" and signature[k] not in ("i32", "i64"):
            return None
        source = origin
        limit = 1 << (width - 1)
        lo = max(-(1 << (expr[2] - 1)), -(limit // scale))
        hi = min((1 << (expr[2] - 1)) - 1, (limit - 1) // scale)
        low, high = max(low, lo), min(high, hi + (expr[0] == "pid"))
    if source is None or source[0] == "grid" and low <= 1 and high >= _MAX_GRID and divisor == 1:
        return ()
    return (*source, low, high, divisor)


def _check_integer(kind, value, low, high, divisor):
    if not low <= value <= high:
        raise GuardFailure("INDEX_OVERFLOW")
    if value % divisor:
        raise GuardFailure("CV_GRID_NOT_DIVISIBLE" if kind == "grid" else "NOT_DIVISIBLE")


class RuntimeGuard:
    """Bind a check once. Only complex plans allocate a proof cache."""

    def __init__(self, guard, factor, signature=None, *, checks=(), cv_lowering=None):
        self.failure = self.direct = None
        self.reads = ()
        try:
            spec, plan, dependencies = _prepare_guard(guard, factor, cv_lowering)
            self.axis, self.factor = spec["axis"], factor
            roots = {a["root"] for a in spec["accesses"]}
            for (kind, k), low, high, divisor in checks:
                require(
                    kind in ("arg", "grid") and type(k) is int and k >= 0
                    and all(type(n) is int for n in (low, high, divisor)) and divisor > 0 and low <= high,
                    "INVALID_INTEGER_RULE")
                if kind == "arg":
                    dependencies.add(k)
                else:
                    require(k < 3, "INVALID_PROGRAM_AXIS")
            require(roots.isdisjoint(dependencies), "INVALID_MEMORY_ARGUMENT")
            indices = tuple(sorted(roots | dependencies))
            if signature is not None:
                require(
                    indices[-1] < len(signature) and all(signature[i].startswith("*") for i in roots)
                    and all(signature[i] in ("i1", "i32", "i64", "u32", "u64") for i in dependencies),
                    "INVALID_MEMORY_ARGUMENT")
                self.direct = _direct_rule(spec, plan[0], signature, checks)
                if self.direct is not None:
                    return
            self.reads = tuple((i, i in roots) for i in indices)
        except _INVALID as error:
            self.failure = str(error) or "INVALID_PROOF_SCHEMA"
            return

        @lru_cache(64)
        def evaluate(snapshot, grid):
            try:
                values = dict(zip(indices, snapshot))
                for (kind, k), low, high, divisor in checks:
                    v = grid[k] if kind == "grid" else values[k]
                    _check_integer(kind, v, low, high, divisor)
                return _prove(spec, plan, values, grid, factor)
            except GuardFailure as error:
                if str(error).startswith(
                    ("INVALID_", "UNSUPPORTED_GUARD_")) and str(error) != "INVALID_MEMORY_ARGUMENT":
                    raise BatchCompileError(str(error)) from error
                return False, str(error)

        self.evaluate = evaluate

    def __call__(self, args, grid, positions=None):
        if self.failure:
            return False, self.failure
        try:
            grid = tuple(map(index, grid))
            require(len(grid) == 3 and all(0 <= v <= _MAX_GRID for v in grid), "GRID_OUT_OF_RANGE")
            require(0 not in grid, "EMPTY_GRID")
        except _INVALID as error:
            return False, str(error)
        return self.check(args, grid, positions)

    def check(self, args, grid, positions):
        """JIT and direct launches already validated the three logical dimensions."""
        try:
            if self.direct is not None:
                n = grid[self.axis]
                require(((n + self.factor - 1) // self.factor) * (math.prod(grid) // n) <= _MAX_GRID,
                        "G0_TASK_COUNT_OVERFLOW")
                if self.direct:
                    kind, k, low, high, divisor = self.direct
                    v = grid[k] if kind == "grid" else index(args[k if positions is None else positions[k]])
                    _check_integer(kind, v, low, high, divisor)
                return True, "PROVEN_AT_RUNTIME"
            snapshot = []
            for i, pointer in self.reads:
                arg = args[i if positions is None else positions[i]]
                pointer_fn = getattr(arg, "data_ptr", None) if pointer else None
                snapshot.append(index(pointer_fn() if pointer_fn is not None else arg))
        except (GuardFailure, TypeError, ValueError, OverflowError) as error:
            return False, str(error)
        return self.evaluate(tuple(snapshot), grid)


def check_guard(guard, args, grid, factor):
    try:
        return RuntimeGuard(guard, factor)(args, grid)
    except _INVALID + (BatchCompileError, ) as error:
        return False, str(error)


class BatchKernel:
    """Both executables are immutable. The last successful submission is thread-local."""

    def __init__(self, base, candidate, factor, report, positions, selection=None, *, types=None):
        self.baseline, self.candidate = base, candidate
        self.block_batching = report
        self.reason = report.get("reason")
        self.factor = factor
        self.axis = report.get("selected_axis")
        self.positions = tuple(positions)
        self.cv = report.get("cv_mode") in ("independent_batch_v1", "spatial_concat_v1")
        self.loop = report.get("vv_lowering") == "sequential_iterations_v1"
        self.local = threading.local()
        if selection is not None:
            self.block_auto_selection = selection
        if candidate is not None:
            checks = ((("grid", self.axis), 1, _MAX_GRID, factor), ) if self.cv else ()
            self.guard = RuntimeGuard(report["guard"], factor, types, checks=checks,
                                      cv_lowering=report.get("cv_lowering"))
            if self.guard.failure:
                raise BatchCompileError(self.guard.failure)

    def __getattr__(self, name):
        return getattr(self.candidate or self.baseline, name)

    def select(self, dims, args, cores=None, floor=None):
        if self.candidate is None:
            return self.baseline, self.reason
        n = dims[self.axis]
        if _capture_state() is not False:
            return self.baseline, "CAPTURE_BASELINE"
        if not self.cv:
            if not self.loop and n < 2:
                return self.baseline, "GRID_NOT_REDUCED"
            if cores is None:
                from triton.runtime import driver
                cores = driver.active.utils.get_aivector_core_num()
                floor = os.getenv("TA_BLOCK_BATCHING_CORE_FLOOR")
            floor = cores if floor is None else int(floor)
            groups = n if self.loop else (n + self.factor - 1) // self.factor
            if groups * (math.prod(dims) // n) < floor:
                return self.baseline, "GRID_BELOW_CORE_FLOOR"
        allowed, reason = self.guard.check(args, dims, self.positions)
        return (self.candidate if allowed else self.baseline), reason

    def record(self, dims, selected, why):
        self.local.last = dims, selected is self.candidate, why

    @property
    def last_launch(self):
        latest = getattr(self.local, "last", None)
        if latest is None:
            return dict(runtime_status="NOT_LAUNCHED")
        dims, applied, reason = latest
        grid = list(dims)
        if applied and not self.loop:
            grid[self.axis] = (grid[self.axis] + self.factor - 1) // self.factor
        return dict(runtime_status="APPLIED" if applied else "BASELINE_SELECTED", requested_factor=self.factor,
                    applied_factor=self.factor if applied else 1, original_grid=dims, batch_grid=tuple(grid),
                    owner="block_batching" if applied else "baseline", reason=reason, selected_axis=self.axis,
                    grouping="loop_iterations" if self.loop and applied else "programs", plan_id=self.hash)

    def _init_handles(self):
        self.baseline._init_handles()
        if self.candidate is not None:
            self.candidate._init_handles()

    def launch_metadata(self, *args):
        return None

    def run(self, x, y, z, stream, function, packed, metadata, enter, exit_hook, *args):
        dims = (x, y, z)
        if not all(type(v) is int and 0 <= v <= _MAX_GRID for v in dims):
            raise ValueError("invalid launch grid")
        if 0 in dims:
            self.record(dims, self.baseline, "EMPTY_GRID")
            return
        from triton.runtime import driver
        from triton.runtime.autotuner import _in_autotune
        # Cached handles (e.g. libentry) bypass the JIT policy check.
        if _in_autotune.get():
            choice, why = self.baseline, "AUTOTUNE"
        else:
            cores = driver.active.utils.get_aivector_core_num() if self.candidate is not None else None
            if self.candidate is not None and (type(cores) is not int or cores <= 0 or math.prod(dims) <= cores):
                choice, why = self.baseline, "SMALL_GRID"
            else:
                choice, why = self.select(dims, args, cores, _resources()[1])
        meta = choice.launch_metadata(dims, stream, *args)
        result = choice.run(*dims, stream, choice.function, choice.packed_metadata, meta, enter, exit_hook, *args)
        self.record(dims, choice, why)
        return result

    def __getitem__(self, grid):
        from triton import knobs
        from triton.runtime import driver
        grid = tuple(grid) + (1, ) * (3 - len(grid))

        def launch(*args, stream=None):
            if stream is None:
                stream = driver.active.get_current_stream(driver.active.get_current_device())
            return self.run(*grid, stream, None, None, None, knobs.runtime.launch_enter_hook,
                            knobs.runtime.launch_exit_hook, *args)

        return launch


# Candidate compilation is optional. F1 compilation and device submission are not retried.
class BatchCompileError(RuntimeError):

    def __init__(self, message, *, stage="bind"):
        self.stage = stage
        super().__init__(f"{stage}: {message}")


def _compile_failure(error, stage):
    """Return a bounded, serializable diagnostic without retaining a traceback."""
    try:
        diagnostic = str(error)[-2400:]
    except Exception:
        diagnostic = type(error).__name__
    return dict(reason="CANDIDATE_COMPILATION_FAILED", stage=stage, analysis=dict(failure_kind=type(error).__name__,
                                                                                  diagnostic=diagnostic))


@dataclass
class BatchDecline:
    reason: str
    stage: str
    analysis: dict = None


class _Rejected(Exception):
    pass


def checked_stage(lower):

    def checked(module, metadata):
        result = lower(module, metadata)
        if isinstance(result, BatchDecline):
            raise _Rejected(result)
        return result

    return checked


def has_dot(module):
    return "tt.dot" in str(module)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _vv(report):
    return report.get("owner") == "block_batching" and report.get("cv_mode") == "disabled" and report.get(
        "lane_width", 1) > 1


def vv_computation_refusal(report):
    if not _vv(report):
        return
    reason = "VV_COMPUTATION_DOMAIN_NOT_PROVEN"
    try:
        proof = report["computation"]
        loop = report.get("vv_lowering") == "sequential_iterations_v1"
        require(
            proof["version"] == 2 and proof["scope"] == "normalized_original_program"
            and proof["stage"] == "semantic_ttir_before_memory_views"
            and proof["lane_policy"] == "separate_original_domains"
            and proof["schedule"] == ("sequential_iterations" if loop else "program_lanes"), reason)
        records = proof["aggregations"]
        generated = []
        for op, domain in (("reduce", "original_program_reduction"), ("scan", "independent_row_scan")):
            matches = [a for a in records if a["kind"] == op]
            require(len(matches) == report["operations"].get("tt." + op, 0), reason)
            for a in matches:
                shape = a["original_shape"]
                axis = a["lifted_axis"]
                require(a["domain"] == domain and a["mapped_operations"] and (loop or len(a["mapped_operations"]) == 1),
                        reason)
                for target in a["mapped_operations"]:
                    generated.append(target["id"])
                    prefix = target["batch_prefix"]
                    require(
                        type(prefix) is bool and not (loop and prefix)
                        and target["axis"] == axis == a["original_axis"] + int(prefix)
                        and target["shape"] == ([report["lane_width"], *shape] if prefix else shape), reason)
        require(sorted(generated) == list(range(len(generated))), reason)
        require(all(a["kind"] in ("reduce", "scan") for a in records), reason)
    except _INVALID:
        return reason


def _structured(rows):
    return bool(rows) and all(
        r.get("reason") == "ALREADY_STRUCTURED" and r.get("control_flow_independent") is True
        and r.get("proof_scope") == "existing_guard_no_wrap" and r.get("mask_class") == "independent_axes"
        and r.get("action") == "Keep" and not r["rewritten"] for r in rows)


def vv_layout_refusal(report):
    if not _vv(report):
        return
    rows = report["layout"]["accesses"]
    if any(r.get("reason") == "SYMBOLIC_LAYOUT_BRIDGE_UNSUPPORTED" for r in rows):
        return "VV_SYMBOLIC_LAYOUT_NOT_PROVEN"
    ops = report["operations"]
    if not rows or any(ops.get(op) for op in ("tt.dot", "tt.reduce", "tt.scan")):
        return
    flow = bool(ops.get("scf.for") or ops.get("scf.if"))
    if flow and not all(r.get("control_flow_independent") for r in rows):
        return
    if not flow and _structured(rows):
        return
    independent = False
    for r in rows:
        if r["rewritten"] or len([n for n in r["original_shape"] if n > 1]) > 1:
            return
        if r["mask_class"] == "shared":
            continue
        if not r["original_shape"] or r["mask_class"] != "independent_axes":
            return
        independent = True
    if independent:
        return "VV_POINTWISE_MEMORY_VIEW_REQUIRED"


def vv_memory_lowering_refusal(report):
    if not _vv(report):
        return
    obs = report.get("layout", {}).get("lowering_observation") or {}
    counts = [obs.get(k) for k in ("indirect_load_ops", "indirect_store_ops")]
    if obs.get("stage") != "ttadapter" or obs.get("scope") != "module" or any(
            type(n) is not int or n < 0 for n in counts):
        return "VV_MEMORY_LOWERING_NOT_PROVEN"
    if any(counts):
        return "VV_INDIRECT_MEMORY_NOT_SUPPORTED"


def memory_compile_options(meta, path, available):
    r = meta.get("block_batching", {})
    if (meta.get("block_batching_factor", 1) <= 1 or r.get("owner") != "block_batching"
            or r.get("cv_mode") != "disabled" or not is_a5_target(meta["target"].arch) or meta["mix_mode"] != "aiv"
            or meta["parallel_mode"] != "simd"):
        return []
    mem = r["memory_lowering"]
    layout = r.get("layout", {})
    obs = layout.get("lowering_observation", {})
    mem["structured_row_copy"] = bool(
        _structured(layout.get("accesses")) and obs.get("stage") == "ttadapter" and obs.get("scope") == "module"
        and obs.get("memref_copy_ops", 0) > 0 and obs.get("indirect_load_ops") == obs.get("indirect_store_ops") == 0)
    mem["libcall_inlining"] = bool((mem["dynamic_contiguous_copy"] or mem["structured_row_copy"]) and available(path))
    return ["--enable-lib-call-no-inline=false"] if mem["libcall_inlining"] else []


def mask_refusal(guard):
    for entry in guard["cv_mask_contract"]["inputs"]:
        access = guard["accesses"][entry["access"]]
        mask = access["mask"]
        if mask and all(
                x[0] in ("const", "coord", "slt", "ult", "and", "addi", "subi", "muli", "extsi", "trunci", "true")
                for x in nodes(mask)):
            domain = _Domain({}, (1, 1, 1), dict(shape=access["shape"]))
            try:
                domain.region(mask, domain.counts.copy(), [entry["axes"][1 - entry["operand"]]], 32 // access["bytes"])
            except GuardFailure as error:
                return str(error)


def validate_compilation_result(meta, *, loading=False):
    r = meta["block_batching"]
    cv = r["cv_mode"] != "disabled"
    loop = r["vv_lowering"] == "sequential_iterations_v1"
    transforms = meta.get("program_grid_transforms")
    if (r["cv_mode"] not in ("disabled", "independent_batch_v1", "spatial_concat_v1")
            or (r["cv_lowering"] in CV_MASKED_BATCH_LOWERINGS) != bool(r["guard"].get("require_same_fractal_bounds"))
            or r["owner"] != "block_batching" or r["plan_id"] != meta["hash"]
            or r["lane_width"] != meta["block_batching_factor"] or r["selected_axis"] != r["guard"]["axis"]
            or loop != bool(r["guard"].get("loop_schedule"))):
        raise BatchCompileError("inconsistent candidate metadata")
    if not loop:
        from .program_grid import normalize_program_grid_transforms
        grid = normalize_program_grid_transforms(transforms)
        step, = grid["transforms"]
        if (grid["version"] != 3 or step["kind"] != "ceil_div" or step["axis"] != r["selected_axis"]
                or step["factor"] != r["lane_width"]):
            raise BatchCompileError("inconsistent grid mapping")
    elif transforms:
        raise BatchCompileError("loop grouping changed grid")
    if cv and r["cv_lowering"] not in CV_AUTO_BLOCKIFY_LOWERINGS:
        return BatchDecline("UNSUPPORTED_CV_LOWERING", "npubin")
    if meta["mix_mode"] not in (("mix", "aic") if cv else ("aiv", )):
        return BatchDecline("UNSUPPORTED_EXECUTION_MODE", "npubin")
    # On load the parent binds and simplifies the plan once, in RuntimeGuard.
    if not loading and (reason := static_refusal(r["guard"], r["lane_width"], r["cv_lowering"])):
        return BatchDecline(reason, "npubin")


def vendor_decline(error, report, cv_resources):
    """Classify resource errors for reporting. Other compiler failures fall back at the candidate boundary."""
    diagnostic = (error.stdout or b"") + b" " + (error.stderr or b"")
    diagnostic = diagnostic.decode(errors="replace").lower()
    if error.returncode != 1 or any(t in diagnostic
                                    for t in ("llvm error", "segmentation fault", "assertion", "internal error",
                                              "verifier failed", "unexpected", "fatal error")):
        return
    cv = cv_resources and report.get("cv_mode") in ("spatial_concat_v1", "independent_batch_v1")
    buffers = r"ub|l1|l0[abc]" + (r"|cbuf|c[abc]" if cv else "")
    overflow = re.search(rf"\b(?:{buffers}) overflow,\s*requires (\d+) bits while (\d+) bits available\b", diagnostic)
    if overflow and int(overflow[1]) > int(overflow[2]):
        return BatchDecline("CV_TARGET_RESOURCE_REJECTED" if cv else "RESOURCE_LIMIT", "npubin")


# Only a bytecode module and explicit compiler inputs cross the process boundary.
def _generalize_data_arguments(arguments, names):
    for name in names:
        item = arguments.get(name, {})
        if type(item.get("value")) is int and abs(item["value"]) > 1:
            item.pop("value")


def _variant_hash(source, backend, options, env):
    from triton.runtime.cache import get_cache_key
    return sha256(get_cache_key(source, backend, options, env).encode()).hexdigest()


def _ir_context(backend):
    from triton._C.libtriton import ir
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    return context


def _compile_knobs():
    from triton import knobs
    # The worker inherits the environment. Only send Python overrides, never hooks.
    overrides = {}
    for name in ("compilation", "ascend", "autotuning"):
        group = getattr(knobs, name)
        overrides[name] = {k: vars(group)[k] for k in group.knob_descriptors if k in vars(group)}
    overrides["compilation"]["instrumentation_mode"] = knobs.compilation.instrumentation_mode
    overrides["compilation"].pop("always_compile", None)
    return overrides


def _candidate_source_hash(request):
    return digest([request["bytecode"], request["knobs"]])


def _compile_job(directory, request):
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource, _compile, make_backend
    from .reuse.snapshot import decode
    from .compiler import make_ttir
    from . import block_auto
    backend = make_backend(GPUTarget(**request["target"]))
    options = decode(request["options"])
    env = request["env"]
    file = directory / "source.mlirbc"
    if sha256(file.read_bytes()).hexdigest() != request["bytecode"]:
        raise BatchCompileError("source mismatch")

    class Input(ASTSource):

        def hash(self):
            return _candidate_source_hash(request)

        def make_ir(self, target, options, codegen_fns, module_map, context):
            module = ir.parse_mlir_module(str(file), context)
            module.context = context
            return module

    src = Input(SimpleNamespace(__name__=request["name"]), {})
    factor = options["block_batching_factor"]
    selection = None
    contract = options.pop("block_auto_contract", None)
    if factor == "auto":
        contract = json.loads(contract)
        context = _ir_context(backend)
        arch, _, limit, _ = options["block_compile_context"]

        def lower(axis, width):
            values = dict(options, block_batching_axis=axis, block_batching_factor=width)
            opts = backend.parse_options(values)
            module = src.make_ir(None, None, None, None, context)
            metadata = dict(vars(opts), hash=_variant_hash(src, backend, opts, env))
            result = make_ttir(module, metadata, opts)
            if isinstance(result, BatchDecline):
                return None, dict(reason=result.reason, stage=result.stage)
            report = metadata.get("block_batching", {})
            if width > 1:
                reason = static_refusal(report["guard"], width, report["cv_lowering"])
                if reason:
                    return None, dict(reason=reason, stage="ttir")
            return module, report

        selection = block_auto.select(contract, request["scalars"], arch, limit, options["block_batching_axis"],
                                      request["cv"], lower)
        factor = selection["selected_factor"]
        if factor == 1:
            return dict(selection=selection, reason=selection["reason"])
        row = selection["candidates"][selection["selected_key"]]
        if factor not in (2, 4) or row["factor"] != factor or row["axis"] != selection["selected_axis"]:
            raise BatchCompileError("invalid scoring decision")
        options.update(block_batching_axis=row["requested_axis"], block_batching_factor=factor)
    try:
        kernel = _compile(src, backend.target, options, env)
    except Exception as error:
        if isinstance(error.__cause__, _Rejected):
            decline = error.__cause__.args[0]
            result = dict(reason=decline.reason, stage=decline.stage, analysis=decline.analysis)
        else:
            result = _compile_failure(error, getattr(error, "stage_name", None) or "compile")
        return dict(result, selection=selection, factor=factor)
    return dict(selection=selection, hash=kernel.hash, factor=factor, axis=options["block_batching_axis"])


def _worker():
    from triton import knobs
    path = Path(sys.argv[1])
    request = json.loads((path / "compile.json").read_text())
    # Restore the Python view without descriptor setters changing the inherited environment.
    knobs.propagate_env = request["propagate_env"]
    for name, values in request["knobs"].items():
        vars(getattr(knobs, name)).update(values)
    vars(knobs.compilation).update(always_compile=request["force"])
    vars(knobs.cache).update(request["cache"])
    result = _compile_job(path, request)
    (path / "result.json").write_text(json.dumps(result))


def _submit(directory, request):
    (directory / "compile.json").write_text(json.dumps(request))
    command = [
        sys.executable, "-B", "-c", "from triton.backends.ascend.block_batching import _worker; _worker()",
        str(directory)
    ]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(p) for p in sys.path if p))
    try:
        result = subprocess.run(command, env=env, capture_output=True, timeout=180)
    except subprocess.TimeoutExpired:
        return dict(reason="CANDIDATE_TIMEOUT")
    except OSError as error:
        raise BatchCompileError(str(error), stage="spawn") from error
    if result.returncode:
        detail = result.stderr.decode(errors="replace")[-2200:]
        raise BatchCompileError(f"worker exit {result.returncode}: {detail}", stage="candidate")
    try:
        reply = json.loads((directory / "result.json").read_text())
    except (OSError, ValueError) as error:
        raise BatchCompileError("invalid worker result") from error
    if not isinstance(reply, dict) or ("hash" in reply) == ("reason" in reply):
        raise BatchCompileError("invalid worker result")
    return reply


def _load(base, request, backend, options, answer):
    from triton.compiler.compiler import CompiledKernel
    from triton.runtime.cache import get_cache_manager
    src = base.src
    factor, axis = answer["factor"], answer["axis"]
    if (type(factor) is not int or factor < 2 or factor > 64 or type(axis) is not int or axis not in (-1, 0, 1, 2)
            or options["block_batching_factor"] not in ("auto", factor)
            or options.get("block_batching_axis", -1) not in (-1, axis)):
        raise BatchCompileError("candidate request mismatch")
    if options["block_batching_factor"] == "auto" and (factor not in (2, 4) or
                                                       (answer.get("selection")
                                                        or {}).get("selected_factor") != factor):
        raise BatchCompileError("candidate selection mismatch")
    resolved = dict(options, block_batching_factor=factor, block_batching_axis=axis)
    resolved.pop("block_auto_contract", None)
    identity = _variant_hash(SimpleNamespace(hash=lambda: _candidate_source_hash(request)), backend,
                             backend.parse_options(resolved), request["env"])
    if identity != answer["hash"]:
        raise BatchCompileError("candidate key mismatch")
    group = get_cache_manager(identity).get_group(src.name[:150] + ".json")
    if not group:
        raise BatchCompileError("missing candidate cache entry")
    candidate = CompiledKernel(src, group, identity)
    meta = candidate.metadata._asdict()
    report = meta["block_batching"]
    if (meta["hash"] != identity or meta["target"] != backend.target
            or meta["block_batching_factor"] != answer["factor"]
            or meta["block_batching_binary_sha256"] != sha256(candidate.kernel).hexdigest()
            or meta["block_batching_plan_sha256"] != digest(report) or validate_compilation_result(meta, loading=True)):
        raise BatchCompileError("inconsistent executable")
    if answer.get("selection") and answer["selection"]["selected_axis"] != report["selected_axis"]:
        raise BatchCompileError("compiled axis differs from ranked axis")
    return candidate


def _resolve(base, request, backend, options, payload, force):
    """Cache only verified binaries and deterministic frontend decisions."""
    from triton import knobs
    from triton.runtime.cache import get_cache_manager
    key = digest([VALIDATION_POLICY, base.hash, request])
    cache = get_cache_manager(key)
    name = "decision.json"
    if not force and (path := cache.get_file(name)):
        try:
            record = json.loads(Path(path).read_text())
            saved = record["result"]
            if record["digest"] == digest([key, saved]):
                if "hash" in saved:
                    return saved, _load(base, request, backend, options, saved)
                if saved.get("reason"):
                    return saved, None
        except (OSError, ValueError, KeyError, TypeError, AttributeError, BatchCompileError):
            pass  # An evicted or incomplete index is an ordinary miss.
    with tempfile.TemporaryDirectory(prefix="ta-compile-") as path:
        directory = Path(path)
        (directory / "source.mlirbc").write_bytes(payload)
        # Cache locations and forced compilation do not change the generated binary.
        paths = dict(dir=str(Path(knobs.cache.dir).resolve()), dump_dir=str(Path(knobs.cache.dump_dir).resolve()))
        result = _submit(directory, dict(request, cache=paths, force=force, propagate_env=knobs.propagate_env))
    candidate = _load(base, request, backend, options, result) if "hash" in result else None
    static = result.get("stage") == "ttir" or (result.get("selection") or {}).get("selected_factor") == 1
    if candidate is not None or (static and result.get("reason") != "CANDIDATE_COMPILATION_FAILED"):
        cache.put(json.dumps(dict(result=result, digest=digest([key, result]))), name, binary=False)
    return result, candidate


def prepare(backend, base, ordinary, extra, cache):
    from triton import knobs
    from triton._C.libtriton import ascend
    from triton.compiler.compiler import ASTSource
    from triton.runtime.errors import OutOfResources
    from .reuse.snapshot import encode, SourceNotSerializable
    src = base.src
    if (knobs.compilation.override or knobs.cache.manager_class is not None
            or knobs.cache.remote_manager_class is not None or getattr(backend, "instrumentation", None)):
        return base  # Temporary context restrictions must not pin a manual request to F1.
    if not isinstance(src, ASTSource) or ordinary.is_pure_simt or ordinary.ir_override:
        return _F1_ONLY
    env = {k: v for k, v in base.metadata._asdict().items() if k.isupper()}
    if base.metadata.hash != base.hash or base.metadata.target != backend.target:
        raise BatchCompileError("baseline identity mismatch")
    if _variant_hash(src, backend, ordinary, env) != base.hash:
        return base
    values = dict(vars(ordinary), **extra)
    contract = values.get("block_auto_contract")
    if isinstance(contract, dict):
        values["block_auto_contract"] = None  # Hardware validation only needs the other options.
    options = backend.prepare_block_compile_options(values, cache=cache)
    # TTIR omits folded values. The launcher still receives every signature slot,
    # while ASTSource.constants indexes the full function (including omitted constexprs).
    slots = {name: i for i, name in enumerate(src.signature)}
    positions, names, types = [], [], []
    for i, name in enumerate(src.fn.arg_names):
        ty = src.signature.get(name)
        if ty == "constexpr" or (i, ) in src.constants or i in src.constants or name in src.constants:
            continue
        if type(ty) is not str:
            return _F1_ONLY
        positions.append(slots[name])
        names.append(name)
        types.append(ty)
    if isinstance(contract, str) and extra["block_batching_factor"] == "auto":
        contract = json.loads(contract)  # Validate a public compile request before attempting an optimization.
    # F1 is already compiled and its identity and the request have been checked. Only the
    # optional compilation is recoverable, including a crash in the isolated compiler.
    try:
        context = _ir_context(backend)
        mod = src.make_ir(backend.target, ordinary, backend.get_codegen_implementation(ordinary),
                          backend.get_module_map(), context)
        payload = ascend.serialize_block_input(mod)
        scalars = []
        if extra["block_batching_factor"] == "auto":
            # JIT arguments stay structured until data-only scalars have been generalized.
            args = {name: contract["arguments"][name] for name in names if name in contract["arguments"]}
            contract = dict(contract, arguments=args, argument_order=names)
            data = ascend.block_data_only_arguments(mod, len(positions))
            _generalize_data_arguments(args, (names[i] for i in data))
            scalars = [args.get(name, {}).get("value") for name in names]
            options["block_auto_contract"] = json.dumps(contract)
        inputs = encode(options)
        request = dict(name=src.name, bytecode=sha256(payload).hexdigest(), env=env, options=inputs, scalars=scalars,
                       target=vars(backend.target), cv=has_dot(mod), knobs=_compile_knobs())
        result, candidate = _resolve(base, request, backend, options, payload, knobs.compilation.always_compile)
    except SourceNotSerializable:
        return _F1_ONLY
    except Exception as error:
        stage = error.stage if isinstance(error, BatchCompileError) else "candidate"
        result, candidate = _compile_failure(error, stage), None
    choice = result.get("selection")
    factor = result.get("factor", extra["block_batching_factor"])
    if factor == "auto":
        factor = 1
    if candidate is not None and not knobs.ascend.compile_only:
        base._init_handles()
        try:
            candidate._init_handles()
        except (OutOfResources, NotImplementedError) as exc:
            if getattr(candidate, "_load_hook_started",
                       False) or (isinstance(exc, NotImplementedError)
                                  and not getattr(exc, "ascend_launcher_abi_mismatch", False)):
                raise
            result["reason"] = str(exc)
            candidate = None
    if candidate is None:
        reason = result["reason"]
        if choice and choice["selected_factor"] != 1:
            choice["compile_rejections"].append(dict(key=choice["selected_key"], reason=reason))
            choice.update(selected_factor=1, selected_key="unmerged", selected_axis=-1,
                          reason="BASELINE_AFTER_CANDIDATE_REJECTION")
        report = dict(
            result.get("analysis") or {}, compile_status="REJECTED", reason=reason, requested_factor=factor,
            applied_factor=1, owner="none")
        if result.get("stage") is not None:
            report["stage"] = result["stage"]
    else:
        report = deepcopy(candidate.metadata.block_batching)
        report.update(requested_factor=factor, applied_factor=factor, compile_status="APPLIED")
    return BatchKernel(base, candidate, factor, report, positions, choice, types=types)


def compile_bundle(backend, src, options, compile_variant, *, env_vars=None):
    """The public compile hook shares F1 and the same verified candidate builder."""
    ordinary = {k: v for k, v in options.items() if k not in _OPTIONS}
    cfg = backend.parse_options(dict(options))
    factor = cfg.block_batching_factor
    from triton.runtime.autotuner import _in_autotune
    base = compile_variant(ordinary)
    if factor == 1 or _in_autotune.get() or (factor == "auto" and
                                             (not cfg.block_auto_contract or not is_a5_target(backend.target.arch))):
        return base
    extra = {k: v for k, v in options.items() if k in _OPTIONS}
    plan = prepare(backend, base, backend.parse_options(ordinary), extra, None)
    return base if plan is _F1_ONLY else plan
