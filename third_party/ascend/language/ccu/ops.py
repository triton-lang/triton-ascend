# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""Native customer-facing PyTorch / Triton-Ascend IO-Die CCU operators.

Provides ergonomic functional ops (``all_gather``, ``reduce_scatter``, ``all_reduce``,
``all_to_all``, ``allgather_matmul``, ``matmul_reduce_scatter``, ``moe_shared_expert_overlap``)
on standard ``torch.npu`` tensors with ``0`` AIV/UB usage and ``0`` ``aclshmem`` dependency,
and registers ``torch.ops.triton_ccu.*`` custom ops with ``FakeTensor`` shape inference for
``torch.compile`` compatibility.
"""

from __future__ import annotations

import inspect
from typing import Callable
import torch
import torch.distributed as dist

from .collectives import (
    _CollectiveStageState,
    _check_dense_strided_layout,
    _cleanup_workspaces,
    _err_cls_from_exc,
    _err_cls_from_name,
    _finish_mutation_versions,
    _record_overlapping_versions,
    _safe_tensor_version,
    _strict_int,
    _tensor_abs_bounds,
    _tensor_storage_bounds,
    _tensors_byte_overlap,
    _validate_writable_dst_tensor,
    ccu_all_gather_into_tensor,
    ccu_all_reduce,
    ccu_all_to_all_reduce,
    ccu_all_to_all_single,
    ccu_all_to_all_v_gm,
    ccu_reduce_scatter_tensor,
)
from .context import CcuContext, CcuWork

_DEFAULT_AG_MM_OVERLAP_WORK_THRESHOLD = 50_000_000_000
_ORIG_ALL_GATHER_FN = ccu_all_gather_into_tensor
_ORIG_REDUCE_SCATTER_FN = ccu_reduce_scatter_tensor


def _accepts_stage_state(fn: object, orig_fn: object) -> bool:
    if fn is orig_fn:
        return True
    try:
        params = inspect.signature(fn).parameters  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return "_stage_state" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _invoke_ag_with_state(stage_state: _CollectiveStageState, *args: object, **kwargs: object) -> CcuWork | None:
    fn = ccu_all_gather_into_tensor
    if _accepts_stage_state(fn, _ORIG_ALL_GATHER_FN):
        work = fn(*args, _stage_state=stage_state, **kwargs)  # type: ignore[arg-type]
    else:
        work = fn(*args, **kwargs)  # type: ignore[arg-type]
    stage_state.exchanged = True
    stage_state.dispatched = True
    if not bool(kwargs.get("async_op", False)):
        stage_state.joined = True
    return work


def _invoke_rs_with_state(stage_state: _CollectiveStageState, *args: object, **kwargs: object) -> CcuWork | None:
    fn = ccu_reduce_scatter_tensor
    if _accepts_stage_state(fn, _ORIG_REDUCE_SCATTER_FN):
        work = fn(*args, _stage_state=stage_state, **kwargs)  # type: ignore[arg-type]
    else:
        work = fn(*args, **kwargs)  # type: ignore[arg-type]
    stage_state.exchanged = True
    stage_state.dispatched = True
    if not bool(kwargs.get("async_op", False)):
        stage_state.joined = True
    return work


def _cached_row_slice(buf: torch.Tensor, r0: int, r1: int) -> torch.Tensor:
    """Return a persistent contiguous row-slice view cached by storage pointer, shape, and canonical stride."""
    ptr = int(buf.data_ptr())
    raw_shape = getattr(buf, "shape", None)
    shape = tuple(int(s) for s in raw_shape) if raw_shape is not None else None
    stride_fn = getattr(buf, "stride", None)
    raw_strides = tuple(int(s) for s in stride_fn()) if callable(stride_fn) else None
    if shape is not None and raw_strides is not None and len(shape) == len(raw_strides):
        strides: tuple[int, ...] | None = tuple(0 if shape[d] <= 1 else raw_strides[d] for d in range(len(shape)))
    else:
        strides = raw_strides
    dtype = getattr(buf, "dtype", None)
    elem_size = int(buf.element_size()) if hasattr(buf, "element_size") else 0
    r0_i, r1_i = int(r0), int(r1)
    layout = (ptr, shape, strides, dtype, elem_size)
    bounds_key = (r0_i, r1_i)
    cached_state = getattr(buf, "_ccu_row_slices", None)
    if (isinstance(cached_state, tuple) and len(cached_state) == 2 and cached_state[0] == layout
            and isinstance(cached_state[1], dict) and bounds_key in cached_state[1]):
        return cached_state[1][bounds_key]
    view = buf[r0_i:r1_i]
    if isinstance(cached_state, tuple) and len(cached_state) == 2 and cached_state[0] == layout and isinstance(
            cached_state[1], dict):
        slices = cached_state[1]
    else:
        slices = {}
        try:
            setattr(buf, "_ccu_row_slices", (layout, slices))
        except AttributeError:
            return view
    slices[bounds_key] = view
    return view


def _is_default_world_group(group: dist.ProcessGroup | None) -> bool:
    return group is None or (dist.is_initialized() and group is dist.group.WORLD)


_HAS_TORCH_COMPILER_IS_COMPILING = hasattr(getattr(torch, "compiler", None), "is_compiling")


def _is_torch_compiling() -> bool:
    return bool(_HAS_TORCH_COMPILER_IS_COMPILING and torch.compiler.is_compiling())


def _has_tensor_names(tensor: object) -> bool:
    if not isinstance(tensor, torch.Tensor) or _is_torch_compiling():
        return False
    if _check_dense_strided_layout(tensor, "")[0] is not None:
        return False
    has_names_fn = getattr(tensor, "has_names", None)
    if has_names_fn is None:
        return False
    try:
        return bool(has_names_fn())
    except Exception:
        return False


def _is_fx_proxy(tensor: object) -> bool:
    mod = getattr(type(tensor), "__module__", "")
    return isinstance(mod, str) and mod.startswith("torch.fx")


def _can_use_custom_op_tensor(tensor: object) -> bool:
    """Return True iff ``tensor`` can enter ``torch.ops.triton_ccu.*`` C++ dispatch or FX tracing."""
    if _is_fx_proxy(tensor):
        return True
    if not isinstance(tensor, torch.Tensor):
        return False
    if _check_dense_strided_layout(tensor, "")[0] is not None:
        return False
    return not _has_tensor_names(tensor)


def _prep_functional_input(tensor: torch.Tensor) -> torch.Tensor:
    if _check_dense_strided_layout(tensor, "")[0] is not None or _has_tensor_names(tensor):
        return tensor
    return tensor if tensor.is_contiguous() else tensor.contiguous()


def _validate_gemm_operand(
    tensor: torch.Tensor,
    label: str,
    *,
    require_contiguous: bool,
) -> tuple[str | None, type[Exception]]:
    layout_err, layout_cls = _check_dense_strided_layout(tensor, label)
    if layout_err is not None:
        return (layout_err, layout_cls)
    is_neg_fn = getattr(tensor, "is_neg", None)
    if callable(is_neg_fn) and is_neg_fn():
        return (f"{label} has an unresolved negative view bit; materialize with resolve_neg() or clone() first",
                RuntimeError)
    is_conj_fn = getattr(tensor, "is_conj", None)
    if callable(is_conj_fn) and is_conj_fn():
        return (f"{label} has an unresolved conjugate view bit; materialize with resolve_conj() or clone() first",
                RuntimeError)
    if _has_tensor_names(tensor):
        return (f"{label} does not support named tensors; drop names with rename(None) first", RuntimeError)
    if require_contiguous and not tensor.is_contiguous():
        return (f"{label} must be contiguous", ValueError)
    return (None, ValueError)


def _validate_custom_op_world_size(
    world_size: int,
    ctx: CcuContext | None = None,
    *,
    extra_err: str | None = None,
    sync_tensor: torch.Tensor | None = None,
    defer_collective: bool = False,
) -> int:
    try:
        w = int(world_size)
        local_err: str | None = None
    except Exception as exc:
        w = -1
        local_err = str(exc)
    if local_err is None:
        if w < 2:
            local_err = f"world_size must be >= 2, got {w}"
        elif ctx is not None and w != ctx.world_size:
            local_err = (f"torch.ops.triton_ccu world_size argument ({w}) does not match active "
                         f"ProcessGroup world_size ({ctx.world_size})")
        elif extra_err is not None:
            local_err = extra_err
    if defer_collective:
        if local_err is None:
            return w
        if ctx is not None:
            exchange_fn = getattr(ctx, "exchange_tensor_handles", None)
            if callable(exchange_fn):
                ex_params = inspect.signature(exchange_fn).parameters
                if "local_err" in ex_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ex_params.values()):
                    exchange_fn(sync_tensor, cache=False, local_err=local_err)
                elif sync_tensor is not None:
                    exchange_fn(sync_tensor, allow_cache=False)
        raise ValueError(local_err)
    if ctx is not None:
        validate_fn = getattr(ctx, "validate_collective_args", None)
        if callable(validate_fn):
            validate_fn(local_err)
            return w
        g_dist = globals().get("dist")
        if g_dist is not None and getattr(g_dist, "is_initialized", lambda: False)():
            errs: list[str | None] = [None] * ctx.world_size
            g_dist.all_gather_object(errs, local_err, group=getattr(ctx, "parent_group", None))
            if local_err is not None:
                raise ValueError(local_err)
            for peer_r, peer_err in enumerate(errs):
                if peer_err is not None:
                    raise ValueError(f"Peer rank {peer_r} failed collective validation: {peer_err}")
            return w
        exchange_fn = getattr(ctx, "exchange_tensor_handles", None)
        if local_err is not None and sync_tensor is not None and callable(exchange_fn):
            exchange_fn(sync_tensor, allow_cache=False)
    if local_err is not None:
        raise ValueError(local_err)
    return w


def _all_gather_impl(
    input: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    *,
    _prevalidated: bool = False,
) -> torch.Tensor:
    local_err: str | None = None
    err_cls: type[Exception] = ValueError
    in_err, in_cls = _check_dense_strided_layout(input, "ccu_all_gather_into_tensor input")
    if in_err is not None:
        local_err, err_cls = in_err, in_cls
    elif _has_tensor_names(input):
        local_err = ("ccu_all_gather_into_tensor input does not support named tensors; "
                     "drop names with rename(None) first")
        err_cls = RuntimeError
    elif input.ndim < 1:
        local_err, err_cls = "all_gather expects a >=1D tensor", ValueError
    if local_err is not None and not dist.is_initialized():
        raise err_cls(local_err)
    ctx = CcuContext.get(group)
    if not _prevalidated and local_err is None:
        _validate_custom_op_world_size(ctx.world_size, ctx, sync_tensor=input, defer_collective=True)
    x: torch.Tensor = input
    out: torch.Tensor | None = None
    if local_err is None:
        try:
            x = input if input.is_contiguous() else input.contiguous()
            out = torch.empty((ctx.world_size * x.shape[0], *x.shape[1:]), dtype=x.dtype, device=x.device)
        except Exception as exc:
            local_err = str(exc) or type(exc).__name__
            err_cls = _err_cls_from_exc(exc)
    ccu_all_gather_into_tensor(
        out,  # type: ignore[arg-type]
        x,
        group=group,
        async_op=False,
        _injected_err=local_err,
        _injected_err_cls=err_cls,
    )
    assert out is not None
    return out


def _reduce_scatter_impl(
    input: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    *,
    _prevalidated: bool = False,
) -> torch.Tensor:
    local_err: str | None = None
    err_cls: type[Exception] = ValueError
    in_err, in_cls = _check_dense_strided_layout(input, "ccu_reduce_scatter_tensor input")
    if in_err is not None:
        local_err, err_cls = in_err, in_cls
    elif _has_tensor_names(input):
        local_err = ("ccu_reduce_scatter_tensor input does not support named tensors; "
                     "drop names with rename(None) first")
        err_cls = RuntimeError
    elif input.ndim < 1:
        local_err, err_cls = "reduce_scatter expects a >=1D tensor", ValueError
    if local_err is not None and not dist.is_initialized():
        raise err_cls(local_err)
    ctx = CcuContext.get(group)
    if local_err is None and input.shape[0] % ctx.world_size != 0:
        local_err = f"input.shape[0] ({input.shape[0]}) must be divisible by world_size ({ctx.world_size})"
    if not _prevalidated and local_err is None:
        _validate_custom_op_world_size(ctx.world_size, ctx, sync_tensor=input, defer_collective=True)
    x: torch.Tensor = input
    out: torch.Tensor | None = None
    if local_err is None:
        try:
            x = input if input.is_contiguous() else input.contiguous()
            out = torch.empty((x.shape[0] // ctx.world_size, *x.shape[1:]), dtype=x.dtype, device=x.device)
        except Exception as exc:
            local_err = str(exc) or type(exc).__name__
            err_cls = _err_cls_from_exc(exc)
    ccu_reduce_scatter_tensor(
        out,  # type: ignore[arg-type]
        x,
        group=group,
        async_op=False,
        _injected_err=local_err,
        _injected_err_cls=err_cls,
    )
    assert out is not None
    return out


def _all_reduce_impl(input: torch.Tensor, group: dist.ProcessGroup | None = None) -> torch.Tensor:
    local_err: str | None = None
    err_cls: type[Exception] = ValueError
    in_err, in_cls = _check_dense_strided_layout(input, "ccu_all_reduce input")
    if in_err is not None:
        local_err, err_cls = in_err, in_cls
    elif _has_tensor_names(input):
        local_err = "ccu_all_reduce input does not support named tensors; drop names with rename(None) first"
        err_cls = RuntimeError
    x: torch.Tensor = input
    out: torch.Tensor | None = None
    if local_err is None:
        try:
            x = input if input.is_contiguous() else input.contiguous()
            out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        except Exception as exc:
            local_err = str(exc) or type(exc).__name__
            err_cls = _err_cls_from_exc(exc)
    ccu_all_reduce(
        out,  # type: ignore[arg-type]
        x,
        group=group,
        async_op=False,
        _injected_err=local_err,
        _injected_err_cls=err_cls,
    )
    assert out is not None
    return out


def _all_to_all_impl(
    input: torch.Tensor,
    output_split_sizes: list[int] | None = None,
    input_split_sizes: list[int] | None = None,
    group: dist.ProcessGroup | None = None,
    *,
    _prevalidated: bool = False,
    _injected_err: str | None = None,
    _injected_err_cls: type[Exception] = ValueError,
) -> torch.Tensor:
    local_err: str | None = _injected_err
    err_cls: type[Exception] = _injected_err_cls if _injected_err is not None else ValueError
    if local_err is None:
        in_err, in_cls = _check_dense_strided_layout(input, "ccu_all_to_all_single input")
        if in_err is not None:
            local_err, err_cls = in_err, in_cls
        elif _has_tensor_names(input):
            local_err = "ccu_all_to_all_single input does not support named tensors; drop names with rename(None) first"
            err_cls = RuntimeError
        elif input.ndim < 1:
            local_err = "all_to_all expects a >=1D tensor"
    if not _prevalidated and local_err is None:
        ctx = CcuContext.get(group)
        if output_split_sizes is None and input_split_sizes is None and input.shape[0] % ctx.world_size != 0:
            local_err = f"input.shape[0] ({input.shape[0]}) must be divisible by world_size ({ctx.world_size})"
    x: torch.Tensor = input
    out: torch.Tensor | None = None
    if local_err is None:
        try:
            x = input if input.is_contiguous() else input.contiguous()
            first_dim = int(x.shape[0]) if x.ndim >= 1 else 0
            out_rows = (first_dim if output_split_sizes is None else max(
                0, sum(_strict_int(s, "output_split_sizes entry") for s in output_split_sizes)))
            out = torch.empty((out_rows, *x.shape[1:]), dtype=x.dtype, device=x.device)
        except Exception as exc:
            local_err = str(exc) or type(exc).__name__
            err_cls = _err_cls_from_exc(exc)
    ccu_all_to_all_single(
        out,  # type: ignore[arg-type]
        x,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=group,
        async_op=False,
        _injected_err=local_err,
        _injected_err_cls=err_cls,
    )
    assert out is not None
    return out


def _snapshot_candidate_versions(*candidates: object) -> list[tuple[torch.Tensor, int]]:
    """Capture ``(tensor, pre_write_version)`` before partial writes begin."""
    snaps: list[tuple[torch.Tensor, int]] = []
    seen: set[int] = set()
    for cand in candidates:
        if isinstance(cand, torch.Tensor) and id(cand) not in seen:
            seen.add(id(cand))
            ver = _safe_tensor_version(cand)
            if ver is not None:
                snaps.append((cand, ver))
    return snaps


def _filter_overlapping_snapshots(
    dst: torch.Tensor,
    snaps: list[tuple[torch.Tensor, int]],
    write_ranges: list[tuple[int, int]],
) -> list[tuple[torch.Tensor, int]]:
    """Select only ``(tensor, pre_write_version)`` entries whose storage overlaps ``write_ranges``."""
    if not snaps or not write_ranges:
        return []
    matched = _record_overlapping_versions(dst, *(t for t, _ in snaps), write_ranges=write_ranges)
    matched_ids = {id(t) for t, _ in matched}
    return [(t, pre_v) for t, pre_v in snaps if id(t) in matched_ids]


def _filter_col_prefix_snapshots(
    dst: torch.Tensor,
    snaps: list[tuple[torch.Tensor, int]],
    completed_cols: int,
) -> list[tuple[torch.Tensor, int]]:
    """Select ``(tensor, pre_write_version)`` entries overlapping ``dst[:, :completed_cols]`` in ``O(1)`` time/space."""
    if not snaps or completed_cols <= 0 or not isinstance(dst, torch.Tensor) or dst.numel() <= 0:
        return []
    if dst.ndim != 2:
        b_any = _tensor_abs_bounds(dst)
        return _filter_overlapping_snapshots(dst, snaps, [b_any] if b_any is not None else [])
    m_rows, n_cols = int(dst.shape[0]), int(dst.shape[1])
    if m_rows <= 0 or n_cols <= 0:
        return []
    cols = min(int(completed_cols), n_cols)
    if cols >= n_cols or m_rows == 1:
        b_contig = _tensor_abs_bounds(dst if cols >= n_cols else dst[:, :cols])
        return _filter_overlapping_snapshots(dst, snaps, [b_contig] if b_contig is not None else [])
    eb = int(dst.element_size())
    st_fn = getattr(dst, "stride", None)
    if callable(st_fn):
        s0, s1 = (int(s) for s in st_fn())
        if s0 > 0 and s1 == 1:
            base = int(dst.data_ptr())
            row_stride_b = s0 * eb
            panel_b = cols * eb
            span_hi_rel = (m_rows - 1) * row_stride_b + panel_b
            dev_dst = getattr(dst, "device", None)
            out_snaps: list[tuple[torch.Tensor, int]] = []
            for cand, pre_v in snaps:
                if cand is dst:
                    continue
                dev_c = getattr(cand, "device", None)
                if dev_dst is not None and dev_c is not None and dev_dst != dev_c:
                    continue
                ob = _tensor_storage_bounds(cand)
                if ob is None:
                    continue
                a = max(0, ob[0] - base)
                b = min(span_hi_rel, ob[1] - base)
                if a < b and ((a % row_stride_b) < panel_b or ((a // row_stride_b) + 1) * row_stride_b < b):
                    out_snaps.append((cand, pre_v))
            return out_snaps
    b_fallback = _tensor_abs_bounds(dst[:, :cols])
    return _filter_overlapping_snapshots(dst, snaps, [b_fallback] if b_fallback is not None else [])


def dual_stream_overlap(
    compute_fn: Callable[[], torch.Tensor],
    comm_fn: Callable[[], object],
) -> torch.Tensor:
    """Run ``comm_fn`` (an ``async_op=True`` CCU collective) concurrently with full-chip ``compute_fn``."""
    work = comm_fn()
    try:
        comp_out = compute_fn()
    except Exception:
        if work is not None and hasattr(work, "wait"):
            try:
                if not hasattr(torch, "npu"):
                    import torch_npu  # noqa: F401
                work.wait(torch.npu.current_stream())
            except Exception:
                pass
        raise
    if work is not None and hasattr(work, "wait"):
        if not hasattr(torch, "npu"):
            import torch_npu  # noqa: F401
        work.wait(torch.npu.current_stream())
    return comp_out


def _allgather_matmul_impl(
    x_local: torch.Tensor,
    weight: torch.Tensor,
    ag_buffer: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    group: dist.ProcessGroup | None = None,
    *,
    overlap_threshold: int = _DEFAULT_AG_MM_OVERLAP_WORK_THRESHOLD,
    _prevalidated: bool = False,
) -> torch.Tensor:
    ctx = CcuContext.get(group)
    w = ctx.world_size
    ag_mm_err: str | None = None
    ag_mm_cls: type[Exception] = ValueError
    x: torch.Tensor = x_local
    x_raw_err, x_raw_cls = _validate_gemm_operand(x_local, "allgather_matmul x_local", require_contiguous=False)
    w_op_err, w_op_cls = _validate_gemm_operand(weight, "allgather_matmul weight", require_contiguous=False)
    if x_raw_err is not None:
        ag_mm_err, ag_mm_cls = x_raw_err, x_raw_cls
    elif w_op_err is not None:
        ag_mm_err, ag_mm_cls = w_op_err, w_op_cls
    else:
        try:
            x = x_local if x_local.is_contiguous() else x_local.contiguous()
        except Exception as exc:
            ag_mm_err = str(exc) or type(exc).__name__
            ag_mm_cls = _err_cls_from_exc(exc)
    if ag_mm_err is None:
        x_op_err, x_op_cls = _validate_gemm_operand(x, "allgather_matmul x_local", require_contiguous=True)
        if x_op_err is not None:
            ag_mm_err, ag_mm_cls = x_op_err, x_op_cls
        elif x.ndim != 2 or weight.ndim != 2:
            ag_mm_err = f"allgather_matmul expects 2D tensors, got {tuple(x.shape)} and {tuple(weight.shape)}"
        elif int(x.shape[1]) != int(weight.shape[0]):
            ag_mm_err = f"Incompatible GEMM inner dimensions: {tuple(x.shape)} vs {tuple(weight.shape)}"
        elif x.dtype != weight.dtype:
            ag_mm_err = f"Input and weight dtypes must match: {x.dtype} vs {weight.dtype}"
            ag_mm_cls = TypeError
        elif ag_buffer is not None:
            ag_b_err, ag_b_cls = _validate_writable_dst_tensor(ag_buffer, "allgather_matmul ag_buffer")
            if ag_b_err is not None:
                ag_mm_err, ag_mm_cls = ag_b_err, ag_b_cls
            elif tuple(ag_buffer.shape) != (w * int(x.shape[0]), int(x.shape[1])) or ag_buffer.dtype != x.dtype:
                ag_mm_err = f"ag_buffer must have shape {(w * int(x.shape[0]), int(x.shape[1]))} and dtype {x.dtype}"
            elif _tensors_byte_overlap(ag_buffer, weight):
                ag_mm_err, ag_mm_cls = "allgather_matmul ag_buffer must not overlap weight", RuntimeError
            elif _tensors_byte_overlap(ag_buffer, x_local) or _tensors_byte_overlap(ag_buffer, x):
                shard_b_ag = int(x.numel() * x.element_size())
                if (not x_local.is_contiguous()
                        or int(x_local.data_ptr()) != int(ag_buffer.data_ptr()) + ctx.rank * shard_b_ag):
                    ag_mm_err, ag_mm_cls = "allgather_matmul ag_buffer partially overlaps x_local", RuntimeError
    if ag_mm_err is None and out is not None:
        out_b_err, out_b_cls = _validate_writable_dst_tensor(out, "allgather_matmul out")
        if out_b_err is not None:
            ag_mm_err, ag_mm_cls = out_b_err, out_b_cls
        elif tuple(out.shape) != (w * int(x.shape[0]), int(weight.shape[1])) or out.dtype != x.dtype:
            ag_mm_err = f"out must have shape {(w * int(x.shape[0]), int(weight.shape[1]))} and dtype {x.dtype}"
        elif (_tensors_byte_overlap(out, x_local) or _tensors_byte_overlap(out, x)
              or _tensors_byte_overlap(out, weight)
              or (ag_buffer is not None and _tensors_byte_overlap(out, ag_buffer))):
            ag_mm_err, ag_mm_cls = "allgather_matmul out must not overlap inputs or ag_buffer", RuntimeError
    if ag_mm_err is None and torch.is_grad_enabled() and (x_local.requires_grad or x.requires_grad
                                                          or weight.requires_grad or
                                                          (ag_buffer is not None and ag_buffer.requires_grad) or
                                                          (out is not None and out.requires_grad)):
        ag_mm_err = ("allgather_matmul direct out= execution does not support autograd when grad is enabled "
                     "and an input or output buffer requires_grad")
        ag_mm_cls = RuntimeError
    owns_ws = ag_buffer is None
    user_supplied_out = out is not None
    caller_stream: object = None
    thresh_i = _DEFAULT_AG_MM_OVERLAP_WORK_THRESHOLD
    if ag_mm_err is None:
        try:
            if isinstance(overlap_threshold, bool):
                raise TypeError("overlap_threshold must be an integer, not bool")
            thresh_i = int(overlap_threshold)
            if not hasattr(torch, "npu"):
                import torch_npu  # noqa: F401
            caller_stream = torch.npu.current_stream()
            m_local_p, k_p = int(x.shape[0]), int(x.shape[1])
            n_p = int(weight.shape[1])
            if ag_buffer is None:
                ag_buffer = ctx.get_workspace("ag_mm_buf", (w * m_local_p, k_p), x.dtype)
            if out is None:
                out = torch.empty((w * m_local_p, n_p), dtype=x.dtype, device=x.device)
            tok_fn_ag = getattr(ctx, "tensor_ptr_and_token", None)
            if callable(tok_fn_ag):
                tok_fn_ag(x)
                tok_fn_ag(weight)
                tok_fn_ag(ag_buffer)
                tok_fn_ag(out)
        except Exception as exc:
            ag_mm_err = str(exc) or type(exc).__name__
            ag_mm_cls = _err_cls_from_exc(exc)
    if ag_mm_err is not None:
        ex_fn_ag = getattr(ctx, "exchange_tensor_handles", None)
        if callable(ex_fn_ag):
            ex_p_ag = inspect.signature(ex_fn_ag).parameters
            if "local_err" in ex_p_ag or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ex_p_ag.values()):
                ex_fn_ag(None, cache=False, local_err=ag_mm_err, err_cls=ag_mm_cls)
        raise ag_mm_cls(ag_mm_err)
    if not _prevalidated:
        _validate_custom_op_world_size(w, ctx, sync_tensor=x, defer_collective=True)
    assert ag_buffer is not None and out is not None
    rank = ctx.rank
    m_local, k = x.shape
    _, n = weight.shape

    ag_mm_meta = ("allgather_matmul", int(m_local), int(k))
    ag_ver_extras: tuple[object, ...] = (() if owns_ws else (x_local, weight, *(() if not user_supplied_out else
                                                                                (out, ))))
    out_cand_snaps = _snapshot_candidate_versions(x_local, x, weight, ag_buffer) if user_supplied_out else []
    out_ver_before = _safe_tensor_version(out) if user_supplied_out else None
    if 2 * m_local * k * n < thresh_i:
        ag_sync_state = _CollectiveStageState()
        did_sync_gemm = False
        ag_sync_ok = False
        try:
            _invoke_ag_with_state(
                ag_sync_state,
                ag_buffer,
                x,
                group=group,
                async_op=False,
                include_self=True,
                cache_handles=True,
                _extra_meta=ag_mm_meta,
                _extra_version_inputs=ag_ver_extras,
            )
            torch.matmul(ag_buffer, weight, out=out)
            did_sync_gemm = True
            if user_supplied_out and out.numel() > 0:
                b_full = _tensor_abs_bounds(out)
                ov_full = _filter_overlapping_snapshots(out, out_cand_snaps, [b_full] if b_full is not None else [])
                out_bumped = out_ver_before is not None and _safe_tensor_version(out) != out_ver_before
                _finish_mutation_versions(out, ov_full, dst_already_bumped=out_bumped)
            ag_sync_ok = True
        finally:
            if owns_ws:
                ag_sync_pairs: list[tuple[torch.Tensor, object]] = []
                if ag_sync_state.dispatched and not ag_sync_state.joined:
                    ag_sync_pairs.append((ag_buffer, ctx.ccu_stream))
                elif ag_sync_state.exchanged or ag_sync_state.dispatched or did_sync_gemm:
                    ag_sync_pairs.append((ag_buffer, caller_stream))
                _cleanup_workspaces(ctx, ag_sync_pairs, has_primary_exc=not ag_sync_ok)
        return out

    ag_async_state = _CollectiveStageState()
    work: CcuWork | None = None
    out_written_ranges: list[tuple[int, int]] = []
    work_wait_attempted = False
    ag_async_ok = False
    try:
        work = _invoke_ag_with_state(
            ag_async_state,
            ag_buffer,
            x,
            group=group,
            async_op=True,
            include_self=False,
            cache_handles=True,
            _extra_meta=ag_mm_meta,
            _extra_version_inputs=ag_ver_extras,
        )
        local_out_slice = out[rank * m_local:(rank + 1) * m_local]
        torch.matmul(x, weight, out=local_out_slice)
        if user_supplied_out:
            b_loc = _tensor_abs_bounds(local_out_slice)
            if b_loc is not None and b_loc[1] > b_loc[0]:
                out_written_ranges.append(b_loc)
        assert work is not None
        work_wait_attempted = True
        work.wait()
        ag_async_state.joined = True

        if rank > 0:
            top_out_slice = out[:rank * m_local]
            torch.matmul(ag_buffer[:rank * m_local], weight, out=top_out_slice)
            if user_supplied_out:
                b_top = _tensor_abs_bounds(top_out_slice)
                if b_top is not None and b_top[1] > b_top[0]:
                    out_written_ranges.append(b_top)
        if rank + 1 < w:
            bot_out_slice = out[(rank + 1) * m_local:]
            torch.matmul(ag_buffer[(rank + 1) * m_local:], weight, out=bot_out_slice)
            if user_supplied_out:
                b_bot = _tensor_abs_bounds(bot_out_slice)
                if b_bot is not None and b_bot[1] > b_bot[0]:
                    out_written_ranges.append(b_bot)
        ag_async_ok = True
    finally:
        if work is not None and not ag_async_state.joined and not work_wait_attempted:
            try:
                work.wait()
                ag_async_state.joined = True
            except Exception:
                pass
        if out_written_ranges and user_supplied_out and out.numel() > 0:
            ov_ag_actual = _filter_overlapping_snapshots(out, out_cand_snaps, out_written_ranges)
            out_bumped = out_ver_before is not None and _safe_tensor_version(out) != out_ver_before
            _finish_mutation_versions(out, ov_ag_actual, dst_already_bumped=out_bumped)
        if owns_ws:
            ag_async_pairs: list[tuple[torch.Tensor, object]] = []
            if ag_async_state.dispatched and not ag_async_state.joined:
                ag_async_pairs.append((ag_buffer, ctx.ccu_stream))
            elif ag_async_state.exchanged or ag_async_state.dispatched:
                ag_async_pairs.append((ag_buffer, caller_stream))
            _cleanup_workspaces(ctx, ag_async_pairs, has_primary_exc=not ag_async_ok)
    return out


def _matmul_reduce_scatter_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    gemm_buffer: torch.Tensor | None = None,
    rs_output: torch.Tensor | None = None,
    num_chunks: int | None = None,
    group: dist.ProcessGroup | None = None,
    *,
    _prevalidated: bool = False,
    _injected_err: str | None = None,
) -> torch.Tensor:
    ctx = CcuContext.get(group)
    w = ctx.world_size
    rank = ctx.rank
    local_err = _injected_err
    err_cls_mm: type[Exception] = ValueError
    x_c: torch.Tensor = x
    if local_err is None:
        x_raw_mm_err, x_raw_mm_cls = _validate_gemm_operand(x, "matmul_reduce_scatter x", require_contiguous=False)
        w_mm_err, w_mm_cls = _validate_gemm_operand(weight, "matmul_reduce_scatter weight", require_contiguous=False)
        if x_raw_mm_err is not None:
            local_err, err_cls_mm = x_raw_mm_err, x_raw_mm_cls
        elif w_mm_err is not None:
            local_err, err_cls_mm = w_mm_err, w_mm_cls
        else:
            try:
                x_c = x if x.is_contiguous() else x.contiguous()
            except Exception as exc:
                local_err = str(exc) or type(exc).__name__
                err_cls_mm = _err_cls_from_exc(exc)
    if local_err is None:
        m_total = int(x_c.shape[0]) if x_c.ndim >= 1 else 0
        k = int(x_c.shape[1]) if x_c.ndim >= 2 else 0
        n = int(weight.shape[1]) if weight.ndim >= 2 else 0
        mm_dtype_str = str(x_c.dtype)
    else:
        m_total, k, n = 0, 0, 0
        mm_dtype_str = ""
    if local_err is None:
        x_mm_err, x_mm_cls = _validate_gemm_operand(x_c, "matmul_reduce_scatter x", require_contiguous=True)
        if x_mm_err is not None:
            local_err, err_cls_mm = x_mm_err, x_mm_cls
        elif x_c.ndim != 2 or weight.ndim != 2:
            local_err = f"matmul_reduce_scatter expects 2D tensors, got {tuple(x_c.shape)} and {tuple(weight.shape)}"
        elif int(x_c.shape[1]) != int(weight.shape[0]):
            local_err = f"Incompatible GEMM inner dimensions: {tuple(x_c.shape)} vs {tuple(weight.shape)}"
        elif x_c.dtype != weight.dtype:
            local_err = f"Input and weight dtypes must match: {x_c.dtype} vs {weight.dtype}"
            err_cls_mm = TypeError
        elif m_total % w != 0:
            local_err = f"x.shape[0] ({m_total}) must be divisible by world_size ({w})"
        if local_err is None and gemm_buffer is not None:
            gb_err, gb_cls = _validate_writable_dst_tensor(gemm_buffer, "matmul_reduce_scatter gemm_buffer")
            if gb_err is not None:
                local_err, err_cls_mm = gb_err, gb_cls
            elif tuple(gemm_buffer.shape) != (m_total, n) or gemm_buffer.dtype != x_c.dtype:
                local_err = f"gemm_buffer must have shape {(m_total, n)} and dtype {x_c.dtype}"
            elif (_tensors_byte_overlap(gemm_buffer, x) or _tensors_byte_overlap(gemm_buffer, x_c)
                  or _tensors_byte_overlap(gemm_buffer, weight)):
                local_err, err_cls_mm = "matmul_reduce_scatter gemm_buffer must not overlap GEMM inputs", RuntimeError
        if local_err is None and rs_output is not None:
            rs_err, rs_cls = _validate_writable_dst_tensor(rs_output, "matmul_reduce_scatter rs_output")
            if rs_err is not None:
                local_err, err_cls_mm = rs_err, rs_cls
            elif tuple(rs_output.shape) != (m_total // w, n) or rs_output.dtype != x_c.dtype:
                local_err = f"rs_output must have shape {(m_total // w, n)} and dtype {x_c.dtype}"
            elif (_tensors_byte_overlap(rs_output, x) or _tensors_byte_overlap(rs_output, x_c)
                  or _tensors_byte_overlap(rs_output, weight)):
                local_err, err_cls_mm = "matmul_reduce_scatter rs_output must not overlap GEMM inputs", RuntimeError
            elif gemm_buffer is not None and _tensors_byte_overlap(rs_output, gemm_buffer):
                rs_shard_b = (m_total // w) * n * x_c.element_size()
                if int(rs_output.data_ptr()) != int(gemm_buffer.data_ptr()) + rank * rs_shard_b:
                    local_err = "matmul_reduce_scatter rs_output partially overlaps gemm_buffer"
                    err_cls_mm = RuntimeError
        if local_err is None and torch.is_grad_enabled() and (x.requires_grad or x_c.requires_grad
                                                              or weight.requires_grad or
                                                              (gemm_buffer is not None and gemm_buffer.requires_grad) or
                                                              (rs_output is not None and rs_output.requires_grad)):
            local_err = ("matmul_reduce_scatter direct out= execution does not support autograd when grad is enabled "
                         "and an input or output buffer requires_grad")
            err_cls_mm = RuntimeError

    parsed_chunks, chunks_err, chunks_cls = _parse_optional_num_chunks(num_chunks)
    if local_err is None and chunks_err is not None:
        local_err, err_cls_mm = chunks_err, chunks_cls
    if parsed_chunks is None or parsed_chunks <= 0:
        elem_b_mm = int(x_c.element_size()) if local_err is None else 0
        total_flops = 2 * m_total * k * n
        total_out_bytes = m_total * n * elem_b_mm
        if total_flops >= 1_000_000_000_000 and total_out_bytes >= 64 * 1024 * 1024 and n >= 1024:
            chunks = 4
        elif total_flops >= 300_000_000_000 and total_out_bytes >= 16 * 1024 * 1024 and n >= 512:
            chunks = 2
        else:
            chunks = 1
    else:
        chunks = max(1, parsed_chunks)

    if chunks > 1 and n > 0:
        panel_n = ((n // chunks + 127) // 128) * 128
        if panel_n <= 0 or panel_n >= n:
            chunks = 1

    tok_fn_mm = getattr(ctx, "tensor_ptr_and_token", None)
    wr_fn_mm = getattr(ctx, "write_reduce_kernel_for_dtype", None)
    caller_stream: object = None
    if local_err is None:
        try:
            if not hasattr(torch, "npu"):
                import torch_npu  # noqa: F401
            caller_stream = torch.npu.current_stream()
            if callable(wr_fn_mm):
                wr_fn_mm(x_c.dtype)
            if callable(tok_fn_mm):
                tok_fn_mm(x_c)
                tok_fn_mm(weight)
                if gemm_buffer is not None:
                    tok_fn_mm(gemm_buffer)
                if rs_output is not None:
                    tok_fn_mm(rs_output)
        except Exception as exc:
            local_err = str(exc) or type(exc).__name__
            err_cls_mm = _err_cls_from_exc(exc)

    # Collectively agree on output dimensions, dtype, and panel chunk count so uneven
    # `num_chunks` arguments (e.g. `1` vs `2`) or local `K` shapes never split panel collectives.
    g_dist = globals().get("dist")
    if g_dist is not None and getattr(g_dist, "is_initialized", lambda: False)() and callable(
            getattr(g_dist, "all_gather_object", None)):
        plans: list[object] = [None] * w
        err_entry = (err_cls_mm.__name__, local_err) if local_err is not None else None
        my_plan = ("__ccu_mm_rs__", m_total, n, mm_dtype_str, chunks, err_entry)
        g_dist.all_gather_object(
            plans,
            my_plan,
            group=ctx.parent_group,
        )
        if local_err is not None:
            raise err_cls_mm(local_err)
        for peer_r, p_item in enumerate(plans):
            if isinstance(p_item, tuple) and len(p_item) == 3 and p_item[0] == "__ccu_err__":
                _, cls_name, msg = p_item
                peer_cls = _err_cls_from_name(cls_name)
                raise peer_cls(f"Peer rank {peer_r} failed collective validation: {msg}")
        has_real_gather = any(p is not None for p in plans)
        if has_real_gather:
            for peer_r, p_item in enumerate(plans):
                if not (isinstance(p_item, tuple) and len(p_item) == 6 and p_item[0] == "__ccu_mm_rs__"):
                    raise ValueError(
                        f"Collective operation mismatch across ranks: rank {rank} called matmul_reduce_scatter, "
                        f"but peer rank {peer_r} sent incompatible plan {p_item!r}")
                if p_item[5] is not None:
                    p_err_val = p_item[5]
                    if isinstance(p_err_val, tuple) and len(p_err_val) == 2:
                        p_cls = _err_cls_from_name(p_err_val[0])
                        raise p_cls(f"Peer rank {peer_r} failed matmul_reduce_scatter validation: {p_err_val[1]}")
                    raise ValueError(f"Peer rank {peer_r} failed matmul_reduce_scatter validation: {p_err_val}")
            for peer_r, p_item in enumerate(plans):
                assert isinstance(p_item, tuple)
                if (p_item[1], p_item[2], p_item[3]) != (m_total, n, mm_dtype_str):
                    raise ValueError(
                        f"matmul_reduce_scatter output shape/dtype mismatch across ranks: rank {rank} has "
                        f"{(m_total, n, mm_dtype_str)}, peer rank {peer_r} has {(p_item[1], p_item[2], p_item[3])}")
            chunks = min(int(p_item[4]) for p_item in plans)  # type: ignore[index]
    elif local_err is not None:
        raise err_cls_mm(local_err)

    m_shard = m_total // w
    panel_n = n
    if chunks > 1:
        panel_n = ((n // chunks + 127) // 128) * 128
        if panel_n <= 0 or panel_n >= n:
            chunks = 1

    user_gemm_buffer = gemm_buffer
    user_rs_output = rs_output
    if chunks == 1:
        owns_ws = gemm_buffer is None
        local_inbox: torch.Tensor | None = None
        did_gemm_1 = False
        rs1_state = _CollectiveStageState()
        ov_rs1: list[tuple[torch.Tensor, int]] = []
        rs1_ver_before: int | None = None
        mm1_ok = False
        try:
            try:
                if gemm_buffer is None:
                    gemm_buffer = ctx.get_workspace("mm_rs_full", (m_total, n), x_c.dtype)
                if rs_output is None:
                    local_inbox = _cached_row_slice(gemm_buffer, rank * m_shard, (rank + 1) * m_shard)
                if callable(tok_fn_mm):
                    tok_fn_mm(gemm_buffer)
                    if local_inbox is not None:
                        tok_fn_mm(local_inbox)
                ov_gb = (_record_overlapping_versions(gemm_buffer, x, x_c, weight,
                                                      *(() if rs_output is None else
                                                        (rs_output, ))) if user_gemm_buffer is not None else [])
                gb_ver_before = _safe_tensor_version(gemm_buffer) if user_gemm_buffer is not None else None
                torch.matmul(x_c, weight, out=gemm_buffer)
                did_gemm_1 = True
                if user_gemm_buffer is not None and gemm_buffer.numel() > 0:
                    gb_bumped = gb_ver_before is not None and _safe_tensor_version(gemm_buffer) != gb_ver_before
                    _finish_mutation_versions(gemm_buffer, ov_gb, dst_already_bumped=gb_bumped)
                if rs_output is not None:
                    ov_rs1 = _record_overlapping_versions(rs_output, x, x_c, weight, gemm_buffer)
                    rs1_ver_before = _safe_tensor_version(rs_output)
            except Exception as exc:
                try:
                    ccu_reduce_scatter_tensor(
                        None,  # type: ignore[arg-type]
                        x_c,
                        group=group,
                        async_op=False,
                        cache_handles=True,
                        _injected_err=(str(exc) or type(exc).__name__),
                        _injected_err_cls=_err_cls_from_exc(exc),
                    )
                except Exception:
                    pass
                raise
            assert gemm_buffer is not None
            if rs_output is not None:
                _invoke_rs_with_state(
                    rs1_state,
                    rs_output,
                    gemm_buffer,
                    group=group,
                    async_op=False,
                    cache_handles=True,
                    _extra_version_inputs=(x, x_c, weight, gemm_buffer),
                )
                if rs_output.numel() > 0:
                    rs1_bumped = rs1_ver_before is not None and _safe_tensor_version(rs_output) != rs1_ver_before
                    _finish_mutation_versions(rs_output, ov_rs1, dst_already_bumped=rs1_bumped)
                mm1_ok = True
                return rs_output
            assert local_inbox is not None
            _invoke_rs_with_state(
                rs1_state,
                local_inbox,
                gemm_buffer,
                group=group,
                async_op=False,
                cache_handles=True,
            )
            out_1 = local_inbox.clone()
            mm1_ok = True
            return out_1
        finally:
            if owns_ws and gemm_buffer is not None:
                mm1_pairs: list[tuple[torch.Tensor, object]] = []
                if rs1_state.dispatched and not rs1_state.joined:
                    mm1_pairs.append((gemm_buffer, ctx.ccu_stream))
                elif did_gemm_1 or rs1_state.dispatched:
                    mm1_pairs.append((gemm_buffer, caller_stream))
                _cleanup_workspaces(ctx, mm1_pairs, has_primary_exc=not mm1_ok)

    spans: list[tuple[int, int]] = []
    col = 0
    while col < n:
        nxt = min(n, col + panel_n)
        spans.append((col, nxt))
        col = nxt

    try:
        if rs_output is None:
            rs_output = torch.empty((m_shard, n), dtype=x_c.dtype, device=x_c.device)
        gemm_panels = [
            ctx.get_workspace(f"mm_rs_gp_{i}_{c1 - c0}", (m_total, c1 - c0), x_c.dtype)
            for i, (c0, c1) in enumerate(spans)
        ]
        inbox_views = [_cached_row_slice(gp, rank * m_shard, (rank + 1) * m_shard) for gp in gemm_panels]
        if callable(tok_fn_mm):
            tok_fn_mm(rs_output)
            for gp, iv in zip(gemm_panels, inbox_views):
                tok_fn_mm(gp)
                tok_fn_mm(iv)
        rs_cand_snaps = (_snapshot_candidate_versions(
            x,
            x_c,
            weight,
            *(() if user_gemm_buffer is None else (user_gemm_buffer, )),
        ) if user_rs_output is not None else [])
        rs_chunked_ver_before = _safe_tensor_version(rs_output) if user_rs_output is not None else None
    except Exception as exc:
        try:
            ccu_reduce_scatter_tensor(
                None,  # type: ignore[arg-type]
                x_c,
                group=group,
                async_op=False,
                cache_handles=True,
                _injected_err=(str(exc) or type(exc).__name__),
                _injected_err_cls=_err_cls_from_exc(exc),
            )
        except Exception:
            pass
        raise

    assert rs_output is not None
    prev_work: CcuWork | None = None
    prev_idx = -1
    prev_wait_attempted = False
    panel_used = [False] * len(gemm_panels)
    panel_states = [_CollectiveStageState() for _ in gemm_panels]
    completed_col_end = 0
    panels_ok = False
    try:
        for i, (c0, c1) in enumerate(spans):
            try:
                torch.matmul(x_c, weight[:, c0:c1], out=gemm_panels[i])
                panel_used[i] = True
                if prev_work is not None:
                    prev_wait_attempted = True
                    prev_work.wait()
                    panel_states[prev_idx].joined = True
                    prev_work = None
                    pc0, pc1 = spans[prev_idx]
                    rs_output[:, pc0:pc1].copy_(inbox_views[prev_idx])
                    completed_col_end = pc1
            except Exception as exc:
                if prev_work is not None and not prev_wait_attempted:
                    prev_wait_attempted = True
                    try:
                        prev_work.wait()
                        panel_states[prev_idx].joined = True
                        prev_work = None
                    except Exception:
                        pass
                try:
                    ccu_reduce_scatter_tensor(
                        None,  # type: ignore[arg-type]
                        x_c,
                        group=group,
                        async_op=False,
                        cache_handles=True,
                        _injected_err=(str(exc) or type(exc).__name__),
                        _injected_err_cls=_err_cls_from_exc(exc),
                    )
                except Exception:
                    pass
                raise
            try:
                prev_work = _invoke_rs_with_state(
                    panel_states[i],
                    inbox_views[i],
                    gemm_panels[i],
                    group=group,
                    async_op=True,
                    cache_handles=True,
                )
            except Exception as exc:
                if panel_states[i].exchanged and (i + 1) < len(spans):
                    try:
                        ccu_reduce_scatter_tensor(
                            None,  # type: ignore[arg-type]
                            x_c,
                            group=group,
                            async_op=False,
                            cache_handles=True,
                            _injected_err=(str(exc) or type(exc).__name__),
                            _injected_err_cls=_err_cls_from_exc(exc),
                        )
                    except Exception:
                        pass
                raise
            prev_idx = i
            prev_wait_attempted = False

        if prev_work is not None:
            prev_wait_attempted = True
            prev_work.wait()
            panel_states[prev_idx].joined = True
            prev_work = None
            pc0, pc1 = spans[prev_idx]
            rs_output[:, pc0:pc1].copy_(inbox_views[prev_idx])
            completed_col_end = pc1
        panels_ok = True
    finally:
        if prev_work is not None and not prev_wait_attempted:
            prev_wait_attempted = True
            try:
                prev_work.wait()
                panel_states[prev_idx].joined = True
                prev_work = None
            except Exception:
                pass
        if completed_col_end > 0 and user_rs_output is not None and rs_output.numel() > 0:
            ov_rs_actual = _filter_col_prefix_snapshots(rs_output, rs_cand_snaps, completed_col_end)
            rs_c_bumped = (rs_chunked_ver_before is not None
                           and _safe_tensor_version(rs_output) != rs_chunked_ver_before)
            _finish_mutation_versions(rs_output, ov_rs_actual, dst_already_bumped=rs_c_bumped)
        panel_ws_pairs: list[tuple[torch.Tensor, object]] = []
        for idx_gp, gp in enumerate(gemm_panels):
            if panel_states[idx_gp].dispatched and not panel_states[idx_gp].joined:
                panel_ws_pairs.append((gp, ctx.ccu_stream))
            elif panel_used[idx_gp] or panel_states[idx_gp].dispatched:
                panel_ws_pairs.append((gp, caller_stream))
        _cleanup_workspaces(ctx, panel_ws_pairs, has_primary_exc=not panels_ok)
    return rs_output


def moe_shared_expert_overlap(
    shared_expert_fn: Callable[[], torch.Tensor],
    routed_send: torch.Tensor,
    routed_recv: torch.Tensor,
    gm_descriptor: torch.Tensor | None = None,
    combine_reduce: bool = False,
    group: dist.ProcessGroup | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Overlap a full-chip Shared-Expert (or MLA) compute pass with ``0-AIV`` CCU MoE communication."""
    if combine_reduce:
        ctx = CcuContext.get(group)
        prep_err: str | None = None
        prep_cls: type[Exception] = ValueError
        peer_inputs = routed_send
        if (_check_dense_strided_layout(routed_recv, "")[0] is None
                and _check_dense_strided_layout(routed_send, "")[0] is None and not _has_tensor_names(routed_send)):
            expected_shape = (ctx.world_size, *routed_recv.shape)
            if tuple(routed_send.shape) != expected_shape and routed_send.numel(
            ) == ctx.world_size * routed_recv.numel():
                try:
                    reshaped = routed_send.reshape(expected_shape)
                    peer_inputs = reshaped if reshaped.is_contiguous() else reshaped.contiguous()
                except Exception as exc:
                    prep_err = str(exc) or type(exc).__name__
                    prep_cls = _err_cls_from_exc(exc)
        work = ccu_all_to_all_reduce(
            routed_recv,
            peer_inputs,
            group=group,
            async_op=True,
            _extra_version_inputs=() if peer_inputs is routed_send else (routed_send, ),
            _injected_err=prep_err,
            _injected_err_cls=prep_cls,
        )
    elif gm_descriptor is not None:
        work = ccu_all_to_all_v_gm(routed_recv, routed_send, gm_descriptor, group=group, async_op=True)
    else:
        work = ccu_all_to_all_single(routed_recv, routed_send, group=group, async_op=True)

    try:
        shared_out = shared_expert_fn()
    except Exception:
        if work is not None and hasattr(work, "wait"):
            try:
                work.wait()
            except Exception:
                pass
        raise
    assert work is not None
    work.wait()
    return shared_out, routed_recv


# Register PyTorch custom ops (`torch.ops.triton_ccu.*`) with FakeTensor shape inference
_HAS_TORCH_CUSTOM_OP = hasattr(getattr(torch, "library", None), "custom_op")

if _HAS_TORCH_CUSTOM_OP:

    @torch.library.custom_op("triton_ccu::all_gather", mutates_args=())
    def _torch_op_all_gather(x: torch.Tensor, world_size: int) -> torch.Tensor:
        ctx = CcuContext.get(None)
        dim_err = "all_gather expects a >=1D tensor" if x.ndim < 1 else None
        _validate_custom_op_world_size(world_size, ctx, extra_err=dim_err, sync_tensor=x, defer_collective=True)
        return _all_gather_impl(x, group=None, _prevalidated=True)

    @_torch_op_all_gather.register_fake
    def _(x: torch.Tensor, world_size: int) -> torch.Tensor:
        w = _validate_custom_op_world_size(world_size)
        if x.ndim < 1:
            raise ValueError("all_gather expects a >=1D tensor")
        return x.new_empty((w * x.shape[0], *x.shape[1:]))

    @torch.library.custom_op("triton_ccu::reduce_scatter", mutates_args=())
    def _torch_op_reduce_scatter(x: torch.Tensor, world_size: int) -> torch.Tensor:
        ctx = CcuContext.get(None)
        shape_err = ("reduce_scatter expects a >=1D tensor" if x.ndim < 1 else (
            f"input.shape[0] ({x.shape[0]}) must be divisible by world_size ({ctx.world_size})" if x.shape[0] %
            ctx.world_size != 0 else None))
        _validate_custom_op_world_size(world_size, ctx, extra_err=shape_err, sync_tensor=x, defer_collective=True)
        return _reduce_scatter_impl(x, group=None, _prevalidated=True)

    @_torch_op_reduce_scatter.register_fake
    def _(x: torch.Tensor, world_size: int) -> torch.Tensor:
        w = _validate_custom_op_world_size(world_size)
        if x.ndim < 1:
            raise ValueError("reduce_scatter expects a >=1D tensor")
        if x.shape[0] % w != 0:
            raise ValueError(f"input.shape[0] ({x.shape[0]}) must be divisible by world_size ({w})")
        return x.new_empty((x.shape[0] // w, *x.shape[1:]))

    @torch.library.custom_op("triton_ccu::all_reduce", mutates_args=())
    def _torch_op_all_reduce(x: torch.Tensor) -> torch.Tensor:
        return _all_reduce_impl(x, group=None)

    @_torch_op_all_reduce.register_fake
    def _(x: torch.Tensor) -> torch.Tensor:
        return x.new_empty(x.shape)

    @torch.library.custom_op("triton_ccu::all_to_all", mutates_args=())
    def _torch_op_all_to_all(x: torch.Tensor, world_size: int) -> torch.Tensor:
        ctx = CcuContext.get(None)
        ws_err: str | None = None
        try:
            w_arg = int(world_size)
        except Exception as exc:
            w_arg = -1
            ws_err = str(exc)
        if ws_err is None:
            if w_arg < 2:
                ws_err = f"world_size must be >= 2, got {w_arg}"
            elif w_arg != ctx.world_size:
                ws_err = (f"torch.ops.triton_ccu world_size argument ({w_arg}) does not match active "
                          f"ProcessGroup world_size ({ctx.world_size})")
            elif x.ndim < 1:
                ws_err = "all_to_all expects a >=1D tensor"
            elif x.shape[0] % ctx.world_size != 0:
                ws_err = f"input.shape[0] ({x.shape[0]}) must be divisible by world_size ({ctx.world_size})"
        return _all_to_all_impl(x, group=None, _prevalidated=True, _injected_err=ws_err)

    @_torch_op_all_to_all.register_fake
    def _(x: torch.Tensor, world_size: int) -> torch.Tensor:
        w = _validate_custom_op_world_size(world_size)
        if x.ndim < 1:
            raise ValueError("all_to_all expects a >=1D tensor")
        if x.shape[0] % w != 0:
            raise ValueError(f"input.shape[0] ({x.shape[0]}) must be divisible by world_size ({w})")
        return x.new_empty(x.shape)

    @torch.library.custom_op("triton_ccu::allgather_matmul", mutates_args=())
    def _torch_op_allgather_matmul(x_local: torch.Tensor, weight: torch.Tensor, world_size: int) -> torch.Tensor:
        ctx = CcuContext.get(None)
        _validate_custom_op_world_size(world_size, ctx, sync_tensor=x_local, defer_collective=True)
        return _allgather_matmul_impl(x_local, weight, group=None, _prevalidated=True)

    @_torch_op_allgather_matmul.register_fake
    def _(x_local: torch.Tensor, weight: torch.Tensor, world_size: int) -> torch.Tensor:
        w = _validate_custom_op_world_size(world_size)
        if x_local.ndim != 2 or weight.ndim != 2:
            raise ValueError(
                f"allgather_matmul expects 2D tensors, got {tuple(x_local.shape)} and {tuple(weight.shape)}")
        return x_local.new_empty((w * x_local.shape[0], weight.shape[1]))

    @torch.library.custom_op("triton_ccu::matmul_reduce_scatter", mutates_args=())
    def _torch_op_matmul_reduce_scatter(
        x: torch.Tensor,
        weight: torch.Tensor,
        world_size: int,
        num_chunks: int = 0,
    ) -> torch.Tensor:
        ctx = CcuContext.get(None)
        ws_err: str | None = None
        try:
            w_arg = int(world_size)
        except Exception as exc:
            w_arg = -1
            ws_err = str(exc)
        if ws_err is None:
            if w_arg < 2:
                ws_err = f"world_size must be >= 2, got {w_arg}"
            elif w_arg != ctx.world_size:
                ws_err = (f"torch.ops.triton_ccu world_size argument ({w_arg}) does not match active "
                          f"ProcessGroup world_size ({ctx.world_size})")
        return _matmul_reduce_scatter_impl(
            x,
            weight,
            num_chunks=(None if num_chunks <= 0 else num_chunks),
            group=None,
            _prevalidated=True,
            _injected_err=ws_err,
        )

    @_torch_op_matmul_reduce_scatter.register_fake
    def _(
        x: torch.Tensor,
        weight: torch.Tensor,
        world_size: int,
        num_chunks: int = 0,
    ) -> torch.Tensor:
        w = _validate_custom_op_world_size(world_size)
        if x.ndim != 2 or weight.ndim != 2:
            raise ValueError(
                f"matmul_reduce_scatter expects 2D tensors, got {tuple(x.shape)} and {tuple(weight.shape)}")
        if x.shape[0] % w != 0:
            raise ValueError(f"input.shape[0] ({x.shape[0]}) must be divisible by world_size ({w})")
        return x.new_empty((x.shape[0] // w, weight.shape[1]))


def all_gather(input: torch.Tensor, group: dist.ProcessGroup | None = None) -> torch.Tensor:
    """Functional ``0-AIV`` IO-Die CCU ``AllGather`` returning ``[world_size * M, ...]``."""
    if _HAS_TORCH_CUSTOM_OP and _is_default_world_group(group) and _can_use_custom_op_tensor(input):
        return torch.ops.triton_ccu.all_gather(input, dist.get_world_size())
    return _all_gather_impl(input, group=group)


def reduce_scatter(input: torch.Tensor, group: dist.ProcessGroup | None = None) -> torch.Tensor:
    """Functional ``0-AIV`` IO-Die CCU hardware ``WriteReduce`` ``ReduceScatter`` (``FP16``/``BF16``/``FP32``)."""
    if _HAS_TORCH_CUSTOM_OP and _is_default_world_group(group) and _can_use_custom_op_tensor(input):
        return torch.ops.triton_ccu.reduce_scatter(input, dist.get_world_size())
    return _reduce_scatter_impl(input, group=group)


def all_reduce(input: torch.Tensor, group: dist.ProcessGroup | None = None) -> torch.Tensor:
    """Functional ``0-AIV`` IO-Die CCU ``AllReduce`` (``FP16``/``BF16``/``FP32`` ``SUM``)."""
    if _HAS_TORCH_CUSTOM_OP and _is_default_world_group(group) and _can_use_custom_op_tensor(input):
        return torch.ops.triton_ccu.all_reduce(input)
    return _all_reduce_impl(input, group=group)


def all_to_all(
    input: torch.Tensor,
    output_split_sizes: list[int] | None = None,
    input_split_sizes: list[int] | None = None,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Functional ``0-AIV`` IO-Die CCU ``AllToAll`` supporting uniform and variable splits."""
    if (_HAS_TORCH_CUSTOM_OP and _is_default_world_group(group) and output_split_sizes is None
            and input_split_sizes is None and _can_use_custom_op_tensor(input)):
        return torch.ops.triton_ccu.all_to_all(input, dist.get_world_size())
    return _all_to_all_impl(
        input,
        output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes,
        group=group,
    )


def all_to_all_v_gm(
    input: torch.Tensor,
    output_rows: int,
    gm_descriptor: torch.Tensor,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Functional zero-D2H dynamic MoE ``AllToAll-V`` reading ``[3, world_size]`` byte descriptors from NPU GM."""
    inj_err: str | None = None
    inj_cls: type[Exception] = ValueError
    x: torch.Tensor = input
    out: torch.Tensor | None = None
    in_err, in_cls = _check_dense_strided_layout(input, "ccu_all_to_all_v_gm input")
    if in_err is not None:
        inj_err, inj_cls = in_err, in_cls
    elif _has_tensor_names(input):
        inj_err = "ccu_all_to_all_v_gm input does not support named tensors; drop names with rename(None) first"
        inj_cls = RuntimeError
    elif input.ndim < 1:
        inj_err = "all_to_all_v_gm expects a >=1D tensor"
    else:
        try:
            rows_i = int(output_rows)
            if rows_i < 0:
                inj_err = f"output_rows must be non-negative, got {rows_i}"
            else:
                x = input if input.is_contiguous() else input.contiguous()
                out = torch.empty((rows_i, *x.shape[1:]), dtype=x.dtype, device=x.device)
        except Exception as exc:
            inj_err = str(exc) or type(exc).__name__
            inj_cls = _err_cls_from_exc(exc)
    ccu_all_to_all_v_gm(
        out,  # type: ignore[arg-type]
        x,
        gm_descriptor,
        group=group,
        async_op=False,
        include_self=True,
        _injected_err=inj_err,
        _injected_err_cls=inj_cls,
    )
    assert out is not None
    return out


def all_to_all_reduce(
    peer_inputs: torch.Tensor,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Functional ``0-AIV`` MoE Combine via IO-Die hardware ``WriteReduce`` on ``[world_size, *out_shape]``."""
    inj_err: str | None = None
    inj_cls: type[Exception] = ValueError
    x: torch.Tensor = peer_inputs
    out: torch.Tensor | None = None
    in_err, in_cls = _check_dense_strided_layout(peer_inputs, "ccu_all_to_all_reduce peer_inputs")
    if in_err is not None:
        inj_err, inj_cls = in_err, in_cls
    elif _has_tensor_names(peer_inputs):
        inj_err = ("ccu_all_to_all_reduce peer_inputs does not support named tensors; "
                   "drop names with rename(None) first")
        inj_cls = RuntimeError
    elif peer_inputs.ndim < 1:
        inj_err = "peer_inputs must have shape [world_size, *output.shape]"
    else:
        try:
            x = peer_inputs if peer_inputs.is_contiguous() else peer_inputs.contiguous()
            out = torch.empty(x.shape[1:], dtype=x.dtype, device=x.device)
        except Exception as exc:
            inj_err = str(exc) or type(exc).__name__
            inj_cls = _err_cls_from_exc(exc)
    ccu_all_to_all_reduce(
        out,  # type: ignore[arg-type]
        x,
        group=group,
        async_op=False,
        _injected_err=inj_err,
        _injected_err_cls=inj_cls,
    )
    assert out is not None
    return out


def _parse_optional_num_chunks(num_chunks: object) -> tuple[int | None, str | None, type[Exception]]:
    if num_chunks is None:
        return (None, None, ValueError)
    try:
        c_i = _strict_int(num_chunks, "num_chunks")
    except Exception as exc:
        return (None, str(exc) or type(exc).__name__, _err_cls_from_exc(exc))
    if not (-(1 << 63) <= c_i <= (1 << 63) - 1):
        return (None, f"num_chunks ({c_i}) overflows signed 64-bit integer range", OverflowError)
    return (c_i, None, ValueError)


def allgather_matmul(
    x_local: torch.Tensor,
    weight: torch.Tensor,
    ag_buffer: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    group: dist.ProcessGroup | None = None,
    *,
    overlap_threshold: int = _DEFAULT_AG_MM_OVERLAP_WORK_THRESHOLD,
) -> torch.Tensor:
    """Overlap ``0-AIV`` CCU ``AllGather`` of remote shards with full-chip local-shard ``GEMM``."""
    use_default_thresh = (type(overlap_threshold) is int and overlap_threshold == _DEFAULT_AG_MM_OVERLAP_WORK_THRESHOLD)
    if (_HAS_TORCH_CUSTOM_OP and _is_default_world_group(group) and ag_buffer is None and out is None
            and use_default_thresh and _can_use_custom_op_tensor(x_local) and _can_use_custom_op_tensor(weight)):
        return torch.ops.triton_ccu.allgather_matmul(x_local, weight, dist.get_world_size())
    return _allgather_matmul_impl(
        x_local,
        weight,
        ag_buffer=ag_buffer,
        out=out,
        group=group,
        overlap_threshold=overlap_threshold,
    )


def matmul_reduce_scatter(
    x: torch.Tensor,
    weight: torch.Tensor,
    gemm_buffer: torch.Tensor | None = None,
    rs_output: torch.Tensor | None = None,
    num_chunks: int | None = None,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """N-chunked pipeline overlapping full-M ``GEMM`` with all-port ``0-AIV`` ``CCU WriteReduce``."""
    parsed_chunks, chunks_err, _ = _parse_optional_num_chunks(num_chunks)
    if (_HAS_TORCH_CUSTOM_OP and _is_default_world_group(group) and gemm_buffer is None and rs_output is None
            and chunks_err is None and _can_use_custom_op_tensor(x) and _can_use_custom_op_tensor(weight)):
        return torch.ops.triton_ccu.matmul_reduce_scatter(
            x,
            weight,
            dist.get_world_size(),
            0 if parsed_chunks is None else parsed_chunks,
        )
    return _matmul_reduce_scatter_impl(
        x,
        weight,
        gemm_buffer=gemm_buffer,
        rs_output=rs_output,
        num_chunks=num_chunks,
        group=group,
    )


def register_torch_ops() -> bool:
    """Ensure ``torch.ops.triton_ccu.*`` custom ops are registered; returns True if available."""
    return bool(_HAS_TORCH_CUSTOM_OP)


# Backward-compatible aliases matching triton_dist.layers.ascend.ccu_gemm_overlap
ccu_dual_stream_overlap = dual_stream_overlap
ccu_chunked_allgather_matmul = allgather_matmul
ccu_chunked_matmul_reduce_scatter = matmul_reduce_scatter
ccu_moe_shared_expert_overlap = moe_shared_expert_overlap
