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
"""Zero-AIV multi-port Ascend A5 IO-Die CCU collective communication primitives.

All primitives operate on standard ``torch.npu`` tensors over ``UBC_CTP`` channels
with zero ``aclshmem`` / ``UB_MEM`` dependency and zero compute-core carving.
"""

from __future__ import annotations

from contextlib import nullcontext
import inspect
import math
import operator
import torch
import torch.distributed as dist
import triton
import triton.language as tl

from .context import CcuContext, CcuWork

_ORIG_TENSOR_RECORD_STREAM = torch.Tensor.record_stream


class _CollectiveStageState:
    """Tracks collective agreement, CCU stream dispatch, and caller-stream join milestones."""

    __slots__ = ("exchanged", "dispatched", "joined")

    def __init__(self) -> None:
        self.exchanged = False
        self.dispatched = False
        self.joined = False


def _record_dma_tensors_on_ccu_stream(
    ctx: object,
    *tensors: object,
    retain_storage: bool = True,
) -> None:
    """Protect raw DMA operands on ``ctx.ccu_stream`` across both allocator-owned and external/DLPack storages."""
    ccu_s = getattr(ctx, "ccu_stream", None)
    if ccu_s is None:
        return
    is_patched = torch.Tensor.record_stream is not _ORIG_TENSOR_RECORD_STREAM
    staged_list: list[object] | None = None
    staged_ids: set[int] | None = None
    if retain_storage:
        cur_staged = getattr(ctx, "_staged_dma_storages", None)
        if not isinstance(cur_staged, list):
            try:
                cur_staged = []
                setattr(ctx, "_staged_dma_storages", cur_staged)
            except AttributeError:
                cur_staged = None
        if isinstance(cur_staged, list):
            staged_list = cur_staged
            staged_ids = {id(x) for x in cur_staged}
    seen: set[int] = set()
    for t in tensors:
        if t is None or id(t) in seen:
            continue
        seen.add(id(t))
        if isinstance(t, torch.Tensor):
            if t.numel() <= 0:
                continue
            if is_patched or getattr(getattr(t, "device", None), "type", "") == "npu":
                t.record_stream(ccu_s)
            if staged_list is not None and staged_ids is not None:
                untyped_fn = getattr(t, "untyped_storage", None)
                if callable(untyped_fn):
                    try:
                        st_obj = untyped_fn()
                        if st_obj is not None and id(st_obj) not in staged_ids:
                            staged_ids.add(id(st_obj))
                            staged_list.append(st_obj)
                    except Exception:
                        pass
        else:
            rec_fn = getattr(t, "record_stream", None)
            if callable(rec_fn):
                rec_fn(ccu_s)


def _clear_staged_dma_storages(ctx: object) -> None:
    staged = getattr(ctx, "_staged_dma_storages", None)
    if isinstance(staged, list) and staged:
        staged.clear()


def _flush_streams_before_agreement(ctx: object, flush_host_queue: bool) -> None:
    """Drain caller and ``ccu_stream`` host task queues before collective handle agreement."""
    if not flush_host_queue:
        return
    flush_fn = getattr(ctx, "_flush_host_task_queue", None)
    if flush_fn is None:
        return
    dev_idx = getattr(ctx, "device_index", 0)
    flush_fn(dev_idx)
    npu_mod = getattr(torch, "npu", None)
    stream_ctx = getattr(npu_mod, "stream", None)
    ccu_s = getattr(ctx, "ccu_stream", None)
    if callable(stream_ctx) and ccu_s is not None:
        with stream_ctx(ccu_s):
            flush_fn(dev_idx)


def _join_ccu_stream_on_abort(ctx: object, caller_stream: object, need_join: bool) -> None:
    """Order any already-enqueued ``ccu_stream`` copies back onto ``caller_stream`` on peer abort."""
    if not need_join or caller_stream is None:
        return
    rec_fn = getattr(ctx, "record_completion", None)
    if callable(rec_fn):
        try:
            rec_fn(caller_stream, False)
        except Exception:
            pass


def _prestage_and_agree_gm_peer_args(
    ctx: CcuContext,
    flat_words: list[int],
    caller_stream: object,
    *,
    need_join_on_abort: bool,
) -> int | None:
    """Pre-stage GM peer descriptors and coordinate status across ``parent_group`` before ``ext.launch``."""
    if not bool(getattr(ctx, "_use_gm_peer_args", False)):
        return None
    stage_fn = getattr(ctx, "_stage_gm_peer_args", None)
    if not callable(stage_fn):
        return None
    staged_ptr: int | None = None
    stage_err: str | None = None
    stage_cls: type[Exception] = RuntimeError
    try:
        staged_ptr = int(stage_fn(flat_words))
        _flush_streams_before_agreement(ctx, True)
    except Exception as exc:
        stage_err = str(exc) or type(exc).__name__
        stage_cls = _err_cls_from_exc(exc)
    if dist.is_initialized() and callable(getattr(dist, "all_gather_object", None)):
        statuses: list[object] = [None] * ctx.world_size
        my_status: tuple[object, ...] = (("__ccu_gm_stage__", None) if stage_err is None else
                                         ("__ccu_gm_stage__", stage_cls.__name__, stage_err))
        dist.all_gather_object(statuses, my_status, group=ctx.parent_group)
        if stage_err is not None:
            _join_ccu_stream_on_abort(ctx, caller_stream, True)
            raise stage_cls(stage_err)
        for peer_r, item in enumerate(statuses):
            if isinstance(item, tuple) and len(item) >= 3 and item[1] is not None:
                _join_ccu_stream_on_abort(ctx, caller_stream, True)
                p_cls = _err_cls_from_name(item[1])
                raise p_cls(f"Peer rank {peer_r} failed GM peer-argument staging: {item[2]}")
    elif stage_err is not None:
        _join_ccu_stream_on_abort(ctx, caller_stream, need_join_on_abort)
        raise stage_cls(stage_err)
    return staged_ptr


def _get_current_npu_stream() -> object:
    if not hasattr(torch, "npu"):
        import torch_npu  # noqa: F401
    return torch.npu.current_stream()


def _maybe_ccu_stream_ctx(ctx: object, on_ccu_stream: bool):
    if on_ccu_stream:
        return nullcontext()
    npu_mod = getattr(torch, "npu", None)
    stream_fn = getattr(npu_mod, "stream", None)
    stream_cls = getattr(npu_mod, "Stream", None)
    ccu_s = getattr(ctx, "ccu_stream", None)
    if callable(stream_fn) and ccu_s is not None and (stream_cls is None or isinstance(ccu_s, stream_cls)):
        return stream_fn(ccu_s)
    return nullcontext()


def _cleanup_workspaces(
    ctx: CcuContext,
    pairs: list[tuple[torch.Tensor, object]],
    *,
    has_primary_exc: bool,
) -> None:
    """Mark or quarantine every touched workspace without aborting after the first failure."""
    first_exc: Exception | None = None
    ws_map = getattr(ctx, "_workspaces", None)
    evict_fn = getattr(ctx, "_evict_workspace_buf", None)
    for ws_buf, ws_stream in pairs:
        try:
            ctx.mark_workspace_used(ws_buf, ws_stream)
        except Exception as exc:
            if callable(evict_fn):
                evict_fn(ws_buf)
            elif isinstance(ws_map, dict):
                for k, v in list(ws_map.items()):
                    if v is ws_buf:
                        ws_map.pop(k, None)
            try:
                setattr(ws_buf, "_ccu_ws_last_stream", -1)
            except AttributeError:
                pass
            if first_exc is None:
                first_exc = exc
    if first_exc is not None and not has_primary_exc:
        raise first_exc


def data_ptr_neq(out: torch.Tensor, inp: torch.Tensor, out_row: int, in_row: int, row_bytes: int = 0) -> bool:
    if row_bytes > 0:
        return int(out.data_ptr()) + out_row * row_bytes != int(inp.data_ptr()) + in_row * row_bytes
    return not (int(out.data_ptr()) == int(inp.data_ptr()) and out_row == in_row)


def _detach_tensor(tensor: torch.Tensor) -> torch.Tensor:
    detach_fn = getattr(tensor, "detach", None)
    return detach_fn() if callable(detach_fn) else tensor


def _is_inference_tensor(tensor: object) -> bool:
    is_inf_fn = getattr(tensor, "is_inference", None)
    return bool(callable(is_inf_fn) and is_inf_fn())


def _safe_tensor_version(tensor: object) -> int | None:
    if not isinstance(tensor, torch.Tensor) or _is_inference_tensor(tensor):
        return None
    try:
        ver = getattr(tensor, "_version", None)
    except RuntimeError:
        return None
    return int(ver) if isinstance(ver, int) else None


def _err_cls_from_name(cls_name: object) -> type[Exception]:
    oom_cls = getattr(torch, "OutOfMemoryError", RuntimeError)
    if cls_name == "OutOfMemoryError":
        return oom_cls
    if cls_name == "OverflowError":
        return OverflowError
    if cls_name == "TypeError":
        return TypeError
    if cls_name == "RuntimeError":
        return RuntimeError
    return ValueError


def _err_cls_from_exc(exc: BaseException) -> type[Exception]:
    oom_cls = getattr(torch, "OutOfMemoryError", RuntimeError)
    if isinstance(exc, oom_cls):
        return oom_cls
    if isinstance(exc, OverflowError):
        return OverflowError
    if isinstance(exc, TypeError):
        return TypeError
    if isinstance(exc, RuntimeError):
        return RuntimeError
    return ValueError


def _strict_int(val: object, label: str = "value") -> int:
    """Convert exact integer ``val`` via ``operator.index`` while rejecting ``bool`` and floats."""
    if isinstance(val, bool):
        raise TypeError(f"{label} must be an integer, not bool")
    return operator.index(val)


def _check_dense_strided_layout(tensor: object, label: str) -> tuple[str | None, type[Exception]]:
    """Verify ``tensor`` is a materialized dense strided tensor before querying storage pointers, strides, or names."""
    if not hasattr(tensor, "data_ptr") and not isinstance(tensor, torch.Tensor):
        return (f"{label} must be a torch.Tensor, got {type(tensor).__name__}", TypeError)
    uninit_cls = getattr(getattr(torch.nn, "parameter", None), "UninitializedTensorMixin", None)
    if uninit_cls is not None and isinstance(tensor, uninit_cls):
        return (f"{label} cannot be an uninitialized lazy parameter or buffer; materialize parameters first",
                ValueError)
    layout = getattr(tensor, "layout", torch.strided)
    if layout is not None and layout is not torch.strided:
        return (f"{label} requires a dense strided tensor, got layout={layout}", TypeError)
    for flag_attr in ("is_sparse", "is_sparse_csr", "is_quantized", "is_nested", "is_mkldnn"):
        if bool(getattr(tensor, flag_attr, False)):
            return (f"{label} requires a dense strided tensor ({flag_attr}=True is unsupported)", TypeError)
    return (None, ValueError)


def _tensor_abs_bounds(t: torch.Tensor) -> tuple[int, int] | None:
    """Return ``(lo_byte_ptr, hi_byte_ptr)`` spanned by view ``t``, or ``None`` if empty/non-strided."""
    if _check_dense_strided_layout(t, "")[0] is not None:
        return None
    numel_fn = getattr(t, "numel", None)
    if not callable(numel_fn) or int(numel_fn()) <= 0:
        return None
    eb = int(t.element_size())
    if eb <= 0:
        return None
    base_ptr = int(t.data_ptr())
    st_fn = getattr(t, "stride", None)
    if not callable(st_fn):
        return base_ptr, base_ptr + int(t.numel()) * eb
    strides = st_fn()
    min_off = sum((int(sz) - 1) * int(st) for sz, st in zip(t.shape, strides) if int(sz) > 1 and int(st) < 0)
    max_off = sum((int(sz) - 1) * int(st) for sz, st in zip(t.shape, strides) if int(sz) > 1 and int(st) > 0)
    return base_ptr + min_off * eb, base_ptr + (max_off + 1) * eb


def _tensor_storage_bounds(t: torch.Tensor) -> tuple[int, int] | None:
    """Return the underlying storage byte interval whose mutation invalidates ``t._version``.

    Ordinary PyTorch slices (e.g. ``x[:2]`` of saved ``Parameter`` ``x``) share ``x``'s
    ``UntypedStorage`` and ``VersionCounter``, so mutating a disjoint slice of ``x`` via an
    unlinked ``DLPack`` alias must still advance ``x._version``. Conversely, an independently
    versioned ``torch.from_dlpack(dst[:2])`` source exports only its own ``[0..8)`` slice
    storage, so writes strictly outside ``[0..8)`` do not spuriously bump its version counter.
    """
    vb = _tensor_abs_bounds(t)
    ust_fn = getattr(t, "untyped_storage", None)
    if callable(ust_fn):
        try:
            st = ust_fn()
            s_nbytes = int(st.nbytes())
            if s_nbytes > 0:
                s_lo = int(st.data_ptr())
                s_hi = s_lo + s_nbytes
                if vb is None:
                    return (s_lo, s_hi)
                return (min(s_lo, vb[0]), max(s_hi, vb[1]))
        except Exception:
            pass
    return vb


def _bump_autograd_version(tensor: torch.Tensor) -> None:
    """Increment ``tensor``'s autograd version counter when raw CCU/Triton DMA mutates storage outside ATen."""
    if isinstance(tensor, torch.Tensor) and not _is_inference_tensor(tensor):
        inc_fn = getattr(getattr(torch, "_C", None), "_increment_version", None)
        if callable(inc_fn):
            inc_fn([tensor])


def _record_overlapping_versions(
    dst: torch.Tensor,
    *others: object,
    write_ranges: list[tuple[int, int]] | None = None,
) -> list[tuple[torch.Tensor, int]]:
    """Snapshot ``(tensor, _version)`` for inputs whose underlying storage overlaps actual ``dst`` write ranges."""
    recorded: list[tuple[torch.Tensor, int]] = []
    if not isinstance(dst, torch.Tensor) or dst.numel() <= 0:
        return recorded
    if write_ranges is None:
        dst_bounds = _tensor_abs_bounds(dst)
        eff_ranges = [dst_bounds] if dst_bounds is not None and dst_bounds[1] > dst_bounds[0] else []
    else:
        eff_ranges = [(int(lo), int(hi)) for lo, hi in write_ranges if int(hi) > int(lo)]
    if not eff_ranges:
        return recorded
    dev_dst = getattr(dst, "device", None)
    seen_ids: set[int] = {id(dst)}
    for other in others:
        if isinstance(other, torch.Tensor) and id(other) not in seen_ids and not _is_inference_tensor(other):
            seen_ids.add(id(other))
            dev_other = getattr(other, "device", None)
            if dev_dst is not None and dev_other is not None and dev_dst != dev_other:
                continue
            ob = _tensor_storage_bounds(other)
            if ob is not None and any(w_lo < ob[1] and ob[0] < w_hi for w_lo, w_hi in eff_ranges):
                ver = _safe_tensor_version(other)
                if ver is not None:
                    recorded.append((other, ver))
    return recorded


def _finish_mutation_versions(
    dst: torch.Tensor,
    overlap_versions: list[tuple[torch.Tensor, int]],
    *,
    dst_already_bumped: bool,
) -> None:
    """Ensure ``dst`` and any unlinked overlapping alias (e.g. ``torch.from_dlpack``) advance ``_version``."""
    if not dst_already_bumped:
        _bump_autograd_version(dst)
    for other, prev_ver in overlap_versions:
        cur_ver = _safe_tensor_version(other)
        if cur_ver is not None and cur_ver == prev_ver:
            _bump_autograd_version(other)


def _check_inplace_autograd_copy_safe(tensor: torch.Tensor, label: str) -> str | None:
    """Return an error string if an ATen in-place view/tensor ``copy_`` on ``tensor`` would fail or corrupt autograd."""
    if torch.is_grad_enabled() and bool(getattr(tensor, "requires_grad", False)):
        return (f"{label} cannot perform in-place copy into a tensor or view that requires_grad when grad is enabled; "
                f"pass a detached destination buffer or use the functional ccu.<op> API")
    return None


def _prewarm_cached_kernel(ctx: CcuContext, prop_name: str, builder_name: str, launcher_name: str) -> None:
    """Eagerly resolve a lazy ``@cached_property`` CCU kernel before collective agreement when backed by ``ctx``."""
    inst_dict = getattr(ctx, "__dict__", None)
    if isinstance(inst_dict, dict):
        if prop_name in inst_dict:
            return
        if builder_name in inst_dict:
            getattr(ctx, prop_name)
            return
        if launcher_name in inst_dict:
            return
    if hasattr(ctx, builder_name) and (hasattr(ctx, "ext") or hasattr(ctx, "_use_gm_peer_args")):
        getattr(ctx, prop_name)


def _validate_raw_dma_tensor(tensor: torch.Tensor, label: str) -> tuple[str | None, type[Exception]]:
    """Verify ``tensor`` is dense strided, free of negative/conjugate view bits or named dims, and contiguous."""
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
    has_names_fn = getattr(tensor, "has_names", None)
    if callable(has_names_fn) and has_names_fn():
        return (f"{label} does not support named tensors; drop names with rename(None) first", RuntimeError)
    if not tensor.is_contiguous():
        return (f"{label} must be contiguous", ValueError)
    return (None, ValueError)


def _validate_writable_dst_tensor(tensor: torch.Tensor, label: str) -> tuple[str | None, type[Exception]]:
    """Verify ``tensor`` is writable outside ``InferenceMode``, free of internal stride-0 overlap, and DMA-ready."""
    layout_err, layout_cls = _check_dense_strided_layout(tensor, label)
    if layout_err is not None:
        return (layout_err, layout_cls)
    is_inf_fn = getattr(tensor, "is_inference", None)
    if callable(is_inf_fn) and is_inf_fn() and not torch.is_inference_mode_enabled():
        return (f"{label} cannot write to an inference tensor outside InferenceMode", RuntimeError)
    stride_fn = getattr(tensor, "stride", None)
    if callable(stride_fn) and tensor.numel() > 1:
        if any(int(sz) > 1 and int(st) == 0 for sz, st in zip(tensor.shape, stride_fn())):
            return (f"{label} has internal memory overlap (expanded/broadcast stride 0)", RuntimeError)
    return _validate_raw_dma_tensor(tensor, label)


def _tensors_byte_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True if ``a`` and ``b`` share overlapping absolute byte ranges on the same device."""
    dev_a = getattr(a, "device", None)
    dev_b = getattr(b, "device", None)
    if dev_a is not None and dev_b is not None and dev_a != dev_b:
        return False
    ab = _tensor_abs_bounds(a)
    bb = _tensor_abs_bounds(b)
    if ab is None or bb is None:
        return False
    return ab[0] < bb[1] and bb[0] < ab[1]


def _flat_u8_view(tensor: torch.Tensor) -> torch.Tensor:
    """Return a 1-D ``torch.uint8`` view of a contiguous non-empty tensor, canonicalizing singleton strides."""
    base = tensor.detach() if hasattr(tensor, "detach") else tensor
    has_names_fn = getattr(base, "has_names", None)
    if callable(has_names_fn) and has_names_fn():
        base = base.rename(None)
    flat = base.view(-1)
    if flat.stride(-1) != 1:
        flat = flat.as_strided((flat.numel(), ), (1, ))
    return flat.view(torch.uint8)


@triton.jit
def _gm_a2av_self_copy_kernel(
    out_u8_ptr,
    in_u8_ptr,
    desc_ptr,
    out_cap_bytes,
    in_cap_bytes,
    SAME_BUF: tl.constexpr,
    RANK: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    BLOCK_BYTES: tl.constexpr = 4096,
):
    """Bounds-checked on-device copy of local ``RANK`` self-shard from ``gm_descriptor[:, RANK]``."""
    src_off = tl.load(desc_ptr + RANK)
    dst_off = tl.load(desc_ptr + WORLD_SIZE + RANK)
    nbytes = tl.load(desc_ptr + 2 * WORLD_SIZE + RANK)
    if nbytes <= 0:
        return
    if (src_off < 0) | (dst_off < 0) | (nbytes > in_cap_bytes) | (nbytes > out_cap_bytes):
        return
    if (src_off > in_cap_bytes - nbytes) | (dst_off > out_cap_bytes - nbytes):
        return
    if SAME_BUF and src_off == dst_off:
        return
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for base in range(pid * BLOCK_BYTES, nbytes, nprogs * BLOCK_BYTES):
        offs = base + tl.arange(0, BLOCK_BYTES)
        mask = offs < nbytes
        vals = tl.load(in_u8_ptr + src_off + offs, mask=mask, other=0)
        tl.store(out_u8_ptr + dst_off + offs, vals, mask=mask)


def ccu_all_to_all_single(
    output: torch.Tensor,
    input: torch.Tensor,
    output_split_sizes: list[int] | None = None,
    input_split_sizes: list[int] | None = None,
    group: dist.ProcessGroup | None = None,
    async_op: bool = False,
    pre_sync: bool = True,
    include_self: bool = True,
    cache_handles: bool = True,
    *,
    _injected_err: str | None = None,
    _injected_err_cls: type[Exception] = ValueError,
) -> CcuWork | None:
    """Multi-port ``0-AIV`` IO-Die CCU ``all_to_all_single`` driving all UB links simultaneously.

    Supports both uniform splits (default) and variable host split lists (0-byte peers
    are skipped in CCU hardware). Uniform and explicit split lists are normalized onto
    one shared collective validation protocol so mixing uniform ``all_to_all`` on one rank
    with equivalent explicit splits (e.g. ``[1, 1]``) on another rank succeeds seamlessly,
    while any pairwise mismatch ``in_splits[src][dst] != out_splits[dst][src]`` raises
    ``ValueError`` consistently on every rank in ``group``.
    """
    local_err: str | None = _injected_err
    err_cls: type[Exception] = _injected_err_cls if _injected_err is not None else ValueError
    if local_err is None:
        dst_err, dst_cls = _validate_writable_dst_tensor(output, "ccu_all_to_all_single output")
        in_err, in_cls = _validate_raw_dma_tensor(input, "ccu_all_to_all_single input")
        if dst_err is not None:
            local_err, err_cls = dst_err, dst_cls
        elif in_err is not None:
            local_err, err_cls = in_err, in_cls
        elif input.dtype != output.dtype:
            local_err = f"dtype mismatch: {input.dtype} vs {output.dtype}"
            err_cls = TypeError
        elif input.ndim < 1 or output.ndim < 1 or input.ndim != output.ndim or tuple(input.shape[1:]) != tuple(
                output.shape[1:]):
            local_err = (f"ccu_all_to_all_single requires >=1D tensors with matching trailing dimensions, got "
                         f"{tuple(input.shape)} vs {tuple(output.shape)}")
    if local_err is not None and not dist.is_initialized():
        raise err_cls(local_err)

    ctx = CcuContext.get(group)
    w = ctx.world_size
    rank = ctx.rank
    if local_err is None:
        elem_bytes = int(input.element_size())
        row_elems = math.prod(input.shape[1:]) if input.ndim > 1 else 1
        row_bytes = row_elems * elem_bytes
        dtype_str = str(input.dtype)
    else:
        row_bytes = 0
        dtype_str = ""
    in_splits = [0] * w
    out_splits = [0] * w

    if local_err is None:
        if input_split_sizes is None and output_split_sizes is None:
            if input.shape != output.shape or input.shape[0] % w != 0:
                local_err = "Uniform ccu_all_to_all_single requires matching shapes divisible by world_size"
            else:
                chunk_rows = input.shape[0] // w
                in_splits = [chunk_rows] * w
                out_splits = [chunk_rows] * w
        elif input_split_sizes is None or output_split_sizes is None:
            local_err = "Provide both input_split_sizes and output_split_sizes or neither"
        else:
            try:
                raw_in_splits = list(input_split_sizes)
                raw_out_splits = list(output_split_sizes)
                if len(raw_in_splits) != w or len(raw_out_splits) != w:
                    local_err = "Split lists must have length world_size"
                else:
                    parsed_in = [_strict_int(x, "input_split_sizes entry") for x in raw_in_splits]
                    parsed_out = [_strict_int(x, "output_split_sizes entry") for x in raw_out_splits]
                    if any(s < 0 for s in parsed_in) or any(s < 0 for s in parsed_out):
                        local_err = "input_split_sizes and output_split_sizes must be non-negative"
                    elif sum(parsed_in) > input.shape[0] or sum(parsed_out) > output.shape[0]:
                        local_err = (f"Split sums ({sum(parsed_in)}, {sum(parsed_out)}) exceed tensor dim 0 "
                                     f"({input.shape[0]}, {output.shape[0]})")
                    else:
                        in_splits = parsed_in
                        out_splits = parsed_out
            except Exception as exc:
                local_err = str(exc) or type(exc).__name__
                err_cls = _err_cls_from_exc(exc)

    local_rows = in_splits[rank]
    in_row_start = sum(in_splits[:rank])
    local_out_row_off = sum(out_splits[:rank])
    need_self_copy = bool(local_err is None and include_self and local_rows > 0 and row_bytes > 0
                          and data_ptr_neq(output, input, local_out_row_off, in_row_start, row_bytes))
    if local_err is None and need_self_copy:
        ag_copy_err = _check_inplace_autograd_copy_safe(output, "ccu_all_to_all_single output")
        if ag_copy_err is not None:
            local_err, err_cls = ag_copy_err, RuntimeError

    src_tensor_a2a = input
    did_src_clone = False
    src_handle: tuple[int, int] | None = None
    caller_stream: object = None
    if local_err is None:
        try:
            _prewarm_cached_kernel(ctx, "_k_p2p_multi", "_build_p2p_multi_kernel", "launch_p2p_multi")
            if _tensors_byte_overlap(output, input) and sum(in_splits) * row_bytes > 0:
                src_tensor_a2a = _detach_tensor(input).clone()
                did_src_clone = True
            src_handle = ctx.tensor_ptr_and_token(src_tensor_a2a)
            ctx.tensor_ptr_and_token(output)
            caller_stream = _get_current_npu_stream()
            sync_fn_a2a = getattr(ctx, "sync_entry_stream", None)
            if callable(sync_fn_a2a):
                sync_fn_a2a(caller_stream)
            _record_dma_tensors_on_ccu_stream(ctx, src_tensor_a2a, output)
        except Exception as exc:
            local_err = str(exc) or type(exc).__name__
            err_cls = _err_cls_from_exc(exc)

    all_split_info: list[object] = [None] * w
    my_split_info = (
        in_splits,
        out_splits,
        local_err,
        err_cls.__name__,
        row_bytes,
        dtype_str,
        bool(pre_sync),
        bool(did_src_clone),
    )
    if dist.is_initialized() and callable(getattr(dist, "all_gather_object", None)):
        dist.all_gather_object(
            all_split_info,
            my_split_info,
            group=ctx.parent_group,
        )
    if local_err is not None:
        raise err_cls(local_err)
    for r_idx, info in enumerate(all_split_info):
        if isinstance(info, tuple) and len(info) == 3 and info[0] == "__ccu_err__":
            _, cls_name, msg = info
            r_cls = _err_cls_from_name(cls_name)
            raise r_cls(f"Peer rank {r_idx} failed collective validation: {msg}")
    if any(item is not None for item in all_split_info):
        for r_idx, info in enumerate(all_split_info):
            if not (isinstance(info, tuple) and len(info) >= 3 and isinstance(info[0], list)
                    and isinstance(info[1], list)):
                raise ValueError(f"Collective operation mismatch across ranks: rank {rank} called all_to_all, "
                                 f"but peer rank {r_idx} sent incompatible payload {info!r}")
    has_peer_splits = all(isinstance(item, tuple) and len(item) >= 3 for item in all_split_info)
    if has_peer_splits:
        for r_idx, info in enumerate(all_split_info):
            r_err = info[2]
            if r_err is not None:
                cls_nm = info[3] if len(info) >= 4 else "ValueError"
                r_cls = _err_cls_from_name(cls_nm)
                raise r_cls(f"Rank {r_idx} invalid all_to_all splits: {r_err}")
            if len(info) >= 6 and (info[4] != row_bytes or info[5] != dtype_str):
                raise ValueError(f"all_to_all row_bytes/dtype mismatch across ranks: rank {rank} has "
                                 f"{(row_bytes, dtype_str)}, rank {r_idx} has {(info[4], info[5])}")
            if len(info) >= 7 and info[6] != bool(pre_sync):
                raise ValueError(f"all_to_all pre_sync mismatch across ranks: rank {rank} has {bool(pre_sync)}, "
                                 f"rank {r_idx} has {info[6]}")
        for src_r in range(w):
            for dst_r in range(w):
                sent_rows = all_split_info[src_r][0][dst_r]
                recv_rows = all_split_info[dst_r][1][src_r]
                if sent_rows != recv_rows:
                    raise ValueError(f"Pairwise all_to_all split mismatch: rank {src_r} sends {sent_rows} rows to "
                                     f"rank {dst_r}, but rank {dst_r} expects {recv_rows} rows from rank {src_r}")
        remote_dst_byte_offs = [sum(all_split_info[peer_r][1][:rank]) * row_bytes for peer_r in range(w)]
    else:
        remote_dst_byte_offs = [rank * in_splits[0] * row_bytes for _ in range(w)]

    # Collectively enable the pre-transfer CCU barrier whenever any rank snapshotted an overlapping
    # source buffer on its NPU stream so fast peers cannot overwrite `output` before `clone()` finishes.
    any_src_clone = bool(did_src_clone) or (has_peer_splits
                                            and any(len(info) >= 8 and bool(info[7]) for info in all_split_info))
    eff_pre_sync = bool(pre_sync) or any_src_clone

    in_byte_offs = []
    acc = 0
    for s in in_splits:
        in_byte_offs.append(acc * row_bytes)
        acc += s
    send_nbytes = [s * row_bytes for s in in_splits]

    if src_handle is None:
        _clear_staged_dma_storages(ctx)
        raise RuntimeError("ccu_all_to_all_single missing prepared source handle")
    in_ptr, in_tok = src_handle

    if caller_stream is None:
        caller_stream = _get_current_npu_stream()
    on_ccu_stream = caller_stream.npu_stream == ctx.ccu_stream.npu_stream  # type: ignore[union-attr]

    peer_set_a2a = set(ctx.ordered_peers)
    a2a_self_ranges: list[tuple[int, int]] = []
    a2a_peer_ranges: list[tuple[int, int]] = []
    if row_bytes > 0 and output.numel() > 0:
        out_base_a2a = int(output.data_ptr())
        off_rows_a2a = 0
        for sender_r, recv_rows_r in enumerate(out_splits):
            n_b_r = int(recv_rows_r) * row_bytes
            if n_b_r > 0:
                b0_a2a = out_base_a2a + off_rows_a2a * row_bytes
                if sender_r == rank and need_self_copy:
                    a2a_self_ranges.append((b0_a2a, b0_a2a + n_b_r))
                elif sender_r in peer_set_a2a:
                    a2a_peer_ranges.append((b0_a2a, b0_a2a + n_b_r))
            off_rows_a2a += int(recv_rows_r)
    ov_a2a_self = _record_overlapping_versions(output, input, write_ranges=a2a_self_ranges) if a2a_self_ranges else []
    ov_a2a_peer = _record_overlapping_versions(output, input, write_ranges=a2a_peer_ranges) if a2a_peer_ranges else []
    did_aten_copy = False
    a2a_prep_err: str | None = None
    a2a_prep_cls: type[Exception] = RuntimeError
    try:
        if need_self_copy:
            with _maybe_ccu_stream_ctx(ctx, on_ccu_stream):
                output[local_out_row_off:local_out_row_off + local_rows].copy_(
                    _detach_tensor(src_tensor_a2a)[in_row_start:in_row_start + local_rows])
            did_aten_copy = True
            if a2a_self_ranges:
                _finish_mutation_versions(output, ov_a2a_self, dst_already_bumped=True)
        _flush_streams_before_agreement(ctx, (not on_ccu_stream or did_aten_copy or did_src_clone))
    except Exception as exc:
        a2a_prep_err = str(exc) or type(exc).__name__
        a2a_prep_cls = _err_cls_from_exc(exc)

    ex_a2a_params = inspect.signature(ctx.exchange_tensor_handles).parameters
    has_var_kw_a2a = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ex_a2a_params.values())
    a2a_kw: dict[str, object] = {}
    if "local_err" in ex_a2a_params or has_var_kw_a2a:
        a2a_kw["local_err"] = a2a_prep_err
        if "err_cls" in ex_a2a_params or has_var_kw_a2a:
            a2a_kw["err_cls"] = a2a_prep_cls
    elif a2a_prep_err is not None:
        _clear_staged_dma_storages(ctx)
        raise a2a_prep_cls(a2a_prep_err)
    if "meta" in ex_a2a_params or has_var_kw_a2a:
        a2a_kw["meta"] = ("all_to_all_single", int(row_bytes), str(input.dtype), eff_pre_sync)
    try:
        out_handles = ctx.exchange_tensor_handles(output if a2a_prep_err is None else None, cache=cache_handles,
                                                  **a2a_kw)
    except Exception:
        _join_ccu_stream_on_abort(ctx, caller_stream, did_aten_copy or did_src_clone)
        _clear_staged_dma_storages(ctx)
        raise

    peer_quads: list[int] = []
    for peer in ctx.ordered_peers:
        peer_out_ptr, peer_out_tok = out_handles[peer]
        peer_quads.extend((
            in_ptr + in_byte_offs[peer],
            peer_out_ptr + remote_dst_byte_offs[peer],
            peer_out_tok,
            send_nbytes[peer],
        ))
    try:
        staged_a2a_ptr = _prestage_and_agree_gm_peer_args(
            ctx,
            peer_quads,
            caller_stream,
            need_join_on_abort=(did_aten_copy or did_src_clone),
        )
    except Exception:
        _clear_staged_dma_storages(ctx)
        raise
    if a2a_peer_ranges:
        _finish_mutation_versions(output, ov_a2a_peer, dst_already_bumped=did_aten_copy)
    try:
        if staged_a2a_ptr is not None:
            ctx.launch_p2p_multi(eff_pre_sync, in_tok, peer_quads, flush_host_queue=False,
                                 _staged_table_ptr=staged_a2a_ptr)
        else:
            ctx.launch_p2p_multi(eff_pre_sync, in_tok, peer_quads, flush_host_queue=False)
        res_a2a = ctx.record_completion(caller_stream, async_op)
    finally:
        _clear_staged_dma_storages(ctx)
    return res_a2a


def ccu_all_to_all_v_gm(
    output: torch.Tensor,
    input: torch.Tensor,
    gm_descriptor: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    async_op: bool = False,
    cache_handles: bool = True,
    *,
    include_self: bool = True,
    _injected_err: str | None = None,
    _injected_err_cls: type[Exception] = ValueError,
) -> CcuWork | None:
    """Zero-D2H dynamic MoE ``AllToAllv`` reading byte offsets/lengths directly from NPU GM.

    ``gm_descriptor`` must be a contiguous ``[3, world_size]`` (or ``[3 * world_size]``)
    ``int64`` NPU tensor produced on-device:
      - ``gm_descriptor[0, r]``: local source byte offset in ``input`` for target rank ``r``
      - ``gm_descriptor[1, r]``: remote destination byte offset in ``output`` on rank ``r``
      - ``gm_descriptor[2, r]``: byte length to transfer to rank ``r`` (``0`` = skipped)

    When ``include_self=True`` (default), the local ``r == rank`` entry is copied on-device
    without any D2H host synchronization so both destination-passing and functional callers
    receive complete outputs matching ``dist.all_to_all_single``. Because byte lengths reside
    exclusively on NPU GM (zero D2H readback), ``output``'s autograd ``_version`` counter
    (and any overlapping storage alias) is conservatively incremented whenever ``output`` is
    non-empty and peers or ``include_self`` are active, even if device descriptors are all zero.
    """
    local_err: str | None = _injected_err
    err_cls_gm_pre: type[Exception] = _injected_err_cls if _injected_err is not None else ValueError
    if local_err is None:
        dst_gm_err, dst_gm_cls = _validate_writable_dst_tensor(output, "ccu_all_to_all_v_gm output")
        in_gm_err, in_gm_cls = _validate_raw_dma_tensor(input, "ccu_all_to_all_v_gm input")
        desc_gm_err, desc_gm_cls = _validate_raw_dma_tensor(gm_descriptor, "ccu_all_to_all_v_gm gm_descriptor")
        if dst_gm_err is not None:
            local_err, err_cls_gm_pre = dst_gm_err, dst_gm_cls
        elif in_gm_err is not None:
            local_err, err_cls_gm_pre = in_gm_err, in_gm_cls
        elif desc_gm_err is not None:
            local_err, err_cls_gm_pre = desc_gm_err, desc_gm_cls
        elif input.dtype != output.dtype:
            local_err = f"dtype mismatch: {input.dtype} vs {output.dtype}"
            err_cls_gm_pre = TypeError
        elif input.ndim < 1 or output.ndim < 1 or input.ndim != output.ndim or tuple(input.shape[1:]) != tuple(
                output.shape[1:]):
            local_err = (f"ccu_all_to_all_v_gm requires >=1D tensors with matching trailing dimensions, got "
                         f"{tuple(input.shape)} vs {tuple(output.shape)}")
    if local_err is not None and not dist.is_initialized():
        raise err_cls_gm_pre(local_err)
    ctx = CcuContext.get(group)
    w = ctx.world_size
    err_cls_gm: type[Exception] = err_cls_gm_pre
    if local_err is None and (gm_descriptor.dtype not in (torch.int64, torch.uint64) or gm_descriptor.numel() < 3 * w):
        local_err = f"gm_descriptor must be int64 with >= {3 * w} elements"
    src_tensor = input
    desc_tensor = gm_descriptor
    src_handle_gm: tuple[int, int] | None = None
    desc_ptr = 0
    out_nbytes = 0
    in_nbytes = 0
    out_u8: torch.Tensor | None = None
    in_u8: torch.Tensor | None = None
    desc_flat: torch.Tensor | None = None
    caller_stream: object = None
    if local_err is None:
        try:
            _prewarm_cached_kernel(ctx, "_k_gm_a2av", "_build_gm_desc_a2av_kernel", "launch_gm_a2av")
            out_nbytes = int(output.numel() * output.element_size())
            in_nbytes = int(input.numel() * input.element_size())
            if _tensors_byte_overlap(output, input):
                # Snapshot overlapping input and register the actual snapshot before collective agreement
                # so neither shifted self-overlaps, outgoing peer shards, nor clone-token failures strand peers.
                src_tensor = _detach_tensor(input).clone()
            if _tensors_byte_overlap(output, gm_descriptor):
                # Snapshot overlapping GM descriptor before collective agreement so neither the on-device
                # self-copy kernel nor incoming peer CCU writes into `output` can overwrite `gm_descriptor`.
                desc_tensor = _detach_tensor(gm_descriptor).clone()
            if include_self and out_nbytes > 0 and in_nbytes > 0:
                out_u8 = _flat_u8_view(output)
                in_u8 = _flat_u8_view(src_tensor)
                desc_flat = _detach_tensor(desc_tensor).view(-1)
            src_handle_gm = ctx.tensor_ptr_and_token(src_tensor)
            desc_ptr, _ = ctx.tensor_ptr_and_token(desc_tensor)
            caller_stream = _get_current_npu_stream()
            sync_fn_gm = getattr(ctx, "sync_entry_stream", None)
            if callable(sync_fn_gm):
                sync_fn_gm(caller_stream)
            _record_dma_tensors_on_ccu_stream(ctx, src_tensor, desc_tensor, output)
        except Exception as exc:
            local_err = str(exc) or type(exc).__name__
            err_cls_gm = _err_cls_from_exc(exc)

    ex_gm_params = inspect.signature(ctx.exchange_tensor_handles).parameters
    has_var_kw_gm = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ex_gm_params.values())
    gm_kw: dict[str, object] = {}
    if "local_err" in ex_gm_params or has_var_kw_gm:
        gm_kw["local_err"] = local_err
        if "err_cls" in ex_gm_params or has_var_kw_gm:
            gm_kw["err_cls"] = err_cls_gm
    elif local_err is not None:
        raise err_cls_gm(local_err)
    if "meta" in ex_gm_params or has_var_kw_gm:
        gm_dtype_str = str(output.dtype) if local_err is None else ""
        gm_kw["meta"] = ("all_to_all_v_gm", gm_dtype_str, bool(include_self))
    try:
        out_handles = ctx.exchange_tensor_handles(output if local_err is None else None, cache=cache_handles, **gm_kw)
    except Exception:
        _clear_staged_dma_storages(ctx)
        raise
    if src_handle_gm is None:
        _clear_staged_dma_storages(ctx)
        raise RuntimeError("ccu_all_to_all_v_gm missing prepared source handle")
    in_ptr, in_tok = src_handle_gm

    if caller_stream is None:
        caller_stream = _get_current_npu_stream()
    on_ccu_stream_gm = caller_stream.npu_stream == ctx.ccu_stream.npu_stream  # type: ignore[union-attr]
    ov_gm = _record_overlapping_versions(output, input, gm_descriptor)
    peer_pairs: list[int] = []
    for peer in ctx.ordered_peers:
        peer_out_ptr, peer_out_tok = out_handles[peer]
        peer_pairs.extend((peer_out_ptr, peer_out_tok))

    did_gm_self_copy = False
    staged_gm_ptr: int | None = None
    use_gm_args = bool(getattr(ctx, "_use_gm_peer_args", False)) and callable(getattr(ctx, "_stage_gm_peer_args", None))
    if include_self or use_gm_args:
        sc_err: str | None = None
        sc_cls: type[Exception] = RuntimeError
        try:
            if include_self and out_nbytes > 0 and in_nbytes > 0:
                assert out_u8 is not None and in_u8 is not None and desc_flat is not None
                same_buf = int(out_u8.data_ptr()) == int(in_u8.data_ptr())
                with _maybe_ccu_stream_ctx(ctx, on_ccu_stream_gm):
                    _gm_a2av_self_copy_kernel[(8, )](
                        out_u8,
                        in_u8,
                        desc_flat,
                        out_nbytes,
                        in_nbytes,
                        SAME_BUF=same_buf,
                        RANK=ctx.rank,
                        WORLD_SIZE=w,
                    )
                did_gm_self_copy = True
                _finish_mutation_versions(output, ov_gm, dst_already_bumped=False)
            if use_gm_args:
                staged_gm_ptr = int(ctx._stage_gm_peer_args(peer_pairs))
            _flush_streams_before_agreement(ctx, True)
        except Exception as exc:
            sc_err = str(exc) or type(exc).__name__
            sc_cls = _err_cls_from_exc(exc)
        if dist.is_initialized() and callable(getattr(dist, "all_gather_object", None)):
            sc_statuses: list[object] = [None] * w
            my_sc_status = (sc_cls.__name__, sc_err) if sc_err is not None else None
            dist.all_gather_object(sc_statuses, my_sc_status, group=ctx.parent_group)
            if sc_err is not None:
                _join_ccu_stream_on_abort(ctx, caller_stream, did_gm_self_copy or use_gm_args)
                _clear_staged_dma_storages(ctx)
                raise sc_cls(sc_err)
            for peer_r, st_item in enumerate(sc_statuses):
                if st_item is not None:
                    _join_ccu_stream_on_abort(ctx, caller_stream, did_gm_self_copy or use_gm_args)
                    _clear_staged_dma_storages(ctx)
                    if isinstance(st_item, tuple) and len(st_item) == 2:
                        p_cls = _err_cls_from_name(st_item[0])
                        raise p_cls(f"Peer rank {peer_r} failed ccu_all_to_all_v_gm preparation: {st_item[1]}")
                    raise RuntimeError(f"Peer rank {peer_r} failed ccu_all_to_all_v_gm preparation: {st_item!r}")
        elif sc_err is not None:
            _join_ccu_stream_on_abort(ctx, caller_stream, did_gm_self_copy or (staged_gm_ptr is not None))
            _clear_staged_dma_storages(ctx)
            raise sc_cls(sc_err)
    if not did_gm_self_copy and out_nbytes > 0 and bool(ctx.ordered_peers):
        _finish_mutation_versions(output, ov_gm, dst_already_bumped=False)

    try:
        if staged_gm_ptr is not None:
            ctx.launch_gm_a2av(desc_ptr, in_ptr, in_tok, peer_pairs, flush_host_queue=False,
                               _staged_table_ptr=staged_gm_ptr)
        else:
            ctx.launch_gm_a2av(desc_ptr, in_ptr, in_tok, peer_pairs)
        res_gm = ctx.record_completion(caller_stream, async_op)
    finally:
        _clear_staged_dma_storages(ctx)
    return res_gm


def ccu_all_gather_into_tensor(
    output: torch.Tensor,
    input: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    async_op: bool = False,
    pre_sync: bool = True,
    include_self: bool = True,
    cache_handles: bool = True,
    *,
    _extra_meta: object = None,
    _extra_version_inputs: tuple[object, ...] = (),
    _stage_state: _CollectiveStageState | None = None,
    _injected_err: str | None = None,
    _injected_err_cls: type[Exception] = ValueError,
) -> CcuWork | None:
    """Multi-port ``0-AIV`` IO-Die CCU ``AllGather`` pushing shards across all UB ports in parallel."""
    local_err: str | None = _injected_err
    err_cls: type[Exception] = _injected_err_cls if _injected_err is not None else ValueError
    if local_err is None:
        dst_ag_err, dst_ag_cls = _validate_writable_dst_tensor(output, "ccu_all_gather_into_tensor output")
        in_ag_err, in_ag_cls = _validate_raw_dma_tensor(input, "ccu_all_gather_into_tensor input")
        if dst_ag_err is not None:
            local_err, err_cls = dst_ag_err, dst_ag_cls
        elif in_ag_err is not None:
            local_err, err_cls = in_ag_err, in_ag_cls
        elif input.dtype != output.dtype:
            local_err = "input and output dtypes must match"
            err_cls = TypeError
    if local_err is not None and not dist.is_initialized():
        raise err_cls(local_err)

    ctx = CcuContext.get(group)
    w = ctx.world_size
    rank = ctx.rank
    shard_bytes = int(input.numel() * input.element_size()) if local_err is None else 0
    ag_dtype_str = str(input.dtype) if local_err is None else ""
    if local_err is None and output.numel() != input.numel() * w:
        local_err = (f"output.numel() ({output.numel()}) must equal input.numel() * world_size ({input.numel() * w})")
    if local_err is None and shard_bytes > 0 and _tensors_byte_overlap(output, input):
        if int(input.data_ptr()) != int(output.data_ptr()) + rank * shard_bytes:
            local_err = "ccu_all_gather_into_tensor output partially overlaps input outside rank's own shard"
            err_cls = RuntimeError
    if local_err is None and include_self and shard_bytes > 0 and int(output.data_ptr()) + rank * shard_bytes != int(
            input.data_ptr()):
        ag_self_err = _check_inplace_autograd_copy_safe(output, "ccu_all_gather_into_tensor output")
        if ag_self_err is not None:
            local_err, err_cls = ag_self_err, RuntimeError
    src_handle_ag: tuple[int, int] | None = None
    caller_stream: object = None
    on_ccu_stream = True
    need_ag_self_copy = False
    did_aten_copy = False
    ag_peer_ranges: list[tuple[int, int]] = []
    ov_ag_peer: list[tuple[torch.Tensor, int]] = []
    if local_err is None:
        try:
            _prewarm_cached_kernel(ctx, "_k_p2p_multi", "_build_p2p_multi_kernel", "launch_p2p_multi")
            src_handle_ag = ctx.tensor_ptr_and_token(input)
            ctx.tensor_ptr_and_token(output)
            caller_stream = _get_current_npu_stream()
            sync_fn_ag = getattr(ctx, "sync_entry_stream", None)
            if callable(sync_fn_ag):
                sync_fn_ag(caller_stream)
            _record_dma_tensors_on_ccu_stream(ctx, input, output)
            on_ccu_stream = caller_stream.npu_stream == ctx.ccu_stream.npu_stream  # type: ignore[union-attr]
            need_ag_self_copy = bool(include_self and shard_bytes > 0
                                     and int(output.data_ptr()) + rank * shard_bytes != int(input.data_ptr()))
            if shard_bytes > 0:
                out_base_ag = int(output.data_ptr())
                for peer in ctx.ordered_peers:
                    ag_peer_ranges.append((out_base_ag + peer * shard_bytes, out_base_ag + (peer + 1) * shard_bytes))
                if ag_peer_ranges:
                    ov_ag_peer = _record_overlapping_versions(output, input, *_extra_version_inputs,
                                                              write_ranges=ag_peer_ranges)
            if need_ag_self_copy:
                out_base_self = int(output.data_ptr())
                ag_self_ranges = [(out_base_self + rank * shard_bytes, out_base_self + (rank + 1) * shard_bytes)]
                ov_ag_self = _record_overlapping_versions(output, input, *_extra_version_inputs,
                                                          write_ranges=ag_self_ranges)
                if _stage_state is not None:
                    _stage_state.dispatched = True
                out_view = output.view(w, -1)
                with _maybe_ccu_stream_ctx(ctx, on_ccu_stream):
                    out_view[rank].copy_(_detach_tensor(input).view(-1))
                did_aten_copy = True
                _finish_mutation_versions(output, ov_ag_self, dst_already_bumped=True)
            _flush_streams_before_agreement(ctx, (not on_ccu_stream or did_aten_copy))
        except Exception as exc:
            local_err = str(exc) or type(exc).__name__
            err_cls = _err_cls_from_exc(exc)

    ex_params = inspect.signature(ctx.exchange_tensor_handles).parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ex_params.values())
    ag_meta: tuple[object,
                   ...] = (("all_gather", int(shard_bytes), ag_dtype_str, bool(pre_sync)) if _extra_meta is None else
                           ("all_gather", int(shard_bytes), ag_dtype_str, bool(pre_sync), _extra_meta))
    try:
        if "local_err" in ex_params or has_var_kw:
            ag_kw: dict[str, object] = {"local_err": local_err, "err_cls": err_cls}
            if "meta" in ex_params or has_var_kw:
                ag_kw["meta"] = ag_meta
            out_handles = ctx.exchange_tensor_handles(output if local_err is None else None, cache=cache_handles,
                                                      **ag_kw)
        else:
            if local_err is not None:
                raise err_cls(local_err)
            out_handles = ctx.exchange_tensor_handles(output, cache=cache_handles)
    except Exception:
        _join_ccu_stream_on_abort(ctx, caller_stream, did_aten_copy)
        if did_aten_copy and _stage_state is not None:
            _stage_state.joined = True
        _clear_staged_dma_storages(ctx)
        raise
    if _stage_state is not None:
        _stage_state.exchanged = True
    if src_handle_ag is None:
        _clear_staged_dma_storages(ctx)
        raise RuntimeError("ccu_all_gather_into_tensor missing prepared source handle")
    in_ptr, in_tok = src_handle_ag
    if caller_stream is None:
        caller_stream = _get_current_npu_stream()

    dst_off = rank * shard_bytes
    peer_quads: list[int] = []
    for peer in ctx.ordered_peers:
        peer_out_ptr, peer_out_tok = out_handles[peer]
        peer_quads.extend((in_ptr, peer_out_ptr + dst_off, peer_out_tok, shard_bytes))
    try:
        staged_ag_ptr = _prestage_and_agree_gm_peer_args(
            ctx,
            peer_quads,
            caller_stream,
            need_join_on_abort=did_aten_copy,
        )
    except Exception:
        if did_aten_copy and _stage_state is not None:
            _stage_state.joined = True
        _clear_staged_dma_storages(ctx)
        raise
    if ag_peer_ranges:
        _finish_mutation_versions(output, ov_ag_peer, dst_already_bumped=did_aten_copy)
    try:
        if staged_ag_ptr is not None:
            ctx.launch_p2p_multi(bool(pre_sync), in_tok, peer_quads, flush_host_queue=False,
                                 _staged_table_ptr=staged_ag_ptr)
        else:
            ctx.launch_p2p_multi(bool(pre_sync), in_tok, peer_quads, flush_host_queue=False)
        if _stage_state is not None:
            _stage_state.dispatched = True
        work_ag = ctx.record_completion(caller_stream, async_op)
        if _stage_state is not None and not async_op:
            _stage_state.joined = True
    finally:
        _clear_staged_dma_storages(ctx)
    return work_ag


def ccu_reduce_scatter_tensor(
    output: torch.Tensor,
    input: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    async_op: bool = False,
    cache_handles: bool = True,
    *,
    _extra_version_inputs: tuple[object, ...] = (),
    _stage_state: _CollectiveStageState | None = None,
    _injected_err: str | None = None,
    _injected_err_cls: type[Exception] = ValueError,
) -> CcuWork | None:
    """Multi-port ``0-AIV`` hardware atomic ``CcuWriteMemToMemReduce`` ``ReduceScatter`` (``FP16``/``BF16``/``FP32`` ``SUM``)."""
    local_err: str | None = _injected_err
    err_cls: type[Exception] = _injected_err_cls if _injected_err is not None else ValueError
    if local_err is None:
        dst_rs_err, dst_rs_cls = _validate_writable_dst_tensor(output, "ccu_reduce_scatter_tensor output")
        in_rs_err, in_rs_cls = _validate_raw_dma_tensor(input, "ccu_reduce_scatter_tensor input")
        if dst_rs_err is not None:
            local_err, err_cls = dst_rs_err, dst_rs_cls
        elif in_rs_err is not None:
            local_err, err_cls = in_rs_err, in_rs_cls
        elif input.dtype != output.dtype:
            local_err = "input and output dtypes must match"
            err_cls = TypeError
    if local_err is not None and not dist.is_initialized():
        raise err_cls(local_err)
    ctx = CcuContext.get(group)
    kernel = 0
    if local_err is None:
        try:
            kernel, _ = ctx.write_reduce_kernel_for_dtype(input.dtype)
        except Exception as exc:
            local_err = str(exc) or type(exc).__name__
            err_cls = _err_cls_from_exc(exc)
    w = ctx.world_size
    rank = ctx.rank
    if local_err is None and input.numel() != output.numel() * w:
        local_err = "input.numel() must equal output.numel() * world_size"
    if local_err is not None and not dist.is_initialized():
        raise err_cls(local_err)

    shard_bytes = int(output.numel() * output.element_size()) if local_err is None else 0
    rs_dtype_str = str(output.dtype) if local_err is None else ""
    if local_err is None and shard_bytes > 0 and _tensors_byte_overlap(output, input):
        if int(output.data_ptr()) != int(input.data_ptr()) + rank * shard_bytes:
            local_err = "ccu_reduce_scatter_tensor output partially overlaps input outside rank's own shard"
            err_cls = RuntimeError
    if local_err is None and shard_bytes > 0 and int(output.data_ptr()) != int(input.data_ptr()) + rank * shard_bytes:
        rs_self_err = _check_inplace_autograd_copy_safe(output, "ccu_reduce_scatter_tensor output")
        if rs_self_err is not None:
            local_err, err_cls = rs_self_err, RuntimeError
    src_handle_rs: tuple[int, int] | None = None
    caller_stream: object = None
    on_ccu_stream = True
    did_aten_copy = False
    ov_rs: list[tuple[torch.Tensor, int]] = []
    if local_err is None:
        try:
            src_handle_rs = ctx.tensor_ptr_and_token(input)
            ctx.tensor_ptr_and_token(output)
            caller_stream = _get_current_npu_stream()
            sync_fn_rs = getattr(ctx, "sync_entry_stream", None)
            if callable(sync_fn_rs):
                sync_fn_rs(caller_stream)
            _record_dma_tensors_on_ccu_stream(ctx, input, output)
            on_ccu_stream = caller_stream.npu_stream == ctx.ccu_stream.npu_stream  # type: ignore[union-attr]
            ov_rs = _record_overlapping_versions(output, input, *_extra_version_inputs)
            in_view = _detach_tensor(input).view(w, -1)
            if shard_bytes > 0 and int(output.data_ptr()) != int(in_view[rank].data_ptr()):
                if _stage_state is not None:
                    _stage_state.dispatched = True
                with _maybe_ccu_stream_ctx(ctx, on_ccu_stream):
                    output.view(-1).copy_(in_view[rank])
                did_aten_copy = True
                _finish_mutation_versions(output, ov_rs, dst_already_bumped=True)
            _flush_streams_before_agreement(ctx, (not on_ccu_stream or did_aten_copy))
        except Exception as exc:
            local_err = str(exc) or type(exc).__name__
            err_cls = _err_cls_from_exc(exc)
    ex_params = inspect.signature(ctx.exchange_tensor_handles).parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ex_params.values())
    rs_meta = ("reduce_scatter", int(shard_bytes), rs_dtype_str)
    try:
        if "local_err" in ex_params or has_var_kw:
            rs_kw: dict[str, object] = {"local_err": local_err, "err_cls": err_cls}
            if "meta" in ex_params or has_var_kw:
                rs_kw["meta"] = rs_meta
            out_handles = ctx.exchange_tensor_handles(output if local_err is None else None, cache=cache_handles,
                                                      **rs_kw)
        else:
            if local_err is not None:
                raise err_cls(local_err)
            out_handles = ctx.exchange_tensor_handles(output, cache=cache_handles)
    except Exception:
        _join_ccu_stream_on_abort(ctx, caller_stream, did_aten_copy)
        if did_aten_copy and _stage_state is not None:
            _stage_state.joined = True
        _clear_staged_dma_storages(ctx)
        raise
    if _stage_state is not None:
        _stage_state.exchanged = True
    if src_handle_rs is None:
        _clear_staged_dma_storages(ctx)
        raise RuntimeError("ccu_reduce_scatter_tensor missing prepared source handle")
    in_ptr, in_tok = src_handle_rs
    if caller_stream is None:
        caller_stream = _get_current_npu_stream()

    peer_triples: list[int] = []
    for peer in ctx.ordered_peers:
        peer_out_ptr, peer_out_tok = out_handles[peer]
        peer_triples.extend((in_ptr + peer * shard_bytes, peer_out_ptr, peer_out_tok))
    try:
        staged_rs_ptr = _prestage_and_agree_gm_peer_args(
            ctx,
            peer_triples,
            caller_stream,
            need_join_on_abort=did_aten_copy,
        )
    except Exception:
        if did_aten_copy and _stage_state is not None:
            _stage_state.joined = True
        _clear_staged_dma_storages(ctx)
        raise
    if shard_bytes > 0 and not did_aten_copy and bool(ctx.ordered_peers):
        _finish_mutation_versions(output, ov_rs, dst_already_bumped=False)
    try:
        if staged_rs_ptr is not None:
            ctx.launch_write_reduce(kernel, in_tok, shard_bytes, peer_triples, flush_host_queue=False,
                                    _staged_table_ptr=staged_rs_ptr)
        else:
            ctx.launch_write_reduce(kernel, in_tok, shard_bytes, peer_triples, flush_host_queue=False)
        if _stage_state is not None:
            _stage_state.dispatched = True
        work_rs = ctx.record_completion(caller_stream, async_op)
        if _stage_state is not None and not async_op:
            _stage_state.joined = True
    finally:
        _clear_staged_dma_storages(ctx)
    return work_rs


def ccu_all_to_all_reduce(
    output: torch.Tensor,
    peer_inputs: torch.Tensor,
    initialize_from_self: bool = True,
    group: dist.ProcessGroup | None = None,
    async_op: bool = False,
    cache_handles: bool = True,
    *,
    _extra_version_inputs: tuple[object, ...] = (),
    _injected_err: str | None = None,
    _injected_err_cls: type[Exception] = ValueError,
) -> CcuWork | None:
    """Multi-port ``0-AIV`` shared-destination MoE Combine via hardware ``CcuWriteMemToMemReduce``."""
    local_err: str | None = _injected_err
    err_cls: type[Exception] = _injected_err_cls if _injected_err is not None else ValueError
    if local_err is None:
        dst_a2ar_err, dst_a2ar_cls = _validate_writable_dst_tensor(output, "ccu_all_to_all_reduce output")
        in_a2ar_err, in_a2ar_cls = _validate_raw_dma_tensor(peer_inputs, "ccu_all_to_all_reduce peer_inputs")
        if dst_a2ar_err is not None:
            local_err, err_cls = dst_a2ar_err, dst_a2ar_cls
        elif in_a2ar_err is not None:
            local_err, err_cls = in_a2ar_err, in_a2ar_cls
        elif peer_inputs.dtype != output.dtype:
            local_err = f"dtype mismatch: {peer_inputs.dtype} vs {output.dtype}"
            err_cls = TypeError
    if local_err is not None and not dist.is_initialized():
        raise err_cls(local_err)

    ctx = CcuContext.get(group)
    kernel = 0
    if local_err is None:
        try:
            kernel, _ = ctx.write_reduce_kernel_for_dtype(output.dtype)
        except Exception as exc:
            local_err = str(exc) or type(exc).__name__
            err_cls = _err_cls_from_exc(exc)
    w = ctx.world_size
    rank = ctx.rank
    if local_err is None and (peer_inputs.ndim < 1 or peer_inputs.shape[0] != w
                              or peer_inputs[0].numel() != output.numel()):
        local_err = "peer_inputs must have shape [world_size, *output.shape]"
    if local_err is not None and not dist.is_initialized():
        raise err_cls(local_err)

    nbytes = int(output.numel() * output.element_size()) if local_err is None else 0
    a2ar_dtype_str = str(output.dtype) if local_err is None else ""
    if local_err is None and nbytes > 0 and _tensors_byte_overlap(output, peer_inputs):
        if not initialize_from_self or int(output.data_ptr()) != int(peer_inputs[rank].data_ptr()):
            local_err = "ccu_all_to_all_reduce output overlaps peer_inputs outside rank's own shard"
            err_cls = RuntimeError
    if local_err is None and initialize_from_self and nbytes > 0 and int(output.data_ptr()) != int(
            peer_inputs[rank].data_ptr()):
        a2ar_self_err = _check_inplace_autograd_copy_safe(output, "ccu_all_to_all_reduce output")
        if a2ar_self_err is not None:
            local_err, err_cls = a2ar_self_err, RuntimeError
    src_handle_ar: tuple[int, int] | None = None
    caller_stream: object = None
    on_ccu_stream = True
    did_self_init = False
    ov_a2ar: list[tuple[torch.Tensor, int]] = []
    if local_err is None:
        try:
            src_handle_ar = ctx.tensor_ptr_and_token(peer_inputs)
            ctx.tensor_ptr_and_token(output)
            caller_stream = _get_current_npu_stream()
            sync_fn_a2ar = getattr(ctx, "sync_entry_stream", None)
            if callable(sync_fn_a2ar):
                sync_fn_a2ar(caller_stream)
            _record_dma_tensors_on_ccu_stream(ctx, peer_inputs, output)
            on_ccu_stream = caller_stream.npu_stream == ctx.ccu_stream.npu_stream  # type: ignore[union-attr]
            ov_a2ar = _record_overlapping_versions(output, peer_inputs, *_extra_version_inputs)
            if nbytes > 0 and initialize_from_self and int(output.data_ptr()) != int(peer_inputs[rank].data_ptr()):
                with _maybe_ccu_stream_ctx(ctx, on_ccu_stream):
                    output.view(-1).copy_(_detach_tensor(peer_inputs)[rank].view(-1))
                did_self_init = True
                _finish_mutation_versions(output, ov_a2ar, dst_already_bumped=True)
            _flush_streams_before_agreement(ctx, (not on_ccu_stream or did_self_init))
        except Exception as exc:
            local_err = str(exc) or type(exc).__name__
            err_cls = _err_cls_from_exc(exc)
    ex_ar_params = inspect.signature(ctx.exchange_tensor_handles).parameters
    has_var_kw_ar = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ex_ar_params.values())
    ar_kw: dict[str, object] = {}
    if "local_err" in ex_ar_params or has_var_kw_ar:
        ar_kw["local_err"] = local_err
        ar_kw["err_cls"] = err_cls
    elif local_err is not None:
        _clear_staged_dma_storages(ctx)
        raise err_cls(local_err)
    if "meta" in ex_ar_params or has_var_kw_ar:
        ar_kw["meta"] = ("all_to_all_reduce", int(nbytes), a2ar_dtype_str)
    try:
        out_handles = ctx.exchange_tensor_handles(output if local_err is None else None, cache=cache_handles, **ar_kw)
    except Exception:
        _join_ccu_stream_on_abort(ctx, caller_stream, did_self_init)
        _clear_staged_dma_storages(ctx)
        raise
    if src_handle_ar is None:
        _clear_staged_dma_storages(ctx)
        raise RuntimeError("ccu_all_to_all_reduce missing prepared source handle")
    in_ptr, in_tok = src_handle_ar
    if caller_stream is None:
        caller_stream = _get_current_npu_stream()

    peer_triples: list[int] = []
    for peer in ctx.ordered_peers:
        peer_out_ptr, peer_out_tok = out_handles[peer]
        peer_triples.extend((in_ptr + peer * nbytes, peer_out_ptr, peer_out_tok))
    try:
        staged_ar_ptr = _prestage_and_agree_gm_peer_args(
            ctx,
            peer_triples,
            caller_stream,
            need_join_on_abort=did_self_init,
        )
    except Exception:
        _clear_staged_dma_storages(ctx)
        raise
    if nbytes > 0 and not did_self_init and bool(ctx.ordered_peers):
        _finish_mutation_versions(output, ov_a2ar, dst_already_bumped=False)
    try:
        if staged_ar_ptr is not None:
            ctx.launch_write_reduce(kernel, in_tok, nbytes, peer_triples, flush_host_queue=False,
                                    _staged_table_ptr=staged_ar_ptr)
        else:
            ctx.launch_write_reduce(kernel, in_tok, nbytes, peer_triples, flush_host_queue=False)
        res_ar = ctx.record_completion(caller_stream, async_op)
    finally:
        _clear_staged_dma_storages(ctx)
    return res_ar


def ccu_all_reduce(
    output: torch.Tensor,
    input: torch.Tensor,
    group: dist.ProcessGroup | None = None,
    async_op: bool = False,
    cache_handles: bool = True,
    *,
    _injected_err: str | None = None,
    _injected_err_cls: type[Exception] = ValueError,
) -> CcuWork | None:
    """Bandwidth-optimal ``0-AIV`` ``AllReduce`` (``FP16``/``BF16``/``FP32`` ``SUM``) via ``WriteReduce`` RS + AG."""
    local_err: str | None = _injected_err
    err_cls: type[Exception] = _injected_err_cls if _injected_err is not None else ValueError
    if local_err is None:
        dst_ar_err, dst_ar_cls = _validate_writable_dst_tensor(output, "ccu_all_reduce output")
        in_ar_err, in_ar_cls = _validate_raw_dma_tensor(input, "ccu_all_reduce input")
        if dst_ar_err is not None:
            local_err, err_cls = dst_ar_err, dst_ar_cls
        elif in_ar_err is not None:
            local_err, err_cls = in_ar_err, in_ar_cls
        elif input.dtype != output.dtype:
            local_err = "ccu_all_reduce requires matching input and output dtype"
            err_cls = TypeError
        elif input.shape != output.shape:
            local_err = "ccu_all_reduce requires matching input and output shape and dtype"
    if local_err is not None and not dist.is_initialized():
        raise err_cls(local_err)

    ctx = CcuContext.get(group)
    w = ctx.world_size
    rank = ctx.rank
    numel = int(input.numel()) if local_err is None else 0
    ar_dtype_str = str(input.dtype) if local_err is None else ""
    if local_err is None and numel > 0:
        ar_self_err = _check_inplace_autograd_copy_safe(output, "ccu_all_reduce output")
        if ar_self_err is not None:
            local_err, err_cls = ar_self_err, RuntimeError
    shard: torch.Tensor | None = None
    pad_in: torch.Tensor | None = None
    pad_out: torch.Tensor | None = None
    padded = ((numel + w - 1) // w) * w if numel > 0 else 0
    if local_err is None:
        try:
            ctx.write_reduce_kernel_for_dtype(input.dtype)
            if numel > 0:
                _prewarm_cached_kernel(ctx, "_k_p2p_multi", "_build_p2p_multi_kernel", "launch_p2p_multi")
                if _tensors_byte_overlap(output, input) and int(output.data_ptr()) != int(input.data_ptr()):
                    local_err = "ccu_all_reduce output partially overlaps input"
                    err_cls = RuntimeError
                else:
                    ctx.tensor_ptr_and_token(input)
                    ctx.tensor_ptr_and_token(output)
                    if numel % w == 0:
                        shard = ctx.get_workspace("ar_shard", (numel // w, ), input.dtype)
                        ctx.tensor_ptr_and_token(shard)
                    else:
                        pad_in = ctx.get_workspace("ar_pad_in", (padded, ), input.dtype)
                        pad_out = ctx.get_workspace("ar_pad_out", (padded, ), input.dtype)
                        shard = ctx.get_workspace("ar_pad_shard", (padded // w, ), input.dtype)
                        ctx.tensor_ptr_and_token(pad_in)
                        ctx.tensor_ptr_and_token(pad_out)
                        ctx.tensor_ptr_and_token(shard)
        except Exception as exc:
            local_err = str(exc) or type(exc).__name__
            err_cls = _err_cls_from_exc(exc)

    if dist.is_initialized() and callable(getattr(dist, "all_gather_object", None)):
        ar_plans: list[object] = [None] * w
        ar_err_entry = (err_cls.__name__, local_err) if local_err is not None else None
        my_ar_plan = ("__ccu_all_reduce__", numel, ar_dtype_str, ar_err_entry)
        dist.all_gather_object(ar_plans, my_ar_plan, group=ctx.parent_group)
        if local_err is not None:
            raise err_cls(local_err)
        for peer_r, p_item in enumerate(ar_plans):
            if isinstance(p_item, tuple) and len(p_item) == 3 and p_item[0] == "__ccu_err__":
                _, cls_name, msg = p_item
                p_cls = _err_cls_from_name(cls_name)
                raise p_cls(f"Peer rank {peer_r} failed collective validation: {msg}")
        if any(p is not None for p in ar_plans):
            for peer_r, p_item in enumerate(ar_plans):
                if not (isinstance(p_item, tuple) and len(p_item) == 4 and p_item[0] == "__ccu_all_reduce__"):
                    raise ValueError(f"Collective operation mismatch across ranks: rank {rank} called all_reduce, "
                                     f"but peer rank {peer_r} sent incompatible plan {p_item!r}")
                if p_item[3] is not None:
                    p_ev = p_item[3]
                    if isinstance(p_ev, tuple) and len(p_ev) == 2:
                        p_cls = _err_cls_from_name(p_ev[0])
                        raise p_cls(f"Peer rank {peer_r} failed all_reduce validation: {p_ev[1]}")
                    raise ValueError(f"Peer rank {peer_r} failed all_reduce validation: {p_ev}")
            for peer_r, p_item in enumerate(ar_plans):
                assert isinstance(p_item, tuple)
                if (p_item[1], p_item[2]) != (numel, ar_dtype_str):
                    raise ValueError(f"ccu_all_reduce numel/dtype mismatch across ranks: rank {rank} has "
                                     f"{(numel, ar_dtype_str)}, peer rank {peer_r} has {(p_item[1], p_item[2])}")
    elif local_err is not None:
        raise err_cls(local_err)

    if numel == 0:
        return None

    try:
        caller_stream = _get_current_npu_stream()
        ov_ar = _record_overlapping_versions(output, input)
        in_det = _detach_tensor(input)
    except Exception as exc:
        try:
            ccu_reduce_scatter_tensor(
                None,  # type: ignore[arg-type]
                input,
                group=group,
                async_op=False,
                cache_handles=cache_handles,
                _injected_err=(str(exc) or type(exc).__name__),
                _injected_err_cls=_err_cls_from_exc(exc),
            )
        except Exception:
            pass
        raise

    if numel % w == 0:
        assert shard is not None
        rs_state = _CollectiveStageState()
        ag_state = _CollectiveStageState()
        ar_aligned_ok = False
        try:
            try:
                in_flat = in_det.view(-1)
            except Exception as exc:
                try:
                    ccu_reduce_scatter_tensor(
                        None,  # type: ignore[arg-type]
                        shard,
                        group=group,
                        async_op=False,
                        cache_handles=cache_handles,
                        _injected_err=(str(exc) or type(exc).__name__),
                        _injected_err_cls=_err_cls_from_exc(exc),
                    )
                except Exception:
                    pass
                raise
            try:
                ccu_reduce_scatter_tensor(
                    shard,
                    in_flat,
                    group=group,
                    async_op=False,
                    cache_handles=cache_handles,
                    _stage_state=rs_state,
                )
            except Exception as exc:
                if rs_state.exchanged:
                    try:
                        ccu_all_gather_into_tensor(
                            None,  # type: ignore[arg-type]
                            shard,
                            group=group,
                            async_op=False,
                            include_self=True,
                            cache_handles=cache_handles,
                            _injected_err=(str(exc) or type(exc).__name__),
                            _injected_err_cls=_err_cls_from_exc(exc),
                        )
                    except Exception:
                        pass
                raise
            try:
                out_flat = output.view(-1)
            except Exception as exc:
                try:
                    ccu_all_gather_into_tensor(
                        None,  # type: ignore[arg-type]
                        shard,
                        group=group,
                        async_op=False,
                        include_self=True,
                        cache_handles=cache_handles,
                        _injected_err=(str(exc) or type(exc).__name__),
                        _injected_err_cls=_err_cls_from_exc(exc),
                    )
                except Exception:
                    pass
                raise
            work = ccu_all_gather_into_tensor(
                out_flat,
                shard,
                group=group,
                async_op=async_op,
                include_self=True,
                cache_handles=cache_handles,
                _extra_version_inputs=(input, ),
                _stage_state=ag_state,
            )
            _finish_mutation_versions(output, ov_ar, dst_already_bumped=True)
            ar_aligned_ok = True
            return work
        finally:
            shard_on_ccu = ((rs_state.dispatched and not rs_state.joined)
                            or (ag_state.dispatched and not ag_state.joined))
            ar_ws_pairs: list[tuple[torch.Tensor, object]] = []
            if rs_state.exchanged or rs_state.dispatched or ag_state.exchanged or ag_state.dispatched:
                ar_ws_pairs.append((shard, ctx.ccu_stream if shard_on_ccu else caller_stream))
            _cleanup_workspaces(ctx, ar_ws_pairs, has_primary_exc=not ar_aligned_ok)

    assert pad_in is not None and pad_out is not None and shard is not None
    pad_in_used = False
    rs_pad_state = _CollectiveStageState()
    ag_pad_state = _CollectiveStageState()
    ar_pad_ok = False
    try:
        try:
            pad_in_used = True
            with torch.no_grad():
                pad_in[:numel].copy_(in_det.view(-1))
                pad_in[numel:].zero_()
        except Exception as exc:
            try:
                ccu_reduce_scatter_tensor(
                    None,  # type: ignore[arg-type]
                    pad_in,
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
            ccu_reduce_scatter_tensor(
                shard,
                pad_in,
                group=group,
                async_op=False,
                cache_handles=True,
                _stage_state=rs_pad_state,
            )
        except Exception as exc:
            if rs_pad_state.exchanged:
                try:
                    ccu_all_gather_into_tensor(
                        None,  # type: ignore[arg-type]
                        shard,
                        group=group,
                        async_op=False,
                        include_self=True,
                        cache_handles=True,
                        _injected_err=(str(exc) or type(exc).__name__),
                        _injected_err_cls=_err_cls_from_exc(exc),
                    )
                except Exception:
                    pass
            raise
        ccu_all_gather_into_tensor(
            pad_out,
            shard,
            group=group,
            async_op=False,
            include_self=True,
            cache_handles=True,
            _stage_state=ag_pad_state,
        )
        output.view(-1).copy_(_detach_tensor(pad_out)[:numel])
        _finish_mutation_versions(output, ov_ar, dst_already_bumped=True)
        ar_pad_ok = True
    finally:
        rs_pad_unjoined = rs_pad_state.dispatched and not rs_pad_state.joined
        ag_pad_unjoined = ag_pad_state.dispatched and not ag_pad_state.joined
        pad_ws_pairs: list[tuple[torch.Tensor, object]] = []
        if pad_in_used or rs_pad_state.dispatched:
            pad_ws_pairs.append((pad_in, ctx.ccu_stream if rs_pad_unjoined else caller_stream))
        if ag_pad_state.exchanged or ag_pad_state.dispatched:
            pad_ws_pairs.append((pad_out, ctx.ccu_stream if ag_pad_unjoined else caller_stream))
        if rs_pad_state.exchanged or rs_pad_state.dispatched or ag_pad_state.exchanged or ag_pad_state.dispatched:
            pad_ws_pairs.append((shard, ctx.ccu_stream if (rs_pad_unjoined or ag_pad_unjoined) else caller_stream))
        _cleanup_workspaces(ctx, pad_ws_pairs, has_primary_exc=not ar_pad_ok)
    if async_op:
        _record_dma_tensors_on_ccu_stream(SimpleNamespace_s := type("_S", (), {"ccu_stream": caller_stream})(), output)
        ev, ptr = ctx._acquire_event_pair()
        ev.record(caller_stream)
        work_pad = ctx._make_work(ev, ptr)
        if caller_stream is not None:
            work_pad._wait_streams.append(caller_stream)
        return work_pad
    return None
