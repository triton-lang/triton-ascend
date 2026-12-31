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
"""Per-ProcessGroup Ascend A5 IO-Die CCU context and pre-registered multi-port kernels."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
import hashlib
import inspect
from typing import Any, Callable
import uuid
import weakref
import torch
import torch.distributed as dist

from ._ext import load_ccu_ext
from .program import (
    CCU_COND_EQ,
    CCU_COND_NE,
    CCU_DTYPE_BF16,
    CCU_DTYPE_FP16,
    CCU_DTYPE_FP32,
    CCU_NOTIFY_DONE,
    CCU_NOTIFY_P2P_READY,
    CCU_NOTIFY_REDUCE_READY,
    CCU_REDUCE_SUM,
    CcuProgramBuilder,
    register_ccu_program,
)


class _CcuWorkLeaseToken:
    """Weakref-able ownership token shared across shallow copies of a ``CcuWork`` handle."""

    __slots__ = ("__weakref__", )


def _fire_ccu_work_release(lease_box: list[Any]) -> None:
    cb = lease_box[0]
    lease_box[0] = None
    wait_streams = tuple(lease_box[1])
    retained = tuple(lease_box[2])
    lease_box[2].clear()
    if cb is not None:
        try:
            cb(wait_streams, retained)
        except TypeError:
            try:
                cb(wait_streams)
            except TypeError:
                try:
                    cb()
                except Exception:
                    pass
            except Exception:
                pass
        except Exception:
            pass


class CcuWork:
    """Stream-ordered work handle for asynchronous IO-Die CCU operations.

    Owns its underlying ``torch.npu.Event`` (and any external/DLPack backing storages)
    across all shallow copies for the full lifetime of the ``CcuWork`` handle so
    holding or copying a work handle across ``> 64`` subsequent submissions never
    recycles an active event prematurely or frees external DMA memory early.
    """

    def __init__(
            self,
            ccu_stream: Any,
            event: Any,
            *,
            release_cb: Callable[..., None] | None = None,
            status_check_cb: Callable[[], None] | None = None,
            retained_refs: Sequence[Any] = (),
    ):
        self.ccu_stream = ccu_stream
        self.event = event
        self._status_check_cb = status_check_cb
        self._wait_streams: list[Any] = []
        self._lease_box: list[Any] = [release_cb, self._wait_streams, list(retained_refs)]
        self._lease_token = _CcuWorkLeaseToken()
        weakref.finalize(self._lease_token, _fire_ccu_work_release, self._lease_box)

    @property
    def _release_cb(self) -> Callable[..., None] | None:
        return self._lease_box[0]

    @_release_cb.setter
    def _release_cb(self, cb: Callable[..., None] | None) -> None:
        self._lease_box[0] = cb

    def _retain_dma_refs(self, refs: Sequence[Any]) -> None:
        if refs:
            existing = {id(x) for x in self._lease_box[2]}
            for ref in refs:
                if ref is not None and id(ref) not in existing:
                    existing.add(id(ref))
                    self._lease_box[2].append(ref)

    def wait(self, stream: Any = None) -> None:
        """Make ``stream`` (default: current NPU stream) wait for CCU completion without CPU blocking."""
        if not hasattr(torch, "npu"):
            import torch_npu  # noqa: F401
        target = torch.npu.current_stream() if stream is None else stream
        if target is not None and not any(s is target for s in self._wait_streams):
            self._wait_streams.append(target)
        target.wait_event(self.event)

    def synchronize(self) -> None:
        """Block host CPU until this CCU operation completes and surface any device-side mailbox error."""
        self.event.synchronize()
        self._lease_box[2].clear()
        if self._status_check_cb is not None:
            self._status_check_cb()


class CcuContext:
    """Manages IO-Die CCU UBC_CTP channels, stream thread, token cache, and reusable kernels.

    Operates strictly over ``libhcomm.so`` + ordinary ``torch.npu`` tensors with
    **zero dependency on aclshmem or UB_MEM**, across single-node and multi-node
    Unified Bus (``UBC_CTP``) SuperPoD domains of arbitrary ``world_size >= 2``.
    """

    _INSTANCES: dict[int, "CcuContext"] = {}
    _PROG_COUNTER: int = 0
    _NEXT_CTX_UID: int = 0
    # Inline SQE scalar-arg fast path threshold (keeps per-kernel XN register usage
    # well under the 256-register CCU limit; larger groups automatically stage
    # per-peer descriptors in NPU GM with O(1) CCU registers).
    _MAX_INLINE_PEERS: int = 31
    # Up to 4 x 16-bit CcuEvent handles = 64 concurrent in-flight UB DMAs per wave
    # (saturating all 18 x4 physical UB 2.0 ports while bounding CKE usage to <= 4).
    _MAX_EVENTS_PER_WAVE: int = 4

    @staticmethod
    def create_subgroup(
        ranks: list[int] | tuple[int, ...],
        *,
        use_local_synchronization: bool = False,
    ) -> dist.ProcessGroup | None:
        """Create an HCCL sub-ProcessGroup pre-configured with ``hccl_op_expansion_mode=6`` (IO-Die CCU).

        When ``use_local_synchronization=False`` (default), call collectively across all ranks
        in ``dist.group.WORLD`` during setup; thereafter, subset member ranks may call CCU ops
        with ``group=sub_pg`` independently without non-member ranks participating. When
        ``use_local_synchronization=True`` and supported by PyTorch, only ranks in ``ranks``
        need to call ``create_subgroup``.
        """
        import torch_npu

        if not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before creating a CCU subgroup")
        rank_list = [int(r) for r in ranks]
        ng_params = inspect.signature(dist.new_group).parameters
        supports_sort_ranks = ("sort_ranks" in ng_params
                               or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ng_params.values()))
        is_reordered = rank_list != sorted(rank_list)
        if is_reordered and not supports_sort_ranks:
            raise ValueError(
                "Non-ascending subgroup rank order requires PyTorch dist.new_group(..., sort_ranks=False) support")
        pg_opts = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        pg_opts.hccl_config = {"hccl_op_expansion_mode": 6}
        kwargs: dict[str, Any] = {
            "ranks": rank_list,
            "backend": "hccl",
            "pg_options": pg_opts,
        }
        if is_reordered:
            kwargs["sort_ranks"] = False
        if use_local_synchronization and ("use_local_synchronization" in ng_params
                                          or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ng_params.values())):
            kwargs["use_local_synchronization"] = True
        c10d = getattr(dist, "distributed_c10d", None) if kwargs.get("use_local_synchronization") else None
        orig_pg_name_fn = getattr(c10d, "_process_group_name", None) if c10d is not None else None
        if c10d is not None and callable(orig_pg_name_fn):
            world_obj = getattr(c10d, "_world", None)
            saved_gc = getattr(world_obj, "group_count", None) if world_obj is not None else None
            ranks_key = tuple(rank_list) if is_reordered else tuple(sorted(rank_list))

            def _local_subgroup_name(*_args, **_kwargs):
                counts = getattr(world_obj, "_ccu_local_pg_counts", None) if world_obj is not None else None
                if counts is None:
                    counts = {}
                    if world_obj is not None:
                        try:
                            setattr(world_obj, "_ccu_local_pg_counts", counts)
                        except AttributeError:
                            pass
                seq = counts.get(ranks_key, 0)
                counts[ranks_key] = seq + 1
                tag = f"ccu_local_sub_{'_'.join(map(str, ranks_key))}_{seq}"
                return hashlib.sha1(tag.encode("utf-8")).hexdigest()

            c10d._process_group_name = _local_subgroup_name
            try:
                pg = dist.new_group(**kwargs)
            finally:
                c10d._process_group_name = orig_pg_name_fn
                if world_obj is not None and saved_gc is not None:
                    world_obj.group_count = saved_gc
        else:
            pg = dist.new_group(**kwargs)
        if pg is not None and pg is not dist.GroupMember.NON_GROUP_MEMBER:
            try:
                setattr(pg, "_ccu_expansion_configured", True)
            except AttributeError:
                pass
        return pg

    def __init__(
        self,
        group: dist.ProcessGroup | None = None,
        notify_slots: int = 8,
        *,
        max_inline_peers: int | None = None,
        max_events_per_wave: int | None = None,
    ):
        import torch_npu

        if not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before creating CcuContext")
        self.parent_group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        if self.world_size < 2:
            raise ValueError(f"CcuContext requires world_size >= 2, got {self.world_size}")

        self.n_peers = self.world_size - 1
        self._max_inline_peers = (self._MAX_INLINE_PEERS if max_inline_peers is None else int(max_inline_peers))
        self._max_events_per_wave = (self._MAX_EVENTS_PER_WAVE
                                     if max_events_per_wave is None else int(max_events_per_wave))
        if self._max_events_per_wave < 1 or self._max_events_per_wave > 16:
            raise ValueError(f"max_events_per_wave must be in [1, 16], got {self._max_events_per_wave}")
        self._use_gm_peer_args = self.n_peers > self._max_inline_peers
        self.ordered_peers = [(self.rank + d) % self.world_size for d in range(1, self.world_size)]
        self._hccl_rank = self.rank
        self._hccl_ordered_peers = list(self.ordered_peers)
        self.device_index = int(torch.npu.current_device())
        self.device = torch.device(f"npu:{self.device_index}")
        # In torch_npu (THNPModule_getCurrentRawStream -> c10_npu::getCurrentNPUStream),
        # querying the raw stream drains torch_npu's async host OpCommand ring buffer
        # (EmptyTaskQueue) before returning the aclrtStream handle (unlike NoWait).
        self._flush_host_task_queue = getattr(torch_npu._C, "_npu_getCurrentRawStream", None)
        CcuContext._NEXT_CTX_UID += 1
        self._ctx_uid = CcuContext._NEXT_CTX_UID
        self._cache_generation = 0
        self.ext = load_ccu_ext()
        self._has_c_record_event = bool(getattr(self.ext, "has_record_event", lambda: False)())

        is_sub_group = group is not None and group is not dist.group.WORLD
        reused_existing_pg = False
        if is_sub_group:
            # First check whether `group` exposes an NPU HCCL backend before issuing any NPU collective
            # on `group`, so CPU-only (`gloo`) parent subgroups fall through cleanly to HCCL creation.
            has_npu_hccl_backend = False
            if hasattr(group, "_get_backend"):
                try:
                    cand_backend = group._get_backend(torch.device("npu"))
                    has_npu_hccl_backend = hasattr(cand_backend, "get_hccl_comm")
                except Exception:
                    has_npu_hccl_backend = False
            if has_npu_hccl_backend:
                # Try reusing `group` directly using strictly intra-group synchronization so non-member
                # world ranks never block in a world-wide `dist.new_group`. All subgroup ranks must
                # collectively agree before reusing `group` so a device-local `query_ccu_ins` failure
                # never splits communicator creation.
                dummy = torch.zeros(1, dtype=torch.int32, device=self.device)
                dist.all_reduce(dummy, group=group)
                torch.npu.synchronize()
                cand_comm = 0
                cand_ins = 0
                local_ok = False
                try:
                    cand_comm = int(group._get_backend(torch.device("npu")).get_hccl_comm(self.device_index))
                    cand_ins = int(self.ext.query_ccu_ins(cand_comm))
                    local_ok = True
                except Exception:
                    local_ok = False
                agree = torch.zeros(1, dtype=torch.int32, device=self.device)
                if local_ok and hasattr(agree, "fill_"):
                    agree.fill_(1)
                dist.all_reduce(agree, group=group)
                torch.npu.synchronize()
                agreed_count = int(agree.item()) if hasattr(agree, "item") else int(agree)
                if local_ok and agreed_count == self.world_size:
                    self.ccu_pg = group
                    self.hccl_comm = cand_comm
                    self.ins_handle = cand_ins
                    reused_existing_pg = True

        if not reused_existing_pg:
            pg_opts = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
            pg_opts.hccl_config = {"hccl_op_expansion_mode": 6}
            if not is_sub_group:
                ranks = list(range(self.world_size))
                self.ccu_pg = dist.new_group(ranks=ranks, backend="hccl", pg_options=pg_opts)
            else:
                ranks = [int(r) for r in dist.get_process_group_ranks(group)]
                is_reordered = ranks != sorted(ranks)
                ng_params = inspect.signature(dist.new_group).parameters
                supports_local_sync = ("use_local_synchronization" in ng_params
                                       or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ng_params.values()))
                supports_sort_ranks = ("sort_ranks" in ng_params
                                       or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ng_params.values()))
                ng_extra_kwargs: dict[str, Any] = {"use_local_synchronization": True}
                if is_reordered and supports_sort_ranks:
                    ng_extra_kwargs["sort_ranks"] = False
                if supports_local_sync:
                    c10d = getattr(dist, "distributed_c10d", None)
                    pg_cls = getattr(dist, "ProcessGroup", None)
                    orig_pg_name_fn = getattr(c10d, "_process_group_name", None) if c10d is not None else None
                    agreed_pg_name: str | None = None
                    if (isinstance(pg_cls, type) and isinstance(group, pg_cls) and callable(orig_pg_name_fn)
                            and callable(getattr(dist, "all_gather_object", None))):
                        # PyTorch <= 2.7 salts `use_local_synchronization=True` subgroup names with
                        # `len(_world.pg_names)`, which diverges across ranks after an earlier asymmetric
                        # subgroup (e.g. `[0, 2]` followed by `[0, 1]`). Agree on one shared name across `group`.
                        cand_name = (f"ccu_sub_{'_'.join(map(str, ranks))}_{uuid.uuid4().hex}"
                                     if self.rank == 0 else None)
                        gathered_names: list[str | None] = [None] * self.world_size
                        dist.all_gather_object(gathered_names, cand_name, group=group)
                        agreed_pg_name = gathered_names[0]
                    if agreed_pg_name is not None and c10d is not None and callable(orig_pg_name_fn):
                        world_obj = getattr(c10d, "_world", None)
                        saved_gc = getattr(world_obj, "group_count", None) if world_obj is not None else None

                        def _agreed_process_group_name(*_args, **_kwargs):
                            return agreed_pg_name

                        c10d._process_group_name = _agreed_process_group_name
                        try:
                            self.ccu_pg = dist.new_group(
                                ranks=ranks,
                                backend="hccl",
                                pg_options=pg_opts,
                                **ng_extra_kwargs,
                            )
                        finally:
                            c10d._process_group_name = orig_pg_name_fn
                            if world_obj is not None and saved_gc is not None:
                                world_obj.group_count = saved_gc
                    else:
                        world_obj = getattr(c10d, "_world", None) if c10d is not None else None
                        saved_gc = getattr(world_obj, "group_count", None) if world_obj is not None else None
                        try:
                            self.ccu_pg = dist.new_group(
                                ranks=ranks,
                                backend="hccl",
                                pg_options=pg_opts,
                                **ng_extra_kwargs,
                            )
                        finally:
                            if world_obj is not None and saved_gc is not None:
                                world_obj.group_count = saved_gc
                    # Preserve parent group rank ordering even on PyTorch <= 2.7 where `dist.new_group`
                    # always sorts `ranks` inside `self.ccu_pg` / `self.hccl_comm`.
                    ccu_ranks: list[int] | None = None
                    if self.ccu_pg is not None and callable(getattr(dist, "get_process_group_ranks", None)):
                        try:
                            cand_ccu_ranks = [int(r) for r in dist.get_process_group_ranks(self.ccu_pg)]
                            if len(cand_ccu_ranks) == self.world_size and set(cand_ccu_ranks) == set(ranks):
                                ccu_ranks = cand_ccu_ranks
                        except Exception:
                            ccu_ranks = None
                    if ccu_ranks is None:
                        ccu_ranks = list(ranks) if (is_reordered and supports_sort_ranks) else sorted(ranks)
                    if ccu_ranks != ranks:
                        rank_map = [ccu_ranks.index(g_r) for g_r in ranks]
                        self._hccl_rank = rank_map[self.rank]
                        self._hccl_ordered_peers = [rank_map[p] for p in self.ordered_peers]
                else:
                    raise RuntimeError(
                        "Subgroup passed to CcuContext does not have hccl_op_expansion_mode=6 enabled "
                        "and PyTorch dist.new_group lacks use_local_synchronization; create the subgroup "
                        "collectively at setup time via CcuContext.create_subgroup(ranks).")

            dummy = torch.zeros(1, dtype=torch.int32, device=self.device)
            dist.all_reduce(dummy, group=self.ccu_pg)
            torch.npu.synchronize()
            self.hccl_comm = int(self.ccu_pg._get_backend(torch.device("npu")).get_hccl_comm(self.device_index))
            self.ins_handle = int(self.ext.query_ccu_ins(self.hccl_comm))

        self.ccu_stream = torch.npu.Stream(device=self.device)
        self._ccu_stream_ptr = int(self.ccu_stream.npu_stream)
        self._entry_event = torch.npu.Event()
        self._sync_done_event = torch.npu.Event()

        # Lifetime-managed completion event pool: events stay exclusively owned by
        # their CcuWork until the CcuWork is garbage-collected AND hardware finishes.
        init_events = [torch.npu.Event() for _ in range(64)]
        for _ev in init_events:
            _ev.record(self.ccu_stream)
        self.ccu_stream.synchronize()
        self._free_events: list[tuple[Any, int]] = [(_ev, int(_ev.npu_event)) for _ev in init_events]
        self._pending_event_recycle: list[tuple[Any, ...]] = []
        self._staged_dma_storages: list[Any] = []
        self._sync_inflight_storages: tuple[Any, ...] = ()
        self._events_since_flush = 0

        self.thread_handle = int(self.ext.acquire_thread(self.hccl_comm, self._ccu_stream_ptr, int(notify_slots)))
        self.channels = tuple(
            int(c) for c in self.ext.acquire_ubc_channels(self.hccl_comm, self._hccl_rank, self._hccl_ordered_peers,
                                                          int(notify_slots), 0))
        self._notify_slots = int(notify_slots)
        self._channel_lanes: list[tuple[int, ...]] = [self.channels]

        self._named_buffers: dict[str, Any] = {}
        self._workspaces: dict[tuple, torch.Tensor] = {}
        # Ring of pinned-host + GM peer-argument staging buffers used when n_peers > _max_inline_peers
        # (guarded by per-slot copy-completion events so CPU never overwrites an unread slot).
        self._gm_arg_ring_size = 16
        self._gm_arg_ring_idx = 0
        self._gm_peer_arg_buf: torch.Tensor | None = None
        self._host_peer_arg_buf: torch.Tensor | None = None
        self._gm_arg_copy_events: list[Any] = []
        self._gm_arg_slot_busy: list[bool] = []
        if self._use_gm_peer_args:
            with torch.inference_mode(False):
                self._gm_peer_arg_buf = torch.empty(
                    (self._gm_arg_ring_size, self.n_peers * 4),
                    dtype=torch.int64,
                    device=self.device,
                )
                self._host_peer_arg_buf = torch.empty(
                    (self._gm_arg_ring_size, self.n_peers * 4),
                    dtype=torch.int64,
                    pin_memory=True,
                )
            self._gm_arg_copy_events = [torch.npu.Event() for _ in range(self._gm_arg_ring_size)]
            self._gm_arg_slot_busy = [False] * self._gm_arg_ring_size

    @cached_property
    def _k_p2p_multi(self) -> int:
        return self._build_p2p_multi_kernel()

    @cached_property
    def _k_gm_a2av(self) -> int:
        return self._build_gm_desc_a2av_kernel()

    @cached_property
    def _k_reduce_fp16(self) -> int:
        return self._build_write_reduce_kernel(CCU_DTYPE_FP16, "fp16")

    @cached_property
    def _k_reduce_bf16(self) -> int:
        return self._build_write_reduce_kernel(CCU_DTYPE_BF16, "bf16")

    @cached_property
    def _k_reduce_fp32(self) -> int:
        return self._build_write_reduce_kernel(CCU_DTYPE_FP32, "fp32")

    @cached_property
    def _k_barrier(self) -> int:
        return self._build_barrier_kernel()

    @classmethod
    def get(cls, group: dist.ProcessGroup | None = None) -> "CcuContext":
        """Return (or lazily create) the singleton ``CcuContext`` for ``group``."""
        key = 0 if (group is None or group is dist.group.WORLD) else id(group)
        ctx = cls._INSTANCES.get(key)
        if ctx is None:
            ctx = cls(group=group)
            cls._INSTANCES[key] = ctx
        return ctx

    @classmethod
    def from_process_group(cls, group: dist.ProcessGroup | None = None) -> "CcuContext":
        return cls.get(group=group)

    def _unique_prog_name(self, base: str) -> str:
        CcuContext._PROG_COUNTER += 1
        return f"ta_ccu_{base}_r{self.rank}_{CcuContext._PROG_COUNTER}"

    def _build_barrier_kernel(self) -> int:
        chs = self.channels

        def _build(b: CcuProgramBuilder):
            b.barrier_all(chs, slot=CCU_NOTIFY_DONE)

        return self.register_program("barrier_only", _build)

    def _drain_stream_host_queue(self, target_stream: Any = None) -> None:
        flush_fn = getattr(self, "_flush_host_task_queue", None)
        if flush_fn is None:
            return
        if target_stream is None:
            flush_fn(self.device_index)
            return
        npu_mod = getattr(torch, "npu", None)
        stream_fn = getattr(npu_mod, "stream", None)
        stream_cls = getattr(npu_mod, "Stream", None)
        if callable(stream_fn) and (stream_cls is None or isinstance(target_stream, stream_cls)):
            with stream_fn(target_stream):
                flush_fn(self.device_index)
        else:
            flush_fn(self.device_index)

    def _reclaim_completed_events(self) -> None:
        sync_in = getattr(self, "_sync_inflight_storages", None)
        if sync_in:
            sync_ev = getattr(self, "_sync_done_event", None)
            q_fn = getattr(sync_ev, "query", None)
            if not callable(q_fn) or q_fn():
                self._sync_inflight_storages = ()
        if not self._pending_event_recycle:
            return
        # Drain pending host-queued `aclrtStreamWaitEvent` tasks across both the active host queue
        # and every consumer stream that queued `work.wait(stream)` (supporting `PER_STREAM_QUEUE=1`)
        # before recycling any event handle for synchronous C++ `aclrtRecordEvent` reuse.
        if getattr(self, "_flush_host_task_queue", None) is not None:
            seen_streams: set[int] = set()
            npu_mod = getattr(torch, "npu", None)
            is_avail_fn = getattr(npu_mod, "is_available", None)
            npu_ready = True
            if callable(is_avail_fn):
                try:
                    npu_ready = bool(is_avail_fn())
                except Exception:
                    npu_ready = False
            cur_fn = getattr(npu_mod, "current_stream", None) if npu_ready else None
            try:
                cur_s = cur_fn() if callable(cur_fn) else None
            except Exception:
                cur_s = None
            self._drain_stream_host_queue(None)
            if cur_s is not None:
                seen_streams.add(id(cur_s))
            ccu_s = getattr(self, "ccu_stream", None)
            if ccu_s is not None and id(ccu_s) not in seen_streams:
                seen_streams.add(id(ccu_s))
                self._drain_stream_host_queue(ccu_s)
            for item in self._pending_event_recycle:
                wait_streams = item[2] if len(item) > 2 else ()
                for ws in wait_streams:
                    if ws is not None and id(ws) not in seen_streams:
                        seen_streams.add(id(ws))
                        self._drain_stream_host_queue(ws)
        self._events_since_flush = 0
        newly_free: list[tuple[Any, int]] = []
        still_busy: list[tuple[Any, ...]] = []
        for item in self._pending_event_recycle:
            ev, ptr = item[0], item[1]
            wait_streams = item[2] if len(item) > 2 else ()
            retained = item[3] if len(item) > 3 else ()
            p = ptr or int(getattr(ev, "npu_event", 0) or 0)
            if ev.query():
                newly_free.append((ev, p))
            else:
                still_busy.append((ev, p, wait_streams, retained) if retained else (ev, p, wait_streams))
        self._free_events.extend(newly_free)
        self._pending_event_recycle = still_busy

    def _acquire_event_pair(self) -> tuple[Any, int]:
        if self._free_events:
            return self._free_events.pop()
        self._reclaim_completed_events()
        if self._free_events:
            return self._free_events.pop()
        ev = torch.npu.Event()
        return ev, int(getattr(ev, "npu_event", 0) or 0)

    def _pop_staged_dma_storages(self) -> tuple[Any, ...]:
        staged = getattr(self, "_staged_dma_storages", None)
        if not isinstance(staged, list) or not staged:
            return ()
        out = tuple(staged)
        staged.clear()
        return out

    def _make_work(self, ev: Any, ev_ptr: int = 0, status_check_cb: Callable[[], None] | None = None) -> CcuWork:

        def _release(wait_streams: tuple[Any, ...] = (), retained: tuple[Any, ...] = ()) -> None:
            p = ev_ptr or int(getattr(ev, "npu_event", 0) or 0)
            entry: tuple[Any, ...] = (ev, p, wait_streams, retained) if retained else (ev, p, wait_streams)
            self._pending_event_recycle.append(entry)

        return CcuWork(self.ccu_stream, ev, release_cb=_release, status_check_cb=status_check_cb)

    def next_async_event(self) -> Any:
        ev, ptr = self._acquire_event_pair()
        self._pending_event_recycle.append((ev, ptr))
        return ev

    def launch_barrier(self, flush_host_queue: bool = False) -> CcuWork:
        """Enqueue a lightweight inter-rank CCU notify barrier on ``ccu_stream`` and return ``CcuWork``."""
        if not flush_host_queue:
            return self.launch_and_record(self._k_barrier, ())
        self.launch(self._k_barrier, (), flush_host_queue=True)
        ev, ptr = self._acquire_event_pair()
        ev.record(self.ccu_stream)
        return self._make_work(ev, ptr)

    def register_program(self, base_name: str, build_fn) -> int:
        return register_ccu_program(self.ins_handle, self._unique_prog_name(base_name), build_fn, ext=self.ext)

    def get_channel_lanes(self, num_lanes: int = 1) -> tuple[tuple[int, ...], ...]:
        """Return ``num_lanes`` ``UBC_CTP`` channel tuples across ``ordered_peers``."""
        while len(self._channel_lanes) < int(num_lanes):
            lane_idx = len(self._channel_lanes)
            if self.n_peers > 0:
                hccl_rk = getattr(self, "_hccl_rank", self.rank)
                hccl_peers = getattr(self, "_hccl_ordered_peers", self.ordered_peers)
                chs = tuple(
                    int(c) for c in self.ext.acquire_ubc_channels(self.hccl_comm, hccl_rk, hccl_peers,
                                                                  self._notify_slots, lane_idx))
            else:
                chs = ()
            self._channel_lanes.append(chs)
        return tuple(self._channel_lanes[:int(num_lanes)])

    def launch_and_record(
        self,
        kernel_handle: int,
        args: list[int] | tuple[int, ...],
        *,
        status_check_cb: Callable[[], None] | None = None,
    ) -> CcuWork:
        """Launch a CCU kernel and record completion on ``ccu_stream`` (falling back cleanly if C++ record unavailable)."""
        flush_fn_lr = getattr(self, "_flush_host_task_queue", None)
        self._events_since_flush = (int(getattr(self, "_events_since_flush", 0)) + 1) & 63
        if self._events_since_flush == 0 and flush_fn_lr is not None:
            flush_fn_lr(self.device_index)
        ev, ev_ptr = self._acquire_event_pair()
        has_rec = bool(getattr(self.ext, "has_record_event", lambda: self._has_c_record_event)())
        if ev_ptr and has_rec:
            try:
                recorded = bool(
                    self.ext.launch(self.thread_handle, int(kernel_handle), args, ev_ptr, self._ccu_stream_ptr))
            except Exception as exc:
                if bool(getattr(exc, "_ccu_launched", False)) or "aclrtRecordEvent" in str(exc):
                    setattr(exc, "_ccu_launched", True)
                else:
                    free_ev = getattr(self, "_free_events", None)
                    if isinstance(free_ev, list):
                        free_ev.append((ev, ev_ptr))
                raise
            if not recorded:
                try:
                    if flush_fn_lr is not None:
                        flush_fn_lr(self.device_index)
                    ev.record(self.ccu_stream)
                except Exception as exc:
                    setattr(exc, "_ccu_launched", True)
                    raise
        else:
            try:
                self.launch(kernel_handle, args, flush_host_queue=True)
            except Exception:
                free_ev = getattr(self, "_free_events", None)
                if isinstance(free_ev, list):
                    free_ev.append((ev, ev_ptr))
                raise
            try:
                ev.record(self.ccu_stream)
            except Exception as exc:
                setattr(exc, "_ccu_launched", True)
                raise
        staged = self._pop_staged_dma_storages()
        try:
            work = self._make_work(ev, ev_ptr, status_check_cb=status_check_cb)
        except Exception as exc:
            pend = getattr(self, "_pending_event_recycle", None)
            if isinstance(pend, list):
                pend.append((ev, ev_ptr, (), staged) if staged else (ev, ev_ptr, ()))
            setattr(exc, "_ccu_launched", True)
            raise
        if staged and isinstance(work, CcuWork):
            work._retain_dma_refs(staged)
        return work

    def sync_entry_stream(self, caller_stream: Any) -> None:
        if caller_stream.npu_stream != self.ccu_stream.npu_stream:
            ev = getattr(self, "_entry_event", None)
            if ev is None:
                ev = torch.npu.Event()
                self._entry_event = ev
            ev.record(caller_stream)
            self.ccu_stream.wait_event(ev)

    def record_completion(self, caller_stream: Any, async_op: bool) -> CcuWork | None:
        staged = self._pop_staged_dma_storages()
        if async_op:
            ev, ptr = self._acquire_event_pair()
            ev.record(self.ccu_stream)
            work = self._make_work(ev, ptr)
            if staged and isinstance(work, CcuWork):
                work._retain_dma_refs(staged)
            return work
        prev_sync = getattr(self, "_sync_inflight_storages", None)
        sync_ev = getattr(self, "_sync_done_event", None)
        q_fn = getattr(sync_ev, "query", None)
        if prev_sync:
            if (callable(q_fn) and not q_fn() and isinstance(getattr(self, "_pending_event_recycle", None), list)
                    and callable(getattr(self, "_acquire_event_pair", None))):
                ev_pin, ptr_pin = self._acquire_event_pair()
                ev_pin.record(self.ccu_stream)
                self._pending_event_recycle.append((ev_pin, ptr_pin, (), prev_sync))
            self._sync_inflight_storages = ()
        if caller_stream.npu_stream != self.ccu_stream.npu_stream:
            self._sync_done_event.record(self.ccu_stream)
            caller_stream.wait_event(self._sync_done_event)
            if staged and callable(q_fn):
                self._sync_inflight_storages = staged
        elif staged and sync_ev is not None and callable(q_fn):
            sync_ev.record(self.ccu_stream)
            self._sync_inflight_storages = staged
        return None

    def launch(self, kernel_handle: int, args: list[int] | tuple[int, ...], flush_host_queue: bool = True) -> None:
        flush_fn_l = getattr(self, "_flush_host_task_queue", None)
        if flush_host_queue and flush_fn_l is not None:
            flush_fn_l(self.device_index)
            npu_mod = getattr(torch, "npu", None)
            stream_ctx = getattr(npu_mod, "stream", None)
            if callable(stream_ctx) and getattr(self, "ccu_stream", None) is not None:
                with stream_ctx(self.ccu_stream):
                    flush_fn_l(self.device_index)
        self.ext.launch(self.thread_handle, int(kernel_handle), args)

    def _context_cache_key(self) -> int:
        uid = getattr(self, "_ctx_uid", None)
        return int(uid) if uid is not None else id(self)

    def tensor_ptr_and_token(self, tensor: torch.Tensor) -> tuple[int, int]:
        if not tensor.is_npu:
            raise TypeError("CCU requires NPU tensors")
        ptr = int(tensor.data_ptr())
        ctx_key = self._context_cache_key()
        tok_map = getattr(tensor, "_ccu_ctx_local_tok", None)
        if isinstance(tok_map, dict):
            cached_tok = tok_map.get(ctx_key)
            if cached_tok is not None and cached_tok[0] == ptr and cached_tok[1] == self._cache_generation:
                return ptr, cached_tok[2]
        storage = tensor.untyped_storage()
        base_ptr = int(storage.data_ptr())
        total_bytes = int(storage.nbytes())
        if total_bytes == 0:
            return ptr, 0
        tok = int(self.ext.get_mem_token(base_ptr, total_bytes, True))
        try:
            if not isinstance(tok_map, dict):
                tok_map = {}
                setattr(tensor, "_ccu_ctx_local_tok", tok_map)
            tok_map[ctx_key] = (ptr, self._cache_generation, tok)
        except AttributeError:
            pass
        return ptr, tok

    def exchange_tensor_handles(
        self,
        tensor: torch.Tensor | None,
        cache: bool = True,
        *,
        collective_register: bool = False,
        force_exchange: bool = False,
        local_err: str | None = None,
        err_cls: type[Exception] = ValueError,
        meta: object = None,
    ) -> list[tuple[int, int]]:
        """Exchange ``(data_ptr, mem_token)`` collectively across all ranks in ``parent_group``.

        Local NPU memory tokens (``HcommCcuGetMemToken``) are cached per tensor across calls via
        :meth:`tensor_ptr_and_token`, while peer addresses/tokens are always exchanged collectively
        via ``dist.all_gather_object`` because an anonymous ``tensor`` argument carries no shared
        cross-rank registration identity (eliminating asymmetric cache deadlocks and cross-slice
        misrouting across arbitrary views, slices, and re-allocations). Any rank-local argument
        error may be piggybacked via ``local_err`` and collective contract metadata (such as
        ``(op_name, shard_bytes, dtype, pre_sync)``) via ``meta`` so valid peers never hang or
        launch mismatched CCU barrier/DMA plans.
        """
        _ = (cache, collective_register, force_exchange)
        local_exc: Exception | None = None
        payload: object
        if local_err is not None:
            err_msg = str(local_err) or err_cls.__name__
            local_exc = err_cls(err_msg)
            payload = ("__ccu_err__", err_cls.__name__, err_msg)
        else:
            try:
                assert tensor is not None, "tensor must not be None when local_err is None"
                ptr, tok = self.tensor_ptr_and_token(tensor)
                payload = (ptr, tok) if meta is None else (ptr, tok, meta)
            except Exception as exc:
                if not (dist.is_initialized() and callable(getattr(dist, "all_gather_object", None))):
                    raise
                local_exc = exc
                payload = ("__ccu_err__", type(exc).__name__, str(exc) or type(exc).__name__)
        gathered: list[object] = [(0, 0)] * self.world_size
        dist.all_gather_object(gathered, payload, group=self.parent_group)
        if local_exc is not None:
            raise local_exc
        for peer_r, item in enumerate(gathered):
            if isinstance(item, tuple) and len(item) == 3 and item[0] == "__ccu_err__":
                _, cls_name, msg = item
                oom_cls = getattr(torch, "OutOfMemoryError", RuntimeError)
                peer_cls = (oom_cls if cls_name == "OutOfMemoryError" else
                            (OverflowError if cls_name == "OverflowError" else
                             (TypeError if cls_name == "TypeError" else
                              (RuntimeError if cls_name == "RuntimeError" else ValueError))))
                raise peer_cls(f"Peer rank {peer_r} failed collective validation: {msg}")
        for peer_r, item in enumerate(gathered):
            if not (isinstance(item, tuple) and len(item) in (2, 3) and isinstance(item[0], int)
                    and isinstance(item[1], int)):
                raise ValueError(f"Collective contract mismatch across ranks: rank {self.rank} expected tensor handle, "
                                 f"rank {peer_r} sent {item!r}")
        has_any_meta = any(isinstance(it, tuple) and len(it) >= 3 for it in gathered)
        if has_any_meta:
            for peer_r, item in enumerate(gathered):
                peer_meta = item[2] if (isinstance(item, tuple) and len(item) >= 3) else None
                if peer_meta != meta:
                    raise ValueError(f"Collective contract mismatch across ranks: rank {self.rank} has {meta!r}, "
                                     f"rank {peer_r} has {peer_meta!r}")
            return [(int(it[0]), int(it[1])) for it in gathered]  # type: ignore[index]
        return gathered  # type: ignore[return-value]

    def get_registered_handles(self, name: str) -> list[tuple[int, int]]:
        """Return peer ``(data_ptr, mem_token)`` handles for collectively registered buffer ``name``."""
        entry = self._named_buffers.get(name)
        if entry is None:
            raise KeyError(f"Buffer {name!r} is not registered on this CcuContext")
        handles = entry[-1]
        return list(handles)

    def register_buffer(self, name: str, tensor: torch.Tensor) -> list[tuple[int, int]]:
        """Collectively pre-register a persistent destination buffer across all ranks in ``parent_group``.

        All ranks in the group MUST call ``register_buffer`` together (and call it again
        together whenever any rank replaces or resizes that buffer). Explicit registration
        always performs a fresh collective handle exchange and records the agreed handle tuple
        under ``name`` for :meth:`get_registered_handles`.
        """
        handles = self.exchange_tensor_handles(tensor, cache=False, collective_register=True, force_exchange=True)
        self._named_buffers[name] = (tensor, list(handles))
        return handles

    def validate_collective_args(self, local_err: str | None) -> None:
        """Synchronize argument validation across ``parent_group`` so asymmetric invalid inputs never hang peers."""
        if dist.is_initialized():
            errs: list[str | None] = [None] * self.world_size
            dist.all_gather_object(errs, local_err, group=self.parent_group)
            if local_err is not None:
                raise ValueError(local_err)
            for peer_r, peer_err in enumerate(errs):
                if peer_err is not None:
                    raise ValueError(f"Peer rank {peer_r} failed collective validation: {peer_err}")
        elif local_err is not None:
            raise ValueError(local_err)

    def get_workspace(
        self,
        tag: str,
        shape: tuple[int, ...],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return a persistent detached local workspace tensor guarded against cross-stream read/write races."""
        key = (tag, tuple(int(s) for s in shape), dtype, self.device_index)
        caller_stream = torch.npu.current_stream()
        caller_ptr = int(caller_stream.npu_stream)
        buf = self._workspaces.get(key)
        is_quarantined = int(getattr(buf, "_ccu_ws_last_stream", 0) or 0) < 0 if buf is not None else False
        is_inf_buf = bool(buf is not None and callable(getattr(buf, "is_inference", None)) and buf.is_inference())
        if buf is None or is_quarantined or (is_inf_buf and not torch.is_inference_mode_enabled()):
            with torch.inference_mode(False), torch.no_grad():
                buf = torch.empty(shape, dtype=dtype, device=self.device)
            setattr(buf, "_ccu_ws_event", torch.npu.Event())
            setattr(buf, "_ccu_ws_last_stream", 0)
            setattr(buf, "_ccu_ws_key", key)
            self._workspaces[key] = buf
        else:
            has_ws_names = bool(callable(getattr(buf, "has_names", None)) and buf.has_names())
            if ((bool(getattr(buf, "requires_grad", False)) and callable(getattr(buf, "detach", None)))
                    or has_ws_names):
                ws_ev_old = getattr(buf, "_ccu_ws_event", None)
                last_s_old = int(getattr(buf, "_ccu_ws_last_stream", 0) or 0)
                if callable(getattr(buf, "detach", None)):
                    buf = buf.detach()
                if has_ws_names:
                    buf = buf.rename(None)
                setattr(buf, "_ccu_ws_event", ws_ev_old)
                setattr(buf, "_ccu_ws_last_stream", last_s_old)
                setattr(buf, "_ccu_ws_key", key)
                self._workspaces[key] = buf
            last_stream = int(getattr(buf, "_ccu_ws_last_stream", 0) or 0)
            ws_ev = getattr(buf, "_ccu_ws_event", None)
            if ws_ev is not None and last_stream != 0 and last_stream != caller_ptr:
                # Wait for the prior compute stream's consumer kernel (e.g. GEMM reading ag_mm_buf)
                # before either caller_stream or ccu_stream overwrites this workspace.
                caller_stream.wait_event(ws_ev)
                self.ccu_stream.wait_event(ws_ev)
        buf.record_stream(caller_stream)
        return buf

    def _evict_workspace_buf(self, buf: torch.Tensor) -> None:
        ws_key = getattr(buf, "_ccu_ws_key", None)
        if ws_key is not None and self._workspaces.get(ws_key) is buf:
            self._workspaces.pop(ws_key, None)
            return
        for k, v in list(self._workspaces.items()):
            if v is buf:
                self._workspaces.pop(k, None)

    def mark_workspace_used(self, buf: torch.Tensor, stream: Any = None) -> None:
        """Record the last consumer stream reading/writing ``buf`` so concurrent streams wait before reuse."""
        s = torch.npu.current_stream() if stream is None else stream
        rec_err: Exception | None = None
        try:
            buf.record_stream(s)
        except Exception as exc:
            rec_err = exc
        ws_ev = getattr(buf, "_ccu_ws_event", None)
        if ws_ev is None:
            if rec_err is not None:
                self._evict_workspace_buf(buf)
                setattr(buf, "_ccu_ws_last_stream", -1)
                raise rec_err
            return
        try:
            ws_ev.record(s)
            setattr(buf, "_ccu_ws_last_stream", int(s.npu_stream))
        except Exception as exc:
            self._evict_workspace_buf(buf)
            setattr(buf, "_ccu_ws_last_stream", -1)
            raise exc
        if rec_err is not None:
            self._evict_workspace_buf(buf)
            setattr(buf, "_ccu_ws_last_stream", -1)
            raise rec_err

    def write_reduce_kernel_for_dtype(self, dtype: torch.dtype) -> tuple[int, int]:
        if dtype == torch.float16:
            return self._k_reduce_fp16, CCU_DTYPE_FP16
        if dtype == torch.bfloat16:
            return self._k_reduce_bf16, CCU_DTYPE_BF16
        if dtype == torch.float32:
            return self._k_reduce_fp32, CCU_DTYPE_FP32
        raise TypeError(
            f"Hardware CCU WriteReduce supports torch.float16, torch.bfloat16, and torch.float32, got {dtype}")

    def clear_caches(self) -> None:
        self._cache_generation += 1
        self._named_buffers.clear()
        self._workspaces.clear()
        equiv_cache = getattr(self, "_equiv_handles", None)
        if isinstance(equiv_cache, dict):
            equiv_cache.clear()
        span_cache = getattr(self, "_span_to_equiv", None)
        if isinstance(span_cache, dict):
            span_cache.clear()
        slice_cache = getattr(self, "_slice_handle_cache", None)
        if isinstance(slice_cache, dict):
            slice_cache.clear()
        self.ext.clear_token_cache()

    def _stage_gm_peer_args(self, flat_words: list[int]) -> int:
        """Stage per-peer uint64 words asynchronously onto ``ccu_stream`` without premature CPU slot reuse."""
        assert self._gm_peer_arg_buf is not None and self._host_peer_arg_buf is not None
        slot = self._gm_arg_ring_idx
        self._gm_arg_ring_idx = (slot + 1) % self._gm_arg_ring_size
        if self._gm_arg_slot_busy[slot]:
            # Ensure ccu_stream finished reading pinned host_slice[slot] before CPU overwrites it.
            self._gm_arg_copy_events[slot].synchronize()
        signed_words = [w - (1 << 64) if w >= (1 << 63) else w for w in flat_words]
        n = len(signed_words)
        host_slice = self._host_peer_arg_buf[slot, :n]
        host_slice.copy_(torch.tensor(signed_words, dtype=torch.int64), non_blocking=False)
        dst_slice = self._gm_peer_arg_buf[slot, :n]
        if self._flush_host_task_queue is not None:
            self._flush_host_task_queue(self.device_index)
        copied_to_gm = False
        try:
            with torch.npu.stream(self.ccu_stream):
                dst_slice.copy_(host_slice, non_blocking=True)
                copied_to_gm = True
                self._gm_arg_copy_events[slot].record(self.ccu_stream)
                if self._flush_host_task_queue is not None:
                    self._flush_host_task_queue(self.device_index)
        except Exception:
            if copied_to_gm:
                sync_s = getattr(self.ccu_stream, "synchronize", None)
                if callable(sync_s):
                    try:
                        sync_s()
                    except Exception:
                        pass
            raise
        self._gm_arg_slot_busy[slot] = True
        return int(dst_slice.data_ptr())

    def launch_p2p_multi(
        self,
        pre_sync: bool,
        src_tok: int,
        peer_quads: list[int],
        flush_host_queue: bool = True,
        *,
        _staged_table_ptr: int | None = None,
    ) -> None:
        """Launch ``_k_p2p_multi`` via inline SQE args (``ws <= 32``) or GM descriptor table (``ws > 32``)."""
        pre_flag = 1 if pre_sync else 0
        if not self._use_gm_peer_args:
            self.launch(self._k_p2p_multi, [pre_flag, src_tok, *peer_quads], flush_host_queue=flush_host_queue)
        else:
            table_ptr = self._stage_gm_peer_args(peer_quads) if _staged_table_ptr is None else int(_staged_table_ptr)
            self.launch(self._k_p2p_multi, [pre_flag, src_tok, table_ptr], flush_host_queue=(_staged_table_ptr is None))

    def launch_gm_a2av(
        self,
        desc_ptr: int,
        in_ptr: int,
        in_tok: int,
        peer_pairs: list[int],
        flush_host_queue: bool = True,
        *,
        _staged_table_ptr: int | None = None,
    ) -> None:
        """Launch ``_k_gm_a2av`` via inline SQE peer handles (``ws <= 32``) or GM handle table (``ws > 32``)."""
        if not self._use_gm_peer_args:
            self.launch(self._k_gm_a2av, [desc_ptr, in_ptr, in_tok, *peer_pairs], flush_host_queue=flush_host_queue)
        else:
            table_ptr = self._stage_gm_peer_args(peer_pairs) if _staged_table_ptr is None else int(_staged_table_ptr)
            self.launch(self._k_gm_a2av, [desc_ptr, in_ptr, in_tok, table_ptr], flush_host_queue=(_staged_table_ptr
                                                                                                  is None))

    def launch_write_reduce(
        self,
        kernel_handle: int,
        src_tok: int,
        nbytes: int,
        peer_triples: list[int],
        flush_host_queue: bool = True,
        *,
        _staged_table_ptr: int | None = None,
    ) -> None:
        """Launch ``_k_reduce_*`` via inline SQE args (``ws <= 32``) or GM descriptor table (``ws > 32``)."""
        if not self._use_gm_peer_args:
            self.launch(kernel_handle, [src_tok, nbytes, *peer_triples], flush_host_queue=flush_host_queue)
        else:
            table_ptr = (self._stage_gm_peer_args(peer_triples)
                         if _staged_table_ptr is None else int(_staged_table_ptr))
            self.launch(kernel_handle, [src_tok, nbytes, table_ptr], flush_host_queue=(_staged_table_ptr is None))

    def _wave_params(self, total_items: int) -> tuple[int, int]:
        num_evs = min(self._max_events_per_wave, max(1, (total_items + 15) // 16))
        wave_cap = num_evs * 16
        return num_evs, wave_cap

    def _build_p2p_multi_kernel(self) -> int:
        """Multi-event wave-pipelined P2P DMA kernel supporting arbitrary ``world_size >= 2``."""
        n_peers = self.n_peers
        chs = self.channels
        use_gm = self._use_gm_peer_args
        num_evs, wave_cap = self._wave_params(n_peers)

        def _build(b: CcuProgramBuilder):
            if not use_gm:
                args = b.args(2 + 4 * n_peers)
                pre_sync, src_tok = args[0], args[1]
            else:
                pre_sync, src_tok, table_ptr = b.args(3)
                blk = b.block_vars(4)
                v_off = b.var(0)
                v_ptr = b.var(0)
                v_sent = [b.var(0) for _ in range(min(n_peers, wave_cap))]

            evs = b.events(num_evs)
            la = b.local_addr(src_tok)
            ra = b.remote_addr()

            with b.if_block(pre_sync, 1, CCU_COND_EQ, "p2p_pre"):
                b.barrier_all(chs, slot=CCU_NOTIFY_P2P_READY)

            for w_start in range(0, n_peers, wave_cap):
                w_end = min(n_peers, w_start + wave_cap)
                for pi in range(w_start, w_end):
                    wi = pi - w_start
                    ev = evs[wi // 16]
                    bit = wi % 16
                    if not use_gm:
                        s_ptr = args[2 + 4 * pi]
                        d_ptr = args[3 + 4 * pi]
                        d_tok = args[4 + 4 * pi]
                        nbytes = args[5 + 4 * pi]
                        b.set_addr(la, s_ptr)
                        b.set_addr(ra, d_ptr, d_tok)
                        with b.if_block(nbytes, 0, CCU_COND_NE, f"p2p_w_{pi}"):
                            b.write_mem(chs[pi], ra, la, nbytes, ev, bit)
                    else:
                        b.assign_imm(v_off, pi * 32)
                        b.add(table_ptr, v_off, dst_var=v_ptr)
                        b.load_gm(v_ptr, blk[0], 4)
                        b.assign_imm(v_sent[wi], 0)
                        with b.if_block(blk[3], 0, CCU_COND_NE, f"p2p_w_{pi}"):
                            b.assign_imm(v_sent[wi], 1)
                            b.set_addr(la, blk[0])
                            b.set_addr(ra, blk[1], blk[2])
                            b.write_mem(chs[pi], ra, la, blk[3], ev, bit)

                for pi in range(w_start, w_end):
                    wi = pi - w_start
                    ev = evs[wi // 16]
                    bit = wi % 16
                    if not use_gm:
                        nbytes = args[5 + 4 * pi]
                        with b.if_block(nbytes, 0, CCU_COND_NE, f"p2p_ew_{pi}"):
                            b.wait_event(ev, 1 << bit)
                    else:
                        with b.if_block(v_sent[wi], 1, CCU_COND_EQ, f"p2p_ew_{pi}"):
                            b.wait_event(ev, 1 << bit)

            b.barrier_all(chs, slot=CCU_NOTIFY_DONE)

        return self.register_program("p2p_multi", _build)

    def _build_gm_desc_a2av_kernel(self) -> int:
        """Zero-D2H AllToAllv reading ``[3, world_size]`` uint64 descriptor directly from NPU GM."""
        w = self.world_size
        n_peers = self.n_peers
        ordered_peers = self.ordered_peers
        chs = self.channels
        use_gm = self._use_gm_peer_args
        num_evs, wave_cap = self._wave_params(n_peers)

        def _build(b: CcuProgramBuilder):
            if not use_gm:
                args = b.args(3 + 2 * n_peers)
                desc_ptr, src_base, src_tok = args[0], args[1], args[2]
            else:
                desc_ptr, src_base, src_tok, table_ptr = b.args(4)
                peer_pair = b.block_vars(2)

            evs = b.events(num_evs)
            la = b.local_addr(src_tok)
            ra = b.remote_addr()
            v_src_off = b.var(0)
            v_dst_off = b.var(0)
            v_nbytes = b.var(0)
            v_off = b.var(0)
            v_ptr = b.var(0)
            v_tmp = b.var(0)
            v_sent = [b.var(0) for _ in range(min(n_peers, wave_cap))]

            b.barrier_all(chs, slot=CCU_NOTIFY_P2P_READY)

            for w_start in range(0, n_peers, wave_cap):
                w_end = min(n_peers, w_start + wave_cap)
                for pi in range(w_start, w_end):
                    peer = ordered_peers[pi]
                    wi = pi - w_start
                    ev = evs[wi // 16]
                    bit = wi % 16

                    b.assign_imm(v_off, (2 * w + peer) * 8)
                    b.add(desc_ptr, v_off, dst_var=v_ptr)
                    b.load_gm(v_ptr, v_nbytes, 1)
                    b.assign_imm(v_sent[wi], 0)

                    with b.if_block(v_nbytes, 0, CCU_COND_NE, f"gma2a_w_{pi}"):
                        b.assign_imm(v_sent[wi], 1)
                        b.assign_imm(v_off, peer * 8)
                        b.add(desc_ptr, v_off, dst_var=v_ptr)
                        b.load_gm(v_ptr, v_src_off, 1)

                        b.assign_imm(v_off, (w + peer) * 8)
                        b.add(desc_ptr, v_off, dst_var=v_ptr)
                        b.load_gm(v_ptr, v_dst_off, 1)

                        b.add(src_base, v_src_off, dst_var=v_tmp)
                        b.set_addr(la, v_tmp)

                        if not use_gm:
                            d_base = args[3 + 2 * pi]
                            d_tok = args[4 + 2 * pi]
                        else:
                            b.assign_imm(v_off, pi * 16)
                            b.add(table_ptr, v_off, dst_var=v_ptr)
                            b.load_gm(v_ptr, peer_pair[0], 2)
                            d_base, d_tok = peer_pair[0], peer_pair[1]

                        b.add(d_base, v_dst_off, dst_var=v_tmp)
                        b.set_addr(ra, v_tmp, d_tok)
                        b.write_mem(chs[pi], ra, la, v_nbytes, ev, bit)

                for pi in range(w_start, w_end):
                    wi = pi - w_start
                    ev = evs[wi // 16]
                    bit = wi % 16
                    with b.if_block(v_sent[wi], 1, CCU_COND_EQ, f"gma2a_ew_{pi}"):
                        b.wait_event(ev, 1 << bit)

            b.barrier_all(chs, slot=CCU_NOTIFY_DONE)

        return self.register_program("gm_desc_a2av", _build)

    def _build_write_reduce_kernel(self, dtype_code: int, tag: str) -> int:
        """Multi-event wave-pipelined hardware atomic ``WriteReduce`` supporting arbitrary ``world_size >= 2``."""
        n_peers = self.n_peers
        chs = self.channels
        use_gm = self._use_gm_peer_args
        num_evs, wave_cap = self._wave_params(n_peers)

        def _build(b: CcuProgramBuilder):
            if not use_gm:
                args = b.args(2 + 3 * n_peers)
                src_tok, nbytes = args[0], args[1]
            else:
                src_tok, nbytes, table_ptr = b.args(3)
                blk = b.block_vars(3)
                v_off = b.var(0)
                v_ptr = b.var(0)

            evs = b.events(num_evs)
            la = b.local_addr(src_tok)
            ra = b.remote_addr()

            b.barrier_all(chs, slot=CCU_NOTIFY_REDUCE_READY)

            for w_start in range(0, n_peers, wave_cap):
                w_end = min(n_peers, w_start + wave_cap)
                group_masks = [0] * num_evs
                for pi in range(w_start, w_end):
                    wi = pi - w_start
                    gi = wi // 16
                    bit = wi % 16
                    if not use_gm:
                        s_ptr = args[2 + 3 * pi]
                        d_ptr = args[3 + 3 * pi]
                        d_tok = args[4 + 3 * pi]
                    else:
                        b.assign_imm(v_off, pi * 24)
                        b.add(table_ptr, v_off, dst_var=v_ptr)
                        b.load_gm(v_ptr, blk[0], 3)
                        s_ptr, d_ptr, d_tok = blk[0], blk[1], blk[2]
                    b.set_addr(la, s_ptr)
                    b.set_addr(ra, d_ptr, d_tok)
                    group_masks[gi] |= b.write_reduce(chs[pi], ra, la, nbytes, dtype_code, CCU_REDUCE_SUM, evs[gi], bit)

                for gi, mask in enumerate(group_masks):
                    b.wait_event(evs[gi], mask)

            b.barrier_all(chs, slot=CCU_NOTIFY_DONE)

        return self.register_program(f"write_reduce_{tag}", _build)
