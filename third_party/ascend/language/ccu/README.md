# `triton.language.extra.ccu`: Native Zero-AIV IO-Die `CCU` Operators for Ascend A5

> **[中文使用指南 (`README_zh.md`)](./README_zh.md)**

`triton.language.extra.ccu` (also accessible via `from triton.language.extra.cann import ccu` and `torch.ops.triton_ccu.*`) exposes the off-compute **IO-Die Communication Computing Unit (`CCU`)** on Huawei Ascend A5 (`Ascend 950DT` & `Ascend 950PR`) as native, out-of-the-box PyTorch and `@triton.jit` operators.

- **Zero Compute-Core or UB Tax (`0 AIV`, `0 B` UB):** Full-chip Triton / CANN Cube GEMMs retain **`97.0–99.0%` of `420+ TFLOPS`** while IO-Die `CCU` drives all Unified Bus (`UBC_CTP`) links concurrently at up to **`296.65 GB/s` bidirectional per card**.
- **Zero `aclshmem` / Symmetric-Memory Pool Required:** Operates directly on standard `torch.npu` (`NPUCachingAllocator`) tensors via `libhcomm.so` (`HcommCcuGetMemToken`), automatically JIT-compiling its zero-header C++17 runtime on first use.
- **Native Hardware `FP16` / `BF16` / `FP32` Atomic `WriteReduce`:** Performs remote atomic `SUM` accumulation directly on the IO-Die (`0` sender AIVs, `0` receiver AIVs).
- **`torch.compile` & `@triton.jit` Ready:** Registers `torch.ops.triton_ccu.*` custom ops with `FakeTensor` shape inference for `torch.compile`, and provides `32 B` / `64 B` `PIPE_MTE3` coherent-L2 intrinsics for zero-D2H mid-kernel `@triton.jit` ↔ `CCU` pipelining.

---

## 1. Native Functional Operators (Out-of-the-Box on Standard `torch.npu` Tensors)

```python
import torch
import torch.distributed as dist
import triton.language.extra.ccu as ccu  # or: from triton.language.extra.cann import ccu

if ccu.is_ccu_available():
    # 1. Zero-AIV functional collectives (also registered as torch.ops.triton_ccu.*)
    y_ag = ccu.all_gather(x_local)                          # [W * M, K]
    y_rs = ccu.reduce_scatter(x_full)                       # [M, N] (FP16 / BF16 / FP32 hardware WriteReduce)
    y_ar = ccu.all_reduce(x_local)                          # [M, K] (arbitrary numel supported)
    y_a2a = ccu.all_to_all(tokens_in)                       # uniform or variable splits
    y_a2av = ccu.all_to_all_v_gm(tokens_in, out_rows, desc) # 0-D2H NPU GM [3, W] int64 byte descriptor
    y_comb = ccu.all_to_all_reduce(peer_contribs)           # [W, M, H] -> [M, H] hardware WriteReduce

    # 2. Overlapped Compute + 0-AIV CCU native ops (persistent workspaces auto-cached)
    out_tp_ag = ccu.allgather_matmul(x_local, weight)       # 1.22x-1.26x faster than HCCL + Matmul on 4x 950DT
    out_tp_rs = ccu.matmul_reduce_scatter(x_full, weight)   # N-panel all-port overlap, up to 1.33x faster
```

For pre-allocated buffers or manual dual-stream overlap (`async_op=True` returning a stream-ordered `CcuWork` handle), use the lower-level destination-passing primitives:

```python
work = ccu.ccu_all_to_all_single(recv_buf, send_buf, async_op=True)
shared_expert_out = torch.matmul(hidden_states, w_shared)   # 100% of 32 AIC / 64 AIV remain free
work.wait()                                                 # STARS hardware event join (0 CPU blocking)
```

---

## 2. Coherent-L2 `@triton.jit` ↔ IO-Die `CCU` Mailbox (`0` D2H)

`@triton.jit` kernels can dynamically publish `(src_byte_off, dst_byte_off, nbytes)` descriptors via `PIPE_MTE3` vector stores into coherent L2 and wake a pre-launched IO-Die `CCU` sidecar without returning to Python:

```python
import triton
import triton.language as tl
from triton.language.extra.ccu import (
    CcuContext,
    CcuPipelinedMailbox,
    ccu_publish_ready_value,
    ccu_publish_slice_desc,
    ccu_wakeup_stage,
)

@triton.jit(do_not_specialize=["rank", "epoch", "stage_src_bytes", "stage_dst_bytes"])
def epilogue_wakeup_ccu_kernel(
    stage_ctrl_ptr,
    rank,
    epoch,
    stage_src_bytes,
    stage_dst_bytes,
    N_PEERS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    SLOT_BYTES: tl.constexpr,
    READY_BASE_WORD: tl.constexpr = 72,
):
    for slot in tl.static_range(0, NUM_SLOTS):
        ccu_publish_ready_value(stage_ctrl_ptr, slot, epoch, READY_BASE_WORD=READY_BASE_WORD)
        for pi in tl.static_range(0, N_PEERS):
            slice_idx = slot * N_PEERS + pi
            src_off = stage_src_bytes + slot * SLOT_BYTES
            dst_off = stage_dst_bytes + (rank * NUM_SLOTS + slot) * SLOT_BYTES
            ccu_publish_slice_desc(stage_ctrl_ptr, slice_idx, src_off, dst_off, SLOT_BYTES)
    ccu_wakeup_stage(stage_ctrl_ptr)
```

> **Important:** Always pre-warm `@triton.jit` kernels once before calling `mailbox.prelaunch(stage)` so cold Triton compilation does not run while IO-Die `CCU`'s hardware watchdog is spinning. For ergonomic pointer-expressed puts and chunked pipelining, `triton.language.extra.ccu` provides `put(ctrl, dst_ptr, dst_base, src_ptr, src_base, num_elems, pe, RANK, WORLD_SIZE, SLOT=0)` (typed pointer wrapper over low-level `putmem_nbi`), `commit(ctrl, epoch)` (auto-reading `(num_local_slots, ready_base_word)` from `ctrl[4]`), per-slot independent `src_tensor=[x, y]` bindings, `plan_chunk_rows(...)`, `plan_chunk_bytes(...)`, `READY_STRIDE`, `num_chunks=2..8`, `stages_per_launch=2..8`, and `publish_ready=False`.

### Contracts & Synchronization Rules
1. **Source & Destination Registration:** `dst_tensor` is collectively registered across all ranks at `CcuPipelinedMailbox` construction via a multi-stage setup agreement: Stage 1 validates all arguments (including signed 32/64-bit bounds on `spin_timeout_iters`, `initial_epoch`, `num_local_slots`, and `num_stages` plus unresolved negative/conjugate/named tensor flags), allocates internal control, ready, error-ring, status-pool, and metadata tensors under `torch.inference_mode(False)` and `torch.no_grad()` (so mailboxes constructed inside `inference_mode` remain reusable under `no_grad` / `enable_grad`), acquires local memory tokens, and agrees collectively on `(num_chunks, stages_per_launch, publish_ready)`, `publish_ready=True` `(num_local_slots, num_stages)`, and required UBC channel count **before** acquiring secondary UBC channels (`HcclChannelAcquire`), Stage 2 propagates any channel or CCU program registration failure collectively on the error-ring exchange, and a post-metadata final agreement verifies `_err_meta_tensor` / `_src_meta_tensor` / `_peer_meta_tensor` staging and synchronization before any rank returns from `__init__` (and `prelaunch` increments `dst_tensor` plus any overlapping `src_tensors` autograd `_version` counters whenever peer DMA may mutate storage); destination-passing collectives may also call `ctx.register_buffer(name, dst)` (explicit `register_buffer` always performs a fresh collective exchange per `CcuContext`, while anonymous tensors, views, and unregistered parent buffers exchange `(ptr, token)` collectively in lockstep). `src_tensor` may be a single tensor or a sequence of `num_local_slots` independent tensors.
2. **Signals, Non-Destructive Generation Handshake, Peer Error Cancellation & Work Ownership:** Producer publish (both `ccu_publish_ready_value` and `ccu_publish_slice_desc` / `putmem_nbi`) invalidates `ctrl[1] = -1` (distinct from legacy unversioned `0` wakeups) and drains via `debug_barrier` **before** writing any ready-epoch, chunked generation, status, or slice descriptor words, validates both target `pe` and `0 <= SLOT < num_local_slots` (`ctrl[4] >> 32`), tags staged descriptors and producer status words with their producer `epoch` (pass `epoch=...` to `put` / `putmem_nbi` / `ccu_publish_slice_desc` to associate each descriptor with its generation at publication time so late uncommitted writes from an expired producer never join a newer `commit`; when using untagged `epoch=None` puts, drain any timed-out producer stream and call `mailbox.reset_stage_descriptors(stage)` before reusing a timed-out stage), and drains `PIPE_MTE3` stores before publishing a generation-matched wakeup `(ctrl[0] = 1, ctrl[1] = epoch, ctrl[2] = -epoch)` (including when `PUBLISH_READY=False` or when following the low-level `ccu_publish_ready_value` -> `ccu_publish_slice_desc` -> `ccu_wakeup_stage` sequence). CCU unconditionally requires `ctrl[1] == ctrl[ready_base_word]` across all versioned (`ready != 0`) and unversioned (`ready == 0`) wakeups (rejecting `ctrl[1] == -1`, rejecting `ctrl[1] == 0` whenever `ctrl[ready_base_word] != 0`, rejecting unversioned `ready == 0` wakeups whenever an explicit `expected_epoch` or prior stage expiration floor is active, and excluding unversioned `gen == 0` descriptors from versioned commits) on both initial polling and post-snapshot Seqlock rechecks, unconditionally rejects uncommitted pending descriptors during snapshotting as torn snapshots independently of candidate epoch, and rejects expired or incomplete wakeups **non-destructively** (deferring `ctrl` cleanup until snapshot verification succeeds so concurrent commits never lose descriptors or wakeups). Across rotating stages (including fused multi-substage `stages_per_launch=2..8` in both monolithic and split execution, `>= 64`-stage wraparound, arbitrary `initial_epoch` seeds, and mixed explicit/automatic launches), `CcuPipelinedMailbox(..., epoch_mode="auto" | "global" | "per_stage")` advances the unwrapped global launch sequence (`epoch = initial_epoch + launch_seq`, advancing on every established launch even after lower explicit overrides as well as past any explicit launch or accepted commit `>= current_auto`, and converging post-barrier onto identical global sentinels and mode across all ranks on any asymmetric timeout or producer error) or per-stage sequence (`epoch = initial_epoch + stage_visit`), while explicit `prelaunch(stage, expected_epoch=E)` flushes `stage_gen` inside `ctx.ccu_stream`'s queue scope and enforces both `epoch >= E` and the monotonic same-stage floor `epoch > max(prior_stage_success, prior_stage_cancelled)` (while still allowing a lower explicit start on an untouched stage) in `O(1)` small-delta / `O(64)` bit-exact 64-bit arithmetic with rejected-epoch poll caching. `ccu_wait_slot_ready` casts `expected_epoch` to signed `tl.int64` so unsigned device counters (e.g. `tl.uint32`) never wrap on negation. On local or peer timeout/descriptor error (across both `publish_ready=True` and fused `publish_ready=False`), every rank exchanges its local `(status, max(launch_expectation, verified_commit))` record at a fixed slot/source-invariant `_ERR_EXCH_BASE_BYTE_OFF` bank across a second distinct notification barrier (`CCU_NOTIFY_REDUCE_READY`) **before** any payload `WriteMem`s execute (cancelling payload transfers across all ranks even across heterogeneous inline/GM/single-source/multi-source configurations), deterministically resolves the shared status and `cancelled = max(local_candidate across ranks)`, publishes exact 64-bit `-cancelled` negative error sentinels from a dedicated CCU-owned buffer while advancing both `stage_expired = max(old_stage_expired, cancelled)` and `stage_prev = max(old_stage_prev, cancelled)`, derives global launch history strictly from `_ERR_HAS_PREV_BYTE_OFF` so an initial lower explicit override leaves untouched `initial_epoch` stage seeds intact, reserves all host completion resources before submitting the first split subprogram (marking and quarantining any mid-split partial launch error), and reference-counts caller-stream-free status slots across `CcuWork` handles (sharing a single weakref finalizer lease across shallow copies, retaining external/DLPack backing storages until device completion, and forwarding `wait_streams` through mailbox release callbacks so pending host-queued waits are drained across every consumer stream before C++ event recycling), `ccu_stream` overflow allocations, and eventless `check_stage_status(stage)` calls.
3. **Scale, Subgroups & Buffer Reuse:** Both ordinary (single-source and multi-source `src_tensor=[x, y, ...]`, multi-slot, `num_channels=1..2`, and multi-substage `stages_per_launch=2..8`) and chunked mailbox modes (`num_chunks=2..8`, `num_channels=1..2`) support arbitrary `world_size >= 2` via parallel multi-event waves across `slot % num_channels` / `chunk % num_channels` (issuing concurrent `WriteMem`s across distinct event bits, conditionally waiting only on issued bits so sparse or zero-byte peers never block, and assigning distinct phase-specific `uint16_t` `SyncCKE` notification masks across consecutive chunk, completion, and fused-substage barriers across inline, GM-peer, and split execution paths so back-to-back notifications never coalesce), GM-staged peer & multi-source tables, and per-program branch-inclusive CANN 9.1 `< 400` `blockXnReq` enforcement (automatically splitting wide programs into ordered `prep` -> deduplicated bounded peer-tile `payload` -> `fini` subprograms on `ctx.ccu_stream` under a single logical launch sequence, status owner, and completion event while enforcing resolved `global`, `per_stage`, and `auto` polling floors), alongside dynamic `compute_ready_base_word` offsets (`<= 256 MiB` per individual `WriteMem` on both head and tail chunks). Create CCU subgroups at setup via `CcuContext.create_subgroup(ranks)` (supporting deterministic subgroup naming across asymmetric `use_local_synchronization=True` creations while preserving global `_world.group_count`; CCU indexes `get_hccl_comm(device_index)` by physical NPU device for non-prefix subgroups such as `[0, 2]`, checks for an NPU HCCL backend before probing communicator reuse—falling back cleanly for CPU-only Gloo subgroups while preserving non-ascending parent rank layouts such as `[2, 0]`—and collectively agrees on reuse across all subgroup ranks). Reusable context workspaces and GM peer-arg staging buffers are allocated detached under `torch.inference_mode(False)` and `torch.no_grad()` so cached GEMM/`all_reduce` workspaces remain writable and free of autograd history across `inference_mode`, `no_grad`, and `enable_grad` transitions, and functional, destination-passing (`ccu_*`), and `torch.ops.triton_ccu.*` custom ops complete all local buffer, byte-view, and kernel preparation—including `>= 1D` scalar-input and uninitialized lazy parameter (`UninitializedParameter` / `UninitializedBuffer`) validation across custom/functional ops, destination writability, unresolved negative/conjugate/named tensor checks, gradient-tracked tensor/view (`Parameter`, leaf slice, and multi-output `chunk`/`split`/`unbind` view) in-place copy safety (while skipping redundant self-copies on true in-place/aliased destinations, preserving `_version` on host-known zero-byte transfers—with zero-D2H `ccu_all_to_all_v_gm` conservatively incrementing `output._version` and overlapping storage aliases whenever `output` is non-empty and peers or `include_self` are active because byte counts remain exclusively on NPU GM without host readback—and explicitly incrementing the destination's—and any overlapping unlinked `torch.from_dlpack` storage alias's—autograd `_version` counter whenever raw CCU/Triton DMA or aliased self-copies mutate storage; named tensors in functional `torch.ops.triton_ccu.*` wrappers route directly into collective validation without TorchScript dispatch bypass or cached GEMM workspace name contamination), internal broadcast/stride-0 overlap, and absolute strided byte-range source/destination/GEMM-input overlap checks (`matmul_reduce_scatter` `rs_output` & `gemm_buffer`, including shifted `torch.from_dlpack` storage aliases), overlapping `all_to_all_v_gm` (`input`, `gm_descriptor`, and pre-validated `uint8` self-copy views) / `all_to_all_single` snapshot cloning (collectively enabling the pre-transfer CCU barrier whenever any rank snapshots an overlapping source even if `pre_sync=False`), `record_stream(ctx.ccu_stream)` plus async external/DLPack `untyped_storage()` retention through device completion, lazy `@cached_property` CCU kernel pre-warming, local self-copies, GM peer-argument staging, and stream queue flushes—before final collective readiness agreement source/destination token acquisition with explicit `None`-only error sentinels (preserving empty-message exceptions), top-level `all_reduce` `(numel, dtype)` contract agreement before zero-element returns or detached RS+AG/padding decomposition, and direct `out=` autograd compatibility and `(m_local, k)` shape agreement in `matmul_reduce_scatter` / `allgather_matmul`—before collective handle exchange and share a single unified collective exchange/validation protocol (verifying cross-rank `(op_name, shard_bytes, dtype, pre_sync)` and tagged plan-tuple schema agreement, normalizing uniform and explicit `all_to_all` splits—including zero-token `[0, D]` senders—and agreeing on `matmul_reduce_scatter` panel chunk boundaries across ranks) so mixing incompatible ops/APIs, failing kernel/source/snapshot/destination validation on one rank, or passing asymmetric caller options (`out=`, `gemm_buffer=`, `rs_output=`, `overlap_threshold=`, `num_chunks=`, `pre_sync=`, split lists) never desynchronizes collectives or hardware barriers, and `all_to_all_v_gm` detaches and canonicalizes flattened strides so strided singleton and `requires_grad` contiguous views work seamlessly.

---

## 3. Running Unit & Multi-NPU Hardware Tests

```bash
# Single-process unit tests (DSL, mailbox layout, FakeTensor custom ops, JIT extension)
pytest -sv third_party/ascend/unittest/pytest_ut/test_ccu_ops.py

# Multi-rank Ascend A5 (950DT / 950PR) hardware verification (2 or 4 cards)
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  third_party/ascend/unittest/pytest_ut/test_ccu_ops.py

ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  third_party/ascend/unittest/pytest_ut/test_ccu_ops.py
```
