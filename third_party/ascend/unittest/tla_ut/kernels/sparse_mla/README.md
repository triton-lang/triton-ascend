# Sparse MLA decode and prefill

## Performance vs. AscendC

**All 175 cases exceeded 1.10× device speedup.** The smallest speedup was
**1.117×** on device and **1.247×** for a synchronized call. Measurements
used an exclusive Ascend 950PR, CANN 9.3.0-weekly and Triton Ascend `353708de`.
Speedup is AscendC time divided by TLA time.

### Decode and prefill device medians (µs)

| Operator and input | Decode AscendC | Decode TLA | Speedup | Prefill AscendC | Prefill TLA | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sparse MLA · fixed | 52.729 | 19.107 | **2.760×** | 75.833 | 51.866 | **1.462×** |
| MiniMax-M3 · fixed | 20.178 | 16.294 | **1.238×** | 48.190 | 41.209 | **1.169×** |
| MiniMax-M3 · mixed KV | 19.894 | 16.035 | **1.241×** | 47.664 | 41.419 | **1.151×** |
| Sparse MLA · ragged | 224.626 | 24.866 | **9.033×** | 205.394 | 102.838 | **1.997×** |
| MiniMax-M3 · ragged | 63.979 | 21.362 | **2.995×** | 72.197 | 46.362 | **1.557×** |

Decode uses B=4, S=1, N=8192, H=128 and K=2048 tokens or 16 pages.
Prefill uses B=1, S=32, N=4096, H=128 and K=1024 tokens or 8 pages.
For ragged inputs these dimensions specify capacities.

Sparse MLA uses AscendC SFA as the baseline. MiniMax-M3 uses FIA with
selected 128-token pages. Fixed and mixed-KV cases start with prepared
indices or page tables. Ragged timings include per-call SFA grouping or
FIA page selection on the baseline side and metadata packing on the TLA
side. All timings include any separate merge. The ragged speedups reflect
the [adapter costs](#benchmark-method) as well as attention.

### Minimum speedup across 35 shapes per input mode

| Layout | Cases | Minimum device ratio | Minimum wall ratio |
| --- | ---: | ---: | ---: |
| Sparse MLA · fixed | 35 | 1.178× | 1.247× |
| MiniMax-M3 · fixed | 35 | 1.124× | 1.517× |
| MiniMax-M3 · mixed KV | 35 | 1.117× | 1.400× |
| Sparse MLA · ragged | 35 | 1.330× | 2.449× |
| MiniMax-M3 · ragged | 35 | 1.281× | 2.648× |

## Device code size vs. AscendC

The two TLA kernels and their device helpers use **1,057 lines** of code,
**68.8% fewer** than the 3,393 lines in the selected AscendC MLA headers.
Both counts exclude host code, tests, benchmark adapters, blank lines and
comment-only lines. Each remaining source line counts once.

| Implementation | AscendC | TLA | Fewer lines | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Sparse MLA vs. SFA | 1,803 | 530 | 1,273 | 70.6% |
| MiniMax-M3 vs. FIA | 1,590 | 574 | 1,016 | 63.9% |
| **Both, shared merge counted once** | 3,393 | 1,057 | 2,336 | 68.8% |

- **TLA** includes the JIT decorators, device functions and synchronization
  constants. [Sparse MLA](sparse_mla_kernel.py) contributes 453 lines and
  [MiniMax-M3](minimax_m3_kernel.py) contributes 487. In [common.py](common.py),
  `_pack_tokens` adds 30 lines, `_pack_pages` adds 40 and `_merge` adds 47.
  Each operator row includes the merge. The combined row counts it once.
- **AscendC** covers the kernel, Cube and Vector headers in each operator's
  `op_kernel/arch35/` directory in CANN 9.3.0-weekly. The counts include
  preprocessor directives and exclude external shared headers, dispatch,
  GQA and quantized variants.

| AscendC operator and file pattern | Kernel | Cube | Vector |
| --- | ---: | ---: | ---: |
| `sparse_flash_attention` · `sparse_flash_attention_*mla_arch35.h` | 630 | 345 | 828 |
| `fused_infer_attention_score` · `fia_*noquant_mla.h` | 564 | 323 | 703 |

These counts describe the selected device sources. Feature coverage differs,
and a compiled specialization may use only part of a header.

## Implementation

Two Ascend 950 BF16 kernels share device-side metadata processing, FP32
split reduction and a stream-local launcher. Both keep a 512-channel latent
KV and 64 RoPE channels. Queries have 16, 32, 64 or 128 heads, KV has one.
The score scale defaults to 1/24.

| Module | Sparse selection | Resident cache |
| --- | --- | --- |
| [Sparse MLA](sparse_mla_kernel.py) | Up to 2048 absolute token slots per query | [B × N, 576] |
| [MiniMax-M3](minimax_m3_kernel.py) | Up to 2047 logical pages per query, causal within each page | [P, 128, 512], [P, 128, 64] and int32 block table [B, N/128] |

The token kernel gathers paired slots on aligned rows and uses 64-wide tiles
for short selections. The page kernel overlaps the next query with PV on the
continuous path. Both assign complete waves of query/head jobs first. Idle
cores in the last wave split the remaining selections. Co-resident groups
can reduce FP32 partials in the main launch. Other split groups use a separate
merge. Grid limits come from the current device.

## Input contract

Provide contiguous BF16 query [B,S,H,512] and query_rope [B,S,H,64] on the
current NPU. Use 32-byte aligned BF16 storage and contiguous int32 indices
[B × S,K] or [1,B × S,K]. The output has the query's shape and dtype.
Token indices already include the batch offset b × N. The caller selects
visible tokens. Page indices address the row of the logical block table.
For query i, visible KV length is actual_seq_kv[b] − actual_seq_q[b] + i + 1.

- The fixed path expects unique, valid selections and finite cache contents.
  For tokens use K < N. For pages use K ≤ floor((N − S)/128).
  The page path also accepts seq_lens [B] with fixed Q and K.
- Pass actual_seq_q [B], actual_seq_kv [B], topk_lengths [B,S] or padded=True
  to enable the device metadata path. Lengths are counts, not cumulative
  offsets. Omitted counts default to S, N and K. Use contiguous int32 device
  tensors. Each prefix may contain -1 holes. Active indices must be unique
  and visible. Padded queries and empty selections produce zero. Unused
  physical rows in the last page may contain NaNs on this path.
- prepare(**inputs) validates values and binds a plan. Its returned callable
  allocates fresh output, reads current device metadata and reuses scratch.
  For a new address at the same layout pass make_feed(**inputs) to the plan.
  check_indices=False skips synchronous value validation for trusted inputs.
  Keep lengths and indices within the contract on every replay.
- Use create_runner(max_plans=8) with feeds for eager shape changes. A plan
  belongs to one stream. For graph capture warm a dedicated plan on that
  stream, keep the plan and buffers alive, and update inputs in place.
  The caller owns synchronization between streams.

## Verification

Run from the repository root with a matching Triton Ascend build, torch_npu
and CANN environment. Use the same TRITON_CACHE_DIR for both cache runs.

```sh
suite=third_party/ascend/unittest/tla_ut/kernels/sparse_mla
TLA_TEST_STAGE=ir python -m pytest -q "$suite" -k test_ir
TLA_TEST_STAGE=run python -m pytest -q -s "$suite" -k 'not test_perf and not test_ir'
TLA_TEST_STAGE=run SFA_REQUIRE_HITS=1 python -m pytest -q -s "$suite" -k test_dynamic_cache
TLA_TEST_STAGE=run TLA_RUN_PERF=1 python -m pytest -q -s "$suite" -k test_perf
```

The CPU reference uses FP32 logits, softmax and weighted values, with zero
relative tolerance and 0.02 absolute tolerance on BF16 output. The tests
cover dynamic shapes and scales, partially filled pages, masks, split
boundaries, graph replay, input replacement, streams and invalid inputs.

## Benchmark method

[Reference and adapters](reference.py) use native sparse flash attention
(SFA) for tokens and fused infer attention score (FIA) for 128-token pages.
Each implementation starts with its own resident KV layout. Fixed-width
cases give AscendC local token indices or preselected page tables and
lengths. These measurements exclude static preparation on both sides.

Ragged cases start with the same logical indices, lengths and table.
SFA on the tested stack can give incorrect results for -1 holes. The
adapter compacts indices, groups rows by effective K, calls SFA per group
and scatters the results. FIA receives a compacted page table with the
causal tail last and the exact number of visible tokens. These conversions
run on every invocation. TLA packs metadata on every invocation as well.
The resulting ratios compare complete adapters for these layouts. They
depend on the grouping strategy and cannot be attributed to attention alone.

Run profiling serially on an exclusive card. Both paths must match the CPU
reference before timing. Each has five warmups per round and two rounds in
opposite order with 31 samples each. The gate is median AscendC device time
divided by median TLA device time > 1.10 for each case. The repository
profiler sums AI Core, vector, mixed and kernel tasks including packing and
separate merge. Synchronized wall times also capture Python work, host
length transfers, allocation and launch gaps. Compilation, validation,
plan creation and static cache construction are outside the timed calls.
Each pytest temporary directory contains traces and results.json.

For this sweep we batched independent calls in profiler traces. A delimiter
separated the timing groups. We excluded the delimiter, verified identical
task sequences across repeats, and summed all compute tasks per call.
Three device snapshots per batch showed only the benchmark process. Each
implementation ran 62 timed calls and 20 synchronized wall samples per case.
The maximum absolute error across both implementations in this sweep was
0.010313.
