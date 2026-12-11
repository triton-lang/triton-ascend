# CVPipeline Flash Attention Optimization on Ascend A5

## How the Current CVPipeline Runs Flash Attention on Ascend

The original CVPipeline overlaps Cube and Vector work **within one query block**. For each key tile, Cube computes the scores (`Q × Kᵀ`), Vector computes the softmax weights `P`, Cube computes `P × V`, and Vector updates the running output. While Vector works on one tile, Cube can compute scores for the next tile of the same query block. At the end of the block, the pipeline finishes its remaining stages before starting the next query block.

## How Our Optimizations Improve Scheduling and Memory Use

The compiler overlaps work across query blocks, reduces temporary reads and writes in Vector, and reuses Cube operands when they fit in local memory. For example, Vector can use the same exponential result for both the row sum and the FP16 weights.

### Scheduling Across Query Blocks

Both tables follow **two query blocks, Q0 and Q1, with four key tiles each**. The iteration index counts logical pipeline steps across both blocks. Bold cells trace Q1's first tile. A dash means the stage has no tile to process.

![Original schedule for Q0 and Q1](figures/cvp_original_query_schedule.svg)

In the original schedule, Q0 issues its last QK at iteration 3. Iterations 4–6 finish Q0's remaining work. Q1 starts at iteration 7 with only the QK stage active. QK and PV share the Cube engine, so actual execution time depends on when that engine and its inputs are ready.

The main scheduling change is **loop coalescing**, which combines the query loop and the key-tile loop into **one continuous loop**. Cube can start computing scores for query block 1 while Vector finishes the output for query block 0. Separate buffers for each active block’s running sums and maxima keep both sets of values available.

With the same inputs, Q1 starts at **iteration 4** while the other three stages still have work from Q0. Q1's final output update moves from iteration 13 to iteration 10.

![Coalesced schedule for Q0 and Q1](figures/cvp_coalesced_query_schedule.svg)

## 1. How Flash Attention Computes Query Blocks

For one batch and head, a task owns a query block `Q` of `BM` rows. It visits `K` and `V` in tiles of `BN` keys. `HD` is the number of elements in each query, key, or value row. The common configuration uses contiguous FP16 tensors in `[batch, head, sequence, head_dimension]` order, with 128 batches, eight heads, full key tiles, noncausal attention and no dropout.

| Head dimension | Query rows per block (`BM`) | Keys per tile (`BN`) |
| ---: | ---: | ---: |
| 64 | 128 | 256 |
| 128 | 128 | 128 |

Each query row carries a running maximum `m`, a running sum `l`, and an FP32 output accumulator `Oacc`. The maximum keeps the exponential weights in range. When a new tile increases the maximum, `alpha` rescales the sum and accumulator from the preceding tiles.

![Flash Attention pseudocode for one query block, with the per-tile loop and the final O and M calculations.](figures/cvp_query_block_calculation.svg)

The example uses the kernel's scale of `0.5`. The matcher reads the scale and initial values from the program. For a finite first tile maximum, `alpha` is zero on the first iteration. The row sum consumes the FP32 weights before conversion to FP16. The final division normalizes the output across all key tiles, and `M` holds one log-sum-exp value per query row.

The diagram shows how Ascend maps this calculation onto Cube and Vector for one key tile. The FP32 weights feed the row sum, while the FP16 weights feed the second matmul.

![Flash Attention dataflow for one key tile](figures/cvp_attention_dataflow.svg)

### Where the data lives in Ascend

| Hardware | Role in the calculation |
| --- | --- |
| AIC (Cube) | Executes the QK and PV matrix multiplications on the same matrix engine. |
| AIV (Vector) | Computes softmax and updates the output. Two Vector subcores partition the query rows. |
| UB (unified buffer) | Holds Vector inputs, intermediate tiles, row state and final output buffers. |
| L1 | Stages matrix operands, including Q and the packed P tile for PV. |
| L0A and L0B | Feed the Cube matmul operands. A reusable Q tile can occupy a reserved part of L0B. |
| L0C and FIX | Cube writes its result into L0C. FIX transfers it to its destination. A new writer waits until FIX has finished reading any range it will reuse. |

## 2. Timing results

### FA timing by configuration

| causal | batch_size | num_heads | context_len | head_dim | AscendC | DCVP | reference CVPipline | CVPipline Opt (our impl) | AscendC/NEW | AscendC/CVPipeline | AscendC/DCVP | NEW Gain vs CVPipeline |
| ------ | ---------- | --------- | ----------- | -------- | ------: | ---: | ------------------: | ----------------------: | ----------: | -----------------: | -----------: | ---------------------: |
| FALSE | 128 | 8 | 1024 | 64 | 1125.78 | 1811.407 | 1625.981 | 1299.8402 | 86.61% | 69.24% | 62.15% | <span class="cvp-ratio-above">20.06%</span> |
| FALSE | 128 | 8 | 1024 | 128 | 1676.25 | 2207.955 | 2058.895 | 2131.00605 | 78.66% | 81.42% | 75.92% | <span class="cvp-ratio-below">-3.50%</span> |
| FALSE | 128 | 8 | 2048 | 64 | 4617.42 | 6902.419 | 6160.721 | 5227.44215 | 88.33% | 74.95% | 66.90% | <span class="cvp-ratio-above">15.15%</span> |
| FALSE | 128 | 8 | 2048 | 128 | 6758 | 7962.727 | 7582.069 | 7934.0392 | 85.18% | 89.13% | 84.87% | <span class="cvp-ratio-below">-4.64%</span> |
| FALSE | 128 | 8 | 4096 | 64 | 17762.7 | 26853.275 | 23941.294 | 20583.3023 | 86.30% | 74.19% | 66.15% | <span class="cvp-ratio-above">14.03%</span> |
| FALSE | 128 | 8 | 4096 | 128 | 26088.8 | 30268.474 | 29010.056 | 30065.60395 | 86.77% | 89.93% | 86.19% | <span class="cvp-ratio-below">-3.64%</span> |
| FALSE | 128 | 8 | 8192 | 64 | 74862.1 | 105938.248 | 94726.822 | 85340.63845 | 87.72% | 79.03% | 70.67% | <span class="cvp-ratio-above">9.91%</span> |
| FALSE | 128 | 8 | 8192 | 128 | 111107 | 123862.524 | 120202.459 | 117962.677 | 94.19% | 92.43% | 89.70% | <span class="cvp-ratio-above">1.86%</span> |
| FALSE | 128 | 8 | 16384 | 64 | 378305 | 455950.27 | 452623.74 | 415423.6928 | 91.06% | 83.58% | 82.97% | <span class="cvp-ratio-above">8.22%</span> |
| FALSE | 128 | 8 | 16384 | 128 | 580047 | 581586.249 | 616876.334 | 597636.5085 | 97.06% | 94.03% | 99.74% | <span class="cvp-ratio-above">3.12%</span> |
| FALSE | 128 | 8 | 32768 | 64 | 1749250 | 1892967.909 | 1933589.544 | 1833593.784 | 95.40% | 90.47% | 92.41% | <span class="cvp-ratio-above">5.17%</span> |

<style>
.cvp-ratio-above, .cvp-ratio-below {
  border-radius: .25em;
  padding: .08em .32em;
  font-weight: 600;
}
.cvp-ratio-above {
  color: #166534;
  background-color: #dcfce7;
}
.cvp-ratio-below {
  color: #991b1b;
  background-color: #fee2e2;
}
</style>

### Customer kernels

| Name | caseid | ref correctness | new correctness | correctness changed | Median kernel time Ref µs | Median kernel time New µs | Ref/New |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| rope_kernel | `tests/test_rope_npu.py::test_perf` | Pass | Pass | FALSE | 20.1395 | 19.9185 | <span class="cvp-ratio-above">101.11%</span> |
| softcap_bwd_kernel | `tests/test_softcap_npu.py::test_perf` | Pass | Pass | FALSE | 5.4575 | 5.604 | <span class="cvp-ratio-below">97.39%</span> |
| softcap_fwd_kernel | `tests/test_softcap_npu.py::test_perf` | Pass | Pass | FALSE | 5.13 | 5.124 | <span class="cvp-ratio-above">100.12%</span> |
| fused_matmul_bwd_b_kernel | `tests/test_fused_matmul_npu_v3.py::test_perf` | Pass | Pass | FALSE | 4.339 | 4.4135 | <span class="cvp-ratio-below">98.31%</span> |
| fused_matmul_bwd_w_kernel | `tests/test_fused_matmul_npu_v3.py::test_perf` | Pass | Pass | FALSE | 5.5465 | 5.5335 | <span class="cvp-ratio-above">100.23%</span> |
| fused_matmul_bwd_x_kernel | `tests/test_fused_matmul_npu_v3.py::test_perf` | Pass | Pass | FALSE | 7.7105 | 7.6415 | <span class="cvp-ratio-above">100.90%</span> |
| fused_matmul_fwd_kernel | `tests/test_fused_matmul_npu_v3.py::test_perf` | Pass | Pass | FALSE | 62.3665 | 62.306 | <span class="cvp-ratio-above">100.10%</span> |
| FlashAttention precision | `fa-opt/test_fa_precision.py::test_flash_attention` | Pass | Pass | FALSE | #N/A | #N/A | #N/A |
| FlexAttention Packed Triton forward (path total) | `FlexAttention/test_flex_attn.py::test_flex_attention[sparse]` | Pass | Pass | FALSE | 26965.4102 | 26596.6892 | <span class="cvp-ratio-above">101.39%</span> |
| FlexAttention Packed Triton backward (path total) | `FlexAttention/test_flex_attn.py::test_flex_attention[sparse]` | Pass | Pass | FALSE | 85740.4251 | 82947.8531 | <span class="cvp-ratio-above">103.37%</span> |
| FlexAttention AscendC forward (path total) | `FlexAttention/test_flex_attn.py::test_flex_attention[sparse]` | Pass | Pass | FALSE | 53582.8285 | 54345.4704 | <span class="cvp-ratio-below">98.60%</span> |
| FlexAttention AscendC backward (path total) | `FlexAttention/test_flex_attn.py::test_flex_attention[sparse]` | Pass | Pass | FALSE | 163956.8787 | 164144.043 | <span class="cvp-ratio-below">99.89%</span> |
| FlexAttention Packed Triton forward (path total) | `FlexAttention/test_flex_attn.py::test_flex_attention[stair]` | Pass | Pass | FALSE | 9026.4521 | 8920.2108 | <span class="cvp-ratio-above">101.19%</span> |
| FlexAttention Packed Triton backward (path total) | `FlexAttention/test_flex_attn.py::test_flex_attention[stair]` | Pass | Pass | FALSE | 27936.512 | 27640.2664 | <span class="cvp-ratio-above">101.07%</span> |
| FlexAttention AscendC forward (path total) | `FlexAttention/test_flex_attn.py::test_flex_attention[stair]` | Pass | Pass | FALSE | 21903.8925 | 22734.7965 | <span class="cvp-ratio-below">96.35%</span> |
| FlexAttention AscendC backward (path total) | `FlexAttention/test_flex_attn.py::test_flex_attention[stair]` | Pass | Pass | FALSE | 100308.2352 | 100242.8818 | <span class="cvp-ratio-above">100.07%</span> |
| FlexAttention Packed Triton forward (path total) | `FlexAttention/test_flex_attn.py::test_flex_attention[video_stair]` | Pass | Pass | FALSE | 9034.1063 | 8790.1077 | <span class="cvp-ratio-above">102.78%</span> |
| FlexAttention Packed Triton backward (path total) | `FlexAttention/test_flex_attn.py::test_flex_attention[video_stair]` | Pass | Pass | FALSE | 27925.5466 | 27385.1357 | <span class="cvp-ratio-above">101.97%</span> |
| FlexAttention AscendC forward (path total) | `FlexAttention/test_flex_attn.py::test_flex_attention[video_stair]` | Pass | Pass | FALSE | 21840.9119 | 21462.6331 | <span class="cvp-ratio-above">101.76%</span> |
| FlexAttention AscendC backward (path total) | `FlexAttention/test_flex_attn.py::test_flex_attention[video_stair]` | Pass | Pass | FALSE | 100111.6486 | 100120.697 | <span class="cvp-ratio-below">99.99%</span> |
| FlexAttention Packed Triton forward (path total) | `FlexAttention/test_flex_attn.py::test_flex_attention[cross_sample_causal_video_bidir]` | Pass | Pass | FALSE | 48629.6158 | 47647.5182 | <span class="cvp-ratio-above">102.06%</span> |
| FlexAttention Packed Triton backward (path total) | `FlexAttention/test_flex_attn.py::test_flex_attention[cross_sample_causal_video_bidir]` | Pass | Pass | FALSE | 157404.0527 | 151771.9574 | <span class="cvp-ratio-above">103.71%</span> |
| FlexAttention AscendC forward (path total) | `FlexAttention/test_flex_attn.py::test_flex_attention[cross_sample_causal_video_bidir]` | Pass | Pass | FALSE | 80780.6396 | 80679.7028 | <span class="cvp-ratio-above">100.13%</span> |
| FlexAttention AscendC backward (path total) | `FlexAttention/test_flex_attn.py::test_flex_attention[cross_sample_causal_video_bidir]` | Pass | Pass | FALSE | 210644.9738 | 210563.8428 | <span class="cvp-ratio-above">100.04%</span> |

### Q3 CV kernels

| Name | caseid | ref correctness | new correctness | correctness changed | Median kernel time Ref µs | Median kernel time New µs | Ref/New |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| \_hstu_attn_bwd | `tests/recsys_perf/test_hstu_attention_perf.py::test_hstu_attention_perf[b8-s2048-h4-d128]` | Pass | Pass | FALSE | 120.665 | 119.125 | <span class="cvp-ratio-above">101.29%</span> |
| chunk_gated_delta_product_fwd_kernel_h_blockdim64 | `tests/fla_perf/test_chunk_gated_delta_product_fwd_kernel_h_blockdim64_fp64_perf.py::test_chunk_gated_delta_product_fwd_kernel_h_blockdim64_perf[B2-T1024-H16-D64-num_householder2]` | Pass | Pass | FALSE | 133.656 | 134.219 | <span class="cvp-ratio-below">99.58%</span> |
| chunk_gated_delta_rule_fwd_kernel_h_blockdim64 | `tests/fla_perf/kda_kernels/chunk_gated_delta_rule_fwd_h/test_chunk_gated_delta_rule_fwd_h_perf.py::test_chunk_gated_delta_rule_fwd_h_perf[shape2]` | Missing fixture | Missing fixture | FALSE | #N/A | #N/A | #N/A |
| chunk_gla_bwd_kernel_dA | `tests/fla_perf/test_chunk_gla_bwd_kernels_perf.py::test_chunk_gla_bwd_kernel_dA_perf[B1-T4096-H4-K96-V128-float32]` | Pass | Pass | FALSE | 16.655 | 16.029 | <span class="cvp-ratio-above">103.91%</span> |
| chunk_kda_bwd_kernel_intra | `tests/fla_perf/kda_kernels/chunk_kda_bwd_kernel_intra/test_chunk_kda_bwd_kernel_intra_perf.py::test_chunk_kda_bwd_kernel_intra_perf[other-shape6]` | Missing fixture | Missing fixture | FALSE | #N/A | #N/A | #N/A |
| chunk_kda_fwd_kernel_inter_solve_fused | `tests/fla_perf/kda_kernels/chunk_kda_fwd_kernel_inter_solve_fused/test_chunk_kda_fwd_kernel_inter_solve_fused_perf.py::test_chunk_kda_fwd_kernel_inter_solve_fused_perf[shape10]` | Missing fixture | Missing fixture | FALSE | #N/A | #N/A | #N/A |
| parallel_nsa_bwd_kernel_dq | `tests/fla_perf/test_parallel_nsa_bwd_dq_kernel_perf.py::test_parallel_nsa_bwd_dq_kernel_perf[B2-T320-H1-HQ32-D100-S16-bs32-s0.1-float16]` | Pass | Pass | FALSE | 51.536 | 53.447 | <span class="cvp-ratio-below">96.42%</span> |
| parallel_nsa_compression_fwd_kernel | `tests/fla_perf/test_nsa_compression_kernels_perf.py::test_nsa_compression_fwd_kernel_perf[B1-T4096-H4-HQ64-K64-V64-BS32-scale0.1-bfloat16]` | Pass | Pass | FALSE | 746.434 | 725.588 | <span class="cvp-ratio-above">102.87%</span> |
| parallel_nsa_fwd_kernel | `tests/fla_perf/test_parallel_nsa_fwd_kernel_perf.py::test_parallel_nsa_fwd_perf[B2-T320-H1-HQ32-D100-S16-bs32-s0.1-float16]` | Pass | Pass | FALSE | 61.703 | 61.973 | <span class="cvp-ratio-below">99.56%</span> |

## 3. Where the implementation changes the compiler

### 3.1 The pipeline this work extends

The diagrams show the base flow on the left and the flow with our changes on the right. In either column, follow the arrows within each row and read the phases from top to bottom. **Gray** marks unchanged steps, **blue** marks modified steps, and **green** marks added steps.

#### Triton backend

![Triton backend before and after the CVPipeline changes. Both flows lower Triton IR to ttadapter. The updated flow adds the toolchain fingerprint and forwards CVP options.](figures/cvp_triton_backend_comparison.svg)

Both flows pass `ttadapter` and compiler options to `bishengir-compile`. The new **toolchain fingerprint** adds a hash of the selected compiler and its device libraries and templates to Triton's JIT cache key. If those files change, the next compilation request uses a new key and builds a fresh kernel. [Triton backend](../../third_party/ascend/backend/compiler.py) · [Toolchain fingerprint](../../third_party/ascend/backend/toolchain.py)

#### AscendNPU-IR compiler

The native pipeline builds on A5 with Skew CVPipeline, which lets Cube and Vector work on different key tiles at the same time. Cache and overlap rewrites apply when their checks pass.

![AscendNPU-IR base pipeline alongside the pipeline with our changes, from Skew scheduling through device lowering. Gray shows unchanged steps, blue shows modified steps, and green shows added steps.](figures/cvp_pipeline_integration.svg)

### 3.2 Modules added and changed

<style>
.cvp-module-layout {
  container: cvp-modules / inline-size;
  display: flex;
  flex-wrap: wrap;
  gap: 1.5rem;
}
.cvp-module-text {
  flex: 3 1 28rem;
  min-width: 0;
  overflow-wrap: anywhere;
}
.cvp-module-diagram {
  flex: 2 1 20rem;
  min-width: 0;
  container-type: inline-size;
}
.cvp-module-diagram a {
  display: block;
}
.cvp-module-diagram img {
  display: block;
  width: 100%;
  height: auto;
  max-height: calc(100vh - 2rem);
  object-fit: contain;
}
@container cvp-modules (min-width: 49.5rem) {
  .cvp-module-diagram a {
    position: sticky;
    top: max(1rem, calc(50vh - 50cqw * var(--cvp-diagram-height-ratio)));
  }
}
</style>

<div class="cvp-module-layout">
<div class="cvp-module-text">

#### Triton backend

Triton prepares the kernel and passes it to the Ascend compiler.

| File | Status | What changed and why |
| --- | --- | --- |
| [`toolchain.py`](../../third_party/ascend/backend/toolchain.py) | Added | Hash the compiler and device templates so changes trigger recompilation even when file paths stay the same. |
| [`compiler.py`](../../third_party/ascend/backend/compiler.py) | Changed | Validate and forward the requested CVP options so the native compiler runs the passes the caller selected. |

</div>

<aside class="cvp-module-diagram" aria-label="Triton backend pipeline diagram" style="--cvp-diagram-height-ratio: calc(216 / 1270);">
<a href="figures/cvp_triton_backend_comparison.svg" title="Open the full-size Triton backend pipeline diagram">
<img src="figures/cvp_triton_backend_comparison.svg" alt="Open the full-size Triton backend before and after pipeline diagram">
</a>
</aside>
</div>

<div class="cvp-module-layout">
<div class="cvp-module-text">

#### AscendNPU-IR compiler

AscendNPU-IR schedules the work, plans memory, and generates device code.

#### <u>Prepare the stage plan</u>

The compiler records what each stage does and which values it passes on.

| File | Status | What changed and why |
| --- | --- | --- |
| [`CubeVectorPipelineAnalysis.cpp`][cvp-stage-analysis] | Added | Record stages and the values they share so the scheduler can keep producers and readers in order. |
| [`RunningSoftmaxPattern.cpp`][cvp-softmax-pattern] | Added | Identify the running max, sum, and output update so the compiler rewrites only matching softmax loops. |
| [`CVPipelinePrepare.cpp`][cvp-plan-prepare] | Added | Save the plan and mark key operations so later passes can find the same stages after scheduling. |

#### <u>Schedule with Skew</u>

With Skew, Cube can compute scores for the next key tile while Vector computes softmax for the current tile.

| File | Status | What changed and why |
| --- | --- | --- |
| [`CVPipelining.cpp`][cvp-skew] | Changed | Keep the stage markers so the verifier can match the scheduled operations to the original plan. |
| [`WorklistBuilder.cpp`][cvp-worklist] | Changed | Let a later Vector stage read the previous tile’s state after an earlier stage computes this tile’s update. Preload shifts the stages only after the compiler sets up storage for the state. |

#### <u>Reposition preload work</u>

This pass can move a calculation from an earlier stage to a later one, closer to where it is used.

| File | Status | What changed and why |
| --- | --- | --- |
| [`RepositionPreloadWork.cpp`][cvp-reposition] | Changed | Block moves that change which stage produces the next tile’s state, since that would fail verification and block loop coalescing. |

#### <u>Verify the stage plan</u>

The verifier checks that the scheduled loop still follows the plan.

| File | Status | What changed and why |
| --- | --- | --- |
| [`CVPipelinePrepare.cpp`][cvp-plan-prepare] | Added | Stop if the stages, the values they share, or the buffers they use no longer match the plan. Later rewrites use that plan. |

#### <u>Rewrite the QK and P layouts</u>

Cube can store the same scores in an order that is easier for Vector to use.

| File | Status | What changed and why |
| --- | --- | --- |
| [`CVPReductionLayout.cpp`][cvp-layout] | Added | Store scores by key so each Vector lane can subtract its query’s maximum without a broadcast. Update P so PV still reads the right weights. |

#### <u>Coalesce query and key-tile loops</u>

With separate loops, the pipeline finishes one query block before it starts the next. Loop coalescing, also called loop flattening, combines the query and key-tile loops into one.

| File | Status | What changed and why |
| --- | --- | --- |
| [`CVPLoopCoalescing.cpp`][cvp-coalescing] | Added | Picks a rewrite that fits the stage plan so the two loops can run as one. |
| [`CVPCompactScheduling.cpp`][cvp-compact] | Added | flattens loops that compute running softmax. Cube can start the next query while Vector finishes the current one. |
| [`CVPStageIndexing.cpp`][cvp-indexing] | Added | Finds the query and tile for each stage. At the same step, Cube can work on Q1’s first tile while Vector computes softmax on Q0’s last tile. |
| [`CVPStageStreamUtils.cpp`][cvp-stream] | Added | Builds and checks the general version of the flattened loop, including which values need to be saved for later stages. |

#### <u>Rewrite scores and softmax</u>

Vector can do more work before it writes a temporary value to memory.

| File | Status | What changed and why |
| --- | --- | --- |
| [`HFusionRegbasePipelines.cpp`][cvp-hfusion-pipeline] | Changed | [Test Infra] Add an entry point so MLIR tests can build Vector functions directly from prepared IR and check this step on its own. |
| [`CVPVectorPatternRewrite.cpp`][cvp-vector] | Added | Fuse Vector functions and recompute scaled scores to save UB reads and writes. Store two keys at a time. unroll the sum loop (partially - not full unroll) and use two independent sums so additions can overlap. |

#### <u>Define state and output buffers</u>

Two queries can be active at once, so each needs its own space.

| File | Status | What changed and why |
| --- | --- | --- |
| [`CVPOutputStorage.cpp`][cvp-output] · [`OutputStorage.cpp`][cvp-output-impl] | Added | Give even and odd queries separate output buffers, the finished ouput `O` and long-sum-exp `M`, so each result stays intact until it is stored. |
| [`CVPStateStorage.cpp`][cvp-state] · [`StateStorage.cpp`][cvp-state-impl] | Added | Give each active query its own state buffers, running max `m` , the sum `l` and the output acc `Oacc` ,so one query cannot overwrite values another query still needs. |
| [`Storage.h`][cvp-storage-header] | Added | Declare the shared functions so both storage passes can call them. |

#### <u>Recognize explicit buffer banks</u>

When a pass replaces a buffer, it needs to keep the information that later passes use.

| File | Status | What changed and why |
| --- | --- | --- |
| [`FoldUnitDims.cpp`][cvp-fold] | Changed | Keep the buffer’s memory space, alignment, and other settings when removing a dimension of size one. |
| [`BubbleUpExtractSlice/`][cvp-bubble] | Changed | Keep the buffer marks when moving a slice so the planner can still identify the right bank. |
| [`MarkMultiBuffer.cpp`][cvp-mark-mb] | Changed | Skip automatic double buffering for banks that already switch between even and odd queries . |
| [`MarkTightlyCoupledBuffer.cpp`][cvp-mark-tcb] | Changed | Let the planner reuse scratch space used by just one stage. Keep buffers shared across cores protected. |
| [`VFOperandSubstitution.cpp`][cvp-vf] | Changed | Check who still reads the original buffer before substituting it. This keeps it from being overwritten too early. |

#### <u>Prepare the Cube cache</u>

If several matmuls use the same B operand, Cube can load B once and reuse it.

| File | Status | What changed and why |
| --- | --- | --- |
| [`CVPInvariantCache.cpp`][cvp-cache] | Added | Check that B fits in L0B next to the other operands before skipping repeat copies from L1. |
| [`CVPInvariantOperand.cpp`][cvp-invariant-operand] | Added | Track whether B has been loaded, even through branches. The first matmul loads B and later ones reuse it. |
| [`CVPCubeAddressAnalysis.h`][cvp-address] | Added | Compare address ranges to check whether two operations would access the same part of local memory. |
| [`CVPCubeResourcePlan.h`][cvp-resources] | Added | Use the same size and alignment rules in the compiler and the device routine so they agree where B fits. |
| [`CVPInvariantCacheContract.h`][cvp-cache-contract] | Added | Save the cache details in the IR so later passes know which operand is cached and where it lives. |

#### <u>Forward eligible copies</u>

A Vector function can sometimes read or write a buffer directly and save a copy.

| File | Status | What changed and why |
| --- | --- | --- |
| [`CVPStateCopyForward.cpp`][cvp-copy-forward] | Added | Read the old accumulator directly before it is overwritten. Write the final result straight to its output buffer. |
| [`CVPStateForwarding.cpp`][cvp-softmax-forward] | Added | Write accumulator updates straight to their bank, and read the sum and maximum from the banks that already hold them. |
| [`CVPCopyForwardUtils.h`][cvp-forward-utils] | Added | Check who reads or writes the same buffer so removing a copy keeps the right values. |
| [`CVPStageScope.h`][cvp-stage-scope] | Added | Check which stage owns an operation so the rewrite happens in the right stage. |

#### <u>Plan local memory and preserve synchronization</u>

The planner assigns offsets in local memory. Cube and Vector still need to know when each buffer is ready.

| File | Status | What changed and why |
| --- | --- | --- |
| [`PlanMemory.cpp`][cvp-memory] | Changed | [Bug Fix] Keep the planner from giving two buffers the same address while both are still needed. |
| [`PassManager.cpp`][cvp-manager] | Changed | [Bug Fix] Put the backup functions back after a rewrite. The synchronization pass uses them to see which stage depends on which. |

#### <u>Shift preload stages</u>

Preload starts stages at different times so they can work on different tiles. A stage is skipped when it has no tile to process. For example, Vector is skipped on the first step, when Cube starts the first tile.

| File | Status | What changed and why |
| --- | --- | --- |
| [`CreatePreload.cpp`][cvp-preload] | Changed | Follow copies to find the last valid state buffer. If a stage is skipped, use that buffer so the next iteration gets the right value. The pass checks this before shifting the stages. |

Suppose buffer `A` holds the last valid state. Buffer `B` would hold the update if the stage ran. The copy writes to buffer `C`, which the next iteration reads.

| When the stage is skipped | Copy | What the next iteration gets |
| --- | --- | --- |
| Before the fix | Could copy `B → C` | `B` has no new value because the stage was skipped. |
| After the fix | Copies `A → C` | `C` gets the last valid state from `A`. |

#### <u>Verify the cache and overlap Cube with FIX</u>

Cube can start the next matmul while FIX transfers the previous result. The inputs must be ready and the results must use separate L0C areas.

| File | Status | What changed and why |
| --- | --- | --- |
| [`CVPInvariantCache.cpp`][cvp-cache] | Added | Check the addresses and signals before removing a wait. Keep the final signals Vector needs to finish. |

#### <u>Select the device matmul helper</u>

The compiler picks the routine that runs each Cube matmul on the device.

| File | Status | What changed and why |
| --- | --- | --- |
| [`HIVMMacroOps.td`][cvp-mmad-definition] · [`HIVMMacroOps.cpp`][cvp-mmad] | Changed | Add the cache inputs to `mmadL1` and check that the compiler can use them safely. |
| [`HIVMToStandard.cpp`][cvp-lowering] | Changed | Tell the device routine whether to copy B and where it lives in L0B. |
| [`LibraryFunctionOpInterfaceImpl.cpp`][cvp-library] | Changed | Pick the routine that can reuse B whenever a matmul is marked for caching. |
| [`LocalMmad.cpp`][cvp-local-mmad] | Changed | Copy B from L1 on first use. Later calls read it from L0B and save the transfer. |
| [`Template/CMakeLists.txt`][cvp-template-build] | Changed | Rebuild the device routine when the shared cache layout rules change. |

#### <u>Shared compiler setup</u>

The compiler needs to know which passes to run and when to run them.

| File | Status | What changed and why |
| --- | --- | --- |
| [`BiShengIRCompileMain.cpp`][cvp-driver] | Changed | Check the options together so each optimization has the settings it needs. |
| [`Options.td`][cvp-options] | Changed | Add the flags Triton uses to request the optimizations. |
| [`Passes.td`][cvp-passes] · [`Passes.h`][cvp-passes-header] | Changed | Register the passes so the compiler and tests can run them. |
| [`HIVMRegbasePipelines.cpp`][cvp-hivm-pipeline] | Changed | Make the plan before Skew and check it afterward. The layout and loop rewrites use the checked plan. |
| [`PassPipeline.cpp`][cvp-driver-pipeline] | Changed | Rewrite Vector work before tensors become buffers. Check Cube addresses and signals after memory and synchronization are set up. |
| [`Analysis/CMakeLists.txt`][cvp-analysis-build] · [`Transforms/CMakeLists.txt`][cvp-transforms-build] | Changed | Add the new source files to the build so the compiler can use them. |

Tests cover stage planning, Flash Attention rewrites, operand caching, and backend options, memory policy and toolchain identity. [Stage planning][cvp-plan-tests] · [Flash Attention rewrites][cvp-fa-tests] · [Operand caching][cvp-cache-tests] · [Triton backend tests](../../third_party/ascend/unittest/pytest_ut/)

</div>

<aside class="cvp-module-diagram" aria-label="AscendNPU-IR pipeline diagram" style="--cvp-diagram-height-ratio: calc(696 / 1270);">
<a href="figures/cvp_pipeline_integration.svg" title="Open the full-size AscendNPU-IR pipeline diagram">
<img src="figures/cvp_pipeline_integration.svg" alt="Open the full-size AscendNPU-IR before and after pipeline diagram">
</a>
</aside>
</div>

### 3.3 Modules removed or replaced

The upstream diff shows zero deleted source files. The comparison uses Triton `3f8a57446` to `09dc48ae1` and AscendNPU-IR `89b2594fc` to `4986ef45a`.

[cvp-a5]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/include/bishengir/Target/NPU/NPUArchitectureFeatures.td
[cvp-hivm-pipeline]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Pipelines/regbase/HIVMRegbasePipelines.cpp
[cvp-driver-pipeline]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Tools/bishengir-compile/regbase/PassPipeline.cpp
[cvp-stage-analysis]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Analysis/CubeVectorPipelineAnalysis.cpp
[cvp-softmax-pattern]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Analysis/RunningSoftmaxOpt/RunningSoftmaxPattern.cpp
[cvp-plan-prepare]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/CVPipelinePrepare.cpp
[cvp-coalescing]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/CVPLoopCoalescing.cpp
[cvp-indexing]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/CVPStageIndexing.cpp
[cvp-stream]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/CVPStageStreamUtils.cpp
[cvp-compact]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/RunningSoftmaxOpt/CVPCompactScheduling.cpp
[cvp-layout]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/RunningSoftmaxOpt/CVPReductionLayout.cpp
[cvp-vector]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/RunningSoftmaxOpt/CVPVectorPatternRewrite.cpp
[cvp-output]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/CVPOutputStorage.cpp
[cvp-state]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/CVPStateStorage.cpp
[cvp-copy-forward]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/CVPStateCopyForward.cpp
[cvp-softmax-forward]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/RunningSoftmaxOpt/CVPStateForwarding.cpp
[cvp-cache]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/CVPInvariantCache.cpp
[cvp-invariant-operand]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/CVPInvariantOperand.cpp
[cvp-cache-contract]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/include/bishengir/Dialect/HIVM/IR/CVPInvariantCacheContract.h
[cvp-address]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/CVPCubeAddressAnalysis.h
[cvp-resources]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/include/bishengir/Dialect/Utils/CVPCubeResourcePlan.h
[cvp-plan-tests]: https://gitcode.com/ebraheema/AscendNPU-IR/tree/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/test/Dialect/HIVM/CVPipelinePlan
[cvp-fa-tests]: https://gitcode.com/ebraheema/AscendNPU-IR/tree/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/test/Dialect/HIVM/CVPAttention
[cvp-cache-tests]: https://gitcode.com/ebraheema/AscendNPU-IR/tree/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/test/Dialect/HIVM/InvariantOperandCache
[cvp-options]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/include/bishengir/Tools/bishengir-compile/Options.td
[cvp-passes]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/include/bishengir/Dialect/HIVM/Transforms/Passes.td
[cvp-driver]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Tools/bishengir-compile/regbase/BiShengIRCompileMain.cpp
[cvp-skew]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/CVPipelining.cpp
[cvp-worklist]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Utils/WorklistBuilder.cpp
[cvp-reposition]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/RepositionPreloadWork.cpp
[cvp-preload]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/CreatePreload.cpp
[cvp-fold]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HFusion/Transforms/FoldUnitDims.cpp
[cvp-bubble]: https://gitcode.com/ebraheema/AscendNPU-IR/tree/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/BubbleUpExtractSlice
[cvp-mark-mb]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/MarkMultiBuffer.cpp
[cvp-mark-tcb]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/MarkTightlyCoupledBuffer.cpp
[cvp-memory]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/PlanMemory.cpp
[cvp-vf]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/VFOperandSubstitution.cpp
[cvp-manager]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Pass/PassManager.cpp
[cvp-mmad]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/IR/HIVMMacroOps.cpp
[cvp-library]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/IR/LibraryFunctionOpInterface/LibraryFunctionOpInterfaceImpl.cpp
[cvp-lowering]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Conversion/HIVMToStandard/regbase/HIVMToStandard.cpp
[cvp-local-mmad]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Template/lib/RegBase/Cube/LocalMmad.cpp
[cvp-template-build]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Template/CMakeLists.txt
[cvp-output-impl]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/RunningSoftmaxOpt/OutputStorage.cpp
[cvp-state-impl]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/RunningSoftmaxOpt/StateStorage.cpp
[cvp-storage-header]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/RunningSoftmaxOpt/Storage.h
[cvp-forward-utils]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/CVPCopyForwardUtils.h
[cvp-stage-scope]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/regbase/CVPStageScope.h
[cvp-passes-header]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/include/bishengir/Dialect/HIVM/Transforms/Passes.h
[cvp-hfusion-pipeline]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HFusion/Pipelines/regbase/HFusionRegbasePipelines.cpp
[cvp-mmad-definition]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/include/bishengir/Dialect/HIVM/IR/HIVMMacroOps.td
[cvp-analysis-build]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Analysis/CMakeLists.txt
[cvp-transforms-build]: https://gitcode.com/ebraheema/AscendNPU-IR/blob/4986ef45a434d52d7edf4a85e8bf3e22a9e8eef5/bishengir/lib/Dialect/HIVM/Transforms/CMakeLists.txt

## 4. How the compiler builds the pipeline

| Compiler step | What it does and why it runs here |
| --- | --- |
| Recognize the loop | `CVPipelinePreparePass` records an ordered chain of Cube and Vector stages, the values passed between them and the state carried between tiles. A matched running-softmax recurrence adds the roles of QK, P, PV and the accumulator. |
| Schedule and verify | Skew scheduling assigns each stage to a core and a pipeline step. The verifier compares the scheduled operations with the recorded stage order, matrix dimensions, dependencies, carried values and memory origins. |
| Choose the layout and combine loops | While Cube and Vector are still in one function, the compiler rewrites the connected score/P layout and coalesces the query loop with its key-tile loop. |
| Rewrite Vector work | After HFusion has built and vectorized the vector functions (VFs), the compiler can fuse their producers and consumers. It gives output and loop-carried state explicit destinations while tensor values are still visible. |
| Place buffers and synchronize | After bufferization, copy forwarding can redirect reads and writes to their final buffers. The local memory planner assigns offsets. Preload and synchronization establish when a stage may read a buffer or reuse it. |
| Lower Cube work | The compiler verifies cache ranges and completion events, applies the eligible readiness, overlap and drain rewrites, and selects the device matmul helpers. |

### Recognition and verification

`CubeVectorPipelineInfo` describes an eligible `scf.for` as alternating Cube and Vector stages. Each Cube stage has its own matrix dimensions and operands. Each Vector stage consumes a result from the preceding Cube stage. A subsequent Cube stage takes at least one operand from the preceding Vector stage. This also describes kernels with more than two matmuls.

The analysis follows tensor values, supported whole-buffer views and transfers with a unique writer. It records a producer and consumer for each dependency and the initial and yielded values for each loop-carried argument. An escaping alias, ambiguous writer or unknown side effect prevents the analysis from establishing those facts.

For running softmax, `matchRunningSoftmaxPattern` additionally traces the maximum, exponential, FP32 sum, FP16 cast and rescaled accumulator update. It checks that the narrowed weights reach the PV matmul. Each rewrite then checks the dimensions, types, uses and storage it needs. The structural plan can still describe a loop that has no running-softmax pattern.

Preparation attaches `hivm.cvp.plan` to a recognized loop and tags stage anchors with `hivm.cvp.stage`. After scheduling, a missing stage, changed dependency or invalid memory assignment fails verification. Later passes consume the verified summary and check the operations they intend to change.

### How several CVPipeline passes verify rewrites

The score-layout, loop-coalescing, copy-forwarding and Cube-cache passes each rewrite a private copy of the module. They apply the changes to the live IR only after verification succeeds.

The compiler also keeps a backup of the mixed Cube/Vector function for delayed cross-core synchronization. When a pass replaces the module body, the pass manager restores the filtered backup functions so the synchronization pass can trace the original stage dependencies.

## 5. Score layout and Vector work

### Keep one query row per Vector lane

Logically, `Q @ Kᵀ` gives a score tile indexed as `[query, key]`. The reduction-major rewrite makes Cube compute `K @ Qᵀ`, producing the scores directly as `[key, query]`. For `BM=128` and `BN=256`, the tile is `[256,128]`. With the query rows split over two Vector subcores, each subcore handles `[256,64]`.

**Score tile for two queries and three keys**

![Query-major and key-major layouts of the same score tile](figures/cvp_score_tile_layout.svg)

**Key-major layout avoids broadcasting each query's maximum across Vector lanes before subtraction.** Suppose the numbers above are the first tile of scaled scores. Both layouts subtract `m_new` before computing the exponential.

![Subtracting each query maximum in the two score layouts](figures/cvp_softmax_subtract.svg)

Vector loads `[3, 30]` once and reuses it for every key. Each lane subtracts its own query's maximum. The pass also adjusts the reduction axis, buffer shapes and P packing. PV reads the packed tile with `a_transpose` to compute `P @ V`.

### Vector Optimizations After the Layout Change

With one query per Vector lane, the compiler can change where scores are scaled, how weights reach Cube, and how the row maximum and sum are computed.

#### Recompute scaled scores where they are used

Both the row maximum and the exponential weights use the scaled scores. Take one query with raw QK scores `[2, 6, 4]` and scale `0.5`.

![Storing the scaled tile in UB or recomputing it at each use](figures/cvp_scaled_score_recomputation.svg)

Repeating the multiply saves a full-tile write and two reads of the scaled temporary. The compiler checks that the raw QK tile stays available to both readers. Cube computes QK once.

#### Scale the maximum once per query row

The maximum calculation can do less work still. A positive scale preserves the order of the scores, so Vector can find the largest raw score first.

![Scaling every score and scaling the tile maximum](figures/cvp_scale_tile_maximum.svg)

For this row, the maximum calculation goes from three multiplies to one. The exponential calculation still scales each score. The rewrite requires a positive finite scale and a compatible initial maximum.

#### Fuse the functions that produce weights

One Vector function computes the FP32 exponential weights. Another uses them for the row sum and the FP16 weights that PV needs. Fusion lets both uses read the result directly.

![Separate and fused Vector functions for exponential weights](figures/cvp_vector_weight_fusion.svg)

The intermediate FP32 tile disappears. When all the uses match, the compiler also brings the maximum and running-state update into the fused function. The sum uses the full-precision weights before rounding.

#### Pack two keys into one dense store

Each of the 64 Vector lanes produces one FP16 weight for its query. With 128 keys, Vector pairs key 0 with key 64, key 1 with key 65, and so on. Here `A` and `B` are the 64 weights for the first pair.

![One key per Vector store and two keys per Vector store](figures/cvp_dense_p_store.svg)

Inside the Vector function, `VFDeInterleaveOp(DENSE)` packs the 64 FP16 weights from `A` and the 64 from `B` into one vector with 128 consecutive lanes. A single **`vector.transfer_write`** writes that packed vector to the slice for this key pair in the same P buffer in UB. Each key pair uses a different slice. The buffer can still have padding between rows.

Two copies then place the groups into two subviews of the same L1 destination so Cube reads P in the order required for `P × V`. The compiler updates the buffer strides and the Vector function arguments to match this layout.

#### Split the reduction into two chains

With one running sum, each addition waits for the previous one. With two partial sums, Vector can advance one chain independently of the other and add their results at the end. For example, take four FP32 contributions to one query's row sum.

![One chain and two chains for a row sum](figures/cvp_two_reduction_chains.svg)

The packed sum uses two key groups. The maximum similarly reduces four key groups on two chains, then takes the larger of the two results.

### Which optimizations can change rounding?

FP32 rounds each addition. Changing the order of additions can slightly change the running sum `l`. That difference can reach both kernel outputs because `O` uses `Oacc / l` and `M` uses `m + log(l)`. The common configuration enables sum reassociation and FMA through separate options.

| Permission | Optimization | Where rounding can change |
| --- | --- | --- |
| `allow_cvp_sum_reassociation=True` | Reduction-major layout | Transposing scores preserves their values. Reducing along the new axis can change the order in which Vector adds weights across keys. |
| `allow_cvp_sum_reassociation=True` | Dense-P pairwise sum | Vector adds the FP32 weights from two keys together before adding the pair to the running sum. This happens even with one reduction chain. The FP16 packing instruction only rearranges lanes. |
| `allow_cvp_sum_reassociation=True` | Two reduction chains | Each chain rounds its own partial sum. A final addition combines the two results. |
| `enable_fused_multiply_add=True` | Fused multiply-add (FMA) | An eligible update such as `alpha * Oacc + PV` can round once at the end. Separate multiply and add instructions round the product first and the sum again. |

**Example for one query row.** Give keys K0 through K3 the FP32 weights `[1, t, t, t]`, where `t = 2⁻²⁴`. Under round-to-nearest, ties-to-even, `1 + t` rounds to `1`. Pairing two small weights first gives `2t = 2⁻²³`, which is large enough to reach the next FP32 value above `1`.

![FP32 row sum with sequential additions and dense-P pairs](figures/cvp_sum_rounding.svg)

The two FP32 sums differ by one representable step in this example. The size and direction of the difference depend on the input values and the order of operations.

## 6. Scheduling across query blocks

The loop-coalescing pass (in MLIR terms called loop-coalescing while in LLVM called loop-flattening) combines a core's outer task loop and inner key-tile loop into one stream. `CVPStageIndexing` computes the task, tile and buffer slot for a given pipeline step. Each stage uses the coordinates for **its own** step. The table follows two query blocks, Q0 and Q1, with four key tiles each. Bold cells trace Q1’s first tile.

![Coalesced schedule for Q0 and Q1](figures/cvp_coalesced_query_schedule.svg)

The table gives logical tile assignments. QK and PV share one Cube engine, and actual issue times depend on data transfers and completion signals. QK starts Q1 at iteration 4. Vector finishes Q0’s last output update at iteration 6. The pass preserves the core's starting task and stride. Each stage resets state on its first local tile and finalizes on its last local tile where required.

The running-softmax path knows which stages own the maximum, sum and accumulator. The structural path uses stage dependencies to build a stream with one of three state models:

| State model | How a later iteration reads the correct value |
| --- | --- |
| `stateless` | Stages consume their tile inputs and publish results without carrying numerical state to another tile. |
| `stage_local` | The owning stage resets its value on the first tile and reads its private UB state on subsequent tiles. |
| `history` | A stage saves values in indexed UB buffers so later stages can read the required tile's value after the producer advances. The verifier checks the writer, reader and slot before shifted execution. |

### How Overlapping Queries Keep Their State

#### Keep the sum and maximum for each active query

The P stage updates one running sum `l` and one running maximum `m` per query row. In the schedule above, P starts Q1 at iteration 5. The output stage still needs Q0’s final sum and maximum at iteration 6. Two pairs of UB buffers let both queries keep their values.

![P stage and output stage using the query slots at iterations 4, 5 and 6](figures/cvp_query_state_slots.svg)

Each of the four buffers holds one FP32 value per local row. For 64 rows, each takes 256 bytes and all four use **1 KiB**. The output stage can use **one FP32 accumulator** (`Oacc`) because it finishes Q0 at iteration 6, then resets the accumulator for Q1 at iteration 7. At 64 local rows, `Oacc` uses 16 KiB for HD64 or 32 KiB for HD128.

#### Where each query block writes its results

After the last key tile, the query block’s attention output `O` and per-row log-sum-exp `M` are ready. Vector writes them to a pair of UB buffers, one for each result. The kernel then issues two UB-to-GM stores (`hivm.hir.store`), one to the `O` output tensor and one to the `M` output tensor in Ascend device global memory (GM).

![Even and odd UB pairs store each query’s output rows in GM](figures/cvp_query_output_banks.svg)

Q2 reuses UB pair 0 once Q0’s stores have finished reading it. Q3 does the same with Q1’s UB pair. Each query block has its own GM destination addresses, so Q0 and Q1 keep their stored results.

### Removing Copies from State and Output Buffers

Once a buffer’s readers and writers are known, the compiler can sometimes pass that buffer directly to a Vector function (VF). The four rewrites below target different copies.

#### Read the accumulator directly

`CVPStateCopyForward` removes a temporary copy of the **old** accumulator. Suppose an accumulator element holds 10. The update VF needs to read that 10 before the bank receives its next value.

![Reading the old accumulator before and after forwarding](figures/cvp_accumulator_snapshot_forward.svg)

The compiler checks that the VF only reads this input and that the bank keeps its value until all those reads finish.

#### Write the accumulator update directly

`CVPOutputCopyForward` changes where the VF writes the **new** accumulator. For example, if `alpha = 0.5`, old `Oacc = 10` and `PV = 3`, the update gives `0.5 × 10 + 3 = 8`.

![Writing the new accumulator before and after forwarding](figures/cvp_accumulator_update_forward.svg)

The compiler checks that the row update reads its inputs before overwriting them and that later users of the result can read it from the accumulator bank.

#### Write the final output directly

`CVPFinalOutputForward` removes a UB-to-UB copy on the **last** key tile. For Q1, `O[1]` is the selected UB output buffer. If the VF writes the complete output and the bank is safe to use, the compiler selects it before the VF call.

![Final output write before and after forwarding](figures/cvp_final_output_forward.svg)

#### Read the sum and maximum directly

`CVPScalarInputForward` removes copies of the **previous** row sum and maximum that the P stage needs to compute the next tile’s weights. For example, on Q1’s second tile, both inputs come from slot 1. Each line below represents all local query rows.

![Reading the sum and maximum before and after scalar-input forwarding](figures/cvp_scalar_input_forward.svg)

The first tile still uses the initial sum and maximum. On later tiles, the compiler removes these six copies when it can prove the VF reads the selected banks before the stage writes the new values. Across all four rewrites, an unknown memory access, an overlapping write or an intervening synchronization can prevent forwarding.

## 7. Cube operand caching and synchronization

### 7.1 Reusing Cube operands in L0B

Cube operand caching saves repeated transfers when several matrix multiplications use the same operand B. Cube loads the operand from L1 into L0B on its first use and reads the cached copy on later uses. The compiler checks that the value stays unchanged and that its L0B range fits alongside other live operands. The compiler and the device matmul template use the same size and alignment rules.

**Flash Attention example.** In the reduction-major QK matmul, Q is operand B. Query block Q0 uses the same Q tile with three different key tiles. PV uses a separate L0B range.

![Q transfers for three key tiles with and without Q caching](figures/cvp_cube_operand_cache.svg)

All three QK matmuls still run. Caching saves two L1-to-L0B copies of Q0 in this example.

The compiler also supports a function-wide cache when all Cube matmuls use one immutable B operand. For that path it tracks the first matmul that actually executes through loops and branches and checks that initialization completes before reuse.

The cache verifier checks ranges, initialization, the active query slot and the bank reuse protocol before helper lowering. In `cached` mode, a requested cache must match a supported layout. In `auto` mode, the compiler can use ordinary matmuls if the operand does not fit. A partially configured or inconsistent cache contract fails verification.

### 7.2 Overlapping Cube computation with result transfers

Cube writes each matrix result into L0C. FIX reads that result to transfer it out. While FIX is reading, Cube can start the next matmul if its inputs are ready and its result will go into a separate L0C range. If the new result would overwrite any data FIX is still reading, Cube must wait.

Both panels show the same work. FIX reads from L0C range A, and Cube has its inputs ready to write a result to range B. Before the pass, Cube waits for FIX. After the compiler verifies that A and B are disjoint and the wait protects no other dependency, Cube can start during the transfer. The bar lengths are illustrative.

![Before the pass, Cube waits for FIX to finish reading QK from A before writing PV to B. After the pass, Cube can write PV to B while FIX reads QK from A.](figures/cvp_cube_fix_overlap.svg)

The overlap pass checks the actual L0C ranges and synchronization events before relaxing a wait. A separate check at the end of the stream finds the last iteration with Cube work and keeps the signals Vector needs to finish.

## 8. Compiler configuration

Triton's `NPUOptions` maps the Python options to native flags. Omitting a CVP option in Python generally leaves the native default in effect. The backend also tracks the compiler and template contents in the JIT cache key so changing either produces a separate compiled kernel. [Triton backend](../../third_party/ascend/backend/compiler.py) · [Toolchain identity](../../third_party/ascend/backend/toolchain.py)

The table lists the native defaults alongside the Flash Attention settings in the common recipe. The same settings apply to both head dimensions. In this recipe the head dimension determines the key tile size, and the actual buffer geometry determines whether automatic caching succeeds. [Native option definitions][cvp-options]

| Python option | Native default | Common setting |
| --- | --- | --- |
| `enable_cvp_plan_analysis` | `False` | `True` |
| `enable_cvp_reduction_major_layout` | `False` | `True` |
| `enable_cvp_rematerialization` | `False` | `True` |
| `enable_cvp_reduction_scaling` | `False` | `True` |
| `enable_cvp_dense_operand` | `False` | `True` |
| `allow_cvp_sum_reassociation` | `False` | `True` |
| `cvp_stage_fusion` | `"none"` | `"reduce-exp-state"` |
| `cvp_reduction_chains` | `1` | `2` |
| `enable_cvp_persistent_pipeline` | `False` | `True` |
| `disable_cvp_loop_coalescing` | `False` | Inherit the native default |
| `cvp_persistent_pipeline_mode` | `"skew"` | `"skew"` |
| `cvp_inner_unroll` | `1` | `1` |
| `enable_cvp_state_copy_forward` | `False` | `True` |
| `enable_cvp_final_output_forward` | `False` | `True` |
| `enable_cvp_output_copy_forward` | `False` | `True` |
| `enable_cvp_scalar_input_forward` | `False` | `True` |
| `cvp_invariant_cache_mode` | `"none"` | `"auto"` |
| `cvp_invariant_cache_consider_overlapping` | `True` | Inherit the native default |
| `enable_cvp_cube_banked_ready` | `False` | `True` |
| `enable_cvp_cube_overlap` | `False` | `True` |
| `enable_cvp_cube_derived_drain` | `False` | `True` |

The surrounding compiler settings enable mixed Cube/Vector compilation (`enable_mixed_cv=True`), preloading (`enable_preload=True`), VF operand substitution (`enable_vf_operand_substitution=True`) and fused multiply-add (`enable_fused_multiply_add=True`). The host also requests `multibuffer=True` and `enable_auto_bind_sub_block=True`.

The recipe keeps automatic cross-core synchronization enabled with `disable_auto_inject_block_sync=False` and `sync_solver=True`. Skew scheduling with inner unroll 1 preserves the stage coordinates used by loop coalescing. The backend enables buffer reuse protection when persistent scheduling is requested and the caller leaves that protection unspecified.

Set `disable_cvp_loop_coalescing=True` with `enable_cvp_persistent_pipeline=True` to skip the loop-coalescing pass while keeping the rest of the persistent pipeline configured. The native flag is `--disable-cvp-loop-coalescing=true`. Later optimizations still check whether the resulting IR meets their requirements.

The native driver validates feature dependencies. For example, two reduction chains require dense P, the full reduction/exponential/state fusion, score rematerialization and permission to reassociate the FP32 sum. Automatic or forced caching requires banked readiness. Cube overlap and drain additionally require a compatible cache and synchronization protocol. [Driver validation][cvp-driver]

## 9. Features disabled in the common configuration

| Setting | Effect |
| --- | --- |
| `enable_dynamic_cv_pipeline=False` | Uses the static Skew schedule. |
| `unit_flag=False` | Selects the synchronization mode used by the cached Cube helpers. Cross-core signals and waits remain enabled. |
| `disable_tightly_coupled_buffer_reuse=True` | Protects buffers that are still live in another stage from tightly coupled buffer reuse. |
| `cvp_inner_unroll=1` | Keeps a single copy of the inner tile body in the coalesced loop. The two reduction chains are inside the Vector calculation. |

## 10. When the optimizations apply

### Loop coalescing

The pass runs before subblock binding and before the mixed function splits into Cube and Vector functions. It requires mixed Cube/Vector compilation with preload, automatic cross-core synchronization, and a Skew schedule with inner unroll 1. It expects one verified stage chain and one Skew preload loop in the function. [Loop coalescing][cvp-coalescing] · [Driver checks][cvp-driver]

| What the pass needs | Why it matters |
| --- | --- |
| A signed `i32` outer task loop containing the key-tile loop. The outer upper bound and stride are positive constants. Each core keeps its original starting task and stride. | The flattened loop must visit the same query blocks on each core. |
| A key-tile loop starting at zero with a positive constant extent and step. The extent must be divisible by the step. | The same full tile count must apply to each task so the pass can recover the task and tile from the stream position. It cannot infer a runtime-varying key-tile count from this schedule. |
| A uniquely indexed, ordered set of alternating Cube and Vector scopes. Their actual dependencies and memory origins must agree with the verified stage plan. | Each stage advances on its own clock. Reordering a producer or hiding a dependency could make a stage use the wrong tile. |
| A provable owner and lifetime for every value carried between tiles. | A late stage may still read a query's state after an early stage has started the next query. A buffer slot must remain live through its last read. |
| Known prologue and epilogue effects and a representable stream length. | The pass must preserve the work run once per task, including initialization and final stores, and must be able to index startup, steady state and drain without arithmetic overflow. |

The compact running-softmax path requires a verified reduction-major recurrence. One Vector stage must own the maximum, sum and exponential. A later stage owns the accumulator. The two row-state slots cover the lag only when the number of key tiles per query is at least the distance between those two stages. The accumulator must stay within its owning stage until that stage resets it for the next query. [Compact matcher][cvp-compact] · [Stage indexing][cvp-indexing]

The structural path can apply to other verified Cube/Vector chains. A stage can keep its own state in UB if it owns the reads and writes. If another stage reads older state, the compiler must prove the writer, reader and required history slot. Unsupported aliasing, unknown side effects or state that escapes its permitted stages or epilogue can leave the original schedule in place. A standalone request with `require-match=true` reports a failed match. Invalid verified metadata or a candidate that fails verification can still cause a compile error. [Structural matcher][cvp-stream]

Cross-query overlap needs at least two query blocks on a core. The flattened stream still fills at the start and drains at the end. At query boundaries, Cube can issue new work only when the operands, destination range and synchronization allow it. The rewrite creates that opportunity. The size of the timing gain depends on how much of the boundary gap can be filled.

### Other optimizations

| Optimization | Requirements and limits |
| --- | --- |
| Stage recognition and verification | The compiler needs ordered Cube and Vector stages with traceable producer and consumer relationships. A transfer must have a unique writer, and the verifier checks that the schedule agrees with the recorded stage and memory facts. An unrecognized loop gets no verified plan. |
| Repositioning preload work | A move must preserve both data dependencies and the stage that produces carried state. A move that changes ownership can block the later coalescing proof. This rule applies to the default Skew pipeline route. |
| Reduction-major score and P layout | Requires a verified running-softmax pattern in a mixed function before subblock binding, with preload and vectorization enabled. QK, the transfer layout, Vector reductions, P packing and PV consumption must all agree. The caller must allow FP32 sum reassociation. |
| Rematerializing scaled scores | Requires reduction-major layout and a match for the scaled-score producer and its consumers. Raw scores must be available at both uses. The extra multiplies trade compute for one less tile write and fewer reads. |
| Scaling the row maximum | Requires rematerialization, a positive finite scale and a compatible initial maximum. The maximum can move before the scale only under those conditions. The exponential weights still use scaled scores. |
| Fusing weight, reduction and state VFs | Requires reduction-major layout and rematerialization. The pass matches the producer and consumer VFs, supported transfer and reduction patterns, and all relevant uses of their intermediate values. The sum still consumes FP32 weights before the FP16 conversion. |
| Dense P packing | Requires reduction-major layout, FP32 sum reassociation, a supported vector-tile and P destination layout, and a matching path from each packed pair to the two slices Cube consumes. The packing targets FP16 weights produced across 64 local query rows. Unsupported destination shape or strides can leave the original stores in place. |
| Two reduction chains | Requires dense P, rematerialization, `reduce-exp-state` fusion and FP32 sum reassociation. The packed sum and maximum must match the supported split into key groups. The driver selects one chain for unsupported option combinations. A matched reassociation can change FP32 rounding. |
| Explicit state and output storage | Requires identifiable state producers, complete output writes and known buffer lifetimes. State slots protect overlapping queries. Output slots can be reused only after their previous GM stores have read them. Ownership that fails verification can trigger a retry with the original schedule. |
| Forwarding the old accumulator | The VF must only read the input, and the accumulator bank must keep the old value for all readers before the next write. |
| Forwarding the accumulator update | The VF must complete the necessary reads before overwriting the selected bank, and all users of the update must be able to read it there. |
| Forwarding the final output | Requires a complete final-tile write to a selected UB output bank that is safe to reuse. |
| Forwarding the row sum and maximum | The first tile uses the initial values. For later tiles, the pass must prove the VF reads the selected banks before the stage writes the new values. Unknown effects, overlapping writes or intervening synchronization can block forwarding. |
| Explicit bank protection and reuse | A buffer already managed as explicit banks must not be multibuffered again. Workspace and tightly coupled buffer reuse must preserve ownership across the Cube/Vector split. Stage-local scratch can use ordinary planning where its lifetime permits. |
| Cube operand caching | The supported helpers need an invariant FP16 B operand, compatible geometry and a complete operand that fits within the supported L0B chunk. The compiler must prove initialization and lifetime and disjoint live ranges. Automatic mode can use ordinary matmuls if caching cannot be proved. Unit-flag mode must be off. |
| Banked Cube readiness | Requires a compatible cache and a shared function-scoped bank counter. The selected bank must receive all required readiness events and must be returned before reuse. An unproved event path keeps the original synchronization. |
| Overlapping Cube work with FIX | The next Cube operation needs ready operands and a destination range disjoint from the L0C range that FIX is still reading. A wait stays in place when it protects another dependency. |
| Deriving the final Cube drain | The compiler must identify the last iteration that issues Cube work and preserve the completion signals required by Vector. Unproved loop bounds or signal ownership prevent the drain rewrite. |
