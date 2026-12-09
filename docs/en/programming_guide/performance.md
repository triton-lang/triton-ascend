# Triton Operator Performance Tuning Guide

This guide is for developers who are migrating Triton operators to Ascend NPUs or analyzing their performance. First locate bottlenecks using performance data, then choose an optimization method from core partitioning, tiling, pipelining, or memory access, and check which transformations the compiler actually applied.

## Part 1: Fundamentals — Understand Hardware Differences and Build a Mental Model

### Chapter 1: GPU vs. NPU Microarchitecture Differences: A Triton Operator Development and Migration Perspective

- 1.1 Execution Model and Grid Mapping: Warp Scheduling → Physical Core Binding
  - GPU: SIMT execution model, 32 threads/Warp executing in lockstep
    - Grid is **decoupled** from physical SMs: you can launch far more Blocks than the number of SMs, and the hardware queues and schedules them automatically
    - `num_warps` controls the parallelism of each Block, and `num_stages` controls the software pipeline depth
    - Developers only need to set the Grid according to the logical task count (e.g., `cdiv(N, BLOCK_SIZE)`); the hardware handles scheduling
  - NPU: SIMD execution model (default); one Program is bound to one AI Core, with no thread concept
    - Grid is **strongly bound** to physical cores: when the Grid exceeds the number of physical cores, Blocks must be scheduled in batches (round-robin). Each switch incurs additional device-side overhead (Block scheduling and parameter loading, intra-core context initialization, etc.); moreover, load-compute pipelines cannot run in parallel across Blocks—the previous Block must drain its pipeline before the next Block starts warming up again.
    - In the default SIMD mode, `num_warps` **does not participate in core partitioning** (NPUs have no Warps); only the SIMT compilation path maps it to the thread group size (`num_warps × 32` threads)
    - On Ascend, `num_stages` only maps to an automatic multi-buffering switch: `1` turns it off, and any non-`1` value turns it on
    - Developers must actively query the core count and align the Grid: `grid = (num_cores,)` plus an intra-core for loop
  - **Impact on Triton code**:
    - First migration step: remove `num_warps` from SIMD kernels; if `num_stages` must be kept, use only `1`/`2`, or switch to the more direct `multibuffer` parameter
    - Grid design changes from "logical tiling" to "physical core persistence" (Persistent Kernel, i.e., using a limited number of programs to loop over multiple task blocks)
    - Pure Vector operators use `num_vectorcore` (on 910\_95 this is twice the number of AI Cores); CV-fused operators use `num_aicore`
- 1.2 On-Chip Memory Management: Manual Shared Memory Management → Compiler-Managed UB
  - GPU: Shared Memory (48-164 KB/SM) is controlled manually by the programmer
    - `num_stages` implicitly controls the Shared Memory multi-buffer depth
    - Tensor Core output is written directly to registers and is immediately available for subsequent operations
    - Developers manage Shared Memory layout via `__shared__` or indirectly through the Triton compiler
  - NPU: the compiler allocates UB (Unified Buffer) for the on-chip buffers of vector operations. The per-core UB capacity depends on the chip model
    - The per-core UB of A3 (Ascend910\_93) is 192 KiB (196608 B). The per-core UB physical capacity of A5 (Ascend950) is 256 KiB; when not running mixed SIMD/SIMT execution, 248 KiB (253952 B) is available. Under mixed execution, the limit is 216 KiB. See the CANN [GetRuntimeUBSize documentation](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/tool_interface/system_resources_and_variables/GetRuntimeUBSize.md) for details.
    - Cube accumulation results are stored in L0C, and subsequent vector computation also involves data movement. The per-core L0C capacities of A3 and A5 are 128 KiB and 256 KiB respectively
    - Developers **indirectly control** UB usage through `BLOCK_SIZE` (rather than directly allocating Shared Memory)
    - With `multibuffer` enabled, data blocks selected by the compiler for double buffering require two UB spaces; other buffers are counted by their actual number of copies
  - **Impact on Triton code**:
    - `BLOCK_SIZE` is not only a Tiling parameter but also directly determines UB usage—choosing it wrong causes a `ub overflow` compilation error
    - Estimate the peak from simultaneously live buffers: multiply each block's element count by bytes per element and by the actual number of copies, sum the results, leave room for temporary buffers and alignment, and compare with the target chip's UB capacity
    - Large BLOCK + intra-core secondary tiling (`BLOCK_SIZE_SUB`) is a common NPU pattern: the large inter-core block controls parallelism, and the small intra-core block controls UB

***

## Part 2: Analysis — Performance Profiling and Bottleneck Identification

### Chapter 2: Performance Analysis Methodology (the Prerequisite for Tuning)

- 2.1 Performance Data Collection (where the data comes from)
  - torch\_npu.profiler (Python API)
    - `_ExperimentalConfig` configuration (AiCMetrics.PipeUtilization)
    - Collection schedule design (wait / warmup / active / repeat)
  - msprof op command line: single-operator-level performance profiling
  - Simulated pipeline diagram (offline collection)
  - Auxiliary analysis environment variables: `TRITON_PRINT_AUTOTUNING` / `TRITON_DEBUG` / `TRITON_BENCH_METHOD` (`TRITON_ALL_BLOCKS_PARALLEL` is deprecated; setting it only prints a warning and no longer changes the automatic block mapping)
  - **Repository documentation references** (partial coverage, ordered by content relevance):
    - On-device collection and PipeUtilization data interpretation (uses the msprof command-line path, not torch\_npu.profiler): [profiling.md](../debug_guide/profiling.md)
    - Implementation of the `torch_npu.profiler` timing path and "setting warmup and run counts" (warmup/repeat, the internal mechanism of do\_bench\_npu): [do\_bench\_npu\_guide.md](../debug_guide/do_bench_npu_guide.md)
    - Collecting on-chip time for each config with `torch_npu.profiler.profile` under `TRITON_BENCH_METHOD="npu"`: [06\_autotune\_example.md](../examples/06_autotune_example.md)
  - **Coverage gaps**: the `_ExperimentalConfig` configuration and the schedule's wait/active/repeat are not yet directly documented in this repository; supplement them with the CANN "Performance Tuning Tool User Guide" and the official PyTorch profiler documentation
- 2.2 Interpreting Key Performance Metrics (how to read the data)
  - Metric sources: op\_summary / PipeUtilization.csv from the collection phase (see 2.1)
  - `aiv_vec_ratio` (Vector utilization, ideally > 80%)
  - `aiv_mte2_ratio` (move-in ratio, ideally < 50%)
  - `aiv_scalar_ratio` (scalar utilization; when this ratio is high, check whether operations that could run in parallel are being executed element by element serially)
  - `aic_cube_ratio` (Cube utilization, ideally > 80%)
- 2.3 Result Visualization and Pipeline Diagram Interpretation (how to present it intuitively)
  - TensorBoard visualization and result interpretation (not directly covered in this repository; refer to the official PyTorch profiler documentation)
  - Chrome Tracing / MindStudio Insight pipeline diagram analysis
  - Instruction timeline diagnostic rules (pipeline stall detection, blank segment identification)
- 2.4 Bottleneck Classification and Optimization Direction Decision Tree (what to do after reading the data)
  - Compute-bound → increase the tile size / CV fusion
  - Memory-bound → load-compute overlap / Load reordering / alignment optimization
  - Scalar degradation → data type optimization (avoid int64)
  - Synchronization overhead → reduce synchronization / adjust compilation parameters

***

## Part 3: Tuning — A Systematic Performance Optimization Methodology

### Chapter 3: Grid Mapping and Core Partitioning Strategies: Saturate Every Core

> **Core idea**: NPU Grids are strongly bound to physical cores, so the core partitioning strategy directly determines hardware utilization. The first step of optimization is not changing the algorithm but ensuring every core has enough work.
>
> **(1) The strong binding between the Grid and physical cores.** A GPU Grid is decoupled from physical SMs—developers only need to set the Grid according to the logical task count (e.g., `cdiv(N, BLOCK_SIZE)`), and the hardware queues and schedules it automatically. You can launch Blocks far exceeding the number of SMs (e.g., an A100 has 108 SMs, but the Grid can be tens of thousands of Blocks); the hardware Block Scheduler assigns Blocks to idle SMs. NPUs are completely different: one Program is bound to one AI Core, and the Grid is **strongly bound** to physical cores. When the Grid exceeds the number of physical cores, the hardware schedules in batches (e.g., 910\_95 has ~40 AI Cores, so Grid=120 executes in 3 batches). Each batch switch adds device-side initialization overhead (register clearing, pipeline flush), and the core startup cost increases sharply. Therefore, the best practice on NPUs is Grid = number of physical cores, letting each core persistently process multiple task blocks through an intra-core loop.
>
> **(2) Core-count query API and core-type selection.** An NPU AI Core contains 1 Cube (matrix multiplication unit) + 2 Vector (vector computation units). Device properties expose two core counts: `num_aicore` corresponds to `cube_core_num` (number of Cube cores/AI Cores), and `num_vectorcore` corresponds to `vector_core_num` (number of Vector cores, which is twice the number of AI Cores on 910\_95). Query the core count of the current device:
>
> ```python
> import torch
> import torch_npu
> from triton.runtime import driver
>
> properties = driver.active.utils.get_device_properties(torch.npu.current_device())
> aicore_num = properties["num_aicore"]
> vector_num = properties["num_vectorcore"]
> ```
>
> Selection rule: **pure Vector operators** (no `tl.dot`, e.g., RMSNorm, RoPE, Softcap) use `num_vectorcore` for core partitioning to fully utilize the doubled Vector core count; **CV-fused operators** (with `tl.dot`, e.g., Flash Attention, Fused MatMul) use `num_aicore` because the Cube unit is the compute bottleneck. Choosing the wrong core type causes Vector operators to use only half the Vector cores, or CV operators to fail to enable Cube.
>
> **(3) coreDim hardware constraint.** The product of the Grid dimensions on NPUs is subject to the hardware constraint `coreDim ≤ 65535 (UINT16_MAX)`—this is because the hardware scheduler uses 16-bit integers to index `program_id`. Multi-dimensional Grids (e.g., `(blocks_m, q_head, batch)` = `(128, 32, 8)` = 32768) easily hit the limit when the number of heads and batches is large, causing the compilation error `coreDim exceeds UINT16_MAX`. Flattening to one dimension `(NUM_CORES,)` completely avoids this constraint.

- 3.1 Persistent Kernel: Persistent Mapping from Logical Grid to Physical Cores
  - **Problem**: A multi-dimensional logical Grid (e.g., Flash Attention's `(blocks_m, q_head, batch)`) makes each program handle only one logical block, and the Grid size `blocks_m × q_head × batch` (e.g., 128×32×8=32768) far exceeds the number of physical cores, causing frequent inter-core scheduling and switching overhead. A multi-dimensional Grid may also hit the hardware limit `coreDim ≤ 65535`
  - **Solution**: Flatten the Grid to one dimension `(NUM_CORES,)`, traverse all task blocks inside the core with a `for` loop using stride `NUM_CORES` (interleaved assignment), and reconstruct the original multi-dimensional indices from `block_idx`.
  - **Coordinated optimizations**:
    - Obtain the core count dynamically (`device_properties.get("num_vectorcore")`) instead of hard-coding it—910B and 950 have different core counts
    - Pure Vector operators use `num_vectorcore`; CV-fused operators use `num_aicore`
    - The persistent loop naturally forms a software pipeline—the previous round's Vector computation overlaps with the next round's MTE2 load

  ```python
  # ── Before: multi-dimensional logical Grid, each program handles one (M-block, head, batch) ──
  @triton.jit
  def fwd_kernel(q_ptr, k_ptr, v_ptr, ...,
                 BLOCK_M: tl.constexpr, ...):
      start_m = tl.program_id(0)    # block index along the M dimension
      start_qh = tl.program_id(1)   # head dimension
      start_b = tl.program_id(2)    # batch dimension
      # ... per-block compute logic ...

  # Call site: Grid far exceeds the number of physical cores
  grid = lambda META: (triton.cdiv(max_seqlen_q, META["BLOCK_M"]),
                       q_head, batch_size)
  fwd_kernel[grid](q, k, v, ...)

  # ── After: 1-D physical Grid, each program loops over multiple blocks (interleaved assignment) ──
  @triton.jit
  def fwd_kernel(q_ptr, k_ptr, v_ptr, ...,
                 AICORE_NUM: tl.constexpr, MAX_Q_LEN: tl.constexpr,
                 BATCH_SIZE: tl.constexpr, q_head: tl.constexpr,
                 kv_head: tl.constexpr, BLOCK_M: tl.constexpr, ...):
      pid = tl.program_id(0)
      NUM_BLOCKS_M = tl.cdiv(MAX_Q_LEN, BLOCK_M)
      NUM_BLOCKS = NUM_BLOCKS_M * BATCH_SIZE * q_head
      # interleaved traversal: stride = AICORE_NUM, each core alternately claims tasks
      for block_idx in range(pid, NUM_BLOCKS, AICORE_NUM):
          # reconstruct multi-dimensional indices from the 1-D block_idx
          task_hz_idx = block_idx // NUM_BLOCKS_M
          start_m = block_idx % NUM_BLOCKS_M
          start_b = task_hz_idx // q_head
          start_qh = task_hz_idx % q_head
          start_kvh = start_qh * kv_head // q_head  # GQA head mapping
          # ... per-block compute logic (same as Before) ...

  # Call site: Grid = number of physical cores, core count obtained dynamically
  import triton.runtime.driver as driver
  properties = driver.active.utils.get_device_properties(device)
  NUM_CORES = properties["num_aicore"]  # CV-fused ops use aicore
  grid = (NUM_CORES,)
  fwd_kernel[grid](q, k, v, ...,
                   AICORE_NUM=NUM_CORES,
                   MAX_Q_LEN=max_seqlen_q, ...)
  ```

  - **Case**: FA v8 fwd/bwd — 3D Grid `(blocks_m, q_head, batch)` → 1D Grid `(AICORE_NUM,)` + interleaved loop
  - **Case**: RoPE — 3D Grid `(seq_blocks, bs, head)` → 1D Grid `(bs,)` + intra-core traversal over seq\_len and head
- 3.2 Adaptive Core Partitioning: Shrink the Core Count by Task Volume
  - **Problem**: When the total number of tasks is smaller than the total number of cores (e.g., batch\_size=4 while num\_vectorcore=80), some cores get no tasks and idle—in `range(pid, total_tasks, num_cores)`, the loop body is empty for cores with `pid >= total_tasks`, which is an invalid launch that wastes resources.
  - **Solution**: Dynamically shrink the number of Grid cores according to the actual task count, ensuring each core gets at least one complete task block and avoiding invalid cores participating in scheduling

  ```python
  # ── Before: fixed core count, some cores idle ──
  NUM_CORES = VECTOR_NUM  # 80 cores
  grid = (NUM_CORES,)
  # when total_tasks=4, 76 cores stay idle

  # ── After: shrink dynamically based on the task count ──
  # ensure every core gets at least one task block of size BLOCK_SIZE
  total_tasks = triton.cdiv(numel, BLOCK_SIZE)
  if total_tasks < VECTOR_NUM:
      NUM_CORES = total_tasks  # shrink to the actual number of tasks
  else:
      NUM_CORES = VECTOR_NUM
  grid = (NUM_CORES,)
  ```

  - **Case**: RMSNorm — shrink the Grid to `n_rows` when `n_rows < num_cores`
- 3.3 SPLIT\_K Splitting: Parallelize the K Dimension
  - **Problem**: When the M×N dimensions are insufficient to saturate all cores (e.g., the small batch in decode scenarios, where M=1, N=head\_dim=128, giving only 1×8=8 output blocks), many cores sit idle. The M×N parallelism is far below the number of physical cores.
  - **Solution**: Split the matmul along the K dimension; multiple programs compute partial sums in parallel and accumulate them into the final output through atomic operations or a lock mechanism
  - **Key detail**: SPLIT\_K programs write to the same output address, so they must accumulate with `tl.atomic_add` (lock-free) or a `LOCK` array + `tl.store` (lock-based); during autotune, `reset_to_zero=["output_ptr"]` is required to avoid accumulation across evaluations

  ```python
  # ── Before: a single program processes the full K dimension, M×N parallelism is insufficient ──
  @triton.jit
  def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, ...,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    BLOCK_K: tl.constexpr):
      pid_m = tl.program_id(0)
      pid_n = tl.program_id(1)
      acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
      # one program iterates over the full K dimension
      for k in range(0, K, BLOCK_K):
          a = tl.load(a_ptr + ...)
          b = tl.load(b_ptr + ...)
          acc += tl.dot(a, b)
      tl.store(c_ptr + ..., acc)  # direct write, no conflicts

  grid = (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N))  # M×N parallelism

  # ── After: split the K dimension, parallel programs + atomic accumulation ──
  @triton.jit
  def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, ...,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr):
      pid_m = tl.program_id(0)
      pid_n = tl.program_id(1)
      pid_k = tl.program_id(2)  # index of the K-dimension split
      acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
      # each program only processes its K/SPLIT_K slice
      k_start = pid_k * K // SPLIT_K
      k_end = (pid_k + 1) * K // SPLIT_K
      for k in range(k_start, k_end, BLOCK_K):
          a = tl.load(a_ptr + ...)
          b = tl.load(b_ptr + ...)
          acc += tl.dot(a, b)
      # atomic accumulation: SPLIT_K programs write to the same address
      tl.atomic_add(c_ptr + ..., acc)

  # Grid gains a K dimension: M×N×SPLIT_K parallelism
  grid = (cdiv(M, BLOCK_M), cdiv(N, BLOCK_N), SPLIT_K)
  ```

  - **Case**: Fused MatMul bwd\_w — the `SPLIT_K` parameter (8/16) splits the K dimension, with a `LOCK_W` array handling write conflicts
  - **Case**: FA bwd\_qkv — `dq` uses `tl.atomic_add` to accumulate results from multiple cores, with `reset_to_zero=["dq_ptr"]` in autotune
- 3.4 Sorted Round-Robin Load Balancing: Task Imbalance in Sparse Attention
  - **Problem**: In sparse attention (Flex Attention / SWA) and GQA scenarios, the workload of different task blocks varies greatly: the causal mask makes the upper triangle all zero, so the first few query blocks process only a small number of key blocks, while the last query block processes all key blocks. If tasks are traversed in stride order (`range(pid, total, num_cores)`), each core receives a mixture of task sizes, causing severe imbalance in total work: cores assigned later query blocks are fully loaded, while cores assigned earlier blocks mostly idle.
  - **Solution**: On the host, first enumerate all tasks → compute the workload (e.g., the number of key blocks each query block must process) → sort in descending workload order → assign to cores in round-robin fashion → the kernel reads its core's task list from a task tensor
  - **Principle**: Descending order ensures large tasks are assigned first, while round-robin makes each core sample the sorted sequence evenly (with C cores, core 0 takes the 1st, (C+1)-th, (2C+1)-th tasks in descending order, and so on). Thus the task sets each core receives are highly isomorphic in size distribution, and total work tends to balance. It also avoids the case where "a huge task only appears at the end, leaving no room to spread it out".

  ```python
  # ── Before: stride traversal inside the kernel, workload heavily imbalanced across cores ──
  @triton.jit
  def attn_kernel(q_ptr, k_ptr, ...):
      pid = tl.program_id(0)
      # interleaved traversal: earlier query blocks have less work, later ones more
      for block_idx in range(pid, total_tasks, num_cores):
          start_m = block_idx % NUM_BLOCKS_M
          # causal mask: larger start_m means more key blocks to process
          num_kv_blocks = start_m + 1  # workload grows linearly with start_m
          for kv in range(num_kv_blocks):
              ...  # early cores run only 1 iteration, later cores run NUM_BLOCKS_M

  # ── After: host-side pre-sorting + round-robin assignment, cores balanced ──
  # Host side: compute each task workload and sort in descending order
  def assign_tasks(total_tasks, num_cores):
      workloads = [compute_workload(t) for t in range(total_tasks)]
      tasks_sorted = sorted(range(total_tasks), key=lambda t: workloads[t],
                            reverse=True)  # descending: heavy tasks first
      # round-robin: core 0 gets tasks_sorted[0], tasks_sorted[num_cores], ...
      core_tasks = [[] for _ in range(num_cores)]
      for i, task in enumerate(tasks_sorted):
          core_tasks[i % num_cores].append(task)  # round-robin
      # flatten into a contiguous tensor for the kernel to read
      core_tasks_ranges = [...]  # per-core start/end offsets of tasks
      core_tasks_flat = tensor([task for core in core_tasks for task in core])
      return core_tasks_ranges, core_tasks_flat

  # Kernel side: read this core assigned tasks through the task tensors
  @triton.jit
  def attn_kernel(q_ptr, k_ptr, core_tasks_ptr, core_tasks_ranges_ptr, ...):
      pid = tl.program_id(0)
      start_offset = tl.load(core_tasks_ranges_ptr + pid * 2)
      end_offset = tl.load(core_tasks_ranges_ptr + pid * 2 + 1)
      # only iterate over this core assigned tasks (already balanced)
      for i in range(start_offset, end_offset):
          block_idx = tl.load(core_tasks_ptr + i)
          start_m = block_idx % NUM_BLOCKS_M
          ...  # total workload across cores converges to balance
  ```

  - **Case**: FlexAttention — host-side sorted round-robin assignment eliminates the workload imbalance caused by the causal mask
  - **Case**: SWA prefill — workload-sorted assignment in the sliding-window scenario

### Chapter 4: Tiling and Blocking Strategies: Find the Optimal Tile Under UB Constraints

> **Core idea**: BLOCK\_SIZE is not only a Tiling parameter but also directly determines UB usage—choosing it wrong causes `ub overflow`. The essence of Tiling is to find the optimal balance among UB capacity, alignment constraints, and computational efficiency.
>
> **(1) UB capacity and budget.** The compiler allocates UB according to the target chip. Taking `ub_size` in the CANN platform configuration as an example, A3 (Ascend910\_93) is 196608 B (192 KiB) and A5 (Ascend950) is 253952 B (248 KiB). To estimate the usage at a given moment, multiply each live buffer's element count by bytes per element and by the number of copies, then sum. For example, three simultaneously live FP16 blocks each contain `BLOCK_SIZE` elements, requiring `6 × BLOCK_SIZE` bytes with single buffering; if only the input block uses double buffering, an extra `2 × BLOCK_SIZE` bytes are needed. Also account for temporary buffers for type conversion and reduction, plus alignment overhead. When `ub overflow` occurs, reduce the intra-core tiling or reduce the number of simultaneously live buffers.
>
> **(2) Alignment constraints.** When planning contiguous transfers, 32 B corresponds to 16 FP16 elements or 8 FP32 elements. For tightly packed 2D tensors, also check each row's start address and row stride. The logical tail axis need not be a multiple of these element counts; a mask can protect tail reads and writes; see the 300-column example in 4.3. Tiles containing `tl.dot` must also satisfy the data type, layout, and shape constraints of the matrix instructions on the target chip.
>
> **(3) Relationship between computational efficiency and tile size.** A large BLOCK improves Cube utilization and data reuse (the larger the matmul's BLOCK\_M×BLOCK\_N, the more times each element is reused), but is limited by UB capacity; a small BLOCK increases the Grid core count (more parallelism) but lowers Cube utilization. The optimal tiling for the Cube unit on NPUs is usually 128 (`BLOCK_M=BLOCK_N=BLOCK_K=128` is the converged value for Fused MatMul), because Cube's `mmad` instruction uses a 128×128 matrix as its basic computational unit. For pure Vector operators (no `tl.dot`), BLOCK\_SIZE can be larger (e.g., Softcap's BLOCK\_SIZE=2048), because Vector's UB pressure is lower than that of CV-fused operators.

- 4.1 Intra-core Multi-block Loops: Increase MTE2/MTE3/Compute Pipeline Parallelism
  - **Problem**: In the standard Grid mode, each program processes only one data block. The Grid is large (e.g., `cdiv(numel, BLOCK_SIZE)=1000`) but there is no intra-core pipeline depth—each program performs only one load→compute→store, so load-compute overlap cannot be exploited
  - **Solution**: Add a `BLOCK_NUM` parameter so a single program loops over multiple data blocks, and shrink the Grid by `BLOCK_NUM`×. The intra-core multi-block loop reduces the Grid size (lowering core switching overhead) while enabling load-compute overlap (the previous block's compute overlaps with the next block's load)

  ```python
  # ── Before: one block per program, large Grid but no intra-core pipeline ──
  @triton.jit
  def softcap_fwd_kernel(x_ptr, y_ptr, n_elements, softcap,
                         BLOCK_SIZE: tl.constexpr):
      pid = tl.program_id(0)
      block_start = pid * BLOCK_SIZE
      offsets = block_start + tl.arange(0, BLOCK_SIZE)
      mask = offsets < n_elements
      x = tl.load(x_ptr + offsets, mask=mask)
      y = softcap * libdevice.tanh(x.to(tl.float32) / softcap).to(x.dtype)
      tl.store(y_ptr + offsets, y, mask=mask)

  grid = (triton.cdiv(n_elements, BLOCK_SIZE),)  # Grid may be very large

  # ── After: each program processes BLOCK_NUM blocks, Grid shrinks ──
  @triton.jit
  def softcap_fwd_kernel(x_ptr, y_ptr, n_elements, softcap,
                         BLOCK_SIZE: tl.constexpr,
                         BLOCK_NUM: tl.constexpr):   # new multi-block parameter
      pid = tl.program_id(0)
      for i in range(BLOCK_NUM):
          # each i-th iteration processes a block of size BLOCK_SIZE
          block_start = pid * BLOCK_SIZE * BLOCK_NUM + i * BLOCK_SIZE
          offsets = block_start + tl.arange(0, BLOCK_SIZE)
          mask = offsets < n_elements
          x = tl.load(x_ptr + offsets, mask=mask)
          y = softcap * libdevice.tanh(x.to(tl.float32) / softcap).to(x.dtype)
          tl.store(y_ptr + offsets, y, mask=mask)

  # Grid shrinks by BLOCK_NUM×; the intra-core loop overlaps load and compute
  grid = (triton.cdiv(n_elements, BLOCK_SIZE * BLOCK_NUM),)
  ```

  - **Case**: Softcap — adds a `BLOCK_NUM` parameter (1/2/4/8/16/32/64); the intra-core loop processes multiple blocks, and BLOCK\_SIZE×BLOCK\_NUM determines the total data per program
- 4.2 1D Flattening Instead of 2D: Reduce Indexing Overhead for Small Shapes
  - Elementwise GELU can compute offsets from 2D rows and columns, or flatten the contiguous input and output to 1D to avoid the broadcast multiply-add of 2D indexing. For transposed views or views with inter-row padding, compute offsets from the actual strides.
  - The following runs both implementations on the same input and compares each against PyTorch's tanh-approximate GELU. The shape is `(5, 127)`, covering the tail of both tilings. Save the code as a Python file and run it directly.

  ```python
  import torch
  import torch_npu
  import triton
  import triton.language as tl
  from triton.language.extra.cann import libdevice


  @triton.jit
  def gelu_tanh(x):
      return 0.5 * x * (1.0 + libdevice.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


  @triton.jit
  def gelu_2d(x_ptr, y_ptr, rows, cols, BM: tl.constexpr, BN: tl.constexpr):
      r = tl.program_id(0) * BM + tl.arange(0, BM)
      c = tl.program_id(1) * BN + tl.arange(0, BN)
      offsets = r[:, None] * cols + c[None, :]
      mask = (r[:, None] < rows) & (c[None, :] < cols)
      x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
      tl.store(y_ptr + offsets, gelu_tanh(x), mask=mask)


  @triton.jit
  def gelu_1d(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
      offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
      mask = offsets < n
      x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
      tl.store(y_ptr + offsets, gelu_tanh(x), mask=mask)


  if __name__ == "__main__":
      rows, cols = 5, 127
      x = torch.linspace(-4, 4, rows * cols, dtype=torch.float32).reshape(rows, cols)
      expected = torch.nn.functional.gelu(x, approximate="tanh")
      x = x.to("npu")
      y_2d = torch.full_like(x, float("nan"))
      y_1d = torch.full_like(x, float("nan"))
      gelu_2d[(triton.cdiv(rows, 4), triton.cdiv(cols, 64))](x, y_2d, rows, cols, BM=4, BN=64)
      gelu_1d[(triton.cdiv(x.numel(), 128),)](x, y_1d, x.numel(), BLOCK=128)
      for y in (y_2d, y_1d):
          torch.testing.assert_close(y.cpu(), expected, atol=1e-5, rtol=1e-5)
      print("GELU 2D/1D passed")
  ```

  - **Case**: Elementwise computation in GELU / SiLU can use this approach. Measure both implementations for the target chip and actual shape, then decide the switching threshold.
- 4.3 Choose Tiles by the Actual Tail Axis to Reduce Padding
  - For FP16, 240 elements occupy 480 B, exactly 15 × 32 B. Triton Ascend supports such non-power-of-two widths in `tl.arange`, so you can choose 240 directly and avoid the 16 padding elements of `next_power_of_2(240) = 256`.
  - 300 FP16 elements occupy 600 B, leaving a remainder of 24 B when divided by 32 B. The following keeps the logical width at 300, uses 512 indices and a tail mask, and avoids out-of-bounds access. Padding elements in the reduction are zero, and the denominator of the mean square is always the actual column count. The tile width itself cannot determine the final number of reduction instructions or pipeline efficiency.

  ```python
  import torch
  import torch_npu
  import triton
  import triton.language as tl


  @triton.jit
  def rmsnorm(x_ptr, w_ptr, y_ptr, D: tl.constexpr, BLOCK: tl.constexpr):
      row = tl.program_id(0)
      col = tl.arange(0, BLOCK)
      offsets = row * D + col
      if BLOCK == D:
          x = tl.load(x_ptr + offsets).to(tl.float32)
          w = tl.load(w_ptr + col).to(tl.float32)
      else:
          x = tl.load(x_ptr + offsets, mask=col < D, other=0.0).to(tl.float32)
          w = tl.load(w_ptr + col, mask=col < D, other=0.0).to(tl.float32)
      scale = tl.rsqrt(tl.sum(x * x, axis=0) / D + 1e-5)
      y = x * scale * w
      if BLOCK == D:
          tl.store(y_ptr + offsets, y)
      else:
          tl.store(y_ptr + offsets, y, mask=col < D)


  if __name__ == "__main__":
      torch.manual_seed(0)
      for d in (240, 300):
          x = torch.randn(7, d, dtype=torch.float16)
          w = torch.randn(d, dtype=torch.float16)
          ref = x.float() * torch.rsqrt(x.float().square().mean(dim=1, keepdim=True) + 1e-5) * w.float()
          x, w = x.to("npu"), w.to("npu")
          blocks = (triton.next_power_of_2(d), d) if d == 240 else (triton.next_power_of_2(d),)
          for block in blocks:
              y = torch.full_like(x, float("nan"))
              rmsnorm[(x.shape[0],)](x, w, y, D=d, BLOCK=block)
              torch.testing.assert_close(y.cpu(), ref.half(), atol=2e-3, rtol=2e-3)
              print(f"RMSNorm D={d}, BLOCK={block} passed")
  ```

  - **Case**: When RMSNorm or Gate RMSNorm reduces along the tail axis, check the dtype, row stride, and UB budget first, then compare the actual width with the rounded-up tile.
- 4.4 SWA Loop Structure Optimization: Merge vs. Split
  - **Problem**: In sliding-window attention (SWA), the loop structure for global-window blocks (always fully dense, no local mask needed) and non-global-window blocks (causal + local mask needed) affects performance. The two loop structures differ significantly under different global-window proportions
  - **Two strategies** (chosen by the global-window proportion):
    - **Merge** (better when the global-window proportion is low): merge the two separate loops into one and unify the mask with `tl.where`, reducing the number of loops and Grid overhead
    - **Split** (better when the global-window proportion is high): split the unified loop into two segments—the global segment has no mask overhead (fully dense, computed directly), and the non-global segment applies only the causal + local mask

  ```python
  # ── Merge strategy (better when the global-window fraction is low) ──
  # Before: two separate loops, doubled loop overhead
  for kv in range(global_window_blocks):
      k = tl.load(k_block_ptr); qk = tl.dot(q, k)
      mask = global_mask  # global-window mask
      qk = tl.where(mask, qk, -inf)
  for kv in range(local_window_blocks):
      k = tl.load(k_block_ptr); qk = tl.dot(q, k)
      mask = causal_local_mask  # causal + local mask
      qk = tl.where(mask, qk, -inf)

  # After: merge into one loop, unify the mask with tl.where
  for kv in range(all_kv_blocks):
      k = tl.load(k_block_ptr); qk = tl.dot(q, k)
      is_global = (kv < global_threshold)
      # unified mask: global_mask for global segments, causal_local_mask otherwise
      mask = tl.where(is_global, global_mask, causal_local_mask)
      qk = tl.where(mask, qk, -inf)

  # ── Split strategy (better when the global-window fraction is high) ──
  # Before: unified loop, global segments also pay mask-check overhead
  for kv in range(all_kv_blocks):
      k = tl.load(k_block_ptr); qk = tl.dot(q, k)
      # checks global_window_check every iteration, even for global segments
      mask = causal_mask & (local_window_check | global_window_check)
      qk = tl.where(mask, qk, -inf)

  # After: split into two segments, global segment has zero mask overhead
  for kv in range(global_blocks):       # segment 1: global window, no mask overhead
      k = tl.load(k_block_ptr); qk = tl.dot(q, k)
      # global window is fully dense, no mask needed
  for kv in range(local_blocks):        # segment 2: non-global window, causal + local mask
      k = tl.load(k_block_ptr); qk = tl.dot(q, k)
      mask = causal_mask & local_window_mask
      qk = tl.where(mask, qk, -inf)
  ```

  - **Case**: SWA prefill — choose the merge or split strategy according to the global-window proportion

### Chapter 5: Autotune Strategies: Let the Tuner Find the Optimal Configuration

> **Core idea**: The optimal BLOCK size on NPUs depends on a complex interaction among UB capacity, data type, matrix shape, and hardware architecture, making manual trial and error inefficient. Autotune lets the tuner search for the optimal configuration automatically and is the standard tool for NPU operator tuning.
>
> **(1) Config content differences.** A GPU `triton.Config` contains Tiling parameters + `num_stages` (software pipeline depth, 1\~4) + `num_warps` (number of warps, 4/8/16/32). On NPUs these fields have different semantics: `num_warps` does not affect core partitioning in the default SIMD mode, and only the SIMT compilation path maps it to the thread group size; `num_stages` only maps to the automatic multi-buffering switch (`1` off, non-`1` on; `max_autotune` accepts only `[1, 2]`), while `triton.Config` defaults to `3` when not set explicitly, so using it directly in `max_autotune` reports an error. Pipeline parallelism on NPUs is implemented through `multibuffer` (UB double buffering) and intra-core `for` loops. NPU Configs can also use compilation parameters (such as `multibuffer` and `vf_fusion_mode`) as search dimensions, but `num_warps`/`num_stages` should no longer be used with GPU semantics.
>
> **(2) Candidate value constraints.** BLOCK candidate values on NPUs are hard-constrained by UB capacity—large BLOCKs improve Cube utilization and data reuse, but exceeding UB capacity causes a compilation failure (`ub overflow`). Rule of thumb: `maximum Tiling elements ≈ UB_SIZE / (dtype_bytes × number of buffers)`. For example, estimating with A3's 192 KiB, three FP16 buffers each holding one copy can hold at most `196608 / (2 × 3) = 32768` elements per buffer, and you still need headroom for other live data and alignment. In addition, NPU BLOCK values should satisfy 32 B alignment (FP16 must be a multiple of 16); power-of-two values (32/64/128/256/512/1024/2048) naturally satisfy the alignment requirement. Non-power-of-two values (e.g., 100, 86) can also be used, but alignment must be ensured.
>
> **(3) Key parameterization and caching.** The `key` parameter specifies the dimensions that trigger tuning—tuning runs again when a key value changes, and the cache is reused for identical values. On NPUs, pay special attention: different dtypes (fp16 vs. bf16) have different UB usage (both bf16 and fp16 are 2 B, but intermediate computations may differ), so dtype should be added to the key; different operator attributes (e.g., FA's QK\_DIM/V\_DIM/MASK\_FN/SPARSE\_OPT) affect the optimal Tiling and should also be added to the key. The first run of Autotune tries all candidate Configs, and too many configurations significantly increase first-run time—keep the total number of configurations within 20 and use `prune_configs_by` to prune infeasible configurations early.

- 5.1 BLOCK Size Search: Start Small and Increase Gradually
  - **Problem**: A fixed small BLOCK leads to low Cube utilization and poor data reuse, but increasing it blindly may overflow UB. Developers find it hard to determine the optimal BLOCK value for a specific shape manually
  - **Solution**: Start from a small BLOCK and gradually increase it through Autotune. Candidates can include non-power-of-two values to exactly match the actual dimension (e.g., sequence length 100)

  ```python
  # ── Before: fixed small value, cannot adapt to different shapes ──
  @triton.jit
  def fwd_kernel(..., BLOCK_M: tl.constexpr):
      # BLOCK_M fixed at 32, low Cube utilization for large shapes
      ...

  # ── After: Autotune searches and picks the optimal BLOCK automatically ──
  @triton.autotune(
      configs=[
          triton.Config({"BLOCK_M": 32}),
          triton.Config({"BLOCK_M": 64}),
          triton.Config({"BLOCK_M": 128}),
          triton.Config({"BLOCK_M": 256}),
          # use case: non-power-of-2 to exactly match the real dimension
          triton.Config({"BLOCK_M": 100}),  # sequence length is exactly 100
      ],
      key=["QK_DIM", "V_DIM"],  # cache the best config by head_dim
  )
  @triton.jit
  def fwd_kernel(..., BLOCK_M: tl.constexpr):
      ...
  ```

  - **Case**: FA bwd\_q blkM 32→64→128, bwd\_kv blkN 32→64→128, bwd\_preprocess 32→128/256
  - **Case**: Fused MatMul fwd converges from the search space to BM=BN=BK=128 (the Cube unit's optimal tiling)
  - **Case**: RoPE TOKEN\_BLOCK\_SIZE=3 (exact non-power-of-two match)
- 5.2 Multi-Dimensional Combinatorial Search: From a Single Config to the Full Space
  - **Problem**: A single-dimension search cannot capture the interactions of BLOCK\_M × BLOCK\_N × BLOCK\_K—e.g., BLOCK\_M=128 may be optimal when BLOCK\_N=32, but when BLOCK\_N=128, BLOCK\_M=64 may be better (UB constraint)
  - **Solution**: Expand from a single config to a multi-dimensional combinatorial search, using list comprehensions to generate the Cartesian product

  ```python
  # ── Before: single config, cannot capture dimension interactions ──
  @triton.autotune(
      configs=[triton.Config({"BLOCK_M": 128})],  # only one config
      key=["M", "N"],
  )

  # ── After: multi-dimensional combinatorial search covering the full BM×BN×BK space ──
  @triton.autotune(
      configs=[
          triton.Config({"BLOCK_M": BM, "BLOCK_N": BN, "BLOCK_K": BK})
          for BM in [128, 256, 512]
          for BN in [64, 128, 256, 512]
          for BK in [32, 64, 128, 512]
      ],  # 3×4×4 = 48 configs
      key=["M", "N", "K"],
  )
  @triton.jit
  def matmul_kernel(..., BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                    BLOCK_K: tl.constexpr):
      ...
  ```

  - **Case**: SwiGLU — expanded from a single config to a BM×BN×BK three-dimensional search
- 5.3 Key Parameterization: Cache the Optimal Config by Shape/dtype
  - **Problem**: Different input shapes/attributes have different optimal configs; without key parameterization, tuning is repeated across shapes (the full set of Configs is searched again each time the shape changes). A subtler problem: different dtypes (fp16 vs. bf16) have different UB usage and computation paths, but if dtype is not in the Key, a config chosen for fp16 may not be optimal for bf16
  - **Solution**: Cache the optimal config by input shape/attribute; also add dtype to the key (reference the pointer's dtype via `X_ptr.dtype`)

  ```python
  # ── Before: basic key, redundant tuning across shapes/dtypes ──
  @triton.autotune(
      configs=[...],
      key=["n_rows", "n_cols"],  # dtype missing, fp16/bf16 share one config
  )

  # ── After: extended key (dtype + operator attributes) ──
  @triton.autotune(
      configs=[...],
      # add dtype to the key: fp16 and bf16 each cache their own best config
      key=["n_rows", "n_cols", "X_ptr.dtype"],
  )

  # or cache by operator attributes (Flash Attention scenario)
  @triton.autotune(
      configs=get_fwd_configs(),
      # QK_DIM/V_DIM affect UB usage, MASK_FN/SPARSE_OPT affect the compute amount
      key=["QK_DIM", "V_DIM", "MASK_FN", "SPARSE_OPT"],
  )
  ```

  - **Case**: FA v5 — caches by QK\_DIM/V\_DIM/MASK\_FN/SPARSE\_OPT
  - **Case**: RMSNorm — dtype added to the key (fp16 vs. bf16 have different UB usage)
- 5.4 Search Space Pruning: Filter Out Invalid Configs Early
  - **Problem**: A large search space contains two kinds of invalid Configs: (1) Configs that overflow UB (BLOCK\_M×BLOCK\_N too large), whose compilation failure on the first run wastes time; (2) Configs that can never win on a specific architecture (e.g., on 910B, large BLOCKs always lose to small BLOCKs because UB is only 192KB). These invalid Configs waste first-run compilation time
  - **Solution 1 (UB pruning)**: Filter Configs that would overflow UB before compilation through the `early_config_prune` callback of `prune_configs_by`
  - **Solution 2 (architecture pruning)**: Trim the search space by architecture, keeping only Configs that can possibly win on that architecture

  ```python
  # ── UB pruning: filter out Configs that would overflow UB ──
  def _prune_oversized_tiles(configs, named_args, **kwargs):
      # filter Configs whose BLOCK_M × BLOCK_N exceeds UB capacity
      return [c for c in configs
              if c.kwargs['BLOCK_M'] * c.kwargs['BLOCK_N'] <= 1048576]

  @triton.autotune(
      configs=[...],  # original search space
      prune_configs_by={"early_config_prune": _prune_oversized_tiles},
      key=["M", "N"],
  )

  # ── Architecture pruning: trim the search space per architecture ──
  def get_configs():
      all_configs = [
          triton.Config({"BLOCK_M": BM, "BLOCK_N": BN})
          for BM in [32, 64, 128, 256]
          for BN in [32, 64, 128, 256]
      ]
      if is_910():  # 910B has only 192KB UB, large BLOCKs easily overflow
          # keep only Configs with BLOCK_M ≤ 128 (winning configs on 910B)
          return [c for c in all_configs if c.kwargs['BLOCK_M'] <= 128]
      return all_configs  # 910_95 has 248KB UB, search the full space

  @triton.autotune(configs=get_configs(), key=["M", "N"])
  ```

  - **Case**: RMSNorm / Int8GEMM — early filtering of UB-overflow configs
  - **Case**: SWA a2 — 8 configs → 1 config (910B architecture pruning)
- 5.5 Add Compilation Parameters to the Search
  - **Problem**: The optimal values of compilation parameters (such as `vf_fusion_mode` and `multibuffer`) depend on the specific shape, and manual selection easily misses them. This is especially true for `multibuffer`: enabling it halves UB but achieves load-compute overlap; for some shapes enabling it is better (compute-bound), while for others disabling it is better (UB-constrained and large BLOCKs are needed)
  - **Solution**: Use compilation parameters as Autotune search dimensions and let the tuner choose automatically

  ```python
  # ── include compile parameters in the search ──
  @triton.autotune(
      configs=[
          # try multibuffer and the supported vf_fusion_mode values for the same BLOCK
          triton.Config({"BLOCK_M": 8}, multibuffer=True, vf_fusion_mode="max-parallel"),
          triton.Config({"BLOCK_M": 8}, multibuffer=True, vf_fusion_mode="ub-aware-op"),
          triton.Config({"BLOCK_M": 8}, multibuffer=False, vf_fusion_mode="max-parallel"),
          triton.Config({"BLOCK_M": 8}, multibuffer=False, vf_fusion_mode="ub-aware-op"),
      ],
      key=["M", "N"],
  )
  ```

  - **Note**: In the current NPUIR, `vf_fusion_mode="all-op"` is skipped directly by the VFFusion pass (equivalent to disabling VF fusion), so do not use it as a valid search dimension; the available values are `"max-parallel"` (default) and `"ub-aware-op"`, and `None` means using the compiler default.
  - **Case**: RMSNorm — `enable_vf_fusion` added to autotune configs as a search dimension (note: `enable_vf_fusion` is deprecated and is no longer passed through to the NPU compiler; use `vf_fusion_mode` instead)
  - **Case**: RoPE — `multibuffer` added to autotune configs as a search dimension
- 5.6 Disk Caching of Autotune Results: Avoid Repeated Tuning
  - **Problem**: Re-running autotune on every run wastes time; this matters especially in production environments with fixed shapes (e.g., fixed seq\_len in inference scenarios)
  - **Solution**: Enable Autotune's **disk cache**—`cache_results=True`, or the environment variable `TRITON_CACHE_AUTOTUNING=1` to enable it globally. The first call compiles normally and benchmarks all configs, writing each config's latency to `TRITON_CACHE_DIR/<hash>/<function name>.autotune.json`; subsequent calls with the same `key` load the cache directly, take the config with the shortest latency, and **skip the entire search phase**. Note that this is **cached by key**, not permanently fixed: any change to the `key` parameter values, dtype, compilation options, or config list invalidates the cache and triggers retuning

  ```python
  @triton.autotune(
      configs=[
          triton.Config({"BLOCK_SIZE": 1024}, multibuffer=True),
          triton.Config({"BLOCK_SIZE": 2048}, multibuffer=True),
          triton.Config({"BLOCK_SIZE": 1024}, multibuffer=False),
      ],
      key=["n"],            # n unchanged → disk cache hit, skip benchmark
      cache_results=True,   # key: enable disk cache
  )
  @triton.jit
  def kernel(x_ptr, y_ptr, n, BLOCK_SIZE: tl.constexpr):
      offs = tl.arange(0, BLOCK_SIZE)
      v = tl.load(x_ptr + offs)
      tl.store(y_ptr + offs, v)
  ```

  - **Cache file contents**: `<function name>.autotune.json` stores the `key` and the measured latency of each config (median/lower bound/upper bound); on a hit, the `min` latency is selected

  ```json
  {
    "key": [8192],
    "configs_timings": [
      [{"kwargs": {"BLOCK_SIZE": 1024}, "multibuffer": true}, [0.023, 0.021, 0.030]],
      [{"kwargs": {"BLOCK_SIZE": 2048}, "multibuffer": true}, [0.031, 0.029, 0.035]],
      [{"kwargs": {"BLOCK_SIZE": 1024}, "multibuffer": false}, [0.040, 0.038, 0.045]]
    ]
  }
  ```

  - **Pinning the configuration permanently**: If the shape stays unchanged for a long time, tune once, then hard-code the optimal config and remove `@triton.autotune`, eliminating even the first tuning overhead

  ```python
  @triton.jit
  def kernel(x_ptr, y_ptr, n, BLOCK_SIZE: tl.constexpr):
      offs = tl.arange(0, BLOCK_SIZE)
      v = tl.load(x_ptr + offs)
      tl.store(y_ptr + offs, v)

  # pin the optimal config directly (BLOCK_SIZE=1024 + multibuffer=True), skipping the search
  kernel[(grid,)](x, y, n, BLOCK_SIZE=1024, multibuffer=True)
  ```

  - **Case**: RoPE / inference scenarios — a fixed seq\_len keeps `key` unchanged, so later inference runs hit the cache directly
- 5.7 Dynamic Sequence Lengths: Avoid Triggering Autotune for Every New Length
  - **Problem**: In whole-network scenarios such as autoregressive decoding and variable-length inputs, the split axis `seq_len` may take consecutive values `1001, 1002, 1003, ...`. With `key=["seq_len"]`, every unseen length creates a new tuning cache entry. The same complete key can reuse existing results, but the disk cache from Section 5.6 only solves cross-process reuse of the same key; it cannot automatically make a new length reuse a nearby length's configuration.
  - **Selection principle**: Merge a large number of exact lengths into a limited number of performance intervals, and let the kernel handle the real length at runtime.
    **Option 1: Length bucketing: use the bucket value as the tuning key and execute with the real length.**
  Round lengths up to powers of two, e.g., `1001, 1002, 1024` all map to the bucket value `1024`, and `1025` maps to `2048`. You can also set non-uniform intervals based on performance inflection points. The bucket value only controls configuration reuse and does not require padding the input to the bucket upper bound; the grid, loop bounds, and mask still use the real length.

  ```python
  def length_bucket(seq_len):
      return triton.next_power_of_2(max(128, seq_len))

  @triton.autotune(
      configs=[
          triton.Config({"BLOCK_SIZE": 256}),
          triton.Config({"BLOCK_SIZE": 512}),
          triton.Config({"BLOCK_SIZE": 1024}),
      ],
      key=["seq_bucket"],  # the exact seq_len value does not enter the tuning key
      cache_results=True,
  )
  @triton.jit(do_not_specialize=["seq_len", "seq_bucket"])
  def add_one_bucket_kernel(X, Y, seq_len, seq_bucket,
                            BLOCK_SIZE: tl.constexpr):
      pid = tl.program_id(0)
      for block_id in range(pid, tl.cdiv(seq_len, BLOCK_SIZE),
                            tl.num_programs(0)):
          offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
          mask = offsets < seq_len
          x = tl.load(X + offsets, mask=mask, other=0.0)
          tl.store(Y + offsets, x + 1.0, mask=mask)

  def add_one_bucket(x, num_cores):
      y = torch.empty_like(x)
      seq_len = x.numel()
      if seq_len == 0:
          return y
      seq_bucket = length_bucket(seq_len)
      grid = lambda meta: (
          min(num_cores, triton.cdiv(seq_len, meta["BLOCK_SIZE"])),
      )
      add_one_bucket_kernel[grid](x, y, seq_len, seq_bucket)
      return y
  ```

  The first call in a bucket benchmarks at the real length at that time, and later calls reuse it directly; **it will not keep searching for every length in the bucket**. Warm up with a representative length, and verify correctness and performance at the bucket lower bound, upper bound, and common lengths; if performance differs significantly within a bucket, split the bucket, or offline-select a configuration comprehensively across several representative points. Every candidate configuration must be correct for all lengths in the bucket; you cannot rely on divisibility of the first tuned length, nor omit a necessary tail mask.

  **Option 2: Heuristic dispatch: form rules through offline tuning and select the configuration directly online.**

Measure offline on the target hardware, dtype, layout, and typical lengths to find the performance crossover points of different configurations, then write the results as an interval table or conditional branches. Online, only select the configuration and call an ordinary `@triton.jit` kernel without running the `@triton.autotune` search; you can also attach the configuration-selection rule directly to the kernel with `@triton.heuristics` and compute `BLOCK_SIZE` dynamically at launch, which is equivalent to manual dispatch:

  ```python
  def select_block_size(seq_len):
      if seq_len <= 512:
          return 256
      if seq_len <= 4096:
          return 512
      return 1024  # coverage path for longer inputs

  @triton.heuristics({"BLOCK_SIZE": lambda args: select_block_size(args["seq_len"])})
  @triton.jit(do_not_specialize=["seq_len"])
  def add_one_fixed_kernel(X, Y, seq_len, BLOCK_SIZE: tl.constexpr):
      pid = tl.program_id(0)
      for block_id in range(pid, tl.cdiv(seq_len, BLOCK_SIZE),
                            tl.num_programs(0)):
          offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
          mask = offsets < seq_len
          x = tl.load(X + offsets, mask=mask, other=0.0)
          tl.store(Y + offsets, x + 1.0, mask=mask)

  def add_one_dispatch(x, num_cores):
      y = torch.empty_like(x)
      seq_len = x.numel()
      if seq_len == 0:
          return y
      grid = lambda meta: (
          min(num_cores, triton.cdiv(seq_len, meta["BLOCK_SIZE"])),
      )
      add_one_fixed_kernel[grid](x, y, seq_len)  # BLOCK_SIZE computed by heuristics
      return y
  ```

  **Tuning caches and compilation caches must be handled separately**: shrinking the autotune key only reduces the number of benchmarks. If the real length that changes at every step is marked `tl.constexpr`, the JIT may still compile a new version for each length even when the tuning cache hits. The examples above keep the real length as a runtime parameter and use `do_not_specialize` to avoid further specialization by that scalar's value or alignment characteristics; this does not prevent `seq_bucket` from serving as the autotune key. The finite `BLOCK_SIZE: tl.constexpr` values still correspond to different compiled versions, so warm up each bucket or dispatch branch before going online. `prune_configs_by` can only reduce the number of candidates per search and cannot eliminate the new keys produced by many exact lengths.

<a id="chapter-6"></a>

### Chapter 6: CV Pipeline Optimization: Make Cube and Vector Work in Parallel

> **Core idea**: On NPUs, Cube and Vector are two physically separate execution units—without optimization they execute serially, with severe pipeline bubbles. The core of CV pipeline optimization is to make Cube and Vector work in parallel and eliminate bubbles.
>
> **(1) Cube/Vector separated architecture and data path.** Each AI Core of 910\_95 consists of 1 Cube (matrix multiplication unit) + 2 Vector (vector computation units) + Scalar. `tl.dot` maps to the Cube's `mmad` instruction, and the data path is `GM →(MTE2)→ L1 →(MTE1)→ L0A/L0B → Cube → L0C →(fixpipe)→ UB`. Key point: Cube output is first written to **L0C** (256KB, NZ format—a tiled compressed format), and must be moved to UB by the **fixpipe** hardware pipeline, with format conversion (NZ→ND, i.e., tiled compressed → regular row-major) completed, before Vector can process it. fixpipe also supports **inline operations** (performed during the move): bias accumulation, precision conversion (fp32→fp16), and transpose—these can replace subsequent Vector operations and are a key hardware feature for fused post-processing. In A5 (910\_95), fixpipe L0C→UB is **direct** (zero GM transit, completed in one step); in A2 (910B), L0C→**GM**→UB (two extra GM accesses, with significant performance loss).
>
> **(2) The PIPE model and the serial execution problem.** NPU hardware pipelines are identified by the PIPE enum: `PIPE_M` (Cube compute pipeline), `PIPE_V` (Vector compute pipeline), `PIPE_FIX` (fixpipe pipeline), `PIPE_MTE2` (GM→UB move-in), and `PIPE_MTE3` (UB→GM move-out). Without optimization, Cube computation (PIPE\_M) and Vector computation (PIPE\_V) execute serially—Vector must wait for the Cube's fixpipe (PIPE\_FIX) to finish before it can start, creating a pipeline bubble.
>
> **(3) The core idea of CV pipeline optimization.** Through **instruction reordering**, move Cube operations without data dependencies (`tl.dot`) ahead of Vector operations so that Cube and Vector execute in parallel: while Cube performs matrix computation, Vector performs vector computation at the same time. The optimized execution sequence is: Cube starts `tl.dot` first, Vector then executes independent computations in parallel, and finally Vector handles operations that depend on the Cube results.

- 6.1 Instruction Reordering + VF Fusion Control: Start Cube Earlier
  - **Problem 1**: A `tl.dot` with no data dependency is placed after Vector computations (the original code order), so Cube waits for Vector to finish before starting and stays idle during the entire Vector execution
  - **Solution 1**: Move the dependency-free `tl.dot` ahead of Vector computations so Cube and Vector run in parallel. Note: operations that depend on the Cube result (e.g., `acc += pv`) must be deferred
  - **Problem 2**: The VF (Vector Function) fusion chain of the preceding Vector computation and `tl.dot` is too long, causing UB overflow or preventing the dot from being scheduled to Cube (the compiler fuses the `ds` computation into the dot's VF chain, so the entire chain executes on Vector and Cube cannot be scheduled independently)
  - **Solution 2**: Insert `compile_hint("break_vf")` before `tl.dot` to break the VF fusion chain, ensuring `ds` computes independently and `tl.dot` is scheduled to Cube on its own

  ```python
  # ── Instruction reordering: start Cube earlier ──
  # Before: Vector runs first while Cube waits (Flash Attention softmax loop body)
  m_new = tl.maximum(m, tl.max(s, 1))
  alpha = tl.math.exp2((m - m_new) * qk_scale)  # Vector
  p = tl.math.exp2((s - m_new[:, None]) * qk_scale)
  p_sum = tl.sum(p, 1)       # Vector
  acc *= alpha[:, None]      # Vector
  v = load_if(v_block_ptr, False, True)
  acc += tl.dot(p.to(dtype), v)  # Cube (starts only after all the Vector ops above finish)

  # After: Cube starts early, in parallel with Vector
  m_new = tl.maximum(m, tl.max(s, 1))
  p = tl.math.exp2((s - m_new[:, None]) * qk_scale)
  v = load_if(v_block_ptr, False, True)
  pv = tl.dot(p.to(dtype), v)          # Cube starts early (no dependency on acc)
  p_sum = tl.sum(p, 1)                  # Vector (runs in parallel with Cube)
  alpha = tl.math.exp2((m - m_new) * qk_scale)  # Vector (runs in parallel with Cube)
  acc = acc * alpha[:, None] + pv       # merge: depends on the Cube result, placed last
  l = l * alpha + p_sum
  m = m_new

  # ── break_vf: break the VF fusion chain (Flash Attention backward) ──
  import triton.language.extra.cann.extension as extension

  # Before: ds may get fused into dot VF chain, blocking Cube scheduling
  ds = p * (dp - d[:, None])
  ds = tl.where(mask, ds, 0.0)
  ds = ds.to(dtype)
  dq += tl.dot(ds, k)  # ds VF chain may be too long, causing UB overflow or blocking Cube scheduling

  # After: break the VF chain so ds computes independently and tl.dot dispatches to Cube alone
  ds = p * (dp - d[:, None])
  ds = tl.where(mask, ds, 0.0)
  ds = ds.to(dtype)
  extension.compile_hint(ds, "break_vf")  # break the VF fusion here
  dq += tl.dot(ds, k)  # tl.dot dispatches independently to Cube
  ```

  - **Case**: FA v4/v8 fwd — `tl.dot(p, v)` moved ahead of `p_sum` / `alpha`
  - **Case**: FA bwd\_q/bwd\_qkv — `break_vf` inserted after the `ds` computation to ensure `tl.dot` is scheduled to Cube
- 6.2 CV Cooperative Configuration: Sub-block Binding and the Complete Seven Parameters
  - **Problem**: CV-fused operators require Cube and Vector to cooperate at a 1:2 ratio (matching the 1 Cube + 2 Vector architecture), but the default configuration does not enable cooperation—Cube and Vector are scheduled independently and cannot achieve pipeline parallelism. In addition, CV-fused operators need a complete set of compilation parameters to control CV cooperative behavior
  - **Solution 1**: Enable `enable_auto_bind_sub_block=True` for CV-fused operators (automatically bind sub-blocks to achieve CV 1:2 cooperation); disable it for pure Vector operators (no Cube to cooperate with)
  - **Solution 2**: Configure the complete seven-parameter set for CV-fused operators to precisely control CV cooperation, multi-buffering, synchronization strategy, and so on

  ```python
  # ── sub-block binding decision ──
  # CV-fused ops (with tl.dot): enable sub-block binding for CV 1:2 cooperation
  fwd_kernel[grid](..., enable_auto_bind_sub_block=True)
  # pure Vector ops (no tl.dot): disable sub-block binding
  rmsnorm_kernel[grid](..., enable_auto_bind_sub_block=False)

  # ── full seven-parameter CV config (for CV-fused ops only) ──
  fwd_kernel[grid](
      ...,
      enable_mixed_cv=True,                              # enable mixed Cube/Vector scheduling
      sync_solver=True,                                  # auto-solve CV sync points
      enable_auto_bind_sub_block=True,                   # auto-bind sub-blocks (CV 1:2 cooperation)
      set_workspace_multibuffer=2,                       # workspace double buffering
      limit_auto_multi_buffer_of_local_buffer="no-limit", # do not limit UB multi-buffer allocation
      enable_flatten=False,                              # must be False for CV fusion (cannot flatten)
      multibuffer=True,                                  # UB double buffering, load-compute overlap
  )

  # ── pure Vector op config (only 2 parameters needed) ──
  rmsnorm_kernel[grid](
      ...,
      multibuffer=True,
      limit_auto_multi_buffer_of_local_buffer="no-limit",
  )
  ```

  - **Case**: FA v8 full series — complete seven-parameter configuration
  - **Case**: FA bwd\_q — changed from `enable_auto_bind_sub_block=False` to enabled
- 6.3 Scale Fusion: Reduce FixPipe Post-Processing
  - **Problem**: Operations after `tl.dot`, such as scale multiplication and accumulation, execute in the fixpipe stage or on the Vector unit, increasing pressure on the Vector unit. In particular, the three-step operation of `alpha` scaling + PV matmul + accumulation in online softmax occupies Vector cycles at each step
  - **Solution 1 (fuse scale into the input)**: Move the scale multiplication after the dot into the dot input, removing one Vector multiplication
  - **Solution 2 (Accumulator-in-dot)**: Fuse alpha scaling + PV matmul + accumulation into a single three-argument `tl.dot` call `tl.dot(p, v, acc)`, using Cube's hardware accumulator
  - **Solution 3 (k\_scale post-dot)**: Move k\_scale from pre-dot (multiply k by scale before the dot) to post-dot (fuse it with the result after the dot), eliminating the extra Vector multiplication

  ```python
  # ── fuse Scale into the input (SDPA backward) ──
  # Before: scale after the dot, one extra Vector multiply
  dq += tl.dot(ds, k) * scale
  # After: fold scale into ds (the dot input), removing the post-dot multiply
  ds = ds * scale
  dq += tl.dot(ds, k)

  # ── Accumulator-in-dot (SDPA forward online softmax) ──
  # Before: scale + matmul + accumulate (three steps, three Vector/Cube ops)
  block_o = alpha[:, None] * block_o + tl.dot(block_p, block_v)
  # After: fused into a single three-argument dot (Cube hardware accumulator does scale + add)
  block_o = tl.dot(block_p, block_v, block_o * alpha[:, None])

  # ── k_scale post-dot（LightningIndexer）──
  # Before: pre-dot Vector multiply (scale the whole k matrix)
  k = k * k_scale[:, None]
  qk = tl.dot(q, tl.trans(k))
  # After: fold scale into the following ReLU (only scales the qk result, fewer elements)
  qk = tl.dot(q, tl.trans(k))
  relu_qk = tl.maximum(qk * k_scale[None, :], 0.0)
  ```

  - **Case**: SDPA fwd — accumulator-in-dot fusion
  - **Case**: SDPA bwd — scale fused into the matmul input
  - **Case**: LightningIndexer — k\_scale post-dot fusion

<a id="chapter-7"></a>

### Chapter 7: Load-Compute Overlap and Software Pipelines: Overlap Data Movement with Computation

> **Core idea**: On NPUs, data movement is performed by dedicated DMA engines that are physically separate from the compute units. The core of load-compute overlap is to exploit this physical separation so that MTE2 (move-in) and Vector/Cube computation **overlap automatically**.
>
> **(1) Dedicated DMA engines and physical separation.** On GPUs, `tl.load` / `tl.store` execute through the SM's internal LD/ST queues and share Warp scheduling resources with computation—load-compute overlap requires explicitly managing asynchronous copies with `cp.async` + `num_stages`; otherwise load and compute execute serially. NPUs have **physically independent dedicated DMA engines**: MTE2 (GM↔L1/UB, the data move-in engine) and MTE3 (UB→GM/L1, the data move-out engine), which are different hardware Pipelines from the Vector/Cube compute units (PIPE\_MTE2/PIPE\_MTE3 vs. PIPE\_V/PIPE\_M). This means DMA transfers and computation are **naturally parallel**—while MTE2 moves in the next block of data, Vector can process the current block, with no explicit asynchronous management by the developer.
>
> **(2) The multibuffer double-buffering mechanism.** `multibuffer=True` allows the compiler to allocate two UB buffers for data blocks suited to pipelined execution, one for computing the current block and the other for moving in the next block. When estimating the peak, count two spaces for double-buffered blocks and compute the remaining buffers by actual occupancy (see Section 1.2). Two levels of defaults must be distinguished: when launching directly, the compiler option `multibuffer` defaults to `True` (the same for 910B and 910\_95), and only an explicit `multibuffer=False` or `num_stages=1` disables it; the autotune layer has its own defaults—910\_95 (register-based) autotune disables multibuffer by default, while 910B enables it by default, and configuration expansion generates a set of comparison configurations using the opposite default.
>
> **(3) The intra-core for loop—the standard pattern for load-compute overlap.** The intra-core `for` loop of a persistent kernel (Grid = number of physical cores) naturally forms a software pipeline—the previous round's compute overlaps automatically with the next round's load. This is because `tl.load` (MTE2) and `tl.dot`/computation (Cube/Vector) inside the loop belong to different PIPEs, and the compiler schedules them to execute in parallel automatically. Loop-invariant hoisting and recomputing pointer base + offset (avoiding `+=`) directly affect DMA parallelism efficiency—reloading invariants inside the loop or using `+=` to introduce RAW dependencies both prevent MTE2 from issuing in parallel.

- 7.1 Intra-core Loops + Loop-Invariant Hoisting: The Basic Pattern for Load-Compute Overlap
  - **Problem**: In the standard Grid mode, each program handles one block with no intra-core pipeline depth (only one load→compute→store, with no overlap); repeatedly loading invariants inside the loop (e.g., weight, col\_offsets) is pure waste—MTE2 moves the same data again each iteration
  - **Solution 1**: Replace the large Grid with an intra-core for loop so the previous round's compute overlaps with the next round's load (persistent kernel pattern)
  - **Solution 2**: Hoist loop-invariant computations/loads out of the loop, load only once, and reuse them directly inside the loop

  ```python
  # ── intra-core loop for load-compute overlap (RMSNorm persistent kernel) ──
  # Before: one block per program, no intra-core pipeline
  @triton.jit
  def rmsnorm_kernel(x_ptr, w_ptr, y_ptr, n_rows, ...):
      pid = tl.program_id(0)
      # processes a single row, no loop
      row = pid
      x = tl.load(x_ptr + row * stride + offs_d)
      ...  # compute
      tl.store(y_ptr + row * stride + offs_d, y)

  grid = (n_rows,)  # Grid may far exceed the number of physical cores

  # After: persistent kernel, intra-core loop handles multiple rows
  @triton.jit
  def rmsnorm_kernel(x_ptr, w_ptr, y_ptr, n_rows, ...,
                     NUM_CORES: tl.constexpr):
      pid = tl.program_id(0)
      # intra-core loop: previous compute overlaps with next load automatically
      for row in range(pid, n_rows, NUM_CORES):
          x = tl.load(x_ptr + row * stride + offs_d)  # this iteration load (MTE2)
          # previous compute (Vector) runs in parallel with this load
          mean = tl.sum(x * x, axis=0) / D
          rstd = 1.0 / tl.sqrt(mean + eps)
          y = (x * rstd[:, None]) * w + b
          tl.store(y_ptr + row * stride + offs_d, y)

  grid = (NUM_CORES,)  # Grid = number of physical cores

  # ── loop-invariant hoisting (RMSNorm weight load) ──
  # Before: reloads weight every iteration (loop invariant)
  for row in range(pid, n_rows, NUM_CORES):
      w = tl.load(w_ptr + offs_d)  # weight reloaded every iteration (wasteful)
      x = tl.load(x_ptr + row * stride + offs_d)
      y = (x * rstd[:, None]) * w + b
      tl.store(y_ptr + ..., y)

  # After: load weight once outside the loop, reuse it inside
  w = tl.load(w_ptr + offs_d)  # loaded once outside the loop
  col_offsets = tl.arange(0, D_ROUNDED)  # computed once outside the loop
  for row in range(pid, n_rows, NUM_CORES):
      x = tl.load(x_ptr + row * stride + col_offsets)
      y = (x * rstd[:, None]) * w + b
      tl.store(y_ptr + ..., y)
  ```

  - **Case**: RMSNorm — persistent kernel + weight/col\_offsets loaded outside the loop
- 7.2 Manual Loop Unrolling: Dual-Lane Parallelism Increases Pipeline Depth
  - **Problem**: A single-lane loop has limited pipeline depth—each round has only one load and one compute, so load/compute overlap is insufficient (after MTE2 moves in one block and Vector computes one block, MTE2 idles while waiting for Vector to finish)
  - **Solution**: Process 2 (or more) data blocks per round with dual-lane load/compute/store—lane 0's compute overlaps with lane 1's load, keeping both MTE2 and Vector fully loaded

  ```python
  # ── Before: single-lane loop, limited pipeline depth ──
  @triton.jit
  def rmsnorm_kernel(x_ptr, ..., NUM_CORES: tl.constexpr):
      pid = tl.program_id(0)
      for row in range(pid, n_rows, NUM_CORES):
          x = tl.load(x_ptr + row * stride + offs_d)  # single-lane load
          mean = tl.sum(x * x, axis=0) / D             # single-lane compute
          y = (x * rstd[:, None]) * w
          tl.store(y_ptr + row * stride + offs_d, y)   # single-lane store

  # ── After: two-lane unrolling, lane 0 compute overlaps lane 1 load ──
  @triton.jit
  def rmsnorm_kernel(x_ptr, ..., NUM_CORES: tl.constexpr):
      pid = tl.program_id(0)
      # processes 2 rows per iteration, stride doubled
      for row in range(pid * 2, n_rows, NUM_CORES * 2):
          # lane 0 and lane 1 loads can issue in parallel (no dependency)
          x_0 = tl.load(x_ptr + (row) * stride + offs_d)      # lane 0 load
          x_1 = tl.load(x_ptr + (row + 1) * stride + offs_d)  # lane 1 load
          # lane 0 compute (overlaps with lane 1 load)
          mean_0 = tl.sum(x_0 * x_0, axis=0) / D
          rstd_0 = 1.0 / tl.sqrt(mean_0 + eps)
          y_0 = (x_0 * rstd_0[:, None]) * w
          # lane 1 compute
          mean_1 = tl.sum(x_1 * x_1, axis=0) / D
          rstd_1 = 1.0 / tl.sqrt(mean_1 + eps)
          y_1 = (x_1 * rstd_1[:, None]) * w
          # two-lane store
          tl.store(y_ptr + (row) * stride + offs_d, y_0)
          tl.store(y_ptr + (row + 1) * stride + offs_d, y_1)
  ```

  - **Case**: RMSNorm — processes 2 rows per round (`pid*2` stride) with dual-lane load/compute/store
- 7.3 Enabling multibuffer: Ping-Pong Double Buffering
  - **Problem**: Without Ping-Pong double buffering, load and compute execute serially—Vector can start computing only after MTE2 finishes moving data in, and MTE2 idles while Vector computes
  - **Solution**: When launching directly, the compiler option `multibuffer` defaults to `True`, and you can also enable it explicitly with `multibuffer=True`; UB double buffering overlaps the next tile's memory load with the current tile's computation. Ping-Pong mode: buffer A serves the current tile's computation and buffer B serves the next tile's move-in, alternating. In autotune scenarios, the default on 910\_95 differs (disabled by default); to enable it, set `multibuffer=True` explicitly in `triton.Config`
  - **Trade-off**: Double buffering increases the copies of data blocks participating in the pipeline. If the estimated peak exceeds the target chip's UB budget, reduce `BLOCK_SIZE` or reduce the number of simultaneously live tensors

  ```python
  # ── Before: multibuffer explicitly disabled (multibuffer=False), load and compute are serial ──
  rope_kernel[grid](
      in_ptr, pos_ptr, cu_seqlens, out_ptr,
      head, base, DIM, max_seq_len, REVERSE,
      multibuffer=False,  # explicitly disabled; default is True (on), disable manually for serial execution
  )

  # ── After: explicitly enable multibuffer ──
  rope_kernel[grid](
      in_ptr, pos_ptr, cu_seqlens, out_ptr,
      head, base, DIM, max_seq_len, REVERSE,
      multibuffer=True,  # explicitly enable Ping-Pong double buffering
  )
  ```

  - **Case**: RoPE / Softcap / FA / RMSNorm — explicitly enable multibuffer
- 7.4 Pointer Dependency Elimination: Avoid RAW Dependencies from `+=` in Loops
  - **Problem**: `ptrs += BLOCK_SIZE` inside the loop introduces a Read-After-Write (RAW) dependency—the pointer value in the current iteration depends on the write result of the previous iteration, so the compiler cannot reorder instructions. The MTE2 load instruction must wait for the previous round's `+=` to finish before it can issue, blocking the pipeline
  - **Solution**: Compute the offset independently each round (`base + k * BLOCK_SIZE`) to eliminate cross-iteration RAW dependencies—each round's pointer address depends only on the loop variable `k` and the loop-external constant `base`, so the compiler can freely reorder load instructions

  ```python
  # ── Before: += introduces a RAW dependency, blocking parallel MTE2 issue ──
  @triton.jit
  def matmul_kernel(a_ptr, b_ptr, ...):
      # compute base addresses outside the loop
      a_ptrs = a_ptr + (offset_m[:, None] * K + offset_k[None, :])
      b_ptrs = b_ptr + (offset_k[:, None] * N + offset_n[None, :])
      for k in range(0, tl.cdiv(K, BLOCK_K)):
          a = tl.load(a_ptrs)  # load must wait for the previous a_ptrs += to finish before issuing
          b = tl.load(b_ptrs)
          acc += tl.dot(a, b)
          a_ptrs += BLOCK_K       # RAW: next load waits for this one to finish
          b_ptrs += BLOCK_K * N   # RAW: next load waits for this one to finish

  # ── After: recompute the offset every iteration, no RAW dependency ──
  @triton.jit
  def matmul_kernel(a_ptr, b_ptr, ...):
      # base addresses computed outside the loop (invariants)
      a_ptrs_base = a_ptr + (offset_m[:, None] * K + offset_k[None, :])
      b_ptrs_base = b_ptr + (offset_k[:, None] * N + offset_n[None, :])
      for k in range(0, tl.cdiv(K, BLOCK_K)):
          # recompute the address per iteration: base + k * stride (no cross-iteration dependency)
          a_ptrs = a_ptrs_base + k * BLOCK_K
          b_ptrs = b_ptrs_base + k * BLOCK_K * N
          a = tl.load(a_ptrs)  # no RAW, can issue early
          b = tl.load(b_ptrs)
          acc += tl.dot(a, b)
  ```

  - **Case**: Fused MatMul fwd — `a_ptrs_base + k * BLOCK_SIZE_K` replaces the in-loop `+=`
  - **Case**: RMSNorm — the row-direction offset is computed independently each round
- 7.5 Advanced Pipelines: parallel Loops + Preload/Cool-down
  - **Problem 1**: A loop without loop-carried dependencies (each round is independent) is not recognized by the compiler as suitable for parallel execution, and multiple GM loads are issued serially—the compiler conservatively issues each round's load in order even when there is no data dependency between them
  - **Solution 1**: Use the CANN extension's `parallel` to mark loops without loop-carried dependencies, hinting the compiler to issue each round's load in parallel
  - **Problem 2**: Cube tasks are issued block by block serially, with insufficient pipeline depth—only one `tl.dot` is issued per round, and the Cube unit idles during fixpipe
  - **Solution 2**: Issue `preload` extra Cube tasks from the outer loop (preloading multiple blocks of data), and use the last `preload` loop iterations for cool-down (waiting for Cube results to be written back)

  ```python
  # ── parallel loop: parallelize multiple dependency-free GM loads ──
  import triton.language.extra.cann.extension as extension

  # Before: ordinary loop, compiler issues each load serially
  for page_iter in range(PAGE_AGGREGATION_NUM):
      k_slice = tl.load(k_ptr + page_iter * stride)  # serial load

  # After: marked as parallel, compiler issues each load in parallel
  for page_iter in extension.parallel(0, PAGE_AGGREGATION_NUM):
      k_slice = tl.load(k_ptr + page_iter * stride)  # parallel load

  # ── Preload + Cool-down: issue extra Cube tasks ──
  preload = 3  # preload 3 blocks
  # the outer loop issues preload extra Cube tasks
  end_block = end_block + preload  # extend the loop range to issue 3 extra blocks
  for sq_loop in range(start, end_block, step):
      if sq_loop < last_loop:
          # normal path: issue a Cube task + preload the next block
          qk = tl.dot(q, k)  # Cube task
          k_next = tl.load(...)  # preload the next block
      else:
          # cool-down: the last preload iterations wait for Cube results to drain
          # issue no new Cube tasks, only consume the already-issued results
          acc = acc + qk_result
  ```

  - **Case**: FA/SWA page aggregation — the parallel loop parallelizes multiple GM loads
  - **Case**: fa-opt/fast\_fa\_fwd — preload=3 extra issuance + cool-down

### Chapter 8: Operator Fusion: Eliminate Unnecessary Memory Round Trips

> **Core idea**: The performance bottleneck of memory-bound operators is GM access bandwidth. Operator fusion merges multiple operations into a single kernel, keeps intermediate data in registers/UB, and eliminates GM write-back and reload.
>
> **(1) The cost of GM round trips.** In an operator chain without fusion, the output of each operation must be written back to GM (Global Memory, HBM) and read back by the next operation—each GM round trip costs hundreds to thousands of clock cycles (GM bandwidth is about 1-2 TB/s, while UB bandwidth is about 30-50 TB/s, a 20-30× gap). Take `RMSNorm(x) * gated` as an example. Without fusion: kernel 1 computes `gated = silu(x @ w_gate)` → writes back to GM → kernel 2 reads `gated` back → computes `rmsnorm(gated)` → writes back to GM. The two GM round trips consume a lot of bandwidth. After fusion, `gated` stays in registers/UB throughout, and GM accesses drop from 4 (2 reads + 2 writes) to 2 (1 read + 1 write).
>
> **(2) Levels of fusion.** Operator fusion on NPUs has four levels, from low to high: **elementwise fusion** (simplest, e.g., `x * sigmoid(x)` fused into silu in the same Vector instruction stream) → **multi-kernel fusion** (eliminates kernel launch overhead and intermediate GM accesses, e.g., the three-in-one backward QKV) → **Pass fusion** (eliminates scratch intermediate storage, e.g., Two-Pass → Single-Pass with intermediate data kept in registers throughout) → **compute-unit upgrade fusion** (Vector → Cube, e.g., per-Q-head Vector multiplication changed to a Cube matmul grouped by KV head).
>
> **(3) NPU-specific fusion techniques.** Besides general fusion techniques, NPUs have two unique fusion methods: **3D Block Pointer fusion**—use a 3D block\_ptr `(BLOCK, Q_HEAD_NUM, V_DIM)` to load all heads' data at once, exploiting the multi-dimensional transfer capability of hardware DMA descriptors to eliminate per-head serial loading; **layout-consistency fusion**—unify the data layout (e.g., D-T layout throughout) to eliminate `tl.trans` transpose operations inside the kernel (each transpose requires one UB-internal data movement plus format conversion, a significant overhead).

- 8.1 Multi-Kernel Fusion: Eliminate Launch Overhead and Intermediate GM Accesses
  - **Problem**: Multiple independent kernels execute serially; each kernel's output is written back to GM and read back by the next kernel. More seriously, front-end computation (e.g., Q\@K^T and the softmax probability matrix P in backpropagation) is repeated across kernels—the bwd\_q kernel computes P, and the bwd\_kv kernel computes P again
  - **Solution**: Fuse multiple independent kernels into a single kernel, execute the front-end computation only once, and keep intermediate data in registers/UB throughout
  - **Three typical scenarios**:
    - Backward QKV three-in-one: bwd\_q + bwd\_kv → bwd\_qkv (dq uses atomic\_add or per-core workspace to handle multi-core write conflicts)
    - Elementwise operation fusion: GELU(x) + GELU(x)\*y → a single kernel (eliminates the GM round trip of the intermediate GELU(x))
    - softmax + cumulative sampling: softmax + multinomial → a single kernel (eliminates the GM round trip of the probability matrix)

  ```python
  # ── fused backward QKV (Flash Attention backward) ──
  # Before: two separate kernels, the front-end compute (P matrix) runs twice
  # kernel 1: bwd_q → computes P = softmax(Q@K^T) → dq = P @ (do - sum) @ K
  bwd_q_kernel[grid](q, k, v, do, dq, ...)  # P is computed here
  # kernel 2: bwd_kv → recomputes P → dk = P^T @ do @ Q, dv = P^T @ do @ V
  bwd_kv_kernel[grid](q, k, v, do, dk, dv, ...)  # P is computed again

  # After: single kernel, the front-end compute runs only once
  # bwd_qkv → dq, dk, dv are produced together
  # P is computed once; dq/dk/dv share the P matrix
  bwd_qkv_kernel[grid](
      q, k, v, do,
      dq, dk, dv,  # fused three-in-one outputs
      ...,
      # dq uses atomic_add to handle multi-core write conflicts (multiple programs write the same dq address)
  )
  # autotune needs reset_to_zero=["dq_ptr"] to avoid accumulation across evaluations
  ```

  - **Case**: FA v8 bwd — `fused bwd_qkv_kernel`, with dq using atomic\_add
  - **Case**: GELU+Mul — two elementwise operations fused into a single kernel
  - **Case**: Sample — `_top_k_sample_kernel` fuses softmax + multinomial
- 8.2 Two-Pass → Single-Pass Fusion: Eliminate Scratch Intermediate Storage
  - **Problem**: In two-pass computation, Pass 1's intermediate result is written back to GM (scratch buffer), and Pass 2 reads it back to continue—two GM accesses (one write + one read), and the scratch buffer consumes extra memory. Take Gate RMSNorm as an example: Pass 1 computes `gated = silu(x @ w_gate)` → writes to GM scratch → Pass 2 reads the scratch back → computes `rmsnorm(gated)`
  - **Solution**: Fuse into a single pass, keep the intermediate data (the gated values) in registers/UB throughout, and eliminate the scratch GM round trip and extra memory usage

  ```python
  # ── Before: two passes, gated written back to a GM scratch ──
  # Pass 1: compute gated → write to scratch (GM)
  gated = silu(x @ w_gate)  # front-end compute
  torch.empty_like(gated).copy_(gated)  # write back to GM scratch

  # Pass 2: read scratch → compute RMSNorm
  gated_from_gm = load_from_scratch()  # read back from GM
  mean = tl.sum(gated_from_gm ** 2, axis=0) / D
  y = gated_from_gm * rsqrt(mean + eps) * weight

  # ── After: single pass, gated stays in registers/UB throughout ──
  # gated is not written back to GM; passed to RMSNorm directly from registers
  gated = silu(x @ w_gate)  # front-end compute, result lives in registers
  # apply RMSNorm directly on the in-register gated (no GM round trip)
  mean = tl.sum(gated ** 2, axis=0) / D  # gated is in registers, zero GM access
  y = gated * rsqrt(mean + eps) * weight
  ```

  - **Case**: Gate RMSNorm — two passes fused into one, with gated values kept in registers throughout
  - **Case**: RMSNorm single pass — with `BLOCK_DIN=Din` (removing next\_power\_of\_2) so the reduction loop executes only once
- 8.3 Dimension Fusion: Multi-Head Loading and Grid Parallelism
  - For a contiguous layout `(tokens, heads, dim)`, the strides of a 3D block pointer are `(heads * dim, dim, 1)`; the starting `offsets` and the block size `block_shape` are both filled in the same dimension order.
  - The following compares two partitioning schemes using RoPE's half-rotation `(left, right) → (−right, left)`. With `TILE_HEADS=heads`, one program handles all heads of the same token block. With `TILE_HEADS=1`, heads are flattened into a one-dimensional Grid so different heads can be handled by different programs.
  - The example uses an even `dim` and a `TILE_HEADS` that divides `heads`, and explicitly checks the boundary of the last partial block on the token axis. Both partitioning schemes run on Ascend910B4.

  ```python
  import torch
  import torch_npu
  import triton
  import triton.language as tl


  @triton.jit
  def rotate_heads(x, out, n_tokens, HEADS: tl.constexpr, DIM: tl.constexpr,
                   BLOCK: tl.constexpr, TILE_HEADS: tl.constexpr):
      pid = tl.program_id(0)
      row = (pid // (HEADS // TILE_HEADS)) * BLOCK
      head = (pid % (HEADS // TILE_HEADS)) * TILE_HEADS
      x_lo = tl.make_block_ptr(
          base=x, shape=(n_tokens, HEADS, DIM), strides=(HEADS * DIM, DIM, 1),
          offsets=(row, head, 0), block_shape=(BLOCK, TILE_HEADS, DIM // 2), order=(2, 1, 0),
      )
      y_lo = tl.make_block_ptr(
          base=out, shape=(n_tokens, HEADS, DIM), strides=(HEADS * DIM, DIM, 1),
          offsets=(row, head, 0), block_shape=(BLOCK, TILE_HEADS, DIM // 2), order=(2, 1, 0),
      )
      left = tl.load(x_lo, boundary_check=(0,), padding_option="zero")
      right = tl.load(tl.advance(x_lo, (0, 0, DIM // 2)), boundary_check=(0,), padding_option="zero")
      tl.store(y_lo, -right, boundary_check=(0,))
      tl.store(tl.advance(y_lo, (0, 0, DIM // 2)), left, boundary_check=(0,))


  tokens, heads, dim, block = 35, 4, 64, 16
  x = torch.randn((tokens, heads, dim), device="npu", dtype=torch.float32)
  expected = torch.cat((-x[..., dim // 2:], x[..., :dim // 2]), dim=-1)
  for tile_heads in (heads, 1):
      out = torch.empty_like(x)
      grid = (triton.cdiv(tokens, block) * (heads // tile_heads),)
      rotate_heads[grid](x, out, tokens, heads, dim, block, tile_heads)
      torch.testing.assert_close(out, expected)
      print(f"TILE_HEADS={tile_heads}: OK")
  ```

  - **Case**: FA v8 bwd\_preprocess — 3D block\_ptr fuses the reduction across all heads
  - **Case**: KV Cache — head dimension flattened into the Grid
- 8.4 Compute-Unit Upgrade Fusion: Vector → Cube
  - **Problem**: In GQA decode scenarios (GROUP\_SIZE Q heads share one set of KV), per-Q-head Vector elementwise multiplication + reduction is inefficient—each Q head independently computes `qk = tl.sum(q[None, :] * k, axis=...)`, the Vector unit performs elementwise multiplication + reduction, and the Cube unit idles
  - **Solution**: Change the per-Q-head Vector multiplication to a Cube matmul grouped by KV head, fusing GROUP\_SIZE Q heads into the M dimension of one matmul—the Cube unit's `mmad` instruction computes the dot products of GROUP\_SIZE Q heads with KV in one shot

  ```python
  # ── Before: Vector elementwise multiply + reduction (GQA decode) ──
  # process Q heads one by one; the Vector unit does elementwise multiply + sum reduction
  for q_head in range(GROUP_SIZE):
      q = tl.load(q_ptr + q_head * stride)  # a single Q head
      # Vector elementwise multiply + reduction (Cube idle)
      qk = tl.sum(q[None, :] * k, axis=head_dim)  # Vector multiply + sum
      # ... subsequent softmax ...

  # ── After: Cube matmul, GROUP_SIZE Q heads fused ──
  # group by KV head; GROUP_SIZE Q heads fuse into the M dimension of the matmul
  q_group = tl.load(q_ptr + kv_head * GROUP_SIZE * stride)  # GROUP_SIZE Q heads
  # Cube matmul: dot products of GROUP_SIZE Q heads with K in one shot
  qk = tl.dot(q_group, tl.trans(k))  # Cube mmad, task count reduced by GROUP_SIZE×
  # ... subsequent softmax ...
  ```

  - **Case**: FA/SWA decode — GQA group fusion + Cube grid
- 8.5 Mask Precomputation Fusion + Group Fusion + Layout Consistency
  - **Problem 1**: Computing the mask elementwise at runtime with mask\_fn is expensive—each program dynamically computes the combination of causal mask, local mask, and attention arg mask inside the kernel, consuming many Vector cycles
  - **Solution 1**: Precompute mask\_tensor (on the host CPU) and load the precomputed result directly inside the kernel, turning Vector computation into MTE2 move-in
  - **Problem 2**: Calling RMSNorm in a per-group loop incurs kernel launch overhead—each group launches its own kernel, so N groups incur N launches
  - **Solution 2**: Fuse all groups into a single kernel; use a `head_to_group` lookup table + `tl.where` weight selection to handle different weights for different groups in an intra-core loop
  - **Problem 3**: `tl.trans` inside the kernel is expensive—each transpose requires one UB-internal data movement plus format conversion
  - **Solution 3**: Unify the data layout, using a consistent D-T layout throughout (input, weight, and output all use the same layout), eliminating all transposes

  ```python
  # ── Mask precomputation (Flash Attention) ──
  # Before: elementwise mask computed at runtime (Vector compute inside the kernel)
  @triton.jit
  def mask_fn(q_attn_arg, k_attn_arg, q_offset, k_offset):
      tril_causal = q_offset[:, None] >= k_offset[None, :]
      attn_args_mask = (q_attn_arg == k_attn_arg) | (k_attn_arg == 0)
      return (tril_causal & attn_args_mask) | (q_offset == k_offset)

  mask = mask_fn(q_attn_arg, k_attn_arg, offset_m, offset_n)  # Vector compute

  # After: load the precomputed mask directly (MTE2 move inside the kernel)
  # precompute mask_tensor on the host [batch, max_q_len, max_k_len]
  mask = tl.load(mask_block_ptr)  # MTE2 move, zero Vector compute

  # ── Group RMSNorm fusion ──
  # Before: per-group loop, N kernel launches
  for group in range(num_groups):
      rmsnorm_kernel[grid](x[group], weight[group])  # one kernel launch each time

  # After: a single kernel fuses all groups
  @triton.jit
  def group_rmsnorm_kernel(x_ptr, weight_ptr, head_to_group_ptr, ...):
      pid = tl.program_id(0)
      head = pid  # each program handles one head
      group = tl.load(head_to_group_ptr + head)  # look up which group the head belongs to
      # use tl.where to select the weight of the corresponding group
      w = tl.load(weight_ptr + group * stride + offs_d)
      ...  # RMSNorm compute

  # ── Conv1D layout consistency ──
  # Before: 3 transposes after loads (input, weight, output each once)
  x = tl.trans(tl.load(x_ptr + ...))   # transpose 1: input
  w = tl.trans(tl.load(w_ptr + ...))   # transpose 2: weight
  result = tl.dot(x, w)
  out = tl.trans(result)                # transpose 3: output
  tl.store(out_ptr + ..., out)

  # After: D-T layout consistent throughout, no transposes
  x = tl.load(x_ptr + ...)   # D-T layout load, no transpose
  w = tl.load(w_ptr + ...)   # D-T layout load, no transpose
  result = tl.dot(x, w)      # D-T layout matmul
  tl.store(out_ptr + ..., result)  # D-T layout store, no transpose
  ```

  - **Case**: FA v5/v8 bwd — mask\_tensor replaces mask\_fn
  - **Case**: GroupRMSNorm — `_group_rmsnorm_interleaved_kernel`
  - **Case**: Conv1D — 4 transposes → consistent layout throughout

### Chapter 9: Mask Computation Optimization: Minimize Boundary-Processing Overhead

> **Core idea**: Mask operations are pure overhead—they produce no useful computation result and only ensure boundary correctness. The goal of mask optimization is to systematically eliminate unnecessary mask computation and minimize the cost of necessary masks.
>
> **(1) The NPU cost of masks.** Every mask instruction occupies Vector execution cycles—mask boolean comparisons (e.g., `offs < N`), boolean operations (e.g., `mask1 & mask2`), and type conversions (e.g., `mask.to(float)`) all execute on the Vector unit and compete with useful computation for Vector resources. A subtler cost: a multiplicative mask (`(1 - mask) * -inf`) requires three instructions—type conversion + multiplication + subtraction—whereas `tl.where(mask, value, -inf)` needs only one select instruction. In addition, the result of mask boolean operations is of type int1 on NPUs; when it participates in floating-point operations, an explicit type conversion is required, otherwise implicit conversion may trigger undefined behavior.
>
> **(2) Three optimization levels.** Mask optimization has three levels, from least to most efficient: **implementation optimization**—change multiplicative masks to `tl.where` and multi-mask combinations to a precomputed single mask, reducing the instruction count; **precomputation and caching**—move runtime mask computation to the host CPU (outside the kernel), so the kernel only needs one MTE2 load to move in the precomputed result, turning Vector computation into DMA move-in; **redundancy elimination**—use alignment information and constexpr compile-time constants to eliminate the mask code entirely (dead code elimination), which is the most efficient—eliminating the mask code completely rather than optimizing its execution.
>
> **(3) Common scenarios of redundant masks.** When `BLOCK_SIZE = HEAD_DIM`, the tail-dimension mask (`offs_k < HEAD_DIM`) is always True and is dead code; when the Grid already guarantees that pid stays in bounds, the `% M` modulo operation (to prevent pid from going out of bounds) is redundant; when the mask already covers the boundary or BLOCK divides the dimension, the extra boundary-check mask is duplicated. These redundant masks can be controlled by `tl.constexpr` compile-time constants, letting the compiler eliminate the entire block of code directly.

- 9.1 Mask Implementation Optimization: tl.where Instead of Multiplicative Masks
  - **Problem**: The multiplicative mask `(1 - mask) * -inf` requires three instructions: `mask.to(float)` (bool→float type conversion) + `1.0 - mask_float` (subtraction) + `result * 1e6` (multiplication). Three Vector instructions are used just to implement one conditional select
  - **Solution**: `tl.where(mask, value, -inf)` needs only one Vector select instruction—the hardware directly selects value or -inf according to the mask condition, with no type conversion or multiplication

  ```python
  # ── Before: multiply mask (3 instructions) ──
  @triton.jit
  def attn_kernel(q_ptr, k_ptr, ...):
      # ... compute qk scores ...
      mask = (offs_m[:, None] < Q_LEN) & (offs_n[None, :] < K_LEN)
      # multiply mask: cast + subtract + multiply (3 Vector instructions)
      block_s = qk - (1.0 - mask.to(tl.float32)) * 1e6  # subtract a large number at out-of-bounds positions

  # ── After: where mask (1 instruction) ──
  @triton.jit
  def attn_kernel(q_ptr, k_ptr, ...):
      # ... compute qk scores ...
      mask = (offs_m[:, None] < Q_LEN) & (offs_n[None, :] < K_LEN)
      # where mask: hardware conditional select (1 Vector instruction)
      block_s = tl.where(mask, qk, -1e6)  # set out-of-bounds positions directly to -inf
  ```

- 9.2 Precomputed Mask + Global Cache: From Runtime Computation to Direct Loading
  - **Problem**: Multiple mask loads + boolean operations computed elementwise inside the kernel are expensive. Take SWA as an example: causal mask + local window mask + attention arg mask + query mask, 4 mask loads + 3 boolean operations (`&` and `|` combinations), each occupying Vector cycles. More seriously, these masks are recomputed on every forward even when the mask parameters (window\_size, etc.) have not changed
  - **Solution 1**: Precompute a single mask instead of combining multiple masks—the host combines all masks into one precomputed mask\_tensor, and the kernel needs only 1 MTE2 load
  - **Solution 2**: Cache the precomputed mask tensor when the mask parameters are unchanged—use the mask parameters (e.g., window\_size) as the cache key, and return the cached mask\_tensor directly when the parameters are unchanged, avoiding repeated precomputation

  ```python
  # ── precompute a single mask (SWA prefill) ──
  # Before: 4 loads + 3 boolean ops (elementwise compute inside the kernel)
  @triton.jit
  def swa_kernel(q_ptr, k_ptr, ...):
      # 4 mask loads
      tril_mask = gen_mask_tril(offs_m, offs_n)       # causal lower triangle
      triu_mask = gen_mask_triu(offs_m, offs_n)       # attention-arg upper triangle
      bound_mask = gen_mask_bound(offs_n, K_LEN)      # boundary mask
      q_mask = gen_mask_q(offs_m, Q_LEN)              # query boundary
      # combine with 3 boolean ops
      mask = tril_mask & (triu_mask | bound_mask) & q_mask  # Vector compute

  # After: 1 load (single mask precomputed on the host)
  @triton.jit
  def swa_kernel(q_ptr, k_ptr, mask_ptr, ...):
      # 1 MTE2 load, zero Vector compute
      mask = tl.load(mask_ptr + offsets)  # load the precomputed mask directly

  # ── global cache (SWA prefill) ──
  # Before: recomputes the precomputed mask on every call
  def swa_forward(q, k, window_size, ...):
      mask = precompute_mask(window_size, ...)  # recomputed every forward
      swa_kernel[grid](q, k, mask, ...)

  # After: cache hit when the mask parameters are unchanged
  _GLOBAL_WINDOW_SIZE = None
  _CACHED_MASK = None

  def swa_forward(q, k, window_size, ...):
      global _GLOBAL_WINDOW_SIZE, _CACHED_MASK
      if _GLOBAL_WINDOW_SIZE == window_size:
          mask = _CACHED_MASK  # cache hit, zero compute
      else:
          mask = precompute_mask(window_size, ...)
          _CACHED_MASK = mask
          _GLOBAL_WINDOW_SIZE = window_size
      swa_kernel[grid](q, k, mask, ...)
  ```

  - **Case**: SWA prefill — `gen_mask_causal_with_window` JIT + `_GLOBAL_WINDOW_SIZE` cache
- 9.3 Redundant Mask Elimination: Delete Dead Code Using Alignment Information
  - **Problem**: When BLOCK\_SIZE = HEAD\_DIM, BLOCK divides the dimension, or the mask already covers the boundary, the extra mask check is dead code—the condition is always True, but mask instructions are still generated and executed at runtime
  - **Four elimination scenarios**:
    - Tail-dimension mask: when `BLOCK_SIZE = HEAD_DIM`, `offs_k < HEAD_DIM` is always True (because `offs_k = arange(0, HEAD_DIM)`); remove `& (offs_k < HEAD_DIM)`
    - masked\_out\_rows safety guard: on non-first-block paths, m\_i already has a valid value (the previous round's m\_new), so an all -inf row cannot occur, and the `masked_out_rows` check is redundant
    - KV\_LEN / IS\_FULL\_BLOCKS conditional masks: when the mask already covers the boundary or BLOCK divides the dimension, the extra KV\_LEN boundary check is duplicated
    - `% M / % N` modulo operations: the Grid already guarantees that pid stays in bounds (`pid < NUM_BLOCKS_M`), so the modulo `% M` is redundant, and the `%` operation causes scalar degradation on NPUs (5-10× performance drop)

  ```python
  # ── tail-dim mask elimination (FlexAttention) ──
  # Before: two-dimension check (the tail check still runs even when BLOCK_K == HEAD_DIM)
  mask = (offs_m[:, None] < Q_LEN) & (offs_k[None, :] < HEAD_DIM)
  # when BLOCK_K == HEAD_DIM, offs_k = arange(0, HEAD_DIM) < HEAD_DIM is always True

  # After: HEAD_DIM = BLOCK_SIZE, tail check is redundant and removed
  mask = (offs_m[:, None] < Q_LEN)  # keep only the M-dimension boundary check

  # ── masked_out_rows elimination (FlexAttention online softmax) ──
  # Before: safety guard (3 instructions) preventing NaN from all--inf rows
  masked_out_rows = (m_ij == float('-inf'))  # check whether the row is all -inf
  m_ij_masked = tl.where(masked_out_rows, 0, m_ij)  # set to 0 when all -inf
  alpha = tl.exp(m_i - m_ij_masked)  # safe exp

  # After: m_i already holds a valid value on non-first-block paths, use it directly (saves 3 instructions)
  alpha = tl.exp(m_i - m_ij)  # no safety guard needed

  # ── modulo elimination (SwiGLU fwd) ──
  # Before: modulo prevents out-of-bounds (and % causes scalar degradation)
  offset = (pid * BLOCK + tl.arange(0, BLOCK)) % M  # % op, scalar degradation

  # After: the Grid already guarantees pid stays in bounds, modulo is redundant
  offset = pid * BLOCK + tl.arange(0, BLOCK)  # contiguous addresses, vectorized
  ```

  - **Case**: FlexAttention — removed tail-dimension masks, masked\_out\_rows, and KV\_LEN boundary guards (6 places)
  - **Case**: SwiGLU fwd — modulo removed from offset
- 9.4 Compile-Time Mask Elimination: Control Code Generation with constexpr
  - **Problem**: When the number of columns/tokens is aligned (e.g., `n_cols % BLOCK_SIZE == 0`), the mask code is dead code (the condition is always True), but the runtime condition check still generates mask instructions—the compiler cannot determine at runtime whether the condition is always True and conservatively generates mask code
  - **Solution**: Use a compile-time constant (`tl.constexpr`) to control whether mask code is generated—move the "aligned or not" decision from runtime to compile time, so the compiler eliminates the entire dead code block at compile time

  ```python
  import torch
  import torch_npu
  import triton
  import triton.language as tl
  from triton.language.extra.cann import libdevice

  # ── Before: always generates the mask (even when columns are aligned) ──
  @triton.jit
  def gelu_masked(x_ptr, y_ptr, n_cols,
                      BLOCK_SIZE: tl.constexpr):
      pid = tl.program_id(0)
      offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
      # always generates the mask, even when n_cols % BLOCK_SIZE == 0 (mask is always True)
      mask = (offs < n_cols)
      x = tl.load(x_ptr + offs, mask=mask, other=0.0)
      y = x * 0.5 * (1.0 + libdevice.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
      tl.store(y_ptr + offs, y, mask=mask)

  # ── After: constexpr controls it, mask eliminated at compile time ──
  @triton.jit
  def gelu_fwd_kernel(x_ptr, y_ptr, n_cols,
                      BLOCK_SIZE: tl.constexpr,
                      COL_ALIGNED: tl.constexpr):  # compile-time constant
      pid = tl.program_id(0)
      offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
      if not COL_ALIGNED:
          # generate mask code only when unaligned (decided at compile time)
          mask = (offs < n_cols)
          x = tl.load(x_ptr + offs, mask=mask, other=0.0)
          y = x * 0.5 * (1.0 + libdevice.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
          tl.store(y_ptr + offs, y, mask=mask)
      else:
          # no mask when aligned (the compiler removes the masked branch)
          x = tl.load(x_ptr + offs)  # no mask
          y = x * 0.5 * (1.0 + libdevice.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
          tl.store(y_ptr + offs, y)  # no mask

  # Check both the always-masked and conditionally masked kernels against the reference for each shape.
  for n_cols in (240, 256):
      block = 128
      x = torch.linspace(-4, 4, n_cols, dtype=torch.float32)
      expected = torch.nn.functional.gelu(x, approximate="tanh")
      x = x.to("npu")
      grid = (triton.cdiv(n_cols, block),)
      y_masked = torch.full_like(x, float("nan"))
      y = torch.full_like(x, float("nan"))
      gelu_masked[grid](x, y_masked, n_cols, BLOCK_SIZE=block)
      gelu_fwd_kernel[grid](x, y, n_cols, BLOCK_SIZE=block, COL_ALIGNED=n_cols % block == 0)
      for actual in (y_masked, y):
          torch.testing.assert_close(actual.cpu(), expected, atol=1e-5, rtol=1e-5)
  ```

  - **Case**: GELU — `COL_ALIGNED` constexpr eliminates the mask
  - **Case**: VisionRoPE — `TOKEN_ALIGNED` constexpr eliminates the mask

<a id="chapter-10"></a>

### Chapter 10: Memory Access and Data Paths: Optimize Data Movement

> **Core idea**: On NPUs, data movement is performed by dedicated DMA engines that are physically separate from compute units. The core of memory access optimization is: reduce the number of transfers, improve transfer efficiency, and exploit hardware data path characteristics.
>
> **(1) Dependence on contiguous address streams.** NPU DMA engines (MTE2/MTE3) rely on **contiguous address streams**—DMA descriptors issue contiguous transfers with a fixed stride, and discrete memory access (the lowest-dimension stride ≠ 1, i.e., non-contiguous addresses) degrades sharply in performance. This differs from the GPU Warp coalesced-access model: on GPUs, a 32-thread Warp can coalesce scattered addresses (as long as they fall in the same cache line), whereas NPU DMA engines require strictly contiguous addresses. With discrete access, the DMA engine degrades to element-by-element transfers, and bandwidth utilization may drop several-fold.
>
> **(2) The hardware advantages of Block Pointer.** `tl.make_block_ptr` uses hardware DMA descriptors to handle boundaries automatically—the DMA engine computes the transfer plan from the block\_ptr's shape/strides/block\_shape and automatically pads out-of-bounds positions with 0 (no manual mask needed). This is more efficient than manual pointer arithmetic + mask: the manual approach requires the Vector unit to compute offsets and masks (consuming Vector cycles), while the block\_ptr approach is handled by DMA descriptor hardware (zero Vector overhead). But note: on NPUs, a block\_ptr's **strides must reflect the real memory layout**; you cannot transpose by swapping strides (as you can on GPUs). Transpose semantics can only be expressed through the **order parameter**.
>
> **(3) Scalar degradation of `%` modulo.** On NPUs, the `%` modulo operation executes through the scalar ALU, causing vector operations to degrade into element-by-element scalar computation—addresses become non-contiguous, the DMA engine cannot issue contiguous transfers, and performance may drop **5-10×**. Use masks instead of modulo whenever possible: a mask is a vectorized comparison operation (preserving contiguous addresses), while modulo is a scalar operation (destroying contiguous addresses).
>
> **(4) CANN extension slices.** `extension.insert_slice` and `extension.extract_slice` can concatenate or extract tiles according to each dimension's offset, size, and stride. Section 10.2 uses them to aggregate K pages and split the output.

- 10.1 Precomputation and Caching: From Runtime Computation to Direct Loading
  - **Problem**: Transcendental computations such as sin/cos inside the kernel and the weight transpose on every forward are expensive repeated computations. Take RoPE as an example: each program computes `freqs = pos * inv_freq; sin = tl.sin(freqs); cos = tl.cos(freqs)` inside the kernel. `tl.sin`/`tl.cos` are expensive transcendentals (multiple Vector instructions), and the same sin/cos values are recomputed on every forward
  - **Solution 1 (Sin/Cos precomputation)**: Precompute sin/cos tables on the CPU, pass them into the kernel, and load them directly, turning transcendental computation into MTE2 move-in
  - **Solution 2 (weight-transpose cache)**: Cache the transpose result keyed by `data_ptr()` to eliminate repeated O(N·K) transposes—calling `weight.t().contiguous()` on every forward is O(N·K) data movement, but the transpose result can be cached and reused while the weight contents are unchanged

  ```python
  # ── Sin/Cos precomputation (RoPE) ──
  # Before: transcendentals computed inside the kernel (many Vector instructions)
  @triton.jit
  def rope_kernel(in_ptr, pos_ptr, out_ptr, ...):
      pos = tl.load(pos_ptr + offsets)
      freqs = pos[:, None] * inv_freq[None, :]  # compute frequencies
      sin = tl.sin(freqs)  # expensive transcendental (many Vector instructions)
      cos = tl.cos(freqs)  # expensive transcendental
      x1 = x0 * cos - y0 * sin  # rotation
      ...

  # After: load the precomputed results directly (1 MTE2 load)
  @triton.jit
  def rope_kernel(in_ptr, pos_ptr, sin_cache_ptr, cos_cache_ptr, out_ptr, ...):
      # load the precomputed sin/cos directly (zero transcendental compute)
      sin = tl.load(sin_cache_ptr + offsets)  # MTE2 move-in
      cos = tl.load(cos_cache_ptr + offsets)  # MTE2 move-in
      x1 = x0 * cos - y0 * sin  # rotation
      ...

  # host-side precomputation
  def rope_forward(x, position, ...):
      sin_cache, cos_cache = precompute_sin_cos(position, base, DIM)  # CPU compute
      rope_kernel[grid](x, position, sin_cache, cos_cache, out, ...)

  # ── weight-transpose cache (GEMM) ──
  # Before: transpose recomputed every forward (O(N·K) data movement)
  def gemm_forward(x, weight, ...):
      weight_t = weight.t().contiguous()  # transposed every forward
      gemm_kernel[grid](x, weight_t, ...)

  # After: cache by data_ptr(), reused while the weight is unchanged
  _bt_cache = {}  # global cache dict

  def gemm_forward(x, weight, ...):
      key = weight.data_ptr()  # use the tensor memory address as the cache key
      if key not in _bt_cache:
          _bt_cache[key] = weight.t().contiguous()  # compute and cache on first use
      weight_t = _bt_cache[key]  # reused directly afterwards
      gemm_kernel[grid](x, weight_t, ...)
  ```

  - **Case**: RoPE — sin/cos precomputation cache
  - **Case**: GEMM — `_bt_cache` eliminates repeated transposes
- 10.2 Data Aggregation and CANN Slices: Combine Matmul Operations for Multiple Small Pages
  - PagedAttention locates physical K pages through the page table. Inserting multiple small pages into the same 2D tile in logical order combines multiple small matrix multiplications into one `tl.dot`.
  - The CANN extension `insert_slice(ful, sub, offsets, sizes, strides)` returns the updated tensor, and `extract_slice(ful, offsets, sizes, strides)` returns a slice. Below, `(row, column)` specifies each slice's start, shape, and stride; the slice range must lie within the tensor.
  - The following computes attention scores `Q @ K.T`. `GROUP=1` processes one page at a time, and `GROUP=2` processes two pages at a time. The example uses FP16 inputs and FP32 output on Ascend910B4 and requires the page count to be divisible by `GROUP`. The page table deliberately shuffles the physical page order, so you can use PyTorch to verify the aggregated column order.

  ```python
  import torch
  import torch_npu
  import triton
  import triton.language as tl
  from triton.language.extra.cann import extension


  @triton.jit
  def page_scores(q_ptr, k_ptr, page_ids, out, TOTAL: tl.constexpr, M: tl.constexpr,
                  D: tl.constexpr, PAGE: tl.constexpr, GROUP: tl.constexpr):
      first_page = tl.program_id(0) * GROUP
      m = tl.arange(0, M)
      d = tl.arange(0, D)
      row = tl.arange(0, PAGE)
      q = tl.load(q_ptr + m[:, None] * D + d[None, :])
      keys = tl.full((GROUP * PAGE, D), 0, tl.float16)
      for i in tl.static_range(GROUP):
          physical_page = tl.load(page_ids + first_page + i)
          k_tile = tl.load(k_ptr + (physical_page * PAGE + row[:, None]) * D + d[None, :])
          keys = extension.insert_slice(keys, k_tile, (i * PAGE, 0), (PAGE, D), (1, 1))
      scores = tl.dot(q, tl.trans(keys))
      for i in tl.static_range(GROUP):
          scores_i = extension.extract_slice(scores, (0, i * PAGE), (M, PAGE), (1, 1))
          col = (first_page + i) * PAGE + row
          tl.store(out + m[:, None] * TOTAL + col[None, :], scores_i)


  m, d, page, n_pages = 16, 32, 16, 4
  q = torch.randint(-2, 3, (m, d)).half()
  k = torch.randint(-2, 3, (n_pages, page, d)).half()
  ids = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
  expected = q.float() @ k[ids.long()].reshape(n_pages * page, d).float().T
  q_npu, k_npu, ids_npu = q.npu(), k.npu(), ids.npu()
  for group in (1, 2):
      out = torch.empty((m, n_pages * page), device="npu", dtype=torch.float32)
      page_scores[(n_pages // group,)](q_npu, k_npu, ids_npu, out, n_pages * page, m, d, page, group)
      torch.testing.assert_close(out.cpu(), expected)
      print(f"GROUP={group}: OK")
  ```

  - **Case**: FA/SWA prefill — small-page aggregation improves Cube utilization
  - **Case**: RoPE / Conv1D / GroupGEMM / VisionRoPE — CANN extension slice
- 10.3 Memory Access Parallelism Optimization: Load Reordering
  - **Problem 1**: A dependency-free load is placed after a dependent load and executes serially—the compiler does not reorder loads; if the leading load is blocked waiting for the previous round's store, the subsequent dependency-free load cannot issue early either
  - **Solution 1**: Move dependency-free loads ahead of dependent loads so the dependency-free load executes in parallel with the previous round's store

  ```python
  # ── Load reordering (Quant/RoPE) ──
  # Before: dependent load first, dependency-free load after (serial)
  @triton.jit
  def kernel(x_ptr, scale_ptr, ...):
      for i in range(num_iters):
          # x load depends on the previous store (same address), so it is blocked
          x = tl.load(x_ptr + offsets)
          # scale load has no dependency, but must wait for x load to finish before issuing
          scale = tl.load(scale_ptr + offsets)
          # ... compute ...
          tl.store(x_ptr + offsets, result)  # next iteration x load depends on this store

  # After: issue the dependency-free load first, both loads run in parallel
  @triton.jit
  def kernel(x_ptr, scale_ptr, ...):
      for i in range(num_iters):
          # scale load has no dependency, issued first (parallel with the previous store)
          scale = tl.load(scale_ptr + offsets)
          # x load depends on the previous store, issued later
          x = tl.load(x_ptr + offsets)
          # ... compute ...
          tl.store(x_ptr + offsets, result)
  ```

  - **Case**: Quant/RoPE — load reordering hides memory latency
- 10.4 Block Pointer + Memory Allocation Optimization
  - **Problem 1**: Manual pointer arithmetic + mask is less efficient than Block Pointer—the manual approach requires the Vector unit to compute `offsets = row[:, None] * stride + col[None, :]` and `mask = (row < M) & (col < N)`, consuming Vector cycles; Block Pointer handles boundaries automatically through DMA descriptor hardware, with zero Vector overhead
  - **Solution 1**: Use `tl.make_block_ptr` instead of manual pointer arithmetic, exploiting hardware DMA descriptors to handle boundaries automatically
  - **Problem 2**: `torch.clone()` copies the entire tensor's data and, combined with an in-place kernel, introduces a RAW hazard—`clone` allocates new memory and copies data (O(N) data movement), and the in-place kernel reads and writes the same address, introducing a Read-After-Write hazard
  - **Solution 2**: Use `torch.empty_like()` (allocation only, no copy) instead of `clone` (allocation + copy), together with a non-in-place kernel (reading and writing different addresses)

  ```python
  # ── Block Pointer replaces manual pointer arithmetic ──
  # Before: manual pointer arithmetic + mask (Vector computes offsets and mask)
  @triton.jit
  def kernel(ptr, M, N, stride, ...,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
      pid_m = tl.program_id(0)
      pid_n = tl.program_id(1)
      row = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
      col = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
      # manually compute the offset (Vector compute)
      offsets = row[:, None] * stride + col[None, :]
      # manually compute the mask (Vector compute)
      mask = (row[:, None] < M) & (col[None, :] < N)
      x = tl.load(ptr + offsets, mask=mask)  # manual load

  # After: block_ptr handles boundaries automatically (done by the DMA descriptor hardware)
  @triton.jit
  def kernel(ptr, M, N, stride, ...,
             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
      pid_m = tl.program_id(0)
      pid_n = tl.program_id(1)
      # block_ptr: the DMA descriptor handles boundaries automatically, zero Vector overhead
      block_ptr = tl.make_block_ptr(
          base=ptr,
          shape=(M, N),
          strides=(stride, 1),
          offsets=(pid_m * BLOCK_M, pid_n * BLOCK_N),
          block_shape=(BLOCK_M, BLOCK_N),
          order=(1, 0),
      )
      x = tl.load(block_ptr)  # automatic load, out-of-bounds filled with 0

  # ── empty_like replaces clone (RoPE) ──
  # Before: allocate + copy (O(N) data movement + in-place RAW hazard)
  def rope_forward(q, ...):
      q_out = torch.clone(q)  # allocate new memory + copy all of q data
      rope_kernel[grid](q_out, ...)  # modifies q_out in place (reads and writes the same address)

  # After: allocate only (no copy, not in-place, no RAW)
  def rope_forward(q, ...):
      q_out = torch.empty_like(q)  # allocate memory only, no data copy
      rope_kernel[grid](q, q_out, ...)  # not in-place: read q, write q_out (different addresses)
  ```

  - **Case**: VisionRoPE — 3D block\_ptr for cos/sin/q/k
  - **Case**: RoPE — `empty_like` saves a peak memory footprint equal to one q tensor
- 10.5 Loop-Invariant Hoisting: Load Bias Ahead and Move Casts Earlier
  - **Problem 1**: bias is reloaded every round inside the K loop—bias is a loop invariant (it does not change with K), but `tl.load(bias_ptr + offsets)` is executed inside the loop each round, repeatedly issuing MTE2 transfers of the same data
  - **Solution 1**: Load bias once outside the loop + explicitly broadcast with `broadcast_to`, and reuse it directly inside the loop
  - **Problem 2**: `.to(dtype)` after `tl.trans` prevents the cast result from being reused in multiple places—`p.to(dtype)` after `tl.trans(p)` requires casting again every time the transposed p is needed
  - **Solution 2**: Move the cast before the transpose so the cast result can be reused by both dv and dk (`tl.trans` is only a layout transformation and does not change the data)

  ```python
  # ── Bias hoisting (Fused MatMul fwd) ──
  # Before: bias reloaded every iteration (loop invariant kept inside the loop)
  @triton.jit
  def matmul_kernel(a_ptr, b_ptr, bias_ptr, c_ptr, ...):
      for k in range(0, K, BLOCK_K):
          bias = tl.load(bias_ptr + offsets)  # reloaded every iteration (wasteful)
          a = tl.load(a_ptr + ...)
          b = tl.load(b_ptr + ...)
          acc += tl.dot(a, b) + bias[None, :]  # bias added every iteration

  # After: load once outside the loop + explicit broadcast
  @triton.jit
  def matmul_kernel(a_ptr, b_ptr, bias_ptr, c_ptr, ...):
      # load once outside the loop
      bias = tl.load(bias_ptr + offsets)
      bias = tl.broadcast_to(bias[None, :])  # explicitly broadcast to the matrix dimensions
      for k in range(0, K, BLOCK_K):
          a = tl.load(a_ptr + ...)
          b = tl.load(b_ptr + ...)
          acc += tl.dot(a, b)  # no bias added inside the loop
      acc += bias  # added once outside the loop

  # ── Cast Hoisting（FA v5 bwd_kv / FA v8 bwd_q）──
  # Before: cast after trans, repeated conversion
  # p is transposed for both dv and dk, and cast again at each use site
  dv = tl.dot(tl.trans(p).to(dtype), do)       # cast after trans (1st time)
  dk = tl.dot(tl.trans(p).to(dtype), do_other)  # cast after trans (2nd time, duplicated)

  # After: cast once before trans, reuse the result
  p = p.to(dtype)                       # cast before trans (only once)
  dv = tl.dot(tl.trans(p), do)          # reuse the cast p
  dk = tl.dot(tl.trans(p), do_other)    # reuse the cast p
  ```

  - **Case**: Fused MatMul fwd — bias loaded ahead of the loop
  - **Case**: FA v5 bwd\_kv / FA v8 bwd\_q — p's cast hoisted for reuse
- 10.6 Instruction Simplification: Mask Type Conversion + tl.full Initialization
  - **Problem 1**: Implicit type inference of boolean masks leads to undefined behavior—`mask = (q_offset <= k_offset)` produces a bool type, and when it participates in floating-point operations (e.g., `block_s = tl.where(mask, block_s, -inf)`), implicit conversion may trigger undefined behavior
  - **Solution 1**: Explicitly convert the boolean mask with `.to(tl.int32)` to ensure type safety
  - **Problem 2**: `tl.zeros([M]) - float("inf")` requires creating a zero tensor first and then subtracting (2 instructions: `tl.zeros` to create the zero tensor + subtraction); it is used to initialize the online softmax maximum array `m_i`
  - **Solution 2**: `tl.full([M], float("-inf"))` fills the target value directly (1 instruction), eliminating the subtraction

  ```python
  # ── Mask type conversion (FA v4 fwd) ──
  # Before: implicit bool (may trigger undefined behavior)
  @triton.jit
  def fa_kernel(...):
      q_offset = tl.arange(0, BLOCK_M) * stride
      k_offset = tl.arange(0, BLOCK_N) * stride
      # implicit bool type, may be undefined when used with where
      mask = (q_offset <= k_offset)
      block_s = tl.where(mask, block_s, -1e6)

  # After: explicit int32 (type-safe)
  @triton.jit
  def fa_kernel(...):
      q_offset = tl.arange(0, BLOCK_M) * stride
      k_offset = tl.arange(0, BLOCK_N) * stride
      # explicitly cast to int32 to ensure type safety
      mask = (q_offset <= k_offset).to(tl.int32)
      block_s = tl.where(mask, block_s, -1e6)

  # ── tl.full replaces zeros - inf (FlexAttention) ──
  # Before: 2 instructions (create zero tensor + subtraction)
  @triton.jit
  def fa_kernel(...):
      # first create a zero tensor, then subtract inf (2 Vector instructions)
      m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

  # After: 1 instruction (fill -inf directly)
  @triton.jit
  def fa_kernel(...):
      # fill the target value directly (1 Vector instruction)
      m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
  ```

  - **Case**: FA v4 fwd — explicit type conversion in mask\_fn
  - **Case**: FlexAttention — `m_i` initialization optimization

***

### Chapter 11: Compiler Graph Optimizations: Automatic Optimization via Fixed Pattern Matching

> **Core idea**: Triton Ascend graph-optimization passes perform fixed pattern matching on the IR graph and automatically rewrite matched subgraphs into better equivalent forms. Developers do not need to (and cannot) write these transformations by hand, but understanding the matched patterns and trigger conditions lets you predict compiler behavior, identify "why this was not optimized", and know when explicit intervention is needed.
>
> **Background**: Graph-optimization passes automatically rewrite fixed subgraph shapes in the IR graph, covering five pattern categories—**fusion** (elementwise chains, dot post-processing, vector function packaging), **loop structure** (multi-buffer marking), **layout** (NZ↔ND conversion), **memory access address and layout** (modulo linearization, read/write permutation, store coalescing, strided rewriting), and **program mapping and Grid transformation** (independent-axis tensorization, persistent task mining, row coalescing). Each pass recognizes only the subgraph structures it cares about and leaves everything else unchanged.

- 11.1 Matching Mechanism Overview: IR Graph → Pass Scans Fixed Subgraphs → Rewrite
  - **Matching targets**: Passes scan for specific subgraph structures, and there are three common trigger conditions—**structural patterns** (op types and connection relationships, e.g., `mulf + addf`, in-loop `load/store` pairs), **layout/attribute constraints** (e.g., `ascend.dot`'s `fractal_a/b/c`, block size 16×16), and **loop structure constraints** (candidates must be inside `scf.for`/`scf.while` and support per-iteration rotating slots)
  - **Rewrite result**: On a match, the subgraph is replaced with a better equivalent form (fusion, layout conversion, multi-buffer marking, etc.); otherwise it is kept as is
  - **Relationship to hand-written code**: Most transformations apply automatically; a few scenarios require hints or switches (see 11.8)
- 11.2 Automatic Fusion Patterns: Elementwise Chain Merging, Dot Post-Processing and fixpipe Inline Operations, VF Packaging
  - **Elementwise chain merging**: consecutive elementwise chains such as `x * sigmoid(x)` are merged into a single instruction (silu), `mul + add` folds into fma, and consecutive casts fold
  - **Dot post-processing inline**: Results such as `a*b + c`, or those with bias/precision conversion, no longer get a separate Vector operation—the compiler fuses bias accumulation, fp32→fp16, and transpose into the **fixpipe**'s inline operations when moving out of L0C (choosing NZ2ND / NZ2DN / NZ2NZ mode according to downstream consumption). This is the most common automatic fusion before Cube results are fed to Vector
  - **VF packaging**: Consecutive vector operation chains are outlined into independent vector functions (`--vf-fusion-mode`, default max-parallel), reducing inter-instruction synchronization; the cost is UB overflow when the chain is too long or swallowing the dot's independent scheduling (see [Chapter 6](#chapter-6))
- 11.3 Loop Structure Pattern: Multi-Buffer Marking
  - **Multi-buffer marking**: When an in-loop `load/store` pair matches the multi-buffer pattern, the pass marks the allocation point with `annotation.mark {hivm.multi_buffer = N}`; memory planning then allocates N address copies and selects a slot by iteration count modulo N (see [Chapter 7](#chapter-7)). N is fixed at 2 for local Buffers, while the GM Workspace N is specified by `--set-workspace-multibuffer`
  - **Hard constraint**: Every loop from the candidate Buffer's allocation point up to the outermost ancestor loop must be `scf.for`/`scf.while`; Buffers inside `scf.parallel`/`scf.forall` are not marked
- 11.4 Layout Patterns: NZ↔ND Conversion and Elimination
  - **Fractal layout inference**: The `fractal_a/b/c` attributes of `ascend.dot` trigger layout inference (e.g., DOTA\_ND\_TO\_zN), and the compiler automatically inserts `convert_layout` between GM's ND and Cube's NZ (`[N1, M1, 16, 16]` fractal blocks)
  - **fixpipe final conversion**: Cube results in L0C are NZ and must be moved to UB by fixpipe and converted back to ND before Vector can process them elementwise (see [Chapter 10](#chapter-10))
  - **Conversion elimination**: Consecutive `convert_layout` operations are merged/eliminated; data flows with consistent layouts can skip the entire conversion
- 11.5 Memory Access Address and Layout Optimization Patterns: Rewrite Discrete, Inefficient Memory Accesses into Whole-Block Contiguous Accesses
  - **Common goal**: Rewrite the **address expression itself** (modulo, stride, dimension order) without changing the data layout (complementing the convert\_layout patterns in 11.4), so the backend recognizes discrete access as one contiguous block of memory and completes it with one DMA transfer, while also eliminating scalar address computation. Each pattern below gives its trigger pattern, rewrite, benefit, and constraints
- 11.5.1 ConvertModuloToMask: Modulo Linearization
  - **Trigger pattern**: The kernel writes `offs % n` to wrap out-of-bounds indices back to the start of the array to avoid illegal access, but the store already has an `offs < n` mask that discards out-of-bounds data—the wrapped-around data read in is useless anyway
  - **DSL form (trigger example)**: load uses modulo to wrap the address, store carries an `offs < n` mask

  ```python
  @triton.jit
  def kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
      pid = tl.program_id(0)
      offs = pid * BLOCK + tl.arange(0, BLOCK)
      wrap = offs % n                  # wrap out-of-bounds indices back to the start
      mask = offs < n                  # guard mask for the store
      v = tl.load(x_ptr + wrap)        # load without mask (reads the wrapped data)
      tl.store(y_ptr + offs, v, mask=mask)
  ```

  - **Rewrite**: Remove the modulo so addresses become contiguous again, and add the same mask to the load (out-of-bounds positions read 0)

  ```ttir
  # Before: offs % n scrambles contiguous addresses into jumps, load has no mask
  %wrap = arith.remsi %offs, %n       # offs % n
  %addr = arith.addi %kb, %wrap
  %v    = tt.load %wa                 # load without mask
  tt.store %oa, %v, %gb               # store already carries the offs < n mask

  # After: addresses become linear again, load gets a mask + zero fill
  %cmp  = arith.cmpi slt, %offs, %n   # offs < n
  %addr = arith.addi %kb, %offs       # linearized addresses
  %v    = tt.load %wa, %cmp, %cst     # mask added, out-of-bounds reads 0
  tt.store %oa, %v, %cmp
  ```

  - **Benefit**: After address linearization, the backend can recognize the access as one contiguous block and complete it with one DMA transfer, instead of being forced into element-by-element discrete access by the modulo
  - **Constraints**: The divisor must be a runtime variable (compile-time constants are better handled by TritonToStructured, which preserves wrap-around semantics and rewrites them as strided access, fully equivalently); the index must be 1D i32 with no layout, and its length must equal the make\_range length; there must be an `offs < n` guard on the store as the basis, so modulo on a reduction axis cannot be handled (the reduction axis has no output coordinates and will not have such a mask); the modulo result may only flow to the load address, not to other, tt.trans, tt.reshape, or other computations; the expand\_dims axis must be unique; multiple loop-carried addresses across nested scf.for are not supported
- 11.5.2 LoadStoreTranspose: Read/Write Dimension Permutation
  - **Trigger pattern**: Analyze the load/store address expressions to determine each tensor dimension's actual memory stride. The pattern triggers when the innermost dimension (the one changing fastest in the code) strides through memory
  - **DSL form (trigger example)**: the tile's innermost dimension (cols) strides through memory—column-major access

  ```python
  @triton.jit
  def kernel(x_ptr, y_ptr, M: tl.constexpr, N: tl.constexpr):
      rows = tl.arange(0, M)           # 32 rows
      cols = tl.arange(0, N)           # 16 columns
      # address of element (r, c) = r + c * M: inner-dim stride M, each element jumps M elements
      offs = rows[:, None] + cols[None, :] * M
      v = tl.load(x_ptr + offs)        # [32, 16]
      tl.store(y_ptr + offs, v + 1.0)
  ```

  - **Rewrite**: Swap the dimension order of the entire "read→compute→write" closure so the innermost dimension becomes the one that is actually contiguous in memory; synchronously rewrite masks, asserts, loop-carried pointers, and reduction axis numbers after the loop

  ```ttir
  # Before: the 16 innermost columns are 32 elements apart, each read jumps 128 bytes
  %off = arith.addi %mb, %nb          # 32×16 offsets
  %sa  = tt.addptr %sp, %off
  %x   = tt.load %sa : tensor<32x16x!tt.ptr>
  %y   = arith.addf %x, %one
  tt.store %da, %y

  # After: swap the dimension order, the 32 innermost elements are adjacent, moved in one 128-byte burst
  %off = arith.addi %mb, %nb          # 16×32 offsets
  %sa  = tt.addptr %sp, %off
  %x   = tt.load %sa : tensor<16x32x!tt.ptr>
  %y   = arith.addf %x, %cst
  tt.store %da, %y
  ```

  - **Benefit**: Before the rewrite, each element read jumps 128 bytes and 16 elements require 16 discrete accesses; after the rewrite, the 32 innermost elements are adjacent and 128 bytes are moved contiguously in one transfer
  - **Constraints**: The pointer must have the form addptr(splat(scalar pointer), offset), with ≥2 dimensions, static shape, and no layout; block pointers are not supported; each dimension must be driven by exactly one make\_range, and the stride ordering between dimensions must be structurally provable (runtime strides require a mask to provide the value range); both load and store must exist with a load→store data path, and all memory access points must be permuted consistently; volatile, padding, and boundary\_check are not supported; the load's other must be a uniform constant; only elementwise operators, splat, broadcast, expand\_dims, addptr, trans, and constants are allowed in the closure; matmul and reshape are not supported; loop results may only be consumed by a single-input tt.reduce; scf.if/scf.while region boundaries are not crossed; user-written tensor asserts cause immediate abandonment
- 11.5.3 StoreCoalescing: Adjacent Store Coalescing
  - **Trigger pattern**: The function has several stores writing to adjacent sections of the same memory block (the end of one exactly meets the start of the next)
  - **DSL form (trigger example)**: multiple stores to adjacent sections of the same base address, strictly end-to-end

  ```python
  @triton.jit
  def kernel(x_ptr, y_ptr, BLOCK: tl.constexpr):
      offs0 = tl.arange(0, BLOCK)
      offs1 = tl.arange(0, BLOCK) + BLOCK
      v0 = tl.load(x_ptr + offs0)
      v1 = tl.load(x_ptr + offs1)
      tl.store(y_ptr + offs0, v0)      # [0, BLOCK)
      tl.store(y_ptr + offs1, v1)      # [BLOCK, 2*BLOCK), contiguous with the previous segment
  ```

  - **Rewrite**: First stitch the data into one large tensor in registers, then write it out in one pass

  ```ttir
  # Before: two adjacent stores write in two separate passes
  tt.store %base, %v0                 # [0, 64)
  tt.store %base + 64, %v1            # [64, 128)

  # After: stitch into a 128-element tensor in registers, write out in one pass
  %t = tensor.insert_slice %v0 into %empty[0] [64] [1]
  %t = tensor.insert_slice %v1 into %t[64] [64] [1]
  tt.store %base, %t                  # one contiguous 128-element write
  ```

  - **Benefit**: Two 256-byte writes become one 512-byte write; the number of transfers is halved and each transfer is longer, improving GM write bandwidth utilization
  - **Constraints**: Only the function's outermost stores are handled (stores inside loops or branches are not); stores must not carry masks or boundary\_check and must be statically provable to be contiguous in row-major order; the base addresses must be the same SSA value (pure syntactic comparison, no alias inference); element type, cache/evict modifiers, and other attributes must be exactly identical; at least two segments, which must not overlap and must be strictly end-to-end; the merged total byte count must not exceed the UB budget; the deferred stores and any interleaved memory accesses must be provably non-conflicting; i1 and types smaller than one byte are not supported; offsets must be within i32 range; disabled under simt\_only
- 11.5.4 MergeConcatLoadBuffer: Concat Buffer Merging
  - **Trigger pattern**: A masked load sometimes degrades into allocation, fill, and partial copy of a whole buffer. If subsequent `extract_slice` and `insert_slice` concatenate two buffers, the compiler can try to merge the buffers. Whether it matches depends on the degraded IR.
  - **DSL example**: Load the first 37 values of each of two 64-element 1D inputs and fill the remaining positions with `-1`. The current `tl.cat` requires `can_reorder=True`, which allows changing element order; therefore this compares all 128 values after sorting, including the duplicate fill values.

  ```python
  import torch
  import torch_npu
  import triton
  import triton.language as tl


  @triton.jit
  def cat_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
      i = tl.arange(0, BLOCK)
      left = tl.load(x_ptr + i, mask=i < n, other=-1.0)
      right = tl.load(x_ptr + BLOCK + i, mask=i < n, other=-1.0)
      values = tl.cat(left, right, can_reorder=True)
      tl.store(out_ptr + tl.arange(0, 2 * BLOCK), values)


  if __name__ == "__main__":
      block, n = 64, 37
      x = torch.arange(2 * block, dtype=torch.float32)
      out = torch.full((2 * block,), float("nan"), device="npu")
      cat_kernel[(1,)](x.npu(), out, n, BLOCK=block)
      ref = x.view(2, block).clone()
      ref[:, n:] = -1
      torch.testing.assert_close(out.cpu().sort().values, ref.flatten().sort().values)
      print("PASS")
  ```

  - **Rewrite**: Merge the two buffers into one; if the two copies can be proven to cover all subsequent read ranges, both fill operations are deleted

  ```ttir
  # Before: two 32×512 buffers each written half (each with one fill + copy + to_tensor)
  %a0 = memref.alloc() : memref<32x512xf32>
  linalg.fill ins(%cst) outs(%a0)
  memref.copy %ss0, %sd0              # writes [0, 256)
  %t0 = bufferization.to_tensor %a0
  %a1 = memref.alloc() : memref<32x512xf32>
  linalg.fill ins(%cst) outs(%a1)
  memref.copy %ss1, %sd1              # writes [256, 512)
  %t1 = bufferization.to_tensor %a1
  %ex  = tensor.extract_slice %t0[0, 0] [32, 256] [1, 1]
  %ins = tensor.insert_slice %ex into %t1[0, 0] [32, 256] [1, 1]

  # After: merge into one buffer, copies write different subviews, both fills removed
  %a = memref.alloc() : memref<32x512xf32>
  memref.copy %ss0, %sv0              # writes [0, 256)
  memref.copy %ss1, %sv1              # writes [256, 512)
  %t = bufferization.to_tensor %a
  ```

  - **Benefit**: In the IR above, merging uses one fewer tile buffer. The two fills can be omitted only when the copies cover all subsequently read positions; the observable tail fill values in the example must be preserved. Use the repository's [MLIR regression case](https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/unittest/Conversion/General/TritonToGraph/merge_concat_load_buffer.mlir) to check which copies and fills are kept.
  - **Constraints**: Enabled only on Ascend950 (910\_95). Code generation for 910\_9362 only guarantees visibility of the copy immediately adjacent to to\_tensor; after merging, the other half of the tile reads the fill values, so it is disabled on that chip; the offsets and sizes of extract and insert must match exactly; the fills must occur before the copies, otherwise the pass gives up; when keeping only one fill, both fills must be plain fill operations with the same fill value
- 11.5.5 StridedAxisCoalescing: Fold the Strided Axis Back
  - **Trigger pattern**: The kernel implementation spreads an originally contiguous H axis (e.g., the head count) over the grid and uses `pid % S` to pick the head it handles, so each program reads one element every S elements in memory
  - **DSL form (trigger example)**: the H axis is spread over the grid, `pid % S` selects the head, and a 1D block pointer with stride S is used for reading

  ```python
  @triton.jit
  def kernel(x_ptr, y_ptr, n, S: tl.constexpr, BLOCK: tl.constexpr):
      pid = tl.program_id(0)
      i_h = pid % S                        # get the head this program handles
      tp = tl.make_block_ptr(x_ptr, (n,), (S,), (i_h,), (BLOCK,), (0,))
      v = tl.load(tp)                      # take one element every S elements
      tl.store(tp, v + 1.0)
  ```

  - **Rewrite**: Fold the H axis back into the inner tensor dimensions to form a 2D tile read in one pass; the per-head scalar loads are correspondingly promoted to vector loads

  ```ttir
  # Before: 1-D with stride 4, each program handles one head (pid % 4)
  %i_h = arith.remsi %pid, %c4        # i_h = pid % 4
  %tp  = tt.make_tensor_ptr %base, [16], [4], [i_h]
  %v   = tt.load %tp : tensor<16xf32>

  # After: 2-D with inner stride 1, modulo gone, one DMA covers the whole contiguous block
  %tp  = tt.make_tensor_ptr %base, [16, 4], [4, 1], [0, 0]
  %v   = tt.load %tp : tensor<16x4xf32>
  ```

  - **Benefit**: Before the rewrite, 16 elements are scattered over a 16×4 range and require 16 discrete accesses; after the rewrite, one contiguous block is moved by one DMA transfer; the number of programs also drops to 1/4
  - **Constraints**: Runs only under Ascend950 (910\_95) + simd\_simt\_template and is not controlled by rule-mask; the seed load must be a 1D block pointer with a constant stride greater than 1, and all seed strides must be identical; the kernel must not read the num\_programs of the corresponding axis (the value changes after the grid is divided by S, and reading it causes incorrect results); the subgraph allows only elementwise operators, type conversions, splat, and scan/reduce along the T axis; transpose, matmul, and reshape are not supported, nor is reduction along the lane direction; output stores must also be block pointers with the same stride; i\_h must not participate in indirect addressing; the whole module is rewritten together, and any unmet condition causes the entire rewrite to be abandoned
- 11.5.6 ChunkCoalescing: Small Chunk Coalescing
  - **Trigger pattern**: For the standard tiling form `offs = pid * T + arange(T)`, if each tile is too small, resulting in insufficient contiguous bytes and low DMA efficiency, merge H adjacent tiles into one program so that each contiguous access reaches at least 512 bytes
  - **DSL form (trigger example)**: small-tile tiling `offs = pid * T + arange(T)` + tail mask

  ```python
  @triton.jit
  def kernel(x_ptr, y_ptr, n, T: tl.constexpr):
      pid = tl.program_id(0)
      offs = pid * T + tl.arange(0, T)     # only T elements per tile (too few contiguous bytes)
      mask = offs < n
      v = tl.load(x_ptr + offs, mask=mask, other=0.0)
      tl.store(y_ptr + offs, v, mask=mask)
  ```

  ```ttir
  # Before: 1-D, 16 elements = 64 bytes, masked (64 bytes is far below the DMA-efficient length)
  %4 = arith.addi %3, %2 : tensor<16xi32>            # offs = pid*16 + arange(16)
  %5 = arith.cmpi slt, %4, %cst_0 : tensor<16xi32>   # offs < 256
  %8 = tt.load %7, %5, %cst : tensor<16x!tt.ptr>
  tt.store %10, %8, %5 : tensor<16x!tt.ptr>

  # After: 2-D, 16×16 = 1024 bytes, mask removed
  %7  = tt.expand_dims %5 {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
  %8  = tt.broadcast %7 : tensor<16x1xi32> -> tensor<16x16xi32>
  %11 = arith.addi %8, %10 : tensor<16x16xi32>
  %16 = tt.load %15 : tensor<16x16x!tt.ptr>          # no mask
  tt.store %20, %16 : tensor<16x16x!tt.ptr>
  ```

  - **Benefit**: A single contiguous transfer grows from 64 bytes to 1024 bytes (64 bytes is far below the DMA-efficient transfer length, with most time spent on startup overhead), and the number of programs drops to 1/16
  - **Constraints**: Runs only under Ascend950 (910\_95) + simd\_simt\_template; the corresponding grid axis has only one program\_id and does not read num\_programs; min/max/modulo/division must not appear in the pid derivation chain; the derived comparison result, besides serving as that one mask, may only flow to device\_assert (overflow checks are enabled by default and instrument almost every pid-derived index, so it must be explicitly allowed); boundary\_check is not supported; H ranges over \[max(2, ⌈512B ÷ tile bytes⌉), min(16, 128KB ÷ per-tile usage)] and must divide the total tile count; if no legal H can be computed, the pass does not rewrite; if StridedAxisCoalescing has already set coalesce\_factor, it is skipped directly
- 11.5.7 StridedLoadStoreRewrite: Non-Power-of-Two Stride Rewriting
  - **Trigger pattern**: The hardware strided DMA engine supports only power-of-two strides; strides such as 3, 5, and 7 degrade into extremely slow element-by-element scalar access
  - **DSL form (trigger example)**: address stride is a non-power-of-two constant (3, 5, 7, ...)

  ```python
  @triton.jit
  def kernel(x_ptr, y_ptr, BLOCK: tl.constexpr):
      offs = tl.arange(0, BLOCK) * 3       # stride 3: not supported by hardware strided DMA
      v = tl.load(x_ptr + offs)
      tl.store(y_ptr + offs, v)
  ```

  - **Rewrite**: Rewrite loads/stores whose stride is a non-power-of-two constant into the dedicated ascend.stride\_load/stride\_store or indirect access operators

  ```ttir
  # Before: stride-3 address chain, scalar loop fetches one by one
  %1 = arith.muli %arange, %c3        # stride 3
  %3 = tt.addptr %splat, %1
  %4 = tt.load %3 : tensor<256x!tt.ptr>

  # After: dedicated strided-access op, handled by the SIMT parallel access unit
  %1 = ascend.stride_load %arg0, %c0_i64, %cst, [%c3_i64], [%c256_i64]
  ```

  - **Benefit**: Originally 256 elements were fetched one by one by a scalar loop; after the rewrite they are handled by the SIMT parallel access unit, and the entire pointer arithmetic chain disappears
  - **Constraints**: Runs only under Ascend950 (910\_95) + simd\_simt\_template; the following cases are intentionally not rewritten: stride 1 (already contiguous), stride 2 (takes the deinterleave path), power-of-two strides ≥4 (strided DMA is faster), runtime-variable strides (they may be 1 or a power of two at runtime, and keeping the SIMD path is safer), and layouts that have undergone dimension permutation (handled by ImplicitPermute); stride\_load supports only 1\~3-dimensional static shapes, with a fast path up to 5 dimensions; non-floating-point types requiring NaN padding cause abandonment; the addptr path invokes pointer analysis and may leave useless auxiliary IR that needs later CSE/canonicalize cleanup (already arranged in the T2L pipeline)
- 11.6 Program Mapping and Grid Transformation Patterns (AutoBlockifyV2): Merge Programs, Increase Per-Program Throughput
  - **Common goal**: Merge multiple independent programs into one, replacing repeated scalar address computation with vectorized/tensorized computation inside a single program—fewer programs, more data processed per Vector operation, and higher UB utilization. In essence, it trades program count for per-program throughput. Sections 11.6.1–11.6.3 are not controlled by rule-mask; 11.6.4 is disabled by default (opt-in)
- 11.6.1 IndependentAxisTensorize: Independent-Axis Tensorization (IAT)
  - **Trigger pattern**: When the grid is 2D (token axis, head axis) and computation across heads is completely independent, merge 16 programs on the head axis into one so a single program processes 16 heads at a time
  - **DSL form (trigger example)**: 2D grid (token axis, head axis) with completely independent computation across heads

  ```python
  @triton.jit
  def kernel(x_ptr, y_ptr, BLOCK: tl.constexpr):
      pid_t = tl.program_id(0)             # token axis
      pid_h = tl.program_id(1)             # head axis
      offs = tl.arange(0, BLOCK)
      # MergeSplit form: 4×BLOCK tile reduced along the T axis → BLOCK (each program handles one head)
      v = tl.load(x_ptr + pid_h * 4 * BLOCK + tl.arange(0, 4)[:, None] * BLOCK + offs[None, :])
      s = tl.sum(v, axis=0)                # reduction
      tl.store(y_ptr + pid_h * BLOCK + offs, s)
  ```

  - **Rewrite**: The original program\_id(1) becomes a length-16 vector, the relevant tensors each gain a dimension, and a tail mask is added. Two reduction forms are supported: MergeSplit and NormRope

  ```ttir
  # Before: 2-D grid, each program handles one head (scalar head index)
  %head = tt.get_program_id y
  %th   = arith.addi %th0, %head
  %v    = tt.load %xa : tensor<4x128x!tt.ptr>
  %sum  = tt.reduce(%v) {axis = 0 : i32} : (tensor<4x128xf32>) -> tensor<128xf32>
  tt.store %ya, %sum

  # After: head axis tensorized, one program handles 16 heads
  %lanes = arith.addi %pid_y*16, %arange(16)          # 16 head lanes
  %mask  = arith.cmpi ult, %lanes, %extent            # tail mask
  %v     = tt.load %xa : tensor<4x16x128x!tt.ptr>
  %sum   = tt.reduce(%v) {axis = 0 : i32} : (tensor<4x16x128xf32>) -> tensor<16x128xf32>
  tt.store %ya, %sum, %mask
  ```

  - **Benefit**: The number of programs drops to 1/16; scalar address computation that each program had to recompute is now amortized once across 16 heads; the data processed per Vector instruction increases 16×, significantly improving UB utilization
  - **Constraints**: Must be in non-simt\_only mode; the function may have only one basic block and must not contain scf/cf control flow, function calls, atomic operations, or barriers; the program\_id of axis0 and axis1 may each appear only once; the axis1-dependent closure must not contain make\_tensor\_ptr and must not read num\_programs; the store and load pointers must come from different input arguments; the UB peak ×16 must not exceed the budget; dynamic shapes are rejected outright; the merge factor is fixed at 16 with no auto-tuning; if the module already has other grid contracts, they are not stacked; the NormRope form requires PTSM to be enabled at the same time
- 11.6.2 PersistentTaskStripMining: Persistent Task Strip Mining (PTSM)
  - **Trigger pattern**: Kernels that perform row reduction per token—LayerNorm-like kernels compute both sum(x) and sum(x²), while RMSNorm-like kernels compute only sum(x²)
  - **DSL form (trigger example)**: a norm-like kernel doing per-token row reduction (one token per program)

  ```python
  @triton.jit
  def kernel(x_ptr, y_ptr, D: tl.constexpr):
      pid = tl.program_id(0)             # one token per program
      offs = pid * D + tl.arange(0, D)
      v = tl.load(x_ptr + offs)          # D elements in one row
      s2 = tl.sum(v * v)                 # RMSNorm-like: sum(x²)
      # LayerNorm-like additionally computes: s1 = tl.sum(v) (both sum(x) and sum(x²))
      tl.store(y_ptr + pid, s2)
  ```

  - **Rewrite**: Instead of launching as many programs as there are tokens, launch a fixed number of programs, each repeatedly claiming tasks through a strided loop and processing BLOCK\_T tokens at a time (64 for LayerNorm-like kernels; 4 for RMSNorm-like kernels when combined with IAT), with a tail mask based on the original token count

  ```ttir
  # Before: one program per token, scalar row reduction
  %row = arith.muli %pid, %cD
  %v   = tt.load %xa : tensor<128x!tt.ptr>
  %s1  = tt.reduce(%v) {axis = 0 : i32}       # sum(x)
  %sq  = arith.mulf %v, %v
  %s2  = tt.reduce(%sq) {axis = 0 : i32}      # sum(x²)
  tt.store %ya, %o

  # After: fixed number of programs + strided loop, vectorized row reduction
  %groups = arith.divui %total, %c64          # ceil(T / 64) groups
  scf.for %iv = %pid to %groups step %num_programs {
    %v   = tt.load %xa : tensor<64x128x!tt.ptr>    # 32KB contiguous data in one shot
    %s1  = tt.reduce(%v) {axis = 1 : i32}     # → 64
    %sq  = arith.mulf %v, %v
    %s2  = tt.reduce(%sq) {axis = 1 : i32}
    tt.store %ya, %o, %mask                   # tail mask
  }
  ```

  - **Benefit**: The number of programs drops from T to a fixed value; a single load changes from 512 bytes to 32KB of contiguous data; scalar reduction becomes vectorized row reduction
  - **Constraints**: There may be only one public entry function, the return value must be empty, and function calls are not allowed; the function must not contain scf control flow, atomic operations, barriers, random numbers, or print; it must match one of the two reduction forms above (the check is strict: it verifies whether the square term multiplies the same value by itself, whether the two reduction results converge downstream, etc.); the token-axis program\_id is unique and num\_programs is not read; store/load come from different input arguments; the post-rewrite UB peak must pass resource evaluation; the only allowed existing grid contract is 1 non-token-axis, non-persistent transformation (i.e., IAT); BLOCK\_T is fixed and not tuned; disabled under simt\_only
- 11.6.3 RowCoalescing: Row Coalescing
  - **VV form (per-row Vector kernel)**: Matches kernels written as "take pid → return immediately if out of bounds → otherwise process one row" and changes them to process R rows per program. R is selected automatically from the maximum tensor element count in the work area: ≤16 selects 8, 17\~1023 selects 4, 1024 selects 2, and above 1024 no rewrite is done
  - **DSL form (trigger example)**: take pid → return immediately if out of bounds → otherwise process one row

  ```python
  @triton.jit
  def kernel(x_ptr, y_ptr, n_rows, BLOCK: tl.constexpr):
      pid = tl.program_id(0)
      if pid >= n_rows:                  # out of bounds, return immediately
          return
      offs = pid * BLOCK + tl.arange(0, BLOCK)
      v = tl.load(x_ptr + offs)
      o = tl.maximum(v, 0.0)
      tl.store(y_ptr + offs, o)
  ```

  ```ttir
  # Before: take pid → return immediately if out of bounds → otherwise process one row
  %done = arith.cmpi sge, %pid, %n_rows
  cf.cond_br %done, ^exit, ^work
  ^work:
    %v = tt.load %xa : tensor<16x!tt.ptr>
    %o = arith.maxnumf %v, %z
    tt.store %ya, %o

  # After: one program handles 8 rows, the branch disappears
  %rows = arith.addi %pid*8, %arange(8)      # 8 row indices
  %mask = arith.cmpi slt, %rows, %n_rows     # tail mask
  %v    = tt.load %xa : tensor<8x16x!tt.ptr>
  %o    = arith.maxnumf %v, %cst
  tt.store %ya, %o, %mask
  ```

  - **VV benefit**: The number of programs drops to 1/8; the cf.cond\_br branch overhead disappears; 8×16 elements are processed at a time, using SIMT threads more fully
  - **VV constraints**: Takes effect only under compile\_mode=simt\_only; the module may have only one public entry and no function calls; there is only one program\_id, and the num\_programs of that axis is not read; pid-derived values must not be used outside the work area; the work area allows only arith/math operations, load/store, pointer and shape operators, scan/reduce, and scf.for, and does not support matmul; work-area computation results must not escape; mutually exclusive with IAT, PTSM, or existing coalesce attributes; runs once separately after all stages and does not consume the 64-rewrite quota
  - **CV form (decode attention row coalescing)**: Targets the decode attention pattern where "each program processes one query row and performs a matmul in the K-dimension loop": merge R programs into one, add a leading row dimension to row-varying values, and reshape to \[R×M, K] during the matmul to enlarge the M dimension; row-independent data such as K/V stays 2D and is shared by the R rows. R is selected from 32/16/8/4/2, requiring M×R ≤ 128 and maximum tensor bytes × R ≤ 128KB
  - **DSL form (trigger example)**: each program processes one query row and performs a matmul in the K-dimension loop

  ```python
  @triton.jit
  def decode_attn(q_ptr, k_ptr, o_ptr, K, M: tl.constexpr, N: tl.constexpr):
      pid = tl.program_id(0)             # one query row per program
      offs_m = tl.arange(0, M)
      offs_n = tl.arange(0, N)
      a = tl.load(q_ptr + pid * M + offs_m)[:, None]     # [M, 1], varies per row
      acc = tl.zeros((M, N), dtype=tl.float32)
      for i in range(0, K, N):           # K-dimension loop doing the matmul
          b = tl.load(k_ptr + i + offs_n)[None, :]       # [1, N], K/V independent of the row
          acc += tl.dot(a, b)            # [M,1] × [1,N] → [M,N]
      tl.store(o_ptr + pid * M + offs_m, tl.sum(acc, axis=1))
  ```

  ```ttir
  # Before: one query row per program, matmul loop over K (M=16 too small, wastes Cube)
  %a = tt.load %pa : tensor<16x16x!tt.ptr>
  %loop = scf.for %iv = %c0 to %upper step %c1 iter_args(%acc0 = %zero0) {
    %b   = tt.load %pb : tensor<16x16x!tt.ptr>
    %dot = tt.dot %a, %b, %acc0 : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
  }
  tt.store %pc, %loop

  # After: R rows fused into one program, M padded to 128 to fill the Cube; K/V shared as 2-D
  %a   = tt.load %pa : tensor<8x16x16x!tt.ptr>      # A gains a leading row dimension
  %rhs = tt.load %pb : tensor<16x16x!tt.ptr>        # B stays 2-D, shared by 8 rows
  %dot = tt.dot %a2d, %rhs, %acc : tensor<128x16xf16> * tensor<16x16xf16> -> tensor<128x16xf32>
  tt.store %pc, %dot, %mask
  ```

  - **CV benefit**: The matmul M dimension grows from 16 to 128, filling the Cube unit (too small an M dimension severely wastes compute); K/V reads from GM drop from 8 to 1
  - **CV constraints**: Supports only Ascend950; there may be only one basic block and one public entry; there must be exactly 1 axis0 program\_id, 1 top-level scf.for with a lower bound of 0, 1 top-level store, and at least 1 matmul; the matmul must be 2D f16/bf16, with A varying per row and B not varying per row; tt.reduce, row-dependent loads inside the loop, volatile loads, and scalar loads used for variable-length/indirect indexing are not supported; when the loop upper bound depends on pid, it must be provably monotonically increasing; the pass refuses when the loop body contains operators that cannot be speculated (e.g., integer division that may divide by zero); R selection is a conservative heuristic, not a measured optimum
- 11.6.4 QueryRowBatching: Row Coalescing for Block-Sparse Attention
  - **Trigger pattern**: In block-sparse attention such as NSA, each program is responsible for one query position and accesses K/V according to that row's block table. Each round first reads a scalar block ID and loads K/V, performs the QK dot, and updates online softmax only when the block-level condition holds. K/V addresses depend on block-table data, making it hard for the compiler to prove that rows can share these accesses. `SelectedBlockScan` first changes the loop to scan in token order, and `QueryRowBatching` then tries to merge R query positions into one program. The scan rewrite is committed only when row coalescing also succeeds.
  - **DSL example**: Each program processes 16 query heads at one position and shares one set of K/V. `-1` in the block table is an empty slot; every row selects block 0 to guarantee at least one valid token within the causal mask. The input Q is pre-scaled by `1/sqrt(d)`, so both the kernel and the PyTorch reference compute scores directly from the dot product of Q and K. The reference computes softmax over the selected tokens and then checks the forward result.

  ```python
  import torch
  import torch_npu
  import triton
  import triton.language as tl


  @triton.jit
  def sparse_attention(q, k, v, table, out, n, S: tl.constexpr, B: tl.constexpr,
                       H: tl.constexpr, D: tl.constexpr):
      row = tl.program_id(0)
      hd = tl.arange(0, H)[:, None] * D + tl.arange(0, D)[None, :]
      query = tl.load(q + row * H * D + hd)
      maximum = tl.full((H,), -float("inf"), tl.float32)
      denom = tl.full((H,), 0, tl.float32)
      acc = tl.full((H, D), 0, tl.float32)
      for slot in range(S):
          start = tl.load(table + row * S + slot).to(tl.int32) * B
          if (start <= row) & (start >= 0):
              kp = tl.make_block_ptr(k, (D, n), (1, D), (0, start), (D, B), (0, 1))
              vp = tl.make_block_ptr(v, (n, D), (D, 1), (start, 0), (B, D), (1, 0))
              keys = tl.load(kp, boundary_check=(0, 1), padding_option="zero")
              vals = tl.load(vp, boundary_check=(0, 1), padding_option="zero")
              scores = tl.where((start + tl.arange(0, B) <= row)[None, :],
                                tl.dot(query, keys), -float("inf"))
              new_max = tl.maximum(maximum, tl.max(scores, 1))
              rescale = tl.exp(maximum - new_max)
              p = tl.exp(scores - new_max[:, None])
              denom = denom * rescale + tl.sum(p, 1)
              acc = acc * rescale[:, None] + tl.dot(p.to(query.dtype), vals)
              maximum = new_max
      tl.store(out + row * H * D + hd, acc / denom[:, None])


  if __name__ == "__main__":
      torch.manual_seed(0)
      n, h, d, b = 33, 16, 16, 16
      q = torch.randn(n, h, d, dtype=torch.float16) * (d ** -0.5)
      k = torch.randn(n, d, dtype=torch.float16)
      v = torch.randn_like(k)
      table = torch.tensor([[0, 2, -1], [1, 0, -1]]).repeat((n + 1) // 2, 1)[:n]
      out = torch.full_like(q, float("nan"), device="npu")
      sparse_attention[(n,)](q.npu(), k.npu(), v.npu(), table.npu(), out, n,
                             S=table.shape[1], B=b, H=h, D=d)
      tokens = torch.arange(n)
      rows = []
      for row in range(n):
          keep = torch.isin(tokens // b, table[row]) & (tokens <= row)
          scores = q[row].float() @ k[keep].float().T
          rows.append(torch.softmax(scores, dim=1) @ v[keep].float())
      torch.testing.assert_close(out.cpu().float(), torch.stack(rows), atol=2e-3, rtol=2e-3)
      print("PASS")
  ```

  - **Rewrite (scan)**: The whole table is read in one vector load outside the loop; inside the loop, a wide tile of `BN = max(64, BS)` is loaded unconditionally, "whether the block is selected" becomes a per-token weight, the `scf.if` folds into a zero weight, and K/V addresses then depend only on the loop variable

  ```ttir
  # Before: scalar block id read inside the loop + block-level scf.if
  %r:3 = scf.for %i = 0 to %NS step 1 iter_args(%o = 0, %m = -inf, %l = 0) {
    %id = tt.load (tt.addptr %rowBase, %i) : !tt.ptr<i64>     # one scalar block id per iteration
    %g  = andi(cmpi sle %bs, %row, cmpi sge %bs, 0)           # block-level predicate
    %t:3 = scf.if %g -> (o, m, l) { ... QK dot + online softmax ... }
           else { scf.yield %o, %m, %l }                      # not selected ≡ zero weight
    scf.yield %t#0, %t#1, %t#2
  }

  # After: the whole table is read early; the loop unconditionally loads a wide tile, and the block predicate becomes per-token weights
  %ids   = tt.load (tt.addptr (tt.splat %rowBase), %lane) : tensor<16xi64>  # read the whole table outside the loop
  %start = arith.muli (arith.trunci %ids), %c64                             # block start of each slot
  %scan:3 = scf.for %iv = 0 to %ub step 1 iter_args(%o = 0, %m = -inf, %l = 0) {
    %ts  = arith.muli %iv, %c64                                            # token start of the tile
    %k   = tt.load (tt.make_tensor_ptr %kBase ... [0, %ts])                 # no condition needed
    %cnt = "tt.reduce"(addi, axis = 1) (andi (cmpi eq %start, %ts), %slot)  # times this tile is selected
    %w   = arith.sitofp %cnt                                               # 0 = not selected
    %valid = andi (cmpf ogt %w, %zero), cmpi sle (%ts + range(64)), %row    # weight & causality
    ...                                                                    # scoring / masked softmax / PV
  }
  ```

  - **Rewrite (row promotion)**: One program processes R query positions, each with M query heads, and the loop-carried matrix expands from `[M, N]` to `[R*M, N]`. At launch, `ceil_div(grid, R)` programs are used along that axis, and the kernel obtains the original grid size through hidden arguments.

  ```ttir
  module attributes { hacc.program_grid_transforms = {
    extent_source = "runtime_original_grid",
    hidden_argument_order = ["originalGridX", "originalGridY"],
    transforms = [{axis = 0, factor = 8, kind = "ceil_div"}], version = 2}}
  tt.func public @parallel_nsa_fwd_kernel(..., %TQ: i32, %TK: i32,
          %__hacc_original_grid_x: i32, %__hacc_original_grid_y: i32)
  ```

  - **Benefit and verification**: On successful merging, the number of programs launched along that axis changes from `grid` to `ceil_div(grid, R)`, the same K/V tile can be used by multiple rows, and the dot's M dimension grows accordingly. The scan may read tiles not selected by the block table, so actual timing depends on sparsity, cross-row reuse, and hardware. The numerical check above verifies the forward formula; to verify the combined rewrite, inspect the `RUN` line of the [MLIR regression case](https://github.com/triton-lang/triton-ascend/blob/main/third_party/ascend/unittest/Conversion/General/TritonToGraph/nsa_selected_block_scan.mlir). After enabling both rules on an Ascend950 target (`rule-mask=196608`), the positive case's IR carries `hacc.program_grid_transforms` and the M dimension of both dots grows; enabling only one keeps the original IR. Both rules are disabled by default.
  - **Constraints**: A single `scf.for` and a single axis-0 `program_id`; K/V loads must directly feed `tt.make_tensor_ptr` (fwd) or `tt.addptr` + an explicit mask (bwd, additive form only); only two kinds of carried state are recognized—online softmax (`o/m/l`, with `-inf` as the neutral element) and pure addition (1 accumulator, 0 neutral element, `BN = BS`); `BS` must be a power of two, the table length `S <= 4096`, and the table width is `TW = next_pow2(S)` with padded slots clamped to `S-1`; row-dependent `scf.if`, masked stores inside the loop, one extra tensor load inside the loop, and loop upper bounds where `grid` cannot be proven monotonic are all rejected; varlen can match but the combined gate does not commit (it cannot prove that R rows within one tile belong to the same sequence); R is chosen based on L0A/L0C/single-value/grid-size constraints and the UB peak budget, `R < 2` means no promotion, and if the budget fails it only emits `warning: selected-block-scan: ... declining` and abandons the rewrite
- 11.7 Confirming Whether a Graph Optimization Pass Matched
  - **IR inspection**: Search the generated IR for characteristic markers—`hivm.multi_buffer` + `arith.select` slot structure (multi-buffering), `convert_layout` (layout conversion), `annotation.mark {break_vf}` (VF breakpoint), and fixpipe (NZ2ND). Their absence indicates the corresponding pattern did not match
  - **Common graph-optimization switches**:

    | Switch | Effect | Default |
    | ----------------------------- | -------------------------------------------- | ------------ |
    | `--enable-auto-multi-buffer` | Master switch for automatic multi-buffering | true |
    | `--vf-fusion-mode` | VF fusion mode (max-parallel / ub-aware-op); `all-op` is currently skipped directly by the pass, equivalent to disabling VF fusion | max-parallel |
    | `--set-workspace-multibuffer` | Number of GM Workspace multi-buffers (950 defaults to 2, A3/A2 default to 4) | Hardware-dependent |

- 11.8 Intervention Methods
  - **hint breakpoint**: `compile_hint("break_vf")` places an uncrossable breakpoint on the VF fusion chain, splitting an overly long fusion region (see [Chapter 6](#chapter-6))
  - **Disabling switches**: `--enable-auto-multi-buffer=false` and the `--limit-auto-multi-buffer-*` series, used for performance comparison or problem localization
  - **Overflow fallback**: When multi-buffering overflows, the compiler first concedes on the overflow level and then disables the master switch. The fallback succeeds but the corresponding benefit is lost; in this case, reducing the tiling block size is more appropriate
  - **Tuning advice**: First keep the defaults and verify the match, then disable items one by one for comparison, avoiding a one-step change that leads to misjudgment

***
