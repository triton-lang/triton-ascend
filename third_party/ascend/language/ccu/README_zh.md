# `triton.language.extra.ccu`：昇腾 A5 零 AIV 占用原生 IO-Die `CCU` 算子指南

> **[English Guide (`README.md`)](./README.md)**

`triton.language.extra.ccu`（也可通过 `from triton.language.extra.cann import ccu` 或 `torch.ops.triton_ccu.*` 调用）将昇腾 A5（`Ascend 950DT` / `Ascend 950PR`）独立于计算核之外的 **IO-Die 通信计算单元（`CCU`）** 与 Unified Bus（`UBC_CTP`）直连通道封装为 `triton-ascend` 原生算子，开箱即用：

- **零计算核与 UB 抢占（`0 AIV`、`0 B` UB）：** IO-Die `CCU` 并发打满多端口 Unified Bus（4 卡 `950DT` 实测双向带宽高达 **`289.05–296.65 GB/s / 卡`**）的同时，计算 Die 上的全芯片 Triton / CANN Cube GEMM 可保留 **`97.0%–99.0%` 满算力（`414 / 420 TFLOPS`）**。
- **零 `aclshmem` 对称内存池依赖：** 基于 CANN `libhcomm.so`（`HcommCcuGetMemToken`）直接操作普通 `torch.npu` 张量，首次调用时通过 `flock` 并发安全自动 JIT 编译零头文件依赖 C++17 扩展。
- **IO-Die 硬件原生 `FP16` / `BF16` / `FP32` 远端原子 `WriteReduce`：** 发送端与接收端均无需 AIV 归约核，直接在远端完成硬件原子 `SUM` 累加。
- **原生支持 `torch.compile` 与 `@triton.jit` 核内唤醒：** 注册 `torch.ops.triton_ccu.*`（含 `FakeTensor` 形状推导），并提供 `32 B` / `64 B` `PIPE_MTE3` 一致性 L2 原语，支持 `@triton.jit` 计算核零 D2H 唤醒 IO-Die `CCU`。

---

## 1. 开箱即用原生算子（直接输入/返回标准 `torch.npu` Tensor）

```python
import torch
import triton.language.extra.ccu as ccu  # 或: from triton.language.extra.cann import ccu

if ccu.is_ccu_available():
    # 1. 零 AIV 集合通信原生算子（同时注册为 torch.ops.triton_ccu.*）
    y_ag = ccu.all_gather(x_local)                          # [W * M, K]
    y_rs = ccu.reduce_scatter(x_full)                       # [M, N]（FP16 / BF16 / FP32 硬件原子 WriteReduce）
    y_ar = ccu.all_reduce(x_local)                          # [M, K]（支持任意非整除元素长度）
    y_a2a = ccu.all_to_all(tokens_in)                       # 支持等长与变长切分
    y_a2av = ccu.all_to_all_v_gm(tokens_in, out_rows, desc) # 零 D2H：直接从 NPU GM 读取 [3, W] 字节描述符
    y_comb = ccu.all_to_all_reduce(peer_contribs)           # [W, M, H] -> [M, H] MoE Combine 硬件原子归约

    # 2. 通算重叠原生算子（CcuContext 自动缓存持久化 Workspace，热循环 0 分配 / 0 Host 通信）
    out_tp_ag = ccu.allgather_matmul(x_local, weight)       # 4 卡 950DT 相对 HCCL+Matmul 加速 1.22x-1.26x
    out_tp_rs = ccu.matmul_reduce_scatter(x_full, weight)   # N 维分块全端口流水重叠，最高加速 1.33x
```

若需复用预分配输出 Buffer 或手动控制双流异步重叠（`async_op=True`，返回基于事件池复用的 `CcuWork` 句柄），可直接调用底层接口：

```python
work = ccu.ccu_all_to_all_single(recv_buf, send_buf, async_op=True)
shared_expert_out = torch.matmul(hidden_states, w_shared)   # 全部 32 AIC / 64 AIV 零争抢
work.wait()                                                 # STARS 硬件事件汇合（Host CPU 零阻塞）
```

---

## 2. `@triton.jit` ↔ IO-Die `CCU` 一致性 L2 零 D2H 流水信箱

在 `@triton.jit` 算子内部可通过按指针表达的高层接口 `put(ctrl, dst_ptr, dst_base, src_ptr, src_base, num_elems, pe, RANK, WORLD_SIZE, SLOT=0)`（或底层字节偏移原语 `putmem_nbi`）配合 `commit(ctrl, epoch)`（自动从 `ctrl[4]` 读取当前信箱的 `(num_local_slots, ready_base_word)`，避免 `>= 17` 切片时的偏移冲突）动态发布请求并实时唤醒 `ctx.ccu_stream` 上预启动的 `CCU` 旁路任务。

### 核心契约与复用规范
1. **源与接收区绑定：** 接收区（`dst_tensor`）由各卡共同登记（信箱初始化时或集合算子显式调用 `ctx.register_buffer(name, dst)`，每次显式 `register_buffer` 均强制执行一次全卡同步句柄交换并按 `CcuContext`、缓存代次 `_cache_generation` 及跨卡协同登记等价类 ID 独立隔离缓存，未显式登记张量、单卡工作区或仅子切片登记的父张量每轮全卡同步交换句柄）；发送源（`src_tensor`）既支持单一张量，也支持传入长度为 `num_local_slots` 的独立张量序列 `[x, y, ...]` 按槽绑定。
2. **三级信号、描述符代次归属、跨卡错误传播与 `CcuWork` 独立状态：** 请求发布为切片描述符绑定生产者 `epoch`（通过 `commit`、`ccu_wakeup_stage` 或 `put(..., epoch=...)`）并经 `PIPE_MTE3` 置 `ctrl[0] = 1`（即使 `PUBLISH_READY=False` 也在本地记录私有代次）；跨卡写入完成走 64B `ready_tensor` 缓存行（或 `publish_ready=False` 下的 `CCU_NOTIFY_DONE` 通道屏障）。若任一卡轮询达 `spin_timeout_iters` 超时或检测到非法描述符，CCU 跳过该卡载荷 `WriteMem`、清零状态字与描述符长度/代次，并按各 Stage 无截断上限地独立追踪过期代次（显式 `prelaunch(..., expected_epoch=...)` 仅作用于目标 Stage 且保留历史过期状态，超时后迟到槽位描述符不会在后续合法提交中被重放），按子阶段向所有对端同步广播错误码并通过 CCU 独占错误信号缓冲区向远端 `ready_tensor` 发送无上界截断的精确 64 位 `-expected_epoch` 负值错误哨兵，同时状态槽（含 `>256` 溢出动态分配）全程避免调用流清零竞争并由 `CcuWork` 与 `check_stage_status(stage)` 引用计数共同持有。
3. **规模上限、子组与工作区并发：** 普通模式与分段模式（`num_chunks=2..8`，动态按 `compute_ready_base_word` 对齐就绪偏移并同时校验首段与尾段 `<= 256 MiB`）均通过多事件分波机制支持任意 `world_size >= 2`；多子阶段 `prelaunch(stage)` 严格校验 `(stage % num_stages) + stages_per_launch <= num_stages`。子通信组建议在初始化阶段通过 `CcuContext.create_subgroup(ranks)` 统一创建（子组通信域复用经组内全卡协商一致，避免单卡降级分叉）；内置持久化工作区按最后消费流事件自动做跨流读写保护。

> **注意事项：** 调用 `mailbox.prelaunch(stage)` 前请先执行一次 `@triton.jit` 预热编译，避免 `CCU` 硬件自旋等待期间因首次 Triton JIT 编译耗时数秒而触发设备看门狗超时（`507015`）。

---

## 3. 单元测试与多卡上板验证

```bash
# 单进程单元测试（DSL 微码构建、信箱布局、FakeTensor 形状推导、C++ 扩展自动编译）
pytest -sv third_party/ascend/unittest/pytest_ut/test_ccu_ops.py

# 昇腾 A5（950DT / 950PR）2 卡与 4 卡全功能上板精度验证
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  third_party/ascend/unittest/pytest_ut/test_ccu_ops.py

ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 \
  third_party/ascend/unittest/pytest_ut/test_ccu_ops.py
```
