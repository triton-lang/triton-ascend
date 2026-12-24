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

在 `@triton.jit` 算子内部可通过 `putmem_nbi` + `commit`（或底层 `ccu_publish_slice_desc`、`ccu_publish_ready_value`、`ccu_wakeup_stage`，强制走 `PIPE_MTE3` 向量写直达一致性 L2）动态发布切片偏移并实时唤醒 `ctx.ccu_stream` 上预启动的 `CCU` 旁路任务。`CcuPipelinedMailbox` 同时支持 `num_chunks=2..8`（配合 `plan_chunk_rows` 与 `READY_STRIDE` 分块流水）、`stages_per_launch=2..8`（单次 `HcommCcuKernelLaunch` 融合多子阶段双缓冲 UB DMA 流水）以及 `publish_ready=False`（直写目标输出张量、接收端零拷贝模式），兼容 CANN 9.1 / 9.2 4 槽位硬件通知规范与任意 `world_size >= 2` 灵衢 UB 超节点。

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
