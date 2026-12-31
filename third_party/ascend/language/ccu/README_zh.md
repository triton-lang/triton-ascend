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
1. **源与接收区绑定：** 接收区（`dst_tensor`）由各卡在信箱初始化时经多阶段集合协商共同登记：第一阶段先在本地完成全部参数校验（含 `spin_timeout_iters`、`initial_epoch`、`num_local_slots`、`num_stages` 的 32/64 位有符号上界及未物化的 `is_neg`/`is_conj`/命名张量检查）、在 `torch.inference_mode(False)` 与 `torch.no_grad()` 下分配内部控制/就绪/错误环/状态池/元数据张量（支持跨 `inference_mode` 与 `no_grad` / `enable_grad` 复用）并获取本地内存 Token，在申请第二条 UBC 通道（`HcclChannelAcquire`）**之前**经首轮集合交换同步校验 `(num_chunks, stages_per_launch, publish_ready)`、`publish_ready=True` 下的 `(num_local_slots, num_stages)` 就绪槽位布局以及所需通道数；第二阶段在全卡对称申请通道与登记微码后经错误环句柄交换同步透传异常，并在末尾 `_err_meta_tensor` / `_src_meta_tensor` / `_peer_meta_tensor` 元数据分配与设备同步完成后执行最终状态确认（且 `prelaunch` 对存在对端 DMA 写入的 `dst_tensor` 及字节重叠 `src_tensors` 别名显式递增 Autograd `_version` 计数），彻底消除通道握手、元数据分配失败与集合交换失步及就绪信号跨 Stage 错位写越界（集合算子亦可显式调用 `ctx.register_buffer(name, dst)`，每次显式 `register_buffer` 均强制执行一次全卡同步句柄交换并按 `CcuContext` 隔离命名句柄，未显式按名读取的匿名张量、视图与子切片每轮全卡同步交换句柄）；发送源（`src_tensor`）既支持单一张量，也支持传入长度为 `num_local_slots` 的独立张量序列 `[x, y, ...]` 按槽绑定。
2. **三级信号、非破坏式代次握手、跨卡错误取消与 `CcuWork` 独立状态：** `ccu_publish_ready_value` 与 `putmem_nbi` / `ccu_publish_slice_desc` 同时校验目标 `pe` 与 `0 <= SLOT < num_local_slots`（`ctrl[4] >> 32`），并在普通与分段模式下均**最先**写入 `ctrl[1] = -1`（与遗留无版本 `0` 显式区分）并执行 `debug_barrier` 使活动快照失效，然后再写就绪代次、分段代次、状态或切片描述符并初始化待提交代次标记（对可能跨越超时仍在运行的异步生产者，建议向 `put` / `putmem_nbi` / `ccu_publish_slice_desc` 传入 `epoch=...` 在发布时直接绑定代次，防止过期未提交写被后续 `commit` 认领；若使用无标签 `epoch=None`，在 Stage 超时后复用前须先同步排空超时生产者流并调用 `mailbox.reset_stage_descriptors(stage)` 清理残留待定描述符）；`commit` / `ccu_wakeup_stage` 为待定描述符与生产者错误状态盖上对应代次（含无版本唤醒 `0`），排空 `PIPE_MTE3` 写后原子发布代次匹配唤醒头 `(ctrl[0] = 1, ctrl[1] = epoch, ctrl[2] = -epoch)`（兼容先写 `ccu_publish_ready_value`、再写描述符、最后 `ccu_wakeup_stage` 的底层顺序及 `PUBLISH_READY=False`）。CCU 在首次轮询与快照后 Seqlock 二次校验中均无条件核对 `ctrl[1] == ctrl[ready_base_word]`（拒绝 `ctrl[1] == -1`，在 `ctrl[ready_base_word] != 0` 时拒绝 `ctrl[1] == 0` 未完成唤醒，在指定 `expected_epoch` 或存在历史超时过期下界时拒绝无版本 `ready == 0` 唤醒，并在有版本提交中严格排除无版本 `gen == 0` 残留描述符），无论候选代次是否为 `0` 均无条件将未提交的待定描述符判定为撕裂快照重试，并对过期或未完成唤醒执行**零写回非破坏式拒绝**。多 Stage 轮转（含单体与拆分子程序下的融合多子阶段 `stages_per_launch=2..8`、`>= 64` Stage 回绕、任意 `initial_epoch` 初值及显式/自动混合启动）通过 `epoch_mode="auto" | "global" | "per_stage"` 在每次已建立启动时持续推进无回绕全局递增代次（即使中间穿插更小显式 `expected_epoch` 覆盖亦不丢失全局启动进度，显式启动或实际提交 `>= current_auto` 时同步推进后续自动代次，且 `auto` 在未决 Stage 出现非对称超时或生产者错误时经屏障后统一收敛至一致的全局负哨兵与模式）或按 Stage 递增代次；显式 `prelaunch(stage, expected_epoch=E)` 在 `ctx.ccu_stream` 队列作用域内即时刷入 `stage_gen`，并以小差值快路径 + `O(64)` 精确 64 位算术及重复轮询缓存同时强制 `epoch >= E` 与同 Stage 单调下界 `epoch > max(历史成功代次, 历史取消代次)`（首次访问的空 Stage 仍允许任意更小显式起始代次）；`ccu_wait_slot_ready` 先将 `expected_epoch` 转为有符号 `tl.int64` 以兼容 `tl.uint32`。若本卡或任一对端卡超时/描述符非法（含 `publish_ready=True` 与融合 `publish_ready=False`），全部卡在发起数据 `WriteMem` **之前**经固定偏移 `_ERR_EXCH_BASE_BYTE_OFF`（与槽位数、单源/多源及内联/GM 对端模式无关）与第二道独立通知屏障（`CCU_NOTIFY_REDUCE_READY`）全卡交换 `(status, max(launch_expectation, verified_commit))` 记录并取消传输，按确定性优先级汇总错误码与 `cancelled = max(各卡候选代次)`，通过 CCU 独占缓冲区发送精确 64 位 `-cancelled` 负哨兵并单调维护 `stage_expired = max(old_stage_expired, cancelled)` 与 `stage_prev = max(old_stage_prev, cancelled)`（且仅依据 `_ERR_HAS_PREV_BYTE_OFF` 判定全局启动历史，使首次更小的显式覆盖不破坏未访问 Stage 的 `initial_epoch` 初值），拆分子程序启动在首个子程序下发前预先完成队列刷入与完成事件预留（并对中途部分提交失败显式标记错误与隔离 Stage），状态槽（含 `ccu_stream` 溢出分配）由 `CcuWork`（跨浅拷贝共享单一 `weakref.finalize` 租约、在设备完成前持有外部/DLPack 底层存储引用，并在信箱释放回调中完整透传 `wait_streams` 以在 C++ 事件复用前按流排空所有消费流 `wait_event` 队列）与 `check_stage_status(stage)` 引用计数共同持有。
3. **规模上限、子组与工作区并发：** 普通模式（含单源、多独立源 `src_tensor=[x, y, ...]`、多槽、`num_channels=1..2` 与多子阶段 `stages_per_launch=2..8`）与分段模式（`num_chunks=2..8`、`num_channels=1..2`，动态按 `compute_ready_base_word` 对齐就绪偏移、同时校验首段与尾段 `<= 256 MiB`）均按 `slot % num_channels` / `chunk % num_channels` 选择双通道并采用独立事件位并发分波发送 + 仅对已下发位按需条件等待（稀疏或空发送对端绝不死等，且内联、GM 对端表与拆分路径为连续分段、完成及融合子阶段屏障分配按阶段隔离的 `uint16_t` `SyncCKE` 通知位掩码以消除连续通知粘连丢失），配合 GM 对端/多源元数据表及每个注册微码程序的 CANN 9.1 分支计入 `< 400` `blockXnReq` 静态校验（超限宽程序自动拆分为 `ctx.ccu_stream` 上有序执行的 `prep` -> 跨子阶段复用去重的定界对端分块 `payload` -> `fini` 子程序序列，保持单一逻辑启动序号、状态归属与完成事件，并在 `global`、`per_stage` 与 `auto` 模式下均强制对应轮询代次下界），支持任意 `world_size >= 2` 直至 `128+` 卡；多子阶段 `prelaunch(stage)` 严格校验 `(stage % num_stages) + stages_per_launch <= num_stages`。子通信组建议在初始化阶段通过 `CcuContext.create_subgroup(ranks)` 统一创建（`use_local_synchronization=True` 时生成一致性确定组名且保持全局 `_world.group_count` 不偏移；按物理卡号 `get_hccl_comm(device_index)` 查询底层通信域以支持 `[0, 2]` 等非前缀子组，先校验父组是否具备 NPU HCCL 后端以兼容纯 CPU Gloo 子组平滑回退并完整保留 `[2, 0]` 等非升序父组 rank 映射，且经组内全卡协商一致）；可复用工作区与 GM 对端参数暂存区统一在 `torch.inference_mode(False)` 与 `torch.no_grad()` 下以无梯度状态分配并保持 `detach` 以跨 `inference_mode`、`no_grad` 与 `enable_grad` 安全原地复用；函数式、目标传递式（`ccu_*`）与 `torch.ops.triton_ccu.*` 自定义算子在集合交换前一次性完成全部本地张量、字节视图与微码预检（含 `>= 1D` 标量输入与未初始化惰性参数（`UninitializedParameter` / `UninitializedBuffer`）校验、目标张量可写性、未物化负号/共轭位及命名维度校验、带梯度张量/视图——含 `Parameter`、叶子切片与 `chunk`/`split`/`unbind` 多输出可微视图——原地自拷贝安全性校验——同时在原地/自片别名下跳过冗余自拷贝、在 Host 已知零字节空传输下保持 `_version` 不变（零 D2H `ccu_all_to_all_v_gm` 因字节长度驻留 NPU GM 不回读 Host，在目标非空且存在对端或 `include_self=True` 时保守递增目标及重叠别名 `_version`），并对实际写入存储的底层 CCU/Triton DMA 或独立 `VariableVersion` 的 `torch.from_dlpack` 重叠存储别名同步递增目标与重叠源张量的 Autograd `_version` 计数；函数式 `torch.ops.triton_ccu.*` 包装层对命名张量输入直接进入集合预检而不被 TorchScript 提前拦截或污染缓存 GEMM 工作区命名、广播零步长内部重叠与按同设备绝对跨步字节区间计算的源/目标/GEMM 输入重叠预检——含偏移 `torch.from_dlpack` 存储别名、`all_to_all_v_gm` 输入与 `gm_descriptor` 重叠快照克隆及 `uint8` 自拷贝视图预构建、`all_to_all_single` 重叠源快照克隆——当任一卡存在重叠源快照时即使 `pre_sync=False` 亦全卡协同开启传输前 CCU 屏障与 `record_stream(ctx.ccu_stream)` 与外部/DLPack 底层 `untyped_storage()` 异步设备完成期持有、本卡自拷贝、GM 对端参数表暂存与流队列刷入、延迟 `@cached_property` CCU 微码预热、以显式 `None` 成功哨兵捕获空消息异常的源/目标内存 Token 获取、`all_reduce` 在零元素返回或无梯度 RS+AG/补齐拆解前的顶层 `(numel, dtype)` 契约协商，以及 `matmul_reduce_scatter` / `allgather_matmul` 直接 `out=` 路径的 Autograd 兼容性预检与 `(m_local, k)` 形状协商）并统一复用同一轮集合句柄/契约元数据交换（跨卡校验 `(op_name, shard_bytes, dtype, pre_sync)` 与带标签计划元组格式一致性、统一规范化 `all_to_all` 等长与显式切分及 `[0, D]` 零 Token 空发送卡，并在 `matmul_reduce_scatter` 中跨卡协商一致的分块边界 `num_chunks`），单卡微码登记/源/快照/目标校验失败、跨卡误混不同集合算子或传入非对称可选参数（`out=`、`gemm_buffer=`、`rs_output=`、`overlap_threshold=`、`num_chunks=`、`pre_sync=`、切分列表）均在同一轮集合交换同步报错而不会失步挂起；`all_to_all_v_gm` 自动 `detach` 并规范化展平步长以兼容跨步单元素与 `requires_grad` 连续视图。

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
