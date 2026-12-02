# GEN-1571 Alt-B 方案（post-split 修复）设计与对比

分支：`fix/opclassifier-fill-guard-vector-fill`（基于 `main-dev` @ 0ee9f1a3d5）
对比对象：`gen1571-fix`（6 提交，+350/-17，基于同一 main-dev + 4 个上游提交）

## 1. 核心思路

GEN-1571 的 bug 形态（零填充守卫 + 分裂）：

```
%alloc = memref.alloc()
scf.if %rare { linalg.fill 0.0, outs(%alloc) }   // 零填充守卫（无结果）
memref.copy %src → subview(%alloc)
%t = bufferization.to_tensor %alloc
```

当 `%t` 同时喂 CUBE（matmul）和 VECTOR（reduce/addf）消费者时，`handleCubeAndVector`
把 buffer 链分裂成 CUBE 侧原件 + VECTOR 侧克隆。守卫是**无结果 scf.if**（不在值 def 链上），
fill 又不是 buffer 的最后写入者（copy 才是），所以 VECTOR 传播永远够不到它 → 守卫保持
CUBE_ONLY → VECTOR 克隆 buffer 从不被清零 → 越界区域读到未初始化内存（GEN-1571：
(31,63) 非对齐形状，mismatch=2/31）。

**Alt-B**：不修改分裂逻辑，而是在分裂**之后**（Step 7.5，handleCubeAndVector 之后、
handleSCFYield 之前）扫描"单 fill 守卫"，往 VECTOR 侧克隆 buffer 上**无条件**插一个
`linalg.fill`（写 VECTOR 克隆，标 VECTOR）。

零填充 idiom 下语义等价：整 tile 时 copy 全覆盖（先零后拷 ≡ 只拷）；边界 tile 时
越界区域被置零，与守卫的 CUBE 侧一致。

## 2. 改动量

| 文件 | Alt-B | 6 提交版 |
|---|---|---|
| OpClassifier.h | +7 | （与 .cpp 合计） |
| OpClassifier.cpp | +113（1 个新方法 + 1 处调用 + 1 include） | 2 文件合计 **+261/-17**（Step 6.5 打标 + 分裂嵌套体支持 + 条件链复制 + 门控收紧 ×4 提交） |
| 测试 mlir | +121（新建，同场景同文件） | +121（同一文件） |
| 其他测试 | — | test_plan_compute_block_shared_load_scope.mlir +4 |

Alt-B 代码量约为 6 提交版的 **1/2**（OpClassifier 侧 120 行 vs 278 行），且**零改动既有分裂路径**（`splitOperationForCubeAndVector`
、`handleSCFYield`、`propagateVectorUpstream` 等全部原样）。

## 3. 识别门控对比

| 门控 | Alt-B（分裂后） | 6 提交版（分裂前 Step 6.5） |
|---|---|---|
| scf.if 无结果 | ✅ | ✅ |
| guard 是 CUBE_ONLY | ✅ | ✅ |
| 非预分类 | ✅ | ✅ |
| body 恰好一个 op（非终结符） | ✅ | ✅ |
| 唯一 op 是 linalg.fill | ✅ | ✅ |
| fill outs 根在分裂对里 | CloneOpMap.count(rootDef) | opCoreTypes[rootDef]==CUBE_AND_VECTOR |
| outs 直接是 alloc（非 subview） | ✅（显式限制，保守跳过） | 隐含（分裂映射重写） |
| 单 alloc 只补一次 | repairedAllocs 去重 | 分裂天然去重 |

## 4. 行为差异（唯一差异 = 性能）

- 6 提交版：VECTOR 侧是**守卫内**的 fill（仅边界 tile 置零；整 tile 不置零）。
- Alt-B：VECTOR 侧是**无条件** fill（整 tile 也置零一次，随后被 copy 全量覆盖）。
  最终 buffer 内容两者完全一致；Alt-B 在整 tile 上多一次 fill 写（perf 开销，无正确性影响）。

- 6 提交版会复制守卫条件链（跨核标量）；Alt-B 不需要 —— 没有 VECTOR 守卫就不需要
  VECTOR 条件计算，标量链保持 CUBE 单份。

## 5. 已知限制（Alt-B 保守跳过）

- fill 的 outs 是 alloc 的 subview/cast 视图（非直接 alloc）：Alt-B 跳过（保守，
  保持旧行为）。6 提交版依赖分裂 IRMapping 重写，可能覆盖。GEN-1571 真实复现是
  直接 alloc 形态，两者都覆盖。
- 守卫 body 有多个 op / 多个 fill / 非空 else：两者都跳过。

## 6. 子模块说明

`main-dev` 记录的 AscendNPU-IR = `4eb12142e`（sync1028）；本机此前工作树是
`4dae2d0b0`（sync1125，随 gen1571-fix 的 4 个上游提交使用）。Alt-B 分支按
main-dev 记录对齐子模块为 `4eb12142e`，`tla_builder.cc` 使用 main-dev 自带版本
（#3311 的 TLA vcvt 改动不在 main-dev 里，因此必须配旧子模块才能编译）。

## 7. 验证记录（已完成）

- [x] ninja triton-opt libtriton.so 全绿（285/285）
- [x] lit --filter fill_guard PASS（新测试文件，含正/反两例）
- [x] 全量 lit：301 Passed / 0 Failed / 81 Unresolved（81 为既有 sdf*.mlir dump，与基线一致）
- [x] 真实复现 precv_v2.mlir：Alt-B 输出 = 基线 + 恰好 2 行（VECTOR 常量 + 无守卫 VECTOR fill），
      其余仅 SSA 重编号；CUBE 守卫与条件链单份保留（未复制）
- [x] **真实算子数值 A/B（GEN-1571 原始 kernel，NPU 0，各跑 3 次）**
      - 基线（main-dev，无修复）：float32 (31,63) **FAIL 13~14/31（3/3 次）**，对齐 (32,64) PASS
      - Alt-B：float32 (31,63) **PASS 0/31（3/3 次）**，对齐 (32,64) PASS
      - 即 GEN-1571 非对齐 shape 缺陷在真实 kernel 上被 Alt-B 修掉，对齐 shape 无副作用
- [x] 真实工作负载回归：Q3TritonKernel `chunk_gated_delta_rule_fwd_h` 精度用例
      （other-shape1 对齐 fp16 + shape10 varlen 非对齐 bf16）
      基线 2 passed / Alt-B 2 passed，无回归
- [x] 编译与 Python 层一致性：同一 main-dev python + 同一构建（子模块 4eb12142e），
      A/B 仅替换 libtriton.so；修复为纯 C++，Python/前端不受影响

### 复现脚本说明

`GEN-1571.py`（仓根，未跟踪）曾被文本工具破坏（注释符/缩进/下划线被剥离），
本次从 `__pycache__/GEN-1571.cpython-311.pyc` 的原始字节码逐函数比对重建，
重建文件与原文件**除行号表外字节码完全一致**（15/15 code object 的 co_code /
co_names / co_varnames / co_argcount 全等），随后用于上述真实 kernel A/B。
