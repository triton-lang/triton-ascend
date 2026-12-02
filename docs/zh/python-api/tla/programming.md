# 编程模型与执行域

以下接口在 `@tla.jit` 内核中使用，`tla.jit` 本身在 Python 主机代码中使用。完整启动示例见 {doc}`../../programming_guide/tla`。

## tla.jit

`tla.jit(fn=None, **kwargs)`

将 Python 函数封装为通过 TLA 前端编译的内核。`fn` 为被装饰的函数，省略时返回装饰器。`kwargs` 传给 Triton JIT 构造器，例如 `debug` 和 `noinline`。使用 `@tla.jit` 或 `@tla.jit(debug=True)` 声明函数，通过 `kernel[grid](...)` 启动。编译前端由装饰器选择。

启动时可用 `npuir_extra_options=["--mlir-print-ir-after-all"]` 向后端编译器追加命令行参数。列表中的每项作为独立参数传递，非空列表参与内核编译特化。

## tla.constexpr

`tla.constexpr(value)`

表示编译期已知值，与 `tl.constexpr` 是同一类型。常用于标注内核参数，例如 `def kernel(X, BLOCK: tla.constexpr):`。从主机传入的 `BLOCK` 可用于缓冲区形状、静态循环范围或编译期配置。合法值由使用该值的接口决定。

## tla.program_id

`tla.program_id(axis)`

返回当前程序实例沿启动网格指定轴的从零开始的 int32 标量。`axis` 为编译期整数 `0`、`1` 或 `2`。例如 `start = tla.program_id(0) * BLOCK` 为一维网格计算当前块的起点。

## tla.sub_block_id

`tla.sub_block_id()`

在 Vector 执行域中读取当前 AIV 子块在所属 Cube 块内的索引，返回从零开始的 int64 标量。一个 AIC 对应两个 AIV 时，结果为 `0` 或 `1`。同一子块内重复读取结果相同，可用于分支和地址计算，例如 `if tla.sub_block_id() == 0:`。子块数取决于目标配置。

## tla.range

```python
tla.range(arg1, arg2=None, step=None, num_stages=None, loop_unroll_factor=None,
          disallow_acc_multi_buffer=False, flatten=False, warp_specialize=False,
          disable_licm=False)
```

在内核的 `for` 语句中建立运行期循环。`arg1` 为起点，只给一个参数时作为不含的终点，起点取 0。`arg2` 为不含的终点。`step` 缺省为 1，须为非零整数，负步长使用编译期值。循环边界可为整数标量。循环变量为运行期整数标量，循环保留在 IR 中。此接口与 `tl.range` 是同一对象，例如可用 `loop_unroll_factor=2` 向编译器传递部分展开提示。

```python
for i in tla.range(1, n, 2):
    value = tla.load_scalar(tla.view(X, (1,), offsets=(i,)))
```

## tla.static_range

`tla.static_range(arg1, arg2=None, step=None)`

在前端完全展开循环，归纳变量为编译期整数。参数位置及缺省起点、步长与 `tla.range` 相同，三个参数均要求编译期整数，步长可为负且不可为零。`for i in tla.static_range(4, 0, -2):` 展开为 `i=4` 和 `i=2` 两次。较大的迭代次数会增加生成代码的体积。

## tla.scope.vector

`tla.scope.vector()`

用 `with tla.scope.vector():` 标记普通 AIV 区域，承载 GM↔UB 搬运、控制流和嵌套的 SIMD 区域。无参数或 `as` 绑定，无独立返回值。例如在该区域执行 `tla.load_gm_to_ub(tla.view(X, (64,)), tile_ub)`。

## tla.scope.simd

`tla.scope.simd()`

用 `with tla.scope.simd():` 标记 AIV SIMD 向量函数（VF）。编译器可以将其提取为独立向量函数。纯 Vector 内核可单独声明 SIMD 区域，也可嵌套在 `tla.scope.vector()` 中。无参数或 `as` 绑定，无独立返回值。

```python
with tla.scope.simd():
    values = tla.simd.vlds(x_ub[0])
    tla.simd.vsts(y_ub[0], values)
```

上述示例使用各含 64 个连续 float32 元素的 UB 缓冲区。`tla.simd.*` 的访存及计算操作放入 SIMD 区域。

## tla.scope.cube

`tla.scope.cube()`

用 `with tla.scope.cube():` 标记 AIC 区域。L1/L0C 分配、GM→L1 搬运、Cube 运算及 Fixpipe 传输放在该区域内。无参数或 `as` 绑定，无独立返回值。跨核同步由生产者与消费者显式表达。

```python
with tla.scope.cube():
    tla.cube.mmad(a_l1, b_l1, acc_l0c, clear_accum=True)
```

其中 `a_l1`、`b_l1` 是已装入数据的 L1 tile，`acc_l0c` 是匹配积矩阵的 L0C 缓冲区。
