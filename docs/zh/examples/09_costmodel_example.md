# Costmodel端到端示例

本示例用性能模型（costmodel）估算同一个向量加法内核在不同分块配置下的设备执行时间。

- 使用Triton前端Kernel生成TTIR；
- 为多个候选config构造 `costmodel_bench` item；
- 对每个item调用一次 `costmodel_bench`，并汇总每个config的预测耗时。

比较各配置的预测耗时，适合在 autotune 前快速筛掉预计性能较差的config。示例只使用向量加法Kernel，便于聚焦costmodel的输入和返回值。

## 完整示例

将下面的代码保存为 `costmodel_example.py` 后运行：

```python
from __future__ import annotations

import triton
import triton.language as tl
from triton.backends.ascend.runtime.costmodel_runtime import costmodel_bench
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.code_generator import ast_to_ttir
from triton.compiler.compiler import make_backend
from triton._C.libtriton import ir
from triton._C.libtriton.ascend import ir as ascend_ir


@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x + y, mask=mask)


def make_ttir(kernel, signature, constants):
    source = ASTSource(kernel, signature, constants, attrs=None)
    target = GPUTarget("npu", "", 32)
    backend = make_backend(target)

    options = backend.parse_options(
        {
            # Each CTA uses eight warps. num_stages sets the pipeline depth, multibuffer disables multibuffering here, and compile_mode selects SIMD. These options affect the TTIR and the predicted latency.
            "num_warps": 8,
            "num_stages": 2,
            "debug": False,
            "multibuffer": False,
            "compile_mode": "simd",
            **source.parse_options(),
        }
    )

    context = ir.context()
    ir.load_dialects(context)
    ascend_ir.load_dialects(context)
    return str(ast_to_ttir(kernel, source, context, options, {}, {}))


signature = {
    "x_ptr": "*fp32",
    "y_ptr": "*fp32",
    "output_ptr": "*fp32",
    "n_elements": "i32",
}
n_elements = 98432
configs = [
    {"name": "block256", "BLOCK_SIZE": 256},
    {"name": "block1024", "BLOCK_SIZE": 1024},
    {"name": "block2048", "BLOCK_SIZE": 2048},
]

items = []
for cfg in configs:
    ttir = make_ttir(add_kernel, signature, {"BLOCK_SIZE": cfg["BLOCK_SIZE"]})
    items.append(
        {
            "config": cfg["name"],
            "ttir": ttir,
            # n_elements is the fourth signature argument, corresponding to %arg3 in the TTIR.
            # pid_x supplies a static estimate for tl.program_id(0).
            "arg_bindings": f"arg3={n_elements},pid_x=0",
        }
    )

latencies = {}
for item in items:
    config, latency_us = costmodel_bench(item)
    if config is not None:
        latencies[config] = latency_us

for config, latency_us in sorted(latencies.items(), key=lambda item: item[1]):
    print(f"{config}: {latency_us:.3f} μs")
```

## TTIR示例

调用 `make_ttir` 生成的TTIR示例（截取关键部分）：

```output
// With BLOCK_SIZE=1024, each program computes offsets for its own 1024 elements. Loads, addition, and stores are omitted.
%pid = tt.get_program_id x : i32
%width = arith.constant 1024 : i32
%start = arith.muli %pid, %width : i32
%base = tt.splat %start : i32 -> tensor<1024xi32>
%lane = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
%offsets = arith.addi %base, %lane : tensor<1024xi32>
```

## 输出结果

不同版本的costmodel参数可能会使具体数值略有不同，但输出结构类似：

```text
block256: 0.098 μs
block1024: 0.110 μs
block2048: 0.126 μs
```

`costmodel_bench` 每次评估一个item，返回 `(config, latency_us)`。上层autotune逻辑可以逐个调用并汇总成字典，再按预测耗时排序，优先保留预测更快的config。

## 关键点说明

1. `ASTSource + ast_to_ttir` 只生成TTIR，不会真实编译或启动Kernel。
2. `config` 会影响 `tl.constexpr`，例如 `BLOCK_SIZE`，因此每个候选config都需要生成各自的TTIR。
3. `costmodel_bench` 每次只接收一个item。该item至少包含 `config` 和 `ttir`，也可以附带 `arg_bindings`。
4. `arg_bindings` 用于把运行时整数参数绑定到TTIR中的 `%argN`。例如本例中 `n_elements=98432` 对应 `arg3=98432`。
5. 如果Kernel中使用 `tl.program_id(0)`，通常需要传入 `pid_x=0`。如果还使用 `tl.num_programs(0)`，可额外传入 `num_programs_x=...`。
