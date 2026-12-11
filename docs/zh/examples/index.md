# 典型算子示例

前五个示例演示向量运算、归一化、注意力和矩阵乘法的实现，后四个示例演示如何选择配置、核对结果和预测性能。

## Triton示例列表

|示例|简要说明|
|--|--|
| [01_vector_add_example](./01_vector_add_example.md)| 简单加法示例 |
| [02_fused_softmax_example](./02_fused_softmax_example.md)| Softmax融合算子示例 |
| [03_layer_norm_example](./03_layer_norm_example.md)| Layer Normalization示例 |
| [04_fused_attention_example](./04_fused_attention_example.md)| Flash Attention v2融合注意力算法示例 |
| [05_matrix_multiplication_example](./05_matrix_multiplication_example.md)| 矩阵乘法高效实现示例 |
| [06_autotune_example](./06_autotune_example.md)| 使用Autotune进行内核自动调优示例 |
| [07_accuracy_comparison_example](./07_accuracy_comparison_example.md)| 精度比对示例 |
| [08_max_autotune_example](./08_max_autotune_example.md)| 使用max_autotune进行内核自动调优示例 |
| [09_costmodel_example](./09_costmodel_example.md)| 用性能模型预测不同内核配置的执行时间示例 |

```{toctree}
:maxdepth: 3
:hidden:

01_vector_add_example.md
02_fused_softmax_example.md
03_layer_norm_example.md
04_fused_attention_example.md
05_matrix_multiplication_example.md
06_autotune_example.md
07_accuracy_comparison_example.md
08_max_autotune_example.md
09_costmodel_example.md

```
