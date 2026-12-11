# Examples

Use these Ascend NPU examples to implement kernels, check their outputs, and compare tuning configurations.

## Triton Examples

|Example|Description|
|--|--|
| [01_vector_add_example](./01_vector_add_example.md)| Example of simple addition|
| [02_fused_softmax_example](./02_fused_softmax_example.md)| Example of Softmax fused operator|
| [03_layer_norm_example](./03_layer_norm_example.md)| Example of Layer Normalization|
| [04_fused_attention_example](./04_fused_attention_example.md)| Example of Flash Attention v2 fused attention algorithm|
| [05_matrix_multiplication_example](./05_matrix_multiplication_example.md)| Example of efficient matrix multiplication|
| [06_autotune_example](./06_autotune_example.md)| Example of using Autotune on kernels|
| [07_accuracy_comparison_example](./07_accuracy_comparison_example.md)| Accuracy comparison example|
| [08_max_autotune_example](./08_max_autotune_example.md)| Tune kernel configurations with `max_autotune`|
| [09_costmodel_example](./09_costmodel_example.md)| End-to-end costmodel prediction example|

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
