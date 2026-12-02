# Triton Ascend 最新动态

本文介绍Triton Ascend官方文档的最新上线、新增及变更动态，便于用户及时了解文档更新信息。

软件版本的发布计划、维护策略及配套版本信息不属于本文范围，请参见[版本发布](./release_note.md)。

## 2026年12月

| 序号 | 分类 | 更新说明 | 相关文档 |
| --- | --- | --- | --- |
| 1 | 新增 | 新增 Proton 调优工具使用指南，并接入文档站导航索引。 | [Proton 使用指南](./debug_guide/proton_guide.md) |

## 2026年12月

| 序号 | 分类 | 更新说明 | 相关文档 |
| --- | --- | --- | --- |
| 1 | 新增 | 新增 TLA（Triton Language for Ascend）亲和编程指南及 41 个接口的参考文档，包含完整向量加法示例、接口参数、硬件约束与调用示例。 | [编程指南](./programming_guide/tla.md)、[TLA API](./python-api/tla) |

## 2026年10月

| 序号 | 分类 | 更新说明 | 相关文档 |
| --- | --- | --- | --- |
| 1 | 新增 | 新增 msDebug 调试工具使用指南，并接入文档站导航索引。 | [msDebug 使用指南](./debug_guide/triton_msdebug_user_guide.md) |
| 2 | 新增 | 新增 kernel.warmup 预热编译行为说明，并接入文档站导航索引。 | [Warmup 使用指南](./debug_guide/warmup_guide.md) |
| 3 | 更新 | 新增"Triton Ascend 相比社区 autotune 的扩展"（多 config 并行编译、profiler 采集 kernel 性能）与"自动分块（Tiling）生成能力的范围与行为"等章节。 | [Autotune 指南](./autotune_guide.md) |
| 4 | 更新 | 适配 3.6.0 配套软件包版本（CANN 9.2.0、torch_npu 2.10.0），新增 `--no-build-isolation` 构建提速提示。 | [安装指南](./installation_guide.md) |
| 5 | 更新 | 统一 libdevice 文档示例的精度断言至 1e-4，并移除示例中的 `TRITON_ENABLE_LIBDEVICE_SIMT` 样板代码，提升示例规范性与一致性。 | [libdevice API](https://triton-ascend.readthedocs.io/zh-cn/latest/python-api/triton.language.extra.cann.libdevice.html) |
| 6 | 更新 | 新增 `triton.knobs` 接口章节，并更新新旧编译选项的映射关系与迁移说明。 | [环境变量与编译选项](./environment_variable_and_compiler_options_reference.md) |
