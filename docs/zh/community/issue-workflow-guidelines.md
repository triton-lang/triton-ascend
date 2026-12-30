# Issue工作流指南

本文档定义Triton Ascend项目中Issue的标准生命周期——从创建、分诊、处理到最终关闭。统一标签用法、负责人指派与沟通预期，便于贡献者与维护者协作。

## 1. 标签分类

### 1.1 状态标签

用于跟踪Issue在流程中的位置。

| 标签              | 说明                                                                                         |
|-------------------|----------------------------------------------------------------------------------------------|
| `triage review`   | 新提交或尚未评估的Issue，等待维护者做初步评估                                                |
| `triaged`         | 已完成评估；类型、优先级与模块已确定                                                         |
| `wait-feedback`   | 依赖外部条件或等待对方回复。MAINTAINERS.md中的在任维护者在Issue评论开头写`/wait-feedback`即可打上；之后不以该命令开头的新评论会自动去掉 |
| `tracking`        | 跨多版本或需持续推进的长期Issue（例如分阶段废弃、与上游对齐）                                |
| `resolved`        | 已给出结论（合入PR或非代码方式解答），可短暂保持open以便确认后再关闭                         |
| `stale`           | 对长时间无活动的`resolved` / `wait-feedback` Issue自动打上，作为自动关闭前的最终提醒         |
| `duplicated`      | 与已有open Issue或已合入PR重复                                                               |
| `invalid`         | 报告无效、不清晰或无法复现                                                                   |
| `wontfix`         | 近期不会处理：超出范围、不可行，或有意暂不修复                                               |

### 1.2 类型标签

描述Issue的性质。

| 标签              | 说明                                                         |
|-------------------|--------------------------------------------------------------|
| `feature request` | 新功能请求                                                   |
| `RFC`             | 征求意见——重大架构或设计变更，需要社区讨论                   |
| `question`        | 一般性问题；不一定需要改代码                                 |
| `documentation`   | 文档改进或更正                                               |
| `installation`    | 安装与部署相关                                               |
| `performance`     | 性能回退、瓶颈或优化请求                                     |
| `bug`             | 行为不正确或不符合预期                                       |

### 1.3 优先级标签（可选）

| 标签     | 说明                                       |
|----------|--------------------------------------------|
| `high`   | 高优先级；应在本周期或下一周期内解决       |
| `medium` | 普通优先级；按常规开发流程处理             |
| `low`    | 低优先级；边角或次要问题，可延后           |

### 1.4 贡献标签（可选）

| 标签               | 说明                                       |
|--------------------|--------------------------------------------|
| `good first issue` | 范围清晰、复杂度低，适合新贡献者           |
| `help wanted`      | 欢迎并鼓励社区贡献                         |

## 2. 工作流

![issue_label_workflow](../figures/issue_label_workflow.png)

### 阶段1 — 首次响应

值班维护者接手Issue时：

- 打上`triaged`，表示可以分类，并补充相关模块标签，以便路由到对应模块维护者做细化分诊；
- 若还需更多评审与专项分析再分类，打上`triage review`。

### 阶段2 — 分诊与分析

充分审阅Issue内容后：

- 核对并打上合适的**类型**标签（`bug`、`feature request`、`RFC`、`question`、`documentation`、`installation`、`performance`、`new model`等）；
- 处理终态：
  - 重复项：打上`duplicated`，说明原因并链接到已有Issue或PR；若无后续问题可直接关闭；
  - 无效或wontfix：说明原因，打上`invalid`或`wontfix`，并配合`resolved`，然后关闭。创建者如有疑问可评论或请求重新打开。
- 可选打上**优先级**标签（`high`、`medium`或`low`）；
- 若欢迎社区参与，打上`help wanted`；适合新人的任务可再打上`good first issue`。

### 阶段3 — 关闭

分诊完成后进入跟踪与实现：

- 保持Issue进行中，直到通过合入PR或其他已确认路径解决；
- 对跨多版本或需分步推进的工作（如API废弃、与上游对齐），打上`tracking`，便于标记进度而不过早关闭；
- 结论就绪后打上`resolved`（可短暂保持open等待确认），最好附上合入PR引用或简短说明；确认后手动关闭，或交由自动化关闭；
- 卡在报告者或外部依赖时打上`wait-feedback`；
- **Issue自动`stale`：**仅对带有`resolved`或`wait-feedback`、且**7天**无活动的open Issue打上`stale`；再过**14天**仍无活动则关闭。其他open Issue不按本策略自动stale。不以`/wait-feedback`开头的评论会立刻去掉`wait-feedback`。下次stale运行时，更新还会去掉`stale`以及对应的`resolved`或`wait-feedback`。
