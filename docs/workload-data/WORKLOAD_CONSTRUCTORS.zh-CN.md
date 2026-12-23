# 外部负载构造器契约

本仓库除了登记原始数据集来源，也登记**外部负载构造器**（workload constructor）：它们按固定版本生成可复现的合成
program/请求/事件负载，并明确声明哪些部分是真实执行、哪些是模拟行为。构造器登记不代表它们是原始数据集，也不代表可以用作正式榜单或性能结论的证据。

## 1. 边界

- 构造器不是 `workload-preparation/` 中的原始数据源，不进入 118 项原始来源目录或 40 类 workload 表。
- `boundaries.original_dataset=false`、`boundaries.formal_leaderboard_source=false`、`boundaries.workload_preparation_source=false`
  是 schema 约束，不能填写为 `true`。
- 构造器的输出不能直接作为正式榜单成绩或原生任务评分；用于实验时应单独记录构造器固定提交、负载名、seed、命令、事件 schema，以及实际使用的模型服务或引擎版本。
- 真实模型推理与真实工具执行是两件事。构造器可以调用真实 OpenAI 兼容模型服务，同时用内存模拟工具产生等待与回执；必须在 `capabilities` 中分别声明，不能把模拟工具写成真实执行。

## 2. 注册表与契约文件

契约版本 `workload-constructor/v1` 由以下文件组成：

| 文件                                                              | 作用                                          |
| ----------------------------------------------------------------- | --------------------------------------------- |
| `schemas/workload_constructor_v1.schema.json`                     | 注册表的 JSON Schema（Draft-07，fail-closed） |
| `src/vllm_hust_benchmark/workload_constructor_registry.py`        | schema 校验、语义校验与 `load_registry`       |
| `src/vllm_hust_benchmark/data/workload_constructor_registry.json` | 已登记的构造器清单                            |
| `scripts/validate_workload_constructor_registry.py`               | CI 与本地校验入口                             |
| `tests/test_workload_constructor_registry.py`                     | schema、语义、固定条目与脚本失败关闭测试      |

每个构造器条目必须固定仓库地址与 40 位 commit，声明版本、许可证、产物布局、安装/校验/示例命令、能力与边界，并指向本目录下一份中文说明文档。

```bash
python scripts/validate_workload_constructor_registry.py
```

校验失败时脚本返回非零（缺少文件为 2，内容无效为 1）；CI 通过 `.github/workflows/ci.yml` 中的同一命令阻止无效注册表合入。

## 3. 已登记：Program Profiling

`program-profiling` 构造器生成可重复的 program 生命周期，核心特征是：

- 真实推理请求携带完整上下文；模型动作、工具调用、暂停与最终回答形成 step 序列。
- 工具行为由内存模拟器提供：支持失败注入、状态转换与可控等待，但不执行真实 shell、文件修改或构建命令。
- 每个 program 独立维护对话、工具状态与事件流；多 program 可按配对、并发与到达方式组织。
- 事件流 schema 为 `harness-events/v3`，每轮事件可校验、汇总与回放。

固定身份：

| 项            | 值                                              |
| ------------- | ----------------------------------------------- |
| 仓库          | `https://github.com/Anjiangy/program-profiling` |
| 固定 commit   | `96c66bc5dc78cd3da8c87016caf99a32ea00cd43`      |
| 版本 / 许可证 | `1.0.0` / `Apache-2.0`                          |
| 事件 schema   | `harness-events/v3`                             |
| 注册表 ID     | `program-profiling`                             |

安装与示例（入口与注册表一致）：

```bash
python -m pip install git+https://github.com/Anjiangy/program-profiling.git@96c66bc5dc78cd3da8c87016caf99a32ea00cd43
program-profiling run --load heterogeneous-flow --engine mock --out-dir logs --run-id demo --no-fidelity
program-profiling validate --run logs/demo
program-profiling report summary logs/demo
```

`heterogeneous-flow` 示例使用模拟模型与模拟工具，不访问网络；换成 `--engine real --api ...` 时才调用真实模型服务。非流式响应中的
`first_token` 为 `null`（无法从一次性响应推算首 token 时刻），流式模式记录 `first_token` 与 `ttft`。

产物布局：

- 每次运行目录包含 `run.json`、`manifest.json`、`validation.json`；
- `loop` 路径按 program 生成 `p*/events.jsonl`；
- `multi` 路径共享时间轴，生成单个 `events.jsonl`。

能力声明：

- 真实/合成模型推理均可；工具为合成实现（`real_tool_execution=false`）；
- `pause_semantics` 为 `record-only`：暂停事件被记录，但时钟与工具执行不会被冻结，因此不构成真实阻塞式暂停语义；
- 输出是合成程序生命周期，不是原始数据集，也不是正式评测结果。

Program Profiling 自带的对照/保真读数（例如部分轻量真实轨迹的分布差异）只属于该构造器自身的探索性验证，不是本仓库的正式基准结果，也不进入榜单。

## 4. 新增构造器

1. 在本目录新增 `<name>.zh-CN.md`，写明边界、固定提交、产物、能力与验证命令。
1. 在 `workload_constructor_registry.json` 的 `constructors` 中新增一条，填写固定 commit、完整产物与入口信息；同一
   `constructor_id` 不得重复。
1. 运行 `python scripts/validate_workload_constructor_registry.py` 与相关测试。
1. 运行 `python scripts/refresh_data_navigation.py --write` 更新数据导航，再用
   `python scripts/refresh_data_navigation.py --check` 确认。

构造器实现本身留在其独立仓库；这里只保存固定身份、契约与说明，不复制实现代码或原始产物。
