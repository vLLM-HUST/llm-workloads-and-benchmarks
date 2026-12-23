# BioVLLM 离线评测平台

性能异常定位请参阅[发压校准、服务分段与观测开销](BIO_DIAGNOSE.zh-CN.md)。

先用[离线任务有效产出示例](BIO_QUALITY.zh-CN.md)区分原始吞吐、有效吞吐与未知结果。示例只需 Python 和本地 wheel。

已有冻结计时或需要异机复跑时，见[测量精度与复现](BIO_MEASURE.zh-CN.md)。其中列出归档、张量与设备三条安装路径，以及从原始时钟复算启动预算的步骤。

持续回归请参阅[排期、故障恢复与基线值班手册](BIO_CONTINUOUS.zh-CN.md)，从一份已审批的排期开始。
多任务接入及服务验收见[版本覆盖、文本读出与双路服务复核](BIO_EXTENSION.zh-CN.md)。


## 从一个版本开始

Scientist 提供引擎、任务注册、固定数据约定与参考实现。Benchmark 负责选测、分组运行、归档和复核。一个进程绑定一个 Scientist 副本。切换版本时使用独立的 Scientist
目录和 vLLM 安装目录，各自安装该版本的适配代码。可以共用只读权重、固定作者源码和数据。不要在有未完成测试的目录里覆盖安装。

在指定环境中，按受测版本的 `platform/vllm_hust/ascend_stable_profile.json` 核对 Python、vLLM、Ascend 插件和运算库。使用
Benchmark 的源码安装并保留 Git 元数据、注册表、测试文件和完整文档。单独的 wheel 可用于导入模块，正式运行还会核对两仓源码与固定文件。运行前准备
`.local/models`、`.local/upstream` 及矩阵各组的数据目录。

```bash
# S 为所选 Scientist 副本，B 为 Benchmark 源码目录。
export BENCHMARK_SCIENTIST_ROOT="$S"
export PYTHONPATH="$S:$B/src:$CORE:${PYTHONPATH:-}"
# 在已满足版本锁的环境里使用同一个解释器。
bio() { "$PY" -m vllm_hust_benchmark.bio "$@"; }
cd "$S"
bio list suites
bio list groups
bio list models
bio list tasks --model esm2
bio list cases --model esm2 --task embedding
bio list cases --suite core
bio plan --suite core --output "$OUT/plan"
bio preflight --suite core --check-assets --output "$OUT/preflight"
bio run --suite core --output "$OUT/run"
```

`PY` 指向所选环境的 Python，`CORE` 是该版本的 vLLM checkout，`OUT` 使用新的绝对路径。已安装命令行入口时可将 `bio` 替换成
`bio-benchmark`。显式 `--scientist-root`
优先于环境变量。导入的驱动根目录与所选目录不符会中止。只做表格查询可以使用系统中的其他工作副本。设备执行时仍须按该版本配置运行时。

## 如何选测

| 选项                  | 作用                                                                                         |
| --------------------- | -------------------------------------------------------------------------------------------- |
| `--suite smoke`       | 两个短用例，自动试跑。每个模型启动一次，每例预热一次、稳态两次                               |
| `--suite core`        | ESM2 短、长、混合四条批量与 ProGen2 短、长共五例。默认正式协议                               |
| `--suite correctness` | 当前版本矩阵内全部设备组。会运行这些组原有的完整协议，成本较高                               |
| `--group <名称>`      | 可重复指定矩阵内的组。单独使用 `--group encoder` 可选择 esm2、rna-fm、nt-v2、prott5 编码任务 |
| `--model <名称>`      | 发布物 ID 或任务名前缀，例如 `esm2-150m` 或 `esm2`                                           |
| `--task <名称>`       | 完整任务 ID 或后缀，例如 `esm2.embedding` 或 `embedding`                                     |

套件、模型和任务取交集。按任务选择时，为带有 `_after_` 的用例保留该发布物前面所有调用，`prerequisite`
标记这些附加用例。成对套件必须整组选择。派生套件保留注册门槛、数据和顺序，并记录父套件摘要。旧接口 `run --suite /path/to/suite.json`
继续有效。使用新接口时始终提供选择条件，避免无参数的旧版 `run` 使用原默认套件。

`plan` 保存矩阵、父套件、提交、选中源码摘要和实际用例。`run` 使用给定选项重新解析并冻结自己的 `plan.json`。可比较先前的计划与实际计划。`preflight`
默认检查注册与输入，`--check-assets` 增加权重与相关文件校验。运行前自动核查权重与环境，实际设备探测在底层执行。预检通过不等于设备可用。`--data-root` 只覆盖矩阵指向
`.local/acceptance/data` 的组，专属数据目录按矩阵保留。`--assets` 与 `--upstream` 可覆盖默认目录。

## 读取报告与续跑

每个新命令使用未占用的输出子目录。运行根目录保存 `plan.json`、`summary.json` 和 `report.md`。组下的 `attempt-001`
等目录保存选中套件、子进程日志及首次运行的 `raw`。原件包括环境、源码、权重摘要、请求时钟、原生张量、独立参考、逐项判据和证据索引。进入复核和续跑时保留此前尝试。

- 正式核心集每个发布物独立启动 3 次。每个用例每次启动先调用 1 次、预热 2 次、稳态 10 次。报告中的 p50、p90 使用全部 30 次稳态调用作线性分位数。拒绝恢复与异常注入单独核验。
- 计时从输入已准备好到原生调用返回 CPU
  结果。任务吞吐分母是各次启动的稳态窗口之和，含调用间观测开销。峰值来自工作进程分配器，不能作为整卡峰值。参考一致性和显式无效请求数分列。零显式无效不能证明下游质量。
- `passed` 才能展示测量。`blocked` 记录缺少的条件，`failed`
  记录执行或复核错误。执行失败后，确认受管进程退出才继续其他组。无法证明清理完成时，停止后续设备工作并保存记录。应先检查进程与日志，确认安全后可换新目录启动。
- 返回码 0 表示完整通过，1 表示失败或阻塞，参数错误通常返回
  2。使用原命令的环境修复缺失条件后执行续跑。只重验已通过的组，失败组在安全时单独重跑。更换代码、运行时、已冻结的权重或计划后应另起新实验。不要手改旧结果。

```bash
bio resume --output "$OUT/run"
RAW="$OUT/run/sequence_prototypes/attempt-001/raw"
# 复核已通过的整档。通过 summary.json 确认实际使用的原件位置。
bio review --suite core --archive "$RAW" --output "$OUT/review"
bio report --output "$RAW" --destination "$OUT/rebuilt"
cmp "$RAW/summary.json" "$OUT/rebuilt/summary.json"
cmp "$RAW/report.md" "$OUT/rebuilt/report.md"
"$PY" "$B/scripts/audit_bio_core.py" "$RAW"
```

`review` 在对应受测环境进行，逐文件核对索引、复核输出张量并校验当前配置和依赖。`report`
从原件重建统计与报告，不替代完整验收。标准库脚本独立检查正式核心集的请求、启动、时间、计数及摘要，不能代替原生张量与参考张量的比较。阶段一只确认各版本可执行、可追溯、可复算。版本间的收益判断另需同版本校准与配对实验。
