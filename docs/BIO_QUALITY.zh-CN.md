# BioVLLM 离线任务有效产出

查看一个用例时，先看稳态请求数和有效
jobs/s，再读任务状态、参考通过数和核验率。原始吞吐高只能说明完成工作量大。执行完成、注册参考一致、任务输出满足已记录判据、下游质量是四件不同的事。当前模块不评估下游效果，也不修改候选发布门槛。

## 用随包示例读懂一页结果

在有 Python 3.10 或更新版本的机器上，从仅包含一个 wheel
的交付目录执行以下命令。演示不访问网络，不需要设备、模型、Scientist、私有档案或第三方推理库。使用新输出目录，避免覆盖旧证据。

```bash
python3 -m venv demo-env
demo-env/bin/python -m pip install --no-index --no-deps ./*.whl
demo-env/bin/bio-benchmark quality --demo --output example
```

用浏览器打开 `example/quality.html`，也可以阅读 `example/quality.md`。在筛选框输入 `example_invalid`，可看到参考通过，原始为 2
jobs/s，有效为 0。搜索 `example_unknown`，有效列为未知，核验率为 0%，已证实的下界为 0。后者仍可能有可用结果。清空筛选可看到正常用例 `example_valid`
有效为 2 jobs/s。三条均为合成记录。独立验收者应记录命令、耗时、定位过程及对这两类结果的解释。

## 从原件生成新报告

```bash
bio-benchmark quality --archive "$RAW" --output one
bio-benchmark quality --campaign "$CAMPAIGN" --output groups
bio-benchmark quality --history "$HISTORY" --output past
bio-benchmark quality --release "$PACKAGE" --sha256 "$TRUSTED_SHA256" --output candidate
python3 scripts/audit_bio_quality.py "$HISTORY" past/quality.json > audit.json
```

- `RAW` 指向含通过回执的原生套件目录。核对回执所列清单、请求、比较文件和引用关系。文件内自带摘要只检查一致性，可信来源仍由调用者确认。
- `CAMPAIGN` 含计划、分组摘要及原件。仅纳入最终通过的归档，保留失败和复用尝试。未通过整组不产生速率。旧单套件未记录角色时显示未知，分组计划可以确定目标与前置任务。
- `HISTORY` 使用 `bio-benchmark history --with-traces`
  输出目录，要求封存清单完整。独立脚本只用标准库，从已封存的串行历史数据核对记录、时间、判据、重名和速率。正式数值重放仍须执行原有 history 或 verify 流程。
- `PACKAGE` 是候选包，需 zstd 和已有服务验证依赖。从可信记录另取摘要。先按封存格式重建，再显示所对应版本的离线分组和独立历史。HTTP、独立专项与历史 A/B
  的统计边界沿用各自协议，均不混入有效产出。
- 以上操作只写入新目录，输出 `quality.json`、`quality.md` 和 `quality.html`。工具拒绝覆盖和写入输入目录。新套件及分组的
  `summary.json`、新分析及候选的 `matrix.json` 均含 `output_quality`，同一对象生成可读页。原生套件旧摘要与报告维持原格式，历史
  `valid_jobs_s` 仅保留旧定义，禁止当作新有效速率。

## 数据约定 bio.quality.v1

`current` 与 `history` 分开。当前指用户提供的运行版本。试跑会另行标记。每个归档记录版本、时间、组、套件和清单摘要。故障注入在 `faults` 单列。历史 `mapping`
区分现行、重复测量、旧配置，重复测量全部保留。配置键 `configuration_id` 由原套件摘要（子集使用父摘要）、profile、task 和 case
确定。归档路径、清单摘要、配置键、启动编号、请求号及相对 trace 行号共同定位观测。不要按用例名或请求号单独合并。

每个 `cases[]` 保留 `records[]` 及汇总。`all_validity` 含所有正常阶段，`validity`、`reference`、`failed` 和吞吐仅看
steady。每条记录有执行状态、参考状态、任务判定、原因和下游状态。参考失败不贡献有效工作量，执行未完成时任务判据不适用。参考结果未知且任务可能有效时也只给下界。

| 已记录证据                                             | v1 的解释                                                              | 可核验的最小单位 |
| ------------------------------------------------------ | ---------------------------------------------------------------------- | ---------------- |
| 比较指标 scientific_output_valid                       | 任一显式否决阻止有效计数。无专门规则且全部已记录布尔标记为真才通过     | job              |
| difflinker.score 的 score_defined                      | false 为未定义，缺失为未知，true 仅表示有可用评分                      | job              |
| genie.sample_ca、esmfold.full_fold                     | 分别读取 ca_geometry_v1 和 folding_structure_and_confidence 的逐项标记 | structures       |
| difflinker.scientific_files、diffsbdd.scientific_files | molecular_reconstruction 为整个请求的检查，无法据此逐个分配批内有效数  | job              |
| dynamicbind.scientific_files                           | 无松弛时使用 docking_pose_files，有松弛时使用 docking_relaxation_files | compounds        |
| 缺少任务判据、范围不匹配或样本未覆盖                   | 未知，已知失败仍保留。重复或越界索引拒绝汇总                           | 不外推           |

专门规则优先于通用的通过标记。未定义评分优先单列。样本检查出现失败时整批 job 不合格，仍在独立样本列给出有证据的数量。工作字典的 `effective_s`
是完整合格请求贡献的工作量速率，部分有效批次的可用样本吞吐另读
`effective_samples_s`。任务判据只说明档案中检查的范围，不能用来推断下游成效。抽样推断及置信区间未启用，证据不全只报已证实下界。

每次独立启动取最早稳态开始至最晚结束，窗口纳入间隔、失败、无效请求。重叠调用的活动时长按区间并集计算。跨启动累加纳秒窗口，不平均各启动速率。计时范围不同的记录不得混合。归档要求稳态请求齐全。无稳态、时钟缺失或非正时长时计算函数返回空速率和原因。缺少单位时对应单位速率为空，零工作不能填补缺值。

- `raw_jobs_s` 为完成 jobs 除以总窗口秒数。
- `effective_jobs_s` 为执行完成、参考通过且任务有效的 jobs 除以同一窗口秒数。任何可能改变分子的未知项都会使该字段为空。
- `verified_lower_jobs_s` 只计已证实有效工作。`verification_fraction` 是能判定是否计入的已完成工作量占比。无已完成工作量时为空。该比例不代表有效率。
- `active_ns`、`window_ns` 和 `gap_fraction` 记录活动时长、窗口和间隔占比。展示页按需舍入，比较使用 JSON 原值。

扩展任务前应先确认可核验单位、判据来源、否决优先级与缺失处理，同时增加正反例和历史回放。口径变化应发布新 schema，并保留旧口径重建入口。
