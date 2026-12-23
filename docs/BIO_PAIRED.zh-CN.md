# 单卡离线跨版本比较

另见[多文件变更的选测预览与探索性统计](BIO_TRIAL.zh-CN.md)。

本入口用于第一版 5 个核心用例。控制进程读取两个独立的 Scientist、vLLM 和 Benchmark 安装。两侧共用只读资产、同一块空闲 Ascend
卡和同一套注册契约。引擎以各自的解释器运行，评测器版本在两侧保持相同。控制端可以独立升级。旧版 `run`、`verify` 和单档 `report --output` 继续可用。

## 准备

每个环境的根目录必须包含 scientist、benchmark、core 和 plugin 四个源码副本。使用各自的虚拟环境安装 Benchmark、引擎和插件，关闭系统及用户 Python
包继承，按受测版本安装引擎适配文件。Scientist 的 .local/models、.local/upstream、.local/acceptance
指向同一组只读资源。验收包内的安装脚本可重建本次布局。控制环境需要本版 Benchmark、共同的 Scientist 评测器和完整复核依赖。

使用各自的绝对路径和完整提交号写入 aa.json。两臂均使用同一基线。按任务确定门槛，以下为首版验收取值。当前仅允许修改一个已在来源清单和安装清单登记的引擎文件。使用候选时保持其他配置相同，更新 B
的 head、change 和 hypothesis。

```json
{
  "arms": {
    "A": {"root": "/work/a", "venv": "/work/env-a", "head": "<基线提交>"},
    "B": {"root": "/work/b", "venv": "/work/env-b", "head": "<基线提交>"}
  },
  "change": null,
  "gain": 0.05,
  "regression": 0.05,
  "hypothesis": "同版本校准",
  "design": "先校准 4 对。主指标对数比标准差大于 0.05 时正式运行 8 对，其他情况 6 对。",
  "measurement": "每例首次 1 次、预热 2 次、稳态 10 次。主指标为稳态延迟 p50。",
  "decision": "整对重采样，按区间和保护项判定。",
  "isolation": "单卡分时交替，独立进程，固定工作量和输出。"
}
```

## 执行

下例的程序在控制环境运行。输出目录必须新建。启动前检查可用存储，每个启动对在本次配置下约需 100 MiB
原件，另计两个安装环境、源码和缓存。与其他任务协调独占设备。运行器检查设备空闲和进程退出，不能替代主机的资源调度。

```bash
bio-benchmark calibrate --config aa.json --experiment "$OUT/aa"
# 核对校准结果。只在 B 安装单项改动，更新 ab.json。
bio-benchmark qualify --config ab.json --experiment "$OUT/qualification"
bio-benchmark compare --config ab.json --experiment "$OUT/formal" \
  --calibration "$OUT/aa" --qualification "$OUT/qualification"
```

`qualify` 对每个版本的 5 个用例各启动一次，作为正式测量前的协议核验。套件沿用注册表要求的至少 3 次启动字段，只有第一轮在这一独立预跑中执行，计划明确记录 1
对。预跑和校准都不进入正式样本。正式实验用同一环境重放两个前置实验，检查固定输入、引擎、评估器、资产、运行时、设备和比较条件，校验候选的源码差异。每轮按 AB 或 BA
串行执行。每臂依次启动两个独立引擎，分别调用原始参考实现。每个用例的首次、预热、稳态和恢复调用均保留。

每次实验启动前写入 plan.json 和 freeze.json。每次尝试写入独立目录，保留原始张量、请求、参考、日志、命令和设备采样。结果封存于
sealed.json，其摘要用于交接和损坏检查。需要外部可信的摘要或签名才能防止整包被替换。不要手动修改任何归档。

工作进程没有完全退出时停止执行。确认清理完成且设备空闲后，对未封存、已冻结的实验使用相同参数，并提供
`--resume --destination 新报告目录`。已完成的配对核对摘要后复用，未完成的配对重新采集双方。变更协议、候选或依赖后使用新目录。运行失败可查报告目录的 failure.json
和原件目录内的 status.json。已封存实验只允许离线复核，出现质量失败、证据损坏或不可比较的情况不会发布性能收益。

## 复算与解读

```bash
bio-benchmark analyze --experiment "$OUT/formal" --destination "$OUT/review"
bio-benchmark report --experiment "$OUT/formal" --destination "$OUT/rebuilt"
python3 -I -S scripts/audit_bio_compare.py "$OUT/formal" "$OUT/rebuilt"
```

报告目录默认为实验目录名加 `-report`。summary.json 保存每次启动、原件相对路径、请求数、参考判据、配对顺序、时间窗口和设备采样。matrix.json 为 5
行用例矩阵，conclusion.md 为结论页。分析需加载固定 Scientist 参考代码重新核验各请求张量。标准库脚本使用 Python 3.12
独立复算时间、计数、分位数、置信区间和判定，并核对已登记的张量摘要。

ESM2 混合四条输入为主用例。短、长编码为保护项，ProGen2
短、长生成是额外保护项和跨路径对照。若实际变更同时影响生成路径，应另行选择独立对照，此协议无法支持该归因。延迟从已准备输入至完整输出返回
CPU。吞吐的分母为首个稳态请求起点至最后一个稳态请求终点，包含调用间观察开销。一批四条输入计一次调用、四条序列。进程启动到首个请求的时间含导入和准备，另列引擎构造时长。设备占用按 npu-smi
进程存在情况近邻估计，不能作为内核利用率。

每次启动计算稳态中位数。配对延迟比取 A/B，调用吞吐比取 B/A，按对取几何平均。正式判定只用延迟比。在固定种子 1729 下整对有放回重采样 20,000 次，取线性插值的 2.5% 和
97.5% 分位数。区间下界严格超过 1 + gain 判改善，上界严格低于 1 − regression
判退化，完全处于容忍带内判可接受，其余为证据不足。区间针对单个用例，未作多重比较校正。组内的连续请求不作为独立启动。预算为 6 或 8 对，不承诺达到指定检验功效。

只有主用例改善、保护项可接受或改善，且无校准偏移、明显顺序反向或未分类采样时，报告才给出限于该协议的正面建议。即使结果满足参考契约，仍需单独验证下游质量。性能变化的原因需要额外证据。该比较没有自动合并或发布权限。
