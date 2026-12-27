# 9B C24 窄图分块与 RIDE 调度联动收尾

保留原版。联动三轮分别少答对 3、3、0 次，截断分别增加 4、5、3 次。单独调整调度也未降低截断。本次没有引擎默认值、生产限流或 MOD 变更，不支持升级发布。

## 同一组 200 题重复三轮

| 组别     | 各轮答对        | 答对合计  | 各轮截断     | 截断率 | 输出 token/s |
| -------- | --------------- | --------- | ------------ | ------ | ------------ |
| A 原版   | 153 / 155 / 151 | 459 / 600 | 23 / 21 / 26 | 11.67% | 1648.0       |
| R 仅调度 | 154 / 155 / 152 | 461 / 600 | 24 / 21 / 26 | 11.83% | 1581.0       |
| G 仅窄图 | 150 / 156 / 149 | 455 / 600 | 27 / 23 / 29 | 13.17% | 1617.0       |
| J 联动   | 150 / 152 / 151 | 453 / 600 | 27 / 26 / 29 | 13.67% | 1628.1       |

每组共 600 次作答，独立题目只有 200 道。R11 v2026.11.26.11 的 9B mixed3072 配置，双 910B2，TP2、MTP2、BF16，固定题序与 8192
输出上限。对照和实验均经过相同 FIFO 代理，等待从排队前计时。以流式原文核验思考段外的末尾选择，截断或缺失答案计错。吞吐为三轮实际输出 token
总和除以三轮全卷耗时之和，受生成长度影响。联动比原版低 1.21%，各轮方向不一致。

执行顺序为 ARGJ、JGRA、RAJG。每轮重建两组服务，A/R 共用原版进程，G/J 共用窄图进程。G/J 仅在宽度 3、6、12、24、40、48 开启 GDN 并行分块并记录重放。R/J
将首批预填充额度从 24 调为 16，首段有效输出到达后逐步放行，总并发仍为 24。六次 R/J 全卷中，只有按到达顺序第 17 至 24 个请求在限流层等待超过 10 毫秒。A/G
没有这样的等待。该策略主要影响首批请求，未证明持续解码有收益。只验证了 SDK 实验路径，未变更独立限流服务或 Ray 部署。

## 重复转错与边界

07275 在全卷中原版依次为答对、截断、答对，R 和 G 各三次截断，联动依次为截断、答对、答错。另做的轮换同批探针中，联动三次均答对。11546 原版两对一错，窄图一对两错。01065 和
01250 在原版也各截断一次。可见原版本身有波动，现有证据无法排除改动造成的额外损失。探针每组每轮 24 题，包含九道跟踪题，单独记录。

按收尾要求在第三轮完成后停止。三轮均成功退出并留下双卡空闲回执。第四轮在防覆盖检查处停止，后续逐层检查未启动，两条外层队列返回 1。保留原计划和中止标记，未推断逐层因果或完整验收达标。

[逐轮结果和九题明细](joint36.json)由[引擎核验脚本](https://github.com/vLLM-HUST/vllm-hust-engine/pull/128)配合[限流记录核验器](https://github.com/vLLM-HUST/request-throttling-controller/pull/22)复算。原始输入和回复保存在受控归档。

## 官网开发复测数据

[官网数据](../../website-publication/data/r11-c24-screen-v1.json)从[固定提交的逐轮记录](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/blob/7b5f8359ce10b1584b60cac53b61d9bce9314ddd/reports/r11-isolated-1226/joint36.json)提取。仅纳入
full 全卷，排除 probe，保留三轮顺序、完成数、截断、输出量、墙钟、时延与摘要。四组均按答对数和截断数分别除以完整作答次数。开发复测不更新正式版成绩。可从仓库根目录运行下列核验。

```python
import hashlib
import json
from pathlib import Path

data = json.loads(Path("website-publication/data/r11-c24-screen-v1.json").read_bytes())
source = Path(data["source"]["path"]).read_bytes().replace(b"\r\n", b"\n")
assert hashlib.sha256(source).hexdigest() == data["source"]["sha256"]
original = json.loads(source)
assert original["release_authorized"] is data["release_authorized"] is False
assert len(data["rounds"]) == original["completed"] == 3
for run, ref in zip(data["rounds"], original["rounds"], strict=True):
    assert run["order"] == ref["order"]
    assert set(run["arms"]) == set("ARGJ")
    for name, row in run["arms"].items():
        assert row == {k: ref["full"][name][k] for k in row}
for name in "ARGJ":
    rows = [run["arms"][name] for run in data["rounds"]]
    print(name, sum(r["correct"] for r in rows), sum(r["length"] for r in rows),
          sum(r["tokens"] for r in rows) / sum(r["seconds"] for r in rows))
```
