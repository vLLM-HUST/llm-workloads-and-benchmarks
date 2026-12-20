# SwarmEvolve 在 R11 上的程序自进化搜索

在相同搜索时间内，SwarmEvolve G4 与朴素直写进行了 15 组配对，按各组最佳程序的得分比较，**12 胜 3 平**。
这里衡量的是程序搜索质量，三个任务的分数尺度不同，分别计算提升幅度。

| 任务             | 朴素直写均分 |  G4 均分 | 相对提升 | 胜 / 平 |
| :--------------- | -----------: | -------: | -------: | ------: |
| 第二自相关不等式 |     0.967323 | 0.997108 |    3.08% |   3 / 0 |
| Helmholtz 方程   |     0.225247 | 0.385538 |   71.16% |   3 / 0 |
| Convex-14        |     0.591469 | 0.640254 |    8.25% |   6 / 3 |

![三项程序搜索任务的配对均分对比](results.png)

## 程序如何逐轮改进

朴素直写直接生成候选代码。G4 从档案中选择已有程序，让模型在隐藏状态中并行探索多种改法， 再把差异较大的分支汇总成新程序。评分器在隔离环境中运行代码，合法程序连同分数进入档案，供下一轮选择。

例如，第二自相关任务的种子 45 在第 342.55 秒得到一个 0.9568 分的候选，约 2.81 秒后， 系统选中它作为第二轮的父程序。该次搜索的最终最佳得分为 0.998051。

## 实测条件与结果解读

- 固定 R11 SDK 2026.11.26.11、Qwen3.5-35B-A3B BF16、双 Ascend 910B2、TP2、HBM 上限 96%。 每对使用相同任务和随机种子，每方热态搜索
  3,600 秒，取预算内已评分入档的最高分，保留初始程序。
- 第二自相关和 Helmholtz 使用 0.1.0.dev12+speed2，仅开启 Parent Prep，并加载任务实验补丁。 两题分别测试种子 45、46、47。Convex-14
  使用速度优化前的 dev12，每个种子重复三次。
- Helmholtz 的直写三次都未超过初始程序。G4 在种子 45、46 下得到相同的最佳程序，种子 47 使用不同代码得到同分。 同分只能说明评分相同，不能据此认定全局最优。
- Convex-14 的主要收益来自种子 46，三次提升分别为 56.12%、3.07%、22.37%。 种子 47 的 G4 前九轮轨迹相同，第十轮分叉，三次最终都与直写打平。
- **适用范围**为有独立评分器的离线程序搜索。MMLU-Pro Quick 200 中，原生直答答对 148 题，G4 答对 120 题。 另选的 56 题中，三种分支配置分别答对
  36、43、34 题，均低于直答的 47 题且耗时更长。普通问答建议保留直答。

## 逐组结果与复算

[下载 15 组得分](scores.csv)。在本目录运行以下 Python 3 代码，可从已记录的分数复算均值、胜平负及相对提升。 绝对差不超过 1e-12 记平，先对每方取均值，再计算相对变化。

```python
import csv
from statistics import mean

with open("scores.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
for task in sorted({r["task"] for r in rows}):
    pairs = [(float(r["naive"]), float(r["g4"])) for r in rows if r["task"] == task]
    a, b = map(mean, zip(*pairs))
    wins = sum(y - x > 1e-12 for x, y in pairs)
    ties = sum(abs(y - x) <= 1e-12 for x, y in pairs)
    print(task, f"{a:.6f}", f"{b:.6f}", f"{b / a - 1:.2%}", wins, ties, len(pairs) - wins - ties)
```

## 团队复现实验入口

以下链接需 MOD 仓库权限。公开得分表支持统计复算，重新评分和执行搜索还需要原始工件及设备环境。

- [安装与运行](https://github.com/vLLM-HUST/vllm-hust-swarmevolve/blob/957ddadad5e5ee416d1d1e03f355b960edb3cab6/README.md)
  和[两题的补丁、逐臂回执与复算脚本](https://github.com/vLLM-HUST/vllm-hust-swarmevolve/tree/741fbfa74cb71af47daf6a6b831e254e6c43ab66/test-evidence/mod-delivery-20261210)。
- [两题正式归档索引](https://github.com/vLLM-HUST/vllm-hust-swarmevolve/releases/download/archive/pr-19-history/mod-delivery-final-index.tar.gz)
  SHA-256 为 `6688311b6c81760073ff47b30f3fd16ac0f424b6c5fe7cdd3420c29925786bfb`。
- [Convex-14 与 Quick 200 回执](https://github.com/vLLM-HUST/vllm-hust-swarmevolve/tree/9efd7294d252fb75f88542aef9d2edcfccad18c0/test-evidence/r11-g4-dev12-20261208/final-r11-results)
  及[跨轮验收与原包校验清单](https://github.com/vLLM-HUST/vllm-hust-swarmevolve/tree/47f30b5f4d8a7c39fe84365d31557ebb016ca300/test-evidence/r11-convex14-sr)。
- [运行配置与逐种子分析](https://github.com/vLLM-HUST/vllm-hust-swarmevolve/pull/20)
  和[独立安装验收及问答筛选](https://github.com/vLLM-HUST/vllm-hust-swarmevolve/pull/21)。
