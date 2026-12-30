# U3 合批时有多少图像位置被重复投影？

[单卡验收记录](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/issues/893#issuecomment-8120942087)中，输出优化版并发
4 的每个引导分支执行了 449 次前向。其中 167 次合并了多个请求，**这 167 次对每张图都投影了完整的 1,024 个位置**。单请求路径已经能跳过填好的位置。

建议先验证同一步请求的选位，再考虑跨步填充。前者在并发 4 的轨迹上可少投影 8.37% 的行，后者合计可少投影 16.72%。这是固定原批次的静态估算。Transformer
主干仍处理整段输入，额外的索引、填充和搬运都有成本，整图耗时需要另测。

## 从一次前向理解三种方案

图像生成分八步。每步开始时，单请求实际投影的位置数依次为 1024、1004、945、850、722、567、390、198。第 7 步（从 0 计）还剩 198
个待填位置。若两张图都走到这一步，只需各自按原顺序选出 198 个位置。每张图的索引可以不同。

若一张处在第 6 步、另一张处在第 7 步，当前每分支投影 2 × 1024 行。三种方案相互包含，收益不能相加。

| 方案           | 这次的行数 | 如何处理                                                       |
| -------------- | ---------: | -------------------------------------------------------------- |
| A 同步选位     |       2048 | 不同步则回退原计算                                             |
| B 批内补齐     |        780 | 以 390 为批内宽度，第二行多出的 192 个位置排除在采样与写回之外 |
| C 理想紧凑投影 |        588 | 仅计两张图所需位置之和，用作行数下界                           |

| 轨迹 | 多请求前向中不同步次数 | 实际投影行 |        A 可省 |         B 可省 |          C 可省 |
| ---- | ---------------------: | ---------: | ------------: | -------------: | --------------: |
| out4 |               95 / 167 |     565816 | 47334 (8.37%) | 94616 (16.72%) | 109816 (19.41%) |
| out8 |               78 / 162 |     564432 | 51078 (9.05%) | 80284 (14.22%) | 108432 (19.21%) |

## 口径和复算

沿用原记录的 910B2、U3 step 2100、512²、BF16、8 步、CFG 4、seed 42、RTC 4、Serve 4、Omni 4。out4 和 out8 分别为客户端并发 4 和
8，每 16 秒到达 8 条请求。两组原始到达 P95 为 17.365 和 17.524 秒。两组与串行参考的 RGB 分别匹配 31 和 25
张，均不足以证明等质量。此处复核历史轨迹，未重新运行模型。

[groups.csv](groups.csv) 来自 U3_BATCH 的 logits_shape。按请求 ID 排除两个预热请求，核对 FULL 和 UNCONDITIONAL
的行、步号、形状配对后只计一个分支。两分支总行数翻倍，比例不变。按批量、排序后的步号、每请求投影行数聚合，移除内部 ID。每个请求在每步各贡献一行批成员。out1 提供单请求参考曲线，outburst
和 soak 是相同优化的串行突发与长稳对照，orig4 是全投影基准。下方脚本在本目录使用 Python 3 复算。

```python
import csv
from collections import Counter

with open("groups.csv", encoding="utf-8") as f:
    groups = list(csv.DictReader(f))

width = {int(r["steps"]): int(r["projected_per_row"])
         for r in groups if r["arm"] == "out1"}
assert set(width) == set(range(8))
for arm in ("out4", "out8"):
    seen = Counter()
    actual = same = padded = compact = multi = mixed = 0
    for r in groups:
        if r["arm"] != arm:
            continue
        steps = list(map(int, r["steps"].split("/")))
        n = int(r["batch"])
        h = int(r["projected_per_row"])
        k = int(r["calls_per_branch"])
        assert len(steps) == n and h == (1024 if n > 1 else width[steps[0]])
        for step in steps:
            seen[step] += k
        need = [width[s] for s in steps]
        actual += k * n * h
        if n > 1:
            multi += k
        if len(set(steps)) == 1:
            same += k * n * (h - need[0])
        else:
            mixed += k
        padded += k * n * (h - max(need))
        compact += k * (n * h - sum(need))
    assert seen == Counter({i: 80 for i in range(8)})
    print(arm, mixed, multi, actual, same, padded, compact)
```

## 下一轮验收建议

先重放相同成员、步号、行顺序的批次，校验逐步写回与对应合批原版的 RGB。再单独报告与串行参考的差异。改变矩阵形状可能影响 BF16
舍入，即使索引正确也要逐步核对。保持分支、请求状态及采样各自独立，非适用形状回退。最后按原到达轨迹交叉复测，比较含等待 P95、10 秒内完成数、显存及失败。新增选位耗时抵消收益时保留原路径。

补充复算见 [U3 请求的 10 秒预算](deadlines.md)。

另见 [固定形状下的逐步设备成本](step-cost.md)。
