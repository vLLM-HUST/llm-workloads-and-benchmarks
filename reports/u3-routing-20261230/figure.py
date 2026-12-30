import csv
import sys
from pathlib import Path

d = Path(sys.argv[1])
data = list(csv.DictReader((d / "summary.csv").open()))
s = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="940" height="375" viewBox="0 0 940 375"><rect width="940" height="375" fill="#f7fafc"/><g font-family="system-ui,sans-serif" fill="#1c3446">'
]


def label(x, y, t, size=14):
    s.append(f'<text x="{x}" y="{y}" font-size="{size}">{t}</text>')


label(22, 34, "八卡推理  /  从计划到达到结果回执的 P95（秒）", 21)
label(210, 76, "持续流", 18)
label(577, 76, "突发流", 18)
for j, r in enumerate(data):
    x = 210 + 367 * (j // 5)
    y = 97 + j % 5 * 46
    v = float(r["p95"]) / 1000
    if j < 5:
        label(
            23,
            y + 19,
            [
                "轮询 · 4",
                "两随机候选 · 4",
                "全量最短队列 · 4",
                "全量最短队列 · 2",
                "全量最短队列 · 1",
            ][j],
            16,
        )
    color = "#ba541d" if j % 5 == 1 else "#13776b"
    s.append(
        f'<rect x="{x}" y="{y}" width="{50 * v}" height="25" rx="3" fill="{color}"/>'
    )
    label(x + 50 * v + 6, y + 18, f"{v:.3f}")
label(
    22,
    350,
    "数字表示每副本最大绑定深度。每种组合 2 波 × 64 条，含公共队列等待。测量范围为单机独立控制器。",
)
(d / "p95.svg").write_text("".join(s) + "</g></svg>\n")
