"""Standalone evidence index. No CDN or browser-side recomputation."""

import csv
from html import escape
from pathlib import Path
import os
from statistics import median
from urllib.parse import quote

from .bio_acquire import save
from .bio_measure_inputs import SIZES

STYLE = """
:root{color-scheme:light;--ink:#132f43;--line:#d4e2e4;--muted:#466174}
body{margin:auto;padding:32px 5vw 70px;max-width:1250px;background:#f6f9fa;color:var(--ink);font:15px/1.65 system-ui,sans-serif}
header{border-top:6px solid #047568;padding-top:18px}h1{font-size:30px;line-height:1.3}
h2{margin:36px 0 8px;font-size:21px}h3{font-size:16px}p,summary{color:var(--muted)}
b{font-weight:650}a{color:#00665e}code{overflow-wrap:anywhere}
.tag{background:#fff1d2;color:#764400;padding:5px 10px;border-radius:5px;font-weight:bold}
.scroll{overflow:auto;background:white;border:1px solid var(--line);border-radius:8px;margin:12px 0}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:8px 12px;border-bottom:1px solid #e4edef}th{background:#e7eff1}
th:first-child,td:first-child{text-align:left}tr:hover{background:#f0f9f7}
svg{width:100%;min-width:580px;display:block}details{margin:15px 0}summary{cursor:pointer}
@media print{body{padding:0;background:white;font-size:10px}.scroll{overflow:visible}th,td{padding:3px}}
"""
PARTS = {
    "prepare": ("输入准备", "#215380"),
    "lock": ("锁等待", "#92513b"),
    "dispatch": ("分发", "#74a9cf"),
    "worker": ("执行端", "#087c72"),
    "reply": ("回传", "#d68b21"),
    "restore": ("客户端恢复", "#875da3"),
    "to_numpy": ("转数组", "#99a554"),
    "unattributed": ("未归因", "#858e95"),
}


def table(headers, rows):
    titles = "".join(f"<th>{s}</th>" for s in headers.split())
    data = "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows
    )
    return f'<div class="scroll"><table><thead><tr>{titles}</tr></thead><tbody>{data}</tbody></table></div>'


def num(x):
    return "—" if x is None else f"{x:,.2f}"


def pct(x):
    return "—" if x is None else f"{x:+.2%}"


def timeline(rows):
    width = 790 / max(x["mean_total_ms"] for x in rows)
    pieces = []
    for i, row in enumerate(rows):
        left = 105
        y = 12 + i * 44
        pieces.append(f'<text x="10" y="{y + 20}">{row["order"]} · {row["arm"]}</text>')
        for k, (label, color) in PARTS.items():
            value = row["mean_parts_ms"][k]
            w = value * width
            pieces.append(
                f'<rect x="{left}" y="{y}" width="{w}" height="28" fill="{color}"><title>{label} {value:.5f} ms</title></rect>'
            )
            left += w
        pieces.append(
            f'<text x="{left + 8}" y="{y + 20}">{row["mean_total_ms"]:.2f}</text>'
        )
    legend = "　".join(
        f'<span style="color:{v[1]}">■ {v[0]}</span>' for v in PARTS.values()
    )
    return (
        "<p>"
        + legend
        + '</p><div class="scroll"><svg viewBox="0 0 995 190" role="img" aria-label="追踪分项平均毫秒">'
        + "".join(pieces)
        + "</svg></div>"
    )


def curve(values, label):
    cap = max(values) * 1.15
    points = []
    tags = []
    for i, (key, v) in enumerate(zip(SIZES, values, strict=True)):
        x = 96 + i * 255
        y = 160 - 120 * v / cap
        points.append(f"{x},{y}")
        tags.append(
            f'<circle cx="{x}" cy="{y}" r="5" fill="#02756c"/><text x="{x}" y="{y - 12}">{num(v)}</text><text x="{x}" y="186">{key[5:]}</text>'
        )
    return (
        f'<div class="scroll"><svg viewBox="0 0 965 200" role="img" aria-label="{label}" text-anchor="middle"><text x="20" y="23" text-anchor="start">{label}</text><path d="M50 160H930" stroke="#acbfc7"/><polyline points="{" ".join(points)}" fill="none" stroke="#02756c" stroke-width="3"/>'
        + "".join(tags)
        + "</svg></div>"
    )


def details(data, link):
    rows = []
    for x in data["launches"]:
        for r in x["rows"]:
            t = x["step"]
            a = r["timings"]["driver"]
            b = r["timings"]["outer"]
            rows.append(
                [
                    link(x["raw"]),
                    t["cohort"],
                    t["order"],
                    t["slot"],
                    r["key"],
                    num(x["cold_ms"]),
                    num(a["first_ms"]),
                    num(a["p50_ms"]),
                    num(b["p50_ms"]) if t["window"] == "full" else "—",
                    num(r["technical_jobs_s"]),
                    r["affinity"]["within"],
                    x["binding_warnings"],
                ]
            )
    return table(
        "原件 组 顺序 槽位 用例 冷启动 首次局部 常驻局部 端到端 有效jobs/s 线程在界内 绑核告警",
        rows,
    )


def diagnostics(data, link):
    rows = data["perturbation"]
    out = [
        "<h2>完整任务与追踪开销</h2><p>两对同机 A/B。正号表示 B 更快。完整任务从已解析用例重新准备到 CPU 数组可用，排除加载、下载和外部校验。局部只计 driver 调用。</p>"
    ]
    out.append(
        table(
            "组 端到端变化 局部变化 AB顺序 BA顺序",
            [
                [
                    p["cohort"],
                    pct(p["estimate"]["improvement"]),
                    pct(p["driver"]["improvement"]),
                    *[pct(p["estimate"]["by_order"][k]) for k in ("AB", "BA")],
                ]
                for p in data["pairs"]
                if p["kind"] == "AB"
            ],
        )
    )
    if rows:
        out += [
            "<p>下图按稳态分项均值展示，单位为毫秒。回传包含传输及协议开销。执行端计时覆盖整个 worker 方法，不能直接视作 NPU 内核时间。未归因合计两段客户端间隙，统一置于末尾。</p>",
            timeline(rows),
        ]
        out.append(
            table(
                "顺序·槽位 " + " ".join(n for n, _ in PARTS.values()),
                [
                    [
                        r["order"] + " · " + r["arm"],
                        *[f"{r['mean_parts_ms'][k]:.5f}" for k in PARTS],
                    ]
                    for r in rows
                ],
            )
        )
        out += [
            "<p>扰动按相同版本和顺序的追踪 P50 除以无追踪 P50 再减一。两次启动也有自然波动。</p>",
            table(
                "顺序·版本 控制 追踪 控制ms 追踪ms 观测扰动",
                [
                    [
                        r["order"] + " · " + r["arm"],
                        link(r["control"]),
                        link(r["trace"]),
                        num(r["control_ms"]),
                        num(r["trace_ms"]),
                        pct(r["relative_overhead"]),
                    ]
                    for r in rows
                ],
            ),
        ]
    return "".join(out)


def scaling(data, link):
    scans = [x for x in data["launches"] if x["step"]["group"] == "scale"]
    groups = [sorted(x["rows"], key=lambda r: SIZES.index(r["key"])) for x in scans]
    out = [
        "<h2>规模扫描与独立复测</h2><p>横轴为输入长度，等距列出四档。曲线取正序与逆序两次启动的中位数，第三次独立确认单列。峰值取重置后的 NPU 分配器读数，RSS 为结束快照。</p>"
    ]
    for title, fn in (
        ("常驻 P50 · ms", lambda r: r["p50_ms"]),
        ("技术有效吞吐 · jobs/s", lambda r: r["technical_jobs_s"]),
        ("分配峰值 · MiB", lambda r: r["memory"]["peak_allocated_bytes"] / 2**20),
    ):
        out.append(
            curve(
                [
                    median(fn(r) for r in group)
                    for group in zip(*groups[:2], strict=True)
                ],
                title,
            )
        )
    rows = []
    for name, x, g in zip(("正序", "逆序", "独立确认"), scans, groups, strict=True):
        for r in g:
            m = r["memory"]
            rows.append(
                [
                    name,
                    link(x["raw"]),
                    r["key"][5:],
                    r["inputs"]["work"]["input_tokens"],
                    num(r["p50_ms"]),
                    num(r["technical_jobs_s"]),
                    *[
                        num(m[k] / 2**20)
                        for k in (
                            "peak_allocated_bytes",
                            "peak_reserved_bytes",
                            "rss_bytes",
                        )
                    ],
                ]
            )
    out.append(
        table(
            "启动 原件 长度 token P50(ms) 有效jobs/s 分配峰值MiB 预留峰值MiB 结束RSS(MiB)",
            rows,
        )
    )
    out.append(
        "<p>三次均在 1024 token 成功，1025 token 由客户端上下文校验拒绝。该边界不代表显存极限。</p>"
    )
    return "".join(out)


def precision(data):
    rows = []
    for p in data["pairs"]:
        b = p["budget"]
        if b is None:
            continue
        est = p["estimate"]
        sim = b["simulation"]
        rows.append(
            [
                p["key"],
                p["cohort"],
                b["pairs"],
                pct(est["improvement"]),
                *[pct(est["by_order"][k]) for k in ("AB", "BA")],
                " 至 ".join(map(pct, est["ci95"])) if est.get("ci95") else "—",
                f"{b['mde_reduction']:.1%}",
                b["pairs_for_reduction"],
                b["pairs_for_increase"],
                f"{sim['coverage']:.1%}" if sim else "—",
            ]
        )
    return (
        "<h2>同版校准与启动预算</h2><p>两槽均运行 A。百分比为 1 − B/A，按启动对取对数均值。natural 为默认范围，locality 仅限制 CPU。区间基于顺序分层重采样，每层少于两对时不估计。预算为近似规划值，覆盖率为零假设模拟值。</p>"
        + table(
            "用例 对照 启动对 差异 AB BA 95%区间 最小可辨降幅 5%降幅所需对 5%升幅所需对 覆盖率",
            rows,
        )
    )


def emit(data, raw, dest):
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / "review.json", data)
    base = quote(os.path.relpath(raw, dest))

    def link(name):
        return f'<a href="{escape(base)}/{name}/start.json">{name}</a>'

    rows = data["launches"]
    n = sum(r["calls"] for x in rows for r in x["rows"])
    title = "全量测量" if data["scope"] == "full" else "异机复跑"
    out = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>R4 · {title}</title><style>{STYLE}</style><body>",
        f'<header><b>BioVLLM　/　R4　/　{escape(data["host"]["model"])}</b><h1>{title}　<span class="tag">仅作探索</span></h1></header>',
        f"<p>{len(rows)} 次独立启动 · {n} 次计时调用 · 绑核告警 {sum(x['binding_warnings'] for x in rows)} 次 · 清理告警 {sum(x['cleanup_warnings'] for x in rows)} 次</p>",
        "<p>技术有效吞吐仅统计通过已登记数值检查的稳态作业。分母为同一启动同一用例首个稳态开始至最后一次完成。下游有效性未知，未作发布判定。</p>",
        f'<p><a href="review.json">计算明细</a>　<a href="calls.csv">逐调用时钟</a>　<a href="{base}/plan.json">冻结计划</a>　<a href="{base}/receipt.json">原件回执</a></p>',
    ]
    if data["scope"] == "full":
        out.append(precision(data))
    out.append(diagnostics(data, link))
    if data["scope"] == "full":
        out.append(scaling(data, link))
    out += [
        "<h2>启动明细与原始时钟</h2><p>时间单位为 ms。冷启动从控制器发起进程至运行时就绪。首次和热态按用例记录，同一启动的后续用例共享运行时。点击启动编号查看原件。</p>",
        details(data, link),
        "</body></html>",
    ]
    (dest / "index.html").write_text("".join(out))
    with (dest / "calls.csv").open("w", newline="") as f:
        clocks = [
            "begin",
            "ready",
            "done",
            "end",
            "wait_start",
            "acquired",
            "sent",
            "worker_start",
            "worker_end",
            "received",
        ]
        writer = csv.writer(f)
        writer.writerow(["raw", "case", "phase", "index", *[k + "_ns" for k in clocks]])
        from .bio_registry import read_document

        for x in rows:
            for item in read_document(Path(raw) / x["raw"] / "start.json")["items"]:
                for e in item["events"]:
                    writer.writerow(
                        [
                            x["raw"],
                            item["key"],
                            e["phase"],
                            e["index"],
                            *[(e | e["trace"]).get(k) for k in clocks],
                        ]
                    )
