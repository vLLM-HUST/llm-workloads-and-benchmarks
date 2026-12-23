"""Generate both formats from the same sections. No release-specific constants."""

from collections import defaultdict
from html import escape
from statistics import median

from .views import FILTER, STYLE, plot


def cell(v):
    return "—" if v is None else str(v)


def fmt(v, unit=1):
    return "—" if v is None else f"{v / unit:.3f}"


def mb(v):
    return fmt(v, 2**20)


class Report:
    def __init__(self):
        self.sections = []
        self.markdown = ["# BioVLLM 离线性能分析"]
        self.nav = []

    def section(self, title):
        key = f"s{len(self.nav)}"
        self.nav.append(f'<a href="#{key}">{escape(title)}</a>')
        self.sections.append(f'<h2 id="{key}">{escape(title)}</h2>')
        self.markdown.append("## " + escape(title))

    def text(self, value):
        self.markdown.append(escape(value))
        self.sections.append("<p>" + escape(value) + "</p>")

    def table(self, header, rows, history=False):
        head = header.split("|")
        rows = list(rows)
        if not rows:
            return

        def md(row):
            return (
                "| "
                + " | ".join(
                    escape(cell(v)).replace("|", "&#124;").replace("\n", " ")
                    for v in row
                )
                + " |"
            )

        self.markdown.append(
            "\n".join([md(head), md(["---"] * len(head)), *(md(r) for r in rows)])
        )

        def html(row, tag):
            return (
                "<tr>"
                + "".join(f"<{tag}>{escape(cell(v))}</{tag}>" for v in row)
                + "</tr>"
            )

        attr = ""
        if history:
            attr = ' id="archives"'
            self.sections.append(f"""<label>检索 <input type="search" id="query" placeholder="用例、模型、档案"></label>
<select id="filter" aria-label="记录类型"><option value="">全部记录</option><option>当前复测</option><option>有无效输出</option><option>重复测量</option><option>旧套件</option><option>间隔超过 25%</option></select> <span id="counter" aria-live="polite">{len(rows)} 行</span>""")
        self.sections.append(
            f'<div class="wrap"><table{attr}><thead>{html(head, "th")}</thead><tbody>{"".join(html(r, "td") for r in rows)}</tbody></table></div>'
        )

    def finish(self, *, title="BioVLLM 离线性能分析", heading="离线性能与成本"):
        html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{escape(title)}</title>{STYLE}
<header><div><p>BioVLLM　/　Offline benchmark</p><h1>{escape(heading)}</h1><nav>{"".join(self.nav)}</nav></div></header><main>{"".join(self.sections)}</main>"""
        return "\n\n".join(self.markdown) + "\n", html + (
            FILTER if 'id="archives"' in html else ""
        ) + "</html>\n"


def campaign(out, core):
    rows = core["cases"]
    targets = sum(r["role"] == "target" for r in rows)
    out.section("核心集与成本")
    out.text(
        f"{targets} 个目标及 {len(rows) - targets} 个前置。{core['counts']['recoveries']} 次拒绝恢复，{core['counts']['faults']} 次预期异常收尾。延迟从已准备输入至 CPU 结果，吞吐保留稳态间隔。峰值来自每次完整采集的工作进程内存。"
    )
    out.table(
        "组 / 用例|角色|稳态|p50 ms|p90 ms|工作量/s|调用 s|窗口 s|分配峰值 MiB|预留峰值 MiB|RSS MiB|输出张量 B/调用",
        [
            [
                r["group"] + " / " + r["case"],
                "目标" if r["role"] == "target" else "前置",
                r["steady"],
                fmt(r["p50_ms"]),
                fmt(r["p90_ms"]),
                ", ".join(
                    f"{k} {v:.2f}" for k, v in r["rates_per_second"].items() if v
                ),
                fmt(r["active_s"]),
                fmt(r["window_s"]),
                mb(r["peak_allocated_bytes"]),
                mb(r["peak_reserved_bytes"]),
                mb(r["worker_rss_max_bytes"]),
                fmt(r["tensor_output_bytes_per_job"]),
            ]
            for r in rows
        ],
    )
    out.table(
        "用例|引擎构造 ms|引擎首调 ms|用例首调 ms|预热 ms|启动 p50 ms",
        [
            [
                r["case"],
                fmt(median(t["engine_construct_ms"] for t in r["runs"])),
                fmt(median(t["engine_first_ms"] for t in r["runs"])),
                fmt(median(t["case_first_ms"] for t in r["runs"])),
                " / ".join(
                    fmt(median(x))
                    for x in zip(*(t["warm_ms"] for t in r["runs"]), strict=True)
                ),
                " / ".join(fmt(t["p50_ms"]) for t in r["runs"]),
            ]
            for r in rows
        ],
    )
    for r in rows:
        if "raw_counts" in r:
            v = r["raw_counts"]
            out.text(
                f"{r['case']} 从原始输入计时。窗口 {v['window_s']:.5f} s，准备 {v['prepare_s']:.5f} s，调用 {v['call_s']:.5f} s，其余间隔 {v['gap_s']:.5f} s。完整吞吐 "
                + ", ".join(
                    f"{k} {x:.2f}/s" for k, x in v["rates_per_second"].items() if x
                )
            )
    for x in core["recoveries"]:
        out.text(
            f"{x['before']} → {x['after']}，相同输入逐启动后测 / 前测延迟比的几何平均为 {x['after_over_before']:.4f}。不能排除顺序影响或推断长期泄漏。"
        )
        out.table(
            "启动|前 ms|后 ms|分配变化 MiB|预留变化 MiB|后测稳态增量 MiB",
            [
                [
                    t["start"],
                    fmt(t["before_ms"]),
                    fmt(t["after_ms"]),
                    mb(t["allocated_end_delta_bytes"]),
                    mb(t["reserved_end_delta_bytes"]),
                    mb(t["after_steady_growth_bytes"]),
                ]
                for t in x["starts"]
            ],
        )


def stability(out, s):
    out.text(
        "A/B 为相同版本。按整对启动重采样，区间和可检测降幅限于预算诊断。采集顺序会影响耗时，未扣除估算开销。"
    )
    rows = s["matrix"]
    out.table(
        "用例|启动对|A/B|95% 区间|AB / BA|规划可测降幅|首调/稳态|后半/前半|完整/轻量区块|复核",
        [
            [
                r["case"],
                e["pairs"],
                fmt(e["ratio"]),
                " – ".join(map(fmt, e["ci95"])),
                fmt(e["AB"]) + " / " + fmt(e["BA"]),
                ", ".join(
                    f"{k}对 {v:.1%}" for k, v in r["planned_min_reduction"].items()
                ),
                fmt(r["first_over_steady"]),
                fmt(r["late_over_early"]),
                fmt(r["observed_full_over_light"]),
                "需复核" if r["needs_review"] else "符合诊断带",
            ]
            for r in rows
            for e in [r["aa"]]
        ],
    )
    out.table(
        "用例|启动|顺序|臂|完整 ms|轻量 ms|温度 °C|频率 MHz|主机负载|采样数",
        [
            [
                r["case"],
                v["launch"],
                v["order"],
                v["arm"],
                fmt(v["ms"]),
                fmt(v["light_ms"]),
                *(
                    fmt((v["sensors"][key] or {}).get("median"))
                    for key in ("temperature_c", "freq_mhz", "host_load1")
                ),
                v["sensors"]["count"],
            ]
            for r in rows
            for v in r["launches"]
        ],
    )


def curves(out, s):
    groups = defaultdict(list)
    for r in s["matrix"]:
        groups[r["family"]].append(r)
    out.text(
        "固定合成输入。逐条总窗口 / 批量窗口大于 1 表示合批用时更短。理论空位仅表示补齐上界。上下文和批量探测不代表设备内存极限。"
    )
    for family, subset in groups.items():
        lengths = [r for r in subset if r["role"] == "length"]
        if lengths:
            out.text(f"{family} 单条输入随长度变化，横轴为输入长度。折线仅连接实测点。")
            generated = any(r["output_tokens_per_call"] for r in lengths)
            out.sections.append('<div class="grid">')
            for k, label, div in [
                ("p50_ms", "调用 p50 · ms", 1),
                ("sequences_s", "序列 / 秒", 1),
                (
                    "generated_tokens_s" if generated else "residues_s",
                    "生成 token / 秒" if generated else "输入单位 / 秒",
                    1,
                ),
                ("peak_allocated_bytes", "分配峰值 · MiB", 2**20),
            ]:
                out.sections.append(
                    plot(lengths, k, label, "#05776a", escape(family), div)
                )
            out.sections.append("</div>")
        out.table(
            "用例|输入量|各启动 p50 ms|p90 ms|序列/s|输出 token/s|理论空位|峰值 MiB|批量倍率|逐启动倍率|方向",
            [
                [
                    r["case"],
                    r["inputs_per_call"],
                    " / ".join(map(fmt, r["medians_ms"])),
                    fmt(r["p90_ms"]),
                    fmt(r["sequences_s"]),
                    fmt(r["generated_tokens_s"]),
                    r["padded_slots_upper_bound_per_call"],
                    mb(r["peak_allocated_bytes"]),
                    fmt(r.get("single_over_batch")),
                    " / ".join(map(fmt, r.get("by_launch", []))),
                    {
                        "batch_lower_time_all_starts": "均更快",
                        "batch_higher_time_all_starts": "均更慢",
                        "mixed": "方向不一致",
                    }.get(r.get("direction")),
                ]
                for r in subset
            ],
        )
    out.table(
        "引擎|启动|拒绝层|上限|探测值|恢复 ms",
        [
            [
                p["family"],
                p["trace"],
                p["layer"],
                p["limit"],
                p["attempted"],
                fmt(p["recovery_ms"]),
            ]
            for p in s["boundary"]
        ],
    )


def history(out, h, quality=None):
    c = h["counts"]
    out.section("历史与溯源")
    gate = "旧版参考指标显式无效" if quality is not None else "显式无效"
    out.text(
        f"{c['archives']} 份档案，{c['rows']} 行，{c['current']} 个现行配置，{c['invalid']} 条{gate}。保留原版本性能，复测链接仅匹配相同的解析输入。专项跨口径不相除。"
    )
    out.table(
        "专项|用例|范围内可比|原协议耗时变化|依据",
        [
            [
                v["stage"],
                v["case"],
                "是" if v["comparable_within"] else "否",
                f"{v['paired_change_pct']:+.2f}%" if "paired_change_pct" in v else None,
                v["reason"],
            ]
            for v in h["special"]["items"]
        ],
    )
    out.table(
        "启动时间|运行|结果|证据",
        [[r["start"], r["run"], r["status"], r["trace"]] for r in h["timeline"]],
    )
    rows = []
    from ..bio_quality_report import speed

    effective = {
        c["historical_id"]: c
        for e in (quality or {}).get("history", [])
        for c in e["cases"]
    }
    for r in h["timings"]:
        invalid = (
            len(r["invalid_ids"])
            if quality is None
            else effective[r["id"]]["all_validity"].get("invalid", 0)
        )
        flags = [
            label
            for condition, label in [
                (r["target_retested"], "当前复测"),
                (r["mapping"] == "repeat", "重复测量"),
                (r["mapping"] == "superseded", "旧套件"),
                (invalid, "有无效输出"),
                (r["gap_share"] > 0.25, "间隔超过 25%"),
            ]
            if condition
        ]
        rows.append(
            [
                r["case"],
                r["profile"],
                " · ".join(flags) or "历史",
                fmt(r["p50_ms"]),
                fmt(r["valid_jobs_s"])
                if quality is None
                else speed(effective[r["id"]]["effective_jobs_s"]),
                invalid,
                r["archive"],
                r["request_files"][0],
            ]
        )
    out.table("用例|发布物|标记|p50 ms|有效调用/s|无效|档案|首个请求文件", rows, True)


def findings(out, m):
    """Use within-study comparisons only. Never upgrade a descriptive ratio to an A/B verdict."""
    for name, study in m["studies"].items():
        records = study["matrix"]
        if study["mode"] == "stability":
            noisy = [row["case"] for row in records if row["needs_review"]]
            if noisy:
                out.text(
                    f"{name} 中 {len(noisy)} / {len(records)} 项波动需复核。"
                    + "、".join(noisy)
                    + " 暂不宜用来判断小幅性能变化。"
                )
        else:
            batches = [row for row in records if row["role"] == "batch"]
            for family in sorted({r["family"] for r in batches}):
                points = [r for r in batches if r["family"] == family]
                uniform = [r for r in points if min(r["by_launch"]) > 1]
                mixed = [r["case"] for r in points if r["direction"] == "mixed"]
                message = f"{name} · {family} 有 {len(uniform)} / {len(points)} 档合批在每次启动中均缩短窗口。"
                if uniform:
                    best = max(uniform, key=lambda r: r["single_over_batch"])
                    message += f"其中 {best['case']} 的逐条 / 批量倍率最高，几何平均 {best['single_over_batch']:.3f}。"
                if mixed:
                    message += "、".join(mixed) + " 方向不一致。"
                out.text(message)
    if m["core"]:
        worst = max(m["core"]["cases"], key=lambda r: r["gap_fraction"])
        out.text(
            f"核心集中 {worst['case']} 的调用间隔占比最高，为 {worst['gap_fraction']:.1%}。该部分已计入窗口吞吐。"
        )


def render(m):
    out = Report()
    live = m["live"]
    if live:
        example = m["core"] or next(iter(m["studies"].values()))
        out.text(
            f"Scientist {example['scientist']} · Benchmark {example['benchmark']} · 设备 {' / '.join(map(str, example['device']))}"
        )
        out.text(
            f"实测请求 {live['requests']}，稳态 {live['steady']}，注册判据 {live['checks']}。仅评价离线测量与注册数值一致性，不自动推荐跨版本合入。"
        )
    if "output_quality" in m:
        from ..bio_quality_report import sections

        sections(out, m["output_quality"])
    findings(out, m)
    if m["core"]:
        campaign(out, m["core"])
    for label, s in m["studies"].items():
        out.section(
            label + " · " + ("稳定性" if s["mode"] == "stability" else "规模扫描")
        )
        out.text(
            f"{s['launches']} 次独立启动，{s['requests']} 条请求，{s['checks']} 项参考判据。封存摘要 {s['root_sha256']}。"
        )
        warned = [r["trace"] for r in s["starts"] if r.get("plugin_warning")]
        if warned:
            out.text(
                f"插件在 {len(warned)} / {s['launches']} 次启动中报告 CPU 绑定失败。"
                "插件日志与实际 CPU 采样分别记录。"
            )
        if s.get("affinity"):
            out.text(
                f"指定 CPU 范围 {s['affinity']['selected']}。工作进程主线程累计 {sum(r['worker_affinity']['samples'] for r in s['starts'])} 个有效样本。不能跨时段归因。"
            )
            out.table(
                "启动|主线程 PID|有效样本|观测到的 CPU|插件绑定失败告警",
                [
                    [
                        r["trace"],
                        w["pid"],
                        w["samples"],
                        ", ".join(map(str, w["observed"])),
                        {True: "有", False: "未见", None: "未记录"}[
                            r.get("plugin_warning")
                        ],
                    ]
                    for r in s["starts"]
                    for w in [r["worker_affinity"]]
                ],
            )
        (stability if s["mode"] == "stability" else curves)(out, s)
    if m["history"]:
        history(out, m["history"], m.get("output_quality"))
    return out.finish()
