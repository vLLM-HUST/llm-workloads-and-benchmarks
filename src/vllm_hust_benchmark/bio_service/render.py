"""Share the offline platform's HTML table and Markdown serializers."""

from collections import defaultdict
from html import escape
from statistics import mean

from ..bio_analysis.evidence import publishing
from ..bio_analysis.render import Report, fmt, mb
from ..bio_analysis.views import STYLE
from .audit import verify
from .common import load, save


class ServiceReport(Report):
    def __init__(self, title):
        super().__init__()
        self.title = escape(title)
        self.markdown = ["# " + self.title]

    def finish(self):
        return (
            "\n\n".join(self.markdown) + "\n",
            f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{self.title}</title>{STYLE}
<header><div><p>BioVLLM　/　HTTP</p><h1>{self.title}</h1><nav>{"".join(self.nav)}</nav></div></header>
<main>{"".join(self.sections)}</main></html>""",
        )

    def write(self, dest):
        md, html = self.finish()
        (dest / "report.md").write_text(md, encoding="utf-8")
        (dest / "dashboard.html").write_text(html, encoding="utf-8")


def chart(out, rows, key, field, label):
    groups = defaultdict(list)
    for row in rows:
        if row[field] is not None:
            groups[row[key]].append(row[field])
    if len(groups) < 2:
        return
    points = sorted((x, mean(ys)) for x, ys in groups.items())
    xmax = max(groups)
    ymax = max(y for _, y in points) or 1
    xy = [(58 + 405 * x / xmax, 176 - 138 * y / ymax) for x, y in points]
    axis = f'<path d="M58 30V176H480" stroke="#60747c" fill="none"/><text x="53" y="42" text-anchor="end">{ymax:.1f}</text>'
    line = " ".join(f"{x},{y}" for x, y in xy)
    dots = []
    for (px, py), (x, y) in zip(xy, points, strict=True):
        dots.append(
            f'<circle cx="{px}" cy="{py}" r="4" fill="#126457"/><text x="{px}" y="{py - 10}" text-anchor="middle">{y:.2f}</text><text x="{px}" y="199" text-anchor="middle">{x}</text>'
        )
    out.sections.append(
        f'<article><h3>{escape(label)}</h3><svg viewBox="0 0 505 213" role="img" aria-label="{escape(label)}">{axis}<polyline points="{line}" stroke="#126457" fill="none" stroke-width="3"/>{"".join(dots)}</svg></article>'
    )


def draw_capacity(out, data, title="容量与达标吞吐"):
    out.section(title)
    highest = data["highest_contiguous_rps"]
    summary = (
        f"从最低档连续通过的最高到达率为 {highest} 请求/s。"
        if highest
        else "未找到从最低档连续通过的到达率。"
    )
    out.text(
        f"本轮 p95 目标为 {data['slo_ms']} ms。"
        + summary
        + "仅覆盖指定并发、服务限制与测试窗口，不能推断长期容量。确认窗口单列。"
    )
    out.text(
        "曲线横轴为并发数或每秒计划到达量，纵轴采用同档窗口均值。达标吞吐仅计窗口内通过全部质量检查且满足时延目标的返回。"
    )
    rows = [r for r in data["curve"] if r["kind"] != "warm"]
    for kind, key, axis in (
        ("closed", "lanes", "客户端并发"),
        ("open", "rate", "计划到达率"),
    ):
        group = [r for r in rows if r["kind"] == kind]
        out.sections.append('<div class="grid">')
        for field, desc in (("goodput_s", "达标请求/s"), ("jobs_s", "成功请求/s")):
            chart(out, group, key, field, axis + " · " + desc)
        chart(
            out,
            [r | {"p95": r["latency_ms"]["95"]} for r in group],
            key,
            "p95",
            axis + " · p95 毫秒",
        )
        out.sections.append("</div>")
    out.table(
        "窗口|负载|档位|秒|计划|已发|迟发|未发|窗口内成功|截止在途|排空后拒绝|超时|错误|取消|达标|完成/s|达标/s|生成 token/s|判定",
        [
            [
                r["index"],
                {"closed": "并发", "open": "到达", "confirm": "确认"}[r["kind"]],
                r.get("rate", r.get("lanes")),
                fmt(r["window_s"]),
                r["planned"],
                r["sent"],
                r["late"],
                r["not_sent"],
                r["successes"],
                r["at_cutoff"].get("inflight", 0),
                *(
                    r["after_drain"].get(k, 0)
                    for k in ("rejected", "timeout", "error", "cancelled")
                ),
                r["good"],
                fmt(r["jobs_s"]),
                fmt(r["goodput_s"]),
                fmt(r["tokens_s"]),
                "达标" if r["qualifies"] else "未达标",
            ]
            for r in rows
        ],
    )
    out.section("延迟分布与资源")
    out.text(
        "固定到达按计划时刻计时，固定并发按调用起点计时。成功请求延迟覆盖排空期。在途峰值指已经进入原生引擎且尚未完成的请求。内部调度与执行共享一个区间。短横线表示未估计。"
    )
    out.table(
        "窗口|p50 ms|p90 ms|p95 ms|p99 ms|客户端 p95|提交排队 p95|引擎区间 p95|引擎在途峰值|分配峰值 MiB|预留峰值 MiB|末尾 RSS MiB",
        [
            [
                r["index"],
                *(fmt(r["latency_ms"][p]) for p in ("50", "90", "95", "99")),
                fmt(r["client_p95_ms"]),
                fmt(r["admission_queue_p95_ms"]),
                fmt(r["engine_p95_ms"]),
                r["peak_engine_outstanding"],
                mb(r["peak_allocated"]),
                mb(r["peak_reserved"]),
                mb(r["end_rss"]),
            ]
            for r in rows
        ],
    )


def draw_stability(out, data):
    starts = data["starts"]
    out.section("启动与工作线程")
    out.text(
        "local 表示按 NPU 拓扑限定 CPU，inherited 表示继承主机设置。活跃线程仅统计相邻采样间 CPU 时间增加的线程，节点取最后运行位置。两种条件分开记录，少量配对不作性能归因。"
    )
    out.table(
        "序号|CPU 策略|就绪秒|绑定告警|线程数|活跃线程节点采样|采样 RSS 峰值 MiB|分配末值变化 MiB|预留末值变化 MiB|拒绝后恢复",
        [
            [
                s["index"],
                s["condition"],
                fmt(s["lifecycle"]["ready_ms"], 1000),
                "有" if s["plugin_warning"] else "未见",
                s["placement"]["unique_threads"],
                ", ".join(
                    f"{k} × {v}" for k, v in s["placement"]["active_nodes"].items()
                ),
                mb(s["placement"]["rss_peak"]),
                mb(s["allocated"][-1] - s["allocated"][0]),
                mb(s["reserved"][-1] - s["reserved"][0]),
                "通过" if s["recovered"] else "失败",
            ]
            for s in starts
        ],
    )
    out.table(
        "用例|逐对本地 / 继承延迟|几何平均",
        [
            [case, ", ".join(fmt(v) for v in trial["by_pair"]), fmt(trial["geomean"])]
            for case, trial in data["local_over_inherited"].items()
        ],
    )
    out.section("持续到达与恢复")
    r = data["soak"]
    out.text(
        f"按每秒 {r['rate']} 个请求持续 {r['seconds']} 秒，p95 为 {r['latency_ms']['95']:.2f} ms，达标吞吐为 {r['goodput_s']:.3f} 请求/s。末段与首段的 p95 之比为 {data['late_over_early']:.3f}。仅对本窗口负责。"
    )
    slots = next(s["bins"] for s in starts if s["bins"])
    out.table(
        "起点秒|计划|发送|成功|拒绝|p50 ms|p95 ms",
        [
            [
                fmt(w["start_s"]),
                w["planned"],
                w["sent"],
                w["ok"],
                w["rejected"],
                fmt(w["p50_ms"]),
                fmt(w["p95_ms"]),
            ]
            for w in slots
        ],
    )
    chart(out, slots, "start_s", "p95_ms", "时间（秒） · p95 毫秒")


def render(root, dest):
    receipt = verify(root)
    data = load(root / "report.json")
    out = ServiceReport("HTTP 服务评测")
    out.text(
        f"设备 {data['device']} · Scientist {data['source']['scientist']} · Benchmark {data['source']['benchmark']}"
    )
    t = data["totals"]
    out.text(
        f"发送 {t['sent']} 个请求。已校验 {t['checked']} 个成功响应，质量失败 {t['failed']} 个。"
    )
    if data["mode"] == "stability":
        draw_stability(out, data)
    elif data["mode"] == "capacity":
        draw_capacity(out, data)
    else:
        out.table(
            "请求|用例|客户端|服务端|客户端 ms|排队 ms|引擎区间 ms",
            [
                [
                    r["id"],
                    r["case"],
                    r["state"],
                    r["server"],
                    fmt(r["latency_ms"]),
                    fmt(r.get("queue_ms")),
                    fmt(r.get("engine_ms")),
                ]
                for r in data["requests"]
            ],
        )
    out.text("封存摘要 " + receipt["seal"])
    with publishing(dest, [root]) as folder:
        save(folder / "matrix.json", data)
        out.write(folder)
    return receipt
