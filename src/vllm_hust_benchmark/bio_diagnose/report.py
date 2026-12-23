"""Offline, filterable diagnosis. No service score is converted to a release grade."""

import csv
from html import escape
from ..bio_analysis.evidence import publishing
from ..bio_service.common import save
from .review import rebuild

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f0f5f6;color:#17374c;font:15px/1.75 system-ui,sans-serif}
main,header>div{max-width:1390px;margin:auto;padding:26px 4%}header{background:#102f41;color:#f5ffff}
header a{color:#91e5dd;margin-right:20px}a{text-underline-offset:4px}h1{font-size:clamp(26px,4vw,40px);margin:4px 0}
h2{font-size:22px;margin:26px 0 8px}small{font-size:13px}code,td,th{font-variant-numeric:tabular-nums}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:15px}.cards div{background:white;padding:17px;border-radius:10px}
strong{display:block;font-size:25px;color:#056562}section{border-radius:10px;overflow:auto;background:white;margin:10px 0 18px}
table{width:100%;border-collapse:collapse;text-align:right;font-size:14px;white-space:nowrap}td,th{padding:9px 13px;border-bottom:1px solid #d8e4eb}
th{background:#1e4c5f;color:white}tr:hover{background:#f1f9fa}td:first-child,th:first-child{text-align:left}
.good{color:#086454;background:#e5f4ef}.warn{color:#923c0e;background:#ffedde}.note{border-left:4px solid #bd6f21;padding:10px 17px;background:#fff9ee}
button,select,input{font:inherit;border-radius:6px;border:1px solid #7896a2;padding:7px;background:white;margin:6px 8px 6px 0}
.track{display:flex;min-width:560px;align-items:center;gap:2px;height:42px;padding:6px 16px}
.track label{width:120px}.bar{display:flex;flex:1;height:23px}.bar span{display:inline-block;height:100%}
.legend{padding:10px 16px}.legend i{display:inline-block;width:10px;height:10px;margin:0 5px 0 12px}
details{margin:18px 0}summary{cursor:pointer;color:#075269}p{max-width:1080px}
"""
SCRIPT = """
const mode=document.querySelector('#mode'), subset=document.querySelector('#subset');
function choose(){
 let n=0;
 for (const r of document.querySelectorAll('#windows tbody tr')){
 const match=(!mode.value||r.cells[1].textContent===mode.value)&&(!subset.checked||!['passed','diagnostic'].includes(r.cells[4].textContent));
 r.hidden=!match;
 if(match)n++;
 }
 document.querySelector('#count').textContent=n+' 个窗口';
}
mode.onchange=choose;subset.onchange=choose;choose();
"""


def fmt(x):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:,.3f}"
    return escape(str(x))


def table(labels, rows, ident=""):
    def cell(x):
        style = (
            "good"
            if x == "passed"
            else "warn"
            if x
            in (
                "blocked",
                "review",
                "invalid_load",
                "target_missed",
                "invalid_output",
                "incomplete",
                "uncalibrated",
            )
            else ""
        )
        return f'<td class="{style}">{fmt(x)}</td>'

    return (
        "<section><table"
        + (f' id="{ident}"' if ident else "")
        + "><thead><tr>"
        + "".join("<th>" + escape(k) + "</th>" for k in labels.split())
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(cell(x) for x in line) + "</tr>" for line in rows)
        + "</tbody></table></section>"
    )


def distribution(w):
    groups = {
        "发压": ["dispatch", "executor"],
        "请求与预处理": ["ingress", "prepare", "invoke"],
        "等待与接纳": ["queue", "lock_wait", "admission"],
        "引擎驻留或持锁": ["engine_residence", "lock_held"],
        "响应处理与读取": ["response_preparation", "native_return", "response_read"],
        "未分解": ["unresolved"],
    }
    colors = ["#dc8a35", "#6ca3c5", "#9868aa", "#007e78", "#2b526c", "#a2aeb4"]
    html = (
        '<section><div class="legend">'
        + "".join(
            f'<i style="background:{c}"></i>{k}'
            for k, c in zip(groups, colors, strict=True)
        )
        + "</div>"
    )
    for name, row in [("全部", w["totals"]), *w["groups"].items()]:
        p = row["phases"]
        total = sum(v["sum_ns"] for v in p.values())
        html += f'<div class="track"><label>{name} · {row["successful"]} 次</label><div class="bar">'
        for (title, keys), color in zip(groups.items(), colors, strict=True):
            pct = (
                100 * sum(p[k]["sum_ns"] for k in keys if k in p) / total
                if total
                else 0
            )
            html += f'<span style="width:{pct:.6f}%;background:{color}" title="{title} {pct:.2f}%"></span>'
        html += "</div></div>"
    return html + "</section>"


def write_csv(dst, columns, rows):
    with dst.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def delays(windows):
    result = []
    for w in windows:
        for r in w["late_evidence"]:
            interval = r["cgroup_interval"]
            result.append(
                [
                    r["id"],
                    w["spec"]["mode"],
                    r["busy"],
                    w["pressure"]["workers"],
                    *[
                        r["stages_ns"][k] / 1e6
                        for k in ("dispatch", "executor", "submit")
                    ],
                    r["lag_ns"] / 1e6,
                    "是" if r["pool_late"] else "否",
                    None
                    if not interval
                    else f"{interval['throttled']}/{interval['periods']}",
                ]
            )
    if not result:
        return "<p>本次没有超过 50 ms 的迟发。</p>"
    return (
        "<h2>迟发位置</h2><p>分派、线程等待、请求提交三段之和为发送偏差。最后一列核对此请求计划到达之前和实际发送之后相邻采样间的容器限流周期，不能据此断定具体线程受限。</p>"
        + table(
            "请求 模式 占用 线程数 分派_ms 等待_ms 提交_ms 合计_ms 池满迟发 限流周期",
            result,
        )
    )


def render(dst, d, requests):
    wins = d["windows"]
    decision = d["decision"]
    metric_keys = "planned sent unsent late lag_p99_ms lag_max_ms inflight successful valid invalid benchmark_rejected service_rejected good goodput_s units_s p50_ms p95_ms p99_ms over_deadline over_deadline_after_submit waiting_over trace_gaps".split()
    window_keys = (
        "index mode kind rate repeat seconds block cell trace sensors status".split()
    )
    write_csv(
        dst / "windows.csv",
        window_keys + metric_keys,
        [w | w["spec"] | w["totals"] for w in wins],
    )
    labels = sorted({k for r in requests for k in r["phases_ns"]})
    write_csv(
        dst / "requests.csv",
        "id window mode kind case state origin due ended inside valid units late lag_ns total_ns trace_gap in_service_at_dispatch pool_late observation".split()
        + [k + "_ns" for k in labels],
        (r | {k + "_ns": n for k, n in r["phases_ns"].items()} for r in requests),
    )
    if d["profile"] == "pressure":
        txt = (
            '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>R7 · 发压复核</title><style>'
            + STYLE
            + "</style><body><main><h1>慢响应下的发压能力</h1>"
        )
        txt += "<p>只核验发压线程预算，不计为容量成绩。A 固定 24，B 按计划数与超时预算预启动。delayed_echo 为合成对照，pressure 为独立真机负载。预期 A 组慢回环出现线程池饱和。所有压力结果保留原状态。</p>"
        txt += (
            "<p>发压复核　"
            + fmt(decision["status"])
            + '　<a href="diagnosis.json">判定</a> · <a href="requests.csv">逐请求核对</a> · <a href="windows.csv">窗口表</a></p>'
        )
        if decision["review"] or decision["issues"]:
            txt += (
                "<p>需核对 "
                + escape(" · ".join(decision["review"] + decision["issues"]))
                + "。失效负载禁止对比性能。</p>"
            )
        txt += table(
            "窗口 类型 组别 线程数 提交时最大占用 计划 实发 漏发 迟发 线程池迟发 发送偏差P99_ms 窗口结论",
            [
                [
                    w["index"],
                    w["spec"]["kind"],
                    w["spec"].get("arm"),
                    w["pressure"]["workers"],
                    w["pressure"]["max_busy_at_submit"],
                    w["totals"]["planned"],
                    w["totals"]["sent"],
                    w["totals"]["unsent"],
                    w["totals"]["late"],
                    w["pressure"]["pool_late"],
                    w["totals"]["lag_p99_ms"],
                    w["status"],
                ]
                for w in wins
            ],
        )
        dropped = [
            [
                m["id"],
                w["spec"]["kind"],
                w["spec"].get("arm"),
                m["busy"],
                w["pressure"]["workers"],
                m["wait_ns"] / 1e6,
                m["exhausted"],
            ]
            for w in wins
            for m in w["pressure"]["missed"]
        ]
        if dropped:
            txt += "<h2>到期未发出</h2>" + table(
                "请求 类型 组别 占用 线程数 等待_ms 线程池耗尽", dropped
            )
        (dst / "index.html").write_text(
            txt + delays(wins) + "</main></body></html>", encoding="utf8"
        )
        return
    (sustain,) = [w for w in wins if w["spec"]["kind"] == "sustain"]
    t = sustain["totals"]
    cards = [("诊断结论", decision["status"], "不授权合入或发布")]
    for name, label in (("native", "原生"), ("http", "无入口上限 HTTP")):
        cap = decision["capacity"][name]["continuous_rps"]
        cards.append(
            (
                label + " · 连续达标",
                fmt(cap) + " /s" if cap is not None else "不可判定",
                "仅两轮固定档位",
            )
        )
    cards.extend(
        [
            ("持续 P95", fmt(t["p95_ms"]) + " ms", "目标 1,500 ms"),
            ("达标吞吐", fmt(t["goodput_s"]) + " /s", "持续 300 秒"),
        ]
    )
    out = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>R7 · '
        + d["route"]
        + "</title><style>"
        + STYLE
        + "</style><body><header><div>BioVLLM　/　R7　/　"
        + fmt(d["device"][1])
        + "<h1>"
        + d["route"]
        + "　性能归因与测量干扰</h1><p>候选 "
        + fmt(d["version"]["scientist"])
        + "　·　共享 CPU 配额 "
        + fmt(d["quota"])
        + '</p><a href="diagnosis.json">判定原件</a><a href="windows.csv">窗口表</a><a href="requests.csv">逐请求分段</a></div></header><main><div class="cards">'
    ]
    out.extend(
        f"<div>{fmt(a)}<strong>{fmt(b)}</strong><small>{c}</small></div>"
        for a, b, c in cards
    )
    out.append(
        '</div><p class="note">仅限本次配置。原生直调计至公开接口返回，HTTP 计至响应体读取完成，限流对照额外启用 8 个并发名额。进程绑核不能隔离共享 CPU 时间配额。跟踪时长包含调度和运行时开销，无法单独确定算子耗时。</p>'
    )
    out.append("<h2>先核对发压能力与容量</h2>")
    out.append(
        table(
            "回环 计划 完整返回 迟发 发送偏差P99_ms 最大偏差_ms 状态",
            [
                [
                    w["spec"]["kind"],
                    *[
                        w["totals"][k]
                        for k in (
                            "planned",
                            "valid",
                            "late",
                            "lag_p99_ms",
                            "lag_max_ms",
                        )
                    ],
                    w["status"],
                ]
                for w in wins
                if w["spec"]["mode"] == "calibration"
            ],
        )
    )
    out.append(
        f"<p>回环响应 {d['echo_bytes']:,} 字节，实际 HTTP 最大响应 {d['max_http_bytes']:,} 字节。合格要求前后均在 12/s 下通过。实际负载另查逐窗迟发。invalid_load 表示负载失效，target_missed 表示测量成立但未达标。</p>"
    )
    data = []
    for mode, result in decision["capacity"].items():
        for k, item in result["grid"].items():
            trials = [
                w["totals"]
                for w in wins
                if w["spec"]["kind"] == "grid"
                and w["spec"]["mode"] == mode
                and w["spec"]["rate"] == int(k)
            ]
            data.append(
                [
                    mode,
                    k,
                    item["result"],
                    *[r["p95_ms"] for r in trials],
                    *[r["late"] for r in trials],
                    sum(r["service_rejected"] for r in trials),
                ]
            )
    out.append(
        table("模式 档位 判定 升序P95_ms 降序P95_ms 升序迟发 降序迟发 服务拒绝", data)
    )
    out.append(
        "<h2>异常定位</h2><p>按拒绝来源、质量、追踪缺口、迟发、单段超限、组合超限和截止后完成依次归类。每个请求只列一个首要观察，独立计数仍在原件中。deadline.engine_residence 和 deadline.lock_held 表示该区间独自超限。multiple 表示无法归到唯一一段。容器限流只作伴随信号。</p>"
    )
    out.append(
        table(
            "窗口 模式 负载 观察 数量 最长请求ID 延迟_ms 同窗信号",
            [
                [
                    w["index"],
                    w["spec"]["mode"],
                    w["spec"]["kind"],
                    label,
                    count,
                    w["attribution"]["worst"][label]["id"],
                    w["attribution"]["worst"][label]["total_ns"] / 1e6,
                    ", ".join(w["attribution"]["signals"]),
                ]
                for w in wins
                for label, count in sorted(w["attribution"]["counts"].items())
                if label != "qualified"
            ],
        )
    )
    out.append(delays(wins))
    out.append("<h2>入口策略对照</h2>")
    out.append(
        table(
            "模式 负载 实发 平台拒绝 服务拒绝 成功 P95_ms 结论",
            [
                [
                    w["spec"]["mode"],
                    w["spec"]["kind"],
                    *[
                        w["totals"][k]
                        for k in (
                            "sent",
                            "benchmark_rejected",
                            "service_rejected",
                            "successful",
                            "p95_ms",
                        )
                    ],
                    w["status"],
                ]
                for w in wins
                if w["spec"]["kind"] in ("stress", "burst", "recovery")
            ],
        )
    )
    out.append(
        "<h2>持续窗口的时间分布</h2><p>成功请求按逐条互斥分段累计。悬停查看累计耗时占比。排队与引擎驻留、持锁与设备执行不可互换。各段 P95 独立统计，分位数不能相加。</p>"
    )
    out.append(distribution(sustain))
    out.append(
        table(
            "阶段 样本 P95_ms 单段超过1500ms的次数",
            [[k, v["n"], v["p95_ms"], v["alone_over"]] for k, v in t["phases"].items()],
        )
    )
    out.append(
        table(
            "分钟 成功 截止在途 达标 迟发 P95_ms P99_ms 超时延目标",
            [
                [
                    i,
                    *[
                        a[k]
                        for k in (
                            "successful",
                            "inflight",
                            "good",
                            "late",
                            "p95_ms",
                            "p99_ms",
                            "over_deadline",
                        )
                    ],
                ]
                for i, a in enumerate(sustain["slices"], 1)
            ],
        )
    )
    out.append(
        "<h2>单组与混合</h2><p>单组 2/s，混合合计 4/s。迟发或漏发的窗口仅保留观察值。</p>"
    )
    out.append(
        table(
            "窗口 组 计划 成功 拒绝 P95_ms 等待P95_ms 饥饿 窗口状态",
            [
                [
                    w["spec"]["kind"],
                    key,
                    a["planned"],
                    a["successful"],
                    a["service_rejected"],
                    a["p95_ms"],
                    a["phases"]
                    .get("queue", a["phases"].get("lock_wait", {}))
                    .get("p95_ms"),
                    a["waiting_over"],
                    w["status"],
                ]
                for w in wins
                if w["spec"]["kind"] in ("isolated", "mixed")
                for key, a in w["groups"].items()
            ],
        )
    )

    out.append(
        "<h2>观测开销</h2><p>A 最小记录，B 增加运行时追踪，C 增加外部采样，D 同时开启。每格为 12 个请求的中位数，单位毫秒。分组交错，四组均可比才合计。单次启动仅作描述。</p>"
    )
    out.append(
        table(
            "区组 顺序 A B C D D/A",
            [
                [
                    b["block"] + 1,
                    b["order"],
                    *[b["p50_ms"][k] for k in "ABCD"],
                    (b["ratios"] or {}).get("combined"),
                ]
                for b in decision["observer"]["blocks"]
            ],
        )
    )
    out.append(
        table(
            "因素 几何比 最小 最大 高于1的组数",
            [
                [k, r["geomean"], r["minimum"], r["maximum"], r["above_one"]]
                for k, r in decision["observer"]["effects"].items()
            ],
        )
    )
    out.append(
        "<h2>资源与逐窗结算</h2><p>CPU 限流比例按容器中触发限流的配额周期统计。HBM 是外部设备读数的采样最大值。空白项可在 JSON 里区分主动关闭与读数缺失。成功列按排空后统计，达标吞吐按截止时刻计算。</p>"
    )
    out.append(
        '<select aria-label="按模式筛选" id="mode"><option value="">全部模式</option>'
        + "".join(f"<option>{k}</option>" for k in d["summary"])
        + '</select> <label><input type="checkbox" id="subset">仅异常窗口</label>　<span id="count"></span>'
    )
    data = []
    for w in wins:
        spec = w["spec"]
        res = w["resources"]
        cpu = res["cgroup"]
        dev = res["device"]
        data.append(
            [
                w["index"],
                spec["mode"],
                spec["kind"],
                spec.get("rate"),
                w["status"],
                *[
                    w["totals"][k]
                    for k in (
                        "planned",
                        "sent",
                        "late",
                        "inflight",
                        "successful",
                        "goodput_s",
                        "p95_ms",
                    )
                ],
                cpu["average_cores"],
                cpu["throttled_fraction"],
                (dev.get("hbm_used_mib") or {}).get("max"),
                dev["gap_ms"],
                ", ".join(res["warnings"]),
            ]
        )
    out.append(
        table(
            "编号 模式 类型 档位 状态 计划 实发 迟发 在途 成功 达标每秒 P95_ms 容器平均核数 限流比例 HBM_MiB 采样最大间隔_ms 告警",
            data,
            "windows",
        )
    )
    out.append("<h2>全部判定原因</h2>")
    out.append(
        table(
            "原因 窗口 级别",
            [[r["reason"], r["index"], r["level"]] for r in decision["issues"]],
        )
    )
    out.append("</main><script>" + SCRIPT + "</script></body></html>")
    (dst / "index.html").write_text("".join(out), encoding="utf-8")


def publish(root, pin, sha, output):
    with publishing(output, [root]) as dst:
        d, requests = rebuild(root, pin, sha)
        save(dst / "diagnosis.json", d)
        render(dst, d, requests)
    return d["decision"]
