"""Portable, no-network dossier with searchable coverage and per-route curves."""

import csv
import json
from datetime import datetime, timezone
from html import escape
from .coverage import STATES

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f2f6f8;color:#112e40;font:15px/1.65 system-ui,sans-serif}
main{max-width:1260px;padding:36px 4% 80px;margin:auto}header{background:#10374a;color:#fff}
header div{max-width:1260px;margin:auto;padding:34px 4%}header p{font-size:14px;color:#c1ebee}
h1{font-size:clamp(25px,4vw,39px);line-height:1.2}h2{margin:36px 0 10px;font-size:24px}
h3{margin-top:26px}a{color:#006767;text-underline-offset:3px}nav{display:flex;flex-wrap:wrap;gap:18px}
table{background:#fff;width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
td,th{vertical-align:top;border-bottom:1px solid #d5e0e5;padding:10px 12px;text-align:left}
th{color:#fff;white-space:nowrap;background:#225166}td:first-child{white-space:nowrap}
tr:hover{background:#eff7f6}.scroll{overflow:auto;border-radius:8px;margin:10px 0}
input,select{padding:10px;border:1px solid #a8b8c6;border-radius:6px;background:white;margin:4px;max-width:100%}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px;margin:24px 0}
.card{background:white;border-radius:10px;border:1px solid #dce5e9;padding:18px}
.card b{display:block;font-size:24px;color:#075c68}.card small{color:#485e6e}.badge{background:#fff1d6;color:#7b3504;padding:3px 10px;border-radius:6px}
.danger{color:#902f11!important}.ok{color:#076945!important}code{overflow-wrap:anywhere}summary{cursor:pointer;font-weight:bold}
svg{min-width:620px;max-width:880px;width:100%;background:white}details{padding:12px 0}
"""
SEARCH = """
function selectRows(){
 const status=document.querySelector('#status').value;
 const text=document.querySelector('#filter').value.trim().toLowerCase();
 let count=0;
 for(const r of document.querySelectorAll('#registry tbody tr')){
   const match=(!status || r.cells[2].textContent===status)&&r.textContent.toLowerCase().includes(text);
   r.hidden=!match;
   if(match)count++;
 }
 document.querySelector('#count').textContent=count+' 项';
}
document.querySelector('#status').onchange=selectRows;
document.querySelector('#filter').oninput=selectRows;
selectRows();
"""


def fmt(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return escape(str(value))


def table(header, body):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + escape(t) + "</th>" for t in header.split())
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{fmt(v)}</td>" for v in r) + "</tr>" for r in body
        )
        + "</tbody></table></div>"
    )


def cards(entries):
    return (
        '<div class="cards">'
        + "".join(
            f'<div class="card">{fmt(k)}<b class="{cls}">{fmt(v)}</b><small>{fmt(d)}</small></div>'
            for k, v, d, cls in entries
        )
        + "</div>"
    )


def chart(service):
    samples = [w for w in service["windows"] if w["spec"]["kind"] == "capacity"]
    limit = service["slo_ms"]
    high = (
        max(
            [limit]
            + [
                w["groups"][k]["p95_ms"] or 0
                for w in samples
                for k in ("short", "long")
            ]
        )
        * 1.15
    )

    def y(value):
        return 236 - 190 * value / high

    out = [
        '<div class="scroll"><svg viewBox="0 0 750 285" role="img" aria-label="两轮短长请求 P95 延迟，单位为毫秒">'
    ]
    for level in (0, high / 2, high):
        pos = y(level)
        out.append(
            f'<path d="M70 {pos}H710" stroke="#dae4eb"/><text x="59" y="{pos + 4}" text-anchor="end">{level:.0f}</text>'
        )
    cut = y(limit)
    out.append(
        f'<path d="M70 {cut}H710" stroke="#be4828" stroke-dasharray="5 4"/><text x="69" y="{cut - 7}" fill="#983514">{limit} ms</text>'
    )
    for i in range(6):
        out.append(
            f'<text x="{102 + i * 115}" y="261" text-anchor="middle">{i + 1}/s</text>'
        )
    for name, color, label in (("short", "#007973", "短"), ("long", "#6950b7", "长")):
        for repeat in range(2):
            sequence = sorted(
                [w for w in samples if w["spec"]["repeat"] == repeat],
                key=lambda w: w["spec"]["rate"],
            )
            last = None
            for w in sequence:
                value = w["groups"][name]["p95_ms"]
                if value is None:
                    last = None
                    continue
                rate = w["spec"]["rate"]
                x = 102 + 115 * (rate - 1)
                pos = y(value)
                style = ' stroke-dasharray="4 5"' if repeat else ""
                if last is not None:
                    out.append(
                        f'<path d="M{last[0]} {last[1]} L{x} {pos}" fill="none" stroke="{color}" stroke-width="2.5"{style}/>'
                    )
                fill = "white" if repeat else color
                out.append(
                    f'<circle cx="{x}" cy="{pos}" r="4" fill="{fill}" stroke="{color}" stroke-width="2"><title>{label} · 第 {repeat + 1} 轮 · {rate}/s · {value:.2f} ms</title></circle>'
                )
                last = x, pos
    return (
        "".join(out)
        + '<text x="72" y="25" fill="#007973">短输入</text><text x="153" y="25" fill="#6950b7">长输入</text><text x="380" y="25">实线为升序，虚线为降序</text></svg></div>'
    )


def panel(route, s):
    t = s["totals"]
    out = [
        f'<h2 id="{route[1:]}">{escape(route)}　完整响应</h2>',
        cards(
            [
                (
                    "连续通过上限",
                    f"{s['highest_contiguous_rps']} /s",
                    "仅两轮容量扫描",
                    "",
                ),
                (
                    "质量有效 / 成功",
                    f"{t['valid']:,} / {t['successful']:,}",
                    "所有成功返回均复核",
                    "",
                ),
                ("拒绝", t["rejected"], "含突发和压力窗口", ""),
                ("迟发 / 未发", f"{t['late']} / {t['unsent']}", "迟发门槛 50 ms", ""),
            ]
        ),
        f"<p>各分钟 P95 的极差与中位数之比为 {fmt(s['spread'])}，超过 0.25 需复核。固定目标综合判定　{'通过' if s['confirmed_target'] else '未确认'}。传感器采样 {s['sensors']['samples']} 条。输出按 {escape(s['unit'])} 计，两个路径的单位不能相加。</p>",
        "<h3>分组 P95 延迟</h3>",
        chart(s),
        "<p>每档每轮持续 12 秒，按最近秩统计，悬停查看数据点。迟发时保留观测，拒绝以该窗口判定容量。</p>",
    ]
    out.append(
        table(
            "计划档位 第一次P95_ms 第二次P95_ms 结论",
            [
                [
                    k,
                    *[
                        w["totals"]["p95_ms"]
                        for w in s["windows"]
                        if w["spec"]["kind"] == "capacity"
                        and str(w["spec"]["rate"]) == k
                    ],
                    v,
                ]
                for k, v in sorted(s["grid"].items())
            ],
        )
    )
    out.append(
        "<h3>相同组到达率下的隔离观察</h3><p>每组单独 2 次/秒，混合时总计 4 次/秒。表中倍数为混合 P95 除以单组 P95。任一负载失效时隐藏倍数。拒绝单独计数，成功样本的倍数不能证明隔离。每个组独立检查排队和拒绝。等待达到 1,500 ms 计入饥饿。两条路径分时运行，多模型同时驻留未测。</p>"
    )
    out.append(
        table(
            "组 单组判定 单独P95_ms 混合P95_ms 倍数 单独等待P95_ms 混合等待P95_ms 混合最大等待_ms 混合拒绝 混合饥饿",
            [
                [
                    k,
                    a["control_status"],
                    a["alone"]["p95_ms"],
                    a["mixed"]["p95_ms"],
                    a["p95_ratio"],
                    a["alone"]["queue_p95_ms"],
                    a["mixed"]["queue_p95_ms"],
                    a["mixed"]["queue_max_ms"],
                    a["mixed"]["rejected"],
                    a["mixed"]["starved"],
                ]
                for k, a in s["groups"].items()
            ],
        )
    )
    group = []
    load = []
    for w in s["windows"]:
        spec = w["spec"]
        a = w["totals"]
        key = f"{w['index']} · {spec['kind']}"
        load.append(
            [
                key,
                spec.get("rate"),
                a["planned"],
                a["sent"],
                a["late"],
                a["cutoff_ok"],
                a["cutoff_failed"],
                a["inflight"],
                a["successful"],
                a["valid"],
                a["rejected"],
                a["p95_ms"],
                a["p99_ms"],
                a["goodput_s"],
                w["status"],
            ]
        )
        for k, b in w["groups"].items():
            group.append(
                [
                    key,
                    k,
                    b["planned"],
                    b["valid"],
                    b["p95_ms"],
                    b["p99_ms"],
                    b["queue_p95_ms"],
                    b["starved"],
                    b["rejected"],
                    b["units_s"],
                ]
            )
    out.append(
        "<h3>突发、恢复与持续运行</h3><p>20 并发突发后排空，在同一进程中复测恢复。随后 300 秒持续测量，按计划到达划分五个 60 秒区间，分段成功率按排空后计算。</p>"
    )
    out.append(
        table(
            "区间 计划 迟发 成功 拒绝 P95_ms P99_ms 饥饿",
            [
                [
                    i + 1,
                    b["planned"],
                    b["late"],
                    b["successful"],
                    b["rejected"],
                    b["p95_ms"],
                    b["p99_ms"],
                    b["starved"],
                ]
                for i, b in enumerate(s["windows"][-1]["slices"])
            ],
        )
    )
    out += [
        "<details open><summary>逐窗口对账与达标吞吐</summary><p>截止成功、截止失败和在途之和等于已发。P99 只在至少 30 秒、100 条成功请求时展示。达标吞吐只计窗口内按时完成且质量合格的请求。</p>",
        table(
            "编号与场景 档位 计划 已发 迟发 截止成功 截止失败 在途 排空成功 有效 拒绝 P95_ms P99_ms 达标/s 状态",
            load,
        ),
        "</details><details><summary>展开每个窗口的长短分组</summary>",
        table(
            "编号与场景 输入 计划 有效 P95_ms P99_ms 等待P95_ms 饥饿 拒绝 单位/s", group
        ),
        "</details>",
        f"<p>计划摘要 <code>{s['pin']}</code><br>证据摘要 <code>{s['seal']}</code></p>",
    ]
    return "".join(out)


def render(dst, d):
    decision = d["decision"]
    cov = d["coverage"]
    moment = datetime.fromtimestamp(d["at_ns"] / 1e9, tz=timezone.utc).isoformat(
        timespec="seconds"
    )
    out = [
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BioVLLM · 候选复核</title><style>'
        + STYLE
        + "</style><body><header><div><p>BioVLLM　/　R6　/　工程验收</p><h1>版本承诺与服务实测</h1><p>"
        + escape(d["version"])
        + "　·　"
        + moment
        + '</p></div></header><main><nav><a href="#decide">判定依据</a><a href="#offline">离线</a><a href="#registry">覆盖账</a><a href="coverage.csv">历史 CSV</a><a href="commitments.csv">本次承诺 CSV</a><a href="version.json">全部数据</a>'
        + "".join(f'<a href="#{r[1:]}">{r}</a>' for r in d["services"])
        + "</nav>"
    ]
    out.append(
        cards(
            [
                ("候选合入", decision["merge"], "保留首次验收约束", ""),
                (
                    "候选发布",
                    decision["release"],
                    "不会执行发布操作",
                    "danger" if decision["release"] == "blocked" else "",
                ),
                ("历史能力", cov["history"], "19 个模型，历史口径", ""),
                (
                    "新增离线读出",
                    len(cov["new_readouts"]),
                    "分开登记，未改变原分母",
                    "",
                ),
                ("HTTP 服务", len(d["services"]), "本机回环，分时实测", ""),
            ]
        )
    )
    out.append(
        '<h2 id="decide">判定依据</h2><p>固定服务目标与跨版本变化分别判定。两轮连续通过至 4 档、分组隔离、持续与恢复属于本次要求。5、6 档用于边界观察。历史审批、证据、判定原样保留。未进行下游质量验收或显著性声明。</p>'
    )
    out.append(
        table(
            "范围 严重性 对象 档位 原因",
            [
                [v["scope"], v["severity"], v["key"], v.get("rate"), v["code"]]
                for v in decision["issues"]
            ],
        )
    )
    out.append(
        '<h2 id="offline">新增离线读出 · ProTrek 文本检索</h2><p>使用合成中性文本，检查原始表示、归一化、相关度及首位检索。对照使用相同的计时边界。计时包含请求到返回及检索读出，参考检查在窗口外。单次独立启动只作描述。下游质量未知。</p>'
    )
    fields = "model revision task route data license split preprocessing precision status output correctness validity performance service downstream owner reference policy evidence".split()
    with (dst / "commitments.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for row in d["registrations"]:
            w.writerow(
                [
                    json.dumps(row[k], sort_keys=True)
                    if isinstance(row[k], dict)
                    else row[k]
                    for k in fields
                ]
            )
    out.append(
        table(
            "范围 模型 修订 数据 时效 正确性 有效性 性能 服务 下游",
            [
                [
                    r["route"],
                    r["model"],
                    r["revision"][:10],
                    r["data"],
                    r["status"],
                    r["correctness"],
                    r["validity"],
                    r["performance"],
                    r["service"],
                    r["downstream"],
                ]
                for r in d["registrations"]
            ],
        )
    )
    out.append("<h3>稳态查询延迟</h3>")
    table_rows = []
    for t in d["offline"]:
        for name, values in t["result"]["cases"].items():
            table_rows.append(
                [
                    t["task"],
                    t["arm"],
                    t["revision"][:10],
                    name,
                    values["steady"],
                    values["p50_ms"],
                    "新鲜" if t["valid"] else "已过期",
                    t["plan"][:12],
                ]
            )
    out.append(table("配置 臂 版本 用例 稳态数 P50_ms 状态 计划", table_rows))
    for a in d["offline"]:
        out.append(
            "<details><summary>"
            + escape(a["task"] + " / " + a["arm"])
            + " 的原件目录</summary><code>queue/"
            + escape(a["path"])
            + "</code></details>"
        )
    for route in sorted(d["services"]):
        out.append(panel(route, d["services"][route]))
    out.append(
        '<h2 id="inventory">历史覆盖与当前去向</h2><p>表内保留原登记的历史状态。本版没有把历史资料当作当期独立实测。当前两条服务另按路径登记。原生新增 '
        + fmt(len(cov["native_added"]))
        + " 项，移除 "
        + fmt(len(cov["removed"]))
        + " 项。矩阵的五列判定和来源定位见下载文件。</p>"
    )
    out.append(
        table(
            "历史分类 项数",
            [[STATES[k], n] for k, n in sorted(cov["historical"].items())],
        )
    )
    out.append(
        '<section id="registry"><input type="search" id="filter" aria-label="搜索能力" placeholder="模型、任务、档案号"><select id="status" aria-label="筛选状态"><option value="">全部历史状态</option>'
        + "".join("<option>" + s + "</option>" for s in STATES.values())
        + '</select><span id="count"></span>'
    )
    out.append(
        table(
            "任务 模型 历史状态 本次处理 维护职责 历史档案",
            [
                [
                    r["task"],
                    r["model"],
                    STATES[r["status"]],
                    r["reason"],
                    r["owner"],
                    ", ".join(r["references"]) or "无",
                ]
                for r in cov["rows"]
            ],
        )
    )
    out.append("</section><script>" + SEARCH + "</script></main></body></html>")
    (dst / "index.html").write_text("".join(out), encoding="utf-8")
    fields = "task model publication scope status owner reason next_action references correctness validity performance service downstream".split()
    with (dst / "coverage.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for row in cov["rows"]:
            w.writerow(
                [", ".join(row[k]) if k == "references" else row[k] for k in fields]
            )
