"""Portable, dependency-free view of the v2 gate. All verdicts come from JSON."""

from html import escape
import json


def h(x):
    return escape(str(x)) if x is not None else "—"


def pct(x):
    return f"{x:+.2%}" if x is not None else "—"


def dump(obj):
    return "<pre>" + h(json.dumps(obj, indent=2, ensure_ascii=False)) + "</pre>"


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#173148;font:15px/1.6 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:26px 3%}section,header{background:white;padding:20px 24px;margin:14px 0;border-radius:14px;border:1px solid #dae3e7}
header{background:#102d43;color:#f0faff}h1,h2,p{margin:6px 0 10px}h1{font-size:26px}h2{font-size:19px}
a{color:#006567;text-underline-offset:4px}nav a{display:inline-block;color:#a9f4ee;margin:6px 20px 0 0}
.cards{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));margin:18px 0}
.cards div{padding:12px 16px;border:1px solid #466076;border-radius:10px}.cards b{display:block;font-size:23px}
.blocked,.failed{color:#ab2530}.review,.unresolved{color:#875305}.eligible,.passed{color:#006d59}
header .blocked{color:#ffa9a9}header .review{color:#ffdb85}header .eligible{color:#76f1cd}
.scroll{overflow:auto}table{border-collapse:collapse;min-width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:9px 10px;border-bottom:1px solid #e2ebef;text-align:left}th{background:#f0f6f8}tr.focus{background:#fff5df}
pre,code{background:#f3f7f9;white-space:pre-wrap;overflow-wrap:anywhere;padding:10px;border-radius:6px}
pre{font-size:13px}small{display:block}summary,button{cursor:pointer}button{border:0;border-radius:6px;padding:8px 15px;color:white;background:#086868}
p,li,summary,h1,h2,small{overflow-wrap:anywhere} @media(max-width:620px){h1{font-size:20px}header,section{padding:14px}main{padding-top:5px}.cards{grid-template-columns:1fr 1fr;gap:6px}.cards div{padding:8px;font-size:13px}.cards b{font-size:16px;overflow-wrap:anywhere}}summary{color:#006567}details{margin:8px 0}
"""
HINTS = {
    "no_release_contract": "缺少冻结的版本承诺。重新登记覆盖范围、服务和资源要求。",
    "no_frozen_merge_policy": "历史实验只登记了测量目标。新实验须提前锁定合入条件。",
    "unknown_validity": "缺少任务有效性证据。补充独立质量评价。",
    "bootstrap_undercoverage": "模拟覆盖不足。重新设计启动对预算并校准。",
    "order_warning": "按 AB 和 BA 分开复核同版本差异。",
    "shutdown_warnings": "检查进程回收与设备空闲记录。",
    "noninferiority_unresolved": "区间跨过退化界。保护条件尚未证实。",
    "no_declared_lifetime": "未预设时效。新请求须复核采集时刻。",
    "exploratory_only": "本轮只作探索，不能确认收益。",
    "missing_memory": "核查对应内存读数。进程峰值不能代替设备外测。",
    "gain_unresolved": "收益未决。先复核精度和预登记目标。",
    "binding_warning": "核查设备、线程与插件绑定。",
}


def table(head, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + h(t) + "</th>" for t in head.split())
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def case_table(d):
    rows = []
    for i, c in enumerate(d["cases"]):
        q = c["quality"]
        ci = " ～ ".join(map(pct, c["interval"])) if c["interval"] else "—"
        a, b = [
            "—" if x is None else f"{x:.3f}" for x in (c["median_a"], c["median_b"])
        ]
        key = h(c["id"])
        focus = "focus" if d["worst"] == c["id"] else ""
        rows.append(
            f"""<tr class="{focus}" data-case="{key}"><td><a href="#c{i}">{key}</a><small>{h(c["role"])}</small></td><td>{a}</td><td>{b}</td><td>{pct(c["improvement"])}</td><td>{ci}</td><td class="{c["protection"]}">{c["protection"]}</td><td>{q["reference_passed"]}/{q["total"]}</td><td>{q["verified"]}/{q["total"]}</td></tr>"""
        )
    return table("计划项 A B 改善 名义95%区间 非劣 参考 有效性已核", rows)


def details(d):
    html = ""
    for i, c in enumerate(d["cases"]):
        key = c["id"]
        item = d["selection"]["items"][i]
        trace = d.get("longest_by_case", {}).get(key)
        html += f'<section id="c{i}"><h2>{h(key)}</h2><p>{h(item["task"])} · {h(item["profile"])} · {h(item["role"])}</p><p>入选依据　{h(", ".join(item["reasons"]))}</p>'
        if trace:
            html += f"""<p>该项候选最慢稳态请求　{trace["duration_ns"] / 1e6:.3f} ms · 第 {trace["pair"] + 1} 对 · events[{trace["event_index"]}]　<a href="{h(trace["file"])}">打开启动原件</a></p>"""
        html += (
            "<details><summary>身份、质量、原序、区间及请求定位</summary>"
            + dump(dict(item=item, result=c, trace=trace))
            + "</details></section>"
        )
    return html


def page(d):
    synthetic = d["source"] == "synthetic"
    binding = d.get("binding", {})
    mode = (
        "合成测试 · 不计真机覆盖"
        if synthetic
        else ("历史回放" if binding.get("mode") == "receipt_replay" else "当前评估")
    )
    primary = next((c for c in d["cases"] if c["role"] == "primary"), None)
    gain = pct(primary["improvement"]) if primary else "—"
    label = "确认收益" if primary and primary["confirmed_gain"] else "收益未确认"
    cards = "".join(
        f'<div>{caption}<b class="{d[k]}">{d[k]}</b></div>'
        for k, caption in (("merge", "合入建议"), ("release", "发布决定"))
    )
    worst = next((i for i, c in enumerate(d["cases"]) if c["id"] == d["worst"]), None)
    links = f'<a href="#c{worst}">改善最小项</a>' if worst is not None else ""
    if d.get("slowest"):
        links += '<a href="#slow">候选最慢请求</a>'
    if synthetic:
        links += '<a href="fixture.json">合成输入</a>'
    notes = ["改善最小项为 " + h(d["worst"]) + "。" if d["worst"] else ""]
    codes = {i["code"] for i in d["issues"]}
    if "no_release_contract" in codes:
        notes.append("缺少冻结的发布承诺。")
    if "unknown_validity" in codes:
        notes.append("任务有效性未核验。")
    if "bootstrap_undercoverage" in codes:
        notes.append("区间覆盖不足，结果仅供探索。")
    text = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BioVLLM · 候选复核</title><style>{STYLE}</style><main>
<header><small>BioVLLM　/　{h(d["version"])}　/　{mode}　{h(binding.get("evaluated_at", ""))}</small>
<h1>候选复核　{h(d.get("spec", {}).get("primary", "证据不可用"))}</h1>
<p>{h(d.get("spec", {}).get("intent", "请先检查证据和来源。"))}</p>
<div class="cards">{cards}<div>主项改善 · {label}<b>{gain}</b></div><div>配对可比性<b>{h(d["metrology"])}</b></div></div>
<p>{"".join(notes)}只提供建议，不执行合并或发布。</p>
<nav>{links}<a href="#gaps">原因与缺件</a><a href="#replay">复查命令</a><a href="decision.json">判定 JSON</a><a href="rules.json">规则</a></nav></header>"""
    if primary:
        s = d["spec"]
        text += f"""<section><h2>配对结果 · {h(s["metric"])}</h2><p>A　{h(s["base"])}<br>B　{h(s["head"])}</p><p>{s["pairs"]} 对独立启动。A、B 列为各自中位数。改善率由配对几何比计算，正值表示改善。收益须严格超过 {s["gain"]:.2%}，允许退化 {s["regression"]:.2%}。参考与有效性按启动侧计数。</p>{case_table(d)}</section>"""
    if d.get("simulation"):
        sim = d["simulation"]
        text += f"""<section><h2>精度与成本</h2><p>{sim["simulations"]} 次模拟，区间覆盖 {sim["coverage"]:.2%}，单侧误报 {sim["one_sided_false_positive"]:.3%}。顺序告警涉及 {h(", ".join(d["order_warnings"]) or "无")}。</p><p>正式稳态请求合计 {d["formal_steady_event_ns"] / 1e9:.3f} 秒，未计入启动与预热。</p><details><summary>预算、A/A 与实测计数</summary>{dump({k: d[k] for k in ("cost", "calibration", "simulation", "counts")})}</details></section>"""
    if d.get("slowest"):
        t = d["slowest"]
        text += f"""<section id="slow"><h2>候选最慢稳态请求 · {t["duration_ns"] / 1e6:.3f} ms</h2><p>{h(t["case"])} · 第 {t["pair"] + 1} 对 · {t["order"]} · B · events[{t["event_index"]}]　<a href="{h(t["file"])}">打开启动原件</a></p>{dump(t)}</section>"""
    text += '<section id="gaps"><h2>原因与缺件</h2>'
    for r in d["issues"]:
        text += f"""<p><b class="{r["severity"]}">{r["severity"]}</b> · {r["scope"]} · {h(r["code"])}　{h(r["case"] or "")}　{h(HINTS.get(r["code"], ""))}</p>"""
        if r["detail"]:
            text += dump(r["detail"])
    text += "</section>" if d["issues"] else "<p>未发现阻塞或待核项。</p></section>"
    if d["resources"]:
        rows = [
            "<tr>"
            + "".join(
                "<td>" + h(x) + "</td>"
                for x in [
                    r["metric"],
                    r["scope"],
                    r["case"] or "all",
                    r["readings"]["A"],
                    r["readings"]["B"],
                    r["delta"],
                    len(r["missing"]),
                ]
            )
            + "</tr>"
            for r in d["resources"]
        ]
        text += (
            "<section><h2>内存 · bytes</h2>"
            + table("指标 取样范围 用例 A B B−A 缺测侧", rows)
            + "<p>RSS 取边界样本。空白上限不代表资源达标。启动内增长与绝对峰值分别核算。</p><details><summary>限额、增量与缺失位置</summary>"
            + dump(d["resources"])
            + "</details></section>"
        )
    if d["services"]:
        text += "<section><h2>固定档位</h2>" + dump(d["services"]) + "</section>"
    if d.get("selection"):
        text += (
            "<section><h2>选测范围</h2><details><summary>文件影响与未选项</summary>"
            + dump(
                dict(changes=d.get("changes"), excluded=d["selection"].get("excluded"))
            )
            + "</details></section>"
            + details(d)
        )
    cmd = (
        "bio-benchmark decide "
        + ("fixture.json --synthetic" if synthetic else '"${R2:?set R2}"')
        + " --policy rules.json --sha256 "
        + d["policy_sha256"]
        + " --output ../replay --strict"
    )
    if binding.get("mode") == "receipt_replay":
        cmd += " --historical"
    return (
        text
        + f"""<section id="replay"><h2>复查命令</h2><p>在本页目录执行。真机证据需先将 R2 设为已解包的原件目录。输出目录需为空且尚未创建。严格模式 0 可通过，1 待核或阻塞，2 执行错误。</p><pre id="command">{h(cmd)}</pre><button onclick="const c=document.getElementById('command'),s=window.getSelection();s.selectAllChildren(c);if(document.execCommand('copy'))this.textContent='已复制';else this.textContent='已选中，请按 Ctrl+C 或 ⌘C'">复制命令</button></section></main></html>"""
    )
