"""Render release decisions, coverage, costs and historical context from one matrix."""

from html import escape

from ..bio_analysis.render import fmt, mb
from .render import ServiceReport, draw_capacity, draw_stability


def overview(out, data, targets, online):
    spec = data["catalog"]
    decision = data["decision"]
    verdict = {
        "blocked": "阻止发布",
        "review": "需人工复核",
        "eligible": "满足本轮门槛",
    }[decision["status"]]
    out.text(
        f"Scientist {spec['scientist']}　·　设备 {' / '.join(spec['device'])}　·　单机回环 HTTP"
    )
    capacities = [
        x["data"]["highest_contiguous_rps"]
        for x in online
        if x["data"]["mode"] == "capacity"
    ]
    levels = " / ".join(str(v or "无") for v in capacities) or "未测"
    checked = sum(x["data"]["totals"]["checked"] for x in online)
    cards = [
        ("候选版本判定", verdict),
        ("离线目标覆盖", f"{len(targets)} / {len(spec['required_cases'])}"),
        ("服务逐请求核验", str(checked)),
        ("各轮最高连续档 · 请求/s", levels),
    ]
    out.sections.append(
        '<div class="metrics">'
        + "".join(
            f'<div class="stat">{escape(k)}<strong>{escape(v)}</strong></div>'
            for k, v in cards
        )
        + "</div>"
    )
    out.markdown.append("　·　".join(f"**{k}** {v}" for k, v in cards))
    for msg in decision["blocked"] + decision["review"]:
        out.sections.append('<p class="warn">' + escape(msg) + "</p>")
        out.markdown.append("- " + escape(msg))
    out.text(
        "注册参考校验只覆盖输出一致性。下游任务质量未评估。服务仅覆盖列出的单提示词、非流式生成请求，使用合成的固定输入交替负载。当前记录没有配对的跨版本服务实验，不能据此宣称引擎加速。"
    )
    rows = []
    for entry in online:
        r = entry["data"]
        for w in (
            [x for x in r["curve"] if x["kind"] == "confirm"]
            if r["mode"] == "capacity"
            else [r["soak"]]
            if r["mode"] == "stability"
            else []
        ):
            rows.append(
                [
                    entry["name"],
                    w["rate"],
                    w["seconds"],
                    w["sent"],
                    w["after_drain"].get("ok", 0),
                    w["at_cutoff"].get("inflight", 0),
                    fmt(w["goodput_s"]),
                    fmt(w["latency_ms"]["95"]),
                    fmt(w["latency_ms"]["99"]),
                    fmt(w["engine_p95_ms"]),
                    fmt(w["admission_queue_p95_ms"]),
                ]
            )
    out.table(
        "窗口|到达/s|秒|发送|排空后成功|截止在途|达标/s|p95 ms|p99 ms|引擎 p95 ms|队列 p95 ms",
        rows,
    )
    out.text(
        "确认点的时间单位为毫秒。p99 仅在样本数至少 100 且窗口持续至少 30 秒时估计。到达率是计划负载。窗口内完成且满足质量和时延目标的请求计入达标吞吐。延迟包含排空期。端到端、队列和引擎区间分别取分位数，不能相加。"
    )


def costs(out, offline, targets):
    out.section("离线覆盖与成本")
    totals = offline["counts"]
    out.text(
        f"共 {totals.get('requests', 0)} 个请求，含 {totals.get('steady', 0)} 个稳态请求、{totals.get('recoveries', 0)} 个恢复请求。注册参考判据 {totals.get('checks', 0)} 项，显式无效 {totals.get('explicitly_invalid_all_phases', 0)} 个。另有 {totals.get('faults', 0)} 次预期故障。"
    )
    out.table(
        "模型|任务|用例|精度|独立启动|稳态|p50 ms|p90 ms|调用/s|参考校验",
        [
            [
                r["profile"],
                r["task"],
                r["case"],
                r["dtype"],
                r["starts"],
                r["steady"],
                fmt(r["p50_ms"]),
                fmt(r["p90_ms"]),
                fmt(r["rates_per_second"]["jobs"]),
                r["reference_parity"],
            ]
            for r in targets
        ],
    )
    out.table(
        "用例|序列/s|生成 token/s|细胞/s|每次返回 MiB|分配峰值 MiB|预留峰值 MiB|RSS 峰值 MiB|窗口间隔 %",
        [
            [
                r["case"],
                *(
                    fmt(r["rates_per_second"].get(k))
                    for k in ("input_sequences", "generated_tokens", "cells")
                ),
                mb(r["tensor_output_bytes_per_job"]),
                mb(r["peak_allocated_bytes"]),
                mb(r["peak_reserved_bytes"]),
                mb(r["worker_rss_max_bytes"]),
                fmt(100 * r["gap_fraction"]),
            ]
            for r in targets
        ],
    )
    prereq = [
        r["case"]
        for c in offline["groups"]
        for r in c["cases"]
        if r["role"] == "prerequisite"
    ]
    if prereq:
        out.text(
            "总请求量含必要前置用例 "
            + "、".join(prereq)
            + "。前置用例单列，不增加目标覆盖数。稳态采用已准备输入至输出回到 CPU 的完整调用。工作量单位不同的任务分别展示。"
        )


def health(out, data):
    out.section("回归与续跑")
    runs = data["runs"]
    results = []
    for name, run in runs.items():
        receipt = run["latest"]
        for history in run["history"]:
            for item in history["jobs"]:
                results.append(
                    [
                        name,
                        receipt["tier"],
                        history["sequence"],
                        item["name"],
                        item["status"],
                        "复用" if item["reused"] else item["attempt"],
                        "负控"
                        if run.get("negative_control")
                        else "当前"
                        if history["sequence"] == receipt["sequence"]
                        else "历史",
                        run["source"]["benchmark"][:12],
                    ]
                )
    out.table("记录|分层|回执|任务|状态|尝试|性质|Benchmark", results)
    out.text(
        "判定只引用各层最后一份完整回执。负控需按预期返回失败。详细门槛、例外原因、每次尝试的摘要及任务版本见 matrix.json 的 runs。"
    )
    out.section("同版本 A/A 校准")
    for arc in data["analytics"].values():
        if arc["scope"] != "calibration":
            continue
        for s in arc["studies"].values():
            out.text(
                f"{s['launches']} 次独立启动，{s['requests']} 个请求，{s['checks']} 项检查。采集版本 {s['benchmark'][:12]}。顺序分组相反或波动过大时，小幅差异保留复核。"
            )
            out.table(
                "用例|配对|延迟比|95% 区间|AB 顺序|BA 顺序|顺序告警|判定",
                [
                    [
                        r["case"],
                        r["aa"]["pairs"],
                        fmt(r["aa"]["ratio"]),
                        " – ".join(fmt(v) for v in r["aa"]["ci95"]),
                        fmt(r["aa"]["AB"]),
                        fmt(r["aa"]["BA"]),
                        "有" if r["order_warning"] else "无",
                        "复核" if r["needs_review"] else "通过",
                    ]
                    for r in s["matrix"]
                ],
            )


def historical(out, data):
    out.section("历史证据")
    gate = "旧版参考指标显式无效" if "output_quality" in data else "显式无效"
    for arc in data["analytics"].values():
        h = arc["history"]
        if h:
            out.text(
                f"历史范围为 {h['archives']} 份档案、{h['rows']} 行，映射至 {h['current']} 个当前配置用例。{gate}请求 {h['invalid']} 个。历史性能保留原版本及设备，不计入当前覆盖。"
            )
    for comparison in data["comparisons"].values():
        src = comparison["source"]
        out.text(
            f"历史 A/B 实验的 A 为 {src['A'][:12]}，B 为 {src['B'][:12]}，共 {comparison['pairs']} 对。沿用经独立复核的正式判定，延迟比大于 1 表示 B 耗时较短。"
        )
        out.table(
            "历史用例|角色|A p50 ms|B p50 ms|A/B|95% 区间|历史判定",
            [
                [
                    r["case"],
                    r["role"],
                    fmt(r["A"]["p50_ms"]),
                    fmt(r["B"]["p50_ms"]),
                    fmt(r["latency"]["ratio"]),
                    " – ".join(fmt(v) for v in r["latency"]["ci95"]),
                    r["verdict"],
                ]
                for r in comparison["rows"]
            ],
        )


def terminal_states(data):
    from collections import Counter

    if data["mode"] != "stability":
        return data["totals"]["states"]
    result = Counter()
    for start in data["starts"]:
        result.update(start["totals"]["states"])
    return result


def draw(data):
    out = ServiceReport(data["catalog"]["label"])
    services = sorted(data["services"].items(), key=lambda p: p[1]["name"])
    online = [v for _, v in services]
    targets = [
        r
        for c in data["offline"]["groups"]
        for r in c["cases"]
        if r["role"] == "target"
    ]
    overview(out, data, targets, online)
    if "output_quality" in data:
        from ..bio_quality_report import sections

        sections(out, data["output_quality"])
    costs(out, data["offline"], targets)
    out.section("HTTP 质量与终态")
    out.table(
        "采集|模型|模式|发出|校验|质量失败|Benchmark|封存摘要",
        [
            [
                v["name"],
                v["profile"],
                v["data"]["mode"],
                *(v["data"]["totals"][k] for k in ("sent", "checked", "failed")),
                v["data"]["source"]["benchmark"][:12],
                key[:16],
            ]
            for key, v in services
        ],
    )
    out.table(
        "采集|客户端成功|拒绝|错误|超时|取消|排空后终态合计",
        [
            [
                v["name"],
                *(
                    states.get(k, 0)
                    for k in ("ok", "rejected", "error", "timeout", "cancelled")
                ),
                sum(states.values()),
            ]
            for v in online
            for states in [terminal_states(v["data"])]
        ],
    )
    out.text(
        "每次采集只计一次。服务启动探测包含非法请求、超时及主动断开。断开后服务端仍完成的请求不计为客户端成功。入口 429 由本轮 HTTP 并发上限触发。"
    )
    for x in online:
        r = x["data"]
        if r["mode"] == "probe":
            out.table(
                "请求|用例|客户端|HTTP|耗时 ms|队列 ms|引擎 ms",
                [
                    [
                        a["id"],
                        a["case"],
                        a["state"],
                        a["server"],
                        fmt(a["latency_ms"]),
                        fmt(a.get("queue_ms")),
                        fmt(a.get("engine_ms")),
                    ]
                    for a in r["requests"]
                ],
            )
    for x in online:
        r = x["data"]
        if r["mode"] == "capacity":
            out.text(
                "采集编号 "
                + x["name"]
                + "，固定到达 p95 目标 "
                + str(r["slo_ms"])
                + " ms。"
            )
            draw_capacity(out, r, "容量与达标吞吐 · " + x["name"])
            out.table(
                "窗口|负载|p50 ms|p90 ms|p95 ms|p99 ms|排空后成功|入口拒绝|分配峰值 MiB",
                [
                    [
                        a["index"],
                        a["kind"],
                        *(fmt(a["latency_ms"][k]) for k in ("50", "90", "95", "99")),
                        a["after_drain"].get("ok", 0),
                        a["after_drain"].get("rejected", 0),
                        mb(a["peak_allocated"]),
                    ]
                    for a in r["curve"]
                ],
            )
        if r["mode"] == "stability":
            draw_stability(out, r)
    health(out, data)
    historical(out, data)
    out.section("原件定位")
    out.text(
        "包内 inputs/catalog.json 固定来源。服务逐请求原件位于 inputs/services/采集编号。回归证据位于 inputs/runs/记录/任务/尝试/artifacts。历史归档分别位于 inputs/analytics 和 inputs/comparisons。每个矩阵保留完整的提交及内容摘要。"
    )
    out.table(
        "离线分组|采集提交|计划 SHA-256|包内目录",
        [
            [
                g["cases"][0]["group"],
                g["benchmark"][:12],
                g["plan_sha256"][:16],
                g["path"],
            ]
            for g in data["offline"]["groups"]
        ],
    )
    return out
