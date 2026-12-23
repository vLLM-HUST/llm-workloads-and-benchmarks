"""Read-only timeline and accounting over a frozen calendar, including absent slots."""

from datetime import datetime, timezone
from html import escape
import time

from ..bio_acquire import require
from ..bio_catalog import digest
from ..bio_registry import read_document as read
from ..bio_service.common import save
from .plan import NS, approved as check_approval, lookup, mutex
from .queue import history, slot_dir


def size(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def rate(n, d):
    return n / d if d else None


def totals(rows):
    due = [r for r in rows if r["state"] != "pending"]
    planned = len(due)
    initial = sum(r["first"] for r in due)
    final = sum(r["final"] for r in due)
    required = sum(r["required"] for r in due)
    comparable = sum(r["comparable"] for r in due)
    missing = sum(r["missing"] for r in due)
    unconfirmed = sum(r["unknown_card_windows"] for r in due)
    return dict(
        scheduled=planned,
        first_passed=initial,
        passed=final,
        first_rate=rate(initial, planned),
        final_rate=rate(final, planned),
        required=required,
        comparable=comparable,
        comparable_rate=rate(comparable, required),
        missing=missing,
        missed=sum(r["missed"] for r in due),
        expired=sum(r["expired"] for r in due),
        scheduled_device_slots=sum(r["scheduled_device"] for r in due),
        automatic_device_slots=sum(r["automatic_device"] for r in due),
        automatic_cpu_slots=sum(r["automatic_cpu"] for r in due),
        unknown_card_windows=unconfirmed,
        card_ns=None if unconfirmed else sum(r["known_card_ns"] for r in due),
        **{
            k: sum(r[k] for r in due)
            for k in (
                "queue_ns",
                "wall_ns",
                "known_card_ns",
                "attempts",
                "storage_bytes",
                "processes",
            )
        },
    )


def when(t):
    return datetime.fromtimestamp(t / NS, timezone.utc).isoformat(timespec="seconds")


def summarize(queue, root, plan, slot, now):
    pin = root.name
    idx = slot["index"]
    path = slot_dir(root, idx)
    policy = plan["spec"]
    receipts, accepted = history(root, pin, slot)
    approval = queue / "approvals" / (pin + ".json")
    approved = approval.is_file()
    if approved:
        check_approval(queue, pin, plan)
    required = sum(len(j["items"]) for j in slot["jobs"])
    missing = sum(len(j["items"]) for j in slot["jobs"] if j["name"] not in accepted)
    queue_ns = wall = card = unknown = processes = comparable = 0
    observed_expired = False
    automatic_device = automatic_cpu = False
    attempts = []
    last = slot["due_ns"]
    errors = []
    for seq, receipt in enumerate(receipts):
        run = path / f"run-{seq:04d}"
        trigger = read(run / "trigger.json")
        require(
            approved
            and digest(approval) == trigger["approval"]
            and read(approval)["approved_ns"] <= trigger["utc_ns"],
            "Detached or late approval",
        )
        require(
            trigger["utc_ns"] >= slot["due_ns"] and trigger["utc_ns"] <= now,
            "Invalid observation time",
        )
        if receipt:
            wall += receipt["ended_ns"] - trigger["utc_ns"]
            last = receipt["ended_ns"]
            require(now >= last >= trigger["utc_ns"], "Report cutoff predates evidence")
        else:
            errors.append("interrupted_controller")
        for folder in sorted(run.glob("group-*")):
            evidence = folder / "evidence"
            launched = (evidence / "process.json").is_file()
            record_path = folder / "result.json"
            if not record_path.is_file():
                record = read(folder / "intent.json")
                unknown += int(record["job"]["device"])
                if record["job"]["device"]:
                    record["cleanup"] = "unknown"
                record.update(status="interrupted", error="missing terminal record")
            else:
                record = read(record_path)
                queue_ns += (
                    record.get("started_ns", record["ended_ns"]) - record["queued_ns"]
                )
                if "lease_ns" in record:
                    if "release_ns" in record:
                        duration = record["release_ns"] - record["lease_ns"]
                        require(
                            duration >= 0 and record["cleanup"] == "confirmed",
                            "Invalid resource duration",
                        )
                        card += duration
                    else:
                        unknown += 1
                if record["status"] == "passed":
                    age = now - record["ended_ns"]
                    require(age >= 0, "Evidence in the future")
                    if age > policy["fresh_s"] * NS:
                        observed_expired = True
                    else:
                        comparable += len(record["job"]["items"])
            job = record["job"]
            if launched:
                processes += 1
                if trigger["origin"] == "scheduler":
                    automatic_device |= job["device"]
                    automatic_cpu |= not job["device"]
            if record.get("error"):
                errors.append(job["name"] + " · " + record["error"])
            attempts.append(
                dict(
                    run=seq,
                    token=record["token"],
                    name=job["name"],
                    status=record["status"],
                    cleanup=record["cleanup"],
                    process=read(evidence / "process.json")["pid"]
                    if launched
                    else None,
                    path=str(folder.relative_to(queue)),
                    error=record.get("error"),
                    metrics=record.get("details"),
                )
            )
    missed = (path / "missed.json").exists() or (
        not receipts and now > slot["deadline_ns"]
    )
    final = bool(receipts and receipts[-1] and receipts[-1]["passed"])
    first = bool(not missed and receipts and receipts[0] and receipts[0]["passed"])
    state = (
        "pending"
        if now < slot["due_ns"]
        else "unapproved"
        if not approved
        else "missed"
        if missed and not receipts
        else "due"
        if not receipts
        else "interrupted"
        if not receipts[-1]
        else "expired"
        if observed_expired
        else "recovered"
        if final and not first
        else "passed"
        if final
        else "incomplete"
    )
    if not final or observed_expired:
        reason = "expired" if observed_expired else state
        if state != "pending":
            errors.append(reason)
    cmd = f"bio-benchmark continuous dispatch --queue QUEUE --pin {pin} --slot {idx}"
    if receipts or missed:
        cmd += " --resume"
    if not approved:
        cmd = (
            f"bio-benchmark continuous approve --queue QUEUE --pin {pin} --operator OPERATOR --reason REASON --commit {plan['binding']['benchmark']} && "
            + cmd
        )
    if observed_expired or final:
        cmd = "bio-benchmark continuous register --queue QUEUE --workspace WORKSPACE --spec FRESH_SPEC.json"
    return dict(
        plan=pin,
        index=idx,
        due_ns=slot["due_ns"],
        due=when(slot["due_ns"]),
        tier=policy["tier"],
        state=state,
        first=first,
        final=final,
        scheduled_device=any(j["device"] for j in slot["jobs"]),
        automatic_device=automatic_device,
        automatic_cpu=automatic_cpu,
        required=required,
        comparable=comparable,
        missing=missing,
        expired=observed_expired,
        missed=missed,
        attempts=len(receipts),
        processes=processes,
        wall_ns=wall,
        queue_ns=queue_ns,
        known_card_ns=card,
        unknown_card_windows=unknown,
        storage_bytes=size(path),
        archive=str(path.relative_to(queue)),
        retention_until_ns=last + policy["retain_days"] * 86400 * NS,
        groups=[j["name"] for j in slot["jobs"]],
        details=attempts,
        owner=policy["owner"],
        alerts=errors,
        reproduce=cmd,
    )


def ledger(queue, now):
    from .baseline import trends

    rows = []
    activity = []
    plans = []
    for root in sorted((queue / "raw").iterdir()):
        pin = root.name
        plan = lookup(queue, pin)
        plans.append(
            dict(
                pin=pin,
                spec=plan["spec"],
                commit=plan["binding"]["benchmark"],
                approved=(queue / "approvals" / (pin + ".json")).exists(),
            )
        )
        activity.extend(
            read(p) | {"plan": pin} for p in (root / "events").glob("*.json")
        )
        for slot in plan["slots"]:
            path = slot_dir(root, slot["index"])
            if path.exists():
                with mutex(path / "slot.lock"):
                    row = summarize(queue, root, plan, slot, now)
            else:
                row = summarize(queue, root, plan, slot, now)
            rows.append(row)
    rows.sort(key=lambda row: (row["due_ns"], row["plan"]))
    activity.sort(key=lambda e: e["utc_ns"])
    return dict(
        schema="bio.continuous.ledger.v1",
        at_ns=now,
        plans=plans,
        slots=rows,
        events=activity,
        trend=trends(queue, rows, now),
        totals=totals(rows),
        per_plan={
            p["pin"]: totals([r for r in rows if r["plan"] == p["pin"]]) for p in plans
        },
        per_tier={
            tier: totals([r for r in rows if r["tier"] == tier])
            for tier in ["device", "periodic", "candidate"]
        },
        raw_bytes=size(queue / "raw"),
        control_bytes=size(queue / "approvals") + size(queue / "baselines"),
        release_evidence=False,
    )


def table(titles, rows):
    head = "".join("<th>" + s + "</th>" for s in titles.split())
    body = "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows
    )
    return f"<section><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></section>"


def chart(segment):
    initial = segment["baseline"]["values"][segment["case"]]
    values = [initial] + [p["ms"] for p in segment["points"]]
    points = []
    dots = []
    cap = max(values)
    for i, v in enumerate(values):
        x = 60 + 650 * i / max(1, len(values) - 1)
        y = 170 - 125 * v / cap
        points.append(f"{x},{y}")
        label = "基线" if not i else segment["points"][i - 1]["revision"][:7]
        dots.append(
            f'<circle cx="{x}" cy="{y}" r="5" fill="#087971"/><text x="{x}" y="{y - 12}">{v:.2f}</text><text x="{x}" y="187">{label}</text>'
        )
    return (
        '<section><svg viewBox="0 0 780 205" text-anchor="middle" role="img" aria-label="版本内分段延迟"><polyline fill="none" stroke="#087971" stroke-width="3" points="'
        + " ".join(points)
        + '"/>'
        + "".join(dots)
        + "</svg></section>"
    )


def fraction(n, d):
    return f"{n}/{d} ({n / d:.1%})" if d else "—"


def render(data):
    from ..bio_measure_report import STYLE

    header = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>持续回归 · 运行台账</title><style>'
        + STYLE
        + "section{overflow:auto;background:white;margin:1em 0}svg{max-width:840px}td{text-align:left}</style><body>"
    )
    out = [
        header,
        "<header>BioVLLM　/　持续回归<h1>运行时间线与资源账</h1></header>",
        "<p>截至 "
        + when(data["at_ns"])
        + '。按 UTC 显示。包含此队列中的所有演练与故障，按计划分列。未到期时点不进分母，失败后重试不增加应跑数。<a href="ledger.json">完整台账</a></p>',
    ]
    t = data["totals"]
    card = f"{t['known_card_ns'] / NS / 3600:.4f}"
    label = "合计" if not t["unknown_card_windows"] else "至少"
    out.append(
        f"<p>应跑 {t['scheduled']} 次，漏跑 {t['missed']} 次，缺测 {t['missing']} 项，过期 {t['expired']} 次。卡时{label} {card} 小时，另有 {t['unknown_card_windows']} 段无法确认。原件 {data['raw_bytes']:,} 字节，审批和基线 {data['control_bytes']:,} 字节。</p>"
    )
    out.append(
        "<h2>按计划复核</h2><p>首次和最终成功按已到期的计划次数计算，可比率按新鲜且通过的必测项计算。分母为零时显示横线。自动触发仅统计实际启动子进程的时点。</p>"
    )
    rows = []
    for pin, t in data["per_plan"].items():
        rows.append(
            [
                pin[:12],
                t["scheduled"],
                fraction(t["first_passed"], t["scheduled"]),
                fraction(t["passed"], t["scheduled"]),
                t["automatic_device_slots"],
                t["automatic_cpu_slots"],
                fraction(t["comparable"], t["required"]),
                t["missing"],
                t["missed"],
                t["expired"],
            ]
        )
    out.append(
        table(
            "计划 应跑 首次成功 最终成功 自动设备 自动CPU 可比/必测 缺测 漏跑 过期",
            rows,
        )
    )
    out += [
        "<h2>逐时点追踪</h2><p>排队含分组预检。墙钟合计每次触发至回执的耗时，重试间隔另计。卡时为已确认独占区间，未知区间单列。存储按冻结时点目录的文件字节数求和。各次尝试和进程见下表。</p>"
    ]
    rows = []
    details = []
    alerts = []
    for r in data["slots"]:
        k = r["plan"][:12] + "/" + str(r["index"])
        rows.append(
            [
                r["due"],
                k,
                r["tier"],
                escape(", ".join(r["groups"])),
                r["state"],
                r["processes"],
                *[f"{r[f] / NS:.2f}" for f in ("queue_ns", "wall_ns", "known_card_ns")],
                r["unknown_card_windows"],
                f"{r['storage_bytes']:,}",
            ]
        )
        for d in r["details"]:
            details.append(
                [
                    k,
                    d["run"],
                    escape(d["name"]),
                    d["status"],
                    d["process"] or "—",
                    d["cleanup"],
                    f"<details><summary>{d['token'][:10]}</summary><code>{escape(d['path'])}</code></details>",
                ]
            )
        if r["alerts"]:
            alerts.append(
                "<details><summary>"
                + k
                + " · "
                + escape(r["owner"])
                + "</summary><p>"
                + escape(" / ".join(r["alerts"]))
                + "</p><code>"
                + escape(r["reproduce"])
                + "</code></details>"
            )
    out.append(
        table(
            "计划时间 计划/序号 层级 任务 状态 进程 排队秒 墙钟秒 确认卡秒 未知段 字节",
            rows,
        )
    )
    out.append(table("计划/序号 尝试 任务 状态 PID 清理 原件目录", details))
    out += [
        "<h2>异常、处置与复现</h2>",
        "<p>已恢复的故障仍保留。替换 QUEUE、WORKSPACE 和新计划路径。清理不明时先核对设备状态和进程组，由操作人执行清理确认。审批拒绝须先审核批准。</p>",
        *alerts,
    ]
    out += [
        "<h2>分代趋势</h2><p>每代以已批准的重叠原件为起点，单位为 ms。按测量先后等距排列。首次偏移区间仅用于排查，降低与升高分别解释，不能据此确认收益或发布。</p>"
    ]
    for item in data["trend"]:
        out.append(
            f"<h3>第 {item['generation']} 代 · {escape(item['case'])} · {item['baseline']['revision'][:10]}</h3>"
        )
        out.append(
            f"<p>生效于 {when(item['start'])}，排查阈值 ±{item['threshold']:.1%}，共 {len(item['points'])} 个后续观测。空白段仅有基线。</p>"
        )
        for field, title in [
            ("first_deviation_ns", "首次双向偏移"),
            ("first_slowdown_ns", "首次延迟升高"),
        ]:
            interval = item[field]
            out.append(
                "<p>"
                + title
                + "　"
                + (" 至 ".join(map(when, interval)) if interval else "无已观测越界点")
                + "</p>"
            )
        out.append(chart(item))
    return "".join(out) + "</body></html>"


def publish(queue, dest, at=None):
    from ..bio_analysis.evidence import publishing

    require(
        not dest.is_relative_to(queue / "raw")
        and not dest.is_relative_to(queue / "approvals")
        and not dest.is_relative_to(queue / "baselines"),
        "Write reports outside the evidence store",
    )
    data = ledger(queue, time.time_ns() if at is None else at)
    with publishing(dest, [queue / "raw"]) as tmp:
        save(tmp / "ledger.json", data)
        (tmp / "index.html").write_text(render(data))
    return data["totals"]
