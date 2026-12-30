"""Rebuild the caller report exclusively from a frozen plan and redacted observations."""

from collections import Counter
from datetime import datetime

from ..bio_delivery.account import account, distribution
from ..bio_delivery.cli import encode, summary
from ..bio_delivery.contract import Invalid, array, decode, record, require, tick
from .workload import MS, check, check_digest, cosine, digest, vector

CRITERION = "cosine-v1"
SKIPS = ("capacity", "window", "stopped", "idle")
ABORTS = ("drain", "timeout", "cancelled", "transport")
RESPONSES = ("complete", "malformed", "unauthorized", "http")
ERRORS = ("encoding", "too_large")


def validate_row(row, plan, case, earliest, stop, window, idle):
    record(
        row,
        "start end reason request_sha256",
        "sent first status vector response_sha256",
    )
    require(row["request_sha256"] == case["request_sha256"], "request_mismatch")
    start, end = tick(row["start"]), tick(row["end"])
    require(earliest <= start <= end <= stop, "invalid_interval")
    reason = row["reason"]
    require(
        reason in SKIPS + ABORTS + RESPONSES + ERRORS and (reason == "idle") == idle,
        "invalid_reason",
    )
    if "sent" in row:
        require(
            reason not in SKIPS
            and start <= tick(row["sent"]) <= end
            and row["sent"] < window,
            "invalid_send",
        )
    else:
        require(reason in SKIPS + ABORTS and "first" not in row, "missing_send")
    require(("first" in row) == ("status" in row), "incomplete_headers")
    if "first" in row:
        require(
            row["sent"] <= tick(row["first"]) <= end
            and 100 <= tick(row["status"]) <= 599,
            "invalid_headers",
        )
    if reason in RESPONSES + ERRORS:
        require("first" in row, "missing_headers")
    require(("vector" in row) == (reason == "complete"), "invalid_receipt")
    if reason == "complete":
        vector(row["vector"], plan["dimensions"])
    require(
        ("response_sha256" in row) == (reason in RESPONSES), "missing_response_digest"
    )
    if reason in RESPONSES:
        check_digest(row["response_sha256"])
        require(
            reason == "unauthorized" or (reason == "http") == (row["status"] != 200),
            "invalid_status",
        )


def validate(plan, data):
    record(
        data,
        "schema utc endpoint_sha256 observe samples warmup cases warmup_ns drained_ns cleanup_end_ns plan_sha256",
    )
    require(
        data["schema"] == "bio.embedding-capture.v1"
        and data["plan_sha256"] == digest(encode(plan)),
        "capture_version",
    )
    try:
        require(datetime.fromisoformat(data["utc"]).tzinfo is not None, "invalid_clock")
    except (TypeError, ValueError):
        raise Invalid("invalid_clock") from None
    cfg = plan["limits"]
    window = cfg["window_ms"] * MS
    idle = data["endpoint_sha256"] is None
    if not idle:
        check_digest(data["endpoint_sha256"])
    stop = tick(data["drained_ns"])
    require(window <= stop <= tick(data["cleanup_end_ns"]), "invalid_phase")
    warm = tick(data["warmup_ns"])
    rows = array(data["warmup"])
    previous = 0
    count = 0 if idle else cfg["warmup"]
    failed = False
    for row in rows:
        require(not failed, "preflight_failed")
        validate_row(row, plan, plan["cases"][0], previous, warm, 2**63, idle)
        previous = row["end"]
        failed = row["reason"] != "complete"
    require(len(rows) <= count and (failed or len(rows) == count), "missing_warmup")
    require(type(data["observe"]) is bool, "invalid_observer")
    step = cfg["sample_ms"] * MS
    target = step
    for pair in array(data["samples"]):
        require(
            data["observe"]
            and len(array(pair)) == 2
            and tick(pair[0]) == target < window
            and target <= tick(pair[1]) <= stop,
            "invalid_sample",
        )
        target = (pair[1] // step + 1) * step
    require(not data["observe"] or target >= window, "missing_sample")
    require(len(array(data["cases"])) == len(plan["cases"]), "missing_cases")
    drain = window + cfg["drain_ms"] * MS
    for case, rows in zip(plan["cases"], data["cases"]):
        at = case["arrival_ms"] * MS
        cancel = case.get("cancel_ms", drain // MS + 1) * MS
        require(
            1 <= len(array(rows)) <= (1 if idle else cfg["max_attempts"]),
            "attempt_count",
        )
        for i, row in enumerate(rows):
            validate_row(row, plan, case, at, stop, window, idle)
            require(not failed or row["reason"] == "stopped", "preflight_failed")
            if i:
                prev = rows[i - 1]
                require(
                    prev["reason"] == "http"
                    and prev["status"] in (429, 503)
                    and at < min(cancel, window),
                    "invalid_retry",
                )
            if "sent" in row:
                limit = min(drain, cancel, row["start"] + cfg["timeout_ms"] * MS)
                require(
                    row["sent"] < limit
                    and (row["end"] <= limit or row["reason"] in ABORTS),
                    "after_cutoff",
                )
            at = row["end"] + cfg["backoff_ms"] * MS
    return idle


def outcome(row):
    if "sent" not in row:
        return "not_sent"
    reason = row["reason"]
    if reason == "http" and row["status"] in (401, 403, 429, 503):
        return "rejected"
    return {
        "complete": "delivered",
        "timeout": "timeout",
        "drain": "timeout",
        "cancelled": "cancelled",
    }.get(reason, "failed")


def translate(plan, data):
    manifest, attempts, quality, scores = [], [], [], []
    for i, (case, rows) in enumerate(zip(plan["cases"], data["cases"]), 1):
        result = f"r{i:04d}"
        manifest.append(
            dict(
                group=f"g{case['group']:06d}",
                result=result,
                arrival=case["arrival_ms"] * MS,
                due=case["due_ms"] * MS,
                fields=["embedding"],
                criterion=CRITERION,
            )
        )
        for j, row in enumerate(rows, 1):
            key = f"{result}.{j}"
            item = dict(attempt=key, result=result, fields=[], outcome=outcome(row))
            if "sent" in row:
                item.update(
                    request=key,
                    sent=row["sent"],
                    first=row.get("first"),
                    end=row["end"],
                )
            if row["reason"] == "unauthorized":
                item["fields"] = ["extra"]
            if row["reason"] == "complete":
                item["fields"] = ["embedding"]
                score = None
                verdict = "unknown"
                if "reference" in case:
                    score = cosine(row["vector"], case["reference"])
                    verdict = "pass" if score >= plan["min_cosine"] else "fail"
                scores.append(dict(attempt=key, cosine=score))
                quality.append(dict(attempt=key, criterion=CRITERION, verdict=verdict))
            attempts.append(item)
    frozen = encode(dict(schema="bio.delivery-plan.v1", unit="ns", manifest=manifest))
    events = encode(
        dict(
            schema="bio.delivery-events.v1",
            plan_sha256=digest(frozen),
            attempts=attempts,
            quality=quality,
        )
    )
    return frozen, events, scores


def diagnostics(plan, data, idle):
    cfg = plan["limits"]
    cases = data["cases"]
    n = len(cases)
    rows = [r for items in cases for r in items]
    window = cfg["window_ms"] * MS
    wake = [
        items[0]["start"] - case["arrival_ms"] * MS
        for case, items in zip(plan["cases"], cases)
    ]
    lag = [
        items[0]["sent"] - case["arrival_ms"] * MS
        for case, items in zip(plan["cases"], cases)
        if "sent" in items[0]
    ]
    late = sum(v > cfg["max_lag_ms"] * MS for v in (wake if idle else lag))
    samples = data["samples"]
    stats = dict(
        clock="monotonic_ns",
        kind=plan["kind"],
        idle=idle,
        observe=data["observe"],
        planned=n,
        wake=distribution(wake, n),
        late=late,
        samples=distribution(
            [b - a for a, b in samples],
            (window - 1) // (cfg["sample_ms"] * MS) if data["observe"] else 0,
        ),
        warmup_count=len(data["warmup"]),
        warmup_ns=data["warmup_ns"],
        window_ns=window,
        drain_ns=data["drained_ns"] - window,
        cleanup_ns=data["cleanup_end_ns"] - data["drained_ns"],
    )
    if idle:
        return stats | dict(scope="scheduler_only", distorted=bool(late))
    missed = Counter(items[0]["reason"] for items in cases if "sent" not in items[0])
    sent = sum("sent" in r for r in rows)
    skipped_retries = sum("sent" not in r for items in cases for r in items[1:])
    distorted = bool(late or missed or skipped_retries)
    return stats | dict(
        scope="diagnostic_only" if distorted else "caller_observation",
        distorted=distorted,
        sent_results=len(lag),
        missed=n - len(lag),
        missed_by_reason=dict(missed),
        attempts_sent=sent,
        retries_sent=sent - len(lag),
        skipped_retries=skipped_retries,
        terminal_rows=len(rows),
        terminal_by_reason=dict(Counter(r["reason"] for r in rows)),
        in_drain=sum(r["reason"] == "complete" and r["end"] > window for r in rows),
        references=sum("reference" in c for c in plan["cases"]),
    )


def describe(stats, report=None):
    mode = (
        "空载自检"
        if stats["idle"]
        else "受控协议"
        if stats["kind"] == "controlled"
        else "服务观测（身份须另核）"
    )
    lines = [
        f"# 文本嵌入 · {mode}",
        "",
        f"计划 {stats['planned']} 项，超出迟发容限 {stats['late']} 项。",
    ]
    if stats["distorted"]:
        lines.append("发压失真。仅供诊断，不能据此评价服务。")
    metrics = {"调度唤醒偏差": stats["wake"], "采样偏差": stats["samples"]}
    if report:
        lines.append(
            f"已发 {stats['sent_results']} 项，未发 {stats['missed']} 项。含重试实际发送 {stats['attempts_sent']} 次，"
            f"排空期间收齐 {stats['in_drain']} 项。独立参考覆盖 {stats['references']}/{stats['planned']}。"
        )
        timing = report["timings"]
        lines.append(f"未收到完整合规响应 {timing['without_delivery']} 项。")
        metrics.update(
            {
                "计划至发送": timing["arrival_to_send"],
                "发送至收齐": timing["send_to_delivery"],
                "计划至收齐": timing["arrival_to_delivery"],
            }
        )
    lines.extend(["", "| 区间（ns） | 样本 / 计划 | P95 | P99 |", "|---|---|---|---|"])
    for key, v in metrics.items():
        lines.append(
            f"| {key} | {v['observed']} / {v['planned']} | {v['p95'] if v['observed'] else '—'} | {v['p99'] if v['observed'] else '—'} |"
        )
    return ("\n".join(lines) + "\n\n").encode() + (summary(report) if report else b"")


def rebuild(plan_raw, capture_raw):
    plan, data = decode(plan_raw), decode(capture_raw)
    check(plan)
    idle = validate(plan, data)
    stats = diagnostics(plan, data, idle)
    files = {"diagnostics.json": encode(stats)}
    report = None
    if not idle:
        frozen, events, scores = translate(plan, data)
        report = account(frozen, events)
        report["scope"]["measurement"] = stats["scope"]
        report["scope"]["source"] = plan["kind"]
        files.update(
            {
                "plan.json": frozen,
                "events.json": events,
                "scores.json": encode(scores),
                "report.json": encode(report),
            }
        )
    files["summary.md"] = describe(stats, report)
    return stats, files
