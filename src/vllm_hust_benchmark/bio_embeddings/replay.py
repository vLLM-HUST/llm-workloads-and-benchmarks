"""Rebuild the caller report exclusively from a frozen plan and redacted observations."""

from bisect import bisect_left
from collections import Counter
from datetime import datetime
import re

from ..bio_delivery.account import account, distribution
from ..bio_delivery.cli import encode, summary
from ..bio_delivery.contract import Invalid, array, decode, record, require, tick
from .policy import check_schedule, check_timer, release
from .workload import MS, check, check_digest, similarity, digest, vector

CRITERION = "cosine-v1"
SKIPS = ("capacity", "window", "stopped", "idle")
ABORTS = ("drain", "timeout", "cancelled", "transport")
RESPONSES = ("complete", "malformed", "unauthorized", "http")
ERRORS = ("encoding", "too_large")


def validate_row(row, plan, case, earliest, stop, window, idle):
    record(
        row,
        "start end reason request_sha256",
        "sent first status vector response_sha256 settled",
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
        data["schema"] in ("bio.embedding-capture.v1", "bio.embedding-capture.v2")
        and data["plan_sha256"] == digest(encode(plan)),
        "capture_version",
    )
    # Avoid version-specific fromisoformat extensions. A timestamp labels
    # the capture; elapsed time always comes from monotonic clocks.
    stamp = data["utc"]
    require(
        isinstance(stamp, str)
        and re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}:[0-9]{2}"
            r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])",
            stamp,
        ),
        "invalid_clock",
    )
    try:
        datetime.fromisoformat(stamp[:19])
    except ValueError:
        raise Invalid("invalid_clock") from None
    version2 = data["schema"] == "bio.embedding-capture.v2"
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
        check_timer(row, cfg, warm, warm=True, version2=version2)
        previous = release(row)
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
    for case, rows in zip(plan["cases"], data["cases"]):
        at = case["arrival_ms"] * MS
        cancel = case["cancel_ms"] * MS if "cancel_ms" in case else None
        require(
            1 <= len(array(rows)) <= (1 if idle else cfg["max_attempts"]),
            "attempt_count",
        )
        for row in rows:
            validate_row(row, plan, case, at, stop, window, idle)
            check_timer(row, cfg, stop, cancel=cancel, version2=version2)
            at = row["end"] + cfg["backoff_ms"] * MS
    return idle, check_schedule(plan, data, failed)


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
                    score, passes = similarity(
                        row["vector"], case["reference"], plan["min_cosine"]
                    )
                    verdict = "pass" if passes else "fail"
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


def monitoring(cfg, data):
    """Bound possible interference by sample intervals, never by the peer's clock."""
    step = cfg["sample_ms"] * MS
    window = cfg["window_ms"] * MS
    tolerance = cfg["max_lag_ms"] * MS
    # A delayed sampler advances to the next grid point after it wakes.
    # Count missing grid points even if the p99 hides a single long stall.
    skipped = over = 0
    spans = []
    for target, actual in data["samples"]:
        lost = (min(actual, window - 1) - target) // step
        skipped += lost
        late = actual - target > tolerance
        over += late
        if late or lost:
            spans.append((target, actual))
    affected, outside = [], []
    for i, group in enumerate(data["cases"], 1):
        for j, row in enumerate(group, 1):
            if "sent" not in row or row["sent"] == row["end"]:
                continue
            label = f"r{i:04d}.{j}"
            if row["end"] > window:
                outside.append(label)
            # Spans are sorted and disjoint. Check the last one starting
            # strictly before end; abutting intervals do not overlap.
            pos = bisect_left(spans, (row["end"],))
            if pos and spans[pos - 1][1] > row["sent"]:
                affected.append(label)
    return dict(
        mode="off"
        if not data["observe"]
        else "sampled"
        if data["samples"]
        else "no_ticks",
        skipped_ticks=skipped,
        over_limit=over,
        affected_attempts=affected,
        beyond_window=outside,
        attribution="not_established",
    )


def diagnostics(plan, data, idle, evidence):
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
    monitor = monitoring(cfg, data)
    stats = dict(
        schema="bio.embedding-diagnostics.v3",
        monitoring=monitor,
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
        return stats | dict(
            scope="scheduler_only",
            distorted=bool(late or monitor["over_limit"] or monitor["skipped_ticks"]),
        )
    missed = Counter(items[0]["reason"] for items in cases if "sent" not in items[0])
    sent = sum("sent" in r for r in rows)
    skipped_retries = sum("sent" not in r for items in cases for r in items[1:])
    retries = []
    late_retry_results = []
    for index, items in enumerate(cases, 1):
        for previous, current in zip(items, items[1:]):
            if "sent" not in current:
                continue
            due = previous["end"] + cfg["backoff_ms"] * MS
            extra = current["sent"] - due
            retries.append(extra)
            if extra > cfg["max_lag_ms"] * MS:
                late_retry_results.append(f"r{index:04d}")
    distorted = bool(
        late
        or missed
        or skipped_retries
        or late_retry_results
        or monitor["affected_attempts"]
    )
    restricted = distorted or evidence == "insufficient"
    return stats | dict(
        scope="diagnostic_only" if restricted else "caller_observation",
        policy_evidence=evidence,
        retry_lag=distribution(retries, len(retries) + skipped_retries),
        late_retries=len(late_retry_results),
        late_retry_results=sorted(set(late_retry_results)),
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
        f"计划 {stats['planned']} 项，首次调度或发送超出迟发容限 {stats['late']} 项。",
    ]
    monitor = stats["monitoring"]
    if monitor["mode"] == "sampled":
        lines.append(
            f"采样超限 {monitor['over_limit']} 次，跳过 {monitor['skipped_ticks']} 个采样点，与收包重叠的尝试 {len(monitor['affected_attempts'])} 次。"
        )
    else:
        lines.append("没有事件循环采样证据，无法排除客户端停顿。")
    if report:
        lines.append(
            f"跨出采样窗口的尝试 {len(monitor['beyond_window'])} 次。仅报告客户端时延，不能据此归因到服务端。"
        )
    if stats["distorted"]:
        lines.append("发压失真。仅供诊断，不能据此评价服务。")
    metrics = {"调度唤醒偏差": stats["wake"], "采样偏差": stats["samples"]}
    if report:
        if stats["policy_evidence"] == "insufficient":
            lines.append("相同时刻的先后证据不足。仅供诊断，不能据此评价服务。")
        lines.append(
            f"重试迟发 {stats['late_retries']} 次，受影响结果为 {', '.join(stats['late_retry_results']) or '无'}。"
        )
        metrics["退避结束至重试发送"] = stats["retry_lag"]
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
    idle, evidence = validate(plan, data)
    stats = diagnostics(plan, data, idle, evidence)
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
