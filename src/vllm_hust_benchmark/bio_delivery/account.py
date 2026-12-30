"""One production path from checked evidence to a deterministic business report."""

from collections import Counter, defaultdict

from .contract import read


def aliases(keys, prefix):
    # Ordinals are local to one archive. Never render caller-controlled labels.
    return {key: f"{prefix}{n}" for n, key in enumerate(sorted(set(keys)), 1)}


def resources(intervals):
    closed = defaultdict(list)
    missing = Counter()
    for device, begin, end in intervals:
        if end is None:
            missing[device] += 1
        else:
            closed[device].append((begin, end))
    devices = []
    visible = 0
    for device, label in aliases(closed.keys() | missing.keys(), "d").items():
        duration = 0
        stop = 0
        for begin, end in sorted(closed[device]):
            if end > stop:
                duration += end - max(begin, stop)
                stop = end
        devices.append(
            dict(device=label, visible=duration, open_intervals=missing[device])
        )
        visible += duration
    state = "absent" if not devices else "partial" if missing else "recorded"
    return dict(
        state=state,
        devices=devices,
        visible_device_time=visible if devices else None,
        total_device_time=visible if state == "recorded" else None,
    )


def distribution(values, planned):
    ordered = sorted(values)
    n = len(ordered)

    def rank(p):
        return ordered[(p * n + 99) // 100 - 1] if n else None

    return dict(planned=planned, observed=n, p95=rank(95), p99=rank(99))


def judge(target, row, verdict):
    reasons = []
    if row.fields - target.fields:
        reasons.append("unauthorized_fields")
    if row.outcome != "delivered":
        reasons.append(
            "missing_terminal" if row.outcome == "unfinished" else row.outcome
        )
    else:
        if target.fields - row.fields:
            reasons.append("missing_fields")
        if target.criterion is None:
            reasons.append("missing_criterion")
        if verdict != "pass":
            reasons.append("quality_failed" if verdict == "fail" else "quality_unknown")
        if row.end > target.due:
            reasons.append("late")
    return reasons


def result_row(target, attempts, quality, ids, requests, earliest_send):
    # Arrival order in a file is not evidence of delivery order.
    rows = []
    eligible = None
    uncertain = not attempts
    deliveries = 0
    for key, row in sorted(
        attempts, key=lambda pair: (pair[1].end is None, pair[1].end, pair[0])
    ):
        verdict = quality.get(key, "unknown") if row.outcome == "delivered" else None
        reasons = judge(target, row, verdict)
        if row.outcome == "delivered":
            deliveries += 1
            if deliveries > 1:
                reasons.append("repeat_delivery")
            if row.fields == target.fields:
                if verdict == "pass" and eligible is None:
                    eligible = (row.end, ids[key])
                if verdict == "unknown" and row.end <= target.due:
                    uncertain = True
        if row.outcome == "unfinished":
            # Feasibility only. An inferred lower bound is never a timing sample.
            bound = max(
                earliest_send.get(row.request, target.arrival),
                row.sent or 0,
                row.first or 0,
            )
            uncertain |= bound <= target.due
        rows.append(
            dict(
                attempt=ids[key],
                request=requests.get(row.request),
                sent=row.sent,
                first=row.first,
                end=row.end,
                outcome=row.outcome,
                quality=verdict,
                reasons=reasons,
            )
        )
    reasons = sorted({reason for row in rows for reason in row["reasons"]})
    if not rows:
        reasons.append("no_record")
    if "unauthorized_fields" in reasons:
        eligible = None
        uncertain = False
    end, selected = eligible if eligible else (None, None)
    on_time = end is not None and end <= target.due
    state = "on_time" if on_time else "unknown" if uncertain else "not_met"
    return dict(
        arrival=target.arrival,
        due=target.due,
        qualified=end is not None,
        qualified_at=end,
        selected_attempt=selected,
        on_time=on_time,
        state=state,
        reasons=reasons,
        attempts=rows,
    )


def group_row(label, members):
    states = {m["state"] for m in members}
    state = (
        "not_met"
        if "not_met" in states
        else "unknown"
        if "unknown" in states
        else "on_time"
    )
    last = (
        max(m["qualified_at"] for m in members)
        if all(m["qualified"] for m in members)
        else None
    )
    return dict(
        group=label,
        results=[m["result"] for m in members],
        state=state,
        completed_at=last,
    )


def timings(results):
    """Use the first complete response per result, independent of its quality."""
    send, service, elapsed = [], [], []
    for result in results:
        attempts = result["attempts"]
        sent = [r["sent"] for r in attempts if r["sent"] is not None]
        if sent:
            send.append(min(sent) - result["arrival"])
        delivered = next((r for r in attempts if r["outcome"] == "delivered"), None)
        if delivered:
            elapsed.append(delivered["end"] - result["arrival"])
            if delivered["sent"] is not None:
                service.append(delivered["end"] - delivered["sent"])
    n = len(results)
    return dict(
        arrival_to_send=distribution(send, n),
        send_to_delivery=distribution(service, n),
        arrival_to_delivery=distribution(elapsed, n),
        without_delivery=n - len(elapsed),
    )


def account(plan_bytes: bytes, event_bytes: bytes) -> dict:
    unit, targets, attempts, quality, intervals, earliest_send = read(
        plan_bytes, event_bytes
    )
    group_ids = aliases((t.group for t in targets.values()), "g")
    attempt_ids = aliases(attempts, "a")
    requests = aliases((r.request for r in attempts.values() if r.request), "q")
    by_result = defaultdict(list)
    for key, row in attempts.items():
        by_result[row.result].append((key, row))

    results, members = [], defaultdict(list)
    for key, label in aliases(targets, "r").items():
        target = targets[key]
        group = group_ids[target.group]
        item = result_row(
            target, by_result[key], quality, attempt_ids, requests, earliest_send
        )
        item.update(result=label, group=group)
        results.append(item)
        members[group].append(item)
    groups = [group_row(g, members[g]) for g in group_ids.values()]
    complete = sum(g["state"] == "on_time" for g in groups)
    unknown = sum(g["state"] == "unknown" for g in groups)
    cost = resources(intervals)
    counts = dict(
        planned_results=len(results),
        observation_rows=len(attempts),
        attempt_count=sum(row.outcome != "not_sent" for row in attempts.values()),
        qualified_unique=sum(r["qualified"] for r in results),
        on_time_unique=sum(r["on_time"] for r in results),
        complete_groups=complete,
        group_count=len(groups),
        unknown_groups=unknown,
        confirmed_group_rate=complete / len(groups) if groups else None,
        total_device_time=cost["total_device_time"],
    )
    return dict(
        schema="bio.delivery-report.v1",
        unit=unit,
        counts=counts,
        groups=groups,
        results=results,
        timings=timings(results),
        resources=cost,
        scope=dict(
            processing="evaluated",
            comparison="not_comparable",
            benefit="not_evaluated",
            release="not_provided",
        ),
    )
