"""Independent stdlib audit of v1 and v2 observations. No client or accounting imports."""

import argparse
from collections import Counter
from datetime import datetime
from decimal import Decimal, localcontext
import re
from hashlib import sha256
import json
import math
from pathlib import Path
import sys


def sha(raw):
    return sha256(raw).hexdigest()


def decimal_score(a, b):
    # Normalize independently in decimal arithmetic. Increase precision for
    # large exponent spans and for differences smaller than a float ULP.
    with localcontext() as ctx:
        x = [Decimal(str(v)) for v in a]
        y = [Decimal(str(v)) for v in b]

        def dot(v, w):
            return sum(i * j for i, j in zip(v, w, strict=True))

        # Up to 8192 terms, magnitudes 5e-324 ... 1e100. The root is
        # evaluated before rounding the displayed score, never the verdict.
        ctx.prec = 2600
        return dot(x, y) / (dot(x, x) * dot(y, y)).sqrt()


def score(a, b):
    return float(decimal_score(a, b))


def policy_audit(plan, cap, check):
    """Construct a witness order independently from the collector."""
    cfg = plan["limits"]
    ms = 10**6
    finish = cfg["window_ms"] * ms
    final = finish + cfg["drain_ms"] * ms
    threshold = cfg["stop_errors"]
    gaps = False
    modern = cap["schema"] == "bio.embedding-capture.v2"

    def insist(code, ok):
        if not ok:
            check("policy." + code, True, False)

    def inspect(row, case=None):
        start, end = row["start"], row["end"]
        reason = row["reason"]
        settled = row.get("settled", end)
        warm = case is None
        limit = cap["warmup_ns" if warm else "drained_ns"]
        insist("ordered", 0 <= start <= end <= settled <= limit)
        insist("version", modern or "settled" not in row)
        if warm:
            insist("preflight", reason not in ("capacity", "window", "stopped", "idle"))
        cutoffs = {"timeout": start + cfg["timeout_ms"] * ms}
        if not warm:
            cutoffs["drain"] = final
            if "cancel_ms" in case:
                cutoffs["cancelled"] = case["cancel_ms"] * ms
        first = min(cutoffs.values())
        source = [name for name in cutoffs if cutoffs[name] == first][-1]
        cancel = cutoffs.get("cancelled", final + 1)
        if "sent" in row:
            insist(
                "send",
                start <= row["sent"] <= row.get("first", end) <= end
                and row["sent"] < first
                and (warm or row["sent"] < finish),
            )
            insist(
                "sent_reason", reason not in ("capacity", "window", "stopped", "idle")
            )
        elif (
            not warm
            and "settled" not in row
            and (
                modern
                or (
                    start == end
                    and reason in ("idle", "capacity", "cancelled", "window", "stopped")
                )
            )
        ):
            insist("immediate", end == start)
            if reason not in ("idle", "stopped"):
                direct = "capacity"
                if start >= cancel:
                    direct = "cancelled"
                if start >= finish and (not modern or finish <= cancel):
                    direct = "window"
                insist("skip_reason", direct == reason)
            return False
        insist("settlement", ("settled" in row) == modern)
        insist("admission", warm or start < min(finish, cancel))
        insist("occupant", reason not in ("idle", "capacity"))
        if reason in cutoffs:
            insist("timer", reason == source and end >= first)
            if "sent" not in row and not warm and first >= finish:
                insist("timer_order", end > first)
        elif reason == "window":
            insist("window", end >= finish and (not modern or first >= finish))
        elif reason != "stopped":
            insist("expiry", reason not in ("cancelled", "drain") and end <= first)
        return True

    warm = cap["warmup"]
    idle = cap["endpoint_sha256"] is None
    previous = 0
    failed = False
    for r in warm:
        insist("warm_order", not failed and r["start"] >= previous)
        inspect(r)
        previous = r.get("settled", r["end"])
        failed = r["reason"] != "complete"
    wanted = 0 if idle else cfg["warmup"]
    insist("warm_count", len(warm) <= wanted and (failed or len(warm) == wanted))
    # Identify operations by plan position, never by dict equality.
    records, starts, ends, links = {}, {}, {}, {}
    errors, must_retry, must_stop = set(), set(), set()
    capacity = set()
    for i, (case, rows) in enumerate(zip(plan["cases"], cap["cases"], strict=True)):
        insist("attempt_limit", 1 <= len(rows) <= (1 if idle else cfg["max_attempts"]))
        earliest = case["arrival_ms"] * ms
        for j, r in enumerate(rows):
            k = (i, j)
            records[k] = r
            code = r["reason"]
            insist("start", r["start"] >= earliest)
            insist("idle", (code == "idle") == idle)
            occupied = inspect(r, case)
            insist("warm_gate", not failed or (code == "stopped" and not occupied))
            released = r.get("settled", r["end"])
            if occupied:
                starts[k], ends[k] = r["start"], released
                if code not in ("complete", "stopped") and (
                    code != "window" or not modern
                ):
                    errors.add(k)
            if code == "capacity":
                capacity.add(k)
            if (
                j
                and ends.get((i, j - 1)) == r["start"]
                and (occupied or code == "capacity")
            ):
                links[k] = (i, j - 1)
            due = r["end"] + ms * cfg["backoff_ms"]
            earliest = max(released, due)
            eligible = (
                code == "http"
                and r.get("status") in (503, 429)
                and j + 1 < cfg["max_attempts"]
                and due < finish
                and due < case.get("cancel_ms", cfg["window_ms"]) * ms
            )
            if eligible:
                (must_retry if j + 1 < len(rows) else must_stop).add(k)
            else:
                insist("retry_eligibility", j + 1 == len(rows))

    # Arrange errors by release, then required retries, then flexible
    # releases (old occupants first), then suppressed retries.
    order = sorted(
        errors,
        key=lambda k: (ends[k], k not in must_retry, k in must_stop, starts[k], k),
    )
    early = set(order[: threshold - 1])
    insist("retry_stopped", must_retry <= early)
    insist("retry_missing", must_stop.isdisjoint(early))
    stop = ends[order[threshold - 1]] if len(order) >= threshold else None
    for k, r in records.items():
        if r["reason"] == "stopped":
            if not failed:
                insist(
                    "stop_trigger",
                    stop is not None
                    and stop <= r["end"]
                    and (k not in starts or starts[k] <= stop),
                )
                gaps |= stop in (r["start"], r["end"])
        elif stop is not None:
            moment = r["end"] if r["reason"] == "window" else r.get("sent", r["start"])
            insist("after_stop", moment <= stop)
            gaps |= moment == stop
    if stop is not None and sum(ends[k] < stop for k in errors) + 1 < threshold:
        gaps |= any(ends[k] == stop for k in must_retry | must_stop)

    arrivals, departures, denials = {}, {}, {}
    for k, t in starts.items():
        arrivals.setdefault(t, set()).add(k)
        departures.setdefault(ends[k], set()).add(k)
    for k in capacity:
        denials.setdefault(records[k]["start"], set()).add(k)
    live = set()
    slots = cfg["concurrency"]
    for t in sorted(arrivals.keys() | departures.keys() | denials.keys()):
        new = arrivals.get(t, set())
        done = departures.get(t, set())
        denied = denials.get(t, set())
        replaced = {links[k] for k in new | denied if k in links}
        peak = (live | new) - replaced
        gaps |= len(peak) > slots
        if denied:
            insist("capacity", len(peak) >= slots)
        # Keep the trigger, later errors and stopped guards occupied
        # until every start at this instant has been admitted.
        held = set()
        if t == stop:
            held = {
                k
                for k in done
                if (k in errors - early or records[k]["reason"] == "stopped")
            }
        live -= done - held
        if new & done:
            insist("point_slot", len(live) < slots)
        live |= new - (done - held)
        insist("concurrency", len(live) <= slots)
        live -= held
        gaps |= bool(denied and len(live) < slots)
    return "insufficient" if gaps else "consistent"


def ranks(items, n):
    def quantile(percent):
        if items:
            return sorted(items)[math.ceil(percent * len(items) / 100) - 1]

    return dict(planned=n, observed=len(items), p95=quantile(95), p99=quantile(99))


def audit_monitor(cfg, capture):
    period = cfg["sample_ms"] * 10**6
    finish = cfg["window_ms"] * 10**6
    pairs = capture["samples"]
    enabled = capture["observe"]
    total = (finish - 1) // period if enabled else 0
    stalls = []
    over = 0
    for a, b in pairs:
        late = b - a > cfg["max_lag_ms"] * 10**6
        over += late
        if late or a + period <= b and a + period < finish:
            stalls.append((a, b))
    affected, tail = [], []
    # Sweep chronologically, independently of manifest order.
    windows = sorted(
        (r["sent"], r["end"], i, j)
        for i, rows in enumerate(capture["cases"], 1)
        for j, r in enumerate(rows, 1)
        if "sent" in r and r["sent"] < r["end"]
    )
    k = 0
    for begin, end, i, j in windows:
        while k < len(stalls) and stalls[k][1] <= begin:
            k += 1
        if k < len(stalls) and stalls[k][0] < end:
            affected.append(f"r{i:04d}.{j}")
        if end > finish:
            tail.append(f"r{i:04d}.{j}")
    return dict(
        mode="sampled" if pairs else "no_ticks" if enabled else "off",
        skipped_ticks=total - len(pairs),
        over_limit=over,
        affected_attempts=sorted(affected),
        beyond_window=sorted(tail),
        attribution="not_established",
    )


class EvidenceError(ValueError):
    """Reject unusable evidence with a field code, without echoing inputs."""


def need(ok, field):
    if not ok:
        raise EvidenceError(field)


def encode(obj):
    return (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode()


def parse(raw):
    def unique(pairs):
        result = dict(pairs)
        need(len(result) == len(pairs), "json.duplicate")
        return result

    def number(text):
        value = float(text)
        need(math.isfinite(value), "json.nonfinite")
        return value

    return json.loads(
        raw.decode("utf8"),
        object_pairs_hook=unique,
        parse_constant=number,
        parse_float=number,
    )


def read_archive(root, trusted):
    need(root.is_dir() and not root.is_symlink(), "seal.directory")
    paths = list(root.iterdir())
    need(all(p.is_file() and not p.is_symlink() for p in paths), "seal.member_type")
    raw = {p.name: p.read_bytes() for p in paths}
    seal = raw.pop("seal.json")
    need(sha(seal) == trusted, "seal.digest")
    meta = {
        "schema": "bio.delivery-seal.v1",
        "files": {
            name: dict(bytes=len(content), sha256=sha(content))
            for name, content in raw.items()
        },
    }
    need(encode(parse(seal)) == encode(meta), "seal.members")
    return raw


def is_digest(v):
    return isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) is not None


def integer(v):
    return type(v) is int and 0 <= v < 2**63


def valid_vector(vec, n, field):
    need(type(vec) is list and len(vec) == n, field + ".dimensions")
    need(
        all(type(x) in (int, float) and abs(x) <= 1e100 for x in vec),
        field + ".component",
    )
    need(any(vec), field + ".zero_norm")


def bind_source(source):
    public = parse(source.read_bytes())
    need(public["schema"] == "bio.embedding-input.v1", "source.schema")
    model = public.pop("model")
    public.update(schema="bio.embedding-plan.v1", model_sha256=sha(model.encode()))
    for item in public["cases"]:
        value = item.pop("input")
        wire = encode(dict(model=model, input=value, encoding_format="float"))
        item.update(request_sha256=sha(wire), input_sha256=sha(value.encode()))
    return public


def check_clock(stamp):
    shape = r"[0-9]{4}-[0-9]{2}-[0-9]{2}[ T][0-9]{2}:[0-9]{2}:[0-9]{2}(?:[.][0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})"
    need(isinstance(stamp, str) and re.fullmatch(shape, stamp), "capture.utc")
    fmt = "%Y-%m-%d" + stamp[10] + "%H:%M:%S" + (".%f" if "." in stamp else "") + "%z"
    try:
        datetime.strptime(stamp, fmt)
    except ValueError:
        raise EvidenceError("capture.utc") from None


def check_row(r, req, dimensions, field):
    required = {"start", "end", "reason", "request_sha256"}
    need(
        required
        <= r.keys()
        <= required
        | {"settled", "sent", "first", "status", "response_sha256", "vector"},
        field + ".fields",
    )
    need(r["request_sha256"] == req, field + ".request")
    reason = r["reason"]
    body = reason in {"http", "unauthorized", "malformed", "complete"}
    headers = "first" in r
    if not body:
        need(
            reason
            in {
                "capacity",
                "idle",
                "stopped",
                "window",
                "timeout",
                "drain",
                "cancelled",
                "transport",
                "encoding",
                "too_large",
            },
            field + ".reason",
        )
    need(headers == ("status" in r), field + ".headers")
    need(
        headers or not (body or reason in {"encoding", "too_large"}),
        field + ".missing_headers",
    )
    need(
        not headers
        or ("sent" in r and integer(r["status"]) and 100 <= r["status"] <= 599),
        field + ".status",
    )
    if reason in {"http", "malformed", "complete"}:
        need((r["status"] == 200) == (reason != "http"), field + ".http")
    times = [r[k] for k in ("start", "sent", "first", "end", "settled") if k in r]
    need(all(map(integer, times)) and sorted(times) == times, field + ".clocks")
    need(
        body == ("response_sha256" in r)
        and (not body or is_digest(r["response_sha256"])),
        field + ".response_digest",
    )
    need(("vector" in r) == (reason == "complete"), field + ".vector")
    if "vector" in r:
        valid_vector(r["vector"], dimensions, field + ".vector")


def check_capture(plan, cap):
    need(
        set(cap)
        == set(
            "schema utc endpoint_sha256 observe samples warmup cases warmup_ns drained_ns cleanup_end_ns plan_sha256".split()
        ),
        "capture.fields",
    )
    need(
        set(plan)
        == set(
            "schema kind model_sha256 cases limits dimensions min_cosine reference_sha256".split()
        ),
        "plan.fields",
    )
    need(
        all(isinstance(x, list) for x in (cap["warmup"], cap["cases"], plan["cases"])),
        "capture.rows",
    )
    need(
        plan["schema"] == "bio.embedding-plan.v1"
        and plan["kind"] in ("controlled", "service"),
        "plan.schema",
    )
    dimensions = plan["dimensions"]
    need(integer(dimensions) and 1 <= dimensions <= 8192, "plan.dimensions")
    need(
        type(plan["min_cosine"]) in (int, float) and abs(plan["min_cosine"]) <= 1,
        "plan.minimum",
    )
    need(
        is_digest(plan["model_sha256"])
        and (plan["reference_sha256"] is None or is_digest(plan["reference_sha256"])),
        "plan.identity",
    )
    need(
        cap["schema"] in ("bio.embedding-capture.v1", "bio.embedding-capture.v2"),
        "capture.schema",
    )
    need(
        cap["endpoint_sha256"] is None or is_digest(cap["endpoint_sha256"]),
        "capture.endpoint",
    )
    check_clock(cap["utc"])
    cfg = plan["limits"]
    bounds = dict(
        window_ms=(1, 3600000),
        drain_ms=(0, 60000),
        timeout_ms=(1, 60000),
        backoff_ms=(1, 60000),
        warmup=(0, 8),
        concurrency=(1, 64),
        max_attempts=(1, 2),
        max_lag_ms=(0, 60000),
        sample_ms=(5, 60000),
        stop_errors=(1, 2048),
    )
    need(
        cfg.keys() == bounds.keys()
        and all(
            integer(cfg[k]) and lo <= cfg[k] <= hi for k, (lo, hi) in bounds.items()
        ),
        "plan.limits",
    )
    finish = cfg["window_ms"] * 10**6
    need(
        all(integer(cap[k]) for k in ("warmup_ns", "drained_ns", "cleanup_end_ns"))
        and finish <= cap["drained_ns"] <= cap["cleanup_end_ns"],
        "capture.phases",
    )
    need(
        type(cap["observe"]) is bool and type(cap["samples"]) is list,
        "capture.observer",
    )
    next_tick, step = 1, cfg["sample_ms"] * 10**6
    for target, observed in cap["samples"]:
        need(
            cap["observe"]
            and integer(target)
            and integer(observed)
            and target == next_tick * step < finish
            and target <= observed <= cap["drained_ns"],
            "capture.samples",
        )
        next_tick = observed // step + 1
    need(not cap["observe"] or next_tick * step >= finish, "capture.missing_sample")
    cases = plan["cases"]
    need(
        0 < len(cases) == len(cap["cases"]) <= 1024
        and len(cases) * dimensions <= 1048576,
        "plan.denominator",
    )
    for i, r in enumerate(cap["warmup"]):
        check_row(r, cases[0]["request_sha256"], dimensions, f"warmup.{i}")
    for i, (item, rows) in enumerate(zip(cases, cap["cases"], strict=True)):
        need(integer(item["group"]) and 1 <= item["group"] <= 999999, "plan.group")
        need(
            is_digest(item["input_sha256"]) and is_digest(item["request_sha256"]),
            "plan.request",
        )
        arrival = item["arrival_ms"]
        need(
            integer(arrival)
            and integer(item["due_ms"])
            and arrival < cfg["window_ms"]
            and arrival <= item["due_ms"] <= cfg["window_ms"],
            "plan.interval",
        )
        if "cancel_ms" in item:
            need(
                integer(item["cancel_ms"])
                and arrival < item["cancel_ms"] <= cfg["window_ms"] + cfg["drain_ms"],
                "plan.cancel",
            )
        if "reference" in item:
            need(is_digest(plan["reference_sha256"]), "plan.reference_digest")
            valid_vector(item["reference"], dimensions, f"reference.{i}")
        need(isinstance(rows, list) and rows, "capture.attempts")
        for j, r in enumerate(rows):
            check_row(r, item["request_sha256"], dimensions, f"cases.{i}.{j}")


def review(root, trusted, source=None):
    differences = []
    out = dict(
        seal=trusted,
        differences=differences,
        coverage={
            "input_binding": source is not None,
            "unchecked": [
                "summary.md text",
                "server provenance",
                "redacted body contents",
                "deployment identity",
                "absolute wall time",
                "private input limits",
            ],
        },
    )

    def check(label, expected, actual):
        # JSON comparisons must distinguish a boolean from an integer.
        if encode(expected) != encode(actual):
            differences.append(dict(field=label, reason="mismatch"))

    try:
        raw = read_archive(root, trusted)
        plan = parse(raw["workload.json"])
        cap = parse(raw["capture.json"])
        check("workload_digest", sha(raw["workload.json"]), cap["plan_sha256"])
        if source:
            check("source.plan", bind_source(source), plan)
        check_capture(plan, cap)
        idle = cap["endpoint_sha256"] is None
        members = {"workload.json", "capture.json", "diagnostics.json", "summary.md"}
        if not idle:
            members.update(("plan.json", "events.json", "report.json", "scores.json"))
        need(raw.keys() == members, "archive.inventory")
        out["plan"] = cap["plan_sha256"]
        evidence = policy_audit(plan, cap, check)
        out.update(calculate(raw, plan, cap, evidence, check))
    except EvidenceError as exc:
        differences.append(dict(field=str(exc), reason="invalid_evidence"))
    except (
        OSError,
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        RecursionError,
        ArithmeticError,
    ) as exc:
        differences.append(dict(field="archive.structure", reason=type(exc).__name__))
    out["coverage"]["completed"] = "diagnostics" in out
    return out


def calculate(raw, plan, cap, policy, check):
    ms = 10**6
    cases = plan["cases"]
    cfg = plan["limits"]
    n = len(cases)
    idle = cap["endpoint_sha256"] is None
    window = cfg["window_ms"] * ms
    limit = cfg["max_lag_ms"] * ms
    monitor = audit_monitor(cfg, cap)
    wake = [
        rows[0]["start"] - ms * c["arrival_ms"]
        for c, rows in zip(cases, cap["cases"], strict=True)
    ]
    expected = dict(
        schema="bio.embedding-diagnostics.v3",
        clock="monotonic_ns",
        kind=plan["kind"],
        planned=n,
        idle=idle,
        observe=cap["observe"],
        monitoring=monitor,
        warmup_ns=cap["warmup_ns"],
        warmup_count=len(cap["warmup"]),
        window_ns=window,
        drain_ns=cap["drained_ns"] - window,
        cleanup_ns=cap["cleanup_end_ns"] - cap["drained_ns"],
        wake=ranks(wake, n),
        samples=ranks(
            [b - a for a, b in cap["samples"]],
            (window - 1) // (ms * cfg["sample_ms"]) if cap["observe"] else 0,
        ),
    )
    if idle:
        late = sum(t > limit for t in wake)
        expected.update(
            scope="scheduler_only",
            late=late,
            distorted=bool(late or monitor["skipped_ticks"] or monitor["over_limit"]),
        )
        check("diagnostics", expected, parse(raw["diagnostics.json"]))
        return dict(diagnostics=expected)

    # Independent expansion of the public delivery contract. Ordinal IDs
    # are dense over different populations for requests and observations.
    group_ids = {
        g: f"g{k}" for k, g in enumerate(sorted({c["group"] for c in cases}), 1)
    }
    manifests, events, quality, scores, results = [], [], [], [], []
    sends, receive, elapsed, retries, slow = [], [], [], [], []
    missing, terminals = Counter(), Counter()
    sent = drain = references = 0
    grouped = {key: [] for key in group_ids.values()}
    for i, (case, rows) in enumerate(zip(cases, cap["cases"], strict=True), 1):
        key = f"r{i:04d}"
        arrival, due = ms * case["arrival_ms"], ms * case["due_ms"]
        references += int("reference" in case)
        group = group_ids[case["group"]]
        manifests.append(
            dict(
                group=f"g{case['group']:06d}",
                result=key,
                arrival=arrival,
                due=due,
                fields=["embedding"],
                criterion="cosine-v1",
            )
        )
        if "sent" in rows[0]:
            sends.append(rows[0]["sent"] - arrival)
        else:
            missing[rows[0]["reason"]] += 1
        attempts = []
        at = selected = None
        state = "not_met"
        for j, row in enumerate(rows, 1):
            name = f"{key}.{j}"
            code = row["reason"]
            terminals[code] += 1
            transmitted = "sent" in row
            sent += int(transmitted)
            if j > 1 and transmitted:
                lag = row["sent"] - rows[j - 2]["end"] - ms * cfg["backoff_ms"]
                retries.append(lag)
                if lag > limit:
                    slow.append(key)
            aid = f"a{len(events) + 1}"
            verdict = None
            reasons = []
            fields = []
            if code == "complete":
                outcome = "delivered"
                fields = ["embedding"]
                end = row["end"]
                drain += int(end > window)
                elapsed.append(end - arrival)
                receive.append(end - row["sent"])
                value = None
                if "reference" in case:
                    similarity = decimal_score(row["vector"], case["reference"])
                    value = float(similarity)
                    if similarity >= Decimal(str(plan["min_cosine"])):
                        verdict = "pass"
                        at, selected = end, aid
                        if end <= due:
                            state = "on_time"
                    else:
                        verdict = "fail"
                        reasons.append("quality_failed")
                else:
                    verdict = "unknown"
                    reasons.append("quality_unknown")
                    if end <= due:
                        state = "unknown"
                if end > due:
                    reasons.append("late")
                scores.append(dict(attempt=name, cosine=value))
                quality.append(
                    dict(attempt=name, criterion="cosine-v1", verdict=verdict)
                )
            else:
                if not transmitted:
                    outcome = "not_sent"
                elif code in ("drain", "timeout"):
                    outcome = "timeout"
                elif code == "cancelled":
                    outcome = "cancelled"
                elif code == "http" and row["status"] in (401, 403, 429, 503):
                    outcome = "rejected"
                else:
                    outcome = "failed"
                if code == "unauthorized":
                    fields = ["extra"]
                    reasons.append("unauthorized_fields")
                reasons.append(outcome)
            event = dict(attempt=name, result=key, outcome=outcome, fields=fields)
            times = dict(
                sent=row.get("sent"),
                first=row.get("first"),
                end=row["end"] if transmitted else None,
            )
            if transmitted:
                event.update(request=name, **times)
            events.append(event)
            attempts.append(
                dict(
                    attempt=aid,
                    request=f"q{sent}" if transmitted else None,
                    outcome=outcome,
                    quality=verdict,
                    reasons=reasons,
                    **times,
                )
            )
        item = dict(
            result=f"r{i}",
            group=group,
            arrival=arrival,
            due=due,
            qualified_at=at,
            selected_attempt=selected,
            qualified=at is not None,
            on_time=state == "on_time",
            reasons=sorted({reason for a in attempts for reason in a["reasons"]}),
            attempts=attempts,
            state=state,
        )
        results.append(item)
        grouped[group].append(item)
    frozen = dict(schema="bio.delivery-plan.v1", unit="ns", manifest=manifests)
    check("plan", frozen, parse(raw["plan.json"]))
    check(
        "events",
        dict(
            schema="bio.delivery-events.v1",
            plan_sha256=sha(encode(frozen)),
            attempts=events,
            quality=quality,
        ),
        parse(raw["events.json"]),
    )
    observed = parse(raw["scores.json"])
    check("score_count", len(scores), len(observed))
    max_diff = 0.0
    for want, got in zip(scores, observed):
        check("score_keys", sorted(want), sorted(got))
        check("score_attempt", want["attempt"], got["attempt"])
        if want["cosine"] is None:
            check("score_unknown", None, got["cosine"])
        else:
            need(type(got["cosine"]) in (int, float), "score.type")
            max_diff = max(max_diff, abs(got["cosine"] - want["cosine"]))
    check("score_tolerance_1e-12", True, max_diff <= 1e-12)
    groups = []
    for group, members in grouped.items():
        state = (
            "on_time"
            if all(r["on_time"] for r in members)
            else (
                "not_met"
                if any(r["state"] == "not_met" for r in members)
                else "unknown"
            )
        )
        last = (
            max(r["qualified_at"] for r in members)
            if all(r["qualified"] for r in members)
            else None
        )
        groups.append(
            dict(
                group=group,
                results=[r["result"] for r in members],
                state=state,
                completed_at=last,
            )
        )
    complete = sum(g["state"] == "on_time" for g in groups)
    counts = dict(
        planned_results=n,
        observation_rows=len(events),
        attempt_count=sent,
        qualified_unique=sum(r["qualified"] for r in results),
        on_time_unique=sum(r["on_time"] for r in results),
        complete_groups=complete,
        group_count=len(groups),
        unknown_groups=sum(g["state"] == "unknown" for g in groups),
        confirmed_group_rate=complete / len(groups),
        total_device_time=None,
    )
    timings = dict(
        arrival_to_send=ranks(sends, n),
        send_to_delivery=ranks(receive, n),
        arrival_to_delivery=ranks(elapsed, n),
        without_delivery=n - len(elapsed),
    )
    late = sum(t > limit for t in sends)
    distorted = bool(
        late or sent != len(events) or slow or monitor["affected_attempts"]
    )
    scope = (
        "diagnostic_only"
        if distorted or policy == "insufficient"
        else "caller_observation"
    )
    expected.update(
        distorted=distorted,
        scope=scope,
        late=late,
        policy_evidence=policy,
        retry_lag=ranks(retries, len(events) - n),
        late_retries=len(slow),
        late_retry_results=sorted(set(slow)),
        sent_results=len(sends),
        missed=n - len(sends),
        missed_by_reason=dict(missing),
        attempts_sent=sent,
        retries_sent=len(retries),
        skipped_retries=len(events) - n - len(retries),
        terminal_rows=len(events),
        terminal_by_reason=dict(terminals),
        references=references,
        in_drain=drain,
    )
    check("diagnostics", expected, parse(raw["diagnostics.json"]))
    report = dict(
        schema="bio.delivery-report.v1",
        unit="ns",
        counts=counts,
        timings=timings,
        scope=dict(
            benefit="not_evaluated",
            comparison="not_comparable",
            processing="evaluated",
            release="not_provided",
            source=plan["kind"],
            measurement=scope,
        ),
        resources=dict(
            devices=[], state="absent", total_device_time=None, visible_device_time=None
        ),
        results=results,
        groups=groups,
    )
    actual = parse(raw["report.json"])
    check("report.keys", sorted(report), sorted(actual))
    for key, value in report.items():
        check("report." + key, value, actual[key])
    return dict(diagnostics=expected, max_abs_cosine_diff=max_diff, **report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    result = review(args.archive, args.sha256, args.input)
    print(json.dumps(result, sort_keys=True, indent=2))
    sys.exit(int(bool(result["differences"])))
