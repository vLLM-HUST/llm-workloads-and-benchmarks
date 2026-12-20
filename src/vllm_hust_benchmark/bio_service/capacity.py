"""Rebuild load, success, work and service-level goodput from original clocks."""

import math
from collections import Counter
from ..bio_acquire import require
from .audit import ordered, unique
from .common import rows
from .load import NS, capacity_plan, planned, token


def percentile(xs, q):
    return sorted(xs)[math.ceil(q * len(xs)) - 1] if xs else None


def overlap(intervals):
    current = peak = 0
    for _, change in sorted(
        [(a, 1) for a, b in intervals] + [(b, -1) for a, b in intervals]
    ):
        current += change
        peak = max(peak, current)
    return peak


def reduce_window(spec, window, clients, records, settings, missed):
    begin, end = window["begin"], window["end"]
    require(end > begin, "Empty window")
    seconds = (end - begin) / NS
    index = window["index"]
    n = planned(spec)
    open_loop = "rate" in spec
    if open_loop:
        require(end - begin == spec["seconds"] * NS, "Changed open window")
    times = []
    successful = []
    on_time = []
    states = Counter()
    final = Counter()
    checked = []
    engine = []
    sent = late = 0
    lane_ends = {}
    arrivals = []
    for slot in range(n):
        key = token(index, slot)
        due = begin + slot * NS // spec["rate"] if open_loop else None
        if key in missed:
            row = missed[key]
            require(
                open_loop
                and key not in clients
                and row["due"] == due
                and row["state"] == "missed"
                and row["observed"] >= end,
                "False unsent receipt",
            )
            states["unsent"] += 1
            continue
        require(key in clients, "Missing planned request")
        c = clients[key]
        r = records[key]
        require(c["due"] == due and c["action"] == "call", "Wrong request schedule")
        ordered(due or begin, c["started"], c["ended"], window["after"]["ns"])
        if not open_loop:
            lane = slot % spec["lanes"]
            ordered(lane_ends.get(lane, begin), c["started"], c["ended"], end)
            lane_ends[lane] = c["ended"]
        if c["sent"] > end:
            require(open_loop, "Unexpected closed-loop overrun")
            states["unsent"] += 1
        else:
            sent += 1
            states[c["state"] if c["ended"] <= end else "inflight"] += 1
        if due is not None:
            delay = (c["sent"] - due) / 1e6
            arrivals.append(delay)
            late += int(delay > settings["late_ms"])
        final[c["state"]] += 1
        if "admit" in r:
            engine.append((r["admit"], r["finish"]))
        if c["state"] == "ok":
            require(r["quality"]["passed"], "Quality mismatch")
            checked.append(r)
            duration = (c["ended"] - (due or c["started"])) / 1e6
            times.append(duration)
            if c["ended"] <= end:
                successful.append(r)
                if duration <= settings["slo_ms"]:
                    on_time.append(r)
    require(
        sum(states.values()) == n and n == sent + states["unsent"],
        "Inconsistent request ledger",
    )
    if not open_loop:
        require(max(lane_ends.values()) == end, "Shortened closed-loop window")
    enough = seconds >= settings["p99_min_s"] and len(times) >= settings["p99_min_n"]
    memory = window["after"]["worker"]
    p95 = percentile(times, 0.95)
    return dict(
        index=index,
        **spec,
        planned=n,
        sent=sent,
        late=late,
        window_s=seconds,
        at_cutoff=dict(states),
        after_drain=dict(final),
        not_sent=n - sent,
        successes=len(successful),
        good=len(on_time),
        checked=len(checked),
        latency_ms={
            str(p): percentile(times, p / 100) if p != 99 or enough else None
            for p in (50, 90, 95, 99)
        },
        send_delay_p95_ms=percentile(arrivals, 0.95),
        client_p95_ms=percentile([r["latency_ms"] for r in checked], 0.95),
        admission_queue_p95_ms=percentile([r["queue_ms"] for r in checked], 0.95),
        engine_p95_ms=percentile([r["engine_ms"] for r in checked], 0.95),
        peak_engine_outstanding=overlap(engine),
        jobs_s=len(successful) / seconds,
        goodput_s=len(on_time) / seconds,
        tokens_s=sum(r["quality"]["tokens"] for r in successful) / seconds,
        errors={
            k: final[k] / sum(final.values()) if final else None
            for k in ("timeout", "error", "rejected", "cancelled")
        },
        peak_allocated=memory["peak_allocated_bytes"],
        peak_reserved=memory["peak_reserved_bytes"],
        end_rss=memory["rss_bytes"],
        qualifies=bool(
            sent == n
            and not late
            and final["ok"] == n
            and p95 is not None
            and p95 <= settings["slo_ms"]
        ),
    )


def schedule_rows(root, specs, windows, fixture, clients, records, settings):
    require(len(specs) == len(windows), "Incomplete load windows")
    client = unique(clients)
    rec = unique(records)
    missed = (
        unique(rows(root / "missed.jsonl")) if (root / "missed.jsonl").exists() else {}
    )
    require(
        len(client) + len(missed) == sum(planned(s) for s in specs),
        "Incorrect planned count",
    )
    names = sorted(fixture["cases"])
    result = []
    for i, (spec, w) in enumerate(zip(specs, windows, strict=True)):
        require(w["index"] == i, "Changed window order")
        for slot in range(planned(spec)):
            k = token(i, slot)
            if k in client:
                require(client[k]["case"] == names[slot % len(names)], "Wrong workload")
        result.append(reduce_window(spec, w, client, rec, settings, missed))
    return result


def capacity(root, plan, windows, fixture, clients, records):
    settings = plan["schedule"]
    require(settings == capacity_plan(**settings["grid"]), "Changed capacity plan")
    result = schedule_rows(
        root, settings["windows"], windows, fixture, clients, records, settings
    )
    require(result[0]["after_drain"] == {"ok": 2}, "Warmup failed")
    passed = []
    for rate in settings["grid"]["rates"]:
        trials = [r for r in result if r.get("rate") == rate]
        if not all(r["qualifies"] for r in trials):
            break
        passed.append(rate)
    return dict(
        curve=result,
        qualified_grid_rps=passed,
        highest_contiguous_rps=max(passed, default=None),
        slo_ms=settings["slo_ms"],
    )
