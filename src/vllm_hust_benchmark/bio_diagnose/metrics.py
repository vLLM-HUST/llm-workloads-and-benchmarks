"""Pure summaries. End-to-end SLOs, terminal counts and elapsed times have different denominators."""

from collections import Counter
from math import ceil
from statistics import geometric_mean, median
from ..bio_acquire import require
from .plan import ORDERS


def quantile(xs, q=95):
    return sorted(xs)[ceil(q * len(xs) / 100) - 1] if xs else None


def stats(rows, span, settings):
    deadline = settings["deadline_ms"] * 10**6
    sent = [x for x in rows if x["state"] != "missed"]
    ok = [x for x in sent if x["state"] == "ok"]
    slow = [x for x in ok if x["total_ns"] > deadline]
    valid = [x for x in ok if x["valid"]]
    good = [x for x in valid if x["inside"] and x["total_ns"] <= deadline]
    lag = [x["lag_ns"] / 1e6 for x in sent if x["lag_ns"] is not None]
    latency = [x["total_ns"] / 1e6 for x in ok]
    phases = {}
    for k in sorted({k for x in ok for k in x["phases_ns"]}):
        samples = [x["phases_ns"][k] for x in ok if k in x["phases_ns"]]
        phases[k] = dict(
            n=len(samples),
            p95_ms=quantile(samples) / 1e6,
            sum_ns=sum(samples),
            alone_over=sum(x > deadline for x in samples),
        )
    require(
        sum(p["sum_ns"] for p in phases.values()) == sum(x["total_ns"] for x in ok),
        "Phase imbalance",
    )
    tally = Counter(r["state"] for r in sent)
    at_cutoff = Counter(r["state"] for r in sent if r["inside"])
    pending = len(sent) - sum(at_cutoff.values())
    return dict(
        planned=len(rows),
        sent=len(sent),
        unsent=len(rows) - len(sent),
        after_drain=dict(tally),
        cutoff=dict(at_cutoff),
        inflight=pending,
        successful=len(ok),
        valid=len(valid),
        invalid=len(ok) - len(valid),
        good=len(good),
        goodput_s=len(good) / span,
        units_s=sum(x["units"] for x in good) / span,
        late=sum(x["late"] for x in sent),
        lag_p99_ms=quantile(lag, 99),
        lag_max_ms=max(lag, default=None),
        p50_ms=median(latency) if latency else None,
        p95_ms=quantile(latency),
        p99_ms=quantile(latency, 99) if span >= 30 and len(latency) >= 100 else None,
        trace_gaps=sum(x["trace_gap"] for x in sent),
        over_deadline=len(slow),
        over_deadline_after_submit=sum(
            r["total_ns"] - (r["lag_ns"] or 0) > deadline for r in slow
        ),
        benchmark_rejected=sum(r["origin"] == "benchmark" for r in sent),
        service_rejected=sum(
            r["origin"] == "service" and r["state"] == "rejected" for r in sent
        ),
        waiting_over=sum(
            r["phases_ns"].get("queue", r["phases_ns"].get("lock_wait", 0)) >= deadline
            for r in ok
        ),
        phases=phases,
    )


def verdict(a, s, kind):
    if a["late"] or a["unsent"]:
        return "invalid_load"
    if a["trace_gaps"]:
        return "incomplete"
    if a["invalid"]:
        return "invalid_output"
    if kind == "burst":
        return "diagnostic"
    if a["valid"] != a["planned"] or not a["valid"]:
        return "target_missed"
    if kind in ("pre", "post"):
        return (
            "passed" if a["lag_p99_ms"] <= s["calibration_p99_ms"] else "invalid_load"
        )
    return "target_missed" if a["p95_ms"] > s["deadline_ms"] else "passed"


def exposure(windows, settings):
    """Block-level paired effects. An invalid quartet invalidates the aggregate."""
    source = [w for w in windows if w["spec"]["kind"] == "observer"]
    require(len(source) == 16, "Wrong exposure count")
    records = []
    for block, order in enumerate(ORDERS):
        group = [w for w in source if w["spec"]["block"] == block]
        require("".join(w["spec"]["cell"] for w in group) == order, "Wrong crossover")
        valid = all(
            not w["resources"]["warnings"]
            and w["status"] in ("passed", "target_missed")
            and w["totals"]["valid"] == w["totals"]["planned"]
            and (w["totals"]["p50_ms"] or 0) > 0
            for w in group
        )
        v = {w["spec"]["cell"]: w["totals"]["p50_ms"] for w in group}
        ratios = None
        if valid:
            a, b, c, d = (v[k] for k in "ABCD")
            ratios = dict(
                trace=b / a, sampling=c / a, combined=d / a, interaction=d * a / (b * c)
            )
        records.append(dict(block=block, order=order, p50_ms=v, ratios=ratios))
    effects = {}
    if all(x["ratios"] for x in records):
        for k in records[0]["ratios"]:
            series = [v["ratios"][k] for v in records]
            effects[k] = dict(
                geomean=geometric_mean(series),
                above_one=sum(x > 1 for x in series),
                minimum=min(series),
                maximum=max(series),
            )
    review = (
        not effects
        or effects["combined"]["geomean"] > 1 + settings["observer_review_pct"] / 100
    )
    return dict(
        blocks=records,
        effects=effects,
        review=review,
        valid=bool(effects),
        causal=False,
    )


def capacity(windows, mode, calibrated):
    grid = {}
    high = 0
    for k in range(1, 7):
        pair = [
            w
            for w in windows
            if w["spec"]["mode"] == mode
            and w["spec"]["kind"] == "grid"
            and w["spec"]["rate"] == k
        ]
        require([w["spec"]["repeat"] for w in pair] == [0, 1], "Missing grid pair")
        states = [w["status"] for w in pair]
        outcome = next(
            (
                v
                for v in (
                    "invalid_load",
                    "incomplete",
                    "invalid_output",
                    "target_missed",
                )
                if v in states
            ),
            "passed",
        )
        grid[str(k)] = dict(
            states=states,
            observed=outcome,
            result=outcome if calibrated else "uncalibrated",
        )
        if high == k - 1 and outcome == "passed":
            high = k
    return dict(
        grid=grid, continuous_rps=high if calibrated else None, highest_tested=6
    )


def evaluate(windows, settings, calibration_ok):
    issues = []

    def add(reason, level="blocked", index=None):
        issues.append(dict(reason=reason, level=level, index=index))

    if not calibration_ok:
        add("driver.not_calibrated")
    grids = {m: capacity(windows, m, calibration_ok) for m in ("native", "http")}
    for w in windows:
        i = w["index"]
        spec = w["spec"]
        a = w["totals"]
        kind = spec["kind"]
        if a["trace_gaps"]:
            add("timeline.missing", index=i)
        if a["invalid"]:
            add("quality.failed", index=i)
        if w["resources"]["warnings"]:
            add("resources.missing_or_unverified", index=i)
        if spec["mode"] != "calibration" and not a["successful"]:
            add("no_success", index=i)
        if a["after_drain"].get("error"):
            add("transport.error", index=i)
        if w["status"] not in ("passed", "diagnostic"):
            required = kind not in ("observer", "burst", "stress") and (
                kind != "grid" or spec["rate"] <= settings["required_rps"]
            )
            add(kind + "." + w["status"], "blocked" if required else "info", i)
        if kind == "mixed":
            for name, s in w["groups"].items():
                if verdict(s, settings, "mixed") != "passed" or s["waiting_over"]:
                    add("mixed." + name + ".not_isolated", index=i)
    (sustain,) = [w for w in windows if w["spec"]["kind"] == "sustain"]
    values = [s["p95_ms"] for s in sustain["slices"]]
    spread = (
        (max(values) - min(values)) / median(values)
        if len(values) == 5 and all(values)
        else None
    )
    if spread is None or spread > settings["spread"]:
        add("sustain.unstable", "review")
    if sustain["totals"]["waiting_over"]:
        add("sustain.wait")
    cost = exposure(windows, settings)
    if cost["review"]:
        add("overhead.excess" if cost["valid"] else "overhead.uncertain", "review")
    levels = {i["level"] for i in issues}
    status = (
        "blocked"
        if "blocked" in levels
        else "review"
        if "review" in levels
        else "passed"
    )
    return dict(
        status=status,
        issues=issues,
        capacity=grids,
        spread=spread,
        calibrated=calibration_ok,
        observer=cost,
        release_authorized=False,
        performance_gain=None,
    )
