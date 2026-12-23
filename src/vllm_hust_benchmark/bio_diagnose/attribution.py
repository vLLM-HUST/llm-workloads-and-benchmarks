"""Classify observations, never turn a correlated signal into a hardware diagnosis."""

from collections import Counter


def explain(r, limit_ns):
    if r["state"] == "missed":
        return "driver.missed"
    if r["origin"] == "benchmark":
        return "benchmark.limiter"
    if r["state"] == "rejected":
        return "service.rejected"
    if r["state"] != "ok":
        return "service.error"
    if not r["valid"]:
        return "quality.invalid"
    if r["trace_gap"]:
        return "trace.unavailable"
    if r.get("pool_late"):
        return "driver.pool_saturated"
    if r["late"]:
        return "driver.late"
    if r["total_ns"] > limit_ns:
        if "unresolved" in r["phases_ns"]:
            return "deadline.unresolved"
        # Only label a single segment if its duration alone is sufficient.
        candidates = [k for k, x in r["phases_ns"].items() if x > limit_ns]
        if len(candidates) == 1:
            return "deadline." + candidates[0]
        return "deadline.multiple"
    if not r["inside"]:
        return "after_cutoff"
    return "qualified"


def attribute(rows, resources, settings):
    counts = Counter()
    examples = {}
    for row in rows:
        label = explain(row, settings["deadline_ms"] * 10**6)
        counts[label] += 1
        row["observation"] = label
        if label not in examples or examples[label]["total_ns"] < row["total_ns"]:
            examples[label] = dict(id=row["id"], total_ns=row["total_ns"])
    signals = []
    if resources["cgroup"]["nr_throttled"]:
        signals.append("container_cpu_throttled")
    if resources["warnings"]:
        signals.append("resource_evidence_incomplete")
    return dict(counts=dict(counts), worst=examples, signals=signals, root_cause=None)


def pressure(pairs, workers, late_ms):
    """Count outstanding operations at submission, including work started before a stall."""
    from bisect import bisect_right
    from ..bio_acquire import require

    missed = []
    starts = sorted(c["started"] for c, r in pairs)
    ends = sorted(c["ended"] for c, r in pairs)
    for c, r in pairs:
        at = c["dispatched"]
        active = bisect_right(starts, at) - bisect_right(ends, at)
        if c["started"] == at:
            active -= 1
        require(0 <= active <= workers, "Impossible client concurrency")
        r["in_service_at_dispatch"] = active
        exhausted = active == workers and c["started"] - at > late_ms * 10**6
        r["pool_late"] = bool(r["late"] and exhausted)
        if r.get("state") == "missed":
            missed.append(
                dict(
                    id=c["id"],
                    busy=active,
                    wait_ns=c["started"] - at,
                    exhausted=exhausted,
                )
            )
    return dict(
        workers=workers,
        missed=missed,
        max_busy_at_submit=max(r["in_service_at_dispatch"] for _, r in pairs),
        pool_late=sum(r["pool_late"] for _, r in pairs),
    )


def driver_decision(windows, calibration_ok):
    from ..bio_acquire import require

    cases = {}
    issues = []
    if not calibration_ok:
        issues.append("driver.not_calibrated")
    for kind in ("delayed_echo", "pressure"):
        group = [w for w in windows if w["spec"]["kind"] == kind]
        require(
            [w["spec"]["arm"] for w in group] == list("ABBA"),
            "Unpaired pressure comparison",
        )
        for arm in "AB":
            pair = [w for w in group if w["spec"]["arm"] == arm]
            results = {
                k: sum(w["totals"][k] for w in pair)
                for k in ("sent", "unsent", "valid", "late", "invalid")
            }
            results["pool_late"] = sum(w["pressure"]["pool_late"] for w in pair)
            if arm == "B" and (results["pool_late"] or results["unsent"]):
                issues.append(kind + ".saturation")
            if kind == "delayed_echo" and (
                (arm == "B" and results["late"])
                or (arm == "A" and any(not w["pressure"]["pool_late"] for w in pair))
            ):
                issues.append("control." + arm)
            cases[kind + "_" + arm] = results
    for w in windows:
        spec, totals = w["spec"], w["totals"]
        # A recorded deadline expiry differs from an unaccounted request.
        # Old-arm real traffic with expired slots still requires review and
        # cannot be used to compare performance, even when fully reconciled.
        expected = totals["planned"]
        if spec.get("arm") == "A" and spec["kind"] in ("delayed_echo", "pressure"):
            missed = w["pressure"].get("missed", [])
            if len(missed) == totals["unsent"] and all(m["exhausted"] for m in missed):
                expected -= totals["unsent"]
        if spec["kind"] in ("warm", "recovery") and w["status"] != "passed":
            issues.append(spec["kind"] + ".failed")
        if (
            w["resources"]["warnings"]
            or totals["trace_gaps"]
            or expected <= 0
            or totals["sent"] != expected
            or totals["valid"] != expected
        ):
            issues.append("incomplete_evidence")
            break
    review = [
        tag + ".invalid_load"
        for tag in ("pressure_A", "pressure_B")
        if cases[tag]["unsent"] or cases[tag]["late"]
    ]
    return dict(
        status="blocked" if issues else "review" if review else "passed",
        calibrated=calibration_ok,
        issues=issues,
        review=review,
        cases=cases,
        capacity=None,
        release_authorized=False,
        performance_gain=None,
    )


def late_evidence(pairs, observations):
    """Bracket a late submission with cgroup reads, without inferring task scheduling."""
    output = []
    for c, r in pairs:
        if not r["late"]:
            continue
        wait = dict(
            dispatch=c["dispatched"] - c["due"],
            executor=c["started"] - c["dispatched"],
            submit=c["sent"] - c["started"],
        )
        prior = next(
            (o["host"] for o in reversed(observations) if o["host"]["ns"] <= c["due"]),
            None,
        )
        later = next(
            (o["host"] for o in observations if o["host"]["ns"] >= c["sent"]), None
        )
        interval = None
        if prior and later:
            interval = dict(
                from_ns=prior["ns"],
                to_ns=later["ns"],
                periods=later["cpu"]["nr_periods"] - prior["cpu"]["nr_periods"],
                throttled=later["cpu"]["nr_throttled"] - prior["cpu"]["nr_throttled"],
            )
        output.append(
            dict(
                id=r["id"],
                busy=r["in_service_at_dispatch"],
                pool_late=r["pool_late"],
                stages_ns=wait,
                lag_ns=r["lag_ns"],
                cgroup_interval=interval,
            )
        )
    return output
