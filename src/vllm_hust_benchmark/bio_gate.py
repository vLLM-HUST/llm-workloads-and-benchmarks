"""Pure v2 gate for paired trials. Keep legacy release decisions untouched."""

from collections import Counter
import math
from statistics import median

from .bio_acquire import require
from .bio_catalog import fingerprint
from .bio_trial_stats import estimate

VERSION = "bio.gate.v2.0"
METRICS = {
    "peak_allocated_bytes": "worker_window_peak",
    "peak_reserved_bytes": "worker_window_peak",
    "rss_bytes": "worker_boundary_samples",
    "device_peak_bytes": "external_device_peak",
}
PRIORITY = ("eligible", "review", "blocked")


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def interval_tests(bounds, gain, regression):
    require(
        all(number(v) and 0 <= v < 1 for v in (gain, regression)), "Invalid tolerance"
    )
    if bounds is None:
        return dict(protection="unresolved", gain="unresolved", within=None)
    lo, hi = bounds
    require(number(lo) and number(hi) and lo <= hi, "Invalid interval")
    return dict(
        protection="passed"
        if lo >= -regression
        else "failed"
        if hi < -regression
        else "unresolved",
        gain="passed" if lo > gain else "failed" if hi <= gain else "unresolved",
        within=lo >= -regression and hi <= gain,
    )


def status(issues, scope):
    return max(
        (
            x["severity"]
            for x in issues
            if x["severity"] != "info" and x["scope"] in (scope, "both")
        ),
        key=PRIORITY.index,
        default="eligible",
    )


def check_policy(policy, items):
    require(
        set(policy) == {"intent", "quality", "budgets", "release"}
        and policy["intent"] in ("performance", "functional"),
        "Invalid gate policy",
    )
    ids = {i["id"] for i in items}
    require(
        len(ids) == len(items) and sum(i["role"] == "primary" for i in items) == 1,
        "Invalid plan roles",
    )
    require(
        isinstance(policy["quality"], dict) and policy["quality"].keys() <= ids,
        "Unknown quality case",
    )
    for req in policy["quality"].values():
        require(
            isinstance(req, list) and set(req) <= {"validity", "downstream", "score"},
            "Invalid quality requirement",
        )
    require(isinstance(policy["budgets"], list), "Expected budgets")
    seen = set()
    for b in policy["budgets"]:
        require(
            set(b) <= {"case", "metric", "max_bytes", "max_growth"}
            and b["metric"] in METRICS
            and b.get("case") in ids | {None}
            and (b["metric"] != "device_peak_bytes" or not b.get("case")),
            "Invalid memory requirement",
        )
        key = (b["metric"], b.get("case"))
        require(
            key not in seen and ("max_bytes" in b or "max_growth" in b),
            "Duplicate or empty budget",
        )
        seen.add(key)
        if "max_bytes" in b:
            require(
                type(b["max_bytes"]) is int and b["max_bytes"] >= 0,
                "Expected byte limit",
            )
        if "max_growth" in b:
            require(
                number(b["max_growth"]) and b["max_growth"] >= 0,
                "Expected nonnegative relative limit",
            )
    release = policy["release"]
    if release is not None:
        require(
            set(release) == {"promise", "services"}
            and release["promise"] in ("gain", "noninferiority")
            and isinstance(release["services"], list),
            "Expected a release contract",
        )


def service_checks(targets, records, add, revision):
    """Match each path, workload, threshold, revision and replicate independently."""
    result = []
    seen = set()
    for target in targets:
        require(
            set(target) == {"service", "grid", "repeats", "required"}
            and type(target["required"]) is bool,
            "Invalid capacity target",
        )
        service = target["service"]
        require(
            set(service)
            == {
                "route",
                "model",
                "scenario",
                "mode",
                "revision",
                "load",
                "slo_ms",
                "seconds",
            }
            and service["mode"] == "capacity"
            and service["revision"] == revision
            and all(
                isinstance(service[k], str) and service[k].strip()
                for k in ("route", "model", "scenario", "revision", "load")
            )
            and all(
                number(service[k]) and service[k] > 0 for k in ("slo_ms", "seconds")
            ),
            "Invalid service identity",
        )
        grid = target["grid"]
        require(
            isinstance(grid, list)
            and grid
            and all(number(r) and r > 0 for r in grid)
            and sorted(set(grid)) == grid
            and type(target["repeats"]) is int
            and target["repeats"] > 0,
            "Invalid service grid",
        )
        unique = fingerprint(target)
        require(unique not in seen, "Repeated service target")
        seen.add(unique)
        severity = "blocked" if target["required"] else "info"
        for rate in grid:
            samples = [
                x for x in records if x["service"] == service and x["rate"] == rate
            ]
            require(
                all(
                    number(x["rate"])
                    and type(x["valid_load"]) is bool
                    and type(x["qualified"]) is bool
                    and (
                        not x["valid_load"]
                        or (number(x["client_p95_ms"]) and x["client_p95_ms"] >= 0)
                    )
                    for x in samples
                ),
                "Invalid capacity sample",
            )
            rounds = [r["repeat"] for r in samples]
            require(
                all(type(k) is int and k >= 0 for k in rounds)
                and len(rounds) == len(set(rounds)),
                "Duplicate service round",
            )
            if any(x["valid_load"] is not True for x in samples):
                state = "invalid_load"
            elif not set(range(target["repeats"])) <= set(rounds):
                state = "insufficient"
            elif any(
                x["qualified"] is not True or x["client_p95_ms"] > service["slo_ms"]
                for x in samples
            ):
                state = "target_missed"
            else:
                state = "passed"
            result.append(
                dict(
                    service=service,
                    rate=rate,
                    required=target["required"],
                    rounds=rounds,
                    observations=samples,
                    status=state,
                )
            )
            if state != "passed":
                add(
                    "service_" + state,
                    severity,
                    service["route"],
                    "release",
                    rate=rate,
                    identity=service,
                )
    return result


def check_contract(gate, items, revision):
    """Validate before freezing, without needing a device or measurements."""
    require(
        set(gate) == {"policy", "max_age_seconds"}
        and type(gate["max_age_seconds"]) is int
        and gate["max_age_seconds"] > 0,
        "Invalid frozen lifetime",
    )
    policy = gate["policy"]
    check_policy(policy, items)
    release = policy["release"]
    if release:
        service_checks(release["services"], [], lambda *args, **kwargs: None, revision)


def resources(pairs, budgets, add):
    result = []
    for metric, scope in METRICS.items():
        limits = [b for b in budgets if b["metric"] == metric]
        for limit in limits or [{}]:
            case = limit.get("case")
            readings = {}
            intervals = []
            peaks = {}
            missing = []
            for side in "AB":
                values = []
                for pair in pairs:
                    arm = pair["arms"][side]
                    if metric == "device_peak_bytes":
                        external = arm.get("device", {})
                        period = external.get("sample_interval_ms")
                        samples = []
                        if number(period) and period > 0:
                            samples = [external.get(metric)]
                            intervals.append(period)
                    else:
                        samples = []
                        for row in arm["items"]:
                            if case and row["id"] != case:
                                continue
                            mem = row.get("memory", [])
                            if len(mem) != 2:
                                samples.append(None)
                            else:
                                samples.extend(
                                    m.get(metric)
                                    for m in (
                                        mem if metric == "rss_bytes" else mem[-1:]
                                    )
                                )
                    if not samples or any(type(v) is not int or v < 0 for v in samples):
                        missing.append([pair["pair"], side])
                    else:
                        if not values or max(samples) > max(values):
                            peaks[side] = dict(pair=pair["pair"], start=arm["start_id"])
                        values.append(max(samples))
                readings[side] = max(values, default=None)
            a, b = readings["A"], readings["B"]
            item = dict(
                metric=metric,
                scope=scope,
                case=case,
                unit="bytes",
                readings=readings,
                peak_locations=peaks,
                sample_intervals_ms=sorted(set(intervals)),
                missing=missing,
                limits=limit,
                delta=None if None in (a, b) else b - a,
                growth=None if not a or b is None else (b - a) / a,
            )
            result.append(item)
            if missing or not pairs:
                add(
                    "missing_memory",
                    "blocked" if limit else "info",
                    case,
                    metric=metric,
                    missing=missing,
                )
            if b is not None and "max_bytes" in limit and b > limit["max_bytes"]:
                add(
                    "memory_limit",
                    "blocked",
                    case,
                    metric=metric,
                    measured=b,
                    budget=limit["max_bytes"],
                    excess=b - limit["max_bytes"],
                    unit="bytes",
                )
            if "max_growth" in limit and None not in (a, b):
                if a == 0:
                    add("no_memory_baseline", "blocked", case, metric=metric)
                elif item["growth"] > limit["max_growth"]:
                    add(
                        "memory_growth",
                        "blocked",
                        case,
                        metric=metric,
                        measured=b,
                        budget=a * (1 + limit["max_growth"]),
                        excess=b - a * (1 + limit["max_growth"]),
                        unit="bytes",
                    )
    return result


def compare_inputs(plan, pairs, add):
    items = plan["selection"]["items"]
    keys = [i["id"] for i in items]
    seen = set()
    identities = {}
    n = plan["spec"]["pairs"]
    valid = True
    if len(pairs) != n:
        add(
            "missing_pair" if len(pairs) < n else "extra_pair",
            "blocked",
            expected=n,
            actual=len(pairs),
        )
        valid = False
    for index, pair in enumerate(pairs):
        if (
            set(pair["arms"]) != {"A", "B"}
            or pair["pair"] != index
            or index >= n
            or pair["order"] != plan["orders"][index]
        ):
            add("pair_mismatch", "blocked", pair=index)
            valid = False
            continue
        for side in "AB":
            arm = pair["arms"][side]
            if arm["revision"] != plan["spec"]["base" if side == "A" else "head"]:
                add("wrong_revision", "blocked", pair=index, side=side)
                valid = False
            if arm["start_id"] in seen or not arm["start_id"]:
                add("start_reuse", "blocked", pair=index, side=side)
                valid = False
            seen.add(arm["start_id"])
            if arm.get("arm", side) != side:
                add("wrong_arm", "blocked", pair=index, side=side)
                valid = False
            if arm.get("oom"):
                add("oom", "blocked", pair=index, side=side)
            if arm["status"] != "passed":
                add("arm_failure", "blocked", pair=index, side=side)
                valid = False
            actual = [r["id"] for r in arm["items"]]
            if keys != actual:
                for key in sorted(set(keys) - set(actual)):
                    prerequisite = any(key in it["requires"] for it in items)
                    add(
                        "missing_prerequisite" if prerequisite else "missing_case",
                        "blocked",
                        key,
                        pair=index,
                        side=side,
                    )
                if (
                    set(actual) - set(keys)
                    or len(set(actual)) != len(actual)
                    or set(actual) == set(keys)
                ):
                    add("case_identity", "blocked", pair=index, side=side)
                valid = False
                continue
            for item, row in zip(items, arm["items"], strict=True):
                key = row["id"]
                if (
                    row["case_sha256"] != item["case_sha256"]
                    or any(
                        row.get(field, item[field]) != item[field]
                        for field in ("profile", "task", "requires")
                    )
                    or not set(item["requires"]) <= set(keys[: keys.index(key)])
                ):
                    add("case_identity", "blocked", key, pair=index, side=side)
                    valid = False
                identity = fingerprint(
                    [row["input_sha256"], row["work"], row["timing_scope"]]
                )
                if (
                    identity != identities.setdefault(key, identity)
                    or type(row["work"].get("jobs")) is not int
                    or row["work"]["jobs"] <= 0
                ):
                    add("work_drift", "blocked", key, pair=index, side=side)
                    valid = False
    return valid


def evaluate(
    plan, pairs, policy, *, alerts=(), services=(), intervals=None, synthetic=False
):
    """Intervals may be supplied only for explicit boundary-test vectors."""
    require(
        intervals is None or synthetic,
        "Only test vectors can override statistical estimates",
    )
    items = plan["selection"]["items"]
    spec = plan["spec"]
    check_policy(policy, items)
    require(
        spec["metric"] in ("p50_ms", "raw_jobs_s", "effective_jobs_s")
        and len(plan["orders"]) == spec["pairs"] > 0
        and [i["id"] for i in items if i["role"] == "primary"] == [spec["primary"]]
        and all(
            type(i["protected"]) is bool
            and i["role"] in ("guard", "control", "primary", "prerequisite")
            for i in items
        ),
        "Invalid trial plan",
    )
    issues = []

    def add(code, severity, key=None, scope="both", **detail):
        issues.append(
            dict(code=code, severity=severity, case=key, scope=scope, detail=detail)
        )

    release = policy["release"]
    if release is None:
        add("no_release_contract", "blocked", scope="release")
    for code in sorted(set(alerts)):
        add(code, "review")
    svc = service_checks(
        release["services"] if release else [], services, add, spec["head"]
    )
    valid = compare_inputs(plan, pairs, add)
    results = []
    metrics = resources(pairs, policy["budgets"], add) if valid else []
    if valid:
        for index, item in enumerate(items):
            key = item["id"]
            rows = {
                side: [p["arms"][side]["items"][index] for p in pairs] for side in "AB"
            }
            flat = rows["A"] + rows["B"]
            checks = Counter(r["validity"] for r in flat)
            require(
                set(checks) <= {"valid", "invalid", "unknown", "undefined"},
                "Invalid quality state",
            )
            req = policy["quality"].get(key, [])
            failed = any(r["reference"] != "passed" for r in flat)
            if failed:
                add("reference_failed", "blocked", key)
            if checks["invalid"]:
                add("invalid_output", "blocked", key)
            if checks["undefined"]:
                add(
                    "undefined_score",
                    "blocked" if "score" in req or "validity" in req else "info",
                    key,
                )
            if checks["unknown"]:
                add(
                    "unknown_validity",
                    "blocked" if "validity" in req or "score" in req else "review",
                    key,
                )
            downstream = sum(r.get("downstream") == "passed" for r in flat)
            if "downstream" in req:
                downstream_failed = sum(r.get("downstream") == "failed" for r in flat)
                if downstream_failed:
                    add("downstream_failed", "blocked", key, count=downstream_failed)
                if downstream + downstream_failed != len(flat):
                    add("downstream_unknown", "blocked", key)
            quality_ok = (
                checks["valid"] == len(flat)
                and not failed
                and ("downstream" not in req or downstream == len(flat))
            )
            vectors = [[r[spec["metric"]] for r in rows[s]] for s in "AB"]
            values = estimate(*vectors, plan["orders"], spec["metric"], spec["seed"])
            ci = (intervals or {}).get(key, values["ci95"])
            tests = interval_tests(ci, spec["gain"], spec["regression"])
            if values["improvement"] is None:
                add("unmeasured_ratio", "review", key)
            primary = item["role"] == "primary"
            if primary or item["protected"]:
                if tests["protection"] == "failed":
                    add("regression", "blocked", key)
                elif tests["protection"] == "unresolved":
                    add("noninferiority_unresolved", "review", key)
            if primary and tests["gain"] != "passed":
                for scope, needed in [
                    ("merge", policy["intent"] == "performance"),
                    ("release", release and release["promise"] == "gain"),
                ]:
                    if needed:
                        if tests["gain"] == "failed":
                            add("gain_missed", "blocked", key, scope)
                        else:
                            add("gain_unresolved", "review", key, scope)
            a, b = vectors
            results.append(
                dict(
                    id=key,
                    role=item["role"],
                    protected=item["protected"],
                    metric=spec["metric"],
                    quality=dict(
                        validity=dict(checks),
                        verified=checks["valid"] + checks["invalid"],
                        downstream_passed=downstream,
                        reference_passed=sum(r["reference"] == "passed" for r in flat),
                        total=len(flat),
                    ),
                    median_a=median(a) if None not in a else None,
                    median_b=median(b) if None not in b else None,
                    improvement=values["improvement"],
                    interval=ci,
                    speedup=1 / values["ratio_b_over_a"]
                    if spec["metric"] == "p50_ms" and values["ratio_b_over_a"]
                    else None,
                    **tests,
                    confirmed_gain=primary
                    and quality_ok
                    and tests["gain"] == "passed"
                    and not alerts,
                    by_order=values.get("by_order"),
                    arm_values=vectors,
                )
            )
    if any(
        i["code"]
        in {
            "reference_failed",
            "invalid_output",
            "downstream_unknown",
            "downstream_failed",
            "unknown_validity",
            "oom",
        }
        or (i["code"] == "undefined_score" and i["severity"] == "blocked")
        for i in issues
    ):
        for row in results:
            row["confirmed_gain"] = False
    worst = min(
        (
            row
            for row in results
            if row["improvement"] is not None and row["role"] != "prerequisite"
        ),
        key=lambda row: row["improvement"],
        default={},
    ).get("id")
    issues.sort(
        key=lambda x: (
            {"blocked": 0, "review": 1, "info": 2}[x["severity"]],
            x["code"],
            x["case"] or "",
        )
    )
    return dict(
        version=VERSION,
        source="synthetic" if synthetic else "recorded",
        merge=status(issues, "merge"),
        release=status(issues, "release"),
        issues=issues,
        cases=results,
        worst=worst,
        resources=metrics,
        services=svc,
        metrology="comparable" if valid else "invalid",
    )
