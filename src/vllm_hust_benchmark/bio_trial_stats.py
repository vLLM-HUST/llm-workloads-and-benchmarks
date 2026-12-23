"""Exploratory paired estimates from recorded, plan-bound start summaries.

There is deliberately no device or release decision here. Input summaries do not
prove how a binary was built, which path ran, or independence of the samples.
"""

from collections import defaultdict
import math
import random
import re
import statistics

from .bio_acquire import require
from .bio_catalog import fingerprint

RESAMPLES = 10000


def interval(values, p):
    coordinate = (len(values) - 1) * p
    i = int(coordinate)
    return values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (
        coordinate - i
    )


def estimate(a, b, orders, metric, seed):
    """Resample paired log differences within AB and BA, never individual calls."""
    require(len(a) == len(b) == len(orders) and len(a) > 0, "Incomplete observations")
    require(
        orders.count("AB") == orders.count("BA") and set(orders) == {"AB", "BA"},
        "Unbalanced orders",
    )
    result = {"A": a, "B": b, "ratio_b_over_a": None, "improvement": None, "ci95": None}
    latency = metric == "p50_ms"
    require(
        all(
            type(v) in (int, float) and math.isfinite(v) and v >= 0
            for v in a + b
            if v is not None
        ),
        "Invalid measurement",
    )
    if None in a or None in b:
        require(metric == "effective_jobs_s", "Missing measurement")
        return result | {"reason": "unknown_output"}
    if 0 in a or 0 in b:
        require(not latency, "Zero latency")
        return result | {"reason": "zero_output"}
    strata = defaultdict(list)
    for left, right, order in zip(a, b, orders, strict=True):
        quotient = right / left
        require(0 < quotient < math.inf, "Unrepresentable ratio")
        strata[order].append(math.log(quotient))
    logs = strata["AB"] + strata["BA"]
    ratio = math.exp(statistics.fmean(logs))

    def signed(value):
        return 1 - value if latency else value - 1

    result.update(
        ratio_b_over_a=ratio,
        improvement=signed(ratio),
        by_order={k: signed(math.exp(statistics.fmean(v))) for k, v in strata.items()},
    )
    if min(map(len, strata.values())) < 2:
        return result | {"reason": "insufficient_stratum"}
    rng = random.Random(seed)
    samples = []
    for _ in range(RESAMPLES):
        sampled = [
            v for pool in strata.values() for v in rng.choices(pool, k=len(pool))
        ]
        samples.append(math.exp(statistics.fmean(sampled)))
    samples.sort()
    result["ci95"] = sorted(signed(interval(samples, p)) for p in (0.025, 0.975))
    return result


def analyze(frozen, data):
    spec = frozen["spec"]
    require(
        spec["purpose"] == "preview"
        and data["schema"] == "bio.trial.starts.v2"
        and data["plan_sha256"] == fingerprint(frozen),
        "Wrong selection or measurement schema",
    )
    items = frozen["selection"]["items"]
    orders = frozen["orders"]
    require(len(data["pairs"]) == len(orders) == spec["pairs"], "Missing or extra pair")
    values = defaultdict(lambda: {"A": [], "B": []})
    seen = set()
    identities = {}
    unknown = set()
    for i, (pair, order) in enumerate(zip(data["pairs"], orders, strict=True)):
        require(
            type(pair["pair"]) is int
            and pair["pair"] == i
            and pair["order"] == order
            and set(pair["arms"]) == {"A", "B"},
            "Missing pair or wrong order",
        )
        for label in order:
            arm = pair["arms"][label]
            require(
                arm["revision"] == spec["base" if label == "A" else "head"],
                "Wrong engine version",
            )
            require(
                arm["status"] == "passed",
                "Unsuccessful arm must remain in the evidence",
            )
            start = arm["start_id"]
            require(
                isinstance(start, str) and start.strip() and start not in seen,
                "Reused or missing start",
            )
            seen.add(start)
            rows = arm["items"]
            require(
                [r["id"] for r in rows] == [r["id"] for r in items],
                "Missing or reordered case or prerequisite",
            )
            for item, r in zip(items, rows, strict=True):
                key = item["id"]
                require(
                    r["case_sha256"] == item["case_sha256"]
                    and re.fullmatch("[0-9a-f]{64}", r["input_sha256"]),
                    f"Unbound input: {key}",
                )
                work = r["work"]
                require(
                    isinstance(work, dict)
                    and work.get("jobs", 0) > 0
                    and all(type(v) is int and v >= 0 for v in work.values()),
                    f"Missing work: {key}",
                )
                identity = fingerprint([r["input_sha256"], work, r["timing_scope"]])
                require(
                    isinstance(r["timing_scope"], str)
                    and r["timing_scope"].strip()
                    and identities.setdefault(key, identity) == identity,
                    f"Input, work or scope drift: {key}",
                )
                require(
                    r["reference"] == "passed"
                    and r["validity"] in ("valid", "unknown", "invalid", "undefined"),
                    f"Reference or quality failure: {key}",
                )
                v = r[spec["metric"]]
                # Validate every observation, including prerequisite rows that never
                # appear in the summary and series containing missing effective output.
                if spec["metric"] == "effective_jobs_s" and r["validity"] == "unknown":
                    require(v is None, f"Unknown effective output: {key}")
                else:
                    require(
                        type(v) in (int, float)
                        and math.isfinite(v)
                        and v >= 0
                        and (spec["metric"] != "p50_ms" or v > 0),
                        f"Invalid measurement: {key}",
                    )
                if r["validity"] != "valid":
                    unknown.add(key)
                if spec["metric"] == "effective_jobs_s" and r["validity"] in (
                    "invalid",
                    "undefined",
                ):
                    require(v == 0, f"Invalid effective output: {key}")
                values[key][label].append(v)
    rows = []
    for item in items:
        if item["role"] == "prerequisite":
            continue
        key = item["id"]
        pair = values[key]
        rows.append(
            {
                "id": key,
                "role": item["role"],
                "protected": item["protected"],
                "all_valid": key not in unknown,
                **estimate(pair["A"], pair["B"], orders, spec["metric"], spec["seed"]),
            }
        )
    return {
        "schema": "bio.trial.estimates.v2",
        "plan_sha256": data["plan_sha256"],
        "measurements_sha256": fingerprint(data),
        "scope": "exploratory_only",
        "recommend": False,
        "calibration": "not_verified",
        "quality_exceptions": sorted(unknown),
        "metric": spec["metric"],
        "orders": orders,
        "seed": spec["seed"],
        "method": "AB/BA stratified paired percentile bootstrap, log B/A",
        "resamples": RESAMPLES,
        "results": rows,
    }
