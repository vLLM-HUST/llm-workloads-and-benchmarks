"""Second implementation of the offline R4 checks. Use python3 -I -S."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics as st


def require(valid, what):
    if not valid:
        raise ValueError(what)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(data):
    raw = json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def audit(root, plan_pin, receipt_pin, report):
    plan = read(root / "plan.json")
    receipt = read(root / "receipt.json")
    require(canonical(plan) == plan_pin == receipt["plan"] == report["plan"], "plan")
    require(
        canonical(receipt) == receipt_pin == report["receipt"]
        and receipt["status"] == "passed",
        "receipt",
    )
    require(canonical(read(root / "sources.json")) == plan["sources"], "manifest")
    require(
        plan["host"] == report["host"] == plan["environment"]["host"]
        and plan["environment"]["passed"],
        "environment",
    )
    full = plan["scope"] == "full"
    expected = (
        {
            "natural": 16,
            "locality": 8,
            "scan": 2,
            "confirm": 1,
            "control": 4,
            "trace": 4,
        }
        if full
        else {"control": 4}
    )
    require(Counter(r["cohort"] for r in plan["steps"]) == expected, "allocation")
    require(
        set(receipt["results"]) == {p.name for p in root.glob("start-*")}
        and len(receipt["results"]) == sum(expected.values()),
        "start set",
    )
    previous = 0
    workers = set()
    total = Counter()
    values = defaultdict(dict)
    times = {}
    for idx, (step, launch) in enumerate(
        zip(plan["steps"], report["launches"], strict=True)
    ):
        raw = f"start-{idx:03d}"
        folder = root / raw
        require(
            step == launch["step"]
            and launch["raw"] == raw
            and sha(folder / "terminal.json") == receipt["results"][raw],
            raw,
        )
        t = read(folder / "terminal.json")
        require(
            t["files"]
            == {p.name: sha(p) for p in folder.iterdir() if p.name != "terminal.json"},
            raw,
        )
        r = read(folder / "request.json")
        require(
            t["status"] == "passed"
            and r
            == step
            | dict(
                id=canonical([plan_pin, step]), reference=plan["workspace"] + "/ref"
            ),
            "request",
        )
        s = read(folder / "start.json")
        kind = step["cohort"]
        arm = step["slot"]
        revision = (
            "eefc9d81c7d05b23143599c67f1553a97bf1c9b0"
            if kind in ("control", "trace") and arm == "B"
            else "fdefe91ff45806a55eefb71a109b80726cc1e556"
        )
        require(
            t["id"] == s["id"] == r["id"]
            and s["request"] == canonical(r)
            and s["revision"] == r["revision"] == revision,
            "revision binding",
        )
        require(
            not s["video_loaded"]
            and s["status"] == "passed"
            and all(
                t[k]["state"] == "idle" and t[k]["device"] == plan["device"]
                for k in ("before", "after")
            ),
            "occupancy",
        )
        require(
            previous
            < t["begin"]
            <= s["launch"]
            <= s["opened"]
            < s["ready"]
            < s["end"]
            <= t["end"],
            "cold clocks",
        )
        previous = t["end"]
        require((s["ready"] - t["begin"]) / 1e6 == launch["cold_ms"], "cold time")
        with gzip.open(folder / "log.gz", "rt", errors="replace") as f:
            log = f.read()
        require(
            log.count("Bind cpus failed") == launch["binding_warnings"], "binding log"
        )
        with gzip.open(folder / "telemetry.jsonl.gz", "rt") as f:
            samples = [json.loads(line) for line in f]
        require(len(samples) == launch["sensors"]["launch"]["count"], "DCMI count")
        total["sensor_samples"] += len(samples)
        total["binding_warnings"] += launch["binding_warnings"]
        worker = read(folder / "pid.json")
        identity = (worker["pid"], worker["ticks"])
        require(identity not in workers, "duplicate worker")
        workers.add(identity)
        current = s["ready"]
        if step["group"] == "scale":
            boundary = s["boundary"]
            require(
                (boundary["stage"], boundary["status"], boundary["input_tokens"])
                == ("client_validation", "rejected", 1025),
                "boundary",
            )
            total["rejections"] += 1
        for it, row in zip(s["items"], launch["rows"], strict=True):
            key = it["key"]
            prepared = kind not in ("control", "trace")
            require(
                key == row["key"]
                and all(
                    (m["pid"], m["pid_start_ticks"]) == identity for m in it["memory"]
                ),
                "identity",
            )
            require(
                all(it["memory"][1][k] == v for k, v in row["memory"].items()), "memory"
            )
            n = 10 if step["group"] == "esm" else 5
            require(
                [e["phase"] for e in it["events"]]
                == ["first", "warmup", "warmup"] + ["steady"] * n,
                "phase count",
            )
            observations = []
            driver = []
            for j, e in enumerate(it["events"]):
                a, b, c, d = (e[k] for k in ("begin", "ready", "done", "end"))
                require(
                    current <= a <= b < c <= d <= s["end"] and e["index"] == j,
                    "call clocks",
                )
                current = d
                tests = it["checks"][e["output"]]
                require(
                    tests
                    and all(
                        t["passed"] is True
                        and (
                            t["value"] <= t["threshold"]
                            if t["direction"] == "maximum"
                            else t["value"] >= t["threshold"]
                        )
                        for t in tests
                    ),
                    "quality",
                )
                total["gate_evaluations"] += len(tests)
                total[e["phase"]] += 1
                trace = e["trace"]
                require(bool(trace) == (kind == "trace"), "trace separation")
                if trace:
                    v, w, x, y, z, h = (
                        trace[name]
                        for name in (
                            "wait_start",
                            "acquired",
                            "sent",
                            "worker_start",
                            "worker_end",
                            "received",
                        )
                    )
                    require(
                        b <= v <= w <= x <= y < z <= h <= c
                        and trace["packed"] == (arm == "B"),
                        "rpc clocks",
                    )
                    if j >= 3:
                        pieces = row["steady_spans_ns"][j - 3]
                        require(
                            sum(pieces.values()) == d - a
                            and pieces["worker"] == z - y
                            and pieces["unattributed"] == v - b + x - w,
                            "double count or missing time",
                        )
                if j >= 3:
                    driver.append(c - b)
                    observations.append((b, c) if prepared else (a, d))
            times[raw, key] = [
                st.median(y - x for x, y in observations) / 1e6,
                st.median(driver) / 1e6,
            ]
            require(
                math.isclose(row["p50_ms"], times[raw, key][0])
                and math.isclose(
                    row["technical_jobs_s"],
                    1e9 * n / (observations[-1][1] - observations[0][0]),
                )
                and row["downstream_jobs_s"] is None,
                "time denominator",
            )
            if step["group"] != "scale":
                values[kind, key][step["pair"], arm] = raw

    require(
        len(report["pairs"]) == len(values) == (10 if full else 1),
        "missing pair groups",
    )
    order_table = {
        "natural": ["AB", "BA", "BA", "AB"],
        "locality": ["BA", "AB"],
        "control": ["AB", "BA"],
        "trace": ["AB", "BA"],
    }
    for summary in report["pairs"]:
        kind, key = summary["cohort"], summary["key"]
        mapping = values.pop((kind, key))
        orders = order_table[kind]
        require(
            [pair["order"] for pair in summary["records"]] == orders
            and len(mapping) == len(orders) * 2,
            "pair order",
        )
        for field, col in (("estimate", 0), ("driver", 1)):
            ratios = []
            for i, order in enumerate(orders):
                a, b = (mapping[i, k] for k in "AB")
                require((a < b) == (order == "AB"), "actual order")
                ratios.append(times[b, key][col] / times[a, key][col])
            require(
                math.isclose(
                    1 - st.geometric_mean(ratios),
                    summary[field]["improvement"],
                    abs_tol=1e-12,
                ),
                "paired effect",
            )
            if field == "estimate" and kind in ("natural", "locality"):
                target = summary["budget"]
                sigma = max(0.02, 1.5 * st.stdev(map(math.log, ratios)))
                factor = (
                    st.NormalDist().inv_cdf(0.975) + st.NormalDist().inv_cdf(0.8)
                ) * sigma
                require(
                    math.isclose(
                        1 - math.exp(-factor / math.sqrt(len(ratios))),
                        target["mde_reduction"],
                    ),
                    "MDE",
                )
                for limit, name in (
                    (0.95, "pairs_for_reduction"),
                    (1.05, "pairs_for_increase"),
                ):
                    expected = math.ceil((factor / math.log(limit)) ** 2)
                    require(expected + expected % 2 == target[name], "pair budget")
        require(summary["status"] == "exploratory" and summary["reasons"], "scope")
    require(
        not values and total["steady"] == (520 if full else 20),
        "incomplete observations",
    )
    require(
        report["release_evidence"] is False
        and len(report["perturbation"]) == (4 if full else 0),
        "claim boundary",
    )
    for row in report["perturbation"]:
        key = "scgpt_mixed_tokens"
        ratio = times[row["trace"], key][0] / times[row["control"], key][0]
        require(
            math.isclose(row["relative_overhead"], ratio - 1, abs_tol=1e-12),
            "perturbation",
        )
    return dict(
        passed=True,
        scope=plan["scope"],
        plan=plan_pin,
        receipt=receipt_pin,
        host=plan["host"],
        workers=len(workers),
        totals=dict(total),
        calls=sum(total[k] for k in ("first", "warmup", "steady")),
        pairs=sum(len(s["records"]) for s in report["pairs"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--pin", required=True)
    p.add_argument("--receipt", required=True)
    p.add_argument("--review", required=True, type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            audit(args.root, args.pin, args.receipt, read(args.review)), indent=2
        )
    )
