"""Rebuild offline paired statistics from sealed requests with Python's standard library.

This is independent of the Benchmark implementation. It checks the archived outcomes
and tensor hashes. The paired 'analyze' command also reruns the tensor comparisons.
"""

import argparse
import hashlib
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def close(left, right, field):
    check(math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-10), field)


def quantile(values, p):
    values = sorted(values)
    split = (len(values) - 1) * p
    lo = int(split)
    return values[lo] + (split - lo) * (values[math.ceil(split)] - values[lo])


def interval(values):
    n = len(values)
    logs = list(map(math.log, values))
    randomizer = random.Random(1729)
    samples = []
    for _ in range(20000):
        draws = [logs[int(randomizer.random() * n)] for _ in range(n)]
        samples.append(math.exp(math.fsum(draws) / n))
    return [quantile(samples, p) for p in (0.025, 0.975)]


def result_for(values, observed):
    check(
        len(values) == observed["pairs"] == len(observed["by_pair"]),
        "Incomplete launches",
    )
    for x, y in zip(values, observed["by_pair"], strict=True):
        close(x, y, "individual paired value")
    close(statistics.geometric_mean(values), observed["ratio"], "aggregate ratio")
    if len(values) < 2:
        check("ci95" not in observed, "Single sample interval")
        return None
    ci = interval(values)
    for x, y in zip(ci, observed["ci95"], strict=True):
        close(x, y, "bootstrap limit")
    close(statistics.stdev(map(math.log, values)), observed["log_sd"], "log dispersion")
    close(statistics.geometric_mean(values[0::2]), observed["AB"], "order AB")
    close(statistics.geometric_mean(values[1::2]), observed["BA"], "order BA")
    return ci


def verdict(ci, config):
    upper = 1 + config["gain"]
    lower = 1 - config["regression"]
    if min(ci) > upper:
        return "improved"
    if max(ci) < lower:
        return "regressed"
    if lower <= min(ci) <= max(ci) <= upper:
        return "within_tolerance"
    return "insufficient"


def meter(root, expected):
    counts = Counter()
    for session in (root / "sessions").iterdir():
        if not (session / "finish.json").exists():
            continue
        start = read(session / "start.json")["ns"]
        finish = read(session / "finish.json")["ns"]
        samples = [read(session / "initial.json")]
        samples.extend(
            json.loads(line)
            for line in (session / "device.jsonl").read_text().splitlines()
        )
        if (session / "final.json").exists():
            samples.append(read(session / "final.json"))
        positions = [(s["start_ns"] + s["end_ns"]) // 2 for s in samples]
        cursor = start
        for i, row in enumerate(samples):
            end = (
                finish
                if i == len(samples) - 1
                else max(start, min(finish, (positions[i] + positions[i + 1]) // 2))
            )
            raw = row.get("raw", "")
            busy = bool(re.search(r"^\|\s*\d+\s+0\s*\|\s*\d+\s*\|", raw, re.MULTILINE))
            idle = "No running processes found in NPU" in raw
            category = (
                "busy"
                if busy and not idle
                else "idle"
                if idle and not busy
                else "unknown"
            )
            check(category == row["state"] and end >= cursor, "Sampling classification")
            counts[category] += end - cursor
            cursor = end
    for name in ["idle", "busy", "unknown"]:
        close(expected[name], counts[name] / 1e9, "device time")
    return {k: v / 1e9 for k, v in counts.items()}


def inspect_start(path, profile, number, protocol, ids, stats):
    native = read(path / "native.json")
    comp = read(path / "comparison.json")
    check(
        native["passed"]
        and native["closed"]
        and not native["expected_fault"]
        and native["start_index"] == number
        and not native["pilot"]
        and native["protocol"] == protocol
        and comp["passed"]
        and native["profile_id"] == comp["profile_id"] == profile,
        "run status",
    )
    for name, record in (("outputs", native), ("reference", comp)):
        check(
            sha(path / (name + ".safetensors")) == record["tensors_sha256"],
            "tensor evidence",
        )
    rows = list(map(json.loads, (path / "requests.jsonl").read_text().splitlines()))
    sequence = [
        (key, phase, i)
        for key in ids
        for phase, n in (
            ("first", 1),
            ("warmup", protocol["warmup_repetitions"]),
            ("steady", protocol["steady_repetitions"]),
        )
        for i in range(n)
    ]
    checks = native["expected_rejections"]
    check(checks == [r["name"] for r in native["rejections"]], "rejections")
    sequence.extend((ids[0], "recovery", i) for i in range(len(checks)))
    check(
        len(sequence) == native["requests"] == len(rows) == len(comp["comparisons"]),
        "request coverage",
    )
    previous = 0
    metrics = 0
    kept = defaultdict(list)
    for i, (expected, row, ref) in enumerate(
        zip(sequence, rows, comp["comparisons"], strict=True)
    ):
        key, phase, rep = expected
        check(
            row["request_id"]
            == ref["request_id"]
            == f"{profile}/start{number}/{key}/{phase}/{rep}"
            and row["prior_task_calls"] == i
            and row["case_id"] == ref["case_id"] == key
            and row["phase"] == phase
            and row["repetition"] == rep
            and row["status"] == "passed"
            and previous <= row["started_ns"] < row["finished_ns"],
            "request integrity",
        )
        close(
            (row["finished_ns"] - row["started_ns"]) / 1e6, row["elapsed_ms"], "clock"
        )
        previous = row["finished_ns"]
        check(
            ref["passed"]
            and ref["metrics"]
            and all(
                m["passed"] and m.get("scientific_output_valid") is not False
                for m in ref["metrics"]
            ),
            "quality",
        )
        metrics += len(ref["metrics"])
        if phase != "recovery":
            kept[key].append(row)
    values = {}
    for key in ids:
        seen = kept[key]
        steady = [r for r in seen if r["phase"] == "steady"]
        durations = [(r["finished_ns"] - r["started_ns"]) / 1e6 for r in steady]
        window = (steady[-1]["finished_ns"] - steady[0]["started_ns"]) / 1e9
        work = Counter()
        for r in steady:
            work.update(r["work"])
        speed = work["jobs"] / window
        item = stats[key]
        check(len(steady) == item["count"] and item["work"] == dict(work), "work")
        check(identity(native["inputs"][key]) == item["input_sha256"], "input")
        for metric, computed in [
            ("p50_ms", statistics.median(durations)),
            ("p90_ms", quantile(durations, 0.9)),
            ("first_ms", seen[0]["elapsed_ms"]),
            ("window_s", window),
            ("active_s", sum(durations) / 1000),
            ("gap_s", window - sum(durations) / 1000),
        ]:
            close(item[metric], computed, metric)
        for metric in ("rss_bytes", "peak_allocated_bytes", "peak_reserved_bytes"):
            check(
                item[metric] == max(r["memory_after"][metric] for r in seen),
                "worker observation",
            )
        for unit, value in work.items():
            close(item["rates_per_s"][unit], value / window, "rate")
        values[key] = (
            statistics.median(durations),
            speed,
            dict(work),
            identity(native["inputs"][key]),
        )
    return values, Counter(
        requests=len(rows),
        recoveries=len(checks),
        checks=metrics,
        total_starts=1,
        steady=protocol["steady_repetitions"] * len(ids),
    )


def audit(root, report):
    sealed = read(root / "sealed.json")
    check(
        {
            str(p.relative_to(root)): sha(p)
            for p in root.rglob("*")
            if p.is_file() and p != root / "sealed.json"
        }
        == sealed,
        "file inventory",
    )
    plan = read(root / "plan.json")
    freeze = read(root / "freeze.json")
    summary = read(report / "summary.json")
    check(
        identity(plan) == freeze["sha256"] == summary["plan_sha256"]
        and sha(root / "sealed.json") == summary["archive"],
        "plan or archive identity",
    )
    check(summary["cases"] == read(report / "matrix.json"), "matrix mismatch")
    check(
        plan["bootstrap"]
        == {
            "unit": "launch_pair",
            "seed": 1729,
            "resamples": 20000,
            "confidence": 0.95,
        },
        "unexpected bootstrap",
    )
    count = len(plan["orders"])
    check(
        count == len(summary["pairs"]) == summary["complete_pairs"]
        and plan["orders"] == ["AB" if i % 2 == 0 else "BA" for i in range(count)],
        "balance",
    )
    suite = read(root / "before/A/suite.json")
    check(suite == read(root / "before/B/suite.json"), "suite")
    for side in "AB":
        item = read(root / "before" / side / "identity.json")
        check(
            identity(item) == plan["identities"][side]
            and item["job"]["suite"] == suite,
            "source",
        )
        check(
            item["source"]["scientist"]["head"]
            == summary["arms"][side]
            == plan["config"]["arms"][side]["head"],
            "version",
        )
    totals = Counter()
    ratios = defaultdict(list)
    rates = defaultdict(list)
    previous = freeze["ns"]
    for number, order in enumerate(plan["orders"]):
        original = root / f"pair-{number:03d}"
        pair = read(original / "complete.json")
        record = summary["pairs"][number]
        check(
            pair["status"] == "passed"
            and pair["index"] == number
            and pair["order"] == order
            and pair["plan"] == identity(plan)
            and pair["start_ns"] >= previous
            and pair["end_ns"] > pair["start_ns"],
            "pair timeline",
        )
        previous = pair["end_ns"]
        stats = {}
        for side in order:
            arm = {}
            for profile in plan["profiles"]:
                ids = [c["id"] for c in suite["cases"] if c["profile_id"] == profile]
                values, counts = inspect_start(
                    original / pair["attempt"] / side / profile,
                    profile,
                    number,
                    suite["protocol"],
                    ids,
                    record["arms"][side],
                )
                totals.update(counts)
                arm.update(values)
            stats[side] = arm
        for key, a in stats["A"].items():
            b = stats["B"][key]
            check(a[2:] == b[2:], "different input or work")
            ratios[key].append(a[0] / b[0])
            rates[key].append(b[1] / a[1])
    for key, n in totals.items():
        check(summary[key] == n, key)
    check(
        set(ratios) == {c["case"] for c in summary["cases"]}
        and len(summary["cases"]) == 5,
        "missing cases",
    )
    labels = {}
    for c in summary["cases"]:
        key = c["case"]
        ci = result_for(ratios[key], c["latency"])
        result_for(rates[key], c["jobs_per_second"])
        label = (
            verdict(ci, plan["config"]) if plan["mode"] == "compare" else "descriptive"
        )
        check(c["verdict"] == label, "verdict")
        labels[key] = label
    if plan["mode"] == "calibrate":
        expected = (
            8 if statistics.stdev(map(math.log, ratios[plan["primary"]])) > 0.05 else 6
        )
        check(summary["formal_pairs"] == expected, "planned size")
    if plan["mode"] == "compare":
        check(
            count == (8 if plan["prereqs"]["primary_log_sd"] > 0.05 else 6),
            "sample size",
        )
    return {
        "passed": True,
        "mode": plan["mode"],
        "counts": dict(totals),
        "pairs": count,
        "verdicts": labels,
        "worst": min(ratios, key=lambda k: statistics.geometric_mean(ratios[k])),
        "sampled_seconds": meter(root, summary["worker_usage"]["seconds"]),
        "files": len(sealed),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.report), indent=2))
