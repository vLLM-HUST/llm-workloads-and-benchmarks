"""Independently recompute the stage-one core metrics with Python's standard library.

Use on a full run or its indexed JSON/JSONL subset. This checks record digests,
request coverage and arithmetic. Use bio-benchmark verify for tensor comparisons.
"""

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED = {
    "esm_embedding_short": "esm2-150m",
    "esm_embedding_long": "esm2-150m",
    "esm_embedding_mixed4": "esm2-150m",
    "progen_greedy_short": "progen2-small",
    "progen_greedy_long": "progen2-small",
}


def require(value, detail):
    if not value:
        raise ValueError(detail)


def quantile(samples, q):
    ordered = sorted(samples)
    index = (len(ordered) - 1) * q
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def recompute(groups, expected):
    times = []
    window = 0
    work = Counter()
    medians = []
    peak = 0
    for index in range(3):
        rows = groups[index]
        require(
            [r["phase"] for r in rows] == ["first"] + 2 * ["warmup"] + 10 * ["steady"],
            "Unexpected phase order or count",
        )
        require(
            [r["repetition"] for r in rows] == [0, 0, 1] + list(range(10)),
            "Missing or repeated sample index",
        )
        peak = max(peak, *(r["memory_after"]["peak_allocated_bytes"] for r in rows))
        steady = rows[3:]
        ns = [r["finished_ns"] - r["started_ns"] for r in steady]
        medians.append(statistics.median(ns) / 1e6)
        times.extend(ns)
        window += steady[-1]["finished_ns"] - steady[0]["started_ns"]
        for row in steady:
            work.update(row["work"])
    require(
        len(groups) == 3 and len(times) == expected["pooled_steady"]["count"] == 30,
        "Incomplete starts or steady sample count",
    )
    measured = {str(q): quantile(times, q) / 1e6 for q in (0.5, 0.9)}
    for q, value in measured.items():
        require(
            math.isclose(
                value, expected["pooled_steady"]["quantiles_ms"][q], abs_tol=1e-9
            ),
            "Quantile differs",
        )
    require(
        math.isclose(
            window / 1e9, expected["sum_steady_windows_seconds"], abs_tol=1e-12
        ),
        "Steady window differs",
    )
    require(
        dict(work) == expected["work"]
        and set(work) == set(expected["rates_per_second"]),
        "Work counters differ",
    )
    rates = {k: v * 1e9 / window for k, v in work.items()}
    for key, rate in rates.items():
        require(
            math.isclose(rate, expected["rates_per_second"][key], rel_tol=1e-12),
            "Rate differs",
        )
    require(
        peak == max(s["peak_allocated_bytes"] for s in expected["per_start"]),
        "Peak differs",
    )
    return {
        "steady": len(times),
        "p50_ms": measured["0.5"],
        "p90_ms": measured["0.9"],
        "start_medians_ms": medians,
        "window_ns": window,
        "active_ns": sum(times),
        "gap_fraction": 1 - sum(times) / window,
        "work": dict(work),
        "rates_per_second": rates,
        "peak_allocated_bytes": peak,
    }


def audit(root):
    raw_index = (root / "result.json").read_bytes()
    index = json.loads(raw_index)
    require(
        index["passed"] is True and all(r["passed"] for r in index["checks"]),
        "Run did not pass",
    )
    sealed = {item["path"]: item["sha256"] for item in index["evidence"]}
    require(len(sealed) == len(index["evidence"]), "Duplicate evidence keys")

    def read(name, lines=False):
        path = (root / name).resolve()
        require(path.is_relative_to(root), "Path outside archive")
        raw = path.read_bytes()
        require(
            hashlib.sha256(raw).hexdigest() == sealed[name],
            f"Digest mismatch for {name}",
        )
        return (
            [json.loads(row) for row in raw.splitlines()] if lines else json.loads(raw)
        )

    manifest, summary = read("manifest.json"), read("summary.json")
    require(
        not manifest["pilot"] and not summary["pilot"], "Pilot cannot count as core"
    )
    require(manifest["suite_sha256"] == sealed["suite.json"], "Mismatched suite")
    suite = read("suite.json")
    require(
        [case["id"] for case in suite["cases"]] == list(EXPECTED), "Wrong core order"
    )
    protocol = manifest["effective_protocol"]
    require(
        suite["protocol"] == protocol == summary["protocol"]
        and [
            protocol[k]
            for k in ("independent_starts", "warmup_repetitions", "steady_repetitions")
        ]
        == [3, 2, 10],
        "Unexpected formal protocol",
    )
    by_case = defaultdict(lambda: defaultdict(list))
    seen, workers = set(), set()
    compared = rejections = 0
    expected_starts = {
        (profile, i) for profile in EXPECTED.values() for i in (-1, 0, 1, 2)
    }
    for item in manifest["runs"]:
        profile, index = item["profile_id"], item["start_index"]
        expected_starts.remove((profile, index))
        require(
            item["directory"]
            == f"{profile}/" + ("fault" if index == -1 else f"start{index}"),
            "Wrong start directory",
        )
        directory = item["directory"] + "/"
        native = read(directory + "native.json")
        worker = native["worker_initial"]
        token = (worker["pid"], worker["pid_start_ticks"])
        require(
            native["closed"] and token not in workers,
            "Invalid worker identity or closure",
        )
        workers.add(token)
        if index == -1:
            require(
                item["fault"]
                and not native["passed"]
                and native["requests"] == 1
                and native["error"]["message"]
                == "benchmark_injected_host_failure_after_native_output",
                "Fault test missing",
            )
            continue
        require(
            not item["fault"] and native["passed"] and native["protocol"] == protocol,
            "Incomplete start",
        )
        records = read(directory + "requests.jsonl", lines=True)
        comparison = read(directory + "comparison.json")
        pairs = {r["request_id"]: r for r in comparison["comparisons"]}
        require(
            comparison["passed"]
            and len(records)
            == native["requests"]
            == len(pairs)
            == len(comparison["comparisons"]),
            "Missing references",
        )
        previous = 0
        recovered = 0
        for number, row in enumerate(records):
            key, case = row["request_id"], row["case_id"]
            require(
                key not in seen
                and row["prior_task_calls"] == number
                and row["profile_id"] == EXPECTED[case] == profile
                and row["start_index"] == index,
                "Request identity mismatch",
            )
            seen.add(key)
            pair = pairs[key]
            require(
                pair["case_id"] == case
                and pair["passed"]
                and pair["metrics"]
                and all(m["passed"] for m in pair["metrics"]),
                "Recorded reference failed",
            )
            compared += len(pair["metrics"])
            start, end = row["started_ns"], row["finished_ns"]
            require(
                row["status"] == "passed"
                and row["error"] is None
                and previous <= start < end
                and math.isclose((end - start) / 1e6, row["elapsed_ms"], abs_tol=1e-6)
                and row["timing_scope"] == "prepared_native_call_to_cpu_output",
                "Invalid request clock",
            )
            previous = end
            if row["phase"] == "recovery":
                recovered += 1
            else:
                by_case[case][index].append(row)
        require(
            recovered
            == len(native["rejections"])
            == len(native["expected_rejections"]),
            "Recovery count",
        )
        rejections += recovered
    require(
        not expected_starts
        and len(seen) == summary["request_count"]
        and compared == summary["numerical_checks"]
        and rejections == summary["rejected_inputs"],
        "Totals differ",
    )
    rows = {c["case_id"]: c for c in summary["cases"]}
    require(
        set(rows) == set(by_case) == set(EXPECTED) and len(summary["cases"]) == 5,
        "Wrong case coverage",
    )
    return {
        "result_sha256": hashlib.sha256(raw_index).hexdigest(),
        "scientist": manifest["sources"]["scientist"]["head"],
        "suite_sha256": sealed["suite.json"],
        "requests": len(seen),
        "recorded_checks": compared,
        "recovered": rejections,
        "distinct_workers_including_faults": len(workers),
        "cases": {k: recompute(by_case[k], rows[k]) for k in EXPECTED},
        "scope": "indexed JSON and clocks only; no tensor recomparison",
        "passed": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(
        json.dumps(
            audit(parser.parse_args().archive.resolve()), indent=2, allow_nan=False
        )
    )
