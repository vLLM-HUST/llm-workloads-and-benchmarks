"""Independent standard-library audit. Also copied verbatim to each exported archive."""

import hashlib
import json
import math
import random
import statistics as st
import sys
from pathlib import Path
from collections import defaultdict, Counter


def check(flag, reason):
    if not flag:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def close(a, b):
    check(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-9), "Inconsistent measurement")


def inside(root, name):
    path = (root / name).resolve()
    check(path.is_relative_to(root.resolve()), "Path outside evidence")
    return path


def requests(raw):
    comparison = read(raw / "comparison.json")
    ref = comparison["comparisons"]
    check(
        comparison["passed"]
        and ref
        and all(
            c["passed"]
            and c["metrics"]
            and all(
                m["passed"] and m.get("scientific_output_valid") is not False
                for m in c["metrics"]
            )
            for c in ref
        ),
        "Invalid reference",
    )
    calls = list(rows(raw / "requests.jsonl"))
    check(
        len(ref) == len(calls) == len({r["request_id"] for r in calls})
        and {c["request_id"] for c in ref} == {r["request_id"] for r in calls}
        and all(
            r["status"] == "passed" and r["finished_ns"] > r["started_ns"]
            for r in calls
        ),
        "Missing or invalid call",
    )
    return calls, Counter(
        requests=len(calls),
        steady=sum(r["phase"] == "steady" for r in calls),
        checks=sum(len(c["metrics"]) for c in ref),
    )


def clocks(ss):
    durations = [(r["finished_ns"] - r["started_ns"]) / 1e6 for r in ss]
    return durations, (ss[-1]["finished_ns"] - ss[0]["started_ns"]) / 1e9


def campaign(root, core):
    plan = read(root / "plan.json")
    status = read(root / "summary.json")
    check(
        status["passed"]
        and not plan["settings"]["pilot"]
        and len(core["cases"]) == plan["case_count"]
        and core["plan_sha256"] == sha(root / "plan.json"),
        "Missing campaign",
    )
    counts = Counter()
    for name, group in status["groups"].items():
        entries = {e["case"]: e for e in core["cases"] if e["group"] == name}
        check(group["status"] == "passed" and entries, "Missing group")
        raw = inside(root, next(iter(entries.values()))["raw"])
        check(
            sha(raw / "result.json") == group["measurements"]["result_sha256"],
            "Changed result",
        )
        result = read(raw / "result.json")
        check(
            result["passed"]
            and all(
                sha(inside(raw, e["path"])) == e["sha256"] for e in result["evidence"]
            ),
            "Changed raw output",
        )
        steady = defaultdict(list)
        for run in read(raw / "manifest.json")["runs"]:
            if run["fault"]:
                continue
            calls, part = requests(inside(raw, run["directory"]))
            counts.update(part)
            for r in calls:
                if r["phase"] == "steady":
                    steady[r["case_id"], run["start_index"]].append(r)
        for key, e in entries.items():
            times = []
            seconds = 0
            for i in range(e["starts"]):
                sample = steady.pop((key, i))
                ms, window = clocks(sample)
                times.extend(ms)
                seconds += window
            close(seconds, e["window_s"])
            close(sum(times) / 1000, e["active_s"])
            close(st.median(times), e["p50_ms"])
            for k, v in e["rates_per_second"].items():
                close(v, e["work"][k] / seconds)
        check(not steady, "Unreported cases")
    return counts


def bootstrap(values, config):
    rng = random.Random(config["seed"])
    logs = list(map(math.log, values))
    n = len(logs)
    estimates = sorted(
        math.exp(sum(rng.choices(logs, k=n)) / n) for _ in range(config["resamples"])
    )
    p = (1 - config["confidence"]) / 2
    for q in (p, 1 - p):
        position = q * (len(estimates) - 1)
        i = int(position)
        yield estimates[i] + (position - i) * (estimates[i + 1] - estimates[i])


def study(root, s):
    check(
        s["root_sha256"] == sha(root / "sealed.json")
        and s["plan_sha256"]
        == sha(root / "plan.json")
        == read(root / "freeze.json")["sha256"],
        "Study identity changed",
    )
    check(
        all(sha(inside(root, k)) == v for k, v in read(root / "sealed.json").items()),
        "Study changed",
    )
    plan = read(root / "plan.json")
    records = defaultdict(list)
    counts = Counter()
    for launch in plan["launches"]:
        calls, part = requests(root / f"launch-{launch['index']:02d}")
        counts.update(part)
        for key in launch["targets"]:
            ms, window = clocks(
                [
                    r
                    for r in calls
                    if r["case_id"] == key
                    and r["phase"] == "steady"
                    and r["mode"] == "full"
                ]
            )
            records[key].append((st.median(ms), window))
    check({x["case"] for x in s["matrix"]} == set(records), "Missing study rows")
    for case in s["matrix"]:
        key = case["case"]
        values = records[key]
        if plan["mode"] == "stability":
            pairs = defaultdict(dict)
            for unit, (ms, _) in zip(plan["launches"], values, strict=True):
                pairs[unit["pair"]][unit["arm"]] = ms
            ratios = [pair["A"] / pair["B"] for pair in pairs.values()]
            close(case["aa"]["ratio"], st.geometric_mean(ratios))
            for a, b in zip(
                bootstrap(ratios, plan["bootstrap"]), case["aa"]["ci95"], strict=True
            ):
                close(a, b)
        else:
            close(case["p50_ms"], st.median(row[0] for row in values))
            if case["batch"] > 1:
                speedups = [
                    sum(records[f"{key}_item{j}"][idx][1] for j in range(case["batch"]))
                    / total
                    for idx, (_, total) in enumerate(values)
                ]
                close(case["single_over_batch"], st.geometric_mean(speedups))
    return counts


def history(root, h):
    totals = Counter()
    data = defaultdict(list)
    for meta in h["archives"]:
        name = meta["archive"]
        path = inside(root / "traces", name)
        check(
            sha(path / "result.json") == meta["receipt_sha256"],
            "Changed historical source",
        )
        for run in read(path / "manifest.json")["runs"]:
            if run["fault"]:
                continue
            for row in rows(inside(path, run["directory"]) / "requests.jsonl"):
                data[name, row["case_id"]].append(row)
    for e in h["timings"]:
        sample = data.pop((e["archive"], e["case"]))
        bad = set(e["invalid_ids"])
        valid = 0
        ss = defaultdict(list)
        for r in sample:
            if r["phase"] == "steady":
                ss[r["start_index"]].append(r)
                if r["request_id"] not in bad:
                    valid += r["work"]["jobs"]
        secs = sum(clocks(block)[1] for block in ss.values())
        close(secs, e["steady_window_s"])
        close(valid / secs, e["valid_jobs_s"])
        totals.update(
            rows=1,
            requests=len(sample),
            steady=sum(map(len, ss.values())),
            invalid=len(bad),
        )
    check(
        not data and all(h["counts"][k] == v for k, v in totals.items()),
        "History totals differ",
    )
    return totals


def verify(folder):
    manifest = read(folder / "bundle.json")
    files = manifest["files"]
    check(
        manifest["schema"] == "bio.delivery.v1"
        and set(files)
        == {
            p.relative_to(folder).as_posix()
            for p in folder.rglob("*")
            if p.is_file() and p != folder / "bundle.json"
        },
        "Unexpected delivery contents",
    )
    for key, expected in files.items():
        check(sha(inside(folder, key)) == expected, "Digest mismatch: " + key)
    inputs = folder / "inputs"
    m = read(folder / "reports/matrix.json")
    check(m["schema"] == "bio.analytics.v1", "Unknown matrix")
    total = Counter()
    if m["core"]:
        total.update(campaign(inputs / "campaign", m["core"]))
    for label, s in m["studies"].items():
        total.update(study(inside(inputs / "studies", label), s))
    check(dict(total) == m["live"], "Live totals differ")
    archives = history(inputs / "history", m["history"]) if m["history"] else None
    return dict(
        files=len(files),
        live=total,
        history=archives,
        scope="file integrity, clocks, work, ratios and recorded gates",
        passed=True,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            verify(
                Path(sys.argv[1])
                if len(sys.argv) > 1
                else Path(__file__).resolve().parent
            ),
            indent=2,
        )
    )
