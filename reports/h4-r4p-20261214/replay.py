"""Recompute normalized measurements with the standard library. Python 3.10+."""

import hashlib
import json
from pathlib import Path
from statistics import mean, median

root = Path(__file__).resolve().parent


def check(ok):
    if not ok:
        raise ValueError("inconsistent evidence")


def pct(values, q):
    a = sorted(values)
    i = (len(a) - 1) * q
    k = int(i)
    return (1 - (i - k)) * a[k] + (i - k) * a[k + 1]


def table(headers, rows):
    return "\n".join(
        "| " + " | ".join(map(str, r)) + " |"
        for r in [headers, ["---"] * len(headers), *rows]
    )


def calculate():
    probes = json.loads((root / "probes.json").read_bytes())
    runs = json.loads((root / "observations.json").read_bytes())
    names = ["discovery", "validation", "planning", "rendering", "evidence_setup"]
    med = {}
    cpu = []
    for name in (
        "original",
        "explicit",
        "default-local",
        "274",
        "R2",
        "R2p",
        "R3p",
        "R4p",
        "R6p",
    ):
        extra = []
        parts = []
        for (a, b), (c, d), phases in probes[name]:
            check(b > a and d > c and [p[0] for p in phases] == names)
            check(all(a <= start <= end <= b for _, start, end in phases))
            extra.append(((b - a) - (d - c)) / 1e6)
            parts.append(
                [(phases[0][1] - a) / 1e6] + [(v - u) / 1e6 for _, u, v in phases]
            )
        med[name] = median(extra)
        cpu.append(
            [name, len(extra)]
            + [
                f"{x:.3f}"
                for x in [min(extra), med[name], max(extra), *map(median, zip(*parts))]
            ]
        )
    lines = [
        "## CPU diagnostics (ms)",
        table(["Version", "n", "min", "median", "max", "before", *names], cpu),
        "R4p reduction vs #274 %.2f%%, vs original %.2f%%. Above 250 ms by %.3f ms."
        % (
            100 * (1 - med["R4p"] / med["274"]),
            100 * (1 - med["R4p"] / med["original"]),
            med["R4p"] - 250,
        ),
    ]
    values = {}
    full, details, pairs, smoke = [], [], [], []
    answers, bodies = set(), set()
    seq = ["fm1", "fe1", "fe2", "fm2"]
    check(sorted(seq, key=lambda k: runs[k]["start"]) == seq)
    for k in ["fm1", "fe1", "fm2", "fe2", "rm1", "re1", "re2", "rm2"]:
        r = runs[k]
        check(r["cleanup"] and r["guard"] and r["exit"] == 0)
        check(
            set(r["slots"])
            == {"api-server-0", "engine-core-scheduler-0", "worker-0", "worker-1"}
        )
        check(
            all(
                s == ["ascend_kvcompress", "request_lifecycle_profiler"]
                for s in r["slots"].values()
            )
        )
        ready = (r["ready"] - r["start"]) / 1e9
        if k.startswith("r"):
            check(
                r["smoke"] == runs["rm1"]["smoke"]
                and [x[0] for x in r["smoke"]] == [200, 200]
            )
            smoke.append(f"{k} {ready:.6f}")
            continue
        lat, starts, ends = [], [], []
        for kind, start, end, status, ok, body, answer in r["rows"]:
            check(
                ok
                and status == 200
                and end >= start
                and answer
                and kind in ("measured", "warmup")
            )
            answers.add(answer)
            bodies.add(body)
            if kind == "measured":
                lat.append((end - start) / 1e9)
                starts.append(start)
                ends.append(end)
        check(len(r["rows"]) == 272 and len(lat) == 256)
        check(
            all(
                r["events"].count(e) == 272
                for e in ["request_finished", "request_kv_reclaimed"]
            )
        )
        rate = len(lat) * 1e9 / (max(ends) - min(starts))
        p50, p95, p99 = (pct(lat, q) for q in [0.50, 0.95, 0.99])
        values[k] = (ready, rate, p99)
        full.append(
            [
                k,
                f"{ready:.6f}",
                f"{rate:.8f}",
                f"{p50:.6f}",
                f"{p95:.6f}",
                f"{p99:.6f}",
                "272/272",
            ]
        )
        phases = {
            n: (v - u) / 1e6 for n, role, u, v in r["phases"] if role == "manager"
        }
        check(set(phases) == (set(names) if k.startswith("fe") else set()))
        workers = [
            (u, v)
            for n, role, u, v in r["phases"]
            if n == "worker_loading" and role in ("worker-0", "worker-1")
        ]
        check(len(workers) == 2)
        envelope = (max(v for u, v in workers) - min(u for u, v in workers)) / 1e6
        details.append(
            [
                k,
                *[f"{phases[n]:.4f}" if n in phases else "—" for n in names],
                f"{envelope:.4f}",
                len(r["lines"]),
                sum(r["lines"]),
                "/".join(map(str, r["hbm_mib"])),
            ]
        )
    check(len(answers) == len(bodies) == 1)
    lines += [
        "## TP2 full load (fm1 → fe1 → fe2 → fm2)",
        table(["Run", "Ready s", "req/s", "P50 s", "P95 s", "P99 s", "OK"], full),
        table(
            ["Run", *names, "worker span ms", "messages", "bytes", "HBM MiB"], details
        ),
    ]
    for i in ("1", "2"):
        e, m = values["fe" + i], values["fm" + i]
        pairs.append([(e[0] - m[0]) * 1000, *[100 * (x - y) / y for x, y in zip(e, m)]])
    comparison = []
    for label, row in zip(["1", "2", "Mean"], pairs + [list(map(mean, zip(*pairs)))]):
        ok = row[0] <= 250 and row[1] <= 5 and row[2] >= -1 and row[3] <= 2
        comparison.append([label, *[f"{x:+.5f}" for x in row], str(ok)])
    lines.append(
        table(
            ["Pair", "Δ ms", "Δ ready %", "Δ throughput %", "Δ P99 %", "Screen"],
            comparison,
        )
    )
    bad = runs["M1"]
    counts = [
        sum(1 for x in bad["rows"] if x[0] == k and x[4])
        for k in ("warmup", "measured")
    ]
    check(
        not bad["guard"] and bad["exit"] != 0 and bad["cleanup"] and counts == [16, 86]
    )
    lines += [
        "Separate short/long qualification, ready s: " + ", ".join(smoke),
        "Excluded M1: "
        + bad["exclusion"]
        + ". Warmup and measured successes: "
        + str(counts),
    ]
    return "\n\n".join(lines) + "\n"


if __name__ == "__main__":
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        check(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest)
    report = calculate()
    check(report.encode() == (root / "evaluation.txt").read_bytes())
    print(report)
