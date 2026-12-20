"""Reconcile burst service totals and sample IDs separately from scored generations."""

from collections import Counter
import csv
import gzip
from hashlib import sha1, sha256
import io
import json
from math import gcd, isclose, isfinite
from pathlib import Path
from statistics import mean, median, quantiles
import subprocess
import sys

REV = "bd50b07b39d4f5e836348f4f5f1e9c2a9e548ced"
BASE = "reports/mmlu-pro-qwen35-b0-precheck-20261012/"
LATER = "reports/betterscale-dataset-validation-20261015/"


def check(ok):
    if not ok:
        raise ValueError("MMLU service or sampling receipt mismatch")


def phases(deltas, size):
    n = len(deltas)
    check(0 < size <= n)
    period = n // gcd(n, size)
    bins = Counter(
        sum(deltas[(start + i * n // size) % n] for i in range(size))
        for start in range(period)
    )
    check(sum(k * v for k, v in bins.items()) == sum(deltas) * size // gcd(n, size))
    return dict(
        period=period,
        inclusions=size // gcd(n, size),
        histogram=dict(bins),
        negative=sum(v for k, v in bins.items() if k < 0),
        tie=bins[0],
        positive=sum(v for k, v in bins.items() if k > 0),
    )


def service(r):
    check(
        r["num_prompts"] == r["completed"] == 200
        and r["failed"] == 0
        and r["total_output_tokens"] == 51200
    )
    check(isclose(r["output_throughput"], 51200 / r["duration"], rel_tol=1e-10))
    return dict(
        n=r["completed"],
        input_tokens=r["total_input_tokens"],
        output_tokens=r["total_output_tokens"],
        output_per_second=r["output_throughput"],
        duration_s=r["duration"],
        ttft_s=r["mean_ttft_ms"] / 1000,
        tpot_ms=r["mean_tpot_ms"],
        after_first_s=255 * r["mean_tpot_ms"] / 1000,
    )


def audit(root):
    repo = Path(__file__).resolve().parents[1]
    tree = subprocess.check_output(
        ["git", "-C", str(repo), "ls-tree", "-r", REV, "--", BASE, LATER], text=True
    )
    ids = {s.split("\t")[1]: s.split()[2] for s in tree.splitlines()}
    files = {}

    def read(name):
        raw = (root / name).read_bytes()
        check(sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == ids[name])
        files[name] = sha256(raw).hexdigest()
        return gzip.decompress(raw) if name.endswith(".gz") else raw

    for prefix in (BASE, LATER):
        read(prefix + "README.md")
    sample = json.loads(read(BASE + "bench/materialized.200.cases.json"))
    earlier = json.loads(read(BASE + "bench/mmlu-pro.json"))
    later = json.loads(read(LATER + "report.json"))["mmlu_bench"]
    a, b = service(earlier), service(later)
    lat = earlier["latencies"]
    check(len(lat) == 200 and all(isfinite(x) and x > 0 for x in lat))
    check(isclose(mean(lat), a["ttft_s"] + a["after_first_s"], abs_tol=1e-8))
    check(a["input_tokens"] == b["input_tokens"] == 282265)
    a.update(
        mean_s=mean(lat),
        median_s=median(lat),
        p95_s=quantiles(lat, n=100, method="inclusive")[94],
        within_s={str(t): sum(x <= t for x in lat) for t in (10, 30, 60, 90, 120)},
    )
    scored = list(
        csv.DictReader(
            io.StringIO(
                read(BASE + "results/per-case-outcomes.csv.gz").decode("utf-8-sig")
            )
        )
    )
    other = json.loads(read(LATER + "per-case-outcomes.json.gz"))["mmlu"]
    index = {r["case_id"]: r for r in other}
    check(
        len(scored)
        == len({r["case_id"] for r in scored})
        == len(other)
        == len(index)
        == 12032
    )
    check(sample == [scored[i * len(scored) // 200]["case_id"] for i in range(200)])
    check(all(index[r["case_id"]]["category"] == r["category"] for r in scored))

    def count(rows):
        ids = [r["case_id"] for r in rows]
        early = sum(int(r["correct"]) for r in rows)
        late = sum(index[k]["correct"] for k in ids)
        return dict(
            n=len(rows),
            early=early,
            late=late,
            delta=late - early,
            early_input=sum(int(r["prompt_tokens"]) for r in rows),
            early_output=sum(int(r["completion_tokens"]) for r in rows),
            early_limited=sum(r["finish_reason"] == "length" for r in rows),
        )

    selected = set(sample)
    deltas = [int(index[r["case_id"]]["correct"]) - int(r["correct"]) for r in scored]
    return dict(
        revision=REV,
        files=files,
        service=dict(early=a, late=b),
        scored=dict(
            sample=count([r for r in scored if r["case_id"] in selected]),
            rest=count([r for r in scored if r["case_id"] not in selected]),
            full=count(scored),
        ),
        phases=phases(deltas, 200),
        ranking_eligible=False,
        latency_joined=False,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
