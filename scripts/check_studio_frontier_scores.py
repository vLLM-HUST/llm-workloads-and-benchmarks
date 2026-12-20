"""Verify FrontierScience evidence reuse and compare research scores on matched cases."""

import csv
import gzip
from hashlib import sha1, sha256
import io
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
import subprocess
import sys

REV = "bd50b07b39d4f5e836348f4f5f1e9c2a9e548ced"
A = "reports/frontierscience-qwen35-b0-precheck-20261013/"
B = "reports/betterscale-dataset-validation-20261015/"
C = "reports/frontierscience-native018-paired-20261025/"
D = "reports/frontierscience-combination-quality-20261022/"


def check(ok):
    if not ok:
        raise ValueError("FrontierScience evidence mismatch")


def index(rows):
    result = {r["case_id"]: r for r in rows}
    check(len(result) == len(rows) == 160)
    for r in rows:
        if r["track"] == "research":
            v = r["score"]
            if v in ("", None):
                check(
                    r["judge_status"] == "invalid_judge" and r["correct"] in ("", None)
                )
            else:
                check(
                    isfinite(float(v))
                    and 0 <= float(v) <= 10
                    and r["judge_status"] == "ok"
                )
                check(str(r["correct"]) == str(float(v) >= 7))
    return result


def compare(x, y):
    ids = x.keys() & y.keys()
    check(ids)
    a, b = [mean(v[i] for i in sorted(ids)) for v in (x, y)]
    thresholds = {}
    for t in range(1, 11):
        thresholds[str(t)] = dict(
            left=sum(s >= t for s in x.values()),
            right=sum(s >= t for s in y.values()),
            gained=sum(x[i] < t <= y[i] for i in ids),
            lost=sum(y[i] < t <= x[i] for i in ids),
        )
    return dict(
        left_n=len(x),
        right_n=len(y),
        both=len(ids),
        left_mean=mean(x.values()),
        right_mean=mean(y.values()),
        paired_left=a,
        paired_right=b,
        increased=sum(x[i] < y[i] for i in ids),
        decreased=sum(x[i] > y[i] for i in ids),
        thresholds=thresholds,
    )


def pair(left, right):
    x, y = index(left), index(right)
    check(
        x.keys() == y.keys()
        and all(
            (x[i]["track"], x[i]["subject"]) == (y[i]["track"], y[i]["subject"])
            for i in x
        )
    )
    result = {}
    for subject in ("all", "physics", "biology", "chemistry"):
        keys = [
            i
            for i, r in x.items()
            if r["track"] == "research" and subject in ("all", r["subject"])
        ]
        check(len(keys) == (60 if subject == "all" else 20))
        result[subject] = dict(
            n=len(keys),
            **compare(
                *[
                    {
                        i: float(v[i]["score"])
                        for i in keys
                        if v[i]["score"] not in (None, "")
                    }
                    for v in (x, y)
                ]
            ),
        )
    return result


def audit(root):
    repo = Path(__file__).resolve().parents[1]
    tree = subprocess.check_output(
        ["git", "-C", str(repo), "ls-tree", "-r", REV, "--", A, B, C, D], text=True
    )
    ids = {s.split("\t")[1]: s.split()[2] for s in tree.splitlines()}
    files = {}

    def read(path):
        raw = (root / path).read_bytes()
        check(sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == ids[path])
        files[path] = sha256(raw).hexdigest()
        return raw

    for folder in (A, B, D):
        read(folder + "README.md")
    early = json.loads(read(A + "per-case-outcomes.json"))
    better = json.loads(gzip.decompress(read(B + "per-case-outcomes.json.gz")))[
        "frontier"
    ]
    provenance = json.loads(read(C + "provenance.json"))
    contract = json.loads(read(D + "contract.json"))
    reuse = json.loads(read(C + "paired-b1-reuse-audit.json"))
    b0 = read(C + "b0-per-case.csv")
    b1 = read(C + "paired-b1-per-case.csv")
    check(
        b1 == read(D + "per_case.csv")
        and reuse["status"] == "complete_paired_B1_reusable"
    )
    check(
        provenance["contract_sha256"]
        == reuse["contract_sha256"]
        == files[D + "contract.json"]
    )
    for filename in (
        "b0-per-case.csv",
        "paired-b1-per-case.csv",
        "paired-b1-reuse-audit.json",
    ):
        check(files[C + filename] == provenance["sources"][filename]["sha256"])
    counts = provenance["counts"]
    check(
        counts["reused_solver"] == counts["reused_judge"] + counts["new_judge"] == 160
    )
    a = json.loads(read(A + "report.json"))
    b = json.loads(read(B + "report.json"))
    check(
        a["dataset"]["declared_revision"]
        == provenance["revision"]
        == contract["declared_revision"]
    )
    check(
        a["dataset"]["sources"] == contract["sources"]
        and contract["success_threshold"] == 7
    )
    load = []
    for r in (a["performance"], b["frontier_bench"]):
        check(r["completed"] == r["num_prompts"] == 160 and r["failed"] == 0)
        check(isclose(r["output_throughput"] * r["duration"], 40960))
        load.append(
            dict(
                output_per_s=r["output_throughput"],
                ttft_ms=r["mean_ttft_ms"],
                tpot_ms=r["mean_tpot_ms"],
            )
        )
    native = [list(csv.DictReader(io.StringIO(v.decode()))) for v in (b0, b1)]
    check(set(index(early)) == set(index(native[0])))
    return dict(
        revision=REV,
        files=files,
        comparison=dict(earlier=pair(early, better), native=pair(*native)),
        b0_counts=counts,
        b1_reused=True,
        early_burst=load,
        ranking_eligible=False,
        threshold=7,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
