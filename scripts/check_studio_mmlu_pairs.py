"""Verify per-case MMLU transitions and composition arithmetic from the benchmark tree."""

from collections import defaultdict
import csv
from fractions import Fraction
import gzip
from hashlib import sha1, sha256
import io
import json
import math
from pathlib import Path
import subprocess
import sys

REV = "bd50b07b39d4f5e836348f4f5f1e9c2a9e548ced"
BASE = "reports/mmlu-pro-qwen35-b0-precheck-20261012/results/per-case-outcomes.csv.gz"
DIR = "reports/betterscale-dataset-validation-20261015/"


def check(ok):
    if not ok:
        raise ValueError("MMLU-Pro evidence or cell mismatch")


def verify_counts(cell, records):
    earlier = sum(x[0] for x in records)
    later = sum(x[1] for x in records)
    both = sum(x[0] * x[1] for x in records)
    expected = dict(
        n=len(records),
        earlier_correct=earlier,
        later_correct=later,
        gained=later - both,
        lost=earlier - both,
        earlier_output=sum(x[4] for x in records),
        invalid_either=sum(x[5] for x in records),
        earlier_limited=sum(x[2] for x in records),
        later_limited=sum(x[3] for x in records),
    )
    check(cell == expected and all(type(x) is int for x in cell.values()))


def verify(root, path):
    raw = path.read_bytes()
    d = json.loads(raw)
    check(d["schema"] == "studio-mmlu-pairs/1" and d["ranking_eligible"] is False)
    files = {}
    for f in (BASE, DIR + "per-case-outcomes.json.gz", DIR + "README.md"):
        oid = subprocess.check_output(
            [
                "git",
                "-C",
                str(Path(__file__).resolve().parents[1]),
                "rev-parse",
                REV + ":" + f,
            ],
            text=True,
        ).strip()
        b = (root / f).read_bytes()
        check(
            sha1(f"blob {len(b)}\0".encode() + b).hexdigest() == oid
            and sha256(b).hexdigest() == d["evidence"][f]
        )
        files[f] = b
    a = {
        x["case_id"]: x
        for x in csv.DictReader(io.StringIO(gzip.decompress(files[BASE]).decode()))
    }
    b = json.loads(gzip.decompress(files[DIR + "per-case-outcomes.json.gz"]))["mmlu"]
    check(len(a) == len(b) == 12032)
    cells = defaultdict(list)
    transitions = defaultdict(list)
    valid = defaultdict(list)
    subjects = set()
    for y in b:
        x = a.pop(y["case_id"])
        name = x["category"]
        check(
            y["category"] == name
            and y["transport_success"]
            and int(x["transport_success"]) == 1
        )
        subjects.add(name)
        idx = sum(int(x["prompt_tokens"]) >= v for v in (1024, 1536, 2048))
        limited = int(x["completion_tokens"]) == 2048
        check(limited == (x["finish_reason"] == "length"))
        z = (
            int(x["correct"]),
            int(y["correct"]),
            int(limited),
            int(y["length_limited"]),
            int(x["completion_tokens"]),
            int(not (int(x["valid"]) and y["valid"])),
        )
        k = "_to_".join("limit" if v else "stop" for v in z[2:4])
        transitions[k].append(z)
        if not z[5]:
            valid[k].append(z)
        for key in (name, "all", "others" if name != "history" else None):
            if key is not None:
                cells[key, idx].append(z)
                cells[key, -1].append(z)
    check(not a and len(subjects) == 14 and set(d["subjects"]) == subjects)
    verify_counts(d["total"], cells["all", -1])
    for label, groups in (("finish_changes", transitions), ("both_valid", valid)):
        check(set(groups) == d[label].keys())
        for k, items in groups.items():
            verify_counts(d[label][k], items)
    for name in subjects:
        verify_counts(d["subjects"][name]["total"], cells[name, -1])
        check(len(d["subjects"][name]["bins"]) == 4)
        for i, part in enumerate(d["subjects"][name]["bins"]):
            verify_counts(part, cells[name, i])
    check(len(d["bins"]) == 4)
    bounds = (0, 1024, 1536, 2048, 32768)
    for i, part in enumerate(d["bins"]):
        check((part["low"], part["high"]) == bounds[i : i + 2])
        for k in ("history", "others", "all"):
            verify_counts(part[k], cells[k, i])
    for key, pos in (("earlier_limited", 2), ("later_limited", 3)):

        def weighted(weights, rates):
            return sum(
                Fraction(len(cells[k, weights]), len(cells["all", weights]))
                * Fraction(sum(x[pos] for x in cells[k, rates]), len(cells[k, rates]))
                for k in ("history", "others")
            )

        total = weighted(3, 3) - weighted(2, 2)
        effect = (total + weighted(3, 2) - weighted(2, 3)) / 2
        for term, n in (
            ("composition_pp", effect),
            ("within_pp", total - effect),
            ("raw_pp", total),
        ):
            check(math.isclose(d["last_two"][key][term], float(100 * n), abs_tol=1e-10))
    return dict(
        revision=REV,
        sha256=sha256(raw).hexdigest(),
        matched=len(b),
        subjects=len(subjects),
        subject_bins=56,
        transitions=8,
        ranking_eligible=False,
    )


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]), Path(sys.argv[2]))))
