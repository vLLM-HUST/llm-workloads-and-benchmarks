"""Reconcile HLE historical cases, conditional modality contrasts and independent burst tests."""

from collections import defaultdict
import csv
import gzip
from hashlib import sha1, sha256
import io
import json
from math import isclose
from pathlib import Path
import subprocess
import sys

REV = "bd50b07b39d4f5e836348f4f5f1e9c2a9e548ced"
A = "reports/hle-verified-qwen35-20261015/"
B = "reports/hle-native018-completed-20261026/"


def require(ok):
    if not ok:
        raise ValueError("HLE pair evidence mismatch")


def standardize(groups, minimum):
    keep = [g for g in groups if min(len(g["text"]), len(g["image"])) >= minimum]
    n = sum(len(g["image"]) for g in keep)
    require(n > 0)

    def rate(mode, field):
        return (
            sum(
                len(g["image"]) * sum(r[field] for r in g[mode]) / len(g[mode])
                for g in keep
            )
            / n
        )

    gap = rate("image", "correct") - rate("text", "correct")
    return dict(
        cells=len(keep),
        image=n,
        text=sum(len(g["text"]) for g in keep),
        limited_gap=rate("image", "limited") - rate("text", "limited"),
        correct_gap=gap,
        possible_gap=[gap - rate("text", "unknown"), gap + rate("image", "unknown")],
    )


def state(r):
    require(
        r["solver_status"] == "ok" and str(r["solver_truncated"]) in ("True", "False")
    )
    require(str(r["correct"]) in ("True", "False", "", "None"))
    unknown = r["correct"] in (None, "")
    require(r["judge_status"] == ("invalid_judge" if unknown else "ok"))
    return dict(
        correct=str(r["correct"]) == "True",
        unknown=unknown,
        limited=str(r["solver_truncated"]) == "True",
    )


def pair(old, new):
    require(
        all(
            old[k] == new[k]
            for k in ("case_id", "track", "modality", "subject", "answer_type")
        )
    )
    return state(old), state(new)


def summarize(pairs):
    result = dict(
        n=len(pairs),
        both_valid=sum(not (a["unknown"] or b["unknown"]) for a, b in pairs),
    )
    for i, key in enumerate(("early", "native")):
        result[key] = {
            f: sum(p[i][f] for p in pairs) for f in ("correct", "unknown", "limited")
        }
    for k, x, y in (("gained", False, True), ("lost", True, False)):
        result[k] = sum(
            not (a["unknown"] or b["unknown"])
            and (a["correct"], b["correct"]) == (x, y)
            for a, b in pairs
        )
    return result


def audit(root):
    repo = Path(__file__).resolve().parents[1]
    lines = subprocess.check_output(
        ["git", "-C", str(repo), "ls-tree", "-r", REV, "--", A, B], text=True
    )
    ids = {s.split("\t")[1]: s.split()[2] for s in lines.splitlines()}
    files = {}

    def read(path):
        raw = (root / path).read_bytes()
        require(sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == ids[path])
        files[path] = sha256(raw).hexdigest()
        return raw

    read(A + "README.md")
    read(B + "README.md")
    early = json.loads(read(A + "report.json"))
    original = json.loads(gzip.decompress(read(A + "per-case-outcomes.json.gz")))
    index = {x["case_id"]: x for x in original}
    provenance = json.loads(read(B + "provenance.json"))
    require(
        len(original) == len(index) == 1811
        and provenance["dataset_revision"] == early["dataset"]["declared_revision"]
    )
    require(
        provenance["new_solver_answers"] + provenance["retained_qualification_answer"]
        == 1811
    )
    tracks = {}
    for name, n in (("gold", 668), ("revision", 1143)):
        filename = "b0-" + name + "-per-case.csv"
        rows = list(csv.DictReader(io.StringIO(read(B + filename).decode("utf-8-sig"))))
        require(files[B + filename] == provenance["sources"][filename]["sha256"])
        require(len(rows) == len({r["case_id"] for r in rows}) == n)
        groups = [defaultdict(lambda: dict(text=[], image=[])) for _ in range(2)]
        modes = dict(text=[], image=[])
        for r in rows:
            require(r["track"] == name)
            p = pair(index[r["case_id"]], r)
            modes[r["modality"]].append(p)
            for g, v in zip(groups, p, strict=True):
                g[r["subject"], r["answer_type"]][r["modality"]].append(v)
        tracks[name] = dict(
            total_cells=len(groups[0]),
            modes={k: summarize(v) for k, v in modes.items()},
            adjusted={
                label: {str(m): standardize(g.values(), m) for m in (1, 5, 10)}
                for label, g in zip(("early", "native"), groups)
            },
        )
    load = {}
    for key, r in early["performance"].items():
        require(
            r["completed"] == r["n"] and r["failed"] == 0 and r["input_tokens_verified"]
        )
        require(
            isclose(r["total_output_tokens"] / r["duration"], r["output_throughput"])
        )
        load[key] = {
            k: r[k]
            for k in (
                "n",
                "mean_ttft_ms",
                "mean_tpot_ms",
                "output_throughput",
                "total_input_tokens",
                "total_output_tokens",
            )
        }
    require(sum(g["n"] for g in load.values()) == 611)
    return dict(
        revision=REV,
        dataset_revision=provenance["dataset_revision"],
        files=files,
        tracks=tracks,
        early_burst=load,
        ranking_eligible=False,
        latency_joined=False,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
