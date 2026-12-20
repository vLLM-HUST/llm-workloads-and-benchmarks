"""Bind solver and judge truncation to the same published case across deployments."""

import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import check_studio_hle_pairs as hle
import check_studio_frontier_scores as fs


def check(ok):
    if not ok:
        raise ValueError("Unverifiable science pair")


def state(r):
    def flag(k):
        check(str(r[k]) in ("True", "False"))
        return int(str(r[k]) == "True")

    check(r["solver_status"] == "ok")
    unknown = r["correct"] in (None, "")
    check(r["judge_status"] == ("invalid_judge" if unknown else "ok"))
    return (
        flag("solver_truncated"),
        flag("judge_truncated"),
        2 if unknown else flag("correct"),
    )


def pairs(left, right, n):
    a, b = ({r["case_id"]: r for r in rows} for rows in (left, right))
    check(len(a) == len(b) == len(left) == len(right) == n and a.keys() == b.keys())
    result = []
    for key in sorted(a):
        x, y = a[key], b[key]
        check(
            key
            and all(
                x.get(k) == y.get(k)
                for k in ("track", "subject", "modality", "answer_type")
            )
        )
        result.append(
            [
                key,
                x["track"],
                x["subject"],
                x.get("modality"),
                x.get("answer_type"),
                *state(x),
                *state(y),
            ]
        )
    return result


def export(root, kind):
    check(kind in ("hle", "frontier"))
    ref = (hle if kind == "hle" else fs).audit(root)

    def read(name):
        raw = (root / name).read_bytes()
        check(sha256(raw).hexdigest() == ref["files"][name])
        return gzip.decompress(raw) if name.endswith(".gz") else raw

    def table(name):
        return list(csv.DictReader(io.StringIO(read(name).decode("utf-8-sig"))))

    if kind == "hle":
        old = json.loads(read(hle.A + "per-case-outcomes.json.gz"))
        latest = table(hle.B + "b0-gold-per-case.csv") + table(
            hle.B + "b0-revision-per-case.csv"
        )
        groups = {"early_native": pairs(old, latest, 1811)}
    else:
        old = json.loads(read(fs.A + "per-case-outcomes.json"))
        better = json.loads(read(fs.B + "per-case-outcomes.json.gz"))["frontier"]
        native = table(fs.C + "b0-per-case.csv")
        reuse = table(fs.C + "paired-b1-per-case.csv")
        groups = {
            "earlier": pairs(old, better, 160),
            "native": pairs(native, reuse, 160),
        }
        check([r[:5] for r in groups["earlier"]] == [r[:5] for r in groups["native"]])
    return dict(kind=kind, revision=ref["revision"], files=ref["files"], groups=groups)


if __name__ == "__main__":
    print(
        json.dumps(
            export(Path(sys.argv[1]), sys.argv[2]),
            sort_keys=True,
            separators=(",", ":"),
        )
    )
