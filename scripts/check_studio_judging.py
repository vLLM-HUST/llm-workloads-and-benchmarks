"""Export anonymous joint counts from the frozen judge receipts."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys
from check_studio_project_five import verify


def state(row):
    result = row["correct"]
    if row["solver_status"] != "ok" or row["judge_status"] != (
        "ok" if result else "invalid_judge"
    ):
        raise ValueError("Unrecognized judging status")
    bit = {"True": 1, "False": 0}
    return (
        bit[row["solver_truncated"]],
        bit[row["judge_truncated"]],
        {"True": "correct", "False": "wrong", "": "unknown"}[result],
    )


def export(root):
    evidence = verify(root)
    files = {k: evidence["files"][k] for k in ("gold", "revision", "b0", "b1")}

    def read(key, n):
        with (root / files[key]["path"]).open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            rows = {r["case_id"]: r for r in unique(csv.DictReader(stream))}
        if len(rows) != n:
            raise ValueError("Unexpected case count")
        return rows

    hle, fs = Counter(), Counter()
    for key, n in (("gold", 668), ("revision", 1143)):
        for r in read(key, n).values():
            if r["track"] != key:
                raise ValueError("Track mismatch")
            hle[(key, r["modality"], r["answer_type"], *state(r))] += 1
    a, b = read("b0", 160), read("b1", 160)
    if a.keys() != b.keys():
        raise ValueError("Case mismatch")
    for k, r in a.items():
        if (r["track"], r["subject"]) != (b[k]["track"], b[k]["subject"]):
            raise ValueError("Stratum mismatch")
        fs[(r["track"], r["subject"], *state(r), *state(b[k]))] += 1
    return dict(
        schema="studio-judging/1",
        files=files,
        revision=evidence["revision"],
        hle=[[*k, v] for k, v in sorted(hle.items())],
        fs=[[*k, v] for k, v in sorted(fs.items())],
    )


def unique(rows):
    seen = set()
    for row in rows:
        key = row["case_id"]
        if not key or key in seen:
            raise ValueError("Empty or duplicated ID")
        seen.add(key)
        yield row


if __name__ == "__main__":
    print(json.dumps(export(Path(sys.argv[1])), sort_keys=True, separators=(",", ":")))
