"""Rebuild native diagnostic coverage from audited task receipts and budget grids."""

from collections import defaultdict
import json
from math import ceil
from pathlib import Path
import sys

from check_studio_attempt_budget import collect
from check_studio_swe_grading import audit, require


def classify(row, tests):
    tags = []
    if row["rejected"]:
        tags.append("refusal")
    if row["original"] is None:
        tags.append("unscored")
        if row["extra"]:
            tags.append("fallback")
        if row["rejected_input_floor"] is None:
            tags.append("unknown_input")
        return tags
    if row["original"]:
        tags.append("pass")
    if row["recovered"]:
        tags.append("recovery")
    if not row["submitted"]:
        tags.append("no_submission")
    if row["status"] == "LimitsExceeded":
        tags.append("limit")
    if tests is None:
        tags.append("no_detail")
    else:
        missed = sum(t["missing"] for t in tests.values())
        failed = sum(t["not_passed"] for t in tests.values())
        require(0 <= missed <= failed)
        if failed > missed:
            tags.append("observed_failure")
        if missed:
            tags.append("missing_only" if failed == missed else "mixed")
    require(tags)
    return tags


def profile(rows, unit, cap, seconds):
    known = [(r[unit], ceil(r["seconds"])) for r in rows if r[unit] is not None]
    inside = sum(x <= cap and y <= seconds for x, y in known)
    pending = sum(r[unit] is None and r["seconds"] <= seconds for r in rows)
    # Enumerate each candidate count budget and take the first time that adds a case.
    frontier = []
    for x in sorted({cap} | {x for x, y in known if x > cap}):
        times = sorted(y for a, y in known if a <= x)
        if len(times) > inside:
            y = max(seconds, times[inside])
            if not frontier or frontier[-1][1] > y:
                frontier.append([x, y])
    return dict(
        n=len(rows),
        known=len(known),
        covered=[inside, inside + pending],
        next_limits=frontier,
    )


def review(swe, terminal):
    data = collect(swe, terminal)
    grading = audit(swe)
    require(grading["revision"] == data["revision"])
    tests = {r["source"]: r["tests"] for r in grading["tasks"]}
    result = {}
    for dataset, rows in data["cohorts"].items():
        groups = defaultdict(list)
        for row in rows:
            for tag in classify(
                row, tests[row["source"]] if dataset == "swe-bench-pro" else None
            ):
                groups[tag].append(row)
        for unit in ("http", "recorded"):
            for cap, seconds in (
                (1, 1),
                (10, 900),
                (19, 125),
                (20, 125),
                (42, 395),
                (50, 600),
                (100, 1200),
                (10000, 86400),
            ):
                result[f"{dataset}/{unit}/{cap}/{seconds}"] = {
                    tag: profile(group, unit, cap, seconds)
                    for tag, group in groups.items()
                }
    return dict(revision=data["revision"], profiles=result)


if __name__ == "__main__":
    print(json.dumps(review(*map(Path, sys.argv[1:])), sort_keys=True))
