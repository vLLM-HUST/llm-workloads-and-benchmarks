"""Reconstruct first policy divergence from published SWE returns and native task receipts."""

import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

from check_studio_attempt_budget import collect
from check_studio_project_five import INVENTORY, REV
from check_studio_swe_progress import trajectory
from check_studio_swe_windows import ARMS, published, require


def decision(tokens, elapsed, attempts, deadline, *, adaptive):
    """Use only the rendered length and counters known before submission."""
    require(
        type(tokens) is int and tokens > 0 and type(attempts) is int and attempts >= 0
    )
    require(
        type(elapsed) in (int, float) and 0 <= elapsed < 1e9 and type(adaptive) is bool
    )
    require(type(deadline) is int and deadline in (900, 1200, 3600))
    if elapsed >= deadline:
        return "deadline", 0
    if attempts >= 100:
        return "count", 0
    room = 32768 - tokens
    if room < 1:
        return "full", 0
    if room < 4096:
        return ("reduce", room) if adaptive else ("reserve", 0)
    return "unchanged", 4096


def first_difference(rows, seconds):
    rows = sorted(rows, key=lambda r: float(r["start"]))
    for i, (end, tokens, output, *_) in enumerate(trajectory(rows)):
        start = float(rows[i]["start"])
        off, limit = decision(tokens, start, i, seconds, adaptive=False)
        on, cap = decision(tokens, start, i, seconds, adaptive=True)
        if off != on:
            require(off == "reserve" and on == "reduce")
            return dict(
                state="different",
                step=i + 1,
                available=cap,
                start=start,
                end=end,
                recorded_output=output if end <= seconds else None,
            )
        if limit == 0:
            return dict(state=off)
        if end > seconds:
            return dict(state="in_flight")
        if output > limit:
            return dict(state="prior_output_conflict")
    return dict(state="end_of_observations")


def exposure(root):
    data = published(root, "data/normal-client-returns.csv.gz")
    meta = published(root, "report.json")
    doc = json.loads(meta)
    config = doc["configuration"]
    require(not doc["quality_gate"] and config["arrival_time"] == 0)
    keys = (
        "programs_per_arm",
        "unique_tasks",
        "replicas_per_task",
        "agent_wall_seconds",
        "max_steps",
        "max_output_tokens",
        "context_tokens",
    )
    require([config[k] for k in keys] == [128, 8, 16, 3600, 200, 4096, 262144])
    buckets = defaultdict(list)
    for row in csv.DictReader(io.StringIO(gzip.decompress(data).decode())):
        buckets[row["arm"], row["program"]].append(row)
    require(len(buckets) == 384 and sum(map(len, buckets.values())) == 12814)
    groups = {}
    for arm in ARMS:
        programs = [buckets[arm, f"task-{i:03d}"] for i in range(128)]
        require(all(0 < len(rows) <= 100 for rows in programs))
        groups[arm] = {
            str(t): [first_difference(rows, t) for rows in programs]
            for t in (1200, 3600)
        }
    return dict(
        returns=sha256(data).hexdigest(), report=sha256(meta).hexdigest(), groups=groups
    )


def candidates(swe, terminal):
    source = collect(swe, terminal)
    specs = {
        x["task_id"]: x
        for name in INVENTORY.values()
        for x in json.loads(gzip.decompress((terminal / name).read_bytes()))
    }
    result, identities = {}, {}
    for dataset, rows in source["cohorts"].items():
        for r in rows:
            if dataset == "swe-bench-pro" and r["http"] is not None:
                raw = (swe / r["source"]).read_bytes()
                require(sha256(raw).hexdigest() == source["sources"][r["source"]])
                doc = json.loads(raw)
                identities[r["source"]] = dict(
                    task_sha256=doc["task_identity_sha256"],
                    http=r["http"],
                    applied=doc["grading"]["patch_applied"],
                    original=r["original"],
                )
            if r["rejected"] != 1:
                continue
            path = r["source"]
            info = dict(
                http=r["http"],
                seconds=r["seconds"],
                source_sha256=source["sources"][path],
                score=r["original"],
                agent_limit=r["deadline"],
            )
            if dataset == "swe-bench-pro":
                raw = (swe / path).read_bytes()
                require(sha256(raw).hexdigest() == info["source_sha256"])
                d = json.loads(raw)
                g = d["grading"]
                require(
                    not r["submitted"]
                    and r["missing_tests"] == 0
                    and r["original"] == 0
                )
                info.update(
                    task_sha256=d["task_identity_sha256"],
                    patch_bytes=d["agent"]["patch_bytes"],
                    applied=g["patch_applied"],
                    tests=g["official_test_coverage"]["fail_to_pass"],
                    verifier_limit=None,
                    rejected_input_floor=None,
                    status="verify_protocol",
                )
            else:
                spec = specs[r["task"]]
                limit = int(spec["verifier_timeout_sec"])
                status = (
                    "over_budget"
                    if limit > 900 or r["deadline"] > 1200
                    else "missing_length_bound"
                    if r["rejected_input_floor"] is None
                    else "check_sandbox"
                )
                info.update(
                    task=r["task"],
                    verifier_limit=limit,
                    status=status,
                    rejected_input_floor=r["rejected_input_floor"],
                )
            result[path] = info
    require(len(result) == 7)
    return dict(refusals=result, http_verified=identities)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("service", "swe", "terminal"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    print(
        json.dumps(
            dict(
                revision=REV,
                candidates=candidates(a.swe, a.terminal),
                service=exposure(a.service),
            ),
            sort_keys=True,
            allow_nan=False,
        )
    )
