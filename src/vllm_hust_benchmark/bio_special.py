"""Interpret representative historical measurements using only their own timing contracts."""

from collections import defaultdict
import math
import statistics as st
from .bio_catalog import digest
from .bio_acquire import require
from .bio_registry import read_document


def paired(record):
    rows = record["pairs"]
    require(
        len(rows) == 12 and all(set(pair) == {"B", "C"} for pair in rows),
        "Incomplete historical B/C pairs",
    )
    for key in ("B", "C"):
        values = [p[key]["ms"] for p in rows]
        require(
            all(v > 0 for v in values)
            and st.median(values) == record["median_ms"][key],
            "B/C median mismatch",
        )
        require(
            math.isclose(
                len(values) * 1000 / sum(values),
                record["serial_requests_per_second"][key],
                rel_tol=1e-8,
            ),
            "Throughput denominator changed",
        )
    change = 100 * (st.median(pair["C"]["ms"] / pair["B"]["ms"] for pair in rows) - 1)
    require(
        math.isclose(change, record["paired_median_percent"], abs_tol=1e-8),
        "Incorrect historical ratio",
    )
    return change


def project(root):
    directory = root / "docs/modularization/evidence"
    items = []

    def evidence(file):
        path = directory / file
        return read_document(path), dict(
            path=path.relative_to(root).as_posix(), sha256=digest(path)
        )

    batch, src = evidence("stage3-bert-batching-dbe30b5-20261124.json")
    for profile, detail in batch.items():
        run = detail["run"]
        require(
            run["scope"] == "instrumented_boundary_batch_diagnostic",
            "Unrecognized probe",
        )
        groups = defaultdict(list)
        for row in run["samples"]:
            groups[row["path"]].append(row["instrumented_seconds"])
        require(
            set(groups) == {"original", "first_request", "steady_request"}
            and all(len(v) == 12 for v in groups.values()),
            "Incomplete instrumented trace",
        )
        items.append(
            src
            | dict(
                stage=3,
                case=profile,
                scope=run["scope"],
                tokens=run["tokens"],
                n_per_path=12,
                median_s={k: st.median(v) for k, v in groups.items()},
                comparable_within=False,
                reason="Instrumented boundary diagnostic only. First, resident and reference paths have different setup costs.",
            )
        )
    native, src = evidence("stage6-m55-score-timing-20261201.json")
    for name, record in native["cases"].items():
        change = paired(record)
        items.append(
            src
            | dict(
                stage=6,
                case=name,
                scope=native["method"],
                profile=record["profile"],
                pairs=12,
                median_ms=record["median_ms"],
                paired_change_pct=change,
                serial_requests_per_second=record["serial_requests_per_second"],
                review_threshold_pct=native["review_threshold_percent"],
                within_review_threshold=record["within_review_threshold"],
                comparable_within=True,
                reason="Same worker, inputs and CPU return. A positive C/B delta means additional time.",
            )
        )
    check, src = evidence("stage6-if1-score-ab-20261126.json")
    require("performance" in check["not_measured"], "Recheck parity-only scope")
    items.append(
        src
        | dict(
            stage=6,
            case=check["case"],
            scope=check["input_boundary"],
            denominators=check["checks"]["denominators"],
            passed=check["checks"]["passed"],
            comparable_within=False,
            reason="Parity-only A/B; no performance measurement.",
        )
    )
    workflow, src = evidence("stage7-m44/performance.json")
    for name, case in workflow["cases"].items():
        for route, value in case["medians"].items():
            raw = [row for row in case["raw"] if row["route"] == route]
            require(
                [x["iteration"] for x in raw] == list(range(6))
                and st.median(r["seconds"] for r in raw[1:]) == value,
                "Incorrect historical steady denominator",
            )
        items.append(
            src
            | dict(
                stage=7,
                case=name,
                scope="Prepared workload. Exclude iteration 0 per route. Preprocessing and PDB materialization are distinct observations.",
                recycles=workflow["recycles"],
                median_s=case["medians"],
                peak_bytes=case["peaks"],
                passed=case["passed"],
                steady_per_route=5,
                preprocess_s=workflow["preprocess_seconds"],
                pdb_s={
                    k: v["pdb_seconds"]
                    for k, v in workflow["profiles"].items()
                    if k.startswith(name.split("x")[0] + "-")
                },
                comparable_within=True,
                reason="Compare only equivalent adapter and assembled calls for this case.",
            )
        )
    return {
        "items": items,
        "cross_suite_ratio_allowed": False,
        "scope": "Historical observations; no claims for the current build.",
    }
