"""Revalidate a relocated campaign against its frozen inputs, including reused attempts."""

from collections import Counter, defaultdict
from pathlib import Path
import re

from ..bio_acquire import require
from ..bio_campaign import checked
from ..bio_catalog import digest, fingerprint
from ..bio_history import verified_archive
from ..bio_registry import read_document as read
from .costs import aggregate, data, measure, recoveries
from .evidence import child, member


def locate(root, group, record):
    attempt = record["attempts"][-1]
    require(
        record["status"] == attempt["status"] == "passed"
        and record["binding"] == attempt["identity"]
        and record["binding"]["weights_checked"],
        "Missing accepted attempt",
    )
    # A resume may have reverified an older raw directory. Never open a recorded absolute path.
    path = Path(attempt["archive"])
    require(
        path.name == "raw"
        and path.parent.parent.name == group
        and re.fullmatch(r"attempt-[0-9]+(?:-retry)*", path.parent.name)
        and str(path) == record["measurements"]["archive"],
        "Invalid archive location",
    )
    return child(root, Path(member(group)) / path.parent.name / "raw")


def verify_group(root, plan, job, record):
    path = locate(root, job["group"], record)
    old = record["measurements"]
    for run in read(path / "manifest.json")["runs"]:
        child(path, run["directory"])
    receipt = read(path / "result.json")
    inventory = {
        p.relative_to(path).as_posix()
        for p in path.rglob("*")
        if p.is_file() and p != path / "result.json"
    }
    require(
        inventory == {r["path"] for r in receipt["evidence"]},
        "Incomplete evidence index",
    )
    actual = checked(path, job, record["binding"], False, old["result_sha256"])
    require(
        actual | {"archive": old["archive"]} == old,
        "Campaign rollup differs from raw records",
    )
    require(
        all(actual[k] == plan[k + "_head"] for k in ("scientist", "benchmark")),
        "Wrong campaign version",
    )
    manifest, summary, _ = verified_archive(path)
    require(
        not actual["explicitly_invalid_all_phases"],
        "Explicitly invalid output in measured cases",
    )
    require(
        receipt["checks"] and all(c["passed"] for c in receipt["checks"]),
        "Failed group gate",
    )
    require(
        digest(path / "suite.json") == manifest["suite_sha256"]
        and manifest["effective_protocol"] == job["suite"]["protocol"],
        "Campaign protocol mismatch",
    )
    require(
        {c["case_id"] for c in summary["cases"]}
        == {r["id"] for r in job["suite"]["cases"]},
        "Incomplete group",
    )
    return path, manifest, actual


def device_id(raw):
    dev = read(raw / "device.json")
    numbers = [
        v.removeprefix("/dev/davinci")
        for v in dev["device_nodes"]
        if re.fullmatch("/dev/davinci[0-9]+", v)
    ]
    require(dev["passed"] and len(numbers) == 1, "Ambiguous device identity")
    return [numbers[0], dev["name"].removeprefix("Ascend")]


def group_costs(root, raw, manifest, metrics, job, sensors):
    rel = raw.relative_to(root)
    runs = defaultdict(list)
    resolved = {c["id"]: c for c in manifest["resolved_cases"]}
    for run in manifest["runs"]:
        if run["fault"]:
            continue
        d = child(raw, run["directory"])
        native = read(d / "native.json")
        rows = data(d / "requests.jsonl")
        for cid in dict.fromkeys(x["case_id"] for x in rows if x["phase"] == "steady"):
            runs[cid].append(
                measure(run, rel, native, rows, cid, sensors, "cells" in resolved[cid])
            )
    for entry in metrics["cases"]:
        cid = entry["case"]
        result = aggregate(entry, runs[cid])
        result.update(
            group=job["group"],
            role="prerequisite" if cid in job["prerequisites"] else "target",
            raw=rel.as_posix(),
            result_sha256=metrics["result_sha256"],
            resolved_sha256=fingerprint(resolved[cid]),
            dtype=job["suite"]["engine_options"]["dtype"],
            protocol=metrics["protocol"],
            history=[],
        )
        yield result


def derive(root, samples=None):
    plan = read(root / "plan.json")
    summary = read(root / "summary.json")
    groups = summary["groups"]
    names = [j["group"] for j in plan["jobs"]]
    require(
        summary["plan_sha256"] == fingerprint(plan)
        and summary["mode"] == "run"
        and summary["passed"]
        and not plan["settings"]["pilot"],
        "Expected a completed non-pilot campaign",
    )
    require(
        names and names == list(groups) and len(names) == len(set(names)),
        "Incomplete planned coverage",
    )
    require(
        not plan["benchmark_edits"] and not plan["scientist_edits"],
        "Uncommitted measurement sources",
    )
    require(
        not (samples and plan["settings"].get("telemetry")),
        "Cannot override recorded telemetry",
    )
    external = data(samples) if samples else []
    counts = Counter()
    cases = []
    device = None
    for job in plan["jobs"]:
        record = groups[job["group"]]
        raw, manifest, metrics = verify_group(root, plan, job, record)
        current = device_id(raw)
        require(device is None or device == current, "Mixed campaign devices")
        device = current
        sensors = external
        if plan["settings"].get("telemetry"):
            receipt = read(raw.parent / "telemetry.json")
            path = raw.parent / "telemetry.jsonl"
            require(
                receipt["device"] == device and receipt["sha256"] == digest(path),
                "Invalid sensor evidence",
            )
            sensors = data(path)
        if samples or plan["settings"].get("telemetry"):
            require(
                sensors
                and all(e["start_ns"] <= e["end_ns"] for e in sensors)
                and all(
                    a["end_ns"] <= b["start_ns"] for a, b in zip(sensors, sensors[1:])
                ),
                "Invalid telemetry clocks",
            )
        cost = list(group_costs(root, raw, manifest, metrics, job, sensors))
        cases.extend(cost)
        counts.update(
            {
                k: metrics[k]
                for k in (
                    "requests",
                    "checks",
                    "recoveries",
                    "faults",
                    "explicitly_invalid_all_phases",
                )
            }
        )
    require(len(cases) == plan["case_count"], "Incomplete campaign")
    counts["steady"] = sum(r["steady"] for r in cases)
    return dict(
        schema="bio.costs.v1",
        scientist=plan["scientist_head"],
        benchmark=plan["benchmark_head"],
        device=device,
        plan_sha256=digest(root / "plan.json"),
        counts=counts,
        cases=cases,
        recoveries=recoveries(cases),
        telemetry_sha256=digest(samples) if samples else None,
    )
