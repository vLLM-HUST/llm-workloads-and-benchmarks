"""Versioned UTF-8 scientific products and request-scoped workflow observations.

Files are reconstructed from sealed request contents, never from ambient paths.
Quality observations retain their task-specific scope; they are not comparable
biological success scores across tasks or repeated independent samples.
"""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import PurePosixPath

import numpy as np


def relative_path(value):
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise ValueError("Invalid scientific artifact path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(p in {"", ".", ".."} for p in value.split("/")):
        raise ValueError("Scientific artifact path escapes its archive")
    return str(path)


def validate_artifact(item):
    if set(item) != {
        "filename",
        "content",
        "sha256",
        "media_type",
        "sample_index",
        "role",
    }:
        raise ValueError("Scientific artifact fields differ from v1")
    relative_path(item["filename"])
    if not isinstance(item["content"], str):
        raise ValueError("Scientific artifact content must be UTF-8 text")
    raw = item["content"].encode("utf-8")
    if hashlib.sha256(raw).hexdigest() != item["sha256"]:
        raise ValueError("Scientific artifact digest differs")
    if type(item["sample_index"]) is not int or item["sample_index"] < 0:
        raise ValueError("Scientific artifact sample index differs")
    if any(not isinstance(item[k], str) or not item[k] for k in ["media_type", "role"]):
        raise ValueError("Scientific artifact type or role is missing")
    return raw


def validate_observations(row):
    value = row["output"]
    stages, quality = value["scientific_timings"], value["scientific_quality"]
    if not stages or len({s["name"] for s in stages}) != len(stages):
        raise ValueError("Workflow stage names are missing or duplicated")
    previous = row["started_ns"]
    for stage in stages:
        if set(stage) != {"name", "started_ns", "finished_ns"}:
            raise ValueError("Workflow stage schema differs")
        start, stop = stage["started_ns"], stage["finished_ns"]
        if (
            type(start) is not int
            or type(stop) is not int
            or not previous <= start < stop <= row["finished_ns"]
        ):
            raise ValueError("Workflow stage is outside the actual request clock")
        relative_path(stage["name"])
        previous = stop
    if not quality or len({q["sample_index"] for q in quality}) != len(quality):
        raise ValueError("Scientific sample quality identities differ")
    for item in quality:
        if set(item) != {"scope", "valid", "metrics", "sample_index"}:
            raise ValueError("Scientific quality schema differs")
        if (
            not item["scope"]
            or type(item["valid"]) is not bool
            or type(item["sample_index"]) is not int
            or item["sample_index"] < 0
            or not item["metrics"]
        ):
            raise ValueError("Invalid scientific quality identity")
        for name, number in item["metrics"].items():
            if (
                not isinstance(name, str)
                or type(number) not in (int, float)
                or not math.isfinite(number)
            ):
                raise ValueError("Invalid scientific quality metric")


def records(root, manifest):
    for job in manifest["runs"]:
        source = root / relative_path(job["directory"])
        if not (source / "requests.jsonl").exists():
            continue
        for line in (source / "requests.jsonl").read_text().splitlines():
            row = json.loads(line)
            if (
                isinstance(row.get("output"), dict)
                and "scientific_artifacts" in row["output"]
            ):
                if row["status"] != "passed":
                    raise ValueError(
                        "A failed scientific request cannot publish products"
                    )
                validate_observations(row)
                yield job, row


def export_artifacts(root, destination, *, check=False):
    manifest = json.loads((root / "manifest.json").read_text())
    inventory = []
    seen = set()
    for job, row in records(root, manifest):
        prefix = (
            "scientific-artifacts/"
            + relative_path(job["directory"])
            + "/"
            + relative_path(row["case_id"])
            + "/"
            + relative_path(row["phase"])
            + "/"
            + str(row["repetition"])
        )
        for item in row["output"]["scientific_artifacts"]:
            raw = validate_artifact(item)
            path = prefix + "/" + relative_path(item["filename"])
            if path in seen:
                raise ValueError("Duplicate scientific artifact destination")
            seen.add(path)
            target = destination / path
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError(
                    "Scientific artifact target follows an external symlink"
                )
            # Existing evidence is read and compared; never overwrite it.
            if target.exists() or check:
                if target.read_bytes() != raw:
                    raise ValueError(
                        "Archived scientific artifact differs from raw request"
                    )
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(raw)
            inventory.append(
                {
                    "path": path,
                    "sha256": item["sha256"],
                    "bytes": len(raw),
                    "media_type": item["media_type"],
                    "role": item["role"],
                    "request_id": row["request_id"],
                    "sample_index": item["sample_index"],
                    "fault_instance": bool(job["fault"]),
                }
            )
    if inventory:
        payload = (
            json.dumps(
                sorted(inventory, key=lambda x: x["path"]), indent=2, allow_nan=False
            )
            + "\n"
        ).encode()
        target = destination / "scientific-artifacts.json"
        if target.exists() or check:
            if target.read_bytes() != payload:
                raise ValueError("Scientific artifact inventory does not reproduce")
        else:
            with target.open("xb") as stream:
                stream.write(payload)
    return inventory


def summarize_scientific(root, manifest):
    grouped = defaultdict(list)
    for job, row in records(root, manifest):
        for item in row["output"]["scientific_artifacts"]:
            validate_artifact(item)
        if not job["fault"] and row["phase"] == "steady":
            grouped[row["case_id"]].append(row)
    if not grouped:
        return None
    cases = []
    for name, rows in sorted(grouped.items()):
        phases, metrics = defaultdict(list), defaultdict(list)
        valid = samples = 0
        scoped_quality = defaultdict(lambda: {"observations": 0, "valid": 0})
        scopes = set()
        for row in rows:
            for item in row["output"]["scientific_timings"]:
                phases[item["name"]].append(
                    (item["finished_ns"] - item["started_ns"]) / 1e6
                )
            for item in row["output"]["scientific_quality"]:
                scopes.add(item["scope"])
                valid += int(item["valid"])
                samples += 1
                scoped_quality[item["scope"]]["observations"] += 1
                scoped_quality[item["scope"]]["valid"] += int(item["valid"])
                for key, value in item["metrics"].items():
                    metrics[item["scope"] + "/" + key].append(value)
        cases.append(
            {
                "case_id": name,
                "steady_requests": len(rows),
                "quality_scopes": sorted(scopes),
                "quality_observations": samples,
                "quality_by_scope": dict(sorted(scoped_quality.items())),
                "quality_valid_observations": valid,
                "stage_milliseconds": {
                    k: {
                        "count": len(v),
                        "p50": float(np.quantile(v, 0.5)),
                        "p90": float(np.quantile(v, 0.9)),
                    }
                    for k, v in sorted(phases.items())
                },
                "quality_metrics": {
                    k: {
                        "count": len(v),
                        "mean": float(np.mean(v)),
                        "min": float(min(v)),
                        "max": float(max(v)),
                    }
                    for k, v in sorted(metrics.items())
                },
            }
        )
    return {
        "schema_version": 1,
        "interpretation": "Task-scoped diagnostics on repeated fixed requests; not independent designability samples",
        "cases": cases,
    }


def scientific_markdown(value):
    lines = [
        "",
        "Scientific workflow stages (steady requests; CPU export and quality included in complete request time).",
        "",
        "| Case | Stage | Count | p50 ms | p90 ms |",
        "| --- | --- | --- | --- | --- |",
    ]
    for case in value["cases"]:
        for name, data in case["stage_milliseconds"].items():
            lines.append(
                f"| {case['case_id']} | {name} | {data['count']} | {data['p50']:.3f} | {data['p90']:.3f} |"
            )
    lines.extend(
        [
            "",
            "Scientific quality observations (fixed-request repetitions, not a biological success-rate estimate).",
            "",
            "| Case | Scoped metric | Mean | Min | Max |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for case in value["cases"]:
        for name, data in case["quality_metrics"].items():
            lines.append(
                f"| {case['case_id']} | {name} | {data['mean']:.6f} | {data['min']:.6f} | {data['max']:.6f} |"
            )
        for scope, value in case["quality_by_scope"].items():
            lines.append(
                f"| {case['case_id']} | {scope}/valid observations | {value['valid']}/{value['observations']} | - | - |"
            )
    lines.extend(
        [
            "",
            "Scientific file bytes and provenance: [artifact manifest](scientific-artifacts.json).",
        ]
    )
    return lines
