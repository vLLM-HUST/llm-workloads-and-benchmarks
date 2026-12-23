"""Declarative regression tasks. Plans select built-in actions, never shell commands."""

from pathlib import Path
import time
import math
import re
from ..bio_acquire import require, sample
from ..bio_catalog import digest, SUITES
from .common import load, inventory, verify_seal

ACTIONS = {"cpu", "service", "archive", "measure", "core"}
TIERS = ("pr", "device", "periodic", "candidate")
DEVICE = {"measure", "core"}


def validate(plan):
    require(
        plan["schema"] == "bio.regression.v1" and plan["tier"] in TIERS,
        "Unknown regression plan",
    )
    names = set()
    kinds = set()
    for job in plan["jobs"]:
        key = job["name"]
        kind = job["kind"]
        require(
            re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", key) and key not in names,
            "Invalid or repeated job name",
        )
        require(
            kind in ACTIONS
            and job["reason"].strip()
            and type(job.get("required", True)) is bool,
            "Invalid regression job",
        )
        allowed = {
            "service": {"mode", "input", "sha256", "baseline", "max_age_h"},
            "measure": {
                "mode",
                "model",
                "fixture",
                "fixture_sha256",
                "cpus",
                "settings",
                "limit",
            },
            "archive": {"input", "sha256"},
            "core": {"groups", "suite"},
            "cpu": set(),
        }[kind]
        if kind in {"measure", "service"}:
            allowed.add("oracle")
            if job.get("mode") in {"capacity", "stability"}:
                allowed.update({"slo_ms", "min_rate"})
            if job.get("mode") == "stability":
                allowed.add("seconds")
        require(
            set(job) <= allowed | {"name", "reason", "kind", "required"},
            "Unknown or misplaced job option",
        )
        require(
            ("min_rate" in job) == ("slo_ms" in job)
            and ("seconds" not in job or "min_rate" in job),
            "Incomplete regression threshold",
        )
        names.add(key)
        kinds.add(kind)
        if kind in {"archive", "service"}:
            require(
                re.fullmatch("[a-f0-9]{64}", job["sha256"]), "Pin each replay by digest"
            )
            require(isinstance(job["input"], str) and job["input"], "Missing input")
        if kind in {"service", "measure"}:
            require(
                job["mode"] in {"probe", "capacity", "stability"},
                "Unsupported service mode",
            )
        if kind == "measure":
            require(
                bool(job.get("fixture") and job.get("model")),
                "Expected fixture and model",
            )
            require(
                re.fullmatch("[a-f0-9]{64}", job["fixture_sha256"]), "Pin fixture bytes"
            )
        if kind == "core":
            require(
                isinstance(job["groups"], list)
                and job["groups"]
                and job.get("suite", "analytics") in SUITES
                and SUITES[job.get("suite", "analytics")] is not None
                and len(set(job["groups"])) == len(job["groups"])
                and all(
                    v in SUITES[job.get("suite", "analytics")] for v in job["groups"]
                ),
                "Specify rotating core groups",
            )
        if "baseline" in job:
            ref = job["baseline"]
            require(
                kind == "service"
                and job["mode"] == "capacity"
                and ref["input"]
                and re.fullmatch("[0-9a-f]{64}", ref["sha256"]),
                "Pin a capacity baseline",
            )
        if "max_age_h" in job:
            require(
                kind == "service" and 0 < job["max_age_h"] < math.inf,
                "Invalid maximum service evidence age",
            )
        if job.get("min_rate") is not None:
            require(
                kind in {"service", "measure"}
                and job.get("mode") in ("capacity", "stability")
                and 0 < job["min_rate"] < math.inf
                and 0 < job.get("slo_ms", 0) < math.inf
                and (
                    job["mode"] != "stability" or 0 < job.get("seconds", 0) < math.inf
                ),
                "Invalid capacity floor",
            )
    if plan["tier"] == "candidate":
        require(
            any(
                j["kind"] in {"service", "measure", "core"} and j.get("required", True)
                for j in plan["jobs"]
            ),
            "No candidate workload",
        )
    require(any(j.get("required", True) for j in plan["jobs"]), "No required jobs")
    if plan["tier"] == "pr":
        require(
            kinds == {"cpu"}, "PR checks may not access a device or an evidence store"
        )
    if plan["tier"] == "device":
        require(
            any(j["kind"] in DEVICE and j.get("required", True) for j in plan["jobs"]),
            "Device tier requires a fresh measurement",
        )
    return plan


def resolve(base, value):
    return (base / Path(value)).resolve()


def fresh(job, root):
    if "max_age_h" not in job:
        return True
    first = root / "start-00" if job["mode"] == "stability" else root
    age = time.time_ns() - load(first / "plan.json")["wall_ns"]
    return 0 <= age <= job["max_age_h"] * 3600 * 10**9


def inputs(job, base):
    kind = job["kind"]
    if kind == "service":
        root = resolve(base, job["input"])
        pinned = dict(seal=verify_seal(root, job["sha256"]), fresh=fresh(job, root))
        if "baseline" in job:
            old = job["baseline"]
            pinned["baseline"] = verify_seal(resolve(base, old["input"]), old["sha256"])
        return pinned
    if kind == "archive":
        checksum = digest(resolve(base, job["input"]))
        require(checksum == job["sha256"], "Archive digest mismatch")
        return dict(archive=checksum)
    if kind in DEVICE:
        device = sample()["device"]
        if kind == "measure":
            fixture = resolve(base, job["fixture"])
            require(digest(fixture) == job["fixture_sha256"], "Changed fixture")
            model = inventory(resolve(base, job["model"]))
            require(model == load(fixture)["assets"], "Changed assets")
            return dict(model=model, device=device, fixture=digest(fixture))
        return dict(device=device)
    return {}


def assess(job, report):
    """Return a workload verdict separately from the validity of the measurement."""
    require(report["mode"] == job["mode"] and report["passed"], "Wrong workload")
    mode = job["mode"]
    result = dict(
        source=report["source"],
        oracle=report["oracle"],
        device=report["device"],
        mode=mode,
        totals=report["totals"],
    )
    if job.get("oracle") and job["oracle"] != report["oracle"]:
        return "insufficient", result
    if report["totals"]["failed"]:
        return "failed", result
    rate = job.get("min_rate")
    if mode == "capacity":
        result.update(
            highest_contiguous_rps=report["highest_contiguous_rps"],
            slo_ms=report["slo_ms"],
        )
        result["windows"] = [
            dict(
                rate=w["rate"],
                seconds=w["seconds"],
                p95_ms=w["latency_ms"]["95"],
                goodput=w["goodput_s"],
                qualifies=w["qualifies"],
            )
            for w in report["curve"]
            if "rate" in w
        ]
        if rate is not None:
            matched = [w for w in report["curve"] if w.get("rate") == rate]
            if not matched or report["slo_ms"] > job["slo_ms"]:
                return "insufficient", result
            if rate not in report["qualified_grid_rps"]:
                return "regression", result
    if mode == "stability":
        row = report["soak"]
        result.update(
            rate=row["rate"],
            seconds=row["seconds"],
            p95_ms=row["latency_ms"]["95"],
            goodput=row["goodput_s"],
            late_over_early=report["late_over_early"],
        )
        if rate is not None and (row["rate"] < rate or row["seconds"] < job["seconds"]):
            return "insufficient", result
        if not row["qualifies"] or row["latency_ms"]["95"] > job.get(
            "slo_ms", float("inf")
        ):
            return "regression", result
    return "passed", result


def trend(before, after):
    """Describe matched windows only. Two runs are not a paired optimization trial."""
    keys = (
        "schema",
        "mode",
        "oracle",
        "limit",
        "schedule",
        "cpus",
        "device",
        "packages",
        "python",
    )
    a, b = [load(p / "plan.json") for p in (before, after)]
    mismatch = [k for k in keys if a[k] != b[k]]
    if a["wall_ns"] >= b["wall_ns"]:
        mismatch.append("chronology")
    if a["source"]["scientist"] != b["source"]["scientist"]:
        mismatch.append("scientist")
    if mismatch:
        return dict(comparable=False, mismatch=mismatch)
    left, right = [load(p / "report.json") for p in (before, after)]
    require(left["mode"] == right["mode"] == "capacity", "Expected capacity evidence")
    windows = []
    for x, y in zip(left["curve"], right["curve"], strict=True):
        if "rate" in x:
            old, new = x["latency_ms"]["95"], y["latency_ms"]["95"]
            windows.append(
                dict(
                    index=x["index"],
                    kind=x["kind"],
                    rate=x["rate"],
                    seconds=x["seconds"],
                    p95_ms=[old, new],
                    p95_pct=100 * (new / old - 1) if old and new is not None else None,
                    goodput=[x["goodput_s"], y["goodput_s"]],
                    qualified=[x["qualifies"], y["qualifies"]],
                )
            )
    return dict(
        comparable=True,
        scope="descriptive_only",
        sources=[a["source"], b["source"]],
        highest_contiguous_rps=[
            left["highest_contiguous_rps"],
            right["highest_contiguous_rps"],
        ],
        windows=windows,
    )
