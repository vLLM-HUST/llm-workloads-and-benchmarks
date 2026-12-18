"""Append-only attempts for CI checks, device jobs, rotations and release gates."""

import fcntl
import importlib.metadata as md
import os
import platform
from pathlib import Path
import subprocess
import sys
import time
from ..bio import BENCHMARK_ROOT, configure_scientist
from ..bio_acquire import require, sample, save as publish
from ..bio_catalog import digest
from .common import identity, load, save, seal, revision, sources
from .policy import validate, inputs, DEVICE
from .jobs import run_job


def previously_accepted(path, rec):
    """Only reuse bytes referenced by an immutable old attempt receipt."""
    root = path.parent.parent
    checksum = digest(path / "result.json")
    for name in sorted(root.glob("receipt-*.json")):
        receipt = load(name)
        if receipt["plan"] != rec["plan"]:
            continue
        if any(
            job["name"] == rec["job"]
            and job.get("attempt") == path.name
            and job.get("result_sha256") == checksum
            and job["status"] == "passed"
            for job in receipt["jobs"]
        ):
            return True
    return False


def environment(tier):
    packages = ["numpy", "jsonschema", "safetensors", "pytest"]
    if tier != "pr":
        configure_scientist(Path(os.environ["BENCHMARK_SCIENTIST_ROOT"]))
        source = sources()
        packages.extend(
            ["vllm", "vllm-ascend", "torch", "torch-npu", "fastapi", "uvicorn"]
        )
    else:
        source = dict(benchmark=revision(BENCHMARK_ROOT))
    return dict(
        source=source,
        packages={k: md.version(k) for k in packages},
        python=sys.executable,
        version=platform.python_version(),
    )


def inspect_attempt(folder):
    require(not folder.is_symlink(), "Unexpected attempt link")
    record = load(folder / "result.json")
    require(
        record["evidence"] == seal(folder / "artifacts"), "Damaged regression evidence"
    )
    return record


def core_matches(path):
    from ..bio_platform import check_plan, inspect_job

    root = path / "artifacts/core"
    plan = load(root / "plan.json")
    check_plan(plan)
    summary = load(root / "summary.json")
    for job in plan["jobs"]:
        record = summary["groups"][job["group"]]
        selected = Path(record["attempts"][-1]["path"]) / "selected.json"
        if inspect_job(job, selected, plan["settings"]) != record["binding"]:
            return False
    return True


def reusable(paths, pinned, expected):
    for path in reversed(paths):
        if not (path / "result.json").is_file():
            continue
        try:
            rec = inspect_attempt(path)
            if (
                rec["plan"] == pinned
                and rec["input"] == expected
                and rec["status"] == "passed"
                and previously_accepted(path, rec)
                and (rec["kind"] != "core" or core_matches(path))
            ):
                return path
        except (
            ValueError,
            KeyError,
            OSError,
            TypeError,
            RuntimeError,
            ImportError,
            subprocess.SubprocessError,
        ):
            continue
    return None


def attempt(job, root, base, plan, rotation, allow_device, target):
    d = root / job["name"]
    d.mkdir(exist_ok=True)
    require(not d.is_symlink(), "Unexpected job link")
    paths = sorted(d.glob("attempt-*"))
    source = None
    when = time.time_ns()
    kind = job["kind"]
    work = None
    path = (
        d
        / f"attempt-{max((int(p.name.split('-')[1]) for p in paths), default=0) + 1:04d}"
    )
    status = "failed"
    details = {}
    try:
        if not allow_device and kind in DEVICE:
            status = "blocked"
            raise ValueError("Earlier device job did not release its resources")
        source = inputs(job, base)
        if kind in DEVICE and sample()["state"] != "idle":
            status = "blocked"
            raise ValueError("Device already occupied")
        if not source.get("fresh", True):
            status = "insufficient"
            raise ValueError("Service evidence expired or dated in the future")
        old = reusable(paths, plan, source)
        if old:
            return old, True
        work = path / "artifacts"
        work.mkdir(parents=True)
        result, details = run_job(work, job, base, rotation)
        require(inputs(job, base) == source, "Dependencies changed during execution")
        if (
            target
            and kind in {"measure", "service"}
            and result == "passed"
            and details["source"]["scientist"] != target
        ):
            result = "insufficient"
            details["reason"] = "Service evidence is for another Scientist revision"
        status = result
    except FileNotFoundError as error:
        status = "missing"
        details = dict(reason=str(error))
    except subprocess.TimeoutExpired as error:
        status = "timeout"
        details = dict(reason=str(error))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RuntimeError,
        ImportError,
        subprocess.SubprocessError,
    ) as error:
        details = dict(reason=str(error))
    if work is None:
        work = path / "artifacts"
        work.mkdir(parents=True)
    rec = dict(
        job=job["name"],
        kind=kind,
        status=status,
        details=details,
        input=source,
        plan=plan,
        started=when,
        finished=time.time_ns(),
        evidence=seal(work),
    )
    save(path / "result.json", rec)
    return path, False


def summarize(root, frozen, number, results):
    states = []
    for job in frozen["spec"]["jobs"]:
        name = job["name"]
        if name not in results:
            states.append(
                dict(name=name, status="not_run", required=job.get("required", True))
            )
            continue
        path, reused = results[name]
        r = inspect_attempt(path)
        require(
            r["job"] == name and r["plan"] == identity(frozen),
            "Inconsistent attempt identity",
        )
        states.append(
            dict(
                name=name,
                status=r["status"],
                required=job.get("required", True),
                reason=job["reason"],
                reused=reused,
                attempt=path.name,
                result_sha256=digest(path / "result.json"),
                details=r["details"],
            )
        )
    return dict(
        schema="bio.regression.receipt.v1",
        tier=frozen["spec"]["tier"],
        sequence=number,
        plan=identity(frozen),
        jobs=states,
        passed=all(s["status"] == "passed" for s in states if s["required"]),
    )


def run(spec, root, base, rotation, resume):
    root = root.resolve()
    validate(spec)
    require(rotation >= 0, "Negative rotation")
    frozen = dict(
        spec=spec,
        rotation=rotation,
        input_root=str(base.resolve()),
        environment=environment(spec["tier"]),
    )
    root.mkdir(parents=True, exist_ok=resume)
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        planfile = root / "plan.json"
        if resume:
            require(load(planfile) == frozen, "Plan, environment or input root changed")
        else:
            save(planfile, frozen)
        number = (
            max(
                (int(p.stem.split("-")[1]) for p in root.glob("receipt-*.json")),
                default=0,
            )
            + 1
        )
        target = (
            frozen["environment"]["source"]["scientist"]
            if spec["tier"] == "candidate"
            else None
        )
        results = {}
        allow = True
        publish(root / "latest.json", summarize(root, frozen, number, results))
        for job in spec["jobs"]:
            path, reused = attempt(
                job, root, base, identity(frozen), rotation, allow, target
            )
            results[job["name"]] = (path, reused)
            if job["kind"] in DEVICE:
                try:
                    allow = allow and sample()["state"] == "idle"
                except (OSError, ValueError, subprocess.SubprocessError):
                    allow = False
            current = summarize(root, frozen, number, results)
            publish(root / "latest.json", current | {"passed": False, "pending": True})
        require(
            environment(spec["tier"]) == frozen["environment"],
            "Source changed during regression",
        )
        receipt = summarize(root, frozen, number, results)
        if not allow:
            receipt.update(passed=False, blocked="Device release unconfirmed")
        save(root / f"receipt-{number:04d}.json", receipt)
        publish(root / "latest.json", receipt)
        return receipt
