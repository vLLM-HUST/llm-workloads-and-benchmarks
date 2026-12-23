"""Durable per-group execution and resume for registered biological suites."""

import fcntl
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from jsonschema import SchemaError, ValidationError

from .bio_catalog import digest, fingerprint
from .bio_registry import read_document
from .bio_report import worker_exited
from .bio_rollup import extract, render

ERRORS = (
    ImportError,
    ValidationError,
    SchemaError,
    OSError,
    ValueError,
    RuntimeError,
    TypeError,
    KeyError,
    subprocess.CalledProcessError,
)


def save(path, data):
    raw = (
        data
        if isinstance(data, str)
        else json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(raw, encoding="utf-8")
    tmp.replace(path)


def preflight(frozen, weights, validate):
    checks = {}
    with TemporaryDirectory(prefix="bio-check-") as tmp:
        for job in frozen["jobs"]:
            name = job["group"]
            path = Path(tmp) / (name + ".json")
            save(path, job["suite"])
            try:
                info, _ = validate(job, path, frozen["settings"], weights=weights)
                checks[name] = {"status": "passed", **info}
            except ERRORS as exc:
                checks[name] = {"status": "blocked", "reason": str(exc)}
    return {
        "plan_sha256": fingerprint(frozen),
        "case_count": frozen["case_count"],
        "passed": bool(checks)
        and all(g["status"] == "passed" for g in checks.values()),
        "groups": checks,
    }


def invoke(plan, job, folder, archive, operation, lock):
    root = plan["scientist_root"]
    settings = plan["settings"]
    env = dict(os.environ)
    env["BENCHMARK_SCIENTIST_ROOT"] = root
    env["PYTHONPATH"] = os.pathsep.join(
        [root, str(Path(plan["benchmark_root"]) / "src"), env.get("PYTHONPATH", "")]
    )
    cmd = [
        plan["python"],
        "-m",
        "vllm_hust_benchmark.bio",
        operation,
        "--scientist-root",
        root,
        "--registry",
        job["registry"],
        "--suite",
        str(folder / "selected.json"),
        "--parent-suite",
        job["parent"],
        "--data",
        job["data"],
        "--assets",
        settings["assets"],
        "--upstream",
        settings["upstream"],
        "--output",
        str(archive),
    ]
    for case in job.get("prerequisites", ()):
        cmd.extend(["--prerequisite", case])
    if settings["pilot"]:
        cmd.append("--pilot")
    # Keep the run lock in the child if the controller is interrupted.
    with (
        (folder / (operation + ".log")).open("x") as log,
        subprocess.Popen(
            cmd,
            cwd=root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=(lock.fileno(),),
        ) as process,
    ):
        process.wait()
    if process.returncode:
        raise ValueError(
            f"{operation} exited {process.returncode}, see {folder.name}/{operation}.log"
        )


def released(archive):
    """Require positive evidence of worker cleanup after an execution failure."""
    try:
        result = read_document(archive / "result.json")
        steps = read_document(archive / "progress.json")["executions"]
        if not steps or any(item["result"]["timed_out"] for item in steps):
            return False
        if any(
            not c["passed"] and c["name"] == "phase1_regression"
            for c in result["checks"]
        ):
            return False
        natives = [step for step in steps if step["mode"] == "native"]
        for entry in natives:
            raw = read_document(archive / entry["directory"] / "native.json")
            if not raw["closed"] or not worker_exited(raw["worker_initial"]):
                return False
        return bool(natives)
    except ERRORS:
        return False


def checked(archive, job, info, pilot, expected_hash=None):
    result = digest(archive / "result.json")
    if expected_hash is not None and expected_hash != result:
        raise ValueError("Previously sealed result changed")
    manifest = read_document(archive / "manifest.json")
    if (
        manifest["pilot"] is not pilot
        or read_document(archive / "suite.json") != job["suite"]
        or manifest.get("parent_suite", {}).get("sha256") != job["parent_sha256"]
        or manifest["registry"] != info["registry"]
        or fingerprint(manifest["sources"]) != info["sources_sha256"]
        or fingerprint(manifest["resolved_cases"]) != info["resolved_sha256"]
        or fingerprint(read_document(archive / "assets.json")) != info["assets_sha256"]
    ):
        raise ValueError("Archive, sources, protocol or assets differ from plan")
    environment = read_document(archive / "environment.json")
    environment.pop("device_probe")
    environment.pop("effective_worker_settings")
    if fingerprint(environment) != info["runtime_sha256"]:
        raise ValueError("Recorded runtime differs from the selected environment")
    values = extract(archive)
    if result != values["result_sha256"]:
        raise ValueError("Result changed during verification")
    return values


def publish(out, receipt):
    from .bio_quality_inputs import attempts, views

    entries = receipt.get("output_quality", {}).get("current", [])
    receipt["output_quality"] = views(
        [e for e in entries if receipt["groups"][e["group"]]["status"] == "passed"],
        attempts=attempts(receipt),
    )
    receipt["passed"] = bool(receipt["groups"]) and all(
        g["status"] == "passed" for g in receipt["groups"].values()
    )
    save(out / "summary.json", receipt)
    save(out / "report.md", render(receipt))


def execute(frozen, out, command, external, inspect_job, check_plan=None):
    if external:
        external = external.resolve(strict=True)
        if len(frozen["jobs"]) != 1 or out.is_relative_to(external):
            raise ValueError(
                "Review one group into a fresh directory outside the archive"
            )
    resume = command == "resume"
    if not resume:
        out.mkdir(parents=True, exist_ok=False)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        names = [job["group"] for job in frozen["jobs"]]
        if resume:
            receipt = read_document(out / "summary.json")
            if (
                receipt["plan_sha256"] != fingerprint(frozen)
                or list(receipt["groups"]) != names
                or receipt["mode"] != "run"
            ):
                raise ValueError("Cannot resume a different plan or a review")
        else:
            save(out / "plan.json", frozen)
            receipt = {
                "plan_sha256": fingerprint(frozen),
                "mode": command,
                "groups": {
                    name: {"status": "pending", "attempts": []} for name in names
                },
            }
            publish(out, receipt)
        run_groups(frozen, out, external, receipt, inspect_job, lock, check_plan)
        publish(out, receipt)
        return receipt


def run_groups(plan, out, external, receipt, inspect_job, lock, check_plan):
    settings = plan["settings"]
    stop = False
    for job in plan["jobs"]:
        name = job["group"]
        group = receipt["groups"][name]
        if "output_quality" in receipt:
            entries = receipt["output_quality"]["current"]
            entries[:] = [e for e in entries if e["group"] != name]
        previous = group.pop("measurements", None)
        if previous:
            group["sealed"] = {k: previous[k] for k in ("archive", "result_sha256")}
        if stop:
            group.update(status="blocked", reason="Previous group cleanup unconfirmed")
            continue
        old = group.get("sealed")
        attempts = group["attempts"]
        interrupted = bool(
            attempts and attempts[-1]["status"] in ("running", "verifying")
        )
        if attempts and attempts[-1]["status"] == "checking":
            attempts[-1]["status"] = "interrupted"
        if interrupted:
            last_raw = Path(attempts[-1]["archive"])
            if not released(last_raw):
                group.update(
                    status="blocked",
                    reason="Interrupted run has no proof of worker cleanup",
                )
                stop = True
                continue
            attempts[-1]["status"] = "interrupted"
            if old is None and read_document(last_raw / "result.json").get("passed"):
                old = group["sealed"] = {
                    "archive": str(last_raw),
                    "result_sha256": digest(last_raw / "result.json"),
                }
        if (
            attempts
            and attempts[-1].get("cleanup_confirmed") is False
            and not released(Path(attempts[-1]["archive"]))
        ):
            group.update(status="blocked", reason="Worker cleanup unconfirmed")
            stop = True
            continue
        folder = out / name / f"attempt-{len(attempts) + 1:03d}"
        while folder.exists():
            # An interruption between mkdir and checkpoint may leave an unindexed folder.
            folder = folder.with_name(folder.name + "-retry")
        folder.mkdir(parents=True, exist_ok=False)
        save(folder / "selected.json", job["suite"])
        archive = external or (Path(old["archive"]) if old else folder / "raw")
        attempt = {"status": "checking", "path": str(folder), "archive": str(archive)}
        attempts.append(attempt)
        group.pop("reason", None)
        group["status"] = "checking"
        publish(out, receipt)
        try:
            if check_plan:
                check_plan(plan)
            info = inspect_job(job, folder / "selected.json", settings)
            attempt["identity"] = info
            if fingerprint(info) != fingerprint(group.setdefault("binding", info)):
                raise ValueError(
                    "Execution dependencies changed since the first attempt"
                )
            if not old and not external:
                attempt["status"] = group["status"] = "running"
                publish(out, receipt)
                if settings.get("telemetry"):
                    from .bio_study import record_device

                    with record_device(folder):
                        invoke(plan, job, folder, archive, "run", lock)
                else:
                    invoke(plan, job, folder, archive, "run", lock)
            if old and not archive.resolve().is_relative_to((out / name).resolve()):
                raise ValueError("Resume archive outside the selected group")
            attempt["status"] = group["status"] = "verifying"
            publish(out, receipt)
            invoke(plan, job, folder, archive, "verify", lock)
            if check_plan:
                check_plan(plan)
            group["measurements"] = checked(
                archive,
                job,
                info,
                settings["pilot"],
                old["result_sha256"] if old else None,
            )
            if group["measurements"]["cases"]:
                from .bio_quality_inputs import archive as quality_archive

                receipt["output_quality"]["current"].append(
                    quality_archive(
                        archive,
                        name="/".join(archive.parts[-3:]),
                        group=name,
                        expected=group["measurements"]["result_sha256"],
                        prerequisites=job["prerequisites"],
                    )
                )
            attempt["status"] = group["status"] = "passed"
            attempt["reused"] = bool(old)
        except ERRORS as exc:
            status = attempt["status"]
            if status == "running":
                stop = not released(archive)
                attempt["cleanup_confirmed"] = not stop
            attempt["status"] = group["status"] = (
                "blocked" if status == "checking" else "failed"
            )
            attempt["reason"] = group["reason"] = f"{type(exc).__name__}: {exc}"
        publish(out, receipt)
