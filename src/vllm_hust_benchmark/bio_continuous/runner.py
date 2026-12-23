"""One fenced attempt. The runner owns its process group and never accepts arbitrary argv."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time

from ..bio import BENCHMARK_ROOT
from ..bio_acquire import hashes, require, sample
from ..bio_catalog import fingerprint
from ..bio_measure_capture import request, schedule
from ..bio_measure_review import launch_record
from ..bio_registry import read_document as read
from ..bio_service.common import log, save
from ..bio_study import monitor
from .plan import NS, mutex, HISTORY

TTL = 20 * NS


def alive(group):
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def stop(child):
    if alive(child.pid):
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    if alive(child.pid):
        os.killpg(child.pid, signal.SIGKILL)
    child.wait(timeout=10)


def guard(binding):
    # Same physical device across all queues owned by this runner account.
    key = fingerprint([binding["host"], binding["device"]])
    path = Path.home() / ".local/state/bio-continuous" / key
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def confirm(binding):
    obs = sample()
    require(
        obs["state"] == "idle" and obs["device"] == binding["device"],
        "Device busy, missing or changed",
    )
    return obs


def clear(binding, token, operator, reason):
    path = guard(binding)
    with mutex(path / "lock"):
        active = read(path / "pending.json")
        require(
            active["binding"] == fingerprint(binding), "Wrong deployment for cleanup"
        )
        require(
            operator.strip() and reason.strip() and active["token"] == token,
            "Wrong cleanup or empty justification",
        )
        process = Path(active["attempt"]) / "process.json"
        require(
            process.exists() and not alive(read(process)["pid"]),
            "Check unresolved process group",
        )
        proof = dict(
            utc_ns=time.time_ns(),
            operator=operator,
            reason=reason,
            active=active,
            idle=confirm(binding),
        )
        save(Path(active["attempt"]).parent / (token + ".cleanup.json"), proof)
        (path / "active.json").unlink(missing_ok=True)
        (path / "pending.json").unlink()
        return proof


def capacity(folder, job, reserve):
    free = shutil.disk_usage(folder).free
    data = dict(available=free, estimate=job["estimate"], reserve=reserve)
    save(folder / "space.json", data)
    require(free >= job["estimate"] + reserve, "Not enough disk for retained evidence")


def prepare(plan, job, folder, token):
    work = Path(plan["workspace"])
    binding = plan["binding"]
    kit = BENCHMARK_ROOT / "scripts/bio_measure"
    env = dict(
        os.environ,
        X=str(work),
        M=str(BENCHMARK_ROOT),
        Q=str(kit),
        PYTHONPATH=str(BENCHMARK_ROOT / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        BASH_ENV="",
        ENV="",
    )
    if job["kind"] == "history":
        env.update(
            TMPDIR=str(folder), BENCHMARK_SCIENTIST_ROOT=str(work / "A/scientist")
        )
        return (
            [
                work / "tensor/bin/python",
                "-m",
                "vllm_hust_benchmark.bio",
                "analytics",
                "verify",
                "--package",
                work / "phase3.tar.zst",
                "--sha256",
                HISTORY,
                "--replay",
            ],
            env,
            None,
        )
    arm = job["arm"]
    if job["kind"] == "text":
        script = 'set -eu; source "$Q/arm_env.sh" "$1"; exec "$PY" -m vllm_hust_benchmark.bio_extension.offline "$2" "$3"'
        base = work / "text" / job["name"].split(":")[2]
        return (
            ["/usr/bin/bash", "-c", script, "offline", arm, base, folder],
            env,
            None,
        )
    if job["kind"] == "matrix":
        # One original matrix group per attempt. The shell fragment is fixed.
        script = 'set -eu; source "$Q/arm_env.sh" "$1"; exec "$PY" -m experiments.benchmark.regression_matrix device --group "$2" --output "$3"'
        return (
            [
                "/usr/bin/bash",
                "-c",
                script,
                "matrix",
                arm,
                job["items"][0],
                folder / "matrix",
            ],
            env,
            None,
        )
    group = "esm" if job["kind"] == "representative" else "cell"
    step = next(
        s
        for s in schedule("full")
        if s["group"] == group
        and s["cohort"] == ("natural" if group == "esm" else "control")
        and s["slot"] == arm
    )
    step = step | dict(
        index=0,
        revision_label=arm,
        revision=job["revision"],
        order=arm,
        position=0,
        token=token,
    )
    spec = dict(
        workspace=str(work),
        device=binding["device"],
        environment=binding["environment"],
        placement=dict(allowed=binding["affinity"]),
        plan=fingerprint(plan),
    )
    save(folder / "binding.json", dict(spec=spec, step=step))
    dst = folder / "start-000"
    dst.mkdir()
    save(dst / "request.json", request(spec, step))
    return ["/usr/bin/bash", kit / "launch.sh", arm, dst], env, dst


def evaluate(folder, job, binding):
    if job["kind"] == "text":
        from ..bio_extension.offline import replay
        from ..bio_catalog import digest

        proof = binding["text"][job["name"].split(":")[2]]
        require(
            digest(folder / "task.json") == proof["task"]
            and digest(folder / "oracle.json") == proof["oracle"],
            "Unbound text task",
        )
        result = replay(folder)
        require(result == read(folder / "assessment.json"), "Text receipt mismatch")
        return result
    if job["kind"] == "history":
        report = read(folder / "command.log")
        require(
            report["passed"]
            and report["numeric_replay"]
            and report["sha256"] == HISTORY,
            "Incomplete numerical replay",
        )
        return report
    if job["kind"] == "matrix":
        report = read(folder / "matrix/receipt.json")
        group = job["items"][0]
        require(
            report["tier"] == "device"
            and report["passed"]
            and report["checks"]
            == [dict(name=group + "-" + op, exit_code=0) for op in ("run", "verify")]
            and report["matrix_sha256"] == binding["matrix"][job["name"]]["matrix"],
            "Incomplete legacy matrix group",
        )
        return report
    item = read(folder / "binding.json")
    result = launch_record(folder, item["spec"], item["step"], set(), 1)
    require(
        result["step"]["revision"] == job["revision"]
        and [r["key"] for r in result["rows"]] == job["items"],
        "Wrong arm or scope",
    )
    driver = read(folder / "start-000/start.json")["driver_pid"]
    require(driver == read(folder / "process.json")["pid"], "Driver identity mismatch")
    return dict(
        worker=result["worker"],
        cold_ms=result["cold_ms"],
        binding_warnings=result["binding_warnings"],
        cleanup_warnings=result["cleanup_warnings"],
        items=[
            dict(
                key=r["key"],
                identity=fingerprint(r["inputs"]),
                p50_ms=r["p50_ms"],
                calls=r["calls"],
                steady=r["steady_calls"],
                technical_jobs_s=r["technical_jobs_s"],
            )
            for r in result["rows"]
        ],
    )


def supervise(child, folder, directory, lease, deadline):
    # A stale beat is a lost lease even if the OS lock is still held.
    beat = time.monotonic_ns()
    while True:
        now = time.monotonic_ns()
        require(now <= deadline, "Worker timeout")
        require(now - beat < TTL, "Heartbeat expired")
        if lease:
            require(
                (directory / "active.json").exists()
                and read(directory / "active.json") == lease,
                "Device lease lost",
            )
        require(
            not (folder.parent / (folder.name + ".cancel")).exists(),
            "Operator interruption",
        )
        log(
            folder / "heartbeat.jsonl",
            dict(
                monotonic_ns=now,
                utc_ns=time.time_ns(),
                pid=child.pid,
                lease=lease["token"] if lease else None,
            ),
        )
        beat = now
        try:
            rc = child.wait(timeout=2)
            if lease:
                require(
                    read(directory / "active.json") == lease,
                    "Device lease lost at exit",
                )
            require(time.monotonic_ns() <= deadline, "Worker timeout at exit")
            require(
                not (folder.parent / (folder.name + ".cancel")).exists(),
                "Operator interruption",
            )
            require(rc == 0, f"Worker exited {rc}")
            return
        except subprocess.TimeoutExpired:
            continue


def launch(plan, job, folder, token, record, directory=None):
    cmd, env, dst = prepare(plan, job, folder, token)
    binding = plan["binding"]
    device = job["device"]
    lease = None
    if device:
        require(
            not (directory / "active.json").exists()
            and not (directory / "pending.json").exists(),
            "Unresolved device cleanup",
        )
        before = confirm(binding)
        save(folder / "idle-before.json", before)
        lease = dict(
            binding=fingerprint(binding),
            token=token,
            attempt=str(folder),
            pid=os.getpid(),
            acquired=time.monotonic_ns(),
        )
        save(directory / "pending.json", lease)
        save(directory / "active.json", lease)
        record.update(cleanup="unknown", lease_ns=lease["acquired"])
    stop_event = threading.Event()
    child = None
    begin = time.monotonic_ns()
    wall = time.time_ns()
    ok = False
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = (
                pool.submit(monitor, stop_event, dst, binding["device"])
                if dst
                else None
            )
            try:
                with ((dst / "log") if dst else folder / "command.log").open(
                    "xb"
                ) as stream:
                    child = subprocess.Popen(
                        cmd,
                        cwd=BENCHMARK_ROOT,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        env=env,
                        start_new_session=True,
                    )
                    save(
                        folder / "process.json",
                        dict(
                            pid=child.pid,
                            parent=os.getpid(),
                            argv=list(map(str, cmd)),
                            utc_ns=wall,
                            begin=begin,
                        ),
                    )
                    supervise(
                        child,
                        folder,
                        directory,
                        lease,
                        begin + plan["spec"]["timeout_s"] * NS,
                    )
                    ok = True
            finally:
                stop_event.set()
                if child is not None:
                    if not ok or alive(child.pid):
                        stop(child)
                    record["returncode"] = child.returncode
                if task:
                    task.result()
    finally:
        if device:
            after = confirm(binding)
            save(folder / "idle-after.json", after)
            require(child is None or not alive(child.pid), "Unresolved process group")
            require(
                (directory / "active.json").exists()
                and read(directory / "active.json") == lease,
                "Lost device lease, verify cleanup",
            )
            (directory / "active.json").unlink()
            (directory / "pending.json").unlink()
            record.update(cleanup="confirmed", release_ns=time.monotonic_ns())
    if dst:
        for name in ("log", "telemetry.jsonl"):
            raw = dst / name
            (dst / (name + ".gz")).write_bytes(gzip.compress(raw.read_bytes(), mtime=0))
            raw.unlink()
        (dst / "partial.json").unlink(missing_ok=True)
        save(
            dst / "terminal.json",
            dict(
                id=read(dst / "request.json")["id"],
                status="passed",
                before=before,
                after=after,
                begin=begin,
                time_ns=wall,
                end=record["release_ns"],
                files=hashes(dst),
            ),
        )
    return evaluate(folder, job, binding)
