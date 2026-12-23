"""Frozen, serial, single-device measurement. Completed launches are immutable."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time

from .bio_acquire import require, save, hashes, sample
from .bio_affinity import policy
from .bio_catalog import digest, fingerprint
from .bio_measure_env import identity, doctor
from .bio_registry import read_document as read
from .bio_study import monitor
from .bio_trial_live import launch

SCHEMA = "bio.measure.plan.v1"
REVISIONS = dict(
    A="fdefe91ff45806a55eefb71a109b80726cc1e556",
    B="eefc9d81c7d05b23143599c67f1553a97bf1c9b0",
)


def schedule(scope):
    """Counterbalance time order. Slot B in A/A also runs the A revision."""
    require(scope in ("full", "replica"), "Unknown capture scope")
    steps = []

    def pair(family, kind, i, order):
        for pos, slot in enumerate(order):
            rev = slot if kind in ("control", "trace") else "A"
            steps.append(
                dict(
                    group=family,
                    cohort=kind,
                    pair=i,
                    order=order,
                    position=pos,
                    slot=slot,
                    revision_label=rev,
                    revision=REVISIONS[rev],
                    trace=kind == "trace",
                    window="full" if kind in ("trace", "control") else "prepared",
                    local=kind == "locality",
                    steady=5 if family == "cell" else 10,
                    reverse=False,
                )
            )

    if scope == "full":
        for i, order in enumerate(["AB", "BA", "BA", "AB"]):
            for family in ["esm", "cell"] if i % 2 == 0 else ["cell", "esm"]:
                pair(family, "natural", i, order)
                if i in (1, 3):
                    pair(family, "locality", i // 2, order)
        for idx in range(3):
            steps.append(
                dict(
                    group="scale",
                    cohort="confirm" if idx == 2 else "scan",
                    pair=idx,
                    order="A",
                    position=0,
                    slot="A",
                    revision_label="A",
                    revision=REVISIONS["A"],
                    trace=False,
                    window="prepared",
                    local=False,
                    steady=5,
                    reverse=idx == 1,
                )
            )
    for idx, order in enumerate(("AB", "BA")):
        for kind in ("control", "trace") if idx == 0 else ("trace", "control"):
            if scope == "full" or kind == "control":
                pair("cell", kind, idx, order)
    return [dict(step, index=i) for i, step in enumerate(steps)]


def git_head(path):
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def package_pins():
    return {
        name: digest(Path(__file__).with_name(name))
        for name in (
            "bio_measure_capture.py",
            "bio_measure_inputs.py",
            "bio_measure_worker.py",
            "bio_measure_trace.py",
            "bio_measure_env.py",
            "bio_design.py",
            "bio_affinity.py",
            "bio_acquire.py",
            "bio_trial_live.py",
            "bio_trial_worker.py",
            "bio_study.py",
            "bio_catalog.py",
            "bio_registry.py",
        )
    }


def sources(root):
    pins = {}
    for side, rev in REVISIONS.items():
        base = root / side
        src = base / "scientist"
        require(git_head(src) == rev, "Wrong Scientist checkout")
        require(
            not subprocess.check_output(
                ["git", "-C", str(src), "status", "--porcelain", "--untracked-files=no"]
            ),
            "Dirty Scientist checkout",
        )
        selected = []
        for name in [
            "core/vllm",
            "plugin/vllm_ascend",
            "scientist/runtime",
            "scientist/experiments/benchmark",
        ]:
            selected.extend(
                p
                for p in (base / name).rglob("*")
                if p.is_file()
                and p.suffix in (".py", ".so")
                and "__pycache__" not in p.parts
            )
        for name in ["esm2-150m-tasks", "scgpt-vllm"]:
            path = src / ".local/models" / name
            for file in ("config.json", "model.safetensors"):
                require((path / file).is_file(), f"Missing asset {name}/{file}")
            selected.extend(
                p for p in path.rglob("*") if p.is_file() and ".cache" not in p.parts
            )
        selected.append(src / ".local/acceptance/data/P0A8V2.fasta")
        pins[side] = {str(p.relative_to(base)): digest(p) for p in sorted(selected)}
    left, right = pins["A"], pins["B"]
    delta = sorted(k for k in left.keys() | right.keys() if left.get(k) != right.get(k))
    require(
        delta
        == [
            "scientist/runtime/scgpt_client.py",
            "scientist/runtime/single_cell_worker.py",
        ],
        f"Unexpected deployment delta {delta[:5]}",
    )
    return pins


def freeze(root, dest, scope, launcher):
    require(not dest.exists(), "Fresh plan directory required")
    env = doctor("device", root)
    require(env["passed"], "Resolve the device preflight issues first")
    config = sources(root)
    obs = sample()
    require(obs["state"] == "idle", "Device not idle")
    placement = policy("auto", obs["device"])
    artifacts = {
        p.name: digest(p) for p in [launcher, launcher.with_name("arm_env.sh")]
    }
    plan = dict(
        schema=SCHEMA,
        scope=scope,
        workspace=str(root),
        launcher=str(launcher),
        launch_files=artifacts,
        implementation=package_pins(),
        interpreter=digest(Path(sys.executable).resolve()),
        host=env["host"],
        environment=env,
        system=platform.release(),
        device=obs["device"],
        placement=placement,
        sources=fingerprint(config),
        steps=schedule(scope),
        timeout=480,
        statistics=dict(
            seed=7314,
            resamples=10000,
            simulations=4000,
            confidence=0.95,
            power=0.8,
            margin=0.05,
            order_limit=0.05,
            sd_factor=1.5,
            sd_floor=0.02,
            minimum_coverage=0.93,
            maximum_false_positive=0.07,
        ),
        created_utc_ns=time.time_ns(),
    )
    dest.mkdir(parents=True)
    save(dest / "sources.json", config)
    save(dest / "plan.json", plan)
    print(fingerprint(plan), flush=True)


def verify_setup(path, pin):
    spec = read(path / "plan.json")
    require(
        fingerprint(spec) == pin
        and spec["schema"] == SCHEMA
        and spec["steps"] == schedule(spec["scope"]),
        "Plan or order changed",
    )
    require(spec["host"] == identity(), "Wrong host")
    root = Path(spec["workspace"])
    check = doctor("device", root, spec["environment"])
    require(
        check == spec["environment"] and check["passed"], "Environment or input drift"
    )
    require(
        spec["implementation"] == package_pins()
        and spec["interpreter"] == digest(Path(sys.executable).resolve()),
        "Measurement implementation drift",
    )
    require(
        fingerprint(read(path / "sources.json"))
        == spec["sources"]
        == fingerprint(sources(root)),
        "Deployed source changed",
    )
    for key, sha in spec["launch_files"].items():
        require(
            digest(Path(spec["launcher"]).with_name(key)) == sha, "Launcher changed"
        )
    return spec


def request(spec, step):
    return step | dict(
        reference=str(Path(spec["workspace"]) / "ref"),
        id=fingerprint([fingerprint(spec), step]),
    )


def compress(path):
    data = path.read_bytes()
    path.with_suffix(path.suffix + ".gz").write_bytes(gzip.compress(data, mtime=0))
    path.unlink()


def execute(spec, step, dest):
    cmd = ["/usr/bin/bash", spec["launcher"], step["revision_label"], str(dest)]
    cpus = (
        spec["placement"]["selected"] if step["local"] else spec["placement"]["allowed"]
    )
    cmd = ["taskset", "-c", ",".join(map(str, cpus)), *cmd]
    before = sample()
    require(
        before["state"] == "idle" and before["device"] == spec["device"],
        "Device unavailable",
    )
    dest.mkdir()
    req = request(spec, step)
    save(dest / "request.json", req)
    stop = threading.Event()
    wall = time.time_ns()
    start = time.monotonic_ns()
    terminal = dict(
        id=req["id"], status="failed", before=before, time_ns=wall, begin=start
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            task = pool.submit(monitor, stop, dest, before["device"])
            try:
                launch(cmd, dest, spec["timeout"])
            finally:
                stop.set()
                task.result()
        result = read(dest / "start.json")
        require(
            result["request"] == fingerprint(req)
            and result["status"] == "passed"
            and result["id"] == req["id"]
            and result["revision"] == step["revision"],
            "Unbound result",
        )
        require(
            not result["video_loaded"],
            "Optional video library imported on the measured route",
        )
        require(result["driver_affinity"] == cpus, "Caller affinity drift")
        terminal["status"] = "passed"
    except BaseException as exc:
        terminal["error"] = str(exc)
        raise
    finally:
        terminal["end"] = time.monotonic_ns()
        terminal["after"] = sample()
        clean = (
            terminal["after"]["state"] == "idle"
            and terminal["after"]["device"] == spec["device"]
        )
        if not clean:
            terminal["status"] = "failed"
        for name in ("log", "telemetry.jsonl"):
            if (dest / name).exists():
                compress(dest / name)
        if (dest / "start.json").is_file():
            (dest / "partial.json").unlink(missing_ok=True)
        terminal["files"] = hashes(dest)
        save(dest / "terminal.json", terminal)
        require(clean, "Device did not return to idle")


def completed(folder, identifier):
    receipt = read(folder / "terminal.json")
    files = hashes(folder)
    files.pop("terminal.json")
    require(
        receipt["id"] == identifier
        and receipt["status"] == "passed"
        and files == receipt["files"],
        "Incomplete, failed or changed start. Preserve it and requalify independently.",
    )


def collect(path, pin):
    spec = verify_setup(path, pin)
    with (path / "lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        for step in spec["steps"]:
            dest = path / f"start-{step['index']:03d}"
            if not dest.exists():
                print(
                    time.strftime("%FT%TZ", time.gmtime()),
                    dest.name,
                    step["cohort"],
                    step["group"],
                    step["slot"],
                    flush=True,
                )
                execute(spec, step, dest)
            completed(dest, request(spec, step)["id"])
        verify_setup(path, pin)
        results = {
            p.parent.name: digest(p) for p in sorted(path.glob("start-*/terminal.json"))
        }
        require(len(results) == len(spec["steps"]), "Unexpected start count")
        evidence = dict(plan=pin, results=results, status="passed")
        if (path / "receipt.json").exists():
            require(read(path / "receipt.json") == evidence, "Receipt drift")
        else:
            save(path / "receipt.json", evidence)
        print(fingerprint(evidence), flush=True)
