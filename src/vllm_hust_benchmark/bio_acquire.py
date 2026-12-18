"""Single-device matched starts for the registered offline core, independent of the reporting process."""

import fcntl
import json
import os
import re
import signal
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from .bio_catalog import CORE, digest, fingerprint
from .bio_registry import read_document

PROBE = Path(__file__).with_name("bio_arm.py")
SCHEMA = "bio.paired.v1"


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def require(test, reason):
    if not test:
        raise ValueError(reason)


def hashes(root):
    return {
        str(p.relative_to(root)): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def environment(arm):
    root = Path(arm["root"])
    env = Path(arm["venv"])
    s = root / "scientist"
    cann = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann"))
    paths = [
        s,
        root / "benchmark/src",
        s / "frameworks/bio-compose",
        s / "tests/parity",
        cann / "python/site-packages",
        cann / "opp/built-in/op_impl/ai_core/tbe",
    ]
    e = dict(os.environ)
    for key in ("PYTHONHOME", "PYTHONUSERBASE", "VLLM_USE_V1"):
        e.pop(key, None)
    e.update(
        ARM=str(root),
        VIRTUAL_ENV=str(env),
        PATH=str(env / "bin") + os.pathsep + os.environ["PATH"],
        BENCHMARK_SCIENTIST_ROOT=str(s),
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="0",
        VLLM_PLUGINS="ascend",
        TORCH_DEVICE_BACKEND_AUTOLOAD="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="8",
        MKL_NUM_THREADS="8",
        XDG_CACHE_HOME=str(root / "cache"),
        HF_HOME=str(root / "cache/huggingface"),
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
    )
    return e


def invoke(arm, argv, log, lock, timeout=1800):
    cmd = [str(Path(arm["venv"]) / "bin/python"), *map(str, argv)]
    start = time.monotonic_ns()
    with (
        log.open("x") as stream,
        subprocess.Popen(
            cmd,
            cwd=Path(arm["root"]) / "scientist",
            env=environment(arm),
            stdout=stream,
            stderr=subprocess.STDOUT,
            pass_fds=(lock.fileno(),),
            start_new_session=True,
        ) as proc,
    ):
        try:
            code = proc.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            raise
    save(
        log.with_suffix(".json"),
        {
            "command": cmd,
            "start_ns": start,
            "end_ns": time.monotonic_ns(),
            "exit_code": code,
        },
    )
    if code:
        if "reference" in cmd and "--output" in cmd:
            evidence = Path(cmd[cmd.index("--output") + 1]) / "comparison.json"
            if evidence.exists() and not read_document(evidence)["passed"]:
                raise ValueError(
                    f"quality_failed: independent reference mismatch at {evidence}"
                )
        raise RuntimeError(f"Command failed ({code}): {log}")


def inspect(arms, folder, n, lock):
    ids = {}
    for key, arm in arms.items():
        dst = folder / key
        dst.mkdir(parents=True)
        invoke(arm, [PROBE, dst, str(max(3, n))], dst / "probe.log", lock)
        ids[key] = read_document(dst / "identity.json")
        require(
            ids[key]["source"]["scientist"]["head"] == arm["head"],
            "Wrong Scientist HEAD",
        )
    return ids


def comparable(ids, change):
    def normal(identity):
        # Paths are recorded in full. Remove only checkout-specific prefixes.
        tree = json.loads(json.dumps(identity))
        tree.pop("origins")
        runtime = tree["runtime"]
        runtime.pop("executable")
        for repo in runtime["repositories"].values():
            repo.pop("path")
        for k in ["registry", "data", "parent"]:
            tree["job"].pop(k)
        if change:
            src = tree["source"]["scientist"]
            src.pop("head")
            src["files"].pop(change)
            for overlays in [runtime["installed_overlay"], tree["overlay"]]:
                record = overlays.pop(change)
                require(
                    record["source_sha256"] == record["installed_sha256"],
                    "Wrong installed overlay",
                )
        return tree

    a, b = ids["A"], ids["B"]
    if change:
        require(
            a["overlay"][change] != b["overlay"][change],
            "Change has no installed effect",
        )
    left, right = normal(a), normal(b)
    require(
        left == right,
        f"Uncontrolled differences: {[k for k in left if left[k] != right[k]]}",
    )
    return fingerprint(left)


def sample():
    start = time.monotonic_ns()
    raw = subprocess.check_output(["npu-smi", "info"], text=True, timeout=15)
    nodes = re.findall(r"^\|\s*(\d+)\s+(\S+)\s+\|\s*(\S+)", raw, re.MULTILINE)
    healthy = [(n, model) for n, model, status in nodes if status == "OK"]
    require(len(healthy) == 1, "Expected a single healthy device")
    n, model = healthy[0]
    pids = re.findall(rf"^\|\s*{n}\s+0\s*\|\s*(\d+)\s*\|", raw, re.MULTILINE)
    idle = f"No running processes found in NPU {n}" in raw
    return {
        "start_ns": start,
        "end_ns": time.monotonic_ns(),
        "device": [n, model],
        "state": "idle"
        if idle and not pids
        else "busy"
        if pids and not idle
        else "unknown",
        "load": os.getloadavg(),
        "raw": raw,
    }


def idle(device):
    obs = sample()
    require(
        obs["state"] == "idle" and obs["device"] == device,
        "Device changed or still occupied",
    )
    return obs


def monitor(stop, folder):
    with (folder / "device.jsonl").open("x", buffering=1) as stream:
        while not stop.is_set():
            try:
                obs = sample()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                t = time.monotonic_ns()
                obs = {
                    "start_ns": t,
                    "end_ns": t,
                    "state": "unknown",
                    "error": str(exc),
                }
            print(json.dumps(obs), file=stream)
            stop.wait(3)


def run_arm(plan, root, attempt, key, index, lock):
    arm = plan["config"]["arms"][key]
    out = attempt / key
    out.mkdir()
    fixed = root / "before" / key
    job = read_document(fixed / "identity.json")["job"]
    suite = job["suite"]
    require(read_document(fixed / "suite.json") == suite, "Suite changed")
    for profile in plan["profiles"]:
        print(now(), plan["mode"], index, key, profile, flush=True)
        for mode in ("native", "reference"):
            command = [
                "-m",
                "experiments.benchmark.representative",
                mode,
                "--suite",
                fixed / "suite.json",
                "--registry",
                job["registry"],
                "--data",
                job["data"],
                "--output",
                out / profile,
                "--profile",
                profile,
                "--start-index",
                str(index),
            ]
            invoke(
                arm,
                command,
                out / f"{profile}-{mode}.log",
                lock,
                suite["protocol"]["timeout_seconds"],
            )
            filename = "native.json" if mode == "native" else "comparison.json"
            result = read_document(out / profile / filename)
            require(
                result["passed"] and (mode != "native" or result["closed"]),
                f"{mode} failed",
            )
            if mode == "native":
                from .bio_report import worker_exited

                require(worker_exited(result["worker_initial"]), "Worker did not exit")
                save(out / (profile + "-released.json"), idle(plan["device"]))
    return hashes(out)


def sweep(plan, root, lock):
    for i, order in enumerate(plan["orders"]):
        pair = root / f"pair-{i:03d}"
        pair.mkdir(exist_ok=True)
        done = pair / "complete.json"
        if done.exists():
            verified_pair(root, plan, i)
            continue
        folder = pair / f"attempt-{1 + len(list(pair.glob('attempt-*'))):03d}"
        folder.mkdir()
        receipt = {
            "plan": fingerprint(plan),
            "index": i,
            "order": order,
            "attempt": folder.name,
            "status": "running",
            "begin": now(),
            "start_ns": time.monotonic_ns(),
            "files": {},
        }
        save(folder / "status.json", receipt)
        try:
            save(folder / "before.json", idle(plan["device"]))
            for key in order:
                receipt["files"][key] = run_arm(plan, root, folder, key, i, lock)
            save(folder / "after.json", idle(plan["device"]))
        except BaseException as exc:
            receipt.update(
                status="failed", reason=str(exc), end=now(), end_ns=time.monotonic_ns()
            )
            save(folder / "status.json", receipt)
            raise
        receipt.update(status="passed", end=now(), end_ns=time.monotonic_ns())
        save(folder / "status.json", receipt)
        save(done, receipt)
        print(now(), "completed", pair.name, flush=True)


def verified_pair(root, plan, i):
    pair = root / f"pair-{i:03d}"
    r = read_document(pair / "complete.json")
    require(re.fullmatch(r"attempt-\d+", r["attempt"]), "Invalid attempt")
    folder = pair / r["attempt"]
    require(
        r == read_document(folder / "status.json")
        and r["plan"] == fingerprint(plan)
        and r["index"] == i
        and r["status"] == "passed"
        and r["order"] == plan["orders"][i],
        "Pair identity mismatch",
    )
    for key in "AB":
        require(r["files"][key] == hashes(folder / key), "Arm evidence changed")
    return folder


def validate(config, mode, n):
    a, b = config["arms"]["A"], config["arms"]["B"]
    for k in ("root", "venv"):
        p, q = Path(a[k]), Path(b[k])
        require(
            p == p.resolve() and q == q.resolve() and p != q,
            "Use isolated absolute directories",
        )
    require(mode in {"calibrate", "qualify", "compare"}, "Invalid experiment")
    for name in ("gain", "regression"):
        require(0 < config[name] < 1, "Invalid tolerance")
    if mode == "calibrate":
        require(
            a["head"] == b["head"] and n == 4 and not config["change"],
            "Invalid A/A design",
        )
    else:
        require(a["head"] != b["head"] and config["change"], "Expected a real change")
        repo = Path(b["root"]) / "scientist"
        changed = subprocess.check_output(
            ["git", "-C", repo, "diff", "--name-only", a["head"], b["head"]], text=True
        ).splitlines()
        require(
            changed == [config["change"]], "Expected exactly the declared file change"
        )
        require(
            n == 1 if mode == "qualify" else n >= 6 and n % 2 == 0, "Invalid pair count"
        )


def collect(config, mode, root, n, prerequisites=None, resume=False):
    validate(config, mode, n)
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=resume)
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        sessions = root / "sessions"
        sessions.mkdir(exist_ok=True)
        session = sessions / f"{len(list(sessions.iterdir())) + 1:03d}"
        session.mkdir()
        obs = sample()
        require(obs["state"] == "idle", "Device is occupied")
        save(session / "initial.json", obs)
        arms = config["arms"]
        require(not (root / "sealed.json").exists(), "Already completed")
        started = time.monotonic_ns()
        save(session / "start.json", {"time": now(), "ns": started})
        folder = session / "recheck" if resume else root / "before"
        ids = inspect(arms, folder, n, lock)
        common = comparable(ids, config["change"])
        jobs = ids["A"]["job"]["suite"]
        require(
            [c["id"] for c in jobs["cases"]] == list(CORE), "Core suite has changed"
        )
        plan = {
            "schema": SCHEMA,
            "mode": mode,
            "config": config,
            "orders": ["AB" if i % 2 == 0 else "BA" for i in range(n)],
            "profiles": sorted(jobs["coverage"]),
            "primary": CORE[2],
            "controls": list(CORE[3:]),
            "guards": [CORE[0], CORE[1], *CORE[3:]],
            "device": obs["device"],
            "common": common,
            "identities": {k: fingerprint(v) for k, v in ids.items()},
            "code": {p.name: digest(p) for p in (Path(__file__), PROBE)},
            "prereqs": prerequisites,
            "statistic": "p50_ms_A_over_B",
            "aggregation": "geomean",
            "bootstrap": {
                "seed": 1729,
                "resamples": 20000,
                "confidence": 0.95,
                "unit": "launch_pair",
            },
        }
        if mode == "compare":
            require(
                prerequisites
                and plan["identities"] == prerequisites["expected"]
                and obs["device"] == prerequisites["device"]
                and n == (8 if prerequisites["primary_log_sd"] > 0.05 else 6),
                "Changed identity, device or launch budget after qualification",
            )
        if resume:
            require(
                read_document(root / "plan.json") == plan,
                "Cannot resume with changed inputs",
            )
        else:
            save(root / "plan.json", plan)
            save(
                root / "freeze.json",
                {"time": now(), "ns": time.monotonic_ns(), "sha256": fingerprint(plan)},
            )
        require(
            read_document(root / "freeze.json")["sha256"] == fingerprint(plan),
            "Invalid plan digest",
        )
        stop = threading.Event()
        thread = threading.Thread(target=monitor, args=(stop, session))
        thread.start()
        try:
            sweep(plan, root, lock)
            require(
                all(
                    digest(Path(__file__).with_name(k)) == v
                    for k, v in plan["code"].items()
                ),
                "Collector changed during execution",
            )
            final = inspect(arms, session / "after", n, lock)
            require(ids == final, "Environment or assets changed during execution")
            require(read_document(root / "plan.json") == plan, "Frozen plan changed")
        finally:
            stop.set()
            thread.join()
            save(session / "finish.json", {"time": now(), "ns": time.monotonic_ns()})
        save(session / "final.json", idle(plan["device"]))
        save(root / "sealed.json", hashes(root))
    return plan
