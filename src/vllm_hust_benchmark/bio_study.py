"""Offline calibration, scaling and replay using the registered engine and reference."""

import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from .bio_affinity import policy
from .bio import BENCHMARK_ROOT, configure_scientist, source_snapshot
from .bio_acquire import hashes, require, sample, save
from .bio_catalog import digest
from .bio_design import BOOTSTRAP, MODES, design, launches
from .bio_platform import validate
from .bio_registry import read_document


def revision(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    require(not git("status", "--porcelain"), f"Uncommitted changes in {root}")
    return git("rev-parse", "HEAD")


def snapshot(root, folder, mode, jobs, settings):
    from experiments.benchmark.audit import runtime_environment
    from experiments.benchmark.representative.suite import validate_suite

    env = runtime_environment()
    require(env["passed"], "Unqualified runtime")
    proof = {}
    for family, job in jobs.items():
        path = folder / (family + ".json")
        checked, reg = validate(job, path, settings, weights=True)
        _, cases = validate_suite(path, Path(job["data"]), reg)
        proof[family] = checked | dict(
            sources=source_snapshot(root, reg), case_count=checked["cases"], cases=cases
        )
    return dict(
        schema="bio.offline.study.v1",
        mode=mode,
        scientist=str(root),
        benchmark=str(BENCHMARK_ROOT),
        python=sys.executable,
        settings=settings,
        jobs=jobs,
        verified=proof,
        launches=launches(mode, jobs),
        runtime=env,
        scientist_head=revision(root),
        benchmark_head=revision(BENCHMARK_ROOT),
        modules={
            p.name: digest(p) for p in sorted(Path(__file__).parent.glob("bio*.py"))
        },
        bootstrap=BOOTSTRAP,
        device=sample()["device"],
    )


def telemetry(lib, card):
    row = dict(
        start_ns=time.perf_counter_ns(), wall_ns=time.time_ns(), loadavg=os.getloadavg()
    )
    for field, method, params in (
        ("temperature_c", "temperature", ()),
        ("freq_mhz", "frequency", (7,)),
        ("power_raw", "power_info", ()),
        ("activity_pct", "utilization_rate", (2,)),
    ):
        value = ctypes.c_int()
        code = getattr(lib, "dcmi_get_device_" + method)(
            card, 0, *params, ctypes.byref(value)
        )
        row[field] = value.value if code == 0 else None
        if code:
            row[field + "_error"] = code
    return row | dict(end_ns=time.perf_counter_ns())


def monitor(stop, folder, device):
    lib = ctypes.CDLL("libdcmi.so")
    require(lib.dcmi_init() == 0, "DCMI initialization failed")
    with (folder / "telemetry.jsonl").open("x") as log:
        while True:
            print(json.dumps(telemetry(lib, int(device[0]))), file=log, flush=True)
            if stop.wait(0.5):
                break


@contextmanager
def record_device(folder):
    """Attach the same DCMI sampler to a campaign attempt, outside the sealed raw directory."""
    obs = sample()
    require(obs["state"] == "idle", "Device not idle for monitored campaign")
    stop = threading.Event()
    started = time.perf_counter_ns()
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(monitor, stop, folder, obs["device"])
        try:
            yield
        finally:
            stop.set()
            task.result()
    after = sample()
    require(
        after["state"] == "idle" and after["device"] == obs["device"],
        "Device changed or not released",
    )
    save(
        folder / "telemetry.json",
        dict(
            start_ns=started,
            end_ns=time.perf_counter_ns(),
            device=obs["device"],
            sha256=digest(folder / "telemetry.jsonl"),
        ),
    )


def run_launch(folder, step, plan, env):
    index = step["index"]
    name = f"launch-{index:02d}"
    obs = sample()
    require(
        obs["state"] == "idle" and obs["device"] == plan["device"],
        "Unexpected or occupied device",
    )
    save(folder / (name + "-before.json"), obs)
    argv = [
        sys.executable,
        "-m",
        "vllm_hust_benchmark.bio_sampling",
        str(folder),
        str(index),
    ]
    if "affinity" in plan:
        argv = [
            "taskset",
            "-c",
            ",".join(map(str, plan["affinity"]["selected"])),
            *argv,
        ]
    print(name, step["family"], "starting", flush=True)
    stamp = time.perf_counter_ns()
    with (folder / (name + ".log")).open("x") as log:
        subprocess.run(
            argv,
            env=env,
            cwd=plan["scientist"],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=1800,
        )
    end = time.perf_counter_ns()
    after = sample()
    save(
        folder / (name + "-after.json"),
        after | dict(begin=stamp, finish=end, argv=argv),
    )
    require(
        after["state"] == "idle" and after["device"] == plan["device"],
        "Worker not released",
    )
    print(name, "closed", round((end - stamp) / 1e9, 3), flush=True)


def references(folder, plan):
    from experiments.benchmark.representative.suite import load_registry
    from experiments.benchmark.representative.reference import run_reference

    for step in plan["launches"]:
        key = step["family"]
        job = plan["jobs"][key]
        raw = folder / f"launch-{step['index']:02d}"
        cases = plan["verified"][key]["cases"]
        registry = load_registry(Path(job["registry"]))
        result = run_reference(
            cases[0]["profile_id"],
            job["suite"],
            cases,
            Path(plan["settings"]["assets"]),
            Path(plan["settings"]["upstream"]),
            raw,
            registry=registry,
        )
        require(
            result["passed"], "Independent numerical reference failed in " + str(raw)
        )
        print("verified", raw.name, flush=True)


def collect(root, folder, mode, cpus=None):

    settings = {
        k: str((root / ".local" / v).resolve())
        for k, v in (("assets", "models"), ("upstream", "upstream"))
    }
    folder.mkdir(parents=True)
    jobs = design(root, mode)
    for key, job in jobs.items():
        save(folder / (key + ".json"), job["suite"])
    plan = snapshot(root, folder, mode, jobs, settings)
    if cpus:
        plan["affinity"] = policy(cpus, plan["device"])
    save(folder / "plan.json", plan)
    save(
        folder / "freeze.json",
        dict(sha256=digest(folder / "plan.json"), time_ns=time.time_ns()),
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(BENCHMARK_ROOT / "src"), str(root), env.get("PYTHONPATH", "")]
    )
    env["BENCHMARK_SCIENTIST_ROOT"] = str(root)
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(monitor, stop, folder, plan["device"])
        try:
            for step in plan["launches"]:
                if task.done():
                    task.result()
                run_launch(folder, step, plan, env)
        finally:
            stop.set()
            task.result()
    with (folder / "reference.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "vllm_hust_benchmark.bio_study",
                "reference",
                str(folder),
            ],
            env=env,
            cwd=root,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=3600,
        )
    final = snapshot(root, folder, mode, jobs, settings)
    if cpus:
        final["affinity"] = policy(cpus, final["device"])
    require(
        plan == final,
        "Environment or inputs changed",
    )
    require(
        digest(folder / "plan.json") == read_document(folder / "freeze.json")["sha256"],
        "Plan changed",
    )
    save(folder / "sealed.json", hashes(folder))
    print("sealed", digest(folder / "sealed.json"), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*MODES, "replay"))
    parser.add_argument(
        "--scientist-root",
        type=Path,
        default=os.environ.get("BENCHMARK_SCIENTIST_ROOT"),
    )
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--destination", type=Path)
    parser.add_argument(
        "--cpus",
        help="Restrict launch subprocesses to a Linux CPU list or auto (local NUMA CPUs)",
    )
    args = parser.parse_args(argv)
    if args.cpus is not None and (not args.cpus or args.mode == "replay"):
        parser.error("--cpus is a collection policy, not a replay override")
    if not args.scientist_root:
        parser.error("Specify --scientist-root")
    root = configure_scientist(args.scientist_root)
    folder = args.experiment.resolve()
    if args.mode != "replay":
        collect(root, folder, args.mode, args.cpus)
    from .bio_metrics import rebuild

    dest = args.destination or folder.with_name(folder.name + "-report")
    rebuild(root, folder, dest.resolve())


if __name__ == "__main__":
    if sys.argv[1:2] == ["reference"]:
        folder = Path(sys.argv[2])
        plan = read_document(folder / "plan.json")
        configure_scientist(plan["scientist"])
        references(folder, plan)
    else:
        main()
