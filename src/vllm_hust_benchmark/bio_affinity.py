"""Optional per-study CPU policy and process identity evidence. No host settings change."""

import json
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from .bio_acquire import require


def parse_cpus(text):
    cpus = set()
    for part in text.split(","):
        require(re.fullmatch(r"[0-9]+(?:-[0-9]+)?", part), "Invalid CPU list")
        lo, _, hi = part.partition("-")
        first, last = int(lo), int(hi or lo)
        require(first <= last < 2**20, "Invalid CPU range")
        cpus.update(range(first, last + 1))
    return sorted(cpus)


def select_cpus(spec, card, allowed, topology):
    if spec == "auto":
        rows = [
            fields
            for line in topology.splitlines()
            if (fields := line.split())[:1] == [f"NPU{card}"] and "X" in fields[1:-1]
        ]
        require(len(rows) == 1, "No unique CPU affinity in npu-smi topology")
        selected = set(parse_cpus(rows[0][-1])) & set(allowed)
    else:
        selected = set(parse_cpus(spec))
    require(selected and selected <= set(allowed), "Requested CPUs unavailable")
    return sorted(selected)


def policy(spec, device):
    require(
        hasattr(os, "sched_getaffinity") and shutil.which("taskset"),
        "CPU studies require Linux taskset",
    )
    topo = (
        subprocess.check_output(
            ["npu-smi", "info", "-t", "topo"], text=True, timeout=15
        )
        if spec == "auto"
        else ""
    )
    allowed = sorted(os.sched_getaffinity(0))
    quota = Path("/sys/fs/cgroup/cpu.max")
    return dict(
        request=spec,
        device=device,
        allowed=allowed,
        topology=topo,
        selected=select_cpus(spec, device[0], allowed, topo),
        quota=quota.read_text().strip() if quota.is_file() else None,
    )


def sample_worker(pid):
    mask = sorted(os.sched_getaffinity(pid))
    stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return dict(
        clock=time.perf_counter_ns(),
        pid=pid,
        ticks=int(stat[19]),
        last_cpu=int(stat[36]),
        allowed=mask,
    )


@contextmanager
def watch_worker(folder, worker, enabled):
    if not enabled:
        yield
        return
    stop = threading.Event()

    def capture():
        with (folder / "affinity.jsonl").open("x") as out:
            while True:
                print(json.dumps(sample_worker(worker["pid"])), file=out, flush=True)
                if stop.wait(0.5):
                    return

    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(capture)
        try:
            yield
        finally:
            stop.set()
            task.result()


def audit_worker(samples, worker, selected, begin, end):
    """Also accepts the legacy external monitor, which includes non-worker processes."""
    hits = [
        s
        for s in samples
        if s["pid"] == worker["pid"]
        and s["ticks"] == worker["pid_start_ticks"]
        and begin <= s["clock"] <= end
    ]
    require(
        hits
        and all(
            s["allowed"]
            and set(s["allowed"]) <= set(selected)
            and s["last_cpu"] in s["allowed"]
            for s in hits
        ),
        "Worker affinity absent or outside the frozen mask",
    )
    require(
        all(a["clock"] < b["clock"] for a, b in zip(hits, hits[1:])),
        "Nonmonotonic worker clock",
    )
    return dict(
        pid=worker["pid"],
        samples=len(hits),
        observed=sorted({r["last_cpu"] for r in hits}),
        allowed=sorted({cpu for s in hits for cpu in s["allowed"]}),
    )


def audit_policy(plan, path, worker, rows):
    cfg = plan["affinity"]
    require(
        cfg["device"] == plan["device"]
        and cfg["selected"]
        == select_cpus(
            cfg["request"], plan["device"][0], cfg["allowed"], cfg["topology"]
        ),
        "Inconsistent CPU policy",
    )
    samples = [
        json.loads(x) for x in (path / "affinity.jsonl").read_text().splitlines()
    ]
    return audit_worker(
        samples, worker, cfg["selected"], rows[0]["started_ns"], rows[-1]["finished_ns"]
    )
