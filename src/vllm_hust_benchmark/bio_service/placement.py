"""Inspect only threads of the registered worker, outside its process."""

import os
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from ..bio_acquire import require
from ..bio_affinity import parse_cpus
from .common import clock, log, rows


def topology():
    result = {}
    for path in sorted(Path("/sys/devices/system/node").glob("node[0-9]*/cpulist")):
        for cpu in parse_cpus(path.read_text().strip()):
            require(str(cpu) not in result, "Ambiguous host NUMA topology")
            result[str(cpu)] = int(path.parent.name[4:])
    require(result, "CPU topology is unavailable")
    return result


def capture(worker):
    pid = worker["pid"]
    task = Path(f"/proc/{pid}/task")
    masks = []
    records = []
    begin = clock()
    for thread in sorted(task.iterdir()):
        try:
            tid = int(thread.name)
            cpus = sorted(os.sched_getaffinity(tid))
            stat = (thread / "stat").read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if cpus not in masks:
            masks.append(cpus)
        records.append(
            [
                tid,
                int(stat[19]),
                int(stat[36]),
                masks.index(cpus),
                int(stat[11]) + int(stat[12]),
            ]
        )
    require(
        any(t == pid and b == worker["pid_start_ticks"] for t, b, *_ in records),
        "Lost worker identity",
    )
    rss = int((task.parent / "statm").read_text().split()[1]) * os.sysconf(
        "SC_PAGE_SIZE"
    )
    return dict(
        begin=begin, end=clock(), pid=pid, rss=rss, masks=masks, threads=records
    )


@contextmanager
def watch(root, client):
    worker = client.drain()["worker"]
    stop = threading.Event()

    def sample():
        while True:
            log(root / "threads.jsonl", capture(worker))
            if stop.wait(0.5):
                break

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(sample)
        try:
            yield
        finally:
            stop.set()
            future.result()


def audit(root, worker, begin, end, plan):
    samples = rows(root / "threads.jsonl")
    retained = [s for s in samples if begin <= s["begin"] <= s["end"] <= end]
    require(bool(retained), "No thread samples during measurement")
    times = [begin] + [s["begin"] for s in retained] + [end]
    require(
        all(0 < b - a <= 3e9 for a, b in zip(times, times[1:])),
        "Incomplete thread sampling",
    )
    mapping = plan["schedule"]["nodes"]
    cpus = set(plan["cpus"]["selected"]) if plan["cpus"] else None
    active_nodes = Counter()
    nodes = Counter()
    identities = {}
    outside = 0
    for s in retained:
        require(
            s["pid"] == worker["pid"]
            and s["rss"] > 0
            and any(
                t == worker["pid"] and b == worker["pid_start_ticks"]
                for t, b, *_ in s["threads"]
            ),
            "Placement PID changed",
        )
        for tid, birth, cpu, mask, ticks in s["threads"]:
            allowed = s["masks"][mask]
            require(allowed and cpu in allowed, "Last CPU outside observed mask")
            if cpus and not set(allowed) <= cpus:
                outside += 1
            key = (tid, birth)
            node = mapping[str(cpu)]
            nodes[node] += 1
            if key in identities:
                require(ticks >= identities[key], "Thread CPU time regressed")
                if ticks > identities[key]:
                    active_nodes[node] += 1
            identities[key] = ticks
    require(not outside, "Threads escaped the assigned CPU list")
    return dict(
        samples=len(retained),
        observations=sum(nodes.values()),
        unique_threads=len(identities),
        observed_nodes={str(k): v for k, v in nodes.items()},
        active_nodes={str(k): v for k, v in active_nodes.items()},
        rss_peak=max(s["rss"] for s in retained),
        out_of_mask=outside,
    )
