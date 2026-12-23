"""Out-of-process DCMI and Linux counters, independently switchable by window."""

import ctypes as ct
from contextlib import contextmanager
import os
from pathlib import Path
import select
import subprocess
import sys
from ..bio_acquire import require
from ..bio_service.common import clock, log, load
from ..bio_study import telemetry
from .plan import CG


class HBM(ct.Structure):
    _fields_ = [
        ("size", ct.c_uint64),
        ("freq", ct.c_uint),
        ("used", ct.c_uint64),
        ("temp", ct.c_int),
        ("bw", ct.c_uint),
    ]


def fields(path):
    return {
        line.split()[0]: int(line.split()[1]) for line in path.read_text().splitlines()
    }


def counters(pids):
    cpu = fields(CG / "cpu.stat")
    pressure = (CG / "cpu.pressure").read_text().splitlines()[0]
    tasks = {}
    for key, pid in pids.items():
        proc = Path(f"/proc/{pid}")
        stat = (proc / "stat").read_text().rsplit(")", 1)[1].split()
        tasks[key] = dict(
            pid=pid,
            ticks=int(stat[11]) + int(stat[12]),
            start=int(stat[19]),
            affinity=sorted(os.sched_getaffinity(pid)),
            rss=int((proc / "statm").read_text().split()[1])
            * os.sysconf("SC_PAGE_SIZE"),
        )
    return dict(
        ns=clock(),
        cpu=cpu,
        pressure_us=int(pressure.split("total=")[1]),
        memory_bytes=int((CG / "memory.current").read_text()),
        tasks=tasks,
        quota=(CG / "cpu.max").read_text().strip(),
        hz=os.sysconf("SC_CLK_TCK"),
    )


def observe(lib, card):
    row = telemetry(lib, card)
    h = HBM()
    rc = lib.dcmi_get_device_hbm_info(card, 0, ct.byref(h))
    row.update(
        hbm_rc=rc,
        hbm_used_mib=h.used if not rc else None,
        hbm_total_mib=h.size if not rc else None,
        end_ns=clock(),
    )
    return row


def collect(root, index):
    cfg = load(root / "plan.json")
    pid = load(root / "bound.json")["pid"]
    cpus = cfg["cpus"]
    require(os.sched_getaffinity(0) == {cpus["sensor"]}, "Wrong sampler CPU")
    lib = ct.CDLL("libdcmi.so")
    require(lib.dcmi_init() == 0, "DCMI unavailable")
    i = 0
    done = False
    while True:
        start = clock()
        row = observe(lib, int(cfg["device"][0]))
        log(
            root / "sensors.jsonl",
            dict(
                index=index,
                seq=i,
                device=row,
                host=counters(
                    dict(client=os.getppid(), server=pid, sampler=os.getpid())
                ),
            ),
        )
        if done:
            return
        if not i:
            print("ready", flush=True)
        i += 1
        dt = max(0.0, cfg["settings"]["period_ms"] / 1000 - (clock() - start) / 1e9)
        done = bool(select.select([sys.stdin], [], [], dt)[0])


@contextmanager
def sampling(root, index, spec, plan):
    if not spec["sensors"]:
        yield
        return
    cmd = [
        "taskset",
        "-c",
        str(plan["cpus"]["sensor"]),
        sys.executable,
        "-m",
        __name__,
        str(root),
        str(index),
    ]
    with (root / "sampler.log").open("ab") as f:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=f, text=True
        )
        try:
            require(
                select.select([proc.stdout], [], [], 30)[0]
                and proc.stdout.readline().strip() == "ready",
                "Sampler initialization failed",
            )
            yield
        finally:
            proc.stdin.close()
            try:
                require(proc.wait(15) == 0, "Sampler exited abnormally")
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
            finally:
                proc.stdout.close()


if __name__ == "__main__":
    collect(Path(sys.argv[1]), int(sys.argv[2]))
