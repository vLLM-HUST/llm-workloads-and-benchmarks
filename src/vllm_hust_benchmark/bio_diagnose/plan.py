"""A bounded diagnostic matrix with separate runtime, HTTP and overload evidence."""

from pathlib import Path
import os
from ..bio_acquire import require
from ..bio_extension.traffic import freeze as baseline, PATHS

SCHEMA = "bio.diagnostics.v1"
CG = Path("/sys/fs/cgroup")
# Balanced first-order crossover. Each condition occurs once in each position.
ORDERS = ("ABDC", "BCAD", "CDBA", "DACB")


def matrix():
    windows = []

    def add(mode, kind, rate=0, seconds=0, trace=True, sensors=True, **fields):
        row = dict(mode=mode, kind=kind, trace=trace, sensors=sensors, **fields)
        if rate:
            row.update(rate=rate, seconds=seconds)
        windows.append(row)

    add("calibration", "pre", 12, 10, trace=False)
    add("http", "warm", lanes=1, calls=4)
    for repeat in range(2):
        for mode in ("native", "http") if not repeat else ("http", "native"):
            for rate in range(1, 7) if not repeat else range(6, 0, -1):
                add(mode, "grid", rate, 12 if mode == "http" else 8, repeat=repeat)
    for case in ("short", "long"):
        add("http", "isolated", 2, 20, only=case)
    add("http", "mixed", 4, 40)
    for mode in ("http", "limited"):
        add(mode, "stress", 6, 12)
        add(mode, "burst", lanes=20, calls=1)
        add(mode, "recovery", 2, 15)
    for block, sequence in enumerate(ORDERS):
        for cell in sequence:
            add(
                "http",
                "observer",
                2,
                6,
                trace=cell in "BD",
                sensors=cell in "CD",
                block=block,
                cell=cell,
            )
    add("http", "sustain", 4, 300)
    add("calibration", "post", 12, 10, trace=False)
    return dict(
        windows=windows,
        late_ms=50,
        deadline_ms=1500,
        spread=0.25,
        calibration_p99_ms=20,
        period_ms=500,
        gap_ms=1250,
        attempts=1,
        required_rps=4,
        observer_review_pct=5,
        completion="return for native, body read for HTTP",
        clock="CLOCK_MONOTONIC",
        quantile="nearest rank",
        purpose="diagnosis only",
    )


def layout(client, service, sensor):
    ids = [client, *service, sensor]
    require(
        service
        and all(type(i) is int and i >= 0 for i in ids)
        and len(ids) == len(set(ids)),
        "CPU partitions overlap or are empty",
    )
    return dict(selected=list(service), client=client, sensor=sensor)


def check_cpus(cpus):
    ids = [cpus["client"], *cpus["selected"], cpus["sensor"]]
    require(set(ids) <= os.sched_getaffinity(0), "CPUs outside allowed set")
    for i in ids:
        name = Path(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list")
        if not name.exists():
            continue
        siblings = set()
        for part in name.read_text().strip().split(","):
            a, _, b = part.partition("-")
            siblings.update(range(int(a), int(b or a) + 1))
        if i not in cpus["selected"]:
            require(
                siblings.intersection(ids) == {i},
                "Client or sampler shares a physical core",
            )


def schedule(profile):
    require(profile in ("legacy", "full", "pressure"), "Unknown experiment")
    value = matrix()
    if profile == "legacy":
        return value
    windows = value["windows"]
    if profile == "pressure":
        cells = []
        for kind in ("delayed_echo", "pressure"):
            echo = kind == "delayed_echo"
            for i, arm in enumerate("ABBA"):
                cells.append(
                    dict(
                        mode="calibration" if echo else "http",
                        kind=kind,
                        trace=not echo,
                        sensors=True,
                        rate=6,
                        seconds=8 if echo else 12,
                        arm=arm,
                        repeat=i,
                        hold_ms=4500 if echo else 0,
                    )
                )
        windows = [
            *windows[:2],
            *cells,
            dict(
                mode="http",
                kind="recovery",
                rate=4,
                seconds=30,
                trace=True,
                sensors=True,
            ),
            windows[-1],
        ]
    # Prestart outside the timed interval. For short windows a worker is
    # available per arrival even when every earlier call is still outstanding.
    for w in windows:
        if "rate" in w:
            w["workers"] = (
                24
                if w.get("arm") == "A"
                else min(w["seconds"] * w["rate"], w["rate"] * 30 + 8)
            )
    return value | dict(profile=profile, windows=windows)


def freeze(route, assets, model, cpus, profile="full"):
    require(profile in ("full", "pressure"), "Use an archived controller to collect v1")
    require(route in PATHS, "Unknown target")
    require(
        cpus == layout(cpus["client"], cpus["selected"], cpus["sensor"]), "CPU mismatch"
    )
    check_cpus(cpus)
    value = baseline(route, Path(assets), Path(model))
    return value | dict(
        schema="bio.diagnostics.v2",
        cpus=cpus,
        settings=schedule(profile),
        quota=(CG / "cpu.max").read_text().strip(),
        boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        echo_bytes=475136 if route == "/embed" else 2048,
    )
