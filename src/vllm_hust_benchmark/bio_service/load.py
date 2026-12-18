"""Closed-loop lanes and open-loop arrival schedules on a monotonic clock."""

from concurrent.futures import ThreadPoolExecutor, wait
from threading import Barrier
import time
from .common import clock, log
from ..bio_acquire import require

NS = 10**9


def capacity_plan(concurrency, rates, seconds, repeats, calls, slo_ms, confirm):
    for grid in (concurrency, rates):
        require(
            grid
            and sorted(set(grid)) == grid
            and all(type(v) is int and 0 < v <= 128 for v in grid),
            "Expected an increasing, positive integer grid",
        )
    require(
        0 < seconds <= 3600
        and 0 < repeats <= 20
        and 0 < calls <= 1000
        and 0 < slo_ms < 600000
        and (
            not confirm
            or (len(confirm) == 2 and confirm[0] in rates and 1 <= confirm[1] <= 3600)
        ),
        "Invalid measurement budget",
    )
    windows = [dict(kind="warm", lanes=1, calls=2)]
    windows.extend(dict(kind="closed", lanes=v, calls=calls) for v in concurrency)
    for i in range(repeats):
        windows.extend(
            dict(kind="open", rate=v, seconds=seconds, repeat=i)
            for v in (rates if i % 2 == 0 else rates[::-1])
        )
    if confirm:
        windows.append(
            dict(kind="confirm", rate=confirm[0], seconds=confirm[1], repeat=repeats)
        )
    return dict(
        windows=windows,
        slo_ms=slo_ms,
        late_ms=50,
        p99_min_n=100,
        p99_min_s=30,
        grid=dict(
            concurrency=concurrency,
            rates=rates,
            seconds=seconds,
            repeats=repeats,
            calls=calls,
            slo_ms=slo_ms,
            confirm=confirm,
        ),
    )


def planned(spec):
    if "lanes" in spec:
        return spec["lanes"] * spec["calls"]
    return spec["rate"] * spec["seconds"]


def token(index, slot):
    return f"w{index:03d}-{slot:06d}"


def request(client, fixture, index, slot, due=None):
    names = sorted(fixture["cases"])
    case = names[slot % len(names)]
    return client.send(token(index, slot), case, fixture["cases"][case], due=due)


def closed(client, fixture, index, spec):
    lanes = spec["lanes"]
    gate = Barrier(lanes + 1, timeout=20)

    def lane(k):
        gate.wait()
        return [
            request(client, fixture, index, n * lanes + k) for n in range(spec["calls"])
        ]

    with ThreadPoolExecutor(max_workers=lanes) as pool:
        jobs = [pool.submit(lane, k) for k in range(lanes)]
        begin = clock()
        gate.wait()
        result = [r for job in jobs for r in job.result()]
    return begin, max(r["ended"] for r in result), result


def arrivals(client, fixture, index, spec):
    rate = spec["rate"]
    with ThreadPoolExecutor(max_workers=64) as pool:
        begin = clock() + 50_000_000
        end = begin + spec["seconds"] * NS

        def launch(slot, due):
            if clock() >= end:
                return dict(
                    id=token(index, slot), state="missed", due=due, observed=clock()
                )
            return request(client, fixture, index, slot, due)

        jobs = []
        for i in range(planned(spec)):
            due = begin + (i * NS) // rate
            time.sleep(max(0, due - clock()) / NS)
            jobs.append(pool.submit(launch, i, due))
        time.sleep(max(0, end - clock()) / NS)
        wait(jobs)
        return begin, end, [j.result() for j in jobs]


def window(root, client, fixture, index, spec):
    before = client.drain(True)
    driver = closed if "lanes" in spec else arrivals
    begin, end, records = driver(client, fixture, index, spec)
    after = client.drain()
    for row in sorted(records, key=lambda r: r["id"]):
        log(
            root / ("missed.jsonl" if row["state"] == "missed" else "client.jsonl"), row
        )
    log(
        root / "windows.jsonl",
        dict(index=index, begin=begin, end=end, before=before, after=after),
    )
    return records


def run_capacity(root, client, fixture, plan):
    for i, spec in enumerate(plan["schedule"]["windows"]):
        result = window(root, client, fixture, i, spec)
        print(i, spec, len(result), flush=True)
