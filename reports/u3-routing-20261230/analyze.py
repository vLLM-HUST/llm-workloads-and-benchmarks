"""Audit every selection against the eight worker timelines. Run without -O."""

import gzip
import csv
import json
import math
import random
import sys
from pathlib import Path

assert __debug__


def dump(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pct(z, p):
    return sorted(z)[math.ceil(len(z) * p / 100) - 1]


def summary(z):
    def values(k):
        return [r[k] for r in z]

    return dict(
        n=len(z),
        p50=pct(values("e2e"), 50),
        p95=pct(values("e2e"), 95),
        p99=pct(values("e2e"), 99),
        worst=max(values("e2e")),
        entry95=pct(values("entry"), 95),
        bound95=pct(values("bound"), 95),
        wait95=pct(values("wait"), 95),
        service95=pct(values("service"), 95),
        control95=pct(values("control_us"), 95),
        deeper=sum(values("deeper")),
        idle_bypass=sum(values("idle_bypass")),
        busy_bypass=sum(values("busy_bypass")),
        peak=max(values("depth")) + 1,
    )


def analyze(events, d, partial=False):
    if not partial:
        assert events[-1]["event"] == "finished"
        assert sorted(x["data"][1] for x in events if x["event"] == "ready") == list(
            range(8)
        )
    waves = {}
    seen = {}
    trials = []
    rows = []
    states = []
    for e in events:
        if e["event"] == "start":
            assert e["name"] not in waves
            waves[e["name"]] = [e]
        elif e["event"] in ("decision", "done", "end"):
            waves[e["name"]].append(e)
    for name, ev in waves.items():
        rep, load, mode = name.split("-")
        if ev[-1]["event"] != "end":
            assert partial
            continue
        offers = ev[0]["offers"]
        n = len(offers)
        if load == "warm":
            continue
        assert n == 64 and len(ev) == 2 * n + 2
        assert all(
            t - offers[0] == 210000000 * (i if load == "steady" else i // 16 * 16)
            for i, t in enumerate(offers)
        )
        done = {x["i"]: x for x in ev if x["event"] == "done"}
        assert set(done) == set(range(n))
        pending = [[] for _ in range(8)]
        turn = 0
        rng = random.Random(841 + int(rep))
        z = []
        last = [0] * 8
        for x in ev[1:-1]:
            r = x["r"]
            i = x["i"]
            if x["event"] == "done":
                assert pending[r].pop(0) == i
                continue
            assert i == len(z) and x["seed"] == 83000 + 1000 * int(rep) + i
            dep = list(map(len, pending))
            assert dep == x["depth"] and sum(dep) < 16
            free = [j for j in range(8) if dep[j] < int(mode[-1])]
            if mode == "p2c4":
                free = rng.sample(free, min(2, len(free)))
            assert free == x["candidates"]
            assert r == min(
                free, key=lambda j: (0 if mode == "rr4" else dep[j], (j - turn) % 8)
            )
            turn = (r + 1) % 8
            snap = x["snap"]
            running = []
            for j in range(8):
                cur, phase, start, mark = x["state"][4 * j : 4 * j + 4]
                active = [
                    k
                    for k in pending[j]
                    if done[k]["marks"][0] <= snap < done[k]["marks"][-1]
                ]
                assert active == ([cur] if phase else []) and mark <= snap
                if phase:
                    m = done[cur]["marks"]
                    assert (
                        start == m[0]
                        and mark == m[phase - 1]
                        and mark <= snap <= m[phase]
                    )
                running.append(int(bool(phase)))
                states.append(
                    dict(
                        name=name,
                        i=i,
                        rank=j,
                        chosen=int(j == r),
                        candidate=int(j in free),
                        depth=dep[j],
                        running=cur,
                        phase=phase,
                        age_ms=(snap - start) / 1e6 if phase else "",
                        pending=" ".join(map(str, pending[j])),
                    )
                )
            y = done[i]
            marks = y["marks"]
            assert len(marks) == 14 and y["r"] == r
            assert offers[i] <= x["begin"] <= snap <= x["grant"] <= marks[
                0
            ] and marks == sorted(marks)
            assert last[r] <= marks[0] and marks[-1] <= y["returned"] <= y["receipt"]
            last[r] = marks[-1]
            pending[r].append(i)
            key = (rep, i)
            sig = (y["sha"], y["codes"])
            equal = sig == seen.setdefault(key, sig)
            z.append(
                dict(
                    name=name,
                    load=load,
                    mode=mode,
                    i=i,
                    rank=r,
                    depth=dep[r],
                    deeper=int(dep[r] > min(dep)),
                    idle_bypass=int(dep[r] > 0 and min(dep) == 0),
                    busy_bypass=int(running[r] and min(dep) == 0),
                    same=int(equal),
                    phase=x["state"][4 * r + 1],
                    entry=(x["grant"] - offers[i]) / 1e6,
                    bound=(marks[0] - x["grant"]) / 1e6,
                    wait=(marks[0] - offers[i]) / 1e6,
                    service=(marks[-1] - marks[0]) / 1e6,
                    receipt=(y["receipt"] - marks[-1]) / 1e6,
                    control_us=(x["grant"] - x["begin"]) / 1e3,
                    e2e=(y["receipt"] - offers[i]) / 1e6,
                )
            )
        assert not any(pending)
        span = (max(y["receipt"] for y in done.values()) - offers[0]) / 1e9
        trials.append(dict(name=name, seconds=span, ips=n / span, **summary(z)))
        rows += z
    if not partial:
        assert len(trials) == 20 and len(rows) == 1280 and len(seen) == 128
        assert set(waves) == {"5-warm-rr4"} | {
            f"{r}-{load}-{m}"
            for r in range(2)
            for load in ["steady", "burst"]
            for m in ["rr4", "p2c4", "jsq4", "jsq2", "jsq1"]
        }
    print("requests", len(rows), "different", sum(1 - r["same"] for r in rows))
    groups = []
    for load in ["steady", "burst"]:
        for mode in ["rr4", "p2c4", "jsq4", "jsq2", "jsq1"]:
            z = [r for r in rows if r["load"] == load and r["mode"] == mode]
            if z:
                ips = len(z) / sum(
                    x["seconds"]
                    for x in trials
                    if x["name"].endswith(load + "-" + mode)
                )
                g = dict(load=load, mode=mode, ips=ips, **summary(z))
                groups.append(g)
                print(
                    load,
                    mode,
                    *[round(v, 3) for v in g.values() if isinstance(v, (int, float))],
                )
    if rows:
        for file, items in [
            ("requests", rows),
            ("states", states),
            ("trials", trials),
            ("summary", groups),
        ]:
            dump(d / (file + ".csv"), items)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    analyze(
        [
            json.loads(line)
            for line in (
                gzip.decompress(path.read_bytes()).decode()
                if path.suffix == ".gz"
                else path.read_text()
            ).splitlines()
        ],
        path.parent,
        "--partial" in sys.argv,
    )
