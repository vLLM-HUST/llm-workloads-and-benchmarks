"""Counterfactual first-step grants at exact ties. No engine, decode or state carry-over."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from .studio_project_defaults import registry, verify, check


def grant(lengths, cap):
    remaining = 256
    result = []
    for n in lengths:
        amount = min(n, remaining, cap or 256)
        remaining -= amount
        result.append(amount)
    return result


def compare(batches, order):
    check(order in ("short", "original", "long"))
    changed = advanced = delayed = started = lost = unused = shift = 0
    for lengths in batches:
        check(0 < len(lengths) <= 4 and all(type(x) is int and x > 0 for x in lengths))
        if order != "original":
            lengths = sorted(lengths, reverse=order == "long")
        base, mod = grant(lengths, 0), grant(lengths, 224)
        changed += base != mod
        unused += sum(base) - sum(mod)
        for n, a, b in zip(lengths, base, mod, strict=True):
            advanced += a < n == b
            delayed += b < n == a
            started += a == 0 < b
            lost += b == 0 < a
            shift += max(0, b - a)
    return dict(
        changed=changed,
        new_finish=advanced,
        lost_finish=delayed,
        new_start=started,
        lost_start=lost,
        unused=unused,
        shift=shift,
    )


def project(root):
    result = {}
    for key, row in registry().items():
        if row["spec"]["mode"] != "offer_pair":
            continue
        directory = root / key
        receipt = verify(key, directory)
        arms = {}
        for path in sorted(directory.glob("*.plan.jsonl")):
            raw = path.read_bytes()
            tied = defaultdict(list)
            for line in raw.splitlines():
                item = json.loads(line)
                tied[item["arrival_ms"]].append(item["input_tokens"])
            batches = list(tied.values())
            arms[path.name] = dict(
                sha256=sha256(raw).hexdigest(),
                batches=batches,
                orders={k: compare(batches, k) for k in ("original", "short", "long")},
            )
        check(len(arms) == receipt["plans"] == 3)
        result[key] = dict(manifest=receipt["manifest_sha256"], arms=arms)
    check(len(result) == 12)
    return result


def trace(batches, times, order, rate, cap):
    """FIFO across ticks. Only the first four unfinished requests compete for each tick."""
    check(
        order in ("original", "short", "long")
        and type(rate) is int
        and rate in (1, 2, 4, 8, 10, 20, 40)
    )
    check(cap in (0, 224) and len(times) == len(batches) > 0)
    check(
        times == sorted(set(times))
        and all(type(t) is int and 0 <= t <= 48000 for t in times)
    )
    tasks = []
    for at, group in zip(times, batches, strict=True):
        check(
            1 <= len(group) <= 4
            and all(type(x) is int and 0 < x <= 32768 for x in group)
        )
        sizes = group if order == "original" else sorted(group, reverse=order == "long")
        tasks.extend(((at * rate + 999) // 1000, n) for n in sizes)
    return _trace_tasks(tasks, cap)


def _trace_tasks(tasks, cap):
    """Run prevalidated (arrival tick, prompt length) pairs in FIFO order."""
    left = [n for _, n in tasks]
    first = [None] * len(left)
    done = [None] * len(left)
    history = []
    tick = 0
    while any(left):
        waiting = [i for i, (at, _) in enumerate(tasks) if at <= tick and left[i]]
        if not waiting:
            tick = min(at for i, (at, _) in enumerate(tasks) if left[i])
            continue
        granted = grant([left[i] for i in waiting[:4]], cap)
        step = []
        for i, amount in zip(waiting[:4], granted, strict=True):
            if amount:
                if first[i] is None:
                    first[i] = tick
                left[i] -= amount
                if not left[i]:
                    done[i] = tick + 1
                step.append([i, amount])
        history.append([tick, step])
        tick += 1
    check(sum(x[1] for _, step in history for x in step) == sum(n for _, n in tasks))
    return dict(first=first, done=done, history=history)


def trajectories(root):
    cases = project(root)
    result = {}
    for key, row in cases.items():
        for name, arm in row["arms"].items():
            batches = arm["batches"]
            raw = (root / key / name).read_bytes()
            check(sha256(raw).hexdigest() == arm["sha256"])
            clock = sorted(
                {item["arrival_ms"] for item in map(json.loads, raw.splitlines())}
            )
            pattern = sha256(
                json.dumps(batches, separators=(",", ":")).encode()
            ).hexdigest()
            if pattern in result:
                check(clock == result[pattern]["times"])
                continue
            traces = {}
            for order in ("original", "short", "long"):
                traces[order] = {}
                for rate in (1, 2, 4, 8):
                    pair = [trace(batches, clock, order, rate, c) for c in (0, 224)]
                    traces[order][str(rate)] = sha256(
                        json.dumps(pair, sort_keys=True, separators=(",", ":")).encode()
                    ).hexdigest()
            result[pattern] = dict(times=clock, traces=traces)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--steps", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            (trajectories if args.steps else project)(args.root),
            separators=(",", ":"),
            sort_keys=True,
        )
    )
