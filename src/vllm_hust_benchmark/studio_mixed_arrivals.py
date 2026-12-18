"""Project short/long arrivals. Export input lengths and plan times, never request contents."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .studio_project_defaults import registry, verify, check


def cross_pairs(events, step, window):
    check(type(step) is int and step > 0 and type(window) is int and window > 0)
    return sum(
        (a <= step) != (b <= step) and abs(t - u) < window
        for i, (t, a) in enumerate(events)
        for u, b in events[:i]
    )


def project(root):
    result = {}
    for cid, row in registry().items():
        if not any(b["use"] in ("B01/main", "D03/main") for b in row["bindings"]):
            continue
        directory = root / cid
        receipt = verify(cid, directory)
        groups = {}
        for p in sorted(directory.glob("*.plan.jsonl")):
            raw = p.read_bytes()
            events = sorted(
                [
                    [r["arrival_ms"], r["input_tokens"]]
                    for r in map(json.loads, raw.splitlines())
                ]
            )
            check(
                all(
                    type(t) is int and t >= 0 and type(n) is int and n > 0
                    for t, n in events
                )
            )
            groups[p.name] = dict(
                events=events,
                sha256=sha256(raw).hexdigest(),
                pairs={
                    str(b): [cross_pairs(events, b, w) for w in (100, 101, 1000)]
                    for b in (256, 512, 4096)
                },
            )
        check(len(groups) == receipt["plans"] and len(groups) >= 2)
        counts = [Counter(n for _, n in g["events"]) for g in groups.values()]
        check(all(c == counts[0] for c in counts))
        result[cid] = dict(manifest=receipt["manifest_sha256"], groups=groups)
    check(len(result) == 3)
    return result


def admission(root):
    """Keep original tie order. Only release a request at or after its arrival."""
    from .studio_project_prefill import trace

    cases = project(root)
    for cid, case in cases.items():
        for file, group in case["groups"].items():
            raw = (root / cid / file).read_bytes()
            check(sha256(raw).hexdigest() == group["sha256"])
            batches = {}
            for event in map(json.loads, raw.splitlines()):
                batches.setdefault(event["arrival_ms"], []).append(
                    event["input_tokens"]
                )
            times = list(batches)
            check(times == sorted(times))
            group["batches"] = list(batches.values())
            group["times"] = times
            check(
                sorted([t, n] for t, ns in batches.items() for n in ns)
                == group.pop("events")
            )
            group.pop("pairs")
            group["pins"] = {}
            for rate in (1, 2, 4, 8, 10, 20, 40):
                pair = [
                    trace(group["batches"], times, "original", rate, cap)
                    for cap in (0, 224)
                ]
                group["pins"][str(rate)] = sha256(
                    json.dumps(pair, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
    return cases


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--admission", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            (admission if args.admission else project)(args.root),
            sort_keys=True,
            separators=(",", ":"),
        )
    )
