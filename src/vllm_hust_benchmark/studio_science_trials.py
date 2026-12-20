"""Verify science schedule hashes before recounting arrival pairs and simulated grants."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from .studio_science import canonical, check, read, verify
from .studio_mixed_arrivals import cross_pairs
from .studio_project_prefill import _trace_tasks


def summarize(rows, step, rate, changes=None):
    check(
        type(step) is int
        and step > 0
        and type(rate) is int
        and rate in (1, 2, 4, 8, 10, 20, 40)
    )
    times = [r["planned_ms"] for r in rows]
    flags = [(t, int(r["focus"])) for t, r in zip(times, rows)]
    mixed = sum(
        abs(t - u) < 1000 and f != g
        for i, (t, f) in enumerate(flags)
        for u, g in flags[:i]
    )
    result = dict(focus_pairs=mixed, length_pairs=None, long=None, trace_sha256=None)
    if all(r["audit_prompt_tokens"] is None for r in rows):
        return result
    events = [(r["planned_ms"], r["audit_prompt_tokens"]) for r in rows]
    check(all(type(n) is int and n > 0 for t, n in events))
    result.update(
        length_pairs=cross_pairs(events, step, 1000),
        long=sum(n > step for t, n in events),
    )
    if step == 256:
        tasks = [((t * rate + 999) // 1000, n) for t, n in events]
        traces = [_trace_tasks(tasks, cap) for cap in (0, 224)]
        if changes is not None:
            for i, row in enumerate(rows):
                key = row["source_index"]
                check(key not in changes)
                changes[key] = (
                    row["audit_prompt_tokens"],
                    traces[1]["done"][i] - traces[0]["done"][i],
                )
        result["trace_sha256"] = sha256(canonical(traces)).hexdigest()
    return result


def interaction(cluster, spread, count):
    check(cluster.keys() == spread.keys() and len(cluster) == count)
    pairs = []
    out = dict(
        short=0,
        both_sooner=0,
        cluster_only=0,
        spread_only=0,
        opposite=0,
        changed=0,
        sum_delta_steps=0,
    )
    for i in sorted(spread):
        n, a = cluster[i]
        m, b = spread[i]
        check(n == m)
        pairs.append([i, n, a, b])
        out["changed"] += int(a != b)
        out["opposite"] += int(min(a, b) < 0 < max(a, b))
        out["sum_delta_steps"] += a - b
        if n <= 256:
            out["short"] += 1
            if min(a, b) < 0:
                key = (
                    "both_sooner"
                    if max(a, b) < 0
                    else "cluster_only"
                    if a < 0
                    else "spread_only"
                )
                out[key] += 1
    return dict(out, pairs_sha256=sha256(canonical(pairs)).hexdigest())


def review(track, interval_ms, directory, step=256, rate=10, count=None, block=None):
    root = Path(directory)
    original = read(root / "manifest.json")
    extra = {}
    if count is None and block is None:
        manifest = verify(track, interval_ms, directory)
    else:
        from .studio_science_blocks import verify as verify_blocks

        manifest = verify_blocks(track, directory, count, block, interval_ms)
        extra = dict(changed_positions=manifest["changed_positions"], interaction=None)
    changes = {}
    check(read(root / "manifest.json") == original)
    plan = json.loads(original)
    check(sha256(canonical(plan["spec"])).hexdigest() == manifest["config_id"])
    arms = {}
    for name in ("cluster.jsonl", "spread.jsonl"):
        raw = read(root / name)
        check(sha256(raw).hexdigest() == plan["files"][name])
        changes[name] = {}
        arms[name] = summarize(
            list(map(json.loads, raw.splitlines())),
            step,
            rate,
            changes[name] if extra else None,
        )
    if extra and any(changes.values()):
        extra["interaction"] = interaction(
            changes["cluster.jsonl"], changes["spread.jsonl"], count
        )
    return dict(
        config_id=manifest["config_id"],
        step=step,
        rate=rate,
        arms=arms,
        executed=False,
        **extra,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("track", choices=("gold", "revision", "olympiad", "research"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--interval-ms", type=int, default=100)
    parser.add_argument("--count", type=int)
    parser.add_argument("--block", type=int)
    parser.add_argument("--step", type=int, default=256)
    parser.add_argument("--rate", type=int, default=10)
    print(json.dumps(review(**vars(parser.parse_args())), sort_keys=True))
