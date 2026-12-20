"""Pair adjacent SWE normal returns and compare same-arm contemporaneous peers."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

from check_studio_swe_progress import trajectory
from check_studio_swe_windows import ARMS, REPORT, REV, published, require


def reference(row, nearby):
    # Equal weight per other program even if it returned multiple times in the window.
    by_id = defaultdict(list)
    for peer in nearby:
        if peer[1] != row[1] and abs(peer[3] - row[3]) <= 8:
            by_id[peer[1]].append(peer[4])
    if len(by_id) >= 3:
        return median(median(values) for values in by_id.values())


def summarize(rows):
    matched = [r for r in rows if r[3] is not None]

    def stats(items, index):
        if not items:
            return None
        values = [r[index] for r in items]
        return dict(
            median_s=round(median(values), 6),
            slower=sum(x > 0 for x in values),
            faster=sum(x < 0 for x in values),
            tied=values.count(0),
        )

    by_id = defaultdict(list)
    for r in matched:
        by_id[r[0]].append(r[3])
    return dict(
        n=len(rows),
        programs=len({r[0] for r in rows}),
        raw=stats(rows, 2),
        growth_median=median(r[1] for r in rows) if rows else None,
        matched=len(matched),
        matched_programs=len(by_id),
        unmatched=len(rows) - len(matched),
        matched_raw=stats(matched, 2),
        adjusted=stats(matched, 3),
        program_median_s=round(median(median(v) for v in by_id.values()), 6)
        if by_id
        else None,
        slower_to_faster=sum(r[2] > 0 > r[3] for r in matched),
        faster_to_slower=sum(r[2] < 0 < r[3] for r in matched),
    )


def analyze(rows):
    programs = defaultdict(list)
    for r in rows:
        programs[r["program"]].append(r)
    require(set(programs) == {f"task-{i:03d}" for i in range(128)})
    records = []
    for key, entries in programs.items():
        trajectory(entries)
        records.extend(
            (
                float(r["start"]),
                key,
                int(r["input"]),
                int(r["output"]),
                float(r["latency"]),
            )
            for r in entries
        )
    records.sort()
    times = [r[0] for r in records]
    results = {}
    for window in (5, 10, 30):
        previous = {}
        pairs = []
        for row in records:
            start, key, inputs, outputs, elapsed = row
            nearby = records[
                bisect_left(times, start - window) : bisect_right(times, start + window)
            ]
            ref = reference(row, nearby)
            if key in previous:
                last, base = previous[key]
                growth = inputs - last[2]
                require(growth > 0)
                delta = elapsed - last[4]
                adjusted = None if base is None or ref is None else delta - (ref - base)
                pairs.append((key, growth, delta, adjusted, abs(outputs - last[3])))
            previous[key] = row, ref
        for tolerance in (0, 8, 32):
            cohort = [r for r in pairs if r[4] <= tolerance]
            results[f"{window}/{tolerance}"] = dict(
                adjacent=len(pairs),
                all=summarize(cohort),
                below_1024=summarize([r for r in cohort if r[1] < 1024]),
                at_least_1024=summarize([r for r in cohort if r[1] >= 1024]),
            )
    return results


def export(root):
    name = "data/normal-client-returns.csv.gz"
    raw = published(root, name)
    rows = list(csv.DictReader(gzip.decompress(raw).decode().splitlines()))
    require(len(rows) == 12814 and {r["arm"] for r in rows} == set(ARMS))
    return dict(
        schema="studio-swe-growth/1",
        revision=REV,
        files={REPORT + name: sha256(raw).hexdigest()},
        arms={arm: analyze([r for r in rows if r["arm"] == arm]) for arm in ARMS},
    )


if __name__ == "__main__":
    print(
        json.dumps(
            export(Path(sys.argv[1])),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
