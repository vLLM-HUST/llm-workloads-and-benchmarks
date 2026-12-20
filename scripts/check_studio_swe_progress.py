"""Reconstruct SWE program progress from normal client returns in one fixed hour."""

import csv
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import median
import sys

from check_studio_swe_windows import ARMS, REPORT, REV, published, require


def trajectory(rows):
    records = sorted(
        (
            float(r["start"]),
            float(r["t"]),
            float(r["latency"]),
            int(r["input"]),
            int(r["output"]),
        )
        for r in rows
    )
    calls = gaps = 0.0
    generated = 0
    previous = None
    result = []
    for start, end, latency, inputs, outputs in records:
        require(0 <= start < end < 3600 and inputs > 0 and outputs >= 0)
        require(
            latency > 0 and math.isclose(end - start, latency, abs_tol=1e-8, rel_tol=0)
        )
        if previous is not None:
            require(start >= previous)
            gaps += start - previous
        calls += latency
        generated += outputs
        require(
            math.isclose(records[0][0] + calls + gaps, end, abs_tol=1e-8, rel_tol=0)
        )
        result.append(
            (
                end,
                inputs,
                outputs,
                latency,
                calls,
                gaps,
                records[0][0],
                inputs - records[0][3],
                generated,
            )
        )
        previous = end
    return result


def milestone(programs, k):
    reached = [p[k - 1] for p in programs if len(p) >= k]
    missing = len(programs) - len(reached)
    capped = (sum(r[0] for r in reached) + 3600 * missing) / len(programs)
    row = dict(reached=len(reached), unreached=missing, capped_mean_s=round(capped, 6))
    if not reached:
        return dict(row, observed=None)

    def avg(i):
        return round(sum(r[i] for r in reached) / len(reached), 6)

    def mid(i):
        return round(median(r[i] for r in reached), 6)

    ordered = sorted(r[3] for r in reached)
    i, fraction = divmod(95 * (len(ordered) - 1), 100)
    tail = ordered[i] + fraction / 100 * (
        ordered[min(i + 1, len(ordered) - 1)] - ordered[i]
    )
    return dict(
        row,
        observed=dict(
            return_mean_s=avg(0),
            latency_p95_s=round(tail, 6),
            cumulative_output=sum(r[8] for r in reached),
            input_median=mid(1),
            output_median=mid(2),
            latency_median_s=mid(3),
            cumulative_client_mean_s=avg(4),
            cumulative_gap_mean_s=avg(5),
            initial_mean_s=avg(6),
            input_growth_median=mid(7),
        ),
    )


def export(root):
    name = "data/normal-client-returns.csv.gz"
    raw = published(root, name)
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(raw).decode())))
    require(len(rows) == 12814 and {r["arm"] for r in rows} == set(ARMS))
    groups = {}
    for arm in ARMS:
        by_id = {}
        for r in rows:
            if r["arm"] == arm:
                by_id.setdefault(r["program"], []).append(r)
        require(set(by_id) == {f"task-{i:03d}" for i in range(128)})
        groups[arm] = [trajectory(v) for v in by_id.values()]
    last = max(len(p) for group in groups.values() for p in group)
    return dict(
        revision=REV,
        files={REPORT + name: sha256(raw).hexdigest()},
        programs_per_arm=128,
        steps=[
            {arm: milestone(group, k) for arm, group in groups.items()}
            for k in range(1, last + 1)
        ],
    )


if __name__ == "__main__":
    print(json.dumps(export(Path(sys.argv[1])), sort_keys=True, separators=(",", ":")))
