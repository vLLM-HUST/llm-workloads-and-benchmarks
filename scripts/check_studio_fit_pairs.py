"""Count mixed SWE client intervals and start proximity in the published normal-return scope."""

from bisect import bisect_left, bisect_right
import csv
import gzip
from hashlib import sha256
import io
import json
from math import isfinite
from pathlib import Path
import sys

from check_studio_swe_windows import ARMS, REPORT, REV, published, require


def count(events, step):
    long = [(a, b) for a, b, n in events if n > step]
    short = [(a, b) for a, b, n in events if n <= step]
    starts = sorted(a for a, b in long)
    ends = sorted(b for a, b in long)
    shared = sum(bisect_left(starts, b) - bisect_right(ends, a) for a, b in short)
    near = sum(
        bisect_left(starts, a + 1) - bisect_right(starts, a - 1) for a, b in short
    )
    # All observed durations exceed one second in these pinned records.
    require(all(b - a > 1 for a, b, n in events))
    require(near <= shared)
    prior = sum(bisect_left(starts, a) - bisect_right(ends, a) for a, b in short)
    return dict(
        long=len(long),
        short=len(short),
        near=near,
        overlap=shared,
        already_open=prior,
        overlap_not_near=shared - near,
    )


def audit(root):
    name = "data/normal-client-returns.csv.gz"
    payload = published(root, name)
    records = list(csv.DictReader(io.StringIO(gzip.decompress(payload).decode())))
    require(len(records) == 12814 and {r["arm"] for r in records} == set(ARMS))
    groups = {}
    for arm in ARMS:
        events = []
        for row in records:
            if row["arm"] != arm:
                continue
            a, b, n = float(row["start"]), float(row["t"]), int(row["input"])
            require(
                isfinite(a)
                and isfinite(b)
                and 0 <= a < b <= 3600
                and n > 0
                and b - a == float(row["latency"])
            )
            events.append((a, b, n))
        groups[arm] = {str(s): count(events, s) for s in (256, 512, 4096)}
    return dict(
        source=REPORT + name,
        revision=REV,
        sha256=sha256(payload).hexdigest(),
        arms=groups,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True))
