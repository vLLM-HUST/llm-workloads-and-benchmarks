"""Reconstruct normal client deliveries by deadline and bound unresolved outcomes."""

from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import sys

from check_studio_swe_windows import ARMS, REPORT, REV, published, require


def bounds(values, pending, percent):
    """Linear interpolation at (N-1)*p. Unknown nonnegative latencies have no known ceiling."""
    require(
        type(pending) is int
        and pending >= 0
        and type(percent) is int
        and 0 < percent < 100
        and values
    )
    lower, frac = divmod((len(values) + pending - 1) * percent, 100)
    upper = lower + int(frac > 0)

    def interp(offset):
        def at(i):
            return 0 if i < offset else values[i - offset]

        if upper - offset >= len(values):
            return None
        return ((100 - frac) * at(lower) + frac * at(upper)) / 100

    return [interp(pending), interp(0)]


def export(root):
    evidence = {}

    def load(name):
        blob = published(root, name)
        evidence[REPORT + name] = sha256(blob).hexdigest()
        return blob

    manifest = json.loads(load("manifest.json"))
    report = json.loads(load("report.json"))
    require(not report["quality_gate"] and not report["complete_batch_makespan_claim"])
    raw = load("data/normal-client-returns.csv.gz")
    require(
        all(
            manifest[k] == evidence[REPORT + k]
            for k in ("report.json", "data/normal-client-returns.csv.gz")
        )
    )
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(raw).decode())))
    require(len(rows) == 12814 and {r["arm"] for r in rows} == set(ARMS))
    arms = {}
    for arm in ARMS:
        meta = report["full_window"][arm]
        boundary = report["client_boundary"][arm]
        require(boundary["errors"] == 0 and meta["phase_seconds"] == "0-3600")
        pending = boundary["pending"]
        bins = defaultdict(lambda: [0, 0])
        values = []
        for row in rows:
            if row["arm"] != arm:
                continue
            start, end, lat = map(float, (row["start"], row["t"], row["latency"]))
            tokens = int(row["output"])
            require(
                0 <= start < end < 3600
                and 0 < lat < 3600
                and math.isclose(end - start, lat, abs_tol=1e-7)
                and tokens >= 0
            )
            values.append(lat)
            cell = bins[math.ceil(lat)]
            cell[0] += 1
            cell[1] += tokens
        values.sort()
        require(math.isclose(len(values) / 3600, meta["client_returns_per_s"]))
        require(
            math.isclose(
                sum(v[1] for v in bins.values()) / 3600,
                meta["client_output_tokens_per_s"],
            )
        )
        quantiles = {}
        for percent in (50, 90, 95, 99):
            completed = bounds(values, 0, percent)[0]
            if percent != 90:
                require(math.isclose(completed, meta[f"p{percent}_latency_s"]))
            quantiles[str(percent)] = dict(
                returned=completed, all_bounds=bounds(values, pending, percent)
            )
        arms[arm] = dict(
            returned=len(values),
            pending=pending,
            quantiles=quantiles,
            bins=[[k, *bins[k]] for k in sorted(bins)],
        )
    return dict(arms=arms, files=evidence, revision=REV, cohort=report["cohort"])


if __name__ == "__main__":
    print(json.dumps(export(Path(sys.argv[1])), sort_keys=True, separators=(",", ":")))
