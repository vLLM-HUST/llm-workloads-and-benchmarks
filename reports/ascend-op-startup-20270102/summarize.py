"""Recompute the paired startup statistics using only the Python standard library."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from statistics import median

ARMS = (
    "base_manual",
    "prev_manual",
    "head_manual",
    "head_auto",
    "stock_auto",
    "once_auto",
)
PAIRS = (
    ("head_auto", "base_manual"),
    ("head_manual", "base_manual"),
    ("head_auto", "head_manual"),
    ("once_auto", "stock_auto"),
    # Secondary controls. In particular, a rebuilt library can differ from a system distribution.
    ("stock_auto", "head_auto"),
    ("head_manual", "prev_manual"),
)
BLOCKS = tuple(range(1, 13))
DRAWS = 20_000
SEED = 20270102


def group(records):
    """Require all six conditions within each block. Keep block zero out of every estimate."""
    grouped = {b: {} for b in (0, *BLOCKS)}
    for row in records:
        block, arm = row["block"], row["arm"]
        if block not in grouped or arm not in ARMS or arm in grouped[block]:
            raise ValueError("Unexpected or duplicate block/arm")
        if row["repeat"] != 50:
            raise ValueError("A process must complete 50 synchronized repeats")
        for key in (
            "launch_ns",
            "torch_ns",
            "extension_ns",
            "device_ns",
            "prepare_ns",
            "first_ns",
            "repeat_total_ns",
        ):
            if type(row[key]) is not int or row[key] <= 0:
                raise ValueError(f"Invalid {key} in {block}/{arm}")
        grouped[block][arm] = row
    positions = list(range(1, len(ARMS) + 1))
    for block, rows in grouped.items():
        if (
            set(rows) != set(ARMS)
            or sorted(r["position"] for r in rows.values()) != positions
        ):
            raise ValueError(f"Incomplete block {block}")
    for arm in ARMS:
        order = Counter(grouped[b][arm]["position"] for b in BLOCKS)
        if any(order[k] != 2 for k in positions):
            raise ValueError(f"Unbalanced process order for {arm}")
    return grouped


def durations(row):
    """Return process-level metrics in ns. The launch interval ends after the first synchronization."""
    torch, extension = row["torch_ns"], row["extension_ns"]
    device, prepare, first = row["device_ns"], row["prepare_ns"], row["first_ns"]
    other = row["launch_ns"] - (torch + extension + device + prepare + first)
    if other < 0:
        raise ValueError("Launch-to-ready time is shorter than the measured phases")
    return {
        "ready": row["launch_ns"],
        "extension": extension,
        "first": first,
        "extension_plus_first": extension + first,
        "repeat_mean": row["repeat_total_ns"] / row["repeat"],
        "torch": torch,
        "device": device,
        "prepare": prepare,
        "other_launch": other,
    }


def percentile(ordered, percent):
    """Linearly interpolate between adjacent observations at zero-based rank (N-1)*p."""
    i, fraction = divmod((len(ordered) - 1) * percent, 1000)
    left = ordered[i]
    if not fraction:
        return left
    return left + (ordered[i + 1] - left) * (fraction / 1000)


def ms(value):
    return round(value / 1_000_000, 9)


def compare(deltas, indices):
    # One element per block, including for repeat_mean. Do not resample individual device calls.
    estimates = sorted(median([deltas[i] for i in draw]) for draw in indices)
    return {
        "median_ms": ms(median(deltas)),
        "ci95_ms": [ms(percentile(estimates, p)) for p in (25, 975)],
        "negative_blocks": sum(d < 0 for d in deltas),
        "positive_blocks": sum(d > 0 for d in deltas),
        "block_deltas_ms": [ms(d) for d in deltas],
    }


def summarize(records):
    rows = group(records)
    values = {arm: [durations(rows[b][arm]) for b in BLOCKS] for arm in ARMS}
    metrics = tuple(values[ARMS[0]][0])
    rng = Random(SEED)
    population = range(len(BLOCKS))
    # Use the same draw of complete paired blocks for every comparison and every metric.
    indices = [rng.choices(population, k=len(BLOCKS)) for _ in range(DRAWS)]
    arms = {}
    for arm, samples in values.items():
        arms[arm] = {}
        for key in metrics:
            ordered = sorted(r[key] for r in samples)
            arms[arm][key] = {
                "median_ms": ms(median(ordered)),
                "iqr_ms": [ms(percentile(ordered, p)) for p in (250, 750)],
                "range_ms": [ms(ordered[0]), ms(ordered[-1])],
            }
    paired = {}
    for after, before in PAIRS:
        pairs = list(zip(values[after], values[before], strict=True))
        paired[after + "-" + before] = {
            key: compare([a[key] - b[key] for a, b in pairs], indices)
            for key in metrics
        }
    return {
        "blocks": list(BLOCKS),
        "excluded_warmup_block": 0,
        "repeats_per_process": 50,
        "bootstrap": {
            "draws": DRAWS,
            "seed": SEED,
            "interval": "paired block percentile 95%, linear interpolation",
        },
        "arms": arms,
        "paired": paired,
    }


def index_stats(records):
    """Summarize a separate instrumented build. These observations are outside the timing pairs."""
    if [row["block"] for row in records] != [0, *BLOCKS]:
        raise ValueError("Incomplete index timing series")
    summary = {}
    for key in ("default_ns", "wheel_ns", "duplicate_ns", "builtin_ns"):
        values = sorted(row[key] for row in records[1:])
        if not all(type(v) is int and v > 0 for v in values):
            raise ValueError("Invalid index traversal timing")
        summary[key.removesuffix("_ns")] = {
            "median_ms": ms(median(values)),
            "range_ms": [ms(values[0]), ms(values[-1])],
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", nargs="?", type=Path, default=Path(__file__).with_name("evidence.json")
    )
    parser.add_argument(
        "--output", type=Path, help="Write the recomputed JSON to a new file"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare every field with the archived statistics",
    )
    args = parser.parse_args()
    local = None
    if args.input.suffix == ".jsonl":
        if args.check:
            parser.error("--check requires an evidence document")
        records = [
            json.loads(line)
            for line in args.input.read_bytes().splitlines()
            if line.strip()
        ]
        expected = None
    else:
        doc = json.loads(args.input.read_bytes())
        records = doc["records"]
        expected = doc.get("statistics")
        if "local_index" in doc:
            local = index_stats(doc["local_index"]["records"])
            if args.check and local != doc["local_index"]["statistics"]:
                raise SystemExit("The local index statistics differ from the archive")
    results = summarize(records)
    if args.check and expected != results:
        raise SystemExit("The recomputed statistics differ from the archive")
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(results, f, indent=2, allow_nan=False)
            f.write("\n")
    print(
        "Times in ms. Paired median change (first named condition minus second) [95% interval]."
    )
    for pair, data in results["paired"].items():
        print(pair)
        for key in (
            "ready",
            "extension",
            "first",
            "extension_plus_first",
            "repeat_mean",
        ):
            row = data[key]
            lo, hi = row["ci95_ms"]
            print(f"  {key:<22} {row['median_ms']:+.6f} [{lo:+.6f}, {hi:+.6f}]")
    if local:
        print("Separate instrumentation, ms. Median [minimum, maximum].")
        for key, values in local.items():
            lo, hi = values["range_ms"]
            print(f"  {key:<22} {values['median_ms']:.6f} [{lo:.6f}, {hi:.6f}]")
    if args.check:
        print("All paired estimates, block differences and arm summaries match.")


if __name__ == "__main__":
    main()
