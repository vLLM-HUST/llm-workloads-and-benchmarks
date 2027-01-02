"""Offline audit of the two-arm vendor-index follow-up. Python 3.10+."""

import argparse
import hashlib
import json
from math import isfinite
from pathlib import Path
from random import Random
import re
from statistics import median

ROOT = Path(__file__).resolve().parent
NAMES = ("paired.jsonl", "vendors.jsonl", "stock.json", "once.json")
ARMS = ("stock", "once")
DRAWS, SEED, N = 20_000, 20270102, 12
# For the new run only, the historical runner label 'once' means cached JSON + replay.
SCENARIOS = {
    "system": ("W", "DWD"),
    "forward": ("A", "ABWAB"),
    "reverse": ("B", "BAWBA"),
    "explicit": ("E", "EAB"),
    "mixed": ("B", "BEAB"),
    "wheel_first": ("W", "WAB"),
    "missing": ("W", "MWAB"),
    "retry": ("W", "MWMAB"),
    "alias": ("E", "EAB"),
}
BUILTINS = "ops_math ops_nn ops_cv ops_transformer ops_oam ops_legacy".split()


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def is_digest(value):
    return bool(re.fullmatch(r"[0-9a-f]{64}", value))


def restore(name, records):
    if name.endswith(".jsonl"):
        return "".join(json.dumps(r, allow_nan=False) + "\n" for r in records).encode()
    return (json.dumps(records, indent=2, allow_nan=False) + "\n").encode()


def read_files(folder=None):
    if folder:
        return {name: (folder / name).read_bytes() for name in NAMES}
    archive = json.loads((ROOT / "measurements.json").read_bytes())
    files = {}
    for name in NAMES:
        part = archive[name]
        files[name] = restore(name, part["records"])
        check(
            sha(files[name]) == part["sha256"], "Source checksum mismatch for " + name
        )
    return files


def parse(name, data):
    if name.endswith(".jsonl"):
        return [json.loads(line) for line in data.splitlines()]
    return json.loads(data)


def percentile(ordered, q):
    i, fraction = divmod((len(ordered) - 1) * q, 1000)
    left = ordered[i]
    return left + (ordered[i + 1] - left) * (fraction / 1000) if fraction else left


def ms(value):
    return round(value / 1_000_000, 9)


def timing(rows):
    check(len(rows) == 2 * (N + 1), "Expected one warm-up and twelve pairs")
    records = {k: [] for k in ARMS}
    runtimes = {}
    reference = rows[0]
    for i, r in enumerate(rows):
        b, j = divmod(i, 2)
        arm = ARMS[1 - j if b and b % 2 == 0 else j]
        check(
            (r["block"], r["position"], r["arm"]) == (b, j + 1, arm + "_auto"),
            "Incorrect block, arm or order",
        )
        check(
            r["repeat"] == 50
            and all(
                type(r[k + "_ns"]) is int and r[k + "_ns"] > 0
                for k in (
                    "torch",
                    "device",
                    "extension",
                    "prepare",
                    "first",
                    "launch",
                    "repeat_total",
                )
            ),
            "Invalid timing",
        )
        check(
            is_digest(r["runtime"])
            and runtimes.setdefault(arm, r["runtime"]) == r["runtime"],
            "Runtime mismatch",
        )
        check(
            is_digest(r["inputs"])
            and len(r["outputs"]) == len(r["errors"]) == 3
            and all(is_digest(s) for s in r["outputs"])
            and all(isfinite(x) and x >= 0 for x in r["errors"]),
            "Malformed tensors",
        )
        check(
            all(r[k] == reference[k] for k in ("inputs", "outputs", "errors")),
            "Paired result mismatch",
        )
        v = {
            k: r[k + "_ns"]
            for k in ("torch", "extension", "device", "prepare", "first")
        }
        other = r["launch_ns"] - sum(v.values())
        check(other >= 0, "Inconsistent phase times")
        if b:
            records[arm].append(
                dict(
                    ready=r["launch_ns"],
                    **v,
                    extension_plus_first=v["extension"] + v["first"],
                    other_launch=other,
                    repeat_mean=r["repeat_total_ns"] / 50,
                )
            )
    check(len(set(runtimes.values())) == 2, "Expected different build digests")
    rng = Random(SEED)
    draws = [rng.choices(range(N), k=N) for _ in range(DRAWS)]
    summary = {}
    for metric in records["stock"][0]:
        before, after = ([row[metric] for row in records[k]] for k in ARMS)
        delta = [y - x for x, y in zip(before, after, strict=True)]
        estimates = sorted(median([delta[i] for i in draw]) for draw in draws)
        summary[metric] = dict(
            stock_ms=ms(median(before)),
            replay_ms=ms(median(after)),
            delta_ms=ms(median(delta)),
            ci95_ms=[ms(percentile(estimates, q)) for q in (25, 975)],
            negative=sum(d < 0 for d in delta),
            positive=sum(d > 0 for d in delta),
            block_delta_ms=[ms(d) for d in delta],
        )
    return dict(
        runtime_sha256=runtimes,
        inputs=reference["inputs"],
        outputs=reference["outputs"],
        max_abs=reference["errors"],
        pairs=N,
        excluded_block=0,
        repeat=50,
        bootstrap=dict(draws=DRAWS, seed=SEED),
        metrics=summary,
    )


def collision(rows, timed):
    results = {}
    symbols = {"aclnnAddRmsNormBias", "aclnnAddRmsNormBiasGetWorkspaceSize"}
    for r in rows:
        arm, case = r["build"], r["case"]
        winner, order = SCENARIOS[case]
        check(
            arm in ARMS and r["runtime"] == timed["runtime_sha256"][arm],
            "Vendor probe runtime mismatch",
        )
        check(
            r["outputs"] == timed["outputs"]
            and r["expected"] == winner
            and r["kernel"] == [winner]
            and set(r["api"]) == symbols
            and all(v == [winner, winner] for v in r["api"].values()),
            "Incorrect winner",
        )
        visits = []
        for vendor in order:
            if arm == "stock" or vendor == "M" or vendor not in visits:
                visits.append(vendor)
        check(
            r["attempts"] == visits + BUILTINS
            and r["indexes"] == [v for v in visits if v != "M"] + BUILTINS,
            "Incorrect index reads",
        )
        row = results.setdefault(case, dict(winner=winner))
        check(arm not in row, "Duplicate vendor trial")
        row[arm] = "".join(visits)
    check(
        set(results) == set(SCENARIOS) and len(rows) == len(ARMS) * len(SCENARIOS),
        "Incomplete vendor matrix",
    )
    return results


def precision(stock, replay):
    check(stock == replay, "Precision probes differ")
    shapes = [(1, 8), (1000, 128), (128, 7168), (1000, 15000)]
    targets = [
        ("torch." + ty, shape, tol)
        for ty, tol in (
            ("float32", 2**-12),
            ("float16", 0.0010986328125),
            ("bfloat16", 0.0079345703125),
        )
        for shape in shapes + ([(77, 3000)] if ty == "float16" else [])
    ]
    check(
        [(r["dtype"], tuple(r["shape"]), r["tolerance"]) for r in stock] == targets,
        "Incorrect sweep",
    )
    stats = {}
    for case in stock:
        check(
            len(case["inputs"]) == 4 and all(is_digest(v) for v in case["inputs"]),
            "Malformed input hash",
        )
        outputs = case["outputs"]
        check(
            set(outputs) == {"y", "rstd", "residual"}
            and all(is_digest(v["sha256"]) for v in outputs.values()),
            "Malformed output",
        )
        check(
            outputs["rstd"]["failures"] == outputs["residual"]["failures"] == 0
            and outputs["y"]["failures"] == case["kernel_round"]["failures"],
            "Reference inconsistency",
        )
        bucket = stats.setdefault(
            case["dtype"],
            dict(cases=0, elements=0, single_round=0, kernel_round=0, reported_rstd=0),
        )
        bucket["cases"] += 1
        bucket["elements"] += case["shape"][0] * case["shape"][1]
        for ref in ("single_round", "kernel_round", "reported_rstd"):
            bucket[ref] += case[ref]["failures"]
    return dict(cases=len(stock), matching_outputs=3 * len(stock), dtype=stats)


def summarize(files):
    timed = timing(parse(NAMES[0], files[NAMES[0]]))
    vendors = collision(parse(NAMES[1], files[NAMES[1]]), timed)
    return dict(
        timing=timed,
        vendors=vendors,
        precision=precision(*(json.loads(files[name]) for name in NAMES[2:])),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare with summary.json")
    mode.add_argument("--raw", type=Path, help="summarize four files from a new run")
    mode.add_argument(
        "--extract",
        type=Path,
        help="restore the four original files into a new directory",
    )
    a = parser.parse_args()
    files = read_files(a.raw)
    report = summarize(files)
    if a.check:
        check(
            report == json.loads((ROOT / "summary.json").read_bytes()),
            "Statistics differ",
        )
        print("Verified 12 pairs, 18 vendor trials and 13 paired precision cases.")
    elif a.extract:
        a.extract.mkdir()
        for name, data in files.items():
            (a.extract / name).write_bytes(data)
            check((a.extract / name).read_bytes() == data, "Failed to extract " + name)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
