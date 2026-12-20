"""Independently compare two offline Studio plans. No submission or model access."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from .studio_plan import LIMIT, REQUESTS, canonical, decode, inspect, read, require

WIDTHS = (10, 100, 1000, 10000)


def signature(row):
    return sha256(
        canonical({k: v for k, v in row.items() if k != "arrival_ms"})
    ).hexdigest()


def evidence(rows, width):
    indexed = {}
    groups = defaultdict(list)
    times = []
    sizes = []
    for r in rows:
        ids = r["prompt_token_ids"]
        key = r["id"]
        require(key not in indexed)
        indexed[key] = signature(r)
        times.append(r["arrival_ms"])
        sizes.append(len(ids))
        if len(ids) >= width:
            front = ids[:width]
            media = r.get("image") if 151655 in front else None
            groups[sha256(canonical([front, media])).hexdigest()].append(
                (key, times[-1])
            )
    gaps = {}
    for visits in groups.values():
        for (x, t), (y, u) in zip(visits, visits[1:]):
            gaps[x, y] = u - t
    return indexed, times, sizes, gaps


def windows(times, sizes, width):
    cumulative = [0]
    for n in sizes:
        cumulative.append(cumulative[-1] + n)
    ends = sorted(set(times) | {x + width for x in times})
    return [
        cumulative[bisect_right(times, t)] - cumulative[bisect_right(times, t - width)]
        for t in ends
    ]


def compare(near, far, width, rule):
    require(len(near) == len(far) > 0)
    a, t, x, first = evidence(near, width)
    b, u, y, second = evidence(far, width)
    require(a == b and t == u == sorted(t) and first and first.keys() == second.keys())
    require(
        all(
            (left["source"], left["max_tokens"]) == (r["source"], r["max_tokens"])
            for left, r in zip(near, far)
        )
    )
    delta = sum(second.values()) - sum(first.values())
    require(
        type(rule["min_shift_ms"]) is int
        and rule["min_shift_ms"] >= 1
        and delta >= rule["min_shift_ms"] * len(first)
    )
    peaks = [[], []]
    aligned = []
    for w in WIDTHS:
        one, two = windows(t, x, w), windows(t, y, w)
        peaks[0].append(max(one))
        peaks[1].append(max(two))
        aligned.append(max(abs(i - j) for i, j in zip(one, two)))
    peak = max(abs(i - j) for i, j in zip(*peaks))
    cap = rule.get("max_aligned_delta", 10**9)
    require(
        type(rule["max_peak_delta"]) is type(cap) is int
        and peak <= rule["max_peak_delta"]
        and max(aligned) <= cap
    )
    result = dict(
        windows_ms=list(WIDTHS),
        total_input=sum(x),
        max_aligned_deltas=aligned,
        max_slot_delta=max(abs(i - j) for i, j in zip(x, y)),
        peak_delta=peak,
        mean_shift_ms=delta / len(first),
        revisits=len(first),
        moved_slots=sum(left["id"] != r["id"] for left, r in zip(near, far)),
    )
    for arm, values, profile in zip(("near", "far"), (first, second), peaks):
        result[arm] = dict(
            gaps_ms=sorted(values.values()),
            mean_ms=sum(values.values()) / len(values),
            peaks=profile,
        )
    return result


def check_arm(payload, spec, receipt):
    mix = spec["mix"]
    rule = mix["spacing"]
    require(
        set(rule) - {"max_aligned_delta"} == {"arm", "min_shift_ms", "max_peak_delta"}
        and rule["arm"] in ("near", "far")
        and all(
            type(v) is int and 0 <= v <= 10**9 for k, v in rule.items() if k != "arm"
        )
        and rule["min_shift_ms"] > 0
    )
    rows = [decode(line) for line in payload.splitlines()]
    _, times, sizes, gaps = evidence(rows, mix["sharing"]["tokens"])
    claim = receipt["sharing"]["spacing"]
    require(
        gaps and claim["status"] == "selected" and claim["windows_ms"] == list(WIDTHS)
    )
    summary = claim[rule["arm"]]
    require(
        sorted(summary["gaps_ms"]) == sorted(gaps.values())
        and summary["mean_ms"] == sum(gaps.values()) / len(gaps)
    )
    require(summary["peaks"] == [max(windows(times, sizes, w)) for w in WIDTHS])
    return dict(arm=rule["arm"], mean_ms=summary["mean_ms"], paired_review=False)


def between(rows, width):
    """Count arrivals strictly inside each revisit interval, excluding both boundary cohorts."""
    _, times, sizes, edges = evidence(rows, width)
    cumulative = [0]
    for n in sizes:
        cumulative.append(cumulative[-1] + n)
    at = {r["id"]: r["arrival_ms"] for r in rows}
    visits = []
    for left, right in sorted(edges):
        lo = bisect_right(times, at[left])
        hi = max(lo, bisect_left(times, at[right]))
        visits.append(
            dict(
                gap_ms=edges[left, right],
                requests=hi - lo,
                input_tokens=cumulative[hi] - cumulative[lo],
            )
        )
    return visits


def inspect_pair(root):
    configs = []
    plans = []
    proofs = []
    identities = {}
    for arm in ("near", "far"):
        folder = root / arm
        receipt = decode(read(root / (arm + ".json"), 65536))
        audit = inspect(folder, receipt)
        raw = read(folder / "manifest.json", 131072)
        require(sha256(raw).hexdigest() == receipt["manifest_sha256"])
        manifest = decode(raw)
        payload = read(folder / REQUESTS, LIMIT)
        require(sha256(payload).hexdigest() == manifest["files_sha256"][REQUESTS])
        spec = manifest["spec"]
        require(spec["mix"]["spacing"].pop("arm") == arm)
        configs.append(canonical(spec))
        plans.append([decode(line) for line in payload.splitlines()])
        proofs.append(receipt["sharing"]["spacing"])
        identities[arm] = dict(
            config_id=audit["config_id"],
            manifest_sha256=audit["manifest_sha256"],
            file_sha256=sha256(payload).hexdigest(),
        )
    require(configs[0] == configs[1] and canonical(proofs[0]) == canonical(proofs[1]))
    rule = spec["mix"]["spacing"]
    require(set(rule) - {"max_aligned_delta"} == {"min_shift_ms", "max_peak_delta"})
    width = spec["mix"]["sharing"]["tokens"]
    result = compare(*plans, width, rule)
    proof = proofs[0]
    require(proof["status"] == "selected")
    for k, v in result.items():
        actual = proof[k]
        if k in ("near", "far"):
            actual = dict(actual, gaps_ms=sorted(actual["gaps_ms"]))
        require(canonical(v) == canonical(actual))
    inside = {k: between(r, width) for k, r in zip(("near", "far"), plans)}
    for arm, visits in inside.items():
        sums = {k: sum(r[k] for r in visits) for k in ("requests", "input_tokens")}
        require(canonical(sums) == canonical(proof["between"][arm]))
    return dict(
        intervening=inside,
        intervening_changed=any(
            (x["requests"], x["input_tokens"]) != (y["requests"], y["input_tokens"])
            for x, y in zip(inside["near"], inside["far"], strict=True)
        ),
        schema="studio-spacing-review/v1",
        stage="planned_inputs_only",
        requests=len(plans[0]),
        prefix_tokens=width,
        arms=identities,
        checks=result,
        search_verified=False,
        ranking_eligible=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        report = inspect_pair(args.directory.resolve())
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        ArithmeticError,
        RecursionError,
    ):
        parser.error(
            "The two plans do not establish the requested controlled contrast."
        )
    print(json.dumps(report, sort_keys=True, allow_nan=False))
