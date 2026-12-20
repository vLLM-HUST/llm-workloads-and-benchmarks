"""Replay all fixed-population width and surge-threshold combinations independently."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from check_studio_traffic_trials import PINS, OBJECTIVES, exposures, require

WIDTHS = [30000, 60000, 120000]
PROFILES = {"ascend", "admission", "replicas", "cuda", "stateaxis"}
TARGETS = {"ttft", "tpot", "tail", "throughput", "memory", "cost"}


def expected_orders(block, profile, width, target, evidence):
    counts, mixed, admission = evidence
    can_run = profile in {"ascend", "admission", "replicas"} and not any(
        (x or 0) + (y or 0) > 32768 for _, x, y, _ in block
    )
    text = all(x is not None and not image for _, x, _, image in block)
    rows = []
    for ratio in (1.5, 2, 2.5):
        possible = {}
        # A peak-to-trough ratio alone cannot qualify an unverified controller.
        if can_run and text and mixed:
            possible["muxpd"] = mixed
        if can_run and text and profile == "admission" and admission:
            possible["prefill-admission"] = admission
        order = sorted(
            (OBJECTIVES[k].split().index(target), -support, k)
            for k, support in possible.items()
            if target in OBJECTIVES[k].split()
        )
        rows.append(dict(ratio=ratio, top=[v[2] for v in order]))
    return dict(
        width_ms=width,
        nominal=width == 60000,
        nonempty=len(counts),
        minimum=min(counts),
        maximum=max(counts),
        margin_at_two=max(counts) - 2 * min(counts),
        supported=mixed,
        admission=admission,
        thresholds=rows,
    )


def verify_flags(phase, original, checks):
    orders = [tuple(c["top"]) for w in checks for c in w["thresholds"]]
    firsts = [v[:1] for v in orders]
    state = "empty"
    if any(orders):
        state = (
            "same_order"
            if len(set(orders)) == 1
            else "same_first"
            if len(set(firsts)) == 1
            else "sensitive"
        )
    require(phase["state"] == state and phase["original"] == original)
    change = None
    if state == "sensitive":
        change = (
            "replacement"
            if () not in firsts
            else "mixed"
            if len(set(firsts)) > 2
            else "presence"
        )
    require(phase["change_kind"] == change)
    require(phase["first"] == (orders[0][0] if state.startswith("same") else None))
    require(phase["common"] == sorted(set.intersection(*map(set, orders))))
    require(phase["boundary_change"] is (tuple(original) != orders[4]))
    require(phase["window_change"] is (len(set(firsts[1::3])) > 1))
    require(
        phase["threshold_change"]
        is any(len(set(firsts[i : i + 3])) > 1 for i in (0, 3, 6))
    )


def run(root, matrix):
    raw = (root / "summary.json").read_bytes()
    require(
        sha256(raw).hexdigest()
        == "d933c75d9f67145a106c0a637e9d26781ca661caf97e151ba2aca8dc679e8194"
    )
    old = json.loads(raw)
    payload = matrix.read_bytes()
    actual = json.loads(payload)
    require(actual.keys() == PINS.keys())
    counts = Counter()
    for source, pin in PINS.items():
        raw = (root / (source + ".json")).read_bytes()
        require(sha256(raw).hexdigest() == pin and set(actual[source]) == PROFILES)
        rows = json.loads(raw)
        w = WIDTHS[-1]
        if source == "AZURE_LMM_2025":
            left, end = 1728993660000, 1728997260000
            first, stop = -(-left // w), end // w
        else:
            first = min(r[0] // w for r in rows) + 1
            stop = max(r[0] // w for r in rows)
        length = (stop - first) // 2
        for i in (0, 1):
            start = (first + i * length) * w
            block = [r for r in rows if start <= r[0] < start + length * w]
            facts = {}
            for width in WIDTHS:
                window_counts = list(Counter(r[0] // width for r in block).values())
                for step in (256, 4096):
                    facts[width, step] = (
                        window_counts,
                        exposures(block, width, step, step)["supported"],
                        exposures(block, width, step, 224)["supported"],
                    )
            for profile in PROFILES:
                require(set(actual[source][profile]) == TARGETS)
                (prior,) = [
                    r
                    for r in old[source]["records"]
                    if r["width"] == 60000 and r["profile"] == profile
                ]
                for target, result in actual[source][profile].items():
                    require(
                        result["state"] == "ready"
                        and result["widths"] == WIDTHS
                        and len(result["phases"]) == 2
                    )
                    require(
                        result["retained_rows"]
                        == sum(p["rows"] for p in result["phases"])
                        and result["excluded_rows"]
                        == len(rows) - result["retained_rows"]
                    )
                    phase = result["phases"][i]
                    require(phase["rows"] == len(block))
                    checks = []
                    for width in WIDTHS:
                        r = expected_orders(
                            block,
                            profile,
                            width,
                            target,
                            facts[width, 256 if profile == "admission" else 4096],
                        )
                        checks.append(dict(r, windows=length * w // width))
                    require(checks == phase["checks"])
                    verify_flags(phase, prior["trials"][target][i], checks)
                    counts[phase["state"]] += 1
    return dict(
        phase_targets=sum(counts.values()),
        scenarios=sum(counts.values()) * 9,
        states=counts,
        matrix_sha256=sha256(payload).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public", type=Path)
    parser.add_argument("matrix", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.public, args.matrix), sort_keys=True))
