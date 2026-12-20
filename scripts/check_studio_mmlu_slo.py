"""Independently tabulate client eligibility from the 12 public C200 archives."""

import json
from pathlib import Path
import sys

from check_studio_mmlu_request_times import extract
from check_studio_mmlu_switches import audit, check


def qualify(rows, ttft_ms, tpot_ms):
    check(type(ttft_ms) is int and type(tpot_ms) is int and min(ttft_ms, tpot_ms) > 0)
    first = set()
    decode = set()
    for i, (_, t, e) in enumerate(rows):
        check(0 < t < e)
        if t * 1000 <= ttft_ms:
            first.add(i)
        if (e - t) * 1000 <= 255 * tpot_ms:
            decode.add(i)
    return first, decode


def review(root):
    timings = extract(root)
    evidence = audit(root)
    result = {}
    for key, study in evidence["studies"].items():
        grid = {}
        for a in (15000, 30000, 45000, 55000, 60000, 65000):
            for b in (20, 25, 30, 32, 34, 35, 40):
                pairs = []
                for pair in study["pairs"]:
                    closed, opened = [
                        qualify(timings["runs"][pair[side]["run"]], a, b)
                        for side in ("off", "on")
                    ]
                    x, y = [f & d for f, d in (closed, opened)]
                    pairs.append(
                        dict(
                            off=len(x),
                            on=len(y),
                            gained=len(y - x),
                            lost=len(x - y),
                            both=len(x & y),
                            neither=200 - len(x | y),
                            marginal=[[len(f), len(d)] for f, d in (closed, opened)],
                        )
                    )
                grid[f"{a}/{b}"] = pairs
        result[key] = grid
    return dict(
        revision=evidence["revision"],
        input_sha256=timings["input_sha256"],
        results=result,
    )


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1])), sort_keys=True, separators=(",", ":")))
