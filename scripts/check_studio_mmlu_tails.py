"""Rebuild C200 slow groups from pinned archives using order statistics and sets."""

import json
from pathlib import Path
import sys

from check_studio_mmlu_request_times import extract
from check_studio_mmlu_switches import audit, check


def group(values, size):
    check(type(size) is int and 0 < size <= len(values))
    cutoff = sorted(values, reverse=True)[size - 1]
    return cutoff, {i for i, v in enumerate(values) if v >= cutoff}


def review(root):
    data = extract(root)
    info = audit(root)
    results = {}
    for name, study in info["studies"].items():
        for metric, measure in (
            ("ttft", lambda x: x[1] * 1000),
            ("e2e", lambda x: x[2] * 1000),
            ("tpot", lambda x: (x[2] - x[1]) * 1000 / 255),
        ):
            for percent in (5, 10, 20):
                masks = []
                pairs = []
                for pair in study["pairs"]:
                    a, b = [
                        [measure(x) for x in data["runs"][pair[k]["run"]]]
                        for k in ("off", "on")
                    ]
                    x, u = group(a, 2 * percent)
                    y, v = group(b, 2 * percent)
                    fixed = {i for i, t in enumerate(b) if t >= x}
                    masks.append((u, v))
                    pairs.append(
                        dict(
                            off_ms=x,
                            on_ms=y,
                            shared=len(u & v),
                            entered=len(v - u),
                            left=len(u - v),
                            crossed=len(fixed - u),
                            recovered=len(u - fixed),
                            slower_entered=sum(b[i] > a[i] for i in v - u),
                        )
                    )

                def repeated(sets):
                    a, b, c = sets
                    return (a & b) | (a & c) | (b & c)

                old, new = map(repeated, zip(*masks))
                results[f"{name}/{metric}/{percent}"] = dict(
                    pairs=pairs,
                    persistent=len(old & new),
                    emerging=len(new - old),
                    escaped=len(old - new),
                )
    return dict(
        revision=info["revision"], input_sha256=data["input_sha256"], results=results
    )


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1])), sort_keys=True))
