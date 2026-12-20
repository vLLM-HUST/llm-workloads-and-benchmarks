"""Recount public projected metadata and trial order independently. No device or model use."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

PINS = {
    "AZURE_LLM_CODE": "163a91052a5c5c077bde7c22b90fb245630b055172fe00f5bf86bedce0ffdaa7",
    "AZURE_LLM_CONV": "79909bccbc78d6b3da23d15e7346178dd7f5a5990d24600f09b56222d0411e94",
    "AZURE_LMM_2025": "b16eaf97f542b00dca46b754538cd5207227ba175f26696eb9a0a6c6a02f3ff5",
    "BURSTGPT": "c16f5503b82ea05def4486ff6bb3709cb7e7bbe9183c8cf74180306bf40a0bab",
}
OBJECTIVES = dict(
    zip(
        ("instance-controller", "muxpd", "prefill-admission"),
        ("tail ttft throughput cost", "throughput tpot tail ttft", "ttft tail"),
    )
)


def require(value):
    if not value:
        raise ValueError("Public phase or trial mismatch")


def exposures(group, width, step, limit):
    longs = sorted((t, n) for t, n, *_ in group if n and n > step)
    stamps = [x[0] for x in longs]
    invalid = {t // width for t, n, *_ in group if not n}
    counts = Counter()
    for t, n, *_ in group:
        if not n or n > limit:
            continue
        counts["short"] += 1
        candidates = longs[
            bisect_right(stamps, t - 1000) : bisect_left(stamps, t + 1000)
        ]
        prior = any(at < t for at, _ in candidates)
        later = any(at > t for at, _ in candidates)
        counts["prior"] += prior
        counts["later"] += later
        counts["both"] += prior and later
        counts["exposed"] += prior or later
        counts["tied_only"] += bool(candidates) and not prior and not later
        counts["isolated"] += not candidates
        counts["supported"] += t // width not in invalid and any(
            at != t and at // width == t // width and size >= 2 * n
            for at, size in candidates
        )
    keys = (
        "short",
        "prior",
        "later",
        "both",
        "exposed",
        "tied_only",
        "isolated",
        "supported",
    )
    return dict(
        step=step,
        short_limit=limit,
        radius_ms=1000,
        long=len(longs),
        **{k: counts[k] for k in keys},
    )


def phase(group, width, profile, claim):
    step = 256 if profile == "admission" else 4096
    near = exposures(group, width, step, step)
    admission = exposures(group, width, step, 224)
    require(
        near == claim["near"]
        and admission == claim["admission"]
        and len(group) == claim["rows"]
    )
    over = sum((x or 0) + (y or 0) > 32768 for t, x, y, i in group)
    require(claim["context_exceeded"] == over)
    support = {}
    if not over and profile not in ("stateaxis", "cuda"):
        # No verified expansion controller in this frozen edition.
        if all(x is not None and not i for t, x, y, i in group):
            if near["supported"]:
                support["muxpd"] = near["supported"]
            if profile == "admission" and admission["supported"]:
                support["prefill-admission"] = admission["supported"]
    return support


def check(root):
    raw = (root / "summary.json").read_bytes()
    data = json.loads(raw)
    require(data.keys() == PINS.keys())
    fixed = json.loads((root / "fixed.json").read_bytes())
    require(fixed.keys() == PINS.keys())
    total = no_trial = fixed_checks = 0
    for key, info in data.items():
        payload = (root / (key + ".json")).read_bytes()
        require(sha256(payload).hexdigest() == PINS[key] == info["sha256"])
        rows = json.loads(payload)
        require(len(rows) == info["count"])
        bounds = [1728993660000, 1728997260000] if key == "AZURE_LMM_2025" else None
        require(info["bounds"] == bounds)
        same = fixed[key]
        start, stop = same["bounds"]
        mid = same["midpoint"]
        require(
            start % 120000 == mid % 120000 == stop % 120000 == 0
            and mid - start == stop - mid > 0
        )
        blocks = [
            [r for r in rows if a <= r[0] < b] for a, b in ((start, mid), (mid, stop))
        ]
        require(sum(map(len, blocks)) == same["n"])
        for w, result in zip((30000, 60000, 120000), same["checks"], strict=True):
            require(result["width"] == w)
            for block, summary in zip(blocks, result["phases"], strict=True):
                freq = Counter(row[0] // w for row in block)
                require(
                    (len(block), len(freq), min(freq.values()), max(freq.values()))
                    == tuple(summary[k] for k in ("n", "nonempty", "low", "high"))
                )
                count = exposures(block, w, 4096, 4096)["supported"]
                require(count == summary["supported"])
                expected = []
                if not any((x or 0) + (y or 0) > 32768 for _, x, y, _ in block):
                    if count and all(x is not None and not i for _, x, _, i in block):
                        expected.append("muxpd")
                require(summary["trials"] == expected)
                fixed_checks += 1
        seen = set()
        for item in info["records"]:
            w, p = item["width"], item["profile"]
            require(
                w in (30000, 60000, 120000)
                and p in ("ascend", "admission", "replicas", "cuda", "stateaxis")
            )
            require((w, p) not in seen)
            seen.add((w, p))
            left = (
                (bounds[0] + w - 1) // w if bounds else min(r[0] for r in rows) // w + 1
            )
            end = bounds[1] // w if bounds else max(r[0] for r in rows) // w
            middle = (left + end) // 2
            groups = [
                [r for r in rows if a * w <= r[0] < b * w]
                for a, b in ((left, middle), (middle, end))
            ]
            require(sum(map(len, groups)) + item["excluded"] == len(rows))
            supports = [
                phase(g, w, p, claim)
                for g, claim in zip(groups, item["phases"], strict=True)
            ]
            require(
                set(item["trials"])
                == {"ttft", "tpot", "tail", "throughput", "memory", "cost"}
            )
            for target, actual in item["trials"].items():
                for support, ids in zip(supports, actual, strict=True):
                    ranking = sorted(
                        (OBJECTIVES[k].split().index(target), -n, k)
                        for k, n in support.items()
                        if target in OBJECTIVES[k].split()
                    )
                    require(ids == [r[2] for r in ranking[:3]])
                    total += 1
                    no_trial += not ids
        require(len(seen) == 15)
    return dict(
        fixed_checks=fixed_checks,
        phase_targets=total,
        no_trial=no_trial,
        summary_sha256=sha256(raw).hexdigest(),
        scope="Numeric projections only. Conditional order, no measured effects.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(check(parser.parse_args().directory), sort_keys=True))
