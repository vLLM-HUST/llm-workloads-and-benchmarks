"""Build an offline T3 roster. No model, scorer or submission endpoint."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from vllm_hust_benchmark.studio_science import canonical, check, read
from vllm_hust_benchmark.studio_science_blocks import TRACKS, verify
from vllm_hust_benchmark.studio_project_prefill import _trace_tasks


def pressure(rows):
    lengths = [x["audit_prompt_tokens"] for x in rows]
    if None in lengths:
        return None
    results = []
    for rate in (1, 2, 4, 8, 10, 20, 40):
        arrivals = [x["planned_ms"] * rate for x in rows]
        tasks = [((t + 999) // 1000, n) for t, n in zip(arrivals, lengths, strict=True)]
        ends = [_trace_tasks(tasks, cap)["done"] for cap in (0, 224)]
        peaks = [
            max(
                sum(t < finish * 1000 for finish in end[: i + 1])
                for i, t in enumerate(arrivals)
            )
            for end in ends
        ]
        changes = [b - a for a, b in zip(*ends, strict=True)]
        results.append(
            dict(
                rate=rate,
                peak_256_224=peaks,
                short_sooner=sum(
                    d < 0 and n <= 256 for d, n in zip(changes, lengths, strict=True)
                ),
                later=sum(d > 0 for d in changes),
                end_delta=max(ends[1]) - max(ends[0]),
            )
        )
    return results


def build(root, order_only=False):
    check({p.name for p in root.iterdir()} == set(TRACKS))
    mode = "order" if order_only else "paired"
    sequence = [
        ("cluster", "off"),
        ("cluster", "on"),
        ("spread", "on"),
        ("spread", "off"),
    ]
    if order_only:
        sequence = [item for item in sequence if item[1] == "off"]
    tracks = {}
    runs = []
    for track in TRACKS:
        folder = root / track
        report = verify(track, folder, 16, 16, 100)
        arms = {}
        for name, digest in report["files"].items():
            data = read(folder / name)
            check(sha256(data).hexdigest() == digest)
            arms[Path(name).stem] = list(map(json.loads, data.splitlines()))
        tracks[track] = dict(
            plan=report, prefill_only={k: pressure(v) for k, v in arms.items()}
        )
        for repeat, conditions in enumerate((sequence, sequence[::-1]), 1):
            for order, switch in conditions:
                key = f"t3-{mode}-{track}-{repeat}-{order}-{switch}"
                slots = [
                    [
                        key + "-" + str(r["source_index"]),
                        r["source_index"],
                        r["source_row_sha256"],
                        r["planned_ms"],
                    ]
                    for r in arms[order]
                ]
                runs.append(dict(run=key, slots=slots))
    return dict(
        schema="studio-t3/1",
        mode=mode,
        tracks=tracks,
        runs=runs,
        limits=dict(
            requests=len(runs) * 16,
            concurrency=4,
            input_including_visual=8192,
            output=2048,
            seconds=14400,
            card_seconds=28800,
            retries=0,
        ),
        authorized=False,
        executed=False,
        scored=False,
        ranking_eligible=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", type=Path)
    parser.add_argument("--order-only", action="store_true")
    args = parser.parse_args()
    print(canonical(build(args.plans, args.order_only)).decode())
