"""Reconcile historical route choices and outcomes without allocating stage counters to requests."""

import csv
from collections import defaultdict
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import mean
from vllm_hust_benchmark.studio_plan import require, read, LIMIT

SOURCE = "prefix-router-qwen35-tp2-20261024"
PINS = {
    "request-metrics": "d4fc984e8ac1bba439a3c2facde07ecd8ebc0e000526e9dba0f0b7d37fdf5265",
    "router-timings": "a6461adb38544f73c0e16887c9f613037e4a80cfe633f99f7ddd972471c0ec83",
    "per-point": "c04773e6500ddc6e2f6c17250fa1609cf7ffc4c034e7d85b712822eccd2de5a3",
}


def load(root, name):
    raw = read(root / (name + ".csv"), LIMIT)
    require(sha256(raw).hexdigest() == PINS[name])
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def key(row):
    return tuple(
        row[k] for k in ("dataset", "point", "rep", "policy", "source_id", "request_id")
    )


def reconcile(metrics, timings, stages):
    lookup = {key(r): r for r in timings}
    require(len(lookup) == len(timings) == len(metrics) == 504)
    groups = defaultdict(list)
    for row in metrics:
        identity = key(row)
        require(identity in lookup)
        timing = lookup.pop(identity)
        require(row["route"] == timing["node_id"] and timing["http_status"] == "200")
        groups[identity[:4]].append(row)
    require(not lookup and len(groups) == len(stages) == 36)
    pairs = defaultdict(dict)
    positive = 0
    for s in stages:
        rows = groups.pop(tuple(s[k] for k in ("dataset", "point", "rep", "policy")))
        require(len(rows) == int(s["requests"]))
        require(sum(int(r["output_tokens"]) for r in rows) == int(s["output_tokens"]))
        ttft = mean(float(r["ttft_ms"]) for r in rows)
        rate = int(s["output_tokens"]) / float(s["duration_s"])
        require(
            math.isclose(ttft, float(s["ttft_mean_ms"]))
            and math.isclose(rate, float(s["output_tok_s"]))
        )
        hits = float(s["cache_hits"])
        positive += hits > 0
        pairs[s["dataset"], int(s["rep"])][s["policy"]] = dict(
            hits=hits,
            queries=float(s["cache_queries"]),
            mean_ttft_ms=ttft,
            output_tok_s=rate,
            stage=int(s["point"]),
            requests=len(rows),
            correct=s["correct"] or None,
            inputs=[(r["source_id"], r["prompt_tokens"]) for r in rows],
        )
    results = []
    for (dataset, rep), policies in sorted(pairs.items()):
        require(set(policies) == {"prefix", "lifecycle", "random"})
        inputs = [v.pop("inputs") for v in policies.values()]
        require(all(sorted(seq) == sorted(inputs[0]) for seq in inputs))
        same_order = all(seq == inputs[0] for seq in inputs)
        a, b = policies["prefix"], policies["lifecycle"]
        results.append(
            dict(
                same_csv_order=same_order,
                dataset=dataset,
                rep=rep,
                policies=policies,
                lifecycle_minus_prefix_hits=b["hits"] - a["hits"],
                ttft_change_pct=100 * (b["mean_ttft_ms"] / a["mean_ttft_ms"] - 1),
                rate_change_pct=100 * (b["output_tok_s"] / a["output_tok_s"] - 1),
            )
        )
    return dict(
        source=SOURCE,
        pins=PINS,
        matched=len(metrics),
        stages=len(stages),
        positive_stages=positive,
        comparisons=results,
        request_cache_hits=None,
        prefix_lifetime=None,
        ranking_eligible=False,
    )


def verify_repeats(metrics, study):
    """Build triplets from CSV identities independently of row or point order."""
    from collections import Counter

    require(
        study["component"] == "prefix-router-migration" and study["ranking"] is None
    )
    datasets = study["evidence"]["datasets"]
    index = defaultdict(dict)
    for row in metrics:
        name = row["dataset"]
        identity = sha256((name + "\0" + row["source_id"]).encode()).hexdigest()
        group = index[name, identity]
        key = (row["policy"], int(row["rep"]))
        require(key not in group)
        group[key] = row
    require(len(index) == 56 and len(datasets) == 4)
    report = {}
    for name, data in datasets.items():
        require(
            len(data["keys"]) == len(data["prompt_tokens"]) == len(set(data["keys"]))
        )
        counts = {}
        for baseline in ("prefix", "random"):
            items, bands = [], []
            for identity, length in zip(data["keys"], data["prompt_tokens"]):
                group = index[name, identity]
                require(
                    len(group) == 9
                    and all(int(r["prompt_tokens"]) == length for r in group.values())
                )
                controls = [group[baseline, i] for i in range(1, 4)]
                candidates = [group["lifecycle", i] for i in range(1, 4)]
                a, b = [
                    [float(row["ttft_ms"]) for row in side]
                    for side in (controls, candidates)
                ]
                diff = [100 * (b[i] - a[i]) / a[i] for i in range(3)]
                items.append(
                    dict(
                        delta_pct=diff,
                        disjoint=min(b) > max(a) or min(a) > max(b),
                        reroutes=sum(
                            x["route"] != y["route"]
                            for x, y in zip(controls, candidates)
                        ),
                        output_changes=sum(
                            x["output_tokens"] != y["output_tokens"]
                            for x, y in zip(controls, candidates)
                        ),
                    )
                )
            for margin in (0, 5, 10):
                tally = Counter()
                for item in items:
                    signs = [(v > margin) - (v < -margin) for v in item["delta_pct"]]
                    tally[
                        "faster"
                        if sum(signs) == -3
                        else "slower"
                        if sum(signs) == 3
                        else "reversal"
                        if 1 in signs and -1 in signs
                        else "remaining"
                    ] += 1
                bands.append(
                    dict(
                        margin=margin,
                        **{
                            k: tally[k]
                            for k in ("faster", "slower", "reversal", "remaining")
                        },
                    )
                )
            expected = dict(
                inputs=items, bands=bands, disjoint=sum(r["disjoint"] for r in items)
            )
            require(
                json.dumps(expected, sort_keys=True)
                == json.dumps(data["versus"][baseline]["consistency"], sort_keys=True)
            )
            fixed = [r for r in items if not r["reroutes"]]
            counts[baseline] = dict(
                bands=bands,
                disjoint=expected["disjoint"],
                unchanged_routes=len(fixed),
                unchanged_route_reversals=sum(
                    min(r["delta_pct"]) < 0 < max(r["delta_pct"]) for r in fixed
                ),
            )
        report[name] = counts
        for identity in data["keys"]:
            del index[name, identity]
    require(not index)
    return report


if __name__ == "__main__":
    import argparse
    from vllm_hust_benchmark.studio_plan import decode

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "reports" / SOURCE
    tables = [load(root, name) for name in PINS]
    report = reconcile(*tables)
    if args.study:
        report["repeat_review"] = verify_repeats(
            tables[0], decode(read(args.study, LIMIT))
        )
    print(json.dumps(report, allow_nan=False))
