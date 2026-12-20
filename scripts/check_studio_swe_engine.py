"""Align historical SWE client returns to each arm's actual engine sampling interval."""

from hashlib import sha256
import csv
import gzip
import io
import json
import math
from pathlib import Path
import sys

from check_studio_swe_windows import ARMS, REV, REPORT, published, require


def client(rows, lo, hi):
    require(0 <= lo < hi <= 3600)
    closed = [(a, n) for a, b, n in rows if lo <= b < hi]
    carry = [n for a, n in closed if a < lo]
    output = sum(n for _, n in closed)
    exposure = sum(max(0, min(b, hi) - max(a, lo)) for a, b, _ in rows)
    return dict(
        returns=len(closed),
        carry_returns=len(carry),
        output=output,
        carry=sum(carry),
        local=output - sum(carry),
        delivered_per_s=output / (hi - lo),
        known_mean_inflight=exposure / (hi - lo),
    )


def export(root):
    pins = {}

    def load(name):
        raw = published(root, name)
        pins[REPORT + name] = sha256(raw).hexdigest()
        return raw

    def records(name):
        return list(csv.DictReader(io.StringIO(gzip.decompress(load(name)).decode())))

    manifest = json.loads(load("manifest.json"))
    meta = json.loads(load("report.json"))
    events = records("data/normal-client-returns.csv.gz")
    windows = records("data/summary.csv.gz")
    require(len(events) == 12814 and len(windows) == 12 and not meta["quality_gate"])
    require(
        all(
            pins[REPORT + f] == manifest[f]
            for f in (
                "report.json",
                "data/summary.csv.gz",
                "data/normal-client-returns.csv.gz",
            )
        )
    )
    groups = {}
    for arm in ARMS:
        rows = [
            (float(r["start"]), float(r["t"]), int(r["output"]))
            for r in events
            if r["arm"] == arm
        ]
        require(all(0 <= a < b < 3600 and n >= 0 for a, b, n in rows))
        for w in windows:
            if w["arm"] != arm:
                continue
            phase = w["phase_seconds"]
            start, end = map(int, phase.split("-"))
            x = {k: float(v) for k, v in w.items() if k not in ("arm", "phase_seconds")}
            a, b = x["engine_sample_start_s"], x["engine_sample_end_s"]
            require(
                start <= a < b <= end
                and 0 <= x["prefix_hit_fraction"] <= 1
                and 0 <= x["mean_kv_pool_fraction"] <= 1
            )
            whole = client(rows, start, end)
            matched = client(rows, a, b)
            require(
                math.isclose(whole["delivered_per_s"], x["client_output_tokens_per_s"])
            )
            require(
                math.isclose(
                    whole["returns"] / (end - start), x["client_returns_per_s"]
                )
            )
            generated = x["engine_output_tokens_per_s"] * (b - a)
            require(abs(round(generated) - generated) < 1e-6)
            engine = {
                k: x[k]
                for k in (
                    "engine_output_tokens_per_s",
                    "prefix_hit_fraction",
                    "preemptions",
                    "computed_prefill_tokens",
                    "engine_mean_running_requests",
                    "engine_mean_waiting_requests",
                    "mean_kv_pool_fraction",
                )
            }
            groups.setdefault(phase, {})[arm] = dict(
                start=a,
                end=b,
                engine=engine,
                generated_estimate=round(generated),
                aligned=matched,
                excluded_at_edges=whole["output"] - matched["output"],
                preemptions_per_min=x["preemptions"] * 60 / (b - a),
                computed_prefill_per_s=x["computed_prefill_tokens"] / (b - a),
            )
    require(set(groups) == {"0-600", "600-1800", "1800-3600", "0-3600"})
    for group in groups.values():
        require(set(group) == set(ARMS))
    return dict(
        revision=REV,
        files=pins,
        groups=groups,
        cohort=meta["cohort"],
        ranking_eligible=False,
        quality=None,
        request_attribution=False,
    )


if __name__ == "__main__":
    print(json.dumps(export(Path(sys.argv[1])), sort_keys=True, separators=(",", ":")))
