"""Latency from HTTP submission to last response byte, excluding client queueing."""

import math
import statistics
from collections import Counter


def summary(rows):
    times = sorted(r["end"] - r["start"] for r in rows if r["ok"])
    span = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    out = {
        "requests": len(rows),
        "completed": len(times),
        "failed": len(rows) - len(times),
        "duration_s": span,
        "images_per_minute": 60 * len(times) / span,
    }
    out["http_status"] = dict(
        Counter(str(r.get("status", "transport_error")) for r in rows)
    )
    out["comparable"] = len(times) == len(rows)
    if times:
        out.update(
            p50_s=statistics.median(times),
            p95_s=times[math.ceil(0.95 * len(times)) - 1],
            p99_s=times[math.ceil(0.99 * len(times)) - 1],
        )
    return out


def arrival_summary(rows):
    result = summary([dict(r, start=r["queued"]) for r in rows])
    on_time = sum(r["ok"] and r["end"] - r["queued"] <= 10 for r in rows)
    result.update(
        max_wait_s=max(r["start"] - r["queued"] for r in rows),
        max_overtaken=max(r["overtaken"] for r in rows),
        within_10s=on_time,
        within_10s_per_minute=60 * on_time / result["duration_s"],
    )
    return result
