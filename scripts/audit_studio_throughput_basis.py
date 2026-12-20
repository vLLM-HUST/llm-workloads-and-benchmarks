"""Audit online and offline rate imports at the pinned benchmark revision. Read-only, no inference."""

from collections import Counter
import json
from pathlib import Path
import re
from subprocess import check_output

from vllm_hust_benchmark.benchmark_metrics import derive_metrics_from_benchmark_result
from vllm_hust_benchmark.leaderboard_export import _derive_long_context_constraints
from vllm_hust_benchmark.studio_vision_history import REV, check

REPORT = "reports/issue-214-v018-three-repeat-20261007/evidence"
PATH = re.compile(
    rf"(?:submissions/stable-trend-[^/]+/repeats/[^/]+|{REPORT}/[^/]+/repeat-[0-9]+)/raw_benchmark_result.json"
)
MODES = {
    "serve": {
        "agent-research-online",
        "instructcoder-online",
        "prefix-repetition-online",
        "random-online",
        "sharegpt-online",
        "visionarena-online",
    },
    "throughput": {"sharegpt-throughput", "sonnet-throughput"},
    "latency": {"random-latency"},
}


def verify(raw, mode):
    def rate(data, kind):
        return derive_metrics_from_benchmark_result(
            data, peak_mem_mb=None, benchmark_type=kind
        )["throughput_tps"]

    value = rate(raw, mode)
    if mode == "serve":
        check(value is not None and value == raw["output_throughput"])
        check(raw["total_output_tokens"] / raw["duration"] == value)
        altered = dict(raw)
        del altered["output_throughput"]
        check("total_token_throughput" in altered and "request_throughput" in altered)
        check(rate(altered, "serve") is None)
        stable = _derive_long_context_constraints(altered, same_spec_payload=None)
        check(stable["long_context_throughput_stable"] is None)
    else:
        check(rate(raw, "serve") is None)
        if mode == "throughput":
            check(value is not None and value == raw["tokens_per_second"])
        else:
            check(value is None and "avg_latency" in raw)
    return value


def audit(root):
    def git(*args):
        return check_output(["git", "--no-replace-objects", "-C", str(root), *args])

    entries = (
        git("ls-tree", "-r", REV, "--", "submissions", REPORT).decode().splitlines()
    )
    blobs = {p: info.split()[-1] for info, p in (e.split("\t", 1) for e in entries)}
    groups = {}
    for path in sorted(blobs):
        if not PATH.fullmatch(path):
            continue
        spec_path = path.rsplit("/", 1)[0] + "/resolved_same_spec.json"
        data, spec = [
            json.loads(git("cat-file", "blob", blobs[p])) for p in (path, spec_path)
        ]
        name = spec["scenario"]
        (mode,) = [m for m, names in MODES.items() if name in names]
        rate = verify(data, mode)
        family = "v018" if path.startswith(REPORT) else path.split("/")[1].split("-")[2]
        item = dict(
            path=path,
            raw_blob=blobs[path],
            spec_blob=blobs[spec_path],
            spec=spec["resolved_spec_hash"],
            family=family,
            mode=mode,
        )
        if mode == "serve":
            server = spec["resolved_server_parameters"]
            item.update(
                completed=data["completed"],
                failed=data["failed"],
                max_num_batched_tokens=server.get("max_num_batched_tokens"),
                max_num_seqs=server.get("max_num_seqs"),
                input_tokens=data["total_input_tokens"],
                output_tokens=data["total_output_tokens"],
                duration=data["duration"],
                output_tps=rate,
            )
        groups.setdefault(name, []).append(item)
    counts = Counter(r["mode"] for rows in groups.values() for r in rows)
    check(counts == dict(serve=75, throughput=24, latency=12) and len(groups) == 9)
    screening = {}
    for name, rows in groups.items():
        if rows[0]["mode"] != "serve":
            continue
        reasons = []
        for key in ("spec", "completed", "failed", "input_tokens"):
            if len({r[key] for r in rows}) != 1:
                reasons.append(key + "_changed")
        if any(r["failed"] for r in rows):
            reasons.append("failures")
        screening[name] = dict(conflicts=reasons, ranking_eligible=False)
    return dict(
        schema="studio-rate-import-audit/v1",
        revision=REV,
        groups=groups,
        counts=counts,
        screening=screening,
        masked_output_rejected=counts["serve"],
        ranking_eligible=False,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path.cwd()), sort_keys=True, indent=2, allow_nan=False))
