"""Check the original C200 FA and local-argmax switch pairs without merging their controls."""

from hashlib import sha1, sha256
import json
from math import isclose, isfinite, prod
from pathlib import Path
from statistics import median
import subprocess
import sys

from check_studio_mmlu_pairs import REV, check

BASE = "reports/vllm-hust-midterm-20261019/"
METRICS = (
    "output_throughput",
    "mean_ttft_ms",
    "mean_tpot_ms",
    "p99_tpot_ms",
    "p99_tpot_nearest_ms",
)


def verify_run(r, name, side, expected):
    v = r["verification"]
    check(
        v["run_id"] == expected and r["mode"] == side and v["active"] is (side == "on")
    )
    check(
        v["requests"] == 200 and v["failures"] == 0 and v["quality_rescored"] is False
    )
    ranks = sorted(v["ranks"], key=lambda x: x["rank"])
    check([x["rank"] for x in ranks] == [0, 1])
    key = "draft_replays" if name == "vspec" else "split_shape_replays"
    check(all(type(x[key]) is int and x[key] > 0 for x in ranks))
    if name == "microflow":
        check(
            v["kv_policy_engine_admissions"] == 200 and v["shutdown_exit_code"] == 130
        )
        check(
            all(
                x["captured_target_layers"] == (10 if side == "on" else 0)
                for x in ranks
            )
        )
    m = r["metrics"]
    check(set(m) == set(METRICS) and all(isfinite(x) and x > 0 for x in m.values()))
    check(isclose(m["output_throughput"] * r["duration_seconds"], 51200, abs_tol=1e-5))
    return dict(
        metrics=[m[k] for k in METRICS],
        replays=[x[key] for x in ranks],
        run=expected,
        duration=r["duration_seconds"],
        raw=r["raw_sha256"],
        archive=r["archive_sha256"],
    )


def audit(root):
    repo = Path(__file__).resolve().parents[1]
    pins = {}

    def read(path):
        data = (root / path).read_bytes()
        oid = subprocess.check_output(
            ["git", "-C", repo, "rev-parse", REV + ":" + path], text=True
        ).strip()
        check(sha1(b"blob %d\0" % len(data) + data).hexdigest() == oid)
        pins[path] = sha256(data).hexdigest()
        return data

    studies = {}
    inputs = set()
    observed = set()
    for name in ("microflow", "vspec"):
        folder = BASE + name + "-school028/"
        read(folder + "README.md")
        plan = json.loads(read(folder + "repetition-plan.json"))
        d = json.loads(read(folder + "summary.json"))
        check(d["independent_pairs"] == len(plan["pairs"]) == 3 and len(d["runs"]) == 6)
        check(
            d["quality_rescored"] is False
            and d["workload"]
            == "MMLU-Pro, original 200-request burst, infinite arrival, out256"
        )
        inputs.add(d["input_sha256"])
        (commit,) = {r["verification"]["source_commit"] for r in d["runs"]}
        pairs = []
        for i, p in enumerate(plan["pairs"], 1):
            pair = {}
            for j, side in enumerate(("off", "on")):
                rid = p[j] if name == "microflow" else p[side]
                (r,) = [
                    r for r in d["runs"] if r["pair_index"] == i and r["mode"] == side
                ]
                check(rid not in observed)
                observed.add(rid)
                pair[side] = verify_run(r, name, side, rid)
            pairs.append(pair)
        for side in ("off", "on"):
            for j, k in enumerate(METRICS):
                values = [p[side]["metrics"][j] for p in pairs]
                check(
                    d["aggregates"][side][k]
                    == dict(min=min(values), median=median(values), max=max(values))
                )
        ratios = [p["on"]["metrics"][0] / p["off"]["metrics"][0] for p in pairs]
        check(
            all(
                isclose(a, b)
                for a, b in zip(ratios, d["paired_throughput_ratios"], strict=True)
            )
        )
        check(
            isclose(
                (prod(ratios) ** (1 / 3) - 1) * 100,
                d["on_vs_off_throughput_pct"],
                abs_tol=1e-9,
            )
        )
        studies[name] = dict(
            commit=commit,
            pairs=pairs,
            config=d["configuration"],
            scope=d["scope"],
            previous=d["current_best_per_metric"],
            promoted=d["promote_throughput_candidate"],
        )
    check(len(inputs) == 1 and len(observed) == 12)
    return dict(
        revision=REV,
        input_sha256=inputs.pop(),
        studies=studies,
        metrics=METRICS,
        files=pins,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True, separators=(",", ":")))
