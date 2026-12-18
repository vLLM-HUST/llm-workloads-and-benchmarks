"""Rejoin archived numeric receipts, never treating simulator predictions as measurements."""

import argparse
import csv
from hashlib import sha256
import gzip
from io import StringIO
import json
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "reports"
PD = "pegaflow-pd-serial-validation-20261027"
ROUTER = "prefix-router-qwen35-tp2-20261024"
PINS = {
    PD: "12e091b27ce052f5cf78ee35b3806cacb5dd1d25d25944a70e2a00ec040aed6e",
    ROUTER: "97d578ac819b6718739d47b3f99e015c5ec9cf83e720d54424b58825384b834a",
}
ARMS = ("B-before", "B-after")
POLICIES = ("random", "prefix", "lifecycle")


def check(ok):
    if not ok:
        raise ValueError("Historical cache receipt mismatch")


def inventory(root, folder):
    directory = root / folder
    raw = (
        directory / ("manifest.json" if folder == PD else "checksums.sha256")
    ).read_bytes()
    check(sha256(raw).hexdigest() == PINS[folder])
    entries = (
        {r["path"]: r["sha256"] for r in json.loads(raw)["members"]}
        if folder == PD
        else {
            name: digest
            for digest, name in (line.split() for line in raw.decode().splitlines())
        }
    )

    def read(name):
        path = directory / name
        check(
            not path.is_symlink() and path.resolve().is_relative_to(directory.resolve())
        )
        payload = path.read_bytes()
        check(sha256(payload).hexdigest() == entries[name])
        return payload

    return read


def rows(raw):
    return list(csv.DictReader(StringIO(raw.decode("utf-8-sig"))))


def unique(items, key):
    out = {}
    for item in items:
        identity = key(item)
        check(identity not in out)
        out[identity] = item
    return out


def close(a, b):
    check(isclose(a, float(b), rel_tol=1e-9, abs_tol=1e-9))


def pegaflow(read):
    config = json.loads(read("configuration.json"))
    check(
        config["enforce_eager"]
        and (config["P"], config["D"], config["block"]) == (2, 2, 128)
    )
    archive = json.loads(gzip.decompress(read("observations.json.gz")))
    check(
        archive["kind"] == "normalized_measurement"
        and set(archive["arms"]) == set(ARMS)
    )
    summaries = json.loads(read("comparison.json"))
    cross = unique(rows(read("per-request.csv")), lambda x: (x["arm"], x["id"]))
    arms = []
    for arm in ARMS:
        group = unique(archive["arms"][arm], lambda x: x["id"])
        check(len(group) == 95)
        for k, x in group.items():
            ref = cross.pop((arm, k))
            close(x["TTFT"], ref["measured_TTFT_s"])
            check(x["D_cached_tokens"] == int(ref["measured_D_cached_tokens"]))
            check(
                all(
                    type(x[j]) is int and x[j] >= 0 and x[j] % 128 == 0
                    for j in ("P_cached_tokens", "D_cached_tokens")
                )
            )
            check(
                0 <= x["ready"] <= x["ready"] + x["TTFT"] <= x["end"] and x["TTFT"] > 0
            )
        close(
            mean(r["TTFT"] for r in group.values()),
            summaries[arm]["measured"]["TTFT"]["mean"],
        )
        close(
            max(r["end"] for r in group.values()),
            summaries[arm]["measured"]["finish_span"],
        )
        arms.append(group)
    check(not cross and arms[0].keys() == arms[1].keys())
    pairs = []
    sessions = sorted({k.rsplit(":", 1)[0] for k in arms[0]})
    for identity in sorted(arms[0]):
        left, right = [a[identity] for a in arms]
        check((left["p"], left["d"]) == (right["p"], right["d"]))
        session, turn = identity.rsplit(":", 1)
        pairs.append(
            dict(
                key=sha256(identity.encode()).hexdigest(),
                session=sessions.index(session) + 1,
                turn=int(turn),
                p=left["p"],
                d=left["d"],
                **{
                    f: [left[f], right[f]]
                    for f in (
                        "ready",
                        "end",
                        "TTFT",
                        "P_cached_tokens",
                        "D_cached_tokens",
                    )
                },
            )
        )
    return dict(
        folder=PD,
        inventory=PINS[PD],
        stage="normalized_measurement",
        arms=ARMS,
        commit=config["source_commit"],
        sessions=len(sessions),
        pairs=pairs,
    )


def join_router(metrics, timings, stages, protocol):
    clocks = unique(timings, lambda x: x["request_id"])
    check(len(clocks) == len(metrics) == 504)
    runs = unique(stages, lambda x: (int(x["point"]), x["dataset"]))
    check(len(runs) == 36)
    groups = {k: [] for k in runs}
    for r in metrics:
        t = clocks.pop(r["request_id"], None)
        check(
            t
            and all(
                t[k] == r[k] for k in ("point", "rep", "policy", "dataset", "source_id")
            )
        )
        check(
            t["node_id"] == r["route"]
            and t["http_status"] == "200"
            and r["route"] in ("node0", "node1")
        )
        check(int(t["seed"]) == protocol["seed_by_repetition"][r["rep"]])
        check((t["fingerprint_bypassed"] == "True") == (r["policy"] == "random"))
        key = (int(r["point"]), r["dataset"])
        check(all(r[k] == runs[key][k] for k in ("rep", "policy")))
        check(r["finish_reason"] in {"stop", "length"})
        groups[key].append(
            dict(
                source=r["source_id"],
                route=int(r["route"][-1]),
                prompt=int(r["prompt_tokens"]),
                output=int(r["output_tokens"]),
                ttft=float(r["ttft_ms"]),
                control=float(t["control_total_ms"]),
                capped=r["finish_reason"] == "length",
            )
        )
    check(not clocks)
    return groups, runs


def router(read):
    protocol = json.loads(read("protocol.json"))
    audit = json.loads(read("audit.json"))
    check(
        audit["all_checks_passed"]
        and protocol["repo_commit"] == audit["repo_commit"]
        and audit["input_sha256"] == protocol["input_sha256"]
        and protocol["concurrency"] == 4
    )
    check(
        audit["measured_requests"] == audit["timing_records"] == 504
        and audit["distinct_source_inputs"] == 56
    )
    groups, runs = join_router(
        *[
            rows(read(f + ".csv"))
            for f in ("request-metrics", "router-timings", "per-point")
        ],
        protocol,
    )
    paired = unique(
        rows(read("paired-differences.csv")), lambda x: (x["dataset"], int(x["rep"]))
    )
    exports = {}
    for dataset, count in protocol["counts_per_point"].items():
        names = None
        points = []
        for i, (rep, policy) in enumerate(protocol["order"], 1):
            key = i, dataset
            stage = runs[key]
            check(
                rep == int(stage["rep"])
                and policy == stage["policy"]
                and int(stage["requests"]) == count
            )
            records = unique(groups[key], lambda r: r["source"])
            check(len(records) == count)
            if names is None:
                names = {k: v["prompt"] for k, v in records.items()}
            check(names == {k: v["prompt"] for k, v in records.items()})
            ordered = [records[k] for k in sorted(names)]
            for r in ordered:
                check(
                    all(
                        isfinite(r[k]) and r[k] >= 0
                        for k in ("ttft", "control", "prompt", "output")
                    )
                )
            times = sorted(r["ttft"] for r in ordered)
            close(mean(times), stage["ttft_mean_ms"])
            close(times[ceil(0.95 * count) - 1], stage["ttft_p95_ms"])
            close(mean(r["control"] for r in ordered), stage["control_total_ms_mean"])
            check(
                sum(r["route"] for r in ordered)
                == int(stage["node1"])
                == count - int(stage["node0"])
            )
            check(sum(r["output"] for r in ordered) == int(stage["output_tokens"]))
            check(sum(names.values()) == int(stage["api_input_tokens"]))
            tps = int(stage["output_tokens"]) / float(stage["duration_s"])
            close(tps, stage["output_tok_s"])
            queries, hits, excess = [
                float(stage[k])
                for k in ("cache_queries", "cache_hits", "cache_query_excess")
            ]
            check(
                queries - sum(names.values()) == excess
                and 0 <= hits <= queries
                and float(stage["preemptions"]) == 0
            )
            points.append(
                dict(
                    point=i,
                    rep=rep,
                    policy=policy,
                    tps=tps,
                    ttft_mean_ms=mean(times),
                    ttft_p95_ms=times[ceil(0.95 * count) - 1],
                    queries=queries,
                    hits=hits,
                    excess=excess,
                    correct=int(stage["correct"]) if stage["correct"] else None,
                    requests=[
                        [r["route"], r["ttft"], r["output"], r["control"], r["capped"]]
                        for r in ordered
                    ],
                )
            )
        for rep in range(1, 4):
            checkset = paired.pop((dataset, rep))
            values = {s["policy"]: s["tps"] for s in points if s["rep"] == rep}
            check(set(values) == set(POLICIES))
            for k in ("prefix", "random"):
                close(
                    100 * (values["lifecycle"] / values[k] - 1),
                    checkset["lifecycle_vs_" + k + "_output_pct"],
                )
        characteristics = audit["prefix_characteristics"][dataset]
        check(
            (min(names.values()), max(names.values()))
            == (
                characteristics["prompt_tokens_min"],
                characteristics["prompt_tokens_max"],
            )
        )
        exports[dataset] = dict(
            first_blocks=characteristics["distinct_first_blocks"],
            points=points,
            prompt_tokens=[names[k] for k in sorted(names)],
            keys=[
                sha256((dataset + "\0" + k).encode()).hexdigest() for k in sorted(names)
            ],
        )
    check(not paired)
    return dict(
        folder=ROUTER,
        inventory=PINS[ROUTER],
        stage="diagnostic_fixed_subset",
        commit=protocol["repo_commit"],
        input_sha256=protocol["input_sha256"],
        datasets=exports,
        columns=["node", "ttft_ms", "output_tokens", "control_ms", "length_finish"],
    )


def export(root=ROOT):
    return dict(
        schema="studio-cache-history/v1",
        pegaflow=pegaflow(inventory(root, PD)),
        router=router(inventory(root, ROUTER)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = (
        json.dumps(
            export(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        + b"\n"
    )
    with args.output.open("xb") as f:
        f.write(data)
    print(sha256(data).hexdigest(), len(data))
