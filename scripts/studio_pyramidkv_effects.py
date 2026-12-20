"""Read only the fixed public PyramidKV capsule. Emit no prompts or answer text."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
import re
import sys
from statistics import median

REPORT = (
    Path(__file__).resolve().parents[1]
    / "reports/pyramidkv-standalone-effects-20261103"
)
PIN = "a4d1a0c255ca1b4bdc1e56d9c28c63de51679d392a1c3c5520695a1d6375a18f"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()


def verified_archive():
    sums = (REPORT / "SHA256SUMS").read_bytes()
    check(sha256(sums).hexdigest() == PIN, "Unknown report version")
    for line in sums.decode().splitlines():
        digest, name = line.split("  ")
        path = REPORT / name
        check(
            path.is_file()
            and not path.is_symlink()
            and sha256(path.read_bytes()).hexdigest() == digest,
            "Report digest mismatch",
        )
    sys.path.insert(0, str(REPORT))
    from evidence import load_capsule, read_json, verify_transactions
    from qualification import verify_evidence
    from analyze import analyze

    raw = load_capsule(REPORT)
    verified = verify_evidence(raw)
    analysis = analyze(raw, verified)
    check(
        analysis == read_json((REPORT / "analysis.json").read_bytes()),
        "Analysis changed",
    )
    check(
        verified == read_json((REPORT / "public-verification.json").read_bytes()),
        "Verification changed",
    )
    return raw, verified, analysis, verify_transactions


def rate(groups):
    return sum(g["tokens"] for g in groups) / fsum(g["seconds"] for g in groups)


def change(off, on):
    return 100 * (on / off - 1)


def matched(off, on):
    check(len(off) == len(on) == 6, "Missing formal cohort")
    for a, b in zip(off, on):
        check(
            a["pair"] == b["pair"]
            and a["group"] == b["group"]
            and a["input_id"] == b["input_id"]
            and a["plan"] == b["plan"],
            "Cross-plan or reordered pair",
        )


def paired_latencies(records):
    """Compare the same submitted case, including salt, within a process pair."""
    off, on = records["off"], records["on"]
    check(off and off.keys() == on.keys(), "Unmatched requests")
    result = {}
    for field in ("ttft", "tpot", "e2e"):
        key = field + "_seconds"
        diffs = [on[k][key] - off[k][key] for k in off]
        result[field] = dict(
            faster=sum(v < 0 for v in diffs),
            slower=sum(v > 0 for v in diffs),
            tied=diffs.count(0),
            median_delta_ms=1000 * median(diffs),
        )
    return result


def cohort(process, group, rows, commits, phase, plan):
    keys = group["case_ids"]
    check(len(keys) == len(set(keys)), "Duplicate case")
    batch = [rows[k] for k in keys]
    check(
        all(
            r["success"] and r["usage"]["completion_tokens"] == r["max_tokens"] == 128
            for r in batch
        ),
        "Failed or truncated member of fixed-output study",
    )
    identities = [
        [
            k,
            rows[k]["prompt_sha256"],
            rows[k]["cache_salt"],
            rows[k]["max_tokens"],
            rows[k]["ignore_eos"],
        ]
        for k in keys
    ]
    counter = "vllm:num_preemptions_total"
    delta = phase["last_counters"][counter] - phase["first_counters"][counter]
    check(delta >= 0, "Counter reset")
    return dict(
        process=process,
        group=group["name"],
        pair=int(process[-1]),
        input_id=sha256(encode(identities)).hexdigest(),
        plan=plan,
        seconds=group["wall_seconds"],
        requests=len(keys),
        tokens=sum(r["usage"]["completion_tokens"] for r in batch),
        triggered=sum(commits[k] > 0 for k in keys),
        transactions=sum(commits[k] for k in keys),
        phase_preemptions=delta,
        peak_kv=phase["peak_kv_usage_fraction"],
        cached=sum(r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in batch),
    )


def extract(raw, verified, analysis, verify_transactions):
    contract = json.loads(raw["contract.json"])
    host = json.loads(raw["host-identity.json"])
    groups = defaultdict(list)
    requests = defaultdict(lambda: {"off": {}, "on": {}})
    for run in contract["lifecycles"]:
        name = run["name"]
        if not name.startswith("service"):
            continue
        budget = run["kv_bytes_per_worker"] // 2**30
        arm = "on" if run["enabled"] else "off"
        prefix = f"runs/{name}/evaluation/"
        data = json.loads(raw[prefix + "results.json"])
        plan = json.loads(raw[prefix + "execution.json"])["plan_manifest_sha256"]
        log = raw[f"runs/{name}/server.log"].decode()
        events = verify_transactions(log, data, run["enabled"], pressure=budget == 2)
        commits = Counter(t["case_id"] for t in events["transactions"])
        rows = {r["case_id"]: r for r in data}
        check(len(rows) == len(data), "Duplicate case identity")
        phases = verified["lifecycles"][name]["resources"]["phases"]
        for g in json.loads(raw[prefix + "groups.json"]):
            if g["kind"] != "performance":
                continue
            length, width, repeat = map(
                int, re.fullmatch(r"perf-(\d+)-c(\d+)-r(\d+)", g["name"]).groups()
            )
            check(
                g["concurrency"] == width
                and repeat in range(3)
                and all(rows[k]["prompt_tokens"] == length for k in g["case_ids"]),
                "Cohort mismatch",
            )
            selected = requests[budget, length, width][arm]
            for case in g["case_ids"]:
                payload = raw[prefix + "requests/" + case + ".request.json"]
                key = (
                    plan,
                    int(name[-1]),
                    g["name"],
                    case,
                    sha256(payload).hexdigest(),
                )
                check(key not in selected, "Duplicate submitted request")
                selected[key] = rows[case]
            groups[budget, length, width, arm].append(
                cohort(name, g, rows, commits, phases[g["name"]], plan)
            )
    cells = []
    for budget in (2, 8):
        for length in (1024, 8192, 24576):
            for width in (1, 4):
                ref = analysis["service"][f"{budget}gib"]["cells"][f"{length}-c{width}"]
                arms = {
                    a: sorted(
                        groups[budget, length, width, a],
                        key=lambda x: (x["pair"], x["group"]),
                    )
                    for a in ("off", "on")
                }
                matched(arms["off"], arms["on"])
                cell = dict(
                    kv_gib=budget,
                    prompt_tokens=length,
                    concurrency=width,
                    primary=(budget, length, width) == (2, 24576, 4),
                )
                for arm, batches in arms.items():
                    check(
                        isclose(
                            rate(batches),
                            ref[arm]["output_tokens_per_second"],
                            rel_tol=1e-12,
                        ),
                        "Pooled throughput mismatch",
                    )
                    counts = {
                        k: sum(g[k] for g in batches)
                        for k in (
                            "requests",
                            "triggered",
                            "transactions",
                            "phase_preemptions",
                            "cached",
                        )
                    }
                    check(
                        counts["requests"] == ref[arm]["successful_requests"]
                        and counts["cached"] == ref[arm]["cached_prompt_tokens"],
                        "Counts differ",
                    )
                    cell[arm] = dict(
                        **counts,
                        tok_s=rate(batches),
                        peak_kv=max(g["peak_kv"] for g in batches),
                        latency_s={
                            k: ref[arm][k + "_seconds"] for k in ("ttft", "tpot", "e2e")
                        },
                        cohorts=batches,
                    )
                cell["paired_latency"] = paired_latencies(
                    requests[budget, length, width]
                )
                cell["delta_pct"] = change(cell["off"]["tok_s"], cell["on"]["tok_s"])
                cell["pairs_pct"] = [
                    change(
                        *(
                            rate([g for g in arms[a] if g["pair"] == i])
                            for a in ("off", "on")
                        )
                    )
                    for i in (1, 2)
                ]
                for delta, pair in zip(cell["pairs_pct"], ref["pairs"], strict=True):
                    check(
                        isclose(
                            delta,
                            100 * (pair["throughput_ratio_on_over_off"] - 1),
                            abs_tol=1e-10,
                        ),
                        "Process pair mismatch",
                    )
                cells.append(cell)
    check(
        sum(len(c[a]["cohorts"]) for c in cells for a in ("off", "on")) == 144,
        "Incomplete formal inventory",
    )
    return dict(
        schema="studio-historical-effects/v1",
        mod="PyramidKV",
        version="0.4.0rc1",
        evidence="public_historical_service",
        source=REPORT.name,
        inventory_sha256=PIN,
        identity=analysis["identity"],
        model_revision=host["model_revision"],
        engine={k: v["commit"] for k, v in host["host_sources"].items()},
        contract_sha256=sha256(raw["contract.json"]).hexdigest(),
        original_contract_sha256=contract["previous_contract_sha256"],
        limits=analysis["limits"],
        coverage=verified["coverage"],
        cells=cells,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = extract(*verified_archive())
    with args.output.open("xb") as stream:
        stream.write(encode(report) + b"\n")


if __name__ == "__main__":
    main()
