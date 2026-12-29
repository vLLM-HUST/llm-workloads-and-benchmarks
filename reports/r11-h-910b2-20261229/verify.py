"""Recompute cohort arithmetic. Aggregate evidence cannot re-score requests or certify a pair."""

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent / "r11-35b-steady-mixed-1536-full-20261126" / "summary.json"


def check(value, expected):
    if value != expected:
        raise ValueError(f"Expected {expected!r}, got {value!r}")


def near(value, expected):
    if not math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Expected {expected}, got {value}")


def compare(row, historical, timed):
    current = row["H"]
    for name, source in [("B0", "B0"), ("R11", "B1")]:
        old = row[name]
        baseline = historical[source]
        if timed:
            metrics = baseline["metrics"]
            near(old["seconds"], metrics["duration_seconds"])
            check(old["output_tokens"], metrics["output_tokens"])
            for key in ("ttft_ms", "tpot_ms"):
                near(old["mean_" + key], metrics[key]["mean"])
        else:
            metrics = baseline
            near(
                old["seconds"],
                metrics[
                    "cohort_wall_seconds"
                    if "cohort_wall_seconds" in metrics
                    else "duration_seconds"
                ],
            )
            check(old["output_tokens"], metrics["successful_output_tokens"])
            for key in ("mean_ttft_ms", "mean_tpot_ms"):
                near(old[key], metrics[key])
        check(old["n"], metrics["successful"])
        near(old["tps"], metrics["output_tokens_per_second"])
        near(old["tps"], old["output_tokens"] / old["seconds"])
        for field in (
            "tps",
            "mean_ttft_ms",
            "mean_tpot_ms",
            "seconds",
            "output_tokens",
        ):
            near(
                row[f"change_vs_{name}_pct"][field],
                100 * (current[field] / old[field] - 1),
            )
    near(current["tps"], current["output_tokens"] / current["seconds"])
    if timed:
        check(len(row["windows"]), 5)
        check(sum(w["n"] for w in row["windows"]), current["n"])
        for w in row["windows"]:
            check(w["output_tokens"], 256 * w["n"])
            near(w["tps"], w["output_tokens"] / w["seconds"])
        check(current["output_tokens"], 256 * current["n"])
    else:
        check(current["n"], row["spec"][0])


def main():
    x = json.loads((HERE / "results.json").read_bytes())
    raw = HISTORY.read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(raw).hexdigest(), x["historical_source"]["summary_sha256"])
    baseline = json.loads(raw)
    check(x["mod_id"], "r11-v6-p0-p1")
    check(x["measurement"]["mixed_budget"], 3072)
    check(x["timed_executions"], 12)
    for field in ("rerun_R11", "rerun_B0", "formal_pair", "release_recommended"):
        check(x[field], False)
    check(set(x["full"]), set(baseline["fixed_five"]))
    for name, row in x["full"].items():
        compare(row, baseline["fixed_five"][name]["B0_and_B1"], False)
    check(sum(a["H"]["n"] for a in x["full"].values()), 672)
    records = {rec["phase"]: rec for rec in baseline["context_and_four_tenant_cohorts"]}
    ctx = x["context"]
    check(set(ctx["cases"]), set(records))
    for name, row in ctx["cases"].items():
        compare(row, records[name], True)
        print(
            f"{name}  {row['R11']['tps']:.2f} -> {row['H']['tps']:.2f} output tok/s  {row['change_vs_R11_pct']['tps']:+.2f}%"
        )
    graphs = ctx["target_graph_counts"]
    check(len(graphs["windows32"]), 5)
    check(len(graphs["32768-formal"]), 2)
    for rank, total in enumerate(graphs["32768-formal"]):
        active = [group[rank] for group in graphs["windows32"]]
        drain = graphs["drain32"][rank]
        for key in ("all", "shape3", "shape3072", "shape4096"):
            check(sum(w[key] for w in active) + drain[key], total[key])
        check((total["all"], total["shape3"], drain["shape3"]), (1868, 9, 9))
        check((active[0]["shape3072"], active[0]["all"]), (41, 361))
        check(
            tuple(sum(w[k] for w in active[1:]) for k in ("shape3072", "all")),
            (898, 1386),
        )
    windows = ctx["cases"]["32768-formal"]["windows"]
    check([w["n"] for w in windows], [24, 18, 20, 23, 19])
    for key in ("tpot95", "tpot99"):
        samples = [w[key] for w in windows]
        ratio = max(samples) / min(samples)
        near(ctx["spread32"][key], ratio)
        check(ratio > 1.25, True)
        print(f"32K {key} spread {ratio:.3f} exceeds 1.25")
    check(x["gates"]["4.3"], [True, False])
    check(ctx["final_numeric"], False)
    compute = x["compute"]["H"]
    check(len(compute["repetitions"]), 3)
    seconds = sum(float(t["T_seconds"]) for t in compute["repetitions"])
    near(seconds, float(compute["T_seconds"]))
    lower = compute["F_interval"][0] / seconds
    upper = compute["reference_F_interval"][1] / float(
        compute["reference_seconds_lower"]
    )
    near(float(compute["efficiency_lower_percent"]), 100 * lower / upper)
    rental = x["rental"]
    rate = rental["monthly_per_card_cny"] * rental["cards"] / (86400 * rental["days"])
    cost = rental["four_tenant"]["cny_per_million_output"]
    tenant = ctx["cases"]["multi-tenant-formal"]
    check(len(tenant["tenants"]), 4)
    check(sum(tenant["tenants"]), tenant["H"]["n"])
    for name in ("H", "R11", "B0"):
        near(cost[name], rate * 1_000_000 / tenant[name]["tps"])
    near(
        rental["four_tenant"]["reduction_vs_B0_pct"], 100 * (1 - cost["H"] / cost["B0"])
    )
    print(
        f"3 native runs {seconds:.3f}s, 4 tenants CNY {cost['H']:.4f}/M output tokens"
    )
    print("Aggregate arithmetic verified. Research comparison only.")


if __name__ == "__main__":
    main()
