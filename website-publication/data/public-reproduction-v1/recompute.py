"""Offline arithmetic checks for the public, de-identified reproduction records."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path


def positive(x):
    if type(x) not in (int, float) or not math.isfinite(x) or x <= 0:
        raise ValueError("Expected a positive finite measurement")
    return x


def rate(arm):
    published = positive(arm["output_tokens_per_second"])
    if "output_tokens" not in arm or "duration_seconds" not in arm:
        return published, False
    value = positive(arm["output_tokens"]) / positive(arm["duration_seconds"])
    if not math.isclose(value, published, rel_tol=1e-8):
        raise ValueError(
            "Token count / measured duration disagrees with published throughput"
        )
    return value, True


def check_rates(node):
    if isinstance(node, list):
        return sum(check_rates(x) for x in node)
    if not isinstance(node, dict):
        return 0
    if node.get("output_tokens_per_second") is not None and (
        "duration_seconds" in node or "cohort_wall_seconds" in node
    ):
        seconds = positive(
            node.get("duration_seconds", node.get("cohort_wall_seconds"))
        )
        outputs = positive(
            node.get("output_tokens", node.get("successful_output_tokens"))
        )
        if not math.isclose(
            outputs / seconds, positive(node["output_tokens_per_second"]), rel_tol=1e-8
        ):
            raise ValueError("Invalid archived rate")
        return 1
    return sum(check_rates(v) for v in node.values())


def check_archives(items):
    checked = sum(check_rates(items[i]) for i in (*range(24, 34), 43))
    if checked != 168:
        raise ValueError("Missing time or token fields in archived evidence")
    for number in (31, 32):
        for p in items[number]["comparisons"]:
            a, b = (p[x]["aggregate"] for x in ("B0", "B1"))
            if number == 31:
                for ix, arm in zip((29, 30), (a, b)):
                    phase = items[ix]["phases"][p["phase"]]
                    for k in ("successful", "failed", "output_tokens"):
                        if (
                            phase["aggregate"][k] != arm[k]
                            or sum(x[k] for x in phase["windows"]) != arm[k]
                        ):
                            raise ValueError("A01 formal window totals do not match")
            ratio = positive(b["output_tokens_per_second"]) / positive(
                a["output_tokens_per_second"]
            )
            if not math.isclose(ratio, p["throughput_ratio"], rel_tol=1e-8):
                raise ValueError("Invalid tenant throughput ratio")
    screen = items[43]
    changes = 0
    for p in screen["context_comparisons"] + screen["task_comparisons"]:
        phase = p.get("phase", "joint200")
        a, b = (screen["cases"][p[x]][phase] for x in ("control", "candidate"))
        for k, v in p["relative_change_pct"].items():
            if not math.isclose(100 * (b[k] / positive(a[k]) - 1), v, abs_tol=1e-7):
                raise ValueError("C15 change disagrees with measurements")
            changes += 1
    if changes != 42:
        raise ValueError("Incomplete C15 comparisons")
    return checked, changes


def calculate(catalog):
    if catalog["schema"] != "public-reproduction/v1":
        raise ValueError("Wrong catalog version")
    items = {r["number"]: r["data"] for r in catalog["records"]}
    if len(catalog["records"]) != 50 or set(items) != set(range(1, 51)):
        raise ValueError("Incomplete record set")
    rows = []
    for number, count in zip(range(34, 42), (3, 7, 9, 5, 7, 7, 7, 9)):
        trials = items[number]["pairs"]
        if len(trials) != count:
            raise ValueError("Incomplete trial set")
        for pair in trials:
            a, raw_a = rate(pair["control"])
            b, raw_b = rate(pair["candidate"])
            rows.append(
                dict(
                    record=number,
                    workload=pair["workload"],
                    variant=pair.get("variant", ""),
                    control_tok_s=a,
                    candidate_tok_s=b,
                    throughput_change_pct=(b / a - 1) * 100,
                    equal_rate_cost_ratio=a / b,
                    control_recomputed=raw_a,
                    candidate_recomputed=raw_b,
                )
            )

    def extra(number, workload, variant, control, candidate):
        a, b = positive(control), positive(candidate)
        rows.append(
            dict(
                record=number,
                workload=workload,
                variant=variant,
                control_tok_s=a,
                candidate_tok_s=b,
                throughput_change_pct=(b / a - 1) * 100,
                equal_rate_cost_ratio=a / b,
                control_recomputed=False,
                candidate_recomputed=False,
            )
        )
        return b / a

    for number, expected, left, right in (
        (4, 5, "B0_output_tok_s", "B1_output_tok_s"),
        (5, 5, "native_output_tok_s", "PegaFlow_output_tok_s"),
        (7, 2, "baseline_tok_s", "BidKV_tok_s"),
        (44, 5, "native_output_tok_s", "candidate_output_tok_s"),
    ):
        points = items[number]["rows"]
        if len(points) != expected:
            raise ValueError("Incomplete MOD comparison")
        for j, p in enumerate(points, 1):
            label = p.get("task") or p.get("order") or "C" + str(p["concurrency"])
            gain = extra(number, label, str(j), p[left], p[right])
            # Published MOD throughput columns are rounded separately.
            if abs((gain - 1) * 100 - p["change_pct"]) > 0.00500001:
                raise ValueError("MOD change exceeds rounding tolerance")
    gdn = items[47]["separate_GDN_study"]["rows"]
    if len(gdn) != 2:
        raise ValueError("Missing GDN workload")
    for p in gdn:
        if not len(p["B0_output_tok_s"]) == len(p["B1_output_tok_s"]) == 3:
            raise ValueError("Expected three paired GDN runs")
        ratios = [
            extra(47, p["workload"], str(j), a, b)
            for j, (a, b) in enumerate(
                zip(p["B0_output_tok_s"], p["B1_output_tok_s"]), 1
            )
        ]
        if abs(statistics.mean(ratios) * 100 - p["mean_ratio_pct"]) > 0.02:
            raise ValueError("Check GDN mean ratio against rounded rates")
    fa = [
        extra(48, "FA", str(p["pair"]), p["off_output_tok_s"], p["on_output_tok_s"])
        for p in items[48]["pairs"]
    ]
    if (
        len(fa) != 3
        or abs(
            (statistics.geometric_mean(fa) - 1) * 100
            - items[48]["paired_geometric_change_pct"]
        )
        > 1e-7
    ):
        raise ValueError("Inconsistent FA paired geometric mean")
    for row in rows:
        for key in ("workload", "variant"):
            if not re.fullmatch(r"[a-zA-Z0-9][ a-zA-Z0-9_.→-]{0,80}|", row[key]):
                raise ValueError("Unexpected CSV label")
    arms = sum(
        int(p[k]) for p in rows for k in ("control_recomputed", "candidate_recomputed")
    )
    if arms != 76:
        raise ValueError("Incomplete token/time observations")
    return rows, arms, check_archives(items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "records",
        type=Path,
        nargs="?",
        default=Path(__file__).with_name("records.json"),
    )
    parser.add_argument("--sha256", help="Published SHA-256 of records.json")
    parser.add_argument("--csv", type=Path, help="Create a new paired-throughput CSV")
    args = parser.parse_args()
    source = args.records.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if args.sha256 and args.sha256.lower() != digest:
        parser.error("records.json SHA-256 mismatch")
    rows, arms, (archived, changes) = calculate(json.loads(source))
    print(f"records.json SHA-256 {digest}")
    for row in rows:
        print(
            f"{row['record']:02} {row['workload']} {row['variant']} {row['throughput_change_pct']:+.3f}%"
        )
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(rows)} paired ratios, {arms} rates checked from tokens/time")
    print(
        f"{archived} additional archived rate fields and {changes} C15 changes verified. Repeated observations are not independent runs."
    )
    print("Arithmetic only. No inference, scoring or device verification.")


if __name__ == "__main__":
    main()
