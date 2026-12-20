"""Independently recheck Studio's per-position SuperLoad diagnostics against the reviewed raw campaign."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median

from studio_request_pairs import check, project
from vllm_hust_benchmark.studio_plan import LIMIT, decode, read
from vllm_hust_benchmark.studio_results import digest

PIN = "7ceef105e6877c9901b25820f73b6b10ad7376b6239d6f89756c562229ef0690"


def summary(values, result, paired=True):
    flat = [n for group in values for n in group]
    check(result["n"] == len(flat) == 6)
    check(
        result["faster"] == sum(x < 0 for x in flat)
        and result["slower"] == sum(x > 0 for x in flat)
        and result["unchanged"] == flat.count(0)
    )
    check(isclose(result["median_ms"], median(flat) / 1e6, rel_tol=0, abs_tol=1e-9))
    if paired:
        check(set(result["process_medians_ms"]) == {"1", "2"})
        for i, group in enumerate(values, 1):
            check(
                isclose(
                    result["process_medians_ms"][str(i)],
                    median(group) / 1e6,
                    rel_tol=0,
                    abs_tol=1e-9,
                )
            )


def verify(campaign, reviewed):
    check(sha256(campaign).hexdigest() == PIN)
    doc = decode(campaign)
    ledger = project(doc, PIN)
    check(
        reviewed["ledger_sha256"] == digest(ledger)
        and reviewed["campaign_sha256"] == PIN
    )
    for k in ("contract_id", "coverage", "source_sha256"):
        check(ledger[k] == reviewed[k])
    check(
        reviewed["origin"] == "historical"
        and reviewed["ranking_eligible"] is False
        and reviewed["baseline"] == "fifo"
        and not reviewed["baseline_issues"]
        and reviewed["binding"] == "plan_and_connector"
        and reviewed["new_inference"] == 0
        and reviewed["pairs"] == 2
        and reviewed["rounds"] == 3
    )
    check(reviewed["variants"].keys() == ledger["coverage"].keys())
    events = {
        (r["arm"], r["pair"], g["index"], e["key"]): e
        for r in doc["runs"]
        for g in r["rounds"]
        for e in g["events"]
    }
    check(len(events) == 192)
    metrics = dict(
        ttft=lambda e: e["first_token_ns"] - e["submitted_ns"],
        tail=lambda e: e["finished_ns"] - e["submitted_ns"],
        after_first=lambda e: e["finished_ns"] - e["first_token_ns"],
        submit_shift=lambda e: e["submitted_ns"],
    )
    counts = {}
    for arm, data in reviewed["variants"].items():
        check(
            data["component"] == "superload"
            and data["activation"] == "connector_policy"
            and not data["issues"]
            and data["absent_positions"] == 0
        )
        totals = Counter()
        for row, p in zip(
            data["positions"], doc["header"]["workload"]["plan"], strict=True
        ):
            check(
                all(
                    row[k] == p[k]
                    for k in ("ordinal", "planned_ns", "reload_bytes", "input_tokens")
                )
            )
            check(
                row["planned"]
                == row["clean_pairs"]
                == row["positive_counter_pairs"]
                == 6
                and row["deltas"]["tpot"] is None
                and not row["flags"]
            )
            changes = {}
            for name, value in metrics.items():
                changes[name] = [
                    [
                        value(events[arm, i, j, p["key"]])
                        - value(events["fifo", i, j, p["key"]])
                        for j in range(3)
                    ]
                    for i in (1, 2)
                ]
                if name == "submit_shift":
                    summary(changes[name], row[name], False)
                else:
                    summary(changes[name], row["deltas"][name])

            def sign(x):
                return "same" if x == 0 else "slower" if x > 0 else "faster"

            flags = Counter(
                f"{sign(a)}_first_{sign(b)}_finish"
                for first, end in zip(changes["ttft"], changes["tail"], strict=True)
                for a, b in zip(first, end, strict=True)
            )
            check(dict(flags) == row["first_and_finish"])
            totals.update(flags)
        counts[arm] = dict(totals)
    return dict(
        original_events=len(events), variants=counts, eligible_for_ranking=False
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("campaign", type=Path)
    cli.add_argument("review", type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            verify(
                read(args.campaign.absolute(), LIMIT),
                decode(read(args.review.absolute(), LIMIT)),
            ),
            sort_keys=True,
        )
    )
