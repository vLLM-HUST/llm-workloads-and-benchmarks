"""Recheck the published aggregates. Raw streams remain in controlled storage."""

import json
import re
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_hashes(value):
    if isinstance(value, list):
        for item in value:
            check_hashes(item)
    if isinstance(value, dict):
        for key, item in value.items():
            if key.endswith("_sha256"):
                if (
                    key == "settings_sha256"
                    and value.get("name") == "guard"
                    and item is None
                ):
                    continue
                require(re.fullmatch("[0-9a-f]{64}", item), "Invalid source digest")
            else:
                check_hashes(item)


def verify(data):
    check_hashes(data)
    require(
        data["status"] == "research-diagnostic"
        and data["producer_execution"] == "eager",
        "Diagnostic scope",
    )
    require(
        len(data["arms"]) == len({arm["name"] for arm in data["arms"]}) == 8,
        "Policy inventory",
    )
    total = [0] * 5
    for arm in data["arms"]:
        require(
            arm["producer_audit_rejected"] == (arm["name"] == "guard"),
            "Guard exclusion",
        )
        require([r["seed"] for r in arm["seeds"]] == [1225, 1226], "Paired seeds")
        for row in arm["seeds"]:
            require(
                row["online_requests"] == 100 and 0 <= row["changed_outputs"] <= 100,
                "Online population",
            )
            passed = 99 <= row["baseline_good"] <= row["mixed_good"] <= 100 and all(
                0 < row[f"mixed_{m}_p99_ms"] <= 1.05 * row[f"baseline_{m}_p99_ms"]
                for m in ("ttft", "tpot")
            )
            require(row["latency_pass"] == passed, "Latency gate mismatch")
            if arm["name"] != "early-yield":
                continue
            s, t = row["scored"], row["excluded"]
            require(
                row["completed"] == s["requests"] and row["tail"] == t["requests"] == 4,
                "Tail separation",
            )
            require(row["changed_outputs"] == 0 and passed, "Mixed comparison")
            require(
                row["baseline_pd_first_mismatches"]
                == row["mixed_pd_first_mismatches"]
                == 1,
                "Internal disagreements",
            )
            for counts in (s, t):
                require(
                    counts["requests"]
                    == sum(
                        counts[key]
                        for key in (
                            "whole_in_one_gap",
                            "only_between_chunks",
                            "with_chunk_resume",
                        )
                    ),
                    "Request partition",
                )
                require(
                    counts["chunks"]
                    == counts["chunks_in_one_gap"] + counts["resumed_chunks"],
                    "Chunk partition",
                )
                require(
                    counts["client_stream_between_online_prefills"]
                    <= counts["client_prefill_between_online_calls"]
                    <= counts["requests"],
                    "Client bounds",
                )
            for i, key in enumerate(
                (
                    "requests",
                    "whole_in_one_gap",
                    "only_between_chunks",
                    "with_chunk_resume",
                    "client_stream_between_online_prefills",
                )
            ):
                total[i] += s[key]
    require(total == [357, 252, 58, 47, 147], "Early-yield summary")
    print("Verified aggregate relationships across 16 paired comparisons.")


if __name__ == "__main__":
    verify(
        json.loads(Path(__file__).with_name("summary.json").read_text(encoding="utf-8"))
    )
