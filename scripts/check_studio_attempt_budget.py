"""Bind counts, elapsed time, refusals and original scores to the same native task receipts."""

from hashlib import sha256
import json
from pathlib import Path
import sys

from check_studio_swe_quality import export, require
from check_studio_swe_grading import coverage
from check_studio_terminal_context import check
from check_studio_context_budget import refusal_floor


def wall(budget):
    keys = {"wall_seconds", "wall_budget_seconds"} & budget.keys()
    require(len(keys) == 1)
    value = budget[keys.pop()]
    require(type(value) is int and value == 1200)
    return value


def evidence(root, data, row):
    raw = (root / row["source"]).read_bytes()
    require(sha256(raw).hexdigest() == data["files"][row["source"]])
    return json.loads(raw)


def verify_counts(n, requests, rejected):
    require(type(n) is int and n > 0)
    if requests is None:
        require(rejected is None)
    else:
        require(
            type(requests) is int
            and type(rejected) is int
            and rejected in (0, 1)
            and n + rejected == requests
        )


def collect(swe, terminal):
    runs = export(swe)
    failures = check(terminal)
    require(runs["revision"] == failures["revision"])
    data = {"swe-bench-pro": [], "terminal-bench-2.1": []}
    for r in runs["cases"]:
        doc = evidence(swe, runs, r)
        budget = doc["budget"]
        require(budget["automatic_retries"] == 0 and budget["max_tokens"] == 4096)
        verify_counts(r["calls"], r["attempts"], r["rejected"])
        require((r["status"] == "ContextWindowExceededError") == (r["rejected"] == 1))
        tests = coverage(doc["grading"])
        missing = None if tests is None else sum(g["missing"] for g in tests.values())
        data["swe-bench-pro"].append(
            dict(
                source=r["source"],
                status=r["status"],
                recorded=r["calls"],
                seconds=r["seconds"],
                deadline=wall(budget),
                http=r["attempts"],
                rejected=r["rejected"],
                original=r["original"],
                submitted=r["submitted"],
                recovered=r["recovered"],
                missing_tests=missing,
            )
        )
    for key, r in failures["cases"].items():
        doc = evidence(terminal, failures, r)
        n = r["successful"]
        attempts = (
            doc["original_attempt"]["HTTP_requests"]
            if key == "async"
            else doc["HTTP_requests"]
        )
        verify_counts(n, attempts, r["rejected"])
        require(
            n - r["steps"] == doc.get("output_length_fallback", 0)
            and r["original_reward"] is None
        )
        data["terminal-bench-2.1"].append(
            dict(
                source=r["source"],
                status="ContextLengthExceededError",
                recorded=r["steps"],
                seconds=r["agent_seconds"],
                deadline=r["timeout"],
                http=attempts,
                rejected=r["rejected"],
                original=None,
                task=r["task"],
                extra=n - r["steps"],
                rejected_input_floor=refusal_floor(key, doc),
            )
        )
    for group in data.values():
        require(len(group) == len({r["source"] for r in group}))
        for r in group:
            require(0 < r["seconds"] <= r["deadline"] and 0 < r["recorded"] <= 100)
    return dict(
        revision=runs["revision"],
        sources={**runs["files"], **failures["files"]},
        cohorts=data,
        max_tokens=4096,
        executed=False,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            collect(*map(Path, sys.argv[1:])), separators=(",", ":"), sort_keys=True
        )
    )
