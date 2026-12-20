"""Join a pinned local campaign by process pair, round and frozen request key. Never dispatch."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from vllm_hust_benchmark.studio_plan import LIMIT, decode, read
from vllm_hust_benchmark.studio_results import digest


def check(ok):
    if not ok:
        raise ValueError("Campaign binding or observation mismatch")


def pin(x):
    return type(x) is str and re.fullmatch("[a-f0-9]{64}", x)


def number(n, minimum=0):
    return type(n) is int and minimum <= n < 2**63


def observation(e, p, h):
    check(
        pin(e["request_id"])
        and e["payload_sha256"] == p["payload_sha256"]
        and number(e["planned_ns"])
        and e["planned_ns"] == p["planned_ns"]
    )
    state = e["status"]
    check(state in {"ok", "error", "timeout", "cancelled", "not_sent", "truncated"})
    start, received, first, last, end = [
        e[k]
        for k in (
            "submitted_ns",
            "received_ns",
            "first_token_ns",
            "last_token_ns",
            "finished_ns",
        )
    ]
    times = [t for t in (start, received, first, last, end) if t is not None]
    check(all(number(t) for t in times) and sorted(times) == times)
    check(
        not times
        if state == "not_sent"
        else number(start) and number(end) and end > start
    )
    count = e["output_tokens"]
    check(all(e[k] is None or number(e[k]) for k in ("input_tokens", "output_tokens")))
    check(e["output_sha256"] is None or pin(e["output_sha256"]))
    score = e["score"]
    check(score is None or type(score) in (int, float) and 0 <= score <= 1)
    check(
        last is None
        or (
            first is not None
            and number(count, 1)
            and ((count == 1 and first == last) or (count > 1 and last > first))
        )
    )
    check(
        first is None or h["clock"]["token_source"] in ("token_stream", "engine_stream")
    )
    check(e["trigger_count"] is None or number(e["trigger_count"]))
    check(e["loaded_bytes"] is None or number(e["loaded_bytes"]))
    if state == "ok":
        check(number(count, 1) and count <= p["max_tokens"])
    if state == "not_sent":
        check(not e["trigger_count"] and not count and not e["loaded_bytes"])
    q = h["quality"]
    if state != "ok":
        quality = None
    elif q["mode"] == "exact":
        quality = bool(
            p["expected_sha256"] and p["expected_sha256"] == e["output_sha256"]
        )
    else:
        check(q["mode"] == "scored")
        quality = e["score"] is not None and e["score"] >= q["minimum"]
    return dict(
        request=e["request_id"],
        status=state,
        quality=quality,
        trigger_count=e["trigger_count"],
        input_tokens=e["input_tokens"],
        output_tokens=count,
        loaded_bytes=e["loaded_bytes"],
        submitted_ns=start,
        lag_ns=start - p["planned_ns"] if start is not None else None,
        ttft_ns=first - start if first is not None else None,
        decode_ns=last - first if last is not None and count > 1 else None,
        duration_ns=end - start if start is not None else None,
    )


def index(doc):
    h = doc["header"]
    w, protocol = h["workload"], h["protocol"]
    check(
        h["schema"] == "studio-campaign/v1"
        and digest(h) == doc["contract_id"]
        and digest(w["plan"]) == w["plan_sha256"]
        and pin(doc["source_sha256"])
    )
    plan = {p["key"]: p for p in w["plan"]}
    check(len(plan) == len(w["plan"]) and 0 < len(plan) <= 100000)
    check(
        all(
            pin(p["key"])
            and pin(p["payload_sha256"])
            and number(p["ordinal"])
            and p["ordinal"] == i
            and number(p["max_tokens"], 1)
            and number(p["planned_ns"])
            for i, p in enumerate(w["plan"])
        )
    )
    arms = {a["id"]: digest(a) for a in doc["arms"]}
    check(2 <= len(arms) == len(doc["arms"]) <= 200 and protocol["baseline"] in arms)
    check(
        all(
            type(k) is str and re.fullmatch("[a-z0-9][a-z0-9_-]{0,95}", k) for k in arms
        )
    )
    check(
        all(number(protocol[k], 1) and protocol[k] <= 1000 for k in ("rounds", "pairs"))
    )
    # Do not expand the Cartesian product for missing runs.
    processes, receipts, runs = set(), set(), {}
    for run in doc["runs"]:
        k = (run["pair"], run["arm"])
        check(
            k not in runs
            and k[1] in arms
            and run["arm_sha256"] == arms[k[1]]
            and run["contract_id"] == doc["contract_id"]
            and number(k[0], 1)
            and k[0] <= protocol["pairs"]
        )
        for field, seen in (("process", processes), ("receipt_sha256", receipts)):
            key = run[field]
            check(pin(key) and key not in seen)
            seen.add(key)
        entries, seen, rounds = {}, set(), set()
        for group in run["rounds"]:
            i = group["index"]
            check(number(i) and i < protocol["rounds"] and i not in rounds)
            rounds.add(i)
            for event in group["events"]:
                q = (i, event["key"])
                check(
                    q not in entries
                    and event["key"] in plan
                    and event["request_id"] not in seen
                )
                seen.add(event["request_id"])
                entries[q] = observation(event, plan[event["key"]], h)
        runs[k] = entries
    return arms, runs


def project(doc, file_sha256):
    arms, runs = index(doc)
    header = doc["header"]
    protocol = header["protocol"]
    plan = header["workload"]["plan"]
    baseline = protocol["baseline"]
    slots = len(plan) * protocol["pairs"] * protocol["rounds"]
    ordinal = {p["key"]: p["ordinal"] for p in plan}
    observed = {}
    for (pair, arm), events in sorted(runs.items()):
        observed.setdefault(arm, {})[str(pair)] = [
            [i, ordinal[key], row] for (i, key), row in sorted(events.items())
        ]
    matches = {}
    for arm in arms:
        if arm == baseline:
            continue
        paired = only_base = only_variant = 0
        for pair in range(1, protocol["pairs"] + 1):
            before = runs.get((pair, baseline), {})
            after = runs.get((pair, arm), {})
            overlap = len(before.keys() & after.keys())
            paired += overlap
            only_base += len(before) - overlap
            only_variant += len(after) - overlap
        matches[arm] = dict(
            planned=slots,
            both=paired,
            baseline_only=only_base,
            variant_only=only_variant,
            neither=slots - paired - only_base - only_variant,
        )
    return dict(
        schema="studio-request-pairs/1",
        campaign_sha256=file_sha256,
        contract_id=doc["contract_id"],
        source_sha256=doc["source_sha256"],
        arms=arms,
        observations=observed,
        coverage=matches,
        ranking_eligible=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = read(args.campaign.absolute(), LIMIT)
    check(sha256(data).hexdigest() == args.sha256)
    result = project(decode(data), args.sha256)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(
            result,
            stream,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        stream.write("\n")
    print(json.dumps(result["coverage"], sort_keys=True))
