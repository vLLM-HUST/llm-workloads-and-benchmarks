"""Inspect a local transport journal without attempting recovery or sending requests."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .studio_plan import decode, read
from .studio_results import digest
from .studio_transport import ensure


def inspect_run(folder, *, journal_sha256=None):
    folder = folder.resolve()
    journal = read(folder / "journal.jsonl", 64 << 20)
    if journal_sha256 is not None:
        ensure(sha256(journal).hexdigest() == journal_sha256)
    # A torn last entry may conceal a dispatch. Never treat it as evidence of non-delivery.
    lines = journal.split(b"\n")
    torn = bool(lines.pop())
    meta = decode(lines[0])
    ensure(meta["approval"] == digest(meta["header"]))
    from .studio_trial_binding import check_pair

    trial = {}
    pair = check_pair(meta["header"])
    if pair is not None:
        trial["offer_pair"] = pair
    if "offer_trial" in meta["header"]:
        from .studio_trial_binding import receipt_trial

        trial["trial_binding_sha256"] = receipt_trial(meta["header"])[3]
    plan = meta["header"]["workload"]["plan"]
    dispatched, resolved = set(), {}
    counts = Counter()
    closed = False
    traced = meta["header"].get("schema") == "studio-transport/v5"
    intents = {}
    for line in lines[1:]:
        row = decode(line)
        ensure(not closed)
        if row.get("closed") is True:
            ensure(
                set(row) == {"closed", "counts"}
                and all(type(n) is int for n in row["counts"].values())
            )
            ensure(row["counts"] == dict(counts) and len(resolved) == len(plan))
            closed = True
            continue
        index = row.get("index", row.get("dispatch"))
        ensure(type(index) is int and 0 <= index < len(plan) and index not in resolved)
        if "dispatch" in row:
            keys = {"dispatch", "key", "wire_sha256"}
            ensure(
                set(row)
                == (keys | {"batch", "records", "begin_ns"} if traced else keys)
            )
            ensure(
                index not in dispatched
                and plan[index]["key"] == row["key"]
                and row["wire_sha256"] == meta["header"]["wire_sha256"][index]
            )
            if traced:
                intents[index] = {k: row[k] for k in ("batch", "records", "begin_ns")}
            dispatched.add(index)
        else:
            event = row["event"]
            ensure(event["key"] == plan[index]["key"])
            status = event["status"]
            ensure(status in {"ok", "timeout", "error", "truncated", "not_sent"})
            ensure(status == "not_sent" or index in dispatched)
            if traced:
                stamp = row["dispatch_timing"]["commit"]
                ensure((stamp is None) == (index not in intents))
                if stamp is not None:
                    ensure(
                        digest(intents[index])
                        == digest({k: stamp[k] for k in intents[index]})
                    )
            counts[status] += 1
            resolved[index] = row
    final = folder / "result.json"
    result_hash = None
    if final.exists():
        ensure(closed and not torn)
        raw = read(final, 64 << 20)
        version = meta["header"]["schema"]
        ensure(
            version
            in (
                "studio-transport/v1",
                "studio-transport/v2",
                "studio-transport/v3",
                "studio-transport/v4",
                "studio-transport/v5",
            )
        )
        expected = dict(
            meta,
            schema=version.replace("transport/", "transport-result/"),
            rows=[resolved[i] for i in range(len(plan))],
        )
        ensure(digest(decode(raw)) == digest(expected))
        result_hash = sha256(raw).hexdigest()
    return dict(
        **trial,
        planned=len(plan),
        outcomes=dict(counts),
        unresolved=len(plan) - len(resolved),
        dispatch_without_result=sorted(dispatched - resolved.keys()),
        torn=torn,
        state="recorded" if result_hash else "unknown",
        sha256=result_hash,
        retry=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    try:
        report = inspect_run(parser.parse_args().folder)
    except (
        KeyError,
        IndexError,
        OSError,
        ArithmeticError,
        ValueError,
        TypeError,
        AttributeError,
        RecursionError,
    ):
        parser.error("Unknown state or inconsistent journal. Do not retry.")
    print(json.dumps(report))
    if report["state"] != "recorded":
        raise SystemExit(1)
