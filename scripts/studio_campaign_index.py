"""Index local Studio campaign files that share the exact baseline runs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from vllm_hust_benchmark.studio_plan import LIMIT, canonical, decode, read
from vllm_hust_benchmark.studio_results import digest


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def identity(doc):
    header = doc["header"]
    protocol = header["protocol"]
    base = protocol["baseline"]
    arms = [a for a in doc["arms"] if a["id"] == base]
    runs = sorted((r for r in doc["runs"] if r["arm"] == base), key=lambda r: r["pair"])
    check(
        header["schema"] == "studio-campaign/v1"
        and digest(header) == doc["contract_id"],
        "Changed contract",
    )
    check(
        len(arms) == 1
        and len(runs) == protocol["pairs"]
        and all(r["pair"] == i for i, r in enumerate(runs, 1)),
        "Incomplete baseline",
    )
    check(
        doc["origin"] in ("historical", "measured", "fixture", "simulation"),
        "Unknown origin",
    )
    return dict(
        origin=doc["origin"],
        contract_id=doc["contract_id"],
        baseline_sha256=digest([arms[0], runs]),
    )


def groups(sources):
    """Partition before checking overlap. No ordering across servers or baselines."""
    check(1 <= len(sources) <= 199, "Expected 1 to 199 submissions")
    batches = {}
    seen = set()
    for path, pin in sources:
        raw = read(Path(path).absolute(), LIMIT)
        check(
            sha256(raw).hexdigest() == pin and pin not in seen,
            "Changed or duplicate file",
        )
        seen.add(pin)
        doc = decode(raw)
        key = identity(doc)
        batch = batches.setdefault(digest(key), dict(**key, files=[], total_bytes=0))
        batch["files"].append(pin)
        batch["total_bytes"] += len(raw)
    for batch in batches.values():
        batch["files"].sort()
        batch["next"] = (
            "review_single"
            if len(batch["files"]) == 1
            else "over_budget"
            if batch["total_bytes"] > LIMIT
            else "check_merge"
        )
    return dict(
        schema="studio-campaign-groups/1",
        groups=[batches[k] for k in sorted(batches)],
        reviewed=False,
        ranking_eligible=False,
    )


def index(sources):
    check(2 <= len(sources) <= 199, "Expected 2 to 199 submissions")
    group = None
    variants, pins, processes, receipts = set(), set(), set(), set()
    remaining = LIMIT
    for path, pin in sources:
        raw = read(Path(path).absolute(), remaining)
        remaining -= len(raw)
        check(
            sha256(raw).hexdigest() == pin and pin not in pins,
            "Changed or duplicate file",
        )
        pins.add(pin)
        doc = decode(raw)
        current = identity(doc)
        if group is None:
            group = current
        check(
            group == current,
            "Separate different origins, contracts or baseline evidence",
        )
        base = doc["header"]["protocol"]["baseline"]
        ids = [a["id"] for a in doc["arms"] if a["id"] != base]
        check(
            ids and len(set(ids)) == len(ids) and variants.isdisjoint(ids),
            "Variant overlap",
        )
        variants.update(ids)
        check(len(variants) <= 199, "Too many variants")
        for run in doc["runs"]:
            if run["arm"] == base and len(pins) > 1:
                continue
            check(
                run["arm"] in [base, *ids]
                and run["process"] not in processes
                and run["receipt_sha256"] not in receipts,
                "Unknown arm or reused evidence",
            )
            processes.add(run["process"])
            receipts.add(run["receipt_sha256"])
    return dict(schema="studio-campaign-index/1", **group, files=sorted(pins))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", action="append", nargs=2, required=True, metavar=("PATH", "SHA256")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--partition", action="store_true", help="List separate baseline groups only"
    )
    args = parser.parse_args()
    record = groups(args.source) if args.partition else index(args.source)
    content = canonical(record) + b"\n"
    with args.output.open("xb") as stream:
        stream.write(content)
    print(
        json.dumps(
            dict(
                schema=record["schema"],
                files=len(args.source),
                document_sha256=sha256(content).hexdigest(),
                reviewed=False,
            )
        )
    )
