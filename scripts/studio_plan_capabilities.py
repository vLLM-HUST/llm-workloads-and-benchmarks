"""Offline audit for special plans. No timing inference from unresolved drain events."""

import argparse
from hashlib import sha256
from pathlib import Path

from vllm_hust_benchmark.studio_decisions import restricted
from vllm_hust_benchmark.studio_plan import canonical, decode, read, require, LIMIT
from vllm_hust_benchmark.studio_plan_records import inspect
from vllm_hust_benchmark.studio_registered_plan import verify
from vllm_hust_benchmark.studio_special_roster import jobs, export

RECEIPT = "b277808496050f52dd13d95ee6ac85fa1e837d1c574097c8267fd25e778d0a0b"


def pinned(path, pin):
    raw = read(path, LIMIT)
    require(sha256(raw).hexdigest() == pin)
    return raw


def compare(base, candidate):
    def members(rows):
        keyed = {r["key"]: r for r in rows}
        require(len(keyed) == len(rows) == 90)
        return keyed

    a, b = members(base), members(candidate)
    require(a.keys() == b.keys())
    online = []
    offline = {}
    for key, x in a.items():
        y = b[key]
        require(
            x["anchor"] == "run_start" and x["planned_ns"] == x["offset_ms"] * 1000000
        )
        if x["job"] is None:
            require(canonical(x) == canonical(y))
            online.append(x["offset_ms"])
        else:
            require(
                canonical(dict(x, anchor="after_online_drain", planned_ns=None))
                == canonical(y)
            )
            offsets = x["offset_ms"], x["deadline_offset_ms"]
            require(
                0 <= offsets[0] < offsets[1]
                and offline.setdefault(x["job"], offsets) == offsets
            )
    require(len(online) == 74 and len(offline) == 4)
    latest = max(online)
    slack = sorted(d - t for t, d in offline.values())
    return dict(
        online=len(online),
        conditional=90 - len(online),
        jobs=len(slack),
        latest_online_ms=latest,
        slack_ms=slack,
        missed_if_deadlines_fixed=sum(latest > x for x in slack),
        input_tokens=sum(x["input_tokens"] for x in base),
        baseline_sha256=sha256(canonical(base)).hexdigest(),
        candidate_sha256=sha256(canonical(candidate)).hexdigest(),
    )


def audit_one(root, cid):
    pin = verify(cid, root)["manifest_sha256"]
    m = decode(pinned(root / "manifest.json", pin))
    mode = m["spec"]["mode"]
    plans, requests = {}, {}
    for name, stamp in m["files_sha256"].items():
        if name.endswith(".requests.jsonl"):
            rows = list(map(decode, pinned(root / name, stamp).splitlines()))
            info = restricted(root, m, rows)
            require(info is not None)
            requests[name] = dict(scope=info["scope"], rows=len(rows), sha256=stamp)
        elif name.endswith((".jsonl", ".agent.json")):
            plans[name] = stamp
    summaries = inspect(root, pin, plans) if plans else {}
    require(requests or summaries)
    data = dict(
        manifest=pin,
        mode=mode,
        requests=requests,
        plans={
            name: dict(rows=row["rows"], sha256=row["sha256"])
            for name, row in summaries.items()
        },
    )
    if mode == "placement_pair" and m["spec"]["recipe"] == "I05":
        arms = [
            jobs(list(map(decode, pinned(root / name, plans[name]).splitlines())))
            for name in ("baseline.plan.jsonl", "candidate.plan.jsonl")
        ]
        data["drain"] = compare(*arms)
    if mode == "pro_pair" or (
        mode == "visual_control_pair"
        and m["spec"].get("source") == "TERMINAL_BENCH_2_1"
    ):
        data["special"] = sha256(canonical(export(cid, root, True))).hexdigest()
    return data


def selected(ids, directory, cid):
    require(len(ids) == len(set(ids)) == 170)
    if cid is not None:
        require(cid in ids)
        return {cid: directory.absolute()}
    return {key: directory.absolute() / key for key in ids}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inventory", type=Path)
    p.add_argument(
        "plans",
        type=Path,
        help="root of the sweep or the single registered plan directory",
    )
    p.add_argument("--config-id", help="verify only this frozen configuration")
    p.add_argument("--allow-materials", required=True, action="store_true")
    args = p.parse_args()
    source = decode(pinned(args.inventory.absolute(), RECEIPT))
    ids = source["other_ids"]
    results = {}
    for cid, path in selected(ids, args.plans, args.config_id).items():
        results[cid] = audit_one(path, cid)
    print(canonical(results).decode())
