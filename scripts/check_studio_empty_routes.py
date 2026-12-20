"""Validate empty-route associations and independently reconstruct the new pipeline controls."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
import runpy

from vllm_hust_benchmark.studio_plan import canonical, decode
from vllm_hust_benchmark.studio_registered_plan import verify
from vllm_hust_benchmark.studio_structured import inspect
from vllm_hust_benchmark.studio_trial_binding import pipeline_review

audit = runpy.run_path(str(Path(__file__).with_name("check_studio_mod_matches.py")))
require = audit["require"]
PIN = "dbd3fcea14ed1bb06e58f78b128b0aa1265d9bf1d785889caa9453462e12e01d"


def pipeline(folder, cid):
    receipt = verify(cid, folder / cid)
    info = inspect(folder / cid, cid, receipt["manifest_sha256"])
    group = info["files"]["candidate.plan.jsonl"]["sha256"]
    control = pipeline_review(folder / cid, dict(receipt, group_sha256=group))
    return info, dict(
        control,
        config_id=cid,
        view=info["view"],
        requests_sha256=info["requests_sha256"],
    )


def same_input(source, target):
    require(
        source["recipe"] in ("H01", "H06", "H07") and target["recipe"] == "H02",
        "direction",
    )
    require(
        all(
            source[k] == target[k]
            for k in ("view", "requests_sha256", "output_cap", "selection")
        ),
        "request or view drift",
    )
    require(
        source["files"]["baseline.plan.jsonl"]["sha256"]
        != target["files"]["baseline.plan.jsonl"]["sha256"],
        "expected distinct plans",
    )


def check_served(mechanisms, rows):
    published = mechanisms.get("followups")
    require(
        canonical(published) == canonical(rows),
        "served alternative routes differ from verified plans",
    )
    require(
        all(not mechanisms["matches"][cid] for cid in rows),
        "alternative promoted into recommendations",
    )


def check(doc, report, folder):
    root = files("llm_serving_workloads.studio")
    original = audit["audit"](doc, root)
    require(original["shortlist_sha256"] == PIN, "changed evidence set")
    registry = audit["read"](root, "workload-manifests-v1.json")
    plots = audit["read"](root, "web/workload-data.js")
    routes = doc["mod_routes"]
    matches = routes["mechanisms"]["matches"]
    groups = {}
    cited = defaultdict(set)
    peers = defaultdict(set)
    for cid, links in matches.items():
        groups[cid] = [plots["groups"][i] for i in plots["lookup"][registry[cid][0]]]
        if not links:
            continue
        for group in groups[cid]:
            if group["file"].endswith(".requests.jsonl"):
                peers[group["sha"]].add(cid)
        for link in links:
            for f in link["files"]:
                if f["file"].endswith(".requests.jsonl"):
                    cited[f["sha256"]].add((cid, link["id"]))
    controls = {}
    rows = {}
    sources = defaultdict(dict)
    counts = Counter()
    for cid, hits in matches.items():
        if hits:
            continue
        common = []
        for g in groups[cid]:
            pin = g["sha"]
            if g["file"].endswith(".requests.jsonl") and peers.get(pin):
                common.append(
                    dict(
                        file=g["file"],
                        sha256=pin,
                        peers=sorted(peers[pin]),
                        cited=sorted(cited[pin]),
                    )
                )
        uses = routes["config_uses"][cid]
        kind = "shared_only" if common else "no_shared_request"
        if any(f["cited"] for f in common):
            kind = "cited_elsewhere"
        alt = None
        if any(use in ("H01/main", "H06/main", "H07/main") for use in uses):
            info = inspect(
                folder / cid, cid, verify(cid, folder / cid)["manifest_sha256"]
            )
            dest = routes["config_ids"]["H02/main"]["pulse_pair/H02/" + info["view"]]
            if dest not in controls:
                controls[dest] = pipeline(folder, dest)
            target, alt = controls[dest]
            same_input(info, target)
            require(
                any(
                    dest in x["peers"] and x["sha256"] == info["requests_sha256"]
                    for x in common
                ),
                "request counterpart missing",
            )
            sources[dest][info["recipe"]] = cid
            kind = "pipeline_replan"
        counts[kind] += 1
        rows[cid] = dict(uses=uses, files=common, alternative=alt, kind=kind)
    expected = dict(rows=rows, totals=counts, ranking_eligible=False)
    require(
        canonical(expected) == canonical(report),
        "route report differs from frozen files",
    )
    if "followups" in routes["mechanisms"]:
        check_served(routes["mechanisms"], rows)
    require(
        len(controls) == 36
        and all(set(ids) == {"H01", "H06", "H07"} for ids in sources.values()),
        "incomplete pipeline set",
    )
    views = []
    for dest, (_, alt) in sorted(controls.items()):
        views.append(
            dict(
                view=alt["view"],
                source_configs=sources[dest],
                target_config=dest,
                requests_sha256=alt["requests_sha256"],
                pair_sha256=alt["pair_sha256"],
                mean_break_even=[x["mean_break_even"] for x in alt["margin"]],
            )
        )
    return dict(
        schema="studio-empty-review/1",
        shortlist_sha256=PIN,
        totals=counts,
        report_sha256=sha256(canonical(expected)).hexdigest(),
        configurations=len(matches),
        verified_directories=len(controls) + counts["pipeline_replan"],
        stage2_cost_ratios=[0.5, 1, 2],
        views=sorted(views, key=lambda x: x["view"]),
        executed=False,
        ranking_eligible=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("catalog", "report", "plans"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = check(
        decode(args.catalog.read_bytes()), decode(args.report.read_bytes()), args.plans
    )
    print(json.dumps(result, sort_keys=True, indent=2))
