"""Validate offline cross-use checks from Studio. No model or live service access."""

from collections import Counter
from pathlib import Path
import argparse
import json


def require(ok, field):
    if not ok:
        raise ValueError(field)


def verify(routes, reports):
    candidates = routes["mechanisms"]["matches"]
    source = {m["id"]: m for m in routes["rows"]}
    totals = Counter()
    seen = set()
    profile = domain = None
    for r in reports:
        cid = r["config_id"]
        require(
            cid not in seen and cid in candidates, "duplicate or unknown configuration"
        )
        seen.add(cid)
        current = (r["settings"], r["target"])
        if profile is None:
            profile = current
        require(current == profile, "mixed profiles")
        require(routes["index"] == r["index"], "index mismatch")
        if r["cross_use_checks"]:
            if domain is None:
                domain = r["cross_use_assumptions"]
            require(domain == r["cross_use_assumptions"], "mixed assumptions")
        checks = {x["id"]: x for x in r["cross_use_checks"]}
        entries = {x["id"]: x for x in candidates[cid] if not x["direct"]}
        require(
            checks.keys() == entries.keys()
            and len(checks) == len(r["cross_use_checks"]),
            "missing decision",
        )
        for name in ("trial_top", "remaining", "excluded", "measured_top"):
            require(
                all(
                    x.get("component" if name == "measured_top" else "id")
                    for x in r[name]
                ),
                "missing identity",
            )
            require(
                all(
                    x.get("id") not in checks and x.get("component") not in checks
                    for x in r[name]
                ),
                "cross-use leak",
            )
        for key, x in checks.items():
            require(
                x["state"] in {"blocked", "needs_adapter", "needs_evidence"}
                and x["reason"]
                and x["eligible"] is False,
                "eligibility",
            )
            require(
                not set(source[key]["uses"]).intersection(routes["config_uses"][cid]),
                "registered use",
            )
            require(
                x["groups"] == [f["sha256"] for f in entries[key]["files"]],
                "wrong group",
            )
            p = r["settings"]
            blocked = bool(r["context_issue"])
            if key in {"prefix-router-migration", "stateaxis-automatic-prefix-cache"}:
                router = key == "prefix-router-migration"
                blocked |= (
                    not p["apc"] or r["cross_use_assumptions"]["domain"] == "private"
                )
                blocked |= p["stack"] != ("vllm-ascend" if router else "stateaxis") or (
                    router and p["replicas"] < 2
                )
            elif key == "pyramidkv-ascend-migration":
                blocked |= (
                    p["quality"] == "exact"
                    or p["stack"] != "vllm-ascend"
                    or not p["speculative"]
                    or not p["graphs"]
                    or not p["apc"]
                    or p["tp"] != 2
                    or p["pp"] != 1
                )
            if blocked:
                require(x["state"] == "blocked", "ignored condition")
            totals[x["state"]] += 1
    require(seen == candidates.keys(), "missing configuration")
    return dict(
        configurations=len(seen),
        pairs=sum(totals.values()),
        states=dict(totals),
        target=profile[1],
        settings=profile[0],
        assumptions=domain,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalog", type=Path)
    p.add_argument(
        "reports",
        type=Path,
        help="One trial-selection JSON per registered configuration",
    )
    args = p.parse_args()
    with args.reports.open() as f:
        print(
            json.dumps(
                verify(
                    json.loads(args.catalog.read_bytes())["mod_routes"],
                    map(json.loads, f),
                )
            )
        )
