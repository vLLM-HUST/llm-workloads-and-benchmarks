"""Rebuild the 11 acceptance populations from a local catalog and pinned evidence."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

GOALS = {"cost", "ttft", "tpot", "throughput", "memory", "tail"}
REVIEWS = {
    "fit": "fit_review",
    "offer": "offer_transport_review",
    "pair": "offer_pair_review",
    "release": "release_review",
    "science": "science_review",
    "pipeline": "pipeline_review",
}
PROVIDER = "2fb7d8905584b06df1098042144107282c8916a8"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    d = dict(pairs)
    check(len(pairs) == len(d), "duplicate JSON key")
    return d


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def digest(obj):
    return sha256(
        json.dumps(
            obj,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def check_members(row, expected):
    items = row["members"]
    check(
        items == sorted(expected) and len(set(items)) == len(items) == row["n"],
        "population mismatch",
    )
    check(row["sha256"] == digest(items), "population digest")


def check_permissions(doc, permissions):
    profiles = permissions["profiles"]
    baseline = set(profiles["readonly"]["tools"])
    check(len(baseline) == 46 and "mod_matches" in baseline, "readonly")
    check(
        not baseline.intersection(
            {"build", "status", "plan_profile", "shell", *REVIEWS.values()}
        ),
        "grant leak",
    )
    modes = {"readonly", "custom", "project", "science", "blocks", "combined"}
    check(
        profiles.keys() == modes.union("review_" + name for name in REVIEWS),
        "mode roster",
    )
    pairs = set()
    counts = 0
    for mode, profile in profiles.items():
        allowed = baseline.copy()
        if mode in {"project", "science", "blocks", "combined", "custom"}:
            allowed.update({"build", "status"})
            counts += 2
            if mode != "custom":
                allowed.add("plan_profile")
        if mode == "combined":
            allowed.update(REVIEWS.values())
        elif mode.startswith("review_"):
            allowed.add(REVIEWS[mode[7:]])
        check(
            sorted(allowed) == profile["tools"] == doc["tool_modes"][mode],
            "incorrect tools",
        )
        pairs.update(mode + "/" + tool for tool in allowed)
        counts += 56
    check(
        len(pairs) == permissions["tool_mode_count"]
        and counts == permissions["denials"],
        "mode totals",
    )
    check(doc["permissions_sha256"] == digest(permissions), "permission receipt")
    return pairs


def check_plan_index(catalog, doc, manifests):
    mapping = {}
    for row in catalog["use_coverage"]["records"]:
        if row["stage"] != "verified_generation":
            continue
        key = (row["direction"] + "/" + row["use"], row["key"])
        check(key not in mapping, "duplicate binding")
        mapping[key] = digest(row["local"])
    check(
        len(mapping) == 1427 and set(mapping.values()) == manifests.keys(),
        "configuration identities",
    )
    check(
        doc["registered_manifests_sha256"]
        == digest({k: v[0] for k, v in manifests.items()}),
        "manifest identity",
    )
    projects = catalog["project_five"]["datasets"]
    check(
        projects.keys() == doc["project_plans"].keys() and len(projects) == 5,
        "five projects",
    )
    plans = []
    default = []
    for k, p in projects.items():
        ids = {t: row["config_id"] for t, row in p.get("science_plans", {}).items()}
        configs = [x["config_id"] for x in p["defaults"]["configs"]]
        check(
            doc["project_plans"][k] == {"science": ids, "defaults": configs},
            "project binding",
        )
        plans.extend(ids.values())
        default.extend(configs)
    check(
        len(set(default)) == len(default) == 31 and set(default) <= manifests.keys(),
        "default role",
    )
    check(
        len(plans) == len(set(plans)) == 4
        and not set(plans).intersection(manifests)
        and sorted(plans) == doc["science_plans"],
        "science role",
    )
    return set(plans).union(manifests)


def verify(doc, catalog, permissions, release, lock, studio):
    check(
        doc["schema"] == "studio-acceptance-inventory/2"
        and doc["provider"] == PROVIDER,
        "version",
    )
    check(
        doc["release_eligible"] is False
        and doc["independent_passed"] == 0
        and doc["drawn"] == [],
        "early draw",
    )
    check(
        doc["kit"] == release["kit"] == permissions["candidate"] == lock["kit"],
        "candidate",
    )
    check(
        doc["commits"]
        == release["commits"]
        == {k: v["commit"] for k, v in lock["repos"].items()},
        "commit",
    )
    check(
        doc["http"] == release["windows_equal_stage_and_live"]
        and len(doc["http"]) == 7,
        "page pins",
    )
    files = lock["repos"]["suite"]["files"]
    for name in (
        "mod-routes-v1.json",
        "mod-sources-v1.json",
        "workload-manifests-v1.json",
    ):
        expected = files["src/llm_serving_workloads/studio/" + name]["sha256"]
        check(sha256((studio / name).read_bytes()).hexdigest() == expected, name)
    check(
        doc["mod_routes"]
        == sha256((studio / "mod-routes-v1.json").read_bytes()).hexdigest()
        and doc["mod_sources"]
        == sha256((studio / "mod-sources-v1.json").read_bytes()).hexdigest(),
        "components",
    )
    ids = check_plan_index(catalog, doc, read(studio / "workload-manifests-v1.json"))
    directions = catalog["direction_index"]["directions"]
    source = {r["id"]: r["scope"] for r in catalog["sources"]}
    topics = catalog["evolution"]["frontier"]["topics"]
    check(
        doc["scope"] == source and doc["scope_counts"] == Counter(source.values()),
        "missing restrictions",
    )
    check(
        doc["topic_factors"] == {r["id"]: r["allowed_focus"] for r in topics},
        "topic mapping",
    )
    uses = {r["id"]: [u["id"] for u in r["uses"]] for r in directions}
    check(
        doc["direction_uses"] == uses
        and doc["uses"] == sorted(k + "/" + u for k, v in uses.items() for u in v),
        "uses",
    )
    check(
        len(doc["goals"]) == len(GOALS) and set(doc["goals"]) == GOALS, "target roster"
    )
    expected = {
        "1": list(uses),
        "2": [r["ref"] for r in catalog["factor_index"]["factors"]],
        "3": list(source),
        "4": [],
        "5": [],
        "6": [f for topic in topics for f in topic["allowed_focus"]],
        "7": ["linux-aarch64/" + cid for cid in ids],
        "8": check_permissions(doc, permissions),
        "9": [],
        "10": [cid + "/" + goal for cid, goal in product(ids, GOALS)],
        "11": [
            r["id"]
            for r in read(studio / "mod-routes-v1.json")["rows"]
            if r["role"] == "optimization"
        ],
    }
    check(expected.keys() == doc["frames"].keys(), "gate roster")
    for k, v in expected.items():
        check_members(doc["frames"][k], v)
    check(doc["gaps"].keys() == {"4", "5", "7", "8", "9", "10"}, "unreported gaps")
    return dict(
        sha256=digest(doc),
        counts={k: len(v) for k, v in expected.items()},
        formal_draw=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for arg in ("inventory", "catalog", "permissions", "release", "lock", "studio"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            verify(
                read(args.inventory),
                read(args.catalog),
                read(args.permissions),
                read(args.release),
                read(args.lock),
                args.studio,
            )
        )
    )
