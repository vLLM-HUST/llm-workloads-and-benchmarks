"""Independently check exported Studio hypotheses. Never run inference or accept a ranking."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

PINS = {
    "prefix-pressure-v1.json": "bc639ebb60cbed2f6d93ae21a88fc8946124ac68534d5712e7a36944cc9ebde7",
    "project-arrivals-v1.json": "75267a7c6ef03196b3b383201ba60aa97a18ec5a20acae5b3b76e747385c603e",
    "mod-routes-v1.json": "6edd588319736304fe305f8f699371c498ba2c9a065eb107655516ce224c1bae",
    "mod-sources-v1.json": "e138152d3376050dff88adc6eb30ccbc81bd11f40e64c4449840bf8f864130d7",
    "web/workload-data.js": "b74f184acf2884a88b1bba9c839af38c9a959dec3bdc352923db665e633cf911",
    "prefix-probe-v1.json": "0543985428bd6b2b2c3c52e626fbc1019417791d8aff3ffd87fc0c151c2b8cc6",
    "workload-manifests-v1.json": "da011d0dc8ff39c85b5a5862a3cc87175d063253c3cc483518a9c927283a031c",
}
CROSS = {
    "stateaxis-automatic-prefix-cache",
    "prefix-router-migration",
    "prefill-admission",
    "pyramidkv-ascend-migration",
    "kv-tiering-migration",
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(root, name):
    data = (root / name).read_bytes()
    require(sha256(data).hexdigest() == PINS[name], name)
    if name.endswith(".js"):
        data = data.removeprefix(b"Studio.workloadData=").removesuffix(b";\n")
    return json.loads(data)


def identities(records):
    out = defaultdict(dict)
    for row in records:
        if row["stage"] != "verified_generation":
            continue
        name = row["direction"] + "/" + row["use"]
        require(row["key"] not in out[name], "duplicate key")
        raw = json.dumps(
            row["local"],
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        out[name][row["key"]] = sha256(raw.encode()).hexdigest()
    return out


def revisit(rows):
    # Strictly earlier observations, with one token reserved for computation.
    return sum(
        count
        for length, _, ages, count in rows
        if length > 32 and any(depth >= 32 for depth, _ in ages)
    )


def check_diagnostic(diag, plan, candidates):
    require(diag["id"] == "prefill-admission", "wrong control")
    arms = {row["file"]: row for row in diag["groups"]}
    require(
        len(arms) == len(diag["groups"]) and arms.keys() == plan["groups"].keys(),
        "control scope",
    )
    positive = False
    for f, g in plan["groups"].items():
        events = g["events"]
        count = sum(
            1
            for i, (t, n) in enumerate(events)
            for u, k in events[:i]
            if abs(t - u) < 1000 and (k <= 256) != (n <= 256)
        )
        row = arms[f]
        require(
            row["sha256"] == g["sha256"]
            and row["rows"] == len(events)
            and count == row["pairs"],
            "control timing",
        )
        require(
            row["role"] in {"tradeoff", "delay_control", "unchanged_control"},
            "control role",
        )
        if count and row["role"] == "tradeoff":
            positive = True
    require((diag["id"] in candidates) == positive, "negative control nominated")
    return arms


def check_match(item, mod, uses, groups, samples, probes, arms=None):
    require(
        set(item) == {"id", "reason", "files", "direct"}, "unexpected score or field"
    )
    direct = bool(set(mod["uses"]) & set(uses))
    require(item["direct"] is direct and (direct or mod["id"] in CROSS), "association")
    require(
        mod["role"] == "optimization"
        and mod["evidence"]["visibility"] != "unverified"
        and item["id"] == mod["id"],
        "role",
    )
    require(item["reason"] and mod["condition"] and mod["why"], "missing justification")
    files = item["files"]
    require(
        0 < len(files) <= 2 and len({f["file"] for f in files}) == len(files),
        "group count",
    )
    for f in files:
        g = groups[f["file"]]
        require(
            f == {"file": g["file"], "sha256": g["sha"], "rows": g["n"]},
            "group identity",
        )
        metrics = {k: samples[v] for k, v in g["metrics"].items()}
        if not direct:
            require(
                g["file"].endswith(("requests.jsonl", "plan.jsonl"))
                and metrics["每秒到达量|条/窗"]["max"]
                and metrics["输入与输出预算之和|token"]["max"],
                "untimed cross-use",
            )
        kind = mod["match_rule"]
        why = item["reason"]
        if kind == "prefix":
            if f["file"] in probes:
                p = probes[f["file"]]
                n = revisit(p["rows"])
                require(
                    p["sha"] == g["sha"]
                    and n >= (1 if direct else 2)
                    and f"{n:,}/{g['n']:,}" in why,
                    "prefix count",
                )
            else:
                x = metrics["有更早访问的完整前缀块|块/条"]
                require(
                    x["sum"] >= 2 and f"{x['sum']:,} 个重访块次" in why, "block count"
                )
        elif kind == "distance":
            d = metrics["块重访距离|块"]["max"]
            require(f"{d:,}" in why and (direct or len(files) == 2), "distance")
        elif arms and item["id"] == "prefill-admission":
            arm = arms[g["file"]]
            require(
                arm["role"] == "tradeoff" and f"{arm['pairs']} 对长短输入" in why,
                "control mix",
            )
        elif kind in ("long", "compression", "mixed", "tail"):
            x = metrics["输入长度|token"]
            require(x["max"] > 4096 and f"{x['max']:,}" in why, "length")
            if kind in ("mixed", "tail"):
                require(
                    x["min"] <= 4096 and metrics["每秒到达量|条/窗"]["max"] >= 2,
                    "mixed",
                )


def audit(doc, root):
    routes = doc["mod_routes"]
    matches = routes["mechanisms"]
    atlas = read(root, "mod-routes-v1.json")
    sources = read(root, "mod-sources-v1.json")
    materials = read(root, "workload-manifests-v1.json")
    plots = read(root, "web/workload-data.js")
    probes = read(root, "prefix-probe-v1.json")["entries"]
    timing = read(root, "project-arrivals-v1.json")
    require(timing.keys() == matches["controls"].keys(), "control coverage")
    mods = {m["id"]: m for m in routes["rows"]}
    require(
        len(mods) == len(routes["rows"]) == 84 and mods.keys() == sources.keys(),
        "catalog",
    )
    require(
        matches["source_sha256"] == PINS["mod-sources-v1.json"]
        and matches["groups_sha256"] == PINS["web/workload-data.js"],
        "receipt pins",
    )
    for row in atlas["rows"]:
        mod = mods[row["id"]]
        require(all(mod[k] == v for k, v in row.items()), "component identity")
        src = sources[row["id"]]
        require(all(mod["evidence"][k] == v for k, v in src.items()), "evidence")
        require(
            mod["evidence"]["repository"] == "https://github.com/" + src["repo"]
            and mod["evidence"]["report"]
            == "https://workbench.sage.org.ai/#/group-mods?researchMod=" + row["id"],
            "link",
        )
    ids = identities(doc["use_coverage"]["records"])
    require(
        ids == routes["config_ids"] and sum(map(len, ids.values())) == 1427, "bindings"
    )
    uses = defaultdict(set)
    for use, group in ids.items():
        for key in group.values():
            uses[key].add(use)
    require(
        len(uses) == 1397
        and uses.keys() == materials.keys() == matches["matches"].keys()
        and routes["config_uses"] == {k: sorted(v) for k, v in uses.items()},
        "configuration scope",
    )
    counts, states, directions, labels = Counter(), Counter(), defaultdict(set), {}
    for key, mapped in uses.items():
        links = matches["matches"][key]
        hit = {item["id"]: item for item in links}
        require(
            len(hit) == len(links) and hit.keys() <= mods.keys(),
            "duplicate or unknown match",
        )
        manifest = materials[key][0]
        group = [plots["groups"][i] for i in plots["lookup"][manifest]]
        by_file = {g["file"]: g for g in group}
        require(len(group) == len(by_file), "ambiguous group")
        arms = (
            check_diagnostic(matches["controls"][key], timing[key], hit)
            if key in timing
            else None
        )
        for mid, m in mods.items():
            related = bool(mapped.intersection(m["uses"]))
            if mid in hit:
                check_match(
                    hit[mid],
                    m,
                    mapped,
                    by_file,
                    plots["samples"],
                    probes.get(key, {}).get("files", {}),
                    arms,
                )
                label = "direct" if related else "cross_use"
                counts[mid] += 1
                for u in mapped:
                    directions[u].add(key)
            elif related and m["evidence"]["visibility"] == "unverified":
                label = "unverified_repository"
            elif m["role"] != "optimization":
                label = "other_role"
            else:
                label = "missing_signal" if related else "no_mapping"
            states[label] += 1
        labels[key] = [i["id"] for i in links]
    locomo = ids["E02/eviction"]["prefix_pair/locomo"]
    (tier,) = (
        r for r in matches["matches"][locomo] if r["id"] == "kv-tiering-migration"
    )
    case = read(root, "prefix-pressure-v1.json")
    require(
        {f["sha256"] for f in tier["files"]} == set(case["hashes"].values()),
        "LoCoMo order",
    )
    orders = case["measurements"]["32"]
    for mode in ("clustered", "round_robin"):
        for capacity in ("1024", "4096"):
            arm = orders[mode]["capacities"][capacity]
            require(sum(arm["per_request"]) == arm["hit_blocks"], "LRU totals")
    require(
        "集中访问命中 7,690，交错访问命中 0" in tier["reason"]
        and "分别命中 7,690 和 7,690" in tier["reason"],
        "LRU counterexample",
    )
    n = sum(bool(v) for v in labels.values())
    require(
        sum(states.values()) == len(mods) * len(uses)
        and matches["configurations"] == len(uses)
        and matches["component_links"] == sum(counts.values())
        and matches["with_evidence"] == n,
        "totals",
    )
    return dict(
        schema="studio-mechanism-audit/1",
        input_sha256=PINS,
        measured=False,
        bindings=1427,
        configurations=len(uses),
        matched=n,
        pair_states=states,
        components=len(mods),
        hypotheses=len(counts),
        matches_by_component=dict(sorted(counts.items())),
        by_use={
            u: [len(directions[u]), len(set(v.values()))]
            for u, v in sorted(ids.items())
        },
        shortlist_sha256=sha256(
            json.dumps(labels, sort_keys=True).encode()
        ).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "catalog", type=Path, help="Offline /studio/api/catalog JSON response"
    )
    parser.add_argument(
        "studio", type=Path, help="Installed llm_serving_workloads/studio directory"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            audit(json.loads(args.catalog.read_bytes()), args.studio),
            indent=2,
            ensure_ascii=False,
        )
    )
