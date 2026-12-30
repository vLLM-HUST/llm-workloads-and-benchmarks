"""Recompute the public HLE recheck from anonymized paired decisions and archived totals."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUB = HERE.parents[1] / "website-publication"
OUTPUT = PUB / "data/hle-judge-recheck-20261230-v1.json"
ARCHIVE = "data/five-datasets-standard-20261113/summary-public-v2.json"
KEYS = ("correct", "incorrect", "unresolved")
BASE = {
    "023": "official-0.23.0",
    "028": "candidate-0.28.0rc1-source",
    "030": "official-0.30.0",
}
IDS = (*BASE, "r4B0", "r4B1")
GROUPS = {"gold": 74, "revision": 126}


def require(cond, label):
    if not cond:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def source(key):
    if key in BASE:
        index = read(PUB / "data/engine-release-history-v1.json")
        ref = next(
            item["observations"]
            for item in index["comparison_baselines"]
            if item["id"] == BASE[key]
        )
        path = PUB / ref["path"]
        require(digest(path) == ref["sha256"], "observations")
        data = read(path)
        profile = next(p for p in data["profiles"] if p["id"] == "hle")
        require(
            data["baseline_id"] == BASE[key] and profile["arm"]["role"] == "B0",
            "baseline",
        )
        return (
            profile["quality"],
            data["original_campaign_seal_sha256"],
            profile["arm"]["source_seal_sha256"],
        )
    archive = read(PUB / ARCHIVE)
    profile = next(p for p in archive["datasets"] if p["id"] == "hle")
    arm = key[-2:]
    origin = next(
        row
        for row in archive["source_provenance"]["reused_origins"]
        if "hle-solver-" + arm in row["stages"]
    )
    return (
        profile["quality"][arm],
        origin["campaign_seal_sha256"],
        profile["arms"][arm]["source_stage_seal_sha256"],
    )


def status(row, side):
    value = row[side]
    count = int(row[side + "_tokens"])
    tail = int(row[side + "_whitespace"])
    kind = row[side + "_failure"]
    require(value in KEYS and 1 <= count <= 8192 and tail >= 0, "invalid outcome")
    if value == "unresolved":
        require(
            count == 8192 and kind in ("structure", "string"), "unclassified truncation"
        )
        require((tail > 6000) == (kind == "structure"), "whitespace classification")
    else:
        require(kind == "none" and tail <= 6000, "conflicting grade")
    return KEYS.index(value)


def summarize(key, meta, rows):
    q, seal, arm = source(key)
    require(
        q["scoring_policy"] == "strict_json"
        and meta["original_campaign_seal_sha256"] == seal,
        "wrong source",
    )
    require(meta["source_seal_sha256"] == arm, "solver seal")
    mode = (
        "exclude_cache_salt_only"
        if key in BASE
        else "exclude_cache_salt_and_added_confidence_bounds"
    )
    require(meta["request_comparison"] == mode, "request comparison")
    require(
        all(
            q[f] == meta[f]
            for f in ("solver_index_sha256", "judge_index_sha256", "contract_sha256")
        ),
        "index binding",
    )
    for name, value in meta.items():
        if name.endswith("_sha256"):
            require(re.fullmatch("[a-f0-9]{64}", value), name)
    require(
        meta["judge_index_sha256"] != meta["rejudge_index_sha256"],
        "unchanged judge index",
    )
    require(
        len(rows) == meta["matched_requests"] == meta["verified_streams"] == 200,
        "incomplete paired run",
    )
    require(
        len({r["pair_sha256"] for r in rows}) == 200
        and all(re.fullmatch("[a-f0-9]{64}", r["pair_sha256"]) for r in rows),
        "duplicate pair",
    )
    require({r["track"] for r in rows} == set(GROUPS), "unexpected track")
    tracks = {}
    results = {**meta, "tracks": tracks}
    for track, n in GROUPS.items():
        m = [[0] * 3 for _ in range(3)]
        selected = [r for r in rows if r["track"] == track]
        for row in selected:
            m[status(row, "old")][status(row, "new")] += 1
        official = q["tracks"][track]
        require(len(selected) == n == official["total"], "track size")
        require(
            sum(r["solver_finish"] == "length" for r in selected)
            == official["solver_truncated"],
            "solver truncation",
        )
        require(
            all(r["solver_finish"] in ("stop", "length") for r in selected),
            "solver completion",
        )
        old = dict(zip(KEYS, map(sum, m)))
        new = dict(zip(KEYS, map(sum, zip(*m))))
        require(
            old["correct"] == official["successes"]
            and old["unresolved"] == official["unresolved"]
            and old["correct"] + old["incorrect"] == official["graded"],
            "archived grades",
        )
        tracks[track] = {"total": n, "original": old, "rejudged": new, "transitions": m}
    for side in ("old", "new"):
        results[side + "_structural_tails"] = sum(
            r[side + "_failure"] == "structure" for r in rows
        )
        results[side + "_string_truncations"] = sum(
            r[side + "_failure"] == "string" for r in rows
        )
        results[side + "_completion_tokens"] = sum(
            int(r[side + "_tokens"]) for r in rows
        )
    return results


def generate():
    manifest = read(HERE / "runs.json")
    pairs = HERE / "decisions.csv"
    require(digest(pairs) == manifest["decisions_sha256"], "ledger digest")
    with pairs.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(
        len(rows) == 1000
        and {r["run"] for r in rows} == set(IDS) == set(manifest["runs"]),
        "missing runs",
    )
    require(len({r["pair_sha256"] for r in rows}) == 1000, "reused decision")
    results = {
        k: summarize(k, manifest["runs"][k], [r for r in rows if r["run"] == k])
        for k in IDS
    }
    for field in ("solver_index_sha256", "rejudge_index_sha256", "judge_index_sha256"):
        require(len({r[field] for r in results.values()}) == 5, field)
    return {
        "schema": "hle-judge-recheck/v1",
        "date": "2026-12-30",
        "judge": "full-answer-b1-20261117-r8",
        "policy": "xgrammar-bounded-whitespace-confidence-v2",
        "scoring_policy": "strict_json",
        "backend": "xgrammar",
        "disable_any_whitespace": True,
        "enable_thinking": False,
        "formal_pair": False,
        "max_tokens": 8192,
        "temperature": 0,
        "seed": 17,
        "concurrency": 16,
        "retries": 0,
        "confidence_bounds": [0, 100],
        "transition_order": list(KEYS),
        "decisions_sha256": manifest["decisions_sha256"],
        "baselines": {v: results[k] for k, v in BASE.items()},
        "historical_r4": {
            "source_path": ARCHIVE,
            "source_sha256": digest(PUB / ARCHIVE),
            "arms": {arm: results["r4" + arm] for arm in ("B0", "B1")},
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    data = generate()
    raw = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if cli.parse_args().write:
        OUTPUT.write_bytes(raw)
    require(OUTPUT.read_bytes() == raw, "recheck projection differs")
    print("Verified 5 x 200 HLE records", digest(OUTPUT))
