"""Reproduce the supplemental HLE comparisons from the frozen public vote ledger."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "website-publication/data"
OUTPUT = DATA / "hle-remaining-20261231-v1.json"
VERSIONS = ("r6", "r8", "r9", "r10initial", "r10native", "r10stable", "r10", "r11")
SIDES = ("B0", "B1")
TRACKS = {"gold": 74, "revision": 126}
SEALED = {"arms.json", "reviews.csv", "sr4.json"}


def require(condition, name):
    if not condition:
        raise ValueError(name)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def single(items, key):
    (item,) = [r for r in items if r["id"] == key]
    return item


def sources_and_checks(arms):
    sources = {}

    def load(name):
        source = DATA / name
        sources["data/" + name] = sha(source)
        return json.loads(source.read_bytes())

    prior = load("hle-supplement-20261231-v1.json")
    history = load("engine-release-history-v1.json")
    r6 = single(
        load("five-datasets-r6-20261114/summary-public-v3.json")["datasets"], "hle"
    )
    r11 = load("r11-comparison-coverage-v1.json")
    initial = json.loads(
        (HERE.parent / "r10-fixed-five-20261120/summary.json").read_bytes()
    )
    stages = json.loads(
        (
            HERE.parent / "r11-35b-steady-mixed-1536-full-20261126/summary.json"
        ).read_bytes()
    )["evidence"]["fixed_five_stage_seals"]
    trials = {
        "r10native": load("r10-native-rms-fixed-five-20261121/summary.json"),
        "r10stable": load("r10-contiguous-restore-fixed-five-20261121/summary.json"),
    }
    base = "original018-cann8.5.1"
    for release in VERSIONS:
        for side in SIDES:
            key = release + side
            arm = arms[key]
            correct, _, pending = map(sum, zip(*arm["stats"].values(), strict=True))
            if release in ("r6", "r8", "r9", "r10", "r11"):
                require(
                    prior["references"][release][side]
                    == dict(correct=correct, unresolved=pending),
                    key,
                )
            if release == "r6":
                seal = r6["arms"][side]["source_stage_seal_sha256"]
                require(r6["judge_phases"][side]["unresolved_grades"] == pending, key)
            elif release == "r11":
                role = base if side == "B0" else "r11"
                seal = r11["observations"][role]["hle"]["source_seal_sha256"]
                for stage in ("solver", "judge"):
                    require(
                        stages[f"hle-{stage}-{side}"]["seal_sha256"]
                        == arm[stage]["seal"],
                        key,
                    )
            else:
                if release in trials:
                    doc = trials[release]
                    row = doc["measurements"]["hle"][
                        "B0" if side == "B0" else "candidate"
                    ]
                else:
                    doc = (
                        initial
                        if release == "r10initial"
                        else single(history["entries"], release)
                    )
                    doc = single(doc["measurements"], "hle")
                    role = (
                        "B0"
                        if side == "B0"
                        else ("r10" if release == "r10initial" else release)
                    )
                    (row,) = [r for r in doc["arms"] if r["role"] == role]
                require(
                    doc["baseline_id"] == base
                    and row["requests"] == 200
                    and (correct, pending) == (row["correct"], row["unresolved"]),
                    key,
                )
                seal = row["source_seal_sha256"]
            require(arm["solver"]["seal"] == seal, key)
    return sources


def tally(arms, rows):
    """Count a repeat once per original arm. A split stays unresolved."""
    require(set(arms) == {v + s for v in VERSIONS for s in SIDES}, "arms")
    votes = {}
    judges = set()
    records = set()

    def valid(digest):
        return re.fullmatch("[0-9a-f]{64}", digest)

    for row in rows:
        run = row["run"]
        prompt = row["prompt_sha256"]
        judge = row["judge_record_sha256"]
        solver = row["solver_record_sha256"]
        require(
            run in arms
            and row["track"] in TRACKS
            and all(valid(x) for x in [prompt, judge, solver]),
            "identity",
        )
        require(judge not in judges and (run, solver) not in records, "duplicate")
        judges.add(judge)
        records.add((run, solver))
        for j in ("1", "2"):
            label = row["review_" + j]
            basis = row["basis_" + j]
            require(
                (label == "correct" and basis == "match")
                or (
                    label == "incorrect"
                    and basis
                    in ("different", "numerical", "incomplete", "rejected", "omitted")
                ),
                "decision",
            )
        decision = tuple(
            row[k] for k in ("review_1", "review_2", "basis_1", "basis_2", "track")
        )
        require(votes.setdefault(prompt, decision) == decision, "inconsistent reuse")
    pairs = {}
    for release in VERSIONS:
        pair = {}
        for side in SIDES:
            run = release + side
            arm = arms[run]
            group = [r for r in rows if r["run"] == run]
            tracks = arm["stats"]
            require(set(tracks) == set(TRACKS), "tracks")
            for track, n in TRACKS.items():
                c, w, u = tracks[track]
                require(
                    all(type(k) is int and k >= 0 for k in [c, w, u])
                    and c + w + u == n
                    and u == sum(r["track"] == track for r in group),
                    "coverage",
                )
            original = sum(v[0] for v in tracks.values())
            yes = sum(r["review_1"] == r["review_2"] == "correct" for r in group)
            no = sum(r["review_1"] == r["review_2"] == "incorrect" for r in group)
            pair[side] = dict(
                original=original,
                unresolved=len(group),
                added_correct=yes,
                added_incorrect=no,
                split=len(group) - yes - no,
                missing=0,
                correct=original + yes,
            )
        a, b = pair["B0"], pair["B1"]
        gap = (b["correct"] - a["correct"]) / 2
        pair.update(
            original_gap_pp=(b["original"] - a["original"]) / 2,
            gap_pp=gap,
            min_gap_pp=gap - a["split"] / 2,
            max_gap_pp=gap + b["split"] / 2,
        )
        pairs[release] = pair
    require((len(rows), len(votes)) == (29, 26), "population")
    return pairs, len(votes)


def development(pairs, sources):
    """SR variants use B1-r8 as control, outside the B0 versus B1 ledger."""
    path = "sr-development-results-v1.json"
    sources["data/" + path] = sha(DATA / path)
    catalog = json.loads((DATA / path).read_bytes())
    anchor = json.loads((HERE.parent / "b1-sr4-20261120/summary.json").read_bytes())
    record = json.loads((HERE / "sr4.json").read_bytes())
    ref = pairs["r8"]["B1"]
    require(catalog["control"] == "B1-r8" and ref["split"] == 0, "SR control")
    result = dict(control=catalog["control"], control_correct=ref["correct"])
    for key in ("sr2", "sr4"):
        hle = single(single(catalog["entries"], key)["rows"], "hle")
        base, candidate = hle["arms"]
        require(
            base["requests"] == candidate["requests"] == 200
            and (base["correct"], base["unresolved"])
            == (ref["original"], ref["unresolved"]),
            "R8 reuse",
        )
        pending = candidate["unresolved"]
        yes = no = 0
        if key == "sr2":
            require(hle["variant"] == "v2" and pending == 0, "SR2 v2")
        else:
            require(pending == 1 and record["track"] == "revision", "SR4 pending")
            for name in ("solver", "judge"):
                stage = anchor["five_suite_verification"]["hle-" + name]
                require(stage["seal_sha256"] == record[name]["seal"], "SR4 seal")
            for track, n in TRACKS.items():
                frozen = anchor["score_breakdown"]["hle-solver"]["candidate"]["tracks"][
                    track
                ]
                c, w, u = record["stats"][track]
                require(
                    (c + w + u, c, u) == (n, frozen["successes"], frozen["unresolved"]),
                    "SR4 counts",
                )
            require(
                candidate["correct"] == sum(a[0] for a in record["stats"].values()),
                "SR4 original",
            )
            votes = record["reviews"]
            require(
                len(votes) == 2 and set(votes) <= {"correct", "incorrect"}, "SR4 votes"
            )
            yes = int(votes == ["correct", "correct"])
            no = int(votes == ["incorrect", "incorrect"])
        result[key] = dict(
            original=candidate["correct"],
            unresolved=pending,
            added_correct=yes,
            added_incorrect=no,
            split=pending - yes - no,
            correct=candidate["correct"] + yes,
        )
    return result


def generate():
    entries = [
        line.split()
        for line in (HERE / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    ]
    require(
        len(entries) == len(SEALED) and {name for _, name in entries} == SEALED,
        "checksum inventory",
    )
    for digest, name in entries:
        require(sha(HERE / name) == digest, name)
    arms = json.loads((HERE / "arms.json").read_bytes())
    with (HERE / "reviews.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    pairs, unique = tally(arms, rows)
    sources = sources_and_checks(arms)
    sr = development(pairs, sources)
    return dict(
        schema="hle-remaining/v1",
        date="2026-12-31",
        denominator=200,
        formal_pair=False,
        score_updates=0,
        official_changed=False,
        sources=sources,
        development=sr,
        unique_prompts=unique,
        rows=len(rows),
        pairs=pairs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    raw = (json.dumps(generate(), indent=2, ensure_ascii=False) + "\n").encode()
    if parser.parse_args().write:
        OUTPUT.write_bytes(raw)
    require(OUTPUT.read_bytes() == raw, "publication")
    print("Verified HLE supplemental comparisons", sha(OUTPUT))
