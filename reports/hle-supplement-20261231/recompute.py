"""Complete the archived HLE recheck in a separate, non-official score view."""

import argparse
import csv
import hashlib
import json
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUB = HERE.parents[1] / "website-publication"
OUTPUT = PUB / "data/hle-supplement-20261231-v1.json"
RECHECK = "hle-judge-recheck-20261230"
CAP = "hle-reasoning-cap-20261230"
BLIND = "hle-blind-review-20261231"
HISTORY = "data/engine-release-history-v1.json"
R6 = "data/five-datasets-r6-20261114/summary-public-v3.json"
R11 = "data/r11-comparison-coverage-v1.json"
TRACKS = {"gold": 74, "revision": 126}
N = sum(TRACKS.values())
RUNS = {
    "023": "official-0.23.0",
    "028": "candidate-0.28.0rc1-source",
    "030": "official-0.30.0",
    "r4B0": "r4B0",
    "r4B1": "r4B1",
}
LABELS = ("correct", "incorrect")


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def rows(directory, name):
    with (HERE.parent / directory / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def score(decisions, pairs, reviews):
    """Resolve exactly the pending records using the two blinded labels, never the cap."""
    by_pair = {r["pair_sha256"]: r for r in decisions}
    require(len(by_pair) == len(decisions) == N * len(RUNS), "population")
    votes = {(r["run"], r["probe"]): r["reviews"] for r in reviews}
    targets = [r for r in pairs if r["cohort"] == "target"]
    pending = {k for k, d in by_pair.items() if d["new"] == "unresolved"}
    require(
        len(targets) == len(pending) == len(votes) == len(reviews) == 13, "coverage"
    )
    replacements = {}
    for r in targets:
        key = r["pair_sha256"]
        require(key in pending and r["run"] == by_pair[key]["run"], "target identity")
        pending.remove(key)
        decision = votes.pop((RUNS[r["run"]], int(r["probe"])), None)
        require(
            decision
            and len(decision) == 2
            and decision[0] == decision[1]
            and decision[0] in LABELS,
            "consensus",
        )
        replacements[key] = decision[0]
    require(not pending and not votes, "incomplete mapping")
    scores = {}
    for run, name in RUNS.items():
        group = [r for r in decisions if r["run"] == run]
        require(
            len(group) == N and all(r["new"] in (*LABELS, "unresolved") for r in group),
            "run",
        )
        extra = [
            replacements[r["pair_sha256"]] for r in group if r["new"] == "unresolved"
        ]
        final = {
            r["pair_sha256"]: replacements.get(r["pair_sha256"], r["new"])
            for r in group
        }
        tracks = {}
        for track, n in TRACKS.items():
            subset = [final[r["pair_sha256"]] for r in group if r["track"] == track]
            require(len(subset) == n, "track")
            tracks[track] = subset.count("correct")
        correct = sum(tracks.values())
        old = sum(r["old"] == "correct" for r in group)
        baseline = sum(r["new"] == "correct" for r in group)
        require(correct == baseline + extra.count("correct"), "credit")
        scores[name] = dict(
            original=old,
            rejudged=baseline,
            added_correct=extra.count("correct"),
            added_incorrect=extra.count("incorrect"),
            correct=correct,
            incorrect=N - correct,
            **tracks,
        )
    return scores


def track_totals(tracks):
    for name, n in TRACKS.items():
        r = tracks[name]
        require(
            r["total"] == n == r["graded"] + r["unresolved"]
            and 0 <= r["successes"] <= r["graded"],
            "reference track",
        )
    return {
        key: sum(tracks[t][field] for t in TRACKS)
        for key, field in [("correct", "successes"), ("unresolved", "unresolved")]
    }


def references(history, r6, r11, recheck):
    base = "original018-cann8.5.1"
    require(r6["run_id"] == "five-datasets-r6-matched-20261114-r3", "R6")
    (profile,) = [r for r in r6["datasets"] if r["id"] == "hle"]
    refs = {
        "r6": {
            side: track_totals(profile["quality"][side]["tracks"])
            for side in ("B0", "B1")
        }
    }
    for release in ("r8", "r9", "r10"):
        (entry,) = [r for r in history["entries"] if r["id"] == release]
        (m,) = [r for r in entry["measurements"] if r["id"] == "hle"]
        require(
            m["baseline_id"] == base
            and m["candidate"] == release
            and m["control"] == "B0",
            "release identity",
        )
        refs[release] = {}
        for side, role in [("B0", "B0"), ("B1", release)]:
            (arm,) = [a for a in m["arms"] if a["role"] == role]
            require(
                arm["requests"] == N
                and 0 <= arm["correct"] <= N - arm["unresolved"] <= N,
                "history counts",
            )
            refs[release][side] = {
                "correct": arm["correct"],
                "unresolved": arm["unresolved"],
            }
    require(
        r11["paired_baseline"] == base
        and r11["release"] == "full-answer-b1-20261126-r11",
        "R11",
    )
    for run, record in recheck["baselines"].items():
        obs = r11["observations"][run]["hle"]
        require(
            obs["requests"] == N
            and obs["source_seal_sha256"] == record["source_seal_sha256"],
            "B0 source",
        )
    refs["r11"] = {
        side: track_totals(r11["paired_quality"]["hle"][side]) for side in ("B0", "B1")
    }
    return refs


def generate():
    sources = {}

    def read(path):
        raw = (PUB / path).read_bytes()
        sources[path] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def verified(directory):
        data = read(f"data/{directory}-v1.json")
        original = runpy.run_path(str(HERE.parent / directory / "recompute.py"))
        require(data == original["generate"](), directory)
        return data

    recheck = verified(RECHECK)
    verified(CAP)
    blind = verified(BLIND)
    scores = score(
        rows(RECHECK, "decisions.csv"), rows(CAP, "pairs.csv"), blind["rows"]
    )
    refs = references(read(HISTORY), read(R6), read(R11), recheck)
    return dict(
        schema="hle-supplement/v1",
        date="2026-12-31",
        formal_pair=False,
        score_updates=0,
        denominator=N,
        sources=sources,
        scores=scores,
        references=refs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    raw = (json.dumps(generate(), indent=2, ensure_ascii=False) + "\n").encode()
    if parser.parse_args().write:
        OUTPUT.write_bytes(raw)
    require(OUTPUT.read_bytes() == raw, "supplement")
    print("HLE supplement verified", hashlib.sha256(raw).hexdigest())
