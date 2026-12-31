"""Keep HLE review consensus separate from all frozen scores."""

import json
import runpy
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(str(ROOT / "reports/hle-supplement-20261231/recompute.py"))
score = MODULE["score"]


def inputs():
    rows = MODULE["rows"]
    votes = json.loads(
        (MODULE["PUB"] / "data/hle-blind-review-20261231-v1.json").read_bytes()
    )["rows"]
    return (
        rows(MODULE["RECHECK"], "decisions.csv"),
        rows(MODULE["CAP"], "pairs.csv"),
        votes,
    )


def test_reproduce_public_supplement():
    doc = MODULE["generate"]()
    assert doc == json.loads(MODULE["OUTPUT"].read_bytes())
    assert (
        doc["formal_pair"] is False
        and doc["score_updates"] == 0
        and doc["denominator"] == 200
    )
    assert len(doc["sources"]) == 6
    scores = doc["scores"]
    expected = {
        "official-0.23.0": (30, 55, 0, 2, 55, 21, 34),
        "candidate-0.28.0rc1-source": (33, 57, 0, 2, 57, 17, 40),
        "official-0.30.0": (30, 51, 1, 1, 52, 17, 35),
        "r4B0": (33, 59, 0, 3, 59, 19, 40),
        "r4B1": (34, 61, 2, 2, 63, 19, 44),
    }
    assert set(scores) == set(expected)
    for name, row in scores.items():
        assert (
            tuple(
                row[k]
                for k in (
                    "original",
                    "rejudged",
                    "added_correct",
                    "added_incorrect",
                    "correct",
                    "gold",
                    "revision",
                )
            )
            == expected[name]
        )
        assert row["correct"] + row["incorrect"] == 200
    assert [
        scores["r4B1"][key] - scores["r4B0"][key]
        for key in ("original", "rejudged", "correct")
    ] == [1, 2, 4]
    assert sum(v["correct"] for v in scores.values()) == 286
    assert sum(v["incorrect"] for v in scores.values()) == 714
    refs = doc["references"]
    assert {
        k: (
            v["B0"]["correct"],
            v["B1"]["correct"],
            v["B0"]["unresolved"],
            v["B1"]["unresolved"],
        )
        for k, v in refs.items()
    } == {
        "r6": (54, 49, 3, 2),
        "r8": (57, 52, 1, 1),
        "r9": (57, 54, 1, 3),
        "r10": (48, 64, 3, 2),
        "r11": (55, 59, 2, 1),
    }


def test_only_rejudged_pending_can_change():
    decisions, pairs, votes = inputs()
    result = score(decisions, pairs, votes)
    assert result == score(decisions[::-1], pairs[::-1], votes[::-1])
    assert sum(r["new"] == "unresolved" for r in decisions) == 13
    assert sum(r["new"] == "correct" for r in decisions) == 283
    # The cap accepted this answer but both reviews rejected it.
    suspect = next(
        r for r in votes if r["run"] == "official-0.23.0" and r["probe"] == 1
    )
    assert (
        suspect["capped"] == "correct" and result[suspect["run"]]["added_correct"] == 0
    )
    suspect["capped"] = "incorrect"
    assert score(decisions, pairs, votes) == result
    # R4 B1 #4 was originally correct. Count it only once from the recheck.
    saved = next(
        r
        for r in pairs
        if r["run"] == "r4B1" and r["probe"] == "4" and r["cohort"] == "target"
    )
    before = next(r for r in decisions if r["pair_sha256"] == saved["pair_sha256"])
    assert before["old"] == "correct" and before["new"] == "unresolved"
    assert result["r4B1"]["correct"] == result["r4B1"]["rejudged"] + 2


@pytest.mark.parametrize(
    "fault",
    [
        "split",
        "invalid",
        "missing",
        "duplicate",
        "resolved",
        "reroute",
        "track",
        "switch",
        "control",
    ],
)
def test_reject_inconsistent_evidence(fault):
    decisions, pairs, votes = inputs()
    target = next(r for r in pairs if r["cohort"] == "target")
    if fault == "split":
        votes[0]["reviews"] = ["correct", "incorrect"]
    elif fault == "invalid":
        votes[0]["reviews"] = ["unresolved"] * 2
    elif fault == "missing":
        votes.pop()
    elif fault == "duplicate":
        votes[0] = votes[1]
    elif fault == "resolved":
        target["pair_sha256"] = next(
            r["pair_sha256"] for r in decisions if r["new"] != "unresolved"
        )
    elif fault == "reroute":
        target["run"] = "r4B1" if target["run"] != "r4B1" else "023"
    elif fault == "track":
        decisions[0]["track"] = "invalid"
    elif fault == "switch":
        votes[0]["probe"] = 99
    else:
        target["cohort"] = "main"
    with pytest.raises(ValueError):
        score(decisions, pairs, votes)
