"""Check the blind-review supplement and its exact scope within the immutable cap trial."""

import json
from pathlib import Path
import runpy
import pytest


HERE = Path(__file__).resolve().parents[1] / "reports/hle-blind-review-20261231"
CODE = runpy.run_path(str(HERE / "recompute.py"))


def inputs():
    return (
        json.loads((CODE["PUB"] / "hle-reasoning-cap-20261230-v1.json").read_bytes()),
        CODE["csv_rows"](CODE["SOURCE"] / "pairs.csv"),
        CODE["csv_rows"](HERE / "reviews.csv"),
    )


def test_unchanged_scores_and_full_coverage():
    doc = CODE["generate"]()
    assert doc == json.loads(CODE["OUTPUT"].read_bytes())
    assert doc["formal_pair"] is False and doc["score_updates"] == 0
    assert doc["passes"] == 2
    assert doc["added"] == dict(
        n=9,
        capped_correct=3,
        review_correct=[3, 3],
        differences=[0, 0],
        split=0,
        to_correct=0,
        to_incorrect=0,
    )
    assert doc["combined"] == dict(
        n=13,
        capped_correct=4,
        review_correct=[3, 3],
        differences=[1, 1],
        split=0,
        to_correct=0,
        to_incorrect=1,
    )
    assert [
        (x["run"], x["probe"]) for x in doc["rows"] if x["capped"] != x["reviews"][0]
    ] == [("official-0.23.0", 1)]
    assert [
        (x["run"], x["probe"])
        for x in doc["rows"]
        if x["hit"] and x["reviews"][0] == "correct"
    ] == [("official-0.30.0", 1), ("r4B1", 2), ("r4B1", 4)]


def test_review_join_is_by_pair():
    cap, source, follow = inputs()
    joined = CODE["join"](cap, source, follow[::-1])
    assert joined == CODE["generate"]()["rows"]
    assert {x["pair_sha256"] for x in follow} == {
        x["pair_sha256"]
        for x in source
        if x["cohort"] == "target" and not x["review_1"]
    }
    assert (
        sum(
            x["B1_chars"] == x["B2_chars"] == "1024"
            for x in source
            if x["cohort"] == "target"
        )
        == 5
    )


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "missing",
        "control",
        "earlier",
        "id",
        "vote",
        "reason",
        "cap",
        "formal",
        "score",
    ],
)
def test_reject_inconsistent_supplement(fault):
    cap, source, follow = inputs()
    if fault == "duplicate":
        follow[0] = follow[1]
    elif fault == "missing":
        follow.pop()
    elif fault in ("control", "earlier"):
        chosen = next(
            x
            for x in source
            if (x["cohort"] == "main" if fault == "control" else x["review_1"] != "")
        )
        follow[0]["pair_sha256"] = chosen["pair_sha256"]
    elif fault == "id":
        follow[0]["probe"] = "0"
    elif fault == "vote":
        follow[0]["review_2"] = ""
    elif fault == "reason":
        follow[0]["basis_1"] = "unknown"
    elif fault == "cap":
        r = next(x for x in source if x["pair_sha256"] == follow[0]["pair_sha256"])
        r["B2"] = "incorrect" if r["B1"] == "correct" else "correct"
    elif fault == "formal":
        cap["formal_pair"] = True
    else:
        cap["score_updates"] = 1
    with pytest.raises(ValueError):
        CODE["join"](cap, source, follow)


def test_dissent_remains_visible():
    cap, source, follow = inputs()
    row = next(x for x in follow if x["review_1"] == "incorrect")
    row.update(review_2="correct", basis_2="final_match")
    rows = CODE["join"](cap, source, follow)
    updated = CODE["summarize"]([x for x in rows if x["hit"]])
    assert updated["split"] == 1 and updated["differences"] == [0, 1]
    assert updated["to_correct"] == updated["to_incorrect"] == 0
