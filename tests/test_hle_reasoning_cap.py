"""The cap report is an independent diagnostic, with no replacements for the 13 unresolved rows."""

from copy import deepcopy
from pathlib import Path
import runpy
import json

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "reports/hle-reasoning-cap-20261230"
M = runpy.run_path(str(FOLDER / "recompute.py"))


def test_published_summary():
    data = M["generate"]()
    assert (
        M["OUTPUT"].read_bytes()
        == (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()
    )
    assert data["formal_pair"] is False and data["score_updates"] == 0
    assert data["requests"] == 596 and data["excluded_pilot"] == 17
    t = data["target"]
    assert t["n"] == t["same_B"] == 13
    assert t["A1"] == [0, 2, 11] and t["A2"] == [2, 6, 5]
    assert t["B1"] == t["B2"] == [4, 9, 0]
    assert t["hits"] == [5, 9] and t["any_hit"] == 9 and t["repeated_at_limit"] == 14
    assert data["review"] == dict(
        passes=2,
        scope="final_answer_only",
        checked=4,
        matched=0,
        unmatched=4,
        disagreements=1,
        omitted_branch=1,
        held=9,
    )
    assert data["main"]["flips"] == [0] * 4 and data["main"]["same_B"] == 120
    assert data["stress"]["flips"] == [0, 0, 2, 0] and data["stress"][
        "repeat_flips"
    ] == [1, 1]
    assert data["extra"]["n"] + data["overlap"] == data["stress"]["n"] == 20
    assert data["runs"]["official-0.30.0"]["hits"] == [2, 2]
    for c in M["COLUMNS"]:
        assert t[c] == [
            sum(row[c][i] for row in data["runs"].values()) for i in range(3)
        ]


def test_no_regrading_out_of_scope():
    old = {x["pair_sha256"]: x for x in M["ledger"](M["OLD"])}
    rows = M["ledger"](FOLDER / "pairs.csv")
    assert len([x for x in old.values() if x["new"] == "unresolved"]) == 13
    checked = [x for x in rows if x["review_1"]]
    assert len(checked) == 4 and all(
        old[x["pair_sha256"]]["new"] == "unresolved" for x in checked
    )
    assert [(x["run"], x["reason"]) for x in checked if x["B1"] != x["review_1"]] == [
        ("023", "omitted_branch")
    ]
    for row in rows:
        prev = old[row["pair_sha256"]]
        if row["cohort"] == "main":
            assert row["B1"] == row["B2"] == prev["new"]
        if row["cohort"] == "target" and not row["reason"]:
            assert not row["review_1"] and not row["review_2"]
            bad = deepcopy(row)
            bad["review_1"] = "incorrect"
            with pytest.raises(ValueError, match="outside scope"):
                M["inspect"](bad, prev)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cohort", "main"),
        ("B2_chars", "1025"),
        ("B1_chars", "1024"),
        ("review_1", "correct"),
        ("B1_tokens", "0"),
        ("run", "030"),
        ("order", "AABB"),
        ("B2", "unresolved"),
    ],
)
def test_reject_invalid_rows(field, value):
    row = next(
        x for x in M["ledger"](FOLDER / "pairs.csv") if x["reason"] == "omitted_branch"
    )
    old = next(
        x for x in M["ledger"](M["OLD"]) if x["pair_sha256"] == row["pair_sha256"]
    )
    with pytest.raises(ValueError):
        M["inspect"]({**row, field: value}, old)
