import csv
import json
import runpy
from pathlib import Path

import pytest

API = runpy.run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "reports/hle-r10-decision-20261231/recompute.py"
    )
)


def test_adjudicated_version_keeps_original_and_blind_records():
    data = API["generate"]()
    assert data == json.loads(API["OUTPUT"].read_bytes())
    assert data["official_changed"] is False and data["score_updates"] == 0
    assert data["total"] == dict(
        rows=29, correct=3, incorrect=26, pending=0, adjudicated=1
    )
    assert data["pairs"]["r10"] == dict(
        B0=dict(correct=48, incorrect=152, pending=0),
        B1=dict(correct=64, incorrect=136, pending=0),
        gap_pp=8,
    )
    before = json.loads((API["PUB"] / API["SOURCE"]).read_bytes())
    assert before["pairs"]["r10"]["B0"]["split"] == 1
    assert before["pairs"]["r10"]["B0"]["unresolved"] == 3
    assert before["pairs"]["r10"]["B1"]["unresolved"] == 2
    assert len(data["pairs"]) == len(before["pairs"]) == 8
    for name, pair in data["pairs"].items():
        for side in ["B0", "B1"]:
            assert pair[side]["pending"] == 0 and sum(pair[side].values()) == 200
            assert pair[side]["correct"] == before["pairs"][name][side]["correct"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("run", "r10B1"),
        ("judge_record_sha256", ""),
        ("correct_field_present", True),
        ("decision", "correct"),
        ("matches_extracted", 3),
        ("special_case_in_extracted_answer", True),
        ("judge_finish", "stop"),
    ],
)
def test_decision_scope(key, value):
    before = json.loads((API["PUB"] / API["SOURCE"]).read_bytes())
    with (API["OLD"] / "reviews.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    review = json.loads((API["HERE"] / "review.json").read_bytes())
    review[key] = value
    with pytest.raises(ValueError):
        API["adjudicate"](before, rows, review)
