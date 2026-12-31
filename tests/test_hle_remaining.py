import csv
import json
import runpy
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parents[1] / "reports/hle-remaining-20261231"
API = runpy.run_path(str(HERE / "recompute.py"))


def ledger():
    with (HERE / "reviews.csv").open(encoding="utf-8", newline="") as f:
        return json.loads((HERE / "arms.json").read_bytes()), list(csv.DictReader(f))


def test_supplement_without_replacement():
    data = API["generate"]()
    assert data == json.loads(API["OUTPUT"].read_bytes())
    assert (
        not data["official_changed"]
        and not data["formal_pair"]
        and data["score_updates"] == 0
    )
    assert (data["rows"], data["unique_prompts"], data["denominator"]) == (29, 26, 200)
    pairs = data["pairs"]
    assert {
        v: (p["B0"]["correct"], p["B1"]["correct"], p["original_gap_pp"], p["gap_pp"])
        for v, p in pairs.items()
    } == {
        "r6": (55, 49, -2.5, -3),
        "r8": (57, 52, -2.5, -2.5),
        "r9": (57, 55, -1.5, -1),
        "r10initial": (57, 52, -2.5, -2.5),
        "r10native": (58, 65, 3.5, 3.5),
        "r10stable": (57, 62, 2, 2.5),
        "r10": (48, 64, 8, 8),
        "r11": (55, 59, 2, 2),
    }
    assert pairs["r10"]["B0"]["split"] == 1
    assert (pairs["r10"]["min_gap_pp"], pairs["r10"]["max_gap_pp"]) == (7.5, 8)
    assert all(
        p["min_gap_pp"] * p["original_gap_pp"] > 0
        and p["max_gap_pp"] * p["original_gap_pp"] > 0
        for p in pairs.values()
    )
    arms = [p[s] for p in pairs.values() for s in ("B0", "B1")]
    assert [
        sum(a[k] for a in arms)
        for k in ("added_correct", "added_incorrect", "split", "missing")
    ] == [3, 25, 1, 0]


@pytest.mark.parametrize("failure", ["repeat", "missing", "reuse", "track", "verdict"])
def test_reject_corrupt_review(failure):
    arms, rows = ledger()
    if failure == "repeat":
        rows.append(rows[0])
    if failure == "missing":
        rows.pop()
    if failure == "reuse":
        entry = next(r for r in rows if r["run"] == "r8B0")
        entry.update(review_1="correct", basis_1="match")
    if failure == "track":
        rows[0]["track"] = "gold" if rows[0]["track"] == "revision" else "revision"
    if failure == "verdict":
        rows[0]["review_2"] = "pending"
    with pytest.raises(ValueError):
        API["tally"](arms, rows)


def test_development_variants_share_the_control():
    doc = API["generate"]()
    sr = doc["development"]
    assert sr["control_correct"] == doc["pairs"]["r8"]["B1"]["correct"] == 52
    assert sr["sr2"]["unresolved"] == 0 and sr["sr2"]["correct"] == 52
    assert sr["sr4"]["unresolved"] == sr["sr4"]["added_incorrect"] == 1
    assert sr["sr4"]["original"] == sr["sr4"]["correct"] == 60
    assert len(doc["pairs"]) == 8 and doc["rows"] == 29
