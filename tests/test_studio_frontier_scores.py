from pathlib import Path
import runpy
import pytest

api = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/check_studio_frontier_scores.py")
)


def test_paired_threshold_and_nonoverlap():
    r = api["compare"]({"a": 7, "b": 5, "c": 0}, {"a": 6.99, "b": 7, "d": 9})
    assert r["both"] == 2 and r["paired_left"] == 6
    assert r["thresholds"]["7"] == dict(left=1, right=2, gained=1, lost=1)
    with pytest.raises(ValueError):
        api["compare"]({"x": 9}, {"y": 0})


def test_unresolved_is_not_numeric_zero():
    rows = [
        dict(
            case_id=str(i), track="research", score=0, correct=False, judge_status="ok"
        )
        for i in range(160)
    ]
    assert len(api["index"](rows)) == 160
    rows[0].update(judge_status="invalid_judge", correct=None)
    with pytest.raises(ValueError):
        api["index"](rows)
    rows[0]["score"] = None
    assert len(api["index"](rows)) == 160
    rows[1]["score"] = 7
    with pytest.raises(ValueError):
        api["index"](rows)
