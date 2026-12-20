from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from check_studio_project_distinct import groups, unique, rates
finally:
    sys.path.pop(0)


def test_identity_and_reuse():
    rows = [{"id": "a", "image": "same"}, {"id": "b", "image": "same"}]
    assert len(unique(rows, "id")) == 2
    assert groups(rows, "image")["same"] == rows
    with pytest.raises(ValueError, match="Repeated"):
        unique(rows, "image")
    with pytest.raises(ValueError, match="Missing"):
        groups([{"image": ""}], "image")


def test_zero_is_a_grade_and_unresolved_is_not_wrong():
    summary = rates(
        [
            dict(correct=c, score=s, solver_truncated="False")
            for c, s in (("True", "8"), ("False", "0"), ("", ""))
        ]
    )
    assert summary["mean_score"] == 4 and summary["graded"] == 2
    assert (summary["lower"], summary["upper"]) == (1 / 3, 2 / 3)
