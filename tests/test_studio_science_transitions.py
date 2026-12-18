from pathlib import Path
import pytest


def test_pair_by_identity_not_position(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_science_transitions import pairs

    a = dict(
        case_id="a",
        track="research",
        subject="physics",
        solver_status="ok",
        judge_status="ok",
        solver_truncated=True,
        judge_truncated=True,
        correct=False,
    )
    b = dict(a, case_id="b", correct=None, judge_status="invalid_judge")
    x = dict(a, solver_truncated=False, correct=True)
    assert pairs([a, b], [b, x], 2)[0][-6:] == [1, 1, 0, 0, 1, 1]
    for other in (
        dict(x, case_id="b"),
        dict(x, subject="chemistry"),
        dict(x, correct=""),
        dict(x, judge_truncated=0),
        dict(x, solver_status="error"),
    ):
        with pytest.raises(ValueError):
            pairs([a, b], [other, b], 2)
