from pathlib import Path
import pytest


def test_budget_aliases(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_attempt_budget import wall, verify_counts

    assert wall(dict(wall_seconds=1200)) == wall(dict(wall_budget_seconds=1200)) == 1200
    for value in (
        {},
        {"wall_seconds": 1200, "wall_budget_seconds": 1200},
        {"wall_seconds": 1200.0},
    ):
        with pytest.raises(ValueError):
            wall(value)
    verify_counts(19, 20, 1)
    verify_counts(19, None, None)
    for args in [(19, 19, 1), (19, 20, 0), (19, None, 0), (19, 20, True), (0, 1, 1)]:
        with pytest.raises(ValueError):
            verify_counts(*args)
