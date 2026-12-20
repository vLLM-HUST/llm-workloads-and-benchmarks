from pathlib import Path
import pytest


def test_relative_slots_and_ties(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_project_traffic import collapse

    assert collapse([(200, 7, 1), (100, 2, 1), (100, 3, 0)]) == [
        [0, 2, 5, 1],
        [100, 1, 7, 1],
    ]
    assert collapse([(10, None, 1)]) == [[0, 1, None, 1]]
    for bad in ([], [(0, 2, 0), (1, None, 0)], [(True, 2, 0)], [(0, 0, 0)]):
        with pytest.raises(ValueError):
            collapse(bad)
