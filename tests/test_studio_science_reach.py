from pathlib import Path
import pytest


def test_unknown_and_duplicate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_science_reach import count

    rows = [("a", 0, 0, 0, 0), ("b", 0, 2, 0, 0), ("c", 1, 0, 1, 2), ("d", 0, 1, 1, 1)]
    r = count(rows)
    assert r["repeat"] == [1, 3] and r["missed"] == [1, 2]
    assert r["cut_errors"] == [0, 1] and r["cut_correct"] == 1
    with pytest.raises(ValueError):
        count(rows + rows)
