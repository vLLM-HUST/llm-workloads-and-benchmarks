from pathlib import Path
import pytest


def test_inclusive_boundary(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_mmlu_tails import group

    assert group([2, 1, 3, 2], 2) == (2, {0, 2, 3})
    for size in (0, True, 5):
        with pytest.raises(ValueError):
            group([1] * 4, size)
