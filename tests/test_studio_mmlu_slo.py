from pathlib import Path
import pytest


def test_exact_joint_boundaries(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_mmlu_slo import qualify

    first, decode = qualify([[10, 1, 256], [10, 1, 257], [10, 2, 257]], 1000, 1000)
    assert first == {0, 1} and decode == {0, 2} and first & decode == {0}
    for bad in (True, 0, -1):
        with pytest.raises(ValueError):
            qualify([], bad, 10)
    with pytest.raises(ValueError):
        qualify([[10, 1, 1]], 1, 1)
