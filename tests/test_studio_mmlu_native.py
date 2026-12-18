from pathlib import Path
import pytest


def test_native_identity_and_boolean_fields(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_mmlu_native import index, outcome

    row = dict(case_id="a", correct=True, truncated=True, success=True)
    assert outcome(index([row], ["a"])["a"]) == [1, 1]
    for rows, ids in [
        ([row], ["b"]),
        ([row, row], ["a", "a"]),
        ([row, row], ["a", "b"]),
    ]:
        with pytest.raises(ValueError):
            index(rows, ids)
    for change in (dict(success=False), dict(correct=1), dict(truncated=None)):
        with pytest.raises(ValueError):
            outcome(dict(row, **change))
