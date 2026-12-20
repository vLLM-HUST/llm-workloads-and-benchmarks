import importlib
from pathlib import Path
import pytest


@pytest.fixture
def checker(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("check_studio_judging")


def test_result_is_independent_of_truncation(checker):
    row = dict(
        solver_status="ok",
        solver_truncated="True",
        judge_truncated="True",
        correct="True",
        judge_status="ok",
    )
    assert checker.state(row) == (1, 1, "correct")
    row.update(correct="", judge_truncated="False")
    with pytest.raises(ValueError):
        checker.state(row)
    row.update(judge_status="invalid_judge")
    assert checker.state(row) == (1, 0, "unknown")


def test_repeated_id(checker):
    with pytest.raises(ValueError):
        list(checker.unique([dict(case_id="1")] * 2))
