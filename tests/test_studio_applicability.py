import importlib
from pathlib import Path
import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("check_studio_applicability")


def test_reach_is_necessary_only(api):
    assert api.reach([2909, 2910], 6305, 512, 9216) == 0
    assert api.reach([2909, 2910], 6306, 512, 9216) == 1
    assert api.reach([9216], 511, 512, 9216) == 0


def test_duplicate_pair(api):
    with pytest.raises(ValueError):
        api.indexed([dict(case_id="a"), dict(case_id="a")])
