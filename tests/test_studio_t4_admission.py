import importlib
from pathlib import Path

import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return importlib.import_module("studio_t4_admission")


@pytest.mark.parametrize(
    "tokens,fixed,adaptive",
    [
        (28672, 4096, 4096),
        (28673, 0, 4095),
        (32767, 0, 1),
        (32768, 0, 0),
        (32769, 0, 0),
    ],
)
def test_no_future_inputs(api, tokens, fixed, adaptive):
    for mode, expect in [(False, fixed), (True, adaptive)]:
        assert api.decision(tokens, 899.9, 99, 900, adaptive=mode)[1] == expect
        assert api.decision(tokens, 900, 0, 900, adaptive=mode) == ("deadline", 0)
        assert api.decision(tokens, 0, 100, 1200, adaptive=mode) == ("count", 0)


def test_invalid(api):
    for value in (True, 0, -1, 2.5):
        with pytest.raises(ValueError):
            api.decision(value, 0, 0, 1200, adaptive=True)


def test_first_difference_before_completion(api):
    start = dict(start=1199, t=1201, latency=2, input=32767, output=99)
    late = dict(start=1201, t=1202, latency=1, input=30000, output=10)
    result = api.first_difference([late, start], 1200)
    assert result["step"] == 1 and result["available"] == 1
    assert result["recorded_output"] is None
    assert (
        api.first_difference([dict(start, input=28672), late], 1200)["state"]
        == "in_flight"
    )
    assert api.first_difference([late], 1200)["state"] == "deadline"
    assert (
        api.first_difference([dict(start, input=32768), late], 3600)["state"] == "full"
    )
    with pytest.raises(ValueError):
        api.first_difference([start, dict(late, start=1200, latency=2)], 3600)
