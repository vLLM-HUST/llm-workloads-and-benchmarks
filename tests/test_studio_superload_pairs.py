from pathlib import Path
import importlib
import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("check_studio_superload_pairs")


def test_per_pair_and_aggregate_medians(api):
    values = [[-1000000, -2000000, 1000000], [1000000, 4000000, 0]]
    good = dict(
        n=6,
        faster=2,
        slower=3,
        unchanged=1,
        median_ms=0.5,
        process_medians_ms={"1": -1, "2": 1},
    )
    api.summary(values, good)
    for patch in [
        dict(n=5),
        dict(slower=2),
        dict(median_ms=0.6),
        dict(process_medians_ms={"1": 1, "2": -1}),
    ]:
        with pytest.raises(ValueError):
            api.summary(values, good | patch)


def test_unreviewed_origin(api):
    with pytest.raises(ValueError):
        api.verify(b'{"origin":"historical"}', {})
