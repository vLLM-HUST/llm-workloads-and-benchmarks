from pathlib import Path
import runpy
import pytest

check_group = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/check_studio_swe_windows.py")
)["check_group"]


def test_straddling_long_output_threshold():
    rows = [
        dict(program="one", input="100", output="1023"),
        dict(program="one", input="103", output="1024"),
    ]
    expected = dict(
        count=2,
        programs=1,
        output=2047,
        input_median=101.5,
        long_count=1,
        long_output=1024,
    )
    check_group(rows, expected)
    for patch in (
        dict(programs=2),
        dict(count=True),
        dict(long_count=2),
        dict(long_output=0),
        dict(output=2048),
    ):
        with pytest.raises(ValueError):
            check_group(rows, dict(expected, **patch))


def test_no_return_is_not_zero_input():
    row = dict(
        count=0, programs=0, output=0, input_median=None, long_count=0, long_output=0
    )
    check_group([], row)
    with pytest.raises(ValueError):
        check_group([], dict(row, input_median=0))


def test_pending_quantile_boundaries(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_swe_censor import bounds

    assert bounds([1, 2, 3], 0, 95) == [2.9, 2.9]
    assert bounds([1, 2, 3], 1, 50) == [1.5, 2.5]
    assert bounds([1, 2, 3], 1, 99) == [2.97, None]
    assert bounds([1, 2, 3, 4], 1, 75) == [3, 4]
    for invalid in (-1, True, 0.5):
        with pytest.raises(ValueError):
            bounds([1, 2, 3], invalid, 50)


def test_swe_engine_sample_edges_and_occupancy(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_swe_engine import client

    rows = [(0, 1, 5), (1, 2, 7), (0, 4, 8), (2, 3, 9), (3, 5, 10)]
    result = client(rows, 1, 3)
    assert result == dict(
        returns=2,
        carry_returns=1,
        output=12,
        carry=5,
        local=7,
        delivered_per_s=6,
        known_mean_inflight=2,
    )
    with pytest.raises(ValueError):
        client(rows, 3, 3)
