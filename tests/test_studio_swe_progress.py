from pathlib import Path
import pytest


def test_serial_order_and_missing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_swe_progress import trajectory, milestone

    a = dict(start=2, t=7, input=100, output=20, latency=5)
    b = dict(start=9, t=15, input=90, output=10, latency=6)
    programs = [trajectory([b, a]), trajectory([a])]
    r = milestone(programs, 2)
    assert (r["reached"], r["unreached"], r["capped_mean_s"]) == (1, 1, 1807.5)
    assert r["observed"]["cumulative_client_mean_s"] == 11
    assert r["observed"]["cumulative_gap_mean_s"] == 2
    assert r["observed"]["input_growth_median"] == -10
    assert milestone(programs, 3)["observed"] is None
    for bad in (
        dict(b, start=6, latency=9),
        dict(b, latency=5),
        dict(b, input=0),
        dict(b, t=3600, latency=3591),
    ):
        with pytest.raises(ValueError):
            trajectory([a, bad])
