from pathlib import Path
import pytest


def test_target_nearest_rank_and_rate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_mmlu_targets import metric

    rows = [(1, i / 1000, (i + 255) / 1000) for i in range(1, 201)]
    assert metric(rows, 100, "ttft") == 190
    assert metric(rows, 100, "tail") == 445
    assert metric(rows, 100, "tpot") == pytest.approx(1)
    assert metric(rows, 100, "throughput") == 512
    for kind in ("memory", "cost", "unknown"):
        with pytest.raises(ValueError):
            metric(rows, 100, kind)
    with pytest.raises(ValueError):
        metric(rows[:-1], 100, "tail")
