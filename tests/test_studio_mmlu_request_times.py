from pathlib import Path
from statistics import mean, quantiles
import pytest


def test_preserve_order_lengths_and_percentiles(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_mmlu_request_times import timing

    tp = list(range(1, 201))
    row = dict(
        num_prompts=200,
        completed=200,
        failed=0,
        errors=[""] * 200,
        request_rate="inf",
        input_lens=[1411] * 199 + [1476],
        total_input_tokens=282265,
        output_lens=[256] * 200,
        total_output_tokens=51200,
        ttfts=[1] * 200,
        latencies=[1 + t * 255 / 1000 for t in tp],
        start_times=list(range(200)),
        duration=64,
    )
    metrics = [800, 1000, mean(tp), quantiles(tp, n=100, method="inclusive")[98], 198]
    assert len(timing(row, metrics)) == 200
    for bad in (
        dict(start_times=list(reversed(row["start_times"]))),
        dict(ttfts=[0] * 200),
        dict(latencies=[1] * 200),
        dict(output_lens=[256] * 199),
        dict(errors=["error"] * 200),
    ):
        with pytest.raises(ValueError):
            timing(dict(row, **bad), metrics)
    with pytest.raises(ValueError):
        timing(row, metrics[:-1] + [199])
