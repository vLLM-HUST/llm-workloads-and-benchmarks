import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / "scripts/studio_pyramidkv_effects.py"
spec = importlib.util.spec_from_file_location("studio_effects", path)
effects = importlib.util.module_from_spec(spec)
spec.loader.exec_module(effects)


def test_pooled_rate_does_not_average_rates():
    rows = [dict(seconds=1, tokens=100), dict(seconds=3, tokens=100)]
    assert effects.rate(rows) == 50
    assert effects.change(50, 55) == pytest.approx(10)


@pytest.mark.parametrize("field", ["plan", "group", "input_id", "pair"])
def test_reject_cross_pair(field):
    off = [
        dict(plan="a", group=str(i), input_id=str(i), pair=i // 3 + 1) for i in range(6)
    ]
    on = [dict(x) for x in off]
    effects.matched(off, on)
    on[-1][field] = "b"
    with pytest.raises(ValueError):
        effects.matched(off, on)


def test_paired_direction_and_payload_mismatch():
    def row(t):
        return dict(ttft_seconds=t, tpot_seconds=t, e2e_seconds=t)

    a, b = ("plan", 1, "group", "case", "a"), ("plan", 2, "group", "case", "a")
    data = {"on": {b: row(3), a: row(1)}, "off": {a: row(2), b: row(3)}}
    assert effects.paired_latencies(data)["e2e"] == dict(
        faster=1, slower=0, tied=1, median_delta_ms=-500
    )
    data["on"][(*b[:-1], "other")] = data["on"].pop(b)
    with pytest.raises(ValueError, match="Unmatched"):
        effects.paired_latencies(data)
