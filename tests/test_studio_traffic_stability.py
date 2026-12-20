from copy import deepcopy
from pathlib import Path
import runpy

import pytest


def api(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(folder))
    return runpy.run_path(str(folder / "check_studio_traffic_stability.py"))


def test_threshold_boundary(monkeypatch):
    calc = api(monkeypatch)["expected_orders"]
    rows = [(1, 10, 9, 0)] * 3
    r = calc(rows, "ascend", 30000, "ttft", ([2, 1], 0, 0))
    assert [v["top"] for v in r["thresholds"]] == [[], [], []]
    assert r["margin_at_two"] == 0
    mixed = calc(rows, "ascend", 30000, "ttft", ([2, 1], 1, 0))
    assert [v["top"] for v in mixed["thresholds"]] == [["muxpd"]] * 3


def test_wrong_labels(monkeypatch):
    validate = api(monkeypatch)["verify_flags"]
    entries = [
        dict(thresholds=[dict(top=["muxpd"]) for _ in range(3)]) for _ in range(3)
    ]
    phase = dict(
        original=[],
        change_kind=None,
        state="same_order",
        first="muxpd",
        common=["muxpd"],
        window_change=False,
        boundary_change=True,
        threshold_change=False,
    )
    validate(phase, [], entries)
    for key, value in (
        ("first", None),
        ("common", []),
        ("state", "empty"),
        ("boundary_change", False),
    ):
        with pytest.raises(ValueError):
            validate(dict(phase, **{key: value}), [], entries)
    changed = deepcopy(entries)
    changed[1]["thresholds"][1]["top"] = []
    with pytest.raises(ValueError):
        validate(phase, [], changed)
