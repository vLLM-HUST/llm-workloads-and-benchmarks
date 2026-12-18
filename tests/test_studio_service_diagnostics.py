from pathlib import Path
import runpy

import pytest


api = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/studio_service_diagnostics.py")
)


def test_superload_gate():
    row = dict(
        blocks=2,
        cached_tokens=256,
        planned_arrival_ms=25,
        arrival_ms=26,
        output_tokens=16,
        output_sha256="a",
        kv_ready_ms=50,
        kv_bytes=200,
        ttft_ms=130,
        finished_ms=210,
    )
    args = (
        dict(blocks=2, arrival_ms=25),
        dict(blocks=2, output_tokens=16, output_sha256="a"),
        dict(blocks=2, bytes=200, ready_ms=50),
        100,
    )
    api["validate_request"](row, *args)
    for patch in [
        dict(output_sha256="b"),
        dict(planned_arrival_ms=26),
        dict(kv_bytes=300),
        dict(kv_ready_ms=51),
        dict(cached_tokens=0),
    ]:
        with pytest.raises(ValueError):
            api["validate_request"](dict(row, **patch), *args)


def test_published_interpolation():
    assert api["quantile"]([1, 5, 4], 95) == pytest.approx(4.9)


def test_invalid_or_duplicate_mux():
    with pytest.raises(ValueError, match="membership"):
        api["summarize"]({"rows": [{"id": "r0"}, {"id": "r0"}]}, {"requests": 2}, {})


def test_mux_clocks_and_exact_limits():
    row = {
        "kind": "short",
        "in": 22,
        "out": 6,
        "sched": 2.0,
        "sent": 2.1,
        "events": [3.0, 3.5],
        "error": None,
    }
    timing, reasons = api["timing"], api["reasons"]
    assert reasons(timing(row, 2.0, 4.0), "short") == "pass"
    m = timing(dict(row, events=[3.01, 3.52]), 2.0, 4.0)
    assert reasons(m, "short") == "first+mean+gap"
    assert reasons(m, "short", "after_send") == reasons(m, "long") == "mean+gap"
    for patch in (
        dict(sent=1.9),
        dict(events=[2.2, float("nan")]),
        dict(events=[4.1]),
        dict(out=True),
        dict(out=1),
        dict(kind="other"),
        dict(events=[2.3, 2.2]),
    ):
        with pytest.raises(ValueError):
            timing(dict(row, **patch), 2.0, 4.0)


def test_mux_window_edges_and_multiple_long_sends():
    ids = {
        i: (kind, 40, 20, t)
        for i, (kind, t) in enumerate(
            [
                ("long", 1.0),
                ("long", 2.0),
                ("short", 0.0),
                ("short", 1.0),
                ("short", 3.0),
                ("short", 3.0001),
            ]
        )
    }
    arm = {
        i: dict(sent=t, ttft=0.5, after_send=0.5, tpot=0.03, max_gap=0, gaps=[])
        for i, (_, _, _, t) in ids.items()
    }
    off = {**arm, 2: dict(arm[2], max_gap=2, gaps=[(0.5, 2.5)])}
    data = api["windows"](ids, off, arm)
    group = data["windows"]["1000"]
    assert {k: v["n"] for k, v in group.items()} == dict(
        long=2, prior=1, both=1, next=1, neither=1
    )
    assert group["next"]["off"]["long_send_in_gap"] == 1
    assert group["next"]["transitions"] == {"gap>pass": 1}
    assert data["windows"]["500"]["neither"]["n"] == 3
    with pytest.raises(ValueError, match="Unmatched"):
        api["windows"](ids, off, {})


def test_mux_real_archive_partitions():
    report = api["muxpd"](with_windows=True)
    assert len(report["cells"]) == 6
    for c in report["cells"]:
        pair = c["paired"]
        for groups in pair["windows"].values():
            for key in ("n", "output_tokens", "lost", "rescued"):
                assert sum(v[key] for v in groups.values()) == pair["all"][key]
            for arm in ("off", "on"):
                assert (
                    sum(v[arm]["good"] for v in groups.values())
                    == c[arm]["goodput_req"]
                )
        assert (
            pair["all"]["lost"] == c["lost"] and pair["all"]["rescued"] == c["rescued"]
        )
