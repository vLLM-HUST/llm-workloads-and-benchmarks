from pathlib import Path
import pytest


def test_switch_identity_and_activation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_mmlu_switches import verify_run, METRICS

    v = dict(
        run_id="a",
        requests=200,
        failures=0,
        active=True,
        quality_rescored=False,
        ranks=[dict(rank=i, draft_replays=1) for i in (0, 1)],
    )
    row = dict(
        mode="on",
        verification=v,
        metrics=dict.fromkeys(METRICS, 1),
        duration_seconds=51200,
        raw_sha256="a" * 64,
        archive_sha256="b" * 64,
    )
    assert verify_run(row, "vspec", "on", "a")["replays"] == [1, 1]
    for change in (
        dict(active=False),
        dict(failures=1),
        dict(run_id="b"),
        dict(quality_rescored=True),
        dict(ranks=[dict(rank=i, draft_replays=i) for i in (0, 1)]),
    ):
        with pytest.raises(ValueError):
            verify_run(dict(row, verification=dict(v, **change)), "vspec", "on", "a")
