import importlib
import pytest
from pathlib import Path


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("studio_request_pairs")


def case():
    p = dict(
        key="a" * 64,
        payload_sha256="b" * 64,
        planned_ns=100,
        ordinal=0,
        max_tokens=2,
        expected_sha256="e" * 64,
    )
    e = dict(
        key=p["key"],
        status="ok",
        request_id="d" * 64,
        payload_sha256=p["payload_sha256"],
        planned_ns=100,
        submitted_ns=110,
        received_ns=None,
        first_token_ns=125,
        last_token_ns=155,
        finished_ns=160,
        input_tokens=4,
        output_tokens=2,
        loaded_bytes=None,
        trigger_count=1,
        output_sha256="e" * 64,
        score=None,
    )
    return (
        e,
        p,
        dict(clock=dict(token_source="token_stream"), quality=dict(mode="exact")),
    )


def test_quality_and_time(api):
    e, p, h = case()
    obs = api.observation(e, p, h)
    assert (obs["lag_ns"], obs["ttft_ns"], obs["decode_ns"], obs["duration_ns"]) == (
        10,
        15,
        30,
        50,
    )
    assert obs["quality"]
    assert api.observation(dict(e, output_sha256="f" * 64), p, h)["quality"] is False
    h["quality"] = dict(mode="scored", minimum=0.85)
    assert api.observation(dict(e, score=0.85), p, h)["quality"]
    assert not api.observation(dict(e, score=0.849), p, h)["quality"]
    h["clock"]["token_source"] = "nonstream"
    with pytest.raises(ValueError):
        api.observation(e, p, h)
    obs = api.observation(dict(e, first_token_ns=None, last_token_ns=None), p, h)
    assert obs["ttft_ns"] is None and obs["decode_ns"] is None


@pytest.mark.parametrize(
    "change",
    [
        dict(status="not_sent"),
        dict(output_tokens=3),
        dict(input_tokens="bad"),
        dict(request_id="bad"),
        dict(last_token_ns=175),
        dict(planned_ns=99),
        dict(payload_sha256="0" * 64),
        dict(trigger_count=True),
    ],
)
def test_bad_events(api, change):
    e, p, h = case()
    with pytest.raises(ValueError):
        api.observation(e | change, p, h)
