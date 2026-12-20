"""CPU-only checks for registered replay boundaries. No service or credentials."""

import json

import pytest

from vllm_hust_benchmark import studio_replay as replay, studio_transport as tr
from vllm_hust_benchmark.studio_offer_roster import expand, _expand
from vllm_hust_benchmark.studio_results import digest, plan_row


def test_native_annotations_are_local(tmp_path):
    m = {"schema": "studio-length-strata/1"}
    row = {
        "id": "q",
        "arrival_ms": 0,
        "max_tokens": 4,
        "layout": {"batch": 1},
        "stratum": "long",
        "prompt_token_ids": [42],
    }
    plan = plan_row(0, "q", digest(row), 0, 4, 1)
    roster = {"plan": [plan]}
    assert replay.prepare_rows(m, [row], roster, None) is None
    budget = tr.Budget(
        port=8000,
        model="mock",
        max_requests=1,
        max_output_tokens=4,
        parallel=1,
        duration_s=2,
        timeout_s=1,
        max_failures=1,
    )
    _, requests = tr._serialize(tmp_path, roster, [row], budget, True, True, 1)
    assert json.loads(requests[0][1])["prompt"] == [42]
    assert "stratum" not in json.loads(requests[0][1])
    for extra in ({"target": "x"}, {"adapter": "A"}, {"temperature": 0.7}):
        with pytest.raises(ValueError):
            replay.prepare_rows(m, [dict(row, **extra)], roster, None)
    with pytest.raises(ValueError):
        replay.prepare_rows({"schema": "studio-unknown/1"}, [row], roster, None)


def test_binding_and_wire(tmp_path):
    m = {"schema": "studio-adapter-nines/1"}
    table = {"A": "alpha", "B": "beta", "C": "gamma"}
    rows = [
        dict(adapter=k, prompt_token_ids=[i], arrival_ms=i, max_tokens=4)
        for i, k in enumerate("CBA")
    ]
    models = replay.prepare_rows(m, rows, {}, json.dumps(table))
    assert models == ["gamma", "beta", "alpha"]
    roster = {
        "plan": [plan_row(i, str(i), digest(r), i, 4, 1) for i, r in enumerate(rows)]
    }
    budget = tr.Budget(
        port=8000,
        model="mock",
        max_requests=3,
        max_output_tokens=12,
        parallel=1,
        duration_s=2,
        timeout_s=1,
        max_failures=1,
    )
    header, requests = tr._serialize(
        tmp_path, roster, rows, budget, True, True, 1, models=models
    )
    assert [json.loads(r[1])["model"] for r in requests] == models
    assert "alpha" not in json.dumps(header)
    for bad in (
        None,
        "{}",
        json.dumps(dict(table, C="beta")),
        json.dumps(dict(table, A="x y")),
        json.dumps(dict(table, D="other")),
    ):
        with pytest.raises(ValueError):
            replay.prepare_rows(m, rows, {}, bad)


def test_offer_variant_keeps_original_hashes():
    ids = [151644, 872, 123, 151645, 198, 151644, 77091, 198]
    inputs = [
        dict(input_id=i, prompt_token_ids=ids, max_new_tokens=256) for i in range(16)
    ]
    events = [
        dict(
            input_id=i,
            request_id=f"c{c}-p{i}",
            arrival_ms=c * 16000 + i,
            input_tokens=len(ids),
            cohort=None,
        )
        for c in range(3)
        for i in range(16)
    ]
    selection = [dict(n=len(ids), sha256=digest(ids)) for _ in inputs]
    with pytest.raises(ValueError):
        expand(inputs, events, selection)
    assert len(_expand(inputs, events, selection, longwriter=True)) == 48
    selection[0]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        _expand(inputs, events, selection, longwriter=True)
