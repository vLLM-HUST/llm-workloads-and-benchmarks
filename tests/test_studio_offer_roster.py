import pytest
from vllm_hust_benchmark.studio_offer_roster import expand, digest


def sample():
    inputs = [
        dict(
            input_id=i,
            prompt_token_ids=[151644, 872, 198, i, 151645, 198, 151644, 77091, 198],
            max_new_tokens=256,
        )
        for i in range(16)
    ]
    selection = [dict(n=9, sha256=digest(r["prompt_token_ids"])) for r in inputs]
    events = [
        dict(
            arrival_ms=16000 * j + 1000 * i,
            input_id=i,
            input_tokens=9,
            request_id=f"c{j}-p{i}",
            cohort=None,
        )
        for j in range(3)
        for i in range(16)
    ]
    return inputs, events, selection


def test_offer_repetition_and_metadata():
    inputs, events, selection = sample()
    plan = expand(inputs, events, selection)
    assert len({p["key"] for p in plan}) == 48 and plan[16]["planned_ns"] == 16000000000
    assert "prompt_token_ids" not in str(plan)
    events[1]["cohort"] = "A"
    assert (
        expand(inputs, events, selection)[1]["payload_sha256"]
        != plan[1]["payload_sha256"]
    )


@pytest.mark.parametrize(
    "case", ["input", "order", "repeat", "length", "badid", "cycle", "budget", "extra"]
)
def test_wrong_join(case):
    inputs, events, selection = sample()
    if case == "input":
        inputs[1]["prompt_token_ids"][3] = 5
    if case == "order":
        events.reverse()
    if case == "repeat":
        events[1] = events[0]
    if case == "length":
        events[1]["input_tokens"] = 10
    if case == "badid":
        events[1]["input_id"] = True
    if case == "cycle":
        events[1]["request_id"] = "c1-p1"
    if case == "budget":
        inputs[0]["max_new_tokens"] = 512
    if case == "extra":
        inputs[0]["answer"] = "forbidden"
    with pytest.raises(ValueError):
        expand(inputs, events, selection)


def test_offer_transport_binding(tmp_path, monkeypatch):
    from vllm_hust_benchmark import studio_offer_roster as offer, studio_transport as tr

    inputs, events, selection = sample()
    plan = expand(inputs, events, selection)
    rows = [{**event, **inputs[event["input_id"]]} for event in events]
    roster = dict(config_id="x", plan=plan, plan_sha256=digest(plan))
    monkeypatch.setattr(offer, "scheduled", lambda *args: (roster, rows))
    budget = tr.Budget(8000, "fixture", 48, 12288, 90, 4, 10, 4)
    header, requests = tr.prepare_offer(tmp_path, "x", "candidate", budget)
    assert len(requests) == 48 and len(set(header["wire_sha256"])) == 16
    assert len({r[4] for r in requests}) == 48
    assert tr.decode(requests[0][1])["prompt"] == inputs[0]["prompt_token_ids"]
    from dataclasses import replace

    for limits in (
        dict(max_requests=47),
        dict(max_output_tokens=12287),
        dict(duration_s=47),
    ):
        with pytest.raises(ValueError):
            tr.prepare_offer(tmp_path, "x", "candidate", replace(budget, **limits))
    rows[0]["arrival_ms"] = 1
    with pytest.raises(tr.InvalidResponse, match="input_changed"):
        tr.prepare_offer(tmp_path, "x", "candidate", budget)
