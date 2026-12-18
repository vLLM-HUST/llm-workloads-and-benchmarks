import pytest

from vllm_hust_benchmark import studio_plan_records as plans


def call(task, key, start, end, deps):
    return dict(
        task_id=task,
        call_id=key,
        start_ms=start,
        end_ms=end,
        predecessors=deps,
        kind="model",
    )


def test_agent_scope_and_union():
    a = call("a", "start", 0, 5, [])
    b = call("b", "start", 1, 12, [])
    c = call("a", "finish", 7, 10, ["start"])
    result = plans.agent([c, b, a])
    assert result["after_dependencies_ms"] == [2]
    assert result["call_sum_ms"] == 19 and result["active_union_ms"] == 12
    for bad in (
        [b, c],
        [a, b, a, c],
        [a, dict(c, start_ms=4)],
        [a, dict(c, predecessors=["start", "start"])],
    ):
        with pytest.raises(ValueError):
            plans.agent(bad)


def test_gateway_is_not_savings():
    a = dict(
        arrival_ms=4,
        submit_ms=4,
        start_ms=10,
        end_ms=20,
        gateway_ms=0,
        queue_ms=6,
        reason="replica_wait",
    )
    b = dict(a, submit_ms=8, gateway_ms=4, queue_ms=2, reason="gateway_wait")
    c = dict(
        a,
        submit_ms=None,
        start_ms=None,
        end_ms=None,
        gateway_ms=None,
        queue_ms=None,
        reason="full_rejected",
    )
    assert (
        plans.queue([a])["total_wait_ms"] == plans.queue([b, c])["total_wait_ms"] == 6
    )
    assert plans.queue([c])["sent"] == 0
    for invalid in (dict(b, gateway_ms=0), dict(c, queue_ms=0)):
        with pytest.raises(ValueError):
            plans.queue([invalid])


def test_stage_overlap_and_invalid_transfer():
    parts = [dict(lo=0, hi=2, produced_us=2, send_us=2, end_us=6, logical_bytes=2048)]
    row = dict(
        arrival_us=0,
        p_start_us=0,
        p_end_us=4,
        ready_us=6,
        d_start_us=8,
        end_us=11,
        p_wait_us=0,
        handoff_us=2,
        d_wait_us=2,
        parts=parts,
        input_tokens=2,
    )
    assert plans.stages([row], dict(kv_kib=1))["overlap_with_prefill_us"] == 2
    for bad in ([row, row], [dict(row, input_tokens=3)], [dict(row, ready_us=4)]):
        with pytest.raises(ValueError):
            plans.stages(bad, dict(kv_kib=1))


def test_job_roster():
    row = dict(
        kind="offline_job",
        job=dict(
            id="j",
            submitted_ms=4,
            deadline_ms=7,
            required_request_ids=["a"],
            roster_complete=True,
        ),
        requests=[
            dict(request_id="a", request=dict(prompt_token_ids=[1], max_tokens=3))
        ],
    )
    assert plans.placement([row])["max_context"] == 4
    with pytest.raises(ValueError):
        plans.placement([dict(row, requests=[])])


def test_missing_input_is_never_zero():
    assert plans.analyze("image_burst", [dict(input_tokens=None)], {}) == dict(
        declared_input_tokens=None, known=0, missing=1
    )
