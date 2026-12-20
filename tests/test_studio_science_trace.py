import pytest
from vllm_hust_benchmark import studio_science_trace as trace


def case():
    event = dict(
        source_index=1,
        source_row_sha256="a" * 64,
        planned_ns=1,
        status="ok",
        request_sha256="b" * 64,
        payload_sha256="c" * 64,
        input_tokens=20,
        output_tokens=2,
        submitted_ns=1,
        first_token_ns=None,
        finished_ns=20,
        correct=None,
        judge_cut=None,
        solver_cut=False,
    )
    plan = [{k: event[k] for k in ("source_index", "source_row_sha256", "planned_ns")}]
    return event, plan


def test_reordered_events_and_repeated_content():
    a, plan = case()
    b = dict(a, source_index=2, request_sha256="d" * 64)
    plan.append(dict(plan[0], source_index=2))
    assert len(trace.validate([b, a], plan, False)) == 2
    with pytest.raises(ValueError):
        trace.validate([a, a], plan, False)


@pytest.mark.parametrize(
    "change",
    [
        dict(source_index=True),
        dict(planned_ns=2),
        dict(status="unsent"),
        dict(correct=True),
        dict(first_token_ns=21),
        dict(input_tokens=False),
        dict(body="extra"),
        dict(judge_cut=False),
        dict(request_sha256="bad"),
    ],
)
def test_refuse(change):
    event, plan = case()
    with pytest.raises(ValueError):
        trace.validate([dict(event, **change)], plan, False)
