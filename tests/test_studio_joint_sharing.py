import pytest
from vllm_hust_benchmark.studio_plan import canonical, check_sharing


def test_sharing_requires_recomputed_evidence_and_unique_inputs():
    goal = dict(tokens=32, pairs=1, extra=5)
    spec = dict(mix=dict(sharing=goal))
    receipt = dict(
        sharing=dict(
            status="selected",
            request=goal,
            actual_pairs=1,
            selected_exposure=dict(total=66, peak_1000ms=66),
        )
    )

    def evidence(n):
        return dict(rendering=dict(sharing_pairs={"32": n}))

    a, b = [
        canonical(dict(source="x", id=str(i), prompt_token_ids=[1] * 32 + [i]))
        for i in (1, 2)
    ]
    body = a + b"\n" + b
    assert check_sharing(spec, receipt, evidence(1), body, 66, 66)["actual_pairs"] == 1
    for rendering, payload in (
        ({}, body),
        (evidence(0), body),
        (evidence(1), a + b"\n" + a),
    ):
        with pytest.raises(ValueError):
            check_sharing(spec, receipt, rendering, payload, 66, 66)
    receipt["sharing"]["actual_pairs"] = True
    with pytest.raises(ValueError):
        check_sharing(spec, receipt, evidence(1), body, 66, 66)
