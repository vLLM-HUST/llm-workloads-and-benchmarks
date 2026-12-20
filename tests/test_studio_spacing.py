import pytest
from vllm_hust_benchmark import studio_spacing as sp


def row(i, g, t):
    return dict(
        id=str(i),
        source="S",
        arrival_ms=t,
        max_tokens=10,
        prompt_token_ids=[g] * 16 + [i],
    )


def plans():
    near = [row(1, 3, 0), row(2, 3, 500), row(3, 4, 1000)]
    far = [row(1, 3, 0), row(3, 4, 500), row(2, 3, 1000)]
    return near, far, dict(max_peak_delta=0, min_shift_ms=500, max_aligned_delta=0)


@pytest.mark.parametrize(
    "field",
    [
        "body",
        "budget",
        "clock",
        "source",
        "identity",
        "reverse",
        "insufficient",
        "slot",
        "drift",
    ],
)
def test_reject_substituted_comparisons(field):
    a, b, policy = plans()
    result = sp.compare(a, b, 16, policy)
    assert result["max_aligned_deltas"] == [0] * 4 and result["mean_shift_ms"] == 500
    if field == "body":
        b[1]["prompt_token_ids"][-1] = 5
    if field == "identity":
        b[2]["id"] = "unknown"
    if field == "clock":
        b[1]["arrival_ms"] += 1
    if field == "budget":
        b[0]["max_tokens"] = 9
    if field == "source":
        b[2]["source"] = "B"
    if field == "reverse":
        b = [row(2, 3, 0), row(3, 4, 500), row(1, 3, 1000)]
    if field == "insufficient":
        policy["min_shift_ms"] = 501
    if field == "slot":
        a[2]["source"] = b[1]["source"] = "T"
    if field == "drift":
        a[2]["prompt_token_ids"].append(1)
        b[1]["prompt_token_ids"].append(1)
    with pytest.raises(ValueError):
        sp.compare(a, b, 16, policy)


def test_expiration_edges_are_checked():
    assert sp.windows([0, 0, 5, 10], [3, 4, 10, 2], 10) == [7, 17, 12, 2, 0]


def test_intervening_excludes_boundary_cohorts():
    seq = [row(1, 3, 0), row(2, 4, 0), row(3, 5, 20), row(4, 3, 100), row(5, 3, 100)]
    assert sp.between(seq, 16) == [
        dict(gap_ms=100, requests=1, input_tokens=17),
        dict(gap_ms=0, requests=0, input_tokens=0),
    ]
