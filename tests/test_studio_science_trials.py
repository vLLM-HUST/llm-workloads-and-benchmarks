import pytest
from vllm_hust_benchmark.studio_science_trials import summarize


def test_pair_window_and_unknown_lengths():
    rows = [
        dict(planned_ms=t, focus=i == 0, audit_prompt_tokens=n)
        for i, (t, n) in enumerate([(0, 257), (999, 256), (1000, 128)])
    ]
    result = summarize(rows, 256, 10)
    assert result["focus_pairs"] == result["length_pairs"] == result["long"] == 1
    assert len(result["trace_sha256"]) == 64
    assert summarize(rows, 512, 10)["length_pairs"] == 0
    rows[0]["audit_prompt_tokens"] = None
    with pytest.raises(ValueError):
        summarize(rows, 256, 10)
    for r in rows:
        r["audit_prompt_tokens"] = None
    assert summarize(rows, 256, 10)["length_pairs"] is None


def test_late_ticks_do_not_relax_offer_contract():
    from vllm_hust_benchmark.studio_project_prefill import trace

    with pytest.raises(ValueError):
        trace([[128]], [49000], "original", 2, 224)
    assert summarize(
        [dict(planned_ms=49000, focus=False, audit_prompt_tokens=128)], 256, 2
    )["trace_sha256"]


def test_interaction_uses_position_not_order():
    from vllm_hust_benchmark.studio_science_trials import interaction

    a = {8: (256, -1), 3: (256, -2), 12: (257, 1), 4: (1, 0)}
    b = {3: (256, 1), 12: (257, -1), 4: (1, -1), 8: (256, -2)}
    proof = interaction(a, b, 4)
    assert proof["short"] == 3 and proof["changed"] == 4 and proof["opposite"] == 2
    assert proof["cluster_only"] == proof["spread_only"] == proof["both_sooner"] == 1
    assert proof["sum_delta_steps"] == 1
    for bad in ({**b, 3: (257, 1)}, {**b, 7: (1, 0)}):
        with pytest.raises(ValueError):
            interaction(a, bad, 4)
