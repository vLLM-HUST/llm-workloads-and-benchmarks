import pytest
from vllm_hust_benchmark import studio_plan_profile as profile


def test_peaks_half_open_and_different_maxima():
    rows = [(1000000000, 20, 5, None), (0, 10, 1, None), (0, 7, 8, None)]
    values = profile.summarize(rows, 1000)
    assert values["peak_requests"] == 2
    assert values["peak_output_cap"] == 9
    assert values["peak_input_tokens"] == 20
    assert values["input_tokens"] == 37
    assert values["peak_focus"] is None
    assert profile.summarize(rows, 1001)["peak_input_tokens"] == 37


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, 60001])
def test_window(bad):
    with pytest.raises(ValueError):
        profile.summarize([(0, 1, 1, None)], bad)


def test_distinct_clocks_and_null_lengths():
    r = profile.group(
        "a" * 64,
        2,
        {"run_start": [(0, 50, 10, None)], "after_online_drain": [(0, 40, 20, None)]},
        1000,
    )
    assert r["requests"] == 2 and "peak_requests" not in r
    assert all(g["peak_requests"] == 1 for g in r["clocks"].values())
    assert profile.summarize([(0, None, None, 1)], 100)["peak_input_tokens"] is None
    with pytest.raises(ValueError):
        profile.summarize([(0, None, None, 1), (1, 1, None, 1)], 100)
