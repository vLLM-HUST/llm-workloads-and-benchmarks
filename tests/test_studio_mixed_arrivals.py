import pytest
from vllm_hust_benchmark.studio_mixed_arrivals import cross_pairs


def test_unlike_pairs_and_window_edges():
    events = [[0, 256], [0, 256], [100, 257], [1000, 258]]
    assert cross_pairs(events, 256, 100) == 0
    assert cross_pairs(events, 256, 101) == 2
    assert cross_pairs(events, 256, 1000) == 2
    assert cross_pairs(events, 256, 1001) == 4
    assert cross_pairs(events, 258, 1001) == 0
    with pytest.raises(ValueError):
        cross_pairs(events, 256, False)


def test_release_never_precedes_subsecond_arrival():
    from vllm_hust_benchmark.studio_project_prefill import trace

    for rate, first in ((1, 1), (8, 1), (10, 1), (20, 2), (40, 4)):
        r = trace([[1], [1], [1]], [0, 99, 100], "original", rate, 0)
        assert r["first"] == [0, first, first]
        assert r["history"][-1] == [first, [[1, 1], [2, 1]]]
