import pytest
from vllm_hust_benchmark.studio_project_prefill import compare, grant


def test_grant_and_displaced_finish():
    assert grant([235, 50], 0) == [235, 21]
    assert grant([235, 50], 224) == [224, 32]
    result = compare([[235, 50]], "original")
    assert (
        result["lost_finish"] == 1
        and result["shift"] == 11
        and not result["new_finish"]
    )
    assert compare([[300, 32]], "original")["new_finish"] == 1
    assert compare([[300, 33]], "original")["new_finish"] == 0
    assert compare([[300, 33]], "short")["changed"] == 0
    with pytest.raises(ValueError):
        compare([[1] * 5], "original")


def test_carry_and_drain():
    from vllm_hust_benchmark.studio_project_prefill import trace

    a = trace([[300, 33], [224]], [0, 1000], "original", 1, 0)
    b = trace([[300, 33], [224]], [0, 1000], "original", 1, 224)
    assert a["first"] == [0, 1, 1] and b["first"] == [0, 0, 1]
    assert a["done"] == b["done"] == [2, 2, 3]
    assert b["history"][1] == [1, [[0, 76], [1, 1], [2, 179]]]
    assert trace([[1], [1]], [0, 3000], "original", 8, 224)["done"] == [1, 25]
    with pytest.raises(ValueError):
        trace([[1], [1]], [0, 0], "original", 1, 224)
