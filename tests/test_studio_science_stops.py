from itertools import product
import pytest
from vllm_hust_benchmark import studio_science_stops as review


def test_extrema_across_all_missing_labels():
    for scores in product([None, 0, 1], repeat=4):
        labels = [[False, v] for v in scores]
        choices = [
            (0, 1) if v is None or i == 1 else (v,) for i, v in enumerate(scores)
        ]
        outcomes = [a + b - c - d for a, b, c, d in product(*choices)]
        assert review.bounds({0, 1}, {2, 3}, labels, {1}) == [
            min(outcomes),
            max(outcomes),
        ]


def test_missing_files(tmp_path):
    with pytest.raises(ValueError):
        review.audit("research", tmp_path)
