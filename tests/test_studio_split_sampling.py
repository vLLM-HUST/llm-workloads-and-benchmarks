from collections import Counter
from pathlib import Path
import runpy

import pytest

api = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/check_studio_split_sampling.py")
)


def test_distance_and_mutated_indices():
    freq = [(0, 0), (1, 1), (1, 0)]
    observed = api["verify_selection"]([0, 2], 2, freq, "joint")
    assert api["tv"](observed, Counter(freq)) == 1 / 3
    for bad in [[0, 0], [2, 0], [0, 3], [False, 1]]:
        with pytest.raises(ValueError):
            api["verify_selection"](bad, 2, freq, "joint")


def test_quota_floor_and_wrong_tie():
    a, b = (0, 0), (1, 1)
    counts = Counter({a: 7, b: 3})
    api["quota_check"](counts, Counter({a: 1, b: 1}), 2, "joint")
    with pytest.raises(ValueError):
        api["quota_check"](counts, Counter({a: 2}), 2, "joint")


def test_zero_cut():
    pool = [("id", [v]) for v in (0, 0, 0, 30)]
    assert api["edges"](pool, 0) == [0]
    assert api["encode"](pool, [0, 0], [[0], [0]])[-1] == (1, 1)
