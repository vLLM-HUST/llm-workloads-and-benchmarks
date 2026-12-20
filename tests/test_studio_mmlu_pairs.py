from pathlib import Path
import runpy
import pytest

verify = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/check_studio_mmlu_pairs.py")
)["verify_counts"]


def test_signed_transitions_not_just_margins():
    samples = [(1, 0, 0, 1, 16, 0), (0, 1, 1, 0, 2048, 1)]
    cell = dict(
        n=2,
        earlier_correct=1,
        later_correct=1,
        gained=1,
        lost=1,
        invalid_either=1,
        earlier_limited=1,
        later_limited=1,
        earlier_output=2064,
    )
    verify(cell, samples)
    for mutation in (
        dict(gained=0, lost=0),
        dict(invalid_either=0),
        dict(earlier_limited=True),
    ):
        with pytest.raises(ValueError):
            verify(dict(cell, **mutation), samples)
