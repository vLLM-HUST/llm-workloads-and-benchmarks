from pathlib import Path
import runpy
import pytest

replay = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/check_studio_mixed_steps.py")
)["replay"]


def test_step_boundary():
    assert replay([(0, 3), (5, 7)], 4, 5, 3) == [6, 2, 0]
    assert replay([(0, 3), (10, 1)], 4, 5, 3) == [5, 0, 1]
    assert replay([(0, 3), (11, 1)], 4, 5, 3) == [6, 0, 0]
    assert replay([(0, 3), (100, 1)], 4, 5, 1) == [2, 0, 0]
    with pytest.raises(ValueError):
        replay([(0, 1)] * 4, 4, 5, 2)
