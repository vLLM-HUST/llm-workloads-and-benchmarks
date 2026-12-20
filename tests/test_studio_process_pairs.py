from pathlib import Path
import runpy

import pytest

paired = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/studio_process_pairs.py")
)["paired"]


def test_check_medians_and_pairing():
    rows = [dict(a=i, b=i + 1) for i in (1, 2, 3, 4, 20)]
    effect = paired(rows, dict(a=3, b=4), "a", "b")
    assert effect["change_pct"] == pytest.approx(100 / 3)
    assert effect["pairs_pct"][0] == 100
    with pytest.raises(ValueError):
        paired(rows, dict(a=6, b=7), "a", "b")
    with pytest.raises(ValueError):
        paired(rows[:-1], dict(a=3, b=4), "a", "b")
