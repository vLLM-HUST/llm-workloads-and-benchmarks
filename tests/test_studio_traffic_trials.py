from pathlib import Path
import runpy

import pytest

api = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/check_studio_traffic_trials.py")
)


def test_cross_boundary_and_ties():
    group = [
        (29900, 10, 1, 0),
        (30000, 500, 1, 0),
        (30000, 10, 1, 0),
        (31000, 10, 1, 0),
    ]
    counts = api["exposures"](group, 30000, 256, 224)
    assert (
        counts["supported"] == 0
        and counts["tied_only"] == counts["exposed"] == counts["isolated"] == 1
    )
    group.append((30900, 300, 1, 0))
    assert api["exposures"](group, 30000, 256, 224)["supported"] == 2


def test_public_row_tamper(tmp_path):
    (tmp_path / "summary.json").write_text("{}")
    with pytest.raises(ValueError):
        api["check"](tmp_path)
