from pathlib import Path
import importlib
import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("studio_t1_roster")


def test_use_fixed_full_arm_cut(api):
    off = list(range(200))
    on = off.copy()
    on[190] = 1
    on[2] = 191
    small = api.counts(off, on, [2, 5, 6])
    assert small["entered"] == small["slower"] == 1 and small["off_tail"] == 0
    assert small["recovered"] == 0
    full = api.counts(off, on, range(200))
    assert full["recovered"] == full["entered"] == 1
    assert full["off_tail"] == 10 and full["mean_change_us"] == 0


def test_reject_duplicate_or_unresolved_threshold(api):
    off = list(range(200))
    with pytest.raises(ValueError):
        api.counts(off, off, [2, 2])
    with pytest.raises(ValueError):
        api.counts([1] * 200, off, [2])
    for slots in ([], [-1], [True], [200]):
        with pytest.raises(ValueError):
            api.counts(off, off, slots)


def test_changed_inputs_denied(api, tmp_path):
    (tmp_path / "plan.json").write_text("{}")
    with pytest.raises(ValueError, match="input_digest_mismatch"):
        api.roster(tmp_path, tmp_path / "missing")
