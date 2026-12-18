from pathlib import Path
import runpy
import pytest

api = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/check_studio_project_five.py")
)


def test_frozen_names():
    assert set(api["ORDER"]) == {
        "mmlu-pro",
        "hle-verified",
        "frontierscience",
        "swe-bench-pro",
        "terminal-bench-2.1",
    }
    assert len(set(api["INVENTORY"].values())) == 4
    assert not set(api["FILES"]).intersection(api["INVENTORY"])


def test_wrong_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(api["subprocess"], "check_output", lambda *a, **k: "")
    with pytest.raises(ValueError, match="Missing upstream"):
        api["verify"](tmp_path, inventory=True)
