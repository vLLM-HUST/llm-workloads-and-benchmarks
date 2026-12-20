from pathlib import Path
import runpy
import pytest

tools = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/check_studio_rebuilt_registry.py")
)


def test_no_boolean_substitution():
    tools["exact"](dict(verified_files=1), dict(verified_files=1))
    with pytest.raises(ValueError):
        tools["exact"](dict(verified_files=True), dict(verified_files=1))


def test_directory_constraints(tmp_path):
    (tmp_path / "ok").mkdir()
    assert tools["keys"](tmp_path) == {"ok"}
    (tmp_path / "extra").touch()
    with pytest.raises(ValueError):
        tools["keys"](tmp_path)


def test_wrong_frame_and_missing_cases(tmp_path):
    with pytest.raises(ValueError):
        tools["inventory"]({"frames": {}}, {}, {})
    (tmp_path / "verification.jsonl").write_text("")
    with pytest.raises(ValueError):
        tools["verify_standalone"](tmp_path, {"a"}, {"b"})
