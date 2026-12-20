import json
from pathlib import Path
import runpy
import pytest


@pytest.fixture
def api(monkeypatch):
    folder = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(folder))
    return runpy.run_path(str(folder / "check_studio_t5_overlap.py"))


def test_flags(api):
    rows = [dict(prompt_token_ids=[i]) for i in range(16)]
    pool = {api["fingerprint"]([i]) for i in range(16)}

    def raw():
        return b"\n".join(json.dumps(row).encode() for row in rows)

    clear = api["check_sample"](raw(), pool, {}, set())
    assert not any(
        clear[k]
        for k in (
            "repeated",
            "outside_split",
            "also_in_other_split",
            "seen_in_defaults",
        )
    )
    rows[1] = rows[0]
    rows[2] = dict(prompt_token_ids=[17])
    k = api["fingerprint"]([0])
    flags = api["check_sample"](raw(), pool, {k: {"a", "b"}}, {k})
    assert flags["seen_in_defaults"] == flags["also_in_other_split"] == 2
    assert flags["outside_split"] == flags["repeated"] == 1
    assert flags["matched_configs"] == ["a", "b"]
    assert "prompt_token_ids" not in str(flags)
    rows.pop()
    with pytest.raises(ValueError):
        api["check_sample"](raw(), pool, {}, set())


@pytest.mark.parametrize("ids", [[], [False], [1.0], [-1], [2**32], "1"])
def test_invalid(api, ids):
    with pytest.raises(ValueError):
        api["fingerprint"](ids)
