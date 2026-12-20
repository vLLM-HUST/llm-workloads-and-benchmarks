from pathlib import Path
import runpy

import pytest

tool = runpy.run_path(str(Path(__file__).parents[1] / "scripts/studio_t3_design.py"))


@pytest.fixture
def plans(tmp_path):
    blocks = pytest.importorskip("llm_serving_workloads.studio.science_blocks")
    for track in tool["TRACKS"]:
        blocks.build(track, 16, 16, 100, tmp_path / track)
    return tmp_path


@pytest.mark.parametrize("fallback", [True, False])
def test_roster(plans, fallback):
    result = tool["build"](plans, fallback)
    keys = [s[0] for run in result["runs"] for s in run["slots"]]
    assert len(set(keys)) == len(keys) == (256 if fallback else 512)
    assert not result["authorized"] and not result["ranking_eligible"]
    assert result["tracks"]["gold"]["prefill_only"]["spread"] is None
    assert result["tracks"]["research"]["plan"]["distinct_rows"] == 15
    size = 2 if fallback else 4
    for start in range(0, len(result["runs"]), 2 * size):
        group = result["runs"][start : start + 2 * size]
        first = [r["run"].split("-")[-2:] for r in group[:size]]
        assert first == [r["run"].split("-")[-2:] for r in reversed(group[size:])]
        assert any("on" in item for item in first) != fallback
        assert len({tuple(sorted(s[1] for s in r["slots"])) for r in group}) == 1
        for arm in ("spread", "cluster"):
            assert (
                len(
                    {
                        tuple(tuple(s[1:]) for s in r["slots"])
                        for r in group
                        if arm in r["run"]
                    }
                )
                == 1
            )


def test_changed_order(plans):
    path = plans / "gold" / "spread.jsonl"
    path.write_bytes(b"".join(reversed(path.read_bytes().splitlines(True))))
    with pytest.raises(ValueError):
        tool["build"](plans)


def test_extra_file(plans):
    (plans / "unexpected").touch()
    with pytest.raises(ValueError):
        tool["build"](plans)
