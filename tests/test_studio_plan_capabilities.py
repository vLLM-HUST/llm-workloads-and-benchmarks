from pathlib import Path
import runpy
import pytest

compare = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/studio_plan_capabilities.py")
)["compare"]


def test_deadlines_and_drift():
    rows = [
        dict(
            key=i,
            job=None,
            anchor="run_start",
            offset_ms=21,
            planned_ns=21000000,
            input_tokens=100,
            payload_sha256=str(i),
        )
        for i in range(90)
    ]
    for i in range(16):
        rows[i].update(
            job=str(i // 4), offset_ms=0, planned_ns=0, deadline_offset_ms=18 + i // 4
        )
    other = [
        dict(r, anchor="after_online_drain", planned_ns=None) if r["job"] else dict(r)
        for r in rows
    ]
    assert compare(rows, other)["missed_if_deadlines_fixed"] == 3
    for change in (
        dict(planned_ns=0),
        dict(key=89),
        dict(payload_sha256="new"),
        dict(deadline_offset_ms=9),
    ):
        with pytest.raises(ValueError):
            compare(rows, [dict(other[0], **change), *other[1:]])


def test_single_config_without_neighbor_access(tmp_path):
    select = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/studio_plan_capabilities.py")
    )["selected"]
    ids = [f"{i:064x}" for i in range(170)]
    assert select(ids, tmp_path, ids[0]) == {ids[0]: tmp_path}
    assert select(ids, tmp_path, None)[ids[1]] == tmp_path / ids[1]
    with pytest.raises(ValueError):
        select(ids, tmp_path, "../not-a-config")
    with pytest.raises(ValueError):
        select(ids[:-1], tmp_path, ids[0])
