from pathlib import Path
import runpy

import pytest

tool = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/check_studio_empty_routes.py")
)


def test_same_requests_distinct_execution():
    source = dict(
        view="test",
        recipe="H01",
        requests_sha256="r",
        selection=[(1, "abc")],
        output_cap=256,
        files={"baseline.plan.jsonl": {"sha256": "a"}},
    )
    dest = dict(source, recipe="H02", files={"baseline.plan.jsonl": {"sha256": "b"}})
    tool["same_input"](source, dest)
    for k, v in dict(
        view="another",
        recipe="H07",
        requests_sha256="s",
        selection=[],
        output_cap=128,
        files=source["files"],
    ).items():
        with pytest.raises(ValueError):
            tool["same_input"](source, dict(dest, **{k: v}))


def test_served_routes_are_separate():
    rows = {"k": dict(kind="pipeline_replan", alternative={"config_id": "dest"})}
    doc = dict(followups=rows, matches={"k": []})
    tool["check_served"](doc, rows)
    for bad in [
        dict(doc, followups={}),
        dict(doc, matches={"k": [{"id": "mod"}]}),
        dict(
            doc,
            followups={
                "k": dict(kind="pipeline_replan", alternative={"config_id": "other"})
            },
        ),
    ]:
        with pytest.raises(ValueError):
            tool["check_served"](bad, rows)
