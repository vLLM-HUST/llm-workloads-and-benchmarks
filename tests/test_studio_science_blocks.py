from hashlib import sha256
import json
import pytest

from vllm_hust_benchmark import studio_science_blocks as b


def test_compare_time_relative_to_own_arrival():
    rows = [["a", 0, 10], ["b", 1, 512]]
    orders = dict(spread=[0, 1], cluster=[1, 0])
    assert b.simulate(rows, orders, 1000)["256"]["same"] == 2
    assert b.simulate(rows, orders, 1)["256"]["later"] == 1


def test_external_plan_rejection(tmp_path):
    blocks = pytest.importorskip("llm_serving_workloads.studio.science_blocks")
    root = tmp_path / "trial"
    made = blocks.build("research", 50, 25, 100, root)
    assert b.verify("research", root) == made
    with pytest.raises(ValueError):
        b.verify("research", root, count=49)
    with pytest.raises(ValueError):
        b.verify("research", root, interval_ms=101)
    path = root / "cluster.jsonl"
    manifest = root / "manifest.json"
    plan = json.loads(manifest.read_bytes())
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    rows[0], rows[1] = rows[1], rows[0]
    rows[0]["planned_ms"], rows[1]["planned_ms"] = 0, 100
    raw = b"".join(b.canonical(r) + b"\n" for r in rows)
    path.write_bytes(raw)
    plan["files"][path.name] = sha256(raw).hexdigest()
    manifest.write_bytes(b.canonical(plan))
    with pytest.raises(ValueError):
        b.verify("research", root)


def test_plan_size_uses_verified_output(tmp_path):
    blocks = pytest.importorskip("llm_serving_workloads.studio.science_blocks")
    root = tmp_path / "paired"
    blocks.build("revision", 49, 12, 75, root)
    size = b.plan_size("revision", root, 49, 12, 75)
    assert size == blocks.query("revision", 49, 12, 75)["budget"]
    assert size["plan_bytes"] == sum(f.stat().st_size for f in root.iterdir())
    assert size["jsonl_rows"] == 98 and size["files"] == 3
    with pytest.raises(ValueError):
        b.plan_size("revision", root, 49, 13, 75)
    (root / "unexpected").write_bytes(b"")
    with pytest.raises(ValueError):
        b.plan_size("revision", root, 49, 12, 75)


@pytest.mark.parametrize(
    "track,ms", [("gold", 1), ("olympiad", 333), ("revision", 250), ("research", 1000)]
)
def test_profile_matches_physical_windows(track, ms, tmp_path):
    blocks = pytest.importorskip("llm_serving_workloads.studio.science_blocks")
    root = tmp_path / "plan"
    blocks.build(track, 49, 12, ms, root)
    result = b.profile(track, root, 49, 12, ms)
    for arm, report in result["one_second"].items():
        rows = list(
            map(json.loads, (root / (arm + ".jsonl")).read_bytes().splitlines())
        )
        for field, out in (
            ("focus", "peak_focus"),
            ("audit_prompt_tokens", "peak_audit_tokens"),
        ):
            if rows[0][field] is None:
                assert report[out] is None
            else:
                assert report[out] == max(
                    sum(
                        r[field]
                        for r in rows
                        if x["planned_ms"] <= r["planned_ms"] < x["planned_ms"] + 1000
                    )
                    for x in rows
                )
