from hashlib import sha256
import json
import pytest
from vllm_hust_benchmark import studio_science as science


def test_source_confirmation_before_read(tmp_path):
    for source, allow in [(tmp_path / "absent", False), (None, True)]:
        with pytest.raises(ValueError):
            science.verify("research", 100, tmp_path, source, allow)


def test_order_and_distinct_positions(tmp_path, monkeypatch):
    pack = tmp_path / "pack"
    pack.mkdir()
    src = tmp_path / "source"
    src.write_bytes(b"fixture")
    rows = [["same", int(i < 2), None] for i in range(10)]
    data = dict(
        dataset="hle-verified",
        revision="v",
        source_sha256=sha256(src.read_bytes()).hexdigest(),
        inventory_sha256="i",
        rows=rows,
    )
    raw = json.dumps(dict(gold=data)).encode()
    (pack / "science-plans-v1.json").write_bytes(raw)
    monkeypatch.setattr(science, "files", lambda _: pack)
    monkeypatch.setattr(science, "PIN", sha256(raw).hexdigest())
    plan = tmp_path / "plan"
    plan.mkdir()
    spec = dict(
        schema="studio-science/1",
        track="gold",
        dataset="hle-verified",
        revision="v",
        interval_ms=10,
        n=10,
        distinct_rows=1,
        focus=2,
        source_sha256=data["source_sha256"],
        inventory_sha256="i",
        factor="problem_image",
    )
    encode = science.canonical
    stats = dict(cluster=dict(longest=2, peak10=2), spread=dict(longest=1, peak10=2))
    hashes = {}
    for arm, indices in [
        ("cluster", range(10)),
        ("spread", [0, 2, 3, 4, 5, 1, 6, 7, 8, 9]),
    ]:
        payload = b"".join(
            encode(
                dict(
                    source_index=i,
                    source_row_sha256="same",
                    planned_ms=j * 10,
                    focus=i < 2,
                    audit_prompt_tokens=None,
                )
            )
            + b"\n"
            for j, i in enumerate(indices)
        )
        (plan / (arm + ".jsonl")).write_bytes(payload)
        hashes[arm + ".jsonl"] = sha256(payload).hexdigest()
    manifest = dict(
        spec=spec,
        config_id=sha256(encode(spec)).hexdigest(),
        files=hashes,
        stats=stats,
        executed=False,
        scored=False,
    )
    (plan / "manifest.json").write_bytes(encode(manifest))
    assert science.verify("gold", 10, plan, src, True)["source_bytes_verified"]
    src.write_bytes(b"other")
    with pytest.raises(ValueError):
        science.verify("gold", 10, plan, src, True)
    (plan / "spread.jsonl").write_bytes((plan / "cluster.jsonl").read_bytes())
    hashes["spread.jsonl"] = hashes["cluster.jsonl"]
    (plan / "manifest.json").write_bytes(encode(manifest))
    with pytest.raises(ValueError):
        science.verify("gold", 10, plan)


def test_join_duplicate_content_by_position(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_studio_science_prefix import align

    src = [
        dict(
            source_index=i,
            source_row_sha256="x",
            subject="physics",
            prompt_tokens=520,
            task_id=f"research/test/{i:03d}",
        )
        for i in range(2)
    ]
    plan = [["x", 1, 520]] * 2
    rows = [
        dict(
            case_id=f"research-{i:04d}",
            track="research",
            subject="physics",
            solver_status="ok",
            judge_status="ok",
            correct=str(bool(i)),
            solver_truncated="False",
        )
        for i in range(2)
    ]
    assert align("research", src, plan, rows[::-1]) == [[0, 0], [0, 1]]
    judged = [dict(r, judge_truncated=str(i == 0)) for i, r in enumerate(rows)]
    assert align("research", src, plan, judged[::-1], judges=True) == [0]
    for bad in (rows[0], dict(judged[0], judge_truncated="unknown")):
        with pytest.raises(ValueError):
            align("research", src, plan, [bad, judged[1]], judges=True)
    for bad in (rows[0], dict(rows[1], subject="biology"), dict(rows[1], correct="")):
        with pytest.raises(ValueError):
            align("research", src, plan, [rows[0], bad])
