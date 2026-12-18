import json
from hashlib import sha256

import pytest

from vllm_hust_benchmark import studio_decisions as d


def package(
    root, rows, schema, spec=None, name="evaluation.requests.jsonl", files=None, **extra
):
    data = b"".join(json.dumps(x).encode() + b"\n" for x in rows)
    pin = sha256(data).hexdigest()
    (root / name).write_bytes(data)
    manifest = dict(
        schema=f"studio-{schema}/1",
        spec=spec or {},
        requests=name,
        files_sha256={name: pin, **(files or {})},
        **extra,
    )
    raw = json.dumps(manifest).encode()
    (root / "manifest.json").write_bytes(raw)
    return root, "c" * 64, sha256(raw).hexdigest(), pin


def test_session_order(tmp_path):
    rows = [
        dict(
            session=0,
            turn=i + 1,
            arrival_ms=i * 1050,
            max_tokens=256,
            prompt_token_ids=[1],
        )
        for i in range(2)
    ]
    spec = dict(count=1, interval_ms=50, pause_ms=50)
    assert len(d.roster(*package(tmp_path, rows, "session-pause", spec))["plan"]) == 2
    for bad in (rows[::-1], rows[:1], [rows[0], dict(rows[1], turn=1)]):
        with pytest.raises(ValueError):
            d.roster(*package(tmp_path, bad, "session-pause", spec))


def test_repeat_key_and_expiry(tmp_path):
    rows = [
        dict(
            index=i,
            pair=0,
            side=i // 2,
            arrival_ms=i * 100,
            max_tokens=256,
            prompt_token_ids=[1],
            document_span=[0, 1],
            reuse_index=0 if i else None,
        )
        for i in range(4)
    ]

    def run(ttl):
        return d.roster(
            *package(
                tmp_path,
                rows,
                "reuse-pairs",
                dict(count=1, gap_ms=100, ttl_ms=ttl),
                "baseline.requests.jsonl",
            )
        )

    assert len({r["key"] for r in run(400)["plan"]}) == 4
    with pytest.raises(ValueError):
        run(300)
    rows[1]["reuse_index"] = False
    with pytest.raises(ValueError):
        run(400)


def test_scoped_keys(tmp_path):
    r = dict(handle="opaque", prompt_token_ids=[1], arrival_ms=0, max_tokens=5)
    assert d.inspect_group(*package(tmp_path, [r], "stages"))[0]["identity"] == "handle"
    for schema, bad in (("other", r), ("stages", dict(r, id="x"))):
        with pytest.raises(ValueError):
            d.roster(*package(tmp_path, [bad], schema))
    r = dict(request_id="opaque", scheduled_ms=0, max_tokens=4, prompt_token_ids=[1])
    assert (
        d.roster(*package(tmp_path, [r], "paired-text-package"))["plan"][0][
            "planned_ns"
        ]
        == 0
    )
    with pytest.raises(ValueError):
        d.roster(*package(tmp_path, [dict(r, arrival_ms=0)], "paired-text-package"))


def test_grid_assets_and_unrendered(tmp_path):
    data = b"fixture"
    pin = sha256(data).hexdigest()
    path = f"media/{pin}.img"
    (tmp_path / "media").mkdir()
    (tmp_path / path).write_bytes(data)
    common = dict(arrival_ms=0, max_tokens=8, image=path)
    r = dict(
        common,
        id="a",
        prompt_token_ids=[151655, 2],
        image_grid_thw=[1, 2, 2],
        visual_tokens=1,
        width=28,
        height=28,
    )

    def args():
        return package(tmp_path, [r], "view-images", files={path: pin})

    receipt, work = d.inspect_group(*args())
    assert (
        work is None and receipt["visual_tokens"] == 1 and receipt["media_files"] == 1
    )
    with pytest.raises(ValueError):
        d.roster(*args())
    raw = dict(common, request_id="a", prompt="fixture", cache_domain="local")
    info, _ = d.inspect_group(
        *package(tmp_path, [raw], "visual-reuse", files={path: pin})
    )
    assert info["input_tokens"] is None and "fixture" not in str(info)
    r["prompt_token_ids"] = [1, 2]
    with pytest.raises(ValueError):
        d.inspect_group(*args())
    r["prompt_token_ids"] = [151655, 2]
    (tmp_path / path).write_bytes(b"altered")
    with pytest.raises(ValueError):
        d.inspect_group(*args())


def test_nominal_and_codec_cannot_enter_text(tmp_path):
    r = dict(request_id="a", nominal_ms=0, max_new_tokens=1, prompt_token_ids=[1])
    args = package(
        tmp_path,
        [r],
        "hybrid-resume",
        dict(mode="resume_pair"),
        runtime="offline_input_replay",
        execution_ready=False,
    )
    assert d.inspect_group(*args)[0]["clock"] == "nominal_ms"
    with pytest.raises(ValueError):
        d.roster(*args)
    row = dict(case="a", arrival_ms=0, max_tokens=1, prompt_token_ids=[1])

    def codec():
        return d.inspect_group(
            *package(
                tmp_path,
                [row],
                "active-kv",
                dict(interval_ms=5),
                runtime="cpu_synthetic_codec_only",
                execution_ready=False,
                evaluation_keys=[dict(case="a", length=1, tokens_sha256=d.digest([1]))],
            )
        )

    assert codec()[1] is None
    row["prompt_token_ids"] = [2]
    with pytest.raises(ValueError):
        codec()


def test_metadata_still_checks_bytes(tmp_path):
    args = package(tmp_path, [dict(batch_id=1)], "numeric-controls")
    assert d.inspect_group(*args)[0]["reason"] == "batch_without_arrival"
    (tmp_path / "evaluation.requests.jsonl").write_bytes(b"{}")
    with pytest.raises(ValueError):
        d.inspect_group(*args)
