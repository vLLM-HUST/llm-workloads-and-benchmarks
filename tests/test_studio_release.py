import pytest
from vllm_hust_benchmark import studio_release as release, studio_plan


def test_closed_order_and_commitments(tmp_path, monkeypatch):
    ids = [[i, [1] * (1 + i % 7)] for i in range(64)]
    cfg = dict(
        mode="flores_release",
        pool="FLORES200",
        split="dev",
        language="eng_Latn",
        arm="sorted",
        count=64,
    )
    entries = [
        dict(
            id=f"flores-{i}",
            source_row=i,
            source_ordinal=i,
            original_ms=i * 10,
            prompt_token_ids=values,
            max_tokens=256,
        )
        for i, values in ids
    ]
    cfg["input_sha256"] = release.digest(entries)
    rows = [
        dict(r, arrival_ms=310 + 320 * (r["source_ordinal"] // 32)) for r in entries
    ]
    rows.sort(key=lambda r: (r["arrival_ms"], len(r["prompt_token_ids"])))

    def save():
        raw = b"".join(release.canonical(r) + b"\n" for r in rows)
        meta = release.canonical(
            dict(
                schema=release.SCHEMA,
                spec=cfg,
                runtime="not_executed",
                files_sha256={release.REQUESTS: release.sha256(raw).hexdigest()},
                tokenizer_sha256=release.TOKENIZER,
            )
        )
        (tmp_path / release.REQUESTS).write_bytes(raw)
        (tmp_path / "manifest.json").write_bytes(meta)
        return dict(
            schema=release.SCHEMA,
            config_id=release.digest(cfg),
            manifest_sha256=release.sha256(meta).hexdigest(),
            runtime="not_executed",
        )

    with pytest.raises(ValueError):
        studio_plan.inspect(tmp_path, save())
    monkeypatch.setitem(release.PINS, "dev/eng_Latn", release.digest(ids))
    assert studio_plan.inspect(tmp_path, save())["mean_wait_ms"] == 155
    rows[0], rows[1] = rows[1], rows[0]
    with pytest.raises(ValueError):
        studio_plan.inspect(tmp_path, save())
