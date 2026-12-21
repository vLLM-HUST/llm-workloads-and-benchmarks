from hashlib import sha256

import pytest

from vllm_hust_benchmark import studio_plan as plan
from vllm_hust_benchmark.studio_sources import declarations


def digest(value):
    return sha256(value).hexdigest()


def test_read_and_reject(tmp_path):
    spec = dict(
        mode="pool_recipe",
        pool="A",
        timing="uniform",
        count=2,
        rate_rps=1,
        seed=1,
        max_new_tokens=5,
        filters={},
    )
    rows = [dict(id=str(i), prompt_token_ids=[1, 2], max_tokens=5) for i in range(2)]
    raw = b"".join(
        plan.canonical(dict(r, arrival_ms=i * 1000)) + b"\n" for i, r in enumerate(rows)
    )
    path = tmp_path / plan.REQUESTS
    path.write_bytes(raw)
    manifest = dict(
        schema="studio-public-pool-recipe/1",
        arrival_origin="synthetic",
        request_file=plan.REQUESTS,
        spec=spec,
        runtime="not_executed",
        files_sha256={plan.REQUESTS: digest(raw)},
    )
    m = tmp_path / "manifest.json"
    m.write_bytes(plan.canonical(manifest))
    fixed = {k: v for k, v in spec.items() if k not in {"timing", "rate_rps", "seed"}}
    inputs = b"".join(plan.canonical(v) + b"\n" for v in [fixed, *rows])
    receipt = dict(
        schema="studio-plan-receipt/v1",
        runtime="not_executed",
        config_id=digest(plan.canonical(spec)),
        manifest_sha256=digest(m.read_bytes()),
        plan=dict(
            origin="synthetic",
            count=2,
            elapsed_ms=1000,
            total_input=4,
            at_once=1,
            distinct_ms=2,
            times_sha256=digest(b"[0,1000]\n"),
            inputs_and_settings_sha256=digest(inputs),
            peaks=[
                dict(width_ms=w, requests=1, input_tokens=2) for w in (10, 100, 1000)
            ],
        ),
    )
    assert plan.inspect(tmp_path, receipt)["total_input"] == 4
    private = plan.inspect(tmp_path, receipt, profile=True)
    assert private["lengths"] == {"A": [(2, 2)]}
    assert private["peaks"][-1]["requests"] == 1
    assert not {"rows", "prompt_token_ids", "spec", "payload"} & private.keys()
    with pytest.raises(ValueError):
        plan.inspect(tmp_path, dict(receipt, config_id="0" * 64), profile=True)
    with pytest.raises(ValueError):
        plan.inspect(
            tmp_path, dict(receipt, plan=dict(receipt["plan"], total_input=True))
        )
    path.write_bytes(raw.replace(b"1000", b"1001"))
    with pytest.raises(ValueError):
        plan.inspect(tmp_path, receipt)
    path.write_bytes(raw)
    (tmp_path / "unlisted").touch()
    with pytest.raises(ValueError):
        plan.inspect(tmp_path, receipt)


def test_separate_clocks():
    spec = dict(
        pool="A+B",
        timing="burst",
        seed=0,
        rate_rps=1,
        mix={"options": {"B": dict(offset_ms=100, rate_rps=2)}},
    )
    assert plan.expected_events(spec, {"A": 2, "B": 2}) == [
        (0, "A"),
        (100, "B"),
        (225, "B"),
        (250, "A"),
    ]


def test_declarations_are_not_readiness():
    class Provider:
        plans = [dict(source_id="A", asset_group="g", entrypoints=[])]
        delivery_assets = staticmethod(lambda: Provider.plans)
        list_sources = staticmethod(lambda: [])

    assert declarations(Provider)["readers"] == {}
    Provider.plans *= 2
    with pytest.raises(ValueError):
        declarations(Provider)


def test_single_grid():
    row = dict(
        image_grid_thw=[1, 2, 4],
        visual_tokens=2,
        width=100,
        height=50,
        prompt_token_ids=[1, 151655, 151655, 2],
    )
    plan.single_image_grid(row)
    for fields in (
        dict(image_grid_thw=[1, 1, 8]),
        dict(visual_tokens=True),
        dict(prompt_token_ids=[151655, 1, 151655]),
        dict(width=0),
        dict(visual_tokens=1),
    ):
        with pytest.raises(ValueError):
            plan.single_image_grid(dict(row, **fields))


def test_private_clock_and_aggregate_only_fidelity():
    spec = dict(
        pool="A+B",
        count=3,
        timing="uniform",
        rate_rps=1,
        max_new_tokens=50,
        mix=dict(
            unit="count",
            values={"A": 2, "B": 1},
            timeline=[[0, 0, 100], [999, 1, 6000], [1999, 0, 80]],
            options={
                "A": dict(min_input_tokens=1, max_input_tokens=512),
                "B": dict(min_input_tokens=4097, max_input_tokens=9000),
            },
        ),
    )
    assert plan.expected_events(spec, spec["mix"]["values"]) == [
        (0, "A"),
        (999, "B"),
        (1999, "A"),
    ]
    f = plan.profile_factors(
        [0, 999, 1999],
        [80, 6000, 100],
        ["A", "B", "A"],
        [(1,) * 32, (2,) * 32, (1,) * 32],
        [50] * 3,
        spec["mix"]["timeline"],
    )
    assert f["mixed_pairs_1s"] == f["cross_source_pairs_1s"] == 1
    assert f["repeated_first32"] == 1 and f["fidelity"]["window_absolute_tokens"] == 40
    assert f["fidelity"]["max_absolute_tokens"] == 20 and "timeline" not in f
    for bad in (
        [[42, 0, 100], [999, 1, 6000], [1999, 0, 80]],
        [[0, 0, 100], [999, 0, 6000], [1999, 0, 80]],
    ):
        spec["mix"]["timeline"] = bad
        with pytest.raises(ValueError):
            plan.expected_events(spec, spec["mix"]["values"])


def test_cold_input_inspection_verifies_group_hash_before_parsing(
    tmp_path, monkeypatch
):
    from vllm_hust_benchmark import studio_registered_plan as reg

    path = tmp_path / "evaluation.requests.jsonl"
    raw = b"[0,0,5,[1]]\n[1,1,9,[2]]\n"
    path.write_bytes(raw)
    manifest = plan.canonical(
        dict(spec=dict(mode="cold_pair"), files_sha256={path.name: digest(raw)})
    )
    (tmp_path / "manifest.json").write_bytes(manifest)
    monkeypatch.setattr(
        reg, "verify", lambda cid, root: {"manifest_sha256": digest(manifest)}
    )
    doc = reg.inspect_groups("x", tmp_path)
    assert doc["groups"][path.name]["facts"]["input_tokens"] == 14
    assert not doc["executed"] and not doc["scored"] and not doc["ranking_eligible"]
    path.write_bytes(raw.replace(b"9", b"8"))
    with pytest.raises(ValueError):
        reg.inspect_groups("x", tmp_path)
