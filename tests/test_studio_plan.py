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
