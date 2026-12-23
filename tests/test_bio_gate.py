"""CPU acceptance for independent gate axes and strict, immutable publication."""

import json
import math
from pathlib import Path
import sys

import pytest

from vllm_hust_benchmark.bio_catalog import digest
from vllm_hust_benchmark.bio_decision import main
from vllm_hust_benchmark.bio_gate import (
    check_contract,
    evaluate,
    interval_tests,
    service_checks,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_bio_gate import sample, inspect  # noqa: E402

sys.path.pop(0)


@pytest.fixture
def base():
    rows = [
        dict(group=g, profile="pf", task="t", parent=g, case_hash="e" * 64)
        for g in "xy"
    ]
    return sample({"progen_greedy_short": rows})


def run(base, **kwargs):
    f, p = base
    return evaluate(f["plan"], f["pairs"], p, **kwargs)


@pytest.mark.parametrize(
    "bounds,protection,gain,within",
    [
        ((-0.03, 0.05), "passed", "failed", True),
        ((math.nextafter(-0.03, -1), 0.05), "unresolved", "failed", False),
        ((-0.05, math.nextafter(-0.03, -1)), "failed", "failed", False),
        ((0.05, 0.06), "passed", "unresolved", False),
        ((math.nextafter(0.05, 1), 0.06), "passed", "passed", False),
        (None, "unresolved", "unresolved", None),
    ],
)
def test_raw_threshold(bounds, protection, gain, within):
    assert interval_tests(bounds, 0.05, 0.03) == dict(
        protection=protection, gain=gain, within=within
    )


def test_contract(base):
    f, p = base
    items = f["plan"]["selection"]["items"]
    check_contract(dict(policy=p, max_age_seconds=1), items, "b" * 40)
    for key in (None, True, 0, -1):
        with pytest.raises(ValueError):
            check_contract(dict(policy=p, max_age_seconds=key), items, "b" * 40)
    for bad in [
        p | {"quality": {"unrelated": []}},
        p | {"budgets": p["budgets"] * 2},
        p | {"release": {}},
        p | {"intent": "other"},
    ]:
        with pytest.raises(ValueError):
            check_contract(dict(policy=bad, max_age_seconds=60), items, "b" * 40)


def test_separate_and_no_backfill(base):
    f, p = base
    key = f["plan"]["spec"]["primary"]
    with pytest.raises(ValueError):
        run(base, intervals={key: [0.2, 0.3]})
    axes = run(base, intervals={key: [-0.01, 0.08]}, synthetic=True)
    assert (axes["merge"], axes["release"]) == ("review", "eligible")
    p["intent"] = "functional"
    assert (
        run(base, intervals={key: [-0.01, 0.08]}, synthetic=True)["merge"] == "eligible"
    )
    p["release"] = None
    assert run(base)["release"] == "blocked"


@pytest.mark.parametrize(
    "trigger,reason",
    [
        ("oom", "oom"),
        ("quality", "unknown_validity"),
        ("undefined", "undefined_score"),
        ("downstream", "downstream_failed"),
        ("work", "work_drift"),
        ("start", "start_reuse"),
        ("arm", "wrong_arm"),
        ("case", "missing_case"),
        ("order", "pair_mismatch"),
        ("revision", "wrong_revision"),
    ],
)
def test_unsafe_arm(base, trigger, reason):
    f, p = base
    pair = f["pairs"][0]
    b = pair["arms"]["B"]
    row = b["items"][1]
    if trigger == "oom":
        b["oom"] = True
    elif trigger in {"quality", "undefined"}:
        row["validity"] = "undefined" if trigger == "undefined" else "unknown"
    elif trigger == "downstream":
        p["quality"][row["id"]].append("downstream")
        row["downstream"] = "failed"
    elif trigger == "work":
        row["work"]["jobs"] = 2
    elif trigger == "start":
        b["start_id"] = pair["arms"]["A"]["start_id"]
    elif trigger == "arm":
        b["arm"] = "A"
    elif trigger == "case":
        b["items"].pop()
    elif trigger == "order":
        pair["order"] = "BA"
    else:
        b["revision"] = "a" * 40
    d = run(base)
    assert d["merge"] == d["release"] == "blocked"
    assert reason in [x["code"] for x in d["issues"]]
    assert not any(c["confirmed_gain"] for c in d["cases"])


@pytest.mark.parametrize("val", [0, None, 110])
def test_throughput(base, val):
    f, p = base
    f["plan"]["spec"]["metric"] = "effective_jobs_s"
    for pair in f["pairs"]:
        for arm in pair["arms"].values():
            for row in arm["items"]:
                row["effective_jobs_s"] = 100
        pair["arms"]["B"]["items"][1]["effective_jobs_s"] = val
    d = run(base)
    if val:
        assert d["cases"][1]["improvement"] == pytest.approx(0.10)
        assert d["merge"] == "eligible"
    else:
        assert d["cases"][1]["improvement"] is None
        assert d["merge"] == "review"


def test_external_peak(base):
    f, p = base
    p["budgets"] = [dict(metric="device_peak_bytes", max_bytes=2000)]
    assert run(base)["release"] == "eligible"
    del f["pairs"][2]["arms"]["B"]["device"]["sample_interval_ms"]
    assert run(base)["release"] == "blocked"
    p["budgets"] = []
    assert run(base)["release"] == "eligible"


def test_service_path():
    service = dict(
        route="s",
        model="m",
        scenario="q",
        mode="capacity",
        revision="rev",
        load="open",
        slo_ms=40,
        seconds=12,
    )
    target = dict(service=service, grid=[4], repeats=2, required=True)
    row = dict(
        service=service,
        rate=4,
        repeat=0,
        valid_load=True,
        qualified=True,
        client_p95_ms=40,
    )

    def result(rows, rev="rev"):
        return service_checks([target], rows, lambda *a, **k: None, rev)[0]["status"]

    assert result([row, row | {"repeat": 1}]) == "passed"
    for key in service:
        assert (
            result([row, row | {"repeat": 1, "service": service | {key: "different"}}])
            == "insufficient"
        )
    assert (
        result([row, row | {"repeat": 1, "client_p95_ms": 40.001}]) == "target_missed"
    )
    with pytest.raises(ValueError):
        result([row, row])
    with pytest.raises(ValueError):
        result([], "not-rev")


def test_strict_publishing(tmp_path, base):
    f, p = base
    f["plan"]["spec"]["intent"] = "<script>danger()</script>"
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(f))
    rules = tmp_path / "rules.json"
    rules.write_text(
        json.dumps(
            dict(
                schema="bio.decision.v2",
                policy=p,
                request=dict(fixture_sha256=digest(path)),
            )
        )
    )
    out = tmp_path / "result"
    args = [
        str(path),
        "--synthetic",
        "--strict",
        "--output",
        str(out),
        "--policy",
        str(rules),
        "--sha256",
    ]
    with pytest.raises(SystemExit) as exc:
        main([*args, "0" * 64])
    assert exc.value.code == 2 and not out.exists()
    main([*args, digest(rules)])
    raw = (out / "decision.json").read_bytes()
    doc = json.loads(raw)
    inspect(out, doc)
    assert doc["source"] == "synthetic" and not doc["release_authorized"]
    assert "<script>" not in (out / "index.html").read_text()
    with pytest.raises(SystemExit) as exc:
        main([*args, digest(rules)])
    assert exc.value.code == 2 and raw == (out / "decision.json").read_bytes()
