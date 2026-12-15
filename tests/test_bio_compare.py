"""CPU-only paired experiment gates. Synthetic fixtures never supply measured results."""

import copy
import math

import pytest

from vllm_hust_benchmark import bio_acquire as acquire
from vllm_hust_benchmark import bio_compare as cli
from vllm_hust_benchmark.bio_catalog import CORE
from vllm_hust_benchmark.bio_contrast import aggregate, estimate, pair_budget, verdict
from vllm_hust_benchmark.bio_evidence import (
    comparable_cases,
    reference_state,
    structure,
    verify_rows,
)

BOOT = {"confidence": 0.95, "resamples": 2000, "seed": 1729}
POLICY = {
    "warmup_repetitions": 1,
    "steady_repetitions": 2,
    "memory_growth_limit_bytes": 100,
}


@pytest.mark.parametrize(
    ("values", "want"),
    [
        ((1.15, 1.3), "improved"),
        ((0.89, 0.94), "regressed"),
        ((0.95, 1.05), "within_tolerance"),
        ((0.91, 1.07), "insufficient"),
        ((1.05, 1.06), "insufficient"),
        ((0.90, 0.95), "insufficient"),
    ],
)
def test_verdict(values, want):
    assert verdict({"pairs": 6, "ci95": values}, 0.05, 0.05) == want


@pytest.mark.parametrize(
    ("flag", "want"),
    [
        ("valid", "quality_failed"),
        ("complete", "incomplete"),
        ("matched", "incomparable"),
    ],
)
def test_invalid_overrides_positive(flag, want):
    assert verdict(estimate([2.0] * 6, BOOT), 0.05, 0.05, **{flag: False}) == want


def test_bootstrap_launches_and_order():
    x = estimate([2, 0.5] * 3, BOOT)
    assert x == estimate([2, 0.5] * 3, BOOT)
    assert x["ratio"] == 1 and x["AB"] == 2 and x["BA"] == 0.5
    assert x["ci95"][0] < 1 < x["ci95"][1]
    assert verdict(estimate([2.0] * 4, BOOT), 0.05, 0.05) == "insufficient"
    assert "ci95" not in estimate([1], BOOT)
    assert (pair_budget(0.05), pair_budget(0.05001)) == (6, 8)


@pytest.mark.parametrize("bad", [0, -1, math.inf, math.nan])
def test_invalid_observation(bad):
    with pytest.raises(ValueError):
        estimate([1, bad], BOOT)


def test_reference_failure_and_invalid_output():
    metric = {"passed": True}
    report = {"passed": True, "comparisons": [{"passed": True, "metrics": [metric]}]}
    assert reference_state(report) == 1
    for field in ["passed", "scientific_output_valid"]:
        metric[field] = False
        with pytest.raises(ValueError, match="quality_failed"):
            reference_state(report)
        metric[field] = True


def test_schema_should_preserve_fields_and_dimensions():
    left = {"a": {"tensor": "start0/run", "shape": [2], "dtype": "fp16"}}
    renamed = {"a": left["a"] | {"tensor": "start1/run"}}
    assert structure(left) == structure(renamed)
    assert structure(left) != structure({"b": left["a"]})
    assert structure(left) != structure({"a": left["a"] | {"shape": [1]}})
    assert structure(left) != structure({"a": left["a"] | {"dtype": "fp32"}})


def request_fixture():
    memory = {
        "pid": 7,
        "pid_start_ticks": 18,
        "allocated_bytes": 1,
        "reserved_bytes": 2,
        "peak_allocated_bytes": 1,
        "peak_reserved_bytes": 2,
    }
    native = {
        "worker_initial": memory,
        "requests": 4,
        "profile_id": "p",
        "start_index": 0,
        "rejections": [],
        "expected_rejections": [],
    }
    rows = []
    for i, (phase, rep) in enumerate(
        [("first", 0), ("warmup", 0), ("steady", 0), ("steady", 1)]
    ):
        rows.append(
            {
                "case_id": "x",
                "start_index": 0,
                "profile_id": "p",
                "status": "passed",
                "phase": phase,
                "repetition": rep,
                "request_id": f"p/start0/x/{phase}/{rep}",
                "started_ns": i * 1000000,
                "finished_ns": (i + 1) * 1000000,
                "elapsed_ms": 1.0,
                "timing_scope": "prepared_native_call_to_cpu_output",
                "prior_task_calls": i,
                "memory_before": memory,
                "memory_after": memory,
            }
        )
    return rows, native


@pytest.mark.parametrize("damage", ["omitted", "duplicate", "time", "worker", "phase"])
def test_request_corruption(damage):
    rows, native = request_fixture()
    verify_rows(rows, native, ["x"], [], POLICY)
    if damage == "omitted":
        rows.pop()
    elif damage == "duplicate":
        rows[-1] = rows[-2]
    elif damage == "time":
        rows[-1]["elapsed_ms"] = 0.01
    elif damage == "worker":
        rows[2]["memory_after"] = rows[2]["memory_after"] | {"pid": 13}
    else:
        rows[0]["phase"] = "steady"
    with pytest.raises(ValueError):
        verify_rows(rows, native, ["x"], [], POLICY)


def fake_pairs():
    record = {
        "p50_ms": 2.0,
        "p90_ms": 2.5,
        "first_ms": 3.0,
        "window_s": 0.03,
        "active_s": 0.02,
        "count": 10,
        "work": {"jobs": 10},
        "rates_per_s": {"jobs": 10 / 0.03},
        "allocated_growth_bytes": 0,
        "peak_allocated_bytes": 10,
        "peak_reserved_bytes": 12,
        "rss_bytes": 40,
        "input_sha256": "x",
        "output_contract": "y",
        "work_sha256": "z",
    }
    pairs = []
    for i in range(6):
        engines = [
            {
                "profile": "p",
                "arm": k,
                "engine_construct_ms": 200,
                "process_to_first_call_ms": 500,
                "requests": 40,
                "recoveries": 8,
                "checks": 56,
            }
            for k in "AB"
        ]
        arms = {k: {c: copy.deepcopy(record) for c in CORE} for k in "AB"}
        arms["B"][CORE[2]].update(p50_ms=1.0, rates_per_s={"jobs": 20 / 0.03})
        pairs.append(
            {
                "pair": i,
                "order": "AB" if i % 2 == 0 else "BA",
                "arms": arms,
                "engines": engines,
            }
        )
    return pairs


@pytest.mark.parametrize("field", ["work_sha256", "output_contract", "input_sha256"])
def test_comparability_includes_every_start(field):
    pairs = fake_pairs()
    comparable_cases(pairs)
    pairs[-1]["arms"]["B"][CORE[0]][field] = "changed"
    with pytest.raises(ValueError, match="incomparable"):
        comparable_cases(pairs)


def test_known_gain_and_regression():
    pairs = fake_pairs()
    config = {"arms": {k: {"head": k} for k in "AB"}, "gain": 0.05, "regression": 0.05}
    plan = {
        "mode": "compare",
        "orders": ["AB", "BA"] * 3,
        "config": config,
        "bootstrap": BOOT,
        "primary": CORE[2],
        "controls": CORE[3:],
        "guards": [CORE[0], CORE[1], *CORE[3:]],
        "prereqs": {"calibration_warnings": []},
        "profiles": ["p"],
        "device": ["0", "test"],
    }
    usage = {"seconds": {"unknown": 0}}
    result = aggregate(plan, pairs, usage)
    assert result["recommend"] and result["cases"][2]["latency"]["ratio"] == 2
    assert result["cases"][2]["jobs_per_second"]["ratio"] == 2
    for pair in pairs:
        pair["arms"]["B"][CORE[-1]]["p50_ms"] = 4.0
    result = aggregate(plan, pairs, usage)
    assert result["worst_case"] == CORE[-1] and not result["recommend"]
    assert result["cases"][-1]["verdict"] == "regressed"
    with pytest.raises(ValueError, match="Incomplete"):
        aggregate(plan, pairs[:-1], usage)


def test_pair_retry_retains_failure_and_skips_verified(tmp_path, monkeypatch):
    root = tmp_path
    plan = {"orders": ["AB", "BA"], "device": "fixture", "mode": "calibrate"}
    monkeypatch.setattr(acquire, "idle", lambda device: {"state": "idle"})
    calls = []

    def step(plan, root, folder, key, i, lock):
        calls.append((i, key))
        (folder / key).mkdir()
        (folder / key / "data").write_text(key)
        if len(calls) == 2:
            raise RuntimeError("fake stop")
        return acquire.hashes(folder / key)

    monkeypatch.setattr(acquire, "run_arm", step)
    with pytest.raises(RuntimeError, match="fake stop"):
        acquire.sweep(plan, root, None)
    failed = root / "pair-000/attempt-001"
    initial = acquire.hashes(failed)
    acquire.sweep(plan, root, None)
    acquire.sweep(plan, root, None)
    assert initial == acquire.hashes(failed)
    assert calls == [(0, "A"), (0, "B"), (0, "A"), (0, "B"), (1, "B"), (1, "A")]
    folder = acquire.verified_pair(root, plan, 0)
    (folder / "A/data").write_text("damaged")
    with pytest.raises(ValueError, match="evidence changed"):
        acquire.sweep(plan, root, None)


def test_failure_report_for_unsealed_experiment(tmp_path):
    source = tmp_path / "test"
    source.mkdir()
    acquire.save(source / "plan.json", {"orders": ["AB", "BA"]})
    with pytest.raises(SystemExit) as exc:
        cli.main(["analyze", "--experiment", str(source)])
    assert exc.value.code == 1
    receipt = acquire.read_document(tmp_path / "test-report/failure.json")
    assert not receipt["recommend"] and receipt["status"] == "incomplete"
    assert len(receipt["cases"]) == 5 and len(receipt["schedule"]) == 2


def test_conclusion_is_plain_markdown(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cli,
        "receipt",
        lambda path: (
            {"mode": "qualify"},
            {"cases": [], "complete_pairs": 1, "recommend": False},
        ),
    )
    monkeypatch.setattr(cli, "render", lambda plan, result: "# Paired result\n\nOK\n")
    cli.main(["report", "--experiment", str(tmp_path / "test")])
    assert (
        tmp_path / "test-report/conclusion.md"
    ).read_text() == "# Paired result\n\nOK\n"
