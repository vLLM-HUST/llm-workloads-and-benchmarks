import json

import pytest

from vllm_hust_benchmark import aggregate_results as aggregate
from vllm_hust_benchmark import benchmark_metrics as metrics
from vllm_hust_benchmark import leaderboard_export as export
from vllm_hust_benchmark import perfgate_measurement as gate
from vllm_hust_benchmark.metric_semantics import METRIC_CATALOG


def payload(**extra):
    return dict(
        total_token_throughput=400,
        request_throughput=2,
        tokens_per_second=410,
        completed=2,
        failed=0,
        duration=5,
        total_output_tokens=100,
        mean_ttft_ms=7,
        mean_tpot_ms=3,
        p99_ttft_ms=12,
        **extra,
    )


def test_distinct_quantities():
    assert METRIC_CATALOG.resolve("output_throughput").name == "throughput_tps"
    assert METRIC_CATALOG.resolve("requests_per_second").unit == "requests/s"
    for alias in (
        "requests_per_second",
        "request_throughput",
        "tokens_per_second",
        "total_token_throughput",
    ):
        assert METRIC_CATALOG.resolve(alias).name != "throughput_tps"


@pytest.mark.parametrize(
    "value", [None, -1, True, float("inf"), float("nan"), 400, "broken"]
)
def test_no_fallback_in_gate_and_stability(tmp_path, value):
    raw = payload(output_throughput=value)
    path = tmp_path / "run.json"
    path.write_text(json.dumps(raw))
    assert (
        metrics.derive_metrics_from_benchmark_result(raw, peak_mem_mb=None)[
            "throughput_tps"
        ]
        is None
    )
    check = export._derive_long_context_constraints(raw, same_spec_payload=None)
    assert (
        check["long_context_throughput_stable"]
        is check["long_context_ttft_p99_stable"]
        is None
    )
    with pytest.raises(ValueError, match="throughput_tps"):
        gate.run_metrics_from_raw_result(path)


def test_valid_output_and_offline_mode(tmp_path):
    path = tmp_path / "run.json"
    raw = payload(output_throughput=20)
    path.write_text(json.dumps(raw))
    assert gate.run_metrics_from_raw_result(path)["throughput_tps"] == 20
    assert export._derive_long_context_constraints(raw, same_spec_payload=None)[
        "long_context_throughput_stable"
    ]
    raw.update(output_throughput=0, total_output_tokens=0)
    assert metrics.output_rate(raw) == 0
    assert (
        export._derive_long_context_constraints(raw, same_spec_payload=None)[
            "long_context_throughput_stable"
        ]
        is False
    )
    assert metrics.output_rate(payload()) is None
    assert (
        metrics.derive_metrics_from_benchmark_result(
            payload(), peak_mem_mb=None, benchmark_type="throughput"
        )["throughput_tps"]
        == 410
    )


def test_missing_repeat_and_incompatible_versions():
    a = dict(
        repeat_group="A",
        repeat_index=1,
        engine_version="1",
        metrics=dict(throughput_tps=None, ttft_ms=3),
    )
    b = dict(a, repeat_index=2, metrics=dict(throughput_tps=5, ttft_ms=5))
    with pytest.warns(UserWarning, match="Dropped"):
        (result,) = aggregate.aggregate_entries([a, b], method="mean")
    assert result["metrics"] == dict(ttft_ms=4, throughput_tps=None)
    assert b["metrics"]["throughput_tps"] == 5
    for change in (
        dict(engine_version="2"),
        dict(workload=dict(name="elsewhere")),
        dict(same_spec=dict(resolved_spec_hash="different")),
    ):
        with pytest.raises(ValueError, match="Inconsistent throughput"):
            aggregate.aggregate_entries([a, dict(b, **change)], method="mean")


def test_no_online_fallback_for_missing_batch_rate():
    metrics_row = metrics.derive_metrics_from_benchmark_result(
        {"output_throughput": 100, "total_token_throughput": 180},
        benchmark_type="throughput",
        peak_mem_mb=None,
    )
    assert metrics_row["throughput_tps"] is None
