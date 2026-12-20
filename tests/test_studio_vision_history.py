import pytest
from vllm_hust_benchmark.studio_vision_history import METRICS, metrics


def test_metrics_unit_and_denominator():
    r = dict.fromkeys(METRICS, 1)
    r.update(
        backend="openai-chat",
        model_id="Qwen2.5-VL-7B-Instruct",
        num_prompts=1000,
        completed=999,
        duration=10,
        total_output_tokens=200,
        output_throughput=20,
    )
    assert metrics(r)["failed"] == 1
    for change in (
        dict(output_throughput=200),
        dict(completed=1000),
        dict(duration=0),
        dict(mean_ttft_ms=float("inf")),
        dict(request_rate=True),
    ):
        with pytest.raises(ValueError):
            metrics(dict(r, **change))


def test_count_code_pins_before_loading_definitions(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_studio_vision_counts as audit

    rev, profile = audit.VERSIONS["v018"]
    source = tmp_path / rev / next(iter(audit.PINS[profile]))
    source.parent.mkdir(parents=True)
    source.write_bytes(b"wrong revision")
    with pytest.raises(ValueError):
        audit.files_for(tmp_path, rev, profile, False)
