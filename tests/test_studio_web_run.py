"""No model or external requests: test byte integrity, server identity and all-arm preflight."""

import json
from zipfile import ZipFile
from io import BytesIO
import pytest
from vllm_hust_benchmark import studio_web_run as runner
from vllm_hust_benchmark import studio_web_export as exporter
from vllm_hust_benchmark.studio_transport import Budget, _serialize
from vllm_hust_benchmark.studio_results import digest, plan_row


def fixture(path, port=8000):
    data = [dict(prompt_token_ids=[3, 4])]
    plan = [plan_row(0, "q", digest(data[0]), 0, 1, 2)]
    budget = Budget(port, "example", 1, 1, 60, 1, 20, 1)
    header, req = _serialize(
        path,
        dict(config_id="c" * 64, plan=plan, plan_sha256=digest(plan)),
        data,
        budget,
        True,
        True,
        1,
    )
    contract = dict(mod="baseline", model_sha256=digest("example"))
    return exporter.freeze(
        (header, req, budget, contract, None), "off", "ttft:500", "a" * 32
    )


def test_preflight_stops_before_first_arm(tmp_path, monkeypatch):
    first = fixture(tmp_path)
    second = fixture(tmp_path, 8001)
    seen = []

    def models(port):
        seen.append(port)
        return [{"id": "example" if port == 8000 else "wrong", "max_model_len": 4}]

    monkeypatch.setattr(runner, "local_models", models)

    def forbidden(*a):
        pytest.fail("dispatched before validating all services")

    monkeypatch.setattr(runner.studio_transport, "_run", forbidden)
    with pytest.raises(ValueError):
        runner.run(dict(schema="studio-web-run/1", jobs=[first, second]), tmp_path)
    assert seen == [8000, 8001]
    with pytest.raises(ValueError):
        runner.preflight(first, [{"id": "example", "max_model_len": 2}])
    first["requests"][0][0]["prompt"][0] = 9
    with pytest.raises(ValueError):
        runner.preflight(first, models(8000))


def test_fixed_runtime_inventory(tmp_path, monkeypatch):
    job = fixture(tmp_path)
    with pytest.raises(FileNotFoundError):
        exporter.archive([job], tmp_path, "local")
    monkeypatch.setattr(exporter, "WHEELS", {})
    with ZipFile(BytesIO(exporter.archive([job], tmp_path, "local"))) as archive:
        assert json.loads(archive.read("plan.json"))["jobs"] == [job]
        assert "vllm_hust_benchmark/studio_transport.py" in archive.namelist()
        assert not any("llm_serving_workloads" in path for path in archive.namelist())


def test_prepare_does_not_allow_scoring_or_changed_plan(tmp_path):
    job = fixture(tmp_path)
    body = job["requests"][0]
    plan = job["header"]["workload"]["plan"]
    plan[0]["input_tokens"] += 1
    with pytest.raises(ValueError):
        runner.preflight(job, [{"id": "example"}])
    with pytest.raises(ValueError):
        exporter.freeze((job["header"], [body], None, {}, True), "off", None, "a" * 32)
