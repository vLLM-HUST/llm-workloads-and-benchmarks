import json
import pytest

from vllm_hust_benchmark import studio_results as api


def test_capture_and_identity():
    plan = api.plan_row(0, "native-key", api.digest("input"), 3.5, 8)
    assert plan["planned_ns"] == 3500000
    fields = dict(
        request_id="engine", status="ok", submitted_ns=3510000, finished_ns=9000000
    )
    event = api.observation(plan, **fields, payload_sha256=api.digest("input"))
    assert event["first_token_ns"] is None and event["received_ns"] is None
    assert event["submitted_ns"] != event["planned_ns"]
    assert "native-key" not in json.dumps(event)
    with pytest.raises(ValueError):
        api.observation(plan, **fields, payload_sha256=api.digest("different input"))


def test_exclusive_output(tmp_path):
    target = tmp_path / "empty.json"
    api.save(target, {}, [], [], origin="fixture", source_sha256=api.digest([]))
    with pytest.raises(FileExistsError):
        api.save(target, {}, [], [], origin="fixture", source_sha256=api.digest([]))
