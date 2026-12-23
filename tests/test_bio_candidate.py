"""A successful binding check cannot confer release permissions."""

from datetime import datetime, timezone
import json
import pytest
from vllm_hust_benchmark import bio_candidate as gate
from vllm_hust_benchmark.bio_catalog import digest


@pytest.fixture
def request_record(monkeypatch):
    req = {
        "base": "a" * 40,
        "candidate": "b" * 40,
        "protocol": "c" * 64,
        "receipt_sha256": "d" * 64,
        "max_age_seconds": 60,
    }
    fixture = (
        dict(id="r2", **req),
        dict(spec=dict(primary="main", regression=0.05)),
        dict(
            exploratory_only=True,
            summary={"ctrl": dict(protected=True, interval=[-0.051, 0.02])},
        ),
        14,
        10_000_000_000,
        datetime.fromtimestamp(20, timezone.utc),
    )
    monkeypatch.setattr(gate, "load_bound", lambda *args: fixture)
    monkeypatch.setattr(gate.time, "time_ns", lambda: 80_000_000_000)
    return req


def test_replay_not_current(request_record, tmp_path):
    then = gate.assess(tmp_path, request_record, historical=True)
    now = gate.assess(tmp_path, request_record)
    assert then["binding"] == "verified" and then["age_seconds"] == 10
    assert then["review_required"] == ["protection_not_established/ctrl"]
    assert now["binding"] == "blocked" and now["issues"][0]["code"] == "expired"
    assert "observations" not in now
    for result in (then, now):
        assert not result["release_authorized"] and not result["merge_authorized"]


@pytest.mark.parametrize("field", ["base", "candidate", "protocol"])
def test_wrong_comparison(request_record, field, tmp_path):
    bad = request_record | {field: "0" * len(request_record[field])}
    result = gate.assess(tmp_path, bad)
    assert result["binding"] == "blocked"
    assert [i["code"] for i in result["issues"]] == ["wrong_" + field, "expired"]


def test_missing_validity_is_not_permission(request_record, tmp_path):
    del request_record["max_age_seconds"]
    result = gate.assess(tmp_path, request_record)
    assert "no_declared_lifetime" in result["review_required"]
    assert not result["release_authorized"]


def test_bad_receipt(tmp_path):
    (tmp_path / "R2-receipt.json").write_text("{}")
    req = {
        "base": "a" * 40,
        "candidate": "b" * 40,
        "protocol": "c" * 64,
        "receipt_sha256": "d" * 64,
    }
    result = gate.assess(tmp_path, req)
    assert result["binding"] == "blocked" and "receipt" in result["issues"][0]["detail"]
    path = tmp_path / "request.json"
    path.write_text(json.dumps(req))
    with pytest.raises(SystemExit) as e:
        gate.main([str(tmp_path), "--request", str(path)])
    assert e.value.code == 1
    with pytest.raises(ValueError):
        gate.assess(tmp_path, req | {"max_age_seconds": True})


def test_raw_identity(tmp_path):
    (tmp_path / "history").mkdir()
    (tmp_path / "run").mkdir()
    paths = [
        "review.json",
        "run/aa.json",
        "run/qualification.json",
        "run/formal.json",
        "run/protocol.json",
        "run/object",
    ]
    for path in paths:
        (tmp_path / path).write_text("{}")
    index = tmp_path / "history/raw.sha256"
    index.write_text(
        "".join(digest(tmp_path / path) + "  " + path + "\n" for path in paths[1:])
    )
    files = {p: digest(tmp_path / p) for p in paths[:-1]}
    files["history/raw.sha256"] = digest(index)
    assert gate.check_files(tmp_path, {"files": files}) == 5
    (tmp_path / "run/object").write_text("tamper")
    with pytest.raises(ValueError, match="Raw evidence changed"):
        gate.check_files(tmp_path, {"files": files})
    (tmp_path / "run/object").unlink()
    with pytest.raises(ValueError, match="Missing or extra"):
        gate.check_files(tmp_path, {"files": files})
    with pytest.raises(ValueError):
        gate.bound_file(tmp_path, "../object")
