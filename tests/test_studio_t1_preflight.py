import json
from pathlib import Path
import pytest


@pytest.fixture
def preflight(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import studio_t1_preflight as p

    return p


def test_source_identity(preflight, tmp_path):
    p = preflight
    base = tmp_path / "pkg"
    base.mkdir()
    pins = {"part.py": p.digest(b"original")}
    assert p.source_status(None, pins)["status"] == "not_supplied"
    assert p.source_status(base, pins)["missing"] == ["part.py"]
    part = base / "part.py"
    part.write_bytes(b"original")
    assert p.source_status(base, pins)["status"] == "matched"
    part.write_bytes(b"changed")
    assert p.source_status(base, pins)["different"] == ["part.py"]
    assert p.pinned(part, p.digest(b"changed")) == b"changed"
    with pytest.raises(ValueError):
        p.pinned(part, pins["part.py"])
    with pytest.raises(ValueError):
        p.source_status(base, {"../outside": "bad"})


def test_limits_and_historical_drift(preflight):
    rows = [
        dict(probe=i % 2 == 0, position=i, observed_input_tokens=99) for i in range(16)
    ]
    ok = preflight.compare_lengths([99] * 16, rows)
    assert (
        ok["total"] == 99 * 48
        and ok["status"] == "lengths_only"
        and not ok["token_identity_verified"]
    )
    drift = preflight.compare_lengths([2503, 98] + [99] * 14, rows)
    assert (
        drift["status"] == "blocked"
        and drift["over_limit"] == 1
        and drift["mismatched_positions"] == [0, 1]
    )
    for bad in ([99] * 15, [True] * 16, [0] * 16):
        with pytest.raises(ValueError):
            preflight.compare_lengths(bad, rows)


def test_metadata_never_attests_weights(preflight, tmp_path):
    expected = dict(architecture="expected")
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["expected"]}))
    assert preflight.model_status(tmp_path, expected)["status"] == "blocked"
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(dict(chat_template="test"))
    )
    result = preflight.model_status(tmp_path, expected)
    assert result["status"] == "metadata_only" and result["weights_verified"] is False
    assert (
        preflight.model_status(tmp_path, dict(architecture="other"))["status"]
        == "blocked"
    )


def test_version_exact(preflight, monkeypatch):
    monkeypatch.setattr(preflight.metadata, "version", lambda k: "1.2+dev")
    assert preflight.versions(dict(vllm="1.2+dev"))["vllm"]["match"]
    assert not preflight.versions(dict(vllm="1.2"))["vllm"]["match"]
