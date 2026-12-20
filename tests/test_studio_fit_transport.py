import pytest
from vllm_hust_benchmark import studio_fit_transport as transport


@pytest.mark.parametrize(
    "allow,scope,plan",
    [(False, "full", None), (True, "full", "unexpected"), (True, "b01", None)],
)
def test_input_authority(tmp_path, allow, scope, plan):
    with pytest.raises(ValueError):
        transport.prepare(
            [dict(arrival_ms=0, input_tokens=12)],
            "test",
            None,
            scope,
            "0" * 64,
            plan,
            tmp_path,
            allow,
            None,
        )


def test_changed_after_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(transport, "verify", lambda *args: dict(sha256="0" * 64))
    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "fit.requests.jsonl").write_text("{}")
    with pytest.raises(ValueError):
        transport.prepare([], "validation", 0, "full", "x", None, tmp_path, True, None)
