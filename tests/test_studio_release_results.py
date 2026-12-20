import pytest
from vllm_hust_benchmark import studio_release_results as b


def test_requires_full_set_and_closed_journal(monkeypatch, tmp_path):
    with pytest.raises(ValueError):
        b.bind(tmp_path, {}, "fixture")
    runs = {k: dict(directory=str(tmp_path), result_sha256="0" * 64) for k in b.ARMS}
    monkeypatch.setattr(b, "verify_set", lambda path: dict(arms=[{}] * 3))
    monkeypatch.setattr(b, "inspect_run", lambda path: dict(state="unknown"))
    with pytest.raises(ValueError):
        b.bind(tmp_path, runs, "fixture")
    for flag in ("unresolved", "torn", "sha256"):
        status = dict(state="recorded", unresolved=0, torn=False, sha256="0" * 64)
        status[flag] = 1
        monkeypatch.setattr(b, "inspect_run", lambda path: status)
        with pytest.raises(ValueError):
            b.bind(tmp_path, runs, "fixture")
