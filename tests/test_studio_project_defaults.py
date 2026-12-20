from hashlib import sha256
import json
import pytest
from vllm_hust_benchmark import studio_project_defaults as defaults


def test_frozen_inventory(tmp_path, monkeypatch):
    path = tmp_path / "input.jsonl"
    path.write_bytes(b"{}\n")
    raw = json.dumps(
        dict(files_sha256={path.name: sha256(path.read_bytes()).hexdigest()})
    ).encode()
    (tmp_path / "manifest.json").write_bytes(raw)
    monkeypatch.setattr(
        defaults, "registry", lambda: {"known": {"manifest": sha256(raw).hexdigest()}}
    )
    assert defaults.verify("known", tmp_path)["verified_files"] == 1
    with pytest.raises(ValueError):
        defaults.verify("unknown", tmp_path)
    path.write_bytes(b"[]\n")
    with pytest.raises(ValueError):
        defaults.verify("known", tmp_path)
    path.write_bytes(b"{}\n")
    other = tmp_path / "extra"
    other.write_bytes(b"")
    with pytest.raises(ValueError):
        defaults.verify("known", tmp_path)
    other.unlink()
    path.rename(other)
    path.symlink_to(other)
    with pytest.raises(ValueError):
        defaults.verify("known", tmp_path)


def test_size_uses_verified_bytes(tmp_path, monkeypatch):
    body = b"{}\n{}\n"
    path = tmp_path / "inputs.jsonl"
    path.write_bytes(body)
    raw = json.dumps(dict(files_sha256={path.name: sha256(body).hexdigest()})).encode()
    (tmp_path / "manifest.json").write_bytes(raw)
    pin = sha256(raw).hexdigest()
    monkeypatch.setattr(defaults, "registry", lambda: {"known": {"manifest": pin}})
    assert defaults.plan_size("known", tmp_path) == dict(
        manifest_sha256=pin, files=2, plan_bytes=len(body) + len(raw), jsonl_rows=2
    )
    path.write_bytes(body[::-1])
    with pytest.raises(ValueError):
        defaults.plan_size("known", tmp_path)
