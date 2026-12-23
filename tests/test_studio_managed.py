"""No accelerator or model: use an owned loopback process and exact event ordering."""

import base64
import json
import socket
import sys
from hashlib import sha256
from types import SimpleNamespace

import pytest

from vllm_hust_benchmark import studio_managed as managed


def test_settings(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "tokenizer.json").write_bytes(b"abc")
    job = {
        "contract": {
            "managed": True,
            "mod": "demo",
            "tokenizer_sha256": sha256(b"abc").hexdigest(),
        }
    }
    opts = base64.b64encode(
        json.dumps(
            dict(path=str(tmp_path), tp=1, devices="inherit", ids="", timeout=20)
        ).encode()
    )
    monkeypatch.setattr(managed.shutil, "which", lambda _: sys.executable)
    monkeypatch.delenv("STUDIO_MOD_SWITCHES", raising=False)
    with pytest.raises(ValueError):
        managed.settings(opts, [job])
    monkeypatch.setenv("STUDIO_MOD_SWITCHES", '{"demo":"DEMO_ENABLED"}')
    assert managed.settings(opts, [job])["switches"] == {"demo": "DEMO_ENABLED"}
    (tmp_path / "tokenizer.json").write_bytes(b"changed")
    with pytest.raises(ValueError):
        managed.settings(opts, [job])


@pytest.mark.skipif(sys.platform != "linux", reason="Linux supervisor")
def test_same_port_is_released_between_switches_and_after_failure(tmp_path):
    exe = tmp_path / "vllm"
    exe.write_text(
        "#!"
        + sys.executable
        + "\nimport os,sys,socket,time\ns=socket.socket()\ns.bind(('127.0.0.1',int(sys.argv[sys.argv.index('--port')+1])))\nprint(os.environ['DEMO_ENABLED'],flush=True)\ns.listen()\ntime.sleep(30)\n"
    )
    exe.chmod(0o700)
    cfg = dict(
        binary=str(exe),
        model="model",
        tp=1,
        ids="",
        timeout=5,
        switches={"demo": "DEMO_ENABLED"},
    )
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    for arm, expected in [("off", "0"), ("on", "1")]:
        job = {"arm": arm, "contract": {"mod": "demo", "context": 128}}
        with (
            pytest.raises(RuntimeError),
            managed.service(
                cfg, job, SimpleNamespace(port=port, model="m"), tmp_path / arm
            ) as proc,
        ):
            assert (tmp_path / arm).read_text().strip() == expected
            raise RuntimeError
        assert proc.poll() is not None
