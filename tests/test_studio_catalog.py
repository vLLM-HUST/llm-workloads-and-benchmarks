import json
from hashlib import sha256

import pytest

from vllm_hust_benchmark import studio_catalog as api


def test_identity_and_negative_controls(monkeypatch):
    key = sha256(b'{"a":2,"b":1}').hexdigest()
    item = {"manifest": "a" * 64, "bindings": [["D/use", "sample", ["S"]]]}
    raw = json.dumps(
        {"schema": "studio-defaults/v1", "release": "1324", "cases": {key: item}}
    ).encode()
    with pytest.raises(ValueError, match="digest"):
        api.read_catalog(raw)
    monkeypatch.setattr(api, "PIN", sha256(raw).hexdigest())
    data, counts = api.read_catalog(raw)
    assert counts == dict(configs=1, bindings=1, sources=1, uses=1)
    assert api.resolve(data, {"b": 1, "a": 2})["config_id"] == key
    with pytest.raises(ValueError, match="Unregistered"):
        api.resolve(data, {"a": 2, "b": True})
    with pytest.raises(ValueError, match="Duplicate"):
        json.loads('{"a":1,"a":2}', object_pairs_hook=api.unique)
