import gzip
from hashlib import sha256
import json
from pathlib import Path
import runpy

import pytest

m = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/studio_cache_history.py")
)


def test_reproduce():
    raw = (
        json.dumps(
            m["export"](), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        + b"\n"
    )
    assert (
        sha256(raw).hexdigest()
        == "ea1711c320d7348fdab92ac6fe4d446e3dd068b46e67adb8a3fbabe218152df0"
    )


def test_not_positional():
    read = m["inventory"](m["ROOT"], m["PD"])
    archive = json.loads(gzip.decompress(read("observations.json.gz")))
    rows = archive["arms"]["B-after"]

    def altered(name):
        return (
            gzip.compress(json.dumps(archive).encode())
            if name == "observations.json.gz"
            else read(name)
        )

    rows.reverse()
    assert m["pegaflow"](read) == m["pegaflow"](altered)
    rows[0]["id"] = rows[1]["id"]
    with pytest.raises(ValueError):
        m["pegaflow"](altered)


@pytest.mark.parametrize(
    "key,value",
    [
        ("request_id", "absent"),
        ("dataset", "other"),
        ("node_id", "node3"),
        ("policy", "unknown"),
        ("http_status", "503"),
        ("seed", "1"),
    ],
)
def test_bad_route(key, value):
    read = m["inventory"](m["ROOT"], m["ROUTER"])
    metrics, timings, stages = [
        m["rows"](read(k + ".csv"))
        for k in ("request-metrics", "router-timings", "per-point")
    ]
    protocol = json.loads(read("protocol.json"))
    normal = m["join_router"](metrics, timings, stages, protocol)
    assert normal == m["join_router"](metrics, timings[::-1], stages, protocol)
    timings[0][key] = value
    with pytest.raises(ValueError):
        m["join_router"](metrics, timings, stages, protocol)
