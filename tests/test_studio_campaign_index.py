from hashlib import sha256
import json
from pathlib import Path
import runpy

import pytest
from vllm_hust_benchmark.studio_results import digest

tool = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/studio_campaign_index.py")
)


def sample(name):
    header = dict(schema="studio-campaign/v1", protocol=dict(pairs=1, baseline="off"))

    def run(key):
        return dict(arm=key, pair=1, process=digest(key), receipt_sha256=digest([key]))

    return dict(
        header=header,
        contract_id=digest(header),
        origin="fixture",
        arms=[dict(id="off"), dict(id=name)],
        runs=[run("off"), run(name)],
    )


def source(tmp_path, name, doc):
    path = tmp_path / name
    raw = json.dumps(doc).encode()
    path.write_bytes(raw)
    return path, sha256(raw).hexdigest()


def test_stable_pins(tmp_path):
    sources = [source(tmp_path, name, sample(name)) for name in ("one", "two")]
    index = tool["index"](sources)
    assert index == tool["index"](sources[::-1])
    assert str(tmp_path) not in json.dumps(index)
    with pytest.raises(ValueError):
        tool["index"]([sources[0], sources[0]])
    sources[0][0].write_bytes(b"{}")
    with pytest.raises(ValueError):
        tool["index"](sources)


@pytest.mark.parametrize(
    "fault", ["origin", "base", "missing", "repeat", "process", "receipt", "budget"]
)
def test_incompatible(tmp_path, fault):
    a, b = sample("one"), sample("two")
    if fault == "origin":
        b["origin"] = "measured"
    if fault == "base":
        b["runs"][0]["process"] = digest("new")
    if fault == "missing":
        b["runs"].pop(0)
    if fault == "repeat":
        b["arms"][1]["id"] = "one"
    if fault in ("process", "receipt"):
        field = "process" if fault == "process" else "receipt_sha256"
        b["runs"][1][field] = a["runs"][1][field]
    if fault == "budget":
        b["header"]["limits"] = {"tail_ms": 50}
        b["contract_id"] = digest(b["header"])
    with pytest.raises(ValueError):
        tool["index"]([source(tmp_path, "a", a), source(tmp_path, "b", b)])


def test_partition_multiple_servers(tmp_path):
    first = [source(tmp_path, k, sample(k)) for k in ("a", "b")]
    other = sample("c")
    other["runs"][0]["receipt_sha256"] = digest("other baseline")
    different = sample("d")
    different["header"]["environment"] = {"device": "second"}
    different["contract_id"] = digest(different["header"])
    batch = first + [source(tmp_path, "c", other), source(tmp_path, "d", different)]
    report = tool["groups"](batch)
    assert report == tool["groups"](batch[::-1])
    assert not report["ranking_eligible"] and len(report["groups"]) == 3
    shared = next(g for g in report["groups"] if g["next"] == "check_merge")
    assert shared["files"] == tool["index"](first)["files"]
    assert str(tmp_path) not in json.dumps(report)
    with pytest.raises(ValueError):
        tool["index"](batch)
