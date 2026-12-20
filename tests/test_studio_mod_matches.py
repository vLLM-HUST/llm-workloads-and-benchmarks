import importlib
from pathlib import Path

import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("check_studio_mod_matches")


def test_revisit_keeps_last_token(api):
    assert (
        api.revisit(
            [[32, False, [[32, 0]], 8], [33, True, [[32, 1]], 2], [64, True, [], 5]]
        )
        == 2
    )


def test_no_control_promotion(api):
    row = dict(file="plan", role="delay_control", sha256="abc", pairs=1, rows=3)
    diag = dict(id="prefill-admission", groups=[row])
    plan = dict(
        groups=dict(plan=dict(sha256="abc", events=[[0, 1], [1000, 257], [1100, 2]]))
    )
    assert api.check_diagnostic(diag, plan, {})["plan"] == row
    with pytest.raises(ValueError, match="negative control"):
        api.check_diagnostic(diag, plan, {"prefill-admission"})
    row["pairs"] = 2
    with pytest.raises(ValueError, match="timing"):
        api.check_diagnostic(diag, plan, {})


@pytest.mark.parametrize(
    "field,value", [("score", 1), ("direct", False), ("files", []), ("reason", "30 块")]
)
def test_refuse_bad_claim(api, field, value):
    m = dict(
        id="kv-tiering-migration",
        role="optimization",
        evidence=dict(visibility="public"),
        match_rule="distance",
        uses=["E02/eviction"],
        why="contrast",
        condition="tiering",
    )
    f = dict(file="one", rows=8, sha256="abc")
    g = {"one": dict(file="one", n=8, sha="abc", metrics={"块重访距离|块": 0})}
    item = dict(id=m["id"], files=[f], reason="34 块", direct=True)
    args = m, m["uses"], g, [{"max": 34}], {}
    api.check_match(item, *args)
    with pytest.raises(ValueError):
        api.check_match({**item, field: value}, *args)


def test_ambiguous_key(api):
    r = dict(
        direction="A", use="main", stage="verified_generation", key="k", local=dict(x=2)
    )
    assert len(api.identities([r])["A/main"]["k"]) == 64
    with pytest.raises(ValueError, match="duplicate key"):
        api.identities([r, r])


def test_pinned_companion_and_empty_media(tmp_path):
    from hashlib import sha256
    import json
    from vllm_hust_benchmark.studio_project_defaults import _verify_registered

    media = tmp_path / "media"
    media.mkdir()
    study = tmp_path / "study.json"
    study.write_bytes(b"{}")
    plan = tmp_path / "a.jsonl"
    plan.write_bytes(b"[]")
    obj = dict(
        schema="studio-construction/v0.1",
        files_sha256={plan.name: sha256(plan.read_bytes()).hexdigest()},
        study_sha256=sha256(study.read_bytes()).hexdigest(),
    )
    raw = json.dumps(obj).encode()
    (tmp_path / "manifest.json").write_bytes(raw)
    args = "id", tmp_path, sha256(raw).hexdigest()
    assert _verify_registered(*args)["verified_files"] == 1
    study.write_bytes(b"[]")
    with pytest.raises(ValueError):
        _verify_registered(*args)
    study.write_bytes(b"{}")
    (media / "other").write_bytes(b"")
    with pytest.raises(ValueError):
        _verify_registered(*args)
