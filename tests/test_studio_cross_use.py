"""Cross-use evidence must never be presented as execution authorization."""

import importlib
from pathlib import Path

import pytest


def test_check_decisions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    verify = importlib.import_module("check_studio_cross_use").verify
    k = "prefix-router-migration"
    hit = dict(id=k, direct=False, files=[dict(sha256="one")])
    routes = dict(
        index="test",
        rows=[dict(id=k, uses=["C01/main"])],
        config_uses={"cid": ["E02/eviction"]},
        mechanisms=dict(matches={"cid": [hit]}),
    )
    x = dict(
        id=k, state="blocked", reason="one replica", eligible=False, groups=["one"]
    )
    r = dict(
        index="test",
        target="ttft",
        config_id="cid",
        context_issue=None,
        cross_use_checks=[x],
        trial_top=[],
        remaining=[],
        measured_top=[],
        excluded=[],
        settings=dict(stack="vllm-ascend", apc=True, replicas=1),
        cross_use_assumptions=dict(domain="shared_if_missing"),
    )
    assert verify(routes, [r])["states"] == {"blocked": 1}
    for bad in [
        dict(cross_use_checks=[]),
        dict(measured_top=[dict(component=k)]),
        dict(cross_use_checks=[dict(x, state="needs_adapter")]),
        dict(cross_use_checks=[dict(x, groups=["wrong"])]),
        dict(cross_use_checks=[dict(x, eligible=True)]),
    ]:
        with pytest.raises(ValueError):
            verify(routes, [r | bad])
    with pytest.raises(ValueError):
        verify(routes, [])
