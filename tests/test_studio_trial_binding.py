from hashlib import sha256
import json
import pytest
from vllm_hust_benchmark import studio_trial_binding as tb


def test_explicit_assignment(monkeypatch):
    monkeypatch.setattr(tb, "selection", lambda *a: ("baseline.plan.jsonl", "a" * 64))
    args = ("b" * 64, "prefix-router-migration", "ttft", "dual")
    w = dict(config_id=args[0], manifest_sha256="d" * 64, group_sha256="a" * 64)
    key = tb.identity(
        *args, w["manifest_sha256"], "baseline.plan.jsonl", w["group_sha256"]
    )["binding_sha256"]
    tb.check_offer(w, args[0], "baseline", *args[1:], key)
    for group, component, target, profile, pin in [
        ("candidate", *args[1:], key),
        ("baseline", args[1], "tail", "dual", key),
        ("baseline", "another", "ttft", "dual", key),
        ("baseline", args[1], "ttft", "delay", key),
        ("baseline", *args[1:], "0" * 64),
    ]:
        with pytest.raises(ValueError):
            tb.check_offer(w, args[0], group, component, target, profile, pin)


def test_unknown_or_changed_profiles(monkeypatch, tmp_path):
    raw = json.dumps(dict(registry=tb.PIN, measured=False, results={})).encode()
    path = tmp_path / "project-profiles-v1.json"
    path.write_bytes(raw)
    monkeypatch.setattr(tb, "files", lambda _: tmp_path)
    monkeypatch.setattr(tb, "PROFILE_PIN", sha256(raw).hexdigest())
    with pytest.raises(ValueError):
        tb.selection("unknown", "component", "ttft", "dual")
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError):
        tb.selection("unknown", "component", "ttft", "dual")


def test_receipt_trial_rejects_extra_or_relabelled_fields(monkeypatch):
    monkeypatch.setattr(tb, "selection", lambda *a: ("baseline.plan.jsonl", "c" * 64))
    cid = "a" * 64
    monkeypatch.setattr(tb, "registry", lambda: {cid: dict(manifest="b" * 64)})
    workload = dict(config_id=cid, manifest_sha256="b" * 64, group_sha256="c" * 64)
    doc = tb.identity(
        cid,
        "prefix-router-migration",
        "tail",
        "dual",
        "b" * 64,
        "baseline.plan.jsonl",
        "c" * 64,
    )
    header = dict(workload=workload, offer_trial=doc)
    assert tb.receipt_trial(header) == (
        "prefix-router-migration",
        "tail",
        "dual",
        doc["binding_sha256"],
    )
    for change in (
        dict(target="ttft"),
        dict(profile="delay"),
        dict(extra="unknown"),
        dict(file="candidate.plan.jsonl"),
        dict(binding_sha256="f" * 64),
    ):
        with pytest.raises(ValueError):
            tb.receipt_trial(dict(header, offer_trial=dict(doc, **change)))


def test_offer_pair_requires_binding_and_exact_labels():
    pair = dict(id="a" * 32, arm="off")
    assert tb.check_pair(dict(offer_trial={}, offer_pair=pair)) == pair
    assert tb.check_pair({}) is None
    with pytest.raises(ValueError):
        tb.check_pair(dict(offer_pair=pair))
    for bad in (
        dict(pair, id="a" * 31),
        dict(pair, arm="baseline"),
        dict(pair, extra=True),
        None,
    ):
        with pytest.raises(ValueError):
            tb.check_pair(dict(offer_trial={}, offer_pair=bad))


def test_pipeline_overlap_margin():
    # First chunk 10 tokens, second 9. With slower stage two the overlap cannot exceed stage one of chunk two.
    half, equal, double = tb.pipeline_margin([10, 9] * 4)
    assert [v["mean_break_even"] for v in (half, equal, double)] == [70, 126, 126]
    assert tb.pipeline_margin([2, 10] * 4)[2]["per_pulse"] == [56] * 4
    for bad in ([2, 3] * 3, [0, 4] * 4, [True, 1] * 4):
        with pytest.raises(ValueError):
            tb.pipeline_margin(bad)


def test_use_binding_does_not_transfer_across_aliased_uses(monkeypatch, tmp_path):
    routes = dict(
        rows=[
            dict(id="router", role="optimization", uses=["E02/main"]),
            dict(id="both", role="optimization", uses=["E02/main", "E02/eviction"]),
        ]
    )
    raw = json.dumps(routes).encode()
    (tmp_path / "mod-routes-v1.json").write_bytes(raw)
    monkeypatch.setattr(tb, "files", lambda _: tmp_path)
    monkeypatch.setattr(tb, "ROUTES_PIN", sha256(raw).hexdigest())
    monkeypatch.setattr(
        tb,
        "registry",
        lambda: {
            "cid": dict(bindings=[dict(use=k) for k in ("E02/main", "E02/eviction")])
        },
    )

    def pin(use):
        data = dict(
            schema="studio-use-binding/1",
            use=use,
            binding_sha256="a" * 64,
            routes_sha256=tb.ROUTES_PIN,
        )
        return sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    assert (
        tb.check_use("cid", "router", "a" * 64, "E02/main", pin("E02/main"))["use"]
        == "E02/main"
    )
    for component, use, expected in (
        ("router", "E02/eviction", pin("E02/eviction")),
        ("both", "E02/eviction", pin("E02/main")),
        ("router", None, None),
    ):
        with pytest.raises(ValueError):
            tb.check_use("cid", component, "a" * 64, use, expected)


def test_upstream_only_controllers_not_bound_to_new_experiments():
    tb.check_new_trial("prefix-router-migration")
    for key in ("instance-controller", "kv-controller"):
        with pytest.raises(ValueError):
            tb.check_new_trial(key)
