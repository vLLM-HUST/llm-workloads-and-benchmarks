"""G11-G15. Pure CPU fixtures. No server imports or access to a service."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from zipfile import ZipFile

import pytest

from vllm_hust_benchmark.bio_attribution import cli
from vllm_hust_benchmark.bio_attribution.contract import call as validate_call, index
from vllm_hust_benchmark.bio_attribution.cost import account_hosts
from vllm_hust_benchmark.bio_attribution.identity import compare
from vllm_hust_benchmark.bio_attribution.trace import trace
from vllm_hust_benchmark.bio_delivery.contract import Invalid

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/fixtures/bio_attribution"


def load(key):
    return json.loads((DATA / f"{key}.json").read_bytes())


@pytest.fixture
def doc():
    return load("trace")


def digest(value):
    return sha256(
        (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    ).hexdigest()


def pin(pair, i):
    a = pair["before"]["components"][i]
    b = pair["after"]["components"][i]

    def canonical(c):
        return digest({**c, "capabilities": sorted(c["capabilities"])})

    return dict(id=a["id"], before=canonical(a), after=canonical(b))


def change(i, part, value):
    pair = load("pair")
    b = pair["after"]["components"][i]
    b[part] = value
    if i != 4:
        pair["allow"].append(pin(pair, i))
    else:
        pair["allow"] = [pin(pair, i)]
    return pair


def reasons(pair):
    report = compare(pair)
    assert not report["identity_admitted"]
    return {x["reason"] for x in report["blockers"]}


def event(doc, kind, **match):
    return next(
        e
        for e in doc["events"]
        if e["kind"] == kind and all(e[k] == v for k, v in match.items())
    )


def test_pinned_change_is_not_a_performance_conclusion():
    pair = load("pair")
    outcome = compare(pair)
    assert outcome["identity_admitted"] and outcome["blockers"] == []
    assert outcome["required_checks"] == [
        "cancel",
        "dependencies",
        "feedback",
        "sharing",
    ]
    assert outcome["required_checks"] == outcome["unverified"]
    assert all(
        outcome[k] is None for k in ("benefit", "release_authorized", "comparable")
    )
    pair["allow"].clear()
    assert reasons(pair) == {"undeclared_change"}


def test_same_version_replacement_even_when_allowed():
    pair = load("pair")
    b = pair["after"]["components"][1]
    for key in ["declared", "installed", "loaded"]:
        b[key]["sha256"] = "9" * 64
    pair["allow"].append(pin(pair, 1))
    assert reasons(pair) == {"same_version_different_digest"}


@pytest.mark.parametrize("key", ["declared", "installed", "loaded"])
def test_recorded_layers(key):
    assert "missing_" + key in reasons(change(4, key, None))
    altered = dict(version="0.31.dev740+build", sha256="f" * 64)
    assert any(s.endswith("_mismatch") for s in reasons(change(4, key, altered)))


@pytest.mark.parametrize(
    "idx,check",
    [
        (0, "protocol"),
        (1, "admission"),
        (2, "last_access"),
        (3, "reference"),
        (4, "feedback"),
        (5, "loaded_operation"),
        (6, "discovery_on_off"),
        (7, "denominator"),
        (8, "clock_domains"),
    ],
)
def test_selection_reasons(idx, check):
    pair = change(idx, "capabilities", ["text", "readout"])
    out = compare(pair)
    assert out["identity_admitted"]
    row = next(
        x
        for x in out["components"]
        if x["component"] == pair["after"]["components"][idx]["id"]
    )
    assert check in row["select"] and "capability_binding" in row["select"]
    assert "capabilities" in row["changed"]
    pair["after"]["components"][idx]["config"] = "2" * 64
    assert "undeclared_change" in reasons(pair)


def test_unexpected_role_wrong_pin_and_disabled():
    pair = change(6, "role", "other")
    assert {"missing_role", "unknown_role", "role_changed"} <= reasons(pair)
    assert "manual_review" in compare(pair)["unverified"]
    assert "unproven_path" in reasons(change(1, "path", "unknown"))
    assert "inconsistent_disabled" in reasons(change(6, "path", "disabled"))
    assert "fallback" in compare(change(5, "path", "fallback"))["required_checks"]
    pair = change(6, "path", "disabled")
    pair["after"]["components"][6]["loaded"] = None
    pair["allow"][-1] = pin(pair, 6)
    out = compare(pair)
    assert out["identity_admitted"] and "disabled_isolation" in out["required_checks"]
    pair["after"]["origin"] = "historical"
    assert "mixed_origins" in reasons(pair)
    pair["allow"].append(dict(id="stale", before="0" * 64, after=None))
    assert "unused_allow" in reasons(pair)


@pytest.mark.parametrize("kind", ["allow", "components"])
def test_ambiguous_identities(kind):
    pair = load("pair")
    rows = pair["allow"] if kind == "allow" else pair["before"]["components"]
    rows.append(deepcopy(rows[0]))
    with pytest.raises(Invalid, match="duplicate"):
        compare(pair)


def test_trace_binds_the_exact_snapshot(doc):
    doc["snapshot"] = load("pair")["after"]
    doc["snapshot_sha256"] = digest(doc["snapshot"])
    assert trace(doc)["scope"]["snapshot_consistent"]
    doc["snapshot"]["id"] = "next"
    with pytest.raises(Invalid, match="wrong_snapshot"):
        trace(doc)


def test_one_leaves_others_complete(doc):
    out = trace(doc)
    a, b, c = out["requests"]
    assert [p["call"] for p in a["path"]] == ["c1", "c2"]
    assert b["terminal"] == "cancelled" and b["detached"] == "c3"
    assert c["terminal"] == "complete" and c["path"][0]["call"] == "c3"
    assert out["calls"][-1]["abort"] is False
    assert out["counts"]["physical"] == 3 and out["counts"]["shared"] == 1
    assert out["resources"]["total_device_ns"] == 12
    assert out["gaps"] == [] and not out["scope"]["snapshot_consistent"]
    assert a["client_elapsed_ns"] == 39


def all_leave(doc):
    rows = doc["events"]
    del rows[-3:]
    doc["requests"][-1]["client"] = None
    for kind, kw in [
        ("detach", dict(task="c", remaining=0, call="c3")),
        ("terminal", dict(task="c", state="cancelled")),
        ("abort", dict(call="c3")),
        ("receipt", dict(call="c3", valid=False, elapsed=2)),
    ]:
        rows.append(dict(kind=kind, seq=len(rows), at=12, **kw))


def test_last_leaver_aborts_and_still_pays_cleanup(doc):
    all_leave(doc)
    out = trace(doc)
    assert out["calls"][-1]["abort"] and out["counts"]["terminals"] == {
        "cancelled": 2,
        "complete": 1,
    }
    assert out["resources"]["total_device_ns"] == 12
    assert not out["gaps"] and out["client_gaps"] == ["missing_client"]
    doc["events"].remove(event(doc, "abort"))
    out = trace(doc)
    assert "missing_abort" in out["gaps"] and not out["scope"]["full_cost"]


def test_abort_before_last_detach(doc):
    all_leave(doc)
    a, b = event(doc, "abort"), event(doc, "detach", task="c")
    a["seq"], b["seq"] = b["seq"], a["seq"]
    with pytest.raises(Invalid, match="premature_abort"):
        trace(doc)


def test_abort_with_other_participant(doc):
    del doc["events"][-3:]
    doc["events"].append(dict(kind="abort", call="c3", seq=15, at=11))
    with pytest.raises(Invalid, match="abort_with_participants"):
        trace(doc)


def test_failed_call_must_never_unlock_its_step(doc):
    event(doc, "receipt")["valid"] = False
    event(doc, "terminal")["state"] = "failed"
    event(doc, "receipt", call="c2")["valid"] = False
    with pytest.raises(Invalid, match="step_after_failure"):
        trace(doc)


def test_permuting_capabilities_preserves_whitelist_admission():
    pair = change(4, "capabilities", ["send", "feedback"])
    ref = compare(pair)
    pair["after"]["components"][4]["capabilities"].reverse()
    pair["after"]["components"].reverse()
    actual = compare(pair)
    assert ref.pop("snapshots") != actual.pop("snapshots")
    assert actual == ref and actual["identity_admitted"]


@pytest.mark.parametrize(
    "key,value,reason",
    [
        ("estimate", None, "joint_budget"),
        ("estimate", 11, "joint_budget"),
        ("reason", "not_isolatable", "sharing_forbidden"),
        ("reason", "disabled", "sharing_forbidden"),
        ("reason", "not_authorized", "sharing_forbidden"),
        ("candidates", ["c", "b"], "not_earliest"),
        ("candidates", ["b"], "candidate_mismatch"),
        ("candidates", ["b", "b", "c"], "duplicate_field"),
    ],
)
def test_joint_conditions(doc, key, value, reason):
    event(doc, "dispatch", call="c3")[key] = value
    with pytest.raises(Invalid, match=reason):
        trace(doc)


@pytest.mark.parametrize(
    "key,value,reason",
    [
        ("isolated", False, "unavailable_joint"),
        ("expires", 10, "unavailable_joint"),
        ("fields", ["score"], "capability_mismatch"),
        ("key", "6" * 64, "capability_mismatch"),
    ],
)
def test_loading_and_expiry(doc, key, value, reason):
    event(doc, "dispatch", call="c3")["capability"][key] = value
    with pytest.raises(Invalid, match=reason):
        trace(doc)


def test_cannot_elevate_missing_authority(doc):
    d = event(doc, "dispatch", call="c3")
    d["capability"] = None
    spec = doc["requests"][1]["steps"][0]
    spec["share"] = "unknown"
    r = trace(doc)
    assert r["scope"]["gateway_chain"] and not r["scope"]["decision_evidence"]
    spec["share"] = "denied"
    with pytest.raises(Invalid, match="unauthorized_joint"):
        trace(doc)
    spec.update(share="allowed", key="a" * 64)
    with pytest.raises(Invalid, match="incompatible_members"):
        trace(doc)


@pytest.mark.parametrize(
    "kind,key,value,reason",
    [
        ("receipt", "valid", False, "failed_execution"),
        ("receipt", "valid", 1, "bad_receipt"),
        ("detach", "remaining", 0, "remaining_mismatch"),
        ("step", "field", "extra", "unauthorized_field"),
        ("terminal", "state", "failed", "receipt_terminal_conflict"),
        ("admit", "api", "foreign", "api_mismatch"),
        ("dispatch", "at", -1, "invalid_time"),
        ("terminal", "seq", True, "invalid_time"),
        ("dispatch", "members", [], "empty_dispatch"),
    ],
)
def test_invalid_events(doc, kind, key, value, reason):
    event(doc, kind)[key] = value
    with pytest.raises(Invalid, match=reason):
        trace(doc)


@pytest.mark.parametrize(
    "kind", ["receipt", "dispatch", "step", "admit", "terminal", "detach"]
)
def test_missing_link_loses_precision_not_denominator(doc, kind):
    doc["events"].remove(event(doc, kind))
    r = trace(doc)
    assert not r["scope"]["gateway_chain"] and r["resources"]["total_device_ns"] is None
    assert len(r["requests"]) == r["counts"]["requests"] == 3
    assert r["requests"][0]["client_elapsed_ns"] == 39


def test_reordered_events_and_duplicate_members(doc):
    expected = trace(doc)
    members = event(doc, "dispatch", call="c3")["members"]
    members.extend(deepcopy(members))
    rng = Random(144)
    for key in ("hosts", "events", "intervals"):
        doc[key].extend(deepcopy(doc[key]))
    for _ in range(40):
        for key in ("hosts", "calls", "requests", "events", "intervals"):
            rng.shuffle(doc[key])
        rng.shuffle(members)
        assert trace(doc) == expected


def test_completion_not_twice(doc):
    e = deepcopy(event(doc, "terminal"))
    doc["events"].append(dict(e, seq=200, at=200))
    with pytest.raises(Invalid, match="duplicate_terminal"):
        trace(doc)


def test_conflicts(doc):
    e = deepcopy(event(doc, "detach"))
    doc["events"].append(dict(e, remaining=0))
    with pytest.raises(Invalid, match="sequence_conflict"):
        trace(doc)
    doc["events"].pop()
    members = event(doc, "dispatch", call="c3")["members"]
    members.append(dict(members[0], field="score"))
    with pytest.raises(Invalid, match="conflicting_task"):
        trace(doc)


def test_reject_inverted_causality_at_equal_time(doc):
    e = event(doc, "step", task="a")
    nxt = event(doc, "dispatch", call="c2")
    e["seq"], nxt["seq"] = nxt["seq"], e["seq"]
    e["at"] = nxt["at"]
    with pytest.raises(Invalid, match="dependency_not_ready"):
        trace(doc)


def test_unrelated_clock_not_summed(doc):
    doc["intervals"][1]["clock"] = "node2"
    r = trace(doc)
    assert (
        r["resources"]["total_device_ns"] is None
        and r["resources"]["visible_union_ns"] == 3
    )
    assert r["resources"]["gaps"] == [dict(device="A", reason="unrelated_clocks")]
    assert r["requests"][0]["client_elapsed_ns"] == 39


@pytest.mark.parametrize("remove", ["end", "last", "interval", "host", "batch", "slot"])
def test_resource_gaps(doc, remove):
    if remove in ("end", "last"):
        doc["intervals"][-1][remove] = None
    elif remove == "interval":
        doc["intervals"].pop()
    elif remove == "batch":
        doc["hosts"][-1]["batches"] = []
    elif remove == "host":
        doc["hosts"].pop()
    else:
        doc["coverage"] = "slot"
    r = trace(doc)
    assert r["resources"]["total_device_ns"] is None
    assert r["resources"]["visible_union_ns"] == (
        9 if remove in ("end", "interval", "host") else 12
    )
    assert r["counts"]["terminals"]["complete"] == 2


@pytest.mark.parametrize(
    "key,value", [("begin", 8), ("last", 7), ("end", 1), ("begin", True)]
)
def test_release_cannot_precede_last_access(doc, key, value):
    doc["intervals"][-1][key] = value
    with pytest.raises(Invalid):
        trace(doc)


def interval_samples(doc):
    rng = Random(20261231)
    for _ in range(240):
        spans = set()
        for row in doc["intervals"]:
            start, last, end = sorted(rng.choices(range(16), k=3))
            d = rng.choice("AB")
            row.update(device=d, clock="clock" + d, begin=start, last=last, end=end)
            spans.update((d, t) for t in range(start, end))
        yield len(spans)


def test_seeded_per_device_cost_oracle(doc):
    # Retain the original unrestricted intervals, even for impossible traces.
    calls = index(doc["calls"], "call", validate_call)
    for size in interval_samples(doc):
        ledger, _ = account_hosts(doc, calls)
        assert ledger["visible_union_ns"] == ledger["total_device_ns"] == size


def test_seeded_trace_order(doc):
    # This fixture has three serialized, successful calls with one lease each.
    # Earliest feasible use on each device is the maximum start so far.
    conflicts = 0
    for size in interval_samples(doc):
        used = {}
        for row in doc["intervals"]:
            domain = row["clock"]
            used[domain] = max(used.get(domain, 0), row["begin"])
            if used[domain] > row["last"]:
                conflicts += 1
                with pytest.raises(Invalid, match="lease_|causal_"):
                    trace(doc)
                break
        else:
            assert trace(doc)["resources"]["total_device_ns"] == size
    assert conflicts == 48


def test_seeded_feasible_executions(doc):
    rng = Random(20261231)
    for _ in range(240):
        spans = set()
        for use, row in zip((10, 20, 30), doc["intervals"], strict=True):
            start = rng.randint(0, use)
            last = rng.randint(use, 45)
            end = rng.randint(last, 60)
            d = rng.choice("AB")
            row.update(device=d, clock="clock" + d, begin=start, last=last, end=end)
            spans.update((d, t) for t in range(start, end))
        assert trace(doc)["resources"]["total_device_ns"] == len(spans)


@pytest.mark.parametrize("file,mode", [("trace", "trace"), ("pair", "compare")])
def test_cli_archive_roundtrip(tmp_path, capsys, file, mode):
    out = tmp_path / "evaluation"
    src = DATA / (file + ".json")
    cli.main([mode, str(src), "--output", str(out)])
    key = json.loads(capsys.readouterr().out)["seal_sha256"]
    assert cli.verify(out, key)["replay"] == "identical"
    with pytest.raises(SystemExit) as error:
        cli.main([mode, str(src), "--output", str(out)])
    assert error.value.code == 2 and str(tmp_path) not in capsys.readouterr().err
    with pytest.raises(Invalid, match="seal_digest"):
        cli.verify(out, "0" * 64)
    (out / "summary.md").write_bytes(b"changed")
    with pytest.raises(Invalid, match="replay_mismatch"):
        cli.verify(out, key)


def test_strict_and_redacted(tmp_path, capsys):
    data = tmp_path / "input.json"
    data.write_text('{"secret-example":1,"secret-example":2}')
    with pytest.raises(SystemExit) as exc:
        cli.main(["trace", str(data), "--output", str(tmp_path / "report")])
    assert exc.value.code == 2 and json.loads(capsys.readouterr().err) == {
        "error": "invalid_json"
    }


@pytest.mark.parametrize("case", ["real/on", "idle/off", "protocol/protocol-noisy"])
def test_archived_caller_scope(tmp_path, case):
    folder = ROOT / "reports/biovllm-g01-g10-20261230"
    with ZipFile(folder / "client.zip") as z:
        prefix = case + "/"
        for member in z.namelist():
            if member.startswith(prefix):
                (tmp_path / Path(member).name).write_bytes(z.read(member))
    key = sha256((tmp_path / "seal.json").read_bytes()).hexdigest()
    out = cli.client_view(tmp_path, key)
    assert out["physical_calls"] is None and out["attribution"] is None
    if not case.startswith("idle"):
        report = json.loads((tmp_path / "report.json").read_bytes())
        for k in ("timings", "counts", "groups", "results"):
            assert out[k] == report[k]
        assert out["measurement"] == report["scope"]["measurement"]
    else:
        assert out["measurement"] == "scheduler_only" and "counts" not in out


@pytest.mark.parametrize("which", ["first", "last"])
def test_partial_record_loss_in_all_cancel(doc, which):
    all_leave(doc)
    doc["events"].remove(event(doc, "detach", task="b" if which == "first" else "c"))
    out = trace(doc)
    assert out["counts"]["terminals"]["cancelled"] == 2
    assert "missing_detach" in out["gaps"]
    assert not out["scope"]["full_cost"]


def test_remote_release_timestamp_does_not_numerically_precede_local_begin(doc):
    doc["intervals"][2].update(end=0, end_clock="unrelated")
    report = trace(doc)["resources"]
    assert report["visible_union_ns"] == 9
    assert report["total_device_ns"] is None
    assert report["gaps"] == [dict(lease="lc3", reason="end_clock_mismatch")]


def test_foreign_host_or_wire(doc):
    doc["hosts"][0]["endpoint"] = "other"
    with pytest.raises(Invalid, match="endpoint_mismatch"):
        trace(doc)
    doc["hosts"][0]["wire"] = "unknown"
    with pytest.raises(Invalid, match="unknown_wire"):
        trace(doc)


def test_release_identity_and_batch_deduplication(doc):
    host = doc["hosts"][1]
    host.update(batches=["bc1"], leases=["lc1", "lc2"])
    out = trace(doc)
    assert out["resources"]["batches"] == 2
    assert out["resources"]["total_device_ns"] == 12
    host["physical"] = "pc1"
    with pytest.raises(Invalid, match="reused_physical"):
        trace(doc)


def test_no_timing_inference_from_gateway(doc):
    doc["requests"][0]["client"] = None
    out = trace(doc)
    assert out["requests"][0]["client_elapsed_ns"] is None
    assert out["counts"]["observed_clients"] == 2
    assert out["scope"]["physical_chain"]


def test_no_internals(doc):
    for k in ("calls", "events", "hosts", "intervals"):
        doc[k] = []
    r = trace(doc)
    assert r["counts"]["physical"] is None
    assert r["counts"]["terminals"] == {}
    assert r["counts"]["observed_clients"] == 3
    assert not any(r["scope"].values())
    assert [x["client_elapsed_ns"] for x in r["requests"]] == [39, 39, 39]


def test_component_membership_and_stale_pins():
    pair = load("pair")
    extra = dict(pair["after"]["components"][0], id="plugin")
    pair["after"]["components"].append(extra)
    assert reasons(pair) == {"undeclared_change"}
    pair["allow"].append(dict(id="plugin", before=None, after=digest(extra)))
    assert compare(pair)["identity_admitted"]
    pair["after"]["components"].pop()
    assert reasons(pair) == {"unused_allow"}


@pytest.mark.parametrize(
    "example,path",
    [
        ("pair", "identity_admitted"),
        ("pair", "components.0.config.0"),
        ("pair", "components.1.paths.0"),
        ("pair", "components.0.layers.1.loaded.sha256"),
        ("pair", "components.0.changed"),
        ("pair", "blockers"),
        ("pair", "unverified"),
        ("pair", "snapshots.0"),
        ("trace", "benefit"),
        ("trace", "release_authorized"),
        ("trace", "origin"),
        ("trace", "requests.1.client_gaps"),
        ("trace", "client_gaps"),
        ("trace", "resources.per_device.0.open_intervals"),
        ("trace", "resources.per_device.1.clock"),
        ("trace", "run"),
        ("trace", "requests.0.path.1.call"),
        ("trace", "requests.1.api"),
        ("trace", "requests.1.terminal"),
        ("trace", "requests.0.client_elapsed_ns"),
        ("trace", "calls.2.participants.1.field"),
        ("trace", "calls.2.host.physical"),
        ("trace", "calls.2.host.leases"),
        ("trace", "calls.2.abort"),
        ("trace", "calls.2.estimate_ns"),
        ("trace", "calls.1.valid"),
        ("trace", "counts.requests"),
        ("trace", "counts.physical"),
        ("trace", "counts.terminals.complete"),
        ("trace", "resources.scope"),
        ("trace", "resources.batches"),
        ("trace", "resources.intervals.0.end"),
        ("trace", "resources.per_device.0.visible_union_ns"),
        ("trace", "resources.total_device_ns"),
        ("trace", "scope.gateway_chain"),
        ("trace", "scope.full_cost"),
        ("trace", "scope.decision_evidence"),
        ("trace", "scope.physical_chain"),
        ("trace", "scope.snapshot_consistent"),
    ],
)
def test_semantic_checks_after_resealing(tmp_path, example, path):
    from bio_attribution_review import review

    body, receipt = cli.build(
        "compare" if example == "pair" else "trace",
        (DATA / (example + ".json")).read_bytes(),
    )
    for k, v in body.items():
        (tmp_path / k).write_bytes(v)
    assert review(tmp_path, receipt["seal_sha256"])["differences"] == []
    target = tmp_path / "report.json"
    report = json.loads(target.read_bytes())
    parent = report
    *keys, last = [int(s) if s.isdecimal() else s for s in path.split(".")]
    for k in keys:
        parent = parent[k]
    old = parent[last]
    if type(old) is bool:
        parent[last] = not old
    elif type(old) is int:
        parent[last] = old + 1
    elif isinstance(old, list):
        parent[last] = [*old, "extra"]
    else:
        parent[last] = "replacement"
    raw = json.dumps(report, sort_keys=True, indent=2).encode() + b"\n"
    target.write_bytes(raw)
    seal = json.loads(body["seal.json"])
    seal["files"]["report.json"] = {
        "bytes": len(raw),
        "sha256": sha256(raw).hexdigest(),
    }
    updated = json.dumps(seal, sort_keys=True, indent=2).encode() + b"\n"
    (tmp_path / "seal.json").write_bytes(updated)
    pin = sha256(updated).hexdigest()
    with pytest.raises(Invalid, match="replay_mismatch"):
        cli.verify(tmp_path, pin)
    with pytest.raises(ValueError) as failure:
        review(tmp_path, pin)
    assert str(failure.value) not in {"seal_digest", "member_digest"}


def test_offline_caller_no_install_dependency(tmp_path):
    import subprocess
    import sys

    root = tmp_path / "audit"
    source = DATA / "trace.json"
    cli.main(
        [
            "trace",
            str(source),
            "--output",
            str(root),
            "--sha256",
            sha256(source.read_bytes()).hexdigest(),
        ]
    )
    digest = sha256((root / "seal.json").read_bytes()).hexdigest()
    p = subprocess.run(
        [
            sys.executable,
            "-IBS",
            str(ROOT / "tests/bio_attribution_review.py"),
            root,
            "--sha256",
            digest,
        ],
        check=True,
        capture_output=True,
    )
    assert json.loads(p.stdout)["differences"] == []


@pytest.mark.parametrize(
    "prefix", ["ghp_", "GITHUB_PAT_", "sk-", "Bearer", "authorization"]
)
def test_version_cannot_carry_credentials(prefix):
    pair = load("pair")
    pair["after"]["components"][0]["declared"]["version"] = prefix + "example"
    with pytest.raises(Invalid, match="invalid_version"):
        compare(pair)


def test_review_checks_the_actual_blocking_component():
    from bio_attribution_review import identity

    pair = load("pair")
    pair["allow"] = []
    result = compare(pair)
    identity(pair, result)
    result["blockers"][0]["component"] = "other"
    with pytest.raises(ValueError, match="blockers"):
        identity(pair, result)


def test_failed_dependency_with_no_step_cannot_be_dispatched(doc):
    for call in ("c1", "c2"):
        event(doc, "receipt", call=call)["valid"] = False
    doc["events"] = [
        e for e in doc["events"] if not (e["kind"] == "step" and e["task"] == "a")
    ]
    event(doc, "terminal", task="a")["state"] = "failed"
    doc["requests"][0]["client"] = None
    with pytest.raises(Invalid, match="failed_dependency"):
        trace(doc)
