"""G12–G15 cross-layer constraints and independent checks on newly sealed inputs."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest

import bio_attribution_review as review
from vllm_hust_benchmark.bio_attribution import cli
from vllm_hust_benchmark.bio_delivery.contract import Invalid

DATA = Path(__file__).parent / "fixtures" / "bio_attribution"


def load(name):
    return json.loads((DATA / f"{name}.json").read_bytes())


def encode(obj):
    return (
        json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    ).encode()


def pin(obj):
    return sha256(encode(obj)).hexdigest()


def event(doc, kind, **where):
    return next(
        r for r in doc["events"] if r["kind"] == kind and where.items() <= r.items()
    )


@pytest.fixture
def doc():
    return load("trace")


def accepted(data):
    result = cli.trace(data)
    review.execution(data, result)
    return result


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("case", ["spent", "future", "last", "opened", "closed"])
def test_bound_lease_contradictions(doc, index, case):
    lease = doc["intervals"][index]
    call = doc["calls"][index]["call"]
    start = event(doc, "dispatch", call=call)["at"]
    end = event(doc, "receipt", call=call)["at"]
    lease.update(clock=doc["gateway_clock"], begin=0, last=start, end=end)
    if case == "spent":
        lease.update(last=None, end=start - 1)
    if case == "future":
        lease.update(begin=end + 1, last=end + 1, end=end + 2)
    if case == "last":
        lease["last"] = start - 1
    if case == "opened":
        lease.update(
            clock="foreign", last=start - 1, last_clock=doc["gateway_clock"], end=None
        )
    if case == "closed":
        lease.update(
            clock="foreign", last=None, end=start - 1, end_clock=doc["gateway_clock"]
        )
    doc["hosts"].reverse()
    doc["calls"].reverse()
    doc["intervals"].reverse()
    with pytest.raises(Invalid, match="lease_"):
        cli.trace(doc)


@pytest.mark.parametrize(
    "begin,last,end",
    [(0, 10, 99), (10, 10, 10), (12, 12, 12), (10, 14, 15), (1, 11, None)],
)
def test_lease_overlap_boundaries(doc, begin, last, end):
    doc["intervals"][2].update(clock="gateway", begin=begin, last=last, end=end)
    r = accepted(doc)["resources"]
    assert r["total_device_ns"] == (None if end is None else 9 + end - begin)


def test_all_consumers_of_one_lease(doc):
    # Both consumers must fit even when the later one is visited first.
    doc["hosts"][2]["leases"].append("lc1")
    for i in (0, 1):
        doc["intervals"][i].update(clock="gateway", last=10, end=20)
    assert accepted(doc)["resources"]["total_device_ns"] == 22
    doc["intervals"][0]["last"] = 9
    with pytest.raises(Invalid, match="lease_"):
        cli.trace(doc)


def test_invalid_receipt_does_not_bound_post_cancel_cleanup(doc):
    del doc["events"][-3:]
    doc["requests"][-1]["client"] = None
    for kind, values in [
        ("detach", dict(task="c", call="c3", remaining=0)),
        ("terminal", dict(task="c", state="cancelled")),
        ("abort", dict(call="c3")),
        ("receipt", dict(call="c3", valid=False, elapsed=2)),
    ]:
        doc["events"].append(dict(kind=kind, at=12, seq=len(doc["events"]), **values))
    doc["intervals"][2].update(clock="gateway", begin=13, last=25, end=50)
    assert accepted(doc)["resources"]["total_device_ns"] == 46


@pytest.mark.parametrize("sent,end", [(1, 20), (None, 5), (0, 1), (3, None)])
def test_client_partial_and_complete_contradictions(doc, sent, end):
    doc["requests"][0]["client"].update(clock="gateway", sent=sent, end=end)
    with pytest.raises(Invalid, match="client_"):
        cli.trace(doc)


def test_necessary_success_events_survive_partial_loss(doc):
    doc["requests"][0]["client"].update(clock="gateway", sent=0, end=5)
    doc["events"].remove(event(doc, "step", call="c2"))
    with pytest.raises(Invalid, match="client_"):
        cli.trace(doc)
    doc["events"].remove(event(doc, "receipt", call="c2"))
    doc["requests"][0]["client"]["end"] = 3
    with pytest.raises(Invalid, match="client_"):
        cli.trace(doc)


@pytest.mark.parametrize("state", ["cancelled", "timeout"])
def test_early_client_end_is_not_a_success_or_a_release(doc, state):
    doc["requests"][0]["client"].update(clock="gateway", sent=0, end=6)
    doc["requests"][1]["client"].update(clock="gateway", sent=8, end=9, state=state)
    assert [r["client_elapsed_ns"] for r in accepted(doc)["requests"]] == [6, 1, 39]


def test_local_clock_name_is_scoped_to_the_run(doc):
    doc["gateway_clock"] = "new-domain"
    doc["requests"][0]["client"].update(clock="gateway", sent=9, end=10)
    doc["intervals"][2]["clock"] = "other"
    assert accepted(doc)["resources"]["total_device_ns"] == 12
    doc["intervals"][2]["clock"] = "new-domain"
    with pytest.raises(Invalid, match="lease_"):
        cli.trace(doc)


@pytest.mark.parametrize("case", ["before", "after"])
def test_client_and_lease_share_a_domain_without_the_gateway(doc, case):
    lease = doc["intervals"][2]
    lease["clock"] = "caller"
    if case == "before":
        doc["requests"][2]["client"]["sent"] = 6
    else:
        lease.update(begin=41, last=44, end=50)
    with pytest.raises(Invalid, match="lease_"):
        cli.trace(doc)


def test_disabled_is_reported_only(doc):
    event(doc, "dispatch", call="c1")["reason"] = "disabled"
    r = accepted(doc)
    assert "reported_fallback_only" in r["calls"][0]["gaps"]
    assert not r["scope"]["decision_evidence"]
    assert r["resources"]["total_device_ns"] == 12


def component_pin(c):
    return pin(dict(c, capabilities=sorted(c["capabilities"]))) if c else None


def make_pair(index, mode, flags=None):
    pair = load("pair")
    a = pair["before"]["components"]
    b = pair["after"]["components"] = deepcopy(a)
    original = a[index]
    extra = dict(deepcopy(original), id="instance", capabilities=["z", "extra"])
    if flags:
        extra.update(flags)
    old = new = None
    if mode != "add":
        old = deepcopy(extra)
        a.append(old)
    if mode != "remove":
        new = deepcopy(extra)
        if mode == "modify":
            new["capabilities"] = ["other"]
        elif mode == "reorder":
            new["capabilities"].reverse()
        elif mode == "disable":
            new.update(path="disabled", loaded=None)
        b.append(new)
    pair["allow"] = (
        []
        if mode == "reorder"
        else [dict(id="instance", before=component_pin(old), after=component_pin(new))]
    )
    return pair


@pytest.mark.parametrize("index", range(9))
@pytest.mark.parametrize("mode", ["add", "remove", "modify", "reorder"])
def test_capability_per_instance(index, mode):
    pair = make_pair(index, mode)
    r = cli.compare(pair)
    review.identity(pair, r)
    assert r["identity_admitted"]
    row = next(x for x in r["components"] if x["component"] == "instance")
    for selection in [row["select"], r["required_checks"], r["unverified"]]:
        assert ("capability_binding" in selection) == (mode != "reorder")


@pytest.mark.parametrize("index", [5, 6])
@pytest.mark.parametrize("mode", ["add", "remove", "modify", "disable"])
def test_disabled_and_empty_capabilities(index, mode):
    pair = make_pair(
        index, mode, None if mode == "disable" else dict(path="disabled", loaded=None)
    )
    r = cli.compare(pair)
    review.identity(pair, r)
    assert "disabled_isolation" in r["required_checks"]
    assert ("capability_binding" in r["required_checks"]) == (mode == "disable")
    empty = make_pair(index, "add", dict(capabilities=[]))
    result = cli.compare(empty)
    assert {x["reason"] for x in result["blockers"]} == {"missing_capability"}
    assert "capability_binding" not in result["required_checks"]


def publish(folder, data, result):
    # A fresh seal tests semantics past the outer integrity check.
    files = {
        "input.json": encode(data),
        "report.json": encode(result),
        "summary.md": b"test\n",
    }
    for name, body in files.items():
        (folder / name).write_bytes(body)
    seal = dict(
        schema="bio.attribution-seal.v1",
        mode="trace",
        files={
            k: dict(bytes=len(v), sha256=sha256(v).hexdigest())
            for k, v in files.items()
        },
    )
    (folder / "seal.json").write_bytes(encode(seal))
    return pin(seal)


@pytest.mark.parametrize(
    "case",
    [
        "admit",
        "step-call",
        "step-field",
        "step-order",
        "remaining",
        "endpoint",
        "expired",
        "fields",
        "key",
        "isolation",
        "budget",
        "reverse",
        "invalid",
        "permission",
        "estimate",
        "deadline",
        "prior",
        "extra-step",
        "duplicate",
        "early-drop",
        "clock",
        "late-send",
        "early-result",
        "disabled",
        "lease-last",
        "lease-future",
        "lease-end",
        "reused",
        "duplicate-api",
    ],
)
def test_resealed_evidence(tmp_path, doc, case):
    result = cli.trace(doc)
    assert not review.review(tmp_path, publish(tmp_path, doc, result))["differences"]
    dispatch = event(doc, "dispatch", call="c3")
    cap = dispatch["capability"]
    step = event(doc, "step", call="c2")
    receipt = event(doc, "receipt", call="c2")
    drop = event(doc, "detach")
    if case == "admit":
        event(doc, "admit")["api"] = "different"
    elif case == "step-call":
        step["call"] = "c1"
    elif case == "step-field":
        step["field"] = "vector"
    elif case == "step-order":
        step["seq"], receipt["seq"] = receipt["seq"], step["seq"]
    elif case == "remaining":
        drop["remaining"] = 0
    elif case == "endpoint":
        doc["hosts"][2]["endpoint"] = "other"
    elif case == "expired":
        cap["expires"] = dispatch["at"]
    elif case == "fields":
        cap["fields"] = ["vector"]
    elif case == "key":
        cap["key"] = "0" * 64
    elif case == "isolation":
        cap["isolated"] = False
    elif case == "budget":
        dispatch["members"][0]["budget"] = 2
        result["calls"][2]["participants"][0]["budget"] = 2
    elif case == "reverse":
        event(doc, "terminal", task="a")["at"] = 1
    elif case == "invalid":
        receipt["valid"] = result["calls"][1]["valid"] = False
    elif case == "permission":
        doc["requests"][1]["steps"][0]["share"] = "denied"
    elif case == "estimate":
        dispatch["estimate"] = result["calls"][2]["estimate_ns"] = 11
    elif case == "deadline":
        event(doc, "admit", task="c")["due"] = 15
    elif case == "prior":
        prior = event(doc, "step", call="c1")
        following = event(doc, "dispatch", call="c2")
        prior["at"] = following["at"]
        prior["seq"], following["seq"] = following["seq"], prior["seq"]
    elif case == "extra-step":
        doc["events"].append(dict(step, seq=16, at=14, step=2))
    elif case == "duplicate":
        doc["events"].append(dict(step, seq=16, at=14))
    elif case == "early-drop":
        drop["at"] = 10
        drop["seq"], dispatch["seq"] = dispatch["seq"], drop["seq"]
    elif case == "clock":
        doc["gateway_clock"] = "worker-B"
    elif case == "late-send":
        doc["requests"][0]["client"].update(clock="gateway")
    elif case == "early-result":
        doc["requests"][0]["client"].update(clock="gateway", sent=0, end=5)
        result["requests"][0]["client_elapsed_ns"] = 5
    elif case == "disabled":
        event(doc, "dispatch")["reason"] = result["calls"][0]["reason"] = "disabled"
    elif case in {"lease-end", "lease-last", "lease-future"}:
        lease = doc["intervals"][2]
        lease["clock"] = "gateway"
        if case == "lease-future":
            lease.update(begin=13, last=14, end=16)
        if case == "lease-last":
            lease.update(begin=6, last=9, end=13)
            result["resources"].update(visible_union_ns=16, total_device_ns=16)
            result["resources"]["per_device"][1]["visible_union_ns"] = 7
        result["resources"]["intervals"][2] = deepcopy(lease)
        result["resources"]["per_device"][1]["clock"] = "gateway"
    elif case == "reused":
        doc["hosts"][2]["physical"] = result["calls"][2]["host"]["physical"] = "pc1"
    elif case == "duplicate-api":
        identifier = doc["requests"][0]["api"]
        doc["requests"][1]["api"] = event(doc, "admit", task="b")["api"] = result[
            "requests"
        ][1]["api"] = identifier
    else:
        pytest.fail(case)
    if case != "disabled":
        with pytest.raises(Invalid):
            cli.trace(doc)
    seal = publish(tmp_path, doc, result)
    with pytest.raises(ValueError) as caught:
        review.review(tmp_path, seal)
    assert str(caught.value) not in {
        "member_digest",
        "seal_digest",
        "invalid_evidence_structure",
    }


@pytest.mark.parametrize("mode", ["add", "remove", "disable"])
def test_review_must_reconstruct_capability_coverage(mode):
    pair = make_pair(6, mode)
    result = cli.compare(pair)
    for checks in [
        result["unverified"],
        result["required_checks"],
        *(c["select"] for c in result["components"]),
    ]:
        if "capability_binding" in checks:
            checks.remove("capability_binding")
    with pytest.raises(ValueError, match="capability"):
        review.identity(pair, result)


def test_missing_gateway_edges_do_not_erase_success_bound(doc):
    doc["events"] = [
        e for e in doc["events"] if e.get("call") != "c1" or e["kind"] == "receipt"
    ]
    doc["intervals"][0].update(clock="gateway", begin=4, last=5, end=6)
    with pytest.raises(Invalid, match="lease_after_success"):
        cli.trace(doc)


@pytest.mark.parametrize("mode", ["add", "remove"])
def test_capability_binding_is_local_even_if_name_survives(mode):
    pair = make_pair(1, mode, dict(capabilities=["text"]))
    report = cli.compare(pair)
    review.identity(pair, report)
    assert report["identity_admitted"]
    assert "capability_binding" in report["unverified"]


def test_review_cannot_certify_an_incomplete_ready_queue(doc):
    # b becomes ready during a's first call, but c2 still offers a alone.
    report = cli.trace(doc)
    earlier = event(doc, "admit", task="b")
    earlier["at"] = 3
    earlier["due"] = 70
    doc["events"].remove(earlier)
    doc["events"].insert(3, earlier)
    for seq, row in enumerate(doc["events"]):
        row["seq"] = seq
    with pytest.raises(Invalid, match="wrong_ready_set"):
        cli.trace(doc)
    with pytest.raises(ValueError, match="ready_queue"):
        review.execution(doc, report)


def test_integrity_and_semantic_checks_have_separate_failure_modes(doc, tmp_path):
    report = cli.trace(doc)
    event(doc, "detach")["remaining"] = 0
    seal = publish(tmp_path, doc, report)
    mode, raw, view = review.read_archive(tmp_path, seal)
    assert mode == "trace" and raw == doc and view == report
    with pytest.raises(ValueError, match="remaining_members"):
        review.review(tmp_path, seal)
    (tmp_path / "input.json").write_bytes(encode(doc) + b" ")
    with pytest.raises(ValueError, match="member_digest"):
        review.review(tmp_path, seal)


def test_repeated_dispatch_permutations_are_idempotent(doc):
    original = accepted(doc)
    duplicate = deepcopy(event(doc, "dispatch", call="c3"))
    duplicate["members"].reverse()
    doc["events"].insert(0, duplicate)
    assert accepted(doc) == original


def test_roll_forward_with_missing_cancel_and_terminal_fails_closed(doc):
    # A known cancellation cannot be inferred if its two pieces of evidence are both lost.
    del doc["events"][-3:]
    doc["requests"][-1]["client"] = None
    doc["events"] += [
        dict(kind="abort", call="c3", seq=13, at=12),
        dict(kind="receipt", call="c3", seq=14, at=12, valid=False, elapsed=2),
    ]
    with pytest.raises(Invalid, match="abort_with_participants"):
        cli.trace(doc)
