"""Multi-call chronology, and independently checked deployment identities."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest

import bio_attribution_review as review
from vllm_hust_benchmark.bio_attribution import cli
from vllm_hust_benchmark.bio_attribution.contract import call, index
from vllm_hust_benchmark.bio_attribution.cost import account_hosts
from vllm_hust_benchmark.bio_delivery.cli import encode
from vllm_hust_benchmark.bio_delivery.contract import Invalid


def fixture(name):
    path = Path(__file__).parent / "fixtures" / "bio_attribution" / (name + ".json")
    return json.loads(path.read_bytes())


def pin(doc):
    return sha256(encode(doc)).hexdigest()


def approved(doc):
    report = cli.trace(doc)
    review.execution(doc, report)
    return report


def chronology_conflict(doc, report, target):
    # Update the arithmetic in the old report so a stale number cannot mask
    # the missing semantic check. This deliberately bypasses trace().
    if target == "product":
        with pytest.raises(Invalid, match="lease_|client_|causal_"):
            cli.trace(doc)
    else:
        report["resources"], _ = account_hosts(doc, index(doc["calls"], "call", call))
        if not report["scope"]["gateway_chain"]:
            report["resources"]["total_device_ns"] = None
            report["resources"]["gaps"].append(dict(reason="incomplete_gateway"))
        report["scope"]["full_cost"] = (
            report["resources"]["total_device_ns"] is not None
        )
        with pytest.raises(ValueError, match="chronology"):
            review.execution(doc, report)


@pytest.mark.parametrize("target", ["product", "independent"])
@pytest.mark.parametrize(
    "case", ["last", "end", "both", "other-clock-last", "open", "duplicates"]
)
def test_use_must_follow_earlier_success(case, target):
    d = fixture("trace")
    report = approved(d)
    a, b, _ = d["intervals"]
    a.update(begin=11, last=14, end=15)
    if case == "last":
        b["end"] = 19
    elif case == "end":
        b["last"] = None
    elif case == "open":
        b["end"] = None
    elif case == "other-clock-last":
        b.update(clock="X", device="X", last_clock=a["clock"])
    elif case == "duplicates":
        for k in ("events", "intervals", "hosts"):
            d[k] = list(reversed(d[k])) + deepcopy(d[k])
    chronology_conflict(d, report, target)


@pytest.mark.parametrize("target", ["product", "independent"])
@pytest.mark.parametrize("kind", ["send", "finish", "both", "detached-member"])
def test_clients_separated_by_gateway_events(kind, target):
    d = fixture("trace")
    a, b, c = [x["client"] for x in d["requests"]]
    first, _, last = d["intervals"]
    if kind == "send":
        a.update(clock="isolated", sent=7)
    if kind == "finish":
        c.update(clock="isolated", sent=0, end=0)
    if kind == "both":
        a.update(sent=11)
        c.update(clock="isolated", end=10)
    if kind == "detached-member":
        b.update(clock="isolated", sent=7)
    r = approved(d)
    if kind == "send":
        a.update(clock=last["clock"])
    if kind == "finish":
        c.update(clock=first["clock"])
    if kind == "both":
        c.update(clock=a["clock"])
    if kind == "detached-member":
        b.update(clock=last["clock"])
    chronology_conflict(d, r, target)


def long_chain(n):
    # Reuse the first step template and retain the other two requests.
    d = fixture("trace")
    req = d["requests"][0]
    req["steps"] = [deepcopy(req["steps"][0]) for _ in range(n)]
    template = d["events"][1:4]
    steps = []
    for i in range(n):
        name = "stage-" + str(i)
        d["calls"].append(dict(call=name, wire=name, endpoint="text"))
        d["hosts"].append(
            dict(
                wire=name, endpoint="text", physical=name, batches=[name], leases=[name]
            )
        )
        d["intervals"].append(
            dict(lease=name, device=name, clock=name, begin=10, last=20, end=21)
        )
        send, receipt, project = deepcopy(template)
        send["members"][0]["step"] = project["step"] = i
        for e in (send, receipt, project):
            e["call"] = name
            steps.append(e)
    for k in ("calls", "hosts", "intervals"):
        d[k] = d[k][2:]
    d["events"][1:7] = steps
    for i, e in enumerate(d["events"]):
        e.update(seq=i, at=2)
    return d


@pytest.mark.parametrize("target", ["product", "independent"])
@pytest.mark.parametrize("missing", [(), (2, 3), (2, 3, 7, 10), (3, 5, 6, 10)])
def test_four_steps_across_gaps_and_coincident_ticks(missing, target):
    d = long_chain(4)
    d["events"] = [e for e in d["events"] if e["seq"] not in missing]
    # Known bindings survive intermediate losses. The missing records remain missing.
    r = approved(d)
    assert r["scope"]["full_cost"] == (not missing)
    first, last = d["intervals"][1], d["intervals"][-1]
    first.update(begin=25, last=30, end=35)
    last.update(clock=first["clock"])
    chronology_conflict(d, r, target)


def test_inflight_does_not_order_the_uses():
    d = fixture("trace")
    e = d["events"]
    # c1 is still in flight at the time of c3. Its use can be later.
    d["events"] = e[:2] + e[8:] + e[2:8]
    for i, row in enumerate(d["events"]):
        row.update(seq=i, at=i)
    a, b, c = d["intervals"]
    a.update(begin=11, last=14, end=21)
    b.update(begin=0, last=11, end=16)
    c.update(clock=a["clock"])
    assert approved(d)["scope"]["full_cost"]


@pytest.mark.parametrize(
    "case",
    [
        "cancelled",
        "timeout",
        "different",
        "simultaneous",
        "shared",
        "unbound",
        "distinct-uses",
    ],
)
def test_no_spurious_serialization(case):
    d = fixture("trace")
    a, b, c = d["intervals"]
    if case in {"cancelled", "timeout"}:
        d["requests"][2]["client"].update(state=case, clock=a["clock"], sent=0, end=0)
    elif case == "distinct-uses":
        # One physical execution can use two resources at different times.
        d["hosts"][0]["leases"].append("aux")
        d["intervals"].append(dict(a, lease="aux", begin=0, last=0, end=0))
    else:
        a.update(begin=11, last=12, end=20)
        if case == "different":
            b.update(clock="other", device="other")
        if case == "simultaneous":
            b.update(last=11, end=11)
        if case == "shared":
            d["hosts"][1]["leases"] = [a["lease"]]
            d["intervals"].remove(b)
        if case == "unbound":
            d["hosts"].pop(0)
    r = approved(d)
    assert r["scope"]["full_cost"] == (case != "unbound")


def sealed(tmp_path, doc, report, mode):
    files = {
        "input.json": encode(doc),
        "report.json": encode(report),
        "summary.md": b"test\n",
    }
    seal = dict(schema="bio.attribution-seal.v1", mode=mode, files={})
    for name, payload in files.items():
        (tmp_path / name).write_bytes(payload)
        seal["files"][name] = dict(
            bytes=len(payload), sha256=sha256(payload).hexdigest()
        )
    (tmp_path / "seal.json").write_bytes(encode(seal))
    return pin(seal)


@pytest.mark.parametrize("target", ["allow", "before", "after", "embedded"])
@pytest.mark.parametrize("conflicting", [True, False])
@pytest.mark.parametrize("first", [True, False])
def test_duplicate_id_is_not_a_transport_retry(tmp_path, target, conflicting, first):
    pair = fixture("pair")
    d = pair
    if target == "embedded":
        d = fixture("trace")
        d["snapshot"] = pair["before"]
        d["snapshot_sha256"] = pin(d["snapshot"])
        r = approved(d)
        rows = d["snapshot"]["components"]
    else:
        r = cli.compare(pair)
        review.identity(pair, r)
        rows = pair["allow"] if target == "allow" else pair[target]["components"]
    dup = deepcopy(rows[0])
    if conflicting:
        dup["after" if target == "allow" else "config"] = "1" * 64
    rows.insert(0 if first else len(rows), dup)
    if target == "embedded":
        d["snapshot_sha256"] = r["snapshot_sha256"] = pin(d["snapshot"])
    elif target != "allow":
        r["snapshots"] = [pin(pair[s]) for s in ("before", "after")]
    key = sealed(tmp_path, d, r, "trace" if target == "embedded" else "compare")
    with pytest.raises(Invalid, match="duplicate_"):
        cli.verify(tmp_path, key)
    with pytest.raises(ValueError, match="duplicate_"):
        review.review(tmp_path, key)


@pytest.mark.parametrize(
    "case", ["id", "origin", "unknown", "pin", "missing-id", "empty", "extra"]
)
def test_snapshot_belongs_to_run(tmp_path, case):
    pair = fixture("pair")
    if case == "id":
        r = cli.compare(pair)
        pair["after"]["id"] = pair["before"]["id"]
        r["snapshots"][1] = pin(pair["after"])
        key = sealed(tmp_path, pair, r, "compare")
    else:
        d = fixture("trace")
        snap = d["snapshot"] = pair["before"]
        d["snapshot_sha256"] = pin(snap)
        r = approved(d)
        if case == "origin":
            snap["origin"] = "historical"
        if case == "unknown":
            snap["origin"] = d["origin"] = r["origin"] = "other"
        if case == "missing-id":
            del snap["id"]
        if case == "empty":
            snap.clear()
            r["identity_gaps"] = [dict(reason="missing_snapshot")]
            r["scope"]["snapshot_consistent"] = False
        if case == "extra":
            snap["undeclared"] = True
        d["snapshot_sha256"] = r["snapshot_sha256"] = (
            "0" * 64 if case == "pin" else pin(snap)
        )
        key = sealed(tmp_path, d, r, "trace")
    with pytest.raises(Invalid):
        cli.verify(tmp_path, key)
    with pytest.raises(ValueError, match="snapshot|origin"):
        review.review(tmp_path, key)


@pytest.mark.parametrize("target", ["product", "independent"])
def test_observed_feedback_still_constrains_client_after_loss(target):
    d = fixture("trace")
    d["events"][5]["valid"] = False
    del d["events"][6:8]
    client = d["requests"][0]["client"]
    client.update(clock="remote", sent=0, end=5)
    # There is no terminal or projection. The actual negative feedback at 6
    # still cannot follow a same-clock caller's claimed success at 5.
    r = cli.trace(d)
    client["clock"] = "gateway"
    chronology_conflict(d, r, target)


@pytest.mark.parametrize("target", ["product", "independent"])
def test_detached_member_still_carries_its_prior_dependency(target):
    d = fixture("trace")
    # a leaves its second call before c obtains its result. c's projection
    # survives, but the shared dispatch itself was lost.
    d["requests"].pop(1)
    d["requests"][0]["client"]["state"] = "cancelled"
    for key in ("calls", "hosts", "intervals"):
        d[key].pop(1)
    d["events"] = d["events"][:4] + [d["events"][9]] + d["events"][11:]
    d["events"][5]["task"] = d["events"][6]["task"] = "a"
    del d["events"][4]  # No unrelated admission to order the two uses.
    r = approved(d)
    assert not r["scope"]["gateway_chain"]
    a, c = d["intervals"]
    a.update(begin=10, last=15, end=16)
    c["clock"] = a["clock"]
    chronology_conflict(d, r, target)


@pytest.mark.parametrize("last", [None, 9])
def test_rejection_does_not_claim_an_unobserved_last_access(last):
    d = fixture("trace")
    d["intervals"][2].update(
        begin=0, last=last, last_clock="elsewhere", end=9, clock="gateway"
    )
    with pytest.raises(Invalid, match="^lease_end_before_call$"):
        cli.trace(d)
