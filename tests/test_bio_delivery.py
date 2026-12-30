"""Synthetic offline contracts. No network, model, Scientist or accelerator."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random

import pytest

from bio_delivery_review import FIXTURES, facts, inputs, oracle
from vllm_hust_benchmark.bio_delivery.account import account
from vllm_hust_benchmark.bio_delivery import cli
from vllm_hust_benchmark.bio_delivery.contract import Invalid


def data(name):
    return json.loads((FIXTURES / (name + ".json")).read_bytes())


def run(plan, events):
    raw = json.dumps(plan).encode()
    bound = dict(events, plan_sha256=sha256(raw).hexdigest())
    return account(raw, json.dumps(bound).encode())


@pytest.mark.parametrize("case", sorted(data("inputs")))
def test_handoff_and_manual_examples(tmp_path, case):
    source = data("inputs")[case]
    inputs(source, tmp_path / "in")
    actual = account(
        (tmp_path / "in/plan.json").read_bytes(),
        (tmp_path / "in/events.json").read_bytes(),
    )
    observed = facts(actual)
    assert observed == data("expected")[case]
    assert oracle(source).items() <= observed.items()
    assert actual["counts"]["attempt_count"] == sum(
        a["outcome"] != "not_sent" for a in source["attempts"]
    )
    assert actual["counts"]["observation_rows"] == len(source["attempts"])
    if case in ("T03", "T10"):
        attempt = actual["results"][1]["attempts"][0]
        assert attempt["sent"] is attempt["first"] is attempt["end"] is None
        assert attempt["outcome"] == ("not_sent" if case == "T03" else "unfinished")
    if case == "T09":
        assert actual["resources"]["state"] == "partial"
    if case == "T05":
        assert actual["results"][0]["selected_attempt"] == "a1"


def test_remove_required_delivery_and_keep_group():
    events = data("events")
    events["attempts"].pop()
    events["quality"].pop()
    report = run(data("plan"), events)
    assert report["counts"]["planned_results"] == 2
    assert report["counts"]["group_count"] == 1
    assert report["counts"]["complete_groups"] == 0
    assert report["counts"]["unknown_groups"] == 1
    missing = report["results"][1]
    assert missing["attempts"] == [] and missing["reasons"] == ["no_record"]
    assert report["timings"]["without_delivery"] == 1


def test_empty_manifest_and_absent_resources():
    report = run(
        dict(data("plan"), manifest=[]), dict(data("events"), attempts=[], quality=[])
    )
    counts = report["counts"]
    assert counts["group_count"] == counts["planned_results"] == 0
    assert counts["confirmed_group_rate"] is counts["total_device_time"] is None
    assert report["resources"]["visible_device_time"] is None
    assert report["timings"]["arrival_to_delivery"]["p99"] is None
    assert "%" not in cli.summary(report).decode()


@pytest.mark.parametrize(
    "outcome", ["timeout", "cancelled", "rejected", "failed", None]
)
def test_known_failure_vs_missing_terminal(outcome):
    events = data("events")
    row = events["attempts"][0]
    row.update(fields=[])
    events["quality"].pop(0)
    if outcome:
        row["outcome"] = outcome
    else:
        del row["outcome"], row["end"]
    result = run(data("plan"), events)["results"][0]
    assert result["reasons"] == [outcome or "missing_terminal"]
    assert result["state"] == ("not_met" if outcome else "unknown")
    if not outcome:
        assert result["attempts"][0]["end"] is None


def test_no_criterion_or_evidence_does_not_mean_failed_quality():
    plan, events = data("plan"), data("events")
    del events["quality"], plan["manifest"][0]["criterion"]
    a, b = run(plan, events)["results"]
    assert a["state"] == b["state"] == "unknown"
    assert a["reasons"] == ["missing_criterion", "quality_unknown"]
    assert b["reasons"] == ["quality_unknown"]


def test_quality_retry_and_ties():
    events = data("events")
    events["quality"][0]["verdict"] = "fail"
    for key in ["z", "c"]:
        events["attempts"].append(
            dict(events["attempts"][0], attempt=key, request=key, end=10)
        )
        events["quality"].append(
            dict(events["quality"][0], attempt=key, verdict="pass")
        )
    baseline = run(data("plan"), events)
    item = baseline["results"][0]
    assert item["selected_attempt"] == "a3" and item["qualified_at"] == 10
    assert item["reasons"] == ["quality_failed", "repeat_delivery"]
    assert baseline["counts"]["complete_groups"] == 1
    events["attempts"].reverse()
    assert run(data("plan"), events) == baseline


def test_missing_field_retry_and_late_extra_on_failure():
    events = data("events")
    first = events["attempts"][0]
    events["attempts"].append(dict(first, attempt="z", request="q2", end=10))
    events["quality"].append(dict(events["quality"][0], attempt="z"))
    first["fields"] = []
    result = run(data("plan"), events)["results"][0]
    assert result["qualified_at"] == 10 and "missing_fields" in result["reasons"]
    events["attempts"].append(
        dict(
            first, attempt="x", request="q3", outcome="failed", end=20, fields=["other"]
        )
    )
    result = run(data("plan"), events)["results"][0]
    assert result["state"] == "not_met" and "unauthorized_fields" in result["reasons"]
    assert not result["qualified"] and result["selected_attempt"] is None


def test_shared_request_distinct_results_and_no_invented_samples():
    events = data("events")
    del events["attempts"][1]["sent"]
    report = run(data("plan"), events)
    one, two = report["results"]
    assert one["attempts"][0]["request"] == two["attempts"][0]["request"]
    assert report["timings"] == dict(
        arrival_to_send=dict(planned=2, observed=1, p95=1, p99=1),
        send_to_delivery=dict(planned=2, observed=1, p95=6, p99=6),
        arrival_to_delivery=dict(planned=2, observed=2, p95=9, p99=9),
        without_delivery=0,
    )
    assert report["scope"]["comparison"] == "not_comparable"


def test_nearest_rank_includes_late_deliveries():
    plan, events = data("plan"), data("events")
    plan["manifest"] = [dict(plan["manifest"][0], result=str(i)) for i in range(100)]
    events["attempts"] = [
        dict(events["attempts"][0], result=str(i), attempt=str(i), end=4 + i)
        for i in range(100)
    ]
    del events["quality"]
    times = run(plan, events)["timings"]["arrival_to_delivery"]
    assert times == dict(planned=100, observed=100, p95=97, p99=101)


@pytest.mark.parametrize(
    ("where", "change", "reason"),
    [
        ("plan", {"schema": "new"}, "plan_version"),
        ("plan", {"unit": "seconds"}, "invalid_unit"),
        ("events", {"schema": "old"}, "event_version"),
        ("events", {"attempts": {}}, "invalid_array"),
        ("events", {"expected": {}}, "unexpected_key"),
        ("events", {"review": ""}, "unexpected_key"),
        ("events", {"Authorization": "sensitive"}, "unexpected_key"),
        ("target", {"due": 0}, "deadline_before_arrival"),
        ("target", {"due": True}, "invalid_time"),
        ("target", {"arrival": -1}, "invalid_time"),
        ("target", {"fields": []}, "empty_fields"),
        ("target", {"fields": ["f", "f"]}, "duplicate_field"),
        ("target", {"result": "beta"}, "duplicate_result"),
        ("attempt", {"attempt": "b1"}, "duplicate_attempt"),
        ("attempt", {"result": "ghost"}, "unplanned_result"),
        ("attempt", {"first": 1}, "time_order"),
        ("attempt", {"sent": 0}, "time_order"),
        ("attempt", {"end": 3}, "time_order"),
        ("attempt", {"end": 2.0}, "invalid_time"),
        ("attempt", {"end": 2**63}, "invalid_time"),
        ("attempt", {"end": None}, "terminal_without_end"),
        ("attempt", {"request": "/home/private"}, "invalid_identifier"),
        ("attempt", {"outcome": "not_sent"}, "unsent_observation"),
        ("attempt", {"outcome": "unfinished"}, "unfinished_with_end"),
        ("attempt", {"outcome": "success"}, "invalid_outcome"),
        ("attempt", {"quality": "pass"}, "unexpected_key"),
        ("attempt", {"clock": "remote"}, "unexpected_key"),
        ("attempt", {"outcome": "failed"}, "quality_without_delivery"),
        ("quality", {"attempt": "b1"}, "duplicate_quality"),
        ("quality", {"attempt": "ghost"}, "orphan_quality"),
        ("quality", {"criterion": "other"}, "criterion_mismatch"),
        ("quality", {"verdict": True}, "invalid_verdict"),
        ("allocation", {"begin": 9}, "invalid_interval"),
        ("allocation", {"release": 1}, "invalid_interval"),
        ("allocation", {"release": False}, "invalid_time"),
        ("allocation", {"begin": -1}, "invalid_time"),
    ],
)
def test_reject_contradictions(where, change, reason):
    plan, events = data("plan"), data("events")
    allocation = dict(device="d", begin=1, release=8)
    events["allocations"] = [allocation]
    record = dict(
        plan=plan,
        events=events,
        target=plan["manifest"][0],
        attempt=events["attempts"][0],
        quality=events["quality"][0],
        allocation=allocation,
    )[where]
    record.update(change)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        run(plan, events)


@pytest.mark.parametrize("key", ["attempts", "quality", "manifest"])
def test_identical_id_row_is_still_ambiguous(key):
    plan, events = data("plan"), data("events")
    rows = (plan if key == "manifest" else events)[key]
    rows.append(deepcopy(rows[0]))
    with pytest.raises(Invalid, match="duplicate"):
        run(plan, events)


@pytest.mark.parametrize(
    "bad", [b'{"x":0,"x":1}', b'{"x":NaN}', b'{"x":Infinity}', b"\xff", b"["]
)
def test_bad_json(bad):
    with pytest.raises(Invalid, match="invalid_json"):
        account(bad, b"{}")


def test_reject_substituted_denominator():
    with pytest.raises(Invalid, match="plan_digest"):
        account(
            (FIXTURES / "plan.json").read_bytes() + b" ",
            (FIXTURES / "events.json").read_bytes(),
        )


def test_device_union_against_enumeration():
    rng = random.Random(421)
    for _ in range(60):
        spans = []
        ticks = set()
        for _ in range(30):
            a, b = sorted(rng.sample(range(101), 2))
            device = str(rng.randrange(4))
            spans.append(dict(device=device, begin=a, release=b))
            ticks.update((device, i) for i in range(a, b))
        events = dict(data("events"), allocations=spans + spans)
        report = run(data("plan"), events)
        assert report["counts"]["total_device_time"] == len(ticks)
        rng.shuffle(events["allocations"])
        assert run(data("plan"), events) == report


@pytest.fixture
def archive(tmp_path):
    frozen, events = FIXTURES / "plan.json", FIXTURES / "events.json"
    before = [path.read_bytes() for path in (frozen, events)]
    dest = tmp_path / "sealed"
    receipt = cli.evaluate(frozen, events, dest)
    assert before == [path.read_bytes() for path in (frozen, events)]
    return dest, receipt["seal_sha256"]


def test_clean_replay_is_read_only_and_fresh_output_is_identical(archive):
    dest, digest = archive
    before = {p.name: p.read_bytes() for p in dest.iterdir()}
    assert cli.verify(dest, digest)["replay"] == "identical"
    other = dest.parent / "fresh"
    new = cli.evaluate(dest / "plan.json", dest / "events.json", other)
    assert digest == new["seal_sha256"]
    with pytest.raises(Invalid, match="output_conflict"):
        cli.evaluate(dest / "plan.json", dest / "events.json", dest)
    assert before == {p.name: p.read_bytes() for p in dest.iterdir()}
    assert before == {p.name: p.read_bytes() for p in other.iterdir()}


@pytest.mark.parametrize("file", [*cli.FILES, "seal.json"])
def test_byte_damage(archive, file):
    dest, digest = archive
    with (dest / file).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(
        Invalid, match="seal_digest" if file == "seal.json" else "file_digest"
    ):
        cli.verify(dest, digest)


def test_resealed_but_wrong_report(archive):
    dest, digest = archive
    file = dest / "report.json"
    index = dest / "seal.json"
    report = json.loads(file.read_bytes())
    report["counts"]["complete_groups"] = 0
    file.write_bytes(cli.encode(report))
    modified = json.loads(index.read_bytes())
    modified["files"]["report.json"] = dict(
        bytes=file.stat().st_size, sha256=sha256(file.read_bytes()).hexdigest()
    )
    index.write_bytes(cli.encode(modified))
    with pytest.raises(Invalid, match="seal_digest"):
        cli.verify(dest, digest)
    with pytest.raises(Invalid, match="replay_mismatch"):
        cli.verify(dest, sha256(index.read_bytes()).hexdigest())


def test_reject_missing_extra_and_linked_files(archive):
    dest, digest = archive
    copy = dest / "elsewhere"
    copy.write_bytes(b"")
    with pytest.raises(Invalid, match="archive_members"):
        cli.verify(dest, digest)
    copy.unlink()
    (dest / "plan.json").unlink()
    with pytest.raises(Invalid, match="archive_members"):
        cli.verify(dest, digest)
    (dest / "plan.json").symlink_to(FIXTURES / "plan.json")
    with pytest.raises(Invalid, match="invalid_file"):
        cli.verify(dest, digest)


def test_failed_publication_leaves_no_partial_directory(tmp_path, monkeypatch):
    write_bytes = Path.write_bytes

    def fail_report(path, value):
        if path.name == "report.json":
            raise OSError("simulated write failure")
        return write_bytes(path, value)

    monkeypatch.setattr(Path, "write_bytes", fail_report)
    with pytest.raises(OSError):
        cli.evaluate(FIXTURES / "plan.json", FIXTURES / "events.json", tmp_path / "out")
    assert not list(tmp_path.iterdir())


def test_public_receipt_and_errors_do_not_echo_private_values(tmp_path, capsys):
    plan, events = data("plan"), data("events")
    marker = "internal-identifier"
    plan["manifest"][0].update(result=marker, group=marker, fields=[marker])
    events["attempts"][0].update(result=marker, request=marker, fields=[marker])
    events["allocations"] = [dict(device=marker, begin=1)]
    frozen = tmp_path / marker
    file = tmp_path / "events.json"
    output = tmp_path / "new"
    frozen.write_bytes(cli.encode(plan))
    cli.main(["freeze", str(frozen)])
    events["plan_sha256"] = capsys.readouterr().out.strip()
    file.write_bytes(cli.encode(events))
    command = ["evaluate", str(frozen), str(file), "--output", str(output)]
    cli.main(command)
    receipt = capsys.readouterr().out
    cli.main(["verify", str(output), "--sha256", json.loads(receipt)["seal_sha256"]])
    for value in [
        receipt,
        capsys.readouterr().out,
        (output / "report.json").read_text(),
        (output / "summary.md").read_text(),
    ]:
        assert marker not in value and str(tmp_path) not in value
    for raw, code in (
        (b'{"secret":1,"secret":2}', "invalid_json"),
        (cli.encode(dict(events, Authorization="Bearer private")), "unexpected_key"),
    ):
        file.write_bytes(raw)
        with pytest.raises(SystemExit) as error:
            cli.main(command)
        assert error.value.code == 2
        assert json.loads(capsys.readouterr().err) == {"error": code}
    with pytest.raises(SystemExit) as error:
        cli.main(["freeze", str(file / "missing")])
    assert error.value.code == 2
    assert capsys.readouterr().err == '{"error": "invalid_file"}\n'


@pytest.mark.parametrize("update", [dict(sent=3), dict(result="beta")])
def test_conflicting_physical_request(update):
    events = data("events")
    events["attempts"][0].update(update)
    with pytest.raises(Invalid, match="request_conflict"):
        run(data("plan"), events)


def test_existing_source_bundle_contains_review_dependencies():
    from vllm_hust_benchmark.bio_analysis.delivery import sources

    names = dict(sources())
    assert "source/tests/bio_delivery_review.py" in names
    for path in FIXTURES.glob("*.json"):
        assert f"source/tests/fixtures/bio_delivery/{path.name}" in names
    assert "source/src/vllm_hust_benchmark/bio_io.py" in names


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "arrival,first,end,allowed",
    [
        (1, 3, 4, False),
        (1, 5, 8, False),
        (1, None, 4, False),
        (7, 7, 8, False),
        (6, 6, 6, True),
        (1, 7, 8, True),
        (1, None, 8, True),
    ],
)
def test_shared_send_bounds_all_members(reverse, arrival, first, end, allowed):
    plan, events = data("plan"), data("events")
    plan["manifest"][1]["arrival"] = arrival
    a, b = events["attempts"]
    a.update(sent=6, first=7, end=8)
    b.pop("sent")
    b.update(first=first, end=end)
    if reverse:
        events["attempts"].reverse()
    if not allowed:
        with pytest.raises(Invalid, match="request_conflict"):
            run(plan, events)
        return
    observed = run(plan, events)
    assert observed["counts"]["complete_groups"] == 1
    assert observed["timings"]["arrival_to_send"]["observed"] == 1
    assert observed["timings"]["send_to_delivery"]["observed"] == 1
    assert observed["timings"]["arrival_to_delivery"]["observed"] == 2
    assert observed["results"][1]["attempts"][0]["sent"] is None


def test_missing_shared_send_is_not_a_sample():
    plan, events = data("plan"), data("events")
    for row in events["attempts"]:
        del row["sent"]
    report = run(plan, events)
    assert report["timings"]["arrival_to_send"]["observed"] == 0
    assert report["timings"]["send_to_delivery"]["observed"] == 0
    assert report["counts"]["complete_groups"] == 1


def test_inconsistent_interval_without_any_known_send():
    plan, events = data("plan"), data("events")
    plan["manifest"][1]["arrival"] = 6
    for row in events["attempts"]:
        del row["sent"]
    events["attempts"][1]["first"] = 7
    with pytest.raises(Invalid, match="request_conflict"):
        run(plan, events)


@pytest.mark.parametrize("cross_group", [True, False])
def test_shared_possible_delivery_depends_on_bounds_not_row(cross_group):
    rng = random.Random(20261230)
    for _ in range(80):
        plan, events = data("plan"), data("events")
        due = rng.randint(1, 8)
        arrival = rng.randint(1, 8)
        sent = rng.choice([None, rng.randint(arrival, 8)])
        first = rng.choice([None, rng.randint(max(arrival, sent or 0), 9)])
        plan["manifest"][0]["due"] = due
        plan["manifest"][1].update(
            arrival=arrival, group="other" if cross_group else "demo"
        )
        a, b = events["attempts"]
        a.update(outcome="unfinished", fields=[], first=first, end=None)
        b.update(first=None, end=10)
        events["quality"].pop(0)
        possible = any(
            t >= arrival and sent in (None, t) and (first is None or t <= first <= due)
            for t in range(1, due + 1)
        )
        expected = "unknown" if possible else "not_met"
        for a["sent"], b["sent"] in [(sent, None), (None, sent)]:
            report = run(plan, events)
            events["attempts"].reverse()
            assert run(plan, events) == report
            assert report["groups"][0]["state"] == expected
            assert report["counts"]["unknown_groups"] == int(possible)
            assert report["counts"]["planned_results"] == 2
            assert report["counts"]["group_count"] == 1 + cross_group
            assert report["results"][0]["reasons"] == ["missing_terminal"]
            assert report["results"][0]["attempts"][0]["sent"] == a["sent"]
            assert report["timings"]["arrival_to_send"]["observed"] == int(
                sent is not None
            )
            assert report["timings"]["send_to_delivery"]["observed"] == int(
                b["sent"] is not None
            )


@pytest.mark.parametrize("arrival,state", [(3, "unknown"), (4, "not_met")])
def test_no_member_has_any_clock_reading(arrival, state):
    plan, events = data("plan"), data("events")
    plan["manifest"][0]["due"] = 3
    plan["manifest"][1]["arrival"] = arrival
    for row in events["attempts"]:
        row.update(fields=[], outcome="unfinished", first=None, sent=None, end=None)
    events["quality"].clear()
    result = run(plan, events)
    assert result["results"][0]["state"] == state
    assert result["results"][1]["state"] == "unknown"
    assert result["timings"]["without_delivery"] == 2
