"""Regression scheduler tests require no device, private campaign or remote service."""

from copy import deepcopy
import subprocess
import sys
import time
import pytest

from vllm_hust_benchmark.bio_catalog import digest, fingerprint
from vllm_hust_benchmark.bio_continuous import plan, queue, runner, report, baseline
from vllm_hust_benchmark.bio_service.common import save
from vllm_hust_benchmark.bio_service.policy import validate
from vllm_hust_benchmark.bio_registry import read_document as read


def recipe():
    return dict(
        owner="local",
        tier="periodic",
        slots=2,
        interval_s=60,
        grace_s=45,
        start_ns=time.time_ns() - 10**9,
        timeout_s=120,
        rotation=[["full:A", "full:B"], ["history"]],
        fresh_s=100,
        retain_days=10,
        reserve_bytes=1,
    )


def test_registered_only():
    s = recipe()
    assert [x["index"] for x in plan.calendar(s)] == [0, 1]
    for row in (
        ["full:A", "full:A"],
        ["other"],
        ["matrix:B:../path"],
        ["history;exit"],
        ["full:C"],
        [],
    ):
        with pytest.raises(ValueError):
            plan.calendar(s | dict(rotation=[row]))
    for changes in [
        dict(grace_s=61),
        dict(slots=True),
        dict(owner=" "),
        dict(unknown=1),
        dict(tier="candidate"),
    ]:
        with pytest.raises(ValueError):
            plan.calendar(s | changes)


def test_core_scope_in_service():
    s = dict(
        schema="bio.regression.v1",
        tier="device",
        jobs=[
            dict(
                name="core",
                reason="registered",
                kind="core",
                groups=["sequence_prototypes"],
                suite="smoke",
            )
        ],
    )
    validate(s)
    for key, value in (("suite", "untrusted"), ("groups", ["scgpt_tasks"])):
        bad = deepcopy(s)
        bad["jobs"][0][key] = value
        with pytest.raises(ValueError):
            validate(bad)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    q = tmp_path / "queue"
    fixed = dict(
        benchmark="f" * 40,
        environment=dict(v=1),
        deployment="model",
        launcher="kit",
        host={"product_uuid": "1"},
        device=["0", "test"],
        implementation="runner",
    )
    monkeypatch.setattr(plan, "snapshot", lambda *a: deepcopy(fixed))
    monkeypatch.setattr(queue, "guard", lambda b: tmp_path / "locks")
    monkeypatch.setattr(queue, "capacity", lambda *a: None)
    state = dict(fail=set(), attempts=[])

    def execute(p, j, path, token, r, d):
        state["attempts"].append(j["name"])
        save(path / "process.json", dict(pid=1))
        if j["device"]:
            r.update(cleanup="confirmed", lease_ns=111, release_ns=121)
        if j["name"] in state["fail"]:
            raise ValueError("isolated failure")
        return dict(
            items=[dict(key="item", identity="1", p50_ms=10 if j["arm"] == "A" else 13)]
        )

    monkeypatch.setattr(queue, "launch", execute)

    def new(s, allow=True):
        pin = plan.register(q, s, tmp_path)
        if allow:
            plan.approve(q, pin, "test", "local", fixed["benchmark"])
        return pin

    return q, new, state, fixed


def test_claim_once_and_resume(fake):
    q, new, state, fixed = fake
    s = recipe()
    pin = new(s)
    assert plan.register(q, s, q.parent) == pin
    state["fail"].add("full:A")
    first = queue.tick(q, pin, 0, origin="scheduler")
    assert not first["passed"] and first["jobs"][1]["status"] == "passed"
    assert queue.tick(q, pin, 0)["event"] == "duplicate"
    fixed["environment"]["v"] = 2
    with pytest.raises(ValueError):
        queue.tick(q, pin, 0, resume=True)
    fixed["environment"]["v"] = 1
    state["fail"].clear()
    last = queue.tick(q, pin, 0, resume=True)
    assert last["passed"] and first["jobs"][1] == last["jobs"][1]
    assert state["attempts"] == ["full:A", "full:B", "full:A"]
    assert queue.tick(q, pin, 0, resume=True)["event"] == "duplicate"
    data = report.ledger(q, time.time_ns())
    assert data["totals"]["scheduled"] == 1 and data["totals"]["first_rate"] == 0
    assert data["totals"]["final_rate"] == 1 and data["totals"]["card_ns"] == 30
    assert data["totals"]["automatic_device_slots"] == 1
    future = report.ledger(q, time.time_ns() + 200 * 10**9)["totals"]
    assert (
        future["expired"] == 1 and future["missed"] == 1 and future["comparable"] == 0
    )
    assert future["final_rate"] == 0.5
    assert report.totals([])["first_rate"] is None
    assert report.totals([])["comparable_rate"] is None


def test_authority_before_launch(fake):
    q, new, state, fixed = fake
    pin = new(recipe(), False)
    with pytest.raises(ValueError):
        queue.tick(q, pin, 0)
    with pytest.raises(ValueError):
        plan.approve(q, pin, "x", "y", "0" * 40)
    assert not state["attempts"]
    plan.approve(q, pin, "x", "y", fixed["benchmark"])
    with pytest.raises(ValueError):
        queue.tick(q, pin, 1)
    with plan.mutex(plan.checked_path(q, pin) / "slot-00000/slot.lock"):
        assert queue.tick(q, pin, 0)["event"] == "duplicate"
    assert not state["attempts"]


def test_refuse_corruption(fake):
    q, new, state, _ = fake
    pin = new(recipe())
    state["fail"].add("full:B")
    queue.tick(q, pin, 0)
    for p in q.rglob("process.json"):
        p.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        queue.tick(q, pin, 0, True)
    with pytest.raises(ValueError, match="digest"):
        report.ledger(q, time.time_ns())
    assert len(state["attempts"]) == 2


def test_unconfirmed_cleanup_blocks_device_only(fake, monkeypatch):
    q, new, state, _ = fake
    s = recipe()
    s["rotation"] = [["full:A", "history", "full:B"]]

    def run(p, j, path, token, r, d):
        state["attempts"].append(j["name"])
        if j["device"]:
            r.update(cleanup="unknown", lease_ns=5)
            save(d / "pending.json", {"token": token})
            raise ValueError("lost")
        return {"ok": True}

    monkeypatch.setattr(queue, "launch", run)
    receipt = queue.tick(q, new(s), 0)
    assert [r["status"] for r in receipt["jobs"]] == ["failed", "passed", "blocked"]
    assert state["attempts"] == ["full:A", "history"]
    assert report.ledger(q, time.time_ns())["totals"]["card_ns"] is None


def test_real_child_timeout(tmp_path):
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    try:
        with pytest.raises(ValueError, match="timeout"):
            runner.supervise(process, tmp_path, None, None, 1)
    finally:
        runner.stop(process)
    assert process.poll() is not None and not runner.alive(process.pid)


def test_no_space(tmp_path, monkeypatch):
    import shutil

    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage._replace(free=1))
    with pytest.raises(ValueError, match="disk"):
        runner.capacity(tmp_path, plan.action("history"), 1)
    assert read(tmp_path / "space.json")["available"] == 1


def test_lost_lease(tmp_path):
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    try:
        with pytest.raises(ValueError, match="lease"):
            runner.supervise(
                child,
                tmp_path,
                tmp_path,
                {"token": "gone"},
                time.monotonic_ns() + 10**9,
            )
    finally:
        runner.stop(child)


def test_missed_and_manual_repair(fake):
    q, new, state, _ = fake
    pin = new(recipe() | dict(start_ns=time.time_ns() - 50 * 10**9))
    assert queue.tick(q, pin, 0)["event"] == "missed"
    assert not state["attempts"]
    assert queue.tick(q, pin, 0, True)["passed"]
    t = report.ledger(q, time.time_ns())["totals"]
    assert (t["missed"], t["scheduled"], t["first_passed"], t["passed"]) == (1, 1, 0, 1)


def test_cancel_marker(fake, monkeypatch):
    from vllm_hust_benchmark.bio_continuous.cli import main

    q, new, _, _ = fake
    pin = new(recipe())
    token = "1" * 32
    group = plan.checked_path(q, pin) / "slot-00000/run-0000" / ("group-" + token)
    work = group / "evidence"
    work.mkdir(parents=True)
    assert (
        main(
            [
                "cancel",
                "--queue",
                str(q),
                "--pin",
                pin,
                "--slot",
                "0",
                "--token",
                token,
                "--operator",
                "self",
                "--reason",
                "local",
            ]
        )
        == 0
    )
    with pytest.raises(ValueError, match="interruption"):
        runner.supervise(None, work, None, None, time.monotonic_ns() + 10**9)


def test_baseline_change_and_rollback(fake, tmp_path):
    q, new, _, _ = fake
    p = new(recipe() | dict(rotation=[["full:A"]]))
    queue.tick(q, p, 0)

    def propose(spec, i):
        path = tmp_path / f"{i}.json"
        save(path, spec)
        return baseline.change(q, path, digest(path), "reviewer", "test")

    spec = dict(
        action="initialize",
        previous=None,
        plan=p,
        index=0,
        new="full:A",
        old=None,
        threshold=0.10,
    )
    initial = propose(spec, 1)
    with pytest.raises(ValueError, match="Stale"):
        propose(spec, 2)
    other = new(recipe())
    queue.tick(q, other, 0)
    change = spec | dict(
        action="replace",
        plan=other,
        previous=initial["head"],
        new="full:B",
        old="full:A",
    )
    b = propose(change, 3)
    restored = propose(
        spec
        | dict(action="rollback", plan=None, index=None, new=None, previous=b["head"]),
        4,
    )
    assert restored["baseline"] == "full:A" and len(baseline.generations(q)) == 3
    trend = report.ledger(q, time.time_ns())["trend"]
    assert len(trend) == 3 and trend[0]["first_slowdown_ns"]
    assert not trend[2]["points"]


def test_baseline_refuses_missing_overlap(fake, tmp_path):
    q, new, _, _ = fake
    p = new(recipe() | dict(rotation=[["full:A"]]))
    queue.tick(q, p, 0)
    spec = dict(
        action="initialize",
        previous=None,
        plan=p,
        index=0,
        new="full:A",
        old=None,
        threshold=0.10,
    )
    path = tmp_path / "proposal.json"
    save(path, spec)
    with pytest.raises(ValueError):
        baseline.change(q, path, "0" * 64, "r", "x")
    baseline.change(q, path, digest(path), "r", "x")
    previous = baseline.generations(q)
    with pytest.raises(ValueError, match="Overlap"):
        baseline.proposal(
            q,
            spec
            | dict(
                previous=fingerprint(previous[-1]),
                old="full:A",
                new="full:B",
                action="replace",
            ),
            previous,
            time.time_ns(),
        )


def test_old_matrix_is_registered():
    assert plan.action("matrix:A:scgpt_tasks")["items"] == ["scgpt_tasks"]
    with pytest.raises(ValueError):
        plan.action("matrix:B:../arbitrary")


def test_export_outside_raw(fake):
    q, new, _, _ = fake
    pin = new(recipe())
    queue.tick(q, pin, 0)
    with pytest.raises(ValueError):
        report.publish(q, q / "raw" / "redraw")
    result = report.publish(q, q / "derived" / "view1")
    assert result["passed"] == 1
    assert (q / "derived/view1/index.html").is_file()


def test_independent_reconciliation(fake, tmp_path):
    from pathlib import Path
    import json

    q, new, _, _ = fake
    new(recipe() | dict(owner="<script>"), allow=False)
    report.publish(q, tmp_path / "view")
    ledger = tmp_path / "view/ledger.json"
    runner_path = (
        Path(__file__).resolve().parent.parent / "scripts/audit_bio_continuous.py"
    )
    command = [
        sys.executable,
        "-I",
        "-S",
        str(runner_path),
        str(q),
        str(ledger),
        "--sha256",
    ]
    checked = json.loads(subprocess.check_output(command + [digest(ledger)]))
    assert checked["passed"] and checked["totals"]["scheduled"] == 1
    assert checked["totals"]["missing"] == 2 and checked["totals"]["passed"] == 0
    assert "<script>" not in (ledger.parent / "index.html").read_text()
    data = read(ledger)
    data["totals"]["final_rate"] = 1
    ledger.write_text(json.dumps(data))
    result = subprocess.run(command + [digest(ledger)], capture_output=True)
    assert result.returncode != 0 and b"total mismatch" in result.stderr


def test_read_only_legacy_intent(fake):
    q, new, _, _ = fake
    pin = new(recipe())
    queue.tick(q, pin, 0)
    file = next(q.rglob("intent.json"))
    file.write_text("{}")
    with pytest.raises(ValueError, match="Intent"):
        report.ledger(q, time.time_ns())


def test_duplicate_terminal_fails_closed(fake):
    q, new, _, _ = fake
    pin = new(recipe())
    queue.tick(q, pin, 0)
    events = plan.checked_path(q, pin) / "events"
    e = next(read(p) for p in events.iterdir() if read(p)["event"] == "finished")
    save(events / "duplicate.json", e)
    with pytest.raises(ValueError, match="Duplicate journal"):
        queue.tick(q, pin, 0, resume=True)


def test_preflight_cancellation(fake, monkeypatch):
    q, new, state, _ = fake
    pin = new(recipe() | dict(rotation=[["full:A"]]))

    def stop(work, *unused):
        save(
            work.parent / "evidence.cancel",
            dict(operator="test", reason="before claim"),
        )

    monkeypatch.setattr(queue, "capacity", stop)
    assert not queue.tick(q, pin, 0)["passed"] and not state["attempts"]
    assert "before launch" in report.ledger(q, time.time_ns())["slots"][0]["alerts"][0]
