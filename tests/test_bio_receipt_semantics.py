"""Synthetic receipts, including impossible but internally re-sealed histories."""

from copy import deepcopy
import json
from math import nextafter

import pytest

from bio_embeddings_faults import SOURCE
from bio_embeddings_review import review
from vllm_hust_benchmark.bio_delivery.contract import Invalid
from vllm_hust_benchmark.bio_embeddings import cli, replay

MS = 1_000_000


def setup_run(size=1, **cfg):
    spec = json.loads(SOURCE.read_bytes())
    spec["cases"] = [
        dict(input=f"sample {i}", arrival_ms=0, due_ms=420, reference=[1, 0], group=1)
        for i in range(size)
    ]
    spec["limits"].update(
        window_ms=900,
        drain_ms=100,
        timeout_ms=540,
        max_lag_ms=80,
        backoff_ms=200,
        stop_errors=1,
        warmup=0,
    )
    spec["limits"].update(cfg)
    plan, _ = cli.freeze(cli.encode(spec))
    cap = dict(
        schema="bio.embedding-capture.v1",
        utc="2026-01-01T00:00:00+00:00",
        endpoint_sha256="0" * 64,
        warmup_ns=0,
        warmup=[],
        drained_ns=1100 * MS,
        cleanup_end_ns=1100 * MS,
        observe=False,
        samples=[],
        cases=[],
    )
    for c in plan["cases"]:
        cap["cases"].append(
            [
                dict(
                    start=0,
                    sent=MS,
                    first=2 * MS,
                    end=20 * MS,
                    status=200,
                    reason="complete",
                    vector=[1, 0],
                    request_sha256=c["request_sha256"],
                    response_sha256="1" * 64,
                )
            ]
        )
    return plan, cap


def wire(plan, cap):
    frozen = cli.encode(plan)
    return frozen, cli.encode(cap | dict(plan_sha256=cli.digest(frozen)))


def archive(tmp_path, plan, cap, files):
    w, c = wire(plan, cap)
    contents = files | {"workload.json": w, "capture.json": c}
    index = cli.seal(contents)
    for name, raw in (contents | {"seal.json": index}).items():
        (tmp_path / name).write_bytes(raw)
    return cli.digest(index)


def accepted(tmp_path, plan, cap):
    stats, files = replay.rebuild(*wire(plan, cap))
    trusted = archive(tmp_path, plan, cap, files)
    assert cli.verify(tmp_path, trusted)["replay"] == "identical"
    checked = review(tmp_path, trusted)
    assert checked["differences"] == []
    return stats, json.loads(files["report.json"])


def abort(row, reason, end):
    for key in ("vector", "first", "status", "response_sha256"):
        row.pop(key, None)
    row.update(reason=reason, end=end * MS)


def busy(row):
    row.pop("vector")
    row.update(status=429, reason="http")


def shifted(row, t):
    return {
        k: v + t * MS if k in ("sent", "first", "start", "end") else v
        for k, v in row.items()
    }


@pytest.mark.parametrize(
    "case",
    [
        "cancel_absent",
        "early_cancel",
        "premature_timeout",
        "timeout_instead_of_drain",
        "drain_instead_of_cancel",
        "later_cancel",
        "premature_stop",
        "premature_window",
        "transport_after_cutoff",
        "warm_cancel",
        "warm_timeout",
    ],
)
def test_impossible_terminals(case):
    plan, cap = setup_run()
    row = cap["cases"][0][0]
    if case.startswith("warm_"):
        plan["limits"]["warmup"] = 1
        cap["warmup_ns"] = 25 * MS
        cap["warmup"] = [deepcopy(row)]
        abort(
            cap["warmup"][0], "timeout" if case == "warm_timeout" else "cancelled", 20
        )
        cap["cases"][0] = [
            dict(request_sha256=row["request_sha256"], reason="stopped", start=0, end=0)
        ]
    elif case.startswith("premature_") and case != "premature_timeout":
        cap["cases"][0] = [
            dict(
                request_sha256=row["request_sha256"],
                reason="stopped" if case == "premature_stop" else "window",
                start=0,
                end=0,
            )
        ]
    else:
        reason, end, cancel = {
            "cancel_absent": ("cancelled", 50, None),
            "early_cancel": ("cancelled", 50, 100),
            "premature_timeout": ("timeout", 21, None),
            "timeout_instead_of_drain": ("timeout", 1001, None),
            "drain_instead_of_cancel": ("drain", 1001, 300),
            "later_cancel": ("cancelled", 601, 600),
            "transport_after_cutoff": ("transport", 700, None),
        }[case]
        if case == "timeout_instead_of_drain":
            plan["limits"]["timeout_ms"] = 1050
        if cancel:
            plan["cases"][0]["cancel_ms"] = cancel
        abort(row, reason, end)
    with pytest.raises(Invalid):
        replay.rebuild(*wire(plan, cap))


@pytest.mark.parametrize(
    "reason,end,cancel,timeout",
    [
        ("timeout", 541, None, 540),
        ("cancelled", 540, 540, 540),
        ("drain", 1002, None, 1000),
        ("cancelled", 1000, 1000, 1000),
    ],
)
def test_first_expiry_including_ties(tmp_path, reason, end, cancel, timeout):
    plan, cap = setup_run(timeout_ms=timeout)
    if cancel:
        plan["cases"][0]["cancel_ms"] = cancel
    abort(cap["cases"][0][0], reason, end)
    _, r = accepted(tmp_path, plan, cap)
    assert r["results"][0]["state"] == "not_met"


@pytest.mark.parametrize(
    "policy",
    [
        "retry_after_stop",
        "sent_after_stop",
        "false_cancel",
        "false_timeout",
        "wrong_abort_source",
        "early_retry",
    ],
)
def test_independent_audit_checks_policy_on_resealed_history(tmp_path, policy):
    plan, cap = setup_run(2, stop_errors=2)
    first = cap["cases"][0][0]
    if policy == "sent_after_stop":
        plan["limits"]["max_attempts"] = 1
    cap["cases"][1][0] = shifted(cap["cases"][1][0], 40)
    if policy in ("retry_after_stop", "early_retry"):
        cap["cases"][0].append(shifted(first, 230))
    if policy in ("false_cancel", "false_timeout", "wrong_abort_source"):
        plan["cases"][0]["cancel_ms"] = 60
        abort(first, "cancelled", 60)
    else:
        busy(first)
    _, files = replay.rebuild(*wire(plan, cap))
    if policy == "false_cancel":
        del plan["cases"][0]["cancel_ms"]
    elif policy == "false_timeout":
        first["reason"] = "timeout"
    elif policy == "wrong_abort_source":
        plan["limits"]["timeout_ms"] = 50
    elif policy == "early_retry":
        plan["limits"]["backoff_ms"] = 300
    else:
        plan["limits"]["stop_errors"] = 1
    trusted = archive(tmp_path, plan, cap, files)
    assert any(
        d["field"].startswith("policy")
        for d in review(tmp_path, trusted)["differences"]
    )
    with pytest.raises(Invalid):
        replay.rebuild(*wire(plan, cap))


@pytest.mark.parametrize("retry", [False, True])
def test_cannot_send_after_error_budget(retry):
    plan, cap = setup_run(1 if retry else 2)
    first = cap["cases"][0][0]
    second = shifted(cap["cases"][-1][0], 230)
    if retry:
        cap["cases"][0].append(second)
    else:
        cap["cases"][1] = [second]
    busy(first)
    with pytest.raises(Invalid, match="^after_stop$"):
        replay.rebuild(*wire(plan, cap))


@pytest.mark.parametrize("delta,insufficient", [(-1, False), (0, True)])
def test_stop_keeps_inflight_and_downgrades_ambiguous_tie(
    tmp_path, delta, insufficient
):
    plan, cap = setup_run(2)
    busy(cap["cases"][0][0])
    cap["cases"][1][0] = shifted(cap["cases"][1][0], 19 + delta)
    stats, report = accepted(tmp_path, plan, cap)
    assert report["counts"]["on_time_unique"] == 1
    assert stats["policy_evidence"] == (
        "insufficient" if insufficient else "consistent"
    )
    assert stats["scope"] == (
        "diagnostic_only" if insufficient else "caller_observation"
    )


@pytest.mark.parametrize("lag,late", [(0, False), (80, False), (81, True), (390, True)])
def test_retry_budget_uses_backoff_end(tmp_path, lag, late):
    plan, cap = setup_run(stop_errors=2)
    rows = cap["cases"][0]
    rows.append(shifted(rows[0], 219 + lag))
    rows[1]["start"] = 220 * MS
    busy(rows[0])
    stats, report = accepted(tmp_path, plan, cap)
    assert stats["late"] == 0
    assert stats["distorted"] == late
    assert stats["retry_lag"] == dict(observed=1, planned=1, p95=lag * MS, p99=lag * MS)
    assert stats["late_retries"] == int(late)
    assert stats["late_retry_results"] == (["r0001"] if late else [])
    assert report["counts"]["attempt_count"] == 2
    assert report["counts"]["complete_groups"] == int(lag < 390)
    assert report["scope"]["measurement"] == (
        "diagnostic_only" if late else "caller_observation"
    )


V = [99, 198, 14, 1, 1, 1, 28, 2, 2, 2]
REF = [1, 2] + [0] * 8


@pytest.mark.parametrize(
    "v,ref,minimum,passes",
    [
        ([1, 1], [1, 1], 1.0, True),
        ([1, nextafter(1.0, 2.0)], [1, 1], 1.0, False),
        (V, REF, 0.99, True),
        (V, REF, nextafter(0.99, 1.0), False),
        (V, REF, nextafter(0.99, 0.0), True),
        (V[:-1] + [nextafter(2.0, 3.0)], REF, 0.99, False),
        (V[:-1] + [nextafter(2.0, 1.0)], REF, 0.99, True),
        ([-x for x in V], REF, -0.99, True),
        ([-x for x in V], REF, nextafter(-0.99, 0.0), False),
        ([0, 1], [1, 0], 0, True),
        ([1, 0], [0, 1], 0.99, False),
        ([-1, 0], [1, 0], -1, True),
    ],
)
def test_cosine_boundary_without_verdict_tolerance(tmp_path, v, ref, minimum, passes):
    plan, cap = setup_run()
    plan.update(dimensions=len(v), min_cosine=minimum)
    plan["cases"][0]["reference"] = ref
    cap["cases"][0][0]["vector"] = v
    _, r = accepted(tmp_path, plan, cap)
    assert r["results"][0]["attempts"][0]["quality"] == ("pass" if passes else "fail")
    assert r["groups"][0]["state"] == ("on_time" if passes else "not_met")
    assert (
        r["counts"]["complete_groups"] == r["counts"]["qualified_unique"] == int(passes)
    )


@pytest.mark.parametrize("role", ["reference", "vector"])
def test_zero_norm_is_invalid(role):
    plan, cap = setup_run()
    target = plan["cases"][0] if role == "reference" else cap["cases"][0][0]
    target[role] = [0, 0]
    with pytest.raises(Invalid, match="zero_norm"):
        replay.rebuild(*wire(plan, cap))


def test_settlement_accounts_for_an_inflight_request_during_cleanup(tmp_path):
    plan, cap = setup_run(2)
    cap["schema"] = "bio.embedding-capture.v2"
    first = cap["cases"][0][0]
    busy(first)
    first["settled"] = 60 * MS
    second = shifted(cap["cases"][1][0], 30)
    second.update(end=80 * MS, settled=81 * MS)
    cap["cases"][1] = [second]
    assert accepted(tmp_path, plan, cap)[0]["scope"] == "caller_observation"
    for timestamp in [10, 25]:
        first["settled"] = timestamp * MS
        with pytest.raises(Invalid):
            replay.rebuild(*wire(plan, cap))
    del first["settled"]
    with pytest.raises(Invalid):
        replay.rebuild(*wire(plan, cap))


def test_retry_already_scheduled_when_another_error_stops_sends(tmp_path):
    plan, cap = setup_run(2, stop_errors=2)
    first, second = cap["cases"]
    busy(first[0])
    abort(second[0], "transport", 100)
    first.append(
        dict(
            request_sha256=first[0]["request_sha256"],
            reason="stopped",
            start=221 * MS,
            end=221 * MS,
        )
    )
    stats, r = accepted(tmp_path, plan, cap)
    assert stats["skipped_retries"] == 1
    assert stats["retry_lag"] == dict(observed=0, planned=1, p95=None, p99=None)
    assert r["counts"]["attempt_count"] == 2


@pytest.mark.parametrize(
    "mode",
    [
        "unearned_capacity",
        "overlap",
        "missing_retry",
        "not_retryable",
        "late_first",
        "no_cancel_unsent",
    ],
)
def test_additional_contradictions(mode):
    plan, cap = setup_run(2, stop_errors=2)
    a, b = cap["cases"]
    if mode == "unearned_capacity":
        b[0] = dict(
            request_sha256=b[0]["request_sha256"],
            reason="capacity",
            start=5 * MS,
            end=5 * MS,
        )
    elif mode == "overlap":
        plan["limits"]["concurrency"] = 1
    elif mode == "missing_retry":
        busy(a[0])
    elif mode == "not_retryable":
        a.append(shifted(a[0], 230))
        busy(a[0])
        a[0]["status"] = 400
    elif mode == "late_first":
        a[0] = shifted(a[0], 900)
    else:
        abort(a[0], "cancelled", 20)
        del a[0]["sent"]
    with pytest.raises(Invalid):
        replay.rebuild(*wire(plan, cap))


def test_reanalysis_preserves_originals_without_trusting_prior_verdict(tmp_path):
    plan, cap = setup_run()
    old = tmp_path / "original"
    old.mkdir()
    _, files = replay.rebuild(*wire(plan, cap))
    files["report.json"] = b"{}\n"
    trusted = archive(old, plan, cap, files)
    snapshot = {p.name: p.read_bytes() for p in old.iterdir()}
    out = tmp_path / "fresh"
    with pytest.raises(Invalid, match="replay_mismatch"):
        cli.verify(old, trusted)
    checkpoint = cli.reanalyze(old, trusted, out)
    assert checkpoint["source_seal_sha256"] == trusted
    assert cli.verify(out, checkpoint["seal_sha256"])["replay"] == "identical"
    assert (
        json.loads((out / "report.json").read_bytes())["counts"]["complete_groups"] == 1
    )
    for key in ("workload.json", "capture.json"):
        assert (out / key).read_bytes() == snapshot[key]
    assert snapshot == {p.name: p.read_bytes() for p in old.iterdir()}
    (old / "capture.json").write_bytes(b"changed")
    with pytest.raises(Invalid):
        cli.reanalyze(old, trusted, tmp_path / "another")


def test_retry_lag_is_measured_during_loopback(tmp_path, monkeypatch):
    """Delay only the retry wake-up in a real, bounded HTTP exchange."""
    import time
    from bio_embeddings_faults import peer
    from vllm_hust_benchmark.bio_embeddings import collect
    import secrets

    spec = json.loads(SOURCE.read_bytes())
    spec["cases"] = [
        dict(group=1, input="retry", arrival_ms=0, due_ms=400, reference=[1, 0])
    ]
    spec["limits"].update(
        warmup=0, window_ms=1050, max_lag_ms=150, backoff_ms=200, stop_errors=2
    )
    file = tmp_path / "plan.json"
    file.write_bytes(cli.encode(spec))
    pin = cli.digest(cli.encode(cli.freeze(file.read_bytes())[0]))
    original = collect.until

    async def slow_retry(now, target):
        await original(now, target)
        if 0 < target < 1050 * MS:
            time.sleep(0.25)

    monkeypatch.setattr(collect, "until", slow_retry)
    key = secrets.token_hex()
    monkeypatch.setenv("RECEIPT_TEST", key)
    out = tmp_path / "out"
    with peer(key) as (url, hits):
        cli.main(
            [
                "run",
                str(file),
                "--sha256",
                pin,
                "--base-url",
                url,
                "--key-env",
                "RECEIPT_TEST",
                "--output",
                str(out),
            ]
        )
    assert hits == {"retry": 2}
    digest = cli.digest((out / "seal.json").read_bytes())
    audit = review(out, digest, file)
    assert not audit["differences"]
    assert audit["counts"]["complete_groups"] == 0
    assert audit["diagnostics"]["late_retries"] == 1
    assert audit["diagnostics"]["scope"] == "diagnostic_only"


def assert_schedule(plan, cap, possible):
    from bio_embeddings_review import policy_audit

    errors = []
    policy_audit(plan, cap, lambda k, x, y: errors.append(k) if x != y else None)
    assert (not errors) == possible, errors
    if possible:
        replay.validate(plan, json.loads(wire(plan, cap)[1]))
    else:
        with pytest.raises(Invalid):
            replay.validate(plan, json.loads(wire(plan, cap)[1]))


@pytest.mark.parametrize("slots", [1, 2])
@pytest.mark.parametrize("when", [10, 21, 22])
@pytest.mark.parametrize("kind", ["complete", "stopped", "stopping"])
def test_slot_needed_even_at_one_tick(slots, when, kind):
    plan, cap = setup_run(2, concurrency=slots, max_attempts=1)
    cap["schema"] = "bio.embedding-capture.v2"
    first, second = [group[0] for group in cap["cases"]]
    first.update(settled=21 * MS)
    second.update(
        start=when * MS,
        sent=when * MS,
        first=when * MS,
        end=when * MS,
        settled=when * MS,
    )
    if kind != "complete":
        busy(first)
    if kind == "stopped":
        second.clear()
        second.update(
            request_sha256=plan["cases"][1]["request_sha256"],
            start=when * MS,
            end=25 * MS,
            settled=26 * MS,
            reason="stopped",
        )
    assert_schedule(
        plan,
        cap,
        (when >= 21 or slots == 2)
        if kind == "complete"
        else (when <= 21 and slots == 2),
    )


@pytest.mark.parametrize(
    "reason,end,release,valid",
    [
        ("cancelled", 10, False, True),
        ("cancelled", 10, True, False),
        ("cancelled", 12, False, False),
        ("window", 900, False, False),
        ("transport", 10, True, False),
        ("capacity", 10, False, False),
    ],
)
def test_already_cancelled_at_dispatch(reason, end, release, valid):
    plan, cap = setup_run()
    cap["schema"] = "bio.embedding-capture.v2"
    plan["cases"][0]["cancel_ms"] = 10
    r = dict(
        start=10 * MS,
        end=end * MS,
        reason=reason,
        request_sha256=plan["cases"][0]["request_sha256"],
    )
    if release:
        r["settled"] = end * MS
    cap["cases"] = [[r]]
    assert_schedule(plan, cap, valid)


def test_old_window_priority_and_missing_settlement():
    plan, cap = setup_run()
    plan["cases"][0]["cancel_ms"] = 10
    cap["cases"] = [
        [
            dict(
                start=901 * MS,
                end=901 * MS,
                reason="window",
                request_sha256=plan["cases"][0]["request_sha256"],
            )
        ]
    ]
    assert_schedule(plan, cap, True)
    cap["schema"] = "bio.embedding-capture.v2"
    assert_schedule(plan, cap, False)


@pytest.mark.parametrize(
    "reason,end,ok",
    [
        ("transport", 920, True),
        ("transport", 951, False),
        ("timeout", 951, True),
        ("timeout", 950, False),
        ("window", 950, True),
        ("window", 899, False),
    ],
)
def test_unsent_connection_after_window(reason, end, ok):
    plan, cap = setup_run(timeout_ms=150)
    cap["schema"] = "bio.embedding-capture.v2"
    cap["cases"] = [
        [
            dict(
                start=800 * MS,
                end=end * MS,
                settled=(end + 1) * MS,
                reason=reason,
                request_sha256=plan["cases"][0]["request_sha256"],
            )
        ]
    ]
    assert_schedule(plan, cap, ok)


def test_seeded_release_order_matches_exhaustive_permutations():
    """Small simultaneous histories, including mixed retryable failures."""
    import itertools
    import random

    rng = random.Random(20261230)
    for _ in range(240):
        n = rng.randint(2, 5)
        budget = rng.randint(1, n)
        slots = rng.randint(n, n + 1)
        plan, cap = setup_run(
            n + 1, concurrency=slots, stop_errors=budget, max_attempts=2
        )
        cap["schema"] = "bio.embedding-capture.v2"
        retryable = set()
        scheduled = set()
        for i, group in enumerate(cap["cases"][:-1]):
            row = group[0]
            busy(row)
            row.update(settled=25 * MS)
            if rng.randrange(2):
                retryable.add(i)
                if rng.randrange(2):
                    scheduled.add(i)
                    group.append(
                        dict(
                            request_sha256=row["request_sha256"],
                            reason="stopped",
                            start=220 * MS,
                            end=220 * MS,
                        )
                    )
            else:
                row["status"] = 400
        t = rng.choice((24, 25, 26))
        cap["cases"][-1][0].update(
            start=t * MS, sent=t * MS, first=t * MS, end=t * MS, settled=t * MS
        )
        # Insert the point operation after k releases, before the stop.
        possible = any(
            set(order[: budget - 1]) & retryable == scheduled
            and any(
                n - k < slots and (t == 25 or t < 25 and k == 0) for k in range(budget)
            )
            for order in itertools.permutations(range(n))
        )
        assert_schedule(plan, cap, possible)


@pytest.mark.parametrize(
    "delay,end,expected,skipped",
    [
        (5, 41, False, 0),
        (6, 41, True, 0),
        (6, 40, False, 0),
        (39, 90, True, 0),
        (40, 90, True, 1),
        (80, 110, True, 2),
    ],
)
def test_observer_intersects_receive_not_just_p99(
    tmp_path, delay, end, expected, skipped
):
    plan, cap = setup_run(sample_ms=40, max_lag_ms=5)
    cap["observe"] = True
    cap["cases"][0][0]["end"] = end * MS
    cap["samples"] = [[40 * MS, (40 + delay) * MS]] + [
        [t * MS, t * MS] for t in range((2 + skipped) * 40, 900, 40)
    ]
    stats, report = accepted(tmp_path, plan, cap)
    assert stats["distorted"] == expected
    assert stats["monitoring"]["skipped_ticks"] == skipped
    assert stats["monitoring"]["affected_attempts"] == (["r0001.1"] if expected else [])
    assert report["counts"]["complete_groups"] == 1


def test_one_missing_tick_despite_ordinary_p99(tmp_path):
    plan, cap = setup_run(sample_ms=5, max_lag_ms=80)
    cap.update(
        observe=True,
        samples=[[5 * MS, 10 * MS]] + [[t * MS, t * MS] for t in range(15, 900, 5)],
    )
    stats, _ = accepted(tmp_path, plan, cap)
    assert stats["samples"]["p99"] == 0
    assert stats["distorted"] and stats["monitoring"]["over_limit"] == 0
    cap["samples"].pop()
    with pytest.raises(Invalid, match="missing_sample"):
        replay.rebuild(*wire(plan, cap))


@pytest.mark.parametrize(
    "timestamp,ok",
    [
        ("2024-02-29T00:00:00Z", True),
        ("2026-12-30 00:00:00.1+00:00", True),
        ("2026-12-30T20:10:00.00123-03:30", True),
        ("2026-12-30T00:00:00.123456+08:00", True),
        ("2026-12-30T00:00:00.0000000Z", False),
        ("2026-12-30T00:00:00", False),
        ("2026-12-30T24:00:00Z", False),
        ("2026-02-29T00:00:00Z", False),
        ("2026-12-30T00:00:00+01:60", False),
        ("2026-12-30T00:00:00-24:00", False),
        ("2026-12-30X00:00:00Z", False),
        ("20261230T000000Z", False),
    ],
)
def test_archive_timestamp_profile(tmp_path, timestamp, ok):
    plan, cap = setup_run()
    cap["utc"] = timestamp
    if ok:
        accepted(tmp_path, plan, cap)
        assert json.loads((tmp_path / "capture.json").read_bytes())["utc"] == timestamp
    else:
        with pytest.raises(Invalid, match="invalid_clock"):
            replay.rebuild(*wire(plan, cap))


@pytest.mark.parametrize(
    "file,path,value",
    [
        ("capture", "cases.0.0.status", 201),
        ("capture", "cases.0.0.response_sha256", "bad"),
        ("capture", "schema", "unknown"),
        ("capture", "utc", "bad"),
        ("capture", "cleanup_end_ns", 1),
        ("capture", "warmup_ns", 3),
        ("report", "scope.release", "approved"),
        ("report", "scope.benefit", "positive"),
        ("report", "scope.comparison", "comparable"),
        ("report", "scope.source", "service"),
        ("report", "resources.total_device_time", 0),
        ("report", "counts.planned_results", True),
        ("report", "groups.0.completed_at", None),
        ("report", "results.0.group", "g2"),
        ("report", "results.0.selected_attempt", None),
        ("report", "results.0.attempts.0.request", "q5"),
        ("report", "results.0.attempts.0.reasons", ["late"]),
        ("events", "quality.0.verdict", "fail"),
        ("plan", "manifest.0.due", 0),
        ("diagnostics", "samples.planned", 1),
        ("diagnostics", "warmup_ns", 10),
        ("diagnostics", "kind", "service"),
        ("diagnostics", "monitoring.mode", "sampled"),
        ("scores", "0.cosine", False),
    ],
)
def test_resealed_mutation_detected_independently(tmp_path, file, path, value):
    plan, cap = setup_run()
    _, files = replay.rebuild(*wire(plan, cap))
    target = file + ".json"
    doc = cap if file == "capture" else json.loads(files[target])
    tokens = path.split(".")
    parent = doc
    for part in tokens[:-1]:
        parent = parent[int(part) if part.isdigit() else part]
    parent[tokens[-1]] = value
    if file != "capture":
        files[target] = cli.encode(doc)
    seal = archive(tmp_path, plan, cap, files)
    assert review(tmp_path, seal)["differences"]
    with pytest.raises(Invalid):
        cli.verify(tmp_path, seal)


@pytest.mark.parametrize(
    "vector,reason",
    [([True, 0], "component"), ([0, 0], "zero_norm"), ([1, 0, 0], "dimensions")],
)
def test_audit_vector_failure_is_structured(tmp_path, vector, reason):
    plan, cap = setup_run()
    _, files = replay.rebuild(*wire(plan, cap))
    cap["cases"][0][0]["vector"] = vector
    seal = archive(tmp_path, plan, cap, files)
    result = review(tmp_path, seal)
    assert result["differences"] == [
        dict(field="cases.0.0.vector." + reason, reason="invalid_evidence")
    ]
    assert not result["coverage"]["completed"]


def test_audit_labels_unverified_prose_and_input(tmp_path):
    plan, cap = setup_run()
    _, files = replay.rebuild(*wire(plan, cap))
    files["summary.md"] = b"wrong"
    seal = archive(tmp_path, plan, cap, files)
    result = review(tmp_path, seal)
    assert "summary.md text" in result["coverage"]["unchecked"]
    assert not result["coverage"]["input_binding"]
    with pytest.raises(Invalid, match="replay_mismatch"):
        cli.verify(tmp_path, seal)
    assert review(tmp_path, "f" * 64)["differences"][0]["field"] == "seal.digest"


@pytest.mark.parametrize(
    "where",
    ["idle", "samples", "preflight", "status", "bad_tick", "settled", "denominator"],
)
def test_audit_phase_and_request_binding(tmp_path, where):
    idle = where in ("idle", "samples")
    plan, cap = setup_run(warmup=int(not idle))
    cap["schema"] = "bio.embedding-capture.v2"
    row = cap["cases"][0][0]
    if idle:
        cap["endpoint_sha256"] = None
        cap["cases"] = [
            [dict(start=0, end=0, reason="idle", request_sha256=row["request_sha256"])]
        ]
        if where == "samples":
            cap.update(
                observe=True, samples=[[t * MS, t * MS] for t in range(20, 900, 20)]
            )
    else:
        row["settled"] = row["end"]
        cap.update(warmup=[deepcopy(row)], warmup_ns=30 * MS)
    _, files = replay.rebuild(*wire(plan, cap))
    if where == "idle":
        cap["cases"][0][0]["request_sha256"] = "0" * 64
    elif where == "samples":
        cap["samples"][0] = [1, 1]
    elif where == "preflight":
        cap["warmup"][0]["request_sha256"] = "0" * 64
    elif where == "status":
        cap["warmup"][0]["status"] = 500
    elif where == "bad_tick":
        cap["drained_ns"] = 0
    elif where == "settled":
        row["settled"] = 0
    else:
        cap["cases"].clear()
    seal = archive(tmp_path, plan, cap, files)
    assert review(tmp_path, seal)["differences"]
    with pytest.raises(Invalid):
        cli.verify(tmp_path, seal)


@pytest.mark.parametrize("version", [1, 2])
def test_instant_unsent_transport_still_occupies_a_slot(version):
    plan, cap = setup_run(2, concurrency=2)
    cap["schema"] = f"bio.embedding-capture.v{version}"
    a, b = (rows[0] for rows in cap["cases"])
    abort(b, "transport", 10)
    del b["sent"]
    b["start"] = 10 * MS
    if version == 2:
        a["settled"] = a["end"]
        b["settled"] = b["end"]
    assert_schedule(plan, cap, True)
    plan["limits"]["concurrency"] = 1
    assert_schedule(plan, cap, False)
