"""Portable synthetic CPU checks for the diagnostic gate."""

from copy import deepcopy
import pytest

from vllm_hust_benchmark.bio_diagnose.attribution import explain
from vllm_hust_benchmark.bio_diagnose.cli import main
from vllm_hust_benchmark.bio_diagnose.metrics import (
    capacity,
    exposure,
    quantile,
    stats,
    verdict,
)
from vllm_hust_benchmark.bio_diagnose.plan import matrix, layout
from vllm_hust_benchmark.bio_diagnose.resources import diff
from vllm_hust_benchmark.bio_diagnose.segments import (
    phases,
    limit_origin,
    concurrency,
    reconcile,
)
from vllm_hust_benchmark.bio_service.load import planned


def test_fixed_budget():
    spec = matrix()
    windows = spec["windows"]
    assert len(windows) == 53
    assert sum(map(planned, windows)) == 2960
    assert [v["mode"] for v in windows if v["kind"] == "burst"] == ["http", "limited"]
    assert sum(planned(v) for v in windows if v["mode"] == "calibration") == 240
    assert spec["attempts"] == 1


@pytest.mark.parametrize(
    "service,sensor", [([], 2), ([1, 2], 3), ([2, 2], 3), ([2], 1), ([3], 3), ([-1], 3)]
)
def test_cpu_collisions(service, sensor):
    with pytest.raises(ValueError):
        layout(1, service, sensor)


def raw():
    row = dict(
        id="i",
        case="long",
        due=1,
        dispatched=2,
        started=3,
        sent=6,
        headers=17,
        ended=19,
        state="ok",
        echo="i",
        status=200,
        response_sha256="hash",
    )
    server = dict(
        id="i",
        received=5,
        active_before=0,
        closed=16,
        responding=15,
        origin="service",
        response_sha256="hash",
        status=200,
        events=[
            ["queued", 7, None],
            ["admit", 9, "n"],
            ["added", 10, "n"],
            ["finished", 14, "n"],
        ],
    )
    return row, server


def test_no_overlap_even_if_receipt_precedes_last_client_write():
    c, s = raw()
    segments = phases(c, s, "/generate", dict(mode="http", trace=True), set())
    assert sum(segments.values()) == 18
    assert segments["engine_residence"] == 4 and segments["ingress"] == 2
    assert "queue" in segments


def test_masked_trace_cannot_be_attributed():
    c, s = raw()
    s["events"] = []
    spans = phases(c, s, "/embed", dict(mode="http", trace=False), set())
    assert spans["unresolved"] == 10 and sum(spans.values()) == 18
    result = reconcile(
        c,
        s,
        1,
        "long",
        dict(settings=matrix(), route="/embed", limit=8),
        dict(mode="http", trace=True),
        dict(end=20, drained=21, after=dict(ns=22)),
        set(),
        lambda *args: (True, 1),
    )
    assert result["trace_gap"] and explain(result, 16) == "trace.unavailable"


def test_native_embed():
    c, s = raw()
    s.update(
        events=[["queued", 8, None], ["acquired", 10, None], ["released", 15, None]],
        returned=19,
    )
    spans = phases(c, s, "/embed", dict(mode="native", trace=True), set())
    assert (
        sum(spans.values()) == 18
        and spans["lock_held"] == 5
        and spans["lock_wait"] == 2
    )
    assert "response_read" not in spans


@pytest.mark.parametrize(
    "change",
    ["inverted", "missing", "foreign", "duplicate", "masked", "negative", "future"],
)
def test_trace_corruption(change):
    c, s = raw()
    seen = set()
    if change == "inverted":
        s["events"][1][1] = 11
    if change == "missing":
        s["events"].pop(2)
    if change == "foreign":
        s["events"][3][2] = "other"
    if change == "duplicate":
        seen.add("n")
    if change == "negative":
        c["dispatched"] = 0
    if change == "future":
        s["responding"] = 18
    with pytest.raises(ValueError):
        phases(c, s, "/generate", dict(mode="http", trace=change != "masked"), seen)


def test_limiter_and_runtime_never_merged():
    _, s = raw()
    s.update(status=429, events=[], origin="benchmark", active_before=8)
    assert limit_origin({"mode": "limited"}, s, 8) == "benchmark"
    with pytest.raises(ValueError):
        limit_origin({"mode": "http"}, s, 8)
    with pytest.raises(ValueError):
        limit_origin({"mode": "limited"}, s | {"active_before": 7}, 8)
    assert limit_origin({"mode": "http"}, s | {"origin": "service"}, 8) == "service"
    with pytest.raises(ValueError):
        concurrency([s])
    a = s | dict(active_before=0)
    concurrency([a, a | dict(id="b", received=6, closed=20, active_before=1)])
    with pytest.raises(ValueError):
        diff(dict(x=2), dict(x=1), "x")


def response():
    return dict(
        state="ok",
        valid=True,
        units=1,
        origin="service",
        inside=True,
        late=False,
        total_ns=1500000000,
        lag_ns=1,
        trace_gap=False,
        phases_ns={"lock_held": 1500000000},
    )


def test_deadline_is_inclusive_and_drain_separate():
    r = response()
    z = [
        r,
        r | dict(inside=False),
        r | dict(state="rejected", origin="benchmark", valid=False),
        r | dict(state="missed", lag_ns=None, valid=False),
    ]
    a = stats(z, 2, matrix())
    assert a["inflight"] == 1 and a["good"] == 1 and a["goodput_s"] == 0.5
    assert a["benchmark_rejected"] == 1 and a["service_rejected"] == 0
    assert a["planned"] == 4 and a["sent"] == 3
    assert verdict(a, matrix(), "grid") == "invalid_load"
    assert quantile(list(range(1, 21))) == 19 and quantile([]) is None
    assert explain(r, 1500000000) == "qualified"
    assert explain(r, 1499999999) == "deadline.lock_held"
    assert (
        explain(
            r | dict(phases_ns={"queue": 1000000000, "lock_held": 500000000}),
            1499999999,
        )
        == "deadline.multiple"
    )
    assert explain(r | dict(late=True), 1) == "driver.late"


def test_static_latency_injections():
    c, s = raw()
    times = deepcopy(s)
    for row in times["events"][1:]:
        row[1] += 1000
    times.update(responding=1015, closed=1016)
    x = phases(
        c | dict(headers=1017, ended=1019),
        times,
        "/generate",
        dict(mode="http", trace=True),
        set(),
    )
    assert x["queue"] == 1002 and x["engine_residence"] == 4


def test_crossover_and_uncertainty():
    w = [
        dict(
            spec=v,
            status="passed",
            resources=dict(warnings=[]),
            totals=dict(
                planned=12,
                valid=12,
                p50_ms=dict(A=10.0, B=11.0, C=10.0, D=12.0)[v["cell"]],
            ),
        )
        for v in matrix()["windows"]
        if v["kind"] == "observer"
    ]
    d = exposure(w, matrix())
    assert d["valid"] and d["review"] and not d["causal"]
    assert d["effects"]["combined"]["geomean"] == pytest.approx(1.2)
    w[0]["status"] = "invalid_load"
    assert not exposure(w, matrix())["effects"]
    with pytest.raises(ValueError):
        exposure(w[:-1], matrix())


def test_capacity_monotone_and_calibrated():
    data = [
        dict(spec=v, status="passed")
        for v in matrix()["windows"]
        if v["kind"] == "grid"
    ]
    assert capacity(data, "http", False)["continuous_rps"] is None
    data[3]["status"] = "invalid_load"
    assert capacity(data, "native", True)["continuous_rps"] == 3
    assert capacity(data, "http", True)["continuous_rps"] == 6
    with pytest.raises(ValueError):
        capacity(data[1:], "native", True)


def test_closed_on_unknown_artifacts(tmp_path):
    out = tmp_path / "view"
    assert (
        main(
            [
                "report",
                "--run",
                str(tmp_path / "unknown"),
                "--output",
                str(out),
                "--pin",
                "a" * 64,
                "--sha256",
                "b" * 64,
                "--strict",
            ]
        )
        == 2
    )
    assert not out.exists()


def test_saturated_sender_is_not_an_engine_delay():
    from vllm_hust_benchmark.bio_diagnose.attribution import pressure

    pairs = [
        (dict(started=4, dispatched=3, ended=70000000), dict(late=False)),
        (dict(started=71000000, dispatched=10, ended=80000000), dict(late=True)),
    ]
    assert pressure(pairs, 1, 50)["pool_late"] == 1
    assert explain(response() | pairs[1][1], 1500000000) == "driver.pool_saturated"
    assert pressure(pairs, 2, 50)["pool_late"] == 0
    assert explain(response() | pairs[1][1], 1500000000) == "driver.late"


def test_version_budget():
    from vllm_hust_benchmark.bio_diagnose.plan import schedule

    assert schedule("legacy") == matrix()
    suite = schedule("full")["windows"]
    assert max(x.get("workers", 0) for x in suite) == 128
    assert [x["workers"] for x in suite if x["kind"] == "stress"] == [72, 72]
    extra = schedule("pressure")["windows"]
    assert sum(map(planned, extra)) == 844
    for k, n in [("delayed_echo", 48), ("pressure", 72)]:
        assert [v["workers"] for v in extra if v["kind"] == k] == [24, n, n, 24]
    with pytest.raises(ValueError):
        schedule("other")


def test_resource_unknown():
    from vllm_hust_benchmark.bio_diagnose.resources import resources

    single = dict(
        ns=1,
        tasks={
            k: dict(pid=i, ticks=1, start=1, rss=1024, affinity=[i])
            for k, i in [("client", 1), ("server", 2)]
        },
        hz=100,
        cpu=dict(nr_periods=1, nr_throttled=0, usage_usec=0, throttled_usec=0),
        pressure_us=0,
        memory_bytes=2000,
        quota="shared",
    )
    w = dict(
        first=single,
        last=single | dict(ns=10),
        begin=2,
        end=8,
        drained=9,
        before={},
        after={},
    )
    p = dict(cpus=layout(1, [2], 3), quota="shared")
    assert resources(w, [], dict(sensors=True), p, 1, 2)["warnings"] == [
        "sensors_missing"
    ]
    assert not resources(w, [], dict(sensors=False), p, 1, 2)["warnings"]
    with pytest.raises(ValueError):
        resources(w, [{}], dict(sensors=False), p, 1, 2)


def test_late_attribution_requires_a_bracketing_pair():
    from vllm_hust_benchmark.bio_diagnose.attribution import late_evidence

    c = dict(due=10, dispatched=11, started=62, sent=64)
    r = dict(id="i", late=True, lag_ns=54, in_service_at_dispatch=1, pool_late=False)
    obs = [
        dict(host=dict(ns=t, cpu=dict(nr_periods=i, nr_throttled=i)))
        for i, t in enumerate([8, 40, 66])
    ]
    assert late_evidence([(c, r)], obs[:-1])[0]["cgroup_interval"] is None
    x = late_evidence([(c, r)], obs)[0]
    assert sum(x["stages_ns"].values()) == 54
    assert (
        x["cgroup_interval"]["periods"] == 2 and x["busy"] == 1 and not x["pool_late"]
    )


@pytest.mark.parametrize(
    "defect",
    [
        "none",
        "missing_reply",
        "other_arm",
        "real_load",
        "trace_gap",
        "observed_expiry",
        "new_expiry",
        "unsaturated_expiry",
        "late_old",
        "recovery",
    ],
)
def test_expiry_needs_proof_and_never_qualifies_a_real_window(defect):
    from vllm_hust_benchmark.bio_diagnose.attribution import driver_decision

    windows = []
    for kind in ("delayed_echo", "pressure"):
        for arm in "ABBA":
            negative = kind == "delayed_echo" and arm == "A"
            sent = 45 if negative else 48
            windows.append(
                dict(
                    spec=dict(kind=kind, arm=arm),
                    totals=dict(
                        planned=48,
                        sent=sent,
                        unsent=48 - sent,
                        trace_gaps=0,
                        valid=sent,
                        invalid=0,
                        late=21 if negative else 0,
                    ),
                    pressure=dict(
                        pool_late=21 if negative else 0,
                        missed=[dict(exhausted=True)] * (48 - sent),
                    ),
                    resources=dict(warnings=[]),
                )
            )
    if defect == "missing_reply":
        windows[0]["totals"].update(valid=44)
    elif defect == "other_arm":
        windows[1]["totals"].update(sent=47, valid=47, unsent=1)
    elif defect == "real_load":
        windows[4]["totals"].update(sent=47, valid=47, unsent=1)
    elif defect == "trace_gap":
        windows[0]["totals"].update(trace_gaps=1)
    elif defect in ("observed_expiry", "new_expiry", "unsaturated_expiry"):
        key = 5 if defect == "new_expiry" else 4
        windows[key]["totals"].update(sent=47, valid=47, unsent=1)
        windows[key]["pressure"]["missed"] = [
            dict(exhausted=defect != "unsaturated_expiry")
        ]
    elif defect == "late_old":
        windows[4]["totals"]["late"] = 1
    elif defect == "recovery":
        windows.append(deepcopy(windows[5]))
        windows[-1].update(spec={"kind": "recovery"}, status="target_missed")
    decision = driver_decision(windows, True)
    if defect in ("observed_expiry", "late_old"):
        assert decision["status"] == "review" and decision["review"] == [
            "pressure_A.invalid_load"
        ]
    else:
        assert decision["status"] == ("passed" if defect == "none" else "blocked")
    assert decision["cases"]["delayed_echo_A"]["unsent"] == 6
    assert decision["capacity"] is None


def test_delayed_loopback_rechecks_early_timer(monkeypatch):
    import asyncio
    from vllm_hust_benchmark.bio_diagnose import observer

    now = 10**15
    waits = []

    async def timer(seconds):
        nonlocal now
        waits.append(seconds)
        now += int(seconds * 10**9) - (700_000 if len(waits) == 1 else 0)

    monkeypatch.setattr(observer, "clock", lambda: now)
    monkeypatch.setattr(asyncio, "sleep", timer)
    asyncio.run(observer.hold_echo(4500))
    assert waits == [4.5, 0.001]
    assert now >= 10**15 + 4_500_000_000
