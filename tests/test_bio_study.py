"""Small deterministic fixtures test accounting, never supply measured results."""

import math

import pytest
from vllm_hust_benchmark.bio_catalog import ANALYTICS, CORE
from vllm_hust_benchmark.bio_design import launches, scale_suite, schedule
from vllm_hust_benchmark.bio_history import historical_row
from vllm_hust_benchmark.bio_metrics import calibration, min_drop, validate_grid
from vllm_hust_benchmark.bio_special import paired


def test_analytics_does_not_expand_historical_protocol():
    assert len(CORE) == 5
    assert ANALYTICS["sequence_prototypes"] == CORE
    assert sum(map(len, ANALYTICS.values())) == 8


def test_stability_balanced_pairs():
    ss = launches(
        "stability", {"esm": {"suite": {"cases": [dict(id=key) for key in CORE[:3]]}}}
    )
    assert "".join(s["arm"] for s in ss) == "ABBAABBA"
    assert [s["modes"][0] for s in ss[::2]] == ["full", "light", "light", "full"]
    assert all(len(list(schedule("stability", s))) == 69 for s in ss)


@pytest.mark.parametrize("family,limit", [("esm", 1022), ("progen", 1015)])
def test_equal_work(family, limit):
    case = dict(
        profile_id=family,
        task_id="encoder",
        id=CORE[0 if family == "esm" else 3],
        options={"max_new_tokens": 8, "temperature": 0, "ignore_eos": True},
    )
    parent = {
        "id": "old",
        "cases": [case, dict(id="other")],
        "engine_options": {"max_model_len": 1024, "max_num_seqs": 4},
        "protocol": {},
    }
    cases = {c["id"]: c for c in scale_suite(parent, family)["cases"]}
    assert len(cases) == 17
    assert cases[family + "_n" + str(limit)]["samples"][0]["length"] == limit
    for key, size in (("equal2", 2), ("equal4", 4), ("mixed4", 4)):
        batch = family + "_" + key
        assert cases[batch]["samples"] == [
            cases[f"{batch}_item{i}"]["samples"][0] for i in range(size)
        ]
    assert parent["protocol"] == {}


def grid():
    step = dict(index=0, modes=["light", "full"], targets=["a"])
    who = dict(pid=1, pid_start_ticks=10)
    rows = [
        dict(
            request_id=f"p/0/{key}/{phase}/{level}/{r}",
            status="passed",
            case_id=key,
            phase=phase,
            mode=level,
            repetition=r,
            window_ns=i * 4,
            started_ns=i * 4 + 1,
            finished_ns=i * 4 + 2,
            captured_ns=i * 4 + 3,
            memory_before=who if level == "full" or r == 0 else None,
            memory_after=who if level == "full" or r == 9 else None,
        )
        for i, (key, phase, level, r) in enumerate(schedule("stability", step))
    ]
    native = dict(
        profile_id="p",
        launch=step,
        passed=True,
        closed=True,
        requests=len(rows),
        rejections=[],
        worker_initial=who,
    )
    return step, rows, native


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "modified",
        "clock",
        "unexpected_memory",
        "worker",
        "closed",
        "invalid",
    ],
)
def test_bad_launch(fault):
    step, rows, native = grid()
    validate_grid("stability", step, rows, native)
    if fault == "missing":
        rows.pop()
    if fault == "modified":
        rows[3]["request_id"] = rows[1]["request_id"]
    if fault == "clock":
        rows[1]["finished_ns"] = rows[1]["started_ns"]
    if fault == "unexpected_memory":
        rows[5]["memory_before"] = native["worker_initial"]
    if fault == "worker":
        rows[0]["memory_before"] = native["worker_initial"] | {"pid": 2}
    if fault == "closed":
        native["closed"] = False
    if fault == "invalid":
        rows[0]["status"] = "failed"
    with pytest.raises(ValueError):
        validate_grid("stability", step, rows, native)


def test_aa_respects_order_and_variance():
    launches = []
    for i in range(8):
        full = dict(
            p50_ms=8 if i % 2 == 0 else 10,
            first_ms=12,
            warm_ms=[10, 10],
            last_half_ms=9,
            first_half_ms=10,
            observed_s=2,
        )
        launches.append({"full": {"a": full}, "light": {"a": full | {"observed_s": 1}}})
    (row,) = calibration(launches)
    assert row["aa"]["ratio"] == pytest.approx(1)
    assert row["observed_full_over_light"] == 2
    assert row["needs_review"] and row["order_warning"]
    assert row["planned_min_reduction"]["8"] > row["planned_min_reduction"]["16"]
    with pytest.raises(ValueError):
        calibration(launches[:-1])


@pytest.mark.parametrize("sd,n", [(math.nan, 4), (1, -1), (-1, 4)])
def test_planning_guard(sd, n):
    with pytest.raises(ValueError):
        min_drop(sd, n)


def test_invalid_outputs_never_add_to_valid_jobs():
    summary = dict(
        case_id="one",
        profile_id="p",
        task_id="t",
        scale="short",
        work={"jobs": 2},
        sum_steady_windows_seconds=1,
        rates_per_second={"jobs": 2},
        pooled_steady={"quantiles_ms": {"0.5": 1, "0.9": 1}},
    )
    rows = [
        dict(
            request_id=str(i),
            phase="steady",
            started_ns=0,
            finished_ns=1000000,
            work={"jobs": 1},
            timing_scope="clock",
        )
        for i in range(2)
    ]
    output = historical_row(summary, rows, {"1"})
    assert output["valid_jobs_s"] == 1 and output["reported_jobs_s"] == 2
    with pytest.raises(ValueError):
        historical_row(summary, rows, {"3"})


def test_component_pair_preserves_own_direction():
    rec = dict(
        pairs=[dict(B=dict(ms=10), C=dict(ms=11))] * 12,
        median_ms=dict(B=10, C=11),
        paired_median_percent=10,
        serial_requests_per_second=dict(B=100, C=1000 / 11),
    )
    assert paired(rec) == pytest.approx(10)
    with pytest.raises(ValueError):
        paired(rec | {"paired_median_percent": -10})
