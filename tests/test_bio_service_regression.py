"""Failure drills for the regression controller, without a model or NPU."""

import copy
import subprocess

import pytest
from vllm_hust_benchmark.bio_service import regression as reg
from vllm_hust_benchmark.bio_service import policy
from vllm_hust_benchmark.bio_service.common import load, save, seal
from vllm_hust_benchmark.bio_catalog import digest


def job(name="control", **overrides):
    base = dict(
        kind="service",
        mode="probe",
        input="service",
        name=name,
        reason="test",
        sha256="a" * 64,
    )
    if overrides.get("kind") == "core":
        base = dict(name=name, reason="test")
    return base | overrides


def plan(*jobs, tier="candidate"):
    return dict(schema="bio.regression.v1", jobs=list(jobs), tier=tier)


@pytest.mark.parametrize(
    "bad",
    [
        plan(job(), job()),
        plan(job("../bad")),
        plan(job(kind="shell")),
        plan(job(required=False)),
        plan(job(), tier="pr"),
        plan(job(), tier="device"),
        plan(job(mode="capacity", min_rate=1)),
        plan(job(mode="stability", min_rate=1, slo_ms=20)),
        plan(job(max_age_h=0)),
        plan(job(kind="core", groups=["not-in-core"])),
        plan(job(sha256="x")),
    ],
)
def test_invalid_plan(bad):
    with pytest.raises(ValueError):
        policy.validate(bad)


def test_verdict():
    case = job(mode="capacity", min_rate=3, slo_ms=1500)
    obs = dict(
        mode="capacity",
        passed=True,
        source={},
        oracle="hash",
        device=["1", "type"],
        totals=dict(failed=0),
        curve=[
            dict(
                rate=3,
                seconds=40,
                latency_ms={"95": 1480},
                goodput_s=2.9,
                qualifies=True,
            )
        ],
        slo_ms=1500,
        highest_contiguous_rps=3,
        qualified_grid_rps=[3],
    )
    assert policy.assess(case, obs)[0] == "passed"
    assert policy.assess(case | dict(min_rate=4), obs)[0] == "insufficient"
    assert policy.assess(case, obs | dict(slo_ms=2000))[0] == "insufficient"
    assert policy.assess(case | dict(oracle="other"), obs)[0] == "insufficient"
    assert policy.assess(case, obs | dict(qualified_grid_rps=[]))[0] == "regression"
    assert policy.assess(case, obs | dict(totals=dict(failed=1)))[0] == "failed"
    soak = obs | dict(mode="stability", soak=obs["curve"][0], late_over_early=1.0)
    check = case | dict(mode="stability", seconds=40)
    assert policy.assess(check, soak)[0] == "passed"
    assert policy.assess(check | dict(seconds=80), soak)[0] == "insufficient"
    assert policy.assess(check | dict(slo_ms=1000), soak)[0] == "regression"


def test_expired_even_on_resume(tmp_path, monkeypatch):
    folder = tmp_path / "service"
    folder.mkdir()
    save(folder / "plan.json", dict(wall_ns=500))
    save(folder / "seal.json", seal(folder))
    spec = plan(job(sha256=digest(folder / "seal.json"), max_age_h=1))
    monkeypatch.setattr(
        reg, "environment", lambda tier: dict(source={"scientist": "test"})
    )
    monkeypatch.setattr(
        reg, "run_job", lambda *args: ("passed", dict(source={"scientist": "test"}))
    )
    monkeypatch.setattr(policy.time, "time_ns", lambda: 800)
    assert reg.run(spec, tmp_path / "run", tmp_path, 0, False)["passed"]
    monkeypatch.setattr(policy.time, "time_ns", lambda: 10**13)
    again = reg.run(spec, tmp_path / "run", tmp_path, 0, True)
    assert not again["passed"] and again["jobs"][0]["status"] == "insufficient"


def test_selective_retry_and_integrity(tmp_path, monkeypatch):
    executed = []
    deps = {"digest": "old"}

    def execute(folder, spec, base, rotation):
        executed.append(spec["name"])
        save(folder / "log.json", dict(attempt=len(executed)))
        if len(executed) == 2:
            raise FileNotFoundError("raw")
        return "passed", dict(source={"scientist": "test"})

    monkeypatch.setattr(
        reg, "environment", lambda tier: dict(source={"scientist": "test"})
    )
    monkeypatch.setattr(reg, "run_job", execute)
    monkeypatch.setattr(reg, "inputs", lambda j, b: dict(deps))
    spec = plan(job("first"), job("second"))
    root = tmp_path / "run"
    assert not reg.run(spec, root, tmp_path, 0, False)["passed"]
    accepted = reg.run(spec, root, tmp_path, 0, True)
    assert accepted["passed"] and executed == ["first", "second", "second"]
    assert not load(root / "receipt-0001.json")["passed"]
    (root / "first/attempt-0001/artifacts/log.json").write_bytes(b"{}")
    res = reg.run(spec, root, tmp_path, 0, True)
    assert res["passed"] and executed[-1] == "first"
    assert [j["reused"] for j in res["jobs"]] == [False, True]
    deps["digest"] = "new"
    res = reg.run(spec, root, tmp_path, 0, True)
    assert not any(j["reused"] for j in res["jobs"])
    changed = copy.deepcopy(spec)
    changed["jobs"][0]["reason"] = "new jobs"
    with pytest.raises(ValueError, match="changed"):
        reg.run(changed, root, tmp_path, 0, True)
    with pytest.raises(ValueError, match="changed"):
        reg.run(spec, root, tmp_path, 1, True)


def test_resource_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(
        reg, "environment", lambda tier: dict(source={"scientist": "test"})
    )
    monkeypatch.setattr(reg, "inputs", lambda *args: {})
    states = iter(["idle", "busy", "busy"])
    monkeypatch.setattr(reg, "sample", lambda: {"state": next(states)})

    def execute(*args):
        raise subprocess.TimeoutExpired("test", 1)

    monkeypatch.setattr(reg, "run_job", execute)
    spec = plan(
        job("a", kind="core", groups=["cells"]),
        job("b", kind="core", groups=["cells"]),
        tier="device",
    )
    record = reg.run(spec, tmp_path / "run", tmp_path, 0, False)
    assert not record["passed"] and record["blocked"]
    assert [j["status"] for j in record["jobs"]] == ["timeout", "blocked"]


def test_failed_optional_retained(tmp_path, monkeypatch):
    monkeypatch.setattr(
        reg, "environment", lambda tier: dict(source={"scientist": "test"})
    )
    monkeypatch.setattr(reg, "inputs", lambda *args: {})
    monkeypatch.setattr(
        reg,
        "run_job",
        lambda d, j, *args: (
            "passed" if j.get("required", True) else "regression",
            dict(source={"scientist": "test"}),
        ),
    )
    record = reg.run(
        plan(job(), job("extra", required=False)), tmp_path / "run", tmp_path, 0, False
    )
    assert record["passed"] and record["jobs"][-1]["status"] == "regression"


def test_capacity_trend(tmp_path):
    left, right = tmp_path / "l", tmp_path / "r"
    base = dict(
        schema=1,
        mode="capacity",
        source=dict(scientist="a"),
        device="a",
        oracle="a",
        cpus={},
        python="3",
        limit=1,
        schedule={},
        packages={},
    )
    for i, p in enumerate((left, right)):
        p.mkdir()
        save(p / "plan.json", base | dict(wall_ns=i + 1))
        row = dict(
            index=1,
            kind="confirm",
            rate=1,
            seconds=60,
            latency_ms={"95": 10 * (i + 1)},
            goodput_s=1,
            qualifies=True,
        )
        save(
            p / "report.json",
            dict(mode="capacity", highest_contiguous_rps=1, curve=[row]),
        )
    assert policy.trend(left, right)["windows"][0]["p95_pct"] == 100
    assert policy.trend(right, left)["mismatch"] == ["chronology"]
    (right / "plan.json").unlink()
    save(right / "plan.json", base | dict(wall_ns=2, limit=2))
    assert policy.trend(left, right)["mismatch"] == ["limit"]


def test_another_version(tmp_path, monkeypatch):
    monkeypatch.setattr(
        reg, "environment", lambda tier: dict(source={"scientist": "test"})
    )
    monkeypatch.setattr(reg, "inputs", lambda *args: {})
    monkeypatch.setattr(
        reg, "run_job", lambda *args: ("passed", dict(source={"scientist": "old"}))
    )
    record = reg.run(plan(job()), tmp_path / "run", tmp_path, 0, False)
    assert not record["passed"] and record["jobs"][0]["status"] == "insufficient"
