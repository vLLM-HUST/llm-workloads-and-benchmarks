"""CPU checks for registration, accounting and release. All inputs are synthetic."""

from copy import deepcopy
import pytest

from vllm_hust_benchmark.bio_extension.cli import main
from vllm_hust_benchmark.bio_extension.coverage import index
from vllm_hust_benchmark.bio_extension.offline import judge, tasks
from vllm_hust_benchmark.bio_extension.reference import TEMPLATE, validate
from vllm_hust_benchmark.bio_extension.release import decide
from vllm_hust_benchmark.bio_extension.render import table
from vllm_hust_benchmark.bio_extension.review import q, rates, verdict, summary
from vllm_hust_benchmark.bio_extension.traffic import protocol, PATHS
from vllm_hust_benchmark.bio_service.common import load
from vllm_hust_benchmark.bio_service.load import planned


def test_text_registration():
    spec = load(TEMPLATE)
    spec.update(name="new_task", data="other-2")
    assert len(list(tasks(validate(spec)))) == 16
    assert sum(planned(x) for x in protocol()["windows"]) == 1998


@pytest.mark.parametrize(
    "problem",
    [
        "name",
        "data",
        "case",
        "match",
        "length",
        "fixed",
        "unknown",
        "precision",
        "protocol",
    ],
)
def test_bad_registration(problem):
    s = load(TEMPLATE)
    if problem in ("name", "data"):
        s[problem] = "../x"
    elif problem == "case":
        del s["cases"]["control"]
    elif problem == "match":
        s["cases"]["lookup"] = ["a", "b", "c"]
    elif problem == "length":
        s["http"]["long"] = ["x"]
    elif problem == "fixed":
        s["revision"] = "latest"
    elif problem == "protocol":
        s["protocol"]["min_cosine"] = 0
    else:
        s[problem] = "unreviewed"
    with pytest.raises(ValueError):
        validate(s)


def test_judge():
    z = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    v = {
        "text/embedding": z,
        "text/projected": deepcopy(z),
        "text/token_embeddings": [[r] for r in deepcopy(z)],
        "temperature": 0.4,
    }
    ref = dict(expected=deepcopy(v), scores=[0.0, 1.0], match=1)
    p = load(TEMPLATE)["protocol"]
    assert judge(v, ref, p)["passed"]
    assert not judge(v, ref | dict(match=0), p)["passed"]
    assert not judge(v, ref | dict(scores=[0.0, 0.8]), p)["passed"]
    assert not judge(v | dict(temperature=0.45), ref, p)["passed"]
    for bad in [None, [], [0.0, 0.0], [1.0, float("nan")], [1.0, float("inf")], [1, 0]]:
        with pytest.raises(ValueError):
            judge(v | {"text/embedding": [bad] * 3}, ref, p)
    z[0][0] = 1.004
    assert not judge(v, ref, p)["passed"]


def test_cutoff_and_tail():
    p = protocol()
    ok = dict(
        sent=True,
        state="ok",
        valid=True,
        ms=1500.0,
        units=7,
        late=False,
        inside=True,
        wait=1500.0,
        dispatch_ms=0,
    )
    rows = [
        ok,
        ok | dict(inside=False),
        ok | dict(valid=False),
        ok | dict(state="rejected"),
        dict(sent=False, state="missed", inside=False),
    ]
    a = rates(rows, 10, p)
    assert (
        a["planned"],
        a["sent"],
        a["cutoff_ok"],
        a["cutoff_failed"],
        a["inflight"],
    ) == (5, 4, 2, 1, 1)
    assert a["goodput_s"] == 0.1 and a["units_s"] == 0.7 and a["starved"] == 3
    assert verdict(a, p) == "invalid_load"
    assert verdict(rates(rows[:4], 10, p), p) == "target_missed"
    assert verdict(rates([ok | dict(late=True)], 10, p), p) == "invalid_load"
    assert verdict(rates([ok], 10, p), p) == "passed"
    assert q(range(1, 21)) == 19 and q([]) is None
    assert rates([ok] * 100, 29, p)["p99_ms"] is None
    assert rates([ok] * 99, 30, p)["p99_ms"] is None
    assert rates([ok] * 100, 30, p)["p99_ms"] == 1500


def scenario(route):
    p = protocol()
    plan = dict(
        settings=p,
        source=dict(scientist="B"),
        route=route,
        unit="test",
        completion="test",
    )
    ok = dict(
        sent=True,
        state="ok",
        valid=True,
        ms=1.0,
        units=1,
        late=False,
        inside=True,
        wait=0.0,
        dispatch_ms=0,
    )
    windows = []
    for spec in p["windows"]:
        a = rates([ok] * planned(spec), spec.get("seconds", 1), p)
        windows.append(
            dict(
                spec=spec,
                status="passed",
                totals=a,
                groups=dict(short=a.copy(), long=a.copy()),
                slices=[a.copy() for _ in range(5)]
                if spec["kind"] == "sustain"
                else [],
            )
        )
    return plan, windows


def test_contiguous_and_groups():
    plan, w = scenario("/embed")
    assert summary(plan, w, "s", "p")["highest_contiguous_rps"] == 6
    w[3]["status"] = "invalid_load"
    w[15]["groups"]["long"]["starved"] = 1
    w[18]["slices"][0]["p95_ms"] = 2.0
    w[16]["totals"]["valid"] = 0
    r = summary(plan, w, "s", "p")
    assert r["highest_contiguous_rps"] == 2
    assert set(r["reasons"]) == {
        "capacity.3.invalid_load",
        "mixed.long.not_isolated",
        "burst.accounting",
        "sustain.unstable",
    }
    with pytest.raises(ValueError):
        summary(plan, w[2:], "s", "p")


def test_decision_paths_and_scope():
    v = dict(
        candidate="B",
        services={k: k for k in PATHS},
        scenarios=protocol(),
        require_downstream=False,
    )
    prior = dict(release="eligible", merge="eligible")
    services = {k: summary(*scenario(k), "s", "p") for k in PATHS}

    def run(**kwargs):
        return decide(
            v,
            prior,
            kwargs.get("ok", True),
            kwargs.get("routes", services),
            kwargs.get("stale", []),
        )["release"]

    assert run() == "eligible"
    assert run(ok=False) == "blocked"
    assert run(stale=["/embed"]) == "blocked"
    assert run(routes={"/embed": services["/embed"]}) == "blocked"
    with pytest.raises(ValueError):
        run(routes={"/embed": services["/generate"]})
    s = services["/embed"]
    s["windows"][5]["status"] = "target_missed"
    assert run() == "eligible"
    s["reasons"].append("sustain.unstable")
    assert run() == "review"
    s["windows"][1]["status"] = "invalid_load"
    assert run() == "blocked"
    s["windows"][1]["status"] = "passed"
    v["require_downstream"] = True
    assert run() == "blocked"


def test_history_never_promoted():
    t = dict(
        id="x",
        status="native_contract_requires_audit",
        scope="a",
        entrypoint="b",
        qualified_claims=[],
        next_action="audit",
    )
    data = dict(
        audited_models=[dict(name="m", publication_scope="p", tasks=[t])],
        capability_claims=[],
        accepted_archives=[],
        calibration=dict(passed=True),
    )
    assert index(data)["x"]["correctness"] == "unmeasured"
    data["audited_models"][0]["tasks"].append(t)
    with pytest.raises(ValueError):
        index(data)
    assert "<script>" not in table("head", [["<script>"]])


def test_bad_inputs_never_publish(tmp_path):
    out = tmp_path / "output"
    args = [
        "report",
        "--root",
        str(tmp_path / "missing"),
        "--output",
        str(out),
        "--sha256",
        "bad",
    ]
    assert main(args) == main(args + ["--at-ns", "1", "--require-eligible"]) == 2
    assert not out.exists()


def test_late_control_does_not_certify_group_comparison():
    plan, w = scenario("/generate")
    w[14]["status"] = "invalid_load"
    result = summary(plan, w, "s", "p")
    assert result["groups"]["long"]["p95_ratio"] is None
    assert result["groups"]["short"]["p95_ratio"] == 1
    w[15]["status"] = "invalid_load"
    assert all(
        g["p95_ratio"] is None for g in summary(plan, w, "s", "p")["groups"].values()
    )
