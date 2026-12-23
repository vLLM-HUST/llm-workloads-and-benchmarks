"""Synthetic repos exercise the real Git and plan boundaries, without accelerators."""

import json
import subprocess
from pathlib import Path

import pytest

from vllm_hust_benchmark.bio_catalog import fingerprint
from vllm_hust_benchmark.bio_impact import (
    MANIFEST,
    MATRIX,
    inventory,
    verify_files,
    groups,
)
from vllm_hust_benchmark.bio_trial import SCHEMA, main, plan, schedule, confirm, select
from vllm_hust_benchmark.bio_trial_stats import analyze, estimate

SOURCE = "architectures/ops/a.py"
TEST = "tests/unit/test_a.py"


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(value if isinstance(value, str) else json.dumps(value))


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def commit(repo):
    git(repo, "add", ".")
    git(
        repo,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "fixture",
    )
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture()
def trial(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    docs = repo / Path(MATRIX).parent
    write(repo / MATRIX, {"device": {"groups": {"g": ["r.json", "s.json", "data"]}}})
    write(docs / "r.json", {})
    write(
        docs / "s.json",
        {
            "id": "s",
            "protocol": {"steady_repetitions": 3},
            "cases": [
                dict(id=k, profile_id=prof, task_id="t")
                for k, prof in [
                    ("short", "p"),
                    ("main", "p"),
                    ("short_after_main", "p"),
                    ("other", "q"),
                    ("spare", "q"),
                ]
            ],
        },
    )
    write(repo / MANIFEST, "INSTALL_TARGETS = [('architectures/ops', 'vllm/ops')]")
    for name in (SOURCE, TEST):
        write(repo / name, "before")
    base = commit(repo)
    for name in (SOURCE, TEST):
        write(repo / name, "after")
    head = commit(repo)
    return repo, {
        "schema": SCHEMA,
        "purpose": "preview",
        "base": base,
        "head": head,
        "intent": "fixture",
        "pairs": 4,
        "seed": 3,
        "gain": 0.05,
        "regression": 0.05,
        "metric": "p50_ms",
        "primary": "g/main",
        "controls": ["g/other"],
        "guards": ["g/short_after_main", "g/other"],
        "changes": {
            SOURCE: {
                "kind": "runtime",
                "reason": "op",
                "affects": ["g/main", "g/short_after_main"],
            },
            TEST: {"kind": "test", "reason": "coverage", "affects": []},
        },
    }


@pytest.mark.parametrize("name", [SOURCE, TEST])
def test_no_omissions(trial, name):
    repo, spec = trial
    del spec["changes"][name]
    with pytest.raises(ValueError, match="Undeclared"):
        inventory(repo, spec)


@pytest.mark.parametrize(
    "path,kind",
    [
        ("new.unknown", "unknown"),
        ("docs/benchmark/new.json", "evaluator"),
        ("tools/run.sh", "build"),
        ("runtime/admission.py", "runtime"),
    ],
)
def test_undeclared_impact(trial, path, kind):
    repo, spec = trial
    write(repo / path, "change")
    spec["head"] = commit(repo)
    spec["changes"][path] = {
        "kind": kind,
        "reason": "new",
        "affects": [] if kind == "build" else ["g/main"],
    }
    with pytest.raises(ValueError, match="Unresolved|Unexplained|full coverage"):
        inventory(repo, spec)


def trees(repo, spec, impact):
    roots = {}
    for arm, commit_key in [("A", "base"), ("B", "head")]:
        root = roots[arm] = repo.parent / arm
        for name, item in impact.items():
            if not item[arm]:
                continue
            source = (item["old"] or name) if arm == "A" else name
            content = git(repo, "show", spec[commit_key] + ":" + source)
            write(root / "scientist" / source, content)
            target = item["targets"][arm]
            if target:
                write(root / target, content)
    verify_files(impact, roots)
    return roots


def test_installation(trial):
    repo, spec = trial
    impact = inventory(repo, spec)
    roots = trees(repo, spec, impact)
    write(roots["B"] / "core/vllm/ops/a.py", "before")
    with pytest.raises(ValueError, match="mismatch"):
        verify_files(impact, roots)


@pytest.mark.parametrize("op", ["A", "D", "R"])
def test_add_remove_rename(trial, op):
    repo, spec = trial
    new = "architectures/ops/b.py"
    if op == "A":
        write(repo / new, "additional")
        spec["changes"][new] = spec["changes"][SOURCE]
    elif op == "D":
        (repo / SOURCE).unlink()
        new = SOURCE
    else:
        (repo / SOURCE).unlink()
        write(repo / new, "before")
        spec["changes"][new] = spec["changes"].pop(SOURCE) | {"old": SOURCE}
    spec["head"] = commit(repo)
    impact = inventory(repo, spec)
    assert impact[new]["op"] == op
    roots = trees(repo, spec, impact)
    path = (
        roots["A"] / "core/vllm/ops/b.py"
        if op == "A"
        else roots["B"] / "core/vllm/ops/a.py"
    )
    write(path, "stale")
    with pytest.raises(ValueError, match="Stale"):
        verify_files(impact, roots)


def test_preview(trial):
    repo, spec = trial
    frozen = plan(repo, spec)
    chosen = frozen["selection"]
    assert chosen["counts"] == dict(primary=1, guard=1, control=1, prerequisite=1)
    assert chosen["targets"] == 3
    assert chosen["items"][2]["requires"] == ["g/main", "g/short"]
    assert chosen["items"][-1]["protected"]
    assert list(chosen["excluded"]) == ["g/spare"]
    assert frozen["cost"]["paired_steady_hours"] is None
    assert frozen["orders"] == schedule(spec)
    for i in (0, 2):
        assert set(frozen["orders"][i : i + 2]) == {"AB", "BA"}
    catalog = groups(repo, spec["base"], spec["head"])
    catalog["g"]["suite"]["pairing"] = {}
    assert select(catalog, spec, inventory(repo, spec))["counts"]["prerequisite"] == 2


@pytest.mark.parametrize(
    "overrides",
    [
        {"requires": {"g/main": ["g/short"], "g/short": ["g/main"]}},
        {"requires": {"g/main": ["g/lost"]}},
        {"requires": {"g/main": ["g/spare"]}},
        {"controls": ["g/main"]},
        {"guards": ["g/main"]},
        {"guards": ["g/other"]},
        {"pairs": 3},
        {"pairs": True},
        {"regression": 1},
        {"gain": -0.2},
        {"purpose": "formal"},
    ],
)
def test_invalid_plan(trial, overrides):
    repo, spec = trial
    with pytest.raises(ValueError):
        plan(repo, spec | overrides)


@pytest.mark.parametrize(
    "field", ["orders", "selection", "pairs", "gain", "requires", "regression", "seed"]
)
def test_pinned_plan(trial, field):
    frozen = plan(*trial)
    pin = fingerprint(frozen)
    confirm(frozen, pin)
    (frozen if field in frozen else frozen["spec"])[field] = None
    with pytest.raises(ValueError, match="digest mismatch"):
        confirm(frozen, pin)


def observations(frozen):
    spec = frozen["spec"]
    pairs = []
    for i, order in enumerate(frozen["orders"]):
        arms = {}
        for arm in order:
            rows = [
                {
                    "id": r["id"],
                    "case_sha256": r["case_sha256"],
                    "input_sha256": "f" * 64,
                    "timing_scope": "fixture",
                    "reference": "passed",
                    "validity": "valid",
                    "work": {"jobs": 4},
                    spec["metric"]: 100 if arm == "A" else 105.1,
                }
                for r in frozen["selection"]["items"]
            ]
            arms[arm] = {
                "revision": spec["base" if arm == "A" else "head"],
                "start_id": str(i) + arm,
                "status": "passed",
                "items": rows,
            }
        pairs.append({"pair": i, "order": order, "arms": arms})
    return {
        "schema": "bio.trial.starts.v2",
        "plan_sha256": fingerprint(frozen),
        "pairs": pairs,
    }


def test_cli(trial):
    repo, spec = trial
    path = repo.parent / "spec.json"
    out = repo.parent / "preview"
    write(path, spec)
    args = ["--spec", str(path), "--scientist", str(repo), "--output", str(out)]
    main(["plan", *args])
    pin = ["--sha256", (out / "plan.sha256").read_text().strip()]
    main(["verify", *args, *pin])
    source = repo.parent / "starts.json"
    dest = repo.parent / "est"
    write(source, observations(plan(repo, spec)))
    main(
        [
            "estimate",
            "--plan",
            str(out / "plan.json"),
            *pin,
            "--observations",
            str(source),
            "--output",
            str(dest),
        ]
    )
    result = json.loads((dest / "estimates.json").read_text())
    assert result["calibration"] == "not_verified" and result["recommend"] is False
    assert len(result["results"]) == 3
    assert result["results"][0]["ci95"] == pytest.approx([-0.051, -0.051])
    write(path, spec | {"pairs": 6})
    with pytest.raises(SystemExit):
        main(["verify", *args, *pin])


@pytest.mark.parametrize(
    "issue",
    [
        "missing",
        "order",
        "reused",
        "prerequisite",
        "status",
        "revision",
        "work",
        "input_sha256",
        "case_sha256",
        "timing_scope",
        "reference",
        "p50_ms",
    ],
)
def test_invalid_starts(trial, issue):
    frozen = plan(*trial)
    data = observations(frozen)
    pair = data["pairs"][1]
    arm = pair["arms"]["B"]
    if issue == "missing":
        data["pairs"].pop()
    elif issue == "order":
        pair["order"] = pair["order"][::-1]
    elif issue == "reused":
        arm["start_id"] = "0A"
    elif issue == "prerequisite":
        arm["items"].pop(0)
    elif issue in ("status", "revision"):
        arm[issue] = "bad"
    else:
        arm["items"][0][issue] = {
            "work": {"jobs": 3},
            "input_sha256": "d" * 64,
            "p50_ms": 0,
        }.get(issue, "bad")
    with pytest.raises(ValueError):
        analyze(frozen, data)


def test_invalid_or_unknown(trial):
    repo, spec = trial
    frozen = plan(repo, spec | {"metric": "effective_jobs_s"})
    data = observations(frozen)
    items = data["pairs"][1]["arms"]["B"]["items"]
    items[1].update(validity="invalid", effective_jobs_s=0)
    items[2].update(validity="unknown", effective_jobs_s=None)
    result = analyze(frozen, data)
    assert len(result["quality_exceptions"]) == 2
    assert [r.get("reason") for r in result["results"]] == [
        "zero_output",
        "unknown_output",
        None,
    ]
    assert result["results"][0]["ratio_b_over_a"] is None
    assert result["results"][1]["ci95"] is None
    assert result["results"][2]["improvement"] == pytest.approx(0.051)
    items[2]["effective_jobs_s"] = 0
    with pytest.raises(ValueError):
        analyze(frozen, data)


def test_no_pseudoreplication():
    result = estimate([2, 3], [4, 6], ["AB", "BA"], "raw_jobs_s", 3)
    assert result["improvement"] == pytest.approx(1)
    assert result["ci95"] is None and result["reason"] == "insufficient_stratum"
    with pytest.raises(ValueError):
        estimate([2, 3], [4, 6], ["BA", "BA"], "raw_jobs_s", 3)


def test_unknown_predecessor(trial):
    repo, spec = trial
    catalog = groups(repo, spec["base"], spec["head"])
    catalog["g"]["suite"]["cases"][2]["profile_id"] = "new_profile"
    with pytest.raises(ValueError, match="Missing predecessor"):
        select(catalog, spec, inventory(repo, spec))


def test_resampling_matches_exact_four_pair_distribution():
    # Two starts per order stratum yield only 16 equally likely ordered draws.
    # Each extreme has mass 1/16, enough to determine both percentile endpoints.
    from itertools import product
    from math import prod

    draws = sorted(
        prod(values) ** 0.25
        for values in product([0.9, 1.1], [0.9, 1.1], [1, 1.2], [1, 1.2])
    )
    orders = ["AB", "BA", "AB", "BA"]
    latency = estimate([100] * 4, [90, 100, 110, 120], orders, "p50_ms", 3)
    assert latency["ratio_b_over_a"] == pytest.approx((0.9 * 1.1 * 1.2) ** 0.25)
    assert latency["ci95"] == pytest.approx([1 - draws[-1], 1 - draws[0]])
    throughput = estimate([100] * 4, [90, 100, 110, 120], orders, "raw_jobs_s", 3)
    assert throughput["ci95"] == pytest.approx([draws[0] - 1, draws[-1] - 1])


def test_cost_matches_only_frozen_suite(trial):
    from vllm_hust_benchmark.bio_trial import costs

    selected = plan(*trial)["selection"]
    rows = [
        dict(
            profile=r["profile"],
            task=r["task"],
            case=r["id"].split("/")[1],
            window_ns=2_000_000_000,
            starts=2,
        )
        for r in selected["items"]
    ]
    entry = dict(
        group="g", suite_sha256=selected["suites"]["g"]["parent_sha256"], cases=rows
    )
    history = dict(schema="bio.quality.v1", source="recorded", history=[entry])
    assert costs(selected, history, 4)["paired_steady_hours"] == pytest.approx(
        32 / 3600
    )
    entry["suite_sha256"] = "old"
    assert costs(selected, history, 4)["paired_steady_hours"] is None
    with pytest.raises(ValueError):
        costs(selected, history | {"source": "demo"}, 4)
