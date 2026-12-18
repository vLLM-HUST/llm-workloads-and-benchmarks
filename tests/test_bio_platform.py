"""CPU-only platform tests. Synthetic records carry no performance claims."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from vllm_hust_benchmark import bio_campaign as runner
from vllm_hust_benchmark.bio_catalog import CORE, derive, digest, fingerprint, select
from vllm_hust_benchmark.bio_platform import inventory, parse, selection
from vllm_hust_benchmark.bio_registry import read_document
from vllm_hust_benchmark.bio_rollup import extract


def case(name, model, task):
    return {"id": name, "profile_id": model + "-small", "task_id": model + "." + task}


@pytest.fixture
def tree(tmp_path):
    docs = tmp_path / "docs/benchmark"
    docs.mkdir(parents=True)
    runner.save(docs / "reg.json", {})
    jobs = {}
    for name, cases in {
        "sequence_prototypes": [
            case(CORE[0], "esm2", "embedding"),
            case("other", "esm2", "mlm"),
            case(CORE[1], "esm2", "embedding"),
            case(CORE[2], "esm2", "embedding"),
            case("esm_after_tasks", "esm2", "embedding"),
            case(CORE[3], "progen2", "generate"),
            case(CORE[4], "progen2", "generate"),
        ],
        "other": [case("extra", "rna-fm", "embedding")],
    }.items():
        filename = name + ".json"
        runner.save(
            docs / filename,
            {
                "id": name,
                "cases": cases,
                "gates": {"min": 1},
                "protocol": {"starts": 3},
            },
        )
        jobs[name] = ["reg.json", filename, "data"]
    runner.save(docs / "regression_matrix.json", {"device": {"groups": jobs}})
    return tmp_path


def test_core_smoke_and_correctness(tree):
    (first,) = select(tree, suite="core")
    assert [c["id"] for c in first["suite"]["cases"]] == list(CORE)
    assert first["suite"]["coverage"] == {
        "esm2-small": ["esm2.embedding"],
        "progen2-small": ["progen2.generate"],
    }
    assert first["suite"]["gates"] == {"min": 1}
    assert first["suite"]["protocol"] == {"starts": 3}
    assert digest(first["parent"]) == first["parent_sha256"]
    (smoke,) = select(tree, suite="smoke")
    assert len(smoke["suite"]["cases"]) == 2
    all_jobs = select(tree, suite="correctness")
    assert len(inventory(all_jobs, "cases")) == 8
    assert inventory(all_jobs, "models") == [
        "esm2-small",
        "progen2-small",
        "rna-fm-small",
    ]


def test_select_preserves_prior_state_and_distinguishes_requested_tasks(tree):
    jobs = select(tree, model="esm2", task="embedding")
    assert jobs[0]["prerequisites"] == ["other"]
    assert inventory(jobs, "tasks") == ["esm2.embedding"]
    assert inventory(jobs, "cases")[1]["prerequisite"]
    assert select(tree, model="esm2-small", task="esm2.embedding") == jobs
    assert [r["group"] for r in selection(tree, {"groups": ["encoder"]})] == [
        "sequence_prototypes",
        "other",
    ]


@pytest.mark.parametrize(
    "kw",
    [
        {"task": "typo"},
        {"model": "typo"},
        {"groups": ["typo"]},
        {"suite": "core", "groups": ["other"]},
    ],
)
def test_reject_empty_or_mistyped_selection(tree, kw):
    with pytest.raises(ValueError):
        select(tree, **kw)


def test_pair_and_order_are_indivisible():
    s = {"pairing": {}, "cases": [{"id": "a"}, {"id": "b"}]}
    for ids in [[], ["a"], ["a", "a"], ["b", "a"], ["a", "typo"]]:
        with pytest.raises(ValueError):
            derive(s, ids)
    assert derive(s, ["a", "b"]) == s


def test_selection_fails_if_required_case_is_missing(tree):
    p = tree / "docs/benchmark/sequence_prototypes.json"
    s = read_document(p)
    s["cases"].pop()
    runner.save(p, s)
    with pytest.raises(ValueError, match="Missing declared"):
        select(tree, suite="core")


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--output", "here"],
        ["resume", "--suite", "smoke", "--output", "here"],
        ["list"],
        ["plan", "--check-assets"],
        ["review", "--output", "here", "--suite", "core"],
    ],
)
def test_no_implicit_all_or_resume_selector_change(argv):
    with pytest.raises(SystemExit):
        parse(argv)


def test_explicit_scientist_overrides_environment_and_cwd(tree):
    # Fresh process with two trees and a conflicting working directory.
    for root in (tree, tree / "stale"):
        m = root / "experiments/benchmark"
        (m / "representative").mkdir(parents=True)
        (m / "representative/__main__.py").touch()
        (m / "contracts.py").write_text(
            "from pathlib import Path\nROOT = Path(__file__).resolve().parents[2]\n"
        )
    env = dict(
        os.environ,
        BENCHMARK_SCIENTIST_ROOT=str(tree / "stale"),
        PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vllm_hust_benchmark.bio",
            "list",
            "models",
            "--suite",
            "core",
            "--scientist-root",
            str(tree),
        ],
        env=env,
        cwd=tree / "stale",
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == ["esm2-small", "progen2-small"]


@pytest.fixture
def execution(tree):
    return {"settings": {"pilot": False}, "jobs": select(tree)}


def inspect(job, path, settings):
    assert read_document(path) == job["suite"]
    return {"digest": "fixed"}


def verified(archive, *args):
    return {
        "archive": str(archive),
        "result_sha256": "sealed",
        "pilot": False,
        "scientist": "A",
        "benchmark": "B",
        "device": "fixture",
        "requests": 1,
        "checks": 1,
        "recoveries": 0,
        "faults": 0,
        "cases": [],
        "explicitly_invalid_all_phases": 0,
    }


def test_blocked_preflight_is_visible_and_does_not_hide_other_groups(execution):
    def probe(job, path, settings, weights):
        if job["group"] == "sequence_prototypes":
            raise ModuleNotFoundError("optional dependency")
        return inspect(job, path, settings), None

    r = runner.preflight(execution | {"case_count": 8}, False, probe)
    assert not r["passed"]
    assert [v["status"] for v in r["groups"].values()] == ["blocked", "passed"]


def test_group_failure_continues_and_resume_only_reverifies_successes(
    tmp_path, execution
):
    out = tmp_path / "output"
    invocations = []

    def command(plan, job, folder, raw, operation, lock):
        invocations.append((job["group"], operation))
        if len(invocations) == 1:
            raise ValueError("injected")

    with (
        patch.object(runner, "invoke", command),
        patch.object(runner, "released", return_value=True),
        patch.object(runner, "checked", verified),
    ):
        failed = runner.execute(execution, out, "run", None, inspect)
        assert not failed["passed"]
        assert failed["groups"]["other"]["status"] == "passed"
        assert "injected" in (out / "report.md").read_text()
        assert (out / "sequence_prototypes/attempt-001/selected.json").exists()
        finished = runner.execute(execution, out, "resume", None, inspect)
        assert finished["passed"]
        assert invocations[-3:] == [
            ("sequence_prototypes", "run"),
            ("sequence_prototypes", "verify"),
            ("other", "verify"),
        ]
        assert (
            finished["groups"]["sequence_prototypes"]["attempts"][0]["status"]
            == "failed"
        )
        assert finished["groups"]["other"]["attempts"][1]["reused"]
        with pytest.raises(ValueError, match="different plan"):
            runner.execute(execution | {"changed": True}, out, "resume", None, inspect)
        with pytest.raises(FileExistsError):
            runner.execute(execution, out, "run", None, inspect)


def test_cleanup_unknown_blocks_remaining_groups_and_retries(tmp_path, execution):
    out = tmp_path / "output"
    with patch.object(runner, "invoke", side_effect=ValueError("worker missing")) as op:
        for cmd in ("run", "resume"):
            result = runner.execute(execution, out, cmd, None, inspect)
            assert not result["passed"]
            assert result["groups"]["other"]["status"] == "blocked"
        assert op.call_count == 1


def test_changed_dependencies_cannot_reuse_archive(tmp_path, execution):
    out = tmp_path / "output"
    with (
        patch.object(runner, "invoke") as op,
        patch.object(runner, "checked", verified),
    ):
        runner.execute(execution, out, "run", None, inspect)
        op.reset_mock()
        receipt = runner.execute(
            execution, out, "resume", None, lambda *args: {"digest": "changed"}
        )
        assert not receipt["passed"] and not op.called
        assert "dependencies changed" in (out / "report.md").read_text()


def test_seal_and_pilot_mismatch_fail_closed(tmp_path):
    runner.save(tmp_path / "result.json", {"passed": True})
    runner.save(tmp_path / "manifest.json", {"pilot": True})
    with pytest.raises(ValueError, match="sealed"):
        runner.checked(tmp_path, {}, {}, False, "forged")
    with pytest.raises(ValueError, match="Archive"):
        runner.checked(tmp_path, {}, {}, False)


def test_actual_invocation_binds_source_and_suite(tmp_path):
    plan = {
        "scientist_root": str(tmp_path),
        "benchmark_root": "benchmark",
        "python": "python",
        "settings": {"pilot": True, "assets": "assets", "upstream": "upstream"},
    }
    job = {"parent": "suite.json", "registry": "reg.json", "data": "data"}
    with (
        patch.object(subprocess, "Popen") as popen,
        (tmp_path / "lock").open("w") as lock,
    ):
        popen.return_value.__enter__.return_value.returncode = 0
        runner.invoke(plan, job, tmp_path, tmp_path / "out", "run", lock)
        argv = popen.call_args.args[0]
        assert argv[argv.index("--scientist-root") + 1] == str(tmp_path)
        assert (
            argv[argv.index("--parent-suite") + 1] == "suite.json" and "--pilot" in argv
        )
        assert popen.call_args.kwargs["cwd"] == str(tmp_path)


def test_rollup_keeps_invalid_requests_once_and_observation_gaps(tmp_path):
    runner.save(tmp_path / "result.json", {})
    runner.save(tmp_path / "device.json", {"name": "fixture"})
    runner.save(
        tmp_path / "manifest.json",
        {
            "runs": [{"fault": False, "directory": "."}],
            "sources": {"scientist": {"head": "A"}, "benchmark": {"head": "B"}},
            "registry": {},
            "suite_sha256": fingerprint({}),
        },
    )
    runner.save(
        tmp_path / "comparison.json",
        {
            "comparisons": [
                {
                    "case_id": "fixture",
                    "metrics": [{"scientific_output_valid": False}] * 2,
                }
            ]
        },
    )
    row = {
        "case_id": "fixture",
        "profile_id": "demo",
        "task_id": "demo.test",
        "scale": "synthetic",
        "pooled_steady": {"quantiles_ms": {"0.5": 1, "0.9": 1}, "count": 2},
        "per_start": [
            {
                "active_call_seconds": 3,
                "peak_allocated_bytes": 10,
                "peak_reserved_bytes": 20,
            }
        ],
        "sum_steady_windows_seconds": 4,
        "work": {"jobs": 2},
        "rates_per_second": {"jobs": 0.5},
    }
    runner.save(
        tmp_path / "summary.json",
        {
            "cases": [row],
            "pilot": True,
            "protocol": {},
            "request_count": 2,
            "numerical_checks": 2,
            "rejected_inputs": 0,
            "faults": [],
        },
    )
    data = extract(tmp_path)
    assert data["explicitly_invalid_all_phases"] == 1
    assert data["cases"][0]["gap_fraction"] == 0.25
    assert data["cases"][0]["rates_per_second"]["jobs"] == 0.5


@pytest.mark.parametrize("op", ["check", "run", "verify", "report"])
def test_redirect_all_legacy_entrypoints(tmp_path, op):
    """Stop before any real run and report which driver's module was loaded."""
    for label in ("selected", "stale"):
        package = tmp_path / label / "experiments/benchmark"
        (package / "representative").mkdir(parents=True)
        for d in (package.parent, package, package / "representative"):
            (d / "__init__.py").touch()
        (package / "representative/__main__.py").touch()
        (package / "contracts.py").write_text(
            "from pathlib import Path\nROOT = Path(__file__).resolve().parents[2]\n"
        )
        (package / "representative/suite.py").write_text(
            f"DEFAULT_REGISTRY = None\ndef load_registry(path):\n    print({label!r})\n    raise SystemExit(0)\n"
        )
    src = Path(__file__).resolve().parents[1] / "src"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vllm_hust_benchmark.bio",
            op,
            "--scientist-root",
            str(tmp_path / "selected"),
            "--output",
            str(tmp_path / "unused"),
        ],
        cwd=tmp_path / "stale",
        env=dict(
            os.environ,
            BENCHMARK_SCIENTIST_ROOT=str(tmp_path / "stale"),
            PYTHONPATH=os.pathsep.join([str(tmp_path / "stale"), str(src)]),
        ),
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "selected"
    assert not (tmp_path / "unused").exists()


def test_group_schema_error_does_not_abort_preflight(execution):
    def invalid(job, path, settings, weights):
        if job["group"] == "other":
            raise runner.ValidationError("broken schema fixture")
        return {}, None

    result = runner.preflight(execution | {"case_count": 8}, False, invalid)
    assert not result["passed"]
    assert result["groups"]["sequence_prototypes"]["status"] == "passed"
    assert "broken schema fixture" in result["groups"]["other"]["reason"]


def test_plan_drift_while_verifying_never_publishes_metrics(tmp_path, execution):
    out = tmp_path / "drift"

    def guard(plan):
        if (out / "sequence_prototypes/attempt-001/raw").exists():
            raise ValueError("changed during execution")

    def call(plan, job, folder, raw, operation, lock):
        if operation == "run":
            raw.mkdir()

    with (
        patch.object(runner, "invoke", call),
        patch.object(runner, "checked") as verify,
    ):
        result = runner.execute(execution, out, "run", None, inspect, guard)
    assert not verify.called and not result["passed"]
    assert result["groups"]["sequence_prototypes"]["status"] == "failed"
    assert result["groups"]["other"]["status"] == "blocked"
    assert all("measurements" not in g for g in result["groups"].values())


def test_dirty_inputs_change_with_content(tmp_path):
    from vllm_hust_benchmark.bio_platform import edits

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    source = tmp_path / "driver.py"
    source.write_text("a = 1")
    git("add", "driver.py")
    # An isolated fixture repository. No user repository or remote is involved.
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "test",
    )
    assert not edits(tmp_path, ["."])
    source.write_text("a = 2")
    git("add", "driver.py")
    (tmp_path / "extra.json").write_text("{}")
    observed = edits(tmp_path, ["."])
    assert set(observed) == {"driver.py", "extra.json"}
    assert observed["driver.py"] == digest(source)
    source.unlink()
    assert edits(tmp_path, ["."])["driver.py"] is None


def test_reverification_failure_withholds_stale_results(tmp_path, execution):
    out = tmp_path / "verify-retry"
    with (
        patch.object(runner, "invoke") as child,
        patch.object(runner, "checked", verified),
    ):
        assert runner.execute(execution, out, "run", None, inspect)["passed"]
        child.reset_mock()
        child.side_effect = ValueError("corrupt")
        failed = runner.execute(execution, out, "resume", None, inspect)
        assert not failed["passed"]
        for group in failed["groups"].values():
            assert "measurements" not in group
            assert group["sealed"]["result_sha256"] == "sealed"
        child.side_effect = None
        assert runner.execute(execution, out, "resume", None, inspect)["passed"]
        assert all(c.args[4] == "verify" for c in child.call_args_list)


def test_core_arithmetic_rejects_warmups_and_false_rates():
    from runpy import run_path

    compute = run_path(str(Path(__file__).parents[1] / "scripts/audit_bio_core.py"))[
        "recompute"
    ]
    phases = ["first", "warmup", "warmup"] + ["steady"] * 10
    rows = [
        {
            "phase": phase,
            "repetition": rep,
            "memory_after": {"peak_allocated_bytes": 9},
            "started_ns": i * 100_000_000,
            "finished_ns": i * 100_000_000 + (rep + 1) * 1_000_000,
            "work": {"jobs": 1},
        }
        for i, (phase, rep) in enumerate(
            zip(phases, [0, 0, 1, *range(10)], strict=True)
        )
    ]
    groups = {i: rows for i in range(3)}
    expected = {
        "pooled_steady": {"count": 30, "quantiles_ms": {"0.5": 5.5, "0.9": 9.1}},
        "sum_steady_windows_seconds": 2.73,
        "work": {"jobs": 30},
        "rates_per_second": {"jobs": 30 / 2.73},
        "per_start": [{"peak_allocated_bytes": 9}] * 3,
    }
    assert compute(groups, expected)["active_ns"] == 165_000_000
    with pytest.raises(ValueError, match="Rate"):
        compute(groups, expected | {"rates_per_second": {"jobs": 30 / 0.165}})
    with pytest.raises(ValueError, match="phase"):
        compute(groups | {2: [rows[0]] + rows[2:]}, expected)
