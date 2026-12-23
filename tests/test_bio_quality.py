"""Offline regression examples. Durations are artificial, not benchmark results."""

import pytest

from vllm_hust_benchmark.bio_quality import aggregate, observe


def sample(
    i,
    flag=True,
    *,
    task="test",
    output=None,
    ref=True,
    status="passed",
    start=0,
    work=None,
):
    row = {
        "request_id": str(i),
        "phase": "steady",
        "start_index": start,
        "started_ns": i * 10**9,
        "finished_ns": (i + 1) * 10**9,
        "work": {"jobs": 1} if work is None else work,
        "status": status,
        "output": output,
    }
    metrics = [] if flag is None else [{"scientific_output_valid": flag}]
    return observe(task, row, {"passed": ref, "metrics": metrics})


def test_reference_only_is_unknown():
    got = aggregate([sample(0), sample(1, False), sample(2, None)])
    assert got["raw_jobs_s"] == 1
    assert got["effective_jobs_s"] is None
    assert got["verified_lower_jobs_s"] == 1 / 3
    assert got["verification_fraction"] == 2 / 3


@pytest.mark.parametrize(
    "key,value", [("finished_ns", 0), ("started_ns", None), ("work", {})]
)
def test_unmeasurable(key, value):
    row = sample(0)
    row[key] = value
    got = aggregate([row])
    assert got["reason"] and got["raw_jobs_s"] is got["effective_jobs_s"] is None


def test_undefined_is_not_reference_failure():
    row = sample(0, task="difflinker.score", output={"score_defined": False})
    assert row["reference"] == "passed" and row["validity"] == "undefined"
    assert aggregate([row])["effective_jobs_s"] == 0


def test_gaps_failures_and_starts():
    rows = [
        sample(0),
        sample(3, ref=False),
        sample(4, status="failed"),
        sample(10, start=1),
    ]
    got = aggregate(rows)
    assert (got["window_ns"], got["active_ns"]) == (6 * 10**9, 4 * 10**9)
    assert got["raw_jobs_s"] == 3 / 6 and got["effective_jobs_s"] == 2 / 6
    assert got["failed"] == 1


def test_overlap_is_wall_time():
    a, b = sample(0), sample(1)
    a["finished_ns"] = b["finished_ns"]
    got = aggregate([a, b])
    assert got["raw_jobs_s"] == 1 and got["gap_fraction"] == 0


def test_partial_batch_has_own_denominator():
    obs = [
        {"scope": "ca_geometry_v1", "sample_index": i, "valid": bool(i)}
        for i in range(2)
    ]
    row = sample(
        0,
        None,
        task="genie.sample_ca",
        output={"scientific_quality": obs},
        work={"jobs": 1, "structures": 2},
    )
    got = aggregate([row])
    assert got["effective_jobs_s"] == 0
    assert got["sample_unit"] == "structures" and got["effective_samples_s"] == 1
    obs.pop()
    row = sample(
        0,
        None,
        task="genie.sample_ca",
        output={"scientific_quality": obs},
        work={"jobs": 1, "structures": 2},
    )
    assert aggregate([row])["effective_samples_s"] is None


def test_observations_and_undefined_overrule_reference():
    failed = sample(
        0,
        True,
        task="diffsbdd.scientific_files",
        output={
            "scientific_quality": [
                {"scope": "molecular_reconstruction", "valid": False, "sample_index": 0}
            ]
        },
    )
    assert failed["validity"] == "invalid"
    assert aggregate([failed])["effective_jobs_s"] == 0
    row = sample(0, True, task="difflinker.score", output={})
    assert row["validity"] == "unknown"
    row = sample(
        0,
        True,
        task="dynamicbind.scientific_files",
        work={"jobs": 1, "compounds": 1, "relaxations": 1},
        output={
            "scientific_quality": [
                {"scope": "docking_pose_files", "valid": True, "sample_index": 0}
            ]
        },
    )
    assert row["validity"] == "unknown"


def test_conflicting_flags_unknown_reference_and_absent_units():
    row = {
        "request_id": "r",
        "phase": "steady",
        "start_index": 0,
        "status": "passed",
        "work": {"jobs": 1, "units": 2},
        "started_ns": 0,
        "finished_ns": 1,
    }
    metrics = [{"scientific_output_valid": v} for v in (True, False)]
    assert (
        observe("t", row, {"passed": True, "metrics": metrics})["validity"] == "invalid"
    )
    q = aggregate([observe("t", row, {"metrics": metrics[:1]}), sample(1)])
    assert q["effective_jobs_s"] is None
    assert q["work"]["units"]["raw_s"] is None
    assert q["work"]["units"]["reason"] == "missing_unit"
    assert aggregate([])["reason"] == "no_steady_requests"


def test_partial_and_missing_indices():
    entries = [{"scope": "ca_geometry_v1", "valid": True, "sample_index": 0}] * 2
    with pytest.raises(ValueError, match="sample index"):
        sample(
            0,
            task="genie.sample_ca",
            work={"jobs": 1, "structures": 2},
            output={"scientific_quality": entries},
        )


def test_demo_is_offline_and_atomic(tmp_path):
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    dest = tmp_path / "demo"
    cmd = [
        sys.executable,
        "-S",
        "-m",
        "vllm_hust_benchmark.bio",
        "quality",
        "--demo",
        "--output",
        str(dest),
    ]
    env = {
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        "HOME": str(tmp_path),
    }
    subprocess.run(cmd, cwd=tmp_path, check=True, env=env)
    q = json.loads((dest / "quality.json").read_bytes())
    assert [x["effective_jobs_s"] for x in q["current"][0]["cases"]] == [2, 0, None]
    for ext in ["html", "md"]:
        text = (dest / f"quality.{ext}").read_text()
        assert all(t in text for t in ["example_invalid", "0.000", "未知", "合成"])
    assert subprocess.run(
        cmd, cwd=tmp_path, env=env, capture_output=True, check=False
    ).returncode
    assert os.listdir(dest)


def test_serializers_share_rows_and_keep_legacy_separate():
    from vllm_hust_benchmark.bio_analysis.render import render
    from vllm_hust_benchmark.bio_quality_report import demo, markdown
    from vllm_hust_benchmark.bio_report import render_markdown
    from vllm_hust_benchmark.bio_rollup import render as rollup

    q = demo()
    expected = markdown(q)
    suite = {"suite_id": "s", "request_count": 0, "numerical_checks": 0, "cases": []}
    groups = {"groups": {}, "passed": False, "plan_sha256": "x"}
    matrix = {"core": None, "live": {}, "studies": {}, "history": None}
    for encoder, data in [
        (render_markdown, suite),
        (rollup, groups),
        (lambda m: render(m)[0], matrix),
    ]:
        assert "有效产出" not in encoder(data)
        assert expected in encoder(dict(data, output_quality=q))
    assert "example_unknown" in render(dict(matrix, output_quality=q))[1]


@pytest.fixture
def sealed(tmp_path):
    from vllm_hust_benchmark.bio_acquire import save
    from vllm_hust_benchmark.bio_catalog import digest

    root = tmp_path / "archive"
    root.mkdir()
    run = {"profile_id": "p", "start_index": 0, "fault": False, "directory": "r"}
    sources = {k: {"head": k} for k in ["scientist", "benchmark"]}
    manifest = {
        "resolved_cases": [{"id": "c", "profile_id": "p", "task_id": "t"}],
        "runs": [run],
        "started_at_utc": "now",
        "pilot": False,
        "sources": sources,
        "suite_sha256": "s",
        "effective_protocol": {"independent_starts": 1, "steady_repetitions": 1},
    }
    (root / "r").mkdir()
    import json

    r = {
        "profile_id": "p",
        "start_index": 0,
        "phase": "steady",
        "status": "passed",
        "request_id": "x",
        "case_id": "c",
        "started_ns": 0,
        "finished_ns": 10,
        "work": {"jobs": 1},
        "timing_scope": "prepared_native_call_to_cpu_output",
    }

    def seal():
        save(root / "manifest.json", manifest)
        (root / "r/requests.jsonl").write_text(json.dumps(r) + "\n")
        save(
            root / "r/comparison.json",
            {
                "comparisons": [
                    {"request_id": "x", "case_id": "c", "passed": True, "metrics": []}
                ]
            },
        )
        save(
            root / "result.json",
            {
                "passed": True,
                "evidence": [
                    {"path": f, "sha256": digest(root / f)}
                    for f in ("manifest.json", "r/requests.jsonl", "r/comparison.json")
                ],
            },
        )

    seal()
    return root, manifest, r, seal


def test_relocation_and_integrity(sealed, tmp_path):
    import shutil

    from vllm_hust_benchmark.bio_quality_inputs import archive
    from vllm_hust_benchmark.bio_quality_report import main

    root, manifest, r, seal = sealed
    original = archive(root)
    assert original == archive(shutil.copytree(root, tmp_path / "other"))
    assert original["cases"][0]["validity"] == {"unknown": 1}
    with pytest.raises(ValueError, match="outside"):
        main(["--archive", str(root), "--output", str(root / "report")])
    dest = tmp_path / "bad"
    (root / "r/requests.jsonl").write_text("")
    with pytest.raises(ValueError, match="Changed quality evidence"):
        main(["--archive", str(root), "--output", str(dest)])
    assert not dest.exists()
    r["request_id"] = "changed"
    seal()
    with pytest.raises(ValueError, match="Unmatched"):
        archive(root)
    manifest["runs"][0]["directory"] = "../outside"
    seal()
    with pytest.raises(ValueError, match="Unsafe"):
        archive(root)


def test_configurations_and_request_identity(sealed):
    from vllm_hust_benchmark.bio_quality_inputs import archive

    root, manifest, _r, seal = sealed
    original = archive(root)["cases"][0]
    manifest["suite_sha256"] = "other"
    seal()
    assert archive(root)["cases"][0]["configuration_id"] != original["configuration_id"]
    manifest["effective_protocol"]["independent_starts"] = 2
    seal()
    with pytest.raises(ValueError, match="Incomplete"):
        archive(root)


def test_missing_roles_do_not_change_measurements(sealed):
    from vllm_hust_benchmark.bio_quality_inputs import archive

    root, manifest, _, seal = sealed
    old = archive(root)
    assert old["prerequisites"] is None
    grouped = archive(root, prerequisites=["c"])
    assert old["cases"] == grouped["cases"]
    manifest["quality_prerequisites"] = ["c"]
    seal()
    assert archive(root)["prerequisites"] == ["c"]
    with pytest.raises(ValueError, match="Prerequisites"):
        archive(root, prerequisites=[])


def test_recorded_scopes_and_partial_lower_bound():
    unit = {"jobs": 1, "compounds": 2, "relaxations": 1}
    sample0 = dict(scope="docking_relaxation_files", sample_index=0, valid=True)
    row = sample(
        0,
        None,
        task="dynamicbind.scientific_files",
        output={"scientific_quality": [sample0]},
        work=unit,
    )
    q = aggregate([row])
    assert q["verified_lower_samples_s"] == 1
    assert q["effective_samples_s"] is None and q["effective_jobs_s"] is None
    assert q["samples"] == 2 and q["verified_samples"] == 1


def test_failed_attempt_visible_without_coverage(tmp_path):
    from vllm_hust_benchmark.bio_campaign import publish
    from vllm_hust_benchmark.bio_registry import read_document

    attempt = {"status": "failed", "reason": "fixture failure"}
    group = {"attempts": [attempt], "status": "failed"}
    publish(tmp_path, {"plan_sha256": "fixture", "groups": {"g": group}})
    summary = read_document(tmp_path / "summary.json")
    assert not summary["passed"]
    assert summary["output_quality"]["current"] == []
    assert summary["output_quality"]["attempts"][0]["reason"] == "fixture failure"
    assert "fixture failure" in (tmp_path / "report.md").read_text()


def test_history_requires_one_consistent_clock_pair():
    import math
    from vllm_hust_benchmark.bio_analysis.history import matches_history

    rows = [
        {"phase": "steady", "started_ns": 0, "finished_ns": 100000} for _ in range(10)
    ]
    seq = 0.0
    for _ in rows:
        seq += 0.1

    def record(seconds):
        return {
            "steady_window_s": 0.0011,
            "active_s": seconds,
            "gap_share": 1 - seconds / 0.0011,
            "steady": 10,
        }

    old = record(seq / 1000)
    new = record(math.fsum([0.1] * 10) / 1000)
    assert old["gap_share"] != new["gap_share"]
    assert matches_history(old, new, rows)
    assert matches_history(new, old, rows)
    assert not matches_history(old | {"gap_share": new["gap_share"]}, new, rows)
    assert not matches_history(old | {"steady": 9}, new, rows)
    assert not matches_history(record(0.0010000000000002), new, rows)
