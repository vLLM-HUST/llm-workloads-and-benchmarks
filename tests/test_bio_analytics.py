"""Synthetic unit controls for reporting logic. No performance claims."""

import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest
from vllm_hust_benchmark.bio_affinity import parse_cpus, select_cpus, audit_worker
from vllm_hust_benchmark.bio_analysis import (
    campaign,
    costs,
    delivery,
    evidence,
    matrix,
    offline,
    studies,
)
from vllm_hust_benchmark.bio_analysis.cli import named, parser
from vllm_hust_benchmark.bio_analysis.render import render
from vllm_hust_benchmark.bio_platform import parse


def test_auto_uses_intersection_and_skips_header():
    text = "NPU7 CPU Affinity\nNPU7 X 9-16,22\n"
    assert select_cpus("auto", "7", [10, 11, 20, 22], text) == [10, 11, 22]
    assert select_cpus("10-11,10", "7", [10, 11], "") == [10, 11]
    with pytest.raises(ValueError):
        select_cpus("auto", "1", [10], text)
    with pytest.raises(ValueError):
        select_cpus("9-10", "7", [10], text)


@pytest.mark.parametrize(
    "spec", ["", "-1", "1-0", "auto", "1;2", "0-999999999999", "1,,3"]
)
def test_bad_masks(spec):
    with pytest.raises(ValueError):
        parse_cpus(spec)


def test_samples_must_be_from_same_worker_during_calls():
    row = dict(clock=12, pid=31, ticks=19, last_cpu=6, allowed=[5, 6])
    worker = dict(pid=31, pid_start_ticks=19)
    assert audit_worker([row], worker, [5, 6], 11, 13)["samples"] == 1
    for change in (
        dict(clock=14),
        dict(pid=30),
        dict(ticks=20),
        dict(last_cpu=4),
        dict(allowed=[2, 6]),
    ):
        with pytest.raises(ValueError):
            audit_worker([row | change], worker, [5, 6], 11, 13)


def test_plugin_binding_log_is_separate_from_placement(tmp_path):
    launch = tmp_path / "launch-00"
    log = launch.with_suffix(".log")
    with pytest.raises(FileNotFoundError):
        studies.binding_warning(launch)
    log.write_bytes(b"worker ready\n")
    assert not studies.binding_warning(launch)
    log.write_bytes(b"\xff\nWARNING Bind cpus failed in rank0\n")
    assert studies.binding_warning(launch)


def test_no_cross_version_or_duplicate_aggregation():
    a = dict(
        requests=3,
        steady=2,
        checks=6,
        root_sha256="a",
        device=["2", "Example"],
        scientist="a1",
        benchmark="b1",
    )
    b = a | dict(root_sha256="b")
    assert matrix.totals(None, {"v": a, "w": b})["requests"] == 6
    for bad in [
        a,
        b | dict(scientist="a2"),
        b | dict(benchmark="b2"),
        b | dict(device=["3", "Example"]),
    ]:
        with pytest.raises(ValueError):
            matrix.totals(None, {"v": a, "w": bad})


def test_inputs_and_cli_are_composable(tmp_path):
    assert parse(["run", "--suite", "core", "--output", "out", "--telemetry"]).telemetry
    with pytest.raises(SystemExit):
        parse(["resume", "--output", "out", "--telemetry"])
    assert parser().parse_args(["verify", "--package", "p"]).output is None
    for inp in [
        matrix.Inputs(),
        matrix.Inputs(telemetry=tmp_path),
        matrix.Inputs(studies={"..": tmp_path}),
        matrix.Inputs(campaign=tmp_path, proofs={"wrong": tmp_path}),
    ]:
        with pytest.raises(ValueError):
            inp.paths()
    with pytest.raises(ValueError):
        named([f"x={tmp_path}", f"x={tmp_path}"])


def test_reused_attempt_selects_origin(tmp_path):
    record = dict(status="passed", binding={"weights_checked": True})
    archive = "/original/demo/attempt-001/raw"
    record.update(
        attempts=[
            {
                "path": "/original/demo/attempt-002",
                "archive": archive,
                "identity": record["binding"],
                "status": "passed",
            }
        ],
        measurements=dict(archive=archive),
    )
    assert (
        campaign.locate(tmp_path, "demo", record) == tmp_path / "demo/attempt-001/raw"
    )
    with pytest.raises(ValueError):
        campaign.locate(tmp_path, "wrong", record)


def test_recursive_volume():
    t = dict(tensor="k", dtype="torch.float16", shape=[3, 4])
    assert costs.volume([t, {"nested": [t]}, {"tokens": [1, 2]}]) == 48
    with pytest.raises(ValueError):
        costs.volume(t | {"shape": [-1]})


def test_raw_window_does_not_double_count_preprocessing():
    def row(j):
        start = (j + 1) * 100_000_000
        return dict(
            phase="steady",
            case_id="any",
            started_ns=start,
            finished_ns=start + 30_000_000,
            raw_counts_started_ns=start - 10_000_000,
            memory_before=dict(allocated_bytes=1),
            memory_after=dict(
                allocated_bytes=2,
                reserved_bytes=4,
                peak_allocated_bytes=3,
                peak_reserved_bytes=4,
            ),
            work=dict(jobs=1),
            output=[],
            prior_task_calls=j,
        )

    rows = [row(0), row(1)]
    native = dict(inputs=dict(any={"values": [2]}), engine_construct_ms=9)

    def measure():
        return costs.measure(
            dict(start_index=0, directory="d"), Path("g"), native, rows, "any", [], True
        )

    run = measure()
    assert run["raw_window_s"] == pytest.approx(0.14)
    assert run["unattributed_s"] == pytest.approx(0.06)
    assert run["worker_rss_max_bytes"] is None
    rows[1]["raw_counts_started_ns"] = 101_000_000
    with pytest.raises(ValueError):
        measure()
    del rows[1]["raw_counts_started_ns"]
    with pytest.raises(ValueError):
        measure()


def test_escaped_optional_history():
    case = dict(
        case="<script>alert(0)</script>",
        profile="p",
        target_retested=True,
        mapping="current",
        invalid_ids=[],
        gap_share=0.01,
        p50_ms=2,
        valid_jobs_s=1,
        archive="a",
        request_files=["a.jsonl"],
    )
    hist = dict(
        counts=dict(archives=1, rows=1, current=1, invalid=0),
        timeline=[],
        special=dict(items=[]),
        timings=[case],
    )
    md, html = render(dict(live={}, core=None, studies={}, history=hist))
    for text in (md, html):
        assert case["case"] not in text and "&lt;script&gt;" in text
        assert "当前复测" in text
    assert "1 行" in html and "396 行" not in html


def test_outputs_are_atomic(tmp_path):
    dest = tmp_path / "out"
    with pytest.raises(ValueError):
        with evidence.publishing(dest) as stage:
            (stage / "x").touch()
            raise ValueError("simulate failed replay")
    assert not dest.exists()
    dest.mkdir()
    with pytest.raises(ValueError):
        with evidence.publishing(dest):
            pass
    with pytest.raises(ValueError):
        with evidence.publishing(dest / "results", [dest]):
            pass


@pytest.mark.parametrize("name", ["../a", "/outside", "x/../../a", "..", "dir\\file"])
def test_path_boundary(tmp_path, name):
    with pytest.raises(ValueError):
        evidence.child(tmp_path, name)


@pytest.mark.skipif(
    not shutil.which("zstd"), reason="delivery compression requires zstd"
)
@pytest.mark.parametrize("bad", ["link", "duplicate", "traversal"])
def test_unsafe_tar_members_rejected(tmp_path, bad):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        entry = tarfile.TarInfo("../outside" if bad == "traversal" else "item")
        if bad == "link":
            entry.type = tarfile.SYMTYPE
        archive.addfile(entry)
        if bad == "duplicate":
            archive.addfile(entry)
    file = tmp_path / "test.zst"
    file.write_bytes(subprocess.check_output(["zstd", "-qc"], input=stream.getvalue()))
    with pytest.raises(ValueError):
        with delivery.unpack(file, tmp_path / "unpacked"):
            pass
    assert not (tmp_path / "unpacked").exists() and not (tmp_path / "outside").exists()


def test_reject_corrupted_manifest(tmp_path):
    (tmp_path / "bundle.json").write_text(
        json.dumps(dict(schema="bio.delivery.v1", files={"f": "bad"}))
    )
    (tmp_path / "f").touch()
    with pytest.raises(ValueError, match="Digest mismatch"):
        offline.verify(tmp_path)
