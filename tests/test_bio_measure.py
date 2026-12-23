"""Synthetic metrology controls. No device, real assets or network required."""

from copy import deepcopy
import gzip
import json
from pathlib import Path

import pytest
from vllm_hust_benchmark.bio_registry import read_document as read

from vllm_hust_benchmark import bio_measure as cli
from vllm_hust_benchmark import bio_measure_env as env
from vllm_hust_benchmark import bio_measure_review as audit
from vllm_hust_benchmark import bio_measure_preflight as checks
from vllm_hust_benchmark.bio_measure_capture import REVISIONS, SCHEMA, request, schedule
from vllm_hust_benchmark.bio_measure_inputs import CELL, SIZES
from vllm_hust_benchmark.bio_acquire import hashes, save
from vllm_hust_benchmark.bio_catalog import digest, fingerprint

POLICY = dict(
    seed=7314,
    resamples=10000,
    simulations=4000,
    confidence=0.95,
    power=0.8,
    margin=0.05,
    order_limit=0.05,
    sd_factor=1.5,
    sd_floor=0.02,
    minimum_coverage=0.93,
    maximum_false_positive=0.07,
)
TOKEN = "f" * 64


def host(prefix):
    return {
        k: fingerprint([prefix, k])
        for k in ("product_uuid", "board_serial", "product_serial")
    } | dict(model="fixture", machine="aarch64")


def test_blind_aa_and_counterbalance():
    s = schedule("full")
    assert len(s) == 35
    assert len(schedule("replica")) == 4
    for group in ("cell", "esm"):
        for cohort, count in (("natural", 8), ("locality", 4)):
            steps = [x for x in s if x["cohort"] == cohort and x["group"] == group]
            assert len(steps) == count
            assert all(x["revision"] == REVISIONS["A"] for x in steps)
            assert [x["order"] for x in steps].count("AB") == count // 2
    with pytest.raises(ValueError):
        schedule("more")


def test_manifest_and_dependency_failures(tmp_path, monkeypatch):
    (tmp_path / "a").write_text("changed")
    x = env.inspect_files(
        tmp_path, {"a": TOKEN, "native_registry.json": TOKEN, "other": TOKEN}
    )
    assert {f["code"] for f in x["issues"]} == {
        "missing_registry",
        "missing_file",
        "checksum_mismatch",
    }
    with pytest.raises(ValueError):
        env.inspect_files(tmp_path, {"../a": TOKEN})
    monkeypatch.setattr(env, "versions", lambda p: {"numpy": None, "safetensors": "3"})
    e = env.inspect_environment("tensor", {"safetensors": "2"})
    assert [v["code"] for v in e["issues"]] == ["missing_library", "version_drift"]
    result = checks.preflight("tensor", tmp_path, phase3=True)
    assert not result["passed"] and any(
        "P00698" in x.get("file", "") for x in result["issues"]
    )


def test_isolated_archive_and_stale_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(checks.shutil, "which", lambda _: "zstd")

    def fail(name):
        raise AssertionError(name)

    monkeypatch.setattr(env.metadata, "version", fail)
    dest = tmp_path / "lock.json"
    command = ["doctor", "archive", "--output", str(dest)]
    assert cli.main(command) == 0
    assert cli.main(command) == 2
    assert checks.locked(dest, digest(dest), "archive", False)["versions"] == {}
    with pytest.raises(ValueError):
        checks.locked(dest, TOKEN, "archive", False)
    with pytest.raises(ValueError):
        checks.locked(dest, digest(dest), "device", False)
    assert cli.main(["doctor", "device", "--output", str(tmp_path / "x")]) == 2


def test_compute_profiles_require_checkout(tmp_path):
    record = []
    assert checks.checkout(tmp_path, record) is None
    assert record[0]["code"] == "invalid_checkout"
    with pytest.raises(ValueError):
        checks.replay(Path(__file__))


def test_clock_partition_and_wrong_mode():
    trace = dict(
        wait_start=3,
        acquired=5,
        sent=7,
        worker_start=9,
        worker_end=15,
        received=18,
        packed=False,
    )
    e = dict(begin=1, ready=2, done=19, end=20, trace=trace)
    parts = audit.decompose(e, True, False)
    assert (
        sum(parts.values()) == 19
        and parts["unattributed"] == 3
        and parts["worker"] == 6
    )
    with pytest.raises(ValueError):
        audit.decompose(e, False, False)
    with pytest.raises(ValueError):
        audit.decompose(e, True, True)
    trace["worker_end"] = 19
    with pytest.raises(ValueError):
        audit.decompose(e, True, False)


def test_precision_degrades():
    a = [1] * 4
    c = audit.calibration(a, a, ["AB", "AB", "BA", "BA"], POLICY)
    assert c["planning_sd"] == 0.02 and c["simulation"]["coverage"] < 0.93
    assert (
        audit.calibration(a, [0.8, 1.2, 0.9, 1.1], ["AB", "BA", "BA", "AB"], POLICY)[
            "pairs_for_increase"
        ]
        > 4
    )
    assert (
        audit.calibration([1] * 2, [1] * 2, ["AB", "BA"], POLICY)["simulation"] is None
    )
    with pytest.raises(ValueError):
        audit.calibration(a, a, ["AB"] * 4, POLICY)


def test_placement_and_sensors(tmp_path):
    m = dict(pid=3, allowed={"0-1,3": 2}, last_cpu={"1": 2})
    assert not audit.thread_check([m, m], [1, 3], 3)["within"]
    assert audit.cpulist("0-1,3") == {0, 1, 3}
    (tmp_path / "telemetry.jsonl.gz").write_bytes(gzip.compress(b""))
    info = audit.sensor_summary(tmp_path, dict(begin=1, end=2), [])
    assert info["launch"]["temperature_c"] is None
    assert info["steady_overlap"]["count"] == 0


def test_physical_identity(tmp_path):
    for k in ("product_uuid", "board_serial", "product_serial"):
        (tmp_path / k).write_text("unknown")
    assert env.identity(tmp_path)["product_uuid"] is None
    (tmp_path / "product_uuid").write_text("True-machine-flag-1")
    assert len(env.identity(tmp_path)["product_uuid"]) == 64


def fixture_item(step, pid, key, begin):
    packed = step["revision_label"] == "B"
    memory = dict(
        pid=pid,
        ticks=1,
        pid_start_ticks=1,
        rss_bytes=50,
        peak_allocated_bytes=30,
        peak_reserved_bytes=40,
        allocated_bytes=15,
        reserved_bytes=20,
    )
    events = []
    for i, phase in enumerate(
        ["first", "warmup", "warmup"] + ["steady"] * step["steady"]
    ):
        t = begin + 20 * i + 1
        trace = (
            dict(zip(audit.CLOCKS, range(t + 2, t + 8), strict=True))
            | dict(packed=packed)
            if step["trace"]
            else {}
        )
        events.append(
            dict(
                phase=phase,
                index=i,
                begin=t,
                ready=t + 1,
                done=t + (8 if packed else 9),
                end=t + (9 if packed else 10),
                trace=trace,
                output=TOKEN,
            )
        )
    n = int(key[5:]) if key in SIZES else 32
    threads = [
        dict(pid=pid, clock=t, allowed={"0": 2}, last_cpu={"0": 2})
        for t in (begin, begin + 300)
    ]
    group = [
        dict(name=str(j), threshold=0.1, value=0.0, direction="maximum", passed=True)
        for j in range(17 if key == CELL else 3)
    ]
    return dict(
        key=key,
        events=events,
        work=dict(jobs=1, input_sequences=1, input_residues=n, input_tokens=n + 2),
        case=TOKEN,
        prepared=TOKEN,
        gates=TOKEN,
        threads=threads,
        memory=[memory, memory],
        checks={TOKEN: group},
        probe=dict(packed=packed, requested=packed, byte_count=int(packed))
        if key == CELL
        else None,
    )


def seal(path, scope):
    path.mkdir()
    sources = {"test": "synthetic"}
    save(path / "sources.json", sources)
    h = host(scope)
    device = ["0", "device"]
    idle = dict(state="idle", device=device)
    e = dict(
        profile="device",
        passed=True,
        issues=[],
        host=h,
        files=dict.fromkeys(env.environment_paths(), TOKEN),
        versions={"torch": "test"},
    )
    spec = dict(
        schema=SCHEMA,
        scope=scope,
        workspace="/fixture",
        sources=fingerprint(sources),
        steps=schedule(scope),
        statistics=POLICY,
        host=h,
        device=device,
        environment=e,
        placement=dict(selected=[0], allowed=[0], quota="1"),
        implementation={},
        interpreter=TOKEN,
        launch_files={},
        system="unit",
    )
    save(path / "plan.json", spec)
    results = {}
    for step in spec["steps"]:
        index = step["index"]
        folder = path / f"start-{index:03d}"
        folder.mkdir()
        req = request(spec, step)
        save(folder / "request.json", req)
        t = 10000 * index + 1
        pid = index + 10
        save(folder / "pid.json", dict(pid=pid, ticks=1))
        keys = audit.CASES[step["group"]]
        if step["reverse"]:
            keys = keys[::-1]
        items = [
            fixture_item(step, pid, k, t + 10 + 500 * j) for j, k in enumerate(keys)
        ]
        origins = {
            n: f"/fixture/{step['revision_label']}/{n}/{f}"
            for n, f in dict(
                core="vllm/__init__.py",
                plugin="vllm_ascend/__init__.py",
                scientist="runtime/scgpt_client.py",
            ).items()
        }
        start = dict(
            schema="bio.measure.start.v1",
            status="passed",
            id=req["id"],
            request=fingerprint(req),
            revision=step["revision"],
            video_loaded=False,
            torch="test",
            driver_affinity=[0],
            launch=t + 1,
            opened=t + 2,
            ready=t + 3,
            end=t + 4000,
            items=items,
            origins=origins,
        )
        if step["group"] == "scale":
            start["boundary"] = dict(
                status="rejected",
                stage="client_validation",
                maximum=1024,
                input_tokens=1025,
                elapsed_ns=10,
                reason="context limit",
            )
        save(folder / "start.json", start)
        (folder / "log.gz").write_bytes(
            gzip.compress("".join(k + " passed\n" for k in keys).encode())
        )
        telemetry = dict(
            start_ns=t + 2, end_ns=t + 3, loadavg=[1, 0, 0], temperature_c=42
        )
        (folder / "telemetry.jsonl.gz").write_bytes(
            gzip.compress(json.dumps(telemetry).encode())
        )
        terminal = dict(
            id=req["id"],
            status="passed",
            time_ns=t,
            begin=t,
            end=t + 5000,
            before=idle,
            after=idle,
            files=hashes(folder),
        )
        save(folder / "terminal.json", terminal)
        results[folder.name] = digest(folder / "terminal.json")
    receipt = dict(plan=fingerprint(spec), status="passed", results=results)
    save(path / "receipt.json", receipt)
    return fingerprint(spec), fingerprint(receipt)


def test_full_roundtrip_and_refusals(tmp_path):
    path = tmp_path / "full"
    pins = seal(path, "full")
    a = audit.review(path, *pins)
    assert len(a["pairs"]) == 10 and len(a["perturbation"]) == 4
    assert all(p["status"] == "exploratory" for p in a["pairs"])
    dst = tmp_path / "output"
    cli.emit(a, path, dst)
    assert "1025" in (dst / "index.html").read_text()
    assert len((dst / "calls.csv").read_text().splitlines()) == 1 + sum(
        r["calls"] for x in a["launches"] for r in x["rows"]
    )
    with pytest.raises(ValueError):
        audit.review(path, pins[0], TOKEN)
    with pytest.raises(ValueError):
        audit.review(path, TOKEN, pins[1])
    boundary = next(x["boundary"] for x in a["launches"] if x["boundary"])
    with pytest.raises(ValueError):
        audit.validate_boundary(boundary | dict(stage="oom"))
    path2 = tmp_path / "replica"
    b = audit.review(path2, *seal(path2, "replica"))

    def replay(r):
        raw = dict(
            passed=True,
            commands=[dict(command="python -I verify.py", code=0)],
            historical_files=19,
        )
        return dict(
            schema="bio.measure.replay.v1",
            host=r["host"],
            archive=checks.R3_ARCHIVE,
            raw=raw,
            stable=checks.replay_fields(raw),
        )

    x, y = replay(a), replay(b)
    c = audit.compare(a, b, x, y)
    assert not c["pooled"] and not c["stable_replay_differences"]
    bad = deepcopy(b)
    bad["pairs"][0]["estimate"]["improvement"] = -0.3
    bad["comparable"]["server"] = "different"
    c = audit.compare(a, bad, x, y)
    assert (
        "endpoint_direction_conflict" in c["reasons"]
        and "environment_mismatch" in c["reasons"]
    )
    y["stable"]["historical_files"] = 20
    with pytest.raises(ValueError):
        audit.compare(a, b, x, y)
    y["raw"]["historical_files"] = 20
    assert "replay_disagrees" in audit.compare(a, b, x, y)["reasons"]
    assert (
        "physical_independence_unproven"
        in audit.compare(a, b | dict(host=a["host"]), x, x)["reasons"]
    )
    with pytest.raises(ValueError):
        audit.compare(a, b, y, x)
    (path / "start-000" / "log.gz").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        audit.review(path, *pins)
    (path2 / "start-005").mkdir()
    with pytest.raises(ValueError):
        audit.review(path2, *seal(tmp_path / "different", "replica"))


def test_gate_does_not_trust_boolean():
    step = schedule("replica")[0]
    item = fixture_item(step, 3, CELL, 1)
    item["checks"][TOKEN][0]["value"] = 1
    with pytest.raises(ValueError):
        audit.metrics(item)


def test_optional_imports_are_lazy():
    import subprocess
    import sys

    source = Path(cli.__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            f"""
import sys
sys.path.insert(0,{str(source)!r})
from vllm_hust_benchmark.bio_analysis.cli import parser
from vllm_hust_benchmark.bio_measure import parser as measure
parser().parse_args(["verify","--package","legacy.tar.zst"])
measure().parse_args(["doctor","archive","--output","unused"])
assert not set(sys.modules).intersection({{"jsonschema","numpy","torch","cv2","safetensors"}})
""",
        ],
        check=True,
    )


def test_changed_launch_cannot_resume(tmp_path):
    from vllm_hust_benchmark.bio_measure_capture import completed

    raw = tmp_path / "original"
    seal(raw, "replica")
    folder = raw / "start-000"
    uid = read(folder / "request.json")["id"]
    completed(folder, uid)
    receipt = read(folder / "terminal.json")
    with pytest.raises(ValueError):
        completed(folder, "wrong")
    save(folder / "terminal.json", receipt | {"status": "failed"})
    with pytest.raises(ValueError):
        completed(folder, uid)


def test_review_cli_and_malformed_request(tmp_path):
    raw = tmp_path / "raw"
    plan, receipt = seal(raw, "replica")
    out = tmp_path / "done"
    command = [
        "review",
        str(raw),
        "--pin",
        plan,
        "--receipt",
        receipt,
        "--output",
        str(out),
    ]
    assert cli.main(command) == 0
    assert cli.main(command) == 2
    assert cli.main(["collect", str(raw), "--pin", TOKEN]) == 2
    (raw / "plan.json").write_text('{"scope":"full","scope":"replica"}')
    assert cli.main([*command[:-1], str(tmp_path / "reject")]) == 2
    assert not (tmp_path / "reject").exists()


def test_module_entrypoint_propagates_invalid_input(tmp_path):
    import os
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vllm_hust_benchmark.bio",
            "measure",
            "doctor",
            "device",
            "--output",
            str(tmp_path / "out"),
        ],
        env=dict(os.environ, PYTHONPATH=str(Path(cli.__file__).resolve().parents[1])),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and "--base WORKSPACE" in result.stderr
