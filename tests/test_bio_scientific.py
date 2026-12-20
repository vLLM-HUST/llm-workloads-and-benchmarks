"""Scientific archives preserve actual bytes and clocks, including negative quality."""

from copy import deepcopy
import hashlib
import json
from types import ModuleType, SimpleNamespace
import sys

import pytest

from vllm_hust_benchmark.bio_scientific import (
    validate_artifact,
    validate_observations,
    export_artifacts,
    summarize_scientific,
)


def fixture():
    text = "REMARK a real file byte fixture\n"
    return {
        "request_id": "p/0/c/steady/0",
        "case_id": "c",
        "phase": "steady",
        "repetition": 0,
        "status": "passed",
        "started_ns": 10,
        "finished_ns": 100,
        "output": {
            "scientific_artifacts": [
                {
                    "filename": "sample.pdb",
                    "content": text,
                    "sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "media_type": "chemical/x-pdb",
                    "sample_index": 0,
                    "role": "ca_backbone",
                }
            ],
            "scientific_timings": [
                {"name": "native", "started_ns": 20, "finished_ns": 60},
                {"name": "export", "started_ns": 60, "finished_ns": 90},
            ],
            "scientific_quality": [
                {
                    "scope": "test_geometry",
                    "valid": False,
                    "sample_index": 0,
                    "metrics": {"clashes": 3},
                }
            ],
        },
    }


@pytest.mark.parametrize(
    "path", ["../escape", "/absolute", "a/../b", "a\\b", "a//b", "./b"]
)
def test_reject_unsafe_file_paths(path):
    item = fixture()["output"]["scientific_artifacts"][0]
    item["filename"] = path
    with pytest.raises(ValueError, match="path"):
        validate_artifact(item)


def test_digest_and_clock_tampering_rejected():
    row = fixture()
    row["output"]["scientific_artifacts"][0]["content"] = "changed"
    with pytest.raises(ValueError, match="digest"):
        validate_artifact(row["output"]["scientific_artifacts"][0])
    row = fixture()
    row["output"]["scientific_timings"][0]["finished_ns"] = 101
    with pytest.raises(ValueError, match="clock"):
        validate_observations(row)
    row = fixture()
    row["output"]["scientific_quality"][0]["metrics"]["clashes"] = float("nan")
    with pytest.raises(ValueError, match="metric"):
        validate_observations(row)


def test_empty_negative_product_preserves_its_true_bytes():
    item = fixture()["output"]["scientific_artifacts"][0]
    item.update(
        filename="molecules.sdf",
        content="",
        sha256=hashlib.sha256(b"").hexdigest(),
        role="empty_generation_result",
    )
    assert validate_artifact(item) == b""


def test_rebuild_files_and_preserve_negative_quality(tmp_path):
    root = tmp_path / "original"
    run = root / "p/0"
    run.mkdir(parents=True)
    job = {"directory": "p/0", "fault": False}
    manifest = {"runs": [job]}
    row = fixture()
    (root / "manifest.json").write_text(json.dumps(manifest))
    (run / "requests.jsonl").write_text(json.dumps(row) + "\n")
    first = tmp_path / "first"
    second = tmp_path / "rebuilt"
    first.mkdir()
    second.mkdir()
    inv = export_artifacts(root, first)
    export_artifacts(root, second)
    export_artifacts(root, first, check=True)
    assert (
        inv
        and (first / "scientific-artifacts.json").read_bytes()
        == (second / "scientific-artifacts.json").read_bytes()
    )
    for p in first.rglob("*.pdb"):
        assert p.read_bytes() == (second / p.relative_to(first)).read_bytes()
    result = summarize_scientific(root, manifest)
    assert result["cases"][0]["quality_valid_observations"] == 0
    assert result["cases"][0]["quality_metrics"]["test_geometry/clashes"]["mean"] == 3
    (first / inv[0]["path"]).write_text("tampered")
    with pytest.raises(ValueError, match="differs"):
        export_artifacts(root, first, check=True)


def test_duplicate_products_rejected(tmp_path):
    root = tmp_path
    run = root / "p/0"
    run.mkdir(parents=True)
    row = fixture()
    row["output"]["scientific_artifacts"].append(
        deepcopy(row["output"]["scientific_artifacts"][0])
    )
    (root / "manifest.json").write_text(
        json.dumps({"runs": [{"directory": "p/0", "fault": False}]})
    )
    (run / "requests.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        export_artifacts(root, root)


def test_reject_symlink_artifact_escape(tmp_path):
    root = tmp_path / "source"
    run = root / "p/0"
    run.mkdir(parents=True)
    row = fixture()
    (root / "manifest.json").write_text(
        json.dumps({"runs": [{"directory": "p/0", "fault": False}]})
    )
    (run / "requests.jsonl").write_text(json.dumps(row) + "\n")
    destination = tmp_path / "destination"
    destination.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (destination / "scientific-artifacts").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        export_artifacts(root, destination)
    assert not list(outside.iterdir())


def test_scoped_snapshot_tracks_selected_dependencies_not_other_families(
    tmp_path, monkeypatch
):
    from vllm_hust_benchmark import bio

    # Hermetic source metadata, so this unit test also runs without Scientist.
    for name in [
        "experiments",
        "experiments.benchmark",
        "experiments.benchmark.representative",
    ]:
        if name not in sys.modules:
            package = ModuleType(name)
            package.__path__ = []
            monkeypatch.setitem(sys.modules, name, package)
    for name, members in {
        "experiments.benchmark.phase1": {"source_manifest": lambda: {}},
        "experiments.benchmark.contracts": {
            "file_digest": lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        },
        "experiments.benchmark.representative.suite": {"load_registry": lambda: None},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, module)

    scientist = tmp_path / "scientist"
    benchmark = tmp_path / "benchmark"
    components = scientist / "experiments/benchmark/representative"
    docs = scientist / "docs/benchmark"
    components.mkdir(parents=True)
    docs.mkdir(parents=True)
    benchmark.mkdir()
    for name in ["native.py", "reference.py", "suite.py", "adapters.py", "selected.py"]:
        (components / name).write_text("# fixture\n")
    source = docs / "registered_selected_registry.json"
    source.write_text("{}\n")
    (docs / "registered_selected_assets.json").write_text("{}\n")
    (docs / "registered_selected_suite.json").write_text("{}\n")
    (docs / "registered_suite.schema.json").write_text("{}\n")
    (docs / "native_registry.json").write_text("{}\n")
    fake = SimpleNamespace(
        source=source,
        document={
            "source_capture": "registered_dependencies_v1",
            "asset_manifest": "registered_selected_assets.json",
            "scientist_sources": ["docs/benchmark/registered_selected_suite.json"],
        },
        source_files=lambda: [source, components / "selected.py"],
        identity=lambda: {"id": "fixture", "version": 1, "sha256": "0" * 64},
    )
    monkeypatch.setattr(bio, "BENCHMARK_ROOT", benchmark)
    monkeypatch.setattr(
        bio.subprocess, "check_output", lambda *a, **kw: b"fixture-head\n"
    )
    baseline = bio.source_snapshot(scientist, fake)
    assert baseline["source_capture"] == "registered_dependencies_v1"
    (components / "unrelated.py").write_text("# later family\n")
    (docs / "registered_unrelated_registry.json").write_text("{}\n")
    assert bio.source_snapshot(scientist, fake) == baseline
    for target in [
        components / "selected.py",
        components / "native.py",
        docs / "registered_selected_assets.json",
        docs / "registered_selected_suite.json",
    ]:
        original = target.read_bytes()
        target.write_bytes(original + b"\n")
        assert bio.source_snapshot(scientist, fake) != baseline
        target.write_bytes(original)
    fake.document.pop("source_capture")
    legacy = bio.source_snapshot(scientist, fake)
    assert "source_capture" not in legacy
    (components / "later_legacy_adapter.py").write_text(
        "# legacy capture remains global\n"
    )
    assert bio.source_snapshot(scientist, fake) != legacy
