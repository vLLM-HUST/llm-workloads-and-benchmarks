"""Tests for the external workload constructor registry."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft7Validator

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from vllm_hust_benchmark.workload_constructor_registry import (  # noqa: E402
    REGISTRY_PATH,
    SCHEMA_PATH,
    SCHEMA_VERSION,
    load_registry,
    load_schema,
    validate_registry_semantics,
)

COMMIT = "96c66bc5dc78cd3da8c87016caf99a32ea00cd43"


def _valid_constructor(constructor_id: str = "example-constructor") -> dict:
    return {
        "constructor_id": constructor_id,
        "display_name": "Example Constructor",
        "repo_url": "https://github.com/example/workload-constructor",
        "repo_commit": COMMIT,
        "version": "1.0.0",
        "license": "Apache-2.0",
        "description": "Example synthetic workload constructor.",
        "artifact": {
            "event_schema": "example-events/v1",
            "events_file": "events.jsonl",
            "manifest_file": "manifest.json",
            "run_metadata_file": "run.json",
            "validation_file": "validation.json",
            "loop_program_events_pattern": "p*/events.jsonl",
            "multi_program_events_file": "events.jsonl",
            "multi_program_single_file": True,
        },
        "entrypoints": {
            "install": "python -m pip install example",
            "validate": "example validate --run <run-dir>",
            "run_example": "example run --out-dir logs --run-id demo",
            "report_example": "example report summary <run-dir>",
        },
        "capabilities": {
            "real_model_inference": True,
            "synthetic_model_inference": True,
            "synthetic_tools": True,
            "real_tool_execution": False,
            "program_level_timing": True,
            "pause_semantics": "record-only",
        },
        "boundaries": {
            "original_dataset": False,
            "formal_leaderboard_source": False,
            "workload_preparation_source": False,
            "evidence_class": "synthetic-workload-constructor",
        },
        "documentation": "docs/workload-data/WORKLOAD_CONSTRUCTORS.zh-CN.md",
    }


def _valid_registry(constructors: list[dict] | None = None) -> dict:
    if constructors is None:
        constructors = [_valid_constructor()]
    return {
        "schema_version": SCHEMA_VERSION,
        "constructors": constructors,
    }


class TestSchemaFile:
    def test_schema_is_valid_draft7(self) -> None:
        schema = load_schema()
        Draft7Validator.check_schema(schema)

    def test_schema_path_exists(self) -> None:
        assert SCHEMA_PATH.is_file()


class TestRegistryFile:
    def test_registry_file_exists(self) -> None:
        assert REGISTRY_PATH.is_file()

    def test_registry_passes_schema_and_semantics(self) -> None:
        registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        validate_registry_semantics(registry, context="registry_file")

    def test_load_registry_round_trip(self) -> None:
        registry = load_registry(REGISTRY_PATH)
        assert registry["schema_version"] == SCHEMA_VERSION

    def test_program_profiling_entry_is_pinned_and_bounded(self) -> None:
        registry = load_registry(REGISTRY_PATH)
        entry = next(
            item
            for item in registry["constructors"]
            if item["constructor_id"] == "program-profiling"
        )
        assert entry["repo_url"] == "https://github.com/Anjiangy/program-profiling"
        assert entry["repo_commit"] == COMMIT
        assert entry["version"] == "1.0.0"
        assert entry["artifact"]["event_schema"] == "harness-events/v3"
        assert entry["capabilities"]["real_tool_execution"] is False
        assert entry["capabilities"]["pause_semantics"] == "record-only"
        assert entry["boundaries"]["original_dataset"] is False
        assert entry["boundaries"]["formal_leaderboard_source"] is False
        assert entry["boundaries"]["workload_preparation_source"] is False
        assert entry["boundaries"]["evidence_class"] == "synthetic-workload-constructor"
        doc_path = REPO_ROOT / entry["documentation"]
        assert doc_path.is_file(), f"constructor documentation missing: {doc_path}"


class TestSemanticValidation:
    def test_valid_registry_passes(self) -> None:
        validate_registry_semantics(_valid_registry())

    def test_duplicate_constructor_id_rejected(self) -> None:
        reg = _valid_registry(
            [
                _valid_constructor("dup-id"),
                _valid_constructor("dup-id"),
            ]
        )
        with pytest.raises(ValueError, match="duplicate constructor_id"):
            validate_registry_semantics(reg)

    def test_schema_invalid_repo_commit_rejected(self) -> None:
        reg = _valid_registry()
        reg["constructors"][0]["repo_commit"] = "not-a-sha"
        with pytest.raises(ValueError, match="schema validation failed"):
            validate_registry_semantics(reg)

    def test_original_dataset_boundary_cannot_be_true(self) -> None:
        reg = _valid_registry()
        reg["constructors"][0]["boundaries"]["original_dataset"] = True
        with pytest.raises(ValueError, match="schema validation failed"):
            validate_registry_semantics(reg)

    def test_formal_leaderboard_boundary_cannot_be_true(self) -> None:
        reg = _valid_registry()
        reg["constructors"][0]["boundaries"]["formal_leaderboard_source"] = True
        with pytest.raises(ValueError, match="schema validation failed"):
            validate_registry_semantics(reg)

    def test_documentation_outside_workload_data_rejected(self) -> None:
        reg = _valid_registry()
        reg["constructors"][0]["documentation"] = "README.md"
        with pytest.raises(ValueError, match="schema validation failed"):
            validate_registry_semantics(reg)

    def test_empty_constructors_rejected(self) -> None:
        reg = _valid_registry([])
        with pytest.raises(ValueError, match="schema validation failed"):
            validate_registry_semantics(reg)


class TestValidateScriptFailClosed:
    def _run_validate_script(self, registry_path: Path) -> int:
        result = subprocess.run(
            [
                sys.executable,
                str(
                    REPO_ROOT / "scripts" / "validate_workload_constructor_registry.py"
                ),
                "--registry",
                str(registry_path),
            ],
            capture_output=True,
            text=True,
        )
        return result.returncode

    def test_valid_registry_exits_zero(self) -> None:
        assert REGISTRY_PATH.is_file(), "committed registry file missing"
        rc = self._run_validate_script(REGISTRY_PATH)
        assert rc == 0

    def test_missing_registry_exits_two(self, tmp_path: Path) -> None:
        rc = self._run_validate_script(tmp_path / "nonexistent.json")
        assert rc == 2

    def test_invalid_json_exits_nonzero(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text("{not valid json", encoding="utf-8")
        rc = self._run_validate_script(bad)
        assert rc != 0

    def test_schema_invalid_exits_nonzero(self, tmp_path: Path) -> None:
        bad = tmp_path / "schema_invalid.json"
        bad.write_text(
            json.dumps(_valid_registry([])),
            encoding="utf-8",
        )
        rc = self._run_validate_script(bad)
        assert rc != 0

    def test_duplicate_constructor_id_exits_nonzero(self, tmp_path: Path) -> None:
        bad = tmp_path / "duplicate.json"
        bad.write_text(
            json.dumps(
                _valid_registry(
                    [
                        _valid_constructor("dup-id"),
                        _valid_constructor("dup-id"),
                    ]
                )
            ),
            encoding="utf-8",
        )
        rc = self._run_validate_script(bad)
        assert rc != 0
