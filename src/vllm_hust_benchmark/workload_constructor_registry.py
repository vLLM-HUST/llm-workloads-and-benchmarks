"""External workload constructor registry.

Workload constructors generate synthetic program/trace workloads with an
explicit provenance pin and declared boundaries.  They are deliberately
separate from original dataset sources (``workload-preparation``) and from
formal leaderboard evidence.  This module validates
``workload-constructor/v1`` artifacts against the JSON Schema and applies the
semantic checks that cannot be expressed in the schema:

- ``constructor_id`` values must be unique within the registry.
- The registry must contain at least one constructor.

Semantic validation is fail-closed: callers get a ``ValueError`` on the first
violation and must not consume an invalid registry.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jsonschema import Draft7Validator

SCHEMA_VERSION = "workload-constructor/v1"
SCHEMA_PATH = (
    Path(__file__).resolve().parents[2]
    / "schemas"
    / "workload_constructor_v1.schema.json"
)
REGISTRY_PATH = (
    Path(__file__).resolve().parent / "data" / "workload_constructor_registry.json"
)


def load_schema() -> dict[str, Any]:
    """Load the workload_constructor_v1 JSON Schema document."""
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def schema_validator() -> Draft7Validator:
    """Return a Draft7Validator for the workload constructor schema."""
    return Draft7Validator(load_schema())


def validate_registry_semantics(
    registry: Mapping[str, Any], *, context: str = "registry"
) -> None:
    """Apply schema and semantic checks beyond the JSON Schema.

    Raises ``ValueError`` on the first violation (fail-closed).
    """
    errors = sorted(schema_validator().iter_errors(registry), key=str)
    if errors:
        detail = errors[0].message
        raise ValueError(f"{context}: schema validation failed: {detail}")

    constructors = registry.get("constructors", [])
    if not isinstance(constructors, list) or not constructors:
        raise ValueError(f"{context}: constructors must be a non-empty array")

    seen_ids: set[str] = set()
    for idx, constructor in enumerate(constructors):
        if not isinstance(constructor, Mapping):
            raise ValueError(f"{context}: constructors[{idx}] is not an object")
        constructor_id = str(constructor.get("constructor_id") or "")
        if not constructor_id:
            raise ValueError(f"{context}: constructors[{idx}].constructor_id is empty")
        if constructor_id in seen_ids:
            raise ValueError(f"{context}: duplicate constructor_id {constructor_id!r}")
        seen_ids.add(constructor_id)


def load_registry(path: Path | None = None) -> dict[str, Any]:
    """Load and fully validate a workload constructor registry file."""
    registry_path = path if path is not None else REGISTRY_PATH
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    validate_registry_semantics(registry, context=str(registry_path))
    return registry


__all__ = [
    "REGISTRY_PATH",
    "SCHEMA_PATH",
    "SCHEMA_VERSION",
    "load_registry",
    "load_schema",
    "schema_validator",
    "validate_registry_semantics",
]
