"""Read the selected Scientist matrix without importing a model or touching a device."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from .bio_registry import read_document

CORE = (
    "esm_embedding_short",
    "esm_embedding_long",
    "esm_embedding_mixed4",
    "progen_greedy_short",
    "progen_greedy_long",
)
ANALYTICS = {
    "sequence_prototypes": CORE,
    "cells": ("scgpt_mixed",),
    "hyenadna_pooling": ("hyenadna_pool_mixed_long", "hyenadna_pool_short_after_long"),
}
SUITES = {
    "analytics": ANALYTICS,
    "core": {"sequence_prototypes": CORE},
    "smoke": {"sequence_prototypes": (CORE[0], CORE[3])},
    "correctness": None,  # all current device groups, with their own validation gates
}


def digest(path):
    with Path(path).open("rb") as f:
        sha = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
        return sha.hexdigest()


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def derive(parent, ids):
    """Preserve ordering, data, engine options and gates. Only reduce declared coverage."""
    cases = [case for case in parent["cases"] if case["id"] in ids]
    if not cases or [c["id"] for c in cases] != list(ids):
        raise ValueError("Unknown, duplicate or reordered case IDs")
    if len(cases) == len(parent["cases"]):
        return parent
    if "pairing" in parent:
        raise ValueError("Select the complete paired suite")
    coverage = defaultdict(list)
    for c in cases:
        tasks = coverage[c["profile_id"]]
        if c["task_id"] not in tasks:
            tasks.append(c["task_id"])
    return parent | {
        "id": parent["id"] + "_subset_" + fingerprint(ids)[:16],
        "cases": cases,
        "coverage": dict(coverage),
    }


def catalog(root):
    docs = root / "docs/benchmark"
    matrix = read_document(docs / "regression_matrix.json")
    for group, (reg, suite, data) in matrix["device"]["groups"].items():
        if not re.fullmatch("[a-zA-Z0-9_-]+", group):
            raise ValueError(f"Invalid group name: {group}")
        for file in (reg, suite):
            if Path(file).name != file:
                raise ValueError("Expected a local registry or suite filename")
        if Path(data).is_absolute() or ".." in Path(data).parts:
            raise ValueError("Invalid data directory")
        yield group, docs / reg, docs / suite, root / data


def matches(case, model, task):
    family, _, op = case["task_id"].partition(".")
    return (not model or model in {case["profile_id"], family}) and (
        not task or task in {case["task_id"], op}
    )


def select(root, *, suite=None, groups=(), model=None, task=None):
    """A task filter also keeps any required earlier calls in a stateful sequence."""
    matrix = {g: paths for g, *paths in catalog(root)}
    named = SUITES[suite] if suite else None
    requested = set(groups or ())
    unknown = (requested | set(named or ())) - matrix.keys()
    if unknown:
        raise ValueError(f"Unknown groups: {sorted(unknown)}")
    selected = []
    for group, (reg, path, data) in matrix.items():
        if (requested and group not in requested) or (named and group not in named):
            continue
        original = read_document(path)
        allowed = named[group] if named else None
        if allowed and set(allowed) - {c["id"] for c in original["cases"]}:
            raise ValueError(f"Missing declared {suite} cases in {group}")
        wanted = [
            c
            for c in original["cases"]
            if (not allowed or c["id"] in allowed) and matches(c, model, task)
        ]
        if not wanted:
            continue
        targets = {c["id"] for c in wanted}
        include = set(targets)
        for i, case in enumerate(original["cases"]):
            if case["id"] in targets and "_after_" in case["id"]:
                include.update(
                    c["id"]
                    for c in original["cases"][:i]
                    if c["profile_id"] == case["profile_id"]
                )
        ids = [c["id"] for c in original["cases"] if c["id"] in include]
        derived = derive(original, ids)
        selected.append(
            {
                "group": group,
                "registry": str(reg),
                "parent": str(path),
                "data": str(data),
                "registry_sha256": digest(reg),
                "parent_sha256": digest(path),
                "suite": derived,
                "prerequisites": [key for key in ids if key not in targets],
            }
        )
    if not selected or requested - {r["group"] for r in selected}:
        raise ValueError("No matching cases in one or more requested groups")
    return selected
