"""Negative population and evidence checks, independent of the Studio application."""

import runpy
from pathlib import Path

import pytest

audit = runpy.run_path(
    str(
        Path(__file__).resolve().parents[1] / "scripts/check_studio_acceptance_frame.py"
    )
)


def test_scope_and_identity():
    rows = ["one", "two"]
    item = dict(members=rows, n=2, sha256=audit["digest"](rows))
    audit["check_members"](item, rows)
    for bad in [
        dict(n=1),
        dict(members=rows[::-1]),
        dict(sha256="0" * 64),
        dict(members=["one", "one"]),
    ]:
        with pytest.raises(ValueError):
            audit["check_members"](item | bad, rows)


def test_duplicate_keys(tmp_path):
    path = tmp_path / "frame"
    path.write_text('{"1":[],"1":[]}')
    with pytest.raises(ValueError, match="duplicate"):
        audit["read"](path)
