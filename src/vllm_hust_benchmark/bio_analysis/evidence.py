"""Bounded evidence paths and all-or-nothing output directories."""

import math
from pathlib import Path

from ..bio_acquire import require
from ..bio_catalog import digest
from ..bio_io import publishing as publishing


def child(root, relative):
    rel = Path(relative)
    require(
        bool(rel.parts)
        and not rel.is_absolute()
        and ".." not in rel.parts
        and "\\" not in str(rel),
        f"Unsafe evidence path {relative}",
    )
    path = root / rel
    require(
        path.resolve().is_relative_to(root.resolve()),
        f"Escaped evidence root {relative}",
    )
    return path


def member(name):
    require(
        bool(name) and name not in (".", "..") and "/" not in name and "\\" not in name,
        "Invalid evidence name",
    )
    return name


def files(root):
    require(root.is_dir(), f"Directory missing: {root}")
    for f in sorted(root.rglob("*")):
        require(
            not f.is_symlink() and (f.is_file() or f.is_dir()),
            f"Unexpected file type: {f}",
        )
        if f.is_file():
            yield f.relative_to(root).as_posix(), f


def index(root, expected, except_names=()):
    found = {name for name, _ in files(root) if name not in except_names}
    require(
        found == set(expected) and bool(found),
        f"Missing or unexpected evidence in {root}",
    )
    for name, checksum in expected.items():
        require(digest(child(root, name)) == checksum, f"Changed evidence: {name}")


def close(actual, expected):
    require(
        math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9),
        f"Measurement differs ({actual}, {expected})",
    )
