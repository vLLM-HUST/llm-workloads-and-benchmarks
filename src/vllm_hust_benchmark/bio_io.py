"""Shared JSON and publication primitives, usable without the optional Bio extras."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f"Non-finite JSON value: {value}")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)


@contextmanager
def publishing(dest, inputs=()):
    if os.path.lexists(dest):
        raise ValueError(f"Output already exists: {dest}")
    if any(dest.resolve().is_relative_to(p.resolve()) for p in inputs):
        raise ValueError("Output must lie outside inputs")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".bio-analysis-") as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        yield stage
        if os.path.lexists(dest):
            raise ValueError("Output created during analysis")
        stage.rename(dest)
