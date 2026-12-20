"""Portable, deterministic evidence primitives. No device imports."""

import json
import os
import time
import hashlib
import subprocess
from pathlib import Path
from ..bio_catalog import digest
from ..bio_acquire import require

clock = time.monotonic_ns


def encode(data):
    return json.dumps(
        data, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def identity(data):
    return hashlib.sha256(encode(data)).hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def save(path, data):
    with Path(path).open("xb") as stream:
        stream.write(encode(data) + b"\n")


def log(path, data):
    with Path(path).open("ab") as stream:
        stream.write(encode(data) + b"\n")


def rows(path):
    with path.open("rb") as stream:
        return [json.loads(line) for line in stream]


def seal(root):
    result = {}
    for p in sorted(root.rglob("*")):
        require(not p.is_symlink(), "Unexpected evidence link")
        if p.is_file() and p != root / "seal.json":
            result[p.relative_to(root).as_posix()] = digest(p)
    return result


def verify_seal(root, expected=None):
    p = root / "seal.json"
    require(not expected or digest(p) == expected, "Seal differs from trusted digest")
    require(seal(root) == load(p), "Files differ from sealed evidence")
    return digest(p)


def revision(root):
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True
        ).strip()

    require(not git("status", "--porcelain"), "Dirty source tree: " + str(root))
    return git("rev-parse", "HEAD")


def sources():
    from experiments.benchmark.contracts import ROOT
    from ..bio import BENCHMARK_ROOT

    root = Path(os.environ["BENCHMARK_SCIENTIST_ROOT"]).resolve()
    require(root == ROOT.resolve(), "Wrong Scientist import")
    return dict(scientist=revision(root), benchmark=revision(BENCHMARK_ROOT))


def inventory(model):
    paths = sorted(
        [model / "config.json", *model.glob("*.bin"), *model.glob("*.safetensors")]
    )
    require(len(paths) > 1, "Missing model weights")
    return {p.name: digest(p) for p in paths}
