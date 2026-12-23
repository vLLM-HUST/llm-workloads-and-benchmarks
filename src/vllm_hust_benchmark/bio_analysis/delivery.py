"""Streaming zstd tar handoff. Never run packaged code when verifying."""

import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path

from ..bio_acquire import hashes, require
from ..bio_catalog import digest
from . import offline
from .evidence import child, files, publishing
from .matrix import Inputs, build, write_reports


def sources():
    base = Path(__file__).resolve().parents[1]
    project = base.parents[1]
    for rel, path in files(base):
        if "__pycache__" not in path.parts and path.suffix in {".py", ".json"}:
            yield "source/src/vllm_hust_benchmark/" + rel, path
    if (project / "src/vllm_hust_benchmark") == base and (
        project / "pyproject.toml"
    ).is_file():
        for pattern in (
            "pyproject.toml",
            "README.md",
            "docs/BIO*.md",
            "tests/test_bio*.py",
        ):
            for item in sorted(project.glob(pattern)):
                if item.is_file() and not item.is_symlink():
                    yield "source/" + item.relative_to(project).as_posix(), item
    yield "verify_offline.py", Path(offline.__file__)


def evidence(inputs):
    for prefix, path in inputs.paths().items():
        if prefix == "telemetry.jsonl":
            require(path.is_file(), "Missing telemetry")
            yield "inputs/" + prefix, path
        else:
            for key, file in files(path):
                yield f"inputs/{prefix}/{key}", file


def add(stream, name, file):
    info = tarfile.TarInfo(name)
    info.mode = 0o600
    with file.open("rb") as f:
        info.size = os.fstat(f.fileno()).st_size
        stream.addfile(info, f)


def pack(dest, inputs, expected, attachments):
    paths = dict(evidence(inputs))
    require(
        {k: digest(p) for k, p in paths.items()} == expected,
        "Inputs changed during analysis",
    )
    paths.update(sources())
    paths.update({"reports/" + name: p for name, p in files(dest)})
    paths.update({"proof/" + key: p for key, p in attachments.items()})
    checks = {k: digest(p) for k, p in paths.items()}
    require(all(checks[k] == v for k, v in expected.items()), "Changed inputs")
    archive = dest / "delivery.tar.zst"
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        index = Path(tmp) / "bundle.json"
        index.write_text(
            json.dumps(
                dict(schema="bio.delivery.v1", files=checks), sort_keys=True, indent=2
            )
            + "\n"
        )
        with (
            archive.open("xb") as target,
            subprocess.Popen(
                ["zstd", "-q", "-4", "-T1", "--long=26", "-c"],
                stdin=subprocess.PIPE,
                stdout=target,
            ) as proc,
        ):
            with tarfile.open(mode="w|", fileobj=proc.stdin) as stream:
                add(stream, "bundle.json", index)
                for name, file in sorted(paths.items()):
                    add(stream, name, file)
            proc.stdin.close()
            require(proc.wait() == 0, "Cannot compress delivery")
    require(
        all(digest(p) == checks[k] for k, p in paths.items()),
        "Files changed during packaging",
    )
    subprocess.run(["zstd", "-tq", str(archive)], check=True)
    (dest / "delivery.sha256").write_text(digest(archive) + "  " + archive.name + "\n")


def publish(root, inputs, dest, package=False, attachments=None):
    attachments = attachments or {}
    with publishing(dest, [*inputs.paths().values(), *attachments.values()]) as stage:
        expected = {k: digest(p) for k, p in evidence(inputs)}
        matrix = build(root, inputs)
        write_reports(stage, matrix)
        if package:
            pack(stage, inputs, expected, attachments)
        else:
            require(
                {k: digest(p) for k, p in evidence(inputs)} == expected,
                "Inputs changed during analysis",
            )
    return dict(passed=True, live=matrix["live"], directory=str(dest), packaged=package)


def extract(file, root):
    """Confine writes to a fresh directory. Reject links, aliases and repeated members."""
    seen = set()
    with subprocess.Popen(["zstd", "-qdc", str(file)], stdout=subprocess.PIPE) as proc:
        try:
            with tarfile.open(mode="r|", fileobj=proc.stdout) as reader:
                for item in reader:
                    path = child(root, item.name)
                    require(
                        item.isfile()
                        and path not in seen
                        and path.relative_to(root).as_posix() == item.name,
                        "Invalid archive member",
                    )
                    seen.add(path)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with reader.extractfile(item) as src, path.open("xb") as out:
                        shutil.copyfileobj(src, out)
            # Consume the checksum and final frames before accepting the stream.
            while proc.stdout.read(1024 * 1024):
                pass
            require(proc.wait() == 0, "Invalid compressed stream")
        finally:
            if proc.poll() is None:
                proc.kill()


@contextmanager
def unpack(package, dest):
    with tempfile.TemporaryDirectory() as tmp:
        with publishing(dest or Path(tmp) / "verify", [package]) as folder:
            extract(package, folder)
            yield folder


def verify(package, dest=None, root=None, expected=None):
    actual = digest(package)
    if expected:
        require(expected == actual, "Unexpected package digest")
    with unpack(package, dest) as folder:
        result = offline.verify(folder)
        if root:
            inputs = Inputs.packaged(folder / "inputs")
            with tempfile.TemporaryDirectory() as tmp:
                original = json.loads((folder / "reports/matrix.json").read_bytes())
                legacy = "output_quality" not in original
                rebuilt = build(root, inputs, legacy=legacy)
                if legacy:
                    # Recreate the sealed evaluator inventory from bytes, never import it.
                    src = folder / "source/src/vllm_hust_benchmark/bio_analysis"
                    rebuilt["evaluator"] = {
                        p.name: digest(p) for p in sorted(src.glob("*.py"))
                    }
                    require(
                        rebuilt["evaluator"] == original["evaluator"],
                        "Changed legacy evaluator",
                    )
                write_reports(Path(tmp), rebuilt)
                require(
                    hashes(Path(tmp)) == hashes(folder / "reports"),
                    "Rebuilt reports differ",
                )
        return result | dict(sha256=actual, numeric_replay=bool(root))
