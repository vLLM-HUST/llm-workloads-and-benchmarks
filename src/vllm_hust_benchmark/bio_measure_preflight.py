"""Checks for the supported offline paths and the frozen R3 acceptance replay."""

from importlib import metadata, util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from .bio import BENCHMARK_ROOT
from .bio_acquire import require
from .bio_catalog import digest
from .bio_measure_capture import REVISIONS, git_head
from .bio_measure_env import doctor, identity, inspect_files, environment_paths
from .bio_registry import read_document as read

# Original third-stage registration, independent of mutable local file contents.
REGISTERED = {
    "P00698.fasta": "a2919b66501aec6b03bc821537e24eee649e3a7d7c9a854588f2338c992e0bb4",
    "P69905.fasta": "aecc3cb75f840f242f6b4489d501384d0c50cf0d61a8dab5a1dab81a80aa4bae",
    "P0A8V2.fasta": "6d59908b8d59da666aa90ca78e8c57ff1bcf7e88a7a6f836ac54b1bff7289e56",
    "ecoli23s.fasta": "c1523adebda92878382ea15fef2b7f9c913d9adb110afc358e3f728b5764fe2f",
}
R3_ARCHIVE = "4e9c6705563894cbe5e1180753e7038d487fea7f85606a845a9b5494e1e1f965"
PHASE3 = {".local/acceptance/data/" + k: v for k, v in REGISTERED.items()}
TENSOR_LOCK = {
    "numpy": "1.26.4",
    "safetensors": "0.8.0",
    "jsonschema": "4.26.0",
    "attrs": "24.2.0",
    "jsonschema-specifications": "2025.9.1",
    "referencing": "0.37.0",
    "rpds-py": "2026.6.3",
    "typing-extensions": "4.16.0",
}


def locked(path, sha, profile, phase3):
    require(bool(path) == bool(sha), "Supply a lock file and its SHA-256 together")
    if not path:
        return None
    require(digest(path) == sha, "Environment lock checksum mismatch")
    doc = read(path)
    names = environment_paths() if profile == "device" else PHASE3 if phase3 else ()
    require(
        doc["schema"] == "bio.measure.environment.v1"
        and doc["passed"] is True
        and doc["profile"] == profile
        and set(doc["files"]) == set(names)
        and all(isinstance(v, str) and len(v) == 64 for v in doc["files"].values()),
        "Invalid or incomplete environment lock",
    )
    return doc


def checkout(path, issues, revision=None):
    try:
        top = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if Path(top).resolve() == path.resolve():
            head = git_head(path)
            if revision is None or revision == head:
                return head
    except (OSError, subprocess.CalledProcessError):
        pass
    issues.append(dict(code="invalid_checkout", path=str(path), expected=revision))
    return None


def preflight(profile, base=None, lock=None, phase3=False):
    require(
        not phase3 or (profile == "tensor" and base is not None),
        "Third-stage replay requires tensor and --base SCIENTIST",
    )
    require(
        base is not None or profile != "device", "Specify --base WORKSPACE for device"
    )
    result = doctor(profile, base, lock)
    issues = result["issues"]
    commands = {
        "archive": ["zstd"],
        "tensor": ["zstd"],
        "device": ["git", "npu-smi", "taskset", "bash"],
    }[profile]
    for name in commands:
        if not shutil.which(name):
            issues.append(dict(code="missing_executable", name=name))
    if phase3:
        if lock:
            require(lock["files"] == PHASE3, "Wrong phase 3 registrations")
        else:
            data = inspect_files(base, PHASE3)
            issues.extend(data["issues"])
            result["files"] = data["files"]
        if not (base / "experiments/benchmark/representative/__main__.py").is_file():
            issues.append(dict(code="missing_driver", path=str(base)))
        for name, target in TENSOR_LOCK.items():
            if name in ("numpy", "safetensors"):
                actual = result["versions"][name]
                if not actual:
                    continue
            else:
                try:
                    actual = metadata.version(name)
                except metadata.PackageNotFoundError:
                    actual = None
                result["versions"][name] = actual
            if actual != target:
                issues.append(
                    dict(
                        code="version_drift" if actual else "missing_library",
                        name=name,
                        expected=target,
                        actual=actual,
                    )
                )
    if profile == "device":
        # vLLM 0.23 imports the backend opportunistically. A positive
        # import spec would make the recorded non-video profile ambiguous.
        if util.find_spec("cv2") is not None:
            issues.append(dict(code="unexpected_video_backend", name="cv2"))
        result["benchmark_revision"] = checkout(BENCHMARK_ROOT, issues)
        if (
            lock
            and "benchmark_revision" in lock
            and result["benchmark_revision"] != lock["benchmark_revision"]
        ):
            issues.append(dict(code="benchmark_revision_drift"))
        for arm, revision in REVISIONS.items():
            src = base / arm / "scientist"
            checkout(src, issues, revision)
            for rel in (
                ".local/acceptance/data/P0A8V2.fasta",
                *[
                    f".local/models/{model}/{name}"
                    for model in ("esm2-150m-tasks", "scgpt-vllm")
                    for name in ("config.json", "model.safetensors")
                ],
            ):
                p = src / rel
                if not p.is_file() or p.stat().st_size == 0:
                    issues.append(dict(code="missing_asset", file=str(p)))
                elif rel in PHASE3 and digest(p) != PHASE3[rel]:
                    issues.append(dict(code="checksum_mismatch", file=str(p)))
            for package in ("core/vllm", "plugin/vllm_ascend", "scientist/runtime"):
                if not (base / arm / package).is_dir():
                    issues.append(dict(code="missing_source", path=f"{arm}/{package}"))
    result["passed"] = not issues
    return result


def replay(archive):
    """Only execute the locally trusted R3 verifier, with its embedded prior checks."""
    require(digest(archive) == R3_ARCHIVE, "Unexpected R3 archive")
    with tempfile.TemporaryDirectory() as dst:
        with zipfile.ZipFile(archive) as z:
            z.extractall(dst)
        proc = subprocess.run(
            [sys.executable, "-I", str(Path(dst) / "verify.py")],
            cwd=dst,
            env={
                k: v
                for k, v in os.environ.items()
                if k not in ("PYTHONPATH", "PYTHONHOME", "BENCHMARK_SCIENTIST_ROOT")
            },
            check=True,
            stdout=subprocess.PIPE,
        )
        raw = json.loads(proc.stdout)
    require(raw["passed"] is True, "Replay failed")
    return dict(
        schema="bio.measure.replay.v1",
        host=identity(),
        archive=R3_ARCHIVE,
        stable=replay_fields(raw),
        raw=raw,
    )


def replay_fields(raw):
    # Keep the command order and exit status. Only durations and temporary paths can vary.
    return raw | {
        "commands": [
            {"program": Path(r["command"].split()[0]).name, "code": r["code"]}
            for r in raw["commands"]
        ]
    }
