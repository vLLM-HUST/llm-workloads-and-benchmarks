#!/usr/bin/env python3
"""Reconstruct a targeted opbase change from a local, pinned checkout. Offline."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
COMMITS = {
    "master": "fdff2eb78d9c96c8f40017f556548750cf22ffde",  # pragma: allowlist secret - public opbase commit
    "v9.1.0": "0e247b8c759c48ae42fda6c6f2bd5daab323be0f",  # pragma: allowlist secret - public opbase commit
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def render(original, spec):
    require(sha(original) == spec["original_sha256"], "Unexpected baseline")
    lines = original.decode("utf-8").splitlines(keepends=True)
    limit = len(lines)
    for edit in reversed(spec["edits"]):
        start, count = edit["offset"], edit["remove"]
        require(0 <= start <= start + count <= limit, "Invalid edit range")
        lines[start : start + count] = [s + "\n" for s in edit["insert"]]
        limit = start
    output = "".join(lines).encode("utf-8")
    require(sha(output) == spec["patched_sha256"], "Output digest mismatch")
    return output


def run(repo, write, tests_only):
    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", repo, *args],
            env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0"),
        )

    require(not git("rev-parse", "--show-prefix").strip(), "Pass the repository root")
    head = git("rev-parse", "HEAD").decode().strip()
    version = next((name for name, rev in COMMITS.items() if rev == head), None)
    require(version, "Expected one of the two commits in README.md")
    require(not tests_only or version == "master", "Added tests are for master only")
    spec = json.loads((HERE / "changes.json").read_bytes())[version]
    require(spec["commit"] == head, "Mismatched manifest")
    print(version, head)
    pending = []
    for name, entry in spec["files"].items():
        path = repo / name
        require(repo in path.parents and path.resolve() == path, "Invalid path")
        baseline = git("show", f"{head}:{name}")
        result = render(baseline, entry)
        current = path.read_bytes()
        clean = current.replace(b"\r\n", b"\n")
        require(clean in (baseline, result), "Local changes in " + name)
        if tests_only and not name.startswith("tests/"):
            require(clean == baseline, "Use a clean master checkout for --tests-only")
            continue
        if clean == result:
            print("verified", name, sha(result))
            continue
        if b"\r\n" in current:
            require(clean.replace(b"\n", b"\r\n") == current, "Mixed line endings")
            result = result.replace(b"\n", b"\r\n")
        pending.append((path, current, result))
        print("prepared", name, entry["patched_sha256"])
    if write:
        for path, expected, data in pending:
            require(path.read_bytes() == expected, "Checkout changed during validation")
            path.write_bytes(data)
            require(path.read_bytes() == data, "Write verification failed")
        print("updated files", len(pending))
    else:
        print("dry run, pending files", len(pending))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="local opbase checkout")
    parser.add_argument("--write", action="store_true", help="apply the verified edits")
    parser.add_argument(
        "--tests-only",
        action="store_true",
        help="add regression cases to unmodified master",
    )
    args = parser.parse_args()
    try:
        run(args.repo.resolve(strict=True), args.write, args.tests_only)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
