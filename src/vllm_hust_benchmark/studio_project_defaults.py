"""Read back only project default directories with a pinned manifest and exact inventory."""

import argparse
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path

from .studio_catalog import unique

PIN = "677c715fe499e31c23f9c9d5af7d14fd753c0f83fff542eb33d84463443127b7"


def check(ok):
    if not ok:
        raise ValueError("Project default directory or configuration mismatch")


def _studio_resources():
    try:
        return files("llm_serving_workloads.studio")
    except ModuleNotFoundError as exc:
        raise ValueError(
            "Install Workload Studio for the registered workload resources"
        ) from exc


def registry():
    raw = _studio_resources().joinpath("project-defaults-v1.json").read_bytes()
    check(sha256(raw).hexdigest() == PIN)
    return json.loads(raw, object_pairs_hook=unique)["cases"]


def digest(path):
    check(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size <= 64 * 1024 * 1024
    )
    return sha256(path.read_bytes()).hexdigest()


def verify(config_id, folder):
    cases = registry()
    check(config_id in cases)
    return _verify_registered(config_id, folder, cases[config_id]["manifest"])


def _verify_registered(config_id, folder, expected_manifest):
    root = Path(folder).absolute()
    check(root.is_dir() and root.resolve() == root)
    path = root / "manifest.json"
    check(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 1024 * 1024
    )
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == expected_manifest)
    manifest = json.loads(raw, object_pairs_hook=unique)
    expected = manifest["files_sha256"]
    allowed = {"manifest.json", *expected}
    if "study_sha256" in manifest:
        check("study.json" not in expected)
        allowed.add("study.json")
    dirs = {str(p) for f in allowed for p in Path(f).parents if str(p) != "."}
    if manifest.get("schema") in {
        "studio-trace-material/1",
        "studio-construction/v0.1",
    }:
        # These builders create an empty media directory even for text-only plans.
        dirs.add("media")
    found = set()
    for p in root.rglob("*"):
        name = p.relative_to(root).as_posix()
        check(not p.is_symlink() and p.resolve() == p)
        if p.is_dir():
            check(name in dirs)
        else:
            check(name in allowed)
            found.add(name)
    check(found == allowed)
    if "study_sha256" in manifest:
        check(digest(root / "study.json") == manifest["study_sha256"])
    for name, pin in expected.items():
        check(digest(root / name) == pin)
    return dict(
        config_id=config_id,
        manifest_sha256=expected_manifest,
        verified_files=len(expected),
        requests=sum(k.endswith(".requests.jsonl") for k in expected),
        plans=sum(k.endswith(".plan.jsonl") for k in expected),
        media=sum(k.startswith("media/") for k in expected),
        scope="exact_registered_files",
        executed=False,
        scored=False,
    )


def plan_size(config_id, directory):
    result = verify(config_id, directory)
    root = Path(directory)
    files = [p for p in root.rglob("*") if p.is_file()]
    check(len(files) == result["verified_files"] + 1)
    return dict(
        manifest_sha256=result["manifest_sha256"],
        files=len(files),
        plan_bytes=sum(p.stat().st_size for p in files),
        jsonl_rows=sum(
            len(p.read_bytes().splitlines()) for p in files if p.suffix == ".jsonl"
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_id")
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--size",
        action="store_true",
        help="Report verified artifact bytes including the manifest",
    )
    args = parser.parse_args()
    print(
        json.dumps((plan_size if args.size else verify)(args.config_id, args.directory))
    )
