"""Verify the project's five dataset identities and published inputs against a fixed Git tree."""

from pathlib import Path
import subprocess
from hashlib import sha1, sha256
import json
from vllm_hust_benchmark.dataset_validation import validate_publication

REV = "bd50b07b39d4f5e836348f4f5f1e9c2a9e548ced"
PROGRAM = "leaderboard-data/dataset-validation"
HLE = "reports/hle-native018-completed-20261026"
FS = "reports/frontierscience-native018-paired-20261025"
SWE = "reports/swe-bench-pro-real-agent-threeway128-1h-20261022-r2/data"
FILES = {
    "program": PROGRAM + "/dataset_program_v1.json",
    "design": "reports/dla-five-dataset-applicability-20261020/applicability.json",
    "mmlu": "reports/mmlu-pro-qwen35-b0-precheck-20261012/results/per-case-outcomes.csv.gz",
    "gold": HLE + "/b0-gold-per-case.csv",
    "revision": HLE + "/b0-revision-per-case.csv",
    "b0": FS + "/b0-per-case.csv",
    "b1": FS + "/paired-b1-per-case.csv",
    "swe": SWE + "/normal-client-returns.csv.gz",
    "windows": SWE + "/summary.csv.gz",
    "agent": "reports/swe-native018-single-agent-20261026/summary.json",
    "terminal": "reports/pyramidkv-terminal-source-audit-20261009/summary.json",
    "diagnostic": "docs/terminal-arm64-acceptance/self-service-20261031.json",
}
ORDER = (
    "mmlu-pro",
    "hle-verified",
    "frontierscience",
    "swe-bench-pro",
    "terminal-bench-2.1",
)


INVENTORY = {
    f"terminal_{i}": f"reports/pyramidkv-terminal-source-audit-20261009/inventory-{i:02}.json.gz"
    for i in range(1, 5)
}


def verify(root, *, inventory=False):
    files = {**FILES, **(INVENTORY if inventory else {})}
    repo = Path(__file__).resolve().parents[1]
    args = [
        "git",
        "-C",
        str(repo),
        "ls-tree",
        "-r",
        REV,
        "--",
        PROGRAM,
        *files.values(),
    ]
    expected = {
        r.split("\t")[1]: r.split()[2]
        for r in subprocess.check_output(args, text=True).splitlines()
    }
    if not set(files.values()) <= expected.keys():
        raise ValueError("Missing upstream file")
    blobs = {}
    for path, oid in expected.items():
        raw = (root / path).read_bytes()
        if sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != oid:
            raise ValueError("Publication differs from Git object: " + path)
        blobs[path] = raw
    validate_publication(root / PROGRAM)
    program = {
        x["id"]: x for x in json.loads(blobs[FILES["program"]])["primary_datasets"]
    }
    design = {
        x["id"]: x["dataset_revision"]
        for x in json.loads(blobs[FILES["design"]])["datasets"]
    }
    if set(ORDER) != program.keys() or design.keys() != program.keys():
        raise ValueError("Wrong primary set")
    return dict(
        revision=REV,
        files={
            k: dict(path=v, sha256=sha256(blobs[v]).hexdigest())
            for k, v in files.items()
        },
        sources={
            k: dict(
                label=program[k]["label"],
                url=program[k]["source_url"],
                metric=program[k]["primary_metric_zh"],
                audit_revision=design[k],
            )
            for k in ORDER
        },
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--inventory", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            verify(args.root, inventory=args.inventory), ensure_ascii=False, indent=2
        )
    )
