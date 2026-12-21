"""Read a local Studio plan directory against the frozen full catalog without importing its builders."""

import argparse
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
import sys

from .studio_catalog import unique
from .studio_project_defaults import _verify_registered

PIN = "da011d0dc8ff39c85b5a5862a3cc87175d063253c3cc483518a9c927283a031c"


def verify(config_id, folder):
    raw = (
        files("llm_serving_workloads.studio")
        .joinpath("workload-manifests-v1.json")
        .read_bytes()
    )
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("Unsupported Studio catalog")
    entries = json.loads(raw, object_pairs_hook=unique)
    if config_id not in entries:
        raise ValueError("Unregistered config_id")
    digest, count = entries[config_id][:2]
    receipt = _verify_registered(config_id, folder, digest)
    if receipt["verified_files"] != count:
        raise ValueError("File count mismatch")
    return receipt


def inspect_groups(config_id, folder):
    """Inspect pinned plans only. No execution, conversion or scoring."""
    from .studio_plan import read, decode, require, LIMIT
    from .studio_plan_records import inspect as inspect_records

    root = Path(folder).absolute()
    receipt = verify(config_id, root)
    raw = read(root / "manifest.json", 1024 * 1024)
    require(sha256(raw).hexdigest() == receipt["manifest_sha256"])
    manifest = decode(raw)
    mode = manifest["spec"]["mode"]
    files = manifest["files_sha256"]
    plans = {
        k: v
        for k, v in files.items()
        if k.endswith((".agent.json", ".jsonl")) and not k.endswith(".requests.jsonl")
    }
    groups = {}
    if plans:
        facts = inspect_records(root, receipt["manifest_sha256"], plans)
        for name, values in facts.items():
            groups[name] = dict(
                kind="structured_plan",
                facts={k: v for k, v in values.items() if type(v) in (int, float)},
            )
    for name, pin in files.items():
        if not name.endswith(".requests.jsonl"):
            continue
        require(Path(name).name == name)
        body = read(root / name, LIMIT)
        require(sha256(body).hexdigest() == pin)
        rows = [decode(line) for line in body.splitlines()]
        if mode == "cold_pair":
            from .studio_plan_records import analyze

            require(
                rows
                and all(
                    type(row) is list
                    and len(row) == 4
                    and all(type(v) is int and v >= 0 for v in row[:3])
                    and row[2] > 0
                    and type(row[3]) is list
                    for row in rows
                )
            )
            require(len(set(row[1] for row in rows)) == len(rows))
            groups[name] = dict(
                kind="prefix_chain",
                rows=len(rows),
                facts=analyze(mode, rows, manifest["spec"]),
            )
            continue
        require(rows and all(type(row) is dict for row in rows))
        record = dict(kind="pinned_request_file", rows=len(rows))
        if mode in {"visual_control_pair", "vision_pair"}:
            from .studio_decisions import restricted

            detail = restricted(root, manifest, rows)
            require(detail and detail["scope"] in ("vision_grid", "vision_unrendered"))
            record.update(kind=detail["scope"])
        if mode in {"sentence_pair", "query_pair"}:
            sizes = []
            for row in rows:
                ids = row["input_ids"]
                require(
                    type(ids) is list
                    and ids
                    and all(type(i) is int and i >= 0 for i in ids)
                )
                sizes.append(len(ids))
            record.update(kind="tokenized_inputs", total_tokens=sum(sizes))
        if mode == "constraint_pair":
            require(
                all(
                    any(key in row for key in ("schema", "schema_text", "function"))
                    for row in rows
                )
            )
            record.update(kind="constraints")
        groups[name] = record
    require(groups)
    return dict(
        schema="studio-material-inspection/1",
        config_id=config_id,
        mode=mode,
        manifest_sha256=receipt["manifest_sha256"],
        groups=groups,
        executed=False,
        scored=False,
        ranking_eligible=False,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("config_id")
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--inspect-groups",
        action="store_true",
        help="Read group structure and counters locally without execution",
    )
    args = p.parse_args()
    try:
        inspect = inspect_groups if args.inspect_groups else verify
        print(json.dumps(inspect(args.config_id, args.folder), allow_nan=False))
    except (ImportError, OSError, KeyError, ValueError):
        sys.exit(
            "Verification failed. Check the installed version, pinned configuration and exact file inventory."
        )


if __name__ == "__main__":
    main()
