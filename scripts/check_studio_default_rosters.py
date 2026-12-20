"""Reconstruct the approved text plan index from local default request files without execution."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

from vllm_hust_benchmark.studio_decisions import inspect_group, input_binding
from vllm_hust_benchmark.studio_plan import canonical, decode, read, require, LIMIT

MANIFESTS = "da011d0dc8ff39c85b5a5862a3cc87175d063253c3cc483518a9c927283a031c"
DISTRIBUTIONS = "b74f184acf2884a88b1bba9c839af38c9a959dec3bdc352923db665e633cf911"
ROSTERS = "88013bb89b12861dd7d41a0a7859f3d522a92794377a20791c53b718db66d106"


def frozen(path, pin):
    raw = read(path, LIMIT)
    require(sha256(raw).hexdigest() == pin)
    return raw


def rebuild(studio, root):
    packages = decode(frozen(studio / "workload-manifests-v1.json", MANIFESTS))
    data = decode(
        frozen(studio / "web/workload-data.js", DISTRIBUTIONS)
        .removeprefix(b"Studio.workloadData=")
        .removesuffix(b";\n")
    )
    counts = Counter()
    records = []
    bindings = {}
    for cid, (manifest, *_) in sorted(packages.items()):
        groups = [data["groups"][i] for i in data["lookup"][manifest]]
        seen = Counter(g["sha"] for g in groups)
        for g in groups:
            if not g["file"].endswith(".requests.jsonl"):
                counts["other_file"] += 1
                continue
            if seen[g["sha"]] != 1:
                counts["ambiguous"] += 1
                continue
            receipt, work = inspect_group(root / cid, cid, manifest, g["sha"])
            require(receipt["rows"] == g["physical"])
            if work is None:
                counts[receipt["scope"]] += 1
                continue
            if manifest not in bindings:
                bindings[manifest] = input_binding(
                    decode(frozen(root / cid / "manifest.json", manifest))
                )
            records.append([cid, g["sha"], work["plan_sha256"], g["physical"]])
    return sorted(records), counts, bindings


def validate(records, expected):
    raw = canonical(records)
    require(sha256(raw).hexdigest() == expected)
    require(len({(cid, group) for cid, group, _, _ in records}) == len(records))
    return raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studio", type=Path)
    parser.add_argument("packages", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bindings", type=Path)
    args = parser.parse_args()
    args.studio, args.packages = args.studio.resolve(), args.packages.resolve()
    rows, skipped, bindings = rebuild(args.studio, args.packages)
    raw = validate(rows, ROSTERS)
    if args.output:
        with args.output.open("xb") as stream:
            stream.write(raw)
    else:
        require(raw == frozen(args.studio / "default-rosters-v1.json", ROSTERS))
    if args.bindings:
        with args.bindings.open("xb") as stream:
            stream.write(canonical(bindings))
    elif not args.output:
        require(
            canonical(bindings)
            == read(args.studio / "default-input-bindings-v1.json", LIMIT)
        )
    print(
        json.dumps(
            dict(
                configs=len({r[0] for r in rows}),
                groups=len(rows),
                rows=sum(r[3] for r in rows),
                unique_plans=len({r[2] for r in rows}),
                skipped=skipped,
                sha256=ROSTERS,
            )
        )
    )
