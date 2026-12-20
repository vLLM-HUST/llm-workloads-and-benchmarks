"""Verify a pinned Studio catalog offline. This operation cannot run a workload."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path

PIN = "81a2abd81243f7e5bde1ac8b2cc87696afa2321c464ea0c93e41dfbeb6dace1a"


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def read_catalog(raw):
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("Unexpected catalog digest")
    data = json.loads(raw, object_pairs_hook=unique)
    if data["schema"] != "studio-defaults/v1" or data["release"] != "1324":
        raise ValueError("Unsupported catalog")
    manifests = set()
    aliases = set()
    sources = set()
    for key, case in data["cases"].items():
        if not all(re.fullmatch("[0-9a-f]{64}", x) for x in (key, case["manifest"])):
            raise ValueError("Invalid identity")
        if case["manifest"] in manifests or not case["bindings"]:
            raise ValueError("Repeated manifest or missing binding")
        manifests.add(case["manifest"])
        for group, name, ids in case["bindings"]:
            if (group, name) in aliases or not ids:
                raise ValueError("Ambiguous alias or missing source")
            aliases.add((group, name))
            sources.update(ids)
    return data, dict(
        configs=len(manifests),
        bindings=len(aliases),
        sources=len(sources),
        uses=len({group for group, _ in aliases}),
    )


def resolve(data, spec):
    raw = json.dumps(
        spec, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    key = sha256(raw).hexdigest()
    if key not in data["cases"]:
        raise ValueError("Unregistered configuration")
    return {"config_id": key, **data["cases"][key]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    try:
        with args.catalog.open("rb") as stream:
            data, result = read_catalog(stream.read(2**20))
            if stream.read(1):
                raise ValueError("Oversized catalog")
        if args.config:
            with args.config.open("rb") as stream:
                raw = stream.read(65537)
            if len(raw) > 65536:
                raise ValueError("Oversized configuration")
            result = resolve(data, json.loads(raw, object_pairs_hook=unique))
    except (OSError, ValueError, RecursionError):
        parser.error("Invalid catalog or unregistered configuration")
    print(json.dumps({"stage": "identity_only", "index": data["index"], **result}))


if __name__ == "__main__":
    main()
