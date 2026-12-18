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


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("config_id")
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    try:
        print(json.dumps(verify(args.config_id, args.folder), allow_nan=False))
    except (ImportError, OSError, KeyError, ValueError):
        sys.exit(
            "Verification failed. Check the installed version, pinned configuration and exact file inventory."
        )


if __name__ == "__main__":
    main()
