#!/usr/bin/env python3
"""Validate the external workload constructor registry.

The registry is consumed as a fail-closed contract: this script wires
``load_registry`` into CI so a stale, incomplete or schema-invalid registry
fails the build instead of being validated only on demand.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from vllm_hust_benchmark.workload_constructor_registry import (  # noqa: E402
    REGISTRY_PATH,
    load_registry,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry",
        type=Path,
        default=REGISTRY_PATH,
        help=f"Path to the workload constructor registry JSON (default: {REGISTRY_PATH})",
    )
    args = parser.parse_args()

    registry_path: Path = args.registry
    if not registry_path.is_file():
        print(
            f"ERROR: workload constructor registry not found: {registry_path}",
            file=sys.stderr,
        )
        return 2

    try:
        load_registry(registry_path)
    except ValueError as exc:
        print(
            f"ERROR: workload constructor registry validation failed: {exc}",
            file=sys.stderr,
        )
        return 1
    except OSError as exc:
        print(
            f"ERROR: workload constructor registry could not be loaded: {exc}",
            file=sys.stderr,
        )
        return 1

    print(f"OK: workload constructor registry validated: {registry_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
