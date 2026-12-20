"""Recheck a clean, unbound source tree and the sanitized R4p evidence."""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        h, name = line.split("  ", 1)
        require(Path(name).name == name and sha(HERE / name) == h, "evidence checksum")
    root = args.checkout.resolve()
    report = json.loads((HERE / "archive-audit.json").read_bytes())
    sources = {
        p.relative_to(root).as_posix(): sha(p)
        for p in (root / "src/vllm_hust_ext").rglob("*.py")
    }
    require(sources == report["manager_unbound"], "unbound Manager sources differ")
    require(
        sha(root / "tools/h4_native_scan/scan.c") == report["scanner_source"],
        "scanner input differs",
    )
    for name, digest in json.loads((HERE / "delivery.json").read_bytes())[
        "files"
    ].items():
        require(sha(root / name) == digest, "delivery file differs: " + name)
    for name, expected in (
        ("regression.log", "514 passed, 1 skipped, 5 subtests passed"),
        ("bound.log", "204 passed"),
    ):
        require(expected in (HERE / name).read_text(), "test summary differs")
    print("Public evidence verified. Unbound Python modules:", len(sources))
    if args.archive:
        import sys

        require(sys.version_info[:2] == (3, 12) and __debug__, "need CPython 3.12")
        sys.path.insert(0, str(HERE))
        from audit_archive import audit

        result = audit(args.archive, root)
        for key in report.keys() - {"python"}:
            require(result[key] == report[key], "private comparison differs: " + key)
        print(
            "Private archive checked. Recompiled caches:",
            result["byte_exact_recompilations"],
        )


if __name__ == "__main__":
    main()
