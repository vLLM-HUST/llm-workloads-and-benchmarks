"""Freeze, exercise or replay a public text embeddings endpoint."""

import argparse
import asyncio
import json
from pathlib import Path
import sys

from ..bio_delivery.cli import encode, read_file, seal
from ..bio_delivery.contract import Invalid, require
from ..bio_io import publishing
from .collect import collect
from .replay import rebuild
from .workload import digest, freeze


def read_archive(root, expected):
    require(root.is_dir() and not root.is_symlink(), "invalid_directory")
    index = read_file(root / "seal.json")
    require(digest(index) == expected, "seal_digest")
    originals = {
        key: read_file(root / key) for key in ("workload.json", "capture.json")
    }
    stats, reports = rebuild(originals["workload.json"], originals["capture.json"])
    require(
        {p.name for p in root.iterdir()}
        == set(originals) | set(reports) | {"seal.json"},
        "archive_members",
    )
    return index, originals, stats, reports


def publish(stage, contents):
    index = seal(contents)
    for key, body in (contents | {"seal.json": index}).items():
        (stage / key).write_bytes(body)
    return digest(index)


def reanalyze(root, expected, output):
    """Authenticate the original archive, keeping its derived reports separate."""
    index, originals, stats, reports = read_archive(root, expected)
    stored = {key: read_file(root / key) for key in reports}
    require(seal(originals | stored) == index, "file_digest")
    with publishing(output, (root,)) as stage:
        fresh = publish(stage, originals | reports)
    return dict(
        source_seal_sha256=expected,
        seal_sha256=fresh,
        diagnostics=stats,
        changed=sorted(k for k, v in reports.items() if stored[k] != v),
    )


def verify(root, expected):
    index, originals, stats, reports = read_archive(root, expected)
    require(seal(originals | reports) == index, "replay_mismatch")
    require(
        all(read_file(root / key) == raw for key, raw in reports.items()),
        "modified_report",
    )
    return dict(seal_sha256=expected, replay="identical", diagnostics=stats)


def run(args, plan, payloads):
    raw = encode(plan)
    require(digest(raw) == args.sha256, "plan_digest")
    with publishing(args.output, (args.input,)) as stage:
        data = asyncio.run(
            collect(plan, payloads, args.observe, args.base_url, args.key_env)
        )
        data.update(plan_sha256=args.sha256)
        capture = encode(data)
        stats, reports = rebuild(raw, capture)
        contents = {"workload.json": raw, "capture.json": capture} | reports
        fresh = publish(stage, contents)
    return dict(seal_sha256=fresh, diagnostics=stats)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="bio-benchmark embeddings", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("freeze", "Validate and print workload digest"),
        ("idle", "Exercise scheduler only"),
        ("run", "Measure an authorized endpoint"),
        ("verify", "Recompute from sealed client evidence"),
        ("reanalyze", "Rebuild earlier observations into a new archive"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("input", type=Path)
        if name != "freeze":
            cmd.add_argument("--sha256", required=True)
        if name in ("run", "idle", "reanalyze"):
            cmd.add_argument("--output", required=True, type=Path)
        if name in ("run", "idle"):
            cmd.add_argument(
                "--observe", action="store_true", help="Sample event-loop lag"
            )
            cmd.set_defaults(base_url=None, key_env=None)
        if name == "run":
            cmd.add_argument("--base-url", required=True, help="API root including /v1")
            cmd.add_argument(
                "--key-env", required=True, help="Environment variable name only"
            )
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            result = verify(args.input, args.sha256)
        elif args.command == "reanalyze":
            result = reanalyze(args.input, args.sha256, args.output)
        else:
            plan, payloads = freeze(read_file(args.input))
            if args.command == "freeze":
                print(digest(encode(plan)))
                return
            result = run(args, plan, payloads)
        print(json.dumps(result, sort_keys=True))
    except (Invalid, OSError, ValueError) as exc:
        print(
            json.dumps(
                {
                    "error": str(exc)
                    if isinstance(exc, Invalid)
                    else "input_or_output_error"
                }
            ),
            file=sys.stderr,
        )
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
