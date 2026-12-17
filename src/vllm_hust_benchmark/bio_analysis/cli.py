"""Build, render and verify offline performance reports from sealed evidence."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import tarfile

from ..bio import configure_scientist
from ..bio_acquire import save
from ..bio_registry import read_document
from .delivery import publish, verify
from .evidence import member, publishing
from .matrix import Inputs, write_reports


def named(values):
    result = {}
    for value in values:
        key, sep, path = value.partition("=")
        if not sep or not key or not path or key in result:
            raise ValueError("Expected unique NAME=PATH")
        result[member(key)] = Path(path).expanduser().resolve(strict=True)
    return result


def parser():
    p = argparse.ArgumentParser(prog="bio-benchmark analytics", description=__doc__)
    commands = p.add_subparsers(required=True, dest="action")
    build = commands.add_parser(
        "build", help="Replay tensors and build an integrated report"
    )
    build.add_argument(
        "--campaign", type=Path, help="Completed bio-benchmark run directory"
    )
    build.add_argument(
        "--telemetry", type=Path, help="External JSONL sample log for a legacy campaign"
    )
    build.add_argument(
        "--study",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="Sealed calibration or scale experiment (repeatable)",
    )
    build.add_argument(
        "--affinity-proof",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="Legacy affinity proof for one named study",
    )
    build.add_argument("--history", type=Path, help="Output of history --with-traces")
    build.add_argument(
        "--package",
        action="store_true",
        help="Also write delivery.tar.zst and its digest",
    )
    build.add_argument(
        "--attach",
        action="append",
        default=[],
        metavar="NAME=FILE",
        help="Additional receipt for the package, never used as a score",
    )
    audit = commands.add_parser(
        "verify", help="Unpack safely, check digests and independently recompute clocks"
    )
    audit.add_argument("--package", required=True, type=Path)
    audit.add_argument("--sha256", help="Trusted expected package SHA-256")
    audit.add_argument(
        "--replay",
        action="store_true",
        help="Additionally replay current measurement tensors and compare every generated file",
    )
    render = commands.add_parser(
        "render",
        help="Regenerate views of an existing trusted matrix without measuring",
    )
    render.add_argument("--matrix", required=True, type=Path)
    controls = commands.add_parser(
        "controls", help="Run negative controls against a temporary calibration copy"
    )
    controls.add_argument("--experiment", required=True, type=Path)
    for command in (build, audit, render, controls):
        command.add_argument(
            "--output",
            required=command != audit,
            type=Path,
            help="New output directory (omit on verify to discard unpacked evidence)",
        )
        if command != render:
            command.add_argument(
                "--scientist-root",
                type=Path,
                default=os.environ.get("BENCHMARK_SCIENTIST_ROOT"),
            )
    return p


def execute(args):
    def scientist():
        if not args.scientist_root:
            raise ValueError(
                "Specify --scientist-root or BENCHMARK_SCIENTIST_ROOT for numerical replay"
            )
        return configure_scientist(args.scientist_root)

    if args.action == "verify":
        return verify(
            args.package.resolve(strict=True),
            args.output,
            scientist() if args.replay else None,
            args.sha256,
        )
    if args.action == "render":
        with publishing(args.output, [args.matrix]) as out:
            write_reports(out, read_document(args.matrix))
        return dict(rendered=True, numeric_replay=False)
    if args.action == "controls":
        from .controls import run

        with publishing(args.output, [args.experiment]) as out:
            result = run(scientist(), args.experiment.resolve())
            save(out / "controls.json", result)
        return result
    inputs = Inputs(
        args.campaign,
        args.telemetry,
        args.history,
        named(args.study),
        named(args.affinity_proof),
    )
    inputs.paths()
    if args.attach and not args.package:
        raise ValueError("--attach requires --package")
    return publish(
        scientist() if args.campaign or args.study else None,
        inputs,
        args.output,
        args.package,
        named(args.attach),
    )


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        print(json.dumps(execute(args), ensure_ascii=False, allow_nan=False, indent=2))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RuntimeError,
        ImportError,
        subprocess.CalledProcessError,
        tarfile.TarError,
    ) as exc:
        raise SystemExit(f"bio-benchmark analytics: {exc}") from exc
