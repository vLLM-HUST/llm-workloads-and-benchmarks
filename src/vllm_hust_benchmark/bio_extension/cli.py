"""Register, run and independently replay versioned extensions."""

import argparse
import json
from pathlib import Path
import sys
from ..bio_service.common import load
from .reference import prepare, validate, TEMPLATE
from .offline import replay


def main(argv):
    cli = argparse.ArgumentParser(prog="bio-benchmark extension")
    sub = cli.add_subparsers(dest="operation", required=True)
    sub.add_parser("template")
    new = sub.add_parser("prepare")
    for key in ("scientist", "task", "workspace"):
        new.add_argument("--" + key, required=True, type=Path)
    audit = sub.add_parser("offline")
    audit.add_argument("--run", required=True, type=Path)
    frozen = sub.add_parser("freeze")
    frozen.add_argument("--route", required=True, choices=["/embed", "/generate"])
    for key in ("assets", "model", "output"):
        frozen.add_argument("--" + key, required=True, type=Path)
    run = sub.add_parser("capture")
    for key in ("plan", "output"):
        run.add_argument("--" + key, required=True, type=Path)
    for key in ("pin", "operator", "reason"):
        run.add_argument("--" + key, required=True)
    a = cli.parse_args(argv)
    try:
        if a.operation == "template":
            data = load(TEMPLATE)
        elif a.operation == "prepare":
            task = validate(load(a.task))
            data = prepare(
                a.scientist.resolve(),
                task,
                a.workspace.resolve() / "text" / task["name"],
            )
        elif a.operation == "freeze":
            from .traffic import freeze
            from ..bio_service.common import save
            from ..bio_catalog import fingerprint

            plan = freeze(a.route, a.assets.resolve(), a.model.resolve())
            save(a.output, plan)
            data = dict(pin=fingerprint(plan))
        elif a.operation == "capture":
            from .traffic import capture

            data = capture(
                a.output.resolve(), load(a.plan), a.pin, a.operator, a.reason
            )
        else:
            data = replay(a.run)
        print(json.dumps(data, allow_nan=False, indent=2))
        return 0
    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError) as e:
        print(f"extension: {e}", file=sys.stderr)
        return 2
