"""Command line front end for bounded diagnostic experiments."""

import argparse
from pathlib import Path
import json
import sys
from ..bio_service.common import load, save
from ..bio_catalog import fingerprint
from .plan import layout, freeze, PATHS


def main(argv):
    parser = argparse.ArgumentParser(prog="bio-benchmark diagnose")
    sub = parser.add_subparsers(dest="op", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--profile", choices=["full", "pressure"], default="full")
    p.add_argument("--route", choices=PATHS, required=True)
    for k in ("assets", "model", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    for k in ["client", "sensor"]:
        p.add_argument("--" + k, type=int, required=True)
    p.add_argument("--service", type=int, nargs="+", required=True)
    p = sub.add_parser("capture")
    for k in ["plan", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    for k in ["pin", "operator", "reason"]:
        p.add_argument("--" + k, required=True)
    p = sub.add_parser("report")
    for k in ["run", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    for k in ["pin", "sha256"]:
        p.add_argument("--" + k, required=True)
    p.add_argument("--strict", action="store_true")
    a = parser.parse_args(argv)
    try:
        if a.op == "freeze":
            plan = freeze(
                a.route,
                a.assets.resolve(),
                a.model.resolve(),
                layout(a.client, a.service, a.sensor),
                a.profile,
            )
            save(a.output, plan)
            value = dict(pin=fingerprint(plan))
        elif a.op == "capture":
            from .capture import run

            value = run(a.output.resolve(), load(a.plan), a.pin, a.operator, a.reason)
        else:
            from .report import publish

            value = publish(a.run.resolve(), a.pin, a.sha256, a.output.resolve())
        print(json.dumps(value, indent=2, allow_nan=False))
        return int(a.op == "report" and a.strict and value["status"] != "passed")
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        print(f"diagnose: {exc}", file=sys.stderr)
        return 2
