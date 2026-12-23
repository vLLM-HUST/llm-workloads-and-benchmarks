"""CLI for the finite trusted runner. It never configures external triggers."""

import argparse
import json
from pathlib import Path
import sys

from ..bio_registry import read_document as read
from ..bio_service.common import save
from .plan import approve, checked_path, lookup, register
from .queue import slot_dir, tick, watch
from .runner import clear


def parser():
    p = argparse.ArgumentParser(prog="bio-benchmark continuous", description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name in (
        "register",
        "approve",
        "watch",
        "dispatch",
        "cancel",
        "clear",
        "report",
        "baseline",
    ):
        cmd = sub.add_parser(name)
        cmd.add_argument("--queue", required=True, type=Path)
        if name == "register":
            cmd.add_argument("--workspace", required=True, type=Path)
            cmd.add_argument("--spec", required=True, type=Path)
        elif name == "report":
            cmd.add_argument("--output", required=True, type=Path)
            cmd.add_argument("--at-ns", type=int)
        elif name == "baseline":
            cmd.add_argument("--proposal", type=Path, required=True)
            cmd.add_argument("--sha256", required=True)
        else:
            cmd.add_argument("--pin", required=True)
        if name in ("approve", "clear", "cancel", "baseline"):
            cmd.add_argument("--operator", required=True)
            cmd.add_argument("--reason", required=True)
        if name == "approve":
            cmd.add_argument("--commit", required=True)
        if name in ("dispatch", "cancel"):
            cmd.add_argument("--slot", type=int, required=True)
        if name == "dispatch":
            cmd.add_argument("--resume", action="store_true")
        if name in ("clear", "cancel"):
            cmd.add_argument("--token", required=True)
    return p


def run(a):
    q = a.queue.resolve()
    if a.action == "register":
        return {"pin": register(q, read(a.spec), a.workspace)}
    if a.action == "approve":
        return approve(q, a.pin, a.operator, a.reason, a.commit)
    if a.action == "watch":
        return watch(q, a.pin)
    if a.action == "dispatch":
        return tick(q, a.pin, a.slot, a.resume)
    if a.action == "report":
        from .report import publish

        return publish(q, a.output.resolve(), a.at_ns)
    if a.action == "baseline":
        from .baseline import change

        return change(q, a.proposal, a.sha256, a.operator, a.reason)
    plan = lookup(q, a.pin)
    if a.action == "clear":
        return clear(plan["binding"], a.token, a.operator, a.reason)
    import re
    from ..bio_acquire import require

    require(
        re.fullmatch("[0-9a-f]{32}", a.token)
        and a.operator.strip()
        and a.reason.strip(),
        "Invalid cancellation",
    )
    attempts = list(
        slot_dir(checked_path(q, a.pin), a.slot).glob("run-*/group-" + a.token)
    )
    require(
        len(attempts) == 1 and not (attempts[0] / "result.json").exists(),
        "Attempt not active",
    )
    save(attempts[0].with_suffix(".cancel"), dict(operator=a.operator, reason=a.reason))
    return {"cancel_requested": a.token}


def main(argv):
    args = parser().parse_args(argv)
    try:
        result = run(args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
        return int(result.get("passed") is False)
    except (ValueError, RuntimeError, OSError, TypeError, KeyError, IndexError) as exc:
        print(f"continuous: {exc}", file=sys.stderr)
        return 2
