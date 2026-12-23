"""Command-line entry point for metrology and cross-host reproducibility."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .bio import BENCHMARK_ROOT
from .bio_acquire import require
from .bio_catalog import digest, fingerprint
from .bio_measure_capture import collect, freeze
from .bio_measure_env import PROFILES
from .bio_measure_preflight import locked, preflight, replay
from .bio_measure_report import emit
from .bio_measure_review import compare, review
from .bio_registry import read_document as read


def parser():
    p = argparse.ArgumentParser(
        prog="bio-benchmark measure",
        description="Offline metrology. No release authorization.",
    )
    cmd = p.add_subparsers(dest="action", required=True)

    def output(name, help):
        a = cmd.add_parser(name, help=help)
        a.add_argument("--output", type=Path, required=True, help="Fresh destination")
        return a

    doctor = output("doctor", "Check only the requested dependency profile")
    doctor.add_argument("profile", choices=PROFILES)
    doctor.add_argument("--base", type=Path)
    doctor.add_argument(
        "--phase3",
        action="store_true",
        help="Require original registered tensor replay inputs",
    )
    plan = output("plan", "Freeze a single-host measurement schedule")
    plan.add_argument("--base", required=True, type=Path)
    plan.add_argument("--scope", choices=["full", "replica"], required=True)
    plan.add_argument("--launcher", type=Path, required=True)
    for a in (doctor, plan):
        a.add_argument("--lock", type=Path)
        a.add_argument("--sha256", help="Trusted file digest of the environment lock")
    start = cmd.add_parser(
        "collect", help="Execute or resume an intact plan on this host"
    )
    start.add_argument("raw", type=Path)
    start.add_argument("--pin", required=True)
    inspect = output("review", "Recompute one host from sealed raw data")
    inspect.add_argument("raw", type=Path)
    inspect.add_argument("--pin", required=True)
    inspect.add_argument("--receipt", required=True)
    prior = output("replay", "Rebuild the pinned R3 acceptance archive")
    prior.add_argument("archive", type=Path)
    concordance = output(
        "compare", "Compare stable replay fields and independent samples"
    )
    for name in ("primary", "secondary"):
        concordance.add_argument(
            "--" + name,
            nargs=4,
            required=True,
            metavar=("RAW", "PLAN_PIN", "RECEIPT_PIN", "REPLAY_JSON"),
        )
    return p


def write_new(path, payload):
    require(not path.exists(), "Use a new output path")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print(digest(path))
    return 0


def run(a):
    if a.action in ("doctor", "plan"):
        profile = getattr(a, "profile", "device")
        phase3 = getattr(a, "phase3", False)
        lock = locked(a.lock, a.sha256, profile, phase3)
        check = preflight(profile, a.base, lock, phase3)
        if a.action == "doctor":
            write_new(a.output, check)
            return int(not check["passed"])
        require(check["passed"], json.dumps(check["issues"], ensure_ascii=False))
        freeze(a.base.resolve(), a.output.resolve(), a.scope, a.launcher.resolve())
    elif a.action == "collect":
        plan = read(a.raw / "plan.json")
        require(fingerprint(plan) == a.pin, "Wrong plan pin")
        check = preflight("device", Path(plan["workspace"]), plan["environment"])
        require(check["passed"], json.dumps(check["issues"], ensure_ascii=False))
        os.environ.update(
            M=str(BENCHMARK_ROOT),
            X=plan["workspace"],
            Q=str(Path(plan["launcher"]).parent),
        )
        collect(a.raw.resolve(), a.pin)
    elif a.action == "review":
        data = review(a.raw, a.pin, a.receipt)
        emit(data, a.raw, a.output)
        print(fingerprint(data))
    elif a.action == "replay":
        require(not a.output.exists(), "Use a new output path")
        return write_new(a.output, replay(a.archive))
    else:
        samples = []
        replays = []
        for path, pin, receipt, prior in (a.primary, a.secondary):
            samples.append(review(Path(path), pin, receipt))
            replays.append(read(Path(prior)))
        result = compare(*samples, *replays)
        write_new(a.output, result)
        return int(
            bool(result["stable_replay_differences"])
            or not all(result["physical_identity_distinct"].values())
        )
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return run(args)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"bio-benchmark measure: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
