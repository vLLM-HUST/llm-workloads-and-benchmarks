"""Calibrate, qualify, collect and replay paired offline core experiments."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .bio_acquire import collect, inspect, require, sample, save
from .bio_catalog import CORE, digest, fingerprint
from .bio_contrast import aggregate, render
from .bio_evidence import replay
from .bio_registry import read_document

ERRORS = (
    OSError,
    ValueError,
    RuntimeError,
    ImportError,
    TypeError,
    KeyError,
    IndexError,
    subprocess.SubprocessError,
)


def arm_identity(identity):
    """Match a qualification to a formal run, except for the planned start count."""
    isolated = json.loads(json.dumps(identity))
    isolated["job"]["suite"]["protocol"].pop("independent_starts")
    return fingerprint(isolated)


def receipt(path):
    plan, pairs, usage = replay(path)
    result = aggregate(plan, pairs, usage)
    index = read_document(path / "sealed.json")
    result["archive"] = digest(path / "sealed.json")
    result["files"] = len(index)
    result["bytes"] = sum((path / k).stat().st_size for k in index)
    result["analysis_sha256"] = {
        name: digest(Path(__file__).with_name(name))
        for name in (
            "bio_compare.py",
            "bio_evidence.py",
            "bio_contrast.py",
            "bio_report.py",
        )
    }
    result["attempts"] = [
        {
            "path": str(p.parent.relative_to(path)),
            **{k: v for k, v in read_document(p).items() if k != "files"},
        }
        for p in sorted(path.glob("pair-*/attempt-*/status.json"))
    ]
    definition = read_document(path / "before/A/identity.json")
    checked = {c["id"]: c for c in definition["cases"]}
    for row in result["cases"]:
        case = checked[row["case"]]
        row.update(
            profile=case["profile_id"],
            task=case["task_id"],
            scale=case["scale"],
            plan_sha256=result["plan_sha256"],
            engine_heads=result["arms"],
            device=plan["device"],
            benchmark_head=definition["source"]["benchmark"]["head"],
            precision=definition["job"]["suite"]["engine_options"]["dtype"],
            timing_scope="prepared_native_call_to_cpu_output",
            evidence=[
                p["path"] + "/" + k + "/" + case["profile_id"]
                for p in pairs
                for k in p["order"]
            ],
        )
    return plan, result


def verify_prerequisites(config, calibration, qualification):
    a, c = receipt(calibration)
    q, v = receipt(qualification)
    require(
        a["mode"] == "calibrate" and q["mode"] == "qualify",
        "Wrong prerequisite experiment",
    )
    require(a["device"] == q["device"] == sample()["device"], "Changed device")
    require(q["config"] == config, "Candidate does not match qualification")
    require(
        all(
            a["config"][k] == config[k]
            for k in (
                "gain",
                "regression",
                "design",
                "measurement",
                "decision",
                "isolation",
            )
        ),
        "Protocol changed after calibration",
    )
    with TemporaryDirectory(prefix="paired-check-") as tmp:
        root = Path(tmp)
        with (root / "lock").open("a") as lock:
            current = inspect(
                config["arms"], root / "precheck", c["formal_pairs"], lock
            )
    for key in "AB":
        baseline = read_document(calibration / "before" / key / "identity.json")
        qualified = read_document(qualification / "before" / key / "identity.json")
        require(
            arm_identity(current[key]) == arm_identity(qualified),
            "Runtime changed after qualification",
        )
        if key == "A":
            require(
                arm_identity(baseline) == arm_identity(qualified),
                "Baseline differs from calibration",
            )
        else:
            # Only the installed candidate, its source and its commit may have changed.
            file = config["change"]
            for identity in [baseline, qualified]:
                source = identity["source"]["scientist"]
                source.pop("head")
                source["files"].pop(file)
                identity["overlay"].pop(file)
                identity["runtime"]["installed_overlay"].pop(file)
            require(
                arm_identity(baseline) == arm_identity(qualified),
                "Second installation drifted",
            )
    return c["formal_pairs"], {
        "device": a["device"],
        "calibration": c["archive"],
        "qualification": v["archive"],
        "calibration_plan": c["plan_sha256"],
        "qualification_plan": v["plan_sha256"],
        "calibration_warnings": c["calibration_warnings"],
        "primary_log_sd": next(
            row["latency"]["log_sd"]
            for row in c["cases"]
            if row["case"] == a["primary"]
        ),
        "expected": {k: fingerprint(identity) for k, identity in current.items()},
        "analysis": c["analysis_sha256"],
    }


def failed_record(path, exc):
    known = {"status": "incomplete", "reason": str(exc), "recommend": False}
    if "quality_failed:" in str(exc):
        known["status"] = "quality_failed"
    elif "incomparable:" in str(exc) or "Uncontrolled differences" in str(exc):
        known["status"] = "incomparable"
    pairs = []
    if (path / "plan.json").is_file():
        try:
            plan = read_document(path / "plan.json")
            for i, order in enumerate(plan["orders"]):
                pair = path / f"pair-{i:03d}"
                statuses = sorted(pair.glob("attempt-*/status.json"))
                state = "not_run"
                if statuses:
                    state = read_document(statuses[-1])["status"]
                    if state == "running":
                        state = "interrupted_or_running"
                pairs.append({"pair": i, "order": order, "status": state})
        except ERRORS:
            known["damaged_plan_or_attempt"] = True
    known["schedule"] = pairs
    known["cases"] = [{"case": case, "verdict": known["status"]} for case in CORE]
    return known


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "command", choices=("calibrate", "qualify", "compare", "analyze", "report")
    )
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    mode = args.command
    run = mode not in {"analyze", "report"}
    if bool(args.config) != run or (args.resume and not run):
        parser.error(
            "Collection requires --config. Replay only reads a sealed --experiment."
        )
    if any(
        bool(p) != (mode == "compare") for p in (args.calibration, args.qualification)
    ):
        parser.error("Only compare requires both --calibration and --qualification")
    root = args.experiment.resolve()
    dest = (args.destination or root.with_name(root.name + "-report")).resolve()
    if dest.is_relative_to(root) or dest.exists():
        parser.error("Choose a fresh --destination outside the experiment")
    if run and args.resume != root.exists():
        parser.error("Use --resume for an existing run, otherwise a fresh --experiment")
    dest.mkdir(parents=True)
    try:
        if run:
            config = read_document(args.config)
            n, prereqs = (4 if mode == "calibrate" else 1), None
            if mode == "compare":
                n, prereqs = verify_prerequisites(
                    config, args.calibration, args.qualification
                )
            collect(config, mode, root, n, prereqs, args.resume)
        plan, result = receipt(root)
        save(dest / "summary.json", result)
        save(dest / "matrix.json", result["cases"])
        (dest / "conclusion.md").write_text(render(plan, result), encoding="utf-8")
        print(
            json.dumps(
                {
                    "passed": True,
                    "mode": plan["mode"],
                    "report": str(dest),
                    "complete_pairs": result["complete_pairs"],
                    "performance_recommended": result["recommend"],
                }
            )
        )
    except ERRORS as exc:
        failure = failed_record(root, exc)
        save(dest / "failure.json", failure)
        print(json.dumps(failure, ensure_ascii=False))
        raise SystemExit(1) from exc
