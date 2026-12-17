"""Select and execute biological benchmark groups using the existing native runner."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .bio import BENCHMARK_ROOT, configure_scientist, source_snapshot
from .bio_catalog import SUITES, digest, fingerprint, select
from .bio_registry import read_document


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "command", choices=("list", "plan", "preflight", "run", "resume", "review")
    )
    parser.add_argument(
        "kind", nargs="?", choices=("models", "groups", "suites", "tasks", "cases")
    )
    parser.add_argument(
        "--scientist-root",
        type=Path,
        default=os.environ.get("BENCHMARK_SCIENTIST_ROOT"),
    )
    parser.add_argument("--suite", choices=sorted(SUITES))
    parser.add_argument("--group", action="append", default=[])
    parser.add_argument("--model", help="Profile ID or task family, e.g. esm2")
    parser.add_argument("--task", help="Full task identifier or suffix, e.g. embedding")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument(
        "--data-root", type=Path, help="Override .local/acceptance/data"
    )
    parser.add_argument(
        "--check-assets", action="store_true", help="Also hash weights during preflight"
    )
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument(
        "--telemetry",
        action="store_true",
        help="Record single-device DCMI samples alongside each new run",
    )
    parser.add_argument(
        "--archive", type=Path, help="Reverify one full raw archive with review"
    )
    args = parser.parse_args(argv)
    if (args.command == "list") != bool(args.kind):
        parser.error("Specify a list kind only with list")
    if args.command in ("run", "review", "resume") and not args.output:
        parser.error("--output is required")
    if bool(args.archive) != (args.command == "review"):
        parser.error("review requires --archive and --output")
    if args.check_assets and args.command != "preflight":
        parser.error("--check-assets is for preflight; run always checks its assets")
    filters = any((args.group, args.suite, args.model, args.task))
    if args.telemetry and args.command not in ("run", "plan", "preflight"):
        parser.error("--telemetry must be frozen with a new run")
    if args.command == "resume" and (
        filters or args.pilot or args.assets or args.upstream or args.data_root
    ):
        parser.error("resume uses the frozen selectors and paths")
    if args.command in ("review", "run") and not filters:
        parser.error("Explicitly select a suite, group, model or task")
    if args.command == "list" and (args.output or args.pilot):
        parser.error("list writes JSON to stdout; use plan --output to save a plan")
    return args


def inventory(items, kind):
    rows = [
        {
            "group": i["group"],
            "profile": c["profile_id"],
            "task": c["task_id"],
            "case": c["id"],
            "prerequisite": c["id"] in i["prerequisites"],
        }
        for i in items
        for c in i["suite"]["cases"]
    ]
    if kind == "suites":
        return {
            key: value or "all active device groups" for key, value in SUITES.items()
        }
    if kind == "cases":
        return rows
    key = {"models": "profile", "tasks": "task", "groups": "group"}[kind]
    return sorted({r[key] for r in rows if not r["prerequisite"]})


def head(path):
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def edits(root, paths):
    """Hash staged, unstaged and untracked inputs, including deleted files."""

    def git(*args):
        return (
            subprocess.check_output(["git", "-C", str(root), *args, "--", *paths])
            .decode()
            .split("\0")
        )

    modified = set(git("diff", "--no-renames", "--name-only", "-z", "HEAD"))
    modified.update(git("ls-files", "-z", "--others", "--exclude-standard"))
    return {
        key: digest(root / key) if (root / key).is_file() else None
        for key in sorted(modified - {""})
        if key.endswith((".py", ".json", ".toml", ".yaml", ".yml", ".so"))
    }


def selection(root, selectors):
    selectors = dict(selectors)
    # A family alias may span groups. Filter at the case level, not by file name.
    groups = selectors.get("groups")
    if groups and "encoder" in groups:
        if groups != ["encoder"] or selectors.get("model"):
            raise ValueError("Use encoder alone or select an explicit model")
        selectors["groups"] = []
        items = []
        for model in ("esm2", "rna-fm", "nt-v2", "prott5"):
            try:
                items.extend(select(root, **(selectors | {"model": model})))
            except ValueError as exc:
                if not str(exc).startswith("No matching cases"):
                    raise
        if not items:
            raise ValueError("No matching encoder workloads")
        return items
    return select(root, **selectors)


def plan(root, settings):
    items = selection(root, settings["selectors"])
    jobs = []
    for item in items:
        if (
            settings["data_root"]
            and Path(item["data"]) == root / ".local/acceptance/data"
        ):
            item["data"] = settings["data_root"]
        name = item["group"]
        if any(job["group"] == name for job in jobs):
            raise ValueError(f"Ambiguous group {name}, use an explicit model instead")
        jobs.append(item)
    code = Path(__file__).parent
    return {
        "schema": 1,
        "settings": settings,
        "scientist_root": str(root),
        "benchmark_root": str(BENCHMARK_ROOT),
        "python": sys.executable,
        "scientist_head": head(root),
        "benchmark_head": head(BENCHMARK_ROOT),
        "scientist_edits": edits(
            root,
            [
                "experiments/benchmark",
                "docs/benchmark",
                "architectures",
                "runtime",
                "platform/vllm_hust",
                "frameworks",
                "tests",
            ],
        ),
        "benchmark_edits": edits(BENCHMARK_ROOT, ["src", "tests", "pyproject.toml"]),
        "orchestration": {p.name: digest(p) for p in sorted(code.glob("bio*.py"))},
        "matrix_sha256": digest(root / "docs/benchmark/regression_matrix.json"),
        "case_count": sum(len(i["suite"]["cases"]) for i in jobs),
        "jobs": jobs,
    }


def check_plan(frozen):
    if plan(Path(frozen["scientist_root"]), frozen["settings"]) != frozen:
        raise ValueError("Selected sources or configuration changed during execution")


def validate(job, suite_path, settings, *, weights=False):
    from experiments.benchmark.audit import check_assets
    from experiments.benchmark.phase1 import contracts
    from experiments.benchmark.representative.suite import load_registry, validate_suite

    registry = load_registry(Path(job["registry"]))
    suite, cases = validate_suite(suite_path, Path(job["data"]), registry)
    if suite != job["suite"] or digest(job["registry"]) != job["registry_sha256"]:
        raise ValueError("Plan configuration changed before preflight")
    if digest(job["parent"]) != job["parent_sha256"]:
        raise ValueError("Parent suite changed before preflight")
    if registry.document["legacy_phase1_regression"]:
        contracts()
    profiles = sorted({c["profile_id"] for c in cases})
    info = {
        "cases": len(cases),
        "profiles": profiles,
        "registry": registry.identity(),
        "weights_checked": weights,
        "resolved_sha256": fingerprint(cases),
    }
    if weights:
        assets = check_assets(
            settings["assets"],
            settings["upstream"],
            registry.asset_definitions(profiles),
        )
        if not assets["passed"]:
            raise ValueError(
                {
                    name: r["errors"]
                    for name, r in assets["profiles"].items()
                    if not r["passed"]
                }
            )
        info["assets_sha256"] = fingerprint(assets)
    return info, registry


def inspect_job(job, path, settings):
    """Bind the exact on-disk sources and runtime before allowing device work."""
    from experiments.benchmark.audit import runtime_environment
    from experiments.benchmark.contracts import ROOT

    info, reg = validate(job, path, settings, weights=True)
    runtime = runtime_environment()
    if not runtime["passed"]:
        raise ValueError(runtime["errors"])
    sources = source_snapshot(ROOT, reg)
    info.update(
        sources_sha256=fingerprint(sources), runtime_sha256=fingerprint(runtime)
    )
    return info


def main():
    from .bio_campaign import ERRORS, execute, preflight, save

    args = parse(sys.argv[1:])
    try:
        if args.output:
            args.output = args.output.resolve()
        if args.command == "resume":
            previous = read_document(args.output / "plan.json")
            settings = previous["settings"]
            root = args.scientist_root or Path(previous["scientist_root"])
        else:
            root = (
                args.scientist_root
                or BENCHMARK_ROOT.parent / "scientist-lightweight-vllm-workspace"
            )
            root = root.expanduser().resolve()
            settings = {
                **({"telemetry": True} if args.telemetry else {}),
                "selectors": {
                    "suite": args.suite,
                    "groups": args.group,
                    "model": args.model,
                    "task": args.task,
                },
                "pilot": args.pilot or args.suite == "smoke",
                "assets": str((args.assets or root / ".local/models").resolve()),
                "upstream": str((args.upstream or root / ".local/upstream").resolve()),
                "data_root": str(args.data_root.resolve()) if args.data_root else None,
            }
        root = configure_scientist(root)
        if args.command == "list":
            result = inventory(selection(root, settings["selectors"]), args.kind)
        else:
            frozen = plan(root, settings)
            if args.command == "plan":
                result = frozen
            elif args.command == "preflight":
                result = preflight(frozen, args.check_assets, validate)
            else:
                if args.command == "resume" and previous != frozen:
                    raise ValueError(
                        "Source, selection or paths differ from the frozen plan"
                    )
                result = execute(
                    frozen,
                    args.output,
                    args.command,
                    args.archive,
                    inspect_job,
                    check_plan,
                )
            if args.command in ("plan", "preflight") and args.output:
                args.output.mkdir(parents=True, exist_ok=False)
                save(args.output / (args.command + ".json"), result)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        if isinstance(result, dict) and result.get("passed") is False:
            raise SystemExit(1)
    except ERRORS as exc:
        raise SystemExit(f"bio-benchmark: {exc}") from exc
