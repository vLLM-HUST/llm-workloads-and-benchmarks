"""Freeze a change-aware selection before any use of a device."""

import argparse
import json
import math
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from .bio_acquire import require, save
from .bio_analysis.evidence import publishing
from .bio_catalog import derive, digest, fingerprint
from .bio_impact import groups, inventory, verify_files
from .bio_registry import read_document as read

SCHEMA = "bio.trial.v2"


def index(catalog):
    result = {}
    for group, job in catalog.items():
        for case in job["suite"]["cases"]:
            name = group + "/" + case["id"]
            require(name not in result, "Duplicate grouped case")
            result[name] = case
    return result


def select(catalog, spec, impact):
    cases = index(catalog)
    why = defaultdict(list)
    for path, entry in impact.items():
        for selector in entry["rule"]["affects"]:
            found = [
                k for k in cases if selector in ("*", k, k.partition("/")[0] + "/*")
            ]
            require(found, f"Unmatched dependency {selector}")
            for key in found:
                why[key].append(path)
    affected = set(why)
    require(affected, "No affected tasks")
    preview = spec.get("purpose") == "impact_only"
    if preview:
        require(
            not any(spec.get(k) for k in ("primary", "controls", "guards")),
            "An impact-only plan must not set experimental roles",
        )
        primary, controls, guards = None, [], sorted(affected)
    else:
        primary = spec["primary"]
        controls = spec["controls"]
        guards = spec["guards"]
        require(
            isinstance(controls, list)
            and isinstance(guards, list)
            and primary in affected
            and controls
            and guards
            and primary not in controls
            and primary not in guards
            and not affected.intersection(controls),
            "Conflicting primary, control or guard roles",
        )
    for values in (controls, guards):
        require(
            len(set(values)) == len(values) and set(values) <= cases.keys(),
            "Duplicate or unknown role",
        )
    for name in controls:
        why[name].append("unaffected_control")
    for name in guards:
        why[name].append("protected")
    for key in sorted(affected - {primary}):
        require(key in guards, f"Unprotected affected task: {key}")
    selected = set(why)
    deps = defaultdict(set)
    for group, job in catalog.items():
        rows = job["suite"]["cases"]
        for i, c in enumerate(rows):
            if "_after_" in c["id"]:
                deps[group + "/" + c["id"]].update(
                    group + "/" + p["id"]
                    for p in rows[:i]
                    if p["profile_id"] == c["profile_id"]
                )
    for key, values in spec.get("requires", {}).items():
        require(
            key in cases and isinstance(values, list) and set(values) <= cases.keys(),
            "Missing prerequisite",
        )
        deps[key].update(values)
    for key, case in cases.items():
        if "_after_" in case["id"]:
            require(deps[key], f"Missing predecessor for {key}")
    position = {k: i for i, k in enumerate(cases)}
    graph = {k: set(deps[k]) for k in cases}
    from graphlib import TopologicalSorter

    tuple(TopologicalSorter(graph).static_order())
    require(
        all(position[p] < position[k] for k in graph for p in graph[k]),
        "Prerequisites must precede their consumers in suite order",
    )
    pending = sorted(selected)
    while pending:
        key = pending.pop()
        group = key.partition("/")[0]
        others = graph[key].copy()
        if "pairing" in catalog[group]["suite"]:
            others.update(k for k in cases if k.startswith(group + "/"))
        for dep in sorted(others):
            if dep not in why:
                pending.append(dep)
                why[dep].append("prerequisite:" + key)
    items = []
    jobs = {}
    for key, case in cases.items():
        if key not in why:
            continue
        group = key.partition("/")[0]
        role = (
            "primary"
            if key == primary
            else "control"
            if key in controls
            else "guard"
            if key in selected
            else "prerequisite"
        )
        items.append(
            {
                "id": key,
                "role": role,
                "protected": key in guards,
                "profile": case["profile_id"],
                "task": case["task_id"],
                "case_sha256": fingerprint(case),
                "requires": sorted(graph[key]),
                "reasons": sorted(why[key]),
            }
        )
        jobs.setdefault(group, []).append(case["id"])
    suites = {}
    for g, ids in jobs.items():
        job = catalog[g]
        suite = derive(job["suite"], ids)
        suites[g] = {
            k: job[k] for k in ("registry_sha256", "parent_sha256", "data")
        } | {
            "cases": ids,
            "selected_sha256": fingerprint(suite),
            "protocol": suite["protocol"],
            "engine_options": suite.get("engine_options", {}),
        }
    return {
        "suites": suites,
        "items": items,
        "excluded": {k: "outside_declared_scope" for k in cases if k not in why},
        "counts": dict(Counter(r["role"] for r in items)),
        "targets": len(selected),
    }


def schedule(spec):
    n = spec["pairs"]
    require(
        type(n) is int and 2 <= n <= 10000 and n % 2 == 0 and type(spec["seed"]) is int,
        "Invalid pair budget or seed",
    )
    require(
        all(
            type(spec[k]) in (int, float)
            and math.isfinite(spec[k])
            and 0 <= spec[k] < 1
            for k in ("gain", "regression")
        ),
        "Invalid improvement or regression bound",
    )
    require(
        spec["metric"] in {"p50_ms", "raw_jobs_s", "effective_jobs_s"},
        "Unrecognized endpoint",
    )
    rng = random.Random(spec["seed"])
    result = []
    for _ in range(n // 2):
        block = ["AB", "BA"]
        rng.shuffle(block)
        result.extend(block)
    return result


def costs(chosen, history, pairs):
    estimates = defaultdict(list)
    if history is not None:
        require(
            history["schema"] == "bio.quality.v1" and history["source"] == "recorded",
            "Expected R1 history",
        )
        for entry in history["history"]:
            for c in entry["cases"]:
                key = (
                    entry["group"],
                    entry["suite_sha256"],
                    c["profile"],
                    c["task"],
                    c["case"],
                )
                if c["window_ns"] and c["starts"] and c.get("mapping") != "superseded":
                    require(
                        type(c["window_ns"]) is int
                        and c["window_ns"] > 0
                        and type(c["starts"]) is int
                        and c["starts"] > 0,
                        "Invalid historical window",
                    )
                    estimates[key].append(c["window_ns"] / c["starts"])
    missing = []
    ns = 0
    for r in chosen["items"]:
        g, _, case = r["id"].partition("/")
        times = estimates[
            g, chosen["suites"][g]["parent_sha256"], r["profile"], r["task"], case
        ]
        if times:
            ns += max(times)
        else:
            missing.append(r["id"])
    return {
        "missing": missing,
        "paired_steady_hours": ns * 2 * pairs / 3.6e12 if not missing else None,
        "basis": "maximum historical steady window per start for each matching case. Excludes setup, warmup, A/A and pilot.",
    }


def plan(repo, spec, history=None):
    require(
        spec["schema"] == SCHEMA and spec["intent"].strip(),
        "Unknown trial schema or missing intent",
    )
    require(spec.get("purpose") in ("impact_only", "preview"), "Unknown trial purpose")
    orders = schedule(spec)
    changes = inventory(repo, spec)
    catalog = groups(repo, spec["base"], spec["head"])
    chosen = select(catalog, spec, changes)
    if "gate" in spec:
        from .bio_gate import check_contract

        check_contract(spec["gate"], chosen["items"], spec["head"])
    cost = costs(chosen, read(history) if history else None, len(orders))
    return {
        "schema": SCHEMA,
        "spec": spec,
        "changes": changes,
        "selection": chosen,
        "orders": orders,
        "cost": cost,
        "history_sha256": digest(history) if history else None,
        "scope": "offline_selection_only",
        "device_authorized": False,
    }


def confirm(frozen, expected):
    require(
        frozen.get("schema") == SCHEMA and fingerprint(frozen) == expected,
        "Frozen plan digest mismatch",
    )
    return frozen


def markdown(frozen):
    data = frozen["selection"]
    spec = frozen["spec"]
    lines = [
        "# 跨版本选测预览",
        "",
        spec["intent"],
        "",
        f"覆盖 {len(data['suites'])} 组，目标及保护 {data['targets']} 项，前置 {data['counts'].get('prerequisite', 0)} 项。"
        f"未选 {len(data['excluded'])} 项，原因保存在 plan.json。",
        "",
        "本页仅核对静态影响。尚未证明实际导入、路径命中、参考质量和校准充分性。",
    ]
    hours = frozen["cost"]["paired_steady_hours"]
    lines += [
        "",
        f"预算 {spec['pairs']} 对。"
        + (
            f"估算稳态窗口共 {hours:.3f} 小时。"
            if hours is not None
            else "缺少对应历史时钟，无法估算。"
        )
        + "按各项历史单次启动最大稳态窗口求和，不含启动、预热、A/A 和预跑。",
        "",
        "|分组 / 用例|角色|保护|选中理由|",
        "|---|---|---|---|",
    ]
    for item in data["items"]:
        lines.append(
            "| "
            + " | ".join(
                str(k).replace("|", "&#124;").replace("\n", " ")
                for k in (
                    item["id"],
                    item["role"],
                    "是" if item["protected"] else "否",
                    ", ".join(item["reasons"]),
                )
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def main(argv):
    if argv[:1] == ["collect"]:
        from .bio_trial_live import main as collect

        return collect(argv[1:])
    parser = argparse.ArgumentParser(
        description="Freeze or recheck A/B selection. Use trial collect --help for local capture."
    )
    cmds = parser.add_subparsers(dest="action", required=True)
    analyzer = cmds.add_parser(
        "estimate",
        help="Check normalized paired starts and report exploratory intervals",
    )
    analyzer.add_argument("--plan", required=True, type=Path)
    analyzer.add_argument("--sha256", required=True)
    analyzer.add_argument("--observations", required=True, type=Path)
    analyzer.add_argument("--output", required=True, type=Path)
    for name in ("plan", "verify"):
        cmd = cmds.add_parser(name)
        cmd.add_argument("--scientist", type=Path, required=True)
        cmd.add_argument("--spec", type=Path, required=True)
        cmd.add_argument("--history", type=Path)
        cmd.add_argument("--output", type=Path, required=True)
        if name == "verify":
            cmd.add_argument("--sha256", required=True)
            cmd.add_argument("--arm-a", type=Path)
            cmd.add_argument("--arm-b", type=Path)
    args = parser.parse_args(argv)
    try:
        return execute(args)
    except (
        KeyError,
        TypeError,
        ValueError,
        OSError,
        AttributeError,
        OverflowError,
        SyntaxError,
        subprocess.CalledProcessError,
    ) as error:
        parser.error(str(error))


def execute(args):
    if args.action == "estimate":
        from .bio_trial_stats import analyze

        frozen = confirm(read(args.plan), args.sha256)
        result = analyze(frozen, read(args.observations))
        with publishing(args.output, [args.plan, args.observations]) as dest:
            save(dest / "estimates.json", result)
        print(args.output / "estimates.json")
        return
    value = plan(args.scientist, read(args.spec), args.history)
    checksum = fingerprint(value)
    installed = False
    if args.action == "plan":
        with publishing(
            args.output, [args.spec] + ([args.history] if args.history else [])
        ) as dest:
            save(dest / "plan.json", value)
            (dest / "plan.sha256").write_text(checksum + "\n")
            (dest / "preview.md").write_text(markdown(value), encoding="utf-8")
    else:
        previous = confirm(read(args.output / "plan.json"), args.sha256)
        require(
            value == previous
            and checksum == args.sha256
            and (args.output / "plan.sha256").read_text().strip() == checksum,
            "Selection or runtime inputs changed",
        )
        require(bool(args.arm_a) == bool(args.arm_b), "Supply both installations")
        if args.arm_a:
            require(
                args.arm_a.resolve() != args.arm_b.resolve(),
                "Expected isolated arm trees",
            )
            verify_files(value["changes"], {"A": args.arm_a, "B": args.arm_b})
            installed = True
    print(
        json.dumps(
            {
                "plan_sha256": checksum,
                "selected": value["selection"]["counts"],
                "installation_files_checked": installed,
                "device_authorized": False,
            }
        )
    )
