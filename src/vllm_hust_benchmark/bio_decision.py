"""Offline candidate decisions. No operation here can authorize deployment."""

import argparse
import json
import math
from pathlib import Path
import shutil

from .bio_acquire import require, save
from .bio_analysis.evidence import publishing
from .bio_candidate import assess, bound_file
from .bio_catalog import digest, fingerprint
from .bio_gate import VERSION, evaluate, PRIORITY, check_contract
from .bio_gate_render import page
from .bio_registry import read_document as read


def blocked(binding):
    return dict(
        source="recorded",
        binding=binding,
        metrology="invalid",
        version=VERSION,
        merge="blocked",
        release="blocked",
        worst=None,
        cases=[],
        resources=[],
        services=[],
        issues=[
            dict(code=i["code"], severity="blocked", scope="both", case=None, detail=i)
            for i in binding["issues"]
        ],
    )


def traces(root, dest, pairs):
    """Retain direct links to the measured starts, including first and warmup."""
    slowest = {}
    total = 0
    for pair in pairs:
        for side, arm in pair["arms"].items():
            name = f"run/formal/pair-{pair['pair']:03d}/{pair['attempt']}/{side}/start.json"
            src = bound_file(root, name)
            require(read(src) == arm, f"Start mismatch {name}")
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, path)
            checksum = digest(path)
            for row in arm["items"]:
                for index, event in enumerate(row["events"]):
                    if event["phase"] != "steady":
                        continue
                    ns = event["end"] - event["begin"]
                    total += ns
                    key = row["id"]
                    if side == "B" and ns > slowest.get(key, {}).get("duration_ns", 0):
                        slowest[key] = dict(
                            case=key,
                            file=name,
                            sha256=checksum,
                            start=arm["start_id"],
                            pair=pair["pair"],
                            order=pair["order"],
                            side=side,
                            event_index=index,
                            work=row["work"],
                            input=row["input_sha256"],
                            duration_ns=ns,
                            **event,
                        )
    return slowest, total


def recorded(root, doc, historical, dest):
    binding = assess(root, doc["request"], historical=historical)
    if binding["binding"] != "verified":
        return blocked(binding)
    plan = read(root / "run/plan.json")
    spec = plan["spec"]
    request = doc["request"]
    gate = spec.get("gate")
    if gate is not None:
        check_contract(gate, plan["selection"]["items"], spec["head"])
    policy = doc["policy"]
    default = dict(intent="performance", quality={}, budgets=[], release=None)
    if (
        gate is not None
        and gate != dict(policy=policy, max_age_seconds=request.get("max_age_seconds"))
    ) or (gate is None and policy != default):
        return blocked(binding | dict(issues=[dict(code="unfrozen_policy")]))
    audit = read(root / "review.json")
    receipt = read(root / "R2-receipt.json")
    protocol = read(root / "run/protocol.json")
    pairs = read(root / "run/formal.json")["pairs"]
    alerts = {
        code
        for code in binding["review_required"]
        if not code.startswith("protection_not_established/")
        and code
        not in {"unknown_task_validity", "control_noninferiority_not_established"}
    }
    sim = audit["simulation"]
    if not sim["precision_ok"] or audit["exploratory_only"]:
        alerts.add("exploratory_only")
    if not gate:
        alerts.add("no_frozen_merge_policy")
    aa = read(root / "run/aa.json")["calibration"]
    if not aa["budget_sufficient"]:
        alerts.add("insufficient_budget")
    order_warnings = [
        key
        for key, row in audit["summary"].items()
        if abs(row["aa_order_gap"]) > protocol["policy"]["order_limit"]
    ]
    if order_warnings:
        alerts.add("order_warning")
    services = (
        read(bound_file(root, "services.json"))
        if "services.json" in receipt["files"]
        else []
    )
    result = evaluate(plan, pairs, policy, alerts=alerts, services=services)
    for case in result["cases"]:
        if case["role"] == "prerequisite":
            continue
        ref = audit["summary"][case["id"]]
        actual = [
            case["median_a"],
            case["median_b"],
            case["improvement"],
            *(case["interval"] or []),
        ]
        expected = [
            ref["baseline_median"],
            ref["candidate_median"],
            ref["improvement"],
            *(ref["interval"] or []),
        ]
        require(
            all(
                x == y
                or (
                    x is not None
                    and y is not None
                    and math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-14)
                )
                for x, y in zip(actual, expected, strict=True)
            ),
            "Audit disagrees with estimates",
        )
    starts, total = traces(root, dest, pairs)
    require(
        set(starts) == {i["id"] for i in plan["selection"]["items"]},
        "Incomplete steady traces",
    )
    # Check the seal again after materializing the raw links.
    from .bio_candidate import check_files

    check_files(root, receipt)
    require(
        digest(root / "R2-receipt.json") == request["receipt_sha256"],
        "Receipt changed during evaluation",
    )
    return result | dict(
        binding=binding,
        plan_sha256=fingerprint(plan),
        spec=spec,
        orders=plan["orders"],
        changes=plan["changes"],
        selection=plan["selection"],
        counts=audit["counts"],
        numerical_comparisons=audit["numerical_comparisons"],
        simulation=sim,
        calibration=aa,
        order_warnings=order_warnings,
        cost=plan["cost"],
        formal_steady_event_ns=total,
        longest_by_case=starts,
        slowest=max(starts.values(), key=lambda x: x["duration_ns"]),
        contract_frozen=bool(gate),
    )


def run(args, dest):
    require(digest(args.policy) == args.sha256, "Wrong policy SHA256")
    doc = read(args.policy)
    require(
        set(doc) == {"schema", "policy", "request"}
        and doc["schema"] == "bio.decision.v2",
        "Invalid gate document",
    )
    if args.synthetic:
        require(
            not args.historical
            and set(doc["request"]) == {"fixture_sha256"}
            and digest(args.input) == doc["request"]["fixture_sha256"],
            "Invalid test vector binding",
        )
        data = read(args.input)
        require(
            data["schema"] == "bio.gate.fixture.v2", "Expected explicit test fixture"
        )
        result = evaluate(
            data["plan"],
            data["pairs"],
            doc["policy"],
            alerts=data["alerts"],
            services=data["services"],
            intervals=data.get("intervals"),
            synthetic=True,
        )
        result.update(
            plan_sha256=fingerprint(data["plan"]),
            spec=data["plan"]["spec"],
            selection=data["plan"]["selection"],
        )
        shutil.copyfile(args.input, dest / "fixture.json")
    else:
        result = recorded(args.input, doc, args.historical, dest)
    result.update(
        schema="bio.decision.result.v2",
        policy_sha256=args.sha256,
        policy=doc["policy"],
        implementation={
            f.name: digest(f)
            for f in [
                Path(__file__).with_name(n + ".py")
                for n in (
                    "bio_candidate",
                    "bio_gate",
                    "bio_trial_stats",
                    "bio_decision",
                    "bio_gate_render",
                )
            ]
        },
        status=max(result["merge"], result["release"], key=PRIORITY.index),
        merge_authorized=False,
        release_authorized=False,
    )
    shutil.copyfile(args.policy, dest / "rules.json")
    require(digest(dest / "rules.json") == args.sha256, "Rule file changed")
    save(dest / "decision.json", result)
    (dest / "index.html").write_text(page(result), encoding="utf-8")
    return result


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="R2 receipt directory or explicit test vector"
    )
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument(
        "--sha256", required=True, help="Independently pinned policy file digest"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--strict", action="store_true", help="Exit 1 for review or blocked"
    )
    parser.add_argument(
        "--historical",
        action="store_true",
        help="Replay the original receipt time only",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Exercise rules with an isolated test vector",
    )
    args = parser.parse_args(argv)
    try:
        with publishing(args.output, [args.input, args.policy]) as dest:
            result = run(args, dest)
    except (
        ValueError,
        KeyError,
        AttributeError,
        TypeError,
        OSError,
        IndexError,
        ArithmeticError,
    ) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {k: result[k] for k in ("source", "status", "merge", "release", "worst")}
        )
    )
    if args.strict and result["status"] != "eligible":
        raise SystemExit(1)
