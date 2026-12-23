"""Check a sealed R2 experiment against an independently supplied candidate identity.

This command assesses evidence binding only. It never grants release eligibility.
"""

import argparse
from datetime import datetime, timezone
import json
import re
import time
from pathlib import Path

from .bio_acquire import require
from .bio_catalog import fingerprint, digest
from .bio_impact import local
from .bio_registry import read_document as read


def bound_file(root, name):
    path = root / local(name)
    require(
        not path.is_symlink() and path.resolve().is_relative_to(root.resolve()),
        f"Unsafe evidence path {name}",
    )
    return path


def check_files(root, receipt):
    files = receipt["files"]
    required = {
        "history/raw.sha256",
        "review.json",
        "run/aa.json",
        "run/qualification.json",
        "run/formal.json",
        "run/protocol.json",
    }
    require(required <= files.keys(), "Missing receipt entries")
    for name, expected in files.items():
        require(
            digest(bound_file(root, name)) == expected, f"Sealed file changed: {name}"
        )
    original = {}
    for line in (root / "history/raw.sha256").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        require(
            name.startswith("run/") and name not in original,
            "Invalid raw evidence index",
        )
        original[name] = checksum
    actual = {
        p.relative_to(root).as_posix() for p in (root / "run").rglob("*") if p.is_file()
    }
    require(
        actual == original.keys(),
        f"Missing or extra evidence: {sorted(actual ^ original.keys())}",
    )
    for name, expected in original.items():
        require(
            digest(bound_file(root, name)) == expected, f"Raw evidence changed: {name}"
        )
    return len(original)


def load_bound(root, expected):
    receipt_path = bound_file(root, "R2-receipt.json")
    require(digest(receipt_path) == expected, "Wrong or changed R2 receipt")
    receipt = read(receipt_path)
    require(
        receipt["passed"] is True and receipt["allowed_next"] == "R3",
        "Incomplete R2 review",
    )
    count = check_files(root, receipt)
    plan = read(root / "run/plan.json")
    protocol = read(root / "run/protocol.json")
    audit = read(root / "review.json")
    require(
        plan["schema"] == "bio.trial.v2"
        and protocol["schema"] == "bio.trial.collection.v2"
        and audit["schema"] == "bio.trial.audit.v2"
        and audit["passed"] is True,
        "Unexpected evidence schema",
    )
    require(fp_ok(plan, protocol, receipt, audit), "Wrong experiment identity")
    spec = plan["spec"]
    require(
        (spec["base"], spec["head"]) == (receipt["base"], receipt["candidate"]),
        "Source binding drift",
    )
    orders = plan["orders"]
    formal = read(root / "run/formal.json")
    require(
        formal["phase"] == "formal"
        and formal["protocol_sha256"] == receipt["protocol"]
        and formal["plan_sha256"] == receipt["plan"],
        "Wrong comparison",
    )
    require(
        len(formal["pairs"]) == len(orders) == spec["pairs"] > 0,
        "Incomplete comparison",
    )
    ends = []
    for i, pair in enumerate(formal["pairs"]):
        require(
            pair["pair"] == i
            and pair["order"] == orders[i]
            and set(pair["arms"]) == {"A", "B"},
            "Wrong pair identity",
        )
        for label, revision in (("A", spec["base"]), ("B", spec["head"])):
            arm = pair["arms"][label]
            require(
                arm["revision"] == revision
                and arm["status"] == "passed"
                and arm["plan_sha256"] == receipt["plan"],
                "Wrong measured revision",
            )
        attempt = local(pair["attempt"])
        require(re.fullmatch(r"attempt-[0-9]+", attempt), "Invalid attempt label")
        path = bound_file(root, f"run/formal/pair-{i:03d}/{attempt}/terminal.json")
        require(digest(path) == pair["receipt"], "Wrong attempt receipt")
        ends.append(read(path)["end_ns"])
    require(
        set(audit["summary"])
        == {r["id"] for r in plan["selection"]["items"] if r["role"] != "prerequisite"},
        "Incomplete audited results",
    )
    checked = datetime.fromisoformat(receipt["time_utc"])
    require(
        checked.tzinfo is not None and 0 < max(ends) <= checked.timestamp() * 1e9,
        "Inconsistent review time",
    )
    return receipt, plan, audit, count, max(ends), checked


def fp_ok(plan, protocol, receipt, audit):
    return (
        fingerprint(plan) == receipt["plan"] == protocol["plan_sha256"] == audit["plan"]
        and fingerprint(protocol) == receipt["protocol"] == audit["protocol"]
    )


def assess(root, request, *, historical=False):
    for k, n in (
        ("base", 40),
        ("candidate", 40),
        ("receipt_sha256", 64),
        ("protocol", 64),
    ):
        require(
            re.fullmatch(rf"[a-f0-9]{{{n}}}", request[k]), "Supply complete identifiers"
        )
    age = request.get("max_age_seconds")
    require(age is None or type(age) is int and age > 0, "Invalid evidence lifetime")
    verdict = dict(
        schema="bio.candidate.binding.v1",
        mode="receipt_replay" if historical else "current",
        request=request,
        release_authorized=False,
        merge_authorized=False,
        issues=[],
    )
    try:
        receipt, plan, audit, num, end, checked = load_bound(
            root, request["receipt_sha256"]
        )
    except (
        ValueError,
        OSError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
    ) as exc:
        verdict["issues"].append(dict(code="invalid_evidence", detail=str(exc)))
        return verdict | {"binding": "blocked"}
    issues = verdict["issues"]
    for k in ("base", "candidate", "protocol"):
        if request[k] != receipt[k]:
            issues.append(
                dict(code="wrong_" + k, expected=request[k], actual=receipt[k])
            )
    stamp = int(checked.timestamp() * 1e9) if historical else time.time_ns()
    elapsed = stamp - end
    if stamp < int(checked.timestamp() * 1e9) or elapsed < 0:
        issues.append(dict(code="future_evidence"))
    if age is not None and elapsed > age * 10**9:
        issues.append(dict(code="expired", max_age_seconds=age))
    verdict.update(
        evaluated_at=datetime.fromtimestamp(stamp / 1e9, timezone.utc).isoformat(),
        last_pair_end_ns=end,
        age_seconds=elapsed / 1e9,
        files=num,
        receipt=receipt["id"],
    )
    if issues:
        return verdict | {"binding": "blocked"}
    findings = list(receipt.get("limits", []))
    if age is None:
        findings.append("no_declared_lifetime")
    spec = plan["spec"]
    for key, row in audit["summary"].items():
        if row["protected"] and row["interval"][0] < -spec["regression"]:
            findings.append("protection_not_established/" + key)
    return verdict | dict(
        binding="verified",
        scope="offline_binding_only",
        review_required=findings,
        primary=spec["primary"],
        observations=audit["summary"],
        exploratory_only=audit["exploratory_only"],
    )


def main(argv):
    parser = argparse.ArgumentParser(
        description="Verify experiment identity and freshness. Does not authorize a release."
    )
    parser.add_argument("directory", type=Path)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument(
        "--historical",
        action="store_true",
        help="Evaluate only at the recorded review time.",
    )
    args = parser.parse_args(argv)
    try:
        result = assess(args.directory, read(args.request), historical=args.historical)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    if result["binding"] == "blocked":
        raise SystemExit(1)
