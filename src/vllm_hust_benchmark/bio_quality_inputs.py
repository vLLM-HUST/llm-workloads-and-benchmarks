"""Read only recorded clocks and decisions. Keep the original evidence immutable."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from .bio_acquire import require
from .bio_analysis.evidence import child, member
from .bio_catalog import digest, fingerprint
from .bio_quality import SCHEMA, aggregate, observe
from .bio_registry import read_document as read


def views(current=(), history=(), *, attempts=(), source="recorded"):
    return {
        "schema": SCHEMA,
        "source": source,
        "current": list(current),
        "history": list(history),
        "attempts": list(attempts),
        "downstream": "not_evaluated",
    }


def archive(
    root, *, name=None, group=None, expected=None, building=False, prerequisites=None
):
    """Map one v1/v2 manifest. Building is only used inside the original sealing pass."""
    root = Path(root)
    evidence = {}
    if not building:
        receipt = child(root, "result.json")
        initial = digest(receipt)
        require(expected is None or initial == expected, "Changed archive receipt")
        result = read(receipt)
        require(result["passed"] is True, "Unaccepted archive")
        for item in result["evidence"]:
            key = item["path"]
            require(key not in evidence, "Duplicate evidence")
            evidence[key] = item["sha256"]

    def file(key):
        path = child(root, key)
        if not building:
            require(
                digest(path) == evidence.get(str(key)),
                f"Changed quality evidence: {key}",
            )
        return path

    manifest = file("manifest.json")
    m = read(manifest)
    suite = m.get("parent_suite", {}).get("sha256", m["suite_sha256"])
    cases = {c["id"]: c for c in m["resolved_cases"]}
    require(cases and len(cases) == len(m["resolved_cases"]), "Ambiguous archive case")
    if prerequisites is None:
        prerequisites = m.get("quality_prerequisites")
    if prerequisites is not None:
        require(
            set(prerequisites) <= set(cases)
            and set(m.get("quality_prerequisites", prerequisites))
            == set(prerequisites),
            "Prerequisites differ from plan",
        )
    records = defaultdict(list)
    faults = []
    seen = set()
    clocks = defaultdict(set)
    starts = set()
    for run in m["runs"]:
        start, profile = run["start_index"], run["profile_id"]
        key = (profile, start)
        require(key not in starts, "Duplicate start")
        starts.add(key)
        folder = Path(run["directory"])
        path = file(folder / "requests.jsonl")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if run["fault"]:
            faults.append(
                {
                    "trace": path.relative_to(root).as_posix(),
                    "profile": profile,
                    "requests": len(rows),
                    "status": dict(Counter(r["status"] for r in rows)),
                }
            )
            continue
        checks = read(file(folder / "comparison.json"))["comparisons"]
        refs = {r["request_id"]: r for r in checks}
        require(len(refs) == len(checks), "Duplicate comparison")
        for line, r in enumerate(rows, 1):
            case, rid = r["case_id"], r["request_id"]
            require(
                case in cases
                and profile == r["profile_id"] == cases[case]["profile_id"]
                and start == r["start_index"]
                and (key, rid) not in seen,
                "Request identity mismatch",
            )
            seen.add((key, rid))
            ref = refs.pop(rid, None)
            require(ref is not None and ref["case_id"] == case, "Unmatched comparison")
            row = observe(cases[case]["task_id"], r, ref)
            row.update(trace=path.relative_to(root).as_posix(), line=line)
            records[case].append(row)
            if row["phase"] == "steady":
                clocks[case].add(r.get("timing_scope"))
        require(not refs, "Orphan comparison")
    rows = []
    protocol = m["effective_protocol"]
    for case, c in cases.items():
        data = records[case]
        steady = Counter(r["start_index"] for r in data if r["phase"] == "steady")
        require(
            steady
            == {
                i: protocol["steady_repetitions"]
                for i in range(protocol["independent_starts"])
            },
            "Incomplete steady coverage",
        )
        require(len(clocks[case]) == 1, "Mixed timing scopes")
        config = fingerprint([suite, c["profile_id"], c["task_id"], case])
        rows.append(
            dict(
                case=case,
                profile=c["profile_id"],
                task=c["task_id"],
                configuration_id=config,
                resolved_sha256=fingerprint(c),
                timing_scope=next(iter(clocks[case])),
                records=data,
                **aggregate(data),
            )
        )
    if not building:
        require(initial == digest(receipt), "Archive changed during reporting")
    manifest_hash = digest(manifest)
    return {
        "archive": name or manifest_hash[:16],
        "group": group,
        "suite_sha256": suite,
        "manifest_sha256": manifest_hash,
        "started": m["started_at_utc"],
        "pilot": m["pilot"],
        "prerequisites": prerequisites,
        "versions": {k: m["sources"][k]["head"] for k in ("benchmark", "scientist")},
        "faults": faults,
        "cases": rows,
    }


def historical(folder, verified=None):
    if verified is None:
        from .bio_analysis.history import connect

        verified = connect(folder, {})
    mapping = {(r["archive"], r["case"]): r for r in verified["timings"]}
    results = []
    for meta in verified["archives"]:
        name = member(meta["archive"])
        entry = archive(
            child(folder, Path("traces") / name),
            name=name,
            group=meta["group"],
            expected=meta["receipt_sha256"],
        )
        for c in entry["cases"]:
            old = mapping.pop((name, c["case"]))
            require(
                (old["profile"], old["task"], old["configuration"], old["group"])
                == (c["profile"], c["task"], entry["suite_sha256"], entry["group"]),
                "History identity changed",
            )
            c.update(
                mapping=old["mapping"],
                historical_id=old["id"],
                legacy_valid_jobs_s=old["valid_jobs_s"],
            )
        results.append(entry)
    require(not mapping, "Missing historical case")
    return results


def campaign(root, *, selected=None):
    from .bio_analysis.campaign import locate

    plan = read(child(root, "plan.json"))
    summary = read(child(root, "summary.json"))
    require(
        fingerprint(plan) == summary["plan_sha256"]
        and [j["group"] for j in plan["jobs"]] == list(summary["groups"]),
        "Campaign differs from plan",
    )
    entries = []
    for job in plan["jobs"]:
        group = job["group"]
        record = summary["groups"][group]
        if (
            record["status"] != "passed"
            or selected is not None
            and group not in selected
        ):
            continue
        path = locate(root, group, record)
        entry = archive(
            path,
            name=path.relative_to(root).as_posix(),
            group=group,
            expected=record["measurements"]["result_sha256"],
            prerequisites=job["prerequisites"],
        )
        require(
            entry["suite_sha256"] == job["parent_sha256"], "Campaign suite mismatch"
        )
        entries.append(entry)
    return entries


def attempts(receipt):
    return [
        {
            "group": g,
            "status": a["status"],
            "attempt": i,
            "reason": a.get("reason"),
            "reused": a.get("reused", False),
        }
        for g, r in receipt["groups"].items()
        for i, a in enumerate(r["attempts"], 1)
    ]


def candidate(folder, matrix):
    from .bio_analysis.delivery import unpack

    current = []
    history = []
    roots = defaultdict(set)
    for group in matrix["offline"]["groups"]:
        roots[group["path"]].update(c["group"] for c in group["cases"])
    for path, groups in roots.items():
        entries = campaign(child(folder, path), selected=groups)
        require({e["group"] for e in entries} == groups, "Missing candidate group")
        for e in entries:
            e["archive"] = str(Path(path) / e["archive"])
        current.extend(entries)
    for package in matrix["analytics"].values():
        if package["history"]:
            source = child(folder, Path("analytics") / member(package["name"]))
            require(digest(source) == package["sha256"], "Changed history package")
            with unpack(source, None) as tmp:
                history.extend(historical(tmp / "inputs/history"))
    return views(current, history)
