"""Independent checks on sealed G11-G15 reports. No product imports or service calls."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys


def check(test, field):
    if not test:
        raise ValueError(field)


def decode(data):
    def unique(pairs):
        check(len(pairs) == len(dict(pairs)), "duplicate_key")
        return dict(pairs)

    def invalid(_):
        raise ValueError("nonfinite")

    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid)


def digest(obj):
    return sha256(
        (
            json.dumps(
                obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
            )
            + "\n"
        ).encode()
    ).hexdigest()


def keyed(rows, key):
    indexed = {}
    for r in rows:
        check(r[key] not in indexed or indexed[r[key]] == r, "key_conflict")
        indexed[r[key]] = r
    return indexed


def same(a, b, field):
    check(digest(a) == digest(b), field)


def inventory_check(inventory):
    names = {
        "engine",
        "harness",
        "api",
        "backend",
        "model",
        "benchmark",
        "topology",
        "mod",
        "access",
    }
    issues = []
    roles = {x["role"] for x in inventory}
    issues.extend(dict(role=r, reason="missing_role") for r in names - roles)
    entries = {}
    for row in inventory:

        def issue(reason):
            issues.append(dict(component=row["id"], reason=reason))

        if row["role"] not in names:
            issue("unknown_role")
        entries[row["id"]] = {**row, "capabilities": sorted(row["capabilities"])}
        off = row["path"] == "disabled"
        if off and (row["loaded"] or row["role"] not in {"access", "mod"}):
            issue("inconsistent_disabled")
        if row["path"] == "unknown":
            issue("unproven_path")
        if row["path"] == "executed" and not row["capabilities"]:
            issue("missing_capability")
        for k in ("declared", "installed", "loaded"):
            if not row[k] and (not off or k == "declared"):
                issue("missing_" + k)
        for x, y in [("declared", "installed"), ("installed", "loaded")]:
            if row[x] and row[y] and row[x] != row[y]:
                issue(x + "_" + y + "_mismatch")
    return entries, issues


def identity(data, result):
    issues = []
    same(result["origins"], [data[x]["origin"] for x in ("before", "after")], "origins")
    allowed = {v["id"]: (v["before"], v["after"]) for v in data["allow"]}
    pair = []
    for side in ("before", "after"):
        entries, problems = inventory_check(data[side]["components"])
        issues.extend(dict(side=side, **p) for p in problems)
        pair.append(entries)
    if data["before"]["origin"] != data["after"]["origin"]:
        issues.append(dict(reason="mixed_origins"))
    components = keyed(result["components"], "component")
    check(
        len(components) == len(result["components"])
        and set(components) == set(pair[0]).union(pair[1]),
        "inventory",
    )
    for k, entry in components.items():
        a, b = [t.get(k) for t in pair]
        pins = tuple(digest(x) if x else None for x in [a, b])
        same(pins, (entry["before"], entry["after"]), "component_pins")
        same([c["path"] if c else None for c in (a, b)], entry["paths"], "paths")
        same(
            [c["capabilities"] if c else None for c in (a, b)],
            entry["capabilities"],
            "capabilities",
        )
        same([c["config"] if c else None for c in (a, b)], entry["config"], "config")
        same(
            [
                {k: c[k] for k in ("declared", "installed", "loaded")} if c else None
                for c in (a, b)
            ],
            entry["layers"],
            "layer_details",
        )
        same(entry["roles"], sorted({c["role"] for c in (a, b) if c}), "roles")
        same(
            entry["changed"],
            sorted(v for v in (a or b) if (a or {}).get(v) != (b or {}).get(v)),
            "change_fields",
        )
        if a != b:
            if allowed.pop(k, None) != pins:
                issues.append(dict(component=k, reason="undeclared_change"))
            check(entry["select"], "no_change_coverage")
            if a and b:
                if a["role"] != b["role"]:
                    issues.append(dict(component=k, reason="role_changed"))
                if any(
                    a[x]
                    and b[x]
                    and a[x]["version"] == b[x]["version"]
                    and a[x] != b[x]
                    for x in ("installed", "loaded", "declared")
                ):
                    issues.append(
                        dict(component=k, reason="same_version_different_digest")
                    )
    issues.extend(dict(component=id, reason="unused_allow") for id in allowed)
    same(sorted(issues, key=digest), sorted(result["blockers"], key=digest), "blockers")
    check(result["identity_admitted"] is (not issues), "identity_admission")
    same(
        result["snapshots"], [digest(data[s]) for s in ("before", "after")], "snapshot"
    )
    check(result["comparable"] is None, "comparison")
    same(result["required_checks"], result["unverified"], "untested")
    selected = {v for row in result["components"] for v in row["select"]}
    if any(p["reason"] == "missing_role" for p in issues):
        selected.add("inventory")
    same(sorted(selected), result["required_checks"], "selections")
    return ["component_pins", "layers", "paths", "admission", "blocker_bindings"]


def union(rows):
    # Count active leases across successive boundary segments, independently of interval merging.
    delta = Counter()
    for a, b in rows:
        check(a <= b, "negative_interval")
        delta[a] += 1
        delta[b] -= 1
    total = active = prev = 0
    for t in sorted(delta):
        if active > 0:
            total += t - prev
        active += delta[t]
        prev = t
    return total


def resources(data, result, hosts):
    used = {id for host in hosts.values() for id in host["leases"]}
    leases = keyed(data["intervals"], "lease")
    rows = [leases[k] for k in sorted(used & leases.keys())]
    same(rows, result["intervals"], "allocation_identity")
    by_device = defaultdict(list)
    clocks = defaultdict(set)
    unclosed = Counter()
    complete = bool(hosts) and len(hosts) == len(data["calls"]) and set(leases) == used
    complete &= all(h["leases"] and h["batches"] for h in hosts.values())
    for row in rows:
        device = row["device"]
        domain = row["clock"]
        clocks[device].add(domain)
        last, end = row["last"], row["end"]
        if last is None or row.get("last_clock", domain) != domain:
            complete = False
        if end is None or row.get("end_clock", domain) != domain:
            unclosed[device] += 1
            complete = False
        else:
            by_device[device].append((row["begin"], end))
            if last is not None and row.get("last_clock", domain) == domain:
                check(row["begin"] <= last <= end, "last_access")
    devices = {k: union(by_device[k]) for k, v in clocks.items() if len(v) == 1}
    same(
        [
            dict(
                device=d,
                clock=next(iter(clocks[d])),
                visible_union_ns=devices[d],
                open_intervals=unclosed[d],
            )
            for d in sorted(devices)
        ],
        result["per_device"],
        "per_device",
    )
    total = sum(devices.values()) if devices else None
    same(result["visible_union_ns"], total, "visible_union")
    check(len(hosts) == result["physical_calls"], "host_count")
    expected_batches = {
        (v["endpoint"], b) for v in hosts.values() for b in v["batches"]
    }
    same(len(expected_batches), result["batches"], "batch_count")
    return (
        total
        if complete and data["coverage"] == "allocation" and len(devices) == len(clocks)
        else None
    )


def execution(data, result):
    same(data["origin"], result["origin"], "origin")
    same(data["run"], result["run"], "run")
    same(data["coverage"], result["resources"]["scope"], "cost_scope")
    same(data["snapshot_sha256"], result["snapshot_sha256"], "snapshot_id")
    snapshot = data["snapshot"]
    if snapshot:
        check(digest(snapshot) == data["snapshot_sha256"], "bad_snapshot_pin")
    problems = (
        inventory_check(snapshot["components"])[1]
        if snapshot
        else [dict(reason="missing_snapshot")]
    )
    same(
        sorted(result["identity_gaps"], key=digest),
        sorted(problems, key=digest),
        "identity_gaps",
    )
    same(result["scope"]["snapshot_consistent"], not problems, "identity_scope")
    tasks = keyed(data["requests"], "task")
    hosts = keyed(data["hosts"], "wire")
    calls = keyed(data["calls"], "call")
    streams = defaultdict(list)
    for _, e in sorted(keyed(data["events"], "seq").items()):
        streams[e["kind"]].append(e)
    terminal = {e["task"]: e["state"] for e in streams["terminal"]}
    by_call = keyed(streams["dispatch"], "call")
    detach = {e["task"]: e["call"] for e in streams["detach"]}
    aborted = {e["call"] for e in streams["abort"]}
    completed = {(e["task"], e["step"]): e for e in streams["step"]}
    receipts = keyed(streams["receipt"], "call")
    edges = {}
    due = {x["task"]: x["due"] for x in streams["admit"]}
    decision = bool(by_call)
    for e in by_call.values():
        if any(due.get(t) is None for t in e["candidates"]):
            decision = False
        if e["reason"] not in {"joint", "alone", "disabled", "over_budget"}:
            decision = False
        if e["reason"] == "joint":
            if not e["capability"]:
                decision = False
            for m in e["members"]:
                step = tasks[m["task"]]["steps"][m["step"]]
                if step["share"] != "allowed" or not step["key"]:
                    decision = False
    shared = 0
    actual = keyed(result["calls"], "call")
    check(
        actual.keys() == calls.keys() and len(actual) == len(result["calls"]),
        "call_set",
    )
    intact = len(terminal) == len(tasks) == len(streams["admit"]) and set(
        by_call
    ) == set(calls) == set(receipts)
    for k, c in calls.items():
        x = actual[k]
        same(c, {n: x[n] for n in c}, "wire_binding")
        h = hosts.get(c["wire"])
        expected = (
            None
            if not h
            else dict(
                physical=h["physical"],
                batches=sorted(h["batches"]),
                leases=sorted(h["leases"]),
            )
        )
        same(x["host"], expected, "batch_binding")
        e = by_call.get(k, {})
        members = keyed(e.get("members", []), "task")
        same([members[n] for n in sorted(members)], x["participants"], "members")
        shared += int(len(members) > 1)
        same(
            [x["candidates"], x["reason"], x["estimate_ns"]],
            [e.get("candidates", []), e.get("reason"), e.get("estimate")],
            "dispatch",
        )
        same(
            [x["valid"], x["elapsed_ns"], x["abort"]],
            [
                receipts.get(k, {}).get("valid"),
                receipts.get(k, {}).get("elapsed"),
                k in aborted,
            ],
            "feedback",
        )
        for t, m in members.items():
            pos = (t, m["step"])
            check(
                pos not in edges
                and m["field"] == tasks[t]["steps"][m["step"]]["field"],
                "projection",
            )
            edges[pos] = k
            if detach.get(t) == k:
                check(pos not in completed, "detached_projection")
            elif receipts.get(k, {}).get("valid") and pos not in completed:
                intact = False
            elif not receipts.get(k, {}).get("valid") and terminal.get(t) in {
                "cancelled",
                "timeout",
            }:
                intact = False
            if m["step"] and (t, m["step"] - 1) not in completed:
                intact = False
        if k in aborted and any(detach.get(t) != k for t in members):
            intact = False
        if members and all(detach.get(t) == k for t in members) and k not in aborted:
            intact = False
    rows = keyed(result["requests"], "task")
    check(
        rows.keys() == tasks.keys() and len(rows) == len(result["requests"]), "task_set"
    )
    client_gaps = set()
    for t, v in tasks.items():
        x = rows[t]
        client = v["client"] or {}
        elapsed = (
            None
            if None in (client.get("sent"), client.get("end"))
            else client["end"] - client["sent"]
        )
        same(
            (
                x["api"],
                x["result"],
                x["group"],
                x["client"],
                x["client_elapsed_ns"],
                x["terminal"],
                x["detached"],
            ),
            (
                v["api"],
                v["result"],
                v["group"],
                client.get("state"),
                elapsed,
                terminal.get(t),
                detach.get(t),
            ),
            "client_and_terminal",
        )
        absent = (
            []
            if elapsed is not None
            else ["missing_client_times" if client else "missing_client"]
        )
        same(x["client_gaps"], absent, "client_times")
        client_gaps.update(absent)
        path = []
        failed = False
        for i, spec in enumerate(v["steps"]):
            step = completed.get((t, i))
            call = edges.get((t, i)) or (step and step["call"])
            if call:
                check(not failed, "failed_dependency")
                failed = receipts.get(call, {}).get("valid") is False
            path.append(
                dict(step=i, field=spec["field"], call=call, published=step is not None)
            )
            if terminal.get(t) == "complete" and not step:
                intact = False
        same(path, x["path"], "steps")
        if terminal.get(t) == "failed" and not any(
            p["call"] in receipts and not receipts[p["call"]]["valid"] for p in path
        ):
            intact = False
    same(sorted(client_gaps), result["client_gaps"], "client_gaps")
    same(result["scope"]["gateway_chain"], intact, "gateway_scope")
    same(result["scope"]["decision_evidence"], intact and decision, "decision_scope")
    same(
        result["scope"]["physical_chain"],
        intact
        and bool(calls)
        and all(hosts.get(c["wire"], {}).get("batches") for c in calls.values()),
        "physical_scope",
    )
    expected = resources(data, result["resources"], hosts)
    same(result["resources"]["total_device_ns"], expected if intact else None, "total")
    same(result["scope"]["full_cost"], expected is not None and intact, "cost_scope")
    same(
        result["counts"],
        dict(
            requests=len(tasks),
            observed_clients=sum(r["client"] is not None for r in tasks.values()),
            terminals=dict(Counter(terminal.values())),
            scheduled=len(by_call),
            bound_physical=len(hosts),
            physical=len(calls) if intact and len(hosts) == len(calls) else None,
            shared=shared,
        ),
        "counts",
    )
    return [
        "requests",
        "terminal",
        "step_edges",
        "participants",
        "call_wire_batch",
        "clock_local_union",
        "cost_scope",
    ]


def review(folder, seal):
    try:
        return review_files(folder, seal)
    except (TypeError, KeyError, IndexError, OverflowError, RecursionError) as error:
        raise ValueError("invalid_evidence_structure") from error


def review_files(folder, seal):
    check(not (folder / "seal.json").is_symlink(), "seal_link")
    raw = (folder / "seal.json").read_bytes()
    check(sha256(raw).hexdigest() == seal, "seal_digest")
    meta = decode(raw)
    expected = {"report.json", "summary.md", "input.json"}
    check(
        meta["schema"] == "bio.attribution-seal.v1" and set(meta["files"]) == expected,
        "seal_fields",
    )
    check(
        not folder.is_symlink()
        and {p.name for p in folder.iterdir()} == expected | {"seal.json"},
        "members",
    )
    content = {}
    for name in expected:
        p = folder / name
        check(p.is_file() and not p.is_symlink(), "file_kind")
        content[name] = p.read_bytes()
        same(
            meta["files"][name],
            dict(bytes=len(content[name]), sha256=sha256(content[name]).hexdigest()),
            "member_digest",
        )
    data, result = map(decode, [content["input.json"], content["report.json"]])
    check(result["benefit"] is None and result["release_authorized"] is None, "scope")
    if meta["mode"] == "compare":
        check(
            data["schema"] == "bio.deployment-pair.v1"
            and result["schema"] == "bio.identity-report.v1",
            "schema",
        )
        checked = identity(data, result)
    else:
        check(meta["mode"] == "trace", "mode")
        check(
            data["schema"] == "bio.attribution.v1"
            and result["schema"] == "bio.attribution-report.v1",
            "schema",
        )
        checked = execution(data, result)
    return {
        "checked": checked,
        "differences": [],
        "not_checked": [
            "external_authenticity",
            "raw_service_logs",
            "markdown_semantics",
            "all_possible_incomplete_chains",
            "selection_policy",
            "exhaustive_schema_validation",
            "all_gap_labels",
            "observed_authorization_inputs",
            "issuer_authorization",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(review(args.folder, args.sha256), sort_keys=True))
    except (
        OSError,
        TypeError,
        ValueError,
        KeyError,
        IndexError,
        RecursionError,
        OverflowError,
    ) as exc:
        print(
            json.dumps({"error": "review_failed", "category": type(exc).__name__}),
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
