"""Independent checks on sealed G11-G15 reports. No product imports or service calls."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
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
        if r[key] in indexed:
            same(indexed[r[key]], r, "key_conflict")
        indexed[r[key]] = r
    return indexed


def same(a, b, field):
    check(digest(a) == digest(b), field)


ORIGINS = {"historical", "local", "synthetic"}


def identifier(text, *, version=False):
    pattern = (
        r"[a-zA-Z0-9][a-zA-Z0-9_.+!-]{0,127}"
        if version
        else r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}"
    )
    return (
        isinstance(text, str)
        and not text.lower().startswith(
            ("sk-", "ghp_", "github_pat_", "bearer", "authorization")
        )
        and re.fullmatch(pattern, text) is not None
    )


def valid_pin(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def unique_ids(rows, label):
    # Identity records, unlike some transport events, are never retransmissions.
    check(isinstance(rows, list), label + "_list")
    seen = set()
    for row in rows:
        check(isinstance(row, dict) and identifier(row.get("id")), label + "_id")
        check(row["id"] not in seen, "duplicate_" + label)
        seen.add(row["id"])


def inventory_check(snapshot):
    check(
        isinstance(snapshot, dict)
        and set(snapshot) == {"id", "origin", "components"}
        and identifier(snapshot["id"])
        and snapshot["origin"] in ORIGINS,
        "snapshot_fields",
    )
    inventory = snapshot["components"]
    unique_ids(inventory, "component")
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

        check(
            set(row)
            == {
                "id",
                "role",
                "path",
                "capabilities",
                "declared",
                "installed",
                "loaded",
                "config",
            }
            and identifier(row["role"])
            and row["path"] in {"executed", "fallback", "disabled", "unknown"}
            and valid_pin(row["config"]),
            "component_fields",
        )
        caps = row["capabilities"]
        check(
            isinstance(caps, list)
            and all(map(identifier, caps))
            and len(caps) == len(set(caps)),
            "component_capabilities",
        )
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
            layer = row[k]
            if layer is not None:
                check(
                    isinstance(layer, dict)
                    and set(layer) == {"version", "sha256"}
                    and valid_pin(layer["sha256"])
                    and identifier(layer["version"], version=True),
                    "component_layer",
                )
            elif not off or k == "declared":
                issue("missing_" + k)
        for x, y in [("declared", "installed"), ("installed", "loaded")]:
            if row[x] and row[y] and row[x] != row[y]:
                issue(x + "_" + y + "_mismatch")
    return entries, issues


def identity(data, result):
    issues = []
    check(data["before"]["id"] != data["after"]["id"], "duplicate_snapshot")
    unique_ids(data["allow"], "allow")
    for entry in data["allow"]:
        check(
            set(entry) == {"id", "before", "after"}
            and all(
                entry[k] is None or valid_pin(entry[k]) for k in ("before", "after")
            ),
            "allow_binding",
        )
    same(result["origins"], [data[x]["origin"] for x in ("before", "after")], "origins")
    allowed = {v["id"]: (v["before"], v["after"]) for v in data["allow"]}
    pair = []
    for side in ("before", "after"):
        entries, problems = inventory_check(data[side])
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
        exposed = [
            {cap for cap in row["capabilities"] if row["path"] != "disabled"}
            if row
            else set()
            for row in (a, b)
        ]
        check(
            ("capability_binding" in entry["select"]) == bool(exposed[0] ^ exposed[1]),
            "capability_coverage",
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
    return [
        "unique_inventory_and_allow_ids",
        "distinct_snapshots",
        "component_pins",
        "layers",
        "paths",
        "admission",
        "blocker_bindings",
        "capability_coverage",
    ]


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


def number(value, field):
    check(type(value) is int and 0 <= value < 2**63, field)
    return value


def order(*events):
    sequence = [e["seq"] for e in events if e]
    check(all(x < y for x, y in zip(sequence, sequence[1:])), "event_order")


def facts(data, tasks, calls, hosts):
    """Index actual event records. Deduplicate transport repeats only."""
    check(
        len(tasks) == len(data["requests"]) == len({t["api"] for t in tasks.values()}),
        "api_identity",
    )
    wires = {c["wire"]: c for c in calls.values()}
    check(
        len(wires) == len(calls) == len(data["calls"]) and hosts.keys() <= wires.keys(),
        "wire_inventory",
    )
    check(
        len({h["physical"] for h in hosts.values()}) == len(hosts), "execution_identity"
    )
    for wire, host in hosts.items():
        same(host["endpoint"], wires[wire]["endpoint"], "host_endpoint")

    by_sequence = {}
    for record in data["events"]:
        seq = number(record["seq"], "sequence")
        if record["kind"] == "dispatch":
            # The same membership set can arrive in a different order.
            people = keyed(record["members"], "task")
            record = dict(record, members=[people[k] for k in sorted(people)])
        if seq in by_sequence:
            same(by_sequence[seq], record, "sequence_conflict")
        else:
            by_sequence[seq] = record
    streams = defaultdict(list)
    unique = set()
    last = 0
    for seq in sorted(by_sequence):
        e = by_sequence[seq]
        kind = e["kind"]
        at = number(e["at"], "gateway_time")
        check(at >= last, "gateway_order")
        last = at
        if "call" in e:
            check(e["call"] in calls, "unbound_call")
        if "task" in e:
            check(e["task"] in tasks, "unbound_task")
        if kind == "admit":
            same(e["api"], tasks[e["task"]]["api"], "admission_api")
            if e["due"] is not None:
                check(number(e["due"], "due") >= at, "due_before_admission")
        elif kind == "step":
            steps = tasks[e["task"]]["steps"]
            i = number(e["step"], "step_index")
            check(i < len(steps) and steps[i]["field"] == e["field"], "step_field")
        elif kind == "receipt":
            check(type(e["valid"]) is bool, "receipt_status")
            number(e["elapsed"], "receipt_elapsed")
        else:
            check(kind in {"terminal", "abort", "dispatch", "detach"}, "unknown_event")
        key = kind, e.get("task", e.get("call")), e.get("step")
        check(key not in unique, "multiple_facts")
        unique.add(key)
        streams[kind].append(e)
    return streams


def decision_proof(e, tasks, admissions):
    """Check the facts supporting one decision, including what is not established."""
    chosen = keyed(e["members"], "task")
    queue = e["candidates"]
    check(
        queue
        and queue[0] in chosen
        and chosen.keys() <= set(queue) <= tasks.keys()
        and len(queue) == len(set(queue)),
        "candidates",
    )
    times = [admissions.get(t, {}).get("due") for t in queue]
    deadlines = [t for t in times if t is not None]
    check(
        sorted(deadlines) == deadlines and all(t >= e["at"] for t in deadlines),
        "deadline_order",
    )
    specs = []
    budgets = []
    for task, row in chosen.items():
        i = number(row["step"], "member_step")
        plan = tasks[task]["steps"]
        check(i < len(plan) and plan[i]["field"] == row["field"], "member_projection")
        specs.append(plan[i])
        budgets.append(number(row["budget"], "step_budget"))
        due = admissions.get(task, {}).get("due")
        if due is not None:
            check(e["at"] + budgets[-1] <= due, "member_deadline")
    why = e["reason"]
    estimate = e["estimate"]
    cap = e["capability"]
    if estimate is not None:
        number(estimate, "estimate")
    check((why == "joint") == (len(chosen) > 1), "joint_size")
    if why != "joint":
        check(cap is None, "spurious_capability")
        if why == "alone":
            check(len(queue) == 1, "alone")
        if why == "over_budget":
            check(estimate is not None and estimate > budgets[0], "over_budget")
        if why == "no_estimate":
            check(estimate is None, "unexpected_estimate")
        return None not in times and why in {"alone", "over_budget"}
    check(
        estimate is not None and all(estimate <= budget for budget in budgets),
        "joint_budget",
    )
    check(all(x["share"] in ("allowed", "unknown") for x in specs), "joint_permission")
    keys = {x["key"] for x in specs if x["key"] is not None}
    check(len(keys) <= 1, "member_keys")
    if cap is None:
        return False
    check(
        cap["isolated"] is True and number(cap["expires"], "expiry") > e["at"],
        "joint_availability",
    )
    expected = {x["field"] for x in specs}
    check(
        set(cap["fields"]) == expected and len(cap["fields"]) == len(expected),
        "joint_fields",
    )
    check(all(k == cap["key"] for k in keys), "joint_key")
    return None not in times and all(
        x["key"] is not None and x["share"] == "allowed" for x in specs
    )


def audit_queue(streams, tasks):
    """Only a complete stream can certify the entire candidate set."""
    available = set()
    chronology = sorted(
        (e for events in streams.values() for e in events), key=lambda e: e["seq"]
    )
    for e in chronology:
        if e["kind"] == "admit":
            available.add(e["task"])
        elif e["kind"] == "dispatch":
            check(available == set(e["candidates"]), "ready_queue")
            available.difference_update(m["task"] for m in e["members"])
        elif e["kind"] == "terminal":
            available.discard(e["task"])
        elif e["kind"] == "step" and e["step"] + 1 < len(tasks[e["task"]]["steps"]):
            available.add(e["task"])


def audit_exits(call, members, release, receipt, abort, terminal, dispatch):
    # Count outstanding participants from the original roster at each recorded
    # departure. A surviving earlier cancellation can constrain a lost detach.
    drops = [r for r in release if r["call"] == call]
    leaving = {r["task"] for r in drops}
    for index, drop in enumerate(drops, 1):
        key = drop["task"]
        end = terminal.get(key)
        check(key in members, "foreign_departure")
        order(dispatch, drop, abort, receipt)
        order(drop, end)
        check(not end or end["state"] in {"cancelled", "timeout"}, "detached_outcome")
        earlier = sum(
            t in terminal
            and terminal[t]["seq"] < drop["seq"]
            and terminal[t]["state"] in {"cancelled", "timeout"}
            for t in members.keys() - leaving
        )
        same(drop["remaining"], len(members) - index - earlier, "remaining_members")
    if abort:
        for task in members.keys() - leaving:
            end = terminal.get(task)
            check(
                end and end["state"] in {"cancelled", "timeout"}, "abort_with_members"
            )
            order(end, abort)


def check_chronology(after, times):
    """Peel off possible last events, respecting each clock's remaining maximum."""
    earlier = defaultdict(list)
    for node, successors in after.items():
        for other in successors:
            earlier[other].append(node)
    buckets = defaultdict(lambda: defaultdict(set))
    for node, (domain, tick) in times.items():
        buckets[domain][tick].add(node)
    ticks = {domain: sorted(values) for domain, values in buckets.items()}

    def can_finish(node):
        if after[node]:
            return False
        if node not in times:
            return True
        domain, tick = times[node]
        return tick == ticks[domain][-1]

    # A tie permits any order consistent with the actual dependency edges.
    free = {n for n in after if can_finish(n)}
    while free:
        node = free.pop()
        del after[node]
        for parent in earlier[node]:
            after[parent].remove(node)
            if can_finish(parent):
                free.add(parent)
        if node in times:
            domain, tick = times[node]
            group = buckets[domain][tick]
            group.remove(node)
            if not group:
                levels = ticks[domain]
                levels.pop()
                if levels:
                    free.update(x for x in buckets[domain][levels[-1]] if not after[x])
    check(not after, "chronology")


def audit_timing(data, tasks, hosts, calls, streams, edges):
    """Rebuild precedence from the export, without using report paths or cost."""
    after = defaultdict(set)
    times = {}

    def stamp(key, clock, value):
        if value is not None:
            times[key] = (clock, number(value, "timestamp"))
            after.setdefault(key, set())

    def link(left, right):
        after[left].add(right)
        after.setdefault(right, set())

    # Name gateway facts by their semantic keys. A missing fact has no timestamp.
    by_seq = {}
    success = set()
    for kind, records in streams.items():
        for e in records:
            key = (kind, e.get("task", e.get("call")))
            if kind == "step":
                key += (e["step"],)
            stamp(key, data["gateway_clock"], e["at"])
            by_seq[e["seq"]] = key
            if kind == "dispatch":
                for task in e["candidates"]:
                    link(("client", task), key)
            if kind in {"receipt", "abort", "detach"}:
                link(("dispatch", e["call"]), key)
            if kind == "receipt" and e["valid"]:
                success.add(e["call"])
    ordered = [by_seq[i] for i in sorted(by_seq)]
    for a, b in zip(ordered, ordered[1:]):
        link(a, b)

    def feedback(c):
        return ("receipt" if c in success else "output", c)

    detached = {e["task"]: e["call"] for e in streams["detach"]}
    for t, req in tasks.items():
        client = req["client"]
        source = ("client", t)
        ready = ("admit", t)
        link(source, ready)
        end = ("terminal", t)
        leave = ("detach", t)
        link(ready, leave)
        link(leave, end)
        for i in range(len(req["steps"])):
            if (t, i) not in edges:
                continue
            c = edges[t, i]
            launch = ("dispatch", c)
            link(ready, launch)
            link(launch, leave)
            ready = ("step", t, i)
            link(feedback(c), ready)
            if client and client["state"] == "complete" and ("receipt", c) in times:
                link(("receipt", c), ("received", t))
        if t in detached and ("dispatch", detached[t]) not in times:
            link(ready, ("dispatch", detached[t]))
        if client:
            stamp(source, client["clock"], client["sent"])
            if client["state"] == "complete":
                stamp(("received", t), client["clock"], client["end"])
                link(ready, ("received", t))
            elif client["sent"] is not None and client["end"] is not None:
                check(client["sent"] <= client["end"], "client_time_order")
    for e in streams["detach"]:
        link(("admit", e["task"]), ("dispatch", e["call"]))
    for e in streams["terminal"]:
        if e["state"] == "complete":
            t = e["task"]
            for i in range(len(tasks[t]["steps"])):
                if (t, i) in edges:
                    link(("step", t, i), ("terminal", t))

    leases = keyed(data["intervals"], "lease")
    for tag, r in leases.items():
        for point in ("begin", "last", "end"):
            stamp((point, tag), r.get(point + "_clock", r["clock"]), r[point])
        link(("begin", tag), ("last", tag))
        link(("last", tag), ("end", tag))
    for call, meta in calls.items():
        launch = ("dispatch", call)
        link(launch, feedback(call))
        # Eliminate the hidden use point. [dispatch, output] must intersect
        # [begin, last] for each individual binding, including shared leases.
        for tag in hosts.get(meta["wire"], {}).get("leases", []):
            if tag in leases:
                link(("begin", tag), feedback(call))
                link(launch, ("last", tag))
    check_chronology(after, times)


def execution(data, result):
    same(data["origin"], result["origin"], "origin")
    same(data["run"], result["run"], "run")
    same(data["coverage"], result["resources"]["scope"], "cost_scope")
    same(data["snapshot_sha256"], result["snapshot_sha256"], "snapshot_id")
    snapshot = data["snapshot"]
    check(data["origin"] in ORIGINS, "origin")
    pin = data["snapshot_sha256"]
    check(pin is None or valid_pin(pin), "snapshot_pin")
    if snapshot is None:
        problems = [dict(reason="missing_snapshot")]
    else:
        _, problems = inventory_check(snapshot)
        check(snapshot["origin"] == data["origin"], "snapshot_origin")
        check(digest(snapshot) == pin, "bad_snapshot_pin")
    same(
        sorted(result["identity_gaps"], key=digest),
        sorted(problems, key=digest),
        "identity_gaps",
    )
    same(result["scope"]["snapshot_consistent"], not problems, "identity_scope")
    tasks = keyed(data["requests"], "task")
    hosts = keyed(data["hosts"], "wire")
    calls = keyed(data["calls"], "call")
    streams = facts(data, tasks, calls, hosts)
    admissions = keyed(streams["admit"], "task")
    finishes = keyed(streams["terminal"], "task")
    stops = keyed(streams["abort"], "call")
    drops = keyed(streams["detach"], "task")
    terminal = {e["task"]: e["state"] for e in streams["terminal"]}
    by_call = keyed(streams["dispatch"], "call")
    detach = {e["task"]: e["call"] for e in streams["detach"]}
    aborted = {e["call"] for e in streams["abort"]}
    completed = {(e["task"], e["step"]): e for e in streams["step"]}
    receipts = keyed(streams["receipt"], "call")
    edges = {}
    decision = bool(by_call)
    for e in by_call.values():
        if not decision_proof(e, tasks, admissions):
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
        receipt = receipts.get(k)
        abort = stops.get(k)
        order(e, abort, receipt)
        if abort and receipt:
            check(not receipt["valid"], "success_after_abort")
        if e:
            audit_exits(k, members, streams["detach"], receipt, abort, finishes, e)
            if e["reason"] == "disabled":
                check(
                    "reported_fallback_only" in x["gaps"]
                    and "reported_fallback_only" in result["gaps"],
                    "disabled_evidence",
                )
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
            order(admissions.get(t), e, finishes.get(t))
            if m["step"]:
                order(completed.get((t, m["step"] - 1)), e)
            if detach.get(t) != k and receipt and t in finishes:
                state = terminal[t]
                if (
                    state in {"cancelled", "timeout"}
                    and finishes[t]["seq"] < receipt["seq"]
                ):
                    intact = False
                else:
                    order(receipt, finishes[t])
                    if not receipt["valid"]:
                        check(state == "failed", "invalid_execution")
                    elif m["step"] == len(tasks[t]["steps"]) - 1:
                        check(state == "complete", "unpublished_success")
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
        order(admissions.get(t), drops.get(t), finishes.get(t))
        client = v["client"] or {}
        if client.get("state") == "complete" and t in terminal:
            check(terminal[t] == "complete", "client_status")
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
            call = edges.get((t, i))
            if step:
                # Use the actual projection, even when dispatch information was lost.
                if call:
                    same(step["call"], call, "step_origin")
                else:
                    check(step["call"] not in by_call, "foreign_step")
                    call = edges[t, i] = step["call"]
                    intact = False
                proof = receipts.get(call)
                check(proof is None or proof["valid"], "step_after_failure")
                order(
                    admissions.get(t),
                    by_call.get(call),
                    proof,
                    step,
                    drops.get(t),
                    finishes.get(t),
                )
                order(completed.get((t, i - 1)), step)
                if i == len(v["steps"]) - 1 and t in terminal:
                    check(terminal[t] == "complete", "published_failure")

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
    if intact:
        audit_queue(streams, tasks)
    audit_timing(data, tasks, hosts, calls, streams, edges)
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
        "admission_api",
        "step_edges",
        "receipt_order",
        "remaining_members",
        "reported_joint_conditions",
        *(["complete_ready_queue"] if intact else []),
        "host_endpoint",
        "same_domain_bounds",
        "cross_call_chronology",
        "snapshot_binding",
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


def read_archive(folder, seal):
    check(not (folder / "seal.json").is_symlink(), "seal_link")
    raw = (folder / "seal.json").read_bytes()
    check(sha256(raw).hexdigest() == seal, "seal_digest")
    meta = decode(raw)
    expected = {"report.json", "summary.md", "input.json"}
    check(
        set(meta) == {"schema", "mode", "files"}
        and meta["schema"] == "bio.attribution-seal.v1"
        and set(meta["files"]) == expected,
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
    return meta["mode"], decode(content["input.json"]), decode(content["report.json"])


def review_files(folder, seal):
    mode, data, result = read_archive(folder, seal)
    check(result["benefit"] is None and result["release_authorized"] is None, "scope")
    if mode == "compare":
        check(
            data["schema"] == "bio.deployment-pair.v1"
            and result["schema"] == "bio.identity-report.v1",
            "schema",
        )
        checked = identity(data, result)
    else:
        check(mode == "trace", "mode")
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
            "role_specific_test_completeness",
            "scheduler_policy_implementation",
            "estimate_provenance",
            "external_clock_calibration",
            "incomplete_ready_queue",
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
