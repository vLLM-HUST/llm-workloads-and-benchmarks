"""Validate causal links using only comparable timestamps and explicit event bindings."""

from collections import Counter, defaultdict

from ..bio_delivery.contract import name, record, require
from .contract import call, gateway, index, request
from .cost import account_hosts
from .identity import ORIGINS, digest, fingerprint, inspect_snapshot
from .timing import check_times


def check_decision(event, tasks, admits, gaps):
    candidates = event["candidates"]
    members = event["members"]
    chosen = {p["task"] for p in members}
    require(
        set(candidates) <= tasks.keys()
        and chosen <= set(candidates)
        and candidates[0] in chosen,
        "candidate_mismatch",
    )
    due = [admits.get(k, {}).get("due") for k in candidates]
    if None in due:
        gaps.add("unknown_deadline_order")
    known = [x for x in due if x is not None]
    require(known == sorted(known), "not_earliest")
    require(all(t >= event["at"] for t in known), "expired_candidate")
    specs = []
    for m in members:
        task = m["task"]
        plan = tasks[task]["steps"]
        require(
            m["step"] < len(plan) and plan[m["step"]]["field"] == m["field"],
            "wrong_step_field",
        )
        specs.append(plan[m["step"]])
        deadline = admits.get(task, {}).get("due")
        if deadline is not None:
            require(m["budget"] <= deadline - event["at"], "budget_outside_deadline")
    joint = event["reason"] == "joint"
    require(joint == (len(members) > 1), "sharing_forbidden")
    estimate = event["estimate"]
    if event["reason"] == "over_budget":
        require(
            estimate is not None and estimate > members[0]["budget"], "budget_reason"
        )
    if not joint:
        require(event["capability"] is None, "unexpected_joint_proof")
        if event["reason"] == "no_estimate":
            require(estimate is None, "estimate_present")
        if event["reason"] == "alone":
            require(len(candidates) == 1, "not_alone")
        elif event["reason"] != "over_budget":
            gaps.add("reported_fallback_only")
        return
    require(
        estimate is not None and estimate <= min(m["budget"] for m in members),
        "joint_budget",
    )
    require(all(s["share"] != "denied" for s in specs), "unauthorized_joint")
    keys = {s["key"] for s in specs if s["key"] is not None}
    require(len(keys) <= 1, "incompatible_members")
    cap = event["capability"]
    if any(s["share"] == "unknown" or s["key"] is None for s in specs):
        gaps.add("unverified_permission_or_input")
    if cap is None:
        gaps.add("unverified_capability")
    else:
        require(cap["isolated"] and event["at"] < cap["expires"], "unavailable_joint")
        require(
            keys <= {cap["key"]}
            and {p["field"] for p in members} == set(cap["fields"]),
            "capability_mismatch",
        )


def precedes(first, second, code):
    if first and second:
        require(first["seq"] < second["seq"], code)


def check_call(key, events, tasks, assigned, gaps):
    dispatch = events["dispatch"].get(key)
    receipt = events["receipt"].get(key)
    abort = events["abort"].get(key)
    precedes(dispatch, receipt, "receipt_before_dispatch")
    precedes(dispatch, abort, "abort_before_dispatch")
    precedes(abort, receipt, "late_abort")
    if not receipt:
        gaps.add("missing_receipt")
    if abort and receipt:
        require(not receipt["valid"], "successful_abort")
    if not dispatch:
        gaps.add("missing_dispatch")
        return
    check_decision(dispatch, tasks, events["admit"], gaps)
    remaining = set()
    for m in dispatch["members"]:
        task = m["task"]
        step = m["step"]
        remaining.add(task)
        require((task, step) not in assigned, "duplicate_execution")
        assigned[task, step] = key
        finish = events["terminal"].get(task)
        precedes(events["admit"].get(task), dispatch, "dispatch_before_admit")
        precedes(dispatch, finish, "dispatch_after_terminal")
        if step:
            prev = events["step"].get((task, step - 1))
            if not prev:
                gaps.add("missing_dependency")
            precedes(prev, dispatch, "dependency_not_ready")
        detach = events["detach"].get(task)
        if detach and detach["call"] == key:
            precedes(dispatch, detach, "detach_before_dispatch")
            precedes(detach, receipt, "detach_after_receipt")
            if finish:
                require(finish["state"] in ("cancelled", "timeout"), "bad_detach_state")
            require((task, step) not in events["step"], "published_after_detach")
        else:
            if not finish or not receipt:
                continue
            leaving = finish["state"] in ("cancelled", "timeout")
            if leaving and finish["seq"] < receipt["seq"]:
                gaps.add("missing_detach")
                continue
            precedes(receipt, finish, "terminal_before_receipt")
            if not receipt["valid"]:
                require(finish["state"] == "failed", "failed_execution")
            elif step + 1 == len(tasks[task]["steps"]):
                require(finish["state"] == "complete", "receipt_terminal_conflict")
    drops = sorted(
        (e for e in events["detach"].values() if e["call"] == key),
        key=lambda x: x["seq"],
    )
    for drop in drops:
        require(drop["task"] in remaining, "foreign_detach")
        # A terminal can survive a lost detach record. Use it only to bound
        # membership, never to synthesize the missing event or validate cost.
        for task in list(remaining):
            terminal = events["terminal"].get(task)
            if (
                terminal
                and terminal["seq"] < drop["seq"]
                and terminal["state"] in ("cancelled", "timeout")
                and task not in events["detach"]
            ):
                remaining.remove(task)
                gaps.add("missing_detach")
        remaining.remove(drop["task"])
        require(drop["remaining"] == len(remaining), "remaining_mismatch")
        precedes(drop, abort, "premature_abort")
    if remaining:
        if abort:
            require(
                all(
                    t in events["terminal"]
                    and events["terminal"][t]["state"] in ("cancelled", "timeout")
                    and events["terminal"][t]["seq"] < abort["seq"]
                    for t in remaining
                ),
                "abort_with_participants",
            )
            gaps.add("missing_detach")
    elif not abort:
        gaps.add("missing_abort")


def check_task(task, row, events, assigned, gaps):
    admit = events["admit"].get(task)
    terminal = events["terminal"].get(task)
    detach = events["detach"].get(task)
    if not admit:
        gaps.add("missing_admit")
    if not terminal:
        gaps.add("missing_terminal")
    precedes(admit, terminal, "terminal_before_admit")
    precedes(detach, terminal, "late_detach")
    path = []
    failed = False
    for i, spec in enumerate(row["steps"]):
        step = events["step"].get((task, i))
        key = assigned.get((task, i))
        if step:
            if not key:
                gaps.add("missing_dispatch")
                require(step["call"] not in events["dispatch"], "foreign_step")
            else:
                require(key == step["call"], "wrong_step_call")
            key = step["call"]
            require(step["field"] == spec["field"], "unauthorized_field")
            receipt = events["receipt"].get(key)
            if receipt:
                require(receipt["valid"], "step_after_failure")
                precedes(receipt, step, "step_before_receipt")
            precedes(events["dispatch"].get(key), step, "step_before_dispatch")
            precedes(admit, step, "step_before_admit")
            precedes(step, terminal, "step_after_terminal")
            precedes(step, detach, "step_after_detach")
            if i:
                precedes(events["step"].get((task, i - 1)), step, "step_reversed")
        elif (terminal and terminal["state"] == "complete") or (
            key
            and not (detach and detach["call"] == key)
            and events["receipt"].get(key, {}).get("valid")
        ):
            gaps.add("missing_step")
        if key:
            require(not failed, "failed_dependency")
            failed = events["receipt"].get(key, {}).get("valid") is False
        if key and detach:
            precedes(events["dispatch"].get(key), detach, "dispatch_after_detach")
        path.append(dict(step=i, field=spec["field"], call=key, published=bool(step)))
    if detach:
        require(
            not terminal or terminal["state"] in ("cancelled", "timeout"),
            "bad_detach_state",
        )
    if (
        terminal
        and terminal["state"] == "failed"
        and not any(
            p["call"] and not events["receipt"].get(p["call"], {}).get("valid", True)
            for p in path
        )
    ):
        gaps.add("missing_failure_path")
    if terminal and terminal["state"] == "rejected":
        require(not any(p["call"] for p in path), "executed_rejection")
    if (
        terminal
        and terminal["state"] == "complete"
        and admit
        and admit["due"] is not None
    ):
        require(terminal["at"] <= admit["due"], "complete_after_deadline")
    if (
        terminal
        and terminal["state"] == "timeout"
        and admit
        and admit["due"] is not None
    ):
        require(terminal["at"] >= admit["due"], "early_timeout")
    if terminal and terminal["state"] != "complete":
        require(not path[-1]["published"], "published_failed_task")
    if (
        terminal
        and terminal["state"] == "complete"
        and not all(p["call"] for p in path)
    ):
        gaps.add("incomplete_path")
    client = row["client"]
    latency = None
    if client is not None and client["state"] == "complete" and terminal:
        require(terminal["state"] == "complete", "client_server_conflict")
    if client and client["sent"] is not None and client["end"] is not None:
        latency = client["end"] - client["sent"]
    return dict(
        task=task,
        api=row["api"],
        group=row["group"],
        result=row["result"],
        path=path,
        terminal=terminal["state"] if terminal else None,
        detached=detach["call"] if detach else None,
        client=client["state"] if client else None,
        client_elapsed_ns=latency,
        client_gaps=["missing_client"]
        if not client
        else (["missing_client_times"] if latency is None else []),
        gaps=sorted(gaps),
    )


def check_ready(ordered, tasks, events, call_gaps):
    ready = set()
    uncertain = tasks.keys() - events["admit"].keys()
    for (task, i), step in events["step"].items():
        if step["call"] not in events["dispatch"]:
            uncertain.add(task)
    for decision in events["dispatch"].values():
        for member in decision["members"]:
            k = member["task"]
            if member["step"] and (k, member["step"] - 1) not in events["step"]:
                uncertain.add(k)
    for e in ordered:
        kind = e["kind"]
        if kind == "admit":
            ready.add(e["task"])
        elif kind == "step" and e["step"] + 1 < len(tasks[e["task"]]["steps"]):
            ready.add(e["task"])
        elif kind == "terminal":
            ready.discard(e["task"])
        elif kind == "dispatch":
            candidates = set(e["candidates"])
            if candidates != ready:
                require((candidates ^ ready) <= uncertain, "wrong_ready_set")
                call_gaps[e["call"]].add("unverified_ready")
            ready.difference_update(m["task"] for m in e["members"])


def trace(doc):
    record(
        doc,
        "schema origin run snapshot snapshot_sha256 coverage gateway_clock requests calls events hosts intervals",
    )
    require(doc["schema"] == "bio.attribution.v1", "trace_version")
    name(doc["run"])
    name(doc["gateway_clock"])
    require(doc["origin"] in ORIGINS, "invalid_origin")
    require(doc["coverage"] in ("slot", "allocation", "unknown"), "invalid_coverage")
    snapshot = doc["snapshot"]
    pin = doc["snapshot_sha256"]
    if pin is not None:
        digest(pin)
    if snapshot is None:
        identity = [dict(reason="missing_snapshot")]
    else:
        _, identity = inspect_snapshot(snapshot)
        require(
            snapshot["origin"] == doc["origin"] and fingerprint(snapshot) == pin,
            "wrong_snapshot",
        )
    tasks = index(doc["requests"], "task", request)
    require(tasks, "empty_requests")
    require(len({v["api"] for v in tasks.values()}) == len(tasks), "duplicate_api")
    groups = {}
    for task in tasks.values():
        require(
            groups.setdefault(task["result"], task["group"]) == task["group"],
            "result_group_mismatch",
        )
    calls = index(doc["calls"], "call", call)
    require(len({v["wire"] for v in calls.values()}) == len(calls), "duplicate_wire")
    ordered, events = gateway(doc["events"], tasks, calls)
    for task, i in events["step"]:
        require(i < len(tasks[task]["steps"]), "unexpected_step")
    cost, links = account_hosts(doc, calls)
    call_gaps = defaultdict(set)
    assigned = {}
    for key in sorted(calls):
        check_call(key, events, tasks, assigned, call_gaps[key])
    requests = [check_task(k, tasks[k], events, assigned, set()) for k in sorted(tasks)]
    check_ready(ordered, tasks, events, call_gaps)
    check_times(doc["gateway_clock"], tasks, ordered, events, requests, cost, links)
    joined = []
    for key, entry in sorted(calls.items()):
        decision = events["dispatch"].get(key, {})
        outcome = events["receipt"].get(key, {})
        joined.append(
            dict(
                **entry,
                host=links.get(key),
                reason=decision.get("reason"),
                participants=decision.get("members", []),
                candidates=decision.get("candidates", []),
                estimate_ns=decision.get("estimate"),
                elapsed_ns=outcome.get("elapsed"),
                valid=outcome.get("valid"),
                abort=key in events["abort"],
                gaps=sorted(call_gaps[key]),
            )
        )
    gaps = sorted({g for entry in requests + joined for g in entry["gaps"]})
    chain = not any(g.startswith("missing_") or g == "incomplete_path" for g in gaps)
    if not chain:
        cost["total_device_ns"] = None
        cost["gaps"].append(dict(reason="incomplete_gateway"))

    return dict(
        schema="bio.attribution-report.v1",
        run=doc["run"],
        origin=doc["origin"],
        snapshot_sha256=pin,
        identity_gaps=identity,
        client_gaps=sorted({g for task in requests for g in task["client_gaps"]}),
        counts=dict(
            requests=len(tasks),
            terminals=dict(
                sorted(Counter(t["state"] for t in events["terminal"].values()).items())
            ),
            observed_clients=sum(bool(t["client"]) for t in tasks.values()),
            scheduled=len(events["dispatch"]),
            bound_physical=cost["physical_calls"],
            physical=cost["physical_calls"]
            if len(calls) == cost["physical_calls"] and chain
            else None,
            shared=sum(len(c["participants"]) > 1 for c in joined),
        ),
        requests=requests,
        calls=joined,
        resources=cost,
        gaps=gaps,
        scope=dict(
            snapshot_consistent=not identity,
            gateway_chain=chain,
            decision_evidence=bool(joined) and not gaps,
            physical_chain=chain
            and bool(joined)
            and all(c["host"] and c["host"]["batches"] for c in joined),
            full_cost=cost["total_device_ns"] is not None,
        ),
        benefit=None,
        release_authorized=None,
    )
