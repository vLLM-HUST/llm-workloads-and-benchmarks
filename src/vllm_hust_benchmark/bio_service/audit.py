"""Reconcile raw HTTP and engine observations without a running service."""

from collections import Counter
from ..bio_acquire import require
from ..bio_catalog import digest
from .common import identity, load, rows, verify_seal
from .oracle import score, body_for


def ordered(*values):
    require(
        all(type(t) is int and t > 0 for t in values)
        and list(values) == sorted(values),
        "Invalid event chronology",
    )


def unique(data):
    result = {r["id"]: r for r in data}
    require(len(result) == len(data), "Duplicate request ID")
    return result


def reconcile(clients, server, fixture, ready, stop, limit):
    client = unique(clients)
    peer = unique(server)
    require(client and set(client) == set(peer), "Client/server request mismatch")
    # The front-door policy is based on overlapping HTTP requests, not on
    # the number of requests submitted by the load generator.
    active = set()
    timeline = [(s["received"], 1, s["id"]) for s in server] + [
        (s["closed"], 0, s["id"]) for s in server
    ]
    for _, opening, uid in sorted(timeline):
        if opening:
            require(
                peer[uid]["active_before"] == len(active), "Incorrect HTTP concurrency"
            )
            active.add(uid)
        else:
            require(uid in active, "HTTP response precedes request")
            active.remove(uid)
    natives = set()
    out = []
    for uid, c in client.items():
        s = peer[uid]
        item = fixture["cases"][c["case"]]
        require(
            s["input_sha256"] == identity(body_for(item, c["action"])), "Input mismatch"
        )
        ordered(ready, c["started"], c["sent"], c["ended"], stop)
        ordered(c["started"], s["received"], s["responding"], s["closed"], stop)
        state = c["state"]
        code = s["status"]
        require(
            (code == 429) == (s["active_before"] >= limit), "Inconsistent admission"
        )
        record = dict(
            id=uid,
            case=c["case"],
            state=state,
            server=code,
            latency_ms=(c["ended"] - c["started"]) / 1e6,
        )
        if state in ("ok", "rejected", "error") and "body" in c:
            require(
                c["echo"] == uid
                and c["status"] == code
                and c["response_sha256"] == s["response_sha256"]
                and identity(c["body"]) == s["body_sha256"],
                "Response mismatch",
            )
            ordered(s["responding"], c["ended"])
            require(
                state
                == (
                    "ok"
                    if code == 200
                    else "rejected"
                    if 400 <= code < 500
                    else "error"
                ),
                "Invalid client terminal state",
            )
        else:
            require(
                state in ("cancelled", "timeout", "error") and "body" not in c,
                "Invalid lost response",
            )
        if code == 200:
            events = s["events"]
            require(
                [e[0] for e in events] == ["queued", "admit", "added", "finished"],
                "Incomplete admission events",
            )
            native = events[1][2]
            require(
                native
                and native not in natives
                and events[0][2] is None
                and all(e[2] == native for e in events[1:]),
                "Native identity mismatch",
            )
            natives.add(native)
            queued, start, added, done = (e[1] for e in events)
            ordered(s["received"], queued, start, added, done, s["responding"])
            record.update(
                queue_ms=(start - queued) / 1e6,
                engine_ms=(done - start) / 1e6,
                native=native,
                admit=start,
                finish=done,
            )
            if state == "ok":
                record["quality"] = score(item, c["body"])
        else:
            require(code >= 400 and not s["events"], "Unexpected rejected work")
        out.append(record)
    return out


def verify_lifecycle(root, plan, fixture):
    bound, ready, stopped, closed = [
        load(root / (k + ".json")) for k in ("bound", "ready", "stopped", "exit")
    ]
    require(
        len({p["pid"] for p in (bound, ready, stopped, closed)}) == 1
        and closed["code"] == 0,
        "Inconsistent process lifecycle",
    )
    require(ready["health"]["profile"] == fixture["model"], "Wrong service profile")
    if plan["cpus"]:
        require(plan["cpus"]["selected"] == bound["cpus"], "CPU placement mismatch")
    ordered(
        plan["frozen"],
        ready["start"],
        bound["construct"],
        bound["built"],
        ready["ready"],
        stopped["stopped"],
        closed["end"],
    )
    require(
        load(root / "freeze.json")
        == dict(plan=digest(root / "plan.json"), oracle=digest(root / "oracle.json"))
        and plan["oracle"] == identity(fixture),
        "Plan or reference changed",
    )
    for f in ("before", "after"):
        obs = load(root / (f + ".json"))
        require(
            obs["device"] == plan["device"] and obs["state"] == "idle", "Device changed"
        )
    sensors = rows(root / "telemetry.jsonl")
    meta = load(root / "telemetry.json")
    require(
        meta["device"] == plan["device"]
        and meta["sha256"] == digest(root / "telemetry.jsonl")
        and sensors
        and sensors[0]["start_ns"] < ready["ready"]
        and sensors[-1]["end_ns"] >= ready["ready"],
        "Incomplete device observation",
    )
    return (
        ready["ready"],
        stopped["stopped"],
        dict(
            ready_ms=(ready["ready"] - ready["start"]) / 1e6,
            construct_ms=(bound["built"] - bound["construct"]) / 1e6,
            samples=len(sensors),
        ),
    )


def audit_memory(windows, start, stop):
    workers = set()
    prior = start
    for w in windows:
        a, b = w["before"], w["after"]
        ordered(prior, a["ns"], w["begin"], w["end"], b["ns"], stop)
        prior = b["ns"]
        for sample in (a, b):
            obs = sample["worker"]
            require(
                not sample["active"]
                and obs["rss_bytes"] > 0
                and 0
                < obs["allocated_bytes"]
                <= obs["reserved_bytes"]
                <= obs["peak_reserved_bytes"]
                and obs["allocated_bytes"]
                <= obs["peak_allocated_bytes"]
                <= obs["peak_reserved_bytes"],
                "Invalid memory observation",
            )
            workers.add((obs["pid"], obs["pid_start_ticks"]))
    require(len(workers) == 1, "Worker changed during service")


def rebuild(root):
    from .run import probe_schedule

    plan = load(root / "plan.json")
    fixture = load(root / "oracle.json")
    ready, stop, lifecycle = verify_lifecycle(root, plan, fixture)
    windows = rows(root / "windows.jsonl")
    audit_memory(windows, ready, stop)
    clients = rows(root / "client.jsonl")
    server = rows(root / "server.jsonl")
    records = reconcile(clients, server, fixture, ready, stop, plan["limit"])
    totals = dict(
        sent=len(records),
        states=dict(Counter(r["state"] for r in records)),
        checked=sum("quality" in r for r in records),
        failed=sum(not r["quality"]["passed"] for r in records if "quality" in r),
    )
    if plan["mode"] == "probe":
        spec = probe_schedule(fixture)
        require(
            len(windows) == 1
            and spec == plan["schedule"]
            and [(c["id"], c["case"], c["action"]) for c in clients]
            == [tuple(t) for t in spec],
            "Incomplete probe plan",
        )
        w = windows[0]
        for r, c in zip(records, clients, strict=True):
            ordered(w["begin"], c["started"], c["ended"], w["end"])
            expect = {
                "invalid": ("rejected", 400),
                "call": ("ok", 200),
                "cancel": ("cancelled", 200),
                "timeout": ("timeout", 200),
            }
            require(
                (c["state"], r["server"]) == expect[c["action"]],
                "Probe outcome differs",
            )
        details = dict(requests=records)
    elif plan["mode"] == "capacity":
        from .capacity import capacity

        details = capacity(root, plan, windows, fixture, clients, records)
    elif plan["mode"] == "stress":
        from .stability import stress

        details = stress(root, plan, windows, fixture, clients, records)
    else:
        raise ValueError("Unknown campaign")
    require(
        totals["checked"]
        and totals["checked"] == totals["states"].get("ok", 0)
        and not totals["failed"],
        "Service quality failed",
    )
    return dict(
        schema="bio.http.report.v1",
        mode=plan["mode"],
        passed=True,
        source=plan["source"],
        device=plan["device"],
        oracle=plan["oracle"],
        lifecycle=lifecycle,
        totals=totals,
        **details,
    )


def verify(root, expected=None):
    if (root / "study.json").exists():
        from .stability import verify_study

        return verify_study(root, expected)
    checksum = verify_seal(root, expected)
    result = rebuild(root)
    require(
        result == load(root / "report.json"), "Published result differs from replay"
    )
    return dict(
        passed=True, seal=checksum, mode=result["mode"], totals=result["totals"]
    )
