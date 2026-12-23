"""Reconcile both sides, keeping overlapping markers out of the additive timeline."""

import hashlib
import json
from ..bio_acquire import require
from ..bio_service.common import identity
from ..bio_service.audit import ordered
from ..bio_extension.review import classify


def phases(row, server, route, spec, seen):
    """Durations tile [planned arrival, complete response] without adding percentiles.

    The final write in the client may return after the first read in the server.
    It is an independent lateness marker, never a boundary between two hosts.
    """
    native = spec["mode"] == "native"
    initial = row["due"] or row["dispatched"]
    marks = [("dispatch", row["dispatched"]), ("executor", row["started"])]
    if native:
        ordered(row["started"], server["received"], row["sent"])
        require(row["ended"] == server["returned"], "Different completion")
        marks.append(("invoke", row["sent"]))
    else:
        ordered(
            row["started"],
            server["received"],
            server["responding"],
            row["headers"],
            row["ended"],
        )
        ordered(server["responding"], server["closed"])
        ordered(row["sent"], row["headers"])
        marks.append(("ingress", server["received"]))
    events = server["events"]
    if not spec["trace"]:
        require(not events, "Unexpected observer")
    if events and row["status"] == 200:
        if route == "/generate":
            labels = ["queued", "admit", "added", "finished"]
            stages = ["prepare", "queue", "admission", "engine_residence"]
            uid = events[1][2]
            require(
                uid and uid not in seen and all(v[2] == uid for v in events[1:]),
                "Reused or mismatched engine ID",
            )
            seen.add(uid)
        else:
            labels = ["queued", "acquired", "released"]
            stages = ["prepare", "lock_wait", "lock_held"]
        require(
            [v[0] for v in events] == labels, "Incomplete or unordered native trace"
        )
        marks.extend((label, e[1]) for label, e in zip(stages, events, strict=True))
        tail = "response_preparation" if not native else "native_return"
    else:
        tail = "unresolved"
    if native:
        marks.append((tail, row["ended"]))
    else:
        marks.extend([(tail, server["responding"]), ("response_read", row["ended"])])
    ordered(initial, *(t for _, t in marks))
    durations = {}
    last = initial
    for label, t in marks:
        durations[label] = t - last
        last = t
    require(sum(durations.values()) == row["ended"] - initial, "Timeline not closed")
    return durations


def limit_origin(spec, server, limit):
    origin = server["origin"]
    if spec["mode"] == "calibration":
        require(
            origin == "echo" and server["status"] == 200, "Calibration reached handler"
        )
    elif spec["mode"] == "limited" and server["active_before"] >= limit:
        require(
            origin == "benchmark" and server["status"] == 429 and not server["events"],
            "Invalid front-door decision",
        )
    else:
        require(origin == "service", "Unexpected admission policy")
    return origin


def concurrency(records):
    timeline = []
    for s in records:
        if "closed" in s:
            timeline.extend(
                [
                    (s["received"], 1, s["id"], s["active_before"]),
                    (s["closed"], 0, s["id"], None),
                ]
            )
    active = set()
    for _, opening, uid, count in sorted(timeline):
        if opening:
            require(
                len(active) == count and uid not in active, "Ingress count mismatch"
            )
            active.add(uid)
        else:
            require(uid in active, "Unmatched completion")
            active.remove(uid)
    require(not active, "Unclosed service requests")


def reconcile(c, s, due, case, plan, spec, window, seen, read_body):
    require(c["case"] == case and c["due"] == due, "Workload or arrival changed")
    ordered(
        due or window["begin"],
        c["dispatched"],
        c["started"],
        c["ended"],
        window["drained"],
    )
    request = dict(
        id=c["id"],
        case=case,
        state=c["state"],
        origin="none",
        due=due,
        ended=c["ended"],
        inside=c["ended"] <= window["end"],
        phases_ns={},
        late=False,
        lag_ns=None,
        valid=False,
        units=0,
        total_ns=c["ended"] - (due or c["dispatched"]),
        trace_gap=False,
    )
    if c["state"] == "missed":
        require(
            s is None and c["sent"] is None and due and c["started"] >= window["end"],
            "False missed arrival",
        )
        return request
    require(
        s and s["id"] == c["id"] and c["status"] == s.get("status", 200),
        "Detached response",
    )
    ordered(c["started"], c["sent"], c["ended"])
    state = (
        "ok" if c["status"] == 200 else "rejected" if c["status"] == 429 else "error"
    )
    require(c["state"] == state, "Wrong outcome")
    native = spec["mode"] == "native"
    if native:
        require(
            "closed" not in s and "origin" not in s and c["status"] == 200,
            "Unexpected native transport",
        )
        origin = "native"
    else:
        require(
            c["echo"] == c["id"] and c["response_sha256"] == s["response_sha256"],
            "Wrong wire identity",
        )
        ordered(s["closed"], window["after"]["ns"])
        origin = limit_origin(spec, s, plan["limit"])
    elapsed = phases(c, s, plan["route"], spec, seen)
    valid, units = read_body(c, s, case, origin)
    lag = (c["sent"] - due) if due else None
    return request | dict(
        valid=valid,
        units=units,
        origin=origin,
        lag_ns=lag,
        late=lag is not None and lag > plan["settings"]["late_ms"] * 10**6,
        phases_ns=elapsed,
        trace_gap=spec["trace"] and state == "ok" and not s["events"],
    )


def verifier(root, plan, fixture):
    checked = {}
    files = {p.name for p in (root / "responses").iterdir()}

    def verify(c, s, case, origin):
        key = c["response_sha256"]
        require(key in files, "Unknown body")
        if origin != "native":
            require(
                s["input_sha256"] == identity(fixture["cases"][case]["payload"]),
                "Request mismatch",
            )
        index = (key, case, origin, c["status"])
        if index not in checked:
            raw = (root / "responses" / key).read_bytes()
            require(hashlib.sha256(raw).hexdigest() == key, "Response bytes differ")
            ok, units = False, 0
            if origin == "echo":
                ok = raw == b"x" * plan["echo_bytes"]
            elif origin == "benchmark":
                require(
                    json.loads(raw) == dict(reason="front_door_limit"),
                    "Unknown rejection",
                )
            elif c["status"] == 200:
                ok, units = classify(plan["route"], case, fixture, json.loads(raw))
            checked[index] = (ok, units, len(raw))
        valid, units, size = checked[index]
        require(c["size"] == size, "Response size differs")
        return valid, units

    def finish():
        require(files == {i[0] for i in checked}, "Unreferenced responses")

    return verify, finish
