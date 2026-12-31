"""One closed-world run per document. Names are export-time pseudonyms."""

from ..bio_delivery.contract import array, fields, name, record, require, tick
from .identity import digest


STATES = ("complete", "failed", "cancelled", "timeout", "rejected")
REASONS = (
    "joint",
    "alone",
    "disabled",
    "expired",
    "not_authorized",
    "not_isolatable",
    "unsupported_version",
    "unsupported_fields",
    "no_capability",
    "different_input",
    "no_estimate",
    "over_budget",
    "no_partner",
    "different_operation",
)
PAYLOADS = {
    "admit": "task api due",
    "dispatch": "call reason candidates estimate members capability",
    "receipt": "call valid elapsed",
    "step": "task call step field",
    "detach": "task call remaining",
    "abort": "call",
    "terminal": "task state",
}


def optional_time(value):
    if value is not None:
        tick(value)


def index(items, key, validate, *, repeat=False):
    out = {}
    for row in array(items):
        validate(row)
        label = name(row[key])
        require(
            label not in out or (repeat and out[label] == row), "conflicting_" + key
        )
        out[label] = row
    return out


def request(row):
    record(row, "task api group result steps client")
    for k in ("api", "group", "result"):
        name(row[k])
    require(array(row["steps"]), "no_steps")
    for spec in row["steps"]:
        record(spec, "field key share")
        name(spec["field"])
        if spec["key"] is not None:
            digest(spec["key"])
        require(spec["share"] in ("allowed", "denied", "unknown"), "invalid_permission")
    client = row["client"]
    if client is not None:
        record(client, "state sent end clock")
        name(client["clock"])
        require(client["state"] in STATES, "invalid_client_state")
        optional_time(client["sent"])
        optional_time(client["end"])
        if client["sent"] is not None and client["end"] is not None:
            require(client["sent"] <= client["end"], "negative_client_interval")


def call(row):
    record(row, "call wire endpoint")
    name(row["wire"])
    name(row["endpoint"])


def member(row):
    record(row, "task step field budget")
    name(row["field"])
    tick(row["step"])
    tick(row["budget"])


def dispatch(event):
    require(event["reason"] in REASONS, "invalid_reason")
    require(fields(event["candidates"]), "no_candidates")
    optional_time(event["estimate"])
    cap = event["capability"]
    if cap is not None:
        record(cap, "key fields expires isolated")
        digest(cap["key"])
        require(fields(cap["fields"]), "no_capability_fields")
        tick(cap["expires"])
        require(type(cap["isolated"]) is bool, "bad_isolation")
    members = index(event["members"], "task", member, repeat=True)
    require(members, "empty_dispatch")
    return {**event, "members": [members[k] for k in sorted(members)]}


def gateway(items, tasks, calls):
    events, by_kind = {}, {kind: {} for kind in PAYLOADS}
    for event in array(items):
        require(
            isinstance(event, dict) and name(event.get("kind")) in PAYLOADS,
            "invalid_event",
        )
        kind = event["kind"]
        record(event, "kind seq at " + PAYLOADS[kind])
        seq = tick(event["seq"])
        tick(event["at"])
        if "task" in event:
            require(name(event["task"]) in tasks, "unknown_task")
        if "call" in event:
            require(name(event["call"]) in calls, "unknown_call")
        if kind == "admit":
            require(name(event["api"]) == tasks[event["task"]]["api"], "api_mismatch")
            optional_time(event["due"])
            if event["due"] is not None:
                require(event["due"] >= event["at"], "admit_after_deadline")
        if kind == "dispatch":
            event = dispatch(event)
        if kind == "step":
            tick(event["step"])
            name(event["field"])
        if kind == "detach":
            tick(event["remaining"])
        if kind == "receipt":
            require(type(event["valid"]) is bool, "bad_receipt")
            tick(event["elapsed"])
        if kind == "terminal":
            require(event["state"] in STATES, "invalid_terminal")
        if seq in events:
            require(event == events[seq], "sequence_conflict")
            continue
        key = event.get("task", event.get("call"))
        if kind == "step":
            key = (key, event["step"])
        require(key not in by_kind[kind], "duplicate_" + kind)
        events[seq] = event
        by_kind[kind][key] = event
    ordered = [events[k] for k in sorted(events)]
    require(
        all(a["at"] <= b["at"] for a, b in zip(ordered, ordered[1:])),
        "gateway_clock_reversed",
    )
    return ordered, by_kind
