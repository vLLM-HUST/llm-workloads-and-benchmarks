"""Validate a frozen manifest and its observations before aggregating any rows."""

from dataclasses import dataclass
from hashlib import sha256
import re

from ..bio_io import strict_json


class Invalid(ValueError):
    """Only fixed reason codes may cross the CLI boundary."""


def require(ok, code):
    if not ok:
        raise Invalid(code)


def decode(raw):
    try:
        return strict_json(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        raise Invalid("invalid_json") from None


def record(value, required, optional=""):
    keys = set(required.split())
    require(isinstance(value, dict), "invalid_object")
    require(keys <= value.keys(), "missing_key")
    require(value.keys() <= keys.union(optional.split()), "unexpected_key")


def array(value):
    require(isinstance(value, list), "invalid_array")
    return value


def name(value):
    require(
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", value)
        and not value.lower().startswith(
            ("sk-", "ghp_", "github_pat_", "bearer", "authorization")
        ),
        "invalid_identifier",
    )
    return value


def fields(values):
    unique = frozenset(name(v) for v in array(values))
    require(len(unique) == len(values), "duplicate_field")
    return unique


def tick(value):
    require(type(value) is int and 0 <= value <= 2**63 - 1, "invalid_time")
    return value


@dataclass(frozen=True)
class Target:
    group: str
    arrival: int
    due: int
    fields: frozenset[str]
    criterion: str | None


@dataclass(frozen=True)
class Observation:
    result: str
    request: str | None
    outcome: str
    sent: int | None
    first: int | None
    end: int | None
    fields: frozenset[str]


def plan(raw):
    doc = decode(raw)
    record(doc, "schema unit manifest")
    require(doc["schema"] == "bio.delivery-plan.v1", "plan_version")
    require(doc["unit"] in ("tick", "ns", "ms"), "invalid_unit")
    targets = {}
    for row in array(doc["manifest"]):
        record(row, "group result arrival due fields", "criterion")
        key = name(row["result"])
        require(key not in targets, "duplicate_result")
        arrival, due = tick(row["arrival"]), tick(row["due"])
        require(arrival <= due, "deadline_before_arrival")
        required = fields(row["fields"])
        require(required, "empty_fields")
        criterion = row.get("criterion")
        targets[key] = Target(
            name(row["group"]),
            arrival,
            due,
            required,
            None if criterion is None else name(criterion),
        )
    return doc["unit"], targets


def observation(row, targets):
    record(row, "attempt result fields", "request outcome sent first end")
    key = name(row["result"])
    require(key in targets, "unplanned_result")
    request = row.get("request")
    if request is not None:
        name(request)
    outcome = row.get("outcome")
    if outcome is None:
        outcome = "unfinished"
    require(
        outcome
        in (
            "delivered",
            "failed",
            "timeout",
            "rejected",
            "cancelled",
            "not_sent",
            "unfinished",
        ),
        "invalid_outcome",
    )
    sent, first, end = (row.get(k) for k in ("sent", "first", "end"))
    present = [tick(t) for t in (sent, first, end) if t is not None]
    require(
        present == sorted(present)
        and (not present or present[0] >= targets[key].arrival),
        "time_order",
    )
    actual = fields(row["fields"])
    if outcome == "not_sent":
        require(not present and not actual and request is None, "unsent_observation")
    elif outcome == "unfinished":
        require(end is None, "unfinished_with_end")
    else:
        require(end is not None, "terminal_without_end")
    return Observation(key, request, outcome, sent, first, end, actual)


def read(plan_bytes, event_bytes):
    unit, targets = plan(plan_bytes)
    doc = decode(event_bytes)
    record(doc, "schema plan_sha256 attempts", "quality allocations")
    require(doc["schema"] == "bio.delivery-events.v1", "event_version")
    require(doc["plan_sha256"] == sha256(plan_bytes).hexdigest(), "plan_digest")
    attempts = {}
    request_members, sent_at = set(), {}
    for row in array(doc["attempts"]):
        item = observation(row, targets)
        key = name(row["attempt"])
        require(key not in attempts, "duplicate_attempt")
        if item.request is not None:
            member = (item.request, item.result)
            require(member not in request_members, "request_conflict")
            request_members.add(member)
            if item.sent is not None:
                require(
                    sent_at.setdefault(item.request, item.sent) == item.sent,
                    "request_conflict",
                )
        attempts[key] = item

    # A physical request has one send instant. Intersect all member bounds
    # after parsing, so input order cannot conceal a contradiction. Never
    # copy an inferred timestamp into an observation or its latency samples.
    lower, upper = {}, {}
    for item in attempts.values():
        key = item.request
        if key is None:
            continue
        lower[key] = max(lower.get(key, 0), targets[item.result].arrival)
        for stamp in (item.first, item.end):
            if stamp is not None:
                upper[key] = min(upper.get(key, stamp), stamp)
    # A known send collapses the feasible interval to a single point.
    earliest_send = lower | sent_at
    for key, earliest in lower.items():
        require(
            earliest <= earliest_send[key] <= upper.get(key, 2**63 - 1),
            "request_conflict",
        )

    quality = {}
    for row in array(doc.get("quality", [])):
        record(row, "attempt criterion verdict")
        key = name(row["attempt"])
        require(key in attempts, "orphan_quality")
        require(key not in quality, "duplicate_quality")
        item = attempts[key]
        require(item.outcome == "delivered", "quality_without_delivery")
        require(
            name(row["criterion"]) == targets[item.result].criterion,
            "criterion_mismatch",
        )
        require(row["verdict"] in ("pass", "fail", "unknown"), "invalid_verdict")
        quality[key] = row["verdict"]

    intervals = []
    for row in array(doc.get("allocations", [])):
        record(row, "device begin", "release")
        begin, release = tick(row["begin"]), row.get("release")
        if release is not None:
            require(tick(release) > begin, "invalid_interval")
        intervals.append((name(row["device"]), begin, release))
    return unit, targets, attempts, quality, intervals, earliest_send
