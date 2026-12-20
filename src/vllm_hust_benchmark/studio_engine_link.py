"""Operator-side adapter for instrumented local completions. Never send or store the body."""

from hashlib import sha256
import re

from .studio_plan import decode, require
from .studio_results import digest

SCHEMA = "studio-engine-link/1"
FIELDS = set(
    "schema request_sha256 engine_sha256 response_sha256 wire_sha256 prompt_sha256 input_tokens "
    "clock_sha256 admitted_ns scheduled_ns first_ns cached_tokens".split()
)


def integer(x):
    return type(x) is int and 0 <= x < 2**63


def validate(row):
    require(isinstance(row, dict) and set(row) == FIELDS and row["schema"] == SCHEMA)
    for field in (
        "request_sha256",
        "engine_sha256",
        "wire_sha256",
        "prompt_sha256",
        "clock_sha256",
        "response_sha256",
    ):
        value = row[field]
        if field == "response_sha256" and value is None:
            continue
        require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value))
    n = row["input_tokens"]
    require(integer(n) and n > 0)
    a, s, t = row["admitted_ns"], row["scheduled_ns"], row["first_ns"]
    require(integer(a) and (s is None or integer(s) and s >= a))
    require(t is None or s is not None and integer(t) and t >= s)
    count = row["cached_tokens"]
    require(count is None or integer(count) and count <= n)


def observation(
    request_id,
    body,
    engine_id,
    prompt_ids,
    clock_id,
    admitted_ns,
    *,
    response_id=None,
    scheduled_ns=None,
    first_ns=None,
    cached_tokens=None,
):
    """Use the actual incoming bytes and engine input on one monotonic clock, no synthetic IDs."""
    require(
        isinstance(request_id, str)
        and re.fullmatch("[0-9a-f]{32}-(0|[1-9][0-9]{0,3})", request_id)
    )
    require(isinstance(body, bytes) and 0 < len(body) <= 64 << 20)
    for ident in (clock_id, engine_id) + (
        () if response_id is None else (response_id,)
    ):
        require(isinstance(ident, str) and 0 < len(ident) <= 256)
    require(
        isinstance(prompt_ids, list)
        and prompt_ids
        and all(integer(t) for t in prompt_ids)
    )
    require(digest(decode(body)["prompt"]) == digest(prompt_ids))
    row = dict(
        schema=SCHEMA,
        request_sha256=digest(request_id),
        wire_sha256=sha256(body).hexdigest(),
        engine_sha256=digest(engine_id),
        clock_sha256=digest(clock_id),
        prompt_sha256=digest(prompt_ids),
        input_tokens=len(prompt_ids),
        response_sha256=digest(response_id) if response_id is not None else None,
        admitted_ns=admitted_ns,
        scheduled_ns=scheduled_ns,
        first_ns=first_ns,
        cached_tokens=cached_tokens,
    )
    validate(row)
    return row


def bind(doc, raw):
    """Join optional observations only to submitted rows of an independently verified run."""
    require(isinstance(raw, bytes) and 0 < len(raw) <= 1 << 20 and raw.endswith(b"\n"))
    h = doc["header"]
    client = {
        r["event"]["request_id"]: r
        for r in doc["rows"]
        if r["event"]["submitted_ns"] is not None
    }
    rows = raw.splitlines()
    require(len(rows) <= len(client))
    used = set()
    clocks = set()
    joined = {}
    for line in rows:
        side = decode(line)
        validate(side)
        key = side["request_sha256"]
        require(key in client and side["engine_sha256"] not in used)
        used.add(side["engine_sha256"])
        clocks.add(side["clock_sha256"])
        r = client.pop(key)
        i = r["index"]
        require(key == digest(f"{doc['run_id']}-{i}"))
        require(side["wire_sha256"] == h["wire_sha256"][i] == r["wire_sha256"])
        require(side["prompt_sha256"] == h["prompt_sha256"][i])
        require(side["input_tokens"] == h["workload"]["plan"][i]["input_tokens"])
        require(r["event"]["input_tokens"] in (None, side["input_tokens"]))
        if r["response_id_sha256"] is not None:
            require(r["response_id_sha256"] == side["response_sha256"])
        if (
            side["cached_tokens"] is not None
            and r.get("reported_cached_tokens") is not None
        ):
            require(side["cached_tokens"] == r["reported_cached_tokens"])
        joined[i] = side
    require(len(clocks) == 1)
    return joined


def durations(doc, raw):
    """Reduce verified events to durations on each run's clock, keyed by plan identity."""
    matched = bind(doc, raw)
    result = {}
    for row in doc["rows"]:
        index = row["index"]
        if index not in matched:
            continue
        side = matched[index]
        key = doc["header"]["workload"]["plan"][index]["key"]
        require(row["event"]["key"] == key and key not in result)
        a, s, t = side["admitted_ns"], side["scheduled_ns"], side["first_ns"]
        result[key] = dict(
            queue_ns=None if s is None else s - a,
            after_schedule_ns=None if t is None else t - s,
            to_first_ns=None if t is None else t - a,
            cached_tokens=side["cached_tokens"],
        )
    require(len(result) == len(matched))
    return result
