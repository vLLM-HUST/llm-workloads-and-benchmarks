"""Bind observed, non-repeated prompt-token grants to a single scheduler clock."""

from collections import defaultdict
import re

from .studio_engine_link import integer, validate
from .studio_plan import decode, require
from .studio_results import digest

SCHEMA = "studio-prefill-grant/1"
KEYS = set(
    "schema request_sha256 engine_sha256 clock_sha256 batch_sha256 at_ns budget tokens start_token".split()
)


def observation(
    request_id, engine_id, clock_id, batch_id, at_ns, budget, tokens, start_token
):
    """The batch ID must be unique per scheduler iteration. Exclude cache hits and decode."""
    require(
        all(
            isinstance(s, str) and 0 < len(s) <= 256
            for s in (request_id, engine_id, clock_id, batch_id)
        )
    )
    require(re.fullmatch("[0-9a-f]{32}-(0|[1-9][0-9]{0,3})", request_id))
    row = dict(
        schema=SCHEMA,
        request_sha256=digest(request_id),
        engine_sha256=digest(engine_id),
        clock_sha256=digest(clock_id),
        batch_sha256=digest(batch_id),
        at_ns=at_ns,
        budget=budget,
        tokens=tokens,
        start_token=start_token,
    )
    check(row)
    return row


def check(row):
    require(isinstance(row, dict) and set(row) == KEYS and row["schema"] == SCHEMA)
    for k in ("request_sha256", "engine_sha256", "clock_sha256", "batch_sha256"):
        require(isinstance(row[k], str) and re.fullmatch("[a-f0-9]{64}", row[k]))
    require(
        all(integer(row[k]) for k in ("at_ns", "budget", "tokens", "start_token"))
        and 0 < row["tokens"] <= row["budget"]
    )


def bind(matched, raw):
    """Use only links already joined to a verified client run by studio_engine_link.bind."""
    require(isinstance(raw, bytes) and 0 < len(raw) <= 8 << 20 and raw.endswith(b"\n"))
    for row in matched.values():
        validate(row)
    index = {r["request_sha256"]: i for i, r in matched.items()}
    require(
        len(index) == len(matched)
        and len({r["clock_sha256"] for r in matched.values()}) == 1
    )
    require(len({r["engine_sha256"] for r in matched.values()}) == len(matched))
    groups = {}
    members = defaultdict(set)
    amounts = defaultdict(int)
    first = {}
    segments = defaultdict(list)
    for line in raw.splitlines():
        grant = decode(line)
        check(grant)
        key = grant["request_sha256"]
        require(key in index)
        i = index[key]
        link = matched[i]
        require(all(link[k] == grant[k] for k in ("engine_sha256", "clock_sha256")))
        batch = grant["batch_sha256"]
        at, budget, n = grant["at_ns"], grant["budget"], grant["tokens"]
        require(
            link["scheduled_ns"] is not None
            and link["scheduled_ns"] <= at
            and (link["first_ns"] is None or at <= link["first_ns"])
        )
        info = groups.setdefault(batch, dict(at=at, budget=budget, used=0))
        require(
            info["at"] == at and info["budget"] == budget and batch not in members[i]
        )
        info["used"] += n
        require(info["used"] <= budget)
        members[i].add(batch)
        lo = grant["start_token"]
        require((link["cached_tokens"] or 0) <= lo and lo + n <= link["input_tokens"])
        segments[i].append((at, lo, lo + n))
        amounts[i] += n
        require(amounts[i] <= link["input_tokens"] - (link["cached_tokens"] or 0))
        first[i] = min(first.get(i, at), at)
    for parts in segments.values():
        parts.sort()
        require(
            all(
                t < u and end <= start
                for (t, _, end), (u, start, _) in zip(parts, parts[1:])
            )
        )
    # Only classify absence of co-grants if the entire fresh prompt is accounted for.
    complete = {
        i
        for i, r in matched.items()
        if r["cached_tokens"] is not None
        and r["first_ns"] is not None
        and i in members
        and first[i] == r["scheduled_ns"]
        and amounts[i] + r["cached_tokens"] == r["input_tokens"]
    }
    return dict(
        members=dict(members),
        complete=complete,
        steps=len(groups),
        tokens=sum(amounts.values()),
        budgets=sorted({g["budget"] for g in groups.values()}),
    )
