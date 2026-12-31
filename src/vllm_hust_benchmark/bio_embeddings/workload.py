"""Turn a private input into a frozen, replayable public measurement contract."""

from hashlib import sha256
from decimal import Decimal, localcontext
from math import lcm
import re

from ..bio_delivery.contract import Invalid, array, decode, record, require, tick
from ..bio_delivery.cli import encode

MS = 1_000_000
LIMITS = {
    "window_ms": (1, 3_600_000),
    "drain_ms": (0, 60_000),
    "warmup": (0, 8),
    "timeout_ms": (1, 60_000),
    "concurrency": (1, 64),
    "max_attempts": (1, 2),
    "backoff_ms": (1, 60_000),
    "max_lag_ms": (0, 60_000),
    "sample_ms": (5, 60_000),
    "stop_errors": (1, 2048),
}


def digest(data):
    return sha256(data).hexdigest()


def check_digest(value):
    require(
        isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid_digest"
    )


def number(value):
    return type(value) in (int, float) and -1e100 <= value <= 1e100


def vector(values, dimensions):
    require(
        len(array(values)) == dimensions and all(number(v) for v in values),
        "invalid_vector",
    )
    require(any(values), "zero_norm")
    return values


def _integral_direction(values):
    # str() matches the canonical JSON representation of each frozen number.
    # Scaling a whole vector by one positive constant preserves its direction.
    ratios = [Decimal(str(v)).as_integer_ratio() for v in values]
    scale = lcm(*(d for _, d in ratios))
    return [n * (scale // d) for n, d in ratios]


def similarity(left, right, minimum):
    """Return a display score and an exact verdict, including negative limits."""
    x, y = _integral_direction(left), _integral_direction(right)
    dot = sum(a * b for a, b in zip(x, y, strict=True))
    squared = sum(a * a for a in x) * sum(b * b for b in y)
    require(squared > 0, "zero_norm")
    p, q = Decimal(str(minimum)).as_integer_ratio()
    # t * abs(t) is increasing across zero. This removes the square root
    # without losing the direction of a negative threshold comparison.
    passes = dot * abs(dot) * q * q >= p * abs(p) * squared
    with localcontext() as ctx:
        ctx.prec = 50
        score = float(Decimal(dot) / Decimal(squared).sqrt())
    return score, passes


def cosine(left, right):
    return similarity(left, right, 0)[0]


def check(plan):
    record(
        plan,
        "schema kind model_sha256 cases limits dimensions min_cosine reference_sha256",
    )
    require(
        plan["schema"] == "bio.embedding-plan.v1"
        and plan["kind"] in ("controlled", "service"),
        "invalid_contract",
    )
    check_digest(plan["model_sha256"])
    limits = plan["limits"]
    record(limits, " ".join(LIMITS))
    for key, (low, high) in LIMITS.items():
        require(low <= tick(limits[key]) <= high, "invalid_limit")
    minimum = plan["min_cosine"]
    require(number(minimum) and -1 <= minimum <= 1, "invalid_threshold")
    require(1 <= tick(plan["dimensions"]) <= 8192, "invalid_dimensions")
    cases = array(plan["cases"])
    require(
        1 <= len(cases) <= 1024 and len(cases) * plan["dimensions"] <= 1_048_576,
        "invalid_size",
    )
    if plan["reference_sha256"] is not None:
        check_digest(plan["reference_sha256"])
    for row in cases:
        record(
            row,
            "group arrival_ms due_ms request_sha256 input_sha256",
            "reference cancel_ms",
        )
        require(1 <= tick(row["group"]) <= 999999, "invalid_group")
        at = tick(row["arrival_ms"])
        due = tick(row["due_ms"])
        require(
            at < limits["window_ms"] and at <= due <= limits["window_ms"],
            "invalid_schedule",
        )
        if "cancel_ms" in row:
            require(
                at < tick(row["cancel_ms"]) <= limits["window_ms"] + limits["drain_ms"],
                "invalid_cancel",
            )
        for key in ("input_sha256", "request_sha256"):
            check_digest(row[key])
        if "reference" in row:
            check_digest(plan["reference_sha256"])
            vector(row["reference"], plan["dimensions"])


def text(value, size):
    require(isinstance(value, str) and value.strip(), "invalid_text")
    try:
        data = value.encode()
    except UnicodeError:
        raise Invalid("invalid_text") from None
    require(len(data) <= size, "text_too_long")
    return digest(data)


def freeze(raw):
    plan = decode(raw)
    record(
        plan, "schema kind model cases limits dimensions min_cosine reference_sha256"
    )
    require(plan["schema"] == "bio.embedding-input.v1", "invalid_schema")
    model = plan.pop("model")
    plan.update(schema="bio.embedding-plan.v1", model_sha256=text(model, 512))
    payloads = []
    for case in array(plan["cases"]):
        record(case, "group arrival_ms due_ms input", "reference cancel_ms")
        value = case.pop("input")
        case["input_sha256"] = text(value, 16384)
        wire = encode(dict(input=value, model=model, encoding_format="float"))
        case["request_sha256"] = digest(wire)
        payloads.append(wire)
    check(plan)
    return plan, payloads


def error_reason(raw):
    """Inspect structured fields only. Never interpret or retain message strings."""
    try:
        envelope = decode(raw)
    except Invalid:
        return "http"
    if isinstance(envelope, dict) and envelope.keys() - {
        "error",
        "message",
        "detail",
        "code",
        "type",
    }:
        return "unauthorized"
    # Diagnostic metadata is opaque, except for explicit result keys. This
    # applies to non-standard arrays as well as nested error envelopes.
    pending = [envelope]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            if node.keys() & {"embedding", "embeddings"}:
                return "unauthorized"
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
    return "http"


def _approved_keys(obj):
    # Inspect every identifiable level before a missing key, wrong model,
    # or bad member can short-circuit the unauthorized-field decision.
    if not isinstance(obj, dict):
        return
    require(obj.keys() <= {"object", "data", "model", "usage"}, "unexpected_key")
    counts = obj.get("usage")
    if isinstance(counts, dict):
        require(counts.keys() <= {"prompt_tokens", "total_tokens"}, "unexpected_key")
    items = obj.get("data")
    if isinstance(items, list):
        for entry in items:
            if isinstance(entry, dict):
                require(
                    entry.keys() <= {"object", "index", "embedding"}, "unexpected_key"
                )


def response(raw, plan):
    """Keep only approved data. A service cannot submit its own verdict."""
    try:
        obj = decode(raw)
        _approved_keys(obj)
        record(obj, "object data model", "usage")
        require(
            obj["object"] == "list" and text(obj["model"], 512) == plan["model_sha256"],
            "wrong_identity",
        )
        if "usage" in obj:
            counts = obj["usage"]
            record(counts, "prompt_tokens total_tokens")
            require(
                tick(counts["prompt_tokens"]) <= tick(counts["total_tokens"]),
                "invalid_usage",
            )
        require(len(array(obj["data"])) == 1, "wrong_count")
        entry = obj["data"][0]
        record(entry, "object index embedding")
        require(
            entry["object"] == "embedding" and tick(entry["index"]) == 0, "wrong_member"
        )
        return dict(
            reason="complete", vector=vector(entry["embedding"], plan["dimensions"])
        )
    except Invalid as exc:
        return dict(
            reason="unauthorized" if str(exc) == "unexpected_key" else "malformed"
        )
