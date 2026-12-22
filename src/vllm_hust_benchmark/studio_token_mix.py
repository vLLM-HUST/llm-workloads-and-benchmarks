"""Independent verification of an ordered, local-only token mix. No raw text."""

from hashlib import sha256
import re

from .studio_plan import LIMIT, REQUESTS, decode, read, require
from .studio_results import digest, plan_row
from .studio_transport import token_list


def inspect(root, expected, tokenizer):
    raw = read(root / "manifest.json", 131072)
    require(sha256(raw).hexdigest() == expected)
    meta = decode(raw)
    require(
        set(meta) == {"schema", "spec", "files_sha256"}
        and meta["schema"] == "studio-token-mix/1"
    )
    spec = meta["spec"]
    require(
        set(spec)
        == {
            "tokenizer_sha256",
            "template_sha256",
            "model",
            "counts",
            "max_tokens",
            "sequence_sha256",
        }
    )
    require(
        spec["tokenizer_sha256"] == tokenizer
        and all(
            re.fullmatch("[0-9a-f]{64}", spec[k])
            for k in ("tokenizer_sha256", "template_sha256")
        )
    )
    require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9._:/-]{0,191}", spec["model"]))
    require(type(spec["max_tokens"]) is int and 1 <= spec["max_tokens"] <= 32768)
    payload = read(root / REQUESTS, LIMIT)
    pin = sha256(payload).hexdigest()
    require(meta["files_sha256"] == {REQUESTS: pin} and spec["sequence_sha256"] == pin)
    lines = payload.splitlines()
    require(1 <= len(lines) <= 5000)
    rows = []
    plan = []
    counts = {}
    for i, line in enumerate(lines):
        row = decode(line)
        require(set(row) == {"group", "prompt_token_ids", "arrival_ms"})
        group = row["group"]
        require(re.fullmatch("[a-zA-Z0-9_-]{1,40}", group))
        ids = row["prompt_token_ids"]
        require(token_list(ids) and 0 < len(ids) <= 1048576)
        at = row["arrival_ms"]
        require(
            type(at) is int
            and 0 <= at < 604800000
            and (not rows or at >= rows[-1]["arrival_ms"])
        )
        counts[group] = counts.get(group, 0) + 1
        rows.append(row)
        plan.append(plan_row(i, str(i), digest(row), at, spec["max_tokens"], len(ids)))
    require(
        len(counts) >= 2
        and counts == spec["counts"]
        and all(type(n) is int for n in spec["counts"].values())
    )
    return dict(
        config_id=digest(spec),
        manifest_sha256=expected,
        plan=plan,
        plan_sha256=digest(plan),
    ), rows
