"""Registered inputs only. Preserve original row hashes and separate planned controls from observed execution."""

from hashlib import sha256
import re

from .studio_decisions import TEMPLATE, TOKENIZER, encoder, input_binding
from .studio_plan import decode, read, require, LIMIT
from .studio_results import digest, plan_row

# Extra columns are accepted only in their pinned schemas. No adapter or target
# is silently replaced by the service default.
EXTRA = {
    "length-strata": "layout stratum",
    "layout-order": "source_ordinal",
    "parallel-inputs": "language planned_batch",
    "session-pause": "session turn",
    "retrieval-pair": "document_ids query_id",
    "resource-plans": "model_key tenant",
    "reuse-pairs": "document_span index pair side reuse_index",
    "dispatch-inputs": "target",
    "subtitle-pair": "question_ordinal group_ordinal",
    **{
        s: "handle parent split"
        for s in ("queue-controls", "stages", "kv-allocation", "host-pipeline")
    },
    "adapter-nines": "adapter",
    "trace-material": "body method url source_ref rendered_input_tokens slot_tick",
}
ROUTING = {
    "adapter-nines": "adapter",
    "resource-plans": "model_key",
    "dispatch-inputs": "target",
}
BASE = set(
    "prompt_token_ids id request_id arrival_ms scheduled_ms max_tokens max_new_tokens input_tokens parent_id pool_ordinal source_row group visit temperature source input_id".split()
)


def schema(m):
    name = m.get("schema", "")
    return name[7:-2] if name.startswith("studio-") and name.endswith("/1") else ""


def route_keys(m):
    return {
        "adapter-nines": ["A", "B", "C"],
        "resource-plans": ["L", "M", "S"] if "M" in m.get("models", {}) else ["L", "S"],
        "dispatch-inputs": ["large", "small"] if m.get("recipe") == "A01" else [],
    }.get(schema(m), [])


def route_models(m, rows, raw):
    key = ROUTING.get(schema(m))
    if key == "target" and not route_keys(m):
        require(all(r[key] == "fixed" for r in rows))
        key = None
    if not key:
        require(raw is None)
        return None
    require(isinstance(raw, str) and 0 < len(raw) < 4096)
    table = decode(raw.encode())
    require(isinstance(table, dict) and set(table) == set(route_keys(m)))
    require(
        all(
            isinstance(v, str)
            and re.fullmatch(r"[A-Za-z0-9][a-zA-Z0-9._:/-]{0,191}", v)
            for v in table.values()
        )
    )
    require(len(set(table.values())) == len(table))
    return [table[r[key]] for r in rows]


def prepare_rows(m, rows, roster, raw):
    kind = schema(m)
    allowed = BASE | set(EXTRA.get(kind, "").split())
    require(all(set(r) <= allowed and r.get("temperature", 0) == 0 for r in rows))
    models = route_models(m, rows, raw)
    if kind == "trace-material":
        tok = encoder(m)
        for row, p in zip(rows, roster["plan"], strict=True):
            text = row["body"]["messages"][0]["content"]
            ids = tok.encode(
                TEMPLATE[0] + text + TEMPLATE[1], add_special_tokens=False
            ).ids
            require(len(ids) == p["input_tokens"])
            row["prompt_token_ids"] = ids
            p["payload_sha256"] = digest(row)
        roster["plan_sha256"] = digest(roster["plan"])
    return models


def single_image(m, receipt, rows):
    require(
        receipt["scope"] == "vision_grid"
        and all("image" in r and "question" in r for r in rows)
    )
    plan = [
        plan_row(
            i,
            r.get("id", r.get("handle")),
            digest(r),
            r["arrival_ms"],
            r.get("max_tokens", r.get("max_new_tokens")),
            len(r["prompt_token_ids"]),
        )
        for i, r in enumerate(rows)
    ]
    require(digest(plan) == receipt["records_sha256"])
    return plan


def offer(root, m, name, cid, stamp):
    # Called only after verify() pinned the entire config, including every file.
    from .studio_offer_roster import _expand

    require(
        input_binding({"provenance": m["origin"]})["tokenizer_sha256"]
        == TOKENIZER["sha256"]
    )
    require(m["scheduled_ms"] == 48000 and name in m["files"].values())

    def rows(file):
        raw = read(root / file, LIMIT)
        require(sha256(raw).hexdigest() == m["files_sha256"][file])
        return list(map(decode, raw.splitlines()))

    inputs, events = rows(m["inputs"]), rows(name)
    plan = _expand(
        inputs, events, m["selection"], longwriter=m["origin"]["source"] == "LONGWRITER"
    )
    roster = dict(
        config_id=cid,
        manifest_sha256=stamp,
        group_sha256=m["files_sha256"][name],
        plan=plan,
        plan_sha256=digest(plan),
    )
    return roster, [{**ev, **inputs[ev["input_id"]]} for ev in events]
