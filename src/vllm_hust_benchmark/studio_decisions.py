"""Read back a frozen study against one local request file. Does not execute an experiment."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from .studio_plan import read, decode, LIMIT
from .studio_results import digest, plan_row


def check(condition):
    if not condition:
        raise ValueError("Decision freeze, source or order mismatch")


TOKENIZER = {
    "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
    "add_special_tokens": False,
    "sha256": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
}
TEMPLATE = ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")


def input_binding(manifest):
    """Only recognized tokenizer file digests. A revision or config hash is not a vocabulary."""
    if (
        manifest.get("schema") == "studio-offer-windows/1"
        and manifest.get("origin", {}).get("source") == "MMLU_PRO"
    ):
        check(manifest["origin"]["tokenizer_sha256"] == TOKENIZER["sha256"])
        return dict(
            tokenizer_sha256=TOKENIZER["sha256"], template_sha256=digest(TEMPLATE)
        )
    stamps = set()

    def visit(obj):
        if isinstance(obj, list):
            for row in obj:
                visit(row)
        elif isinstance(obj, dict):
            for key, value in obj.items():
                if key in ("tokenizer_sha256", "tokenizer.json"):
                    check(
                        isinstance(value, str)
                        and len(value) == 64
                        and all(c in "0123456789abcdef" for c in value)
                    )
                    stamps.add(value)
                elif key == "tokenizer":
                    if isinstance(value, dict) and "sha256" in value:
                        visit({"tokenizer_sha256": value["sha256"]})
                    elif isinstance(value, str) and len(value) == 64:
                        visit({"tokenizer_sha256": value})
                if isinstance(value, (dict, list)):
                    visit(value)

    for key in (
        "source",
        "provenance",
        "tokenizer",
        "tokenizer_sha256",
        "tokenizer_assets",
    ):
        if key in manifest:
            visit({key: manifest[key]})
    check(len(stamps) <= 1)
    chat = manifest.get("schema") == "studio-trace-material/1"
    if chat:
        check(stamps == {TOKENIZER["sha256"]})
    return dict(
        tokenizer_sha256=next(iter(stamps), None),
        template_sha256=digest(TEMPLATE) if chat else None,
    )


def verify_environment(manifest, environment, arms):
    for k, v in input_binding(manifest).items():
        check(v is None or environment.get(k) == v)
    identities = set()
    for arm in arms:
        pair = arm["implementation_sha256"], arm["settings_sha256"]
        check(
            arm["activation"] == "runtime_counter"
            and all(
                isinstance(v, str)
                and len(v) == 64
                and all(c in "0123456789abcdef" for c in v)
                for v in pair
            )
            and pair not in identities
        )
        identities.add(pair)


def encoder(manifest):
    check(
        manifest["tokenizer"] == TOKENIZER
        and manifest["model_binding"] == "unbound"
        and manifest["source_slots"] == "relative_open_loop"
    )
    path = (
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots"
        / TOKENIZER["revision"]
        / "tokenizer.json"
    )
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ValueError("Offline tokenizer required") from exc
    raw = read(path.resolve(), LIMIT)
    check(sha256(raw).hexdigest() == TOKENIZER["sha256"])
    return Tokenizer.from_buffer(raw)


def chat_length(row, tokenizer, budget):
    check(row["url"] == "/v1/chat/completions" and row["method"] == "POST")
    body = row["body"]
    check(
        set(body) == {"max_tokens", "messages"}
        and type(body["max_tokens"]) is int
        and body["max_tokens"] == budget
    )
    (message,) = body["messages"]
    check(set(message) == {"role", "content"} and message["role"] == "user")
    text = message["content"]
    check(
        isinstance(text, str)
        and text.strip()
        and "<|im_" not in text
        and "<|endoftext|>" not in text
    )
    count = len(
        tokenizer.encode(TEMPLATE[0] + text + TEMPLATE[1], add_special_tokens=False).ids
    )
    check(
        type(row["rendered_input_tokens"]) is int
        and row["rendered_input_tokens"] == count
    )
    return count


PIPELINES = {
    "studio-" + s + "/1"
    for s in ("stages", "queue-controls", "host-pipeline", "kv-allocation")
}


def text_keys(manifest, name, rows):
    """Derive identities from the registered format, never from position alone."""
    schema = manifest.get("schema")
    spec = manifest.get("spec", {})
    if schema == "studio-session-pause/1":
        check(name == manifest["requests"] and len(rows) == 2 * spec["count"])
        slots = sorted(
            (i * spec["interval_ms"] + k * (1000 + spec["pause_ms"]), i, k + 1)
            for i in range(spec["count"])
            for k in range(2)
        )
    if schema == "studio-reuse-pairs/1":
        check(name in {"baseline.requests.jsonl", "contrast.requests.jsonl"})
        repeat = 2 if "ttl_ms" in spec else 1
        check(len(rows) == 2 * repeat * spec["count"])
        writes = {}
    for i, row in enumerate(rows):
        check(
            isinstance(row, dict)
            and not row.keys()
            & {"image", "images", "audio", "video", "media", "nominal_ms"}
        )
        keys = row.keys() & {"id", "request_id", "handle"}
        if schema == "studio-paired-text-package/1":
            check(
                keys == {"request_id"}
                and "arrival_ms" not in row
                and row["scheduled_ms"] == 1000 * i
            )
            at = row["scheduled_ms"]
        else:
            check("scheduled_ms" not in row)
            at = row["arrival_ms"]
        if schema == "studio-session-pause/1":
            check(not keys and type(row["session"]) is int and type(row["turn"]) is int)
            check(
                (at, row["session"], row["turn"]) == slots[i]
                and row["max_tokens"] == 256
            )
            key = [schema, row["session"], row["turn"]]
        elif schema == "studio-reuse-pairs/1":
            pair, side = divmod(i // repeat, 2)
            check(
                not keys and all(type(row[k]) is int for k in ("index", "pair", "side"))
            )
            check((row["index"], row["pair"], row["side"]) == (i, pair, side))
            lo, hi = row["document_span"]
            check(
                type(lo) is type(hi) is int
                and 0 <= lo < hi <= len(row["prompt_token_ids"])
            )
            check(at == i * spec["gap_ms"] and row["max_tokens"] == 256)
            check(("reuse_index" in row) == (repeat == 2))
            if repeat == 2:
                domain = pair if name == "baseline.requests.jsonl" else (pair, side)
                old = writes.get(domain)
                if old is None or (i - old) * spec["gap_ms"] >= spec["ttl_ms"]:
                    writes[domain] = i
                    old = None
                check(
                    type(row["reuse_index"]) is type(old) and row["reuse_index"] == old
                )
            key = [schema, pair, side, row["index"]]
        else:
            if "handle" in keys:
                check(schema in PIPELINES and name == manifest["requests"])
            (field,) = keys
            key = row[field]
            check(isinstance(key, str) and key.strip())
        yield key, at


GAPS = {
    "studio-sentence-layout/1": "encoder_layout",
    "studio-query-input/1": "query_without_generation_budget",
    "studio-elastic-plan/1": "lengths_only",
    "studio-constraint-pair/1": "constraint_without_rendered_input",
    "studio-answer-reuse/1": "versioned_query_only",
    "studio-cold-pages/1": "page_references",
    "studio-numeric-controls/1": "batch_without_arrival",
}


def visual(root, m, row, seen, rendered):
    from itertools import groupby

    if m["schema"] == "studio-visual-controls/1":
        check("image" not in row)
        paths, slots, grids = row["images"], row["slots"], row["grids"]
        check(0 < len(paths) == len(slots) == len(grids))
        check(all(type(x) is int and x >= 0 for x in slots))
        if "frames" in row:
            check([x["index"] for x in row["frames"]] == slots == sorted(set(slots)))
    else:
        check("images" not in row)
        paths, grids = [row["image"]], [row]
    for path in paths:
        pin = m["files_sha256"][path]
        check(
            len(pin) == 64
            and all(c in "0123456789abcdef" for c in pin)
            and path == f"media/{pin}.img"
        )
        if path not in seen:
            data = read(root / path, LIMIT)
            check(data and sha256(data).hexdigest() == pin)
            seen.add(path)
    if not rendered:
        check("prompt_token_ids" not in row and "visual_tokens" not in row)
        check(
            all(
                isinstance(row[k], str) and row[k].strip()
                for k in ("prompt", "cache_domain")
            )
        )
        return
    counts = []
    for grid in grids:
        t, h, w = grid["image_grid_thw"]
        check(
            all(
                type(x) is int and x > 0
                for x in (t, h, w, grid["width"], grid["height"], grid["visual_tokens"])
            )
        )
        check(t == 1 and not h % 2 and not w % 2 and h * w == 4 * grid["visual_tokens"])
        counts.append(grid["visual_tokens"])
    check(row["visual_tokens"] == sum(counts))
    check(
        [
            sum(1 for _ in run)
            for tok, run in groupby(row["prompt_token_ids"])
            if tok == 151655
        ]
        == counts
    )


def restricted(root, m, rows):
    """Diagnostic only. Do not expose a campaign plan for non-text or nominal slots."""
    schema = m["schema"]
    if schema in GAPS and not (
        schema == "studio-query-input/1" and "prompt_token_ids" in rows[0]
    ):
        return dict(scope="metadata", reason=GAPS[schema])
    if schema == "studio-active-kv/1":
        scope = "codec_only"
        check(
            m["runtime"] == "cpu_synthetic_codec_only"
            and len(rows) == len(m["evaluation_keys"])
        )
    elif schema == "studio-hybrid-resume/1":
        scope = "nominal_only"
        check(
            m["runtime"] == "offline_input_replay"
            and m["spec"]["mode"] == "resume_pair"
        )
    elif schema == "studio-visual-reuse/1":
        scope = "vision_unrendered"
    elif schema in {"studio-view-images/1", "studio-visual-controls/1"} or (
        schema in PIPELINES and "image" in rows[0]
    ):
        scope = "vision_grid"
    else:
        return None
    seen = set()
    records = []
    for i, r in enumerate(rows):
        check(not r.keys() & {"audio", "video", "media", "scheduled_ms"})
        (field,) = r.keys() & {"case", "id", "request_id", "handle"}
        check(isinstance(r[field], str) and r[field].strip())
        clock = "nominal_ms" if scope == "nominal_only" else "arrival_ms"
        check(r.keys() & {"nominal_ms", "arrival_ms"} == {clock})
        at = r[clock]
        (budget,) = [r[k] for k in ("max_tokens", "max_new_tokens") if k in r]
        check(
            type(at) in (int, float) and at >= 0 and type(budget) is int and budget > 0
        )
        length = None
        if scope != "vision_unrendered":
            tokens = r["prompt_token_ids"]
            check(
                isinstance(tokens, list)
                and tokens
                and all(type(t) is int and 0 <= t < 2**32 for t in tokens)
            )
            length = len(tokens)
        if scope.startswith("vision"):
            check(field == ("id" if scope == "vision_grid" else "request_id"))
            visual(root, m, r, seen, scope == "vision_grid")
        else:
            check(not r.keys() & {"image", "images"} and m["execution_ready"] is False)
            if scope == "codec_only":
                key = m["evaluation_keys"][i]
                check(
                    field == "case"
                    and key["case"] == r[field]
                    and key["length"] == length
                )
                check(
                    key["tokens_sha256"] == digest(tokens)
                    and at == i * m["spec"]["interval_ms"]
                )
            else:
                check(field == "request_id")
        records.append(plan_row(i, r[field], digest(r), at, budget, length))
    check(len({x["key"] for x in records}) == len(rows))
    return dict(
        scope=scope,
        clock=clock,
        media_files=len(seen),
        records_sha256=digest(records),
        input_tokens=None
        if length is None
        else sum(x["input_tokens"] for x in records),
        visual_tokens=sum(x["visual_tokens"] for x in rows)
        if scope == "vision_grid"
        else None,
    )


def roster(root, config_id, manifest_sha256, group_sha256):
    _, work = inspect_group(root, config_id, manifest_sha256, group_sha256)
    check(work is not None)
    return work


def inspect_group(root, config_id, manifest_sha256, group_sha256):
    """Return a scoped receipt plus a planned roster only for eligible text."""
    raw = read(root / "manifest.json", 131072)
    check(sha256(raw).hexdigest() == manifest_sha256)
    manifest = decode(raw)
    (name,) = [k for k, v in manifest["files_sha256"].items() if v == group_sha256]
    if manifest.get("schema") == "studio-offer-windows/1" and name.endswith(
        ".plan.jsonl"
    ):
        from .studio_offer_roster import roster as expand_roster

        work = expand_roster(root, config_id, manifest_sha256, group_sha256)
        return dict(
            schema=manifest["schema"],
            rows=len(work["plan"]),
            scope="text",
            identity="offer_request",
            clock="arrival_ms",
        ), work
    check(Path(name).name == name and name.endswith(".requests.jsonl"))
    payload = read(root / name, LIMIT)
    check(sha256(payload).hexdigest() == group_sha256)
    tokenizer = (
        encoder(manifest)
        if manifest.get("schema") == "studio-trace-material/1"
        else None
    )
    plan = []
    rows = [decode(line) for line in payload.splitlines()]
    check(rows)
    receipt = dict(schema=manifest.get("schema"), rows=len(rows))
    detail = restricted(root, manifest, rows) if receipt["schema"] else None
    if detail:
        return dict(receipt, **detail), None
    for i, (key, t) in enumerate(text_keys(manifest, name, rows)):
        row = rows[i]
        if tokenizer is not None:
            length = chat_length(row, tokenizer, manifest["spec"]["budget"])
            budgets = [row["body"]["max_tokens"]]
        else:
            ids = row["prompt_token_ids"]
            check(
                isinstance(ids, list)
                and ids
                and all(type(t) is int and 0 <= t < 2**32 for t in ids)
            )
            length = len(ids)
            check(row.get("input_tokens", length) == length)
            budgets = [row[x] for x in ("max_tokens", "max_new_tokens") if x in row]
        check(len(budgets) == 1 and type(budgets[0]) is int and budgets[0] > 0)
        check(type(t) in (int, float) and t >= 0)
        plan.append(plan_row(i, key, digest(row), t, budgets[0], length))
    if tokenizer is not None:
        check(
            len(plan) == manifest["spec"]["count"]
            and all(x["planned_ns"] <= y["planned_ns"] for x, y in zip(plan, plan[1:]))
        )
    check(plan and len({x["key"] for x in plan}) == len(plan))
    identity = (
        "session_turn"
        if receipt["schema"] == "studio-session-pause/1"
        else "pair_side_index"
        if receipt["schema"] == "studio-reuse-pairs/1"
        else "handle"
        if "handle" in rows[0]
        else "request"
    )
    clock = "scheduled_ms" if "scheduled_ms" in rows[0] else "arrival_ms"
    return dict(receipt, scope="text", identity=identity, clock=clock), dict(
        config_id=config_id,
        manifest_sha256=manifest_sha256,
        group_sha256=group_sha256,
        plan_sha256=digest(plan),
        plan=plan,
    )


def verify_review(design, directory):
    """Validate reviewed identifiers and content hashes, not reviewer authority."""
    review_raw = read(directory / "review.json", 1 << 20)
    pin = sha256(review_raw).hexdigest()
    check(pin == design["pool_review_sha256"])
    review = decode(review_raw)
    check(
        set(review)
        == {
            "schema",
            "contract_id",
            "target",
            "protocol",
            "arms",
            "practice_order",
            "practice_sha256",
        }
    )
    check(
        review["schema"] == "studio-pool-review/v1"
        and review["protocol"] == "single_switch"
        and review["contract_id"] == digest(design["header"])
        and review["target"] == design["target"]
        and review["practice_order"] == design["practice_order"]
        and review["practice_sha256"] == design["practice_sha256"]
    )
    practice = read(directory / "practice.json", 1 << 20)
    check(sha256(practice).hexdigest() == review["practice_sha256"])
    rule = decode(practice)
    check(
        rule["contract_id"] == review["contract_id"]
        and rule["target"] == review["target"]
        and rule["order"] == review["practice_order"]
    )
    arms = {a["id"]: a for a in design["arms"]}
    check(len(arms) == len(design["arms"]) and review["arms"].keys() == arms.keys())
    bound = set()
    for label, arm in arms.items():
        item = review["arms"][label]
        check(
            set(item) == {"arm_sha256", "evidence_sha256"}
            and item["arm_sha256"] == digest(arm)
        )
        evidence = item["evidence_sha256"]
        check(
            isinstance(evidence, str)
            and len(evidence) == 64
            and all(x in "0123456789abcdef" for x in evidence)
            and evidence not in bound
        )
        bound.add(evidence)
        payload = read(directory / (evidence + ".json"), 1 << 20)
        check(sha256(payload).hexdigest() == evidence)
        receipt = decode(payload)
        check(
            receipt["schema"] == "studio-arm-review/v1"
            and receipt["arm_sha256"] == item["arm_sha256"]
            and receipt["contract_id"] == review["contract_id"]
            and receipt["target"] == review["target"]
        )
        required = {
            "host_version",
            "model_template",
            "input_protocol",
            "resource_budget",
            "quality",
            "single_switch",
            "activation_telemetry",
        }
        check(
            receipt["checks"].keys() == required
            and all(x is True for x in receipt["checks"].values())
        )
        check(arm["component"] != "muxpd")
    return pin


def verify(frozen, root, review_directory=None):
    check(frozen["schema"] == "studio-decision/v1")
    d = frozen["design"]
    h = d["header"]
    w = h["workload"]
    check(
        h["protocol"]["binding"] == "captured_request"
        and 2 <= h["protocol"]["pairs"] <= 1000
    )
    physical = roster(root, w["config_id"], w["manifest_sha256"], w["group_sha256"])
    manifest_raw = read(root / "manifest.json", 131072)
    check(sha256(manifest_raw).hexdigest() == w["manifest_sha256"])
    verify_environment(decode(manifest_raw), h["environment"], d["arms"])
    check(frozen["contract_id"] == digest(h) and digest(w["plan"]) == w["plan_sha256"])
    for a, b in zip(w["plan"], physical["plan"], strict=True):
        # Gold output hashes are separately bound by the reviewed scoring contract.
        check(digest(dict(a, expected_sha256=None)) == digest(b))
    base = h["protocol"]["baseline"]
    arms = {x["id"]: x["component"] for x in d["arms"]}
    check(len(arms) == len(d["arms"]) and arms[base] is None)
    pool = set(arms) - {base}
    check(
        len({arms[k] for k in pool}) == len(pool)
        and type(d["slots"]) is int
        and 1 <= d["slots"] <= 3
        and d["slots"] < len(pool)
    )
    choices = frozen["choices"]
    check(set(choices) == {"recommendation", "simple", "practice", "random"})
    for key, selected in choices.items():
        check(
            len(selected) == len(set(selected)) <= d["slots"] and set(selected) <= pool
        )
        if key != "recommendation":
            check(len(selected) == d["slots"])
    check(
        choices["random"]
        == sorted(pool, key=lambda k: digest([d["seed"], "random", k]))[: d["slots"]]
    )
    check(choices["practice"] == d["practice_order"][: d["slots"]])
    order = [
        dict(pair=i, arm=k)
        for i in range(1, h["protocol"]["pairs"] + 1)
        for k in sorted(arms, key=lambda k: digest([d["seed"], "order", i, k]))
    ]
    check(frozen["order"] == order)
    review_sha256 = (
        verify_review(d, review_directory) if review_directory is not None else None
    )
    return dict(
        stage="offline_readback",
        review_sha256=review_sha256,
        decision_id=digest(frozen),
        contract_id=digest(h),
        requests_per_round=len(w["plan"]),
        output_cap_per_round=sum(p["max_tokens"] for p in w["plan"]),
        order=order,
        slots=d["slots"],
        pool=len(pool),
        eligible_for_acceptance=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--review-directory", type=Path)
    args = parser.parse_args()
    try:
        raw = read(args.freeze.resolve(), LIMIT)
        check(sha256(raw).hexdigest() == args.sha256)
        result = verify(
            decode(raw),
            args.directory.resolve(),
            args.review_directory.resolve() if args.review_directory else None,
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OSError,
        ArithmeticError,
        RecursionError,
    ):
        parser.error("Cannot verify frozen study and local text-request group")
    print(json.dumps(result, allow_nan=False))
