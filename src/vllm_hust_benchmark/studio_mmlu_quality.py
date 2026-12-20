"""Projected MMLU-Pro quality after transport review. No official leaderboard claim."""

from collections import Counter, defaultdict

from .mmlu_pro_pyramidkv import extract_answer, REFERENCE_REVISION
from .studio_results import digest
from .studio_plan import require


def score(doc, outputs, references, tokenizer):
    """Join by run and request, then verify each decoded output against its stream hash."""
    require(set(outputs) == {"run_id", "rows"} and outputs["run_id"] == doc["run_id"])
    by_id = {}
    for r in outputs["rows"]:
        require(set(r) == {"request_id", "token_ids"} and r["request_id"] not in by_id)
        by_id[r["request_id"]] = r["token_ids"]
    plan = doc["header"]["workload"]["plan"]
    prompts = doc["header"]["prompt_sha256"]
    require(plan and len(doc["rows"]) == len(plan) == len(prompts))
    seen, counts, states, repeats = set(), Counter(), Counter(), defaultdict(list)
    for i, (row, p, key) in enumerate(zip(doc["rows"], plan, prompts, strict=True)):
        e = row["event"]
        rid = e["request_id"]
        require(
            row["index"] == i
            and rid not in seen
            and key in references
            and e["key"] == p["key"]
            and e["payload_sha256"] == p["payload_sha256"]
        )
        seen.add(rid)
        status = e["status"]
        states[status] += 1
        require(status in ("ok", "truncated", "timeout", "error", "not_sent"))
        result = status
        if status in ("ok", "truncated"):
            require(row["returned_prompt_sha256"] == key and rid in by_id)
            ids = by_id.pop(rid)
            require(
                isinstance(ids, list)
                and 0 < len(ids) == e["output_tokens"] <= p["max_tokens"]
                and digest(ids) == e["output_sha256"]
                and all(
                    type(t) is int and t >= 0 and tokenizer.id_to_token(t) is not None
                    for t in ids
                )
            )
            if status == "ok":
                answer, options = references[key]
                letter = extract_answer(tokenizer.decode(ids, skip_special_tokens=True))
                if not letter or letter not in "ABCDEFGHIJ"[:options]:
                    result = "invalid"
                else:
                    result = "correct" if answer == letter else "incorrect"
        counts[result] += 1
        repeats[key].append(result)
    require(not by_id)
    return dict(
        schema="studio-mmlu-projected-quality/v1",
        extractor=REFERENCE_REVISION,
        planned=len(plan),
        states=dict(states),
        outcomes=dict(counts),
        correct_fraction=counts["correct"] / len(plan),
        distinct_prompts=len(repeats),
        always_correct=sum(set(v) == {"correct"} for v in repeats.values()),
        sometimes_correct=sum(
            "correct" in v and len(set(v)) > 1 for v in repeats.values()
        ),
        ranking_eligible=False,
        official=False,
    )
