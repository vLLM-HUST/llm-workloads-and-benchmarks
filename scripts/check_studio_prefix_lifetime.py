"""Independent exhaustive comparison of two 32-request phases per synthetic cache scenario."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from vllm_hust_benchmark.studio_split_plan import check, digest, require, locked
from vllm_hust_benchmark.studio_plan import (
    offline_encoder,
    decode,
    read,
    REQUESTS,
    LIMIT,
)

POOLS = (
    "AI2_ARC-easy-train",
    "AI2_ARC-challenge-train",
    "MBPP-full-train",
    "STSB-train",
    "GSM8K-train",
    "DAILYTALK-train",
)
METHODS = "random x y margins best_margins joint token_strata".split()
MODES = "alternate_zero unknown_hit other_domain expired ready_tie local_zero".split()


def reorder(ids, encoder):
    first, last = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"
    prompt = encoder.decode(ids, skip_special_tokens=False)
    require(prompt.startswith(first) and prompt.endswith(last))
    body = decode(prompt[len(first) : -len(last)])
    require(list(body) == ["choices", "question"])
    text = json.dumps(
        {k: body[k] for k in reversed(body)}, ensure_ascii=False, separators=(",", ":")
    )
    require(decode(text) == body)
    return encoder.encode(first + text + last, add_special_tokens=False).ids


def expected(values, unit, mode):
    require(len(values) == 64 and mode in MODES)
    keys = (
        "short no_prior prior ready ready_tokens no_observed_interval local other other_with_zero "
        "hit_unknown hit_zero hit_positive ready_hit_unknown ready_hit_zero ready_hit_positive"
    )
    c = dict.fromkeys(keys.split(), 0)
    c.update(rows=64, documented=64, intervals=64)
    hit = "hit_unknown" if mode == "unknown_hit" else "hit_zero"
    c[hit] = 64
    nominated = 0
    for start in (0, 32):
        before = c["other_with_zero"]
        for i in range(start, start + 32):
            if len(values[i]) <= unit:
                c["short"] += 1
                continue
            previous = [
                j
                for j in range(start, i)
                if values[i][:unit] == values[j][:unit]
                and (mode != "other_domain" or i % 2 == j % 2)
            ]
            if not previous:
                c["no_prior"] += 1
                continue
            c["prior"] += 1
            left = 500 if mode == "ready_tie" else 100
            right = 500 if mode == "expired" else 900
            available = [j for j in previous if left < (i - j) * 500 < right]
            if not available:
                c["no_observed_interval"] += 1
                continue
            c["ready"] += 1
            c["ready_tokens"] += unit
            c["ready_" + hit] += 1
            if mode == "local_zero":
                c["local"] += 1
            else:
                c["other"] += 1
                c["other_with_zero"] += hit == "hit_zero"
        nominated += c["other_with_zero"] > before
    return dict(counts=c, router_phases=nominated)


def verify(root, index, profiles, path):
    raw = read(path, LIMIT)
    data = decode(raw)
    rows = data.pop("rows")
    require(
        data
        == dict(
            schema="studio-prefix-lifetime/1",
            runtime="not_executed",
            cache="synthetic",
            quality=None,
            ranking_eligible=False,
            tokenizer="c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        )
    )
    require(data["ranking_eligible"] is False and len(rows) == 112)
    found = {
        (r["source"] + "-" + r["split"], r["method"], r["template"], r["unit"]): r
        for r in rows
    }
    enc = offline_encoder()
    totals = defaultdict(Counter)
    for pool in POOLS:
        source, split = pool.split("-", 1)
        for method in METHODS:
            folder = root / (pool + "-" + method)
            result = check(folder, index, profiles)
            manifest = locked(folder / "plan/manifest.json", result["manifest_sha256"])
            payload = read(folder / "plan" / REQUESTS, LIMIT)
            require(sha256(payload).hexdigest() == manifest["files_sha256"][REQUESTS])
            inputs = [decode(line) for line in payload.splitlines()]
            require([r["arrival_ms"] for r in inputs] == list(range(0, 32000, 500)))
            layouts = dict(original=[r["prompt_token_ids"] for r in inputs])
            if source == "AI2_ARC":
                layouts["question_first"] = [
                    reorder(ids, enc) for ids in layouts["original"]
                ]
            for template, values in layouts.items():
                for unit in (16, 32):
                    keys = [tuple(v[:unit]) for v in values if len(v) > unit]
                    repeats = len(keys) - len(set(keys))
                    cases = {mode: expected(values, unit, mode) for mode in MODES}
                    item = dict(
                        source=source,
                        split=split,
                        method=method,
                        original_config=result["config_id"],
                        template=template,
                        unit=unit,
                        input_tokens=sum(map(len, values)),
                        requests=64,
                        token_sha256=digest(values),
                        repeat_without_phase_reset=repeats,
                        cases=cases,
                    )
                    require(
                        digest(found.pop((pool, method, template, unit)))
                        == digest(item)
                    )
                    total = totals["/".join((source, template, str(unit)))]
                    total.update(
                        plans=1,
                        requests=64,
                        repeats=repeats,
                        tokens=item["input_tokens"],
                        ready=cases["alternate_zero"]["counts"]["ready"],
                    )
                    total.update({k: v["router_phases"] for k, v in cases.items()})
    require(not found)
    return dict(
        sha256=sha256(raw).hexdigest(),
        plans=42,
        comparisons=len(rows) * 12,
        totals=totals,
    )


if __name__ == "__main__":
    print(
        json.dumps(verify(*(Path(s).resolve() for s in sys.argv[1:])), sort_keys=True)
    )
