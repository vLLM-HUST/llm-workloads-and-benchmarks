"""Audit registered schedule identities. Never grant permission, submit or score."""

import argparse
from collections import Counter
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

from vllm_hust_benchmark.studio_decisions import TEMPLATE, TOKENIZER, encoder
from vllm_hust_benchmark.studio_plan import canonical, decode, read, require, LIMIT
from vllm_hust_benchmark.studio_registered_plan import verify, PIN
from vllm_hust_benchmark.studio_results import digest, plan_row
from vllm_hust_benchmark.studio_structured import inspect, OFFER


def validate_tokens(tokens, codec):
    rendered = codec.decode(tokens, skip_special_tokens=False)
    prefix, suffix = TEMPLATE
    require(rendered.startswith(prefix) and rendered.endswith(suffix))
    body = rendered[len(prefix) : -len(suffix)]
    require(body and "<|im_" not in body and "<|endoftext|>" not in body)
    require(codec.encode(rendered, add_special_tokens=False).ids == tokens)
    return tokens[:3] != [151644, 872, 198] or tokens[-5:] != [
        151645,
        198,
        151644,
        77091,
        198,
    ]


def pinned(path, expected):
    raw = read(path, LIMIT)
    require(sha256(raw).hexdigest() == expected)
    return (
        decode(raw) if path.suffix == ".json" else list(map(decode, raw.splitlines()))
    )


def check(root):
    data = (
        files("llm_serving_workloads.studio")
        .joinpath("workload-manifests-v1.json")
        .read_bytes()
    )
    require(sha256(data).hexdigest() == PIN)
    codec = encoder(
        dict(
            tokenizer=TOKENIZER,
            model_binding="unbound",
            source_slots="relative_open_loop",
        )
    )
    result, cache, identities = {}, {}, {}
    for cid, (pin, *_) in sorted(decode(data).items()):
        directory = root / cid
        if not directory.exists():
            continue
        manifest = pinned(directory / "manifest.json", pin)
        if manifest.get("schema") != OFFER:
            continue
        verify(cid, directory)
        info = inspect(directory, cid, pin)
        require(manifest["spec"]["cycles"] == 3)
        origin = manifest["origin"]
        token = origin.get("tokenizer_sha256") or origin["tokenizer"]["sha256"]
        require(token == TOKENIZER["sha256"])
        stamps = manifest["files_sha256"]
        name = manifest["inputs"]
        prompts = pinned(directory / name, stamps[name])
        changed = []
        for i, item in enumerate(prompts):
            ids = item["prompt_token_ids"]
            key = digest(ids)
            if key not in cache:
                cache[key] = validate_tokens(ids, codec)
            if cache[key]:
                changed.append(i)
        schedule = {}
        for group in sorted(manifest["files"].values()):
            events = pinned(directory / group, stamps[group])
            require(
                Counter(r["input_id"] for r in events)
                == Counter({i: 3 for i in range(16)})
            )
            ids = (stamps[name], stamps[group])
            if ids not in identities:
                rows = []
                for n, event in enumerate(events):
                    prompt = prompts[event["input_id"]]
                    rows.append(
                        plan_row(
                            n,
                            event["request_id"],
                            digest({**prompt, **event}),
                            event["arrival_ms"],
                            prompt["max_new_tokens"],
                            len(prompt["prompt_token_ids"]),
                        )
                    )
                identities[ids] = digest(rows)
            schedule[group] = dict(
                group_sha256=stamps[group],
                plan_sha256=identities[ids],
                rows=len(events),
            )
        result[cid] = dict(
            view=info["view"],
            manifest=pin,
            input_sha256=stamps[name],
            boundary_indices=changed,
            groups=schedule,
        )
    require(len(result) == 402)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(canonical(check(args.root.absolute())).decode())
