"""Offline token accounting on two pinned benchmark tasks. No inference or server."""

import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
import logging
from pathlib import Path
import random
from subprocess import check_output
from types import SimpleNamespace as NS

import numpy as np

import audit_studio_vision_counts as src
from audit_studio_vision_counts import check
from vllm_hust_benchmark.studio_vision_history import REV

MODEL_REV = "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"
ASSETS = {
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
}
TRACE = "scripts/traces/evoscientist-workload-custom.jsonl"
TRACE_BLOB = "0219d4f02ec6e0c1a70dbe5ff7a06ce1c90c4baa"
AUDIT_PIN = "b0c75c7c508e9ef5fc7f4098049868fe07c743f10b39db1ac7b82549ad1379cb"


def digest(obj):
    return sha256(
        json.dumps(obj, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


class Base:
    def __init__(self, random_seed=0, **kw):
        self.random_seed = random_seed

    def maybe_oversample_requests(self, rows, count, *args):
        check(len(rows) == count)


def definitions(files):
    # files_for verifies all four complete source digests before this step.
    scope = dict(
        random=random,
        np=np,
        logger=logging.getLogger(),
        BenchmarkDataset=Base,
        SampleRequest=NS,
    )
    names = {
        "CustomDataset",
        "PrefixRepetitionRandomDataset",
        "gen_prompt_decode_to_target_len",
        "_get_chat_content",
        "_get_chat_messages",
        "_is_chat_messages",
    }
    for path, text in list(files.items())[:2]:
        for node in ast.parse(text).body:
            if getattr(node, "name", None) in names:
                code = "from __future__ import annotations\n" + ast.get_source_segment(
                    text, node
                )
                exec(compile(code, path, "exec"), scope)
    return NS(**scope)


def agent_case(ns, tok, rows):
    data = object.__new__(ns.CustomDataset)
    data.data = rows
    result = []
    for skip in (True, False):
        inputs = data.sample(tokenizer=tok, num_requests=32, skip_chat_template=skip)
        lengths = []
        for sample in inputs:
            request = NS(prompt=sample.prompt, multi_modal_content=None)
            content = ns._get_chat_content(request)
            if hasattr(ns, "_get_chat_messages"):
                check(
                    ns._get_chat_messages(request)
                    == [dict(role="user", content=content)]
                )
            (chunk,) = content
            check(chunk["type"] == "text" and chunk["text"] == sample.prompt)
            messages = [dict(role="user", content=chunk["text"])]
            rendered = tok.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True
            )
            lengths.append((sample.prompt_len, len(rendered)))
        result.append(lengths)
    matrix = []
    for (raw, once), (measured, twice) in zip(*result, strict=True):
        check(once == measured)
        matrix.append([raw, once, twice])
    return dict(
        order="source_file",
        columns=["raw", "one_template", "two_templates"],
        rows=matrix,
        totals=list(map(sum, zip(*matrix))),
        extra_histogram=dict(Counter(z - y for _, y, z in matrix)),
    )


class Capture:
    def __init__(self, tok):
        self.tok = tok
        self.before = {}

    def __getattr__(self, name):
        return getattr(self.tok, name)

    def decode(self, ids, *args, **kwargs):
        text = self.tok.decode(ids, *args, **kwargs)
        if len(ids) == 4096:
            check(text not in self.before)
            self.before[text] = ids
        return text


def common(x, y):
    return next(
        (i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y))
    )


def shared_blocks(sequences, width, size):
    # Only count complete blocks in the designated prefix. Keys include all predecessor IDs.
    check(width % size == 0 and all(len(r) >= width for r in sequences))
    seen = set()
    for row in sequences:
        chain = b""
        for start in range(0, width, size):
            part = bytes.fromhex(digest(row[start : start + size]))
            chain = sha256(chain + part).digest()
            seen.add(chain)
    return len(sequences) * (width // size) - len(seen)


def inspect_sequences(before, after, width=3840):
    differences = []
    for index, (a, b) in enumerate(zip(before, after, strict=True)):
        if a == b:
            continue
        left = common(a, b)
        right = common(a[left:][::-1], b[left:][::-1])
        differences.append(
            dict(
                index=index,
                before=len(a),
                after=len(b),
                first_changed=left,
                removed=len(a) - left - right,
                inserted=len(b) - left - right,
                inside_prefix=left < width,
            )
        )
    stats = []
    for seq in (before, after):
        groups = Counter(tuple(r[:width]) for r in seq)
        stats.append(
            dict(
                tokens=sum(map(len, seq)),
                lengths=dict(Counter(map(len, seq))),
                groups=len(groups),
                pairs=sum(n * (n - 1) // 2 for n in groups.values()),
                sizes=sorted(groups.values()),
                token_ids_sha256=digest(seq),
                repeated_full_blocks={
                    str(b): shared_blocks(seq, width, b)
                    for b in (16, 32, 64, 128)
                    if width % b == 0
                },
            )
        )
    return dict(
        before=stats[0],
        after=stats[1],
        differences=differences,
        first_length_matches=len(before[0]) == len(after[0]),
    )


def prefix_case(ns, tok, seed):
    tap = Capture(tok)
    requests = ns.PrefixRepetitionRandomDataset(random_seed=seed).sample(
        tap, 200, prefix_len=3840, suffix_len=256, num_prefixes=10, output_len=256
    )
    check(len(requests) == len(tap.before) == 200)
    before = [tap.before[r.prompt] for r in requests]
    check(
        all(len(ids) == r.prompt_len for ids, r in zip(before, requests, strict=True))
    )
    after = [tok.encode(r.prompt, add_special_tokens=False) for r in requests]
    return dict(seed=seed, prefix=3840, suffix=256, **inspect_sequences(before, after))


def historical(root, index):
    def git(*args):
        return check_output(["git", "--no-replace-objects", "-C", str(root), *args])

    def blob(path):
        return git("cat-file", "blob", REV + ":" + path)

    raw = index.read_bytes()
    check(sha256(raw).hexdigest() == AUDIT_PIN)
    result = {}
    for scenario in ("agent-research-online", "prefix-repetition-online"):
        groups = {}
        for r in json.loads(raw)["groups"][scenario]:
            base = r["path"].rsplit("/", 1)[0]
            tag = r["family"]
            revision = src.VERSIONS[tag][0]
            path = (
                base + ("/submission" if tag == "v018" else "") + "/env-manifest.json"
            )
            check(
                json.loads(blob(path))["git_info"]["vllm_hust"]["observed"] == revision
            )
            spec = json.loads(blob(base + "/resolved_same_spec.json"))
            client = spec["resolved_client_parameters"]
            check(
                spec["resolved_spec_hash"] == r["spec"]
                and client["num_prompts"] == r["completed"]
                and not r["failed"]
                and "seed" not in client
                and "skip_chat_template" not in client
            )
            if scenario == "agent-research-online":
                check(
                    client["dataset_name"] == "custom"
                    and client["backend"] == "openai-chat"
                    and Path(client["dataset_path"]).name == Path(TRACE).name
                    and r["completed"] == 32
                )
            else:
                check(
                    client["backend"] == "vllm"
                    and client["dataset_name"] == "prefix_repetition"
                    and [
                        client["prefix_repetition_" + k]
                        for k in (
                            "prefix_len",
                            "suffix_len",
                            "num_prefixes",
                            "output_len",
                        )
                    ]
                    == [3840, 256, 10, 256]
                    and r["completed"] == 200
                    and spec["resolved_server_parameters"]["enable_prefix_caching"]
                    is True
                )
            groups.setdefault(tag, []).append(
                dict(
                    raw=r["raw_blob"],
                    environment=git("rev-parse", REV + ":" + path).decode().strip(),
                    reported=r["input_tokens"],
                )
            )
        check(
            set(groups) == {"v018", "m1c", "m2", "m3"}
            and all(len(x) == 3 for x in groups.values())
        )
        result[scenario] = groups
    check(git("rev-parse", REV + ":" + TRACE).decode().strip() == TRACE_BLOB)
    rows = [json.loads(line) for line in blob(TRACE).splitlines()]
    check(len(rows) == 32)
    return result, rows


def audit(root, engine, folder, index):
    import tokenizers
    import transformers
    from transformers import Qwen2TokenizerFast

    history, rows = historical(root, index)
    assets = {k: (folder / k).read_bytes() for k in ASSETS}
    for name, pin in ASSETS.items():
        check(sha256(assets[name]).hexdigest() == pin)
    # Limit to the two checked files. Never import code from a model directory.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        for name in ASSETS:
            (Path(tmp) / name).write_bytes(assets[name])
        tok = Qwen2TokenizerFast.from_pretrained(tmp, local_files_only=True)
    check(tok.vocab_size == 151643)
    profiles = {}
    commits = {}
    for tag in history["agent-research-online"]:
        commit, profile = src.VERSIONS[tag]
        files = src.files_for(engine, commit, profile, True)
        commits[tag] = commit
        if profile in profiles:
            continue
        ns = definitions(files)
        dataset, client, serve, _ = files.values()

        def loc(s, p):
            return src.lines(s, p)[0]

        check(
            "total_input += "
            + ("input_requests" if profile == "upstream" else "outputs")
            + "[i].prompt_len"
            in serve
        )
        profiles[profile] = dict(
            agent=agent_case(ns, tok, rows),
            prefix=prefix_case(ns, tok, 0),
            lines=dict(
                custom=loc(dataset, "class CustomDataset("),
                prefix=loc(dataset, "class PrefixRepetitionRandomDataset("),
                wrap=loc(client, "def _get_chat_content("),
                usage=loc(client, "output.prompt_len = pt")
                if profile == "trend"
                else None,
                align=loc(serve, "if len(first_tokens) == expected:")
                if profile == "trend"
                else None,
            ),
        )
    a, b = profiles["upstream"], profiles["trend"]
    check(a["agent"] == b["agent"] and a["prefix"] == b["prefix"])
    for name, groups in history.items():
        for tag, reps in groups.items():
            if name == "agent-research-online":
                value = a["agent"]["totals"][1 if tag == "v018" else 2]
            else:
                value = a["prefix"]["before" if tag == "v018" else "after"]["tokens"]
            check(all(r["reported"] == value for r in reps))
    return dict(
        schema="studio-rendered-lengths/v1",
        revision=REV,
        source_commits=commits,
        source_lines={k: p["lines"] for k, p in profiles.items()},
        source_pins={k: src.PINS[k] for k in profiles},
        history=history,
        index_sha256=AUDIT_PIN,
        trace_blob=TRACE_BLOB,
        assets=ASSETS,
        tokenizer_revision=MODEL_REV,
        transformers=transformers.__version__,
        tokenizers=tokenizers.__version__,
        numpy=np.__version__,
        agent=a["agent"],
        prefix=[
            a["prefix"],
            prefix_case(
                definitions(src.files_for(engine, *src.VERSIONS["m2"], True)), tok, 1
            ),
        ],
        stage="offline_reconstruction",
        historical_request_match=None,
        cache_hits=None,
        ranking_eligible=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "tokenizer", "index"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            audit(Path.cwd(), args.engine, args.tokenizer, args.index),
            sort_keys=True,
            indent=2,
        )
    )
