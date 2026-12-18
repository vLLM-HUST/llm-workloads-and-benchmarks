"""Offline C200 output audit and bounded T1 request selection. No serving or scoring."""

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha1, sha256
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile

from check_studio_mmlu_pairs import BASE as CASES
from check_studio_mmlu_request_times import extract
from check_studio_mmlu_switches import audit, check, BASE, REV
from vllm_hust_benchmark import mmlu_pro_pyramidkv as adapter

ROSTER = CASES.split("results/")[0] + "bench/materialized.200.cases.json"


def sha(data):
    return sha256(data).hexdigest()


def published(root, name):
    raw = (root / name).read_bytes()
    repo = Path(__file__).resolve().parents[1]
    oid = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", REV + ":" + name], text=True
    ).strip()
    check(sha1(b"blob %d\0" % len(raw) + raw).hexdigest() == oid)
    return raw


def output_class(text):
    check(type(text) is str and bool(text.strip()))
    letter = adapter.extract_answer(text)
    if letter is None:
        return "unparsed"
    if re.search(r"answer is \(?([A-J])\)?|[aA]nswer:\s*([A-J])", text):
        return "pattern"
    return "fallback"


def selection(lengths):
    check(
        len(lengths) == 200 and all(type(n) is int and 0 < n <= 2502 for n in lengths)
    )
    order = sorted(range(200), key=lambda i: (lengths[i], i))
    # Select by input length only. Within each 50-position band take four bin centers.
    slots = [order[start + i] for start in range(0, 200, 50) for i in (6, 18, 31, 43)]
    return sorted(slots), sorted(slots[::2])


def join(rows, ids, prompts):
    check(len(ids) == len(set(ids)) == len(prompts) == 200)
    lookup = {"mmlu-pro-%05d" % r["question_id"]: r for r in rows}
    check(len(lookup) == len(rows) == 12032)
    for key, prompt in zip(ids, prompts, strict=True):
        check(
            key in lookup
            and prompt.endswith(adapter.format_example(lookup[key], answered=False))
        )


def review(root, quality, test, output=None):
    import pyarrow.parquet as pq

    raw = adapter.checked(test, adapter.DATA_HASHES["test"])
    rows = pq.read_table(io.BytesIO(raw)).to_pylist()
    ids = json.loads(published(quality, ROSTER))
    table = list(
        csv.DictReader(io.StringIO(gzip.decompress(published(quality, CASES)).decode()))
    )
    check(
        len(table) == 12032
        and ids == [table[j * 12032 // 200]["case_id"] for j in range(200)]
    )
    wrong_order = sum(
        key != "mmlu-pro-%05d" % rows[j * 12032 // 200]["question_id"]
        for j, key in enumerate(ids)
    )
    timing = extract(root)
    data = audit(root)
    lengths = [r[0] for r in next(iter(timing["runs"].values()))]
    selected, probe = selection(lengths)
    by_run = {}
    pairs = {}
    prompts = None
    for name, study in data["studies"].items():
        pairs[name] = []
        for pair in study["pairs"]:
            texts = []
            for side in ("off", "on"):
                ref = pair[side]
                key = ref["run"]
                archive = (
                    root / (BASE + name + "-school028/" + key + "-evidence.tar.gz")
                ).read_bytes()
                check(sha(archive) == ref["archive"])
                with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
                    if prompts is None:
                        source = tar.extractfile("materialized.200.jsonl").read()
                        check(sha(source) == data["input_sha256"])
                        prompts = [json.loads(s)["prompt"] for s in source.splitlines()]
                        join(rows, ids, prompts)
                    payload = tar.extractfile(key + "/mmlu-pro.json").read()
                check(sha(payload) == ref["raw"])
                doc = json.loads(payload)
                values = doc["generated_texts"]
                check(
                    doc["backend"] == "openai-chat"
                    and doc["input_lens"] == lengths
                    and doc["output_lens"] == [256] * 200
                    and isinstance(values, list)
                    and len(values) == 200
                )
                labels = list(map(output_class, values))
                by_run[key] = dict(
                    n=200,
                    raw=ref["raw"],
                    counts=dict(Counter(labels)),
                    boxed=sum(bool(re.search(r"\\boxed\{[A-J]\}", v)) for v in values),
                )
                texts.append(values)
            pairs[name].append(
                dict(
                    off=pair["off"]["run"],
                    on=pair["on"]["run"],
                    same_text=sum(a == b for a, b in zip(*texts, strict=True)),
                )
            )
    check(len(by_run) == 12)
    records = [
        dict(
            position=i,
            observed_input_tokens=lengths[i],
            probe=i in probe,
            prompt_sha256=sha(prompts[i].encode()),
        )
        for i in selected
    ]
    requests = b"".join(
        adapter.canonical(dict(prompt=prompts[i])) + b"\n" for i in selected
    )
    plan = dict(
        schema="studio-c200-t1/1",
        records=records,
        sha256=sha(requests),
        input_sha256=data["input_sha256"],
        cases_sha256=sha(published(quality, ROSTER)),
        max_tokens=256,
        parallel=8,
        requests=48,
        output_ceiling=12288,
        historical_input_sum=sum(
            lengths[i] * (4 if i in probe else 2) for i in selected
        ),
        max_historical_input=max(lengths[i] for i in selected),
        endpoint="/v1/chat/completions",
        model_tokenizer_verified=False,
        authorized=False,
        quality_eligible=False,
    )
    if output:
        output.mkdir(mode=0o700)
        for path, content in (
            ("inputs.jsonl", requests),
            ("plan.json", adapter.canonical(plan) + b"\n"),
        ):
            with (output / path).open("xb") as f:
                f.write(content)
    return dict(
        revision=REV,
        dataset=adapter.DATASET_REVISION,
        test_sha256=sha(raw),
        wrong_parquet_ordinal=wrong_order,
        runs=by_run,
        pairs=pairs,
        plan=plan,
        new_inference=0,
        quality=None,
        ranking_eligible=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("root", "quality", "test"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--output",
        type=Path,
        help="new local directory for original public prompts, never tracked",
    )
    print(json.dumps(review(**vars(p.parse_args())), sort_keys=True, indent=2))
