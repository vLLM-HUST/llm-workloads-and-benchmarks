"""Verify or rebuild four fixed text workloads from user-provided local files."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["VLLM_NO_USAGE_STATS"] = "1"
os.environ["DO_NOT_TRACK"] = "1"
SOURCES = json.loads(Path(__file__).with_name("sources.json").read_bytes())


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def check_source(path, expected):
    require(path.is_file(), "Missing original: " + path.name)
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    require(value.hexdigest() == expected, "Source SHA-256 mismatch: " + path.name)


def load_tokenizer(folder, spec):
    require(
        folder and folder.is_dir(),
        "Specify --tokenizer with the local Qwen3.5-35B-A3B tokenizer",
    )
    check_source(folder / "tokenizer.json", spec["tokenizer_sha256"])
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(folder.resolve()), local_files_only=True)


def sonnet(path, tok):
    from vllm.benchmarks.datasets.datasets import SonnetDataset

    random.seed(0)
    samples = SonnetDataset(dataset_path=str(path), random_seed=0).sample(
        tokenizer=tok,
        num_requests=200,
        input_len=550,
        prefix_len=200,
        output_len=256,
        return_prompt_formatted=False,
    )
    return [row.prompt for row in samples]


def sharegpt(path, tok):
    import ijson

    prompts = []
    with path.open("rb") as stream:
        for record in ijson.items(stream, "item"):
            turns = record["conversations"]
            if len(turns) < 2 or turns[0].get("from") != "human":
                continue
            text = turns[0]["value"]
            if not 4 <= len(tok.encode(text, add_special_tokens=False)) <= 1024:
                continue
            if len(tok.encode(turns[1]["value"], add_special_tokens=False)) < 4:
                continue
            prompts.append(text)
            if len(prompts) == 200:
                break
    return prompts


def burstgpt(path, tok):
    import pandas as pd

    frame = pd.read_csv(path, usecols=["Model", "Request tokens", "Response tokens"])
    selected = frame[
        (frame["Model"] == "GPT-4")
        & (frame["Response tokens"] > 0)
        & frame["Request tokens"].between(4, 32000)
    ]
    lengths = (
        selected.sample(n=200, random_state=0)["Request tokens"].astype(int).tolist()
    )
    return [
        tok.decode([(i + j) % tok.vocab_size for j in range(n)])
        for i, n in enumerate(lengths)
    ]


def wildchat(path, _tok):
    import pyarrow.parquet as pq

    prompts = []
    table = pq.ParquetFile(path)
    columns = ["conversation", "toxic", "redacted"]
    for batch in table.iter_batches(batch_size=256, columns=columns, use_threads=False):
        for row in batch.to_pylist():
            turns = row["conversation"] or []
            if row["toxic"] or row["redacted"] or not turns:
                continue
            first = turns[0]
            text = first.get("content")
            if first.get("role") != "user" or not isinstance(text, str):
                continue
            if not text.strip() or len(text.encode("utf-8")) > 18000:
                continue
            prompts.append(text)
            if len(prompts) == 200:
                return prompts
    return prompts


BUILD = {
    "sonnet": sonnet,
    "sharegpt-v3": sharegpt,
    "burstgpt-trace": burstgpt,
    "wildchat": wildchat,
}


def serialize(prompts):
    require(len(prompts) == 200, "Expected 200 requests")
    require(all(isinstance(p, str) and p.strip() for p in prompts), "Invalid prompt")
    return b"".join(
        (json.dumps({"prompt": p}, ensure_ascii=False) + "\n").encode("utf-8")
        for p in prompts
    )


def verify_output(path, expected):
    require(path.is_file(), "Missing output " + path.name)
    blob = path.read_bytes()
    require(digest(blob) == expected, "Output SHA-256 mismatch for " + path.name)
    require(
        blob.endswith(b"\n") and blob.count(b"\n") == 200, "Unexpected output layout"
    )
    rows = [json.loads(line) for line in blob.split(b"\n")[:-1]]
    require(all(set(row) == {"prompt"} for row in rows), "Unexpected fields")
    require(
        serialize([row["prompt"] for row in rows]) == blob, "Unexpected serialization"
    )
    return blob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", nargs="+", choices=list(BUILD), help="Defaults to all four workloads"
    )
    src = parser.add_mutually_exclusive_group()
    src.add_argument(
        "--originals",
        type=Path,
        help="Local folder of original files named in sources.json",
    )
    src.add_argument(
        "--source",
        type=Path,
        help="Specific local original file for one --only workload",
    )
    parser.add_argument(
        "--tokenizer", type=Path, help="Local Qwen3.5-35B-A3B tokenizer folder"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Local output directory"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-only",
        action="store_true",
        help="Rebuild in memory and compare existing outputs",
    )
    mode.add_argument(
        "--verify-output-only",
        action="store_true",
        help="Check existing outputs without rebuilding",
    )
    args = parser.parse_args()
    keys = args.only or list(BUILD)
    if not args.verify_output_only:
        require(args.originals or args.source, "Specify --originals or --source")
        require(
            not args.source or len(keys) == 1, "Use --source with one --only workload"
        )

    tok = None
    outputs = {}
    for key in keys:
        spec = SOURCES[key]
        target = args.out / (key + ".jsonl")
        if args.verify_output_only:
            blob = verify_output(target, spec["output_sha256"])
        else:
            path = args.source or (args.originals / spec["file"])
            check_source(path, spec["source_sha256"])
            if key != "wildchat" and tok is None:
                tok = load_tokenizer(args.tokenizer, spec)
            blob = serialize(BUILD[key](path, tok))
            require(
                digest(blob) == spec["output_sha256"],
                "Rebuilt SHA-256 mismatch for " + key,
            )
            if args.check_only or target.exists():
                require(
                    verify_output(target, spec["output_sha256"]) == blob,
                    "Readback mismatch for " + key,
                )
        outputs[target] = blob

    if not (args.check_only or args.verify_output_only):
        args.out.mkdir(parents=True, exist_ok=True)
    for target, blob in outputs.items():
        if not target.exists() and not (args.check_only or args.verify_output_only):
            with target.open("xb") as stream:
                stream.write(blob)
        require(target.read_bytes() == blob, "Readback mismatch for " + target.name)
        stage = "OUTPUT_ONLY" if args.verify_output_only else "REBUILT"
        print(f"OK {stage} {target.name} 200 {len(blob)} {digest(blob)}")


if __name__ == "__main__":
    try:
        main()
    except ImportError as exc:
        raise SystemExit(f"Missing Python dependency: {exc.name}") from None
