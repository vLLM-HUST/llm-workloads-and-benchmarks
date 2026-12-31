"""Offline InfiniteBench math_find performance sample. No network or model inference."""

from pathlib import Path
import argparse
import hashlib
import json
import re
from tokenizers import Tokenizer

LIMIT = 31744


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def select(row, tok):
    q = row["input"]
    match = re.search(r"The .+ of", q)
    require(match is not None, "Unexpected math_find schema")
    target = match.group(0).lower()[:-3]
    prompt = f"What is {target} in the following list?\n\n{row['context']}\n\n{q}"
    ids = tok.encode(prompt, add_special_tokens=True).ids
    require(len(ids) > LIMIT, "Expected a long input")
    head = LIMIT // 2
    sliced = ids[:head] + ids[-head:]
    text = tok.decode(sliced, skip_special_tokens=True)
    new_length = len(tok.encode(text, add_special_tokens=False).ids)
    require(0 < new_length <= LIMIT and text.endswith(q), "Invalid truncated sample")
    return text, len(ids), new_length


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["14b", "35b"])
    parser.add_argument("source", type=Path, help="Original math_find.jsonl")
    parser.add_argument("tokenizer", type=Path, help="Local tokenizer.json")
    parser.add_argument("--out", type=Path, help="Optional private output directory")
    args = parser.parse_args()
    spec = json.loads(Path(__file__).with_name("math_find.json").read_bytes())
    cfg = spec["models"][args.model]
    raw = args.source.read_bytes()
    require(sha256(raw) == spec["source_sha256"], "Source hash mismatch")
    require(
        sha256(args.tokenizer.read_bytes()) == cfg["tokenizer_sha256"],
        "Tokenizer hash mismatch",
    )
    tok = Tokenizer.from_file(str(args.tokenizer))
    require(
        tok.truncation is None and tok.padding is None, "Tokenizer has length settings"
    )
    lines = raw.splitlines()
    require(len(lines) == 350, "Unexpected source row count")
    records = [select(json.loads(b), tok) for b in lines[:200]]
    require(len(records) == 200, "Invalid sample count")
    out = b"".join(
        (
            json.dumps({"prompt": t}, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        for t, _, _ in records
    )
    stats = dict(
        model=args.model,
        file=cfg["file"],
        count=len(records),
        input_bytes=len(out),
        input_sha256=sha256(out),
        original_min=min(n for _, n, _ in records),
        original_max=max(n for _, n, _ in records),
        truncated_min=min(x for _, _, x in records),
        truncated_max=max(x for _, _, x in records),
    )
    for field in (
        "input_bytes",
        "input_sha256",
        "original_min",
        "original_max",
        "truncated_min",
        "truncated_max",
    ):
        require(
            stats[field] == cfg[field], "Rebuilt sample differs from the fixed input"
        )
    print(json.dumps(stats), flush=True)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        dst = args.out / cfg["file"]
        require(not dst.is_symlink(), "Output cannot be a symlink")
        if dst.exists():
            require(dst.read_bytes() == out, "Refusing to overwrite a different file")
        else:
            with dst.open("xb") as f:
                f.write(out)


if __name__ == "__main__":
    main()
