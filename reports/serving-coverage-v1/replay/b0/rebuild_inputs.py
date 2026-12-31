"""Recreate a fixed, untruncated JSONL from a local source. No downloads."""

import argparse
import hashlib
import json
from pathlib import Path

SOURCES = json.loads(Path(__file__).with_name("inputs.json").read_bytes())


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_source(path, spec, use_ranges):
    require(
        path.is_file() and path.stat().st_size == spec["source_bytes"],
        "Source size differs from inputs.json",
    )
    with path.open("rb") as src:
        if use_ranges:
            ranges = spec["original_verified_byte_ranges_inclusive"]
            require(ranges, "This dataset requires a complete source file")
            for r in ranges:
                src.seek(r["first"])
                data = src.read(r["last"] - r["first"] + 1)
                require(digest(data) == r["sha256"], "Source range hash mismatch")
        else:
            h = hashlib.sha256()
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                h.update(chunk)
            require(h.hexdigest() == spec["source_sha256"], "Source hash mismatch")


def first_turns(path, key, spec):
    import duckdb

    field = {"ultrachat-200k": "messages", "wildchat-4.8m": "conversation"}[key]
    check = (
        ", conversation[1].toxic, conversation[1].redacted"
        if key == "wildchat-4.8m"
        else ", FALSE, FALSE"
    )
    settings = {
        "threads": 1,
        "preserve_insertion_order": True,
        "autoinstall_known_extensions": False,
        "autoload_known_extensions": False,
    }
    with duckdb.connect(config=settings) as db:
        rows = db.execute(
            f"SELECT file_row_number, {field}[1].role, {field}[1].content {check} "
            "FROM read_parquet(?, file_row_number=true) LIMIT 220",
            [path.as_posix()],
        ).fetchall()
    out, skipped = [], []
    for i, (n, role, text, toxic, redacted) in enumerate(rows):
        require(i == n, "Parquet rows are out of order")
        if text is None or not text.strip():
            skipped.append(n)
            continue
        require(
            role == "user" and not toxic and not redacted,
            "First message differs from the frozen source",
        )
        out.append(text)
        if len(out) == spec["count"]:
            break
    require(skipped == spec["omitted_empty_0based"], "Empty turns differ")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted(SOURCES))
    parser.add_argument(
        "source", type=Path, help="Path to the specified local source file"
    )
    parser.add_argument("--out", type=Path, help="Optional private directory for JSONL")
    parser.add_argument(
        "--ranges-only",
        action="store_true",
        help="Verify only the original parquet byte ranges, not the entire file",
    )
    args = parser.parse_args()
    key = args.dataset
    spec = SOURCES[key]
    src = args.source.resolve(strict=True)
    require(
        not any(c in str(src) for c in "?*[]"), "Use a local path without wildcards"
    )
    check_source(src, spec, args.ranges_only)
    if key == "gsm8k":
        lines = src.read_bytes().splitlines()
        require(len(lines) == 1319, "Unexpected GSM8K split")
        prompts = [json.loads(line)["question"] for line in lines[: spec["count"]]]
    else:
        prompts = first_turns(src, key, spec)
    require(
        len(prompts) == spec["count"]
        and all(isinstance(s, str) and s.strip() for s in prompts),
        "Invalid prompt count or content",
    )
    data = b"".join(
        (
            json.dumps({"prompt": s}, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        for s in prompts
    )
    require(
        len(data) == spec["input_bytes"] and digest(data) == spec["input_sha256"],
        "Generated input does not match the measured sample",
    )
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        out = args.out / spec["file"]
        require(not out.is_symlink(), "Output cannot be a symlink")
        if out.exists():
            require(out.read_bytes() == data, "Refusing to overwrite a different file")
        else:
            with out.open("xb") as f:
                f.write(data)
    print(
        json.dumps(
            dict(
                dataset=key,
                count=len(prompts),
                bytes=len(data),
                sha256=digest(data),
                source_verification="ranges" if args.ranges_only else "full",
            )
        )
    )


if __name__ == "__main__":
    main()
