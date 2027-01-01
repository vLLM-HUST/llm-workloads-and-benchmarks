"""Fixed three-row VisionArena continuation protocol. Use only with permitted local data.

The input and result contain private data. Publish no images, prompts or replies.
The final conversation turn is another model's reply, not a gold answer.
"""

import argparse
import base64
import hashlib
import io
import json
import os
import unicodedata
from collections import Counter
from pathlib import Path

# workload-preparation/data/catalogs/visionarena_original_files_v1.json
SOURCE = {
    "repo": "lmarena-ai/VisionArena-Chat",
    "revision": "1394b4f59ab6f1f2e5aff6bc15b448e15960e170",  # pragma: allowlist secret - dataset revision or content digest
    "shard": "data/train-00000-of-00043.parquet",
    "bytes": 1950553531,
    "sha256": "9d7dc3781cba75ddd4c9cce2d67327ffce2ca057bcc59d5c23d8d75bf187397f",  # pragma: allowlist secret - dataset revision or content digest
    "positions": [0, 1, 2],
    "prefix_messages": [3, 1, 5],
}
LIMIT = 1024


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def packed(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf8")


def write_private(path, data):
    content = packed(data)
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
    ) as f:
        f.write(content)
    check(digest(path.read_bytes()) == digest(content), "Output checksum mismatch")


def validate(row, i):
    prefix = row["prefix"]
    check(row["position"] == i, "Incorrect row order")
    check(len(prefix) == SOURCE["prefix_messages"][i], "Unexpected conversation length")
    for j, message in enumerate(prefix):
        check(message["role"] == ("user", "assistant")[j % 2], "Unexpected role")
        check(isinstance(message["content"], str), "Missing text")
    check(
        isinstance(row["reference"], str) and row["reference"].strip(),
        "Missing reference",
    )
    raw = base64.b64decode(row["png"], validate=True)
    check(raw.startswith(b"\x89PNG\r\n\x1a\n"), "Expected PNG")
    check(digest(raw) == row["image_sha256"], "Image digest mismatch")
    check(digest(packed(prefix)) == row["prefix_sha256"], "Prefix digest mismatch")
    check(
        digest(row["reference"].encode("utf8")) == row["reference_sha256"],
        "Reference mismatch",
    )


def extract(record, i):
    from PIL import Image

    check(len(record["images"]) == 1, "Expected one image")
    raw = record["images"][0]["bytes"]
    with Image.open(io.BytesIO(raw)) as image:
        check(image.format == "PNG", "Expected PNG")
        size = list(image.size)
        image.verify()
    messages = [
        {"role": msg["role"], "content": msg["content"]}
        for group in record["conversation"]
        for msg in group
    ]
    check(messages and messages[-1]["role"] == "assistant", "Missing final reply")
    prefix, ref = messages[:-1], messages[-1]["content"]
    row = {
        "position": i,
        "prefix": prefix,
        "prefix_sha256": digest(packed(prefix)),
        "reference": ref,
        "reference_sha256": digest(ref.encode("utf8")),
        "size": size,
        "image_sha256": digest(raw),
        "png": base64.b64encode(raw).decode("ascii"),
    }
    validate(row, i)
    return row


def prepare(path):
    check(path.stat().st_size == SOURCE["bytes"], "Wrong shard size")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
        check(h.hexdigest() == SOURCE["sha256"], "Unverified publisher shard")
        from pyarrow.parquet import ParquetFile

        f.seek(0)
        source = ParquetFile(f)
        check(source.metadata.num_rows == 4629, "Unexpected shard rows")
        batch = next(
            source.iter_batches(batch_size=3, columns=["images", "conversation"])
        )
        rows = [extract(row, i) for i, row in enumerate(batch.to_pylist())]
    check(len(rows) == 3, "Incomplete fixed subset")
    target = Path("vision_input.json")
    write_private(target, {"source": SOURCE, "rows": rows})
    print(
        json.dumps(
            {"verified_rows": len(rows), "input_sha256": digest(target.read_bytes())}
        )
    )


def continuation(row):
    # scripts/run_visionarena_original_continuation.py convention, original PNG bytes.
    messages = [dict(m) for m in row["prefix"]]
    messages[0]["content"] = [
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64," + row["png"]},
        },
        {"type": "text", "text": messages[0]["content"]},
    ]
    return messages


def normalized(text):
    return "".join(
        c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum()
    )


def compare(prediction, reference):
    a, b = normalized(prediction), normalized(reference)
    shared = sum((Counter(a) & Counter(b)).values())
    return {
        "answer_chars": len(a),
        "reference_chars": len(b),
        "overlap_chars": shared,
        "normalized_exact": a == b if a and b else None,
        "char_f1": 2 * shared / (len(a) + len(b)) if a and b else None,
    }


def run():
    target = Path("vision_result.json")
    check(not target.exists(), "Use a fresh result directory")
    data = Path("vision_input.json").read_bytes()
    batch = json.loads(data)
    check(
        batch["source"] == SOURCE and len(batch["rows"]) == 3, "Wrong source or batch"
    )
    for i, row in enumerate(batch["rows"]):
        validate(row, i)
    from probe import chat

    results = []
    for i, row in enumerate(batch["rows"]):
        label = f"vision-{i}"
        messages = continuation(row)
        prompt_hash = digest(packed(messages))
        reply = chat(messages, limit=LIMIT, label=label)
        answer = reply.get("text") or ""
        ok = bool(reply["ok"]) and bool(answer.strip())
        reason = reply.get("reason")
        results.append(
            {
                "position": i,
                "label": label,
                "prefix_messages": len(row["prefix"]),
                "image_size": row["size"],
                "image_sha256": row["image_sha256"],
                "prompt_sha256": prompt_hash,
                "reference_sha256": row["reference_sha256"],
                "ok": ok,
                "reason": reason,
                "inputs": reply.get("inputs"),
                "outputs": reply.get("outputs"),
                "answer": answer,
                "answer_sha256": digest(answer.encode("utf8")),
                "comparison": compare(answer, row["reference"]) if ok else None,
            }
        )
    scores = [
        r["comparison"]
        for r in results
        if r["ok"] and r["comparison"]["char_f1"] is not None
    ]
    summary = {
        "planned": 3,
        "nonempty_success": sum(r["ok"] for r in results),
        "stopped": sum(r["ok"] and r["reason"] == "stop" for r in results),
        "length_limited": sum(r["reason"] == "length" for r in results),
        "comparable": len(scores),
        "normalized_exact_count": sum(s["normalized_exact"] for s in scores),
        "macro_char_f1": sum(s["char_f1"] for s in scores) / len(scores)
        if scores
        else None,
    }
    write_private(
        target,
        {
            "source": SOURCE,
            "input_sha256": digest(data),
            "max_tokens": LIMIT,
            "reference_held_out": True,
            "scope": "Fixed three original continuations. No gold answer, official score or preference judgement.",
            "metric": "NFKC, casefold, retain alphanumerics. Multiset character F1 = 2 * overlap / sum of lengths. Mean over nonempty successful pairs with both normalized lengths positive. Length-limited replies are excluded.",
            "summary": summary,
            "rows": results,
        },
    )
    print(json.dumps(summary))
    if summary["nonempty_success"] < 3:
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("prepare").add_argument("shard", type=Path)
    modes.add_parser("run")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.shard)
    else:
        run()
