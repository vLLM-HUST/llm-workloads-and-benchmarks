"""Bind pre-run subject and answer format to the exact scored inventory positions."""

import gzip
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
import sys

from check_studio_science_prefix import export, check, canonical


def classify(track, rows, plans):
    hle = track in ("gold", "revision")
    result = []
    for i, (r, plan) in enumerate(zip(rows, plans, strict=True)):
        check(r["source_index"] == i and r["source_row_sha256"] == plan[0])
        subject = r["category" if hle else "subject"]
        kind = r["answer_type"] if hle else None
        check(isinstance(subject, str) and bool(subject.strip()))
        if hle:
            check(
                kind in ("multipleChoice", "exactMatch")
                and r["problem_image_present"] == plan[1]
            )
        else:
            check(r["prompt_tokens"] == plan[2])
        result.append([subject, kind])
    return result


def build(root):
    doc = export(root)
    plans = json.loads(
        files("llm_serving_workloads.studio")
        .joinpath("science-plans-v1.json")
        .read_bytes()
    )
    for k, track in plans.items():
        path = track["inventory"]
        raw = (root / path).read_bytes()
        check(sha256(raw).hexdigest() == doc["files"][path])
        rows = (gzip.decompress(raw) if path.endswith(".gz") else raw).splitlines()
        doc["tracks"][k] = classify(k, map(json.loads, rows), track["rows"])
    return doc


if __name__ == "__main__":
    print(canonical(build(Path(sys.argv[1]))).decode())
