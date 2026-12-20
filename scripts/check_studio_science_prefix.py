"""Join public historical results to frozen science positions, never to the generated input."""

import argparse
import csv
import gzip
from hashlib import sha1, sha256
from importlib.resources import files
import io
import json
from pathlib import Path
import subprocess

from check_studio_project_five import REV, FILES
from vllm_hust_benchmark.studio_science import PIN, canonical, check


def align(track, inventory, rows, results, *, judges=False):
    scores = [r for r in results if r["track"] == track]
    index = {r["case_id"]: r for r in scores}
    check(len(inventory) == len(rows) == len(index) == len(scores))
    flags = []
    truncated = []
    for i, (src, plan) in enumerate(zip(inventory, rows, strict=True)):
        check(src["source_index"] == i and src["source_row_sha256"] == plan[0])
        hle = track in ("gold", "revision")
        case = track + "-" + (src["id"] if hle else f"{i:04d}")
        check(case in index)
        r = index.pop(case)
        check(r["subject"] == src["category" if hle else "subject"])
        if hle:
            check(
                r["answer_type"] == src["answer_type"]
                and r["modality"] == ("image" if plan[1] else "text")
            )
        else:
            check(
                src["task_id"] == f"{track}/test/{i:03d}"
                and src["prompt_tokens"] == plan[2]
            )
        check(r["solver_status"] == "ok" and r["correct"] in ("", "True", "False"))
        check(r["judge_status"] == ("invalid_judge" if not r["correct"] else "ok"))
        check(r["solver_truncated"] in ("True", "False"))
        if judges:
            check(r.get("judge_truncated") in ("True", "False"))
            if r["judge_truncated"] == "True":
                truncated.append(i)
        flags.append(
            [
                int(r["solver_truncated"] == "True"),
                {"": None, "False": 0, "True": 1}[r["correct"]],
            ]
        )
    check(not index)
    return truncated if judges else flags


def export(root, *, judges=False):
    raw = (
        files("llm_serving_workloads.studio")
        .joinpath("science-plans-v1.json")
        .read_bytes()
    )
    check(sha256(raw).hexdigest() == PIN)
    repo = Path(__file__).resolve().parents[1]
    pins = {}

    def read(path):
        blob = (root / path).read_bytes()
        oid = subprocess.check_output(
            ["git", "-C", repo, "rev-parse", REV + ":" + path], text=True
        ).strip()
        check(sha1(b"blob %d\0" % len(blob) + blob).hexdigest() == oid)
        pins[path] = sha256(blob).hexdigest()
        return blob

    tracks = {}
    for track, d in json.loads(raw).items():
        path = d["inventory"]
        blob = read(path)
        check(pins[path] == d["inventory_sha256"])
        inventory = list(
            map(
                json.loads,
                (gzip.decompress(blob) if path.endswith(".gz") else blob).splitlines(),
            )
        )
        tracks[track] = {}
        for ref in d["observed"]:
            table = list(
                csv.DictReader(io.StringIO(read(FILES[ref]).decode("utf-8-sig")))
            )
            tracks[track][ref] = align(
                track, inventory, d["rows"], table, judges=judges
            )
    return dict(revision=REV, registry=PIN, files=pins, tracks=tracks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--judges",
        action="store_true",
        help="Export zero-based positions with truncated judges",
    )
    print(canonical(export(**vars(parser.parse_args()))).decode())
