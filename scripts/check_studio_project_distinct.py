"""Recompute unit and weighting sensitivity from Git-pinned public project reports."""

from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha1, sha256
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

from check_studio_project_five import FILES, INVENTORY, ORDER, REV

PATHS = {k: FILES[k] for k in ("mmlu", "gold", "revision", "b0", "b1", "swe")}
PATHS.update(INVENTORY)
PATHS["catalog"] = "reports/swe-native018-wave2-final-20261027/catalog.json"
for name in ("gold", "revision"):
    PATHS[name + "_rows"] = (
        "reports/pyramidkv-hle-source-audit-20261009/"
        + name.title()
        + "_subset-inventory.jsonl.gz"
    )
for name in ("research", "olympiad"):
    PATHS[name + "_rows"] = (
        "reports/pyramidkv-frontierscience-inputs-20261009/" + name + "-inventory.jsonl"
    )


def source(root):
    args = [
        "git",
        "-C",
        str(Path(__file__).resolve().parents[1]),
        "ls-tree",
        "-r",
        REV,
        "--",
        *PATHS.values(),
    ]
    ids = {
        line.split("\t")[1]: line.split()[2]
        for line in subprocess.check_output(args, text=True).splitlines()
    }
    rows, files = {}, {}
    for key, path in PATHS.items():
        raw = (root / path).read_bytes()
        if sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != ids.get(path):
            raise ValueError("Git identity mismatch for " + path)
        files[path] = sha256(raw).hexdigest()
        data = gzip.decompress(raw) if path.endswith(".gz") else raw
        if ".csv" in path:
            rows[key] = list(csv.DictReader(data.decode().splitlines()))
        elif ".jsonl" in path:
            rows[key] = list(map(json.loads, data.splitlines()))
        else:
            rows[key] = json.loads(data)
    return rows, files


def groups(rows, key):
    result = defaultdict(list)
    for row in rows:
        if not row[key]:
            raise ValueError("Missing " + key)
        result[row[key]].append(row)
    return result


def unique(rows, key):
    by = groups(rows, key)
    if len(by) != len(rows):
        raise ValueError("Repeated " + key)
    return {k: v[0] for k, v in by.items()}


def rates(rows):
    correct = sum(r["correct"] == "True" for r in rows)
    missing = sum(r["correct"] == "" for r in rows)
    grades = [float(r["score"]) for r in rows if r.get("score")]
    return dict(
        n=len(rows),
        correct=correct,
        unresolved=missing,
        lower=correct / len(rows),
        upper=(correct + missing) / len(rows),
        cut=sum(r["solver_truncated"] == "True" for r in rows) / len(rows),
        graded=len(grades),
        mean_score=mean(grades) if grades else None,
    )


def hle(data):
    names = ("gold", "revision")
    rows = [r for k in names for r in data[k + "_rows"]]
    unique(rows, "question_sha256")
    unique(rows, "source_row_sha256")
    images = groups(
        [r for r in rows if r["problem_image_present"]], "problem_image_sha256"
    )
    out = {}
    for k in names:
        labels = unique(data[k], "case_id")
        by = defaultdict(list)
        for row in data[k + "_rows"]:
            r = labels.pop(k + "-" + row["id"])
            if (
                r["subject"] != row["category"]
                or (r["modality"] == "image") != row["problem_image_present"]
            ):
                raise ValueError("HLE label mismatch")
            if row["problem_image_present"]:
                by[row["problem_image_sha256"]].append(r)
        if labels:
            raise ValueError("Unmatched HLE labels")
        macro = [rates(v) for v in by.values()]
        out[k] = dict(
            questions=len(data[k]),
            image_rows=rates(sum(by.values(), [])),
            image_groups=len(by),
            shared_across_tracks=sum(len(images[i]) > len(v) for i, v in by.items()),
            equal_image={
                m: mean(r[m] for r in macro) for m in ("lower", "upper", "cut")
            },
            singleton=rates([v[0] for i, v in by.items() if len(images[i]) == 1]),
        )
    return out


def frontier(data):
    out = {}
    for arm in ("b0", "b1"):
        labels = unique(data[arm], "case_id")
        for k in ("research", "olympiad"):
            rows = data[k + "_rows"]
            by = groups(rows, "source_row_sha256")
            cases = {}
            for i, r in enumerate(rows):
                label = labels.pop(f"{k}-{i:04d}")
                if (i, label["subject"], label["track"]) != (
                    r["source_index"],
                    r["subject"],
                    k,
                ):
                    raise ValueError("Frontier label mismatch")
                cases[i] = label
            variants = dict(
                published=rows,
                first=[v[0] for v in by.values()],
                last=[v[-1] for v in by.values()],
                singleton=[v[0] for v in by.values() if len(v) == 1],
            )
            out[k + "_" + arm] = dict(
                repeated=[
                    [r["source_index"] for r in v] for v in by.values() if len(v) > 1
                ],
                distinct={
                    f: len(groups(rows, f))
                    for f in (
                        "problem_sha256",
                        "rendered_prompt_sha256",
                        "reference_sha256",
                        "task_group_id",
                    )
                },
                **{
                    name: dict(
                        rates([cases[r["source_index"]] for r in rr]),
                        audit_tokens=sum(r["prompt_tokens"] for r in rr),
                    )
                    for name, rr in variants.items()
                },
            )
        if labels:
            raise ValueError("Unmatched Frontier labels")
    return out


def build(root):
    data, files = source(root)
    m = data["mmlu"]
    lengths = groups(m, "prompt_tokens")
    mmlu = dict(
        cases=len(unique(m, "case_id")),
        lengths=len(lengths),
        conflicting_lengths=sum(
            len({r["correct"] for r in v}) > 1 for v in lengths.values()
        ),
        accuracy=mean(int(r["correct"]) for r in m),
        equal_length=mean(mean(int(r["correct"]) for r in v) for v in lengths.values()),
    )
    entries = data["catalog"]["entries"]
    swe = dict(scored_tasks=len(unique(entries, "task_identity_sha256")), arms={})
    for arm, rows in groups(data["swe"], "arm").items():
        by = groups(rows, "program")
        swe["arms"][arm] = dict(
            requests=len(rows),
            programs=len(by),
            request_s=mean(float(r["latency"]) for r in rows),
            equal_program_s=mean(
                mean(float(r["latency"]) for r in v) for v in by.values()
            ),
        )
    tasks = [r for k in INVENTORY for r in data[k]]
    terminal = dict(
        tasks=len(unique(tasks, "task_id")), image_refs=len(groups(tasks, "image"))
    )
    for path in (
        "instruction.md",
        "task.toml",
        "environment/Dockerfile",
        "tests/test.sh",
    ):
        counts = Counter(
            r["files"][path]["sha256"] for r in tasks if path in r["files"]
        )
        terminal[path] = dict(
            present=sum(counts.values()),
            distinct=len(counts),
            largest=max(counts.values()),
        )
    return dict(
        schema="project-distinct.v1",
        revision=REV,
        files=files,
        datasets=dict(
            zip(ORDER, (mmlu, hle(data), frontier(data), swe, terminal), strict=True)
        ),
    )


if __name__ == "__main__":
    print(
        json.dumps(build(Path(sys.argv[1])), sort_keys=True, indent=2, allow_nan=False)
    )
