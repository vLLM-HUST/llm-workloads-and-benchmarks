"""Reconcile project MOD reviews with the fixed five-shot input inventory and paired outcomes."""

import gzip
from hashlib import sha1, sha256
import json
from pathlib import Path
import subprocess
import sys

from check_studio_project_five import REV, ORDER

PYRAMID = "pyramidkv-ascend-migration"
KV = "kvcompress-ascend"
REPORTS = {
    PYRAMID: "pyramidkv-five-dataset-adaptation-20261009",
    KV: "kvcompress-five-dataset-applicability-20261011",
    "dla": "dla-five-dataset-applicability-20261020",
    "latchmoe": "latchmoe-five-datasets-20261010",
}
FILES = {k: "reports/" + v + "/applicability.json" for k, v in REPORTS.items()}
FILES.update(
    {
        k: "reports/" + REPORTS[PYRAMID] + "/" + k
        for k in (
            "plan/contract.json",
            "plan/inventory-parts.json",
            "plan/inventory.jsonl.gz.part01",
            "plan/inventory.jsonl.gz.part02",
            "plan/tasks.json",
            "length-audit.json",
            "comparison.json",
            "paired-outcome-audit.json",
        )
    }
)


def check(ok):
    if not ok:
        raise ValueError("Project applicability evidence mismatch")


def reach(lengths, budget, minimum, threshold):
    return sum(budget >= minimum and n + budget >= threshold for n in lengths)


def indexed(rows):
    out = {r["case_id"]: r for r in rows}
    check(len(rows) == len(out))
    return out


def export(root):
    repo = Path(__file__).resolve().parents[1]
    tree = subprocess.check_output(
        ["git", "-C", str(repo), "ls-tree", "-r", REV, "--", *FILES.values()], text=True
    )
    ids = {line.split("\t")[1]: line.split()[2] for line in tree.splitlines()}
    files, docs = {}, {}
    for k, p in FILES.items():
        data = (root / p).read_bytes()
        check(sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == ids[p])
        files[k] = dict(path=p, sha256=sha256(data).hexdigest())
        docs[k] = json.loads(data) if p.endswith(".json") else data
    reviews = {}
    for mod in REPORTS:
        d = docs[mod]
        check(d.get("mod", "latchmoe") == mod and d["optimization_claims"] == [])
        rows = {}
        for r in d.get("datasets", d.get("rows")):
            name = (
                r["dataset"].lower().replace(" ", "-") if mod == "latchmoe" else r["id"]
            )
            revision = r.get("revision", r.get("dataset_revision"))
            status = r.get("status", r.get("applicability"))
            item = rows.setdefault(
                name, dict(revision=revision, status=status, tracks=[])
            )
            check(
                status in ("blocked", "not-exercised")
                and item["revision"] == revision
                and item["status"] == status
            )
            item["tracks"].append(r.get("track"))
        check(set(rows) == set(ORDER))
        for key, r in rows.items():
            check(
                r["tracks"]
                == (
                    ["olympiad", "research"]
                    if mod == "latchmoe" and key == "frontierscience"
                    else [None]
                )
            )
        reviews[mod] = dict(date=d.get("date", d.get("generated_date")), datasets=rows)
    c, parts = docs["plan/contract.json"], docs["plan/inventory-parts.json"]
    inventory = b"".join(docs["plan/" + p["path"]] for p in parts["parts"])
    check(
        sha256(inventory).hexdigest()
        == parts["sha256"]
        == c["files_sha256"]["inventory.jsonl.gz"]
    )
    check(c["files_sha256"]["tasks.json"] == files["plan/tasks.json"]["sha256"])
    rows = [json.loads(line) for line in gzip.decompress(inventory).splitlines()]
    idx = {r["question_id"]: r for r in rows}
    check(len(idx) == len(rows) == c["full_test_count"] == 12032)
    lengths = [r["prompt_tokens"] for r in rows]
    threshold = c["runtime"]["method_config"]["method_config"][
        "min_compression_prompt_tokens"
    ]
    eligible = sum(n > threshold for n in lengths)
    check(
        eligible
        == c["full_eligible_tasks"]
        == docs["length-audit.json"]["eligible_count"]
        == 0
    )
    tasks = indexed(docs["plan/tasks.json"])
    check(len(tasks) == 70 and len(set(t["question_id"] for t in tasks.values())) == 70)
    for key, t in tasks.items():
        check(all(t[k] == v for k, v in idx[t["question_id"]].items()))
        check(key == "mmlu-pro-%05d" % t["question_id"])
    cmp = docs["comparison.json"]
    check(
        cmp["contract_sha256"] == files["plan/contract.json"]["sha256"]
        and cmp["control_path_verified"]
    )
    arms = {}
    for name in ("B0", "B1"):
        a = cmp["arms"][name]
        check(a["compression"] == dict(verified=True, errors=[], transactions=[]))
        out = indexed(a["quality"]["outcomes"])
        check(
            out.keys() == tasks.keys()
            and all(
                v["valid"]
                and v["transport_success"]
                and not v["eligible"]
                and tasks[k]["category"] == v["category"]
                for k, v in out.items()
            )
        )
        arms[name] = out
    check(
        arms["B0"] == arms["B1"]
        and docs["paired-outcome-audit.json"]["identical_extracted_prediction_count"]
        == 70
    )
    kv = docs[KV]["profile"]
    limit, minimum = (
        kv["compression_threshold_tokens"],
        kv["minimum_output_budget_tokens"],
    )
    output = c["generation"]["max_tokens"]
    first = limit - max(lengths)
    check(first > output and first >= minimum)
    screen = dict(
        n=len(rows),
        shortest=min(lengths),
        longest=max(lengths),
        output=output,
        prefill_exclusive=threshold,
        eligible=eligible,
        subset=len(tasks),
        transactions_per_arm=0,
        correct_per_arm=sum(r["correct"] for r in arms["B0"].values()),
        kv_threshold=limit,
        min_output=minimum,
        first_possible_budget=first,
        possible_by_budget={
            str(b): reach(lengths, b, minimum, limit)
            for b in (output, 4096, first - 1, first, 7168, 8192)
        },
    )
    return dict(
        revision=REV,
        files=files,
        reviews=reviews,
        screen=screen,
        ranking_eligible=False,
    )


if __name__ == "__main__":
    print(json.dumps(export(Path(sys.argv[1])), sort_keys=True, separators=(",", ":")))
