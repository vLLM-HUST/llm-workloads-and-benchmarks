"""Bind public ARM64 attempts to task definitions. Keep verifier-only recovery separate."""

import gzip
from hashlib import sha1, sha256
import json
from pathlib import Path
import subprocess
import sys

from check_studio_project_five import REV, FILES, INVENTORY

PATHS = {
    **INVENTORY,
    "diagnostic": FILES["diagnostic"],
    "accepted": "docs/terminal-arm64-acceptance/acceptance-v1.json",
    "ssl_control": "reports/terminal-openssl-arm64-controls-20261026/summary.json",
    "ssl": "reports/terminal-openssl-model-recovery-20261026/summary.json",
    "async_control": "reports/terminal-cancel-async-controls-20261027/summary.json",
    "async": "reports/terminal-cancel-async-partial-recovery-20261027/summary.json",
}


def require(ok):
    if not ok:
        raise ValueError("Terminal evidence mismatch")


def bind(control, attempt, task):
    require(control["task"] == attempt["task"] == task["task_id"])
    require(control["task_revision"] == task["source_revision"])
    require(control["platform"] == attempt["platform"] == "linux/arm64")
    require(control["derived_image"] == attempt["derived_image"])
    require(
        sorted((r["role"], r["passed"], r["tests"]) for r in control["controls"])
        == [("nop", 0, 6), ("oracle", 6, 6)]
    )
    recovery = attempt["recovery"]
    require(
        recovery["additional_Agent_attempts"] == recovery["additional_model_calls"] == 0
    )
    require(recovery["original_tests_unchanged"] and recovery["tests"] == 6)


def context(a):
    require(
        a["exception"] == "ContextLengthExceededError"
        and a["exact_rejected_input_tokens"] is None
    )
    require(
        not a["task_complete"] and not a["verifier_started"] and a["reward"] is None
    )
    require(a["HTTP_requests"] == a["HTTP200"] + a["HTTP400"] and a["HTTP400"] == 1)
    room = a["context_window"] - a["requested_output_tokens"]
    require(0 <= room < a["rejected_input_tokens_lower_bound"])
    return dict(
        window=a["context_window"],
        reserved=a["requested_output_tokens"],
        input_limit=room,
        rejected_min=a["rejected_input_tokens_lower_bound"],
        rejected_exact=None,
        requests=a["HTTP_requests"],
        http200=a["HTTP200"],
        http400=a["HTTP400"],
    )


def export(root):
    repo = Path(__file__).resolve().parents[1]
    tree = subprocess.check_output(
        ["git", "-C", str(repo), "ls-tree", "-r", REV, "--", *PATHS.values()], text=True
    )
    ids = {line.split("\t")[1]: line.split()[2] for line in tree.splitlines()}
    docs, files = {}, {}
    for key, name in PATHS.items():
        raw = (root / name).read_bytes()
        require(sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == ids[name])
        files[key] = dict(path=name, sha256=sha256(raw).hexdigest())
        docs[key] = json.loads(gzip.decompress(raw) if key in INVENTORY else raw)
    tasks = {t["task_id"]: t for key in INVENTORY for t in docs[key]}
    require(len(tasks) == sum(len(docs[k]) for k in INVENTORY) == 89)
    (revision,) = {t["source_revision"] for t in tasks.values()}
    runs = {}
    for key in ("ssl", "async"):
        d = docs[key]
        bind(docs[key + "_control"], d, tasks[d["task"]])
        partial = key == "async"
        a = d["original_attempt"] if partial else d
        rec = d["recovery"]
        if partial:
            require(
                rec["answer_before_after_equal"]
                and d["coverage"]["completed_Agent_score_for_this_task"] is None
            )
        else:
            v = d["original_verifier"]
            require(
                v["reward"] is None
                and not v["tests_started"]
                and rec["answer_file_hashes_unchanged"]
            )
        runs[key] = dict(
            task=d["task"],
            vllm=d["runtime"]["vllm"],
            input=a["model_usage"]["total_prompt_tokens"],
            output=a["model_usage"]["total_completion_tokens"],
            agent_seconds=a["agent_seconds"],
            failure=a["exception"] if partial else v["exception"],
            original_reward=None,
            recovery=dict(
                partial=partial,
                passed=rec["passed"],
                tests=rec["tests"],
                reward=rec["reward"],
            ),
        )
        if partial:
            runs[key]["context"] = context(a)
        else:
            runs[key]["verifier_seconds"] = v["seconds"]
    for key in ("accepted", "diagnostic"):
        d = docs[key]
        require(
            d["source"]["task_revision"] == revision
            and d["task_id"] == runs["ssl"]["task"]
        )
        require(d["sandbox"]["architecture"] in ("linux/arm64", "arm64"))
        require(
            all(
                (r["reward"], r["passed"], r["tests"], r["status"])
                == (int(k != "nop"), 0 if k == "nop" else 6, 6, "scored")
                for k in ("nop", "oracle", "model")
                for r in [d["validation"][k]]
            )
        )
        a = d["agent"]
        new = key == "diagnostic"
        runs[key] = dict(
            task=d["task_id"],
            date=d["date"],
            vllm=d["runtime"].get("versions", d["runtime"])["vllm"],
            input=a["usage"]["total_prompt_tokens"] if new else a["input_tokens"],
            output=a["usage"]["total_completion_tokens"] if new else a["output_tokens"],
            requests=a["api_request_timing_count" if new else "request_timing_count"],
            tools=a["tool_calls"],
            original_reward=d["validation"]["model"]["reward"],
        )
    return dict(
        schema="studio-terminal/1",
        revision=REV,
        task_revision=revision,
        files=files,
        runs=runs,
    )


if __name__ == "__main__":
    print(json.dumps(export(Path(sys.argv[1])), sort_keys=True, separators=(",", ":")))
