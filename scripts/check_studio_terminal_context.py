"""Verify published Terminal context failures without converting recoveries into original scores."""

import gzip
from hashlib import sha1, sha256
import json
from pathlib import Path
import subprocess
import sys

from check_studio_terminal import REV, INVENTORY, PATHS, export, require


def reconcile(d, accounting, receipt):
    required = {
        "trajectory_agent_steps",
        "Harbor_n_episodes",
        "completed_API_latency_entries",
        "HTTP_requests",
        "HTTP_success",
        "HTTP_rejected",
        "output_length_fallback",
        "API_metric_usage",
        "trajectory_usage",
        "usage_delta",
        "budget",
    }
    require(
        required <= accounting.keys()
        and all(
            k in d and type(d[k]) is type(value) and d[k] == value
            for k, value in accounting.items()
        )
    )
    require(
        all(
            type(d[k]) is int and d[k] >= 0
            for k in required
            if k
            not in ("API_metric_usage", "trajectory_usage", "usage_delta", "budget")
        )
    )
    require(receipt["original_result_not_overwritten"] is True)
    require(receipt["exception"] == d["exception_type"] == "ContextLengthExceededError")
    require(d["official_scored"] is False)
    for k in ("verifier", "reward", "CTRF"):
        require(d[k] is receipt[k] is None)
    steps = d["trajectory_agent_steps"]
    extra = d["output_length_fallback"]
    require(
        d["HTTP_success"] == steps + extra
        and d["HTTP_requests"] == d["HTTP_success"] + 1
    )
    require(d["HTTP_rejected"] == 1 and steps == d["completed_API_latency_entries"])
    require(d["Harbor_n_episodes"] == steps + 1)
    require(d["context_tokens"] == 32768 and d["budget"]["max_tokens"] == 4096)
    for key in ("prompt_tokens", "completion_tokens"):
        delta = d["API_metric_usage"][key] - d["trajectory_usage"]["total_" + key]
        require(delta == d["usage_delta"][key] and delta >= 0)
        if not extra:
            require(delta == 0)
    require(d["usage_delta"]["completion_tokens"] == extra * d["budget"]["max_tokens"])


def check(root):
    base = export(root)
    files = {f["path"]: f["sha256"] for f in base["files"].values()}
    repo = Path(__file__).resolve().parents[1]

    def load(path):
        raw = (root / path).read_bytes()
        oid = subprocess.check_output(
            ["git", "-C", repo, "rev-parse", REV + ":" + path], text=True
        ).strip()
        require(sha1(b"blob %d\0" % len(raw) + raw).hexdigest() == oid)
        files[path] = sha256(raw).hexdigest()
        return json.loads(gzip.decompress(raw) if path.endswith(".gz") else raw)

    tasks = {r["task_id"]: r for key in INVENTORY for r in load(PATHS[key])}
    results = {}
    for name in ("async", "cython", "circuit", "cobol", "codeimage"):
        folder = f"reports/terminal-{name}-context-20261027/"
        if name == "async":
            path = PATHS[name]
            d = load(path)
            a = d["original_attempt"]
            budget = a["budget"]
            task, seconds = d["task"], a["agent_seconds"]
            steps, episodes = a["successful_steps"], a["episode_counter"]
            success, rejected = a["HTTP200"], a["HTTP400"]
            elapsed_limit, verifier_limit = (
                budget["agent_timeout_sec"],
                budget["verifier_timeout_sec"],
            )
            require(
                a["context_window"] == 32768
                and a["requested_output_tokens"] == budget["max_tokens"]
            )
        elif name == "cython":
            path = folder + "model-summary.json"
            d = load(path)
            rec = load(folder + "recovery-summary.json")
            src = load(folder + "source-boundary.json")
            controls = load(folder + "controls-summary.json")
            require(rec["task"] == controls["task"] == "build-cython-ext")
            require(
                src["derived_diff_sha256"]
                == d["environment"]["tracked_diff_sha256"]
                == rec["source_diff_sha256"]
            )
            require(
                src["derived_diff_matches_original_capture"]
                and rec["original_native_or_install_snapshot"] is False
            )
            require(
                rec["original_reward"]
                is d["reward"]
                is d["verifier"]
                is d["CTRF"]
                is None
            )
            require(
                d["official_scored"] is False
                and d["trial_exception"]
                == rec["original_exception"]
                == "ContextLengthExceededError"
            )
            require(
                rec["additional_model_attempts"] == 0
                and rec["reward"] == 0
                and rec["test_counts"] == dict(passed=10, failed=1, missing=0)
            )
            budget = d["original_budget"]
            require(budget["context"] == 32768)
            elapsed_limit, verifier_limit = (
                budget["agent_seconds"],
                budget["verifier_seconds"],
            )
            task, seconds = rec["task"], d["agent_elapsed_seconds"]
            steps, episodes = d["successful_Agent_steps"], d["Harbor_episode_counter"]
            success, rejected = d["HTTP_success"], d["HTTP_rejected"]
            require(d["HTTP_requests"] == success + rejected)
        else:
            path = folder + "summary.json"
            d = load(path)
            reconcile(
                d,
                load(folder + "request-accounting.json"),
                load(folder + "receipt-projection.json"),
            )
            if name == "codeimage":
                require(
                    d["corrected_observation"]["actual_steps_field"]
                    == d["trajectory_agent_steps"]
                    == 34
                )
            budget = d["budget"]
            elapsed_limit, verifier_limit = (
                budget["agent_timeout_sec"],
                budget["verifier_timeout_sec"],
            )
            task, seconds = d["task"], d["agent_seconds"]
            steps, episodes = d["trajectory_agent_steps"], d["Harbor_n_episodes"]
            success, rejected = d["HTTP_success"], d["HTTP_rejected"]
        spec = tasks[task]
        require(
            (elapsed_limit, verifier_limit)
            == (spec["agent_timeout_sec"], spec["verifier_timeout_sec"])
        )
        require(0 < seconds < elapsed_limit and 0 < steps < budget["turns"] == 100)
        require(
            rejected == 1 and episodes == steps + 1 and budget["max_tokens"] == 4096
        )
        results[name] = dict(
            task=task,
            source=path,
            steps=steps,
            episodes=episodes,
            successful=success,
            rejected=rejected,
            agent_seconds=seconds,
            timeout=elapsed_limit,
            original_reward=None,
        )
    require(len({r["task"] for r in results.values()}) == 5)
    return dict(
        files=files, revision=REV, task_revision=base["task_revision"], cases=results
    )


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), sort_keys=True, separators=(",", ":")))
