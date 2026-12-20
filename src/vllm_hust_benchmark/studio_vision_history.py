"""Export existing VisionArena run summaries. No image, prompt or machine identity export."""

from hashlib import sha1
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median
from subprocess import check_output

from .studio_plan import decode

REV = "bd50b07b39d4f5e836348f4f5f1e9c2a9e548ced"
OCT = "reports/issue-214-v018-three-repeat-20261007/evidence/visionarena-online"
DIAG = "reports/issue_151_retest_raw_results"
TREND = "submissions/stable-trend-"
METRICS = (
    "num_prompts",
    "completed",
    "failed",
    "duration",
    "request_rate",
    "total_input_tokens",
    "total_output_tokens",
    "output_throughput",
    "mean_ttft_ms",
    "median_ttft_ms",
    "p99_ttft_ms",
    "mean_tpot_ms",
    "max_concurrent_requests",
)


def check(ok):
    if not ok:
        raise ValueError("Inconsistent VisionArena history")


def metrics(raw):
    out = {k: raw[k] for k in METRICS}
    check(all(type(v) in (float, int) and isfinite(v) and v >= 0 for v in out.values()))
    check(
        raw["backend"] == "openai-chat"
        and raw["model_id"].endswith("Qwen2.5-VL-7B-Instruct")
    )
    check(
        raw["num_prompts"] == 1000 == raw["completed"] + raw["failed"]
        and raw["request_rate"] == 1
    )
    check(
        raw["duration"] > 0
        and isclose(
            raw["total_output_tokens"] / raw["duration"], raw["output_throughput"]
        )
    )
    return out


def bound(raw, lb, spec, proof):
    check(spec == lb["same_spec"] and lb["workload"]["name"] == "visionarena-online")
    server, client = (
        spec["resolved_server_parameters"],
        spec["resolved_client_parameters"],
    )
    check(
        server["model"] == client["model"] == raw["model_id"]
        and client["backend"] == raw["backend"]
    )
    check(
        client["num_prompts"] == raw["num_prompts"]
        and client["request_rate"] == raw["request_rate"]
    )
    check(lb["hardware"]["chip_model"] == "910B2" and lb["hardware"]["chip_count"] == 1)
    check(
        server["tensor_parallel_size"] == 1
        and server["dtype"] == "float16"
        and server["limit_mm_per_prompt"] == {"image": 1}
    )
    check(
        lb["metrics"]["ttft_ms"] == raw["mean_ttft_ms"]
        and lb["metrics"]["throughput_tps"] == raw["output_throughput"]
    )
    s = proof["selection"]
    check(
        proof["schema_version"] == "visionarena-frozen-input/v1"
        and s["selected_rows"] == raw["num_prompts"]
    )
    return dict(
        content=s["content_sha256"],
        indices=s["source_index_sha256"],
        revision=proof["dataset"]["revision"],
        shard=proof["source_shard"]["sha256"],
        loader=proof["runtime"]["validated_datasets_version"],
        spec=spec["resolved_spec_hash"],
        engine=lb["engine"],
        version=lb["engine_version"],
        hardware="910B2",
        tp=1,
        precision=server["dtype"],
        context=server["max_model_len"],
        memory_fraction=server["gpu_memory_utilization"],
        python=lb["environment"]["python_version"],
    )


def extract(root):
    def git(*args):
        return check_output(["git", "--no-replace-objects", "-C", str(root), *args])

    names = (
        git("ls-tree", "-r", "--name-only", REV, "--", OCT, DIAG, "submissions")
        .decode()
        .splitlines()
    )
    paths = sorted(
        p
        for p in names
        if (
            p.startswith(OCT + "/")
            or p.startswith(TREND)
            and "-visionarena-" in p
            and "/repeats/" in p
        )
        and p.endswith("/raw_benchmark_result.json")
        or p.startswith(DIAG + "/")
        and "/visionarena-online/" in p
        and p.endswith("/raw.json")
    )
    pins = {}

    def get(path):
        data = git("cat-file", "blob", REV + ":" + path)
        blob = sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        check(blob == git("rev-parse", REV + ":" + path).decode().strip())
        pins[path] = blob
        return decode(data)

    groups = {}
    for path in paths:
        base = path.rsplit("/", 1)[0]
        raw = get(path)
        row = dict(path=path, date=raw["date"], metrics=metrics(raw))
        if path.startswith(DIAG):
            env = get(base + "/env-manifest.json")
            check(env["artifact_class"] == "diagnostic_historical_retest")
            tag = "diagnostic-" + path.split("/")[2]
            check(env["engine_commit_observed"].startswith(path.split("/")[2]))
            row.update(
                binding=None,
                refs={
                    k: env[k]
                    for k in (
                        "engine_commit_observed",
                        "plugin_commit_observed",
                        "engine_patch_sha256",
                        "plugin_patch_sha256",
                        "dtype",
                    )
                },
            )
        else:
            oct_run = path.startswith(OCT)
            folder = base + ("/submission" if oct_run else "")
            row["binding"] = bound(
                raw,
                get(folder + "/run_leaderboard.json"),
                get(base + "/resolved_same_spec.json"),
                get(folder + "/input_provenance.json"),
            )
            if oct_run:
                tag = "v018"
                row["refs"] = {}
                for key in ("engine", "plugin"):
                    prefix = base + "/source-provenance/" + key
                    source = get(prefix + ".json")
                    check(source == get(prefix + "-after.json"))
                    row["refs"][key] = {
                        k: source[k]
                        for k in (
                            "observed_commit",
                            "status",
                            "tracked_patch_sha256",
                            "working_tree_sha256",
                        )
                    }
            else:
                home = base.split("/repeats/")[0]
                tag = home[len(TREND) :].split("-")[0]
                suite = get(home + "/repeat_suite.json")
                check(suite["evidence_label"] == "real-online-frozen-input")
                row["refs"] = suite["resolved_refs"]
                selection = suite["selection"]
                check(selection["primary_metric_name"] == "ttft_ms")
                row["selected"] = base == home + "/" + selection["selected_result_dir"]
                if row["selected"]:
                    check(
                        raw == get(home + "/raw_benchmark_result.json")
                        and selection["median_value"] == raw["mean_ttft_ms"]
                    )
        groups.setdefault(tag, []).append(row)
    check(
        len(paths) == len({r["date"] for rows in groups.values() for r in rows}) == 21
        and len(groups) == 7
    )
    for tag, rows in groups.items():
        check(len(rows) == 3)
        if tag.startswith("m"):
            (chosen,) = [r for r in rows if r["selected"]]
            check(
                chosen["metrics"]["mean_ttft_ms"]
                == median(r["metrics"]["mean_ttft_ms"] for r in rows)
            )
    return dict(
        schema="studio-vision-history/v1", revision=REV, files=pins, groups=groups
    )


if __name__ == "__main__":
    print(
        json.dumps(
            extract(Path.cwd()),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
