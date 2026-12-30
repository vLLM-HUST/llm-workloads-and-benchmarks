"""Recreate the public timing evidence from the retained private capsule, without extraction."""

import argparse
import gzip
import hashlib
import json
import re
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE_SHA = "680d42340ee902b68a77dfa4b4b45daa889d70c67141ee12940f5137b1da6975"  # pragma: allowlist secret
SEAL = "387551917751e8eca95cd1562600762dc14d4151cc2e7e95250ece7bd9a54f9f"  # pragma: allowlist secret


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def check_stream(raw, row):
    stamps, endings, done, usage = [], [], 0, None
    for line in gzip.decompress(raw).splitlines():
        event = json.loads(line)
        if not event["raw"].startswith("data:"):
            continue
        value = event["raw"][5:].strip()
        if value == "[DONE]":
            done += 1
            continue
        response = json.loads(value)
        assert not done and not response.get("error")
        if response.get("usage"):
            usage = response["usage"]
        for choice in response["choices"]:
            delta = choice.get("delta", {})
            if any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")):
                if not stamps:
                    assert not delta.get("content")
                stamps.append(event["clock"]["monotonic"])
            if choice.get("finish_reason"):
                endings.append(choice["finish_reason"])
    assert done == 1 and endings == [row["finish_reason"]] == ["length"]
    assert stamps == sorted(stamps)
    assert stamps[0] == row["first_token"]["monotonic"]
    assert stamps[-1] == row["last_token"]["monotonic"] <= row["end"]["monotonic"]
    assert usage == row["usage"] and usage["completion_tokens"] == 256
    assert usage["prompt_tokens"] == row["input_tokens"]
    assert usage["prompt_tokens_details"]["cached_tokens"] == 0


def samples(rows, start, end):
    result = []
    for row in rows:
        if not start <= row["monotonic_start"] <= row["monotonic_end"] <= end:
            continue
        assert row["returncode"] == 0
        lines = row["raw"].splitlines()
        cards = {}
        for i, line in enumerate(lines):
            match = re.match(r"^\|\s*(\d+)\s+910B2\s*\|\s*OK\s*\|", line)
            if match:
                cards[int(match[1])] = int(lines[i + 1].split("|")[3].split()[0])
        assert set(cards) == {0, 1}
        result.append([cards[0], cards[1]])
    return result


def redact(directory):
    archive = directory / "r11-9450-raw.tar.gz"
    assert digest(archive.read_bytes()) == ARCHIVE_SHA
    files = {}
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            if item.isfile():
                assert item.name not in files
                files[item.name] = tar.extractfile(item).read()

    def raw(name):
        return files["continuous-B1/" + name]

    def get(name):
        return json.loads(raw(name + ".json"))

    index = get("checksums")
    assert digest(raw("checksums.json")) == SEAL and len(index) == 1793
    assert all(digest(raw(name)) == expected for name, expected in index.items())
    assert files["launch.exit"].strip() == b"0"
    for stage in ("before", "after"):
        idle = json.loads(files[stage + "-idle.json"])
        assert idle["idle"] and idle["mapping"]["physical_cards"] == [0, 1]
    receipt, cleanup = get("receipt"), get("cleanup")
    assert receipt["completed"] and receipt["quiescent"] and not receipt["failure"]
    assert cleanup["quiescent"] and any(i["signal"] == 9 for i in cleanup["actions"])
    assert receipt["kind"] == "continuous" and receipt["role"] == "B1"
    assert b"workers still running after SIGTERM; sending SIGKILL count=1" in raw(
        "service.log"
    )
    assert b"EngineCore: request processing complete" in raw("service.log")
    assert len(get("service/compilation-after-measurement")) == 2
    command = get("service/launch-command")["command"]
    for flag, value in (
        ("--dtype", "bfloat16"),
        ("--tensor-parallel-size", "2"),
        ("--reasoning-parser", "qwen3"),
    ):
        assert command[command.index(flag) + 1] == value
    plan = get("service/plan")
    assert plan["kind"] == "continuous" and plan["physical_cards"] == [0, 1]
    assert get("deployment")["release"] == plan["engine_release"]
    assert all(
        (
            item["sealed"]
            and item["torch_dynamo_guard"]
            and item["triton_guard"]
            and not item["cann_guard"]
            and not item["observed_compilations"]
            and not item["failure"]
        )
        for item in get("service/compilation-after-measurement")
    )
    lock = get("installed-files")
    assert len(lock) == 9256
    assert (
        digest(json.dumps(lock, sort_keys=True, separators=(",", ":")).encode())
        == get("deployment")["measured_runtime"]["installed_files_canonical_sha256"]
    )
    for boundary in ("before-warmup", "after-measurement"):
        for rank in get("service/capacity-" + boundary):
            cap = rank["capacity"]
            assert (
                cap["execution_seats"],
                cap["resident_seats"],
                cap["speculative_tokens"],
            ) == (36, 54, 2)
    protocol = (directory / "official-protocol-inputs.json").read_bytes()
    pin = json.loads(protocol)
    model = (directory / "qwen3.5-35b-a3b.json").read_bytes()
    assert digest(model) == pin["model_manifest_sha256"]
    weights = {
        **get("model-weights"),
        **json.loads(files["auxiliary.json"])["auxiliary_files"],
    }
    manifest = json.loads(model)["files"]
    assert weights.keys() == manifest.keys() and len(weights) == 25
    assert all(
        weights[name][key] == meta[key]
        for name, meta in manifest.items()
        for key in ("sha256", "bytes")
    )
    assert (
        digest(raw("inputs/prepare_continuous.py")) == pin["continuous_recipe_sha256"]
    )
    assert (
        digest(raw("inputs/continuous-inputs-r1.json"))
        == pin["continuous_input_sha256"]
        == plan["input_sha256"]
    )
    inputs = get("inputs/continuous-inputs-r1")
    assert inputs == get("service/request-plan")
    assert get("service/tokenize-preflight") == [
        {k: case[k] for k in ("input_tokens", "token_ids_sha256")}
        for cases in inputs.values()
        for case in cases
    ]
    warmup = get("service/serving-warmup/receipt")
    assert (
        warmup["completed"]
        and not warmup["formal_answers_reused"]
        and len(warmup["requests"]) == 71
    )
    for step in warmup["requests"]:
        path = f"service/serving-warmup/{step['ordinal']:04d}"
        assert digest(raw(path + ".request.json")) == step["request_sha256"]
        assert digest(raw(path + ".sse")) == step["sse_sha256"]
    runtime = get("service/runtime-identity")
    assert runtime["plan_sha256"] == digest(raw("service/plan.json"))
    assert runtime["cann_home"].endswith("cann-9.1.0")
    result = dict(
        archive_sha256=ARCHIVE_SHA,
        source_seal_sha256=SEAL,
        protocol_sha256=digest(protocol),
        model_manifest_sha256=digest(model),
        continuous_recipe_sha256=pin["continuous_recipe_sha256"],
        continuous_input_sha256=pin["continuous_input_sha256"],
        release=plan["engine_release"],
        vllm_version=runtime["vllm_version"],
        ascend_version=runtime["ascend_version"],
        columns=["lane", "start_s", "first_delta_s", "end_s", "output_tokens"],
        phases={},
    )
    telemetry = [json.loads(line) for line in raw("device-samples.jsonl").splitlines()]
    for phase in get("service/continuous")["phases"]:
        name = phase["name"]
        start, end = phase["start"]["monotonic"], phase["end"]["monotonic"]
        assert phase["submission_deadline_monotonic"] == start + phase["seconds"]
        assert phase == get("service/" + name + "-phase") and phase["failed"] == 0
        rows = []
        for path in sorted(index):
            match = re.fullmatch(
                r"service/service-" + name + r"-lane([0-7])-(\d{5})\.json", path
            )
            if not match:
                continue
            row = json.loads(raw(path))
            assert row["phase"] == name and row["success"] and row["http_status"] == 200
            assert (
                row["input_tokens"]
                == inputs[name.split("-")[0]][int(match[1])]["input_tokens"]
            )
            check_stream(raw(path[:-5] + ".sse.jsonl.gz"), row)
            rows.append(
                [
                    int(match[1]),
                    *(
                        row[key]["monotonic"] - start
                        for key in ("start", "first_token", "end")
                    ),
                    row["usage"]["completion_tokens"],
                ]
            )
        assert len(rows) == phase["requests"]
        result["phases"][name] = dict(
            duration_seconds=end - start,
            submission_seconds=phase["seconds"],
            input_tokens_per_request=inputs[name.split("-")[0]][0]["input_tokens"],
            requests=rows,
            ai_core_percent=samples(telemetry, start, end)
            if name.endswith("-formal")
            else [],
        )
    return (json.dumps(result, separators=(",", ":")) + "\n").encode()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        help="Directory with sealed archive, protocol and model manifest",
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    content = redact(args.directory)
    output = HERE / "timings.json"
    if args.write:
        output.write_bytes(content)
    assert output.read_bytes() == content
    print("Verified sealed inputs and redacted timings", digest(content))
