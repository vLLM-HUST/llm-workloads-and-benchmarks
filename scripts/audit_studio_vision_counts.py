"""Run only SHA-256 pinned VisionArena sampling, stream parsing and aggregation functions offline."""

import argparse
import ast
import asyncio
import codecs
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from subprocess import check_output
import sys
import time
import traceback
from types import SimpleNamespace as NS
import warnings

import numpy as np

VERSIONS = {
    "diagnostic-ceec19abb0": ("ceec19abb0ba590f536d32c8fea6fd569a8ce7ad", "diagnostic"),
    "diagnostic-ec4847981f": ("ec4847981f2d4dda8343b3c4c90eeb173f8f8eb7", "diagnostic"),
    "m1": ("0e84e42c7168fdb2ba340a053d50d07c64832b40", "trend"),
    "m1c": ("0657f3f2a6867c0ad33de6227b137ddc49a0c638", "trend"),
    "m2": ("73187bc8ba89b8f83652cbc24042433fb7032add", "trend"),
    "m3": ("1aa7cd10b7b16e82fdb29fcc47d3a3cd93bd01dc", "trend"),
    "v018": ("bcf2be96120005e9aea171927f85055a6a5c0cf6", "upstream"),
}
PINS = {
    "diagnostic": {
        "vllm/benchmarks/datasets/datasets.py": "a9c015a851db8065a820eee821d94894ba691c4f37d38026bd3615e0b3bb525b",
        "vllm/benchmarks/lib/endpoint_request_func.py": "76e0fc4ac61d9fc8d4d0f22eceea1e3be02e19a5ec851566daf25cfa9978c0f7",
        "vllm/benchmarks/serve.py": "f05479ee80699a3cf5f74add9489f0a7ccd944accbe7dec9a764a768fe98df97",
        "vllm/entrypoints/openai/chat_completion/serving.py": "8df7b6dd64ae86e322152402ae9f2cd8b9b7cdfb55ed85bde723be5ad2d14350",
    },
    "trend": {
        "vllm/benchmarks/datasets/datasets.py": "3b2ca59e8f9ece9b53d418ddf0b29d38f077ee8118559552cfdcf907973ab099",
        "vllm/benchmarks/lib/endpoint_request_func.py": "8e1c3c3716eb7e6ca4a054fefff4ae4eeb6281cc161420e36006a6c177a88bd7",
        "vllm/benchmarks/serve.py": "8938b64b273470a3b3fb3b5d8bbd22e8ab4df7640295f55435ac4384283ec589",
        "vllm/entrypoints/openai/chat_completion/serving.py": "6083723e3509a9a09ed6509151ab2beb3f6cbbe543548de0b26a74f72f15d1f5",
    },
    "upstream": {
        "vllm/benchmarks/datasets.py": "85b4e3b7407ef35ad364ccd454efdcfa9a06759144582d5a3a3761e3f85a41e2",
        "vllm/benchmarks/lib/endpoint_request_func.py": "975466ab46fba8c7a12a9c9bdf80c89df3ec705ef299ee7d22ee6b5749ccc7f5",
        "vllm/benchmarks/serve.py": "1c4fddeef7114371dfded0a1ba8287c2c644f06697cc00b0275a91cc26a024a9",
        "vllm/entrypoints/openai/chat_completion/serving.py": "7c19fe3fc8e6951ebdcaf088695c2351939aea80726630974783ef066c062141",
    },
}


def check(ok):
    if not ok:
        raise ValueError("Unexpected source or counting behavior")


def files_for(root, rev, profile, git):
    files = {}
    for path, pin in PINS[profile].items():
        raw = (
            check_output(
                [
                    "git",
                    "--no-replace-objects",
                    "-C",
                    str(root),
                    "cat-file",
                    "blob",
                    rev + ":" + path,
                ]
            )
            if git
            else (root / rev / path).read_bytes()
        )
        check(sha256(raw).hexdigest() == pin)
        files[path] = raw.decode()
    return files


def functions(files):
    # Only load named definitions from verified bytes. No module initialization or model import.
    target = {
        "VisionArenaDataset",
        "StreamedResponseHandler",
        "async_request_openai_chat_completions",
        "calculate_metrics",
    }

    def noop(*args, **kw):
        return None

    ns = dict(
        json=json,
        codecs=codecs,
        np=np,
        sys=sys,
        traceback=traceback,
        time=time,
        warnings=warnings,
        HuggingFaceDataset=object,
        SampleRequest=NS,
        BenchmarkMetrics=NS,
        RequestFuncOutput=lambda: NS(
            itl=[], input_audio_duration=0, output_tokens=None
        ),
        process_image=lambda x: x,
        _get_chat_content=noop,
        _get_chat_messages=noop,
        _validate_api_url=noop,
        _get_headers=noop,
        _update_headers_common=noop,
        _update_payload_common=noop,
        TERM_PLOTLIB_AVAILABLE=False,
        MILLISECONDS_TO_SECONDS_CONVERSION=1000,
    )
    for path, src in files.items():
        if not path.startswith("vllm/benchmarks/"):
            continue
        for node in ast.parse(src).body:
            if getattr(node, "name", None) in target:
                body = ast.get_source_segment(src, node)
                exec(
                    compile(
                        "from __future__ import annotations\n" + body, path, "exec"
                    ),
                    ns,
                )
                target.remove(node.name)
    check(not target)
    return NS(**ns)


class Response:
    status = 200

    def __init__(self, mode):
        self.content = self
        self.mode = mode

    def post(self, **kwargs):
        check(kwargs["json"]["stream_options"]["include_usage"] is True)
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def iter_any(self):
        usage = dict(completion_tokens=1, prompt_tokens=107)
        choices = dict(choices=[dict(delta=dict(content="ok"))])
        if self.mode == "combined":
            choices["usage"] = usage
        yield b"data: " + json.dumps(choices).encode()
        if self.mode in ("separate", "absent_field", "zero"):
            if self.mode == "absent_field":
                del usage["prompt_tokens"]
            if self.mode == "zero":
                usage["prompt_tokens"] = 0
            yield b"data: " + json.dumps(dict(choices=[], usage=usage)).encode()
        yield b"data: [DONE]"


async def replay(ns):
    dataset = ns.VisionArenaDataset()
    dataset.hf_name = "lmarena-ai/VisionArena-Chat"
    dataset.data = [dict(conversation=[[dict(content="example")]], images=["fixture"])]
    dataset.maybe_oversample_requests = lambda *args: None
    dataset.apply_multimodal_chat_transformation = lambda p, m: [p, m]
    (sample,) = dataset.sample(
        NS(encode=lambda text: list(range(len(text)))), 1, enable_multimodal_chat=True
    )
    check(sample.prompt_len == 7)
    req = NS(
        prompt_len=sample.prompt_len,
        api_url="offline",
        model_name="fixture",
        output_len=1,
        chat_messages=sample.prompt,
    )

    def aggregate(outputs):
        with redirect_stdout(StringIO()):
            metrics, _ = ns.calculate_metrics(
                [sample] * len(outputs), outputs, 1, None, [99], {}
            )
        return metrics.total_input

    result = {}
    for mode in ("separate", "combined", "missing", "absent_field", "zero"):
        output = await ns.async_request_openai_chat_completions(req, Response(mode))
        check(output.success and output.generated_text == "ok")
        result[mode] = dict(
            output_length_field=output.prompt_len, total=aggregate([output])
        )
        if mode == "separate":
            output.prompt_len = 209
            result["forced_output_field"] = aggregate([output])
            output.prompt_len = 107
            result["with_failure"] = aggregate(
                [output, NS(success=False, error="fixture", prompt_len=311)]
            )
    return result


def lines(src, pattern):
    result = [i for i, line in enumerate(src.splitlines(), 1) if pattern in line]
    check(result)
    return result


async def audit(root, git=False):
    records = {}
    for tag, (rev, profile) in VERSIONS.items():
        files = files_for(root, rev, profile, git)
        sample, client, metric, server = files.values()
        outcome = await replay(functions(files))
        upstream = profile == "upstream"
        check(
            outcome["separate"]["total"] == (7 if upstream else 107)
            and outcome["with_failure"] == (7 if upstream else 107)
            and outcome["forced_output_field"] == (7 if upstream else 209)
            and outcome["zero"]["total"] == (7 if upstream else 0)
            and all(
                outcome[k]["total"] == 7
                for k in ("combined", "missing", "absent_field")
            )
        )

        def after(src, start, pattern):
            first = lines(src, start)[0]
            return next(i for i in lines(src, pattern) if i > first)

        refs = dict(
            text=after(
                sample,
                "class VisionArenaDataset",
                "prompt_len = len(tokenizer.encode(prompt))",
            ),
            initial=after(
                client,
                "async def async_request_openai_chat_completions",
                "output.prompt_len = request_func_input.prompt_len",
            ),
            override=None
            if upstream
            else after(
                client,
                "async def async_request_openai_chat_completions",
                "output.prompt_len = pt",
            ),
            sum=after(metric, "def calculate_metrics(", "total_input += "),
            server_ids=lines(server, "num_prompt_tokens = len(res.prompt_token_ids)")[
                0
            ],
            encoder_ids=lines(
                server, "num_prompt_tokens += len(res.encoder_prompt_token_ids)"
            )[0],
            usage=after(server, "if include_usage:", "prompt_tokens=num_prompt_tokens"),
            empty_choices=after(server, "if include_usage:", "choices=[]"),
        )
        records[tag] = dict(
            commit=rev,
            profile=profile,
            lines=refs,
            fixture=outcome,
            counting="sample_text" if upstream else "usage_or_sample_text",
        )
    return dict(
        schema="vision-count-paths/v1",
        pins=PINS,
        groups=records,
        stage="pinned_source_fixture",
        historical_usage_coverage=None,
    )


def attach_history(report, root):
    from vllm_hust_benchmark.studio_vision_history import extract, REV
    from vllm_hust_benchmark.benchmark_metrics import output_rate
    from math import isclose
    from hashlib import sha1

    history = extract(root)
    raw = (
        json.dumps(history, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode()
    report["history_sha256"] = sha256(raw).hexdigest()
    check(
        report["history_sha256"]
        == "510917b5197c788cd521d3acd445a6ea7d35335738dba858b88246c6709c93ac"
    )

    def blob(path):
        data = check_output(
            [
                "git",
                "--no-replace-objects",
                "-C",
                str(root),
                "cat-file",
                "blob",
                REV + ":" + path,
            ]
        )
        pin = sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        return json.loads(data), pin

    for tag, rows in history["groups"].items():
        record = report["groups"][tag]
        profile = record["profile"]
        refs = rows[0]["refs"]
        if profile == "trend":
            path = rows[0]["path"].split("/repeats/")[0] + "/env-manifest.json"
            env, pin = blob(path)
            observed = env["git_info"]["vllm_hust"]
            check(
                observed["observed"]
                == observed["declared"]
                == refs["core_commit"]
                == record["commit"]
            )
            record["observed_env"] = dict(path=path, blob=pin)
        elif profile == "upstream":
            check(refs["engine"]["observed_commit"] == record["commit"])
            check(refs["engine"]["tracked_patch_sha256"] == sha256(b"").hexdigest())
        else:
            check(refs["engine_commit_observed"] == record["commit"])
        record["reported_total_tps"] = {}
        for row in rows:
            path = row["path"]
            original, pin = blob(path)
            check(pin == history["files"][path])
            m = row["metrics"]
            check(output_rate(original) == m["output_throughput"])
            check(
                output_rate(
                    {k: v for k, v in original.items() if k != "output_throughput"}
                )
                is None
            )
            value = original["total_token_throughput"]
            check(
                isclose(
                    value,
                    (m["total_input_tokens"] + m["total_output_tokens"])
                    / m["duration"],
                    rel_tol=1e-12,
                )
            )
            record["reported_total_tps"][pin] = value
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--git", action="store_true", help="Read commits from a local Git object store"
    )
    parser.add_argument("--benchmark", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            attach_history(asyncio.run(audit(args.root, args.git)), args.benchmark),
            sort_keys=True,
            indent=2,
        )
    )
