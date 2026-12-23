"""Run website-prepared requests on loopback. No Studio, Git or pip on the execution host."""

import asyncio
import http.client
import os
import signal
import sys
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from . import studio_experiment as experiment
from . import studio_managed, studio_receipt, studio_transport
from .studio_plan import canonical, decode, require
from .studio_results import digest


def local_models(port):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
    try:
        connection.request("GET", "/v1/models")
        response = connection.getresponse()
        require(response.status == 200)
        data = decode(response.read(1048577))
        return data["data"]
    finally:
        connection.close()


def preflight(job, models):
    header = job["header"]
    contract = job["contract"]
    budget = studio_transport.Budget(**job["budget"])
    plan = header["workload"]["plan"]
    budget.validate(plan)
    require(0 < len(plan) == len(job["requests"]) <= 5000)
    require(header["budget"] == dict(vars(budget), model=digest(budget.model)))
    require(header["workload"]["plan_sha256"] == digest(plan))
    require(contract["model_sha256"] == header["budget"]["model"])
    require(
        job["arm"] in ("on", "off")
        and (job["arm"] == "off" or contract["mod"] != "baseline")
    )
    require(job["goal"] == studio_receipt.validate_goal(job["goal"]))
    require(studio_receipt.validate_tag(job["study"]))
    requests = []
    for i, (meta, row) in enumerate(zip(plan, job["requests"], strict=True)):
        body, ids = row
        raw = canonical(body)
        require(
            body["model"] == budget.model and body["max_tokens"] == meta["max_tokens"]
        )
        require(
            len(ids) == meta["input_tokens"]
            and digest(ids) == header["prompt_sha256"][i]
        )
        require(sha256(raw).hexdigest() == header["wire_sha256"][i])
        requests.append(
            (meta, raw, ids, header["wire_sha256"][i], meta["payload_sha256"])
        )
    if models is None:
        return budget, requests
    available = [x for x in models if x.get("id") == budget.model]
    if len(available) != 1:
        raise ValueError("服务没有网页中选定的模型，请核对本机端口和模型别名。")
    limit = available[0].get("max_model_len")
    if limit is not None:
        require(type(limit) is int)
        if any(x["input_tokens"] + x["max_tokens"] > limit for x in plan):
            raise ValueError("服务上下文不足，整组未发送。")
    return budget, requests


def run(doc, root, encoded=None):
    require(doc["schema"] == "studio-web-run/1" and 1 <= len(doc["jobs"]) <= 4)
    config = studio_managed.settings(encoded, doc["jobs"])
    checked = []
    # Check every service and condition before sending even the first baseline.
    for job in doc["jobs"]:
        budget = studio_transport.Budget(**job["budget"])
        budget.validate(job["header"]["workload"]["plan"])
        checked.append(preflight(job, None if config else local_models(budget.port)))
        if config:
            job["contract"]["runtime_sha256"] = config["identity"]
    completed = []
    for i, (job, (budget, requests)) in enumerate(
        zip(doc["jobs"], checked, strict=True), 1
    ):
        header, contract = job["header"], job["contract"]
        output = root / f"{i}-{job['arm']}"
        print(
            f"{i}/{len(checked)} · {budget.model} · {budget.port} · {contract['mod']} {job['arm']} · {len(requests)} 条",
            flush=True,
        )
        session = (
            studio_managed.service(config, job, budget, root / f"{i}-server.log")
            if config
            else nullcontext()
        )
        with session:
            if config:
                preflight(job, local_models(budget.port))
            result = asyncio.run(
                studio_transport._run(
                    header, requests, budget, output, digest(header), None
                )
            )
        experiment.summarize(
            output,
            header,
            result,
            contract,
            job["arm"],
            None,
            None,
            job["study"],
            job["goal"],
        )
        data = studio_receipt.save(output, job["study"])
        print(
            f"有效 {data['success']}/{data['planned']}，首字 P50 {data['ttft_ms']} ms。报告目录 {output}",
            flush=True,
        )
        if (
            data["submitted"] != data["planned"]
            or data["finished"] != data["planned"]
            or not data["elapsed_ns"]
        ):
            print("未完整执行，保留已生成的本地报告，停止后续组。", file=sys.stderr)
            break
        completed.append(data)
    if completed and sys.stdin.isatty():
        try:
            if (
                input(
                    f"将 {len(completed)} 份实验摘要交给研报站确认？不包含请求原文和回答。[y/N] "
                )
                .strip()
                .lower()
                == "y"
            ):
                for item in completed:
                    if not studio_receipt.hand_off(item):
                        print(
                            "回传未确认。请检查站内记录，勿重复执行。", file=sys.stderr
                        )
                        break
        except (EOFError, OSError, ValueError, http.client.HTTPException):
            print("回传中断。报告保留在本机，请检查记录。", file=sys.stderr)
    return len(completed) == len(checked)


def _stop(signum, frame):
    raise KeyboardInterrupt


def main():
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGHUP, _stop)
    os.umask(0o077)
    root = Path(sys.argv[0]).resolve().parent
    gate = root / "started"
    with gate.open("x") as f:
        f.write("Check journals before any retry.\n")
    print("运行目录", root, flush=True)
    try:
        with ZipFile(sys.argv[0]) as z:
            data = z.read("plan.json")
        if not run(decode(data), root, sys.argv[1] if len(sys.argv) == 2 else None):
            raise SystemExit(2)
    except KeyboardInterrupt:
        raise SystemExit("运行已中断，请核对本地日志。") from None
    except Exception as exc:
        print(
            "停止运行。核对服务、模型、上下文及本地日志，已发送的请求不要重试。",
            file=sys.stderr,
        )
        if isinstance(exc, ValueError) and str(exc).startswith("服务"):
            print(str(exc), file=sys.stderr)
        raise SystemExit(1) from None
