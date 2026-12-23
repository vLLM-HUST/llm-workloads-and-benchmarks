"""Run one trusted local vLLM installation at a time. No remote shell inputs."""

import base64
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from .studio_plan import require
from .studio_results import digest


def settings(encoded, jobs):
    if not encoded:
        if any(job["contract"].get("managed") for job in jobs):
            raise ValueError("服务启动参数缺失，请重新复制完整命令。")
        return None
    require(len(encoded) <= 8192)
    value = json.loads(base64.b64decode(encoded, validate=True))
    require(set(value) == {"path", "devices", "tp", "timeout", "ids"})
    model = Path(value["path"])
    if not model.is_absolute() or not (model / "config.json").is_file():
        raise ValueError("服务启动需要本机模型目录和 config.json。")
    tok = model / "tokenizer.json"
    if not tok.is_file() or tok.stat().st_size > 128 * 1024 * 1024:
        raise ValueError("服务启动需要模型目录下的 tokenizer.json。")
    token = sha256(tok.read_bytes()).hexdigest()
    tp = value["tp"]
    require(
        type(tp) is int
        and 1 <= tp <= 64
        and type(value["timeout"]) is int
        and 1 <= value["timeout"] <= 3600
    )
    device = value["devices"]
    require(device in ("inherit", "cuda", "ascend"))
    ids = value["ids"]
    if ids:
        require(
            device != "inherit"
            and re.fullmatch(r"(?:0|[1-9][0-9]*)(?:,(?:0|[1-9][0-9]*))*", ids)
        )
        require(len(set(ids.split(","))) == len(ids.split(",")) == tp)
        var = (
            "CUDA_VISIBLE_DEVICES" if device == "cuda" else "ASCEND_RT_VISIBLE_DEVICES"
        )
        if os.environ.get(var) and os.environ[var] != ids:
            raise ValueError("服务设备与已分配的可见设备不一致，请使用继承环境。")
    binary = shutil.which("vllm")
    if not binary or not Path("/proc/net/tcp").is_file():
        raise ValueError("服务启动需要 Linux 和当前环境中已安装的 vLLM。")
    # The local machine, never the website, defines switches for additional installed MODs.
    switches = json.loads(os.environ.get("STUDIO_MOD_SWITCHES", "{}"))
    require(isinstance(switches, dict))
    used = {}
    for job in jobs:
        contract = job["contract"]
        require(contract.get("managed") is True)
        if token != contract["tokenizer_sha256"]:
            raise ValueError("服务分词器与负载不一致，未启动模型。")
        mod = contract["mod"]
        if mod == "baseline":
            continue
        key = switches.get(mod)
        if mod == "pyramidkv-ascend-migration":
            key = "VLLM_ASCEND_PYRAMIDKV_ENABLED"
            config = os.getenv("VLLM_ASCEND_PYRAMIDKV_CONFIG", "")
            if device == "cuda" or not Path(config).is_file():
                raise ValueError(
                    "服务启动前须安装 Ascend PyramidKV 并设置 VLLM_ASCEND_PYRAMIDKV_CONFIG。"
                )
        if (
            not isinstance(key, str)
            or not re.fullmatch(r"[A-Z][A-Z0-9_]{1,96}_ENABLED", key)
            or key in ("PYTHON_ENABLED", "LD_ENABLED")
        ):
            raise ValueError(
                f"服务缺少 {mod} 的本地 0/1 开关映射。请配置 STUDIO_MOD_SWITCHES 或选择已有服务。"
            )
        used[mod] = key
    require(len(set(used.values())) == len(used))
    identity = digest(
        [
            str(model.resolve()),
            sha256((model / "config.json").read_bytes()).hexdigest(),
            tp,
            device,
            ids,
            used,
        ]
    )
    return dict(
        binary=binary,
        model=str(model),
        tp=tp,
        timeout=value["timeout"],
        device=device,
        ids=ids,
        switches=used,
        identity=identity,
    )


def owns_listener(pid, port):
    # Do not send any request to an unrelated process that won the bind race.
    addr = f"0100007F:{port:04X}"
    sockets = {
        r[9]
        for r in (
            line.split() for line in Path("/proc/net/tcp").read_text().splitlines()[1:]
        )
        if r[1] == addr and r[3] == "0A"
    }
    if not sockets:
        return False
    for fd in Path(f"/proc/{pid}/fd").iterdir():
        try:
            if os.readlink(fd) in {f"socket:[{i}]" for i in sockets}:
                return True
        except FileNotFoundError:
            continue
    return False


def stop(proc):
    for sig, limit in [(signal.SIGTERM, 25), (signal.SIGKILL, 5)]:
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            proc.poll()
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.2)
    proc.wait(timeout=5)
    try:
        os.killpg(proc.pid, 0)
    except ProcessLookupError:
        return
    raise ValueError("服务进程未完全退出，停止后续实验。")


@contextmanager
def service(config, job, budget, log):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", budget.port))
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
    )
    env.pop("STUDIO_MOD_SWITCHES", None)
    if config["ids"]:
        env[
            "CUDA_VISIBLE_DEVICES"
            if config["device"] == "cuda"
            else "ASCEND_RT_VISIBLE_DEVICES"
        ] = config["ids"]
    for mod, key in config["switches"].items():
        env[key] = "1" if job["arm"] == "on" and job["contract"]["mod"] == mod else "0"
    args = [
        config["binary"],
        "serve",
        config["model"],
        "--host",
        "127.0.0.1",
        "--port",
        str(budget.port),
        "--served-model-name",
        budget.model,
        "--tensor-parallel-size",
        str(config["tp"]),
        "--max-model-len",
        str(job["contract"]["context"]),
    ]
    print(
        f"服务启动中，日志 {log.name}。开关按本机配置设置，实际触发需核对引擎计数。",
        file=sys.stderr,
    )
    with log.open("xb") as stream:
        proc = subprocess.Popen(
            args,
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + config["timeout"]
            while proc.poll() is None and time.monotonic() < deadline:
                if owns_listener(proc.pid, budget.port):
                    yield proc
                    return
                time.sleep(0.25)
            raise ValueError(f"服务启动失败或超时，查看 {log.name}。")
        finally:
            stop(proc)
