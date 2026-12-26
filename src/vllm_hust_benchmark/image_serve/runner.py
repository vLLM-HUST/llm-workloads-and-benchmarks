"""Seeded arrivals and bounded concurrency with separate untimed warmups."""

import asyncio
import hashlib
import json
import math
import random
import time

import aiohttp
from PIL import Image

from .adapters import payload, validate
from .dispatch import Dispatch
from .metrics import arrival_summary, summary


async def benchmark(args):
    data = args.dataset_path.read_bytes()
    prompts = [json.loads(line)["prompt"] for line in data.splitlines()]
    if not prompts or not all(isinstance(p, str) and p.strip() for p in prompts):
        raise ValueError("invalid prompt dataset")
    payload(args, prompts[0])
    interval = getattr(args, "burst_interval", 0)
    if interval:
        keys = None
        if args.group_by_length:
            keys = [json.loads(line).get("prefix_length") for line in data.splitlines()]
            if not all(type(k) is int and k > 0 for k in keys):
                raise ValueError("expected a positive prefix_length per prompt")
        dispatch = Dispatch(keys, args.dispatch_window, args.fifo_after)
    root = args.output
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    config = dict(
        vars(args),
        planned=len(prompts),
        aiohttp_version=aiohttp.__version__,
        dataset_sha256=hashlib.sha256(data).hexdigest(),
        started_epoch=time.time(),
    )
    config["request_rate"] = str(args.request_rate)
    (root / "config.json").write_text(json.dumps(config, default=str, indent=2))
    slots = asyncio.Semaphore(args.max_concurrency)
    clock = time.perf_counter
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with aiohttp.ClientSession(
        timeout=timeout, connector=aiohttp.TCPConnector(limit=args.max_concurrency)
    ) as session:

        async def one(i, phase):
            queued = clock()
            async with slots:
                skips = 0
                if interval and phase == "sample":
                    i, queued, skips = dispatch.take(clock())
                prompt = prompts[i % len(prompts)]
                name = f"{phase}-{i:05d}"
                row = {
                    "index": i,
                    "phase": phase,
                    "ok": False,
                    "queued": queued,
                    "overtaken": skips,
                }
                row["start"] = clock()
                try:
                    async with session.post(
                        args.endpoint, json=payload(args, prompt), allow_redirects=False
                    ) as response:
                        body = await response.read()
                        row["end"] = clock()
                        row["status"] = response.status
                        if response.status != 200:
                            raise ValueError("unexpected HTTP status")
                except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
                    row.setdefault("end", clock())
                    row["error"] = type(exc).__name__
            if "error" not in row:
                try:
                    row["rgb_sha256"] = await asyncio.to_thread(
                        validate, body, args, root / (name + ".png")
                    )
                    row["ok"] = True
                except (
                    OSError,
                    ValueError,
                    TypeError,
                    KeyError,
                    Image.DecompressionBombError,
                ) as exc:
                    row["error"] = type(exc).__name__
            with (root / "requests.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            return row

        for i in range(args.num_warmups):
            if not (await one(i, "warmup"))["ok"]:
                raise RuntimeError("warmup failed, inspect requests.jsonl")
        rng = random.Random(args.seed)
        jobs = []
        deadline = clock()
        for i in range(len(prompts)):
            if interval:
                if i and i % args.burst_size == 0:
                    deadline += interval
                    await asyncio.sleep(max(0, deadline - clock()))
                dispatch.add(i, deadline)
            elif i and math.isfinite(args.request_rate):
                deadline += rng.expovariate(args.request_rate)
                await asyncio.sleep(max(0, deadline - clock()))
            jobs.append(asyncio.create_task(one(i, "sample")))
        rows = await asyncio.gather(*jobs)
        result = summary(rows)
        if interval:
            result["arrival"] = arrival_summary(rows)
        if result["comparable"] and len(set(prompts)) == len(prompts):
            paths = {prompt: f"sample-{i:05d}.png" for i, prompt in enumerate(prompts)}
            (root / "image_paths.json").write_text(json.dumps(paths, indent=2))
    (root / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result
