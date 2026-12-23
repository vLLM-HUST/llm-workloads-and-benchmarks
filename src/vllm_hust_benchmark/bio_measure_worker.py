"""One fresh process for one registered offline measurement arm."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .bio_measure_inputs import ASSETS, UPSTREAM, inputs
from .bio_catalog import fingerprint, digest
from .bio_acquire import require, save
from .bio_registry import read_document as read

clock = time.perf_counter_ns


def observe(rt, record):
    rpc = rt.engine.collective_rpc
    lock = rt.lock

    class TimedLock:
        def __enter__(self):
            record["wait_start"] = clock()
            lock.acquire()
            record["acquired"] = clock()

        def __exit__(self, *_):
            lock.release()

    def wrapper(method, *args, **kwargs):
        if method != "bio_scgpt":
            return rpc(method, *args, **kwargs)
        record["sent"] = clock()
        result = rpc(method, *args, **kwargs)
        record["received"] = clock()
        record["worker_start"], record["worker_end"] = result[0].pop(
            "_measure_clock_ns"
        )
        record["packed"] = "_tokens_fp32" in result[0]
        return result

    rt.engine.collective_rpc = wrapper
    rt.lock = TimedLock()


def masks(pid):
    from collections import Counter

    dist = Counter()
    last = Counter()
    gone = 0
    for p in (Path("/proc") / str(pid) / "task").iterdir():
        try:
            line = next(
                x
                for x in (p / "status").read_text().splitlines()
                if x.startswith("Cpus_allowed_list:")
            )
            cpu = (p / "stat").read_text().rsplit(")", 1)[1].split()[36]
        except (ProcessLookupError, FileNotFoundError):
            gone += 1
            continue
        dist[line.split()[-1]] += 1
        last[cpu] += 1
    require(dist, "No worker threads")
    return dict(
        clock=clock(), pid=pid, allowed=dict(dist), last_cpu=dict(last), exited=gone
    )


def reference(root, group, key, c, pre, suite):
    from safetensors.torch import load_file

    if group == "cell":
        item = read(root / "reference.json")["scgpt_tasks/" + key]
        require(fingerprint(pre) == item["input"], "Cell input drift")
        return item["meta"] | {
            name.split(".", 1)[1]: v
            for name, v in load_file(root / "reference.safetensors").items()
            if name.split(".", 1)[0] == key
        }
    index = read(root / "esm.json")
    require(
        digest(root / "esm.safetensors") == index["sha256"],
        "Changed numerical reference",
    )
    item = index["items"][key]
    require(
        item["case"] == fingerprint(c)
        and item["prepared"] == fingerprint(pre)
        and item["gates"] == fingerprint(suite["gates"]),
        "ESM input drift",
    )
    data = load_file(root / "esm.safetensors")
    return [
        {
            k: data[f"{key}.{i}.{k}"].numpy()
            for k in ("token_embeddings", "mean_embedding")
        }
        for i in range(item["count"])
    ]


def arrays(y):
    if isinstance(y, list):
        return [arrays(v) for v in y]
    return {k: v.detach().cpu().numpy() for k, v in y.items()}


def output_id(y):
    h = hashlib.sha256()
    for row in y if isinstance(y, list) else [y]:
        for k, v in sorted(row.items()):
            h.update(json.dumps([k, str(v.dtype), v.shape]).encode())
            h.update(v.tobytes())
    return h.hexdigest()


def measure(rt, suite, reg, job, args, record, dst):
    from experiments.benchmark.representative.suite import prepare
    from .bio_trial_worker import trace

    c, b, pre = job
    key = c["id"]
    cell = args["group"] == "cell"
    ref = reference(Path(args["reference"]), args["group"], key, c, pre, suite)
    driver = b.component("driver")
    collect = b.component("collector")
    before = collect.snapshot(rt, b.profile, reset=True)
    save(dst / "pid.json", dict(pid=before["pid"], ticks=before["pid_start_ticks"]))
    threads = [masks(before["pid"])]
    output = []
    events = []
    full = args["window"] == "full"
    for phase in ["first", "warmup", "warmup"] + ["steady"] * args["steady"]:
        record.clear()
        begin = clock()
        prepared = prepare(c, ASSETS, UPSTREAM, reg) if full else pre
        ready = clock()
        y = driver.execute(rt, b, c, prepared)
        done = clock()
        value = arrays(y) if full else None
        end = clock()
        output.append(y)
        events.append(
            dict(
                phase=phase,
                index=len(events),
                begin=begin,
                ready=ready,
                done=done,
                end=end,
                trace=record.copy(),
            )
        )
        if full:
            require(value is not None and prepared == pre, "End-to-end input drift")
    after = collect.snapshot(rt, b.profile)
    require(
        before["pid"] == after["pid"]
        and before["pid_start_ticks"] == after["pid_start_ticks"],
        "Worker changed",
    )
    threads.append(masks(after["pid"]))
    probe = trace(rt, driver, b, c, pre, args["revision_label"]) if cell else None
    diag = driver.diagnostics(rt, b, c, pre, output[0]) if cell else None
    work = driver.work(b, c, pre, output[0])
    checks = {}
    for event, y in zip(events, output, strict=True):
        actual = arrays(y)
        token = event["output"] = output_id(actual)
        if token not in checks:
            metrics = b.component("evaluator").compare(
                b, c, pre, actual, ref, diag, suite["gates"]
            )
            require(
                metrics and all(r["passed"] for r in metrics),
                f"Numerical gate failed: {key}",
            )
            checks[token] = metrics
    return dict(
        key=key,
        work=work,
        prepared=fingerprint(pre),
        case=fingerprint(c),
        gates=fingerprint(suite["gates"]),
        memory=[before, after],
        threads=threads,
        checks=checks,
        probe=probe,
        events=events,
    )


def boundary(rt, pre):
    prompt = pre["token_ids"][0]
    require(len(prompt) == rt.limit, "Missing maximum context")
    over = [prompt + [prompt[-1]]]
    t = clock()
    try:
        rt.encode(over)
    except ValueError as exc:
        require("context limit" in str(exc), "Unrelated failure")
        return dict(
            status="rejected",
            input_tokens=len(over[0]),
            maximum=rt.limit,
            reason=str(exc),
            elapsed_ns=clock() - t,
            stage="client_validation",
        )
    raise ValueError("Oversized input accepted")


def run(dst):
    launch = clock()
    args = read(dst / "request.json")
    import torch
    import vllm
    import vllm_ascend
    import runtime.scgpt_client as client

    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    require(rev == args["revision"], "Wrong revision")
    roots = {}
    for name, lib in (("core", vllm), ("plugin", vllm_ascend), ("scientist", client)):
        origin = Path(lib.__file__).resolve()
        require(
            origin.is_relative_to(Path(os.environ["ARM"]) / name), "Wrong module origin"
        )
        roots[name] = str(origin)
    group = args["group"]
    suite, reg, jobs = inputs(group)
    if args.get("reverse"):
        jobs.reverse()
    profile = deepcopy(jobs[0][1].profile)
    if args["trace"]:
        require(
            group == "cell" and args["window"] == "full",
            "Tracing only for full cell jobs",
        )
        profile["collector"]["config"]["worker_extension"] = (
            "vllm_hust_benchmark.bio_measure_trace.TimedCellWorker"
        )
    opened = clock()
    rt = jobs[0][1].component("driver").open(profile, ASSETS, suite["engine_options"])
    ready = clock()
    result = dict(
        schema="bio.measure.start.v1",
        id=args["id"],
        request=fingerprint(args),
        revision=rev,
        origins=roots,
        launch=launch,
        opened=opened,
        ready=ready,
        driver_pid=os.getpid(),
        torch=torch.__version__,
        driver_affinity=sorted(os.sched_getaffinity(0)),
        items=[],
    )
    record = {}
    try:
        if args["trace"]:
            observe(rt, record)
        for job in jobs:
            row = measure(rt, suite, reg, job, args, record, dst)
            result["items"].append(row)
            save(dst / "partial.json", result)
            print(row["key"], "passed", flush=True)
        if group == "scale":
            result["boundary"] = boundary(
                rt, next(pre for case, _, pre in jobs if case["id"] == "esm_n1022")
            )
    finally:
        rt.close()
    result.update(end=clock(), status="passed", video_loaded="cv2" in sys.modules)
    save(dst / "start.json", result)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
