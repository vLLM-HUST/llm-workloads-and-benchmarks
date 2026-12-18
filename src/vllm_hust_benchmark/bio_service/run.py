"""Freeze, measure, drain, stop, audit, then seal one owned HTTP service."""

import importlib.metadata as md
import platform
import time
from ..bio_acquire import require, sample, idle
from ..bio_affinity import policy
from ..bio_study import record_device
from ..bio_catalog import digest
from .common import clock, save, log, seal, sources, identity, inventory
from .transport import host


def probe_schedule(oracle):
    keys = sorted(oracle["cases"])
    scenarios = [(k, "call") for k in keys] + [
        (keys[0], v) for v in ("invalid", "call", "timeout", "cancel", "call")
    ]
    return [[f"probe-{i}", k, a] for i, (k, a) in enumerate(scenarios)]


def probe(root, client, fixture, plan):
    before = client.drain(True)
    begin = clock()
    for uid, k, a in plan["schedule"]:
        log(root / "client.jsonl", client.send(uid, k, fixture["cases"][k], a))
        client.drain()
    end = clock()
    log(
        root / "windows.jsonl",
        dict(before=before, after=client.drain(), begin=begin, end=end),
    )


def execute(root, mode, model, fixture, cpus, limit, settings=None):
    from .audit import rebuild, verify

    model = model.resolve()
    require(inventory(model) == fixture["assets"], "Model fingerprint differs")
    require(1 <= limit <= 128, "Invalid HTTP concurrency limit")
    require(
        fixture["options"]["worker_extension_cls"]
        == "experiments.benchmark.representative.worker.BenchmarkWorkerExtension",
        "Unexpected worker",
    )
    require(
        set(fixture["options"])
        <= {
            "worker_extension_cls",
            "dtype",
            "enforce_eager",
            "max_num_seqs",
            "gpu_memory_utilization",
            "max_model_len",
        },
        "Unexpected engine option",
    )
    obs = sample()
    require(obs["state"] == "idle", "Device is not idle")
    schedule = probe_schedule(fixture) if mode == "probe" else settings
    plan = dict(
        schema="bio.http.v1",
        mode=mode,
        limit=limit,
        model_path=str(model),
        oracle=identity(fixture),
        device=obs["device"],
        cpus=policy(cpus, obs["device"]) if cpus else None,
        schedule=schedule,
        source=sources(),
        packages={
            k: md.version(k)
            for k in ("vllm", "vllm-ascend", "torch", "torch-npu", "fastapi", "uvicorn")
        },
        python=platform.python_version(),
        wall_ns=time.time_ns(),
        frozen=clock(),
    )
    root.mkdir(parents=True)
    save(root / "before.json", obs)
    save(root / "oracle.json", fixture)
    save(root / "plan.json", plan)
    save(
        root / "freeze.json",
        dict(plan=digest(root / "plan.json"), oracle=digest(root / "oracle.json")),
    )
    with record_device(root), host(root, plan) as client:
        if mode == "probe":
            probe(root, client, fixture, plan)
        elif mode == "capacity":
            from .load import run_capacity

            run_capacity(root, client, fixture, plan)
        elif mode == "stress":
            from .stability import measure

            measure(root, client, fixture, plan)
        else:
            raise ValueError("Unknown measurement")
    save(root / "after.json", idle(plan["device"]))
    require(plan["source"] == sources(), "Measurement source changed")
    report = rebuild(root)
    save(root / "report.json", report)
    save(root / "seal.json", seal(root))
    return verify(root)
