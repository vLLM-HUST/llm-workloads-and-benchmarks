"""Single device lease and independent CPU partitions, with exact deployment checks."""

import os
from pathlib import Path
import time
from ..bio_catalog import fingerprint, digest
from ..bio_service.common import load, save, seal, log, clock
from ..bio_service.transport import host
from ..bio_acquire import require, idle, sample
from ..bio_continuous.plan import mutex
from ..bio_continuous.runner import guard
from ..bio_extension.traffic import fixtures
from .driver import drive, persist, sender
from .plan import freeze
from .sensors import sampling, counters


def execute(root, plan, client, fixture):
    cpus = plan["cpus"]
    server = load(root / "bound.json")
    require(server["cpus"] == cpus["selected"], "Wrong service affinity")
    pids = dict(server=server["pid"], client=os.getpid())
    send = sender(client, fixture)
    for i, spec in enumerate(plan["settings"]["windows"]):
        require(
            client.control(f"/__select?index={i}") == dict(index=i), "Window handshake"
        )
        before = client.drain(reset=True)
        with sampling(root, i, spec, plan):
            start = counters(pids)
            if spec["mode"] == "native":
                window = client.control(f"/__native?index={i}")
                pairs = None
            else:
                window, pairs = drive(send, spec, i, [cpus["client"]])
            stop = counters(pids)
        after = client.drain()
        if pairs is not None:
            persist(root, pairs)
        result = client.control(f"/__flush?index={i}")
        window.update(
            first=start,
            last=stop,
            before=before,
            after=after,
            processed=result["count"],
        )
        log(root / "windows.jsonl", window)
        print(
            plan["route"],
            i,
            spec["mode"],
            spec["kind"],
            spec.get("rate", "closed"),
            result["count"],
            flush=True,
        )


def run(root, plan, pin, operator, reason):
    require(
        operator.strip() and reason.strip() and fingerprint(plan) == pin,
        "Unapproved experiment",
    )
    state = guard(plan)
    paths = (plan["route"], Path(plan["assets"]), Path(plan["model_path"]))
    cpus = plan["cpus"]
    with mutex(state / "lock"):
        require(
            not any((state / f).exists() for f in ["active.json", "pending.json"]),
            "Unresolved device lease",
        )
        require(
            freeze(*paths, cpus, plan["settings"]["profile"]) == plan,
            "Environment changed",
        )
        root.mkdir(parents=True)
        save(root / "plan.json", plan)
        fixture = fixtures(*paths)
        save(root / "oracle.json", fixture)
        save(
            root / "approval.json",
            dict(
                operator=operator,
                reason=reason,
                pin=pin,
                at=clock(),
                wall_ns=time.time_ns(),
            ),
        )
        (root / "responses").mkdir()
        save(root / "before.json", sample())
        mask = os.sched_getaffinity(0)
        try:
            os.sched_setaffinity(0, [cpus["client"]])
            with host(root, plan) as client:
                execute(root, plan, client, fixture)
        except BaseException as exc:
            save(root / "failure.json", dict(error=str(exc), at=clock()))
            raise
        finally:
            os.sched_setaffinity(0, mask)
        save(root / "after.json", idle(plan["device"]))
        require(
            freeze(*paths, cpus, plan["settings"]["profile"]) == plan,
            "Deployment drift",
        )
        save(root / "seal.json", seal(root))
        return dict(route=plan["route"], pin=pin, sha256=digest(root / "seal.json"))
