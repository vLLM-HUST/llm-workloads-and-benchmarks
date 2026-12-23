"""An approved, finite, loopback-only service experiment using the native routes."""

from pathlib import Path
from threading import Lock
from ..bio_acquire import idle, require, sample
from ..bio_catalog import digest, fingerprint
from ..bio_service.common import load, save, log, seal, sources, clock, inventory
from ..bio_service.load import arrivals, closed
from ..bio_service.transport import host
from ..bio_study import record_device
from ..bio_continuous.plan import mutex
from ..bio_continuous.runner import guard
from ..bio_measure_env import identity
from .reference import binding

PATHS = ("/generate", "/embed")
LEGACY = "1a036ac817e0771467a8a6a01fe96b10adbafe6594bab2c5234c6527552682a3"


def protocol():
    seq = [dict(kind="warmup", lanes=1, calls=4)]
    for i in range(2):
        for rate in range(1, 7) if not i else range(6, 0, -1):
            seq.append(dict(kind="capacity", rate=rate, seconds=12, repeat=i))
    for case in ("short", "long"):
        seq.append(dict(kind="isolated", rate=2, seconds=20, only=case))
    seq.extend(
        [
            dict(kind="mixed", rate=4, seconds=40),
            dict(kind="burst", lanes=20, calls=1),
            dict(kind="recovery", rate=2, seconds=15),
            dict(kind="sustain", rate=4, seconds=300),
        ]
    )
    return dict(
        windows=seq,
        rate_target=4,
        deadline_ms=1500,
        late_ms=50,
        starvation_ms=1500,
        quality_fraction=1,
        tail_min_n=100,
        tail_min_s=30,
        load="balanced alternating short/long; engineering controls, not production traffic",
        quantile="nearest-rank",
        stable_s=60,
        spread=0.25,
        attempts=1,
    )


def fixtures(route, assets, model):
    require(route in PATHS, "Unsupported path")
    if route == "/generate":
        require(digest(assets) == LEGACY, "Unapproved generation reference")
        data = load(assets)
        require(data["assets"] == inventory(model), "Generation asset drift")
        return dict(
            options=data["options"],
            source=LEGACY,
            unit="generated tokens",
            cases={
                k: data["cases"]["progen_greedy_" + k] | dict(route=route)
                for k in ("short", "long")
            },
        )
    require(model == assets / "view", "Wrong text view")
    proof = binding(assets)
    task = load(assets / "task.json")
    oracle = load(assets / "oracle.json")
    return dict(
        options={},
        source=proof,
        protocol=task["protocol"],
        unit="text vectors",
        cases={
            k: dict(
                route=route,
                payload=dict(texts=task["http"][k]),
                reference=oracle["cases"][k],
            )
            for k in ("short", "long")
        },
    )


def freeze(route, assets, model):
    from importlib.metadata import version

    oracle = fixtures(route, assets, model)
    dev = sample()
    require(dev["state"] == "idle", "Busy accelerator")
    return dict(
        schema="bio.routes.v1",
        source=sources(),
        model_path=str(model),
        assets=str(assets),
        route=route,
        limit=8,
        cpus=None,
        device=dev["device"],
        host=identity(),
        oracle=fingerprint(oracle),
        settings=protocol(),
        packages={
            k: version(k)
            for k in (
                "torch",
                "torch-npu",
                "vllm",
                "vllm-ascend",
                "fastapi",
                "uvicorn",
                "transformers",
            )
        },
        completion="nonstreaming HTTP body read",
        unit=oracle["unit"],
    )


class Responses:
    """Retain a complete copy per distinct wire digest, outside the timed request."""

    def __init__(self, client, root):
        self.client, self.root = client, root
        self.mutex = Lock()
        self.pending = {}

    def send(self, *args, **kwargs):
        row = self.client.send(*args, **kwargs)
        if "body" in row:
            key = row["response_sha256"]
            with self.mutex:
                if not (self.root / (key + ".json")).exists():
                    self.pending.setdefault(key, row["body"])
            del row["body"]
        return row

    def flush(self):
        for key, value in self.pending.items():
            save(self.root / (key + ".json"), value)
        self.pending.clear()


def capture(root, plan, pin, operator, reason):
    require(
        operator.strip() and reason.strip() and pin == fingerprint(plan),
        "Review and pin a trusted schedule first",
    )
    state = guard(plan)
    with mutex(state / "lock"):
        require(
            not (state / "pending.json").exists()
            and not (state / "active.json").exists(),
            "Unresolved lease",
        )
        route = plan["route"]
        assets = Path(plan["assets"])
        model = Path(plan["model_path"])
        require(plan == freeze(route, assets, model), "Deployment drift")
        fixture = fixtures(route, assets, model)
        root.mkdir(parents=True)
        save(root / "plan.json", plan)
        save(root / "oracle.json", fixture)
        save(
            root / "approval.json",
            dict(pin=pin, operator=operator, reason=reason, at=clock()),
        )
        save(root / "before.json", sample())
        store = root / "responses"
        store.mkdir()
        with record_device(root), host(root, plan) as client:
            sink = Responses(client, store)
            for i, spec in enumerate(plan["settings"]["windows"]):
                before = client.drain(True)
                cases = fixture["cases"]
                if "only" in spec:
                    key = spec["only"]
                    cases = {key: cases[key]}
                driver = closed if "lanes" in spec else arrivals
                start, end, records = driver(sink, dict(cases=cases), i, spec)
                after = client.drain()
                sink.flush()
                for row in sorted(records, key=lambda r: r["id"]):
                    log(root / "client.jsonl", row)
                log(
                    root / "windows.jsonl",
                    dict(index=i, begin=start, end=end, before=before, after=after),
                )
                print(
                    route,
                    i,
                    spec["kind"],
                    len(records),
                    sum(c.get("status") == 200 for c in records),
                    flush=True,
                )
        save(root / "after.json", idle(plan["device"]))
        require(
            plan == freeze(route, assets, model),
            "Deployment changed during measurement",
        )
        save(root / "seal.json", seal(root))
        return dict(path=route, sha256=digest(root / "seal.json"), pin=pin)
