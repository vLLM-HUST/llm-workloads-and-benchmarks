"""Check closed journals, actual wire identities and shared limits for one FLORES trial set."""

from hashlib import sha256
from pathlib import Path

from .studio_plan import LIMIT, REQUESTS, decode, read, require
from .studio_release import ARMS, digest, verify_set
from .studio_run_status import inspect_run
from .studio_transport import Budget, prepare


def bind(root, runs, alias):
    require(set(runs) == set(ARMS))
    controls = verify_set(root)
    sources, common, seen = {}, None, set()
    for arm, proof in zip(ARMS, controls["arms"], strict=True):
        run = runs[arm]
        require(set(run) == {"directory", "result_sha256"})
        folder = Path(run["directory"])
        status = inspect_run(folder)
        require(
            status["state"] == "recorded"
            and not status["unresolved"]
            and not status["torn"]
            and status["sha256"] == run["result_sha256"]
        )
        raw = read(folder / "result.json", LIMIT)
        require(sha256(raw).hexdigest() == status["sha256"])
        doc = decode(raw)
        header = doc["header"]
        require(doc["run_id"] not in seen)
        seen.add(doc["run_id"])
        budget = Budget(**dict(header["budget"], model=alias))
        receipt = decode(read(root / (arm + ".receipt.json"), 65536))
        require(receipt["config_id"] == proof["config_id"])
        rebuilt, _ = prepare(
            root / arm,
            receipt,
            budget,
            event_times=header["schema"] == "studio-transport/v4",
            journal_batch=header.get("journal_batch"),
            cache_usage=header.get(
                "cache_usage", header["schema"] == "studio-transport/v2"
            ),
        )
        require(digest(rebuilt) == digest(header) == doc["approval"])
        contract = digest(
            {
                k: v
                for k, v in header.items()
                if k not in ("workload", "wire_sha256", "prompt_sha256")
            }
        )
        if common is None:
            common = contract
        require(common == contract)
        data = read(root / arm / REQUESTS, LIMIT)
        meta = read(root / arm / "manifest.json", 131072)
        require(
            sha256(data).hexdigest() == header["workload"]["group_sha256"]
            and sha256(meta).hexdigest() == proof["manifest_sha256"]
        )
        sources[arm] = dict(doc=doc, receipt=receipt, manifest=meta, payload=data)
    return sources
