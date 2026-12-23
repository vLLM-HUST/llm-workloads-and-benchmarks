"""Offline microbenchmark of output handling on previously verified wire responses."""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path
from statistics import geometric_mean, median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from vllm_hust_benchmark.bio_acquire import require
from vllm_hust_benchmark.bio_service.common import (
    identity,
    load,
    log,
    rows,
    verify_seal,
)
from vllm_hust_benchmark.bio_diagnose.plan import ORDERS


def sample(path, cell, raw, record, reference):
    begin = perf_counter_ns()
    fp = hashlib.sha256(raw).hexdigest()
    extra = identity(json.loads(raw)) if cell in "CD" else None
    if cell in "BD":
        log(path, record | dict(body_sha256=extra))
    elapsed = perf_counter_ns() - begin
    require(
        fp == record["response_sha256"] and (extra is None or extra == reference),
        "wrong response",
    )
    return elapsed


def replay(root, seal, path):
    require(len(seal) == 64, "Require external checksum")
    verify_seal(root, seal)
    plan = load(root / "plan.json")
    require(
        os.sched_getaffinity(0) == {plan["cpus"]["client"]},
        "Run on the client core after the device run",
    )
    peer = {v["id"]: v for v in rows(root / "server.jsonl")}
    source = {}
    for record in rows(root / "client.jsonl"):
        if record["id"].startswith("w051-") and record["state"] == "ok":
            source.setdefault(record["case"], peer[record["id"]])
    require(
        set(source) == {"short", "long"}, "Need both pre-existing service responses"
    )
    data = {}
    for case, rec in sorted(source.items()):
        raw = (root / "responses" / rec["response_sha256"]).read_bytes()
        ref = identity(json.loads(raw))
        for cell in "ABCD":
            sample(path, cell, raw, rec, ref)
        blocks = []
        for order in ORDERS:
            times = {}
            for k in order:
                times[k] = [sample(path, k, raw, rec, ref) for _ in range(16)]
            blocks.append(dict(order=order, ns=times))
        summaries = {
            k: median(t for b in blocks for t in b["ns"][k]) / 1e6 for k in "ABCD"
        }
        combined = geometric_mean(
            median(v["ns"]["D"]) / median(v["ns"]["A"]) for v in blocks
        )
        data[case] = dict(
            id=rec["id"],
            bytes=len(raw),
            blocks=blocks,
            median_ms=summaries,
            combined_ratio=combined,
        )
    return dict(
        offline=True,
        release_evidence=False,
        route=plan["route"],
        seal=seal,
        scope="one warm wire response per size; buffered append without fsync",
        samples=data,
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        print(
            json.dumps(
                replay(args.root, args.sha256, Path(tmp) / "test.jsonl"), indent=2
            )
        )
