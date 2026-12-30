"""Controlled HTTP timing comparisons for an installed client and its observer."""

import asyncio
import json
import os
from pathlib import Path
import secrets
import sys
import time
from unittest.mock import patch

from bio_embeddings_faults import peer, SOURCE
from bio_embeddings_review import review


def exercise(root):
    from vllm_hust_benchmark.bio_embeddings import cli, collect

    root.mkdir()
    wait = collect.until
    key = secrets.token_hex()
    for scenario in ("normal", "slow", "send", "receive"):
        spec = json.loads(SOURCE.read_bytes())
        spec["limits"].update(
            window_ms=800,
            timeout_ms=650,
            max_lag_ms=100,
            sample_ms=20,
            warmup=1,
            max_attempts=1,
        )
        spec["cases"] = [
            dict(
                input="slow" if scenario == "slow" else "normal",
                arrival_ms=0,
                due_ms=240,
                group=1,
                reference=[1, 0],
            )
        ]
        source = root / (scenario + ".json")
        source.write_bytes(cli.encode(spec))
        pin = cli.digest(cli.encode(cli.freeze(source.read_bytes())[0]))
        for observe in (False, True):
            label = scenario + ("-on" if observe else "-off")
            dest = root / label
            trace = {}
            loop = None

            def pause():
                trace["pause_start"] = time.monotonic_ns()
                time.sleep(0.32)
                trace["pause_end"] = time.monotonic_ns()

            def received():
                if loop is None:  # preflight has a separate clock
                    return
                trace["peer_read"] = time.monotonic_ns()
                if scenario == "receive":
                    loop.call_soon_threadsafe(pause)

            async def dispatch(now, target):
                nonlocal loop
                await wait(now, target)
                if target == 0:
                    loop = asyncio.get_running_loop()
                    trace["origin_estimate"] = time.monotonic_ns() - now()
                    if scenario == "send":
                        pause()

            with (
                peer(key, received) as (url, hits),
                patch.dict(os.environ, {"PROBE_KEY": key}),
                patch.object(collect, "until", dispatch),
            ):
                cli.main(
                    [
                        "run",
                        str(source),
                        "--sha256",
                        pin,
                        "--base-url",
                        url,
                        "--key-env",
                        "PROBE_KEY",
                        "--output",
                        str(dest),
                    ]
                    + (["--observe"] if observe else [])
                )
            origin = trace.pop("origin_estimate")
            (root / (label + "-trace.json")).write_bytes(
                cli.encode({k: t - origin for k, t in trace.items()})
            )
            assert sum(hits.values()) == 2
            cap = json.loads((dest / "capture.json").read_bytes())
            row = cap["cases"][0][0]
            assert row["reason"] == "complete"
            assert (row["sent"] > 100_000_000) == (scenario == "send")
            assert (row["end"] <= 240_000_000) == (scenario == "normal")
            if scenario == "receive":
                assert (
                    row["sent"]
                    < trace["pause_start"] - origin
                    < 240_000_000
                    < trace["pause_end"] - origin
                    <= row["end"]
                )
            audit = review(dest, cli.digest((dest / "seal.json").read_bytes()), source)
            assert not audit["differences"]
            assert audit["counts"]["complete_groups"] == int(scenario == "normal")
            stats = audit["diagnostics"]
            assert stats["monitoring"]["mode"] == ("sampled" if observe else "off")
            assert stats["monitoring"]["attribution"] == "not_established"
            assert stats["distorted"] == (
                scenario == "send" or (scenario == "receive" and observe)
            )
            assert stats["scope"] == (
                "diagnostic_only" if stats["distorted"] else "caller_observation"
            )


if __name__ == "__main__":
    exercise(Path(sys.argv[1]))
