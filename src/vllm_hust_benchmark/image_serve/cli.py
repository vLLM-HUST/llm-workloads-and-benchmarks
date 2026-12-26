"""Measure prompt JSONL against an image generation or task HTTP endpoint."""

import argparse
import asyncio
import json
import math
from pathlib import Path
from urllib.parse import urlsplit

from .runner import benchmark


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--backend", choices=["images", "tasks"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--num-warmups", type=int, default=2)
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--request-rate", type=float, default=math.inf)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--extra-body", type=json.loads, default={})
    parser.add_argument("--burst-size", type=int, default=1)
    parser.add_argument("--burst-interval", type=float, default=0)
    parser.add_argument("--dispatch-window", type=int, default=8)
    parser.add_argument("--fifo-after", type=float, default=9)
    parser.add_argument("--group-by-length", action="store_true")
    args = parser.parse_args(argv)
    if not (
        args.burst_size >= 1
        and 0 <= args.burst_interval < math.inf
        and args.dispatch_window >= 1
        and 0 < args.fifo_after < math.inf
    ):
        parser.error("invalid burst or scheduling parameters")
    if args.burst_interval:
        if math.isfinite(args.request_rate):
            parser.error("burst arrivals and request-rate are mutually exclusive")
    elif args.burst_size != 1 or args.group_by_length:
        parser.error("burst replay requires a positive burst-interval")
    url = urlsplit(args.endpoint)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
    ):
        parser.error("use an HTTP endpoint without credentials or query parameters")
    if (
        not isinstance(args.extra_body, dict)
        or args.num_warmups < 0
        or min(args.size, args.max_concurrency) < 1
    ):
        parser.error("invalid body, warmup count, size or concurrency")
    if not (args.request_rate > 0 and 0 < args.timeout < math.inf):
        parser.error("invalid rate or timeout")
    if asyncio.run(benchmark(args))["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
