"""Recompute MMLU-Pro input-count bounds from a pinned index and verify optional token witnesses."""

from functools import lru_cache
import gzip
from hashlib import sha256
from vllm_hust_benchmark.studio_plan import canonical, decode, read, require, LIMIT


@lru_cache(maxsize=1)
def sources(index):
    raw = read(index.absolute(), LIMIT)
    require(
        sha256(raw).hexdigest()
        == "988d2e90c4ae17c625334a4aadcb9774ae521fc3382a549990e36eaee078c537"
    )
    return decode(gzip.decompress(raw))["sources"]


def minimum(target, pool, limit):
    # Prefix costs with an entire previous target row, independent of suite's path selection.
    prev = [0] * (len(pool) + 1)
    infinity = float("inf")
    for n in sorted(target):
        cur = [infinity]
        for i, x in enumerate(pool):
            d = abs(x - n)
            cur.append(
                min(cur[-1], prev[i] + d if limit is None or d <= limit else infinity)
            )
        prev = cur
    return prev[-1]


def verify(index, split, rows, stats, witness):
    require(split in ("test", "validation") and 1 <= len(rows) <= 16)
    source = sources(index)["MMLU_PRO~" + split]
    pool = sorted(x[0] for x in source)
    target = [x["input_tokens"] for x in rows]
    require(minimum(target, pool, None) == stats["unique_error"])
    cost = minimum(target, pool, 24)
    require((cost < float("inf")) == stats["possible24"])
    if cost == float("inf"):
        require(witness is None)
        return None
    require(isinstance(witness, list) and len(witness) == len(rows))
    observed = []
    seen = set()
    for r, event in zip(rows, witness):
        require(
            set(event)
            == {"ordinal", "prompt_token_ids", "arrival_ms", "max_new_tokens"}
        )
        j = event["ordinal"]
        require(type(j) is int and 0 <= j < len(source) and j not in seen)
        seen.add(j)
        ids = event["prompt_token_ids"]
        require(
            len(ids) == source[j][0]
            and sha256(canonical(ids)).hexdigest() == source[j][1]
        )
        require(
            type(event["arrival_ms"]) is int
            and event["arrival_ms"] == r["arrival_ms"] - rows[0]["arrival_ms"]
            and type(event["max_new_tokens"]) is int
            and event["max_new_tokens"] == 256
        )
        observed.append(len(ids))
    errors = [abs(a - b) for a, b in zip(target, observed)]
    require(max(errors) <= 24 and sum(errors) == cost)
    return dict(
        sha256=sha256(canonical(witness)).hexdigest(),
        requests=len(rows),
        total_error=cost,
        max_error=max(errors),
        exact=errors.count(0),
        executed=False,
    )
