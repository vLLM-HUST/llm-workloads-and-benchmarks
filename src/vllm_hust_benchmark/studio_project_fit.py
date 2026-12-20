"""Independently verify relative times, exact selected token arrays and constrained optimality."""

import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys

from .studio_offer_roster import scheduled
from .studio_plan import canonical, decode, read, require
from .studio_project_defaults import registry


def optimum(target, pool, cap, preserve_step=None):
    order = sorted(range(len(target)), key=target.__getitem__)
    winner = None
    for subset in combinations(range(len(pool)), len(order)):
        if preserve_step is not None and any(
            (target[i] <= preserve_step) != (pool[j] <= preserve_step)
            for i, j in zip(order, subset)
        ):
            continue
        errors = [abs(target[i] - pool[j]) for i, j in zip(order, subset)]
        if cap is not None and max(errors) > cap:
            continue
        score = sum(errors), subset
        if winner is None or score < winner:
            winner = score
    require(winner is not None)
    return winner[0], dict(zip(order, winner[1]))


def full_optimum(target, entries, cap, preserve_step=None):
    # Solve from the last target backwards. On a tie prefer taking the current
    # candidate, giving the lexicographically first sorted index sequence.
    order = sorted(range(len(target)), key=target.__getitem__)
    positions = sorted(range(len(entries)), key=lambda i: entries[i][0])
    n = len(entries)
    suffix = [0] * (n + 1)
    take = {}
    for i in reversed(order):
        row = [float("inf")] * (n + 1)
        take[i] = bytearray(n)
        for j in range(n - 1, -1, -1):
            err = abs(entries[positions[j]][0] - target[i])
            row[j] = row[j + 1]
            if preserve_step is not None and (
                entries[positions[j]][0] <= preserve_step
            ) != (target[i] <= preserve_step):
                continue
            if (cap is None or err <= cap) and err + suffix[j + 1] <= row[j]:
                row[j] = err + suffix[j + 1]
                take[i][j] = 1
        suffix = row
    require(suffix[0] < float("inf"))
    indices = {}
    j = 0
    for i in order:
        j = take[i].index(1, j)
        indices[i] = positions[j]
        j += 1
    return suffix[0], indices


def verify(
    rows,
    split,
    max_error,
    approved_id,
    plan,
    output,
    allow_materials,
    scope="b01",
    preserve_step=None,
):
    require(
        preserve_step is None
        or type(preserve_step) is int
        and preserve_step in (256, 512, 4096)
    )
    require(scope in ("b01", "full") and (plan is None) == (scope == "full"))
    require(
        allow_materials is True
        and split in ("test", "validation")
        and isinstance(rows, list)
        and 1 <= len(rows) <= 16
    )

    def valid(x):
        return type(x) is int and 0 <= x < 2**53

    require(max_error is None or valid(max_error))
    for r in rows:
        require(
            isinstance(r, dict)
            and set(r) == {"arrival_ms", "input_tokens"}
            and all(map(valid, r.values()))
            and r["input_tokens"] > 0
        )
    offsets = [r["arrival_ms"] - rows[0]["arrival_ms"] for r in rows]
    require(offsets == sorted(offsets))
    target = [r["input_tokens"] for r in rows]
    if scope == "full":
        from importlib.resources import files
        import gzip

        pin = "988d2e90c4ae17c625334a4aadcb9774ae521fc3382a549990e36eaee078c537"
        view = "MMLU_PRO~" + split
        spec = dict(schema="studio-mmlu-fit/full/1", source=pin, view=view)
    else:
        (cid,) = [
            k
            for k, v in registry().items()
            if v["spec"].get("recipe") == "B01"
            and v["spec"].get("view") == "MMLU_PRO~" + split
        ]
        spec = dict(schema="studio-mmlu-fit/1", source=cid)
    spec.update(
        offsets_ms=offsets, input_tokens=target, max_error=max_error, max_new_tokens=256
    )
    if preserve_step is not None:
        spec["preserve_step"] = preserve_step
    require(sha256(canonical(spec)).hexdigest() == approved_id)
    if scope == "full":
        index = (
            files("llm_serving_workloads.studio")
            .joinpath("length-view-index-v1.json.gz")
            .read_bytes()
        )
        require(sha256(index).hexdigest() == pin)
        entries = decode(gzip.decompress(index))["sources"][view]
        sizes = [e[0] for e in entries]
        cost, indices = full_optimum(target, entries, max_error, preserve_step)
    else:
        _, events = scheduled(plan.absolute(), cid, "baseline")
        pool = {r["input_id"]: r["prompt_token_ids"] for r in events}
        sizes = [len(pool[j]) for j in range(16)]
        require(sizes == sorted(sizes))
        cost, indices = optimum(target, sizes, max_error, preserve_step)
    output = output.absolute()
    name = "fit.requests.jsonl"
    require(
        output.resolve() == output
        and {p.name for p in output.iterdir()} == {name, "manifest.json"}
    )
    raw = read(output / name, 2**20)
    result = dict(
        config_id=approved_id,
        sha256=sha256(raw).hexdigest(),
        requests=len(rows),
        executed=False,
    )
    require(read(output / "manifest.json", 8192) == canonical(result) + b"\n")
    if scope == "full":
        lines = raw.splitlines()
        require(len(lines) == len(rows))
        pool = {}
        for i, line in enumerate(lines):
            event = decode(line)
            require(
                isinstance(event, dict)
                and isinstance(event.get("prompt_token_ids"), list)
            )
            j = indices[i]
            pool[j] = event["prompt_token_ids"]
            require(sha256(canonical(pool[j])).hexdigest() == entries[j][1])
    expected = b"".join(
        canonical(
            dict(
                request_id=f"fit-{i}",
                arrival_ms=t,
                input_id=indices[i],
                prompt_token_ids=pool[indices[i]],
                max_new_tokens=256,
            )
        )
        + b"\n"
        for i, t in enumerate(offsets)
    )
    require(raw == expected)
    return dict(
        result,
        total_error=cost,
        max_error=max(abs(target[i] - sizes[j]) for i, j in indices.items()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", required=True, choices=("test", "validation"))
    p.add_argument("--max-error", type=int)
    p.add_argument("--preserve-step", type=int, choices=(256, 512, 4096))
    p.add_argument("--scope", choices=("b01", "full"), default="b01")
    p.add_argument("--plan", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--approved-id", required=True)
    p.add_argument("--allow-materials", action="store_true", required=True)
    try:
        raw = sys.stdin.buffer.read(8193)
        require(len(raw) <= 8192)
        print(canonical(verify(decode(raw), **vars(p.parse_args()))).decode())
    except (ValueError, OSError, RecursionError):
        sys.exit("Input, source, approval or reconstructed plan mismatch")
