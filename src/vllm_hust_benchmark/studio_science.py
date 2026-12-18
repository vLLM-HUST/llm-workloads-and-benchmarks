"""Independently reconstruct science schedules and optionally attest a local source file."""

import argparse
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path

from .studio_catalog import unique

PIN = "63ec14032b4a34bb226282e27a1cec41619c1b89d4b44405402d45dada739417"


def check(ok):
    if not ok:
        raise ValueError("Science plan, inventory or local source mismatch")


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def read(path):
    check(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 1024 * 1024
    )
    return path.read_bytes()


def verify(track, interval_ms, directory, source=None, allow_materials=False):
    check(type(interval_ms) is int and 1 <= interval_ms <= 60000)
    check(
        (source is None and allow_materials is False)
        or (source is not None and allow_materials is True)
    )
    raw = (
        files("llm_serving_workloads.studio")
        .joinpath("science-plans-v1.json")
        .read_bytes()
    )
    check(sha256(raw).hexdigest() == PIN)
    data = json.loads(raw)[track]
    rows = data["rows"]
    n = len(rows)
    m = sum(r[1] for r in rows)
    spec = dict(
        schema="studio-science/1",
        track=track,
        dataset=data["dataset"],
        revision=data["revision"],
        interval_ms=interval_ms,
        n=n,
        distinct_rows=len(set(r[0] for r in rows)),
        focus=m,
        source_sha256=data["source_sha256"],
        inventory_sha256=data["inventory_sha256"],
        factor="problem_image"
        if track in ("gold", "revision")
        else "audit_prompt_ge_512",
    )
    root = Path(directory).absolute()
    check(root.resolve() == root and root.is_dir())
    check(
        {p.name for p in root.iterdir()}
        == {"manifest.json", "cluster.jsonl", "spread.jsonl"}
    )
    hashes, stats = {}, {}
    for arm in ("cluster", "spread"):
        name = arm + ".jsonl"
        raw = read(root / name)
        hashes[name] = sha256(raw).hexdigest()
        lines = raw.splitlines(keepends=True)
        check(len(lines) == n)
        last = [-1, -1]
        seen = set()
        run = longest = count = 0
        flags = []
        for j, line in enumerate(lines):
            record = json.loads(line, object_pairs_hook=unique)
            i = record["source_index"]
            check(type(i) is int and 0 <= i < n and i not in seen)
            seen.add(i)
            digest, flag, tokens = rows[i]
            check(i > last[flag])
            last[flag] = i
            count += flag
            expected = min(j + 1, m) if arm == "cluster" else ((j + 1) * m + n - 1) // n
            check(count == expected)
            check(
                line
                == canonical(
                    dict(
                        source_index=i,
                        source_row_sha256=digest,
                        planned_ms=j * interval_ms,
                        focus=bool(flag),
                        audit_prompt_tokens=tokens,
                    )
                )
                + b"\n"
            )
            flags.append(flag)
            run = run + 1 if flag else 0
            longest = max(run, longest)
        stats[arm] = dict(
            longest=longest,
            peak10=max(sum(flags[j - 10 : j]) for j in range(10, n + 1)),
        )
    cid = sha256(canonical(spec)).hexdigest()
    check(
        read(root / "manifest.json")
        == canonical(
            dict(
                spec=spec,
                config_id=cid,
                files=hashes,
                stats=stats,
                executed=False,
                scored=False,
            )
        )
    )
    if source is not None:
        path = Path(source).absolute()
        check(
            path.resolve() == path
            and path.is_file()
            and path.stat().st_size <= 128 * 1024 * 1024
        )
        with path.open("rb") as f:
            from hashlib import file_digest

            check(file_digest(f, "sha256").hexdigest() == spec["source_sha256"])
    return dict(
        config_id=cid,
        track=track,
        rows_per_arm=n,
        distinct_rows=spec["distinct_rows"],
        stats=stats,
        source_bytes_verified=source is not None,
        executed=False,
        scored=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("track", choices=("gold", "revision", "olympiad", "research"))
    p.add_argument("--interval-ms", type=int, default=100)
    p.add_argument("directory", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--allow-materials", action="store_true")
    print(json.dumps(verify(**vars(p.parse_args()))))
