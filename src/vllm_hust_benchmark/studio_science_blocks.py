"""Independently verify checkpoint membership, order and FIFO prefill diagnostics."""

import argparse
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path

from .studio_science import PIN, canonical, check, read
from .studio_project_prefill import _trace_tasks

TRACKS = ("gold", "revision", "olympiad", "research")


def simulate(rows, orders, ms):
    if rows[0][2] is None:
        return None
    result = {}
    for cap in (256, 224):
        deltas = {}
        for sign, name in ((-1, "spread"), (1, "cluster")):
            order = orders[name]
            tasks = [
                ((i * ms * 10 + 999) // 1000, rows[idx][2])
                for i, idx in enumerate(order)
            ]
            trace = _trace_tasks(tasks, 0 if cap == 256 else cap)
            for idx, (tick, _), end in zip(order, tasks, trace["done"], strict=True):
                deltas[idx] = deltas.get(idx, 0) + sign * (end - tick)
        values = list(deltas.values())
        result[str(cap)] = dict(
            sooner=sum(x < 0 for x in values),
            later=sum(x > 0 for x in values),
            same=values.count(0),
            sum_delta_steps=sum(values),
            min_delta_steps=min(values),
            max_delta_steps=max(values),
        )
    return result


def _studio_resources():
    try:
        return files("llm_serving_workloads.studio")
    except ModuleNotFoundError as exc:
        raise ValueError(
            "Install Workload Studio for the registered workload resources"
        ) from exc


def verify(track, directory, count=50, block=25, interval_ms=100):
    check(track in TRACKS and all(type(x) is int for x in (count, block, interval_ms)))
    raw = _studio_resources().joinpath("science-plans-v1.json").read_bytes()
    check(sha256(raw).hexdigest() == PIN)
    data = json.loads(raw)[track]
    rows = data["rows"]
    n = len(rows)
    check(2 <= block <= count <= n and 1 <= interval_ms <= 60000)
    root = Path(directory).absolute()
    check(root == root.resolve() and root.is_dir())
    check(
        {p.name for p in root.iterdir()}
        == {"manifest.json", "spread.jsonl", "cluster.jsonl"}
    )
    pool = [[i for i, r in enumerate(rows) if r[1] == flag] for flag in (0, 1)]
    m = len(pool[1])
    parent = dict(
        schema="studio-science/1",
        track=track,
        dataset=data["dataset"],
        revision=data["revision"],
        interval_ms=interval_ms,
        n=n,
        distinct_rows=len({r[0] for r in rows}),
        focus=m,
        source_sha256=data["source_sha256"],
        inventory_sha256=data["inventory_sha256"],
        factor="problem_image"
        if track in ("gold", "revision")
        else "audit_prompt_ge_512",
    )
    spec = dict(
        schema="studio-science-blocks/1",
        parent_id=sha256(canonical(parent)).hexdigest(),
        track=track,
        count=count,
        block=block,
        interval_ms=interval_ms,
        registry=PIN,
    )
    hashes, orders = {}, {}
    for name in ("spread", "cluster"):
        key = name + ".jsonl"
        content = read(root / key)
        hashes[key] = sha256(content).hexdigest()
        lines = content.splitlines(keepends=True)
        check(len(lines) == count)
        order = []
        used = [0, 0]
        for i, line in enumerate(lines):
            # The spread prefix contains ceil(k*m/n) focus rows. The clustered arm
            # consumes the same quota at the beginning of each block.
            stop = min(count, (i // block + 1) * block) if name == "cluster" else i + 1
            flag = int(used[1] < (stop * m + n - 1) // n)
            idx = pool[flag][used[flag]]
            used[flag] += 1
            order.append(idx)
            digest, focus, length = rows[idx]
            check(
                line
                == canonical(
                    dict(
                        source_index=idx,
                        source_row_sha256=digest,
                        focus=bool(focus),
                        audit_prompt_tokens=length,
                        planned_ms=i * interval_ms,
                    )
                )
                + b"\n"
            )
        orders[name] = order
    manifest = dict(
        spec=spec,
        config_id=sha256(canonical(spec)).hexdigest(),
        files=hashes,
        executed=False,
        scored=False,
    )
    check(read(root / "manifest.json") == canonical(manifest))
    a, b = orders["spread"], orders["cluster"]
    ends = list(range(block, count, block)) + [count]
    start = 0
    for end in ends:
        check(sorted(a[start:end]) == sorted(b[start:end]))
        start = end
    return dict(
        **manifest,
        boundaries=ends,
        shared=len(set(a) & set(b)),
        original_shared=len(set(a) & set((pool[1] + pool[0])[:count])),
        distinct_rows=len({rows[i][0] for i in a}),
        focus=sum(rows[i][1] for i in a),
        changed_positions=sum(x != y for x, y in zip(a, b, strict=True)),
        simulation=simulate(rows, orders, interval_ms),
        ranking_eligible=False,
    )


def plan_size(track, directory, count, block, interval_ms):
    """Re-read the verified bytes for the exact operator-approved paired plan."""
    report = verify(track, directory, count, block, interval_ms)
    root = Path(directory)
    manifest = read(root / "manifest.json")
    expected = {
        k: report[k] for k in ("spec", "config_id", "files", "executed", "scored")
    }
    check(manifest == canonical(expected))
    sizes = [len(manifest)]
    rows = 0
    for name, digest in report["files"].items():
        raw = read(root / name)
        check(sha256(raw).hexdigest() == digest)
        rows += len(raw.splitlines())
        sizes.append(len(raw))
    check({p.name for p in root.iterdir()} == set(report["files"]) | {"manifest.json"})
    return dict(
        kind="science_blocks",
        track=track,
        interval_ms=interval_ms,
        count=count,
        block=block,
        config_id=report["config_id"],
        manifest_sha256=sha256(manifest).hexdigest(),
        files=len(sizes),
        plan_bytes=sum(sizes),
        jsonl_rows=rows,
        requires_materials=False,
        executed=False,
        scored=False,
    )


def profile(track, directory, count=50, block=25, interval_ms=100):
    """Count peaks from verified physical timestamps, including incomplete final blocks."""
    report = verify(track, directory, count, block, interval_ms)
    peaks = {}
    for name, pin in report["files"].items():
        raw = read(Path(directory).absolute() / name)
        check(sha256(raw).hexdigest() == pin)
        rows = list(map(json.loads, raw.splitlines()))
        left = focus = tokens = peak_focus = peak_tokens = 0
        known = all(r["audit_prompt_tokens"] is not None for r in rows)
        for row in rows:
            while row["planned_ms"] - rows[left]["planned_ms"] >= 1000:
                focus -= rows[left]["focus"]
                if known:
                    tokens -= rows[left]["audit_prompt_tokens"]
                left += 1
            focus += row["focus"]
            if known:
                tokens += row["audit_prompt_tokens"]
            peak_tokens = max(tokens, peak_tokens)
            peak_focus = max(focus, peak_focus)
        peaks[name.removesuffix(".jsonl")] = dict(
            peak_focus=peak_focus, peak_audit_tokens=peak_tokens if known else None
        )
    return dict(report, one_second=peaks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("track", choices=TRACKS)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--block", type=int, default=25)
    parser.add_argument("--interval-ms", type=int, default=100)
    parser.add_argument(
        "--profile", action="store_true", help="Include one-second planned peaks"
    )
    args = vars(parser.parse_args())
    fn = profile if args.pop("profile") else verify
    print(json.dumps(fn(**args)))
