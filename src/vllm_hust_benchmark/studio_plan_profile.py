"""Inspect a verified project plan in place. Never emit request content or load new sources."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from . import studio_project_defaults as defaults
from .studio_plan import read, decode, require, LIMIT


def summarize(events, window_ms):
    """Each event has one anchor, time in ns, input size, output cap and optional focus."""
    require(events and type(window_ms) is int and 1 <= window_ms <= 60000)
    events = sorted(events, key=lambda r: r[0])
    require(all(type(t) is int and t >= 0 for t, *_ in events))
    result = dict(requests=len(events), first_ns=events[0][0], last_ns=events[-1][0])
    for index, name in enumerate(("requests", "input_tokens", "output_cap", "focus")):
        values = [1 if not index else row[index] for row in events]
        if all(v is None for v in values):
            result[name] = result["peak_" + name] = None
            continue
        require(all(type(v) is int and v >= 0 for v in values))
        left = running = peak = 0
        for i, (t, *_) in enumerate(events):
            while t - events[left][0] >= window_ms * 1000000:
                running -= values[left]
                left += 1
            running += values[i]
            peak = max(peak, running)
        result[name] = sum(values)
        result["peak_" + name] = peak
    return result


def group(pin, rows, clocks, window_ms, **extra):
    parts = {anchor: summarize(values, window_ms) for anchor, values in clocks.items()}
    return dict(
        group_sha256=pin,
        physical_rows=rows,
        clocks=parts,
        requests=sum(r["requests"] for r in parts.values()),
        **extra,
    )


def project(root, cid, manifest, window_ms):
    from .studio_decisions import roster
    from .studio_special_roster import jobs, frames
    from .studio_structured import inspect

    verified = defaults.verify(cid, root)
    require(verified["manifest_sha256"] == sha256(manifest).hexdigest())
    data = decode(manifest)
    mode = data["spec"]["mode"]
    if mode in ("pulse_pair", "offer_pair"):
        inspect(root, cid, verified["manifest_sha256"])
    groups = {}
    for name, pin in sorted(data["files_sha256"].items()):
        if not name.endswith(".jsonl"):
            continue
        if mode == "offer_pair" and name == data["inputs"]:
            continue
        if mode == "pulse_pair" and name != data["requests"]:
            continue
        raw = read(root / name, LIMIT)
        require(sha256(raw).hexdigest() == pin)
        rows = list(map(decode, raw.splitlines()))
        clocks = defaultdict(list)
        metadata = {}
        if mode == "pro_pair":
            for r in rows:
                clocks["run_start"].append(
                    (
                        r["arrival_ms"] * 1000000,
                        r["input_tokens"],
                        r["max_tokens"],
                        None,
                    )
                )
            metadata["basis"] = "declared_issue_lengths"
        elif mode in ("placement_pair", "visual_control_pair"):
            records = (
                jobs(rows) if mode == "placement_pair" else frames(root, data, rows)
            )
            for r in records:
                clocks[r["anchor"]].append(
                    (r["offset_ms"] * 1000000, r["input_tokens"], r["max_tokens"], None)
                )
            metadata.update(
                basis="packed_inputs",
                frames=sum(r.get("frames", 0) for r in records),
                visual_tokens=sum(r.get("visual_tokens", 0) for r in records),
                jobs=len({r["job"] for r in records if r.get("job")}),
            )
        else:
            work = roster(root, cid, verified["manifest_sha256"], pin)
            for r in work["plan"]:
                clocks["run_start"].append(
                    (r["planned_ns"], r["input_tokens"], r["max_tokens"], None)
                )
            metadata.update(basis="text_roster", plan_sha256=work["plan_sha256"])
        groups[name] = group(pin, len(rows), clocks, window_ms, **metadata)
    require(groups)
    return mode, groups


def science(root, cid, manifest, window_ms):
    from . import studio_science, studio_science_blocks

    data = decode(manifest)
    spec = data["spec"]
    paired = spec["schema"] == "studio-science-blocks/1"
    require(spec["track"] in studio_science_blocks.TRACKS)
    if paired:
        result = studio_science_blocks.verify(
            spec["track"], root, spec["count"], spec["block"], spec["interval_ms"]
        )
    else:
        result = studio_science.verify(spec["track"], spec["interval_ms"], root)
    require(
        result["config_id"] == cid and read(root / "manifest.json", 131072) == manifest
    )
    groups = {}
    for name, pin in data["files"].items():
        raw = read(root / name, LIMIT)
        require(sha256(raw).hexdigest() == pin)
        rows = list(map(decode, raw.splitlines()))
        events = [
            (r["planned_ms"] * 1000000, r["audit_prompt_tokens"], None, int(r["focus"]))
            for r in rows
        ]
        groups[name] = group(
            pin,
            len(rows),
            {"run_start": events},
            window_ms,
            distinct_rows=len({r["source_row_sha256"] for r in rows}),
            basis="image_flag"
            if spec["track"] in ("gold", "revision")
            else "audit_template",
        )
    return "science_blocks" if paired else "science", groups


def profile(config_id, directory, window_ms=1000):
    require(type(window_ms) is int and 1 <= window_ms <= 60000)
    root = Path(directory).absolute()
    require(root.resolve() == root and root.is_dir())
    raw = read(root / "manifest.json", 1024 * 1024)
    fn = project if config_id in defaults.registry() else science
    mode, groups = fn(root, config_id, raw, window_ms)
    return dict(
        schema="studio-plan-profile/1",
        config_id=config_id,
        mode=mode,
        window_ms=window_ms,
        manifest_sha256=sha256(raw).hexdigest(),
        groups=groups,
        executed=False,
        scored=False,
        ranking_eligible=False,
        scope="计划窗口左闭右开。不同时间原点分别统计，峰值不能直接相加。"
        "每组单独核对，输入与输出上限的峰值可能出现在不同窗口。视觉 token 已含在输入内。"
        "科学题集仅用审计长度或含图标记，SWE 使用声明长度，未核对真实发送或执行。",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("config_id")
    parser.add_argument("directory")
    parser.add_argument("--window-ms", type=int, default=1000)
    try:
        print(
            json.dumps(
                profile(**vars(parser.parse_args())),
                ensure_ascii=False,
                allow_nan=False,
            )
        )
    except (ValueError, TypeError, KeyError, OSError, RecursionError):
        parser.error("Plan identity, files or window invalid")
