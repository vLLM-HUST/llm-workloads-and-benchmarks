"""Rebuild anonymous timestamp aggregates from locally approved, verified project plans."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from vllm_hust_benchmark import studio_plan_profile as profiles
from vllm_hust_benchmark.studio_plan import decode, read, require, LIMIT

PIN = "e8370e6ecab7ccdd5db7525796510de1ff8725786d000e04a0fdcc284b41b058"


def collapse(rows):
    groups = defaultdict(list)
    for t, n, media in rows:
        require(type(t) is int and t >= 0 and (n is None or type(n) is int and n > 0))
        require(media in (0, 1))
        groups[t].append((n, media))
    require(groups)
    known = {n is not None for values in groups.values() for n, _ in values}
    require(len(known) == 1)
    first = min(groups)
    return [
        [
            t - first,
            len(v),
            sum(n for n, _ in v) if True in known else None,
            sum(m for _, m in v),
        ]
        for t, v in sorted(groups.items())
    ]


def aggregate(root, name, mode, group):
    if len(group["clocks"]) != 1:
        return None
    ref = group["clocks"]["run_start"]
    raw = read(root / name, LIMIT)
    require(sha256(raw).hexdigest() == group["group_sha256"])
    rows = list(map(decode, raw.splitlines()))
    records = []
    for row in rows:
        if mode == "science":
            has_image = row["focus"] and row["audit_prompt_tokens"] is None
            records.append(
                (row["planned_ms"], row["audit_prompt_tokens"], int(has_image))
            )
        elif mode == "placement_pair":
            require(row["anchor"] == "run_start")
            if row["kind"] == "offline_job":
                for r in row["requests"]:
                    records.append(
                        (
                            row["job"]["submitted_ms"],
                            len(r["request"]["prompt_token_ids"]),
                            0,
                        )
                    )
            else:
                records.append(
                    (row["offset_ms"], len(row["request"]["prompt_token_ids"]), 0)
                )
        else:
            length = (
                row["input_tokens"]
                if mode in ("offer_pair", "pro_pair")
                else len(row["prompt_token_ids"])
            )
            records.append(
                (row["arrival_ms"], length, int(mode == "visual_control_pair"))
            )
    slots = collapse(records)
    require(sum(r[1] for r in slots) == ref["requests"])
    require(
        (sum(r[2] for r in slots) if slots[0][2] is not None else None)
        == ref["input_tokens"]
    )
    require(slots[-1][0] * 1000000 == ref["last_ns"] - ref["first_ns"])
    return slots


def export(workspace, receipt):
    raw = receipt.read_bytes()
    require(sha256(raw).hexdigest() == PIN)
    plans = decode(raw)["one_second"]
    cases = []
    for cid, reference in sorted(plans.items()):
        root = workspace.resolve() / cid / "plan"
        doc = profiles.profile(cid, root)
        require(doc == reference)
        d = decode(read(root / "manifest.json", 2**20))
        for name, group in sorted(doc["groups"].items()):
            cases.append(
                dict(
                    config_id=cid,
                    file=name,
                    group_sha256=group["group_sha256"],
                    mode=doc["mode"],
                    track=d["spec"].get("track"),
                    basis=group["basis"],
                    slots=aggregate(root, name, doc["mode"], group),
                )
            )
    require(len(plans) == 35 and len(cases) == 73)
    return dict(schema="studio-project-traffic/1", profile_sha256=PIN, cases=cases)


if __name__ == "__main__":
    print(
        json.dumps(
            export(*map(Path, sys.argv[1:])), sort_keys=True, separators=(",", ":")
        )
    )
