"""Bind one registered offer schedule to its input file. Export no prompts or token arrays."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .studio_plan import canonical, decode, read, require, LIMIT
from .studio_project_defaults import verify, registry
from .studio_results import digest, plan_row


def expand(inputs, events, selection):
    return _expand(inputs, events, selection, longwriter=False)


def _expand(inputs, events, selection, *, longwriter):
    require(len(inputs) == len(selection) == 16 and len(events) == 48)
    for i, (row, entry) in enumerate(zip(inputs, selection, strict=True)):
        require(
            set(row) == {"input_id", "prompt_token_ids", "max_new_tokens"}
            and type(row["input_id"]) is int
            and row["input_id"] == i
            and row["max_new_tokens"] == 256
        )
        ids = row["prompt_token_ids"]
        require(
            isinstance(ids, list)
            and all(type(x) is int and 0 <= x < 2**32 for x in ids)
            and ids[:2] == [151644, 872]
            and (longwriter or ids[2:3] == [198])
            and ids[-5:] == [151645, 198, 151644, 77091, 198]
            and len(ids) == entry["n"]
            and digest(ids) == entry["sha256"]
        )
    seen = set()
    counts = Counter()
    plan = []
    previous = -1
    for pos, event in enumerate(events):
        require(
            set(event)
            == {"arrival_ms", "input_id", "input_tokens", "request_id", "cohort"}
        )
        t, i = event["arrival_ms"], event["input_id"]
        require(
            type(t) is int
            and previous <= t
            and 0 <= t < 48000
            and type(i) is int
            and 0 <= i < 16
        )
        key = event["request_id"]
        require(
            key == f"c{t // 16000}-p{i}"
            and key not in seen
            and event["cohort"] in (None, "A", "B")
        )
        seen.add(key)
        counts[i] += 1
        row = inputs[i]
        n = len(row["prompt_token_ids"])
        require(type(event["input_tokens"]) is int and n == event["input_tokens"])
        plan.append(
            plan_row(pos, key, digest({**event, **row}), t, row["max_new_tokens"], n)
        )
        previous = t
    require(counts == Counter({i: 3 for i in range(16)}))
    return plan


def _bound(root, config_id, manifest_sha256, group_sha256):
    root = Path(root).absolute()
    receipt = verify(config_id, root)
    require(receipt["manifest_sha256"] == manifest_sha256)

    def pinned(name, pin):
        raw = read(root / name, LIMIT)
        require(sha256(raw).hexdigest() == pin)
        return raw

    m = decode(pinned("manifest.json", manifest_sha256))
    require(
        m["schema"] == "studio-offer-windows/1" and m["origin"]["source"] == "MMLU_PRO"
    )
    require(m["inputs"] == "evaluation.requests.jsonl" and m["scheduled_ms"] == 48000)
    (name,) = [f for f in m["files"].values() if m["files_sha256"][f] == group_sha256]
    values = pinned(m["inputs"], m["files_sha256"][m["inputs"]])
    events = pinned(name, group_sha256)
    inputs = list(map(decode, values.splitlines()))
    schedule = list(map(decode, events.splitlines()))
    plan = expand(inputs, schedule, m["selection"])
    rows = [{**event, **inputs[event["input_id"]]} for event in schedule]
    return dict(
        config_id=config_id,
        manifest_sha256=manifest_sha256,
        group_sha256=group_sha256,
        plan=plan,
        plan_sha256=digest(plan),
    ), rows


def roster(root, config_id, manifest_sha256, group_sha256):
    return _bound(root, config_id, manifest_sha256, group_sha256)[0]


def scheduled(root, config_id, group):
    require(group in ("baseline", "candidate", "contrast"))
    key = registry()[config_id]["manifest"]
    raw = read(root / "manifest.json", 131072)
    require(sha256(raw).hexdigest() == key)
    return _bound(
        root, config_id, key, decode(raw)["files_sha256"][group + ".plan.jsonl"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_id")
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--group", choices=("baseline", "candidate", "contrast"), required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data, _ = scheduled(args.directory.absolute(), args.config_id, args.group)
    with args.output.open("xb") as f:
        f.write(canonical(data) + b"\n")
    print(
        canonical(
            dict(
                rows=len(data["plan"]), plan_sha256=data["plan_sha256"], executed=False
            )
        ).decode()
    )
