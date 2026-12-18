"""Verify prompt identity across changed chronological IDs. Never send requests."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .studio_plan import LIMIT, REQUESTS, canonical, decode, read, require
from .studio_results import digest, plan_from_directory


def load(root, arm):
    folder = root / arm
    receipt = decode(read(root / (arm + ".receipt.json"), 65536))
    require(receipt["schema"] == "studio-plan-receipt/v2")
    roster = plan_from_directory(folder, receipt)
    raw = read(folder / "manifest.json", 131072)
    require(sha256(raw).hexdigest() == roster["manifest_sha256"])
    manifest = decode(raw)
    config = decode(read(root / (arm + ".config.json"), 65536))
    require(digest(config) == roster["config_id"])
    payload = read(folder / REQUESTS, LIMIT)
    require(sha256(payload).hexdigest() == roster["group_sha256"])
    return (
        config,
        manifest["provenance"],
        [decode(x) for x in payload.splitlines()],
        roster,
    )


def stable(row):
    return digest({k: v for k, v in row.items() if k not in ("id", "arrival_ms")})


def peaks(rows):
    result = {}
    for width in (10, 100, 500, 1000, 2000, 10000):
        start = size = high = count = 0
        for i, row in enumerate(rows):
            size += len(row["prompt_token_ids"])
            while rows[start]["arrival_ms"] <= row["arrival_ms"] - width:
                size -= len(rows[start]["prompt_token_ids"])
                start += 1
            high = max(high, size)
            count = max(count, i - start + 1)
        result[str(width)] = dict(input_tokens=high, requests=count)
    return result


def compare(before, after, long, short, low, high):
    require(type(low) is type(high) is int and low > high > 0 and long != short)
    lanes = {}
    for arm, rows in (("before", before), ("after", after)):
        require({r["source"] for r in rows} == {long, short})
        require(
            all(type(r["arrival_ms"]) is int and r["arrival_ms"] >= 0 for r in rows)
        )
        require(all(x["arrival_ms"] < y["arrival_ms"] for x, y in zip(rows, rows[1:])))
        lanes[arm] = {
            s: [(i, r) for i, r in enumerate(rows) if r["source"] == s]
            for s in (long, short)
        }
    n = len(lanes["before"][long])
    require(len(lanes["before"][short]) == 2 * n + 1)
    period = lanes["before"][short][1][1]["arrival_ms"]
    shift = period - lanes["before"][long][0][1]["arrival_ms"]
    require(0 < 2 * shift < period)
    matches = []
    for source in (long, short):
        a, b = lanes["before"][source], lanes["after"][source]
        require(len(a) == len(b))
        for j, ((i, x), (k, y)) in enumerate(zip(a, b)):
            pin = stable(x)
            require(pin == stable(y))
            length = len(x["prompt_token_ids"])
            if source == long:
                require(length >= low)
                center, delta, role = (2 * j + 1) * period, shift, "long"
            else:
                require(0 < length <= high)
                center, delta, role = j * period, 0, "probe" if j % 2 else "anchor"
            require(
                x["arrival_ms"] == center - delta and y["arrival_ms"] == center + delta
            )
            matches.append(
                dict(
                    role=role,
                    ordinal_in_source=j,
                    identity=pin,
                    input_tokens=length,
                    max_tokens=x["max_tokens"],
                    before=i,
                    after=k,
                )
            )
    multiplicity = Counter(digest(r["prompt_token_ids"]) for r in before)
    peak = {k: peaks(rows) for k, rows in (("before", before), ("after", after))}
    return dict(
        pairs=n,
        period_ms=period,
        shift_ms=shift,
        horizon_ms=2 * n * period,
        input_tokens=sum(m["input_tokens"] for m in matches),
        output_budget=sum(m["max_tokens"] for m in matches),
        matches=matches,
        changed_slots=sum(m["before"] != m["after"] for m in matches),
        repeated_inputs=len(before) - len(multiplicity),
        peaks=peak,
        changed_peak_widths_ms=[
            int(w) for w in peak["before"] if peak["before"][w] != peak["after"][w]
        ],
    )


def inspect_pair(root):
    left, origin, before, a = load(root, "before")
    right, second, after, b = load(root, "after")
    require(canonical(origin) == canonical(second))
    long, short = left["pool"].split("+")
    require(
        left["timing"] == "uniform"
        and set(left["mix"]) == {"unit", "values", "options"}
    )
    offsets = [spec["mix"]["options"][long].pop("offset_ms") for spec in (left, right)]
    require(
        canonical(left) == canonical(right) and all(type(t) is int for t in offsets)
    )
    options = left["mix"]["options"]
    result = compare(
        before,
        after,
        long,
        short,
        options[long]["min_input_tokens"],
        options[short]["max_input_tokens"],
    )
    require(
        offsets == [result["period_ms"] + sign * result["shift_ms"] for sign in (-1, 1)]
    )
    for arm, roster in (("before", a), ("after", b)):
        result[arm] = {k: v for k, v in roster.items() if k != "plan"}
        for match in result["matches"]:
            row = roster["plan"][match[arm]]
            match[arm] = {
                k: row[k] for k in ("ordinal", "key", "payload_sha256", "planned_ns")
            }
    return dict(
        schema="studio-arrival-pair/v1",
        long_source=long,
        short_source=short,
        runtime="not_executed",
        provenance_sha256=digest(origin),
        **result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                inspect_pair(args.root.resolve()), sort_keys=True, allow_nan=False
            )
        )
    except (
        KeyError,
        IndexError,
        OSError,
        TypeError,
        ValueError,
        ArithmeticError,
        RecursionError,
        AttributeError,
    ):
        parser.error(
            "The two plans do not establish the requested long arrival contrast."
        )
