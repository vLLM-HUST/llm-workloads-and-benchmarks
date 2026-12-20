"""Read only a pinned, anonymous pair of science schedule logs against its verified plan."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from .studio_plan import canonical, decode, read, require
from .studio_science_blocks import verify

ARMS = ("cluster", "spread")


def stamp(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def integer(value, minimum=0):
    return type(value) is int and minimum <= value < 2**53


def template(directory):
    root = Path(directory).absolute()
    raw = read(root / "manifest.json", 65536)
    manifest = decode(raw)
    spec = manifest["spec"]
    verified = verify(
        spec["track"], root, spec["count"], spec["block"], spec["interval_ms"]
    )
    require(
        verified["config_id"] == manifest["config_id"]
        and raw == read(root / "manifest.json", 65536)
    )
    contract = dict(
        schema="studio-science-trace/1",
        config_id=verified["config_id"],
        track=spec["track"],
        manifest_sha256=sha256(raw).hexdigest(),
        clock="relative_monotonic_ns",
        interval_ms=spec["interval_ms"],
        count=spec["count"],
        block=spec["block"],
    )
    plans = {}
    for arm in ARMS:
        path = arm + ".jsonl"
        data = read(root / path, 2**20)
        require(sha256(data).hexdigest() == verified["files"][path])
        plans[arm] = [
            dict(
                source_index=r["source_index"],
                source_row_sha256=r["source_row_sha256"],
                planned_ns=r["planned_ms"] * 1000000,
                focus=r["focus"],
            )
            for r in map(decode, data.splitlines())
        ]
    return dict(contract=contract, plans=plans)


def validate(events, plan, scoring):
    require(type(events) is list and len(events) == len(plan))
    expected = {r["source_index"]: r for r in plan}
    require(len(expected) == len(plan))
    requests = set()
    for r in events:
        require(
            type(r) is dict
            and set(r)
            == set(
                "source_index source_row_sha256 planned_ns status request_sha256 payload_sha256 input_tokens "
                "submitted_ns first_token_ns finished_ns output_tokens solver_cut correct judge_cut".split()
            )
        )
        index = r["source_index"]
        require(integer(index) and index in expected)
        ref = expected.pop(index)
        require(
            r["source_row_sha256"] == ref["source_row_sha256"]
            and integer(r["planned_ns"])
            and r["planned_ns"] == ref["planned_ns"]
        )
        status = r["status"]
        require(status in ("ok", "failed", "unsent", "missing"))
        submitted = r["submitted_ns"]
        if status in ("unsent", "missing"):
            require(
                all(
                    r[k] is None
                    for k in (
                        "request_sha256",
                        "payload_sha256",
                        "input_tokens",
                        "submitted_ns",
                    )
                )
            )
        else:
            key = r["request_sha256"]
            require(stamp(key) and key not in requests and stamp(r["payload_sha256"]))
            require(integer(submitted) and integer(r["input_tokens"], 1))
            requests.add(key)
        if status != "ok":
            require(
                all(
                    r[k] is None
                    for k in (
                        "first_token_ns",
                        "finished_ns",
                        "output_tokens",
                        "solver_cut",
                        "correct",
                        "judge_cut",
                    )
                )
            )
            continue
        end, first = r["finished_ns"], r["first_token_ns"]
        require(integer(end) and end > submitted and integer(r["output_tokens"], 1))
        require(first is None or integer(first) and submitted <= first <= end)
        require(
            all(
                r[k] is None or type(r[k]) is bool
                for k in ("solver_cut", "correct", "judge_cut")
            )
        )
        require(scoring or r["correct"] is None and r["judge_cut"] is None)
    return requests


def load(directory, trace, pin):
    raw = read(Path(trace).absolute(), 4 * 2**20)
    require(stamp(pin) and sha256(raw).hexdigest() == pin)
    doc = decode(raw)
    require(type(doc) is dict and set(doc) == {"contract", "origin", "arms"})
    require(doc["origin"] in ("captured", "fixture", "simulation"))
    ref = template(directory)
    require(canonical(doc["contract"]) == canonical(ref["contract"]))
    arms = doc["arms"]
    require(type(arms) is dict and set(arms) == set(ARMS))
    keys = set()
    for name in ARMS:
        arm = arms[name]
        require(
            type(arm) is dict
            and set(arm)
            == {"run_sha256", "environment_sha256", "scorer_sha256", "events"}
        )
        require(stamp(arm["run_sha256"]) and stamp(arm["environment_sha256"]))
        require(arm["scorer_sha256"] is None or stamp(arm["scorer_sha256"]))
        ids = validate(
            arm["events"], ref["plans"][name], arm["scorer_sha256"] is not None
        )
        require(keys.isdisjoint(ids))
        keys.update(ids)
    a, b = arms.values()
    require(
        a["run_sha256"] != b["run_sha256"]
        and a["environment_sha256"] == b["environment_sha256"]
    )
    require(a["scorer_sha256"] == b["scorer_sha256"])
    return doc, ref["plans"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--template", action="store_true")
    mode.add_argument("--check", nargs=2, metavar=("TRACE", "SHA256"))
    args = parser.parse_args()
    try:
        if args.template:
            result = template(args.directory)
        else:
            record, _ = load(args.directory, *args.check)
            result = dict(
                contract=record["contract"],
                origin=record["origin"],
                verified_structure=True,
            )
        print(json.dumps(result, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, RecursionError):
        parser.error("Invalid science plan, trace, identity or request records")
