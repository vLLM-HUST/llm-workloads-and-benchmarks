"""Validate two locally captured H02 schedules. No client, model or device access."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from .studio_plan import read, decode, require
from .studio_results import digest
from .studio_decisions import roster
from .studio_trial_binding import bind

MOD = "pipeline-microbatch-migration"
ARMS = ("whole", "micro")
LIMIT = 2**20


def stamp(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def number(value):
    return type(value) is int and 0 <= value < 2**53


def expected(root, cid, target, binding):
    require(stamp(cid) and stamp(binding) and target in ("throughput", "tpot"))
    selection = bind(root, cid, MOD, target, "pipeline", binding)
    shared = selection["pipeline"]
    request_file = selection["companion_files"]["evaluation.requests.jsonl"]
    work = roster(root, cid, selection["manifest_sha256"], request_file)
    require(work["plan_sha256"] == shared["plan_sha256"])
    rows = work["plan"]
    contract = dict(
        schema="studio-pipeline-trace/1",
        config_id=cid,
        target=target,
        binding_sha256=binding,
        pair_sha256=shared["pair_sha256"],
        plan_sha256=work["plan_sha256"],
        clock="single_monotonic_ns_from_run_start",
        stage_layers=[14, 14],
    )
    plan = {}
    for name, width in (("whole", 4), ("micro", 2)):
        pulses = []
        for start in range(0, 16, 4):
            units = []
            for offset in range(start, start + 4, width):
                requests = rows[offset : offset + width]
                units.append(
                    dict(
                        keys=[r["key"] for r in requests],
                        tokens=sum(r["input_tokens"] for r in requests),
                        payloads=[r["payload_sha256"] for r in requests],
                    )
                )
            pulses.append(
                dict(
                    index=start // 4, planned_ns=rows[start]["planned_ns"], units=units
                )
            )
        plan[name] = pulses
    return dict(contract=contract, plan=plan)


def interval(value):
    require(
        type(value) is list
        and len(value) == 2
        and all(map(number, value))
        and value[0] < value[1]
    )
    return value


def validate_arm(arm, plan):
    require(
        type(arm) is dict and set(arm) == {"run_sha256", "environment_sha256", "pulses"}
    )
    require(stamp(arm["run_sha256"]) and stamp(arm["environment_sha256"]))
    require(type(arm["pulses"]) is list and len(arm["pulses"]) == 4)
    lanes = [[], []]
    for actual, wanted in zip(arm["pulses"], plan, strict=True):
        require(
            type(actual) is dict
            and set(actual) == {"index", "status", "submitted_ns", "units"}
        )
        require(type(actual["index"]) is int and actual["index"] == wanted["index"])
        submit = actual["submitted_ns"]
        if actual["status"] in ("failed", "missing"):
            require(actual["units"] is None and (submit is None or number(submit)))
            continue
        require(
            actual["status"] == "ok"
            and number(submit)
            and type(actual["units"]) is list
        )
        require(len(actual["units"]) == len(wanted["units"]))
        ends = [0, 0]
        for unit, ref in zip(actual["units"], wanted["units"], strict=True):
            require(
                type(unit) is dict
                and set(unit) == {"keys", "payloads", "stage0", "stage1", "transfer"}
            )
            require(unit["keys"] == ref["keys"] and unit["payloads"] == ref["payloads"])
            a, b = interval(unit["stage0"]), interval(unit["stage1"])
            require(submit <= a[0] and a[1] <= b[0])
            for lane, span in enumerate((a, b)):
                require(ends[lane] <= span[0])
                ends[lane] = span[1]
                lanes[lane].append(span)
            transfer = unit["transfer"]
            if transfer is not None:
                require(type(transfer) is dict and set(transfer) == {"span", "bytes"})
                x, y = interval(transfer["span"])
                require(a[1] <= x < y <= b[0] and number(transfer["bytes"]))
    for lane in lanes:
        ordered = sorted(lane)
        require(all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])))


def load(directory, trace, trace_sha256):
    raw = read(Path(trace).absolute(), LIMIT)
    require(stamp(trace_sha256) and sha256(raw).hexdigest() == trace_sha256)
    doc = decode(raw)
    require(type(doc) is dict and set(doc) == {"origin", "contract", "arms"})
    require(doc["origin"] in ("fixture", "simulation", "captured"))
    c = doc["contract"]
    require(type(c) is dict)
    template = expected(
        Path(directory).absolute(), c["config_id"], c["target"], c["binding_sha256"]
    )
    require(digest(c) == digest(template["contract"]))
    arms = doc["arms"]
    require(type(arms) is dict and set(arms) == set(ARMS))
    for name in ARMS:
        validate_arm(arms[name], template["plan"][name])
    require(arms["whole"]["environment_sha256"] == arms["micro"]["environment_sha256"])
    require(arms["whole"]["run_sha256"] != arms["micro"]["run_sha256"])
    return doc, template["plan"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--template", nargs=3, metavar=("CONFIG", "TARGET", "BINDING"))
    mode.add_argument("--check", nargs=2, metavar=("TRACE", "SHA256"))
    args = parser.parse_args()
    try:
        if args.template:
            result = expected(args.directory.absolute(), *args.template)
        else:
            doc, _ = load(args.directory, *args.check)
            result = dict(
                contract=doc["contract"],
                origin=doc["origin"],
                verified_structure=True,
                states={
                    k: [p["status"] for p in v["pulses"]]
                    for k, v in doc["arms"].items()
                },
            )
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except (KeyError, TypeError, OSError, ValueError, RecursionError):
        parser.error("Invalid pipeline plan, evidence, timing or identity")
