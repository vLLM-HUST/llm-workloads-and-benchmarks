"""Compare authorized local stage directories with the public clock export.

Only the operator supplies stage paths. No prompts, answers or token IDs are exported.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from extract_tails import verify_sse
from historical_tails import (
    MODE,
    COVERAGE,
    CLOCKS_SHA256,
    digest,
    references,
    check as need,
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def inspect(root, target, expected):
    arm, task = target.split("/", 1)

    def raw(name):
        need(
            not name.startswith("/")
            and "\\" not in name
            and ".." not in name.split("/"),
            "invalid member",
        )
        return (root / name).read_bytes()

    seal = raw("checksums.json")
    need(sha(seal) == expected["source_seal_sha256"], "wrong stage manifest")
    digests = json.loads(seal)

    def verified(name):
        data = raw(name)
        need(sha(data) == digests[name], "stage member")
        return data

    def read(name):
        return json.loads(verified("service/" + name))

    events = []
    frames = set()
    role = "B1" if arm == "r11" else "B0"
    is_solver = task in ("hle", "frontier")
    num = expected["requests"]
    details = {}
    lengths = Counter()

    def append(row, stream):
        usage = row["usage"]
        n = usage["completion_tokens"]
        need(row["http_status"] == 200 and type(n) is int and n > 1, "usage")
        need(usage["total_tokens"] == n + usage["prompt_tokens"], "usage total")
        a, b, c = (row[k]["monotonic"] for k in ("start", "first_token", "end"))
        need(left <= a < b < c <= right, "request clocks")
        need(stream not in frames, "duplicate frame capture")
        frames.add(stream)
        name = "service/" + stream
        if is_solver:
            need(row["stream_sha256"] == digests[name], "stream manifest")
            verified(name)
        else:
            verify_sse(verified(name), dict(row, id="request"))
        events.append((a, b, c, n))

    if is_solver:
        meta = read("dataset-phase.json")
        need(
            meta["dataset"] == task
            and meta["service_role"] == role
            and meta["stage"] == "solver",
            "phase",
        )
        need(meta["planned"] == num and meta["statuses"] == {"ok": num}, "phase counts")
        left, right = meta["start_monotonic"], meta["end_monotonic"]
        index = read("evaluation/index.json")
        run = read("evaluation/run.json")
        need(
            index["run_sha256"] == digests["service/evaluation/run.json"], "run digest"
        )
        need(run["stage"] == "solver" and run["retries"] == 0, "solver run")
        need(len(run["case_ids"]) == len(index["files"]) == num, "case count")
        details["index_sha256"] = digests["service/evaluation/index.json"]
        details["run_sha256"] = index["run_sha256"]
        cases = set()
        for k, v in index["files"].items():
            key = "evaluation/requests/" + k
            row = read(key)
            need(digests["service/" + key] == v, "index member")
            stamp = row.pop("record_sha256")
            need(
                sha(json.dumps(row, sort_keys=True, ensure_ascii=False).encode())
                == stamp,
                "record",
            )
            need(
                row["status"] == "ok"
                and row["response_reconstructed_from_stream"] is True,
                "status",
            )
            cases.add(row["case_id"])
            lengths[row["finish_reason"]] += 1
            append(row, "transport/" + Path(row["stream_capture"]).name)
        need(cases == set(run["case_ids"]) and len(cases) == num, "cases")
        need(set(lengths).issubset({"length", "stop"}), "finish reasons")
        details["length_stops"] = lengths["length"]
        left = min(t[0] for t in events)
        right = max(t[2] for t in events)
    elif task == "mmlu":
        joint = read("joint.json")
        need(
            joint["total"] == joint["completed"] == num and joint["failed"] == 0,
            "joint",
        )
        left, right = joint["start"]["monotonic"], joint["end"]["monotonic"]
        for i in range(num):
            stem = "case-%03d" % i
            row = read(stem + ".json")
            need(row["index"] == i and row["success"] is True, "index or success")
            append(row, stem + ".sse.jsonl.gz")
    else:
        phase = read(task + "-phase.json")
        left, right = phase["start"]["monotonic"], phase["end"]["monotonic"]
        prefix = "service/service-" + task + "-lane"
        for key in sorted(digests):
            if key.startswith(prefix) and key.endswith(".json"):
                stem = key[len("service/") : -5]
                row = read(stem + ".json")
                need(
                    row["id"] == stem
                    and row["phase"] == task
                    and row["success"] is True,
                    "phase row",
                )
                need(
                    row["usage"]["completion_tokens"] == 256
                    and row["usage"]["prompt_tokens"] == row["input_tokens"],
                    "lengths",
                )
                append(row, stem + ".sse.jsonl.gz")
    need(len(events) == len(frames) == num, "wrong row count")
    need(
        sum(x[3] for x in events) == expected["output_tokens"], "unexpected token count"
    )
    return dict(
        source_seal_sha256=sha(seal),
        stream_check="digest" if is_solver else "first_delta_usage_done",
        duration_seconds=right - left,
        clocks=[[a - left, b - left, c - left, n] for a, b, c, n in sorted(events)],
        **details,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="+", help="e.g. 028/hle=/path/to/solver")
    args = parser.parse_args()
    data = Path(__file__).resolve().parents[2] / "website-publication" / "data"
    public = references(data, json.loads((data / COVERAGE).read_bytes()))
    frozen = json.loads(Path(__file__).with_name("historical-clocks.json").read_bytes())
    need(digest(frozen) == CLOCKS_SHA256, "clock file")
    for stage in args.stage:
        name, sep, path = stage.partition("=")
        need(sep and name in frozen, "unknown workload")
        arm, task = name.split("/", 1)
        _source, expected = public[MODE[arm], task]
        result = inspect(Path(path), name, expected)
        need(result == frozen[name], "clock export")
        print("PASS", name, len(result["clocks"]))


if __name__ == "__main__":
    main()
