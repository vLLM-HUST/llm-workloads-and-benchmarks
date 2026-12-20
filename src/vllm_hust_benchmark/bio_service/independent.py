"""Additional stdlib-only cross-check of a sealed service capacity report.

Run by path with python -I -S, optionally with a separately trusted seal SHA.
No benchmark, Scientist or model imports. Do not run untrusted packaged code.
"""

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys


def check(condition):
    if not condition:
        raise ValueError("Independent service ledger mismatch")


def sha(file):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def lines(file):
    return [json.loads(x) for x in file.read_bytes().splitlines()]


def verify(folder, expected=None):
    seal = sha(folder / "seal.json")
    check(not expected or expected == seal)
    contents = {}
    for file in folder.rglob("*"):
        check(not file.is_symlink())
        if file.is_file() and file != folder / "seal.json":
            contents[file.relative_to(folder).as_posix()] = sha(file)
    check(contents == read(folder / "seal.json"))
    report = read(folder / "report.json")
    plan = read(folder / "plan.json")
    check(plan["mode"] == report["mode"] == "capacity")
    cases = read(folder / "oracle.json")["cases"]
    clients = lines(folder / "client.jsonl")
    servers = lines(folder / "server.jsonl")
    missing = (
        lines(folder / "missed.jsonl") if (folder / "missed.jsonl").exists() else []
    )
    seen = {r["id"]: r for r in servers}
    check(
        len(seen) == len(clients) == len(servers) == len(set(c["id"] for c in clients))
    )
    sent = qual = 0
    for request in clients:
        server = seen[request["id"]]
        if request["state"] != "ok":
            continue
        check(
            request["echo"] == server["id"]
            and server["status"] == request["status"] == 200
        )
        item = cases[request["case"]]
        (output,) = request["body"]["outputs"]
        check(item["tokens"] == output["token_ids"])
        for t, vals, ref in zip(
            output["token_ids"], output["logprobs"], item["logprob"], strict=True
        ):
            check(abs(vals[str(t)] - ref) <= item["tolerance"])
        qual += 1
    windows = lines(folder / "windows.jsonl")
    for i, (w, grid, res) in enumerate(
        zip(windows, plan["schedule"]["windows"], report["curve"], strict=True)
    ):
        prefix = f"w{i:03d}-"
        requests = [r for r in clients if r["id"].startswith(prefix)]
        missed = sum(r["id"].startswith(prefix) for r in missing)
        expected_count = (
            grid["lanes"] * grid["calls"]
            if "lanes" in grid
            else grid["seconds"] * grid["rate"]
        )
        check(len(requests) + missed == expected_count == res["planned"])
        end = w["end"]
        seconds = (end - w["begin"]) * 1e-9
        timely = completed = work = 0
        finished = Counter()
        delays = []
        for row in requests:
            if row["sent"] > end:
                missed += 1
            elif row["ended"] > end:
                finished["inflight"] += 1
            else:
                finished[row["state"]] += 1
            if row["state"] == "ok":
                elapsed = row["ended"] - (
                    row["due"] if "rate" in grid else row["started"]
                )
                delays.append(elapsed / 1000000)
                if row["ended"] <= end:
                    completed += 1
                    work += len(row["body"]["outputs"][0]["token_ids"])
                    timely += int(elapsed <= plan["schedule"]["slo_ms"] * 1000000)
        check(sum(finished.values()) == res["sent"] == expected_count - missed)
        if missed:
            finished["unsent"] = missed
        check(
            finished == res["at_cutoff"]
            and Counter(r["state"] for r in requests) == res["after_drain"]
        )
        check(timely == res["good"] and completed == res["successes"])
        for rate, amount in (
            ("jobs_s", completed),
            ("tokens_s", work),
            ("goodput_s", timely),
        ):
            check(math.isclose(res[rate] * seconds, amount, abs_tol=1e-9))
        for p in (50, 90, 95, 99):
            n = len(delays)
            allowed = n > 0 and (p != 99 or (seconds >= 30 and n >= 100))
            target = sorted(delays)[(p * n - 1) // 100] if allowed else None
            check(res["latency_ms"][str(p)] == target)
        sent += len(requests)
    check(
        sent == len(clients) == report["totals"]["sent"]
        and qual == report["totals"]["checked"]
    )
    return dict(
        passed=True, seal=seal, windows=len(windows), requests=sent, checked=qual
    )


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1]), *sys.argv[2:]), indent=2))
