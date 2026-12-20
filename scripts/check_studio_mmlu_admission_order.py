"""Audit runtime recompute admissions and bound possible client joins by length multiplicity."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import sys
import tarfile

from check_studio_mmlu_request_times import BASE, extract, check
from check_studio_mmlu_switches import audit


def reconcile(policies, admissions, lengths, lo, hi):
    n = len(lengths)
    check(len(policies) == len(admissions) == n and n > 0)
    for records in (policies, admissions):
        check(
            len({r["request_id"] for r in records}) == n
            and all(r["request_id"] for r in records)
        )
        check(
            all(
                type(r["prompt_tokens"]) is int and r["prompt_tokens"] > 0
                for r in records
            )
        )
        check(Counter(r["prompt_tokens"] for r in records) == Counter(lengths))
    by_salt = {
        sha256(r["runtime_cache_salt"].encode()).hexdigest(): r for r in policies
    }
    check(len(by_salt) == n and len({r["timestamp_s"] for r in admissions}) == n)
    ordered = []
    for event in sorted(admissions, key=lambda r: r["timestamp_s"]):
        check(
            event["event"] == "school028_request_salt_admitted"
            and event["cache_salt_sha256"] in by_salt
        )
        policy = by_salt.pop(event["cache_salt_sha256"])
        check(
            policy["prompt_tokens"] == event["prompt_tokens"]
            and policy["request_id"] in event["request_id"]
        )
        check(policy["decision"] == policy["runtime_effective_decision"] == "recompute")
        check(
            policy["runtime_cache_salt"].startswith("kvmat:recompute:")
            and policy["output_tokens"] == 256
        )
        check(policy["reused_tokens"] == policy["reusable_prefix_tokens"] == 0)
        check(lo <= policy["timestamp_s"] <= event["timestamp_s"] <= hi)
        ordered.append(event["prompt_tokens"])
    check(not by_salt)
    return ordered


def indices(lengths):
    values = defaultdict(list)
    for i, n in enumerate(lengths):
        values[n].append(i)
    return values


def bounds(lengths, off, on, changes):
    clients = indices(lengths)
    check(
        len(changes) == len(lengths) and Counter(off) == Counter(on) == Counter(lengths)
    )
    a, b = indices(off), indices(on)
    result = {
        k: [0, 0]
        for k in (
            "later",
            "same",
            "earlier",
            "later_slower",
            "earlier_faster",
            "opposite",
        )
    }
    for length, positions in clients.items():
        check(len(positions) <= 2)
        possibilities = []
        for left, right in product(permutations(a[length]), permutations(b[length])):
            cell = Counter()
            for i, x, y in zip(positions, left, right, strict=True):
                cell["later" if y > x else "earlier" if y < x else "same"] += 1
                cell["later_slower"] += y > x and changes[i] > 0
                cell["earlier_faster"] += y < x and changes[i] < 0
                cell["opposite"] += (y - x) * changes[i] < 0
            possibilities.append(cell)
        for key, limits in result.items():
            limits[0] += min(c[key] for c in possibilities)
            limits[1] += max(c[key] for c in possibilities)
    return result


def export(root):
    data = extract(root)
    ref = audit(root)
    results = {}
    for name, study in ref["studies"].items():
        results[name] = []
        for pair in study["pairs"]:
            seq = []
            times = []
            for side in ("off", "on"):
                run = pair[side]["run"]
                path = root / (BASE + name + "-school028") / (run + "-evidence.tar.gz")
                check(sha256(path.read_bytes()).hexdigest() == pair[side]["archive"])
                with tarfile.open(path) as archive:

                    def read(file):
                        (member,) = [m for m in archive if m.name == run + "/" + file]
                        check(member.isfile() and member.size < 2**21)
                        return archive.extractfile(member).read()

                    receipt = json.loads(read("receipt.json"))
                    p, e = [
                        list(
                            map(
                                json.loads, read("kvmat-" + key + ".jsonl").splitlines()
                            )
                        )
                        for key in ("policy", "engine")
                    ]
                lengths = [r[0] for r in data["runs"][run]]
                times.append([r[1] for r in data["runs"][run]])
                seq.append(
                    reconcile(
                        p,
                        e,
                        lengths,
                        receipt["bench_started_wall"],
                        receipt["bench_ended_wall"],
                    )
                )
            changes = [y - x for x, y in zip(*times, strict=True)]
            results[name].append(
                dict(orders=seq, changes=changes, bounds=bounds(lengths, *seq, changes))
            )
    return dict(lengths=lengths, results=results, input_sha256=data["input_sha256"])


if __name__ == "__main__":
    print(json.dumps(export(Path(sys.argv[1])), sort_keys=True, separators=(",", ":")))
