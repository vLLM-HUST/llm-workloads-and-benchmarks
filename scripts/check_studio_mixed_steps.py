"""Verify projections with per-request token cursors and decode expiry ticks."""

from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

from vllm_hust_benchmark.studio_decisions import roster
from vllm_hust_benchmark.studio_plan import read, decode, LIMIT, require
from vllm_hust_benchmark.studio_results import digest

PIN = "444d7e2c161ff09d0193817424629f53e70307d3a743bfa933d08a492ee274a1"


def replay(jobs, budget, period, output):
    require(0 < len(jobs) < budget and output > 0 and period > 0)
    expiry = []
    busy = mixed = single = cursor = offset = tick = 0
    while cursor < len(jobs):
        expiry = [end for end in expiry if end >= tick]
        decode_count = len(expiry)
        available = budget - decode_count
        longest = 0
        while cursor < len(jobs) and jobs[cursor][0] <= period * tick and available:
            size = jobs[cursor][1]
            take = min(size - offset, available)
            longest = max(longest, take)
            offset += take
            available -= take
            if offset == size:
                expiry.append(tick + output - 1)
                cursor += 1
                offset = 0
        if decode_count:
            mixed += longest > 1
            single += longest == 1
        busy += int(decode_count > 0 or longest > 0)
        tick += 1
    return [busy + output - 1, mixed, single]


def verify(root, receipt, artifact):
    raw = read(receipt, LIMIT)
    require(sha256(raw).hexdigest() == PIN)
    groups = decode(raw)["conditions"]["default"]["pools"]["throughput"]
    material = read(artifact, LIMIT)
    result = decode(material)
    records = result.pop("records")
    require(
        result
        == dict(
            schema="studio-mixed-steps/1",
            pool_sha256=PIN,
            measured=False,
            columns=["busy", "mixed_multitoken", "mixed_singleton_only"],
        )
        and result["measured"] is False
    )
    counts = Counter()
    for item in groups:
        cid, group = item["config_id"], item["group_sha256"]
        r = records[cid + "/" + group]
        base = root / cid
        meta = read(base / "manifest.json", 131072)
        m = decode(meta)
        work = roster(base, cid, sha256(meta).hexdigest(), group)
        require(work["plan_sha256"] == item["plan_sha256"] == r["plan_sha256"])
        (name,) = [k for k, v in m["files_sha256"].items() if v == group]
        data = read(base / name, LIMIT)
        require(sha256(data).hexdigest() == group and name == r["file"])
        rows = [decode(line) for line in data.splitlines()]
        require(
            len(rows) == item["requests"] == r["requests"]
            and all(row["max_tokens"] == 256 for row in rows)
        )
        seq = digest(
            [[row["arrival_ms"], row["prompt_token_ids"], 256] for row in rows]
        )
        require(seq == r["sequence_sha256"])
        counts[seq] += 1
        arrivals = [(row["arrival_ms"], len(row["prompt_token_ids"])) for row in rows]
        schedules = {"arrival": arrivals}
        if "planned_batch" in rows[0]:
            require(m["schema"] == "studio-parallel-inputs/1" and len(rows) == 64)
            ordered = "_sorted." in name
            source = "FLORES200/" + m["spec"]["split"] + "/" + rows[0]["language"]
            require(source == r["source"] and ordered is r["sorted"])
            waiting, unused, plan, buffered = [], 0, [], []
            for start in (0, 32):
                slot = arrivals[start + 31][0]
                indices = list(range(start, start + 32))
                buffered.extend((slot, arrivals[i][1]) for i in indices)
                if ordered:
                    indices.sort(key=lambda i: (arrivals[i][1], i))
                for j, i in enumerate(indices):
                    width = max(
                        arrivals[k][1] for k in indices[j // 8 * 8 : j // 8 * 8 + 8]
                    )
                    require(
                        rows[i]["planned_batch"]
                        == dict(
                            index=(start + j) // 8,
                            position=j % 8,
                            width=width,
                            ready_ms=slot,
                        )
                    )
                    waiting.append(slot - arrivals[i][0])
                    unused += width - arrivals[i][1]
                    plan.append((slot, arrivals[i][1]))
            require(
                r["unused_positions"] == unused
                and r["mean_wait_ms"] == sum(waiting) / 64
            )
            schedules.update(planned=plan, buffered=buffered)
        else:
            require(
                m["schema"] == "studio-host-pipeline/1"
                and r["source"] == m["spec"]["source"]
            )
        expected = [
            dict(
                budget=b,
                period_ms=p,
                output=o,
                **{k: replay(v, b, p, o) for k, v in schedules.items()},
            )
            for b, p, o in product((256, 4096), (5, 20), (1, 16, 256))
        ]
        require(digest(expected) == digest(r["matrix"]))
    require(
        len(groups) == len(records) == 32
        and all(
            counts[r["sequence_sha256"]] == r["same_sequence_groups"]
            for r in records.values()
        )
    )
    return dict(
        groups=len(records),
        sequences=len(counts),
        plans=len({r["plan_sha256"] for r in records.values()}),
        scenarios=sum(
            len(r["matrix"]) * (3 if "sorted" in r else 1) for r in records.values()
        ),
        sha256=sha256(material).hexdigest(),
        measured=False,
    )


if __name__ == "__main__":
    print(json.dumps(verify(*(Path(x).resolve() for x in sys.argv[1:]))))
