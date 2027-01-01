from pathlib import Path as P
import collections
import hashlib
import json
import math
import sys


def read(p):
    return json.loads(P(p).read_bytes())


def sha(p):
    return hashlib.sha256(P(p).read_bytes()).hexdigest()


def summary(k):
    clock = read(k + "-clock.json")
    assert clock["code"] == 0
    raw = sorted(P("raw").glob(k + "-*.json"))
    assert raw
    z = read(k + "_result.json")
    records = [read(p) for p in raw]
    records.sort(key=lambda x: x["start"])
    assert len({r["label"] for r in records}) == len(raw)
    assert all(
        r["model"] == clock["model"] and r["http"] == 200 and r["done"] for r in records
    )
    before, after = clock["before"], clock["after"]
    server = [
        int(after[n] - before[n])
        for n in ["vllm:prompt_tokens_total", "vllm:generation_tokens_total"]
    ]
    client = [sum(r[n] for r in records) for n in ["inputs", "outputs"]]
    print(
        k,
        len(raw),
        "tokens",
        server,
        client,
        "reasons",
        dict(collections.Counter(r["reason"] for r in records)),
    )
    assert server == client
    ids = {r["label"] for r in records}
    extra = {}
    if k == "react":
        assert z["summary"]["planned"] == z["summary"]["labelled"] == 100
        assert {c["label"] for r in z["rows"] for c in r["calls"]} == ids
        rows = [
            [
                r["index"],
                len(r["calls"]),
                len(r["selected"]),
                r["hits"],
                int(r["status"] == "completed"),
                int(r["em"]),
                r["f1"],
            ]
            for r in z["rows"]
        ]
        planned = 100
        completed = sum(a[4] for a in rows)
        counts = dict(
            retrievals=sum(r[2] for r in rows),
            hits=sum(r[3] for r in rows),
            questions_with_hit=sum(r[3] > 0 for r in rows),
            em=sum(r[5] for r in rows),
            hit_em=sum(r[5] for r in rows if r[3]),
        )
        scores = dict(em=counts["em"] / 100, f1=math.fsum(r[6] for r in rows) / 100)
        assert (
            math.isclose(scores["f1"], z["summary"]["f1"])
            and counts["em"] == z["summary"]["em_count"]
        )
        extra.update(termination=z["summary"]["status"])
    elif k == "tool":
        assert {c["label"] for r in z["items"] for c in r["steps"]} == ids
        rows = [
            [
                r["id"],
                r["tool_steps"],
                r["name_hits"],
                r["exact_hits"],
                r["finish_with_answer"],
                r["trajectory_and_finish"],
                int(r["requests"] == r["ok"]),
            ]
            for r in z["items"]
        ]
        planned = 3
        completed = sum(a[-1] for a in rows)
        counts = {
            key: z["summary"][key]
            for key in (
                "tool_steps",
                "name_hits",
                "exact_hits",
                "finish_with_answer",
                "trajectory_and_finish",
            )
        }
        scores = {"call_match": counts["exact_hits"] / counts["tool_steps"]}
        extra.update(
            termination=dict(
                collections.Counter(t["status"] for q in z["items"] for t in q["steps"])
            )
        )
    elif k == "syfi":
        assert {r["label"] for r in z} == ids
        rows = [
            [
                r["session"],
                r["idx"],
                r["prefix"],
                r["append"],
                r["output"],
                r["wait_ms"],
                int(r["ok"]),
            ]
            for r in z
        ]
        assert all(
            r["inputs"] == s[2] + s[3] and r["outputs"] == s[4] == len(r["token_ids"])
            for r, s in zip(records, rows, strict=True)
        )
        planned = 3
        completed = sum(all(r[-1] for r in rows if r[0] == i) for i in ("0", "1", "10"))
        counts = dict(
            sessions=3,
            rounds=len(rows),
            matched=sum(r[6] for r in rows),
            output_tokens=sum(r[4] for r in rows),
            tool_wait_ms=sum(r[5] for r in rows),
        )
        scores = dict(round_match=counts["matched"] / 20)
    elif k == "vision":
        pairs = read("visual_pair.json")
        assert {r["label"] for r in z["rows"]} == ids
        rows = []
        for r, t in zip(z["rows"], pairs, strict=True):
            a = r["comparison"]
            assert r["position"] == t["position"]
            rows.append(
                [
                    r["position"],
                    int(r["ok"]),
                    a["answer_chars"],
                    a["reference_chars"],
                    a["overlap_chars"],
                    int(a["normalized_exact"]),
                    t["forward"],
                    t["reverse"],
                ]
            )
        planned = 3
        completed = sum(r[1] for r in rows)
        votes = collections.Counter(
            a[6] if a[6] == a[7] and a[6] in ["model", "archive", "tie"] else "unstable"
            for a in rows
        )
        counts = dict(
            exact=sum(a[5] for a in rows),
            **{k: votes[k] for k in ["model", "archive", "tie", "unstable"]},
        )
        scores = {"char_f1": z["summary"]["macro_char_f1"]}
        extra.update(pair_sha256=sha("visual_pair.json"))
    elif k == "tau":
        rows = [[r["id"], r["reason"], int(r["reward"]), r["steps"]] for r in z["rows"]]
        assert all(r["reward"] in [0, 1] for r in z["rows"]) and set(
            read("tau_ids.json")
        ) == {r[0] for r in rows}
        planned = 6
        completed = len(rows)
        n = sum(r["label"].startswith("tau-user-") for r in records)
        assert 0 < n < len(records)
        counts = dict(
            reward=sum(r[2] for r in rows),
            user_stop=sum(r[1] == "user_stop" for r in rows),
            simulator_calls=n,
        )
        scores = dict(reward=counts["reward"] / 6)
        extra.update(
            simulator_calls=n,
            official_sha256=z["sha256"],
            simulator_tokens=[
                [r["inputs"], r["outputs"]]
                for r in records
                if r["label"].startswith("tau-user-")
            ],
        )
        records = [r for r in records if r["label"].startswith("tau-agent-")]
        assert n + len(records) == len(raw)
    else:
        raise ValueError(k)
    start = records[0]["start"]
    requests = [
        [
            (r["start"] - start) / 1e9,
            (r["first"] - start) / 1e9 if r["ok"] else None,
            (r["end"] - start) / 1e9,
            r["inputs"],
            r["outputs"],
            int(r["ok"]),
        ]
        for r in records
    ]
    success = [r for r in requests if r[-1]]
    secs = max(i[2] for i in requests)
    n = len(success)
    t = [(r[2] - r[1]) / (r[4] - 1) for r in success if r[4] >= 2]
    metrics = [
        n / secs,
        sum(r[4] for r in success) / secs,
        sum(r[3] + r[4] for r in success) / secs,
        math.fsum(r[1] - r[0] for r in success) * 1000 / n,
        math.fsum(t) * 1000 / len(t),
        100 * n / len(requests),
    ]
    print(k, planned, completed, counts, scores, [round(x, 3) for x in metrics])
    d = dict(
        status="measured",
        planned=planned,
        completed=completed,
        calls=len(records),
        success=n,
        sha256=sha(k + "_result.json"),
        counts=counts,
        scores=scores,
        task_rows=rows,
        requests=requests,
        metrics=metrics,
        begin=clock["start"],
        end=clock["end"],
        client_sha256=clock["script"],
        server_tokens=server,
        stream_manifest_sha256=hashlib.sha256(
            "".join(sha(p) + "  " + p.name + "\n" for p in raw).encode()
        ).hexdigest(),
        **extra,
    )
    return d


out = {}
for key in sys.argv[2:]:
    out[key] = summary(key)
p = P(sys.argv[1] + ".json")
b = (json.dumps(out, ensure_ascii=False, sort_keys=True) + "\n").encode()
if p.is_file():
    assert p.read_bytes() == b
else:
    p.write_bytes(b)
print("verified", p, len(b), sha(p))
