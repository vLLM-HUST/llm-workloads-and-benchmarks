"""Standard-library audit, independent of the scheduler, NumPy and the report engine."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(row) for row in p.read_bytes().splitlines()]


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def fp(x, ascii=True):
    return sha256(
        json.dumps(
            x,
            sort_keys=True,
            ensure_ascii=ascii,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def verify(path, manifest):
    found = {}
    for f in path.rglob("*"):
        check(not f.is_symlink(), "evidence link")
        if f.is_file() and f != path / "seal.json":
            found[str(f.relative_to(path))] = sha(f)
    check(found == manifest, "file set or digest mismatch")


def shape(value, expected):
    if isinstance(expected, list):
        check(type(value) is list and len(value) == len(expected) > 0, "shape")
        for a, b in zip(value, expected, strict=True):
            yield from shape(a, b)
    else:
        check(
            type(value) is float and math.isfinite(value) and math.isfinite(expected),
            "nonfinite output",
        )
        yield value, expected


def vectors(x, y):
    if isinstance(y[0], list):
        for a, b in zip(x, y, strict=True):
            yield from vectors(a, b)
    else:
        yield x, y


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def text_quality(obj, ref):
    check(set(obj) == set(ref["expected"]), "text fields")
    for k, y in ref["expected"].items():
        x = obj[k]
        pairs = list(shape(x, y))
        if k == "temperature":
            check(len(pairs) == 1 and x > 0 and abs(x - y) <= 1e-5, "temperature")
            continue
        check(
            math.fsum((a - b) ** 2 for a, b in pairs)
            <= 0.02**2 * math.fsum(b * b for _, b in pairs),
            "tensor error",
        )
        for u, v in vectors(x, y):
            factor = math.sqrt(dot(u, u) * dot(v, v))
            check(factor > 0 and dot(u, v) / factor >= 0.999, "cosine")
    z = obj["text/embedding"]
    check(all(abs(math.sqrt(dot(vec, vec)) - 1) <= 0.002 for vec in z), "unit norm")
    if "scores" in ref:
        sim = [dot(z[0], vec) for vec in z[1:]]
        check(
            max(range(len(sim)), key=sim.__getitem__) == ref["match"]
            and max(abs(a - b) for a, b in zip(sim, ref["scores"], strict=True))
            <= 0.01,
            "lookup quality",
        )
        return sim


def original_quality(body, spec):
    (item,) = body["outputs"]
    check(
        item["prompt_token_ids"] == spec["payload"]["prompts"][0]
        and item["finish_reason"] == "length"
        and item["token_ids"] == spec["tokens"],
        "generation mismatch",
    )
    for i, values, expected in zip(
        item["token_ids"], item["logprobs"], spec["logprob"], strict=True
    ):
        check(
            type(i) is int and abs(values[str(i)] - expected) <= spec["tolerance"],
            "generation confidence",
        )
    return len(item["token_ids"])


def offline(root, report, version):
    checked = 0
    for t in report["offline"]:
        folder = root / "queue" / t["path"]
        res = read(folder / "result.json")
        check(
            t["source"] == sha(folder / "result.json")
            and t["revision"]
            == res["job"]["revision"]
            == version["base" if t["arm"] == "A" else "candidate"]
            and res["cleanup"] == "confirmed"
            and res["returncode"] == 0
            and t["plan"] == res["plan"],
            "arm or cleanup",
        )
        ev = folder / "evidence"
        verify(ev, res["evidence"])
        task = read(ev / "task.json")
        ref = read(ev / "oracle.json")
        check(fp(task) == ref["task"] and t["task"] == task["name"], "offline identity")
        kind = "offline" if task["name"] == "document_match" else "onboarding"
        registry = root / "contracts"
        check(
            t["plan"] == read(registry / (kind + ".json"))["plan"]
            and task
            == read(registry / ("task.json" if kind == "offline" else "recheck.json"))
            and ref
            == read(
                registry
                / ("oracle.json" if kind == "offline" else "recheck-oracle.json")
            ),
            "registration or oracle",
        )
        case_list = sorted(task["cases"])
        requests = rows(ev / "requests.jsonl")
        check(
            len(requests) == 16 and set(case_list) == {"control", "lookup"},
            "offline scope",
        )
        last = read(ev / "opened.json")["ready"]
        for name in case_list:
            group = [r for r in requests if r["case"] == name]
            check(
                [v["phase"] for v in group]
                == ["first", "warmup", "warmup"] + ["steady"] * 5,
                "phases",
            )
            for row in group:
                check(
                    row["input"] == fp(task["cases"][name])
                    and row["quality"]["passed"]
                    and last <= row["begin"] < row["end"],
                    "request timing",
                )
                last = row["end"]
                p = read(ev / "objects" / (row["id"] + ".json"))
                check(fp(p) == row["id"], "offline response")
                scores = text_quality(p, ref["cases"][name])
                check(
                    row["top1"] == task["cases"][name][1:].index(task["cases"][name][0])
                    and all(
                        abs(a - b) < 1e-10
                        for a, b in zip(row["scores"], scores, strict=True)
                    ),
                    "ranking",
                )
                checked += 1
            observed = (
                median(r["end"] - r["begin"] for r in group if r["phase"] == "steady")
                / 10**6
            )
            check(observed == t["result"]["cases"][name]["p50_ms"], "offline timing")
        check(last <= read(ev / "closed.json")["end"], "closed run")
    check(
        checked == 48 and len({(x["task"], x["arm"]) for x in report["offline"]}) == 3,
        "missing offline arm",
    )
    return checked


def percentile(series, n):
    if not series:
        return None
    return sorted(series)[(len(series) * n - 1) // 100]


def group_metrics(group, duration):
    ok = [x for x in group if x["ok"]]
    passed = [x for x in ok if x["inside"] and x["ms"] <= 1500]
    sent = [x for x in group if x["sent"]]
    p99 = (
        percentile([x["ms"] for x in ok], 99)
        if len(ok) >= 100 and duration >= 30
        else None
    )
    return dict(
        planned=len(group),
        sent=len(sent),
        unsent=len(group) - len(sent),
        after_drain=dict(Counter(x["state"] for x in group)),
        inflight=sum(not x["inside"] for x in sent),
        cutoff_ok=sum(x["inside"] for x in ok),
        cutoff_failed=sum(x["inside"] and not x["ok"] for x in sent),
        valid=len(ok),
        successful=len(ok),
        invalid=0,
        rejected=sum(x["state"] == "rejected" for x in group),
        late=sum(x["lag"] > 50 for x in sent),
        good=len(passed),
        goodput_s=len(passed) / duration,
        units_s=sum(x["units"] for x in passed) / duration,
        starved=sum(x["wait"] >= 1500 for x in ok),
        p95_ms=percentile([x["ms"] for x in ok], 95),
        p99_ms=p99,
        queue_p95_ms=percentile([x["wait"] for x in ok], 95),
        queue_max_ms=max([x["wait"] for x in ok], default=None),
        max_late_ms=max([x["lag"] for x in sent], default=None),
    )


def service(root, route, reported, version):
    base = root / "services" / route[1:]
    plan = read(base / "plan.json")
    verify(base, read(base / "seal.json"))
    fixture = read(base / "oracle.json")
    check(
        sha(base / "seal.json") == reported["seal"]
        and fp(plan) == reported["pin"] == read(base / "approval.json")["pin"]
        and fp(fixture) == plan["oracle"],
        "service authority",
    )
    check(
        route == reported["route"] == plan["route"]
        and plan["source"]
        == dict(scientist=version["candidate"], benchmark=version["capture"]["online"])
        and plan["settings"] == version["scenarios"],
        "service selection",
    )
    check(
        read(base / "after.json")["state"] == "idle"
        and read(base / "exit.json")["code"] == 0,
        "HTTP cleanup",
    )
    server = rows(base / "server.jsonl")
    messages = {r["id"]: r for r in server}
    check(len(messages) == len(server), "duplicate server id")
    out = rows(base / "client.jsonl")
    check(len(out) == len({r["id"] for r in out}), "duplicate client id")
    truth = {}
    calls = 0
    total = Counter()
    specs = version["scenarios"]["windows"]
    check(
        [s["rate"] for s in specs if s["kind"] == "capacity"]
        == [1, 2, 3, 4, 5, 6, 6, 5, 4, 3, 2, 1],
        "rate grid",
    )
    spans = rows(base / "windows.jsonl")
    counts = []
    for i, (spec, t, review) in enumerate(
        zip(specs, spans, reported["windows"], strict=True)
    ):
        rate = spec.get("rate")
        count = rate * spec["seconds"] if rate else spec["lanes"] * spec["calls"]
        duration = (t["end"] - t["begin"]) / 10**9
        check(
            t["index"] == review["index"] == i
            and spec == review["spec"]
            and duration == review["seconds"]
            and (not rate or duration == spec["seconds"]),
            "bad window",
        )
        items = []
        for slot in range(count):
            c = out[calls]
            calls += 1
            name = f"w{i:03d}-{slot:06d}"
            due = t["begin"] + slot * 10**9 // rate if rate else None
            check(c["id"] == name and c["due"] == due, "wrong request or due time")
            key = spec.get("only", "long" if slot % 2 == 0 else "short")
            row = dict(group=key, state=c["state"], ok=False, inside=False, sent=False)
            items.append(row)
            if not c.get("sent"):
                check(
                    c["state"] in ("missed", "unsent") and name not in messages,
                    "unaccounted send",
                )
                continue
            s = messages.pop(name)
            case = fixture["cases"][key]
            check(
                c["case"] == key
                and fp(case["payload"], False) == s["input_sha256"]
                and c["started"] <= c["sent"] <= c["ended"]
                and c["status"] == s["status"]
                and c["echo"] == name,
                "client and server alignment",
            )
            row.update(
                sent=True,
                inside=c["ended"] <= t["end"],
                lag=(c["sent"] - due) / 10**6 if due else 0,
            )
            h = c["response_sha256"]
            check(
                h == s["response_sha256"] and len(h) == 64 and h.isalnum(),
                "wire digest",
            )
            if (key, h) not in truth:
                body = read(base / "responses" / (h + ".json"))
                units = 0
                if c["status"] == 200:
                    if route == "/embed":
                        text_quality(body, case["reference"])
                        units = 1
                    else:
                        units = original_quality(body, case)
                truth[key, h] = (fp(body, False), units)
            payload, units = truth[key, h]
            check(payload == s["body_sha256"], "body vs trace")
            if c["status"] == 200:
                events = s["events"]
                check(
                    c["state"] == "ok"
                    and events[0][0] == "queued"
                    and events[-1][0]
                    == ("finished" if route == "/generate" else "released"),
                    "endpoint event",
                )
                row.update(
                    ok=True,
                    units=units,
                    ms=(c["ended"] - (due or c["started"])) / 10**6,
                    wait=(events[1][1] - events[0][1]) / 10**6,
                )
            else:
                check(
                    c["status"] == 429
                    and s["active_before"] >= 8
                    and c["state"] == "rejected",
                    "unexpected error",
                )
        stats = group_metrics(items, duration)
        check(stats == review["totals"], "window totals")
        for k in {x["group"] for x in items}:
            check(
                group_metrics([x for x in items if x["group"] == k], duration)
                == review["groups"][k],
                "stratum mismatch",
            )
        if spec["kind"] == "sustain":
            check(
                duration == 300
                and [group_metrics(items[n : n + 240], 60) for n in range(0, 1200, 240)]
                == review["slices"],
                "sustain accounting",
            )
        if spec["kind"] == "capacity":
            state = (
                "invalid_load"
                if stats["late"] or stats["unsent"]
                else "passed"
                if stats["valid"] == count and stats["p95_ms"] <= 1500
                else "target_missed"
            )
            counts.append((rate, state))
            check(review["status"] == state, "grid state")
        total.update({k: stats[k] for k in reported["totals"]})
    grid = {}
    for i in range(1, 7):
        states = {s for r, s in counts if r == i}
        grid[str(i)] = (
            "invalid_load"
            if "invalid_load" in states
            else "target_missed"
            if "target_missed" in states
            else "passed"
        )
    high = next((i - 1 for i in range(1, 7) if grid[str(i)] != "passed"), 6)
    check(
        not messages
        and calls == len(out)
        and reported["totals"] == dict(total)
        and reported["grid"] == grid
        and high == reported["highest_contiguous_rps"],
        "unaccounted messages or capacity",
    )
    return dict(total=total, grid=grid, continuous=high, windows=len(spans))


def audit(root, report, pin):
    inputs = read(root / "inputs.json")
    check(sha(root / "inputs.json") == pin == report["inputs"], "inventory")
    verify(root / "queue", inputs["queue"])
    verify(root / "contracts", inputs["contracts"])
    version = read(root / "contracts/version.json")
    check(
        inputs["version"] == sha(root / "contracts/version.json")
        and report["version"] == version["candidate"],
        "promise",
    )
    c = root / "contracts"
    for k, h in version["priors"].items():
        check(sha(c / k) == h, "wrong prior: " + k)
    check(
        read(c / "coverage-A.json") == read(c / "coverage-B.json"),
        "unreviewed inventory diff",
    )
    for route in ("embed", "generate"):
        d = root / "services" / route
        route_pin = read(c / (route + "-pin.json"))["pin"]
        check(
            inputs["services"]["/" + route]
            == dict(pin=route_pin, sha256=sha(d / "seal.json"))
            and read(c / (route + "-plan.json")) == read(d / "plan.json")
            and route_pin == fp(read(d / "plan.json")),
            "deployment",
        )
        cases = read(d / "oracle.json")["cases"]
        for name in ("long", "short"):
            if route == "embed":
                check(
                    cases[name]["reference"] == read(c / "oracle.json")["cases"][name]
                    and cases[name]["payload"]["texts"]
                    == read(c / "task.json")["http"][name],
                    "HTTP text reference",
                )
            else:
                check(
                    cases[name]
                    == read(c / "generation-fixture.json")["cases"][
                        "progen_greedy_" + name
                    ]
                    | dict(route="/generate"),
                    "original fixture",
                )
    source = read(root / "contracts/coverage-B.json")
    ids = {c["id"]: c["status"] for m in source["audited_models"] for c in m["tasks"]}
    check(
        len(ids) == len(report["coverage"]["rows"]) == 74
        and ids == {x["task"]: x["status"] for x in report["coverage"]["rows"]}
        and not any(x["active"] for x in report["coverage"]["rows"]),
        "history overclaim",
    )
    calls = offline(root, report, version)
    online = {
        r: service(root, r, report["services"][r], version)
        for r in ("/generate", "/embed")
    }
    check(
        len(report["registrations"]) == 5
        and all(r["downstream"] == "unknown" for r in report["registrations"]),
        "scope overclaim",
    )
    decision = report["decision"]
    for route, item in report["services"].items():
        segments = next(
            w["slices"] for w in item["windows"] if w["spec"]["kind"] == "sustain"
        )
        values = sorted(x["p95_ms"] for x in segments)
        ratio = (values[-1] - values[0]) / values[2]
        check(
            ratio == item["spread"]
            and (ratio > 0.25) == ("sustain.unstable" in item["reasons"]),
            "stability",
        )
        for point, state in item["grid"].items():
            checks = [
                x
                for x in decision["checks"]
                if x["service"]["route"] == route and x["rate"] == int(point)
            ]
            check(
                len(checks) == 1
                and checks[0]["status"] == state
                and checks[0]["required"] == (int(point) <= 4),
                "wrong target",
            )
        check(
            all(
                any(i["key"] == route and i["code"] == tag for i in decision["issues"])
                for tag in item["reasons"]
            ),
            "lost gate reason",
        )
    check(
        read(root / "contracts/first.json")["candidate"]["release"]
        == decision["release"]
        == "blocked"
        and not decision["release_authorized"]
        and not decision["confirmed_gain"],
        "release overclaim",
    )
    return dict(
        passed=True,
        inventory=pin,
        history=Counter(ids.values()),
        offline=calls,
        services=online,
        release=decision["release"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    print(json.dumps(audit(a.root, read(a.report), a.sha256), indent=2))
