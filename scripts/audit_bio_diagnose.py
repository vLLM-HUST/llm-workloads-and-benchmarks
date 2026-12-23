"""Second implementation for frozen R7 evidence. No model, package or device imports."""

from collections import Counter, defaultdict
from hashlib import sha256
import argparse
import csv
import json
import math
from pathlib import Path
import runpy
from statistics import median

# Reuse only the independent scalar output oracles from the prior stage.
scalar = runpy.run_path(str(Path(__file__).with_name("audit_bio_extension.py")))


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(x) for x in p.read_bytes().splitlines()]


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def canonical(obj, ascii=True):
    return sha256(
        json.dumps(
            obj,
            ensure_ascii=ascii,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def q(seq, p):
    return sorted(seq)[(len(seq) * p - 1) // 100] if seq else None


def measurement(c, s, mode, trace, route, start):
    a, b = c["started"], c["ended"]
    x = dict(dispatch=c["dispatched"] - start, executor=a - c["dispatched"])
    final = b
    native = mode == "native"
    if native:
        pos = c["sent"]
        check(
            s["received"] >= a and s["received"] <= pos and b == s["returned"],
            "native call",
        )
        x["invoke"] = pos - a
    else:
        pos = s["received"]
        final = s["responding"]
        check(
            c["sent"] >= a
            and c["headers"] >= max(final, c["sent"])
            and c["headers"] <= b
            and s["closed"] >= final,
            "wire clock",
        )
        x.update(ingress=pos - a, response_read=b - final)
    if trace and c["status"] == 200:
        events = s["events"]
        qtime = events[0][1]
        x["prepare"] = qtime - pos
        finish = events[-1][1]
        if route == "/embed":
            check(
                [v[0] for v in events] == ["queued", "acquired", "released"],
                "missing lock times",
            )
            x.update(lock_wait=events[1][1] - qtime, lock_held=finish - events[1][1])
        else:
            check(
                [v[0] for v in events] == ["queued", "admit", "added", "finished"]
                and len({v[2] for v in events[1:]}) == 1,
                "native event mismatch",
            )
            x.update(
                queue=events[1][1] - qtime,
                admission=events[2][1] - events[1][1],
                engine_residence=finish - events[2][1],
            )
        x["native_return" if native else "response_preparation"] = final - finish
    else:
        check(not s["events"], "unexpected trace")
        x["unresolved"] = final - pos
    check(
        min(x.values()) >= 0 and sum(x.values()) == b - start, "non-additive timeline"
    )
    return x


def verify_device(raw, w, samples, enabled):
    r = w["resources"]
    check(not r["warnings"], "sampling or placement gaps")
    first, last = raw["first"], raw["last"]
    for k in ("nr_periods", "nr_throttled", "throttled_usec", "usage_usec"):
        check(last["cpu"][k] - first["cpu"][k] == r["cgroup"][k], "cgroup drift")
    check(
        r["device"]["count"] == len(samples) and enabled == bool(samples),
        "wrong switch",
    )
    tasks = [first, last] + [s["host"] for s in samples]
    for role, ex in r["processes"].items():
        obs = [h["tasks"][role] for h in tasks if role in h["tasks"]]
        check(
            all(v["pid"] == ex["pid"] and v["affinity"] == ex["requested"] for v in obs)
            and max(v["rss"] for v in obs) == ex["rss_sample_max_bytes"],
            "task binding",
        )
    if samples:
        ds = [s["device"] for s in samples]
        check(
            ds[0]["start_ns"] <= raw["begin"]
            and ds[-1]["end_ns"] >= raw["drained"]
            and all(
                0 < b["start_ns"] - a["start_ns"] <= 1250000000
                for a, b in zip(ds, ds[1:])
            ),
            "coverage",
        )
        check(
            all(v["hbm_rc"] == 0 for v in ds)
            and max(v["hbm_used_mib"] for v in ds) * 1048576
            == r["device"]["hbm_sample_max_bytes"],
            "HBM counter",
        )


def check_observer(groups, result):
    effects = defaultdict(list)
    for i, order in enumerate(("ABDC", "BCAD", "CDBA", "DACB")):
        block = groups[i]
        check("".join(block) == order, "incorrect crossing")
        amounts = {k: v[0] for k, v in block.items()}
        check(result["blocks"][i]["p50_ms"] == amounts, "changed P50")
        if all(v[1] for v in block.values()):
            a, b, c, d = (amounts[k] for k in "ABCD")
            for k, v in dict(
                combined=d / a,
                sampling=c / a,
                trace=b / a,
                interaction=(d / b) / (c / a),
            ).items():
                effects[k].append(v)
    ok = len(effects["combined"]) == 4
    check(ok == result["valid"], "observer attribution")
    if ok:
        for k, v in effects.items():
            check(
                math.isclose(
                    math.prod(v) ** 0.25, result["effects"][k]["geomean"], rel_tol=1e-12
                ),
                "overhead drift",
            )
    else:
        check(not result["effects"], "partial exposure")
    return not ok or math.prod(effects["combined"]) ** 0.25 > 1.05


def audit(root, view, pin, seal):
    plan = read(root / "plan.json")
    d = read(view / "diagnosis.json")
    check(
        digest(root / "seal.json") == d["seal"] == seal
        and canonical(plan) == d["pin"] == pin == read(root / "approval.json")["pin"],
        "wrong trust anchors",
    )
    files = {}
    for f in root.rglob("*"):
        check(not f.is_symlink(), "link")
        if f.is_file() and f != root / "seal.json":
            files[str(f.relative_to(root))] = digest(f)
    check(files == read(root / "seal.json"), "changed evidence")
    oracle = read(root / "oracle.json")
    check(
        canonical(oracle) == plan["oracle"] and d["version"] == plan["source"],
        "identity drift",
    )
    route = plan["route"]
    check(
        plan["limit"] == 8
        and route == d["route"]
        and plan["settings"]["deadline_ms"] == 1500,
        "scope",
    )
    supplemental = plan["settings"].get("profile") == "pressure"
    clients = lines(root / "client.jsonl")
    peer = lines(root / "server.jsonl")
    with (view / "requests.csv").open(encoding="utf-8-sig") as f:
        detail = list(csv.DictReader(f))
    c = {r["id"]: r for r in clients}
    s = {r["id"]: r for r in peer}
    lookup = {r["id"]: r for r in detail}
    check(
        len(c)
        == len(clients)
        == len(lookup)
        == len(detail)
        == (844 if supplemental else 2960)
        and len(s) == len(peer),
        "wrong or duplicate requests",
    )
    samples = defaultdict(list)
    for row in lines(root / "sensors.jsonl"):
        samples[row["index"]].append(row)
    specs = plan["settings"]["windows"]
    check(len(specs) == (12 if supplemental else 53), "schedule")
    cache = {}
    grid = defaultdict(list)
    totals = defaultdict(Counter)
    block = defaultdict(dict)
    prepost = []
    sustained = []
    comparisons = defaultdict(list)
    maxbytes = 0
    warnings = set()
    for i, (raw, spec, w) in enumerate(
        zip(lines(root / "windows.jsonl"), specs, d["windows"], strict=True)
    ):
        check(spec == w["spec"] and raw["index"] == w["index"] == i, "wrong window")
        mode = spec["mode"]
        kind = spec["kind"]
        monitoring = samples.pop(i, [])
        verify_device(raw, w, monitoring, spec["sensors"])
        delays = {item["id"]: item for item in w["late_evidence"]}
        count = (
            spec["rate"] * spec["seconds"]
            if "rate" in spec
            else spec["lanes"] * spec["calls"]
        )
        ms = []
        lags = []
        answers = []
        outcomes = Counter()
        cut = Counter()
        observations = Counter()
        score = Counter(
            planned=count,
            sent=0,
            late=0,
            successful=0,
            benchmark_rejected=0,
            service_rejected=0,
            inflight=0,
            good=0,
        )
        subset = [c[f"w{i:03d}-{k:06d}"] for k in range(count)]
        workers = spec.get("workers", spec.get("lanes", 24))
        if "workers" in spec:
            check(workers == raw["pool_size"], "pool budget")
        exhausted = 0
        missed_proofs = []
        for k in range(count):
            name = f"w{i:03d}-{k:06d}"
            row = c.pop(name)
            record = lookup.pop(name)
            due = raw["begin"] + k * 10**9 // spec["rate"] if "rate" in spec else None
            case = spec.get("only", ("long", "short")[k % 2])
            check(
                row["due"] == due
                and row["case"] == case
                and row["state"] == record["state"],
                "wrong input schedule",
            )
            active = sum(
                v["started"] <= row["dispatched"] < v["ended"] and v["id"] != name
                for v in subset
            )
            saturated = (
                active == workers
                and row["started"] - row["dispatched"] > 50000000
                and due
                and row["sent"] is not None
            )
            exhausted += int(bool(saturated))
            check(
                int(record["in_service_at_dispatch"]) == active
                and record["pool_late"] == str(bool(saturated)),
                "worker saturation",
            )
            if row["state"] == "missed":
                check(
                    row["sent"] is None
                    and name not in s
                    and row["started"] >= raw["end"]
                    and record["observation"] == "driver.missed"
                    and kind in ("delayed_echo", "pressure")
                    and spec["arm"] == "A"
                    and active == workers
                    and row["started"] - row["dispatched"] > 50_000_000
                    and w["status"] == "invalid_load",
                    "false missed",
                )
                missed_proofs.append(
                    dict(
                        id=name,
                        busy=active,
                        wait_ns=row["started"] - row["dispatched"],
                        exhausted=True,
                    )
                )
                observations["driver.missed"] += 1
                continue
            reply = s.pop(name)
            stats = measurement(
                row, reply, mode, spec["trace"], route, due or row["dispatched"]
            )
            check(
                stats
                == {
                    a[:-3]: int(v)
                    for a, v in record.items()
                    if a.endswith("_ns") and a not in ("total_ns", "lag_ns") and v
                },
                "segment mismatch",
            )
            check(sum(stats.values()) == int(record["total_ns"]), "request duration")
            score["sent"] += 1
            lag = row["sent"] - due if due else 0
            if due:
                lags.append(lag / 1e6)
            score["late"] += lag > 50000000
            if lag > 50000000:
                observed = delays.pop(name)
                check(
                    observed["busy"] == active
                    and observed["lag_ns"] == lag
                    and observed["stages_ns"]
                    == dict(
                        dispatch=row["dispatched"] - due,
                        executor=row["started"] - row["dispatched"],
                        submit=row["sent"] - row["started"],
                    ),
                    "late intervals",
                )
                left = [x["host"] for x in monitoring if x["host"]["ns"] <= due]
                right = [
                    x["host"] for x in monitoring if x["host"]["ns"] >= row["sent"]
                ]
                stamp = observed["cgroup_interval"]
                if left and right:
                    a, b = left[-1], right[0]
                    check(
                        stamp
                        == dict(
                            from_ns=a["ns"],
                            to_ns=b["ns"],
                            periods=b["cpu"]["nr_periods"] - a["cpu"]["nr_periods"],
                            throttled=b["cpu"]["nr_throttled"]
                            - a["cpu"]["nr_throttled"],
                        ),
                        "late resource brackets",
                    )
                else:
                    check(stamp is None, "invented resource evidence")
            h = row["response_sha256"]
            origin = "native"
            if mode != "native":
                check(
                    reply["response_sha256"] == h
                    and row["status"] == reply["status"]
                    and row["echo"] == name
                    and reply["input_sha256"]
                    == canonical(oracle["cases"][case]["payload"], False),
                    "wrong wire",
                )
                origin = reply["origin"]
                check(
                    (mode == "limited" and reply["active_before"] >= 8)
                    == (origin == "benchmark"),
                    "wrong limiter attribution",
                )
                if mode != "calibration":
                    maxbytes = max(maxbytes, row["size"])
            unit = (h, case, origin)
            if unit not in cache:
                check(files.get("responses/" + h) == h, "unsealed object")
                body = (root / "responses" / h).read_bytes()
                if mode == "calibration":
                    check(
                        body == b"x" * plan["echo_bytes"] and origin == "echo",
                        "bad loopback",
                    )
                elif row["status"] == 429:
                    check(
                        origin == "benchmark"
                        and json.loads(body) == {"reason": "front_door_limit"},
                        "rejection source",
                    )
                elif route == "/embed":
                    scalar["text_quality"](
                        json.loads(body), oracle["cases"][case]["reference"]
                    )
                else:
                    scalar["original_quality"](json.loads(body), oracle["cases"][case])
                cache[unit] = len(body)
            check(
                cache[unit] == row["size"] and origin == record["origin"],
                "wrong response",
            )
            inside = row["ended"] <= raw["end"]
            score["inflight"] += not inside
            answer = "ok" if row["status"] == 200 else "rejected"
            check(
                answer == row["state"] and row["status"] in (200, 429),
                "unexpected outcome",
            )
            outcomes[answer] += 1
            if inside:
                cut[answer] += 1
            if kind == "delayed_echo":
                check(
                    reply["responding"] - reply["received"] >= 4500000000,
                    "bad echo hold",
                )
            if answer == "ok":
                ns = sum(stats.values())
                ms.append(ns / 1e6)
                score["successful"] += 1
                score["good"] += inside and ns <= 1500000000
                if kind == "sustain":
                    answers.append((k, ns / 1e6))
                if lag > 50000000:
                    label = "driver.pool_saturated" if saturated else "driver.late"
                elif ns <= 1500000000:
                    label = "qualified" if inside else "after_cutoff"
                elif "unresolved" in stats:
                    label = "deadline.unresolved"
                else:
                    parts = [
                        key for key, duration in stats.items() if duration > 1500000000
                    ]
                    label = "deadline." + (parts[0] if len(parts) == 1 else "multiple")
            else:
                score["benchmark_rejected"] += 1
                label = "benchmark.limiter"
            observations[label] += 1
            check(record["observation"] == label, "observation drift")
        check(missed_proofs == w["pressure"]["missed"], "wrong missed arrival evidence")
        check(not delays, "unmatched delay observation")
        published = w["totals"]
        score["unsent"] = count - score["sent"]
        score["valid"] = score["successful"]
        check(
            all(published[k] == v for k, v in score.items())
            and published["p95_ms"] == q(ms, 95)
            and published["after_drain"] == outcomes
            and published["cutoff"] == cut
            and observations == w["attribution"]["counts"],
            "incorrect totals or tail",
        )
        totals[mode].update(score)
        invalid = score["late"] + score["unsent"] > 0
        check(exhausted == w["pressure"]["pool_late"], "unreported saturation")
        if kind in ("pressure", "delayed_echo"):
            comparisons[kind].append(
                (spec["arm"], score["late"], exhausted, score["unsent"])
            )
        if kind in ("pre", "post"):
            prepost.append(not invalid and len(ms) == 120 and q(lags, 99) <= 20)
        if kind == "grid":
            state = (
                "invalid_load"
                if invalid
                else "passed"
                if len(ms) == count and q(ms, 95) <= 1500
                else "target_missed"
            )
            check(state == w["status"], "capacity decision")
            grid[mode, spec["rate"]].append(state)
        if kind == "observer":
            cell = spec["cell"]
            check(
                spec["trace"] == (cell in "BD") and spec["sensors"] == (cell in "CD"),
                "wrong treatment",
            )
            block[spec["block"]][cell] = (median(ms), len(ms) == 12 and not invalid)
        if kind == "sustain":
            for m in range(5):
                observed = q([lat for j, lat in answers if j // 240 == m], 95)
                check(observed == w["slices"][m]["p95_ms"], "minute tail")
                sustained.append(observed)
        if w["status"] != "passed" and (
            kind in ("warm", "isolated", "mixed", "sustain", "recovery")
            or (kind == "grid" and spec["rate"] <= 4)
        ):
            warnings.add("blocked")
    check(
        not c and not s and not lookup and not samples and len(prepost) == 2,
        "unreconciled rows",
    )
    gate = d["decision"]
    calibrated = all(prepost) and maxbytes <= plan["echo_bytes"]
    check(
        calibrated == gate["calibrated"] and maxbytes == d["max_http_bytes"],
        "calibration decision",
    )
    if not calibrated:
        warnings.add("blocked")
    if supplemental:
        for name in ("pressure", "delayed_echo"):
            source = comparisons[name]
            check("".join(k[0] for k in source) == "ABBA", "ABBA")
            for arm, late, full, missed in source:
                if name == "pressure" and (late or missed):
                    warnings.add("review")
                if arm == "A" and name == "delayed_echo":
                    check(full > 0, "negative control missed")
                if arm == "B":
                    check(not full and not missed, "new budget exhausted")
                    if name == "delayed_echo":
                        check(not late, "positive control missed")
                    elif late:
                        warnings.add("review")
        state = (
            "blocked" if "blocked" in warnings else "review" if warnings else "passed"
        )
        check(
            gate["status"] == state
            and gate["capacity"] is None
            and not gate["release_authorized"],
            "supplemental gate",
        )
        return dict(
            passed=True,
            pin=pin,
            seal=seal,
            route=route,
            windows=len(specs),
            requests=len(clients),
            modes=totals,
            comparisons=comparisons,
            decision=state,
            calibration=prepost,
        )
    high = {}
    for mode in ("native", "http"):
        high[mode] = (
            next(
                (k - 1 for k in range(1, 7) if grid[mode, k] != ["passed", "passed"]), 6
            )
            if calibrated
            else None
        )
        check(
            high[mode] == gate["capacity"][mode]["continuous_rps"], "capacity overclaim"
        )
    if check_observer(block, gate["observer"]):
        warnings.add("review")
    spread = (max(sustained) - min(sustained)) / median(sustained)
    if spread > 0.25:
        warnings.add("review")
    state = "blocked" if "blocked" in warnings else "review" if warnings else "passed"
    check(
        not gate["release_authorized"]
        and math.isclose(spread, gate["spread"])
        and gate["status"] == state,
        "verdict",
    )
    return dict(
        passed=True,
        pin=pin,
        seal=seal,
        route=route,
        windows=len(specs),
        requests=len(clients),
        verified_distinct=len(cache),
        modes=totals,
        continuous=high,
        decision=state,
        calibration=prepost,
        spread=spread,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("root", "view"):
        parser.add_argument(arg, type=Path)
    for key in ("pin", "sha256"):
        parser.add_argument("--" + key, required=True)
    opts = parser.parse_args()
    print(json.dumps(audit(opts.root, opts.view, opts.pin, opts.sha256), indent=2))
