"""Independent standard-library reconciliation of a trusted R5 ledger and queue."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

NS = 10**9


def expect(condition, label):
    if not condition:
        raise ValueError(label)


def load(p):
    return json.loads(p.read_bytes())


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def fp(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def volume(path):
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def verify_measurement(p, rec, proc):
    raw = p / "start-000"
    terminal = load(raw / "terminal.json")
    request = load(raw / "request.json")
    start = load(raw / "start.json")
    pid = load(raw / "pid.json")
    expect(
        start["driver_pid"] == proc["pid"]
        and start["id"] == terminal["id"] == request["id"]
        and start["request"] == fp(request),
        "unbound process",
    )
    expect(
        start["revision"] == rec["job"]["revision"]
        and request["token"] == rec["token"],
        "arm identity",
    )
    expect(
        start["status"] == terminal["status"] == "passed"
        and start["video_loaded"] is False,
        "invalid start",
    )
    expect([pid["pid"], pid["ticks"]] == rec["details"]["worker"], "worker identity")
    expect([e["key"] for e in start["items"]] == rec["job"]["items"], "selection drift")
    total = 0
    for item, m in zip(start["items"], rec["details"]["items"], strict=True):
        events = item["events"]
        full = rec["job"]["kind"] == "full"
        expect(
            [e["phase"] for e in events]
            == ["first", "warmup", "warmup"] + ["steady"] * (5 if full else 10),
            "phase mismatch",
        )
        clocks = []
        t = start["ready"]
        for e in events:
            a, b, c, d = [e[k] for k in ("begin", "ready", "done", "end")]
            expect(
                t <= a <= b < c <= d <= start["end"] and e["trace"] == {},
                "inconsistent request clocks",
            )
            t = d
            tests = item["checks"][e["output"]]
            expect(
                tests
                and all(
                    x["passed"]
                    and (
                        x["value"] <= x["threshold"]
                        if x["direction"] == "maximum"
                        else x["value"] >= x["threshold"]
                    )
                    for x in tests
                ),
                "recorded gate failure",
            )
            total += 1
            if e["phase"] == "steady":
                clocks.append((a, d) if full else (b, c))
        value = statistics.median(y - x for x, y in clocks) / 10**6
        expect(
            abs(value - m["p50_ms"]) < 1e-9
            and abs(
                m["technical_jobs_s"]
                - NS * len(clocks) / (clocks[-1][1] - clocks[0][0])
            )
            < 1e-9,
            "incorrect time denominator",
        )
    return total


def reconcile(q, ledger, pin):
    expect(sha(ledger) == pin, "ledger digest")
    doc = load(ledger)
    now = doc["at_ns"]
    expect(
        doc["schema"] == "bio.continuous.ledger.v1" and not doc["release_evidence"],
        "ledger schema",
    )
    items = {(row["plan"], row["index"]): row for row in doc["slots"]}
    expect(len(items) == len(doc["slots"]), "duplicate ledger row")
    sums = Counter()
    signals = Counter()
    calls = scheduled = cpu = 0
    grades = set()
    for root in sorted((q / "raw").iterdir()):
        name = root.name
        plan = load(root / "plan.json")
        spec = plan["spec"]
        expect(
            name == fp(plan) and load(root / "registered.json")["plan"] == name,
            "registration digest",
        )
        approved = q / "approvals" / (name + ".json")
        journal = [load(p) for p in sorted((root / "events").glob("*.json"))]
        signals.update(e["event"] for e in journal)
        expect(len(plan["slots"]) == spec["slots"], "calendar count")
        for i, slot in enumerate(plan["slots"]):
            row = items.pop((name, i))
            due = spec["start_ns"] + i * spec["interval_s"] * NS
            names = spec["rotation"][i % len(spec["rotation"])]
            jobs = slot["jobs"]
            expect(
                row["due_ns"] == slot["due_ns"] == due
                and row["groups"] == [j["name"] for j in jobs] == names,
                "calendar mismatch",
            )
            if due > now:
                expect(row["state"] == "pending", "future results")
                continue
            slotpath = root / f"slot-{i:05d}"
            collected = set()
            valid = set()
            states = []
            queue = wall = card = unknown = procs = 0
            auto_device = auto_cpu = False
            expired = False
            history = [e for e in journal if e.get("index") == i]
            runs = sorted(slotpath.glob("run-*"))
            expect(
                row["scheduled_device"] == any(job["device"] for job in jobs),
                "calendar device drift",
            )
            sums["scheduled_device_slots"] += int(any(job["device"] for job in jobs))
            expect(
                len(runs) == sum(e["event"] == "trigger" for e in history),
                "orphan trigger",
            )
            for j, d in enumerate(runs):
                trigger = load(d / "trigger.json")
                expect(
                    trigger in history
                    and trigger["utc_ns"] >= due
                    and trigger["run"] == j
                    and trigger["plan"] == name,
                    "trigger identity",
                )
                proof = load(approved)
                expect(
                    proof["plan"] == name
                    and proof["binding"] == fp(plan["binding"])
                    and proof["commit"] == plan["binding"]["benchmark"]
                    and proof["approved_ns"] <= trigger["utc_ns"]
                    and sha(approved) == trigger["approval"],
                    "unapproved run",
                )
                scheduler = trigger["origin"] == "scheduler"
                if scheduler:
                    expect(
                        any(
                            e["event"] == "scheduler_started"
                            and e["actor"] == trigger["actor"]
                            and e["utc_ns"] <= trigger["utc_ns"]
                            for e in journal
                        ),
                        "scheduler identity",
                    )
                result_file = d / "receipt.json"
                if not result_file.exists():
                    raise ValueError("No terminal receipt for independent cost audit")
                rec = load(result_file)
                expect(
                    any(
                        e["event"] == "finished"
                        and e["run"] == j
                        and e["digest"] == sha(result_file)
                        for e in history
                    ),
                    "missing commit",
                )
                expect(
                    (rec["plan"], rec["index"], rec["run"]) == (name, i, j)
                    and rec["triggered_ns"]
                    == trigger["utc_ns"]
                    <= rec["ended_ns"]
                    <= now
                    and rec["tier"] == spec["tier"]
                    and not rec["release_evidence"],
                    "slot timing",
                )
                wall += rec["ended_ns"] - rec["triggered_ns"]
                states.append(rec["passed"])
                expect(
                    rec["passed"] == all(r["status"] == "passed" for r in rec["jobs"]),
                    "wrong slot status",
                )
                for job, ref in zip(jobs, rec["jobs"], strict=True):
                    ident = ref["token"]
                    group = slotpath / f"run-{ref['run']:04d}" / ("group-" + ident)
                    result = load(group / "result.json")
                    expect(
                        sha(group / "result.json") == ref["digest"]
                        and result["status"] == ref["status"]
                        and result["job"] == job
                        and ref["name"] == job["name"],
                        "result mismatch",
                    )
                    expect(
                        any(e["event"] == "group" and e["ref"] == ref for e in history),
                        "unregistered group",
                    )
                    if ref["run"] != j:
                        expect(
                            ref["run"] < j
                            and ident in grades
                            and ref["status"] == "passed",
                            "invalid recovery",
                        )
                        signals["reused"] += 1
                        continue
                    ev = group / "evidence"
                    expect(
                        result["evidence"]
                        == {
                            str(f.relative_to(ev)): sha(f)
                            for f in ev.rglob("*")
                            if f.is_file() and f != ev / "seal.json"
                        },
                        "evidence drift",
                    )
                    expect(
                        result["plan"] == name
                        and result["index"] == i
                        and result["token"] == ident,
                        "job identity",
                    )
                    queue += (
                        result.get("started_ns", result["ended_ns"])
                        - result["queued_ns"]
                    )
                    expect(
                        result["queued_ns"]
                        <= result.get("started_ns", result["ended_ns"])
                        <= result["ended_ns"]
                        <= rec["ended_ns"],
                        "job clock",
                    )
                    intended = dict(
                        plan=name,
                        index=i,
                        job=job,
                        token=ident,
                        queued_ns=result["queued_ns"],
                        cleanup="not_acquired",
                        status="blocked",
                    )
                    expect(load(group / "intent.json") == intended, "intent content")
                    if "intent" in result:
                        expect(
                            sha(group / "intent.json") == result["intent"],
                            "intent digest",
                        )
                    if (ev / "process.json").exists():
                        procs += 1
                        proc = load(ev / "process.json")
                        beats = [
                            json.loads(line)
                            for line in (ev / "heartbeat.jsonl")
                            .read_text()
                            .splitlines()
                        ]
                        expect(
                            proc["parent"] == trigger["actor"]["pid"]
                            and beats
                            and all(
                                m["pid"] == proc["pid"]
                                and m["lease"] == (ident if job["device"] else None)
                                for m in beats
                            ),
                            "process or heartbeat mismatch",
                        )
                        auto_device |= scheduler and job["device"]
                        auto_cpu |= scheduler and not job["device"]
                    if "lease_ns" in result:
                        if result["cleanup"] == "confirmed":
                            expect(
                                load(ev / "idle-before.json")["state"]
                                == load(ev / "idle-after.json")["state"]
                                == "idle",
                                "cleanup proof",
                            )
                            card += result["release_ns"] - result["lease_ns"]
                        else:
                            unknown += 1
                    if result["status"] != "passed":
                        continue
                    expect(
                        job["name"] not in collected
                        and ident not in grades
                        and result["returncode"] == 0,
                        "double credit",
                    )
                    collected.add(job["name"])
                    grades.add(ident)
                    if now - result["ended_ns"] <= spec["fresh_s"] * NS:
                        valid.add(job["name"])
                    else:
                        expired = True
                    if job["kind"] in ("representative", "full"):
                        calls += verify_measurement(ev, result, proc)
                    elif job["kind"] == "history":
                        expect(
                            load(ev / "command.log") == result["details"]
                            and result["details"]["numeric_replay"] is True,
                            "archive",
                        )
                    elif job["kind"] == "matrix":
                        expect(
                            load(ev / "matrix/receipt.json") == result["details"]
                            and all(
                                c["exit_code"] == 0 for c in result["details"]["checks"]
                            ),
                            "matrix",
                        )
            missed = (slotpath / "missed.json").exists() or (
                not runs and now > due + spec["grace_s"] * NS
            )
            required = sum(len(t["items"]) for t in jobs)
            comparable = sum(len(t["items"]) for t in jobs if t["name"] in valid)
            missing = sum(len(t["items"]) for t in jobs if t["name"] not in collected)
            expect(
                sum(states) <= 1
                and row["automatic_device"] == auto_device
                and row["automatic_cpu"] == auto_cpu,
                "duplicate score or misclassified trigger",
            )
            values = dict(
                queue_ns=queue,
                wall_ns=wall,
                known_card_ns=card,
                unknown_card_windows=unknown,
                storage_bytes=volume(slotpath),
                attempts=len(runs),
                required=required,
                comparable=comparable,
                missing=missing,
                first=bool(states and states[0] and not missed),
                final=bool(states and states[-1]),
                missed=missed,
                expired=expired,
                processes=procs,
            )
            expect(
                all(row[k] == v for k, v in values.items()), f"ledger drift {name} {i}"
            )
            sums.update(values)
            scheduled += 1
            cpu += int(auto_cpu)
            sums["automatic_device_slots"] += int(auto_device)
    expect(
        volume(q / "approvals") + volume(q / "baselines") == doc["control_bytes"],
        "control volume",
    )
    expect(
        sum(sums[k] for k in ["comparable", "missing"]) <= sums["required"],
        "invalid scope",
    )
    expect(not items and volume(q / "raw") == doc["raw_bytes"], "unaccounted storage")
    sums["first_passed"] = sums.pop("first", 0)
    sums["passed"] = sums.pop("final", 0)
    sums.update(dict(scheduled=scheduled, automatic_cpu_slots=cpu))
    keys = "scheduled first_passed passed required comparable missing missed expired scheduled_device_slots automatic_device_slots automatic_cpu_slots unknown_card_windows queue_ns wall_ns known_card_ns attempts storage_bytes processes".split()
    metrics = {k: sums[k] for k in keys}
    metrics["card_ns"] = None if sums["unknown_card_windows"] else sums["known_card_ns"]
    for k, v, den in [
        ("first_rate", "first_passed", scheduled),
        ("final_rate", "passed", scheduled),
        ("comparable_rate", "comparable", sums["required"]),
    ]:
        metrics[k] = sums[v] / den if den else None
    expect(metrics == doc["totals"], "total mismatch")
    return dict(
        passed=True,
        ledger=pin,
        measure_calls=calls,
        unique_successes=len(grades),
        signals=dict(signals),
        totals=metrics,
        raw_bytes=doc["raw_bytes"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("queue", type=Path)
    p.add_argument("ledger", type=Path)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    print(json.dumps(reconcile(args.queue, args.ledger, args.sha256), indent=2))
