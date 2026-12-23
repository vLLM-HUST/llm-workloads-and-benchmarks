"""Rebuild from raw attempts. Handles measurement failures separately from load misses."""

from collections import defaultdict
from ..bio_acquire import require
from ..bio_catalog import fingerprint
from ..bio_extension.traffic import PATHS, LEGACY
from ..bio_service.common import load, rows, verify_seal
from ..bio_service.load import planned, token, NS
from ..bio_service.audit import ordered, unique
from .attribution import attribute, pressure, driver_decision, late_evidence
from .driver import case_at
from .metrics import stats, verdict, evaluate
from .plan import SCHEMA, layout, schedule
from .resources import resources
from .segments import reconcile, verifier, concurrency


def deployment(root, pin):
    p = load(root / "plan.json")
    cpus = p["cpus"]
    fixture = load(root / "oracle.json")
    approval = load(root / "approval.json")
    require(
        p["schema"]
        == (SCHEMA if "profile" not in p["settings"] else "bio.diagnostics.v2")
        and p["settings"].get("profile", "full") in ("full", "pressure")
        and pin == fingerprint(p) == approval["pin"]
        and approval["operator"].strip()
        and approval["reason"].strip()
        and p["route"] in PATHS
        and p["settings"] == schedule(p["settings"].get("profile", "legacy"))
        and cpus == layout(cpus["client"], cpus["selected"], cpus["sensor"])
        and p["limit"] == 8
        and p["echo_bytes"] == (475136 if p["route"] == "/embed" else 2048),
        "Wrong pinned plan or observer settings",
    )
    require(
        p["oracle"] == fingerprint(fixture)
        and set(fixture["cases"]) == {"short", "long"}
        and all(v["route"] == p["route"] for v in fixture["cases"].values())
        and (p["route"] != "/generate" or fixture["source"] == LEGACY),
        "Changed workload or oracle",
    )
    before, ready, bound, stopped, exit_info, after = [
        load(root / (k + ".json"))
        for k in ("before", "ready", "bound", "stopped", "exit", "after")
    ]
    require(
        ready["pid"] == bound["pid"] == stopped["pid"] == exit_info["pid"]
        and exit_info["code"] == 0
        and bound["cpus"] == cpus["selected"]
        and before["state"] == after["state"] == "idle"
        and before["device"] == p["device"] == after["device"],
        "Lifecycle mismatch",
    )
    ordered(
        approval["at"],
        before["start_ns"],
        before["end_ns"],
        ready["start"],
        bound["construct"],
        bound["built"],
        ready["ready"],
        stopped["stopped"],
        exit_info["end"],
        after["start_ns"],
    )
    return p, fixture, ready, stopped, approval


def rebuild(root, pin, sha):
    require(
        len(pin) == len(sha) == 64 and not root.is_symlink(),
        "Trusted plan and seal required",
    )
    verify_seal(root, sha)
    plan, fixture, ready, stopped, approval = deployment(root, pin)
    client = unique(rows(root / "client.jsonl"))
    peer = unique(rows(root / "server.jsonl"))
    concurrency(peer.values())
    monitor = defaultdict(list)
    for sample in rows(root / "sensors.jsonl"):
        monitor[sample["index"]].append(sample)
    verify, finish = verifier(root, plan, fixture)
    expected = plan["settings"]
    windows = []
    raw = rows(root / "windows.jsonl")
    pid = raw[0]["first"]["tasks"]["client"]["pid"]
    require(pid != ready["pid"], "No client isolation")
    seen = set()
    last = ready["ready"]
    requests = []
    max_size = 0
    for i, (w, spec) in enumerate(zip(raw, expected["windows"], strict=True)):
        t0, t1 = w["begin"], w["end"]
        span = (t1 - t0) / NS
        ordered(
            last,
            w["before"]["ns"],
            t0,
            t1,
            w["drained"],
            w["after"]["ns"],
            stopped["stopped"],
        )
        last = w["after"]["ns"]
        cpus = plan["cpus"]
        require(
            w["index"] == i
            and not w["before"]["active"]
            and not w["after"]["active"]
            and w["worker_cpus"]
            == (cpus["selected"] if spec["mode"] == "native" else [cpus["client"]])
            and span > 0
            and span == spec.get("seconds", span),
            "Wrong window, placement or duration",
        )
        observations = monitor.pop(i, [])
        res = resources(w, observations, spec, plan, pid, ready["pid"])
        values = []
        pairs = []
        for j in range(planned(spec)):
            ident = token(i, j)
            c = client.pop(ident)
            s = peer.pop(ident, None)
            if spec["mode"] in ("http", "limited"):
                max_size = max(max_size, c.get("size", 0))
            due = t0 + j * NS // spec["rate"] if "rate" in spec else None
            rec = reconcile(c, s, due, case_at(spec, j), plan, spec, w, seen, verify)
            if spec.get("hold_ms") and rec["state"] != "missed":
                require(
                    s and s["responding"] - s["received"] >= spec["hold_ms"] * 10**6,
                    "Bad delayed echo",
                )
            pairs.append((c, rec))
            values.append(rec)
        workers = spec.get("workers", spec.get("lanes", 24))
        if "profile" in expected:
            require(w["pool_size"] == workers, "Wrong worker budget")
        pool = pressure(pairs, workers, expected["late_ms"])
        labels = attribute(values, res, expected)
        requests.extend(
            dict(window=i, mode=spec["mode"], kind=spec["kind"], **v) for v in values
        )
        totals = stats(values, span, expected)
        require(
            totals["sent"]
            == w["processed"]
            == sum(totals["cutoff"].values()) + totals["inflight"]
            == sum(totals["after_drain"].values()),
            "Request accounting",
        )
        groups = {
            case: stats([v for v in values if v["case"] == case], span, expected)
            for case in sorted({v["case"] for v in values})
        }
        slices = []
        if spec["kind"] == "sustain":
            for minute in range(5):
                cut = t0 + (minute + 1) * 60 * NS
                group = [
                    v | dict(inside=v["ended"] <= cut)
                    for v in values
                    if cut - 60 * NS <= v["due"] < cut
                ]
                slices.append(stats(group, 60, expected))
        windows.append(
            dict(
                index=i,
                spec=spec,
                totals=totals,
                seconds=span,
                groups=groups,
                slices=slices,
                resources=res,
                attribution=labels,
                pressure=pool,
                late_evidence=late_evidence(pairs, observations),
                status=verdict(totals, expected, spec["kind"]),
            )
        )
    require(not client and not peer and not monitor, "Unexpected records")
    finish()
    calibration = [w for w in windows if w["spec"]["kind"] in ("pre", "post")]
    ok = (
        all(
            w["status"] == "passed" and not w["resources"]["warnings"]
            for w in calibration
        )
        and max_size <= plan["echo_bytes"]
    )
    profile = expected.get("profile", "legacy")
    decision = (
        driver_decision(windows, ok)
        if profile == "pressure"
        else evaluate(windows, expected, ok)
    )
    summary = {}
    for mode in ("native", "http", "limited", "calibration"):
        subset = [w["totals"] for w in windows if w["spec"]["mode"] == mode]
        summary[mode] = {
            k: sum(a[k] for a in subset)
            for k in "planned sent unsent late successful invalid valid benchmark_rejected service_rejected trace_gaps over_deadline".split()
        }
    return dict(
        schema="bio.diagnostics.report.v1",
        profile=profile,
        pin=pin,
        seal=sha,
        route=plan["route"],
        version=plan["source"],
        at_ns=approval["wall_ns"],
        unit=plan["unit"],
        cpu=cpus,
        quota=plan["quota"],
        device=plan["device"],
        max_http_bytes=max_size,
        echo_bytes=plan["echo_bytes"],
        summary=summary,
        decision=decision,
        windows=windows,
    ), requests
