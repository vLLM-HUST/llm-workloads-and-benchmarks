"""Reconcile planned slots, live HTTP messages, distinct bodies and task quality."""

from collections import Counter
from math import ceil
from statistics import median
import re
from ..bio_acquire import require
from ..bio_catalog import fingerprint
from ..bio_service.audit import unique, ordered
from ..bio_service.common import load, rows, identity, verify_seal
from ..bio_service.load import planned, token, NS
from ..bio_service.oracle import score
from .offline import judge
from .traffic import protocol, PATHS, LEGACY


def q(values, p=0.95):
    return sorted(values)[ceil(len(values) * p) - 1] if values else None


def rates(items, span, settings):
    ok = [v for v in items if v["state"] == "ok"]
    sent = [v for v in items if v["sent"]]
    valid = [v for v in ok if v["valid"]]
    cutoff = [v for v in items if v["inside"]]
    counts = dict(Counter(v["state"] for v in items))
    ontime = [v for v in valid if v["inside"] and v["ms"] <= settings["deadline_ms"]]
    p99 = len(ok) >= settings["tail_min_n"] and span >= settings["tail_min_s"]
    return dict(
        planned=len(items),
        sent=len(sent),
        unsent=len(items) - len(sent),
        late=sum(v["late"] for v in sent),
        after_drain=counts,
        cutoff_ok=sum(v["state"] == "ok" for v in cutoff),
        cutoff_failed=sum(v["state"] != "ok" and v["sent"] for v in cutoff),
        inflight=sum(v["sent"] and not v["inside"] for v in items),
        successful=len(ok),
        valid=len(valid),
        invalid=len(ok) - len(valid),
        good=len(ontime),
        goodput_s=len(ontime) / span,
        units_s=sum(v["units"] for v in ontime) / span,
        p95_ms=q([v["ms"] for v in ok]),
        p99_ms=q([v["ms"] for v in ok], 0.99) if p99 else None,
        queue_p95_ms=q([v["wait"] for v in ok]),
        queue_max_ms=max([v["wait"] for v in ok], default=None),
        starved=sum(v["wait"] >= settings["starvation_ms"] for v in ok),
        rejected=counts.get("rejected", 0),
        max_late_ms=max([v["dispatch_ms"] for v in sent], default=None),
    )


def verdict(a, s):
    if a["unsent"] or a["late"]:
        return "invalid_load"
    if (
        not a["successful"]
        or a["invalid"]
        or a["successful"] != a["planned"]
        or a["p95_ms"] > s["deadline_ms"]
    ):
        return "target_missed"
    return "passed"


def classify(route, key, fixture, body):
    item = fixture["cases"][key]
    if route == "/generate":
        proof = score(item, body)
        return proof["passed"], proof["tokens"]
    return judge(body, item["reference"], fixture["protocol"])["passed"], 1


def acquire(
    c,
    s,
    case,
    route,
    fixture,
    root,
    cache,
    ids,
    begin,
    end,
    after,
    due,
    settings,
    limit,
):
    require(c["due"] == due, "Clock schedule drift")
    v = dict(
        case=case,
        state=c["state"],
        sent=False,
        inside=False,
        valid=False,
        units=0,
        late=False,
    )
    if c["state"] == "missed":
        require(due and c["observed"] >= end and s is None, "False missed arrival")
        return v
    require(c["case"] == case and c["action"] == "call", "Wrong traffic stratum")
    ordered(due or begin, c["started"], c["ended"], after)
    if c["sent"] is None:
        require(c["state"] == "unsent" and s is None, "Incorrect transmission state")
        return v
    require(
        s and s["input_sha256"] == identity(fixture["cases"][case]["payload"]),
        "Unbound server request",
    )
    ordered(c["started"], c["sent"], c["ended"])
    ordered(c["started"], s["received"], s["responding"], s["closed"], after)
    lag = (c["sent"] - due) / 1e6 if due else 0
    v.update(
        sent=True,
        inside=c["ended"] <= end,
        dispatch_ms=lag,
        late=lag > settings["late_ms"],
    )
    if c["state"] in ("timeout", "error") and "status" not in c:
        return v
    status = c["status"]
    require(
        c["echo"] == c["id"]
        and status == s["status"]
        and c["response_sha256"] == s["response_sha256"],
        "Detached response",
    )
    key = c["response_sha256"]
    require(re.fullmatch("[a-f0-9]{64}", key), "Bad response path")
    if key not in cache:
        body = load(root / "responses" / (key + ".json"))
        cache[key] = dict(body=body, digest=identity(body), checks={})
    match = cache[key]
    require(match["digest"] == s["body_sha256"], "Edited HTTP body")
    if status != 200:
        require(
            c["state"] == ("rejected" if 400 <= status < 500 else "error"),
            "Wrong error state",
        )
        if status == 429:
            require(
                s["active_before"] >= limit
                and not s["events"]
                and match["body"] == {"reason": "front_door_limit"},
                "Wrong rejection",
            )
        return v
    events = s["events"]
    names = (
        ["queued", "admit", "added", "finished"]
        if route == "/generate"
        else ["queued", "acquired", "released"]
    )
    require(
        c["state"] == "ok"
        and s["active_before"] < limit
        and [e[0] for e in events] == names,
        "Missing completion",
    )
    ordered(s["received"], *(e[1] for e in events), s["responding"], c["ended"])
    if route == "/generate":
        uid = events[1][2]
        require(
            uid and uid not in ids and all(x[2] == uid for x in events[1:]),
            "Native request collision",
        )
        ids.add(uid)
    if case not in match["checks"]:
        match["checks"][case] = classify(route, case, fixture, match["body"])
    valid, units = match["checks"][case]
    return v | dict(
        valid=valid,
        units=units,
        ms=(c["ended"] - (due or c["started"])) / 1e6,
        wait=(events[1][1] - events[0][1]) / 1e6,
    )


def replay(root, sha, pin):
    verify_seal(root, sha)
    plan = load(root / "plan.json")
    route = plan["route"]
    settings = plan["settings"]
    fixture = load(root / "oracle.json")
    ready = load(root / "ready.json")
    stop = load(root / "stopped.json")
    bound = load(root / "bound.json")
    exit_record = load(root / "exit.json")
    approval = load(root / "approval.json")
    require(
        fingerprint(plan) == pin == approval["pin"]
        and route in PATHS
        and plan["schema"] == "bio.routes.v1"
        and settings == protocol()
        and plan["limit"] == 8
        and approval["operator"].strip()
        and approval["reason"].strip(),
        "Wrong approved plan",
    )
    require(
        fingerprint(fixture) == plan["oracle"]
        and all(c["route"] == route for c in fixture["cases"].values())
        and (route != "/generate" or fixture["source"] == LEGACY),
        "Wrong oracle",
    )
    require(
        exit_record["code"] == 0
        and ready["pid"] == bound["pid"] == stop["pid"] == exit_record["pid"],
        "Unclean process",
    )
    ordered(
        approval["at"],
        ready["start"],
        bound["construct"],
        bound["built"],
        ready["ready"],
        stop["stopped"],
        exit_record["end"],
    )
    for path in ("before.json", "after.json"):
        state = load(root / path)
        require(
            state["state"] == "idle" and state["device"] == plan["device"],
            "Device mismatch",
        )
    client = unique(rows(root / "client.jsonl"))
    server = unique(rows(root / "server.jsonl"))
    timeline = sorted(
        [
            (s[f], i, s["id"])
            for s in server.values()
            for i, f in enumerate(["received", "closed"])
        ]
    )
    active = set()
    for _, closing, uid in timeline:
        if closing:
            active.remove(uid)
        else:
            require(
                server[uid]["active_before"] == len(active),
                "Ingress concurrency mismatch",
            )
            active.add(uid)
    require(not active, "Unclosed request")
    windows = []
    previous = ready["ready"]
    cache = {}
    ids = set()
    for i, (spec, w) in enumerate(
        zip(settings["windows"], rows(root / "windows.jsonl"), strict=True)
    ):
        begin, end = w["begin"], w["end"]
        span = (end - begin) / NS
        ordered(
            previous, w["before"]["ns"], begin, end, w["after"]["ns"], stop["stopped"]
        )
        previous = w["after"]["ns"]
        require(
            w["index"] == i
            and span > 0
            and (span == spec["seconds"] if "seconds" in spec else True)
            and not w["before"]["active"]
            and not w["after"]["active"],
            "Window mismatch",
        )
        items = []
        for slot in range(planned(spec)):
            name = token(i, slot)
            due = begin + slot * NS // spec["rate"] if "rate" in spec else None
            case = spec.get("only", "short" if slot % 2 else "long")
            items.append(
                acquire(
                    client.pop(name),
                    server.pop(name, None),
                    case,
                    route,
                    fixture,
                    root,
                    cache,
                    ids,
                    begin,
                    end,
                    w["after"]["ns"],
                    due,
                    settings,
                    plan["limit"],
                )
            )
        stats = rates(items, span, settings)
        groups = {
            k: rates([v for v in items if v["case"] == k], span, settings)
            for k in sorted(set(v["case"] for v in items))
        }
        state = verdict(stats, settings)
        if spec["kind"] == "burst":
            state = "diagnostic"
        pieces = []
        if spec["kind"] == "sustain":
            step = spec["rate"] * settings["stable_s"]
            pieces = [
                rates(items[i : i + step], settings["stable_s"], settings)
                for i in range(0, len(items), step)
            ]
        windows.append(
            dict(
                index=i,
                spec=spec,
                seconds=span,
                totals=stats,
                groups=groups,
                status=state,
                slices=pieces,
            )
        )
    require(
        not client
        and not server
        and {k + ".json" for k in cache}
        == {p.name for p in (root / "responses").iterdir()},
        "Extra messages or responses",
    )
    return summary(plan, windows, sha, pin)


def summary(plan, windows, sha, pin):
    settings = plan["settings"]
    point = settings["rate_target"]
    grid = {}
    certified = 0
    reasons = []
    for rate in range(1, 7):
        trials = [
            w
            for w in windows
            if w["spec"]["kind"] == "capacity" and w["spec"]["rate"] == rate
        ]
        require(
            len(trials) == 2 and {w["spec"]["repeat"] for w in trials} == {0, 1},
            "Incomplete grid",
        )
        states = {x["status"] for x in trials}
        state = (
            "invalid_load"
            if "invalid_load" in states
            else "target_missed"
            if "target_missed" in states
            else "passed"
        )
        grid[str(rate)] = state
        if rate == certified + 1 and state == "passed":
            certified = rate
        if rate <= point and state != "passed":
            reasons.append(f"capacity.{rate}.{state}")
    picks = {
        w["spec"]["kind"]: w
        for w in windows
        if w["spec"]["kind"] not in ("capacity", "isolated")
    }
    for key in ("warmup", "mixed", "recovery", "sustain"):
        if picks[key]["status"] != "passed":
            reasons.append(key + "." + picks[key]["status"])
    diagnostics = {}
    for control in (w for w in windows if w["spec"]["kind"] == "isolated"):
        group = control["spec"]["only"]
        mixed = picks["mixed"]["groups"][group]
        a = control["totals"]
        if control["status"] != "passed":
            reasons.append("isolated." + group + "." + control["status"])
        if verdict(mixed, settings) != "passed" or mixed["starved"]:
            reasons.append("mixed." + group + ".not_isolated")
        comparable = "invalid_load" not in (control["status"], picks["mixed"]["status"])
        diagnostics[group] = dict(
            control_status=control["status"],
            load_comparable=comparable,
            alone=a,
            mixed=mixed,
            p95_ratio=mixed["p95_ms"] / a["p95_ms"]
            if comparable and a["p95_ms"] and mixed["p95_ms"]
            else None,
        )
    burst = picks["burst"]["totals"]
    if (
        not burst["successful"]
        or burst["valid"] + burst["rejected"] != burst["planned"]
    ):
        reasons.append("burst.accounting")
    segments = picks["sustain"]["slices"]
    peaks = [x["p95_ms"] for x in segments if x["p95_ms"]]
    spread = (
        (max(peaks) - min(peaks)) / median(peaks)
        if len(peaks) == len(segments) and peaks
        else None
    )
    if spread is None or spread > settings["spread"]:
        reasons.append("sustain.unstable")
    if any(c["starved"] for c in segments):
        reasons.append("sustain.starvation")
    sums = {
        k: sum(w["totals"][k] for w in windows)
        for k in (
            "planned",
            "sent",
            "unsent",
            "late",
            "successful",
            "valid",
            "invalid",
            "rejected",
            "cutoff_ok",
            "cutoff_failed",
            "inflight",
            "good",
        )
    }
    require(
        sums["planned"] == sums["sent"] + sums["unsent"]
        and sums["sent"]
        == sums["cutoff_ok"] + sums["cutoff_failed"] + sums["inflight"],
        "HTTP accounting error",
    )
    if sums["invalid"] or not sums["valid"]:
        reasons.append("quality.failed")
    return dict(
        schema="bio.route.review.v1",
        pin=pin,
        seal=sha,
        version=plan["source"],
        route=plan["route"],
        unit=plan["unit"],
        completion=plan["completion"],
        slo_ms=settings["deadline_ms"],
        grid=grid,
        highest_contiguous_rps=certified,
        confirmed_target=not reasons,
        spread=spread,
        totals=sums,
        groups=diagnostics,
        reasons=reasons,
        windows=windows,
        regression=None,
        co_residency=None,
        downstream=None,
    )
