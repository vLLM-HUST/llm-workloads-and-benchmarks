"""Rebuild the version dossier from a trusted inventory, with a strict R3 gate."""

import time
from ..bio_acquire import require
from ..bio_analysis.evidence import publishing
from ..bio_catalog import digest, fingerprint
from ..bio_continuous.report import ledger
from ..bio_gate import status, service_checks
from ..bio_service.common import load, save, rows, seal, encode
from .coverage import compare, manifest
from .offline import replay as offline
from .review import replay
from .traffic import PATHS


def package(root, version_pin, at=None):
    """Run after the operator inspects task, queue and path-specific seals."""
    contract = root / "contracts"
    v = manifest(contract, version_pin)
    inventory = {}
    for route in PATHS:
        name = route[1:]
        path = root / "services" / name
        if not path.exists():
            continue
        p = load(path / "plan.json")
        control = load(contract / (name + "-plan.json"))
        pin = load(contract / (name + "-pin.json"))["pin"]
        require(
            p == control
            and fingerprint(p) == pin
            and p["route"] == route
            and p["source"]
            == dict(benchmark=v["capture"]["online"], scientist=v["candidate"]),
            "Cross-route evidence or wrong deployment",
        )
        inventory[route] = dict(pin=pin, sha256=digest(path / "seal.json"))
    value = dict(
        schema="bio.version.inputs.v1",
        at_ns=time.time_ns() if at is None else at,
        version=version_pin,
        services=inventory,
        queue=seal(root / "queue"),
        contracts=seal(contract),
    )
    save(root / "inputs.json", value)
    return dict(sha256=digest(root / "inputs.json"))


def offline_trials(root, v, record):
    queue = root / "queue"
    c = root / "contracts"
    experiments = []
    for task, label, arms, cfg, oracle in [
        ("document_match", "offline", ["B", "A"], "task.json", "oracle.json"),
        (
            "document_recheck",
            "onboarding",
            ["B"],
            "recheck.json",
            "recheck-oracle.json",
        ),
    ]:
        pin = load(c / (label + ".json"))["plan"]
        (slot,) = [s for s in record["slots"] if s["plan"] == pin]
        plan = load(queue / "raw" / pin / "plan.json")
        require(
            plan["binding"]["benchmark"] == v["capture"]["offline"]
            and plan["spec"]["tier"] == "periodic"
            and slot["automatic_device"]
            and slot["final"]
            and slot["groups"] == [f"text:{a}:{task}" for a in arms],
            "Wrong selection, revision or incomplete scheduled result",
        )
        for arm in arms:
            (item,) = [
                d
                for d in slot["details"]
                if d["name"] == f"text:{arm}:{task}" and d["status"] == "passed"
            ]
            loc = queue / item["path"]
            raw = loc / "evidence"
            rec = load(loc / "result.json")
            rev = v["base" if arm == "A" else "candidate"]
            require(
                rec["job"]["revision"] == rev
                and rec["cleanup"] == "confirmed"
                and rec["returncode"] == 0,
                "Bad offline provenance",
            )
            require(
                (raw / "task.json").read_bytes() == encode(load(c / cfg)) + b"\n"
                and digest(raw / "task.json") == plan["binding"]["text"][task]["task"]
                and digest(raw / "oracle.json") == v["priors"][oracle],
                "Task or reference differs",
            )
            report = offline(raw)
            require(
                report == rec["details"] == load(raw / "assessment.json"),
                "Offline review mismatch",
            )
            experiments.append(
                dict(
                    task=task,
                    arm=arm,
                    revision=rev,
                    plan=pin,
                    device=plan["binding"]["device"],
                    host=plan["binding"]["host"],
                    path=item["path"],
                    source=digest(loc / "result.json"),
                    valid=not slot["expired"],
                    ended_ns=rec["ended_ns"],
                    result=report,
                )
            )
    return experiments


def decide(v, prior, offline_ok, services, stale):
    issues = []

    def add(code, severity, key, scope, **details):
        issues.append(
            dict(code=code, severity=severity, key=key, scope=scope, **details)
        )

    for key in ("merge", "release"):
        if prior[key] != "eligible":
            add("inherited_" + prior[key], prior[key], "first_acceptance", key)
    if not offline_ok:
        add("offline_missing_or_stale", "blocked", "protrek.text_retrieval", "both")
    targets = []
    observations = []
    for route, model in sorted(v["services"].items()):
        identity = dict(
            route=route,
            model=model,
            scenario="balanced.short_long",
            mode="capacity",
            revision=v["candidate"],
            load=fingerprint(v["scenarios"]),
            slo_ms=v["scenarios"]["deadline_ms"],
            seconds=12,
        )
        for grid, required in (([1, 2, 3, 4], True), ([5, 6], False)):
            targets.append(
                dict(service=identity, grid=grid, repeats=2, required=required)
            )
        if route not in services:
            add("path_missing", "blocked", route, "release")
            continue
        result = services[route]
        require(
            result["route"] == route
            and result["version"]["scientist"] == v["candidate"],
            "Cross-route evidence",
        )
        if route in stale:
            add("expired", "blocked", route, "release")
        for w in result["windows"]:
            if w["spec"]["kind"] == "capacity":
                a = w["totals"]
                observations.append(
                    dict(
                        service=identity,
                        rate=w["spec"]["rate"],
                        repeat=w["spec"]["repeat"],
                        qualified=w["status"] == "passed",
                        valid_load=w["status"] != "invalid_load"
                        and a["p95_ms"] is not None,
                        client_p95_ms=a["p95_ms"],
                    )
                )
        for issue in result["reasons"]:
            add(
                issue,
                "review" if issue == "sustain.unstable" else "blocked",
                route,
                "release",
            )
    grid = service_checks(targets, observations, add, v["candidate"])
    add(
        "downstream_unverified",
        "blocked" if v["require_downstream"] else "info",
        "all",
        "release",
    )
    add("multi_model_residency_unmeasured", "info", "all", "release")
    add("descriptive_only", "info", "no_cross_version_claim", "both")
    return dict(
        merge=status(issues, "merge"),
        release=status(issues, "release"),
        issues=issues,
        checks=grid,
        release_authorized=False,
        merge_authorized=False,
        confirmed_gain=False,
    )


def registrations(c, trials, services, stale):
    """Keep the actual measurement scope separate from native history."""
    result = []
    for t in trials:
        config, ref = (
            ("task.json", "oracle.json")
            if t["task"] == "document_match"
            else ("recheck.json", "recheck-oracle.json")
        )
        task = load(c / config)
        result.append(
            dict(
                task=t["task"],
                revision=t["revision"],
                model=task["model"],
                route="offline",
                data=task["data"],
                license=task["license"],
                split=task["split"],
                precision=task["precision"],
                preprocessing=task["preprocessing"],
                reference=digest(c / ref),
                policy=task["protocol"],
                output="query",
                status="current" if t["valid"] else "expired",
                correctness="passed",
                validity="passed",
                performance="descriptive",
                service="n/a",
                downstream="unknown",
                evidence="queue/" + t["path"],
                owner="ProTrek 模型维护岗 / Benchmark 复核岗",
            )
        )
    v = load(c / "version.json")
    for route, model in v["services"].items():
        s = services.get(route)
        text = route == "/embed"
        t = load(c / "task.json" if text else c / "generation-fixture.json")
        checked = s and s["totals"]["successful"]
        quality = (
            ("failed" if s["totals"]["invalid"] else "passed")
            if checked
            else "unmeasured"
        )
        result.append(
            dict(
                task="balanced.short_long",
                revision=v["candidate"],
                model=model,
                route=route,
                data=t["data"] + "-http" if text else "frozen-greedy-v1",
                license=t["license"]
                if text
                else "BSD-3-Clause model, frozen engineering fixtures",
                split="engineering-only",
                precision=t["precision"] if text else t["options"]["dtype"],
                preprocessing=t["preprocessing"]
                if text
                else "frozen HTTP request / native tokenizer",
                reference=digest(
                    c / ("oracle.json" if text else "generation-fixture.json")
                ),
                policy=t["protocol"]
                if text
                else "exact token IDs and fixture log probability tolerances",
                output="text vectors" if text else "generated tokens",
                status=("expired" if route in stale else "current") if s else "missing",
                correctness=quality,
                validity=quality,
                performance="fixed_load" if s else "unmeasured",
                service=("passed" if s["confirmed_target"] else "unconfirmed")
                if s
                else "unmeasured",
                downstream="unknown",
                evidence="services" + route if s else "",
                owner=model + " 模型维护岗 / Benchmark 复核岗",
            )
        )
    return result


def evaluate(root, sha, at=None):
    path = root / "inputs.json"
    require(digest(path) == sha, "Evidence inventory mismatch")
    record = load(path)
    now = record["at_ns"] if at is None else at
    require(
        record["schema"] == "bio.version.inputs.v1" and now >= record["at_ns"],
        "Wrong inventory or cutoff",
    )
    c = root / "contracts"
    require(
        record["queue"] == seal(root / "queue") and record["contracts"] == seal(c),
        "Changed queue or version inputs",
    )
    v = manifest(c, record["version"])
    coverage = compare(c, record["version"])
    prior = load(c / "first.json")
    calendar = ledger(root / "queue", now)
    trials = offline_trials(root, v, calendar)
    services = {}
    directory = root / "services"
    require(
        not directory.is_symlink()
        and (
            not directory.exists()
            or all(d.is_dir() and not d.is_symlink() for d in directory.iterdir())
        ),
        "Unexpected service entry",
    )
    require(
        ({"/" + p.name for p in directory.iterdir()} if directory.exists() else set())
        == set(record["services"]),
        "Service directory and inventory differ",
    )
    stale = []
    for route, binding in record["services"].items():
        require(route in PATHS, "Unknown service")
        base = root / "services" / route[1:]
        item = replay(base, binding["sha256"], binding["pin"])
        plan = load(base / "plan.json")
        require(
            binding["pin"] == load(c / (route[1:] + "-pin.json"))["pin"]
            and plan == load(c / (route[1:] + "-plan.json"))
            and plan["source"]["benchmark"] == v["capture"]["online"]
            and plan["settings"] == v["scenarios"]
            and all(
                t["device"] == plan["device"] and t["host"] == plan["host"]
                for t in trials
            ),
            "Wrong captured environment or protocol",
        )
        fixture = load(base / "oracle.json")
        if route == "/embed":
            require(
                fixture["source"]["oracle"] == v["priors"]["oracle.json"]
                and fixture["source"]["task"] == v["priors"]["task.json"],
                "Unbound embedding oracle",
            )
            for k, case in fixture["cases"].items():
                require(
                    case["payload"] == dict(texts=load(c / "task.json")["http"][k])
                    and case["reference"] == load(c / "oracle.json")["cases"][k]
                    and fixture["protocol"] == load(c / "task.json")["protocol"],
                    "Changed HTTP reference",
                )
        else:
            original = load(c / "generation-fixture.json")
            require(
                fixture["options"] == original["options"]
                and fixture["cases"]
                == {
                    k: original["cases"]["progen_greedy_" + k] | dict(route=route)
                    for k in ("short", "long")
                },
                "Changed generation contract",
            )
        telemetry = rows(base / "telemetry.jsonl")
        require(
            telemetry
            and v["at"] <= telemetry[0]["wall_ns"] <= telemetry[-1]["wall_ns"] <= now,
            "Missing or out-of-scope wall clock",
        )
        meta = load(base / "telemetry.json")
        require(
            meta["sha256"] == digest(base / "telemetry.jsonl")
            and meta["device"] == plan["device"]
            and all(
                a["wall_ns"] < b["wall_ns"] and a["end_ns"] <= b["start_ns"]
                for a, b in zip(telemetry, telemetry[1:])
            ),
            "Sensor integrity or clock error",
        )
        if now - telemetry[-1]["wall_ns"] > v["fresh_s"] * 10**9:
            stale.append(route)
        item["sensors"] = dict(
            samples=len(telemetry),
            max_gap_ns=max(
                (b["start_ns"] - a["end_ns"] for a, b in zip(telemetry, telemetry[1:])),
                default=None,
            ),
            latest=telemetry[-1]["wall_ns"],
        )
        services[route] = item
    decision = decide(
        v, prior["candidate"], all(t["valid"] for t in trials), services, stale
    )
    return dict(
        schema="bio.version.review.v1",
        version=v["candidate"],
        prior=prior["id"],
        inputs=sha,
        at_ns=now,
        coverage=coverage,
        registrations=registrations(c, trials, services, stale),
        offline=trials,
        services=services,
        expired=stale,
        decision=decision,
    )


def publish(root, sha, output, at=None):
    from .render import render

    with publishing(output, [root]) as dst:
        data = evaluate(root, sha, at)
        save(dst / "version.json", data)
        render(dst, data)
    return data["decision"]
