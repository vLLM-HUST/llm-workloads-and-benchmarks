"""Balanced CPU placement diagnostics and a continuous, unpaused soak."""

import random
import statistics as st
from .audit import ordered
from .capacity import schedule_rows, percentile
from .common import clock, load, save, log, identity, seal, verify_seal, sources, rows
from .load import window, NS
from . import placement
from ..bio_acquire import require


def design(pairs, seed, seconds, rate, slo):
    require(
        2 <= pairs <= 20
        and pairs % 2 == 0
        and 30 <= seconds <= 7200
        and 1 <= rate <= 128
        and slo > 0,
        "Invalid stability study",
    )
    orders = [["local", "inherited"], ["inherited", "local"]] * (pairs // 2)
    random.Random(seed).shuffle(orders)
    conditions = [c for pair in orders for c in pair]
    last = max(i for i, c in enumerate(conditions) if c == "local")
    arms = [
        dict(index=i, condition=c, seconds=seconds if i == last else 0)
        for i, c in enumerate(conditions)
    ]
    return dict(
        arms=arms,
        config=dict(pairs=pairs, seed=seed, seconds=seconds, rate=rate, slo=slo),
    )


def settings(arm, config, nodes):
    windows = [dict(kind="warm", lanes=1, calls=2)]
    windows.extend(dict(kind="cycle", lanes=1, calls=6) for _ in range(2))
    if arm["seconds"]:
        windows.append(dict(kind="soak", rate=config["rate"], seconds=arm["seconds"]))
    windows.append(dict(kind="recovery", lanes=1, calls=6))
    return dict(
        windows=windows,
        arm=arm,
        config=config,
        nodes=nodes,
        slo_ms=config["slo"],
        late_ms=50,
        p99_min_n=100,
        p99_min_s=30,
    )


def measure(root, client, fixture, plan):
    with placement.watch(root, client):
        for i, spec in enumerate(plan["schedule"]["windows"]):
            if spec["kind"] == "recovery":
                key = sorted(fixture["cases"])[0]
                log(
                    root / "client.jsonl",
                    client.send("fault", key, fixture["cases"][key], "invalid"),
                )
            window(root, client, fixture, i, spec)


def stress(root, plan, windows, fixture, clients, records):
    cfg = plan["schedule"]
    require(
        settings(cfg["arm"], cfg["config"], cfg["nodes"]) == cfg,
        "Changed stability plan",
    )
    (fault,) = [c for c in clients if c["id"] == "fault"]
    require(
        fault["action"] == "invalid"
        and fault["state"] == "rejected"
        and fault["status"] == 400,
        "Fault probe did not reject",
    )
    ordered(
        windows[-2]["after"]["ns"],
        fault["started"],
        fault["ended"],
        windows[-1]["before"]["ns"],
    )
    trials = [c for c in clients if c["id"] != "fault"]
    view = schedule_rows(root, cfg["windows"], windows, fixture, trials, records, cfg)
    require(
        all(r["successes"] == r["planned"] for r in view if r["kind"] != "soak"),
        "Failed cold, mixed-length or recovery call",
    )
    slots = placement.audit(
        root,
        windows[0]["before"]["worker"],
        windows[0]["begin"],
        windows[-1]["end"],
        plan,
    )
    case_times = {}
    for case in fixture["cases"]:
        vals = [
            r["latency_ms"]
            for r in records
            if r["case"] == case and r["id"].startswith(("w001-", "w002-"))
        ]
        if vals:
            case_times[case] = st.median(vals)
    end_alloc = [w["after"]["worker"]["allocated_bytes"] for w in windows]
    end_reserved = [w["after"]["worker"]["reserved_bytes"] for w in windows]
    bins = []
    for w, r in zip(windows, view, strict=True):
        if r["kind"] != "soak":
            continue
        for i in range(5):
            left = w["begin"] + i * (w["end"] - w["begin"]) // 5
            right = w["begin"] + (i + 1) * (w["end"] - w["begin"]) // 5
            cohort = [
                c for c in trials if c["due"] is not None and left <= c["due"] < right
            ]
            ms = [(c["ended"] - c["due"]) / 1e6 for c in cohort if c["state"] == "ok"]
            require(ms, "No successful response in sustained interval")
            bins.append(
                dict(
                    start_s=(left - w["begin"]) / NS,
                    planned=(right - left) * r["rate"] / NS,
                    sent=len(cohort),
                    ok=len(ms),
                    p50_ms=percentile(ms, 0.5),
                    p95_ms=percentile(ms, 0.95),
                    rejected=sum(c["state"] == "rejected" for c in cohort),
                )
            )
    return dict(
        placement=slots,
        condition=cfg["arm"]["condition"],
        curve=view,
        initial_ms=case_times,
        plugin_warning="Bind cpus failed"
        in (root / "process.log").read_text(errors="replace"),
        recovered=True,
        allocated=end_alloc,
        reserved=end_reserved,
        bins=bins,
    )


def rebuild(root):
    from .audit import verify

    plan = load(root / "study.json")
    require(design(**plan["config"])["arms"] == plan["arms"], "Unbalanced CPU order")
    starts = []
    pids = set()
    sources_seen = set()
    last = plan["start"]
    for arm in plan["arms"]:
        path = root / f"start-{arm['index']:02d}"
        receipt = verify(path)
        raw = load(path / "plan.json")
        endpoints = load(path / "exit.json")
        worker = rows(path / "windows.jsonl")[0]["before"]["worker"]
        proc = (worker["pid"], worker["pid_start_ticks"])
        require(proc not in pids, "Reused worker")
        pids.add(proc)
        sources_seen.add(
            identity(
                [
                    raw[k]
                    for k in (
                        "device",
                        "packages",
                        "python",
                        "source",
                        "oracle",
                        "limit",
                    )
                ]
            )
        )
        require(
            raw["source"] == plan["source"]
            and raw["oracle"] == plan["oracle"]
            and raw["schedule"] == settings(arm, plan["config"], plan["nodes"])
            and (raw["cpus"] or {}).get("request")
            == ("auto" if arm["condition"] == "local" else None),
            "Unexpected CPU policy or measurement",
        )
        ordered(last, raw["frozen"], endpoints["end"])
        last = endpoints["end"]
        r = load(path / "report.json")
        starts.append(
            dict(
                index=arm["index"],
                seal=receipt["seal"],
                **{
                    k: r[k]
                    for k in (
                        "lifecycle",
                        "placement",
                        "initial_ms",
                        "condition",
                        "allocated",
                        "reserved",
                        "plugin_warning",
                        "recovered",
                        "totals",
                        "curve",
                        "bins",
                    )
                },
            )
        )
    require(len(sources_seen) == 1, "Changed study input or device")
    (soak,) = [r for s in starts for r in s["curve"] if r["kind"] == "soak"]
    (series,) = [s["bins"] for s in starts if s["bins"]]
    ratios = {}
    for case in starts[0]["initial_ms"]:
        values = []
        for i in range(0, len(starts), 2):
            sides = {s["condition"]: s["initial_ms"][case] for s in starts[i : i + 2]}
            values.append(sides["local"] / sides["inherited"])
        ratios[case] = dict(by_pair=values, geomean=st.geometric_mean(values))
    return dict(
        schema="bio.http.stability.v1",
        passed=True,
        mode="stability",
        source=plan["source"],
        device=raw["device"],
        oracle=plan["oracle"],
        starts=starts,
        local_over_inherited=ratios,
        totals={
            k: sum(s["totals"][k] for s in starts)
            for k in ("sent", "checked", "failed")
        },
        soak=soak,
        late_over_early=series[-1]["p95_ms"] / series[0]["p95_ms"],
        release_decision=False,
    )


def verify_study(root, expected=None):
    sha = verify_seal(root, expected)
    result = rebuild(root)
    require(result == load(root / "report.json"), "Study differs from recomputation")
    return dict(passed=True, mode="stability", totals=result["totals"], seal=sha)


def run(root, model, fixture, limit, pairs, seed, seconds, rate, slo):
    from .run import execute

    plan = design(pairs, seed, seconds, rate, slo) | dict(
        start=clock(),
        source=sources(),
        oracle=identity(fixture),
        nodes=placement.topology(),
    )
    root.mkdir(parents=True)
    save(root / "study.json", plan)
    for arm in plan["arms"]:
        print("launch", arm, flush=True)
        cpus = "auto" if arm["condition"] == "local" else None
        execute(
            root / f"start-{arm['index']:02d}",
            "stress",
            model,
            fixture,
            cpus,
            limit,
            settings(arm, plan["config"], plan["nodes"]),
        )
    save(root / "report.json", rebuild(root))
    save(root / "seal.json", seal(root))
    return verify_study(root)
