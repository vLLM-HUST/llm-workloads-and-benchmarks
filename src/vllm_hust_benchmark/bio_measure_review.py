"""Read a sealed measurement without opening a device or importing tensor libraries."""

from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import random
import re
from statistics import NormalDist, fmean, median, stdev

from .bio_acquire import require
from .bio_catalog import CORE, digest, fingerprint
from .bio_measure_capture import SCHEMA, completed, request, schedule
from .bio_measure_env import environment_paths
from .bio_measure_inputs import CELL, SIZES
from .bio_measure_preflight import R3_ARCHIVE, replay_fields
from .bio_registry import read_document as read
from .bio_trial_stats import RESAMPLES, estimate

CASES = {"cell": (CELL,), "esm": CORE[:3], "scale": SIZES}
CLOCKS = ("wait_start", "acquired", "sent", "worker_start", "worker_end", "received")
SHA = re.compile("[0-9a-f]{64}")
COUNTERS = ("temperature_c", "freq_mhz", "power_raw", "activity_pct", "load_1m")


def monotonic(*values):
    require(
        all(type(n) is int and n > 0 for n in values)
        and list(values) == sorted(values),
        "Missing or reversed clock",
    )


def decompose(e, traced, packed):
    """Disjoint spans within the driver. The outer RPC encloses worker time."""
    begin, ready, done, end = [e[k] for k in ("begin", "ready", "done", "end")]
    monotonic(begin, ready, done, end)
    require(ready < done, "Empty driver interval")
    trace = e["trace"]
    spans = dict(prepare=[begin, ready], to_numpy=[done, end])
    if traced:
        require(
            set(trace) == set(CLOCKS) | {"packed"} and trace["packed"] is packed,
            "Wrong transport trace",
        )
        wait, got, sent, start, stop, received = [trace[k] for k in CLOCKS]
        monotonic(ready, wait, got, sent, start, stop, received, done)
        require(stop > start, "Empty worker interval")
        spans.update(
            lock=[wait, got],
            dispatch=[sent, start],
            worker=[start, stop],
            reply=[stop, received],
            restore=[received, done],
        )
    else:
        require(trace == {}, "Trace contamination")
        spans.update(driver=[ready, done])
    durations = {k: v - u for k, (u, v) in spans.items()}
    # The two uninstrumented client segments stay separate in the raw trace.
    durations["unattributed"] = end - begin - sum(durations.values())
    require(durations["unattributed"] >= 0, "Overlapping intervals")
    return durations


def sensor_summary(folder, terminal, steady):
    with gzip.open(folder / "telemetry.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    last = terminal["begin"]
    for row in rows:
        monotonic(last, row["start_ns"], row["end_ns"], terminal["end"])
        last = row["end_ns"]
        row["load_1m"] = row["loadavg"][0]

    def summary(rows):
        out = {"count": len(rows)}
        for key in COUNTERS:
            v = [r[key] for r in rows if r.get(key) is not None]
            require(
                all(type(x) in (int, float) and math.isfinite(x) for x in v),
                "Bad sensor sample",
            )
            out[key] = (
                dict(
                    n=len(v),
                    missing=len(rows) - len(v),
                    min=min(v),
                    max=max(v),
                    median=median(v),
                )
                if v
                else None
            )
        return out

    return dict(
        launch=summary(rows),
        steady_overlap=summary(
            [
                r
                for r in rows
                if any(
                    r["start_ns"] <= end and r["end_ns"] >= start
                    for start, end in steady
                )
            ]
        ),
    )


def cpulist(mask):
    out = set()
    for token in mask.split(","):
        ends = list(map(int, token.split("-")))
        require(
            1 <= len(ends) <= 2 and 0 <= ends[0] <= ends[-1] <= 65535,
            "Invalid CPU range",
        )
        out.update(range(ends[0], ends[-1] + 1))
    return out


def thread_check(samples, cpus, pid):
    require(len(samples) == 2, "Missing worker snapshots")
    exact = True
    within = True
    for snap in samples:
        masks = snap["allowed"]
        require(
            snap["pid"] == pid
            and masks
            and sum(masks.values()) == sum(snap["last_cpu"].values())
            and all(type(n) is int and n > 0 for n in masks.values()),
            "Worker identity or thread count changed",
        )
        for mask in masks:
            actual = cpulist(mask)
            within &= actual <= set(cpus)
            exact &= actual == set(cpus)
    return dict(exact=exact, within=within, snapshots=samples)


def metrics(item):
    checks = item["checks"]
    require(
        set(checks) == {e["output"] for e in item["events"]}
        and all(SHA.fullmatch(k) for k in checks),
        "Unverified outputs",
    )
    expected = 17 if item["key"] == CELL else 3 * item["work"]["input_sequences"]
    schema = None
    for group in checks.values():
        require(
            len(group) == expected and len({r["name"] for r in group}) == expected,
            "Incomplete quality checks",
        )
        current = []
        for r in group:
            v, t, s = r["value"], r["threshold"], r["direction"]
            require(
                all(type(a) in (int, float) and math.isfinite(a) for a in (v, t))
                and r["passed"] is True
                and ((s == "minimum" and v >= t) or (s == "maximum" and v <= t)),
                "Numerical check failed",
            )
            current.append([r["name"], s, t])
        require(schema is None or schema == current, "Changed numerical criteria")
        schema = current
    return fingerprint(schema)


def one_case(item, step, pid, cpus, previous, limit):
    events = item["events"]
    key = item["key"]
    require(
        [e["phase"] for e in events]
        == ["first", "warmup", "warmup"] + ["steady"] * step["steady"],
        "Wrong phase schedule",
    )
    left, right = item["threads"]
    monotonic(previous, left["clock"], events[0]["begin"])
    packed = step["revision_label"] == "B"
    if key == CELL:
        probe = item["probe"]
        require(
            probe["packed"] is packed
            and probe["requested"] is packed
            and (probe["byte_count"] > 0) == packed,
            "Transport probe mismatch",
        )
    else:
        require(item["probe"] is None, "Unexpected probe")
    spans = []
    for j, e in enumerate(events):
        require(e["index"] == j, "Call index mismatch")
        if j:
            monotonic(events[j - 1]["end"], e["begin"])
        spans.append(decompose(e, step["trace"], packed))
    monotonic(events[-1]["end"], right["clock"], limit)
    before, after = item["memory"]
    for snapshot in (before, after):
        require((snapshot["pid"], snapshot["pid_start_ticks"]) == pid, "Worker changed")
        for name in ("allocated_bytes", "reserved_bytes"):
            require(
                0 < snapshot[name] <= snapshot["peak_" + name],
                "Invalid memory snapshot",
            )
        require(snapshot["rss_bytes"] > 0, "Empty RSS")
    require(item["work"]["jobs"] == 1, "Unexpected job count")
    if key in SIZES:
        n = int(key[5:])
        require(
            item["work"]["input_residues"] == n
            and item["work"]["input_tokens"] == n + 2,
            "Wrong scan size",
        )
    ids = {k: item[k] for k in ("prepared", "case", "gates", "work")}
    require(
        all(SHA.fullmatch(item[k]) for k in ("prepared", "case", "gates")),
        "Malformed input digest",
    )
    ids["criteria"] = metrics(item)
    times = {}
    for name, a, b in [("driver", "ready", "done"), ("outer", "begin", "end")]:
        values = [(e[b] - e[a]) / 1e6 for e in events]
        wall = events[-1][b] - events[3][a]
        times[name] = dict(
            first_ms=values[0],
            warmup_ms=values[1:3],
            steady_ms=values[3:],
            p50_ms=median(values[3:]),
            wall_ns=wall,
            technical_jobs_s=1e9 * len(values[3:]) / wall,
        )
    timing = times["outer" if step["window"] == "full" else "driver"]
    return dict(
        key=key,
        inputs=ids,
        outputs=sorted(item["checks"]),
        calls=len(events),
        steady_calls=len(events) - 3,
        timings=times,
        **{k: timing[k] for k in ("p50_ms", "technical_jobs_s")},
        downstream_jobs_s=None,
        steady_spans_ns=spans[3:] if step["trace"] else [],
        memory={
            k: after[k]
            for k in ("peak_allocated_bytes", "peak_reserved_bytes", "rss_bytes")
        },
        affinity=thread_check(item["threads"], cpus, pid[0]),
        steady_interval=[events[3]["begin"], events[-1]["end"]],
    )


def validate_boundary(boundary):
    require(
        boundary["status"] == "rejected"
        and boundary["stage"] == "client_validation"
        and boundary["maximum"] == 1024
        and boundary["input_tokens"] == 1025
        and "context limit" in boundary["reason"]
        and boundary["elapsed_ns"] > 0,
        "Missing oversize-request rejection",
    )


def launch_record(path, spec, step, seen, previous):
    name = f"start-{step['index']:03d}"
    folder = path / name
    req = request(spec, step)
    completed(folder, req["id"])
    require(read(folder / "request.json") == req, "Unbound request")
    terminal = read(folder / "terminal.json")
    require(
        set(terminal["files"])
        == {"start.json", "request.json", "telemetry.jsonl.gz", "log.gz", "pid.json"},
        "Incomplete start",
    )
    for state in ("before", "after"):
        require(
            terminal[state]["device"] == spec["device"]
            and terminal[state]["state"] == "idle",
            "Device occupancy mismatch",
        )
    s = read(folder / "start.json")
    require(
        s["schema"] == "bio.measure.start.v1"
        and s["status"] == "passed"
        and s["id"] == req["id"]
        and s["request"] == fingerprint(req)
        and s["revision"] == step["revision"]
        and s["video_loaded"] is False
        and s["torch"] == spec["environment"]["versions"]["torch"],
        "Unbound launch",
    )
    root = Path(spec["workspace"]) / step["revision_label"]
    require(
        s["origins"]
        == {
            k: str(root / k / v)
            for k, v in dict(
                core="vllm/__init__.py",
                plugin="vllm_ascend/__init__.py",
                scientist="runtime/scgpt_client.py",
            ).items()
        },
        "Wrong module origin",
    )
    monotonic(
        previous,
        terminal["begin"],
        s["launch"],
        s["opened"],
        s["ready"],
        s["end"],
        terminal["end"],
    )
    cpus = spec["placement"]["selected" if step["local"] else "allowed"]
    require(s["driver_affinity"] == cpus, "Driver placement mismatch")
    p = read(folder / "pid.json")
    pid = (p["pid"], p["ticks"])
    require(pid not in seen and min(pid) > 0, "Reused worker")
    seen.add(pid)
    keys = CASES[step["group"]]
    require(
        tuple(i["key"] for i in s["items"])
        == (keys[::-1] if step["reverse"] else keys),
        "Unexpected case or order",
    )
    last = s["ready"]
    rows = []
    for item in s["items"]:
        rows.append(one_case(item, step, pid, cpus, last, s["end"]))
        last = item["threads"][-1]["clock"]
    if step["group"] == "scale":
        validate_boundary(s["boundary"])
    with gzip.open(folder / "log.gz", "rt", errors="replace") as f:
        log = f.read()
    require(
        all(row["key"] + " passed" in log for row in rows), "Missing completion logs"
    )
    return dict(
        step=step,
        raw=name,
        worker=list(pid),
        utc_ns=terminal["time_ns"],
        end=terminal["end"],
        cold_ms=(s["ready"] - terminal["begin"]) / 1e6,
        open_ms=(s["ready"] - s["opened"]) / 1e6,
        binding_warnings=log.count("Bind cpus failed"),
        cleanup_warnings=log.count("force killing remaining processes"),
        sensors=sensor_summary(folder, terminal, [r["steady_interval"] for r in rows]),
        rows=rows,
        boundary=s.get("boundary"),
    )


def calibration(a, b, orders, settings):
    """Normal approximation for planning only. Simulate the small-sample CI under H0."""
    logs = [math.log(y / x) for x, y in zip(a, b, strict=True)]
    n = len(logs)
    require(
        n in (2, 4) and orders.count("AB") == orders.count("BA") == n // 2,
        "Expected 2 or 4 balanced pairs",
    )
    sd = stdev(logs)
    noise = max(settings["sd_floor"], settings["sd_factor"] * sd)
    z = NormalDist().inv_cdf((1 + settings["confidence"]) / 2) + NormalDist().inv_cdf(
        settings["power"]
    )
    target = settings["margin"]
    effect = z * noise / math.sqrt(n)

    def budget(delta):
        return 2 * math.ceil(((z * noise / math.log1p(delta)) ** 2) / 2)

    result = dict(
        sd_log=sd,
        planning_sd=noise,
        pairs=n,
        mde_reduction=1 - math.exp(-effect),
        mde_increase=math.expm1(effect),
        pairs_for_reduction=budget(-target),
        pairs_for_increase=budget(target),
    )
    simulation = None
    if n == 4:
        # Two draws per stratum yield 16 equiprobable ordered resamples.
        # Both endpoints carry >=1/16 mass, so the exact 2.5 and 97.5
        # percentiles equal the two extremes. No inner Monte Carlo needed.
        rng = random.Random(settings["seed"])
        misses = 0
        for _ in range(settings["simulations"]):
            x, y, u, v = [rng.gauss(0, noise) for _ in range(4)]
            misses += int(min(x, y) + min(u, v) > 0 or max(x, y) + max(u, v) < 0)
        rate = misses / settings["simulations"]
        simulation = dict(
            trials=settings["simulations"],
            model="iid_zero_mean_normal_log_ratio",
            coverage=1 - rate,
            false_positive=rate,
        )
    return result | dict(simulation=simulation)


def paired(launches, settings):
    grouped = defaultdict(list)
    for launch in launches:
        step = launch["step"]
        if step["group"] != "scale":
            for row in launch["rows"]:
                grouped[step["cohort"], row["key"]].append((launch, row))
    out = []
    for (cohort, key), observations in grouped.items():
        records = []
        reasons = []
        for j in range(0, len(observations), 2):
            pair = observations[j : j + 2]
            order = "".join(x["step"]["slot"] for x, _ in pair)
            require(
                all(
                    x["step"]["order"] == order and x["step"]["pair"] == j // 2
                    for x, _ in pair
                ),
                "Broken pair",
            )
            record = {"order": order}
            for x, r in pair:
                record[x["step"]["slot"]] = dict(
                    raw=x["raw"],
                    p50_ms=r["p50_ms"],
                    driver_ms=r["timings"]["driver"]["p50_ms"],
                    technical_jobs_s=r["technical_jobs_s"],
                )
                if not r["affinity"]["within"]:
                    reasons.append("worker_outside_requested_cpus")
                if x["binding_warnings"]:
                    reasons.append("plugin_binding_warning")
                if not x["sensors"]["launch"]["count"] or any(
                    x["sensors"]["launch"][k] is None for k in COUNTERS
                ):
                    reasons.append("missing_telemetry")
            records.append(record)
        orders = [r["order"] for r in records]

        def measure(metric):
            return estimate(
                *[[r[k][metric] for r in records] for k in "AB"],
                orders,
                "p50_ms",
                settings["seed"],
            )

        est = measure("p50_ms")
        gap = abs(est["by_order"]["AB"] - est["by_order"]["BA"])
        if gap > settings["order_limit"]:
            reasons.append("order_difference")
        if len(records) < 4:
            reasons.append("insufficient_stratum")
        aa = cohort in ("natural", "locality")
        budget = None
        if aa:
            budget = calibration(est["A"], est["B"], orders, settings)
            if max(budget["pairs_for_increase"], budget["pairs_for_reduction"]) > len(
                records
            ):
                reasons.append("insufficient_pairs")
            sim = budget["simulation"]
            if (
                not sim
                or sim["coverage"] < settings["minimum_coverage"]
                or sim["false_positive"] > settings["maximum_false_positive"]
            ):
                reasons.append("coverage_not_established")
        else:
            reasons.append("diagnostic_only")
        out.append(
            dict(
                cohort=cohort,
                key=key,
                kind="AA" if aa else "AB",
                records=records,
                estimate=est,
                driver=measure("driver_ms"),
                order_gap=gap,
                budget=budget,
                reasons=sorted(set(reasons)),
                status="exploratory" if reasons else "calibrated",
            )
        )
    return out


def perturbation(launches):
    rows = []
    for arm in "AB":
        for order in ("AB", "BA"):
            pair = {
                x["step"]["cohort"]: x
                for x in launches
                if x["step"]["cohort"] in ("control", "trace")
                and x["step"]["slot"] == arm
                and x["step"]["order"] == order
            }
            if "trace" not in pair:
                continue
            baseline, traced = [pair[k]["rows"][0] for k in ("control", "trace")]
            spans = traced["steady_spans_ns"]
            rows.append(
                dict(
                    arm=arm,
                    order=order,
                    control=pair["control"]["raw"],
                    trace=pair["trace"]["raw"],
                    control_ms=baseline["p50_ms"],
                    trace_ms=traced["p50_ms"],
                    relative_overhead=traced["p50_ms"] / baseline["p50_ms"] - 1,
                    mean_parts_ms={
                        k: fmean(s[k] for s in spans) / 1e6 for k in spans[0]
                    },
                    mean_total_ms=fmean(traced["timings"]["outer"]["steady_ms"]),
                )
            )
    return rows


def verify_plan(path, pin, receipt_pin):
    plan = read(path / "plan.json")
    require(
        SHA.fullmatch(pin)
        and fingerprint(plan) == pin
        and plan["schema"] == SCHEMA
        and plan["steps"] == schedule(plan["scope"]),
        "Wrong plan, schedule or digest",
    )
    require(
        plan["statistics"]
        == dict(
            seed=7314,
            resamples=RESAMPLES,
            simulations=4000,
            confidence=0.95,
            power=0.8,
            margin=0.05,
            order_limit=0.05,
            sd_factor=1.5,
            sd_floor=0.02,
            minimum_coverage=0.93,
            maximum_false_positive=0.07,
        ),
        "Unsupported calibration settings",
    )
    e = plan["environment"]
    require(
        e["profile"] == "device"
        and e["passed"] is True
        and e["issues"] == []
        and e["host"] == plan["host"]
        and set(e["files"]) == set(environment_paths()),
        "Incomplete device profile",
    )
    require(
        fingerprint(read(path / "sources.json")) == plan["sources"],
        "Deployment index drift",
    )
    receipt = read(path / "receipt.json")
    require(
        SHA.fullmatch(receipt_pin) and fingerprint(receipt) == receipt_pin,
        "Wrong collection receipt",
    )
    expected = {f"start-{x['index']:03d}" for x in plan["steps"]}
    require(
        expected == {p.name for p in path.glob("start-*")}, "Missing or extra start"
    )
    terms = {name: digest(path / name / "terminal.json") for name in expected}
    require(
        receipt == dict(plan=pin, status="passed", results=terms),
        "Changed launch receipt",
    )
    return plan


def review(path, pin, receipt_pin):
    plan = verify_plan(path, pin, receipt_pin)
    launches = []
    seen = set()
    cases = {}
    for step in plan["steps"]:
        event = launch_record(
            path, plan, step, seen, launches[-1]["end"] if launches else 1
        )
        for row in event["rows"]:
            require(
                cases.setdefault(row["key"], row["inputs"]) == row["inputs"],
                "Changed case or comparison criteria",
            )
        launches.append(event)
    env = plan["environment"]
    comparable = {
        k: plan[k]
        for k in (
            "implementation",
            "interpreter",
            "launch_files",
            "sources",
            "statistics",
            "system",
        )
    }
    comparable.update(
        runtime={k: v for k, v in env.items() if k != "host"},
        cpu_quota=plan["placement"]["quota"],
        device=plan["device"][1],
        machine=plan["host"]["machine"],
        server=plan["host"]["model"],
        cell=cases[CELL],
    )
    return dict(
        schema="bio.measure.review.v1",
        plan=pin,
        receipt=receipt_pin,
        scope=plan["scope"],
        host=plan["host"],
        placement=plan["placement"],
        comparable=comparable,
        launches=launches,
        pairs=paired(launches, plan["statistics"]),
        perturbation=perturbation(launches),
        status="exploratory",
        release_evidence=False,
    )


def compare(primary, secondary, left, right):
    require(
        primary["scope"] == "full" and secondary["scope"] == "replica",
        "Expected full and replica",
    )
    names = ("product_uuid", "board_serial", "product_serial")
    identity = {
        k: bool(
            all(SHA.fullmatch(r["host"].get(k) or "") for r in (primary, secondary))
            and primary["host"][k] != secondary["host"][k]
        )
        for k in names
    }

    def differences(x, y):
        return sorted(
            k for k in x.keys() | y.keys() if k not in x or k not in y or x[k] != y[k]
        )

    mismatches = differences(primary["comparable"], secondary["comparable"])
    for replay, sample in zip((left, right), (primary, secondary), strict=True):
        require(
            replay["schema"] == "bio.measure.replay.v1"
            and replay["host"] == sample["host"]
            and replay["archive"] == R3_ARCHIVE
            and replay_fields(replay["raw"]) == replay["stable"]
            and replay["stable"]["passed"] is True
            and replay["stable"]["commands"]
            and replay["stable"]["historical_files"] > 0,
            "Replay does not belong to host or did not pass",
        )
    stable = differences(left["stable"], right["stable"])
    observations = []
    for record in (primary, secondary):
        control = next(
            r for r in record["pairs"] if r["cohort"] == "control" and r["key"] == CELL
        )
        observations.append(
            dict(
                plan=record["plan"],
                receipt=record["receipt"],
                host=record["host"],
                replay=fingerprint(left if record is primary else right),
                endpoint=control["estimate"],
                driver=control["driver"],
                by_order=control["estimate"]["by_order"],
            )
        )
    reasons = []
    if not all(identity.values()):
        reasons.append("physical_independence_unproven")
    if mismatches:
        reasons.append("environment_mismatch")
    if stable:
        reasons.append("replay_disagrees")
    for field in ("endpoint", "driver"):
        if math.prod(x[field]["improvement"] for x in observations) < 0:
            reasons.append(field + "_direction_conflict")
    if any(
        min(x["by_order"].values()) < 0 < max(x["by_order"].values())
        for x in observations
    ):
        reasons.append("order_direction_conflict")
    # The replica schedule contains one pair per order by design.
    reasons.append("insufficient_stratum")
    return dict(
        schema="bio.measure.comparison.v1",
        physical_identity_distinct=identity,
        stable_replay_differences=stable,
        environment_differences=mismatches,
        hosts=observations,
        reasons=reasons,
        pooled=False,
        release_evidence=False,
    )
