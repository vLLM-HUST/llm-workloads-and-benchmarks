"""Recompute timings from launch clocks after validating the complete request grid."""

import json
import math
import statistics as st
from pathlib import Path
from collections import Counter
import numpy as np
from .bio_acquire import require, hashes, save
from .bio_catalog import digest, fingerprint
from .bio_contrast import estimate
from .bio_design import BOOTSTRAP, design, launches, schedule
from .bio_evidence import reference_state
from .bio_registry import read_document
from .bio_report import check_outputs, worker_exited


def validate_grid(mode, step, rows, native):
    expected = list(schedule(mode, step))
    require(
        native["passed"] and native["closed"] and native["launch"] == step,
        "Invalid native run",
    )
    require(native["requests"] == len(rows) == len(expected), "Incomplete launch")
    previous = 0
    for row, (case, phase, level, rep) in zip(rows, expected, strict=True):
        rid = f"{native['profile_id']}/{step['index']}/{case}/{phase}/{level}/{rep}"
        require(
            row["request_id"] == rid
            and row["status"] == "passed"
            and (row["case_id"], row["phase"], row["mode"], row["repetition"])
            == (case, phase, level, rep),
            "Incorrect request order, identity or status",
        )
        require(
            previous
            <= row["window_ns"]
            <= row["started_ns"]
            < row["finished_ns"]
            <= row["captured_ns"],
            "Invalid clock",
        )
        previous = row["captured_ns"]
        for field, boundary in (("memory_before", 0), ("memory_after", 9)):
            snap = row[field]
            require(
                (snap is not None) == (level == "full" or rep == boundary),
                "Missing or unexpected observation",
            )
            if snap is not None:
                require(
                    all(
                        snap[k] == native["worker_initial"][k]
                        for k in ("pid", "pid_start_ticks")
                    ),
                    "Worker changed",
                )
    probes = native["rejections"]
    require(len(probes) == (2 if mode == "scale" else 0), "Missing capacity probes")
    for probe, kind, limit, previous_row, row in zip(
        probes, ("context", "batch"), (1024, 4), rows[-3:-1], rows[-2:]
    ):
        require(
            probe["kind"] == kind
            and probe["limit"] == limit
            and probe["attempted"] == limit + 1
            and probe["status"] == "rejected"
            and kind in probe["error"].lower()
            and probe["recovery_id"] == row["request_id"]
            and previous_row["captured_ns"]
            <= probe["started_ns"]
            < probe["finished_ns"]
            <= row["window_ns"],
            "Missing rejection or successful recovery",
        )


def elapsed(row):
    return (row["finished_ns"] - row["started_ns"]) / 1e6


def interval(values):
    return (
        dict(min=min(values), median=st.median(values), max=max(values))
        if values
        else None
    )


def telemetry(samples, begin, end):
    focus = [r for r in samples if begin <= r["start_ns"] <= end]
    return {
        "count": len(focus),
        **{
            key: interval([r[key] for r in focus if r[key] is not None])
            for key in ("freq_mhz", "temperature_c", "activity_pct")
        },
    }


def stats(rows, native, level, samples):
    case = rows[0]["case_id"]
    ss = [r for r in rows if r["phase"] == "steady" and r["mode"] == level]
    ns = [elapsed(row) for row in ss]
    window = (ss[-1]["finished_ns"] - ss[0]["started_ns"]) / 1e9
    observed = (ss[-1]["captured_ns"] - ss[0]["window_ns"]) / 1e9
    work = Counter()
    for row in ss:
        work.update(row["work"])
    counts = native["inputs"][case]["token_lengths"]
    snapshots = [r["memory_after"] for r in ss if r["memory_after"]]
    peaks = {
        k: max(r[k] for r in snapshots)
        for k in ("peak_allocated_bytes", "peak_reserved_bytes", "rss_bytes")
    }
    growth = (
        snapshots[-1]["allocated_bytes"] - ss[0]["memory_before"]["allocated_bytes"]
    )
    a, b = native["prepared_ns"][case]
    return dict(
        case=case,
        mode=level,
        steady=len(ns),
        lengths=counts,
        work=dict(work),
        first_ms=elapsed(rows[0]),
        warm_ms=[elapsed(r) for r in rows[1:3]],
        prepare_once_ms=(b - a) / 1e6,
        p50_ms=st.median(ns),
        p90_ms=float(np.quantile(ns, 0.9)),
        first_half_ms=st.median(ns[: len(ns) // 2]),
        last_half_ms=st.median(ns[-(len(ns) // 2) :]),
        window_s=window,
        observed_s=observed,
        active_s=sum(ns) / 1000,
        gap_s=window - sum(ns) / 1000,
        padded_slots_upper_bound_per_call=len(counts) * max(counts) - sum(counts),
        jobs_s=work["jobs"] / window,
        sequences_s=work["input_sequences"] / window,
        input_tokens_s=work["input_tokens"] / window,
        generated_tokens_s=work["generated_tokens"] / window,
        allocated_growth_bytes=growth,
        **peaks,
        sensors=telemetry(samples, ss[0]["window_ns"], ss[-1]["captured_ns"]),
    )


def min_drop(sd, n):
    """Planning approximation for a two-sided paired log test, 5% alpha and 80% power."""
    require(n > 0 and math.isfinite(sd) and sd >= 0, "Bad planning inputs")
    return -math.expm1(-2.802 * sd / math.sqrt(n))


def calibration(launch_stats):
    require(len(launch_stats) == 8, "Need four complete pairs")
    rows = []
    for key in launch_stats[0]["full"]:
        full = [launch["full"][key] for launch in launch_stats]
        light = [launch["light"][key] for launch in launch_stats]
        s = [r["p50_ms"] for r in full]
        raw = [s[i] / s[i + 1] for i in range(0, 8, 2)]
        by_arm = [v if i % 2 == 0 else 1 / v for i, v in enumerate(raw)]
        effect = estimate(by_arm, BOOTSTRAP)
        low, high = effect["ci95"]
        sd = effect["log_sd"]
        ab, ba = effect["AB"], effect["BA"]
        reverse = (ab - 1) * (ba - 1) < 0 and abs(ab - ba) > 0.05
        mde = {str(n): min_drop(sd, n) for n in (8, 16)}
        rows.append(
            dict(
                case=key,
                aa=effect,
                first_over_second=st.geometric_mean(raw),
                order_warning=reverse,
                planned_min_reduction=mde,
                needs_review=bool(
                    low < 0.95 or high > 1.05 or reverse or mde["8"] > 0.05
                ),
                first_over_steady=st.geometric_mean(
                    r["first_ms"] / r["p50_ms"] for r in full
                ),
                warm_over_steady=[
                    st.geometric_mean(r["warm_ms"][i] / r["p50_ms"] for r in full)
                    for i in (0, 1)
                ],
                late_over_early=st.geometric_mean(
                    r["last_half_ms"] / r["first_half_ms"] for r in full
                ),
                observed_full_over_light=st.geometric_mean(
                    a["observed_s"] / b["observed_s"]
                    for a, b in zip(full, light, strict=True)
                ),
                latency_full_over_light=st.geometric_mean(
                    a["p50_ms"] / b["p50_ms"] for a, b in zip(full, light, strict=True)
                ),
            )
        )
    return rows


def scale(launch_stats):
    curves = []
    for group in ("esm", "progen"):
        launches = [row["full"] for row in launch_stats if row["family"] == group]
        require(len(launches) == 3, "Missing scale launch")
        for case in launches[0]:
            a = [item[case] for item in launches]
            first = a[0]
            require(
                all(
                    item["work"] == first["work"]
                    and item["lengths"] == first["lengths"]
                    for item in a
                ),
                "Work changed between repeats",
            )
            batch = len(first["lengths"])
            entry = dict(
                case=case,
                family=group,
                batch=batch,
                lengths=first["lengths"],
                padded_slots_upper_bound_per_call=first[
                    "padded_slots_upper_bound_per_call"
                ],
                medians_ms=[r["p50_ms"] for r in a],
                **{
                    k: st.median(r[k] for r in a)
                    for k in (
                        "prepare_once_ms",
                        "first_ms",
                        "p50_ms",
                        "p90_ms",
                        "jobs_s",
                        "sequences_s",
                        "input_tokens_s",
                        "generated_tokens_s",
                    )
                },
                **{
                    k: max(r[k] for r in a)
                    for k in (
                        "peak_allocated_bytes",
                        "peak_reserved_bytes",
                        "rss_bytes",
                        "allocated_growth_bytes",
                    )
                },
            )
            if batch > 1:
                speedups = []
                for launch in launches:
                    members = [launch[case + "_item" + str(i)] for i in range(batch)]
                    for key, count in launch[case]["work"].items():
                        if key != "jobs":
                            require(
                                sum(m["work"][key] for m in members) == count,
                                "Batch and singleton work differ",
                            )
                    speedups.append(
                        sum(r["window_s"] for r in members) / launch[case]["window_s"]
                    )
                entry.update(
                    single_over_batch=st.geometric_mean(speedups), by_launch=speedups
                )
            curves.append(entry)
    return curves


def rebuild(root, folder, dest=None):
    from experiments.benchmark.representative.suite import (
        load_registry,
        resolve_cases,
        dataset_records,
    )

    require(
        dest is None or (not dest.exists() and not dest.is_relative_to(folder)),
        "Choose a new external directory",
    )
    index = read_document(folder / "sealed.json")
    actual = hashes(folder)
    actual.pop("sealed.json")
    require(index == actual, "Sealed files changed")
    freeze = read_document(folder / "freeze.json")
    require(digest(folder / "plan.json") == freeze["sha256"], "Plan mismatch")
    plan = read_document(folder / "plan.json")
    mode = plan["mode"]
    jobs = design(root, mode)
    steps = launches(mode, jobs)
    require(
        plan["schema"] == "bio.offline.study.v1"
        and plan["launches"] == steps
        and plan["bootstrap"] == BOOTSTRAP,
        "Unexpected study protocol",
    )
    samples = [
        json.loads(line)
        for line in (folder / "telemetry.jsonl").read_text().splitlines()
    ]
    require(
        samples
        and freeze["time_ns"] <= samples[0]["wall_ns"]
        and all(
            a["start_ns"] <= a["end_ns"] < b["start_ns"]
            for a, b in zip(samples, samples[1:])
        ),
        "Missing or inconsistent telemetry",
    )
    series = []
    identities = {}
    for step in steps:
        family = step["family"]
        job = jobs[family]
        source = plan["jobs"][family]
        for key in ("registry_sha256", "parent_sha256", "suite"):
            require(source[key] == job[key], "Suite or registry changed")
        suite = job["suite"]
        proof = plan["verified"][family]
        require(
            read_document(folder / (family + ".json")) == suite
            and proof["weights_checked"],
            "Missing preflight",
        )
        registry = load_registry(Path(job["registry"]))
        cases = resolve_cases(suite, dataset_records(suite, Path(job["data"])))
        require(
            fingerprint(cases) == proof["resolved_sha256"]
            and cases == proof["cases"]
            and registry.identity() == proof["registry"],
            "Resolved inputs changed",
        )
        name = f"launch-{step['index']:02d}"
        raw = folder / name
        before, after = [
            read_document(folder / (name + suffix + ".json"))
            for suffix in ("-before", "-after")
        ]
        require(
            all(
                v["device"] == plan["device"] and v["state"] == "idle"
                for v in (before, after)
            ),
            "Device changed or not released",
        )
        native = read_document(raw / "native.json")
        require(
            native["registry"] == registry.identity()
            and native["profile_id"] == cases[0]["profile_id"],
            "Backend mismatch",
        )
        require(worker_exited(native["worker_initial"]), "Worker still active")
        inputs = native["inputs"]
        require(inputs == identities.setdefault(family, inputs), "Input drift")
        rows = [
            json.loads(line)
            for line in (raw / "requests.jsonl").read_text().splitlines()
        ]
        validate_grid(mode, step, rows, native)
        require(
            after["begin"]
            <= native["engine_ns"][0]
            < native["engine_ns"][1]
            <= rows[0]["window_ns"]
            and rows[-1]["captured_ns"] < after["finish"],
            "Clock outside launch",
        )
        checks = reference_state(read_document(raw / "comparison.json"))
        require(
            checks
            == check_outputs(
                raw, suite, {c["id"]: c for c in cases}, rows, native, registry
            ),
            "Check count differs",
        )
        result = dict(
            **step,
            requests=len(rows),
            checks=checks,
            trace=name,
            probes=native["rejections"],
            construct_s=(native["engine_ns"][1] - native["engine_ns"][0]) / 1e9,
            launch_s=(after["finish"] - after["begin"]) / 1e9,
        )
        if "affinity" in plan:
            from .bio_affinity import audit_policy

            result["affinity"] = audit_policy(plan, raw, native["worker_initial"], rows)
        for level in step["modes"]:
            result[level] = {}
            for case in step["targets"]:
                data = stats(
                    [r for r in rows if r["case_id"] == case], native, level, samples
                )
                require(
                    data["allocated_growth_bytes"]
                    <= suite["protocol"]["memory_growth_limit_bytes"],
                    "Memory growth exceeds registered gate",
                )
                result[level][case] = data
        series.append(result)
    matrix = calibration(series) if mode == "stability" else scale(series)
    report = dict(
        mode=mode,
        device=plan["device"],
        scientist=plan["scientist_head"],
        benchmark=plan["benchmark_head"],
        root_sha256=digest(folder / "sealed.json"),
        plan_sha256=freeze["sha256"],
        requests=sum(x["requests"] for x in series),
        checks=sum(x["checks"] for x in series),
        launches=series,
        matrix=matrix,
        sensors=telemetry(samples, 0, samples[-1]["end_ns"]),
    )
    if "affinity" in plan:
        report["affinity"] = plan["affinity"]
    if dest is None:
        return report
    dest.mkdir(parents=True)
    save(dest / "summary.json", report)
    save(dest / "matrix.json", matrix)
    print(
        json.dumps({k: v for k, v in report.items() if k not in ("launches", "matrix")})
    )
    return report
