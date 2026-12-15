"""Replay matched core evidence, validating requests and the independent references."""

import itertools
import json
from collections import Counter
from pathlib import Path

from .bio_acquire import SCHEMA, comparable, hashes, require, verified_pair
from .bio_catalog import CORE, fingerprint
from .bio_registry import read_document
from .bio_report import check_outputs, latency_statistics, validate_request


def verify_plan(root):
    index = read_document(root / "sealed.json")
    actual = hashes(root)
    actual.pop("sealed.json")
    require(actual == index, "Evidence changed after sealing")
    plan = read_document(root / "plan.json")
    freeze = read_document(root / "freeze.json")
    require(
        plan["schema"] == SCHEMA and freeze["sha256"] == fingerprint(plan),
        "Unknown or altered plan",
    )
    n = len(plan["orders"])
    mode = plan["mode"]
    require(
        (mode == "calibrate" and n == 4)
        or (mode == "qualify" and n == 1)
        or (mode == "compare" and n in (6, 8) and plan["prereqs"]),
        "Invalid stage or sample size",
    )
    require(
        plan["orders"] == ["AB" if i % 2 == 0 else "BA" for i in range(n)],
        "Unbalanced order",
    )
    require(
        plan["bootstrap"]
        == {"seed": 1729, "resamples": 20000, "confidence": 0.95, "unit": "launch_pair"}
        and plan["aggregation"] == "geomean"
        and plan["statistic"] == "p50_ms_A_over_B",
        "Unrecognized statistical protocol",
    )
    require(
        plan["guards"] == [CORE[0], CORE[1], *CORE[3:]]
        and plan["controls"] == list(CORE[3:]),
        "Wrong protection or control set",
    )
    if mode == "compare":
        pre = plan["prereqs"]
        require(
            pre["expected"] == plan["identities"]
            and pre["device"] == plan["device"]
            and n == (8 if pre["primary_log_sd"] > 0.05 else 6),
            "Inconsistent qualification or budget",
        )
    sessions = sorted((root / "sessions").iterdir())
    ids = {}
    for arm in "AB":
        item = read_document(root / "before" / arm / "identity.json")
        require(
            fingerprint(item) == plan["identities"][arm]
            and item["source"]["scientist"]["head"]
            == plan["config"]["arms"][arm]["head"],
            "Arm identity changed",
        )
        require(
            item["assets"]["passed"] and item["runtime"]["passed"], "Preflight failed"
        )
        require(
            item["job"]["suite"] == read_document(root / "before" / arm / "suite.json"),
            "Suite changed",
        )
        require(
            item == read_document(sessions[-1] / "after" / arm / "identity.json"),
            "Dependencies changed",
        )
        protocol = item["job"]["suite"]["protocol"]
        require(
            (
                protocol["independent_starts"],
                protocol["warmup_repetitions"],
                protocol["steady_repetitions"],
            )
            == (max(3, n), 2, 10),
            "Unexpected repetitions",
        )
        ids[arm] = item
    require(
        comparable(ids, plan["config"]["change"]) == plan["common"],
        "Input identities differ",
    )
    require(
        [c["id"] for c in ids["A"]["cases"]] == list(CORE)
        and plan["primary"] == CORE[2],
        "Wrong core or decision endpoint",
    )
    require(
        {p.name for p in root.glob("pair-*")} == {f"pair-{i:03d}" for i in range(n)},
        "Unexpected pair set",
    )
    return plan, ids, freeze


def verify_rows(rows, native, case_ids, probes, protocol):
    expected = []
    for key in case_ids:
        for phase, count in [
            ("first", 1),
            ("warmup", protocol["warmup_repetitions"]),
            ("steady", protocol["steady_repetitions"]),
        ]:
            expected.extend((key, phase, i) for i in range(count))
    expected.extend((case_ids[0], "recovery", i) for i in range(len(probes)))
    require(native["requests"] == len(rows) == len(expected), "Incomplete requests")
    worker = native["worker_initial"]
    for i, (row, (case, phase, rep)) in enumerate(zip(rows, expected, strict=True)):
        validate_request(row, i)
        require(
            (row["case_id"], row["phase"], row["repetition"]) == (case, phase, rep)
            and row["profile_id"] == native["profile_id"]
            and row["start_index"] == native["start_index"]
            and row["request_id"]
            == f"{native['profile_id']}/start{native['start_index']}/{case}/{phase}/{rep}",
            "Wrong order, identity or phase",
        )
        require(
            i == 0 or rows[i - 1]["finished_ns"] <= row["started_ns"],
            "Overlapping calls",
        )
        for state in [row["memory_before"], row["memory_after"]]:
            require(
                all(state[k] == worker[k] for k in ["pid", "pid_start_ticks"]),
                "Worker changed",
            )
    require(
        [x["name"] for x in native["rejections"]]
        == probes
        == native["expected_rejections"],
        "Missing rejection",
    )
    for item in native["rejections"]:
        growth = (
            item["memory_after"]["allocated_bytes"]
            - item["memory_before"]["allocated_bytes"]
        )
        require(
            item["error"]["type"] == "ValueError"
            and growth <= protocol["memory_growth_limit_bytes"],
            "Rejection or recovery failed",
        )


def structure(value):
    if isinstance(value, dict):
        if "tensor" in value:
            require(set(value) == {"tensor", "dtype", "shape"}, "Tensor schema changed")
            return [value["shape"], value["dtype"]]
        return {k: structure(v) for k, v in value.items()}
    if isinstance(value, list):
        return [structure(v) for v in value]
    if isinstance(value, float):
        return "float"
    return value


def case_stats(rows, protocol):
    warm = [r for r in rows if r["phase"] == "warmup"]
    steady = [r for r in rows if r["phase"] == "steady"]
    duration = (steady[-1]["finished_ns"] - steady[0]["started_ns"]) / 1e9
    calls = sum(r["finished_ns"] - r["started_ns"] for r in steady) / 1e9
    latency = latency_statistics([r["elapsed_ms"] for r in steady], [0.5, 0.9])[
        "quantiles_ms"
    ]
    work = {k: sum(r["work"][k] for r in steady) for k in steady[0]["work"]}
    growth = (
        steady[-1]["memory_after"]["allocated_bytes"]
        - warm[-1]["memory_after"]["allocated_bytes"]
    )
    require(
        growth <= protocol["memory_growth_limit_bytes"],
        "Steady worker memory grew beyond its gate",
    )
    return dict(
        p50_ms=latency["0.5"],
        p90_ms=latency["0.9"],
        first_ms=rows[0]["elapsed_ms"],
        count=len(steady),
        window_s=duration,
        active_s=calls,
        gap_s=duration - calls,
        work=work,
        rates_per_s={k: v / duration for k, v in work.items()},
        allocated_growth_bytes=growth,
        **{
            k: max(r["memory_after"][k] for r in rows)
            for k in ("peak_allocated_bytes", "peak_reserved_bytes", "rss_bytes")
        },
    )


def reference_state(comp):
    items = comp["comparisons"]
    require(
        bool(items)
        and comp["passed"]
        and all(
            r["passed"] and r["metrics"] and all(m["passed"] for m in r["metrics"])
            for r in items
        ),
        "quality_failed: reference comparison",
    )
    invalid = sum(
        any(m.get("scientific_output_valid") is False for m in r["metrics"])
        for r in items
    )
    require(invalid == 0, "quality_failed: explicitly invalid outputs")
    return sum(len(r["metrics"]) for r in items)


def profile_result(folder, arm, index, profile, identity, registry):
    directory = folder / arm / profile
    suite = identity["job"]["suite"]
    cases = {c["id"]: c for c in identity["cases"] if c["profile_id"] == profile}
    native = read_document(directory / "native.json")
    comp = read_document(directory / "comparison.json")
    options = suite["engine_options"] | {
        "worker_extension_cls": registry.profiles[profile]["collector"]["config"][
            "worker_extension"
        ]
    }
    require(
        native["closed"]
        and native["passed"]
        and native["error"] is None
        and not native["pilot"]
        and not native["expected_fault"]
        and native["start_index"] == index
        and native["profile_id"] == comp["profile_id"] == profile
        and native["suite_id"] == suite["id"]
        and native["engine_options"] == options
        and native["protocol"] == suite["protocol"]
        and native["registry"]
        == comp["registry"]
        == identity["source"]["registry"]
        == registry.identity(),
        "Inconsistent engine, contract or reference",
    )
    rows = [
        json.loads(line)
        for line in (directory / "requests.jsonl").read_text().splitlines()
    ]
    probes = registry.profiles[profile]["rejection_probes"]
    verify_rows(rows, native, list(cases), probes, suite["protocol"])
    checks = reference_state(comp)
    require(
        check_outputs(directory, suite, cases, rows, native, registry) == checks,
        "Check count differs",
    )
    stats = {}
    for key in cases:
        subset = [r for r in rows if r["case_id"] == key]
        inputs = fingerprint(native["inputs"][key])
        result = case_stats(
            [r for r in subset if r["phase"] != "recovery"], suite["protocol"]
        )
        stats[key] = result | {
            "input_sha256": inputs,
            "output_contract": fingerprint([structure(r["output"]) for r in subset]),
            "work_sha256": fingerprint([r["work"] for r in subset]),
        }
    native_cmd, reference_cmd = [
        read_document(folder / arm / f"{profile}-{m}.json")
        for m in ("native", "reference")
    ]
    require(
        native_cmd["exit_code"] == reference_cmd["exit_code"] == 0
        and native_cmd["start_ns"]
        < rows[0]["started_ns"]
        < rows[-1]["finished_ns"]
        < native_cmd["end_ns"]
        <= reference_cmd["start_ns"]
        < reference_cmd["end_ns"],
        "Execution timeline differs",
    )
    release = read_document(folder / arm / (profile + "-released.json"))
    require(release["state"] == "idle", "Incomplete worker cleanup")
    return stats, {
        "start_ns": native_cmd["start_ns"],
        "end_ns": reference_cmd["end_ns"],
        "process_to_first_call_ms": (rows[0]["started_ns"] - native_cmd["start_ns"])
        / 1e6,
        "engine_construct_ms": native["engine_construct_ms"],
        "worker": native["worker_initial"],
        "profile": profile,
        "arm": arm,
        "requests": len(rows),
        "checks": checks,
        "recoveries": len(probes),
        "tensors_sha256": native["tensors_sha256"],
        "reference_sha256": comp["tensors_sha256"],
    }


def comparable_cases(results):
    for key in CORE:
        values = [pair["arms"][side][key] for pair in results for side in "AB"]
        for field in ("input_sha256", "output_contract", "work_sha256"):
            require(
                len({value[field] for value in values}) == 1,
                f"incomparable: {key} {field}",
            )


def device_time(root, device):
    totals = Counter()
    sessions = []
    for session in sorted((root / "sessions").iterdir()):
        if not (session / "finish.json").exists():
            sessions.append({"session": session.name, "incomplete": True})
            continue
        start = read_document(session / "start.json")["ns"]
        end = read_document(session / "finish.json")["ns"]
        samples = [read_document(session / "initial.json")]
        samples.extend(
            json.loads(s) for s in (session / "device.jsonl").read_text().splitlines()
        )
        if (session / "final.json").exists():
            samples.append(read_document(session / "final.json"))
        require(
            all(s.get("device", device) == device for s in samples),
            "Device changed during execution",
        )
        ticks = [(s["start_ns"] + s["end_ns"]) // 2 for s in samples]
        edges = (
            [start]
            + [min(end, max(start, (a + b) // 2)) for a, b in itertools.pairwise(ticks)]
            + [end]
        )
        for obs, (left, right) in zip(samples, itertools.pairwise(edges), strict=True):
            totals[obs["state"]] += right - left
        sessions.append(
            {
                "session": session.name,
                "wall_s": (end - start) / 1e9,
                "samples": len(samples),
                "max_gap_s": max(
                    (b - a for a, b in itertools.pairwise(ticks)), default=0
                )
                / 1e9,
            }
        )
    return {
        "sessions": sessions,
        "seconds": {k: totals[k] / 1e9 for k in ("busy", "idle", "unknown")},
    }


def replay(root):
    from experiments.benchmark.representative.suite import load_registry

    registry = load_registry()
    root = Path(root)
    plan, identities, freeze = verify_plan(root)
    results = []
    previous = freeze["ns"]
    workers = set()
    for index, order in enumerate(plan["orders"]):
        folder = verified_pair(root, plan, index)
        receipt = read_document(folder / "status.json")
        require(previous <= receipt["start_ns"], "Pair ran before freeze or overlapped")
        previous = receipt["start_ns"]
        pair = {
            "pair": index,
            "order": order,
            "path": str(folder.relative_to(root)),
            "arms": {},
            "engines": [],
        }
        for arm in order:
            pair["arms"][arm] = {}
            for profile in plan["profiles"]:
                measures, engine = profile_result(
                    folder, arm, index, profile, identities[arm], registry
                )
                who = (engine["worker"]["pid"], engine["worker"]["pid_start_ticks"])
                require(
                    who not in workers and previous <= engine["start_ns"],
                    "Worker reused or wrong run order",
                )
                workers.add(who)
                previous = engine["end_ns"]
                pair["engines"].append(engine)
                pair["arms"][arm].update(measures)
        require(previous <= receipt["end_ns"], "Incomplete measurement window")
        previous = receipt["end_ns"]
        results.append(pair)
    comparable_cases(results)
    return plan, results, device_time(root, plan["device"])
