"""Model-independent accounting for prepared calls, raw-input spans and repeats."""

from collections import Counter
import json
import math
import statistics as st

from ..bio_acquire import require
from ..bio_catalog import fingerprint
from .evidence import close


def ns(x):
    return x["finished_ns"] - x["started_ns"]


def data(file):
    return [json.loads(x) for x in file.read_text().splitlines()]


def volume(obj):
    if isinstance(obj, list):
        return sum(volume(x) for x in obj)
    if isinstance(obj, dict):
        if "tensor" in obj and "shape" in obj and "dtype" in obj:
            d = obj["dtype"].replace("torch.", "")
            bits = {
                "bool": 8,
                "uint8": 8,
                "float16": 16,
                "bfloat16": 16,
                "complex64": 64,
                "complex128": 128,
                "int8": 8,
                "int16": 16,
                "uint16": 16,
                "uint32": 32,
                "uint64": 64,
                "float32": 32,
                "float64": 64,
                "int32": 32,
                "int64": 64,
            }.get(d)
            require(
                bits is not None
                and all(type(i) is int and i >= 0 for i in obj["shape"]),
                f"Invalid tensor metadata {d}",
            )
            return bits * math.prod(obj["shape"]) // 8
        return sum(volume(x) for x in obj.values())
    return 0


def sample(s):
    return {"min": min(s), "median": st.median(s), "max": max(s)} if s else None


def telemetry(samples, begin, end):
    focus = [e for e in samples if begin <= e["start_ns"] <= end]
    return dict(
        count=len(focus),
        host_load1=sample([e["loadavg"][0] for e in focus]),
        **{
            k: sample([e[k] for e in focus if e.get(k) is not None])
            for k in ("temperature_c", "freq_mhz", "activity_pct")
        },
    )


def measure(run, rel, native, allrows, c, sensors, raw_required):
    rows = [r for r in allrows if r["case_id"] == c]
    ss = [r for r in rows if r["phase"] == "steady"]
    early = ss[0]["memory_before"]
    late = ss[-1]["memory_after"]
    window = (ss[-1]["finished_ns"] - ss[0]["started_ns"]) / 1e9
    active = sum(ns(x) for x in ss) / 1e9
    work = Counter()
    for row in ss:
        for k, v in row["work"].items():
            work[k] += v
    pre = [
        (x["started_ns"] - x["raw_counts_started_ns"]) / 1e6
        for x in ss
        if "raw_counts_started_ns" in x
    ]
    full = [
        (x["finished_ns"] - x["raw_counts_started_ns"]) / 1e6
        for x in ss
        if "raw_counts_started_ns" in x
    ]
    start = ss[0].get("raw_counts_started_ns", ss[0]["started_ns"])
    incl = (ss[-1]["finished_ns"] - start) / 1e9
    # A short case can fall entirely between consecutive polls. It is missing,
    # not zero. Reject sample logs taken outside this measurement session.
    if sensors:
        require(
            sensors[0]["start_ns"] <= start
            and sensors[-1]["end_ns"] >= ss[-1]["finished_ns"],
            "Sensor log does not span measured calls",
        )
    if raw_required or pre:
        require(len(pre) == len(ss) and min(pre) > 0, "Incomplete raw timing")
    if pre:
        require(
            all(
                a["finished_ns"] <= b["raw_counts_started_ns"]
                for a, b in zip(ss, ss[1:])
            ),
            "Overlapping input preparation",
        )
    pre_total = sum(pre) / 1e3
    gap = incl - active - pre_total
    require(gap >= -1e-9, "Overlapping measurements")
    normalized = {k: v for k, v in native["inputs"][c].items() if k != "sample_ids"}
    return dict(
        index=run["start_index"],
        trace=str(rel / run["directory"]),
        count=len(ss),
        engine_construct_ms=native["engine_construct_ms"],
        engine_first_ms=ns(allrows[0]) / 1e6,
        engine_first_case=allrows[0]["case_id"],
        case_first_ms=ns(rows[0]) / 1e6,
        warm_ms=[ns(x) / 1e6 for x in rows if x["phase"] == "warmup"],
        first_ordinal=rows[0]["prior_task_calls"],
        p50_ms=st.median(ns(x) for x in ss) / 1e6,
        window_s=window,
        active_s=active,
        raw_window_s=incl if pre else None,
        raw_to_cpu_ms=st.median(full) if pre else None,
        raw_prep_ms=st.median(pre) if pre else None,
        raw_prep_total_s=pre_total if pre else None,
        unattributed_s=gap,
        work=work,
        returned_tensor_bytes=sum(volume(x["output"]) for x in ss),
        worker_rss_max_bytes=max(
            (
                x["memory_after"]["rss_bytes"]
                for x in ss
                if x["memory_after"].get("rss_bytes") is not None
            ),
            default=None,
        ),
        worker_allocated_start_bytes=early["allocated_bytes"],
        worker_allocated_end_bytes=late["allocated_bytes"],
        worker_reserved_end_bytes=late["reserved_bytes"],
        peak_allocated_bytes=max(x["memory_after"]["peak_allocated_bytes"] for x in ss),
        peak_reserved_bytes=max(x["memory_after"]["peak_reserved_bytes"] for x in ss),
        sensors=telemetry(sensors, start, ss[-1]["finished_ns"]),
        input_without_ids_sha256=fingerprint(normalized),
    )


def aggregate(entry, runs):
    runs.sort(key=lambda x: x["index"])
    require(
        [r["index"] for r in runs] == list(range(entry["starts"])) and runs,
        "Lost launch",
    )
    require(
        len({r["input_without_ids_sha256"] for r in runs}) == 1,
        "Changed input between launches",
    )
    close(sum(r["window_s"] for r in runs), entry["window_s"])
    close(sum(r["active_s"] for r in runs), entry["active_s"])
    jobs = entry["work"]["jobs"]
    require(
        jobs > 0 and sum(r["count"] for r in runs) == entry["steady"],
        "Inconsistent steady work",
    )
    result = entry | dict(
        runs=runs,
        tensor_output_bytes_per_job=sum(r["returned_tensor_bytes"] for r in runs)
        / jobs,
        worker_rss_max_bytes=max(
            (
                r["worker_rss_max_bytes"]
                for r in runs
                if r["worker_rss_max_bytes"] is not None
            ),
            default=None,
        ),
    )
    if any(r["raw_window_s"] is not None for r in runs):
        require(all(r["raw_window_s"] is not None for r in runs), "Partial raw scope")
        total = sum(r["raw_window_s"] for r in runs)
        prep = sum(r["raw_prep_total_s"] for r in runs)
        result["raw_counts"] = dict(
            steady=entry["steady"],
            window_s=total,
            prepared_ms=st.median(r["raw_prep_ms"] for r in runs),
            raw_to_cpu_ms=st.median(r["raw_to_cpu_ms"] for r in runs),
            prepare_s=prep,
            call_s=entry["active_s"],
            gap_s=total - prep - entry["active_s"],
            rates_per_second={k: v / total for k, v in entry["work"].items()},
            native_ms=st.median(r["p50_ms"] for r in runs),
        )
    return result


def recoveries(cases):
    """Match the registered *_after_* cases by input, launch order and actual work."""
    result = []
    for after in cases:
        if "_after_" not in after["case"]:
            continue
        prefix = after["case"].rsplit("_after_", 1)[0]
        group = [
            x
            for x in cases
            if all(x[k] == after[k] for k in ("group", "profile", "task"))
        ]
        by_id = {x["case"]: x for x in group}
        if prefix not in by_id:
            continue
        before = by_id[prefix]
        tracks = []
        for u, y in zip(before["runs"], after["runs"], strict=True):
            between = [
                r["runs"][u["index"]]
                for r in group
                if u["first_ordinal"]
                < r["runs"][u["index"]]["first_ordinal"]
                < y["first_ordinal"]
            ]
            require(
                between
                and u["trace"] == y["trace"]
                and u["input_without_ids_sha256"] == y["input_without_ids_sha256"]
                and u["work"] == y["work"],
                "Different recovery inputs, work or order",
            )
            tracks.append(
                dict(
                    start=y["index"],
                    before_ms=u["p50_ms"],
                    after_ms=y["p50_ms"],
                    after_over_before=y["p50_ms"] / u["p50_ms"],
                    allocated_end_delta_bytes=y["worker_allocated_end_bytes"]
                    - u["worker_allocated_end_bytes"],
                    reserved_end_delta_bytes=y["worker_reserved_end_bytes"]
                    - u["worker_reserved_end_bytes"],
                    long_peak_bytes=max(r["peak_allocated_bytes"] for r in between),
                    after_steady_growth_bytes=y["worker_allocated_end_bytes"]
                    - y["worker_allocated_start_bytes"],
                )
            )
        result.append(
            dict(
                group=after["group"],
                before=prefix,
                after=after["case"],
                starts=tracks,
                after_over_before=st.geometric_mean(
                    x["after_over_before"] for x in tracks
                ),
            )
        )
    return result
