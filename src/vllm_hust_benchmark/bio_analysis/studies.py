"""Additional diagnostics on the verified study replay, per launch and per case."""

import statistics as st
from ..bio_acquire import require
from ..bio_catalog import digest
from ..bio_registry import read_document as read
from ..bio_metrics import rebuild
from ..bio_affinity import audit_worker, parse_cpus
from .costs import data, volume, telemetry


def stability(raw, summary):
    sensors = data(raw / "telemetry.jsonl")
    matrix = []
    requests = {
        r["trace"]: data(raw / r["trace"] / "requests.jsonl")
        for r in summary["launches"]
    }
    for entry in summary["matrix"]:
        k = entry["case"]
        per = []
        for run in summary["launches"]:
            rows = requests[run["trace"]]
            steady = [
                r
                for r in rows
                if r["case_id"] == k and r["phase"] == "steady" and r["mode"] == "full"
            ]
            a, b = run["full"][k], run["light"][k]
            per.append(
                dict(
                    launch=run["index"],
                    trace=run["trace"],
                    pair=run["pair"],
                    arm=run["arm"],
                    order=run["order"],
                    modes=run["modes"],
                    ms=a["p50_ms"],
                    light_ms=b["p50_ms"],
                    observed_ratio=a["observed_s"] / b["observed_s"],
                    observed_extra_ms_per_call=(a["observed_s"] - b["observed_s"])
                    * 1000
                    / a["steady"],
                    full_observer_ms=(a["observed_s"] - a["active_s"])
                    * 1000
                    / a["steady"],
                    light_observer_ms=(b["observed_s"] - b["active_s"])
                    * 1000
                    / b["steady"],
                    gap_share=a["gap_s"] / a["window_s"],
                    sensors=telemetry(
                        sensors, steady[0]["window_ns"], steady[-1]["captured_ns"]
                    ),
                )
            )
        # Conditional magnitude by placement of the sampling mode. No correction of timings.
        by_mode = {
            level: st.geometric_mean(
                x["observed_ratio"] for x in per if x["modes"][0] == level
            )
            for level in ["full", "light"]
        }
        arms = {
            arm: st.geometric_mean(x["ms"] for x in per if x["arm"] == arm)
            for arm in ("A", "B")
        }
        matrix.append(
            entry
            | dict(
                arms_ms=arms,
                mode_first=by_mode,
                full_observer_ms=st.median(r["full_observer_ms"] for r in per),
                light_observer_ms=st.median(r["light_observer_ms"] for r in per),
                launches=per,
            )
        )
    return matrix


def scale(raw, summary):
    results = []
    probes = []
    launches = summary["launches"]
    traces = {}
    for r in launches:
        rows = data(raw / r["trace"] / "requests.jsonl")
        traces[r["index"]] = rows
        for rec in r["probes"]:
            detail = next(y for y in rows if y["request_id"] == rec["recovery_id"])
            require(
                detail["phase"] == "recovery" and detail["status"] == "passed",
                "Bad recovery",
            )
            probes.append(
                rec
                | dict(
                    trace=r["trace"],
                    family=r["family"],
                    recovered=True,
                    recovery_ms=(detail["finished_ns"] - detail["started_ns"]) / 1e6,
                )
            )
    for item in summary["matrix"]:
        c = item["case"]
        measures = []
        for run in launches:
            if c not in run["full"]:
                continue
            a = run["full"][c]
            x = [
                r
                for r in traces[run["index"]]
                if r["case_id"] == c and r["phase"] == "steady"
            ]
            work = a["work"]
            require(work["jobs"] == len(x) and len(x) == a["steady"], "Missing calls")
            measures.append(
                dict(
                    trace=run["trace"],
                    position=run["targets"].index(c),
                    inputs_per_call=work["input_residues"] // len(x),
                    output_tokens_per_call=work["generated_tokens"] // len(x),
                    tensor_bytes_per_call=sum(volume(r["output"]) for r in x) / len(x),
                    gap_share=a["gap_s"] / a["window_s"],
                    work=work,
                    active_s=a["active_s"],
                    window_s=a["window_s"],
                    residues_s=work["input_residues"] / a["window_s"],
                    allocated_peak_bytes=a["peak_allocated_bytes"],
                    reserved_peak_bytes=a["peak_reserved_bytes"],
                    rss_max_bytes=a["rss_bytes"],
                    ms=a["p50_ms"],
                )
            )
        require(
            len(measures) == len(item["medians_ms"])
            and len({x["inputs_per_call"] for x in measures}) == 1,
            "Bad trial",
        )
        obj = item | dict(
            inputs_per_call=measures[0]["inputs_per_call"],
            output_tokens_per_call=measures[0]["output_tokens_per_call"],
            tensor_bytes_per_call=measures[0]["tensor_bytes_per_call"],
            residues_s=st.median(x["residues_s"] for x in measures),
            gap_share=st.median(x["gap_share"] for x in measures),
            role="control"
            if "_item" in c
            else "batch"
            if item["batch"] > 1
            else "length",
            launches=measures,
        )
        if "single_over_batch" in item:
            ratios = item["by_launch"]
            obj["direction"] = (
                "batch_lower_time_all_starts"
                if min(ratios) > 1
                else "batch_higher_time_all_starts"
                if max(ratios) < 1
                else "mixed"
            )
        results.append(obj)
    return results, probes


def binding_warning(launch):
    """A plugin warning is distinct from observed placement under taskset."""
    with launch.with_suffix(".log").open("rb") as stream:
        return any(b"Bind cpus failed" in line for line in stream)


def metadata(raw, summary):
    env = read(raw / "plan.json")
    launches = summary["launches"]
    return {k: v for k, v in summary.items() if k not in ("matrix", "launches")} | dict(
        launches=len(launches),
        steady=sum(
            v["steady"] for r in launches for lvl in r["modes"] for v in r[lvl].values()
        ),
        starts=[
            dict(
                worker_affinity=r.get("affinity"),
                plugin_warning=binding_warning(raw / r["trace"]),
                trace=r["trace"],
                family=r["family"],
                engine_first=r["targets"][0],
                construct_s=r["construct_s"],
                launch_s=r["launch_s"],
                engine_first_ms=r["full"][r["targets"][0]]["first_ms"],
                engine_open_to_first_s=(
                    data(raw / r["trace"] / "requests.jsonl")[0]["finished_ns"]
                    - read(raw / (r["trace"] + "-after.json"))["begin"]
                )
                / 1e9,
            )
            for r in launches
        ],
        precision={
            k: j["suite"]["engine_options"]["dtype"] for k, j in env["jobs"].items()
        },
    )


def legacy_proof(folder, proof, report):
    """Recheck the original external monitor using the recorded mask and actual PIDs."""
    protocol = read(proof / "protocol.json")
    start = read(proof / "start.json")
    check = read(proof / "verification.json")
    require(
        report["mode"] == "stability"
        and not report.get("affinity")
        and check["passed"]
        and check["root_sha256"] == report["root_sha256"],
        "Wrong affinity source",
    )
    require(
        start["protocol_sha256"] == digest(proof / "protocol.json")
        and protocol["created_wall_ns"]
        <= start["start_ns"]
        <= read(folder / "freeze.json")["time_ns"],
        "Wrong CPU policy time",
    )
    selected = parse_cpus(protocol["affinity"])
    require(
        set(selected) <= set(protocol["allowed"]), "Legacy mask outside allowed set"
    )
    samples = data(proof / "masks.jsonl")
    for launch, expected in zip(report["launches"], check["workers"], strict=True):
        d = folder / launch["trace"]
        rows = data(d / "requests.jsonl")
        worker = read(d / "native.json")["worker_initial"]
        result = audit_worker(
            samples, worker, selected, rows[0]["started_ns"], rows[-1]["finished_ns"]
        )
        require(
            all(expected[k] == v for k, v in result.items())
            and expected["launch"] == launch["index"]
            and expected["plugin_warning"] is binding_warning(d),
            "Wrong placement evidence",
        )
        launch["affinity"] = result
    report["affinity"] = dict(
        selected=selected,
        origin="external",
        protocol_sha256=start["protocol_sha256"],
        masks_sha256=digest(proof / "masks.jsonl"),
    )


def study(root, folder, proof=None):
    report = rebuild(root, folder)
    if proof:
        legacy_proof(folder, proof, report)
    result = metadata(folder, report)
    if report["mode"] == "stability":
        result["matrix"] = stability(folder, report)
    else:
        result["matrix"], result["boundary"] = scale(folder, report)
    return result
