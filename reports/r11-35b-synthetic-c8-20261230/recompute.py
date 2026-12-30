"""Recompute the two public R11 measurements and bind separately sourced R11 history."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "website-publication/data"
OUTPUT = DATA / "r11-35b-synthetic-c8-20261230-v1.json"
SOURCE = ROOT / "reports/r11-35b-steady-mixed-1536-full-20261126/summary.json"
TIMINGS = HERE / "timings.json"
TIMINGS_SHA = "103c4948180afdd90d71b79f5878073e492a58d3da937bc053c101d18be0c8e0"  # pragma: allowlist secret
RELEASE = "full-answer-b1-20261126-r11"
MODEL = "Qwen3.5-35B-A3B"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def describe(values):
    ordered = sorted(values)
    return dict(
        mean=statistics.fmean(ordered),
        p50=statistics.median(ordered),
        p95_nearest_rank=ordered[math.ceil(0.95 * len(ordered)) - 1],
        p99_nearest_rank=ordered[math.ceil(0.99 * len(ordered)) - 1],
    )


def profile(source, cohort, label, input_length):
    phase_id = cohort + "-formal"
    for phase, seconds in (("warmup", 60), ("formal", 300)):
        data = source["phases"][cohort + "-" + phase]
        duration = data["duration_seconds"]
        assert data["input_tokens_per_request"] == input_length
        assert data["submission_seconds"] == seconds <= duration
        counts = [0] * 8
        last = [0] * 8
        ttft, tpot, e2e = [], [], []
        total = 0
        for lane, begin, first, end, tokens in data["requests"]:
            assert (
                0 <= lane < 8
                and last[lane] <= begin < seconds
                and begin < first <= end <= duration
            )
            assert tokens == 256
            last[lane] = end
            counts[lane] += 1
            total += tokens
            ttft.append(1000 * (first - begin))
            tpot.append(1000 * (end - first) / (tokens - 1))
            e2e.append(1000 * (end - begin))
        assert all(t >= seconds for t in last)
        if phase == "warmup":
            warmup = dict(
                requests=sum(counts),
                failed=0,
                duration_seconds=duration,
                submission_seconds=seconds,
                output_tokens=total,
            )
    arm = dict(
        role="B1",
        requests=sum(counts),
        successful=sum(counts),
        failed=0,
        input_tokens_per_request=input_length,
        output_tokens=total,
        submission_seconds=seconds,
        duration_seconds=duration,
        output_tokens_per_second=total / duration,
        physical_cards=[0, 1],
        source_seal_sha256=source["source_seal_sha256"],
        lane_counts=counts,
        first_reasoning_delta=sum(counts),
        explicit_zero_cache=sum(counts),
    )
    for name, values in (("ttft", ttft), ("tpot", tpot), ("end_to_end", e2e)):
        stats = describe(values)
        arm["mean_" + name + "_ms"] = stats["mean"]
        for pct in ("p95", "p99"):
            arm[name + "_" + pct + "_ms"] = stats[pct + "_nearest_rank"]
    samples = data["ai_core_percent"]
    assert samples and all(
        len(row) == 2 and all(0 <= x <= 100 for x in row) for row in samples
    )
    utilization = dict(
        sample_count=len(samples),
        cards={str(i): describe([row[i] for row in samples]) for i in (0, 1)},
        mean_all_cards=statistics.fmean(x for row in samples for x in row),
    )
    return dict(
        id=phase_id,
        label=label,
        workload_kind="continuous-synthetic",
        warmup=warmup,
        arm=arm,
        ai_core_percent=utilization,
    )


def historical(entry):
    source = next(
        row
        for row in entry["sources"]
        if row["url"].endswith("/" + SOURCE.relative_to(ROOT).as_posix())
    )
    raw = SOURCE.read_bytes()
    assert digest(raw) == source["sha256"] and len(raw) == source["bytes"]
    report = json.loads(raw)
    assert (
        report["model"] == MODEL
        and report["release"] == entry["full_acceptance"]["measured_release"]
    )
    assert report["physical_devices"] == [2, 3]
    arms = {
        row["id"]: next(a for a in row["arms"] if a["role"] == "r11")
        for row in entry["measurements"]
    }
    assert all(a["physical_cards"] == [2, 3] for a in arms.values())

    quality = {}
    for key, groups, ungraded in (
        ("hle", ("gold", "revision"), "unresolved"),
        ("frontier", ("olympiad", "research"), "judge_unresolved"),
    ):
        task = report["fixed_five"][key]
        side = task["B0_and_B1"]["B1"]
        arm = arms[key]
        assert (
            arm["source_seal_sha256"]
            == report["evidence"]["fixed_five_stage_seals"][key + "-solver-B1"][
                "seal_sha256"
            ]
        )
        assert side["successful_output_tokens"] == arm["output_tokens"]
        assert side["duration_seconds"] == arm["duration_seconds"]
        tracks = {}
        for group in groups:
            record = task["scoring"]["B1"][group]
            assert record["graded"] + record[ungraded] == record["total"]
            assert 0 <= record["successes"] <= record["graded"]
            tracks[group] = {
                k: record[k]
                for k in (
                    "total",
                    "graded",
                    "successes",
                    ungraded,
                    "solver_truncated",
                    "solver_failures",
                    "judge_invalid",
                    "judge_transport_failures",
                    "judge_truncated",
                )
            }
        assert (
            sum(g["total"] for g in tracks.values())
            == arm["requests"]
            == side["planned"]
        )
        assert (
            sum(g["solver_truncated"] for g in tracks.values()) == side["length_stops"]
        )
        quality[key] = dict(tracks=tracks, source_seal_sha256=arm["source_seal_sha256"])

    target = report["official_targets"]["4.4"]
    quote = target["published_rental"]
    cost = {}
    for key, kind in (
        ("mmlu", "mmlu"),
        ("real-context-multi-tenant-formal", "four_tenant"),
    ):
        window = target["formal_cost"][kind]
        arm = arms[key]
        record = window["arms"]["B1"]
        util = window["utilization"]["B1"]
        assert record["measurement_seal_sha256"] == arm["source_seal_sha256"]
        seconds = float(record["window_seconds"])
        tokens = record["successful_output_tokens"]
        assert seconds == arm["duration_seconds"] == util["covered_seconds"]
        assert tokens == arm["output_tokens"] and record["occupied_cards"] == 2
        assert (
            set(util["per_card_percent"]) == {"2", "3"} and util["missing_seconds"] == 0
        )
        assert math.isclose(
            statistics.fmean(util["per_card_percent"].values()),
            util["mean_percent"],
            rel_tol=1e-12,
        )
        cost_value = float(record["cost_per_million_output_tokens_cny"])
        assert record["monthly_cost_per_card_cny"] == quote["monthly_cost_per_card_cny"]
        rate = float(quote["monthly_cost_per_card_cny"])
        assert math.isclose(
            cost_value,
            1e6 * rate * 2 * seconds / (quote["days_per_month"] * 86400 * tokens),
            rel_tol=1e-12,
        )
        cost[key] = dict(
            physical_cards=[2, 3],
            measurement_seal_sha256=record["measurement_seal_sha256"],
            duration_seconds=seconds,
            successful_output_tokens=tokens,
            estimated_cny_per_million_successful_output_tokens=cost_value,
            utilization={
                k: util[k]
                for k in (
                    "per_card_percent",
                    "mean_percent",
                    "covered_seconds",
                    "missing_seconds",
                )
            },
        )
    return dict(
        source=dict(path=SOURCE.relative_to(ROOT).as_posix(), **source),
        physical_cards=[2, 3],
        quality=quality,
        cost=cost,
        rental_quote=dict(
            published_date=quote["published_date"],
            source_url=quote["source_url"],
            cny_per_card_month=rate,
            days_per_month=quote["days_per_month"],
        ),
        cost_unit="CNY per million successful output tokens",
        utilization_unit="percent",
        utilization_method="Time-weighted AI Core samples over the original measurement window",
    )


def build():
    raw = TIMINGS.read_bytes()
    assert digest(raw) == TIMINGS_SHA
    source = json.loads(raw)
    catalog = json.loads((DATA / "engine-release-history-v1.json").read_bytes())
    entry = next(row for row in catalog["entries"] if row["id"] == "r11")
    assert source["release"] == entry["release"] == RELEASE
    assert set(source["phases"]) == {
        f"{size}-{kind}" for size in ("4096", "16384") for kind in ("warmup", "formal")
    }
    profiles = [
        profile(source, *item)
        for item in (("4096", "4K / C8", 4115), ("16384", "16K / C8", 16407))
    ]
    result = dict(
        schema="r11-35b-synthetic-c8/v1",
        release=RELEASE,
        model=MODEL,
        precision="BF16",
        tensor_parallel_size=2,
        paired=False,
        measured_date="2026-12-30",
        physical_cards=[0, 1],
        hardware="Ascend 910B2",
        controller=False,
        concurrency=8,
        output_tokens_per_request=256,
        repetitions=1,
        temperature=0,
        seed=17,
        ignore_eos=True,
        runtime=dict(
            vllm=source["vllm_version"],
            vllm_ascend=source["ascend_version"],
            cann="9.1.0",
            execution_seats=36,
            resident_seats=54,
            mtp=2,
            scheduler="steady-mixed-1536",
        ),
        source=dict(
            path=TIMINGS.relative_to(ROOT).as_posix(),
            sha256=TIMINGS_SHA,
            bytes=len(raw),
        ),
        **{
            k: source[k]
            for k in (
                "source_seal_sha256",
                "archive_sha256",
                "continuous_input_sha256",
                "continuous_recipe_sha256",
                "protocol_sha256",
                "model_manifest_sha256",
            )
        },
        verification=dict(
            sealed_files=1793,
            model_files=25,
            engine_warmup_requests=71,
            sse_streams=796,
            formal_sse_streams=661,
            torch_dynamo_triton_post_seal_compilations=0,
            cann_compilation_monitored=False,
            shutdown_worker_timeout=True,
            forced_cleanup=True,
            quiescent=True,
            launcher_exit_code=0,
        ),
        ai_core_method="Equal weight per card and sample wholly inside each formal phase",
        profiles=profiles,
        historical=historical(entry),
    )
    assert (
        sum(p["arm"]["requests"] for p in profiles)
        == result["verification"]["formal_sse_streams"]
    )
    assert (
        sum(p["arm"]["requests"] + p["warmup"]["requests"] for p in profiles)
        == result["verification"]["sse_streams"]
    )
    return (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = build()
    if args.write:
        OUTPUT.write_bytes(result)
    assert result == OUTPUT.read_bytes(), "Stale or modified website data"
    print(OUTPUT.name, len(result), digest(result))
