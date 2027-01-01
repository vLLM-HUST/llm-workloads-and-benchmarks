"""Rebuild the R11 comparison supplement from frozen aggregates and the public C8 archive."""

import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

from extract_tails import extract
from full_tails import extract_full
import historical_tails

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website-publication/data"
OUT = DATA / "r11-comparison-coverage-v1.json"
ORIGINALS = "official-b0-original-sse-replay-20261125-v1"
SUMMARY = ROOT / "reports/r11-35b-steady-mixed-1536-full-20261126/summary.json"
C8 = {"4096-formal", "16384-formal"}


def read(path, record=None):
    raw = path.read_bytes()
    if record:
        assert (
            len(raw) == record["bytes"] and sha256(raw).hexdigest() == record["sha256"]
        )
    return json.loads(raw)


def build(archive, fullraw):
    catalog = read(DATA / "engine-release-history-v1.json")
    entry = next(i for i in catalog["entries"] if i["id"] == "r11")
    supplement = read(DATA / "r11-35b-synthetic-c8-20261230-v1.json")
    ref = supplement["historical"]["source"]
    assert {k: ref[k] for k in ("url", "sha256", "bytes")} in entry["sources"] and ref[
        "sha256"
    ] == entry["full_acceptance"]["evidence_sha256"]
    report = read(SUMMARY, ref)
    assert report["release"] == entry["full_acceptance"]["measured_release"]
    assert supplement["release"] == entry["release"] and not supplement["paired"]
    fixed = entry["baseline_id"]
    assert fixed == catalog["baseline"]["id"]
    quote = supplement["historical"]["rental_quote"]
    assert quote["days_per_month"] == 30
    price = quote["cny_per_card_month"] * 2 / (30 * 86400)
    result = dict(
        schema="r11-comparison-coverage/v1",
        release=entry["release"],
        paired_baseline=fixed,
        source=ref,
        rental_quote=quote,
        paired_quality={},
        paired_native={},
        observations={},
    )
    observations = result["observations"]

    def add(version, key, arm, *, extra=None, sample=None, time_mean=None):
        assert arm["failed"] == 0 and arm["requests"] > 0
        assert isclose(
            arm["output_tokens"] / arm["duration_seconds"],
            arm["output_tokens_per_second"],
        )
        arm_rows = observations.setdefault(version, {})
        assert key not in arm_rows
        row = arm_rows[key] = {
            k: arm[k]
            for k in (
                "requests",
                "output_tokens",
                "duration_seconds",
                "source_seal_sha256",
            )
        }
        row["estimated_cny_per_million_output_tokens"] = (
            price * 1e6 * arm["duration_seconds"] / arm["output_tokens"]
        )
        for name in ["ttft", "tpot"]:
            for pct in ["p95", "p99"]:
                field = f"{name}_{pct}_ms"
                value = arm.get(field, arm.get(name + "_ms", {}).get(pct))
                if value is not None:
                    assert value > 0
                    row[field] = value
        if extra:
            for k, v in extra.items():
                assert k not in row or v == row[k]
                row[k] = v
        if sample:
            assert time_mean is None and sample["sample_count"] > 0
            row["ai_core_sample_mean_percent"] = sample["mean_all_cards"]
            row["samples_per_card"] = sample["sample_count"]
        if time_mean is not None:
            assert 0 <= time_mean <= 100
            row["ai_core_window_mean_percent"] = time_mean

    contexts = {
        "real-context-" + c["phase"]: c
        for c in report["context_and_four_tenant_cohorts"]
    }
    for idx, role in enumerate(("B0", "B1")):
        version = fixed if idx == 0 else "r11"
        ft = report["4.1_sources_and_timing"]["arms"][role]
        assert ft["formal_repetitions"] == 3
        assert isclose(
            float(ft["efficiency_lower_percent"]),
            100
            * ft["F_interval"][0]
            / (
                2e12
                * float(ft["T_seconds"])
                * float(ft["reference_tflops_per_card_upper"])
            ),
        )
        result["paired_native"][role] = {
            k: ft[k]
            for k in (
                "T_seconds",
                "efficiency_lower_percent",
                "F_interval",
                "reference_tflops_per_card_upper",
            )
        }
        for m in entry["measurements"]:
            key = m["id"]
            arm = m["arms"][idx]
            assert arm["physical_cards"] == report["physical_devices"]
            mean = None
            if key in contexts:
                raw = contexts[key][role]
                mean = raw["utilization"]["mean_percent"]
                measurement = raw["metrics"]
            else:
                run = report["fixed_five"][key]
                measurement = run["B0_and_B1"][role]
                if key == "mmlu":
                    mean = report["official_targets"]["4.4"]["formal_cost"]["mmlu"][
                        "utilization"
                    ][role]["mean_percent"]
                if key in ("hle", "frontier"):
                    tracks = run["scoring"][role]
                    assert sum(v["total"] for v in tracks.values()) == arm["requests"]
                    for g in tracks.values():
                        assert g["successes"] <= g["graded"]
                        assert (
                            g["graded"] + g.get("unresolved", g.get("judge_unresolved"))
                            == g["total"]
                        )
                    result["paired_quality"].setdefault(key, {})[role] = tracks
            assert isclose(
                measurement["output_tokens_per_second"], arm["output_tokens_per_second"]
            )
            add(version, key, arm, time_mean=mean)

    for profile in supplement["profiles"]:
        add("r11", profile["id"], profile["arm"], sample=profile["ai_core_percent"])
    archive_path = DATA / "r10-35b-paired-full-20261125/continuous-c8.json"
    history = read(archive_path)
    assert history["baseline_id"] == fixed and history["concurrency"] == 8
    b0 = history["arms"]["B0"]
    assert set(b0["formal"]) == C8
    result["historical_c8"] = {
        "path": "data/" + archive_path.relative_to(DATA).as_posix(),
        "sha256": sha256(archive_path.read_bytes()).hexdigest(),
        "release": history["engine_release"],
    }
    for key, h in b0["formal"].items():
        assert (
            h["recorded"] == h["successful"]
            and h["successful_output_tokens"] == 256 * h["successful"]
        )
        add(
            fixed,
            key,
            dict(
                requests=h["recorded"],
                failed=h["failed"],
                output_tokens=h["successful_output_tokens"],
                duration_seconds=h["cohort_wall_seconds"],
                output_tokens_per_second=h["output_tokens_per_second"],
                source_seal_sha256=b0["source_seal"],
            ),
            extra={"historical_only": True},
        )

    replay = read(DATA / ORIGINALS / "replay-receipt.json")["baselines"]
    tails = extract(ROOT, archive)
    full = extract_full(ROOT, fullraw)
    for version, extra_rows in full.items():
        for key, row in extra_rows.items():
            row["source"]["url"] = (
                "https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/releases/download/official-b0-0.23-0.30-fullraw-20261122-v1/archive-manifest.json"
            )
            for field, previous in tails[version].get(key, {}).items():
                if field != "source":
                    assert isclose(row[field], previous)
            tails[version][key] = row
    for desc in catalog["comparison_baselines"]:
        version = desc["id"]
        source = desc["observations"]
        observed = read(DATA.parent / source["path"], source)
        assert (
            observed["baseline_id"] == version and observed["tensor_parallel_size"] == 2
        )
        streams = {
            k: v
            for s in replay[version]["stages"].values()
            for k, v in s["rows"].items()
        }
        for profile in observed["profiles"]:
            key = profile["id"]
            arm = profile["arm"]
            extra = tails[version].get(key, {})
            sample = None
            if key in streams:
                stream = streams[key]
                assert (
                    stream["counts"]["successful_output_tokens"] == arm["output_tokens"]
                )
                assert isclose(stream["seconds_with_drain"], arm["duration_seconds"])
                for name in ("ttft", "tpot"):
                    field = name + "_p95_ms"
                    value = stream[name + "_ms"]["p95_nearest_rank"]
                    assert isclose(extra.get(field, value), value)
                    extra[field] = value
                sample = stream["ai_core_percent"]
            add(
                version,
                key,
                arm,
                extra=extra,
                sample=sample,
                time_mean=profile.get("utilization", {}).get("mean_percent"),
            )
    assert len(observations) == 5 and all(
        set(rows) == set(observations["r11"]) and len(rows) == 11
        for rows in observations.values()
    )
    historical_tails.include(result, DATA)
    return (
        json.dumps(
            result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        )
        + "\n"
    ).encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Public 0.23 continuous C8 tar.gz")
    parser.add_argument(
        "fullraw",
        type=Path,
        help="Folder with the 0.23 and 0.30 public volumes and manifest",
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Verification requires assertions")
    raw = build(args.archive, args.fullraw)
    if args.write:
        OUT.write_bytes(raw)
    assert OUT.read_bytes() == raw
    print(OUT.name, len(raw), sha256(raw).hexdigest())
