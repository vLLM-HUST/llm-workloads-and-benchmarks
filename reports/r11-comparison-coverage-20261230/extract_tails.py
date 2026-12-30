"""Replay the archived B0 trace and synthetic context tails offline.

Use extract(checkout_root, portable_c8_tar_gz). No model, network or Git required.
The SWE / Terminal values are the original finite-sample linear percentiles.
Synthetic C8 uses nearest ranks. This step reads the portable 0.23 SSE archive.
The 0.28 / 0.30 receipts expose P95 only. full_tails.py adds P99 from 0.30 streams.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import re
import statistics
import tarfile
from pathlib import Path

EARLY = "official-0.23.0"
VERSIONS = {
    EARLY: "official-b0-023-full-report-20261122-v1",
    "candidate-0.28.0rc1-source": "official-b0-028-source-full-report-20261123-v1",
    "official-0.30.0": "official-b0-030-full-report-20261122-v1",
}
EARLY_CAMPAIGN = "official-b0-023-c8-20261121-v1"
ARCHIVE = "portable-c8.tar.gz"
REPLAY = "data/official-b0-original-sse-replay-20261125-v1/replay-receipt.json"
C8 = ("4096-formal", "16384-formal")
TRACE = {"swe": 64, "terminal": 48}
METRICS = ("ttft", "tpot")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def matches(raw, descriptor, reason):
    require(
        len(raw) == descriptor["bytes"] and digest(raw) == descriptor["sha256"], reason
    )


def same(value, reference, reason):
    require(math.isclose(value, reference, rel_tol=1e-10, abs_tol=1e-7), reason)


def read_source(root, name, descriptor=None):
    raw = (root / name).read_bytes()
    if descriptor is not None:
        matches(raw, descriptor, name)
    return json.loads(raw), {"path": name, "sha256": digest(raw), "bytes": len(raw)}


def unique(items, key, expected):
    (result,) = (item for item in items if item[key] == expected)
    return result


def section(report, phase, file):
    data = report["phases"][phase]
    require(data["status"] in ("completed", "reused"), phase)
    receipt = data["receipt.json"]["value"]
    require(receipt["completed"] and receipt["status"] == "completed", phase)
    proof = data[file]
    require(proof["path"] == f"{phase}/{file}", proof["path"])
    encoded = (json.dumps(proof["value"], ensure_ascii=False, indent=2) + "\n").encode()
    require(digest(encoded) == proof["sha256"], proof["path"])
    return proof["value"], {key: proof[key] for key in ("path", "sha256")}


def checked_row(profile, source, requests, tokens, seconds, tps, means, tails):
    arm = profile["arm"]
    name = profile["id"]
    require(arm["role"] == "B0" and arm["failed"] == 0, name)
    require(requests == arm["requests"] == arm["successful"] and requests > 0, name)
    require(tokens == arm["output_tokens"] and tokens > 0 and seconds > 0, name)
    same(seconds, arm["duration_seconds"], name)
    same(tps, arm["output_tokens_per_second"], name)
    same(tokens / seconds, tps, name)
    for metric in METRICS:
        same(means[metric], arm[f"mean_{metric}_ms"], name)
        p95 = tails[f"{metric}_p95_ms"]
        p99 = tails.get(f"{metric}_p99_ms", p95)
        require(0 < p95 <= p99 and math.isfinite(p99), name)
    return {**tails, "source": source, "requests": requests, "output_tokens": tokens}


def trace(profile, report, source):
    name = profile["id"]
    row, proof = section(report, name, "performance-summary.json")
    require(profile["source_phase_status"] == report["phases"][name]["status"], name)
    require(row == report["metrics"][name] and proof == profile["source_metric"], name)
    require(
        row["dataset"] == name
        and row["service_role"] == "B0"
        and row["stage"] == "trace",
        name,
    )
    receipt = row["receipt"]
    require(receipt == report["phases"][name]["receipt.json"]["value"], name)
    require(receipt["baseline_id"] == report["baseline"] and receipt["completed"], name)
    scope = row["execution_scope"]
    require(scope == profile["execution_scope"] and scope["selected_tasks"] == 32, name)
    count = TRACE[name]
    require(
        row["recorded"]
        == row["planned"]
        == row["successful"]
        == scope["selected_requests"]
        == count,
        name,
    )
    require(
        row["failed"] == row["unreturned"] == 0
        and row["length_stops"] == profile["arm"]["truncated"],
        name,
    )
    require(
        row["percentile_definition"].startswith("Linear interpolation at(n-1)*q"), name
    )
    tails = {
        f"{metric}_{q}_ms": row[f"{metric}_{q}_ms"]
        for metric in METRICS
        for q in ("p95", "p99")
    }
    means = {metric: row[f"mean_{metric}_ms"] for metric in METRICS}
    return checked_row(
        profile,
        source,
        count,
        row["successful_output_tokens"],
        row["duration_seconds"],
        row["output_tokens_per_second"],
        means,
        tails,
    )


def verified_service(archive, manifest, baseline, observations, proof):
    """Read the checksum-bound 0.23 C8 payload in memory without unpacking files."""
    raw = archive.read_bytes()
    descriptor = manifest["files"][ARCHIVE]
    matches(raw, descriptor, ARCHIVE)
    matches(
        raw,
        unique(baseline["previous_evidence"], "sha256", descriptor["sha256"]),
        ARCHIVE,
    )
    blob = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as handle:
        for item in handle:
            if item.isfile() and item.name.startswith("evidence/"):
                key = item.name.removeprefix("evidence/")
                require(key not in blob, key)
                blob[key] = handle.extractfile(item).read()
    parent = blob["checksums.json"]
    require(
        digest(parent)
        == manifest["original_version_seal_sha256"]
        == observations["original_C8_campaign_seal_sha256"],
        "0.23 version",
    )
    arm = blob["continuous/checksums.json"]
    require(
        digest(arm)
        == json.loads(parent)["continuous/checksums.json"]
        == manifest["original_arm_seal_sha256"],
        "0.23 C8 arm",
    )
    checked = {}
    for name, sha in json.loads(arm).items():
        payload = blob["continuous/" + name]
        require(digest(payload) == sha, name)
        if name.startswith("service/") or name == "device-samples.jsonl":
            checked[name.removeprefix("service/")] = payload
    require(digest(checked["continuous.json"]) == proof["sha256"], "0.23 phase clocks")
    return checked


def sample_mean(raw, phase, physical):
    """Keep both sampler timestamps inside the formal phase, as for R11 C8."""
    start, end = phase["start"]["monotonic"], phase["end"]["monotonic"]
    samples = []
    require(len(set(physical)) == 2, "physical pair")
    for line in raw.splitlines():
        record = json.loads(line)
        if not start <= record["monotonic_start"] <= record["monotonic_end"] <= end:
            continue
        require(record["returncode"] == 0, "device sample")
        lines = record["raw"].splitlines()
        cards = {}
        for i, text in enumerate(lines):
            match = re.match(r"^\|\s*(\d+)\s+910B2\s*\|\s*OK\s*\|", text)
            if match and int(match[1]) in physical:
                value = int(lines[i + 1].split("|")[3].split()[0])
                require(0 <= value <= 100 and int(match[1]) not in cards, "AI Core")
                cards[int(match[1])] = value
        require(set(cards) == set(physical), "device pair")
        samples.extend(cards.values())
    return {
        "ai_core_sample_mean_percent": statistics.mean(samples),
        "samples_per_card": len(samples) // 2,
    }


def verify_sse(raw, request):
    first = usage = None
    done = False
    for line in gzip.decompress(raw).splitlines():
        event = json.loads(line)
        data = event["raw"].strip()
        if not data.startswith("data:"):
            continue
        value = data[5:].strip()
        if value == "[DONE]":
            done = True
            continue
        frame = json.loads(value)
        if frame.get("usage"):
            usage = frame["usage"]
        if first is None:
            for choice in frame["choices"]:
                delta = choice.get("delta", {})
                if any(
                    delta.get(key)
                    for key in ("reasoning", "reasoning_content", "content")
                ):
                    first = event["clock"]
                    break
    require(
        done and first == request["first_token"] and usage == request["usage"],
        request["id"],
    )


def from_archive(profile, phase, service, source):
    name = profile["id"]
    require(json.loads(service[name + "-phase.json"]) == phase, name)
    prefix = f"service-{name}-lane"
    stems = {
        key.removesuffix(".json")
        for key in service
        if key.startswith(prefix) and key.endswith(".json")
    }
    streams = {
        key.removesuffix(".sse.jsonl.gz")
        for key in service
        if key.startswith(prefix) and key.endswith(".sse.jsonl.gz")
    }
    require(stems == streams and len(stems) == phase["requests"], name)
    start, stop = phase["start"]["monotonic"], phase["end"]["monotonic"]
    values = {metric: [] for metric in METRICS}
    tokens = 0
    for stem in sorted(stems):
        row = json.loads(service[stem + ".json"])
        require(
            row["id"] == stem
            and row["phase"] == name
            and row["success"]
            and row["http_status"] == 200,
            stem,
        )
        verify_sse(service[stem + ".sse.jsonl.gz"], row)
        begin, first, end = (
            row[key]["monotonic"] for key in ("start", "first_token", "end")
        )
        require(start <= begin <= first <= end <= stop, stem)
        count = row["usage"]["completion_tokens"]
        require(
            count == 256 and row["input_tokens"] == row["usage"]["prompt_tokens"], stem
        )
        tokens += count
        values["ttft"].append((first - begin) * 1000)
        values["tpot"].append((end - first) * 1000 / (count - 1))
    means = {metric: statistics.mean(series) for metric, series in values.items()}
    tails = {
        f"{metric}_p{q}_ms": sorted(series)[math.ceil(q * len(series) / 100) - 1]
        for metric, series in values.items()
        for q in (95, 99)
    }
    return checked_row(
        profile,
        source,
        len(stems),
        tokens,
        stop - start,
        tokens / (stop - start),
        means,
        tails,
    )


def from_receipt(profile, phase, receipt, proof, source):
    name = profile["id"]
    require(receipt["original_manifest"] == profile["arm"]["source_seal_sha256"], name)
    require(proof == profile["source_metric"] == receipt["source_summary"], name)
    row = receipt["rows"][name]
    count = phase["requests"]
    require(
        row["counts"]["successful"] == count
        and row["counts"].get("failed", phase["failed"]) == 0,
        name,
    )
    require(row["verified_request_artifacts"] == 2 * count, name)
    # 0.28 publishes the elapsed interval alone. Both endpoints are still
    # checked against the sealed source summary and projected arm in extract.
    if "phase_start_monotonic" in row or "phase_end_monotonic" in row:
        require(
            row["phase_start_monotonic"] == phase["start"]["monotonic"]
            and row["phase_end_monotonic"] == phase["end"]["monotonic"],
            name,
        )
    same(
        phase["end"]["monotonic"] - phase["start"]["monotonic"],
        row["seconds_with_drain"],
        name,
    )
    require(all(row[m + "_ms"]["count"] == count for m in METRICS), name)
    means = {m: row[m + "_ms"]["mean"] for m in METRICS}
    tails = {m + "_p95_ms": row[m + "_ms"]["p95_nearest_rank"] for m in METRICS}
    return checked_row(
        profile,
        source,
        count,
        row["counts"]["successful_output_tokens"],
        row["seconds_with_drain"],
        row["successful_output_tokens_per_second"],
        means,
        tails,
    )


def extract(root: Path, archive: Path) -> dict:
    """Return only independently checked values. Input paths point to an existing checkout and archive."""
    root, archive = Path(root), Path(archive)
    website = "website-publication/"
    catalog, _ = read_source(root, website + "data/engine-release-history-v1.json")
    result = {}
    for key, directory in VERSIONS.items():
        baseline = unique(catalog["comparison_baselines"], "id", key)
        ref = baseline["observations"]
        observed, _ = read_source(root, website + ref["path"], ref)
        ref = observed["original_sse_replay"]
        require(ref["path"] == REPLAY, key)
        replay, replay_source = read_source(root, website + REPLAY, ref)
        stage = replay["baselines"][key]
        ref = stage["original_observations"]
        require(ref["path"] == f"data/{directory}/observations.json", key)
        original, _ = read_source(root, website + ref["path"], ref)
        report, source = read_source(root, f"reports/{directory}/original-report.json")
        require(observed["baseline_id"] == original["baseline_id"] == key, key)
        require(observed["runtime"]["baseline_id"] == report["baseline"], key)
        if key != EARLY:
            require(
                source["sha256"]
                == observed["source_provenance"]["original_report_sha256"],
                key,
            )
        out = result[key] = {}
        for name in TRACE:
            profile = unique(observed["profiles"], "id", name)
            require(profile == unique(original["profiles"], "id", name), name)
            out[name] = trace(profile, report, source)
        continuous, proof = section(report, "continuous", "service/continuous.json")
        if key == EARLY:
            manifest, archive_source = read_source(
                root, f"reports/{EARLY_CAMPAIGN}/archive-manifest.json"
            )
            early, _ = read_source(
                root,
                website + f"data/{EARLY_CAMPAIGN}/observations.json",
                manifest["files"]["observations.json"],
            )
            service = verified_service(archive, manifest, baseline, observed, proof)
        for name in C8:
            profile = unique(observed["profiles"], "id", name)
            arm = profile["arm"]
            phase = unique(continuous["phases"], "name", name)
            require(phase["failed"] == 0 and phase["seconds"] == 300, name)
            require(
                phase["start"] == arm["original_phase_start"]
                and phase["end"] == arm["original_phase_end"],
                name,
            )
            require(arm["output_tokens"] == arm["requests"] * 256, name)
            same(
                phase["end"]["monotonic"] - phase["start"]["monotonic"],
                arm["duration_seconds"],
                name,
            )
            if key == EARLY:
                require(profile == unique(early["profiles"], "id", name), name)
                require(
                    arm["source_seal_sha256"] == manifest["original_arm_seal_sha256"],
                    name,
                )
                out[name] = from_archive(profile, phase, service, archive_source)
                out[name].update(
                    sample_mean(
                        service["device-samples.jsonl"],
                        phase,
                        early["hardware"]["physical_devices"],
                    )
                )
            else:
                out[name] = from_receipt(
                    profile, phase, stage["stages"]["continuous"], proof, replay_source
                )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    document = json.dumps(extract(args.root, args.archive), indent=2, allow_nan=False)
    if args.output is None:
        print(document)
    else:
        args.output.write_bytes((document + "\n").encode())
