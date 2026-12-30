"""Supplement for the two complete B0 archives. Reads sealed records only in memory."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import re
import tarfile
from pathlib import Path

from extract_tails import (
    EARLY,
    C8,
    REPLAY,
    checked_row,
    digest,
    from_archive,
    matches,
    read_source,
    require,
    same,
    unique,
    verify_sse,
)

MANIFEST_SHA = "fb26481a7255c0010c65b4b339e60c55c3eaf21a2f40311ca5cebafe28453fb3"  # pragma: allowlist secret -- public archive digest
SOURCES = {EARLY: "023-full-v5", "official-0.30.0": "030-original-63c3"}


def archive_data(folder, manifest, group, stages, obs):
    prefix = "records/" + group + "/"
    volume = f"official{group[:3]}-fullraw-and-failures-v1.part0001.tar.gz"
    path = folder / volume
    matches(path.read_bytes(), manifest["volumes"][volume], volume)
    index = {
        item["member"]: item for item in manifest["members"] if item["volume"] == volume
    }
    rows = {}
    with tarfile.open(path, "r:gz") as tar:
        for member in tar:
            if not member.name.startswith(prefix):
                continue
            key = member.name[len(prefix) :]
            if key != "checksums.json" and key.split("/")[0] not in stages:
                continue
            require(member.isfile() and key not in rows, key)
            data = tar.extractfile(member).read()
            matches(data, index[member.name], key)
            rows[key] = data
    checksums = rows["checksums.json"]
    require(digest(checksums) == obs["original_campaign_seal_sha256"], "version seal")
    verified = {}
    for stage, details in stages.items():
        key = stage + "/checksums.json"
        require(
            digest(rows[key])
            == details["original_manifest"]
            == json.loads(checksums)[key],
            key,
        )
        service = verified[stage] = {}
        for name, sha in json.loads(rows[key]).items():
            data = rows[stage + "/" + name]
            require(digest(data) == sha, name)
            if name.startswith("service/"):
                service[name.removeprefix("service/")] = data
            elif name in ("performance-summary.json", "execution-checksums.json"):
                service[name] = data
        summary = details["source_summary"]
        require(digest(rows[summary["path"]]) == summary["sha256"], stage)
    return verified


def nearest_ranks(profile, source, times, start, end, tokens):
    count = len(times["ttft"])
    require(count == len(times["tpot"]) and count > 0 and end > start, profile["id"])
    means = {m: statistics.mean(v) for m, v in times.items()}
    tails = {
        f"{m}_p{q}_ms": sorted(v)[math.ceil(q * count / 100) - 1]
        for m, v in times.items()
        for q in (95, 99)
    }
    return checked_row(
        profile,
        source,
        count,
        tokens,
        end - start,
        tokens / (end - start),
        means,
        tails,
    )


def metadata(raw, field, pattern):
    # Only the named first-level timing / usage fields from the sealed
    # indented JSON. No solver question, answer or score is decoded.
    values = re.findall(rb'^  "' + field + rb'": ' + pattern + rb",?$", raw, re.M)
    require(len(values) == 1, "missing or ambiguous timing field")
    return json.loads(values[0])


def solver(profile, service, source):
    name = profile["id"]
    count = {"hle": 200, "frontier": 160}[name]
    report = json.loads(service["performance-summary.json"])
    seal = service["execution-checksums.json"]
    require(digest(seal) == report["source_seal_sha256"], "execution seal")
    execution = json.loads(seal)
    require(
        report["service_role"] == "B0"
        and report["stage"] == "solver"
        and report["dataset"] == name,
        name,
    )
    require(
        report["failed"] == report["unreturned"] == 0
        and report["successful"] == report["planned"] == report["recorded"] == count,
        name,
    )
    require(
        "(request completion - first token)/(completion tokens - 1)"
        in report["tpot_definition"],
        name,
    )
    phase = json.loads(service["dataset-phase.json"])
    require(
        phase["dataset"] == name
        and phase["service_role"] == "B0"
        and phase["stage"] == "solver",
        name,
    )
    require(phase["planned"] == count and phase["statuses"] == {"ok": count}, name)
    requests = [
        k
        for k in service
        if k.startswith("evaluation/requests/") and k.endswith(".json")
    ]
    streams = {
        k for k in service if k.startswith("transport/") and k.endswith(".sse.jsonl.gz")
    }
    require(len(streams) == len(requests) == count, name)
    times = {"ttft": [], "tpot": []}
    tokens, first_start, last_end = 0, math.inf, 0.0
    for key in requests:
        raw = service[key]
        require(digest(raw) == execution["service/" + key], "request digest")
        require(metadata(raw, b"status", rb'("ok")') == "ok", "solver status")
        require(metadata(raw, b"http_status", rb"(200)") == 200, "solver HTTP")
        stream = (
            "transport/"
            + metadata(raw, b"stream_capture", rb'("[^"\n]+")').split("/")[-1]
        )
        require(stream in streams, "missing or duplicated stream")
        streams.remove(stream)
        sha = metadata(raw, b"stream_sha256", rb'("[a-f0-9]{64}")')
        require(
            sha == execution["service/" + stream] == digest(service[stream]),
            "transport digest",
        )
        obj = rb'(\{\n(?:    "[a-z_]+": [0-9.+eE-]+,?\n)+  \})'
        begin, first, end = (
            metadata(raw, k, obj)["monotonic"]
            for k in (b"start", b"first_token", b"end")
        )
        require(
            phase["start_monotonic"] <= begin <= first <= end <= phase["end_monotonic"],
            name,
        )
        length = metadata(raw, b"usage", obj)["completion_tokens"]
        require(length > 1, "solver usage")
        tokens += length
        first_start, last_end = min(first_start, begin), max(last_end, end)
        times["ttft"].append((first - begin) * 1000)
        times["tpot"].append((end - first) * 1000 / (length - 1))
    require(not streams and tokens == report["successful_output_tokens"], name)
    same(last_end - first_start, report["duration_seconds"], name)
    same(tokens / (last_end - first_start), report["output_tokens_per_second"], name)
    for m, v in times.items():
        same(statistics.mean(v), report[f"mean_{m}_ms"], name)
    return nearest_ranks(profile, source, times, first_start, last_end, tokens)


def mmlu(profile, service, source):
    summary = json.loads(service["joint.json"])
    start = summary["start"]["monotonic"]
    stop = summary["end"]["monotonic"]
    require(
        summary["total"] == summary["completed"] == 200 and summary["failed"] == 0,
        "MMLU count",
    )
    times = {"ttft": [], "tpot": []}
    tokens = 0
    for index in range(200):
        stem = f"case-{index:03d}"
        raw = service[stem + ".json"]
        obj = rb'(\{\n(?:    "[a-z_]+": [0-9.+eE-]+,?\n)+  \})'
        row = {
            k: metadata(raw, k.encode(), obj)
            for k in ("start", "first_token", "end", "usage")
        }
        row["id"] = stem
        require(
            metadata(raw, b"index", rb"([0-9]+)") == index
            and metadata(raw, b"success", rb"(true)")
            and metadata(raw, b"http_status", rb"(200)") == 200,
            stem,
        )
        verify_sse(service[stem + ".sse.jsonl.gz"], row)
        begin, first, end = (
            row[key]["monotonic"] for key in ("start", "first_token", "end")
        )
        require(start <= begin <= first <= end <= stop, stem)
        count = row["usage"]["completion_tokens"]
        require(count > 1, stem)
        tokens += count
        times["ttft"].append(1000 * (first - begin))
        times["tpot"].append(1000 * (end - first) / (count - 1))
    require(tokens == summary["successful_output_tokens"], "MMLU usage")
    same(
        tokens / (stop - start), summary["output_tokens_per_second"], "MMLU throughput"
    )
    return nearest_ranks(profile, source, times, start, stop, tokens)


def extract_full(root: Path, folder: Path) -> dict:
    """Root is a checkout. Folder contains archive-manifest.json and both archives."""
    root, folder = Path(root), Path(folder)
    manifest, source = read_source(folder, "archive-manifest.json")
    require(source["sha256"] == MANIFEST_SHA, "public archive manifest")
    web = root / "website-publication"
    history, _ = read_source(web, "data/engine-release-history-v1.json")
    replay, ref = read_source(web, REPLAY)
    result = {}
    for key, group in SOURCES.items():
        baseline = unique(history["comparison_baselines"], "id", key)
        descriptor = baseline["observations"]
        obs, _ = read_source(web, descriptor["path"], descriptor)
        require(
            obs["baseline_id"] == key
            and obs["original_sse_replay"]["sha256"] == ref["sha256"],
            key,
        )
        stages = replay["baselines"][key]["stages"]
        other = {
            name: unique(obs["profiles"], "id", name) for name in ("hle", "frontier")
        }
        solver_stages = {
            name: {
                "original_manifest": profile["arm"]["source_seal_sha256"],
                "source_summary": profile["source_metric"],
            }
            for name, profile in other.items()
        }
        checked = archive_data(
            folder, manifest, group, {**stages, **solver_stages}, obs
        )
        out = result[key] = {}
        for name, profile in other.items():
            require(
                profile["source_metric"]["path"] == name + "/performance-summary.json",
                name,
            )
            out[name] = solver(profile, checked[name], source)
        for phase, kind in stages.items():
            service = checked[phase]
            for name, original in kind["rows"].items():
                profile = unique(obs["profiles"], "id", name)
                require(profile["source_metric"] == kind["source_summary"], name)
                require(
                    profile["arm"]["source_seal_sha256"] == kind["original_manifest"],
                    name,
                )
                if name == "mmlu":
                    item = mmlu(profile, service, source)
                else:
                    require(name in C8, name)
                    row = unique(
                        json.loads(service["continuous.json"])["phases"], "name", name
                    )
                    item = from_archive(profile, row, service, source)
                for metric in ("ttft", "tpot"):
                    same(
                        item[metric + "_p95_ms"],
                        original[metric + "_ms"]["p95_nearest_rank"],
                        name,
                    )
                out[name] = item
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    print(
        json.dumps(extract_full(**vars(parser.parse_args())), indent=2, allow_nan=False)
    )
