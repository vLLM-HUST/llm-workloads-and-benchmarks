"""Read-only migration of frozen offline archives into a versioned, traceable matrix."""

import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path
import statistics as st
import math

from .bio import BENCHMARK_ROOT, configure_scientist
from .bio_acquire import require, save
from .bio_registry import read_document
from .bio_catalog import digest, fingerprint
from .bio_report import summarize, render_markdown


def verified_archive(folder):
    initial = digest(folder / "result.json")
    receipt = read_document(folder / "result.json")
    manifest = read_document(folder / "manifest.json")
    require(receipt["passed"] and manifest["pilot"] is False, "Not an accepted archive")
    seen = set()
    for entry in receipt["evidence"]:
        name = entry["path"]
        path = folder / name
        require(
            name not in seen
            and path.resolve().is_relative_to(folder.resolve())
            and digest(path) == entry["sha256"],
            f"Corrupt or duplicate evidence: {name}",
        )
        seen.add(name)
    expected = {
        "summary.json",
        "report.md",
        "manifest.json",
        "suite.json",
        "registry.json",
        "device.json",
    }
    for run in manifest["runs"]:
        names = ["native.json", "outputs.safetensors", "requests.jsonl"]
        if not run["fault"]:
            names += ["comparison.json", "reference.safetensors"]
        expected.update(str(Path(run["directory"]) / name) for name in names)
    require(expected <= seen, "Incomplete evidence index: " + str(expected - seen))
    summary = summarize(folder)
    json_bytes = (
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()
    require(
        (folder / "summary.json").read_bytes() == json_bytes
        and (folder / "report.md").read_bytes() == render_markdown(summary).encode(),
        "Rebuilt report differs",
    )
    require(digest(folder / "result.json") == initial, "Result changed during replay")
    return manifest, summary, initial


def exclusions(docs):
    invalid = defaultdict(set)
    for claim in read_document(docs / "model_task_coverage.json")["capability_claims"]:
        for archive in claim["evidence"]:
            for entry in archive["case_evidence"]:
                invalid[archive["archive"], entry["case_id"]].update(
                    entry["scientifically_invalid_request_ids"]
                )
    return invalid


def historical_row(summary, records, invalid):
    ids = [r["request_id"] for r in records]
    require(
        len(set(ids)) == len(ids) and invalid <= set(ids), "Missing or repeated request"
    )
    steady = [r for r in records if r["phase"] == "steady"]
    elapsed = [(r["finished_ns"] - r["started_ns"]) / 1e6 for r in steady]
    require(steady and min(elapsed) > 0, "No steady work")
    window = summary["sum_steady_windows_seconds"]
    valid = sum(r["work"]["jobs"] for r in steady if r["request_id"] not in invalid)
    require(
        window > 0
        and math.isclose(
            st.median(elapsed),
            summary["pooled_steady"]["quantiles_ms"]["0.5"],
            rel_tol=1e-10,
            abs_tol=1e-9,
        ),
        "Latency mismatch",
    )
    return dict(
        case=summary["case_id"],
        profile=summary["profile_id"],
        task=summary["task_id"],
        scale=summary["scale"],
        requests=len(ids),
        steady=len(steady),
        invalid_ids=sorted(invalid),
        invalid_steady=sum(r["request_id"] in invalid for r in steady),
        valid_jobs=valid,
        valid_jobs_s=valid / window,
        reported_jobs_s=summary["rates_per_second"]["jobs"],
        p50_ms=st.median(elapsed),
        p90_ms=summary["pooled_steady"]["quantiles_ms"]["0.9"],
        steady_window_s=window,
        active_s=sum(elapsed) / 1000,
        gap_share=1 - sum(elapsed) / 1000 / window,
        limits="historical timing only; finite output requirement for valid_jobs",
        scopes=sorted({r["timing_scope"] for r in steady}),
        work=summary["work"],
    )


def changes(source, root):
    result = []
    for relative, expected in source["files"].items():
        if relative.startswith("tests/") or not relative.endswith(".py"):
            continue
        path = root / relative
        require(path.resolve().is_relative_to(root), "Unexpected source path")
        if not path.is_file() or digest(path) != expected:
            result.append(relative)
    return sorted(result)


def additional_runs(archive_root, accepted, pilots):
    rows = []
    for folder in sorted(archive_root.iterdir()):
        if folder.name in accepted or not (folder / "manifest.json").is_file():
            continue
        manifest = read_document(folder / "manifest.json")
        result = folder / "result.json"
        state = "incomplete"
        if result.exists():
            state = "unlisted_pass" if read_document(result)["passed"] else "failed"
        rows.append(
            dict(
                id=folder.name,
                pilot=manifest["pilot"],
                status=state,
                evidence="manifest.json",
                sha256=digest(folder / "manifest.json"),
                result_sha256=digest(result) if result.exists() else None,
            )
        )
    for root in pilots:
        for file in sorted(root.glob("*pilot*/run/comparison.json")):
            data = read_document(file)
            rows.append(
                dict(
                    id=file.parents[1].name,
                    pilot=True,
                    status="reference_pass" if data["passed"] else "reference_failed",
                    evidence=str(file.relative_to(root.parent)),
                    sha256=digest(file),
                    failed_requests=sum(
                        not item["passed"] for item in data["comparisons"]
                    ),
                )
            )
    return rows


def historical_matrix(root, archives, destination, pilots=()):
    docs = root / "docs/benchmark"
    matrix = read_document(docs / "regression_matrix.json")
    groups = matrix["device"]["groups"]
    accepted = matrix["pr"]["archives"]
    catalog = {}
    keys = set()
    for group, (_, suite, _) in groups.items():
        path = docs / suite
        require(digest(path) not in catalog, "Ambiguous suite mapping")
        catalog[digest(path)] = group
        keys.update(
            (group, c["profile_id"], c["task_id"], c["id"])
            for c in read_document(path)["cases"]
        )
    invalid = exclusions(docs)
    rows = []
    reports = []
    count = Counter()
    seen_inputs = {}
    for archive in accepted:
        folder = archives / archive
        print("replaying", archive, flush=True)
        manifest, summary, sha = verified_archive(folder)
        group = catalog.get(manifest["suite_sha256"])
        sources = manifest["sources"]
        diff = {
            k: changes(sources[k], path)
            for k, path in (("scientist", root), ("benchmark", BENCHMARK_ROOT))
        }
        require(
            digest(folder / "suite.json") == manifest["suite_sha256"],
            "Archived suite digest mismatch",
        )
        runs = defaultdict(list)
        paths = defaultdict(set)
        for run in manifest["runs"]:
            if run["fault"]:
                continue
            file = run["directory"] + "/requests.jsonl"
            for line in (folder / file).read_text().splitlines():
                item = json.loads(line)
                require(item["status"] == "passed", "Incomplete historical request")
                key = item["case_id"]
                runs[key].append(item)
                paths[key].add(file)
        require(
            sum(map(len, runs.values())) == summary["request_count"],
            "Historical request count mismatch",
        )
        for case in summary["cases"]:
            key = case["case_id"]
            row = historical_row(case, runs[key], invalid[archive, key])
            identity = (group, row["profile"], row["task"], key)
            if group:
                require(identity in keys, "Current task definition mismatch")
                count[identity] += 1
            else:
                require(
                    archive == "nt_v2_mlm-full-20261130-001"
                    and ("nt_v2", *identity[1:]) in keys,
                    "Unclassified superseded record",
                )
            run_key = fingerprint([archive, manifest["suite_sha256"], *identity])
            require(run_key not in seen_inputs, "Duplicate measurement row")
            seen_inputs[run_key] = True
            rows.append(
                row
                | dict(
                    id=run_key,
                    archive=archive,
                    group=group,
                    configuration=manifest["suite_sha256"],
                    mapping="current" if group else "superseded",
                    request_files=sorted(paths[key]),
                    source_match=not any(diff.values()),
                    target_retested=False,
                    historical_acceptance=True,
                    reusable_as_current_performance=False,
                    functional_reuse="review_changed_dependencies"
                    if any(diff.values())
                    else "matching_recorded_python_only",
                )
            )
        reports.append(
            dict(
                archive=archive,
                group=group,
                receipt_sha256=sha,
                summary_sha256=digest(folder / "summary.json"),
                report_sha256=digest(folder / "report.md"),
                revisions={k: sources[k]["head"] for k in diff},
                changed_python=diff,
                checks=summary["numerical_checks"],
                requests=summary["request_count"],
                dtype=read_document(folder / "suite.json")["engine_options"]["dtype"],
                device=read_document(folder / "device.json").get("name"),
                started=manifest["started_at_utc"],
            )
        )
    require(set(count) == keys, "Current configurations are not all covered")
    for row in rows:
        row["occurrences"] = count[
            row["group"], row["profile"], row["task"], row["case"]
        ]
        if row["occurrences"] > 1:
            row["mapping"] = "repeat"
    extra = additional_runs(archives, accepted, pilots)
    receipt = dict(
        archives=len(reports),
        rows=len(rows),
        current=len(keys),
        groups=len(groups),
        requests=sum(x["requests"] for x in rows),
        steady=sum(x["steady"] for x in rows),
        invalid=sum(len(x["invalid_ids"]) for x in rows),
        invalid_steady=sum(x["invalid_steady"] for x in rows),
        gap_over_quarter=sum(x["gap_share"] > 0.25 for x in rows),
        superseded=sum(x["mapping"] == "superseded" for x in rows),
        repeat_extra=sum(n - 1 for n in count.values()),
        source_drift=sum(any(x["changed_python"].values()) for x in reports),
        matrix_sha256=digest(docs / "regression_matrix.json"),
        coverage_sha256=digest(docs / "model_task_coverage.json"),
    )
    require(len(set(accepted)) == len(accepted), "Duplicate archive")
    from .bio_special import project

    components = project(root)
    destination.mkdir(parents=True)
    save(destination / "special.json", components)
    for name, data in (
        ("matrix", rows),
        ("archives", reports),
        ("other_runs", extra),
        ("receipt", receipt),
    ):
        save(destination / (name + ".json"), data)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scientist-root", type=Path, required=True)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--pilots", type=Path, action="append", default=[])
    parser.add_argument(
        "--with-traces",
        action="store_true",
        help="Include portable timing evidence and seal it for analytics",
    )
    args = parser.parse_args(argv)
    root = configure_scientist(args.scientist_root)
    if args.with_traces:
        from .bio_analysis.history import export

        print(
            json.dumps(
                export(
                    root,
                    args.archives.resolve(),
                    args.destination,
                    [p.resolve() for p in args.pilots],
                )
            )
        )
        return
    print(
        json.dumps(
            historical_matrix(
                root, args.archives.resolve(), args.destination, args.pilots
            )
        )
    )
